//! V4L2 stateful memory-to-memory H.264 encoder backend (e.g. Allwinner Cedrus,
//! Apple Silicon AVE / Asahi Linux, Raspberry Pi `bcm2835-codec`, Rockchip,
//! Qualcomm Venus, MediaTek).
//!
//! Supports both single-planar (`V4L2_CAP_VIDEO_M2M`) and multi-planar
//! (`V4L2_CAP_VIDEO_M2M_MPLANE`) devices, accepting `NV12` or `NV12M` on OUTPUT
//! and producing Annex-B `H264` on CAPTURE. When a DRM render node and
//! `VIDIOC_EXPBUF` are available, captured dmabufs are converted to NV12
//! zero-copy on the GPU via `v4l2_egl`; otherwise frames are converted on the
//! CPU into the mmapped OUTPUT buffers.

#![allow(unsafe_code)]

use std::ffi::CStr;
use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use gliff_vk::EncodedFrame;
use rayon::prelude::*;

use crate::v4l2_egl::{EglNv12Converter, Nv12DmabufTarget};

// V4L2 ioctl numbers (verified on 64-bit Linux x86_64 and aarch64).
const VIDIOC_QUERYCAP: libc::c_ulong = 0x8068_5600;
const VIDIOC_ENUM_FMT: libc::c_ulong = 0xc040_5602;
const VIDIOC_S_FMT: libc::c_ulong = 0xc0d0_5605;
const VIDIOC_REQBUFS: libc::c_ulong = 0xc014_5608;
const VIDIOC_QUERYBUF: libc::c_ulong = 0xc058_5609;
const VIDIOC_QBUF: libc::c_ulong = 0xc058_560f;
const VIDIOC_EXPBUF: libc::c_ulong = 0xc040_5610;
const VIDIOC_DQBUF: libc::c_ulong = 0xc058_5611;
const VIDIOC_STREAMON: libc::c_ulong = 0x4004_5612;
const VIDIOC_STREAMOFF: libc::c_ulong = 0x4004_5613;
const VIDIOC_S_PARM: libc::c_ulong = 0xc0cc_5616;
const VIDIOC_G_CTRL: libc::c_ulong = 0xc008_561b;
const VIDIOC_S_CTRL: libc::c_ulong = 0xc008_561c;
const VIDIOC_TRY_FMT: libc::c_ulong = 0xc0d0_5640;
const VIDIOC_ENUM_FRAMESIZES: libc::c_ulong = 0xc02c_564a;
const VIDIOC_S_SELECTION: libc::c_ulong = 0xc040_565f;

const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
const V4L2_BUF_TYPE_VIDEO_OUTPUT: u32 = 2;
const V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE: u32 = 9;
const V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE: u32 = 10;
const V4L2_MEMORY_MMAP: u32 = 1;
const V4L2_FIELD_NONE: u32 = 1;

const V4L2_CAP_VIDEO_M2M_MPLANE: u32 = 0x0000_4000;
const V4L2_CAP_VIDEO_M2M: u32 = 0x0000_8000;
const V4L2_CAP_STREAMING: u32 = 0x0400_0000;
const V4L2_CAP_DEVICE_CAPS: u32 = 0x8000_0000;

const V4L2_BUF_FLAG_KEYFRAME: u32 = 0x0000_0008;
const V4L2_BUF_FLAG_ERROR: u32 = 0x0000_0040;
const FRAME_TIMEOUT: Duration = Duration::from_secs(2);

// Conversion failed before either queue was touched. It is safe to retry
// through shared memory using the same encoder only in this case.
#[derive(Debug)]
pub struct DmabufConversion;

impl std::fmt::Display for DmabufConversion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("V4L2 dmabuf conversion failed")
    }
}

const V4L2_FRMSIZE_TYPE_DISCRETE: u32 = 1;
const V4L2_FRMSIZE_TYPE_CONTINUOUS: u32 = 2;
const V4L2_FRMSIZE_TYPE_STEPWISE: u32 = 3;
const V4L2_SEL_TGT_CROP: u32 = 0x0000;

const V4L2_PIX_FMT_NV12: u32 = u32::from_le_bytes(*b"NV12");
const V4L2_PIX_FMT_NV12M: u32 = u32::from_le_bytes(*b"NM12");
const V4L2_PIX_FMT_H264: u32 = u32::from_le_bytes(*b"H264");

const V4L2_COLORSPACE_REC709: u32 = 3;
const V4L2_YCBCR_ENC_709: u32 = 2;
const V4L2_QUANTIZATION_LIM_RANGE: u32 = 2;

// V4L2 controls (from linux/v4l2-controls.h).
const V4L2_CID_MIN_BUFFERS_FOR_OUTPUT: u32 = 0x0098_0928;
const V4L2_CID_MPEG_VIDEO_B_FRAMES: u32 = 0x0099_09ca;
const V4L2_CID_MPEG_VIDEO_GOP_SIZE: u32 = 0x0099_09cb;
const V4L2_CID_MPEG_VIDEO_BITRATE_MODE: u32 = 0x0099_09ce;
const V4L2_CID_MPEG_VIDEO_BITRATE: u32 = 0x0099_09cf;
const V4L2_CID_MPEG_VIDEO_HEADER_MODE: u32 = 0x0099_09d8;
const V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME: u32 = 0x0099_09e5;
const V4L2_CID_MPEG_VIDEO_H264_I_FRAME_QP: u32 = 0x0099_0a5e;
const V4L2_CID_MPEG_VIDEO_H264_P_FRAME_QP: u32 = 0x0099_0a5f;
const V4L2_CID_MPEG_VIDEO_H264_ENTROPY_MODE: u32 = 0x0099_0a65;
const V4L2_CID_MPEG_VIDEO_H264_PROFILE: u32 = 0x0099_0a6b;
const V4L2_CID_MPEG_VIDEO_PREPEND_SPSPPS_TO_IDR: u32 = 0x0099_0b84;

const V4L2_MPEG_VIDEO_BITRATE_MODE_CBR: i32 = 1;
const V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME: i32 = 1;
const V4L2_MPEG_VIDEO_H264_ENTROPY_MODE_CABAC: i32 = 1;
const V4L2_MPEG_VIDEO_H264_PROFILE_MAIN: i32 = 2;

const DEFAULT_MAX_SIZE: (u32, u32) = (1920, 1080);

/// Capabilities of a probed V4L2 M2M stateful H.264 encoder device.
#[derive(Debug, Clone)]
pub struct V4l2DeviceInfo {
    pub path: PathBuf,
    pub mplane: bool,
    pub output_fourcc: u32,
    pub max_size: (u32, u32),
}

impl V4l2DeviceInfo {
    fn out_buf_type(&self) -> u32 {
        if self.mplane {
            V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE
        } else {
            V4L2_BUF_TYPE_VIDEO_OUTPUT
        }
    }

    fn cap_buf_type(&self) -> u32 {
        if self.mplane {
            V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
        } else {
            V4L2_BUF_TYPE_VIDEO_CAPTURE
        }
    }
}

#[repr(C)]
struct V4l2Capability {
    driver: [u8; 16],
    card: [u8; 32],
    bus_info: [u8; 32],
    version: u32,
    capabilities: u32,
    device_caps: u32,
    reserved: [u32; 3],
}

#[repr(C)]
struct V4l2FmtDesc {
    index: u32,
    buf_type: u32,
    flags: u32,
    description: [u8; 32],
    pixelformat: u32,
    mbus_code: u32,
    reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct V4l2PixFormat {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    bytesperline: u32,
    sizeimage: u32,
    colorspace: u32,
    priv_field: u32,
    flags: u32,
    ycbcr_enc: u32,
    quantization: u32,
    xfer_func: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct V4l2PlanePixFormat {
    sizeimage: u32,
    bytesperline: u32,
    reserved: [u16; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct V4l2PixFormatMplane {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    colorspace: u32,
    plane_fmt: [V4l2PlanePixFormat; 8],
    num_planes: u8,
    flags: u8,
    ycbcr_enc: u8,
    quantization: u8,
    xfer_func: u8,
    reserved: [u8; 7],
}

#[repr(C)]
union V4l2FmtUnion {
    pix: V4l2PixFormat,
    pix_mp: V4l2PixFormatMplane,
    raw: [u8; 200],
}

#[repr(C)]
struct V4l2Format {
    buf_type: u32,
    _pad: u32,
    fmt: V4l2FmtUnion,
}

#[repr(C)]
struct V4l2Control {
    id: u32,
    value: i32,
}

#[repr(C)]
struct V4l2RequestBuffers {
    count: u32,
    buf_type: u32,
    memory: u32,
    capabilities: u32,
    flags: u8,
    reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct V4l2Plane {
    bytesused: u32,
    length: u32,
    m_offset: u64,
    data_offset: u32,
    reserved: [u32; 11],
}

#[repr(C)]
struct V4l2Buffer {
    index: u32,
    buf_type: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    _pad0: u32,
    timestamp_sec: i64,
    timestamp_usec: i64,
    timecode: [u32; 4],
    sequence: u32,
    memory: u32,
    /// Single-planar: mmap offset; multi-planar: pointer to `V4l2Plane` array.
    m: u64,
    /// Single-planar: buffer length; multi-planar: number of planes.
    length: u32,
    reserved2: u32,
    request_fd: i32,
    _pad1: u32,
}

impl V4l2Buffer {
    fn set_timestamp(&mut self, elapsed: Duration) {
        self.timestamp_sec = elapsed.as_secs() as i64;
        self.timestamp_usec = elapsed.subsec_micros().into();
    }
}

#[repr(C)]
struct V4l2ExportBuffer {
    buf_type: u32,
    index: u32,
    plane: u32,
    flags: u32,
    fd: i32,
    reserved: [u32; 11],
}

#[repr(C)]
struct V4l2FrmSizeEnum {
    index: u32,
    pixel_format: u32,
    size_type: u32,
    /// Discrete: `[width, height, ...]`.
    /// Stepwise/Continuous: `[min_w, max_w, step_w, min_h, max_h, step_h]`.
    data: [u32; 6],
    reserved: [u32; 2],
}

#[repr(C)]
struct V4l2StreamParm {
    buf_type: u32,
    capability: u32,
    outputmode: u32,
    timeperframe_num: u32,
    timeperframe_den: u32,
    _rest: [u8; 204 - 20],
}

#[repr(C)]
struct V4l2Selection {
    buf_type: u32,
    target: u32,
    flags: u32,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    reserved: [u32; 9],
}

const _: () = {
    assert!(std::mem::size_of::<V4l2Capability>() == 104);
    assert!(std::mem::size_of::<V4l2FmtDesc>() == 64);
    assert!(std::mem::size_of::<V4l2PixFormat>() == 48);
    assert!(std::mem::size_of::<V4l2PlanePixFormat>() == 20);
    assert!(std::mem::size_of::<V4l2PixFormatMplane>() == 192);
    assert!(std::mem::size_of::<V4l2Format>() == 208);
    assert!(std::mem::size_of::<V4l2Control>() == 8);
    assert!(std::mem::size_of::<V4l2RequestBuffers>() == 20);
    assert!(std::mem::size_of::<V4l2Plane>() == 64);
    assert!(std::mem::size_of::<V4l2Buffer>() == 88);
    assert!(std::mem::size_of::<V4l2ExportBuffer>() == 64);
    assert!(std::mem::size_of::<V4l2FrmSizeEnum>() == 44);
    assert!(std::mem::size_of::<V4l2StreamParm>() == 204);
    assert!(std::mem::size_of::<V4l2Selection>() == 64);
};

fn zeroed<T>() -> T {
    // SAFETY: All V4L2 C ABI structs in this module are plain-old-data
    // `#[repr(C)]` structs of integers and byte arrays where all-zeros is valid.
    unsafe { std::mem::zeroed() }
}

fn ioctl_val<T>(fd: RawFd, req: libc::c_ulong, arg: &mut T) -> std::io::Result<()> {
    // SAFETY: `fd` is an open V4L2 device descriptor and `arg` points to a
    // properly sized and aligned `#[repr(C)]` struct matching `req`.
    let rc = unsafe { libc::ioctl(fd, req as _, arg as *mut T) };
    if rc < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn wait_ready(fd: RawFd, events: libc::c_short, deadline: Instant) -> std::io::Result<()> {
    let mut pfd = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        let timeout = remaining.as_millis().clamp(1, i32::MAX as u128) as i32;
        // SAFETY: pfd points to one initialized descriptor for the duration of poll.
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout) };
        if rc < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if rc == 0 {
            continue;
        }
        if pfd.revents & events == 0 {
            return Err(std::io::Error::other(format!(
                "V4L2 poll returned {:#x}",
                pfd.revents
            )));
        }
        return Ok(());
    }
}

fn dequeue(fd: RawFd, buf: &mut V4l2Buffer, index: usize, deadline: Instant) -> Result<()> {
    let events = match buf.buf_type {
        V4L2_BUF_TYPE_VIDEO_OUTPUT | V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE => libc::POLLOUT,
        _ => libc::POLLIN,
    };
    loop {
        match ioctl_val(fd, VIDIOC_DQBUF, buf) {
            Ok(()) => break,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                wait_ready(fd, events, deadline)?
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted && Instant::now() < deadline => {
                continue
            }
            Err(e) => return Err(e.into()),
        }
    }
    // There is exactly one buffer outstanding per queue.
    if buf.index as usize != index || buf.flags & V4L2_BUF_FLAG_ERROR != 0 {
        bail!(
            "unexpected V4L2 buffer {} (expected {index}), flags {:#x}",
            buf.index,
            buf.flags
        );
    }
    Ok(())
}

fn coded_frame(plane: &MmapPlane, start: usize, end: usize) -> Result<Vec<u8>> {
    if start >= end || end > plane.len {
        bail!(
            "invalid V4L2 coded range {start}..{end} for {} bytes",
            plane.len
        );
    }
    // SAFETY: CAPTURE has been dequeued, and the nonempty range is in the mapping.
    Ok(unsafe { std::slice::from_raw_parts(plane.ptr.add(start), end - start) }.to_vec())
}

fn has_format(fd: RawFd, buf_type: u32, fourcc: u32) -> bool {
    for index in 0..32 {
        let mut desc: V4l2FmtDesc = zeroed();
        desc.index = index;
        desc.buf_type = buf_type;
        if ioctl_val(fd, VIDIOC_ENUM_FMT, &mut desc).is_err() {
            break;
        }
        if desc.pixelformat == fourcc {
            return true;
        }
    }
    false
}

fn query_max_size(fd: RawFd, primary_fourcc: u32, fallback_fourcc: u32) -> (u32, u32) {
    for fourcc in [primary_fourcc, fallback_fourcc] {
        let mut max_w = 0u32;
        let mut max_h = 0u32;
        for index in 0..32 {
            let mut fse: V4l2FrmSizeEnum = zeroed();
            fse.index = index;
            fse.pixel_format = fourcc;
            if ioctl_val(fd, VIDIOC_ENUM_FRAMESIZES, &mut fse).is_err() {
                break;
            }
            match fse.size_type {
                V4L2_FRMSIZE_TYPE_DISCRETE => {
                    max_w = max_w.max(fse.data[0]);
                    max_h = max_h.max(fse.data[1]);
                }
                V4L2_FRMSIZE_TYPE_CONTINUOUS | V4L2_FRMSIZE_TYPE_STEPWISE => {
                    max_w = max_w.max(fse.data[1]);
                    max_h = max_h.max(fse.data[4]);
                    break;
                }
                _ => break,
            }
        }
        if max_w >= 64 && max_h >= 64 {
            // Clamp to a sane 4K ceiling so unbounded drivers don't advertise u32::MAX.
            return (max_w.min(4096), max_h.min(4096));
        }
    }
    DEFAULT_MAX_SIZE
}

/// Probe `/dev/video0`..`/dev/video31` for a V4L2 M2M stateful H.264 encoder
/// (single-planar or multi-planar) accepting `NV12`/`NV12M` on OUTPUT and
/// producing `H264` on CAPTURE.
pub fn probe_encoder() -> Option<V4l2DeviceInfo> {
    if std::env::var("GLIFF_V4L2").ok().as_deref() == Some("0") {
        return None;
    }
    encoder_devices(None).next()
}

fn encoder_devices(skip: Option<&Path>) -> impl Iterator<Item = V4l2DeviceInfo> + '_ {
    (0..32).filter_map(move |i| {
        let path = PathBuf::from(format!("/dev/video{i}"));
        if skip == Some(path.as_path()) || !path.exists() {
            return None;
        }
        let file = OpenOptions::new().read(true).write(true).open(&path).ok()?;
        let fd = file.as_raw_fd();
        let mut cap: V4l2Capability = zeroed();
        ioctl_val(fd, VIDIOC_QUERYCAP, &mut cap).ok()?;
        let caps = if cap.capabilities & V4L2_CAP_DEVICE_CAPS != 0 {
            cap.device_caps
        } else {
            cap.capabilities
        };
        if caps & V4L2_CAP_STREAMING == 0 {
            return None;
        }

        let candidates = [
            (
                caps & V4L2_CAP_VIDEO_M2M_MPLANE != 0,
                true,
                V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
                V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
            ),
            (
                caps & V4L2_CAP_VIDEO_M2M != 0,
                false,
                V4L2_BUF_TYPE_VIDEO_OUTPUT,
                V4L2_BUF_TYPE_VIDEO_CAPTURE,
            ),
        ];

        for (supported, mplane, out_type, cap_type) in candidates {
            if !supported || !has_format(fd, cap_type, V4L2_PIX_FMT_H264) {
                continue;
            }
            let output_fourcc = if has_format(fd, out_type, V4L2_PIX_FMT_NV12) {
                V4L2_PIX_FMT_NV12
            } else if mplane && has_format(fd, out_type, V4L2_PIX_FMT_NV12M) {
                V4L2_PIX_FMT_NV12M
            } else {
                continue;
            };
            let max_size = query_max_size(fd, V4L2_PIX_FMT_H264, output_fourcc);
            let card = CStr::from_bytes_until_nul(&cap.card)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            tracing::info!(
                device = %path.display(),
                %card,
                mplane,
                max_w = max_size.0,
                max_h = max_size.1,
                "found V4L2 M2M H.264 encoder"
            );
            return Some(V4l2DeviceInfo {
                path,
                mplane,
                output_fourcc,
                max_size,
            });
        }
        None
    })
}

// A device can pass QUERYCAP and report EBUSY only on the second STREAMON.
// Probe alternatives lazily so a working encoder never opens another device.
fn open_available<T>(
    first: &V4l2DeviceInfo,
    alternatives: impl Iterator<Item = V4l2DeviceInfo>,
    mut open: impl FnMut(&V4l2DeviceInfo) -> Result<T>,
) -> Result<T> {
    let error = match open(first) {
        Ok(value) => return Ok(value),
        Err(error) => error,
    };
    if error
        .downcast_ref::<std::io::Error>()
        .and_then(std::io::Error::raw_os_error)
        != Some(libc::EBUSY)
    {
        return Err(error);
    }
    for device in alternatives {
        if device.mplane != first.mplane
            || device.output_fourcc != first.output_fourcc
            || device.max_size != first.max_size
        {
            continue;
        }
        match open(&device) {
            Ok(value) => return Ok(value),
            Err(e) => {
                tracing::debug!(device = %device.path.display(), error = %e, "alternate V4L2 encoder unavailable")
            }
        }
    }
    Err(error)
}

/// Ask the V4L2 driver via `VIDIOC_TRY_FMT` what size it accepts so the coded
/// picture matches `StreamConfig` (e.g. drivers without H.264 SPS crop round
/// height up to 16px or 32px macroblocks, or enforce minimum dimensions) and
/// satisfies 64-byte pitch alignment when EGL zero-copy is expected.
///
/// Retries `VIDIOC_TRY_FMT` with adjusted dimensions until the driver confirms
/// an exact match within `max_size`.
pub fn align_size(
    info: &V4l2DeviceInfo,
    size: (u32, u32),
    max_size: (u32, u32),
    need_64_pitch: bool,
) -> (u32, u32) {
    let Ok(file) = OpenOptions::new().read(true).write(true).open(&info.path) else {
        return fallback_align(size, max_size, need_64_pitch);
    };
    let fd = file.as_raw_fd();
    align_with_try_fmt(size, max_size, need_64_pitch, |w, h, pitch| {
        try_output_fmt(fd, info, w, h, pitch)
    })
}

fn fallback_align(size: (u32, u32), max_size: (u32, u32), need_64_pitch: bool) -> (u32, u32) {
    let (cw, ch) = (size.0.min(max_size.0), size.1.min(max_size.1));
    let w = if need_64_pitch && max_size.0 >= 64 {
        (cw & !63).max(64)
    } else {
        (cw & !15).max(16).min(max_size.0)
    };
    let h = (ch & !15).max(16).min(max_size.1);
    (w, h)
}

/// Adjust one dimension downward when `VIDIOC_TRY_FMT` rounded `req` up to
/// `got`. Returns `(next, hit_min)`:
/// - If `got == req`: keep `req`.
/// - If `got < req`: driver clamped down; accept `got`.
/// - If `got > req`: step down past `got - req` using the smallest power-of-two
///   alignment (>= 16) that strictly decreases `req`. If that reaches 0, `req`
///   is below the driver's minimum size, so adopt `got` (if within `max_limit`)
///   and flag `hit_min`.
fn step_axis_down(req: u32, got: u32, max_limit: u32) -> (u32, bool) {
    if got <= req {
        return (got.min(max_limit), false);
    }
    let step = (got - req + 1).next_power_of_two().max(16);
    let down = req.saturating_sub(1) & !(step - 1);
    if down >= 16 {
        (down, false)
    } else if got <= max_limit {
        (got, true)
    } else {
        (req, true)
    }
}

/// Iteratively probe `try_fmt` until the driver confirms an accepted size
/// within `max_size` (and 64-byte pitch when `need_64_pitch` is set and the
/// driver allows shrinking width without hitting its minimum).
fn align_with_try_fmt<F>(
    size: (u32, u32),
    max_size: (u32, u32),
    need_64_pitch: bool,
    mut try_fmt: F,
) -> (u32, u32)
where
    F: FnMut(u32, u32, u32) -> std::io::Result<(u32, u32, u32)>,
{
    let (max_w, max_h) = (max_size.0.max(16), max_size.1.max(16));
    let mut w = (size.0.min(max_w).max(16)) & !1;
    let mut h = (size.1.min(max_h).max(16)) & !1;
    let mut w_hit_min = false;
    let mut last_confirmed: Option<(u32, u32)> = None;

    for _ in 0..8 {
        let want_pitch = if need_64_pitch { (w + 63) & !63 } else { w };
        let Ok((got_w, got_h, got_pitch)) = try_fmt(w, h, want_pitch) else {
            return last_confirmed.unwrap_or_else(|| fallback_align(size, max_size, need_64_pitch));
        };
        if got_w <= max_w && got_h <= max_h {
            last_confirmed = Some((got_w, got_h));
        }

        let pitch_ok = !need_64_pitch || got_pitch.is_multiple_of(64) || w_hit_min;
        if got_w == w && got_h == h && pitch_ok {
            return (w, h);
        }

        let (mut next_w, hit_min_w) = step_axis_down(w, got_w, max_w);
        if hit_min_w {
            w_hit_min = true;
        }
        let (next_h, _) = step_axis_down(h, got_h, max_h);

        if need_64_pitch && !got_pitch.is_multiple_of(64) && got_w == w && !w_hit_min {
            let aligned_w = next_w.saturating_sub(1) & !63;
            if aligned_w >= 64 {
                next_w = aligned_w;
            } else {
                w_hit_min = true;
            }
        }

        if next_w == w && next_h == h {
            return last_confirmed.unwrap_or((w, h));
        }
        w = next_w;
        h = next_h;
    }

    last_confirmed.unwrap_or_else(|| fallback_align(size, max_size, need_64_pitch))
}

fn try_output_fmt(
    fd: RawFd,
    info: &V4l2DeviceInfo,
    width: u32,
    height: u32,
    bytesperline: u32,
) -> std::io::Result<(u32, u32, u32)> {
    let mut fmt = build_output_fmt(info, width, height, bytesperline);
    ioctl_val(fd, VIDIOC_TRY_FMT, &mut fmt)?;
    // SAFETY: `fmt` was configured for `info.mplane` and populated by `VIDIOC_TRY_FMT`.
    unsafe {
        if info.mplane {
            let mp = fmt.fmt.pix_mp;
            Ok((
                mp.width,
                mp.height,
                mp.plane_fmt[0].bytesperline.max(mp.width),
            ))
        } else {
            let p = fmt.fmt.pix;
            Ok((p.width, p.height, p.bytesperline.max(p.width)))
        }
    }
}

fn build_output_fmt(
    info: &V4l2DeviceInfo,
    width: u32,
    height: u32,
    bytesperline: u32,
) -> V4l2Format {
    let mut fmt: V4l2Format = zeroed();
    fmt.buf_type = info.out_buf_type();
    if info.mplane {
        let mut mp: V4l2PixFormatMplane = zeroed();
        mp.width = width;
        mp.height = height;
        mp.pixelformat = info.output_fourcc;
        mp.field = V4L2_FIELD_NONE;
        mp.colorspace = V4L2_COLORSPACE_REC709;
        mp.ycbcr_enc = V4L2_YCBCR_ENC_709 as u8;
        mp.quantization = V4L2_QUANTIZATION_LIM_RANGE as u8;
        mp.num_planes = if info.output_fourcc == V4L2_PIX_FMT_NV12M {
            2
        } else {
            1
        };
        mp.plane_fmt[0].bytesperline = bytesperline;
        if mp.num_planes == 2 {
            mp.plane_fmt[1].bytesperline = bytesperline;
        }
        fmt.fmt.pix_mp = mp;
    } else {
        let mut pix: V4l2PixFormat = zeroed();
        pix.width = width;
        pix.height = height;
        pix.pixelformat = info.output_fourcc;
        pix.field = V4L2_FIELD_NONE;
        pix.bytesperline = bytesperline;
        pix.colorspace = V4L2_COLORSPACE_REC709;
        pix.ycbcr_enc = V4L2_YCBCR_ENC_709;
        pix.quantization = V4L2_QUANTIZATION_LIM_RANGE;
        fmt.fmt.pix = pix;
    }
    fmt
}

struct MmapPlane {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `V4l2Encoder` owns its mmapped V4L2 buffers exclusively and is only
// accessed from one thread at a time via `&mut self`.
unsafe impl Send for MmapPlane {}

impl Drop for MmapPlane {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` came directly from `libc::mmap`.
            unsafe {
                libc::munmap(self.ptr.cast(), self.len);
            }
        }
    }
}

struct MmapBuf {
    planes: Vec<MmapPlane>,
}

pub struct V4l2Encoder {
    file: std::fs::File,
    mplane: bool,
    out_type: u32,
    cap_type: u32,
    out_planes: usize,
    src_width: u32,
    src_height: u32,
    width: u32,
    height: u32,
    y_stride: u32,
    uv_stride: u32,
    bitrate: u32,
    framerate: u32,
    out_bufs: Vec<MmapBuf>,
    cap_bufs: Vec<MmapBuf>,
    egl: Option<EglNv12Converter>,
    frame_idx: u64,
    stream_start: Instant,
    streaming: bool,
}

impl V4l2Encoder {
    pub fn new(
        info: &V4l2DeviceInfo,
        render_node: Option<&Path>,
        width: u32,
        height: u32,
        bitrate: u32,
        framerate: u32,
    ) -> Result<Self> {
        open_available(info, encoder_devices(Some(&info.path)), |device| {
            Self::open_device(
                device,
                render_node,
                width,
                height,
                bitrate,
                framerate,
                device.path != info.path,
            )
        })
    }

    fn open_device(
        info: &V4l2DeviceInfo,
        render_node: Option<&Path>,
        width: u32,
        height: u32,
        bitrate: u32,
        framerate: u32,
        alternate: bool,
    ) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&info.path)
            .with_context(|| format!("open V4L2 encoder {}", info.path.display()))?;
        let fd = file.as_raw_fd();
        let out_type = info.out_buf_type();
        let cap_type = info.cap_buf_type();

        // 1. Configure OUTPUT (NV12 or NV12M input, BT.709 limited range).
        // Request 64-byte aligned stride when a render node is present so GPUs
        // like Mali/Panfrost can import the exported dmabuf without shrinking width.
        let want_pitch = if render_node.is_some_and(Path::exists) {
            (width + 63) & !63
        } else {
            width
        };
        let mut out_fmt = build_output_fmt(info, width, height, want_pitch);
        ioctl_val(fd, VIDIOC_S_FMT, &mut out_fmt).context("V4L2 S_FMT OUTPUT NV12")?;

        // SAFETY: `out_fmt` was populated by `VIDIOC_S_FMT` matching `info.mplane`.
        let (actual_w, actual_h, y_stride, uv_stride, out_planes) = unsafe {
            if info.mplane {
                let mp = out_fmt.fmt.pix_mp;
                let np = (mp.num_planes as usize).clamp(1, 2);
                let ys = mp.plane_fmt[0].bytesperline.max(mp.width);
                let uvs = if np == 2 {
                    mp.plane_fmt[1].bytesperline.max(mp.width)
                } else {
                    ys
                };
                (mp.width, mp.height, ys, uvs, np)
            } else {
                let p = out_fmt.fmt.pix;
                let s = p.bytesperline.max(p.width);
                (p.width, p.height, s, s, 1)
            }
        };

        if alternate && (actual_w, actual_h) != (width, height) {
            bail!("alternate V4L2 encoder changed the negotiated stream dimensions");
        }

        // Best-effort crop selection for drivers that honour H.264 SPS crop
        // (e.g. 1920x1080 coded inside 1920x1088).
        let mut sel: V4l2Selection = zeroed();
        sel.buf_type = out_type;
        sel.target = V4L2_SEL_TGT_CROP;
        sel.width = width;
        sel.height = height;
        let _ = ioctl_val(fd, VIDIOC_S_SELECTION, &mut sel);

        // 2. Configure CAPTURE (H264 bitstream output).
        let cap_size = ((actual_w as usize * actual_h as usize).max(2 * 1024 * 1024)) as u32;
        let mut cap_fmt: V4l2Format = zeroed();
        cap_fmt.buf_type = cap_type;
        if info.mplane {
            let mut mp: V4l2PixFormatMplane = zeroed();
            mp.width = actual_w;
            mp.height = actual_h;
            mp.pixelformat = V4L2_PIX_FMT_H264;
            mp.field = V4L2_FIELD_NONE;
            mp.num_planes = 1;
            mp.plane_fmt[0].sizeimage = cap_size;
            cap_fmt.fmt.pix_mp = mp;
        } else {
            let mut pix: V4l2PixFormat = zeroed();
            pix.width = actual_w;
            pix.height = actual_h;
            pix.pixelformat = V4L2_PIX_FMT_H264;
            pix.field = V4L2_FIELD_NONE;
            pix.sizeimage = cap_size;
            cap_fmt.fmt.pix = pix;
        }
        ioctl_val(fd, VIDIOC_S_FMT, &mut cap_fmt).context("V4L2 S_FMT CAPTURE H264")?;

        // 3. Configure H.264 controls and framerate (best-effort; drivers vary).
        let set_ctrl = |id: u32, value: i32| -> bool {
            let mut ctrl = V4l2Control { id, value };
            match ioctl_val(fd, VIDIOC_S_CTRL, &mut ctrl) {
                Ok(()) => true,
                Err(e) => {
                    tracing::debug!(id = format_args!("{id:#x}"), value, error = %e, "V4L2 S_CTRL ignored");
                    false
                }
            }
        };
        set_ctrl(V4L2_CID_MPEG_VIDEO_PREPEND_SPSPPS_TO_IDR, 1);
        set_ctrl(
            V4L2_CID_MPEG_VIDEO_HEADER_MODE,
            V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME,
        );
        set_ctrl(
            V4L2_CID_MPEG_VIDEO_H264_PROFILE,
            V4L2_MPEG_VIDEO_H264_PROFILE_MAIN,
        );
        set_ctrl(
            V4L2_CID_MPEG_VIDEO_H264_ENTROPY_MODE,
            V4L2_MPEG_VIDEO_H264_ENTROPY_MODE_CABAC,
        );
        set_ctrl(
            V4L2_CID_MPEG_VIDEO_BITRATE_MODE,
            V4L2_MPEG_VIDEO_BITRATE_MODE_CBR,
        );
        apply_framerate(fd, out_type, framerate);
        apply_rate_controls(fd, width, height, bitrate, framerate);
        set_ctrl(V4L2_CID_MPEG_VIDEO_GOP_SIZE, 120);
        disable_reordering(|req, ctrl| ioctl_val(fd, req, ctrl))?;

        // 4. Request and mmap buffers on OUTPUT and CAPTURE (honouring driver minimum).
        let mut min_ctrl = V4l2Control {
            id: V4L2_CID_MIN_BUFFERS_FOR_OUTPUT,
            value: 2,
        };
        let out_count = if ioctl_val(fd, VIDIOC_G_CTRL, &mut min_ctrl).is_ok() {
            (min_ctrl.value as u32).clamp(2, 4)
        } else {
            2
        };
        let out_bufs = req_and_mmap(fd, out_type, info.mplane, out_planes, out_count)?;
        let cap_bufs = req_and_mmap(fd, cap_type, info.mplane, 1, 2)?;

        // 4b. Optionally export OUTPUT buffers as dmabufs and set up zero-copy
        // EGL/GLES2 BGRA -> NV12 conversion on the DRM render node.
        let egl = if std::env::var("GLIFF_V4L2_EGL").ok().as_deref() == Some("0") {
            None
        } else if let Some(node) = render_node.filter(|p| p.exists()) {
            match export_output_dmabufs(
                fd,
                out_type,
                out_bufs.len(),
                out_planes,
                actual_h,
                y_stride,
                uv_stride,
            )
            .and_then(|targets| EglNv12Converter::new(node, actual_w, actual_h, targets))
            {
                Ok(conv) => Some(conv),
                Err(e) => {
                    tracing::debug!(error = %format!("{e:#}"), "V4L2 zero-copy EGL converter unavailable; using CPU conversion");
                    None
                }
            }
        } else {
            None
        };

        // 5. Start streaming on both queues.
        let mut ot = out_type;
        ioctl_val(fd, VIDIOC_STREAMON, &mut ot).context("V4L2 STREAMON OUTPUT")?;
        let mut ct = cap_type;
        if let Err(e) = ioctl_val(fd, VIDIOC_STREAMON, &mut ct) {
            let _ = ioctl_val(fd, VIDIOC_STREAMOFF, &mut ot);
            return Err(e).context("V4L2 STREAMON CAPTURE");
        }

        tracing::info!(
            device = %info.path.display(),
            mplane = info.mplane,
            out_planes,
            width = actual_w,
            height = actual_h,
            y_stride,
            uv_stride,
            bitrate,
            framerate,
            "V4L2 M2M H.264 encoder started"
        );

        Ok(Self {
            file,
            mplane: info.mplane,
            out_type,
            cap_type,
            out_planes,
            src_width: width,
            src_height: height,
            width: actual_w,
            height: actual_h,
            y_stride,
            uv_stride,
            bitrate,
            framerate,
            out_bufs,
            cap_bufs,
            egl,
            frame_idx: 0,
            stream_start: Instant::now(),
            streaming: true,
        })
    }

    /// True when the zero-copy EGL/GLES2 dmabuf -> NV12 converter is active.
    pub fn supports_dmabuf(&self) -> bool {
        self.egl.is_some()
    }

    /// Disable the EGL dmabuf path (falling back to CPU conversion).
    pub fn disable_dmabuf(&mut self) {
        self.egl = None;
    }

    pub fn set_rate(&mut self, bitrate: u32, framerate: u32) {
        if self.bitrate == bitrate && self.framerate == framerate {
            return;
        }
        let fd = self.file.as_raw_fd();
        if self.framerate != framerate {
            apply_framerate(fd, self.out_type, framerate);
        }
        self.bitrate = bitrate;
        self.framerate = framerate;
        apply_rate_controls(fd, self.src_width, self.src_height, bitrate, framerate);
    }

    pub fn encode_dmabuf(
        &mut self,
        buffer_key: u64,
        info: &hypr_capture::DmabufInfo,
        transform: u32,
        force_keyframe: bool,
    ) -> Result<EncodedFrame> {
        let idx = (self.frame_idx as usize) % self.out_bufs.len();
        let cap_idx = (self.frame_idx as usize) % self.cap_bufs.len();
        let egl = self
            .egl
            .as_mut()
            .context("V4L2 EGL dmabuf converter is not active")?;
        egl.convert_dmabuf(idx, buffer_key, info, transform)
            .context(DmabufConversion)?;
        let plane_bytes = self.output_plane_bytes();
        self.queue_and_encode(idx, cap_idx, &plane_bytes, force_keyframe)
    }

    pub fn encode_bgra(&mut self, bgra: &[u8], force_keyframe: bool) -> Result<EncodedFrame> {
        let idx = (self.frame_idx as usize) % self.out_bufs.len();
        let cap_idx = (self.frame_idx as usize) % self.cap_bufs.len();

        let src_w = self.src_width as usize;
        let src_h = self.src_height as usize;
        let w = self.width as usize;
        let h = self.height as usize;
        let y_stride = self.y_stride as usize;
        let uv_stride = self.uv_stride as usize;
        let y_bytes = y_stride * h;
        let uv_bytes = uv_stride * (h / 2);

        if self.out_planes == 2 {
            let y_plane = &self.out_bufs[idx].planes[0];
            let uv_plane = &self.out_bufs[idx].planes[1];
            if y_plane.len < y_bytes || uv_plane.len < uv_bytes {
                bail!("V4L2 NV12M OUTPUT planes too small");
            }
            // SAFETY: buffer `idx` is not currently queued in the kernel and
            // both plane mappings are disjoint and valid for `len` bytes.
            let y_dst = unsafe { std::slice::from_raw_parts_mut(y_plane.ptr, y_bytes) };
            // SAFETY: see above.
            let uv_dst = unsafe { std::slice::from_raw_parts_mut(uv_plane.ptr, uv_bytes) };
            bgra_to_nv12_planes(bgra, src_w, src_h, w, h, y_stride, uv_stride, y_dst, uv_dst);
        } else {
            let needed = y_bytes + uv_bytes;
            let p0 = &self.out_bufs[idx].planes[0];
            if p0.len < needed {
                bail!("V4L2 OUTPUT buffer too small ({} < {needed})", p0.len);
            }
            // SAFETY: buffer `idx` is not currently queued in the kernel and is
            // valid for `p0.len` bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(p0.ptr, needed) };
            bgra_to_nv12(bgra, src_w, src_h, w, h, y_stride, dst);
        }

        let plane_bytes = self.output_plane_bytes();
        self.queue_and_encode(idx, cap_idx, &plane_bytes, force_keyframe)
    }

    fn output_plane_bytes(&self) -> [u32; 2] {
        let h = self.height as usize;
        let y_bytes = (self.y_stride as usize * h) as u32;
        let uv_bytes = (self.uv_stride as usize * (h / 2)) as u32;
        if self.out_planes == 2 {
            [y_bytes, uv_bytes]
        } else {
            [y_bytes + uv_bytes, 0]
        }
    }

    fn queue_and_encode(
        &mut self,
        idx: usize,
        cap_idx: usize,
        plane_bytes: &[u32; 2],
        force_keyframe: bool,
    ) -> Result<EncodedFrame> {
        let fd = self.file.as_raw_fd();

        if force_keyframe && self.frame_idx > 0 {
            let mut ctrl = V4l2Control {
                id: V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME,
                value: 1,
            };
            let _ = ioctl_val(fd, VIDIOC_S_CTRL, &mut ctrl);
        }

        let now = Instant::now();
        let elapsed = now.duration_since(self.stream_start);
        let deadline = now + FRAME_TIMEOUT;
        if self.mplane {
            let mut out_planes_arr = [zeroed::<V4l2Plane>(); 2];
            for (p, plane) in out_planes_arr.iter_mut().enumerate().take(self.out_planes) {
                plane.bytesused = plane_bytes[p];
                plane.length = self.out_bufs[idx].planes[p].len as u32;
            }
            let mut out_buf: V4l2Buffer = zeroed();
            out_buf.index = idx as u32;
            out_buf.buf_type = self.out_type;
            out_buf.memory = V4L2_MEMORY_MMAP;
            out_buf.m = out_planes_arr.as_mut_ptr() as u64;
            out_buf.length = self.out_planes as u32;
            out_buf.set_timestamp(elapsed);
            ioctl_val(fd, VIDIOC_QBUF, &mut out_buf).context("V4L2 QBUF OUTPUT_MPLANE")?;

            let mut cap_planes_arr = [zeroed::<V4l2Plane>(); 1];
            cap_planes_arr[0].length = self.cap_bufs[cap_idx].planes[0].len as u32;
            let mut cap_buf: V4l2Buffer = zeroed();
            cap_buf.index = cap_idx as u32;
            cap_buf.buf_type = self.cap_type;
            cap_buf.memory = V4L2_MEMORY_MMAP;
            cap_buf.m = cap_planes_arr.as_mut_ptr() as u64;
            cap_buf.length = 1;
            ioctl_val(fd, VIDIOC_QBUF, &mut cap_buf).context("V4L2 QBUF CAPTURE_MPLANE")?;

            let mut dq_out_planes = [zeroed::<V4l2Plane>(); 2];
            let mut dq_out: V4l2Buffer = zeroed();
            dq_out.buf_type = self.out_type;
            dq_out.memory = V4L2_MEMORY_MMAP;
            dq_out.m = dq_out_planes.as_mut_ptr() as u64;
            dq_out.length = self.out_planes as u32;
            dequeue(fd, &mut dq_out, idx, deadline).context("V4L2 DQBUF OUTPUT_MPLANE")?;

            let mut dq_cap_planes = [zeroed::<V4l2Plane>(); 1];
            let mut dq_cap: V4l2Buffer = zeroed();
            dq_cap.buf_type = self.cap_type;
            dq_cap.memory = V4L2_MEMORY_MMAP;
            dq_cap.m = dq_cap_planes.as_mut_ptr() as u64;
            dq_cap.length = 1;
            dequeue(fd, &mut dq_cap, cap_idx, deadline).context("V4L2 DQBUF CAPTURE_MPLANE")?;

            let offset = dq_cap_planes[0].data_offset as usize;
            let bytesused = dq_cap_planes[0].bytesused as usize;
            let main = coded_frame(&self.cap_bufs[cap_idx].planes[0], offset, bytesused)?;
            let keyframe = (dq_cap.flags & V4L2_BUF_FLAG_KEYFRAME) != 0 || self.frame_idx == 0;
            self.frame_idx += 1;
            Ok(EncodedFrame {
                main,
                aux: None,
                keyframe,
            })
        } else {
            let mut out_buf: V4l2Buffer = zeroed();
            out_buf.index = idx as u32;
            out_buf.buf_type = self.out_type;
            out_buf.memory = V4L2_MEMORY_MMAP;
            out_buf.bytesused = plane_bytes[0];
            out_buf.set_timestamp(elapsed);
            ioctl_val(fd, VIDIOC_QBUF, &mut out_buf).context("V4L2 QBUF OUTPUT")?;

            let mut cap_buf: V4l2Buffer = zeroed();
            cap_buf.index = cap_idx as u32;
            cap_buf.buf_type = self.cap_type;
            cap_buf.memory = V4L2_MEMORY_MMAP;
            ioctl_val(fd, VIDIOC_QBUF, &mut cap_buf).context("V4L2 QBUF CAPTURE")?;

            let mut dq_out: V4l2Buffer = zeroed();
            dq_out.buf_type = self.out_type;
            dq_out.memory = V4L2_MEMORY_MMAP;
            dequeue(fd, &mut dq_out, idx, deadline).context("V4L2 DQBUF OUTPUT")?;

            let mut dq_cap: V4l2Buffer = zeroed();
            dq_cap.buf_type = self.cap_type;
            dq_cap.memory = V4L2_MEMORY_MMAP;
            dequeue(fd, &mut dq_cap, cap_idx, deadline).context("V4L2 DQBUF CAPTURE")?;

            let main = coded_frame(
                &self.cap_bufs[cap_idx].planes[0],
                0,
                dq_cap.bytesused as usize,
            )?;
            let keyframe = (dq_cap.flags & V4L2_BUF_FLAG_KEYFRAME) != 0 || self.frame_idx == 0;
            self.frame_idx += 1;
            Ok(EncodedFrame {
                main,
                aux: None,
                keyframe,
            })
        }
    }
}

impl Drop for V4l2Encoder {
    fn drop(&mut self) {
        if self.streaming {
            let fd = self.file.as_raw_fd();
            let mut ot = self.out_type;
            let mut ct = self.cap_type;
            let _ = ioctl_val(fd, VIDIOC_STREAMOFF, &mut ot);
            let _ = ioctl_val(fd, VIDIOC_STREAMOFF, &mut ct);
            self.streaming = false;
        }
    }
}

fn export_output_dmabufs(
    fd: RawFd,
    out_type: u32,
    count: usize,
    out_planes: usize,
    height: u32,
    y_stride: u32,
    uv_stride: u32,
) -> Result<Vec<Nv12DmabufTarget>> {
    let mut targets = Vec::with_capacity(count);
    for i in 0..count {
        let export_plane = |plane: u32| -> Result<OwnedFd> {
            let mut exp: V4l2ExportBuffer = zeroed();
            exp.buf_type = out_type;
            exp.index = i as u32;
            exp.plane = plane;
            exp.flags = (libc::O_RDWR | libc::O_CLOEXEC) as u32;
            ioctl_val(fd, VIDIOC_EXPBUF, &mut exp).context("V4L2 EXPBUF OUTPUT")?;
            if exp.fd < 0 {
                bail!("V4L2 EXPBUF returned invalid fd {}", exp.fd);
            }
            // SAFETY: `VIDIOC_EXPBUF` returned a newly opened dmabuf fd owned by us.
            Ok(unsafe { OwnedFd::from_raw_fd(exp.fd) })
        };

        let y_fd = export_plane(0)?;
        let (uv_fd, uv_offset) = if out_planes == 2 {
            (Some(export_plane(1)?), 0)
        } else {
            (None, y_stride * height)
        };
        targets.push(Nv12DmabufTarget {
            y_fd,
            y_offset: 0,
            y_stride,
            uv_fd,
            uv_offset,
            uv_stride,
        });
    }
    Ok(targets)
}

fn req_and_mmap(
    fd: RawFd,
    buf_type: u32,
    mplane: bool,
    num_planes: usize,
    count: u32,
) -> Result<Vec<MmapBuf>> {
    let mut req: V4l2RequestBuffers = zeroed();
    req.count = count;
    req.buf_type = buf_type;
    req.memory = V4L2_MEMORY_MMAP;
    ioctl_val(fd, VIDIOC_REQBUFS, &mut req).context("V4L2 REQBUFS")?;
    if req.count == 0 {
        bail!("V4L2 driver allocated 0 buffers for type {buf_type}");
    }
    let mut bufs = Vec::with_capacity(req.count as usize);
    for i in 0..req.count {
        let mut planes = Vec::with_capacity(num_planes);
        if mplane {
            let mut q_planes = [zeroed::<V4l2Plane>(); 2];
            let mut q: V4l2Buffer = zeroed();
            q.index = i;
            q.buf_type = buf_type;
            q.memory = V4L2_MEMORY_MMAP;
            q.m = q_planes.as_mut_ptr() as u64;
            q.length = num_planes as u32;
            ioctl_val(fd, VIDIOC_QUERYBUF, &mut q).context("V4L2 QUERYBUF MPLANE")?;
            for qp in q_planes.iter().take(num_planes) {
                planes.push(mmap_region(fd, qp.length as usize, qp.m_offset)?);
            }
        } else {
            let mut q: V4l2Buffer = zeroed();
            q.index = i;
            q.buf_type = buf_type;
            q.memory = V4L2_MEMORY_MMAP;
            ioctl_val(fd, VIDIOC_QUERYBUF, &mut q).context("V4L2 QUERYBUF")?;
            planes.push(mmap_region(fd, q.length as usize, q.m)?);
        }
        bufs.push(MmapBuf { planes });
    }
    Ok(bufs)
}

fn mmap_region(fd: RawFd, len: usize, offset: u64) -> Result<MmapPlane> {
    // SAFETY: `len` and `offset` were populated by `VIDIOC_QUERYBUF`.
    let ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            offset as libc::off_t,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error()).context("V4L2 mmap buffer");
    }
    Ok(MmapPlane {
        ptr: ptr.cast(),
        len,
    })
}

// queue_and_encode waits for a coded picture before sending the next one.
// A driver that queues B-frames can hold that picture until more input arrives.
// Some encoders have no B-frame control or already use a fixed low-delay mode.
fn disable_reordering(
    mut ioctl: impl FnMut(libc::c_ulong, &mut V4l2Control) -> std::io::Result<()>,
) -> Result<()> {
    let mut ctrl = V4l2Control {
        id: V4L2_CID_MPEG_VIDEO_B_FRAMES,
        value: 0,
    };
    let _ = ioctl(VIDIOC_S_CTRL, &mut ctrl);
    if ioctl(VIDIOC_G_CTRL, &mut ctrl).is_ok() && ctrl.value != 0 {
        bail!(
            "V4L2 encoder requires {} B-frames, expected none",
            ctrl.value
        );
    }
    Ok(())
}

fn apply_framerate(fd: RawFd, out_type: u32, framerate: u32) {
    let mut parm: V4l2StreamParm = zeroed();
    parm.buf_type = out_type;
    parm.timeperframe_num = 1;
    parm.timeperframe_den = framerate.max(1);
    if let Err(e) = ioctl_val(fd, VIDIOC_S_PARM, &mut parm) {
        tracing::debug!(framerate, error = %e, "V4L2 S_PARM ignored");
    }
}

/// Apply target bitrate via `V4L2_CID_MPEG_VIDEO_BITRATE`, falling back to
/// proportional H.264 I/P QP controls for QP-only drivers (e.g. Allwinner Cedrus).
fn apply_rate_controls(fd: RawFd, width: u32, height: u32, bitrate: u32, framerate: u32) {
    let mut ctrl = V4l2Control {
        id: V4L2_CID_MPEG_VIDEO_BITRATE,
        value: bitrate.min(i32::MAX as u32) as i32,
    };
    if ioctl_val(fd, VIDIOC_S_CTRL, &mut ctrl).is_ok() {
        return;
    }
    let p_qp = bitrate_to_qp(bitrate, width, height, framerate);
    let i_qp = (p_qp - 2).max(16);
    for (id, value) in [
        (V4L2_CID_MPEG_VIDEO_H264_I_FRAME_QP, i_qp),
        (V4L2_CID_MPEG_VIDEO_H264_P_FRAME_QP, p_qp),
    ] {
        let mut qp_ctrl = V4l2Control { id, value };
        if let Err(e) = ioctl_val(fd, VIDIOC_S_CTRL, &mut qp_ctrl) {
            tracing::debug!(id = format_args!("{id:#x}"), value, error = %e, "V4L2 S_CTRL ignored");
        }
    }
}

/// Map a target bitrate + resolution + framerate to an H.264 P-frame QP in `18..=44`.
/// Anchored around 0.064 bits/pixel (~8 Mbps at 1080p60) -> QP 28, stepping ~4 QP per
/// halving/doubling of bits/pixel.
fn bitrate_to_qp(bitrate: u32, width: u32, height: u32, framerate: u32) -> i32 {
    let pixels_per_sec = (width.max(1) as f64) * (height.max(1) as f64) * (framerate.max(1) as f64);
    let bpp = (bitrate.max(1) as f64) / pixels_per_sec;
    let qp = 28.0 + (0.064 / bpp).log2() * 4.0;
    qp.round().clamp(18.0, 44.0) as i32
}

// BT.709 limited range, scaled by 2^13 (matching `gliff-sw/src/convert.rs` and
// `gliff-proto::color`).
const FRAC: i32 = 13;
const HALF: i32 = 1 << (FRAC - 1);
const KYR: i32 = 1496;
const KYG: i32 = 5032;
const KYB: i32 = 508;
const KUR: i32 = -824;
const KUG: i32 = -2774;
const KUB: i32 = 3598;
const KVR: i32 = 3598;
const KVG: i32 = -3268;
const KVB: i32 = -330;
const Y_BIAS: i32 = (16 << FRAC) + HALF;
const C_BIAS: i32 = (128 << FRAC) + HALF;

/// Fast row-parallel BGRA/BGRX -> NV12 (BT.709 limited range) conversion into a
/// contiguous NV12 buffer.
fn bgra_to_nv12(
    bgra: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    stride: usize,
    dst: &mut [u8],
) {
    let (y_plane, uv_plane) = dst.split_at_mut(stride * dst_h);
    bgra_to_nv12_planes(
        bgra, src_w, src_h, dst_w, dst_h, stride, stride, y_plane, uv_plane,
    );
}

/// Fast row-parallel BGRA/BGRX -> NV12 (BT.709 limited range) conversion into
/// separate Y and UV plane slices (works for both contiguous `NV12` and 2-plane
/// `NV12M`). Clamps to `src_w x src_h` when the driver pads to 16px macroblocks.
#[allow(clippy::too_many_arguments)]
fn bgra_to_nv12_planes(
    bgra: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    y_stride: usize,
    uv_stride: usize,
    y_plane: &mut [u8],
    uv_plane: &mut [u8],
) {
    let src_stride = src_w * 4;
    let copy_w = src_w.min(dst_w);
    let copy_h = src_h.min(dst_h);

    // Luma plane: parallelized per row (clamping padded bottom rows to last valid row).
    y_plane
        .par_chunks_mut(y_stride)
        .enumerate()
        .take(dst_h)
        .for_each(|(y, y_row)| {
            let sy = y.min(copy_h - 1);
            let src_row = &bgra[sy * src_stride..(sy + 1) * src_stride];
            for (x, dst_y) in y_row.iter_mut().enumerate().take(copy_w) {
                let p = x * 4;
                let b = src_row[p] as i32;
                let g = src_row[p + 1] as i32;
                let r = src_row[p + 2] as i32;
                *dst_y = ((KYR * r + KYG * g + KYB * b + Y_BIAS) >> FRAC).clamp(0, 255) as u8;
            }
        });

    // Interleaved UV plane (2x2 box average): parallelized per chroma row.
    uv_plane
        .par_chunks_mut(uv_stride)
        .enumerate()
        .take(dst_h / 2)
        .for_each(|(cy, uv_row)| {
            let sy0 = (cy * 2).min(copy_h - 1);
            let sy1 = (cy * 2 + 1).min(copy_h - 1);
            let r0 = &bgra[sy0 * src_stride..(sy0 + 1) * src_stride];
            let r1 = &bgra[sy1 * src_stride..(sy1 + 1) * src_stride];
            for cx in 0..(copy_w / 2) {
                let p0 = (cx * 2) * 4;
                let p1 = p0 + 4;
                let b = (r0[p0] as i32 + r0[p1] as i32 + r1[p0] as i32 + r1[p1] as i32 + 2) >> 2;
                let g = (r0[p0 + 1] as i32
                    + r0[p1 + 1] as i32
                    + r1[p0 + 1] as i32
                    + r1[p1 + 1] as i32
                    + 2)
                    >> 2;
                let r = (r0[p0 + 2] as i32
                    + r0[p1 + 2] as i32
                    + r1[p0 + 2] as i32
                    + r1[p1 + 2] as i32
                    + 2)
                    >> 2;
                uv_row[cx * 2] =
                    ((KUR * r + KUG * g + KUB * b + C_BIAS) >> FRAC).clamp(0, 255) as u8;
                uv_row[cx * 2 + 1] =
                    ((KVR * r + KVG * g + KVB * b + C_BIAS) >> FRAC).clamp(0, 255) as u8;
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    type ColorCase = ([u8; 4], (u8, u8, u8));

    #[test]
    fn buffer_time_keeps_only_the_fraction_in_microseconds() {
        let mut buffer: V4l2Buffer = zeroed();
        for (micros, expected) in [
            (0, (0, 0)),
            (999_999, (0, 999_999)),
            (1_000_000, (1, 0)),
            (1_016_626, (1, 16_626)),
            (86_400_123_456, (86_400, 123_456)),
        ] {
            buffer.set_timestamp(Duration::from_micros(micros));
            assert_eq!((buffer.timestamp_sec, buffer.timestamp_usec), expected);
        }
    }

    #[test]
    fn only_busy_encoders_probe_another_device() {
        let first = V4l2DeviceInfo {
            path: "video20".into(),
            mplane: true,
            output_fourcc: V4L2_PIX_FMT_NV12,
            max_size: (4096, 4096),
        };
        let unused = || std::iter::from_fn(|| panic!("unexpected probe"));
        assert!(open_available(&first, unused(), |_| Ok(())).is_ok());
        let failure = |errno| -> Result<()> {
            Err(std::io::Error::from_raw_os_error(errno)).context("V4L2 STREAMON CAPTURE")
        };
        assert!(open_available(&first, unused(), |_| failure(libc::EIO)).is_err());

        let mut incompatible = first.clone();
        incompatible.path = "video21".into();
        incompatible.mplane = false;
        let mut second = first.clone();
        second.path = "video22".into();
        let mut attempts = Vec::new();
        open_available(
            &first,
            [incompatible, second.clone()].into_iter(),
            |device| {
                attempts.push(device.path.clone());
                if device.path == first.path {
                    failure(libc::EBUSY)
                } else {
                    Ok(())
                }
            },
        )
        .unwrap();
        assert_eq!(attempts, [first.path.clone(), second.path.clone()]);
        let error =
            open_available(&first, std::iter::once(second), |_| failure(libc::EBUSY)).unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(libc::EBUSY)
        );
    }

    #[test]
    fn wait_ready_handles_silence_data_and_disconnect() {
        use std::io::Write;

        let (reader, mut writer) = std::io::pipe().unwrap();
        let fd = reader.as_raw_fd();
        let end = Instant::now() + Duration::from_millis(8);
        let error = wait_ready(fd, libc::POLLIN, end).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
        assert!(Instant::now() >= end);
        wait_ready(
            writer.as_raw_fd(),
            libc::POLLOUT,
            Instant::now() + FRAME_TIMEOUT,
        )
        .unwrap();
        writer.write_all(&[1]).unwrap();
        wait_ready(fd, libc::POLLIN, Instant::now() + FRAME_TIMEOUT).unwrap();
        drop(reader);
        let (reader, writer) = std::io::pipe().unwrap();
        drop(writer);
        let err = wait_ready(
            reader.as_raw_fd(),
            libc::POLLIN,
            Instant::now() + FRAME_TIMEOUT,
        )
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Other);
    }

    #[test]
    fn coded_frame_checks_offset_and_payload_before_copying() {
        // SAFETY: create a private page which MmapPlane will unmap on drop.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                4096,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(raw, libc::MAP_FAILED);
        let plane = MmapPlane {
            ptr: raw.cast(),
            len: 4096,
        };
        assert_eq!(coded_frame(&plane, 4090, 4096).unwrap(), vec![0; 6]);
        for (start, end) in [(0, 0), (2, 2), (3, 2), (4096, 4097), (0, usize::MAX)] {
            assert!(coded_frame(&plane, start, end).is_err());
        }
    }

    #[test]
    fn disable_reordering_checks_the_value_the_driver_kept() {
        // Drivers can acknowledge a value but clamp it, or expose a read-only zero.
        for (writable, reported, usable) in [
            (true, Some(0), true),
            (true, Some(3), false),
            (false, Some(3), false),
            (false, Some(0), true),
            (false, None, true),
        ] {
            let mut requests = Vec::new();
            let result = disable_reordering(|req, ctrl| {
                requests.push(req);
                assert_eq!(ctrl.id, V4L2_CID_MPEG_VIDEO_B_FRAMES);
                match req {
                    VIDIOC_S_CTRL => {
                        assert_eq!(ctrl.value, 0);
                        if writable {
                            return Ok(());
                        }
                    }
                    VIDIOC_G_CTRL => {
                        if let Some(value) = reported {
                            ctrl.value = value;
                            return Ok(());
                        }
                    }
                    _ => unreachable!(),
                }
                Err(std::io::Error::from_raw_os_error(libc::EINVAL))
            });
            assert_eq!(requests, [VIDIOC_S_CTRL, VIDIOC_G_CTRL]);
            assert_eq!(result.is_ok(), usable);
        }
    }

    #[test]
    fn bgra_to_nv12_uses_bt709_limited_range() {
        // Pure primary colors (solid 2x2 blocks so box average equals each pixel).
        let cases: &[ColorCase] = &[
            // Black -> Y=16, U=128, V=128
            ([0, 0, 0, 255], (16, 128, 128)),
            // White -> Y=235, U=128, V=128
            ([255, 255, 255, 255], (235, 128, 128)),
            // Pure red (BGRA = 0, 0, 255, 255): BT.709 Y=63, U=102, V=240
            // (BT.601 would give Y=82, U=90, V=240).
            ([0, 0, 255, 255], (63, 102, 240)),
            // Pure green (BGRA = 0, 255, 0, 255): BT.709 Y=173, U=42, V=26
            ([0, 255, 0, 255], (173, 42, 26)),
            // Pure blue (BGRA = 255, 0, 0, 255): BT.709 Y=32, U=240, V=118
            ([255, 0, 0, 255], (32, 240, 118)),
        ];
        for &(px, (want_y, want_u, want_v)) in cases {
            let mut bgra = Vec::with_capacity(2 * 2 * 4);
            for _ in 0..4 {
                bgra.extend_from_slice(&px);
            }
            let mut dst = vec![0u8; 2 * 2 + 2];
            bgra_to_nv12(&bgra, 2, 2, 2, 2, 2, &mut dst);
            assert!(
                (dst[0] as i32 - want_y as i32).abs() <= 1,
                "Y mismatch for {px:?}: got {}, want {want_y}",
                dst[0]
            );
            assert!(
                (dst[4] as i32 - want_u as i32).abs() <= 1,
                "U mismatch for {px:?}: got {}, want {want_u}",
                dst[4]
            );
            assert!(
                (dst[5] as i32 - want_v as i32).abs() <= 1,
                "V mismatch for {px:?}: got {}, want {want_v}",
                dst[5]
            );
        }
    }

    #[test]
    fn bitrate_to_qp_decreases_as_bitrate_increases() {
        let low = bitrate_to_qp(1_000_000, 1920, 1080, 60);
        let mid = bitrate_to_qp(8_000_000, 1920, 1080, 60);
        let high = bitrate_to_qp(24_000_000, 1920, 1080, 60);
        assert!(low > mid && mid > high, "expected {low} > {mid} > {high}");
        assert!((18..=44).contains(&low));
        assert!((18..=44).contains(&high));
    }

    #[test]
    fn align_policy_confirms_driver_accepted_sizes() {
        let max = (1920, 1080);

        // Flexible driver (Apple AVE / RPi / Venus): accepts even dimensions
        // and honours requested 64-byte stride.
        let flexible = |w: u32, h: u32, pitch: u32| Ok((w, h, pitch.max(w)));
        assert_eq!(
            align_with_try_fmt((1920, 1080), max, true, flexible),
            (1920, 1080)
        );
        assert_eq!(
            align_with_try_fmt((1904, 1080), max, true, flexible),
            (1904, 1080)
        );

        // Cedrus-like driver: rounds up to 16px macroblocks and locks
        // bytesperline == width.
        let cedrus = |w: u32, h: u32, _pitch: u32| {
            let gw = (w + 15) & !15;
            let gh = (h + 15) & !15;
            Ok((gw, gh, gw))
        };
        assert_eq!(
            align_with_try_fmt((1920, 1080), max, true, cedrus),
            (1920, 1072)
        );
        assert_eq!(
            align_with_try_fmt((1904, 1072), max, true, cedrus),
            (1856, 1072)
        );
        assert_eq!(
            align_with_try_fmt((1904, 1072), max, false, cedrus),
            (1904, 1072)
        );

        // 32-row step driver: 1010 -> 1024 on first try; 1008 still raises to
        // 1024, so retrying must settle on 992 (confirmed by the driver).
        let step32 = |w: u32, h: u32, pitch: u32| {
            let gw = (w + 31) & !31;
            let gh = (h + 31) & !31;
            Ok((gw, gh, pitch.max(gw)))
        };
        assert_eq!(
            align_with_try_fmt((960, 1010), max, true, step32),
            (960, 992)
        );
        // Negotiated limit 1280x720: 720 rounds up to 736 (> 720), so it must
        // step down to 704 within the negotiated limit.
        assert_eq!(
            align_with_try_fmt((1280, 720), (1280, 720), true, step32),
            (1280, 704)
        );

        // Driver with minimum dimensions larger than requested size.
        let min_128x96 = |w: u32, h: u32, _pitch: u32| {
            let gw = ((w + 15) & !15).max(128);
            let gh = ((h + 15) & !15).max(96);
            Ok((gw, gh, gw))
        };
        assert_eq!(
            align_with_try_fmt((64, 64), max, true, min_128x96),
            (128, 96)
        );

        // Minimum width not a multiple of 64 with locked pitch: must converge
        // to the driver minimum without oscillating.
        let min_80x96 = |w: u32, h: u32, _pitch: u32| {
            let gw = ((w + 15) & !15).max(80);
            let gh = ((h + 15) & !15).max(96);
            Ok((gw, gh, gw))
        };
        assert_eq!(align_with_try_fmt((64, 64), max, true, min_80x96), (80, 96));
    }
}
