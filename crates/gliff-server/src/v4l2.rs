//! V4L2 stateful memory-to-memory H.264 encoder backend (e.g. Allwinner Cedrus,
//! Apple Silicon AVE, Rockchip/Raspberry Pi V4L2 M2M).
//!
//! Uses direct Linux `ioctl` calls over `/dev/videoN` with `V4L2_MEMORY_MMAP`
//! buffers: converts captured BGRA frames into NV12 directly in the mmapped
//! OUTPUT buffer, queues OUTPUT + CAPTURE, and returns the hardware-encoded
//! Annex-B H.264 bitstream.

#![allow(unsafe_code)]

use std::ffi::CStr;
use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::ptr;

use anyhow::{bail, Context, Result};
use gliff_vk::EncodedFrame;
use rayon::prelude::*;

// V4L2 ioctl numbers (verified on 64-bit Linux x86_64 and aarch64).
const VIDIOC_QUERYCAP: libc::c_ulong = 0x8068_5600;
const VIDIOC_ENUM_FMT: libc::c_ulong = 0xc040_5602;
const VIDIOC_S_FMT: libc::c_ulong = 0xc0d0_5605;
const VIDIOC_REQBUFS: libc::c_ulong = 0xc014_5608;
const VIDIOC_QUERYBUF: libc::c_ulong = 0xc058_5609;
const VIDIOC_QBUF: libc::c_ulong = 0xc058_560f;
const VIDIOC_DQBUF: libc::c_ulong = 0xc058_5611;
const VIDIOC_STREAMON: libc::c_ulong = 0x4004_5612;
const VIDIOC_STREAMOFF: libc::c_ulong = 0x4004_5613;
const VIDIOC_S_CTRL: libc::c_ulong = 0xc008_561c;

const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
const V4L2_BUF_TYPE_VIDEO_OUTPUT: u32 = 2;
const V4L2_MEMORY_MMAP: u32 = 1;
const V4L2_FIELD_NONE: u32 = 1;

const V4L2_CAP_VIDEO_M2M: u32 = 0x0000_8000;
const V4L2_CAP_STREAMING: u32 = 0x0400_0000;
const V4L2_CAP_DEVICE_CAPS: u32 = 0x8000_0000;

const V4L2_BUF_FLAG_KEYFRAME: u32 = 0x0000_0008;

const V4L2_PIX_FMT_NV12: u32 = u32::from_le_bytes(*b"NV12");
const V4L2_PIX_FMT_H264: u32 = u32::from_le_bytes(*b"H264");

const V4L2_COLORSPACE_REC709: u32 = 3;
const V4L2_YCBCR_ENC_709: u32 = 2;
const V4L2_QUANTIZATION_LIM_RANGE: u32 = 2;

// V4L2 MPEG/H.264 encoder control IDs (from linux/v4l2-controls.h).
const V4L2_CID_MPEG_VIDEO_GOP_SIZE: u32 = 0x0099_09cb;
const V4L2_CID_MPEG_VIDEO_BITRATE_MODE: u32 = 0x0099_09ce;
const V4L2_CID_MPEG_VIDEO_BITRATE: u32 = 0x0099_09cf;
const V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME: u32 = 0x0099_09e5;
const V4L2_CID_MPEG_VIDEO_H264_I_FRAME_QP: u32 = 0x0099_0a5e;
const V4L2_CID_MPEG_VIDEO_H264_P_FRAME_QP: u32 = 0x0099_0a5f;
const V4L2_CID_MPEG_VIDEO_H264_ENTROPY_MODE: u32 = 0x0099_0a65;
const V4L2_CID_MPEG_VIDEO_H264_PROFILE: u32 = 0x0099_0a6b;
const V4L2_CID_MPEG_VIDEO_PREPEND_SPSPPS_TO_IDR: u32 = 0x0099_0a98;

const V4L2_MPEG_VIDEO_BITRATE_MODE_CBR: i32 = 1;
const V4L2_MPEG_VIDEO_H264_ENTROPY_MODE_CABAC: i32 = 1;
const V4L2_MPEG_VIDEO_H264_PROFILE_MAIN: i32 = 2;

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
struct V4l2Format {
    buf_type: u32,
    _pad: u32,
    pix: V4l2PixFormat,
    _rest: [u8; 200 - 48],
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
    m_offset: u64,
    length: u32,
    reserved2: u32,
    request_fd: i32,
    _pad1: u32,
}

const _: () = {
    assert!(std::mem::size_of::<V4l2Capability>() == 104);
    assert!(std::mem::size_of::<V4l2FmtDesc>() == 64);
    assert!(std::mem::size_of::<V4l2PixFormat>() == 48);
    assert!(std::mem::size_of::<V4l2Format>() == 208);
    assert!(std::mem::size_of::<V4l2Control>() == 8);
    assert!(std::mem::size_of::<V4l2RequestBuffers>() == 20);
    assert!(std::mem::size_of::<V4l2Buffer>() == 88);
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

/// Probe `/dev/video0`..`/dev/video15` for a V4L2 M2M stateful H.264 encoder
/// accepting `NV12` on OUTPUT and producing `H264` on CAPTURE.
pub fn probe_encoder() -> Option<PathBuf> {
    if std::env::var("GLIFF_V4L2").ok().as_deref() == Some("0") {
        return None;
    }
    for i in 0..16 {
        let path = PathBuf::from(format!("/dev/video{i}"));
        if !path.exists() {
            continue;
        }
        let Ok(file) = OpenOptions::new().read(true).write(true).open(&path) else {
            continue;
        };
        let fd = file.as_raw_fd();
        let mut cap: V4l2Capability = zeroed();
        if ioctl_val(fd, VIDIOC_QUERYCAP, &mut cap).is_err() {
            continue;
        }
        let caps = if cap.capabilities & V4L2_CAP_DEVICE_CAPS != 0 {
            cap.device_caps
        } else {
            cap.capabilities
        };
        if caps & (V4L2_CAP_VIDEO_M2M | V4L2_CAP_STREAMING)
            != (V4L2_CAP_VIDEO_M2M | V4L2_CAP_STREAMING)
        {
            continue;
        }
        if has_format(fd, V4L2_BUF_TYPE_VIDEO_OUTPUT, V4L2_PIX_FMT_NV12)
            && has_format(fd, V4L2_BUF_TYPE_VIDEO_CAPTURE, V4L2_PIX_FMT_H264)
        {
            let card = CStr::from_bytes_until_nul(&cap.card)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            tracing::info!(device = %path.display(), %card, "found V4L2 M2M H.264 encoder");
            return Some(path);
        }
    }
    None
}

struct MmapBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `V4l2Encoder` owns its mmapped V4L2 buffers exclusively and is only
// accessed from one thread at a time via `&mut self`.
unsafe impl Send for MmapBuf {}

impl Drop for MmapBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` came directly from `libc::mmap`.
            unsafe {
                libc::munmap(self.ptr.cast(), self.len);
            }
        }
    }
}

pub struct V4l2Encoder {
    file: std::fs::File,
    src_width: u32,
    src_height: u32,
    width: u32,
    height: u32,
    stride: u32,
    bitrate: u32,
    framerate: u32,
    out_bufs: Vec<MmapBuf>,
    cap_bufs: Vec<MmapBuf>,
    frame_idx: u64,
    streaming: bool,
}

impl V4l2Encoder {
    pub const MAX_SIZE: (u32, u32) = (1920, 1080);

    pub fn new(
        device: &Path,
        width: u32,
        height: u32,
        bitrate: u32,
        framerate: u32,
    ) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(device)
            .with_context(|| format!("open V4L2 encoder {}", device.display()))?;
        let fd = file.as_raw_fd();

        // 1. Configure OUTPUT (NV12 input, BT.709 limited range).
        let mut out_fmt: V4l2Format = zeroed();
        out_fmt.buf_type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        out_fmt.pix.width = width;
        out_fmt.pix.height = height;
        out_fmt.pix.pixelformat = V4L2_PIX_FMT_NV12;
        out_fmt.pix.field = V4L2_FIELD_NONE;
        out_fmt.pix.colorspace = V4L2_COLORSPACE_REC709;
        out_fmt.pix.ycbcr_enc = V4L2_YCBCR_ENC_709;
        out_fmt.pix.quantization = V4L2_QUANTIZATION_LIM_RANGE;
        ioctl_val(fd, VIDIOC_S_FMT, &mut out_fmt).context("V4L2 S_FMT OUTPUT NV12")?;

        let actual_w = out_fmt.pix.width;
        let actual_h = out_fmt.pix.height;
        let stride = out_fmt.pix.bytesperline.max(actual_w);

        // 2. Configure CAPTURE (H264 bitstream output).
        let mut cap_fmt: V4l2Format = zeroed();
        cap_fmt.buf_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        cap_fmt.pix.width = actual_w;
        cap_fmt.pix.height = actual_h;
        cap_fmt.pix.pixelformat = V4L2_PIX_FMT_H264;
        cap_fmt.pix.field = V4L2_FIELD_NONE;
        cap_fmt.pix.sizeimage =
            ((actual_w as usize * actual_h as usize).max(2 * 1024 * 1024)) as u32;
        ioctl_val(fd, VIDIOC_S_FMT, &mut cap_fmt).context("V4L2 S_FMT CAPTURE H264")?;

        // 3. Configure H.264 controls (best-effort; some drivers omit optional controls).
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
        apply_rate_controls(fd, width, height, bitrate, framerate);
        set_ctrl(V4L2_CID_MPEG_VIDEO_GOP_SIZE, 120);

        // 4. Request and mmap buffers on OUTPUT and CAPTURE.
        let out_bufs = req_and_mmap(fd, V4L2_BUF_TYPE_VIDEO_OUTPUT, 2)?;
        let cap_bufs = req_and_mmap(fd, V4L2_BUF_TYPE_VIDEO_CAPTURE, 2)?;

        // 5. Start streaming on both queues.
        let mut out_type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        ioctl_val(fd, VIDIOC_STREAMON, &mut out_type).context("V4L2 STREAMON OUTPUT")?;
        let mut cap_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if let Err(e) = ioctl_val(fd, VIDIOC_STREAMON, &mut cap_type) {
            let _ = ioctl_val(fd, VIDIOC_STREAMOFF, &mut out_type);
            return Err(e).context("V4L2 STREAMON CAPTURE");
        }

        tracing::info!(
            device = %device.display(),
            width = actual_w,
            height = actual_h,
            stride,
            bitrate,
            framerate,
            "V4L2 M2M H.264 encoder started"
        );

        Ok(Self {
            file,
            src_width: width,
            src_height: height,
            width: actual_w,
            height: actual_h,
            stride,
            bitrate,
            framerate,
            out_bufs,
            cap_bufs,
            frame_idx: 0,
            streaming: true,
        })
    }

    pub fn set_rate(&mut self, bitrate: u32, framerate: u32) {
        if self.bitrate == bitrate && self.framerate == framerate {
            return;
        }
        self.bitrate = bitrate;
        self.framerate = framerate;
        apply_rate_controls(
            self.file.as_raw_fd(),
            self.src_width,
            self.src_height,
            bitrate,
            framerate,
        );
    }

    pub fn encode_bgra(&mut self, bgra: &[u8], force_keyframe: bool) -> Result<EncodedFrame> {
        let fd = self.file.as_raw_fd();
        let idx = (self.frame_idx as usize) % self.out_bufs.len();
        let cap_idx = (self.frame_idx as usize) % self.cap_bufs.len();

        if force_keyframe && self.frame_idx > 0 {
            let mut ctrl = V4l2Control {
                id: V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME,
                value: 1,
            };
            let _ = ioctl_val(fd, VIDIOC_S_CTRL, &mut ctrl);
        }

        // Convert BGRA -> NV12 directly into the mmapped OUTPUT buffer.
        // Note: V4L2 drivers may round `height` up to a 16px multiple (e.g. 1080 -> 1088).
        let src_w = self.src_width as usize;
        let src_h = self.src_height as usize;
        let w = self.width as usize;
        let h = self.height as usize;
        let stride = self.stride as usize;
        let needed = stride * h + stride * (h / 2);
        if self.out_bufs[idx].len < needed {
            bail!(
                "V4L2 OUTPUT buffer too small ({} < {needed})",
                self.out_bufs[idx].len
            );
        }
        // SAFETY: buffer `idx` is not currently queued in the kernel and is
        // valid for `self.out_bufs[idx].len` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.out_bufs[idx].ptr, needed) };
        bgra_to_nv12(bgra, src_w, src_h, w, h, stride, dst);

        // Queue OUTPUT buffer.
        let mut out_buf: V4l2Buffer = zeroed();
        out_buf.index = idx as u32;
        out_buf.buf_type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        out_buf.memory = V4L2_MEMORY_MMAP;
        out_buf.bytesused = needed as u32;
        out_buf.timestamp_usec = (self.frame_idx * 16_666) as i64;
        ioctl_val(fd, VIDIOC_QBUF, &mut out_buf).context("V4L2 QBUF OUTPUT")?;

        // Queue CAPTURE buffer.
        let mut cap_buf: V4l2Buffer = zeroed();
        cap_buf.index = cap_idx as u32;
        cap_buf.buf_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        cap_buf.memory = V4L2_MEMORY_MMAP;
        ioctl_val(fd, VIDIOC_QBUF, &mut cap_buf).context("V4L2 QBUF CAPTURE")?;

        // Dequeue OUTPUT and CAPTURE.
        let mut dq_out: V4l2Buffer = zeroed();
        dq_out.buf_type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        dq_out.memory = V4L2_MEMORY_MMAP;
        ioctl_val(fd, VIDIOC_DQBUF, &mut dq_out).context("V4L2 DQBUF OUTPUT")?;

        let mut dq_cap: V4l2Buffer = zeroed();
        dq_cap.buf_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        dq_cap.memory = V4L2_MEMORY_MMAP;
        ioctl_val(fd, VIDIOC_DQBUF, &mut dq_cap).context("V4L2 DQBUF CAPTURE")?;

        let cidx = dq_cap.index as usize;
        let used = (dq_cap.bytesused as usize).min(self.cap_bufs[cidx].len);
        // SAFETY: `cidx` was just dequeued from the kernel and `used <= len`.
        let coded = unsafe { std::slice::from_raw_parts(self.cap_bufs[cidx].ptr, used) };
        let main = coded.to_vec();
        let keyframe = (dq_cap.flags & V4L2_BUF_FLAG_KEYFRAME) != 0 || self.frame_idx == 0;
        self.frame_idx += 1;

        Ok(EncodedFrame {
            main,
            aux: None,
            keyframe,
        })
    }
}

impl Drop for V4l2Encoder {
    fn drop(&mut self) {
        if self.streaming {
            let fd = self.file.as_raw_fd();
            let mut out_type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
            let mut cap_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            let _ = ioctl_val(fd, VIDIOC_STREAMOFF, &mut out_type);
            let _ = ioctl_val(fd, VIDIOC_STREAMOFF, &mut cap_type);
            self.streaming = false;
        }
    }
}

fn req_and_mmap(fd: RawFd, buf_type: u32, count: u32) -> Result<Vec<MmapBuf>> {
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
        let mut q: V4l2Buffer = zeroed();
        q.index = i;
        q.buf_type = buf_type;
        q.memory = V4L2_MEMORY_MMAP;
        ioctl_val(fd, VIDIOC_QUERYBUF, &mut q).context("V4L2 QUERYBUF")?;
        // SAFETY: `q.length` and `q.m_offset` were populated by `VIDIOC_QUERYBUF`.
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                q.length as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                q.m_offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error()).context("V4L2 mmap buffer");
        }
        bufs.push(MmapBuf {
            ptr: ptr.cast(),
            len: q.length as usize,
        });
    }
    Ok(bufs)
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

/// Fast row-parallel BGRA/BGRX -> NV12 (BT.709 limited range) conversion.
/// Clamps to `src_w x src_h` when the V4L2 driver pads `dst_w x dst_h` to 16px macroblocks.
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
    let src_stride = src_w * 4;
    let copy_w = src_w.min(dst_w);
    let copy_h = src_h.min(dst_h);

    // Luma plane: parallelized per row (clamping padded bottom rows to last valid row).
    y_plane
        .par_chunks_mut(stride)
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
        .par_chunks_mut(stride)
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

    #[test]
    fn bgra_to_nv12_uses_bt709_limited_range() {
        // Pure primary colors (solid 2x2 blocks so box average equals each pixel).
        let cases: &[([u8; 4], (u8, u8, u8))] = &[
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
}
