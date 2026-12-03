//! Zero-copy EGL/GLES2 dmabuf -> NV12 converter for V4L2 M2M encoders.
//!
//! Dynamically loads `libgbm.so.1`, `libEGL.so.1`, and `libGLESv2.so.2` at
//! runtime so builds have no extra link-time dependencies and systems without
//! a GLES GPU fall back cleanly to the CPU converter in `v4l2.rs`.
//!
//! Each V4L2 OUTPUT buffer is exported as a dmabuf (`VIDIOC_EXPBUF`) and
//! imported into two `EGLImage` FBO targets: `DRM_FORMAT_R8` (luma Y plane)
//! and `DRM_FORMAT_GR88` (interleaved chroma UV plane). Each captured Wayland
//! dmabuf is imported as an `EGLImage` texture (cached per capture ring slot)
//! and converted + scaled + oriented in two GPU passes directly into the V4L2
//! encoder's DMA memory.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::Path;
use std::ptr;

use anyhow::{bail, Context, Result};
use hypr_capture::DmabufInfo;

type EglDisplay = *mut c_void;
type EglConfig = *mut c_void;
type EglContext = *mut c_void;
type EglSurface = *mut c_void;
type EglImage = *mut c_void;
type EglInt = i32;
type EglEnum = u32;
type EglBoolean = u32;
type GlEnum = u32;
type GlUint = u32;
type GlInt = i32;
type GlSizei = i32;
type GlFloat = f32;
type GlBoolean = u8;

const EGL_NO_DISPLAY: EglDisplay = ptr::null_mut();
const EGL_NO_CONTEXT: EglContext = ptr::null_mut();
const EGL_NO_SURFACE: EglSurface = ptr::null_mut();
const EGL_NO_IMAGE: EglImage = ptr::null_mut();

const EGL_NONE: EglInt = 0x3038;
const EGL_RENDERABLE_TYPE: EglInt = 0x3040;
const EGL_OPENGL_ES2_BIT: EglInt = 0x0004;
const EGL_CONTEXT_CLIENT_VERSION: EglInt = 0x3098;
const EGL_OPENGL_ES_API: EglEnum = 0x30A0;
const EGL_EXTENSIONS: EglInt = 0x3055;
const EGL_PLATFORM_GBM_KHR: EglEnum = 0x31D7;

const EGL_WIDTH: EglInt = 0x3057;
const EGL_HEIGHT: EglInt = 0x3056;
const EGL_LINUX_DMA_BUF_EXT: EglEnum = 0x3270;
const EGL_LINUX_DRM_FOURCC_EXT: EglInt = 0x3271;
const EGL_DMA_BUF_PLANE0_FD_EXT: EglInt = 0x3272;
const EGL_DMA_BUF_PLANE0_OFFSET_EXT: EglInt = 0x3273;
const EGL_DMA_BUF_PLANE0_PITCH_EXT: EglInt = 0x3274;
const EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT: EglInt = 0x3443;
const EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT: EglInt = 0x3444;

const DRM_FORMAT_R8: u32 = u32::from_le_bytes(*b"R8  ");
const DRM_FORMAT_GR88: u32 = u32::from_le_bytes(*b"GR88");
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

const GL_TEXTURE_2D: GlEnum = 0x0DE1;
const GL_TEXTURE0: GlEnum = 0x84C0;
const GL_TEXTURE_MAG_FILTER: GlEnum = 0x2800;
const GL_TEXTURE_MIN_FILTER: GlEnum = 0x2801;
const GL_TEXTURE_WRAP_S: GlEnum = 0x2802;
const GL_TEXTURE_WRAP_T: GlEnum = 0x2803;
const GL_LINEAR: GlInt = 0x2601;
const GL_CLAMP_TO_EDGE: GlInt = 0x812F;
const GL_FRAMEBUFFER: GlEnum = 0x8D40;
const GL_COLOR_ATTACHMENT0: GlEnum = 0x8CE0;
const GL_FRAMEBUFFER_COMPLETE: GlEnum = 0x8CD5;
const GL_VERTEX_SHADER: GlEnum = 0x8B31;
const GL_FRAGMENT_SHADER: GlEnum = 0x8B30;
const GL_COMPILE_STATUS: GlEnum = 0x8B81;
const GL_LINK_STATUS: GlEnum = 0x8B82;
const GL_FLOAT: GlEnum = 0x1406;
const GL_TRIANGLE_STRIP: GlEnum = 0x0005;

const VERT_SRC: &CStr = c"
attribute vec2 a_pos;
attribute vec2 a_uv;
#ifdef GL_FRAGMENT_PRECISION_HIGH
varying highp vec2 v_uv;
#else
varying mediump vec2 v_uv;
#endif
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
";

// BT.709 limited range (matching `gliff-sw/src/convert.rs` and `v4l2.rs`):
//   Y = 16/255 + (219/255) * (0.2126 R + 0.7152 G + 0.0722 B)
//   U = 128/255 + (224/255) * (-0.114572 R - 0.385428 G + 0.5 B)
//   V = 128/255 + (224/255) * (0.5 R - 0.454153 G - 0.045847 B)
const FRAG_Y_SRC: &CStr = c"
precision mediump float;
uniform sampler2D u_tex;
#ifdef GL_FRAGMENT_PRECISION_HIGH
varying highp vec2 v_uv;
#else
varying mediump vec2 v_uv;
#endif
void main() {
    vec3 rgb = texture2D(u_tex, v_uv).rgb;
    float y = 0.0627451 + dot(rgb, vec3(0.1825859, 0.6142306, 0.0620071));
    gl_FragColor = vec4(y, 0.0, 0.0, 1.0);
}
";

const FRAG_UV_SRC: &CStr = c"
precision mediump float;
uniform sampler2D u_tex;
#ifdef GL_FRAGMENT_PRECISION_HIGH
varying highp vec2 v_uv;
#else
varying mediump vec2 v_uv;
#endif
void main() {
    vec3 rgb = texture2D(u_tex, v_uv).rgb;
    float u = 0.5019608 + dot(rgb, vec3(-0.1006437, -0.3385720, 0.4392157));
    float v = 0.5019608 + dot(rgb, vec3(0.4392157, -0.3989422, -0.0402735));
    gl_FragColor = vec4(u, v, 0.0, 1.0);
}
";

struct DynLib(*mut c_void);

impl DynLib {
    fn open(names: &[&CStr]) -> Result<Self> {
        for name in names {
            // SAFETY: `name` is a valid NUL-terminated C string.
            let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Self(handle));
            }
        }
        bail!("dlopen failed for {:?}", names);
    }

    unsafe fn sym<T: Copy>(&self, name: &CStr) -> Result<T> {
        // SAFETY: `self.0` is a valid dlopen handle and `name` is NUL-terminated.
        let ptr = unsafe { libc::dlsym(self.0, name.as_ptr()) };
        if ptr.is_null() {
            bail!("missing symbol {}", name.to_string_lossy());
        }
        // SAFETY: Caller guarantees `T` matches the C function pointer signature.
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` came from `dlopen` and all objects using it are dropped first.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }
}

struct Api {
    // Libraries must outlive all EGL/GBM/GL calls, so they are dropped last
    // (handled explicitly in `EglNv12Converter::drop`).
    _gbm: DynLib,
    _egl: DynLib,
    _gles: DynLib,

    gbm_create_device: unsafe extern "C" fn(c_int) -> *mut c_void,
    gbm_device_destroy: unsafe extern "C" fn(*mut c_void),

    egl_get_proc_address: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    egl_get_display: unsafe extern "C" fn(*mut c_void) -> EglDisplay,
    egl_get_platform_display:
        Option<unsafe extern "C" fn(EglEnum, *mut c_void, *const EglInt) -> EglDisplay>,
    egl_initialize: unsafe extern "C" fn(EglDisplay, *mut EglInt, *mut EglInt) -> EglBoolean,
    egl_terminate: unsafe extern "C" fn(EglDisplay) -> EglBoolean,
    egl_bind_api: unsafe extern "C" fn(EglEnum) -> EglBoolean,
    egl_choose_config: unsafe extern "C" fn(
        EglDisplay,
        *const EglInt,
        *mut EglConfig,
        EglInt,
        *mut EglInt,
    ) -> EglBoolean,
    egl_create_context:
        unsafe extern "C" fn(EglDisplay, EglConfig, EglContext, *const EglInt) -> EglContext,
    egl_destroy_context: unsafe extern "C" fn(EglDisplay, EglContext) -> EglBoolean,
    egl_make_current:
        unsafe extern "C" fn(EglDisplay, EglSurface, EglSurface, EglContext) -> EglBoolean,
    egl_get_current_context: unsafe extern "C" fn() -> EglContext,
    egl_query_string: unsafe extern "C" fn(EglDisplay, EglInt) -> *const c_char,
    egl_get_error: unsafe extern "C" fn() -> EglInt,
    egl_create_image: unsafe extern "C" fn(
        EglDisplay,
        EglContext,
        EglEnum,
        *mut c_void,
        *const EglInt,
    ) -> EglImage,
    egl_destroy_image: unsafe extern "C" fn(EglDisplay, EglImage) -> EglBoolean,
    gl_egl_image_target_tex2d: unsafe extern "C" fn(GlEnum, EglImage),

    gl_create_shader: unsafe extern "C" fn(GlEnum) -> GlUint,
    gl_shader_source: unsafe extern "C" fn(GlUint, GlSizei, *const *const c_char, *const GlInt),
    gl_compile_shader: unsafe extern "C" fn(GlUint),
    gl_get_shaderiv: unsafe extern "C" fn(GlUint, GlEnum, *mut GlInt),
    gl_delete_shader: unsafe extern "C" fn(GlUint),
    gl_create_program: unsafe extern "C" fn() -> GlUint,
    gl_attach_shader: unsafe extern "C" fn(GlUint, GlUint),
    gl_bind_attrib_location: unsafe extern "C" fn(GlUint, GlUint, *const c_char),
    gl_link_program: unsafe extern "C" fn(GlUint),
    gl_get_programiv: unsafe extern "C" fn(GlUint, GlEnum, *mut GlInt),
    gl_delete_program: unsafe extern "C" fn(GlUint),
    gl_use_program: unsafe extern "C" fn(GlUint),
    gl_get_uniform_location: unsafe extern "C" fn(GlUint, *const c_char) -> GlInt,
    gl_uniform1i: unsafe extern "C" fn(GlInt, GlInt),
    gl_gen_textures: unsafe extern "C" fn(GlSizei, *mut GlUint),
    gl_delete_textures: unsafe extern "C" fn(GlSizei, *const GlUint),
    gl_bind_texture: unsafe extern "C" fn(GlEnum, GlUint),
    gl_tex_parameteri: unsafe extern "C" fn(GlEnum, GlEnum, GlInt),
    gl_active_texture: unsafe extern "C" fn(GlEnum),
    gl_gen_framebuffers: unsafe extern "C" fn(GlSizei, *mut GlUint),
    gl_delete_framebuffers: unsafe extern "C" fn(GlSizei, *const GlUint),
    gl_bind_framebuffer: unsafe extern "C" fn(GlEnum, GlUint),
    gl_framebuffer_texture2d: unsafe extern "C" fn(GlEnum, GlEnum, GlEnum, GlUint, GlInt),
    gl_check_framebuffer_status: unsafe extern "C" fn(GlEnum) -> GlEnum,
    gl_viewport: unsafe extern "C" fn(GlInt, GlInt, GlSizei, GlSizei),
    gl_vertex_attrib_pointer:
        unsafe extern "C" fn(GlUint, GlInt, GlEnum, GlBoolean, GlSizei, *const c_void),
    gl_enable_vertex_attrib_array: unsafe extern "C" fn(GlUint),
    gl_draw_arrays: unsafe extern "C" fn(GlEnum, GlInt, GlSizei),
    gl_finish: unsafe extern "C" fn(),
}

impl Api {
    fn load() -> Result<Self> {
        let gbm = DynLib::open(&[c"libgbm.so.1", c"libgbm.so"])?;
        let egl = DynLib::open(&[c"libEGL.so.1", c"libEGL.so"])?;
        let gles = DynLib::open(&[c"libGLESv2.so.2", c"libGLESv2.so"])?;

        // SAFETY: Every symbol name matches the standard GBM/EGL/GLES2 C ABI.
        unsafe {
            let egl_get_proc_address: unsafe extern "C" fn(*const c_char) -> *mut c_void =
                egl.sym(c"eglGetProcAddress")?;

            let get_ext = |name: &CStr| -> Result<*mut c_void> {
                let p = egl_get_proc_address(name.as_ptr());
                if p.is_null() {
                    bail!("missing EGL/GLES extension proc {}", name.to_string_lossy());
                }
                Ok(p)
            };

            let plat_ptr = egl_get_proc_address(c"eglGetPlatformDisplayEXT".as_ptr());
            let egl_get_platform_display = if plat_ptr.is_null() {
                None
            } else {
                Some(std::mem::transmute_copy(&plat_ptr))
            };
            let create_img_ptr = get_ext(c"eglCreateImageKHR")?;
            let destroy_img_ptr = get_ext(c"eglDestroyImageKHR")?;
            let tex2d_ptr = get_ext(c"glEGLImageTargetTexture2DOES")?;

            Ok(Self {
                gbm_create_device: gbm.sym(c"gbm_create_device")?,
                gbm_device_destroy: gbm.sym(c"gbm_device_destroy")?,
                egl_get_proc_address,
                egl_get_display: egl.sym(c"eglGetDisplay")?,
                egl_get_platform_display,
                egl_initialize: egl.sym(c"eglInitialize")?,
                egl_terminate: egl.sym(c"eglTerminate")?,
                egl_bind_api: egl.sym(c"eglBindAPI")?,
                egl_choose_config: egl.sym(c"eglChooseConfig")?,
                egl_create_context: egl.sym(c"eglCreateContext")?,
                egl_destroy_context: egl.sym(c"eglDestroyContext")?,
                egl_make_current: egl.sym(c"eglMakeCurrent")?,
                egl_get_current_context: egl.sym(c"eglGetCurrentContext")?,
                egl_query_string: egl.sym(c"eglQueryString")?,
                egl_get_error: egl.sym(c"eglGetError")?,
                egl_create_image: std::mem::transmute_copy(&create_img_ptr),
                egl_destroy_image: std::mem::transmute_copy(&destroy_img_ptr),
                gl_egl_image_target_tex2d: std::mem::transmute_copy(&tex2d_ptr),
                gl_create_shader: gles.sym(c"glCreateShader")?,
                gl_shader_source: gles.sym(c"glShaderSource")?,
                gl_compile_shader: gles.sym(c"glCompileShader")?,
                gl_get_shaderiv: gles.sym(c"glGetShaderiv")?,
                gl_delete_shader: gles.sym(c"glDeleteShader")?,
                gl_create_program: gles.sym(c"glCreateProgram")?,
                gl_attach_shader: gles.sym(c"glAttachShader")?,
                gl_bind_attrib_location: gles.sym(c"glBindAttribLocation")?,
                gl_link_program: gles.sym(c"glLinkProgram")?,
                gl_get_programiv: gles.sym(c"glGetProgramiv")?,
                gl_delete_program: gles.sym(c"glDeleteProgram")?,
                gl_use_program: gles.sym(c"glUseProgram")?,
                gl_get_uniform_location: gles.sym(c"glGetUniformLocation")?,
                gl_uniform1i: gles.sym(c"glUniform1i")?,
                gl_gen_textures: gles.sym(c"glGenTextures")?,
                gl_delete_textures: gles.sym(c"glDeleteTextures")?,
                gl_bind_texture: gles.sym(c"glBindTexture")?,
                gl_tex_parameteri: gles.sym(c"glTexParameteri")?,
                gl_active_texture: gles.sym(c"glActiveTexture")?,
                gl_gen_framebuffers: gles.sym(c"glGenFramebuffers")?,
                gl_delete_framebuffers: gles.sym(c"glDeleteFramebuffers")?,
                gl_bind_framebuffer: gles.sym(c"glBindFramebuffer")?,
                gl_framebuffer_texture2d: gles.sym(c"glFramebufferTexture2D")?,
                gl_check_framebuffer_status: gles.sym(c"glCheckFramebufferStatus")?,
                gl_viewport: gles.sym(c"glViewport")?,
                gl_vertex_attrib_pointer: gles.sym(c"glVertexAttribPointer")?,
                gl_enable_vertex_attrib_array: gles.sym(c"glEnableVertexAttribArray")?,
                gl_draw_arrays: gles.sym(c"glDrawArrays")?,
                gl_finish: gles.sym(c"glFinish")?,
                _gbm: gbm,
                _egl: egl,
                _gles: gles,
            })
        }
    }
}

/// Exported V4L2 OUTPUT dmabuf layout for one NV12 buffer (single-plane `NV12`
/// or 2-plane `NV12M`).
pub struct Nv12DmabufTarget {
    pub y_fd: OwnedFd,
    pub y_offset: u32,
    pub y_stride: u32,
    /// `Some(fd)` for 2-plane `NV12M`; `None` when UV lives in `y_fd`.
    pub uv_fd: Option<OwnedFd>,
    pub uv_offset: u32,
    pub uv_stride: u32,
}

struct OutputTarget {
    _y_dmabuf: OwnedFd,
    _uv_dmabuf: Option<OwnedFd>,
    y_img: EglImage,
    uv_img: EglImage,
    y_tex: GlUint,
    uv_tex: GlUint,
    y_fbo: GlUint,
    uv_fbo: GlUint,
}

struct CachedSrc {
    img: EglImage,
    tex: GlUint,
}

/// GPU-accelerated dmabuf -> NV12 converter backed by EGL + GLES2 on a DRM
/// render node.
pub struct EglNv12Converter {
    _render_file: File,
    gbm_dev: *mut c_void,
    dpy: EglDisplay,
    ctx: EglContext,
    has_modifiers: bool,
    width: u32,
    height: u32,
    prog_y: GlUint,
    prog_uv: GlUint,
    targets: Vec<OutputTarget>,
    src_cache: HashMap<u64, CachedSrc>,
    api: Api,
}

// SAFETY: `EglNv12Converter` is owned exclusively by `V4l2Encoder` and accessed
// from a single thread via `&mut self`.
unsafe impl Send for EglNv12Converter {}

impl EglNv12Converter {
    /// Initialise EGL/GLES2 on `render_node` and bind each exported V4L2 OUTPUT
    /// dmabuf as a pair of `(Y, UV)` FBO targets.
    pub fn new(
        render_node: &Path,
        width: u32,
        height: u32,
        v4l2_targets: Vec<Nv12DmabufTarget>,
    ) -> Result<Self> {
        if v4l2_targets.is_empty() {
            bail!("no V4L2 dmabufs to bind");
        }
        let api = Api::load().context("load GBM/EGL/GLES2 libraries")?;
        let render_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(render_node)
            .with_context(|| format!("open render node {}", render_node.display()))?;

        // SAFETY: `render_file` is an open DRM render node fd.
        let gbm_dev = unsafe { (api.gbm_create_device)(render_file.as_raw_fd()) };
        if gbm_dev.is_null() {
            bail!("gbm_create_device failed on {}", render_node.display());
        }

        // SAFETY: `gbm_dev` is valid for the lifetime of `dpy`.
        let dpy = unsafe {
            match api.egl_get_platform_display {
                Some(f) => f(EGL_PLATFORM_GBM_KHR, gbm_dev, ptr::null()),
                None => (api.egl_get_display)(gbm_dev),
            }
        };
        if dpy == EGL_NO_DISPLAY {
            // SAFETY: `gbm_dev` was created above and is no longer referenced.
            unsafe { (api.gbm_device_destroy)(gbm_dev) };
            bail!("eglGetDisplay failed");
        }

        let mut major = 0;
        let mut minor = 0;
        // SAFETY: `dpy` is a valid EGLDisplay.
        if unsafe { (api.egl_initialize)(dpy, &mut major, &mut minor) } == 0 {
            // SAFETY: `gbm_dev` was created above.
            unsafe { (api.gbm_device_destroy)(gbm_dev) };
            bail!("eglInitialize failed");
        }

        let cleanup_dpy = |dpy: EglDisplay, gbm_dev: *mut c_void, api: &Api| {
            // SAFETY: `dpy` and `gbm_dev` are valid and no context is active.
            unsafe {
                (api.egl_terminate)(dpy);
                (api.gbm_device_destroy)(gbm_dev);
            }
        };

        // SAFETY: `dpy` is initialised.
        let exts_ptr = unsafe { (api.egl_query_string)(dpy, EGL_EXTENSIONS) };
        let exts = if exts_ptr.is_null() {
            ""
        } else {
            // SAFETY: `eglQueryString` returns a NUL-terminated static string.
            unsafe { CStr::from_ptr(exts_ptr) }
                .to_str()
                .unwrap_or_default()
        };
        if !exts.contains("EGL_EXT_image_dma_buf_import")
            || !exts.contains("EGL_KHR_surfaceless_context")
        {
            cleanup_dpy(dpy, gbm_dev, &api);
            bail!("EGL missing dmabuf import or surfaceless context extensions");
        }
        let has_modifiers = exts.contains("EGL_EXT_image_dma_buf_import_modifiers");

        // SAFETY: Selecting OpenGL ES API and choosing a minimal ES2 config.
        let ctx = unsafe {
            (api.egl_bind_api)(EGL_OPENGL_ES_API);
            let cfg_attrs = [EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT, EGL_NONE];
            let mut cfg: EglConfig = ptr::null_mut();
            let mut ncfg: EglInt = 0;
            if (api.egl_choose_config)(dpy, cfg_attrs.as_ptr(), &mut cfg, 1, &mut ncfg) == 0
                || ncfg == 0
            {
                cleanup_dpy(dpy, gbm_dev, &api);
                bail!("eglChooseConfig failed");
            }
            let ctx_attrs = [EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE];
            let ctx = (api.egl_create_context)(dpy, cfg, EGL_NO_CONTEXT, ctx_attrs.as_ptr());
            if ctx == EGL_NO_CONTEXT {
                let err = (api.egl_get_error)();
                cleanup_dpy(dpy, gbm_dev, &api);
                bail!("eglCreateContext failed (0x{err:x})");
            }
            if (api.egl_make_current)(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx) == 0 {
                let err = (api.egl_get_error)();
                (api.egl_destroy_context)(dpy, ctx);
                cleanup_dpy(dpy, gbm_dev, &api);
                bail!("eglMakeCurrent failed (0x{err:x})");
            }
            ctx
        };

        let mut conv = Self {
            _render_file: render_file,
            gbm_dev,
            dpy,
            ctx,
            has_modifiers,
            width,
            height,
            prog_y: 0,
            prog_uv: 0,
            targets: Vec::with_capacity(v4l2_targets.len()),
            src_cache: HashMap::new(),
            api,
        };

        conv.prog_y = conv.build_program(VERT_SRC, FRAG_Y_SRC)?;
        conv.prog_uv = conv.build_program(VERT_SRC, FRAG_UV_SRC)?;

        for t in v4l2_targets {
            let target = conv.bind_nv12_target(t, width, height)?;
            conv.targets.push(target);
        }

        let _ = conv.api.egl_get_proc_address;
        tracing::info!(
            render_node = %render_node.display(),
            width,
            height,
            buffers = conv.targets.len(),
            "V4L2 zero-copy EGL/GLES2 NV12 converter ready"
        );
        Ok(conv)
    }

    fn build_program(&self, vert: &CStr, frag: &CStr) -> Result<GlUint> {
        let compile = |kind: GlEnum, src: &CStr| -> Result<GlUint> {
            // SAFETY: EGL context is current; `src` is NUL-terminated.
            unsafe {
                let s = (self.api.gl_create_shader)(kind);
                let ptr = src.as_ptr();
                (self.api.gl_shader_source)(s, 1, &ptr, ptr::null());
                (self.api.gl_compile_shader)(s);
                let mut ok: GlInt = 0;
                (self.api.gl_get_shaderiv)(s, GL_COMPILE_STATUS, &mut ok);
                if ok == 0 {
                    (self.api.gl_delete_shader)(s);
                    bail!("GLES2 shader compilation failed");
                }
                Ok(s)
            }
        };

        let vs = compile(GL_VERTEX_SHADER, vert)?;
        let fs = match compile(GL_FRAGMENT_SHADER, frag) {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: `vs` is a valid shader handle.
                unsafe { (self.api.gl_delete_shader)(vs) };
                return Err(e);
            }
        };

        // SAFETY: EGL context is current; `vs` and `fs` are compiled shaders.
        unsafe {
            let p = (self.api.gl_create_program)();
            (self.api.gl_attach_shader)(p, vs);
            (self.api.gl_attach_shader)(p, fs);
            (self.api.gl_bind_attrib_location)(p, 0, c"a_pos".as_ptr());
            (self.api.gl_bind_attrib_location)(p, 1, c"a_uv".as_ptr());
            (self.api.gl_link_program)(p);
            (self.api.gl_delete_shader)(vs);
            (self.api.gl_delete_shader)(fs);
            let mut ok: GlInt = 0;
            (self.api.gl_get_programiv)(p, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                (self.api.gl_delete_program)(p);
                bail!("GLES2 program link failed");
            }
            (self.api.gl_use_program)(p);
            let loc = (self.api.gl_get_uniform_location)(p, c"u_tex".as_ptr());
            if loc >= 0 {
                (self.api.gl_uniform1i)(loc, 0);
            }
            Ok(p)
        }
    }

    fn bind_nv12_target(
        &self,
        t: Nv12DmabufTarget,
        width: u32,
        height: u32,
    ) -> Result<OutputTarget> {
        let y_fd = t.y_fd.as_raw_fd();
        let uv_fd = t.uv_fd.as_ref().map_or(y_fd, AsRawFd::as_raw_fd);
        let y_attrs = [
            EGL_WIDTH,
            width as EglInt,
            EGL_HEIGHT,
            height as EglInt,
            EGL_LINUX_DRM_FOURCC_EXT,
            DRM_FORMAT_R8 as EglInt,
            EGL_DMA_BUF_PLANE0_FD_EXT,
            y_fd,
            EGL_DMA_BUF_PLANE0_OFFSET_EXT,
            t.y_offset as EglInt,
            EGL_DMA_BUF_PLANE0_PITCH_EXT,
            t.y_stride as EglInt,
            EGL_NONE,
        ];
        let uv_attrs = [
            EGL_WIDTH,
            (width / 2) as EglInt,
            EGL_HEIGHT,
            (height / 2) as EglInt,
            EGL_LINUX_DRM_FOURCC_EXT,
            DRM_FORMAT_GR88 as EglInt,
            EGL_DMA_BUF_PLANE0_FD_EXT,
            uv_fd,
            EGL_DMA_BUF_PLANE0_OFFSET_EXT,
            t.uv_offset as EglInt,
            EGL_DMA_BUF_PLANE0_PITCH_EXT,
            t.uv_stride as EglInt,
            EGL_NONE,
        ];

        // SAFETY: EGL context is current and `fd` is a valid exported V4L2 dmabuf.
        unsafe {
            let y_img = (self.api.egl_create_image)(
                self.dpy,
                EGL_NO_CONTEXT,
                EGL_LINUX_DMA_BUF_EXT,
                ptr::null_mut(),
                y_attrs.as_ptr(),
            );
            if y_img == EGL_NO_IMAGE {
                let err = (self.api.egl_get_error)();
                bail!("eglCreateImageKHR for V4L2 Y plane failed (0x{err:x})");
            }
            let uv_img = (self.api.egl_create_image)(
                self.dpy,
                EGL_NO_CONTEXT,
                EGL_LINUX_DMA_BUF_EXT,
                ptr::null_mut(),
                uv_attrs.as_ptr(),
            );
            if uv_img == EGL_NO_IMAGE {
                let err = (self.api.egl_get_error)();
                (self.api.egl_destroy_image)(self.dpy, y_img);
                bail!("eglCreateImageKHR for V4L2 UV plane failed (0x{err:x})");
            }

            let mut tex = [0u32; 2];
            let mut fbo = [0u32; 2];
            (self.api.gl_gen_textures)(2, tex.as_mut_ptr());
            (self.api.gl_gen_framebuffers)(2, fbo.as_mut_ptr());

            (self.api.gl_bind_texture)(GL_TEXTURE_2D, tex[0]);
            (self.api.gl_egl_image_target_tex2d)(GL_TEXTURE_2D, y_img);
            (self.api.gl_bind_framebuffer)(GL_FRAMEBUFFER, fbo[0]);
            (self.api.gl_framebuffer_texture2d)(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                tex[0],
                0,
            );
            let st_y = (self.api.gl_check_framebuffer_status)(GL_FRAMEBUFFER);

            (self.api.gl_bind_texture)(GL_TEXTURE_2D, tex[1]);
            (self.api.gl_egl_image_target_tex2d)(GL_TEXTURE_2D, uv_img);
            (self.api.gl_bind_framebuffer)(GL_FRAMEBUFFER, fbo[1]);
            (self.api.gl_framebuffer_texture2d)(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                tex[1],
                0,
            );
            let st_uv = (self.api.gl_check_framebuffer_status)(GL_FRAMEBUFFER);
            (self.api.gl_bind_framebuffer)(GL_FRAMEBUFFER, 0);

            if st_y != GL_FRAMEBUFFER_COMPLETE || st_uv != GL_FRAMEBUFFER_COMPLETE {
                (self.api.gl_delete_framebuffers)(2, fbo.as_ptr());
                (self.api.gl_delete_textures)(2, tex.as_ptr());
                (self.api.egl_destroy_image)(self.dpy, y_img);
                (self.api.egl_destroy_image)(self.dpy, uv_img);
                bail!("NV12 FBO incomplete (Y=0x{st_y:x}, UV=0x{st_uv:x})");
            }

            Ok(OutputTarget {
                _y_dmabuf: t.y_fd,
                _uv_dmabuf: t.uv_fd,
                y_img,
                uv_img,
                y_tex: tex[0],
                uv_tex: tex[1],
                y_fbo: fbo[0],
                uv_fbo: fbo[1],
            })
        }
    }

    fn clear_src_cache(&mut self) {
        for (_, src) in self.src_cache.drain() {
            // SAFETY: EGL context is current; `src.tex` and `src.img` are valid.
            unsafe {
                (self.api.gl_delete_textures)(1, &src.tex);
                (self.api.egl_destroy_image)(self.dpy, src.img);
            }
        }
    }

    fn import_src(&mut self, buffer_key: u64, info: &DmabufInfo) -> Result<GlUint> {
        if let Some(cached) = self.src_cache.get(&buffer_key) {
            return Ok(cached.tex);
        }
        // Evict stale ring generations on resize.
        if self.src_cache.len() >= 8 {
            self.clear_src_cache();
        }
        let plane = info
            .planes
            .first()
            .context("captured dmabuf has no planes")?;
        let mut attrs = Vec::with_capacity(17);
        attrs.extend_from_slice(&[
            EGL_WIDTH,
            info.width as EglInt,
            EGL_HEIGHT,
            info.height as EglInt,
            EGL_LINUX_DRM_FOURCC_EXT,
            info.fourcc as EglInt,
            EGL_DMA_BUF_PLANE0_FD_EXT,
            info.fd.as_raw_fd(),
            EGL_DMA_BUF_PLANE0_OFFSET_EXT,
            plane.offset as EglInt,
            EGL_DMA_BUF_PLANE0_PITCH_EXT,
            plane.stride as EglInt,
        ]);
        if self.has_modifiers && info.modifier != DRM_FORMAT_MOD_INVALID {
            attrs.extend_from_slice(&[
                EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
                (info.modifier & 0xffff_ffff) as EglInt,
                EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
                (info.modifier >> 32) as EglInt,
            ]);
        }
        attrs.push(EGL_NONE);

        // SAFETY: EGL context is current and `info.fd` is a valid dmabuf fd.
        unsafe {
            let img = (self.api.egl_create_image)(
                self.dpy,
                EGL_NO_CONTEXT,
                EGL_LINUX_DMA_BUF_EXT,
                ptr::null_mut(),
                attrs.as_ptr(),
            );
            if img == EGL_NO_IMAGE {
                let err = (self.api.egl_get_error)();
                bail!(
                    "eglCreateImageKHR for source dmabuf (fourcc={:#x}, mod={:#x}) failed (0x{err:x})",
                    info.fourcc,
                    info.modifier
                );
            }
            let mut tex: GlUint = 0;
            (self.api.gl_gen_textures)(1, &mut tex);
            (self.api.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (self.api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            (self.api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            (self.api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (self.api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (self.api.gl_egl_image_target_tex2d)(GL_TEXTURE_2D, img);
            self.src_cache.insert(buffer_key, CachedSrc { img, tex });
            Ok(tex)
        }
    }

    fn ensure_current(&self) -> Result<()> {
        // SAFETY: `eglGetCurrentContext` is always safe; if another converter's
        // `Drop` unbound the thread's context (e.g. during stream reconfigure),
        // rebind `self.ctx` before issuing any GL calls.
        unsafe {
            if (self.api.egl_get_current_context)() != self.ctx
                && (self.api.egl_make_current)(self.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, self.ctx)
                    == 0
            {
                let err = (self.api.egl_get_error)();
                bail!("eglMakeCurrent failed (0x{err:x})");
            }
        }
        Ok(())
    }

    /// Convert and scale the captured dmabuf directly into V4L2 OUTPUT buffer
    /// `buf_idx`, applying the Wayland output `transform`.
    pub fn convert_dmabuf(
        &mut self,
        buf_idx: usize,
        buffer_key: u64,
        info: &DmabufInfo,
        transform: u32,
    ) -> Result<()> {
        self.ensure_current()?;
        let target = self
            .targets
            .get(buf_idx)
            .context("V4L2 EGL target index out of bounds")?;
        let (y_fbo, uv_fbo) = (target.y_fbo, target.uv_fbo);
        let src_tex = self.import_src(buffer_key, info)?;

        let pos: [GlFloat; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        let uvs = transform_uvs(transform);

        // SAFETY: EGL context is current; `src_tex`, `y_fbo`, `uv_fbo`, `prog_y`,
        // `prog_uv` are valid, and `pos`/`uvs` live through both draw calls.
        unsafe {
            (self.api.gl_active_texture)(GL_TEXTURE0);
            (self.api.gl_bind_texture)(GL_TEXTURE_2D, src_tex);
            (self.api.gl_enable_vertex_attrib_array)(0);
            (self.api.gl_enable_vertex_attrib_array)(1);
            (self.api.gl_vertex_attrib_pointer)(
                0,
                2,
                GL_FLOAT,
                0,
                0,
                pos.as_ptr().cast::<c_void>(),
            );
            (self.api.gl_vertex_attrib_pointer)(
                1,
                2,
                GL_FLOAT,
                0,
                0,
                uvs.as_ptr().cast::<c_void>(),
            );

            // Pass 1: luma Y plane (full resolution).
            (self.api.gl_bind_framebuffer)(GL_FRAMEBUFFER, y_fbo);
            (self.api.gl_viewport)(0, 0, self.width as GlSizei, self.height as GlSizei);
            (self.api.gl_use_program)(self.prog_y);
            (self.api.gl_draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);

            // Pass 2: interleaved UV plane (half resolution, hardware 2x2 bilinear).
            (self.api.gl_bind_framebuffer)(GL_FRAMEBUFFER, uv_fbo);
            (self.api.gl_viewport)(
                0,
                0,
                (self.width / 2) as GlSizei,
                (self.height / 2) as GlSizei,
            );
            (self.api.gl_use_program)(self.prog_uv);
            (self.api.gl_draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);

            (self.api.gl_bind_framebuffer)(GL_FRAMEBUFFER, 0);
            // Ensure GPU writes to the exported V4L2 dmabuf complete before QBUF.
            (self.api.gl_finish)();
        }
        Ok(())
    }
}

impl Drop for EglNv12Converter {
    fn drop(&mut self) {
        // SAFETY: All GL/EGL resources were created on `self.dpy`/`self.ctx`
        // and are destroyed before `eglTerminate`, `gbm_device_destroy`, and
        // `dlclose` (which happens when `self.api` drops after this body).
        unsafe {
            let _ = (self.api.egl_make_current)(self.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, self.ctx);
            self.clear_src_cache();
            for t in self.targets.drain(..) {
                (self.api.gl_delete_framebuffers)(1, &t.y_fbo);
                (self.api.gl_delete_framebuffers)(1, &t.uv_fbo);
                (self.api.gl_delete_textures)(1, &t.y_tex);
                (self.api.gl_delete_textures)(1, &t.uv_tex);
                (self.api.egl_destroy_image)(self.dpy, t.y_img);
                (self.api.egl_destroy_image)(self.dpy, t.uv_img);
            }
            if self.prog_y != 0 {
                (self.api.gl_delete_program)(self.prog_y);
            }
            if self.prog_uv != 0 {
                (self.api.gl_delete_program)(self.prog_uv);
            }
            let _ = (self.api.egl_make_current)(
                self.dpy,
                EGL_NO_SURFACE,
                EGL_NO_SURFACE,
                EGL_NO_CONTEXT,
            );
            (self.api.egl_destroy_context)(self.dpy, self.ctx);
            (self.api.egl_terminate)(self.dpy);
            (self.api.gbm_device_destroy)(self.gbm_dev);
        }
    }
}

/// UV coordinates for the 4 triangle-strip corners `[(0,0), (1,0), (0,1), (1,1)]`
/// under Wayland `wl_output.transform` (0..=7), matching `BgraImage::orient`.
fn transform_uvs(transform: u32) -> [GlFloat; 8] {
    let corners = [(0.0f32, 0.0f32), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
    let mut out = [0.0f32; 8];
    for (i, (ox, oy)) in corners.into_iter().enumerate() {
        let fx = if transform & 4 != 0 { 1.0 - ox } else { ox };
        let (su, sv) = match transform & 3 {
            1 => (oy, 1.0 - fx),
            2 => (1.0 - fx, 1.0 - oy),
            3 => (1.0 - oy, fx),
            _ => (fx, oy),
        };
        out[i * 2] = su;
        out[i * 2 + 1] = sv;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_uvs_identity_and_rotations() {
        // Normal (0): identity.
        assert_eq!(transform_uvs(0), [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        // 180 degrees (2): flips both axes.
        assert_eq!(transform_uvs(2), [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        // Horizontal flip (4): flips U only.
        assert_eq!(transform_uvs(4), [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    }
}
