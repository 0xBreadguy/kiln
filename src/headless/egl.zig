//! Cross-platform headless offscreen GPU context + resizable FBO host:
//! - Linux: Surfaceless Mesa / Pbuffer EGL + GLES 3.x (`EGL/egl.h`).
//! - macOS: Headless Core OpenGL 4.1 Core via `OpenGL.framework` CGL (`OpenGL/OpenGL.h`),
//!   requiring zero AppKit window server or SDL3 dependency.
//! Supports arbitrary dimensions (1080p, 4K 3840x2160) and RGBA8 or RGBA16F color targets.
const std = @import("std");
const builtin = @import("builtin");
const gl_mod = @import("../gfx/gl.zig");
const gl = gl_mod.c;

const is_macos = builtin.target.os.tag == .macos;

const egl = if (!is_macos) struct {
    const EGLBoolean = c_uint;
    const EGLint = i32;
    const EGLenum = c_uint;
    const EGLAttrib = isize;
    const EGLDisplay = ?*anyopaque;
    const EGLContext = ?*anyopaque;
    const EGLSurface = ?*anyopaque;
    const EGLConfig = ?*anyopaque;
    const EGLNativeDisplayType = ?*anyopaque;
    const EGL_PLATFORM_SURFACELESS_MESA: EGLenum = 0x31DD;
    const EGL_DEFAULT_DISPLAY: EGLNativeDisplayType = null;
    const EGL_NO_DISPLAY: EGLDisplay = null;
    const EGL_NO_CONTEXT: EGLContext = null;
    const EGL_NO_SURFACE: EGLSurface = null;
    const EGL_FALSE: EGLBoolean = 0;
    const EGL_OPENGL_ES_API: EGLenum = 0x30A0;
    const EGL_SURFACE_TYPE: EGLint = 0x3033;
    const EGL_PBUFFER_BIT: EGLint = 0x0001;
    const EGL_RENDERABLE_TYPE: EGLint = 0x3040;
    const EGL_OPENGL_ES3_BIT: EGLint = 0x00000040;
    const EGL_RED_SIZE: EGLint = 0x3024;
    const EGL_GREEN_SIZE: EGLint = 0x3023;
    const EGL_BLUE_SIZE: EGLint = 0x3022;
    const EGL_ALPHA_SIZE: EGLint = 0x3021;
    const EGL_NONE: EGLint = 0x3038;
    const EGL_WIDTH: EGLint = 0x3057;
    const EGL_HEIGHT: EGLint = 0x3056;
    const EGL_CONTEXT_CLIENT_VERSION: EGLint = 0x3098;
    extern "c" fn eglGetPlatformDisplay(platform: EGLenum, native_display: ?*anyopaque, attrib_list: ?[*]const EGLAttrib) EGLDisplay;
    extern "c" fn eglGetDisplay(display_id: EGLNativeDisplayType) EGLDisplay;
    extern "c" fn eglInitialize(dpy: EGLDisplay, major: ?*EGLint, minor: ?*EGLint) EGLBoolean;
    extern "c" fn eglTerminate(dpy: EGLDisplay) EGLBoolean;
    extern "c" fn eglBindAPI(api: EGLenum) EGLBoolean;
    extern "c" fn eglChooseConfig(dpy: EGLDisplay, attrib_list: ?[*]const EGLint, configs: ?*EGLConfig, config_size: EGLint, num_config: *EGLint) EGLBoolean;
    extern "c" fn eglCreatePbufferSurface(dpy: EGLDisplay, config: EGLConfig, attrib_list: ?[*]const EGLint) EGLSurface;
    extern "c" fn eglDestroySurface(dpy: EGLDisplay, surface: EGLSurface) EGLBoolean;
    extern "c" fn eglCreateContext(dpy: EGLDisplay, config: EGLConfig, share_context: EGLContext, attrib_list: ?[*]const EGLint) EGLContext;
    extern "c" fn eglDestroyContext(dpy: EGLDisplay, ctx: EGLContext) EGLBoolean;
    extern "c" fn eglMakeCurrent(dpy: EGLDisplay, draw: EGLSurface, read: EGLSurface, ctx: EGLContext) EGLBoolean;
} else struct {};

const cgl = if (is_macos) struct {
    const CGLContextObject = opaque {};
    const CGLPixelFormatObject = opaque {};
    const CGLContextObj = ?*CGLContextObject;
    const CGLPixelFormatObj = ?*CGLPixelFormatObject;
    const GLint = i32;
    const CGLPixelFormatAttribute = u32;
    const CGLError = u32;
    const kCGLPFAColorSize: CGLPixelFormatAttribute = 8;
    const kCGLPFAAlphaSize: CGLPixelFormatAttribute = 11;
    const kCGLPFAAccelerated: CGLPixelFormatAttribute = 73;
    const kCGLPFAAllowOfflineRenderers: CGLPixelFormatAttribute = 96;
    const kCGLPFAOpenGLProfile: CGLPixelFormatAttribute = 99;
    const kCGLOGLPVersion_3_2_Core: CGLPixelFormatAttribute = 0x3200;
    const kCGLNoError: CGLError = 0;
    extern "c" fn CGLChoosePixelFormat(attribs: [*]const CGLPixelFormatAttribute, pix: *CGLPixelFormatObj, npix: *GLint) CGLError;
    extern "c" fn CGLDestroyPixelFormat(pix: CGLPixelFormatObj) CGLError;
    extern "c" fn CGLCreateContext(pix: CGLPixelFormatObj, share: CGLContextObj, ctx: *CGLContextObj) CGLError;
    extern "c" fn CGLDestroyContext(ctx: CGLContextObj) CGLError;
    extern "c" fn CGLSetCurrentContext(ctx: CGLContextObj) CGLError;
} else struct {};

pub const TargetFormat = enum {
    rgba8,
    rgba16f,
};

pub const Config = struct {
    width: i32 = 1920,
    height: i32 = 1080,
    format: TargetFormat = .rgba8,
};

pub const EglHeadless = struct {
    platform: if (is_macos) MacCgl else LinuxEgl,
    fbo: gl.GLuint = 0,
    color_tex: gl.GLuint = 0,
    width: i32,
    height: i32,
    format: TargetFormat,

    const LinuxEgl = if (!is_macos) struct {
        display: egl.EGLDisplay,
        context: egl.EGLContext,
        surface: egl.EGLSurface,
    } else void;

    const MacCgl = if (is_macos) struct {
        context: cgl.CGLContextObj,
    } else void;

    pub fn init(cfg: Config) !EglHeadless {
        var self: EglHeadless = .{
            .platform = undefined,
            .width = @max(cfg.width, 1),
            .height = @max(cfg.height, 1),
            .format = cfg.format,
        };
        if (comptime is_macos) {
            const accel_attrs = [_]cgl.CGLPixelFormatAttribute{
                cgl.kCGLPFAAccelerated,   cgl.kCGLPFAAllowOfflineRenderers,
                cgl.kCGLPFAOpenGLProfile, cgl.kCGLOGLPVersion_3_2_Core,
                cgl.kCGLPFAColorSize,     24,
                cgl.kCGLPFAAlphaSize,     8,
                0,
            };
            var pix: cgl.CGLPixelFormatObj = null;
            var npix: cgl.GLint = 0;
            var err = cgl.CGLChoosePixelFormat(&accel_attrs, &pix, &npix);
            if (err != cgl.kCGLNoError or pix == null) err = cgl.CGLChoosePixelFormat(accel_attrs[2..].ptr, &pix, &npix);
            if (err != cgl.kCGLNoError or pix == null) return error.CglChoosePixelFormatFailed;
            defer _ = cgl.CGLDestroyPixelFormat(pix);

            var ctx: cgl.CGLContextObj = null;
            if (cgl.CGLCreateContext(pix, null, &ctx) != cgl.kCGLNoError or ctx == null) return error.CglCreateContextFailed;
            errdefer _ = cgl.CGLDestroyContext(ctx);
            if (cgl.CGLSetCurrentContext(ctx) != cgl.kCGLNoError) return error.CglSetCurrentContextFailed;
            self.platform = .{ .context = ctx };
        } else {
            var display = egl.eglGetPlatformDisplay(egl.EGL_PLATFORM_SURFACELESS_MESA, egl.EGL_DEFAULT_DISPLAY, null);
            if (display == egl.EGL_NO_DISPLAY) display = egl.eglGetDisplay(egl.EGL_DEFAULT_DISPLAY);
            if (display == egl.EGL_NO_DISPLAY) return error.EglNoDisplay;

            var major: egl.EGLint = 0;
            var minor: egl.EGLint = 0;
            if (egl.eglInitialize(display, &major, &minor) == egl.EGL_FALSE) return error.EglInitFailed;
            errdefer _ = egl.eglTerminate(display);
            if (egl.eglBindAPI(egl.EGL_OPENGL_ES_API) == egl.EGL_FALSE) return error.EglBindApiFailed;

            const cfg_attribs = [_]egl.EGLint{
                egl.EGL_SURFACE_TYPE,    egl.EGL_PBUFFER_BIT,
                egl.EGL_RENDERABLE_TYPE, egl.EGL_OPENGL_ES3_BIT,
                egl.EGL_RED_SIZE,        8,
                egl.EGL_GREEN_SIZE,      8,
                egl.EGL_BLUE_SIZE,       8,
                egl.EGL_ALPHA_SIZE,      8,
                egl.EGL_NONE,
            };
            var config: egl.EGLConfig = null;
            var num_cfg: egl.EGLint = 0;
            if (egl.eglChooseConfig(display, &cfg_attribs, &config, 1, &num_cfg) == egl.EGL_FALSE or num_cfg < 1) {
                if (egl.eglChooseConfig(display, cfg_attribs[2..].ptr, &config, 1, &num_cfg) == egl.EGL_FALSE or num_cfg < 1) {
                    return error.EglChooseConfigFailed;
                }
            }

            const pbuf_attribs = [_]egl.EGLint{ egl.EGL_WIDTH, 16, egl.EGL_HEIGHT, 16, egl.EGL_NONE };
            const surface = egl.eglCreatePbufferSurface(display, config, &pbuf_attribs);
            errdefer if (surface != egl.EGL_NO_SURFACE) {
                _ = egl.eglDestroySurface(display, surface);
            };
            const ctx_attribs = [_]egl.EGLint{ egl.EGL_CONTEXT_CLIENT_VERSION, 3, egl.EGL_NONE };
            const context = egl.eglCreateContext(display, config, egl.EGL_NO_CONTEXT, &ctx_attribs);
            if (context == egl.EGL_NO_CONTEXT) return error.EglCreateContextFailed;
            errdefer _ = egl.eglDestroyContext(display, context);
            if (egl.eglMakeCurrent(display, surface, surface, context) == egl.EGL_FALSE) return error.EglMakeCurrentFailed;
            errdefer _ = egl.eglMakeCurrent(display, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, egl.EGL_NO_CONTEXT);
            self.platform = .{ .display = display, .context = context, .surface = surface };
        }
        try self.allocateTarget(self.width, self.height, self.format);
        return self;
    }

    pub fn resize(self: *EglHeadless, width: i32, height: i32) !void {
        const nw = @max(width, 1);
        const nh = @max(height, 1);
        if (nw == self.width and nh == self.height) return;
        try self.allocateTarget(nw, nh, self.format);
    }

    pub fn bind(self: *const EglHeadless) void {
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo);
        gl.glViewport(0, 0, self.width, self.height);
    }

    fn allocateTarget(self: *EglHeadless, width: i32, height: i32, fmt: TargetFormat) !void {
        var new_tex: gl.GLuint = 0;
        gl.glGenTextures(1, &new_tex);
        gl.glBindTexture(gl.GL_TEXTURE_2D, new_tex);
        gl_mod.resetPixelUnpack();
        switch (fmt) {
            .rgba8 => gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null),
            .rgba16f => gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, @intCast(gl_mod.GL_RGBA16F), width, height, 0, gl.GL_RGBA, gl_mod.GL_HALF_FLOAT, null),
        }
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE);

        var new_fbo: gl.GLuint = 0;
        gl.glGenFramebuffers(1, &new_fbo);
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, new_fbo);
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, new_tex, 0);
        if (gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE) {
            gl.glDeleteFramebuffers(1, &new_fbo);
            gl.glDeleteTextures(1, &new_tex);
            return error.FboIncomplete;
        }

        if (self.fbo != 0) gl.glDeleteFramebuffers(1, &self.fbo);
        if (self.color_tex != 0) gl.glDeleteTextures(1, &self.color_tex);
        self.fbo = new_fbo;
        self.color_tex = new_tex;
        self.width = width;
        self.height = height;
        self.format = fmt;
    }

    pub fn deinit(self: *EglHeadless) void {
        if (self.fbo != 0) gl.glDeleteFramebuffers(1, &self.fbo);
        if (self.color_tex != 0) gl.glDeleteTextures(1, &self.color_tex);
        if (comptime is_macos) {
            _ = cgl.CGLSetCurrentContext(null);
            _ = cgl.CGLDestroyContext(self.platform.context);
        } else {
            _ = egl.eglMakeCurrent(self.platform.display, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, egl.EGL_NO_CONTEXT);
            _ = egl.eglDestroyContext(self.platform.display, self.platform.context);
            if (self.platform.surface != egl.EGL_NO_SURFACE) _ = egl.eglDestroySurface(self.platform.display, self.platform.surface);
            _ = egl.eglTerminate(self.platform.display);
        }
        self.fbo = 0;
        self.color_tex = 0;
    }
};
