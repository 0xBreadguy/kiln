//! Cross-platform headless offscreen GPU context + resizable FBO host:
//! - Linux: Surfaceless Mesa / Pbuffer EGL + GLES 3.x (`EGL/egl.h`).
//! - macOS: Headless Core OpenGL 4.1 Core via `OpenGL.framework` CGL (`OpenGL/OpenGL.h`),
//!   requiring zero AppKit window server or SDL3 dependency.
//! Supports arbitrary dimensions (1080p, 4K 3840x2160) and RGBA8 or RGBA16F color targets.
const std = @import("std");
const builtin = @import("builtin");
const gl_mod = @import("../gfx/gl.zig");
const gl = gl_mod.c;

const is_macos = builtin.os.tag == .macos;

const egl = if (!is_macos) @cImport({
    @cInclude("EGL/egl.h");
    @cInclude("EGL/eglext.h");
}) else struct {};

const cgl = if (is_macos) @cImport({
    @cDefine("GL_SILENCE_DEPRECATION", "1");
    @cInclude("OpenGL/OpenGL.h");
}) else struct {};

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
        if (comptime is_macos) {
            const accel_attrs = [_]cgl.CGLPixelFormatAttribute{
                cgl.kCGLPFAOpenGLProfile,      cgl.kCGLOGLPVersion_3_2_Core,
                cgl.kCGLPFAColorSize,          24,
                cgl.kCGLPFAAlphaSize,          8,
                cgl.kCGLPFAAccelerated,
                cgl.kCGLPFAAllowOfflineRenderers,
                0,
            };
            const fallback_attrs = [_]cgl.CGLPixelFormatAttribute{
                cgl.kCGLPFAOpenGLProfile, cgl.kCGLOGLPVersion_3_2_Core,
                cgl.kCGLPFAColorSize,     24,
                cgl.kCGLPFAAlphaSize,     8,
                0,
            };
            var pix: cgl.CGLPixelFormatObj = null;
            var npix: cgl.GLint = 0;
            var err = cgl.CGLChoosePixelFormat(&accel_attrs, &pix, &npix);
            if (err != cgl.kCGLNoError or pix == null) {
                err = cgl.CGLChoosePixelFormat(&fallback_attrs, &pix, &npix);
            }
            if (err != cgl.kCGLNoError or pix == null) return error.CglChoosePixelFormatFailed;
            defer _ = cgl.CGLDestroyPixelFormat(pix);

            var ctx: cgl.CGLContextObj = null;
            if (cgl.CGLCreateContext(pix, null, &ctx) != cgl.kCGLNoError or ctx == null) {
                return error.CglCreateContextFailed;
            }
            errdefer _ = cgl.CGLDestroyContext(ctx);

            if (cgl.CGLSetCurrentContext(ctx) != cgl.kCGLNoError) {
                return error.CglSetCurrentContextFailed;
            }

            var self = EglHeadless{
                .platform = .{ .context = ctx },
                .width = @max(cfg.width, 1),
                .height = @max(cfg.height, 1),
                .format = cfg.format,
            };
            try self.allocateTarget(self.width, self.height, self.format);
            return self;
        } else {
            var display = egl.eglGetPlatformDisplay(egl.EGL_PLATFORM_SURFACELESS_MESA, egl.EGL_DEFAULT_DISPLAY, null);
            if (display == egl.EGL_NO_DISPLAY) {
                display = egl.eglGetDisplay(egl.EGL_DEFAULT_DISPLAY);
            }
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
                const sl_attribs = [_]egl.EGLint{
                    egl.EGL_RENDERABLE_TYPE, egl.EGL_OPENGL_ES3_BIT,
                    egl.EGL_RED_SIZE,        8,
                    egl.EGL_GREEN_SIZE,      8,
                    egl.EGL_BLUE_SIZE,       8,
                    egl.EGL_ALPHA_SIZE,      8,
                    egl.EGL_NONE,
                };
                if (egl.eglChooseConfig(display, &sl_attribs, &config, 1, &num_cfg) == egl.EGL_FALSE or num_cfg < 1) {
                    return error.EglChooseConfigFailed;
                }
            }

            const pbuf_attribs = [_]egl.EGLint{
                egl.EGL_WIDTH,  16,
                egl.EGL_HEIGHT, 16,
                egl.EGL_NONE,
            };
            const surface = egl.eglCreatePbufferSurface(display, config, &pbuf_attribs);
            errdefer if (surface != egl.EGL_NO_SURFACE) {
                _ = egl.eglDestroySurface(display, surface);
            };

            const ctx_attribs = [_]egl.EGLint{
                egl.EGL_CONTEXT_CLIENT_VERSION, 3,
                egl.EGL_NONE,
            };
            const context = egl.eglCreateContext(display, config, egl.EGL_NO_CONTEXT, &ctx_attribs);
            if (context == egl.EGL_NO_CONTEXT) {
                return error.EglCreateContextFailed;
            }
            errdefer _ = egl.eglDestroyContext(display, context);

            if (egl.eglMakeCurrent(display, surface, surface, context) == egl.EGL_FALSE) {
                return error.EglMakeCurrentFailed;
            }
            errdefer _ = egl.eglMakeCurrent(display, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, egl.EGL_NO_CONTEXT);

            var self = EglHeadless{
                .platform = .{
                    .display = display,
                    .context = context,
                    .surface = surface,
                },
                .width = @max(cfg.width, 1),
                .height = @max(cfg.height, 1),
                .format = cfg.format,
            };
            try self.allocateTarget(self.width, self.height, self.format);
            return self;
        }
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
