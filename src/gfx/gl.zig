//! Unified OpenGL ES 3.x / Desktop OpenGL 4.1 Core bindings and GPU capability probe.
const std = @import("std");
const builtin = @import("builtin");

pub const is_macos = builtin.os.tag == .macos;

pub const c = if (is_macos) @cImport({
    @cDefine("GL_SILENCE_DEPRECATION", "1");
    @cInclude("OpenGL/gl3.h");
    @cInclude("OpenGL/gl3ext.h");
}) else @cImport({
    @cInclude("GLES3/gl31.h");
});

// Core GLES 3.0 / ARB_ES3_compatibility compressed format enums (guaranteed constants across headers).
pub const GL_COMPRESSED_R11_EAC: c.GLenum = 0x9270;
pub const GL_COMPRESSED_RGB8_ETC2: c.GLenum = 0x9274;
pub const GL_RGBA16F: c.GLenum = 0x881A;
pub const GL_HALF_FLOAT: c.GLenum = 0x140B;
pub const GL_TEXTURE_MAX_ANISOTROPY_EXT: c.GLenum = 0x84FE;
pub const GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT: c.GLenum = 0x84FF;
pub const GL_UNPACK_ROW_LENGTH: c.GLenum = 0x0CF2;
pub const GL_UNPACK_SKIP_ROWS: c.GLenum = 0x0CF3;
pub const GL_UNPACK_SKIP_PIXELS: c.GLenum = 0x0CF4;
pub const GL_PIXEL_PACK_BUFFER: c.GLenum = 0x88EB;

pub const GlCaps = struct {
    gl_major: i32 = 3,
    gl_minor: i32 = 0,
    is_gles: bool = !is_macos,
    separate_vertex_bindings: bool = false,
    has_r11_eac: bool = false,
    has_etc2_rgb8: bool = false,
    ext_color_buffer_float: bool = false,
    ext_texture_filter_anisotropic: bool = false,
    max_anisotropy: f32 = 1.0,
    max_texture_size: i32 = 2048,
    has_program_binary: bool = false,

    /// Probes the currently active GL / GLES context once at renderer startup.
    pub fn probe() GlCaps {
        var caps = GlCaps{};
        if (comptime builtin.is_test) return caps;

        var major: c.GLint = 0;
        var minor: c.GLint = 0;
        c.glGetIntegerv(c.GL_MAJOR_VERSION, &major);
        c.glGetIntegerv(c.GL_MINOR_VERSION, &minor);
        caps.gl_major = major;
        caps.gl_minor = minor;

        const ver_str = getString(c.GL_VERSION);
        caps.is_gles = std.mem.indexOf(u8, ver_str, "OpenGL ES") != null;

        if (caps.is_gles) {
            caps.separate_vertex_bindings = (major > 3) or (major == 3 and minor >= 1);
            // Core GLES 3.0 mandates both R11_EAC and ETC2_RGB8.
            caps.has_r11_eac = major >= 3;
            caps.has_etc2_rgb8 = major >= 3;
        } else {
            caps.separate_vertex_bindings = (major > 4) or (major == 4 and minor >= 3);
            caps.ext_color_buffer_float = major >= 3;
        }

        var max_tex: c.GLint = 2048;
        c.glGetIntegerv(c.GL_MAX_TEXTURE_SIZE, &max_tex);
        caps.max_texture_size = max_tex;

        var num_bin_fmt: c.GLint = 0;
        if (@hasDecl(c, "GL_NUM_PROGRAM_BINARY_FORMATS")) {
            c.glGetIntegerv(c.GL_NUM_PROGRAM_BINARY_FORMATS, &num_bin_fmt);
        }
        caps.has_program_binary = num_bin_fmt > 0;

        // Probe compressed formats explicitly (handles desktop GL 4.3+ / ARB_ES3_compatibility).
        var num_cfmt: c.GLint = 0;
        c.glGetIntegerv(c.GL_NUM_COMPRESSED_TEXTURE_FORMATS, &num_cfmt);
        if (num_cfmt > 0) {
            var stack_fmts: [128]c.GLint = undefined;
            const count: usize = @intCast(num_cfmt);
            if (count <= stack_fmts.len) {
                c.glGetIntegerv(c.GL_COMPRESSED_TEXTURE_FORMATS, &stack_fmts);
                for (stack_fmts[0..count]) |fmt| {
                    if (fmt == @as(c.GLint, @intCast(GL_COMPRESSED_R11_EAC))) caps.has_r11_eac = true;
                    if (fmt == @as(c.GLint, @intCast(GL_COMPRESSED_RGB8_ETC2))) caps.has_etc2_rgb8 = true;
                }
            } else if (std.heap.c_allocator.alloc(c.GLint, count)) |heap_fmts| {
                defer std.heap.c_allocator.free(heap_fmts);
                c.glGetIntegerv(c.GL_COMPRESSED_TEXTURE_FORMATS, heap_fmts.ptr);
                for (heap_fmts) |fmt| {
                    if (fmt == @as(c.GLint, @intCast(GL_COMPRESSED_R11_EAC))) caps.has_r11_eac = true;
                    if (fmt == @as(c.GLint, @intCast(GL_COMPRESSED_RGB8_ETC2))) caps.has_etc2_rgb8 = true;
                }
            } else |_| {}
        }

        // Probe extensions (GLES 3.x / Desktop GL 3.0+ glGetStringi).
        var num_ext: c.GLint = 0;
        c.glGetIntegerv(c.GL_NUM_EXTENSIONS, &num_ext);
        if (num_ext > 0) {
            for (0..@intCast(num_ext)) |i| {
                const ext_ptr = c.glGetStringi(c.GL_EXTENSIONS, @intCast(i));
                if (ext_ptr == null) continue;
                const ext = std.mem.span(@as([*:0]const u8, @ptrCast(ext_ptr)));
                if (std.mem.eql(u8, ext, "GL_EXT_color_buffer_float") or
                    std.mem.eql(u8, ext, "GL_EXT_color_buffer_half_float") or
                    std.mem.eql(u8, ext, "GL_ARB_color_buffer_float"))
                {
                    caps.ext_color_buffer_float = true;
                } else if (std.mem.eql(u8, ext, "GL_EXT_texture_filter_anisotropic") or
                    std.mem.eql(u8, ext, "GL_ARB_texture_filter_anisotropic"))
                {
                    caps.ext_texture_filter_anisotropic = true;
                }
            }
        }
        if (caps.ext_texture_filter_anisotropic) {
            var max_aniso: c.GLfloat = 1.0;
            c.glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &max_aniso);
            caps.max_anisotropy = @max(1.0, max_aniso);
        }
        return caps;
    }
};

pub fn getString(name: c.GLenum) []const u8 {
    const p = c.glGetString(name);
    if (p == null) return "";
    return std.mem.span(@as([*:0]const u8, @ptrCast(p)));
}
