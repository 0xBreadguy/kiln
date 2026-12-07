//! Unified OpenGL ES 3.x / Desktop OpenGL 4.1 Core bindings and GPU capability probe.
const std = @import("std");
const builtin = @import("builtin");

pub const is_macos = builtin.target.os.tag == .macos;

/// Pure-Zig Khronos OpenGL ES 3.1 / Desktop OpenGL 4.1 Core types, constants, and entry points.
pub const c = struct {
    pub const GLchar = u8;
    pub const GLenum = u32;
    pub const GLboolean = u8;
    pub const GLbitfield = u32;
    pub const GLint = i32;
    pub const GLsizei = i32;
    pub const GLubyte = u8;
    pub const GLuint = u32;
    pub const GLfloat = f32;
    pub const GLintptr = isize;
    pub const GLsizeiptr = isize;
    pub const GLuint64 = u64;
    pub const GLsync = ?*opaque {};

    pub const GL_FALSE = 0;
    pub const GL_TRUE = 1;
    pub const GL_NO_ERROR = 0;
    pub const GL_DEPTH_BUFFER_BIT = 0x00000100;
    pub const GL_STENCIL_BUFFER_BIT = 0x00000400;
    pub const GL_COLOR_BUFFER_BIT = 0x00004000;
    pub const GL_POINTS = 0x0000;
    pub const GL_LINES = 0x0001;
    pub const GL_LINE_STRIP = 0x0003;
    pub const GL_TRIANGLES = 0x0004;
    pub const GL_TRIANGLE_STRIP = 0x0005;
    pub const GL_CULL_FACE = 0x0B44;
    pub const GL_DEPTH_TEST = 0x0B71;
    pub const GL_DITHER = 0x0BD0;
    pub const GL_BLEND = 0x0BE2;
    pub const GL_SCISSOR_TEST = 0x0C11;
    pub const GL_ZERO = 0;
    pub const GL_ONE = 1;
    pub const GL_SRC_COLOR = 0x0300;
    pub const GL_ONE_MINUS_SRC_COLOR = 0x0301;
    pub const GL_SRC_ALPHA = 0x0302;
    pub const GL_ONE_MINUS_SRC_ALPHA = 0x0303;
    pub const GL_DST_ALPHA = 0x0304;
    pub const GL_ONE_MINUS_DST_ALPHA = 0x0305;
    pub const GL_FUNC_ADD = 0x8006;
    pub const GL_LESS = 0x0201;
    pub const GL_EQUAL = 0x0202;
    pub const GL_LEQUAL = 0x0203;
    pub const GL_GREATER = 0x0204;
    pub const GL_GEQUAL = 0x0206;
    pub const GL_ALWAYS = 0x0207;
    pub const GL_FRONT = 0x0404;
    pub const GL_BACK = 0x0405;
    pub const GL_CW = 0x0900;
    pub const GL_CCW = 0x0901;
    pub const GL_UNSIGNED_BYTE = 0x1401;
    pub const GL_UNSIGNED_SHORT = 0x1403;
    pub const GL_UNSIGNED_INT = 0x1405;
    pub const GL_FLOAT = 0x1406;
    pub const GL_HALF_FLOAT = 0x140B;
    pub const GL_VENDOR = 0x1F00;
    pub const GL_RENDERER = 0x1F01;
    pub const GL_VERSION = 0x1F02;
    pub const GL_EXTENSIONS = 0x1F03;
    pub const GL_SHADING_LANGUAGE_VERSION = 0x8B8C;
    pub const GL_MAJOR_VERSION = 0x821B;
    pub const GL_MINOR_VERSION = 0x821C;
    pub const GL_NUM_EXTENSIONS = 0x821D;
    pub const GL_MAX_TEXTURE_SIZE = 0x0D33;
    pub const GL_NUM_COMPRESSED_TEXTURE_FORMATS = 0x86A2;
    pub const GL_COMPRESSED_TEXTURE_FORMATS = 0x86A3;
    pub const GL_PROGRAM_BINARY_RETRIEVABLE_HINT = 0x8257;
    pub const GL_PROGRAM_BINARY_LENGTH = 0x8741;
    pub const GL_NUM_PROGRAM_BINARY_FORMATS = 0x87FE;
    pub const GL_VIEWPORT = 0x0BA2;
    pub const GL_TEXTURE_BINDING_2D = 0x8069;
    pub const GL_ACTIVE_TEXTURE = 0x84E0;
    pub const GL_VERTEX_ARRAY_BINDING = 0x85B5;
    pub const GL_CURRENT_PROGRAM = 0x8B8D;
    pub const GL_DRAW_FRAMEBUFFER_BINDING = 0x8CA6;
    pub const GL_READ_FRAMEBUFFER_BINDING = 0x8CAA;
    pub const GL_UNPACK_ROW_LENGTH = 0x0CF2;
    pub const GL_UNPACK_SKIP_ROWS = 0x0CF3;
    pub const GL_UNPACK_SKIP_PIXELS = 0x0CF4;
    pub const GL_UNPACK_ALIGNMENT = 0x0CF5;
    pub const GL_PACK_ALIGNMENT = 0x0D05;
    pub const GL_ARRAY_BUFFER = 0x8892;
    pub const GL_ELEMENT_ARRAY_BUFFER = 0x8893;
    pub const GL_PIXEL_PACK_BUFFER = 0x88EB;
    pub const GL_UNIFORM_BUFFER = 0x8A11;
    pub const GL_STREAM_DRAW = 0x88E0;
    pub const GL_STREAM_READ = 0x88E1;
    pub const GL_STATIC_DRAW = 0x88E4;
    pub const GL_DYNAMIC_DRAW = 0x88E8;
    pub const GL_MAP_READ_BIT = 0x0001;
    pub const GL_MAP_WRITE_BIT = 0x0002;
    pub const GL_MAP_UNSYNCHRONIZED_BIT = 0x0020;
    pub const GL_TEXTURE_2D = 0x0DE1;
    pub const GL_TEXTURE0 = 0x84C0;
    pub const GL_TEXTURE1 = 0x84C1;
    pub const GL_TEXTURE2 = 0x84C2;
    pub const GL_TEXTURE3 = 0x84C3;
    pub const GL_TEXTURE4 = 0x84C4;
    pub const GL_TEXTURE5 = 0x84C5;
    pub const GL_TEXTURE6 = 0x84C6;
    pub const GL_TEXTURE7 = 0x84C7;
    pub const GL_TEXTURE_MAG_FILTER = 0x2800;
    pub const GL_TEXTURE_MIN_FILTER = 0x2801;
    pub const GL_TEXTURE_WRAP_S = 0x2802;
    pub const GL_TEXTURE_WRAP_T = 0x2803;
    pub const GL_TEXTURE_BASE_LEVEL = 0x813C;
    pub const GL_TEXTURE_MAX_LEVEL = 0x813D;
    pub const GL_NEAREST = 0x2600;
    pub const GL_LINEAR = 0x2601;
    pub const GL_LINEAR_MIPMAP_LINEAR = 0x2703;
    pub const GL_REPEAT = 0x2901;
    pub const GL_CLAMP_TO_EDGE = 0x812F;
    pub const GL_MIRRORED_REPEAT = 0x8370;
    pub const GL_RED = 0x1903;
    pub const GL_RGB = 0x1907;
    pub const GL_RGBA = 0x1908;
    pub const GL_RG = 0x8227;
    pub const GL_RGB8 = 0x8051;
    pub const GL_RGBA8 = 0x8058;
    pub const GL_R8 = 0x8229;
    pub const GL_RG8 = 0x822B;
    pub const GL_R16F = 0x822D;
    pub const GL_R32F = 0x822E;
    pub const GL_RG16F = 0x822F;
    pub const GL_RGBA32F = 0x8814;
    pub const GL_RGBA16F = 0x881A;
    pub const GL_RGB16F = 0x881B;
    pub const GL_SRGB8_ALPHA8 = 0x8C43;
    pub const GL_DEPTH_COMPONENT24 = 0x81A6;
    pub const GL_DEPTH24_STENCIL8 = 0x88F0;
    pub const GL_COMPRESSED_R11_EAC = 0x9270;
    pub const GL_COMPRESSED_RGB8_ETC2 = 0x9274;
    pub const GL_FRAMEBUFFER = 0x8D40;
    pub const GL_RENDERBUFFER = 0x8D41;
    pub const GL_READ_FRAMEBUFFER = 0x8CA8;
    pub const GL_DRAW_FRAMEBUFFER = 0x8CA9;
    pub const GL_COLOR_ATTACHMENT0 = 0x8CE0;
    pub const GL_COLOR_ATTACHMENT1 = 0x8CE1;
    pub const GL_COLOR_ATTACHMENT2 = 0x8CE2;
    pub const GL_COLOR_ATTACHMENT3 = 0x8CE3;
    pub const GL_DEPTH_ATTACHMENT = 0x8D00;
    pub const GL_STENCIL_ATTACHMENT = 0x8D20;
    pub const GL_FRAMEBUFFER_COMPLETE = 0x8CD5;
    pub const GL_FRAGMENT_SHADER = 0x8B30;
    pub const GL_VERTEX_SHADER = 0x8B31;
    pub const GL_COMPILE_STATUS = 0x8B81;
    pub const GL_LINK_STATUS = 0x8B82;
    pub const GL_SYNC_FLUSH_COMMANDS_BIT = 0x00000001;
    pub const GL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117;
    pub const GL_ALREADY_SIGNALED = 0x911A;
    pub const GL_TIMEOUT_EXPIRED = 0x911B;
    pub const GL_CONDITION_SATISFIED = 0x911C;
    pub const GL_TIMEOUT_IGNORED = 0xFFFFFFFFFFFFFFFF;

    pub extern "c" fn glGetError() GLenum;
    pub extern "c" fn glGetString(name: GLenum) [*c]const GLubyte;
    pub extern "c" fn glGetStringi(name: GLenum, index: GLuint) [*c]const GLubyte;
    pub extern "c" fn glGetIntegerv(pname: GLenum, data: [*c]GLint) void;
    pub extern "c" fn glGetFloatv(pname: GLenum, data: [*c]GLfloat) void;
    pub extern "c" fn glIsEnabled(cap: GLenum) GLboolean;
    pub extern "c" fn glEnable(cap: GLenum) void;
    pub extern "c" fn glDisable(cap: GLenum) void;
    pub extern "c" fn glFinish() void;
    pub extern "c" fn glFlush() void;
    pub extern "c" fn glViewport(x: GLint, y: GLint, width: GLsizei, height: GLsizei) void;
    pub extern "c" fn glScissor(x: GLint, y: GLint, width: GLsizei, height: GLsizei) void;
    pub extern "c" fn glClearColor(red: GLfloat, green: GLfloat, blue: GLfloat, alpha: GLfloat) void;
    pub extern "c" fn glClearDepthf(d: GLfloat) void;
    pub extern "c" fn glClear(mask: GLbitfield) void;
    pub extern "c" fn glColorMask(red: GLboolean, green: GLboolean, blue: GLboolean, alpha: GLboolean) void;
    pub extern "c" fn glDepthMask(flag: GLboolean) void;
    pub extern "c" fn glDepthFunc(func: GLenum) void;
    pub extern "c" fn glCullFace(mode: GLenum) void;
    pub extern "c" fn glFrontFace(mode: GLenum) void;
    pub extern "c" fn glBlendEquation(mode: GLenum) void;
    pub extern "c" fn glBlendFunc(sfactor: GLenum, dfactor: GLenum) void;
    pub extern "c" fn glBlendFuncSeparate(sfactorRGB: GLenum, dfactorRGB: GLenum, sfactorAlpha: GLenum, dfactorAlpha: GLenum) void;
    pub extern "c" fn glPixelStorei(pname: GLenum, param: GLint) void;
    pub extern "c" fn glReadPixels(x: GLint, y: GLint, width: GLsizei, height: GLsizei, format: GLenum, @"type": GLenum, pixels: ?*anyopaque) void;
    pub extern "c" fn glActiveTexture(texture: GLenum) void;
    pub extern "c" fn glGenTextures(n: GLsizei, textures: [*c]GLuint) void;
    pub extern "c" fn glDeleteTextures(n: GLsizei, textures: [*c]const GLuint) void;
    pub extern "c" fn glBindTexture(target: GLenum, texture: GLuint) void;
    pub extern "c" fn glTexParameteri(target: GLenum, pname: GLenum, param: GLint) void;
    pub extern "c" fn glTexParameterf(target: GLenum, pname: GLenum, param: GLfloat) void;
    pub extern "c" fn glGetTexParameteriv(target: GLenum, pname: GLenum, params: [*c]GLint) void;
    pub extern "c" fn glTexStorage2D(target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) void;
    pub extern "c" fn glTexImage2D(target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei, border: GLint, format: GLenum, @"type": GLenum, pixels: ?*const anyopaque) void;
    pub extern "c" fn glTexSubImage2D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, @"type": GLenum, pixels: ?*const anyopaque) void;
    pub extern "c" fn glCompressedTexImage2D(target: GLenum, level: GLint, internalformat: GLenum, width: GLsizei, height: GLsizei, border: GLint, imageSize: GLsizei, data: ?*const anyopaque) void;
    pub extern "c" fn glCompressedTexSubImage2D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, imageSize: GLsizei, data: ?*const anyopaque) void;
    pub extern "c" fn glGenerateMipmap(target: GLenum) void;
    pub extern "c" fn glGenFramebuffers(n: GLsizei, framebuffers: [*c]GLuint) void;
    pub extern "c" fn glDeleteFramebuffers(n: GLsizei, framebuffers: [*c]const GLuint) void;
    pub extern "c" fn glBindFramebuffer(target: GLenum, framebuffer: GLuint) void;
    pub extern "c" fn glCheckFramebufferStatus(target: GLenum) GLenum;
    pub extern "c" fn glFramebufferTexture2D(target: GLenum, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint) void;
    pub extern "c" fn glFramebufferRenderbuffer(target: GLenum, attachment: GLenum, renderbuffertarget: GLenum, renderbuffer: GLuint) void;
    pub extern "c" fn glBlitFramebuffer(srcX0: GLint, srcY0: GLint, srcX1: GLint, srcY1: GLint, dstX0: GLint, dstY0: GLint, dstX1: GLint, dstY1: GLint, mask: GLbitfield, filter: GLenum) void;
    pub extern "c" fn glDrawBuffers(n: GLsizei, bufs: [*c]const GLenum) void;
    pub extern "c" fn glReadBuffer(src: GLenum) void;
    pub extern "c" fn glGenRenderbuffers(n: GLsizei, renderbuffers: [*c]GLuint) void;
    pub extern "c" fn glDeleteRenderbuffers(n: GLsizei, renderbuffers: [*c]const GLuint) void;
    pub extern "c" fn glBindRenderbuffer(target: GLenum, renderbuffer: GLuint) void;
    pub extern "c" fn glRenderbufferStorage(target: GLenum, internalformat: GLenum, width: GLsizei, height: GLsizei) void;
    pub extern "c" fn glGenBuffers(n: GLsizei, buffers: [*c]GLuint) void;
    pub extern "c" fn glDeleteBuffers(n: GLsizei, buffers: [*c]const GLuint) void;
    pub extern "c" fn glBindBuffer(target: GLenum, buffer: GLuint) void;
    pub extern "c" fn glBufferData(target: GLenum, size: GLsizeiptr, data: ?*const anyopaque, usage: GLenum) void;
    pub extern "c" fn glBufferSubData(target: GLenum, offset: GLintptr, size: GLsizeiptr, data: ?*const anyopaque) void;
    pub extern "c" fn glMapBufferRange(target: GLenum, offset: GLintptr, length: GLsizeiptr, access: GLbitfield) ?*anyopaque;
    pub extern "c" fn glUnmapBuffer(target: GLenum) GLboolean;
    pub extern "c" fn glBindBufferBase(target: GLenum, index: GLuint, buffer: GLuint) void;
    pub extern "c" fn glBindBufferRange(target: GLenum, index: GLuint, buffer: GLuint, offset: GLintptr, size: GLsizeiptr) void;
    pub extern "c" fn glGenVertexArrays(n: GLsizei, arrays: [*c]GLuint) void;
    pub extern "c" fn glDeleteVertexArrays(n: GLsizei, arrays: [*c]const GLuint) void;
    pub extern "c" fn glBindVertexArray(array: GLuint) void;
    pub extern "c" fn glEnableVertexAttribArray(index: GLuint) void;
    pub extern "c" fn glDisableVertexAttribArray(index: GLuint) void;
    pub extern "c" fn glVertexAttribPointer(index: GLuint, size: GLint, @"type": GLenum, normalized: GLboolean, stride: GLsizei, pointer: ?*const anyopaque) void;
    pub extern "c" fn glVertexAttribDivisor(index: GLuint, divisor: GLuint) void;
    // GLES 3.1 / GL 4.3 separate vertex bindings (gate callers with `if (comptime !gl_mod.is_macos)`)
    pub extern "c" fn glBindVertexBuffer(bindingindex: GLuint, buffer: GLuint, offset: GLintptr, stride: GLsizei) void;
    pub extern "c" fn glVertexAttribFormat(attribindex: GLuint, size: GLint, @"type": GLenum, normalized: GLboolean, relativeoffset: GLuint) void;
    pub extern "c" fn glVertexAttribBinding(attribindex: GLuint, bindingindex: GLuint) void;
    pub extern "c" fn glVertexBindingDivisor(bindingindex: GLuint, divisor: GLuint) void;
    pub extern "c" fn glDrawArrays(mode: GLenum, first: GLint, count: GLsizei) void;
    pub extern "c" fn glDrawArraysInstanced(mode: GLenum, first: GLint, count: GLsizei, instancecount: GLsizei) void;
    pub extern "c" fn glDrawElements(mode: GLenum, count: GLsizei, @"type": GLenum, indices: ?*const anyopaque) void;
    pub extern "c" fn glDrawElementsInstanced(mode: GLenum, count: GLsizei, @"type": GLenum, indices: ?*const anyopaque, instancecount: GLsizei) void;
    pub extern "c" fn glCreateShader(@"type": GLenum) GLuint;
    pub extern "c" fn glDeleteShader(shader: GLuint) void;
    pub extern "c" fn glShaderSource(shader: GLuint, count: GLsizei, string: [*c]const [*c]const GLchar, length: [*c]const GLint) void;
    pub extern "c" fn glCompileShader(shader: GLuint) void;
    pub extern "c" fn glGetShaderiv(shader: GLuint, pname: GLenum, params: [*c]GLint) void;
    pub extern "c" fn glGetShaderInfoLog(shader: GLuint, bufSize: GLsizei, length: [*c]GLsizei, infoLog: [*c]GLchar) void;
    pub extern "c" fn glCreateProgram() GLuint;
    pub extern "c" fn glDeleteProgram(program: GLuint) void;
    pub extern "c" fn glIsProgram(program: GLuint) GLboolean;
    pub extern "c" fn glAttachShader(program: GLuint, shader: GLuint) void;
    pub extern "c" fn glLinkProgram(program: GLuint) void;
    pub extern "c" fn glUseProgram(program: GLuint) void;
    pub extern "c" fn glGetProgramiv(program: GLuint, pname: GLenum, params: [*c]GLint) void;
    pub extern "c" fn glGetProgramInfoLog(program: GLuint, bufSize: GLsizei, length: [*c]GLsizei, infoLog: [*c]GLchar) void;
    pub extern "c" fn glProgramParameteri(program: GLuint, pname: GLenum, value: GLint) void;
    pub extern "c" fn glGetProgramBinary(program: GLuint, bufSize: GLsizei, length: [*c]GLsizei, binaryFormat: [*c]GLenum, binary: ?*anyopaque) void;
    pub extern "c" fn glProgramBinary(program: GLuint, binaryFormat: GLenum, binary: ?*const anyopaque, length: GLsizei) void;
    pub extern "c" fn glGetAttribLocation(program: GLuint, name: [*c]const GLchar) GLint;
    pub extern "c" fn glGetUniformLocation(program: GLuint, name: [*c]const GLchar) GLint;
    pub extern "c" fn glGetUniformBlockIndex(program: GLuint, uniformBlockName: [*c]const GLchar) GLuint;
    pub extern "c" fn glUniformBlockBinding(program: GLuint, uniformBlockIndex: GLuint, uniformBlockBinding: GLuint) void;
    pub extern "c" fn glUniform1f(location: GLint, v0: GLfloat) void;
    pub extern "c" fn glUniform2f(location: GLint, v0: GLfloat, v1: GLfloat) void;
    pub extern "c" fn glUniform3f(location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat) void;
    pub extern "c" fn glUniform4f(location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat, v3: GLfloat) void;
    pub extern "c" fn glUniform1i(location: GLint, v0: GLint) void;
    pub extern "c" fn glUniform2i(location: GLint, v0: GLint, v1: GLint) void;
    pub extern "c" fn glUniform3i(location: GLint, v0: GLint, v1: GLint, v2: GLint) void;
    pub extern "c" fn glUniform4i(location: GLint, v0: GLint, v1: GLint, v2: GLint, v3: GLint) void;
    pub extern "c" fn glUniform1ui(location: GLint, v0: GLuint) void;
    pub extern "c" fn glUniform2ui(location: GLint, v0: GLuint, v1: GLuint) void;
    pub extern "c" fn glUniform3ui(location: GLint, v0: GLuint, v1: GLuint, v2: GLuint) void;
    pub extern "c" fn glUniform4ui(location: GLint, v0: GLuint, v1: GLuint, v2: GLuint, v3: GLuint) void;
    pub extern "c" fn glUniform1uiv(location: GLint, count: GLsizei, value: [*c]const GLuint) void;
    pub extern "c" fn glUniform1fv(location: GLint, count: GLsizei, value: [*c]const GLfloat) void;
    pub extern "c" fn glUniform2fv(location: GLint, count: GLsizei, value: [*c]const GLfloat) void;
    pub extern "c" fn glUniform3fv(location: GLint, count: GLsizei, value: [*c]const GLfloat) void;
    pub extern "c" fn glUniform4fv(location: GLint, count: GLsizei, value: [*c]const GLfloat) void;
    pub extern "c" fn glUniform1iv(location: GLint, count: GLsizei, value: [*c]const GLint) void;
    pub extern "c" fn glUniformMatrix3fv(location: GLint, count: GLsizei, transpose: GLboolean, value: [*c]const GLfloat) void;
    pub extern "c" fn glUniformMatrix4fv(location: GLint, count: GLsizei, transpose: GLboolean, value: [*c]const GLfloat) void;
    pub extern "c" fn glFenceSync(condition: GLenum, flags: GLbitfield) GLsync;
    pub extern "c" fn glDeleteSync(sync: GLsync) void;
    pub extern "c" fn glClientWaitSync(sync: GLsync, flags: GLbitfield, timeout: GLuint64) GLenum;
};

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
        caps.is_gles = std.mem.find(u8, ver_str, "OpenGL ES") != null;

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
        if (comptime !is_macos) {
            c.glGetIntegerv(c.GL_NUM_PROGRAM_BINARY_FORMATS, &num_bin_fmt);
        }
        caps.has_program_binary = num_bin_fmt > 0;

        // Probe compressed formats explicitly (handles desktop GL 4.3+ / ARB_ES3_compatibility).
        var num_cfmt: c.GLint = 0;
        c.glGetIntegerv(c.GL_NUM_COMPRESSED_TEXTURE_FORMATS, &num_cfmt);
        if (num_cfmt > 0) {
            var stack_fmts: [128]c.GLint = undefined;
            const count: usize = @intCast(num_cfmt);
            const heap_fmts = if (count > stack_fmts.len) std.heap.c_allocator.alloc(c.GLint, count) catch null else null;
            defer if (heap_fmts) |h| std.heap.c_allocator.free(h);
            const fmts: ?[]c.GLint = heap_fmts orelse if (count <= stack_fmts.len) stack_fmts[0..count] else null;
            if (fmts) |list| {
                c.glGetIntegerv(c.GL_COMPRESSED_TEXTURE_FORMATS, list.ptr);
                for (list) |fmt| {
                    if (fmt == @as(c.GLint, @intCast(GL_COMPRESSED_R11_EAC))) caps.has_r11_eac = true;
                    if (fmt == @as(c.GLint, @intCast(GL_COMPRESSED_RGB8_ETC2))) caps.has_etc2_rgb8 = true;
                }
            }
        }

        // Probe extensions (GLES 3.x / Desktop GL 3.0+ glGetStringi).
        var num_ext: c.GLint = 0;
        c.glGetIntegerv(c.GL_NUM_EXTENSIONS, &num_ext);
        if (num_ext > 0) {
            for (0..@intCast(num_ext)) |i| {
                const ext_ptr = c.glGetStringi(c.GL_EXTENSIONS, @intCast(i));
                if (ext_ptr == null) continue;
                const ext = std.mem.span(@as([*:0]const u8, @ptrCast(ext_ptr)));
                inline for (.{ "GL_EXT_color_buffer_float", "GL_EXT_color_buffer_half_float", "GL_ARB_color_buffer_float" }) |name| {
                    if (std.mem.eql(u8, ext, name)) caps.ext_color_buffer_float = true;
                }
                inline for (.{ "GL_EXT_texture_filter_anisotropic", "GL_ARB_texture_filter_anisotropic" }) |name| {
                    if (std.mem.eql(u8, ext, name)) caps.ext_texture_filter_anisotropic = true;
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
