//! Unified OpenGL ES 3.x / Desktop OpenGL 4.1 Core bindings and GPU capability probe.
const std = @import("std");
const builtin = @import("builtin");

pub const is_macos = builtin.target.os.tag == .macos;

/// Shared Khronos OpenGL ES 3.0 / Desktop OpenGL 4.1 Core types, constants, and entry points.
/// Single source of truth for C ABI signatures and enum values across all targets.
const Common = struct {
    pub const GLchar = u8;
    pub const GLenum = u32;
    pub const GLboolean = u8;
    pub const GLbitfield = u32;
    pub const GLint = i32;
    pub const GLsizei = i32;
    pub const GLubyte = u8;
    pub const GLuint = u32;
    pub const GLfloat = f32;
    pub const GLdouble = f64;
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
    pub const GL_DEPTH_CLEAR_VALUE = 0x0B73;
    pub const GL_STENCIL_TEST = 0x0B90;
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
    pub const GL_COLOR = 0x1800;
    pub const GL_DEPTH = 0x1801;
    pub const GL_STENCIL = 0x1802;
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
    pub const GL_PACK_ROW_LENGTH = 0x0D02;
    pub const GL_PACK_SKIP_ROWS = 0x0D03;
    pub const GL_PACK_SKIP_PIXELS = 0x0D04;
    pub const GL_ARRAY_BUFFER = 0x8892;
    pub const GL_ELEMENT_ARRAY_BUFFER = 0x8893;
    pub const GL_PIXEL_PACK_BUFFER = 0x88EB;
    pub const GL_PIXEL_UNPACK_BUFFER = 0x88EC;
    pub const GL_UNIFORM_BUFFER = 0x8A11;
    pub const GL_UNIFORM_BUFFER_BINDING = 0x8A28;
    pub const GL_MAX_UNIFORM_BUFFER_BINDINGS = 0x8A2F;
    pub const GL_MAX_UNIFORM_BLOCK_SIZE = 0x8A30;
    pub const GL_INVALID_INDEX = 0xFFFFFFFF;
    pub const GL_RASTERIZER_DISCARD = 0x8C89;
    pub const GL_SAMPLE_ALPHA_TO_COVERAGE = 0x809E;
    pub const GL_SAMPLE_COVERAGE = 0x80A0;
    pub const GL_SAMPLER_BINDING = 0x8919;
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
    pub const GL_DEPTH_STENCIL_ATTACHMENT = 0x821A;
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
    // Desktop OpenGL 4.1 Core only (absent from GLES 3.x / Android `-lGLESv3`; excluded from `GlesBindings`).
    // Apple's `GLRendererFloat` software renderer can ignore ES-compatibility `glClearDepthf`.
    pub extern "c" fn glClearDepth(d: GLdouble) void;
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
    pub extern "c" fn glBindSampler(unit: GLuint, sampler: GLuint) void;
    pub extern "c" fn glTexParameteri(target: GLenum, pname: GLenum, param: GLint) void;
    pub extern "c" fn glTexParameterf(target: GLenum, pname: GLenum, param: GLfloat) void;
    pub extern "c" fn glGetTexParameteriv(target: GLenum, pname: GLenum, params: [*c]GLint) void;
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

/// GLES 3.0+ / 3.1-only entry points absent from macOS OpenGL 4.1 Core.
/// Exposed on `kiln.gfx.gl.c` only when `!is_macos` so consumer `@hasDecl(gl, ...)` guards
/// evaluate to `true` on GLES 3.0+ (Linux/Android) and `false` on macOS.
const GlesOnly = struct {
    // Core GLES 3.0 immutable 2D texture storage (GL 4.2 / ARB_texture_storage on desktop)
    pub extern "c" fn glTexStorage2D(target: Common.GLenum, levels: Common.GLsizei, internalformat: Common.GLenum, width: Common.GLsizei, height: Common.GLsizei) void;
    // Core GLES 3.0 tile/attachment invalidation (GL 4.3 / ARB_invalidate_subdata on desktop)
    pub extern "c" fn glInvalidateFramebuffer(target: Common.GLenum, numAttachments: Common.GLsizei, attachments: [*c]const Common.GLenum) void;
    pub extern "c" fn glInvalidateSubFramebuffer(target: Common.GLenum, numAttachments: Common.GLsizei, attachments: [*c]const Common.GLenum, x: Common.GLint, y: Common.GLint, width: Common.GLsizei, height: Common.GLsizei) void;
    // Core GLES 3.1 separate vertex bindings (GL 4.3 / ARB_vertex_attrib_binding on desktop)
    pub extern "c" fn glBindVertexBuffer(bindingindex: Common.GLuint, buffer: Common.GLuint, offset: Common.GLintptr, stride: Common.GLsizei) void;
    pub extern "c" fn glVertexAttribFormat(attribindex: Common.GLuint, size: Common.GLint, @"type": Common.GLenum, normalized: Common.GLboolean, relativeoffset: Common.GLuint) void;
    pub extern "c" fn glVertexAttribBinding(attribindex: Common.GLuint, bindingindex: Common.GLuint) void;
    pub extern "c" fn glVertexBindingDivisor(bindingindex: Common.GLuint, divisor: Common.GLuint) void;
};

/// OpenGL ES 3.x namespace: forwards every `Common` declaration plus `GlesOnly`.
/// Zig 0.17 has no `usingnamespace`; `Common` and `GlesOnly` hold every value and C ABI
/// signature once, and the comptime parity test below enforces 1:1 forwarding.
const GlesBindings = struct {
    pub const GLchar = Common.GLchar;
    pub const GLenum = Common.GLenum;
    pub const GLboolean = Common.GLboolean;
    pub const GLbitfield = Common.GLbitfield;
    pub const GLint = Common.GLint;
    pub const GLsizei = Common.GLsizei;
    pub const GLubyte = Common.GLubyte;
    pub const GLuint = Common.GLuint;
    pub const GLfloat = Common.GLfloat;
    pub const GLdouble = Common.GLdouble;
    pub const GLintptr = Common.GLintptr;
    pub const GLsizeiptr = Common.GLsizeiptr;
    pub const GLuint64 = Common.GLuint64;
    pub const GLsync = Common.GLsync;

    pub const GL_FALSE = Common.GL_FALSE;
    pub const GL_TRUE = Common.GL_TRUE;
    pub const GL_NO_ERROR = Common.GL_NO_ERROR;
    pub const GL_DEPTH_BUFFER_BIT = Common.GL_DEPTH_BUFFER_BIT;
    pub const GL_STENCIL_BUFFER_BIT = Common.GL_STENCIL_BUFFER_BIT;
    pub const GL_COLOR_BUFFER_BIT = Common.GL_COLOR_BUFFER_BIT;
    pub const GL_POINTS = Common.GL_POINTS;
    pub const GL_LINES = Common.GL_LINES;
    pub const GL_LINE_STRIP = Common.GL_LINE_STRIP;
    pub const GL_TRIANGLES = Common.GL_TRIANGLES;
    pub const GL_TRIANGLE_STRIP = Common.GL_TRIANGLE_STRIP;
    pub const GL_CULL_FACE = Common.GL_CULL_FACE;
    pub const GL_DEPTH_TEST = Common.GL_DEPTH_TEST;
    pub const GL_DEPTH_CLEAR_VALUE = Common.GL_DEPTH_CLEAR_VALUE;
    pub const GL_STENCIL_TEST = Common.GL_STENCIL_TEST;
    pub const GL_DITHER = Common.GL_DITHER;
    pub const GL_BLEND = Common.GL_BLEND;
    pub const GL_SCISSOR_TEST = Common.GL_SCISSOR_TEST;
    pub const GL_ZERO = Common.GL_ZERO;
    pub const GL_ONE = Common.GL_ONE;
    pub const GL_SRC_COLOR = Common.GL_SRC_COLOR;
    pub const GL_ONE_MINUS_SRC_COLOR = Common.GL_ONE_MINUS_SRC_COLOR;
    pub const GL_SRC_ALPHA = Common.GL_SRC_ALPHA;
    pub const GL_ONE_MINUS_SRC_ALPHA = Common.GL_ONE_MINUS_SRC_ALPHA;
    pub const GL_DST_ALPHA = Common.GL_DST_ALPHA;
    pub const GL_ONE_MINUS_DST_ALPHA = Common.GL_ONE_MINUS_DST_ALPHA;
    pub const GL_FUNC_ADD = Common.GL_FUNC_ADD;
    pub const GL_LESS = Common.GL_LESS;
    pub const GL_EQUAL = Common.GL_EQUAL;
    pub const GL_LEQUAL = Common.GL_LEQUAL;
    pub const GL_GREATER = Common.GL_GREATER;
    pub const GL_GEQUAL = Common.GL_GEQUAL;
    pub const GL_ALWAYS = Common.GL_ALWAYS;
    pub const GL_FRONT = Common.GL_FRONT;
    pub const GL_BACK = Common.GL_BACK;
    pub const GL_CW = Common.GL_CW;
    pub const GL_CCW = Common.GL_CCW;
    pub const GL_UNSIGNED_BYTE = Common.GL_UNSIGNED_BYTE;
    pub const GL_UNSIGNED_SHORT = Common.GL_UNSIGNED_SHORT;
    pub const GL_UNSIGNED_INT = Common.GL_UNSIGNED_INT;
    pub const GL_FLOAT = Common.GL_FLOAT;
    pub const GL_HALF_FLOAT = Common.GL_HALF_FLOAT;
    pub const GL_COLOR = Common.GL_COLOR;
    pub const GL_DEPTH = Common.GL_DEPTH;
    pub const GL_STENCIL = Common.GL_STENCIL;
    pub const GL_VENDOR = Common.GL_VENDOR;
    pub const GL_RENDERER = Common.GL_RENDERER;
    pub const GL_VERSION = Common.GL_VERSION;
    pub const GL_EXTENSIONS = Common.GL_EXTENSIONS;
    pub const GL_SHADING_LANGUAGE_VERSION = Common.GL_SHADING_LANGUAGE_VERSION;
    pub const GL_MAJOR_VERSION = Common.GL_MAJOR_VERSION;
    pub const GL_MINOR_VERSION = Common.GL_MINOR_VERSION;
    pub const GL_NUM_EXTENSIONS = Common.GL_NUM_EXTENSIONS;
    pub const GL_MAX_TEXTURE_SIZE = Common.GL_MAX_TEXTURE_SIZE;
    pub const GL_NUM_COMPRESSED_TEXTURE_FORMATS = Common.GL_NUM_COMPRESSED_TEXTURE_FORMATS;
    pub const GL_COMPRESSED_TEXTURE_FORMATS = Common.GL_COMPRESSED_TEXTURE_FORMATS;
    pub const GL_PROGRAM_BINARY_RETRIEVABLE_HINT = Common.GL_PROGRAM_BINARY_RETRIEVABLE_HINT;
    pub const GL_PROGRAM_BINARY_LENGTH = Common.GL_PROGRAM_BINARY_LENGTH;
    pub const GL_NUM_PROGRAM_BINARY_FORMATS = Common.GL_NUM_PROGRAM_BINARY_FORMATS;
    pub const GL_VIEWPORT = Common.GL_VIEWPORT;
    pub const GL_TEXTURE_BINDING_2D = Common.GL_TEXTURE_BINDING_2D;
    pub const GL_ACTIVE_TEXTURE = Common.GL_ACTIVE_TEXTURE;
    pub const GL_VERTEX_ARRAY_BINDING = Common.GL_VERTEX_ARRAY_BINDING;
    pub const GL_CURRENT_PROGRAM = Common.GL_CURRENT_PROGRAM;
    pub const GL_DRAW_FRAMEBUFFER_BINDING = Common.GL_DRAW_FRAMEBUFFER_BINDING;
    pub const GL_READ_FRAMEBUFFER_BINDING = Common.GL_READ_FRAMEBUFFER_BINDING;
    pub const GL_UNPACK_ROW_LENGTH = Common.GL_UNPACK_ROW_LENGTH;
    pub const GL_UNPACK_SKIP_ROWS = Common.GL_UNPACK_SKIP_ROWS;
    pub const GL_UNPACK_SKIP_PIXELS = Common.GL_UNPACK_SKIP_PIXELS;
    pub const GL_UNPACK_ALIGNMENT = Common.GL_UNPACK_ALIGNMENT;
    pub const GL_PACK_ALIGNMENT = Common.GL_PACK_ALIGNMENT;
    pub const GL_PACK_ROW_LENGTH = Common.GL_PACK_ROW_LENGTH;
    pub const GL_PACK_SKIP_ROWS = Common.GL_PACK_SKIP_ROWS;
    pub const GL_PACK_SKIP_PIXELS = Common.GL_PACK_SKIP_PIXELS;
    pub const GL_ARRAY_BUFFER = Common.GL_ARRAY_BUFFER;
    pub const GL_ELEMENT_ARRAY_BUFFER = Common.GL_ELEMENT_ARRAY_BUFFER;
    pub const GL_PIXEL_PACK_BUFFER = Common.GL_PIXEL_PACK_BUFFER;
    pub const GL_PIXEL_UNPACK_BUFFER = Common.GL_PIXEL_UNPACK_BUFFER;
    pub const GL_UNIFORM_BUFFER = Common.GL_UNIFORM_BUFFER;
    pub const GL_UNIFORM_BUFFER_BINDING = Common.GL_UNIFORM_BUFFER_BINDING;
    pub const GL_MAX_UNIFORM_BUFFER_BINDINGS = Common.GL_MAX_UNIFORM_BUFFER_BINDINGS;
    pub const GL_MAX_UNIFORM_BLOCK_SIZE = Common.GL_MAX_UNIFORM_BLOCK_SIZE;
    pub const GL_INVALID_INDEX = Common.GL_INVALID_INDEX;
    pub const GL_RASTERIZER_DISCARD = Common.GL_RASTERIZER_DISCARD;
    pub const GL_SAMPLE_ALPHA_TO_COVERAGE = Common.GL_SAMPLE_ALPHA_TO_COVERAGE;
    pub const GL_SAMPLE_COVERAGE = Common.GL_SAMPLE_COVERAGE;
    pub const GL_SAMPLER_BINDING = Common.GL_SAMPLER_BINDING;
    pub const GL_STREAM_DRAW = Common.GL_STREAM_DRAW;
    pub const GL_STREAM_READ = Common.GL_STREAM_READ;
    pub const GL_STATIC_DRAW = Common.GL_STATIC_DRAW;
    pub const GL_DYNAMIC_DRAW = Common.GL_DYNAMIC_DRAW;
    pub const GL_MAP_READ_BIT = Common.GL_MAP_READ_BIT;
    pub const GL_MAP_WRITE_BIT = Common.GL_MAP_WRITE_BIT;
    pub const GL_MAP_UNSYNCHRONIZED_BIT = Common.GL_MAP_UNSYNCHRONIZED_BIT;
    pub const GL_TEXTURE_2D = Common.GL_TEXTURE_2D;
    pub const GL_TEXTURE0 = Common.GL_TEXTURE0;
    pub const GL_TEXTURE1 = Common.GL_TEXTURE1;
    pub const GL_TEXTURE2 = Common.GL_TEXTURE2;
    pub const GL_TEXTURE3 = Common.GL_TEXTURE3;
    pub const GL_TEXTURE4 = Common.GL_TEXTURE4;
    pub const GL_TEXTURE5 = Common.GL_TEXTURE5;
    pub const GL_TEXTURE6 = Common.GL_TEXTURE6;
    pub const GL_TEXTURE7 = Common.GL_TEXTURE7;
    pub const GL_TEXTURE_MAG_FILTER = Common.GL_TEXTURE_MAG_FILTER;
    pub const GL_TEXTURE_MIN_FILTER = Common.GL_TEXTURE_MIN_FILTER;
    pub const GL_TEXTURE_WRAP_S = Common.GL_TEXTURE_WRAP_S;
    pub const GL_TEXTURE_WRAP_T = Common.GL_TEXTURE_WRAP_T;
    pub const GL_TEXTURE_BASE_LEVEL = Common.GL_TEXTURE_BASE_LEVEL;
    pub const GL_TEXTURE_MAX_LEVEL = Common.GL_TEXTURE_MAX_LEVEL;
    pub const GL_NEAREST = Common.GL_NEAREST;
    pub const GL_LINEAR = Common.GL_LINEAR;
    pub const GL_LINEAR_MIPMAP_LINEAR = Common.GL_LINEAR_MIPMAP_LINEAR;
    pub const GL_REPEAT = Common.GL_REPEAT;
    pub const GL_CLAMP_TO_EDGE = Common.GL_CLAMP_TO_EDGE;
    pub const GL_MIRRORED_REPEAT = Common.GL_MIRRORED_REPEAT;
    pub const GL_RED = Common.GL_RED;
    pub const GL_RGB = Common.GL_RGB;
    pub const GL_RGBA = Common.GL_RGBA;
    pub const GL_RG = Common.GL_RG;
    pub const GL_RGB8 = Common.GL_RGB8;
    pub const GL_RGBA8 = Common.GL_RGBA8;
    pub const GL_R8 = Common.GL_R8;
    pub const GL_RG8 = Common.GL_RG8;
    pub const GL_R16F = Common.GL_R16F;
    pub const GL_R32F = Common.GL_R32F;
    pub const GL_RG16F = Common.GL_RG16F;
    pub const GL_RGBA32F = Common.GL_RGBA32F;
    pub const GL_RGBA16F = Common.GL_RGBA16F;
    pub const GL_RGB16F = Common.GL_RGB16F;
    pub const GL_SRGB8_ALPHA8 = Common.GL_SRGB8_ALPHA8;
    pub const GL_DEPTH_COMPONENT24 = Common.GL_DEPTH_COMPONENT24;
    pub const GL_DEPTH24_STENCIL8 = Common.GL_DEPTH24_STENCIL8;
    pub const GL_COMPRESSED_R11_EAC = Common.GL_COMPRESSED_R11_EAC;
    pub const GL_COMPRESSED_RGB8_ETC2 = Common.GL_COMPRESSED_RGB8_ETC2;
    pub const GL_DEPTH_STENCIL_ATTACHMENT = Common.GL_DEPTH_STENCIL_ATTACHMENT;
    pub const GL_FRAMEBUFFER = Common.GL_FRAMEBUFFER;
    pub const GL_RENDERBUFFER = Common.GL_RENDERBUFFER;
    pub const GL_READ_FRAMEBUFFER = Common.GL_READ_FRAMEBUFFER;
    pub const GL_DRAW_FRAMEBUFFER = Common.GL_DRAW_FRAMEBUFFER;
    pub const GL_COLOR_ATTACHMENT0 = Common.GL_COLOR_ATTACHMENT0;
    pub const GL_COLOR_ATTACHMENT1 = Common.GL_COLOR_ATTACHMENT1;
    pub const GL_COLOR_ATTACHMENT2 = Common.GL_COLOR_ATTACHMENT2;
    pub const GL_COLOR_ATTACHMENT3 = Common.GL_COLOR_ATTACHMENT3;
    pub const GL_DEPTH_ATTACHMENT = Common.GL_DEPTH_ATTACHMENT;
    pub const GL_STENCIL_ATTACHMENT = Common.GL_STENCIL_ATTACHMENT;
    pub const GL_FRAMEBUFFER_COMPLETE = Common.GL_FRAMEBUFFER_COMPLETE;
    pub const GL_FRAGMENT_SHADER = Common.GL_FRAGMENT_SHADER;
    pub const GL_VERTEX_SHADER = Common.GL_VERTEX_SHADER;
    pub const GL_COMPILE_STATUS = Common.GL_COMPILE_STATUS;
    pub const GL_LINK_STATUS = Common.GL_LINK_STATUS;
    pub const GL_SYNC_FLUSH_COMMANDS_BIT = Common.GL_SYNC_FLUSH_COMMANDS_BIT;
    pub const GL_SYNC_GPU_COMMANDS_COMPLETE = Common.GL_SYNC_GPU_COMMANDS_COMPLETE;
    pub const GL_ALREADY_SIGNALED = Common.GL_ALREADY_SIGNALED;
    pub const GL_TIMEOUT_EXPIRED = Common.GL_TIMEOUT_EXPIRED;
    pub const GL_CONDITION_SATISFIED = Common.GL_CONDITION_SATISFIED;
    pub const GL_TIMEOUT_IGNORED = Common.GL_TIMEOUT_IGNORED;

    pub const glGetError = Common.glGetError;
    pub const glGetString = Common.glGetString;
    pub const glGetStringi = Common.glGetStringi;
    pub const glGetIntegerv = Common.glGetIntegerv;
    pub const glGetFloatv = Common.glGetFloatv;
    pub const glIsEnabled = Common.glIsEnabled;
    pub const glEnable = Common.glEnable;
    pub const glDisable = Common.glDisable;
    pub const glFinish = Common.glFinish;
    pub const glFlush = Common.glFlush;
    pub const glViewport = Common.glViewport;
    pub const glScissor = Common.glScissor;
    pub const glClearColor = Common.glClearColor;
    pub const glClearDepthf = Common.glClearDepthf;
    pub const glClear = Common.glClear;
    pub const glColorMask = Common.glColorMask;
    pub const glDepthMask = Common.glDepthMask;
    pub const glDepthFunc = Common.glDepthFunc;
    pub const glCullFace = Common.glCullFace;
    pub const glFrontFace = Common.glFrontFace;
    pub const glBlendEquation = Common.glBlendEquation;
    pub const glBlendFunc = Common.glBlendFunc;
    pub const glBlendFuncSeparate = Common.glBlendFuncSeparate;
    pub const glPixelStorei = Common.glPixelStorei;
    pub const glReadPixels = Common.glReadPixels;
    pub const glActiveTexture = Common.glActiveTexture;
    pub const glGenTextures = Common.glGenTextures;
    pub const glDeleteTextures = Common.glDeleteTextures;
    pub const glBindTexture = Common.glBindTexture;
    pub const glBindSampler = Common.glBindSampler;
    pub const glTexParameteri = Common.glTexParameteri;
    pub const glTexParameterf = Common.glTexParameterf;
    pub const glGetTexParameteriv = Common.glGetTexParameteriv;
    pub const glTexImage2D = Common.glTexImage2D;
    pub const glTexSubImage2D = Common.glTexSubImage2D;
    pub const glCompressedTexImage2D = Common.glCompressedTexImage2D;
    pub const glCompressedTexSubImage2D = Common.glCompressedTexSubImage2D;
    pub const glGenerateMipmap = Common.glGenerateMipmap;
    pub const glGenFramebuffers = Common.glGenFramebuffers;
    pub const glDeleteFramebuffers = Common.glDeleteFramebuffers;
    pub const glBindFramebuffer = Common.glBindFramebuffer;
    pub const glCheckFramebufferStatus = Common.glCheckFramebufferStatus;
    pub const glFramebufferTexture2D = Common.glFramebufferTexture2D;
    pub const glFramebufferRenderbuffer = Common.glFramebufferRenderbuffer;
    pub const glBlitFramebuffer = Common.glBlitFramebuffer;
    pub const glDrawBuffers = Common.glDrawBuffers;
    pub const glReadBuffer = Common.glReadBuffer;
    pub const glGenRenderbuffers = Common.glGenRenderbuffers;
    pub const glDeleteRenderbuffers = Common.glDeleteRenderbuffers;
    pub const glBindRenderbuffer = Common.glBindRenderbuffer;
    pub const glRenderbufferStorage = Common.glRenderbufferStorage;
    pub const glGenBuffers = Common.glGenBuffers;
    pub const glDeleteBuffers = Common.glDeleteBuffers;
    pub const glBindBuffer = Common.glBindBuffer;
    pub const glBufferData = Common.glBufferData;
    pub const glBufferSubData = Common.glBufferSubData;
    pub const glMapBufferRange = Common.glMapBufferRange;
    pub const glUnmapBuffer = Common.glUnmapBuffer;
    pub const glBindBufferBase = Common.glBindBufferBase;
    pub const glBindBufferRange = Common.glBindBufferRange;
    pub const glGenVertexArrays = Common.glGenVertexArrays;
    pub const glDeleteVertexArrays = Common.glDeleteVertexArrays;
    pub const glBindVertexArray = Common.glBindVertexArray;
    pub const glEnableVertexAttribArray = Common.glEnableVertexAttribArray;
    pub const glDisableVertexAttribArray = Common.glDisableVertexAttribArray;
    pub const glVertexAttribPointer = Common.glVertexAttribPointer;
    pub const glVertexAttribDivisor = Common.glVertexAttribDivisor;
    pub const glDrawArrays = Common.glDrawArrays;
    pub const glDrawArraysInstanced = Common.glDrawArraysInstanced;
    pub const glDrawElements = Common.glDrawElements;
    pub const glDrawElementsInstanced = Common.glDrawElementsInstanced;
    pub const glCreateShader = Common.glCreateShader;
    pub const glDeleteShader = Common.glDeleteShader;
    pub const glShaderSource = Common.glShaderSource;
    pub const glCompileShader = Common.glCompileShader;
    pub const glGetShaderiv = Common.glGetShaderiv;
    pub const glGetShaderInfoLog = Common.glGetShaderInfoLog;
    pub const glCreateProgram = Common.glCreateProgram;
    pub const glDeleteProgram = Common.glDeleteProgram;
    pub const glIsProgram = Common.glIsProgram;
    pub const glAttachShader = Common.glAttachShader;
    pub const glLinkProgram = Common.glLinkProgram;
    pub const glUseProgram = Common.glUseProgram;
    pub const glGetProgramiv = Common.glGetProgramiv;
    pub const glGetProgramInfoLog = Common.glGetProgramInfoLog;
    pub const glProgramParameteri = Common.glProgramParameteri;
    pub const glGetProgramBinary = Common.glGetProgramBinary;
    pub const glProgramBinary = Common.glProgramBinary;
    pub const glGetAttribLocation = Common.glGetAttribLocation;
    pub const glGetUniformLocation = Common.glGetUniformLocation;
    pub const glGetUniformBlockIndex = Common.glGetUniformBlockIndex;
    pub const glUniformBlockBinding = Common.glUniformBlockBinding;
    pub const glUniform1f = Common.glUniform1f;
    pub const glUniform2f = Common.glUniform2f;
    pub const glUniform3f = Common.glUniform3f;
    pub const glUniform4f = Common.glUniform4f;
    pub const glUniform1i = Common.glUniform1i;
    pub const glUniform2i = Common.glUniform2i;
    pub const glUniform3i = Common.glUniform3i;
    pub const glUniform4i = Common.glUniform4i;
    pub const glUniform1ui = Common.glUniform1ui;
    pub const glUniform2ui = Common.glUniform2ui;
    pub const glUniform3ui = Common.glUniform3ui;
    pub const glUniform4ui = Common.glUniform4ui;
    pub const glUniform1uiv = Common.glUniform1uiv;
    pub const glUniform1fv = Common.glUniform1fv;
    pub const glUniform2fv = Common.glUniform2fv;
    pub const glUniform3fv = Common.glUniform3fv;
    pub const glUniform4fv = Common.glUniform4fv;
    pub const glUniform1iv = Common.glUniform1iv;
    pub const glUniformMatrix3fv = Common.glUniformMatrix3fv;
    pub const glUniformMatrix4fv = Common.glUniformMatrix4fv;
    pub const glFenceSync = Common.glFenceSync;
    pub const glDeleteSync = Common.glDeleteSync;
    pub const glClientWaitSync = Common.glClientWaitSync;

    // GLES-only entry points (absent from macOS OpenGL 4.1 Core)
    pub const glTexStorage2D = GlesOnly.glTexStorage2D;
    pub const glInvalidateFramebuffer = GlesOnly.glInvalidateFramebuffer;
    pub const glInvalidateSubFramebuffer = GlesOnly.glInvalidateSubFramebuffer;
    pub const glBindVertexBuffer = GlesOnly.glBindVertexBuffer;
    pub const glVertexAttribFormat = GlesOnly.glVertexAttribFormat;
    pub const glVertexAttribBinding = GlesOnly.glVertexAttribBinding;
    pub const glVertexBindingDivisor = GlesOnly.glVertexBindingDivisor;
};

/// Pure-Zig Khronos OpenGL ES 3.1 / Desktop OpenGL 4.1 Core types, constants, and entry points.
/// Platform-specific symbols are declared only on targets that provide them, so consumer
/// `@hasDecl(kiln.gfx.gl.c, ...)` guards evaluate accurately at compile time.
pub const c = if (is_macos) Common else GlesBindings;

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
    /// Returns default `GlCaps{}` when no GL context is current (`glGetString(GL_VERSION) == null`).
    pub fn probe() GlCaps {
        var caps = GlCaps{};
        const ver_str = getString(c.GL_VERSION);
        if (ver_str.len == 0) return caps;

        var major: c.GLint = 0;
        var minor: c.GLint = 0;
        c.glGetIntegerv(c.GL_MAJOR_VERSION, &major);
        c.glGetIntegerv(c.GL_MINOR_VERSION, &minor);
        caps.gl_major = @max(major, 0);
        caps.gl_minor = if (major > 0) @max(minor, 0) else 0;

        caps.is_gles = std.mem.find(u8, ver_str, "OpenGL ES") != null;

        if (caps.is_gles) {
            caps.separate_vertex_bindings = (caps.gl_major > 3) or (caps.gl_major == 3 and caps.gl_minor >= 1);
            // Core GLES 3.0 mandates both R11_EAC and ETC2_RGB8.
            caps.has_r11_eac = caps.gl_major >= 3;
            caps.has_etc2_rgb8 = caps.gl_major >= 3;
        } else {
            caps.separate_vertex_bindings = (caps.gl_major > 4) or (caps.gl_major == 4 and caps.gl_minor >= 3);
            caps.ext_color_buffer_float = caps.gl_major >= 3;
        }

        var max_tex: c.GLint = 2048;
        c.glGetIntegerv(c.GL_MAX_TEXTURE_SIZE, &max_tex);
        caps.max_texture_size = if (max_tex > 0) max_tex else 2048;

        var num_bin_fmt: c.GLint = 0;
        if (comptime !is_macos) c.glGetIntegerv(c.GL_NUM_PROGRAM_BINARY_FORMATS, &num_bin_fmt);
        caps.has_program_binary = num_bin_fmt > 0;

        probeCompressedFormats(&caps);
        probeExtensions(&caps);
        return caps;
    }

    fn probeCompressedFormats(caps: *GlCaps) void {
        var num_cfmt: c.GLint = 0;
        c.glGetIntegerv(c.GL_NUM_COMPRESSED_TEXTURE_FORMATS, &num_cfmt);
        if (num_cfmt <= 0 or num_cfmt > 65536) return;
        var stack_fmts: [128]c.GLint = undefined;
        const count: usize = @intCast(num_cfmt);
        const heap_fmts = if (count > stack_fmts.len) std.heap.c_allocator.alloc(c.GLint, count) catch null else null;
        defer if (heap_fmts) |h| std.heap.c_allocator.free(h);
        const list: []c.GLint = heap_fmts orelse if (count <= stack_fmts.len) stack_fmts[0..count] else return;
        c.glGetIntegerv(c.GL_COMPRESSED_TEXTURE_FORMATS, list.ptr);
        for (list) |fmt| {
            if (fmt == @as(c.GLint, @intCast(GL_COMPRESSED_R11_EAC))) caps.has_r11_eac = true;
            if (fmt == @as(c.GLint, @intCast(GL_COMPRESSED_RGB8_ETC2))) caps.has_etc2_rgb8 = true;
        }
    }

    fn probeExtensions(caps: *GlCaps) void {
        var num_ext: c.GLint = 0;
        c.glGetIntegerv(c.GL_NUM_EXTENSIONS, &num_ext);
        if (num_ext > 0 and num_ext <= 65536) {
            for (0..@intCast(num_ext)) |i| {
                const ext_ptr = c.glGetStringi(c.GL_EXTENSIONS, @intCast(i)) orelse continue;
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
            caps.max_anisotropy = if (std.math.isFinite(max_aniso)) @max(1.0, max_aniso) else 1.0;
        }
    }
};

const macos_cgl = if (is_macos) struct {
    extern "c" fn CGLGetCurrentContext() ?*anyopaque;
} else struct {};

pub fn getString(name: c.GLenum) []const u8 {
    if (comptime is_macos) {
        // Apple's libGL.dylib dereferences a null GLIContext (SIGSEGV) if glGetString
        // is called on a thread before any CGL context has been made current.
        if (macos_cgl.CGLGetCurrentContext() == null) return "";
    }
    const p = c.glGetString(name);
    if (p == null) return "";
    return std.mem.span(@as([*:0]const u8, @ptrCast(p)));
}

/// Points draws, clears, and reads of the currently bound `fbo` at its one color target. Buffer
/// selection is per-framebuffer state, so rebinding alone does not undo a leaked `glDrawBuffers`.
pub fn selectColorBuffer(fbo: c.GLuint) void {
    const buf: c.GLenum = if (fbo == 0) c.GL_BACK else c.GL_COLOR_ATTACHMENT0;
    c.glDrawBuffers(1, &buf);
    c.glReadBuffer(buf);
}

// Desktop-only state with no GLES counterpart.
const desktop_gl = if (is_macos) struct {
    const GL_FRONT_AND_BACK: c.GLenum = 0x0408;
    const GL_FILL: c.GLenum = 0x1B02;
    const GL_UNPACK_SWAP_BYTES: c.GLenum = 0x0CF0;
    const GL_PACK_SWAP_BYTES: c.GLenum = 0x0D00;
    extern "c" fn glPolygonMode(face: c.GLenum, mode: c.GLenum) void;
} else struct {};

/// Undoes a leaked wireframe `glPolygonMode` on desktop OpenGL (GLES always fills).
pub inline fn resetPolygonMode() void {
    if (comptime is_macos) desktop_gl.glPolygonMode(desktop_gl.GL_FRONT_AND_BACK, desktop_gl.GL_FILL);
}

/// Resets the pixel-pack state a caller's GL code may have leaked, so the next `glReadPixels` writes
/// exactly `width * height` tightly packed pixels to its client pointer (a leaked `GL_PACK_SKIP_*` or
/// `GL_PACK_ROW_LENGTH` would write out of bounds, a leaked pack buffer would never write at all).
pub fn resetPixelPack() void {
    c.glBindBuffer(c.GL_PIXEL_PACK_BUFFER, 0);
    c.glPixelStorei(c.GL_PACK_ALIGNMENT, 1);
    if (comptime is_macos) c.glPixelStorei(desktop_gl.GL_PACK_SWAP_BYTES, 0);
    inline for (.{ c.GL_PACK_ROW_LENGTH, c.GL_PACK_SKIP_ROWS, c.GL_PACK_SKIP_PIXELS }) |pname| c.glPixelStorei(pname, 0);
}

/// Resets leaked pixel-unpack state (except `GL_UNPACK_ALIGNMENT`, which each upload picks) so the
/// next texture upload reads exactly its own tightly packed client memory.
pub fn resetPixelUnpack() void {
    c.glBindBuffer(c.GL_PIXEL_UNPACK_BUFFER, 0);
    if (comptime is_macos) c.glPixelStorei(desktop_gl.GL_UNPACK_SWAP_BYTES, 0);
    inline for (.{ c.GL_UNPACK_ROW_LENGTH, c.GL_UNPACK_SKIP_ROWS, c.GL_UNPACK_SKIP_PIXELS }) |pname| c.glPixelStorei(pname, 0);
}

/// Sets the depth buffer clear value portably across Desktop OpenGL 4.1 Core and OpenGL ES 3.x.
///
/// Dispatches at compile time to desktop `glClearDepth(GLdouble)` on macOS (avoiding Apple's
/// `GLRendererFloat` software renderer ignoring ES-compatibility `glClearDepthf`) and to
/// `glClearDepthf(GLfloat)` on GLES 3.x targets (where `glClearDepth` is absent from `-lGLESv3`).
///
/// Per Khronos OpenGL / OpenGL ES specifications, the driver clamps `d` to `[0.0, 1.0]`
/// (including `+/-inf` clamping to `1.0`/`0.0`). Every `f32` value widens losslessly to
/// `GLdouble` (`f64`); `NaN` follows implementation-defined OpenGL floating-point rules.
pub inline fn clearDepth(d: f32) void {
    if (comptime is_macos) {
        c.glClearDepth(@as(c.GLdouble, @floatCast(d)));
    } else {
        c.glClearDepthf(d);
    }
}

test "gl.c forwards every shared Common and GlesOnly declaration identically" {
    comptime {
        @setEvalBranchQuota(10_000);
        const desktop_only_decls = [_][]const u8{"glClearDepth"};
        const common_decls = std.meta.declarations(Common);
        const gles_only_decls = std.meta.declarations(GlesOnly);
        const gles_decls = std.meta.declarations(GlesBindings);

        std.debug.assert(common_decls.len - desktop_only_decls.len + gles_only_decls.len == gles_decls.len);

        for (desktop_only_decls) |name| {
            std.debug.assert(@hasDecl(Common, name));
            std.debug.assert(!@hasDecl(GlesBindings, name));
            std.debug.assert(!@hasDecl(GlesOnly, name));
        }

        for (common_decls) |name| {
            var is_desktop_only = false;
            for (desktop_only_decls) |d| {
                if (std.mem.eql(u8, name, d)) is_desktop_only = true;
            }
            if (is_desktop_only) continue;

            std.debug.assert(@hasDecl(GlesBindings, name));
            std.debug.assert(!@hasDecl(GlesOnly, name));
            // Avoid evaluating `extern "c" fn` decls (`gl*`) here: Zig Debug builds emit DWARF
            // `.debug_info` relocations for referenced extern functions, which breaks pure-CPU
            // Linux ELF unit-test binaries that intentionally do not link libGLESv2.
            if (!std.mem.startsWith(u8, name, "gl")) {
                std.debug.assert(@TypeOf(@field(Common, name)) == @TypeOf(@field(GlesBindings, name)));
                std.debug.assert(@field(Common, name) == @field(GlesBindings, name));
            }
        }

        for (gles_only_decls) |name| {
            std.debug.assert(@hasDecl(GlesBindings, name));
            std.debug.assert(!@hasDecl(Common, name));
            if (!std.mem.startsWith(u8, name, "gl")) {
                std.debug.assert(@TypeOf(@field(GlesOnly, name)) == @TypeOf(@field(GlesBindings, name)));
                std.debug.assert(@field(GlesOnly, name) == @field(GlesBindings, name));
            }
        }
    }
}

test "gl.c gates platform-specific entry points and exposes depth/invalidation contracts" {
    // Platform-conditional @hasDecl contract for downstream desktop depth-clear, immutable-storage,
    // tile-discard, and vertex-binding guards.
    comptime {
        std.debug.assert(@hasDecl(c, "glClearDepth") == is_macos);
        std.debug.assert(@hasDecl(Common, "glClearDepth"));
        std.debug.assert(!@hasDecl(GlesBindings, "glClearDepth"));

        std.debug.assert(@hasDecl(c, "glTexStorage2D") == !is_macos);
        std.debug.assert(@hasDecl(c, "glInvalidateFramebuffer") == !is_macos);
        std.debug.assert(@hasDecl(c, "glInvalidateSubFramebuffer") == !is_macos);
        std.debug.assert(@hasDecl(c, "glBindVertexBuffer") == !is_macos);
        std.debug.assert(@hasDecl(c, "glVertexAttribFormat") == !is_macos);
        std.debug.assert(@hasDecl(c, "glVertexAttribBinding") == !is_macos);
        std.debug.assert(@hasDecl(c, "glVertexBindingDivisor") == !is_macos);

        // Always absent on macOS OpenGL 4.1 Core, always present on GLES 3.0+.
        std.debug.assert(!@hasDecl(Common, "glTexStorage2D"));
        std.debug.assert(@hasDecl(GlesBindings, "glTexStorage2D"));
        std.debug.assert(!@hasDecl(Common, "glInvalidateFramebuffer"));
        std.debug.assert(@hasDecl(GlesBindings, "glInvalidateFramebuffer"));
        std.debug.assert(!@hasDecl(Common, "glInvalidateSubFramebuffer"));
        std.debug.assert(@hasDecl(GlesBindings, "glInvalidateSubFramebuffer"));

        // Khronos GLdouble C ABI type & portable inline clearDepth(f32) contract.
        std.debug.assert(c.GLdouble == f64);
        std.debug.assert(@sizeOf(c.GLdouble) == 8);
        std.debug.assert(@alignOf(c.GLdouble) == @alignOf(f64));
        std.debug.assert(@TypeOf(clearDepth) == fn (f32) callconv(.@"inline") void);
    }

    // Khronos constants for depth clear query and default-FBO / user-FBO framebuffer invalidation.
    try std.testing.expectEqual(@as(c.GLenum, 0x0B73), c.GL_DEPTH_CLEAR_VALUE);
    try std.testing.expectEqual(@as(c.GLenum, 0x1800), c.GL_COLOR);
    try std.testing.expectEqual(@as(c.GLenum, 0x1801), c.GL_DEPTH);
    try std.testing.expectEqual(@as(c.GLenum, 0x1802), c.GL_STENCIL);
    try std.testing.expectEqual(@as(c.GLenum, 0x821A), c.GL_DEPTH_STENCIL_ATTACHMENT);
}
