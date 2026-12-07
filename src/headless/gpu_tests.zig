//! Headless EGL (Linux) / CGL (macOS) GPU regression tests compiled as a real `zig test`
//! binary (`builtin.is_test == true`) and linked via `linkHeadless`.
//! Kept out of `src/root.zig` so pure-CPU `zig build test` never links GL/EGL.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const gl_mod = kiln.gfx.gl;
const gl = gl_mod.c;

comptime {
    // Regression guard for issue #31: these tests MUST execute under `builtin.is_test == true`.
    std.debug.assert(builtin.is_test);
}

test "GlCaps.probe returns default stubs when no GL context is current" {
    const caps = gl_mod.GlCaps.probe();
    try std.testing.expectEqual(gl_mod.GlCaps{}, caps);
}

test "GlCaps.probe queries live EGL/CGL capabilities under builtin.is_test" {
    {
        var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = 64, .height = 64, .format = .rgba8 });
        defer egl.deinit();

        while (gl.glGetError() != gl.GL_NO_ERROR) {}
        const caps = gl_mod.GlCaps.probe();
        try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());

        const ver_str = gl_mod.getString(gl.GL_VERSION);
        try std.testing.expect(ver_str.len > 0);

        var raw_major: gl.GLint = 0;
        var raw_minor: gl.GLint = 0;
        var raw_max_tex: gl.GLint = 0;
        gl.glGetIntegerv(gl.GL_MAJOR_VERSION, &raw_major);
        gl.glGetIntegerv(gl.GL_MINOR_VERSION, &raw_minor);
        gl.glGetIntegerv(gl.GL_MAX_TEXTURE_SIZE, &raw_max_tex);
        try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());

        try std.testing.expectEqual(raw_major, caps.gl_major);
        try std.testing.expectEqual(raw_minor, caps.gl_minor);
        try std.testing.expectEqual(raw_max_tex, caps.max_texture_size);
        // Live desktop OpenGL 4.1 Core (macOS) and Mesa llvmpipe GLES 3.x both exceed the 2048 stub default.
        try std.testing.expect(caps.max_texture_size >= 4096);
        try std.testing.expectEqual(!gl_mod.is_macos, caps.is_gles);

        if (comptime gl_mod.is_macos) {
            try std.testing.expectEqual(@as(i32, 4), caps.gl_major);
            try std.testing.expect(caps.gl_minor >= 1);
            try std.testing.expect(caps.ext_color_buffer_float);
            try std.testing.expect(!caps.separate_vertex_bindings);
        } else {
            try std.testing.expect(caps.gl_major >= 3);
            try std.testing.expect(caps.has_r11_eac);
            try std.testing.expect(caps.has_etc2_rgb8);
            const expect_svb = (raw_major > 3) or (raw_major == 3 and raw_minor >= 1);
            try std.testing.expectEqual(expect_svb, caps.separate_vertex_bindings);
        }

        // Cross-check extension flags directly against `glGetStringi(GL_EXTENSIONS, i)`.
        var num_ext: gl.GLint = 0;
        gl.glGetIntegerv(gl.GL_NUM_EXTENSIONS, &num_ext);
        var has_aniso = false;
        var has_float_ext = !caps.is_gles and caps.gl_major >= 3;
        if (num_ext > 0) {
            for (0..@intCast(num_ext)) |i| {
                const p = gl.glGetStringi(gl.GL_EXTENSIONS, @intCast(i));
                if (p == null) continue;
                const ext = std.mem.span(@as([*:0]const u8, @ptrCast(p)));
                if (std.mem.eql(u8, ext, "GL_EXT_texture_filter_anisotropic") or
                    std.mem.eql(u8, ext, "GL_ARB_texture_filter_anisotropic"))
                {
                    has_aniso = true;
                }
                if (std.mem.eql(u8, ext, "GL_EXT_color_buffer_float") or
                    std.mem.eql(u8, ext, "GL_EXT_color_buffer_half_float") or
                    std.mem.eql(u8, ext, "GL_ARB_color_buffer_float"))
                {
                    has_float_ext = true;
                }
            }
        }
        try std.testing.expectEqual(has_aniso, caps.ext_texture_filter_anisotropic);
        try std.testing.expectEqual(has_float_ext, caps.ext_color_buffer_float);
        if (has_aniso) {
            var raw_aniso: gl.GLfloat = 1.0;
            gl.glGetFloatv(gl_mod.GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &raw_aniso);
            try std.testing.expectEqual(@max(@as(f32, 1.0), raw_aniso), caps.max_anisotropy);
        } else {
            try std.testing.expectEqual(@as(f32, 1.0), caps.max_anisotropy);
        }
        try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
    }

    // After `EglHeadless.deinit()` clears the current context, `GlCaps.probe()` falls back cleanly.
    try std.testing.expectEqual(gl_mod.GlCaps{}, gl_mod.GlCaps.probe());
}

test "HeadlessDriver.init populates live Renderer.caps under builtin.is_test" {
    const DummyApp = struct {
        dummy: u8 = 0,

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }

        fn layout(_: *anyopaque, _: *kiln.layout.clay.LayoutContext, _: *kiln.layout.semantics.SemanticTree) void {
            const cl = kiln.layout.clay;
            cl.openElement(.{
                .id = cl.id("root"),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .backgroundColor = cl.rgba(16, 20, 28, 255),
            });
            cl.closeElement();
        }
    };

    // Pass `null` for `atlas_blob`: `TextAtlas.uploadGl` still short-circuits under `builtin.is_test`.
    var app = DummyApp{};
    var driver = try kiln.headless.driver.HeadlessDriver.init(
        std.testing.allocator,
        .{ .width = 128, .height = 128, .dpr = 1.0 },
        null,
        .{ .ctx = &app, .update = DummyApp.update, .layout = DummyApp.layout },
    );
    defer driver.deinit();

    const live_caps = gl_mod.GlCaps.probe();
    try std.testing.expectEqual(live_caps, driver.renderer.caps);
    try std.testing.expect(driver.renderer.caps.max_texture_size >= 4096);
    try std.testing.expectEqual(!gl_mod.is_macos, driver.renderer.caps.is_gles);
    if (comptime gl_mod.is_macos) {
        try std.testing.expectEqual(@as(i32, 4), driver.renderer.caps.gl_major);
        try std.testing.expect(driver.renderer.caps.ext_color_buffer_float);
    } else {
        try std.testing.expect(driver.renderer.caps.gl_major >= 3);
        try std.testing.expect(driver.renderer.caps.has_r11_eac);
        try std.testing.expect(driver.renderer.caps.has_etc2_rgb8);
    }

    while (gl.glGetError() != gl.GL_NO_ERROR) {}
    driver.stepOne();
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "gl.clearDepth and desktop glClearDepth clear depth attachment accurately" {
    // Verify exact Khronos C ABI signatures in this GL-linked test binary (safe from
    // pure-CPU Linux DWARF relocation issues).
    comptime {
        std.debug.assert(@TypeOf(gl.glClearDepthf) == fn (gl.GLfloat) callconv(.c) void);
        if (gl_mod.is_macos) {
            std.debug.assert(@TypeOf(gl.glClearDepth) == fn (gl.GLdouble) callconv(.c) void);
        }
    }

    var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = 64, .height = 64, .format = .rgba8 });
    defer egl.deinit();

    while (gl.glGetError() != gl.GL_NO_ERROR) {}
    const caps = gl_mod.GlCaps.probe();

    {
        const size: gl.GLsizei = 16;
        var fbo: gl.GLuint = 0;
        var color_rb: gl.GLuint = 0;
        var depth_rb: gl.GLuint = 0;
        gl.glGenFramebuffers(1, &fbo);
        defer gl.glDeleteFramebuffers(1, &fbo);
        gl.glGenRenderbuffers(1, &color_rb);
        defer gl.glDeleteRenderbuffers(1, &color_rb);
        gl.glGenRenderbuffers(1, &depth_rb);
        defer gl.glDeleteRenderbuffers(1, &depth_rb);

        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, color_rb);
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_RGBA8, size, size);
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, depth_rb);
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_DEPTH_COMPONENT24, size, size);
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, 0);

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo);
        defer gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0);
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_RENDERBUFFER, color_rb);
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_RENDERBUFFER, depth_rb);
        try std.testing.expectEqual(@as(gl.GLenum, gl.GL_FRAMEBUFFER_COMPLETE), gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER));

        var pcache = kiln.gfx.shaders.ProgramCache.init(std.testing.allocator, caps);
        defer pcache.deinit(true);

        const vert_src =
            \\#version 300 es
            \\precision highp float;
            \\uniform float u_z;
            \\void main() {
            \\    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
            \\    gl_Position = vec4(p, u_z, 1.0);
            \\}
        ;
        const frag_src =
            \\#version 300 es
            \\precision mediump float;
            \\uniform vec4 u_color;
            \\out vec4 o_color;
            \\void main() {
            \\    o_color = u_color;
            \\}
        ;
        const prog = try pcache.link(vert_src, frag_src);
        defer gl.glDeleteProgram(prog);

        const u_z = gl.glGetUniformLocation(prog, "u_z");
        const u_color = gl.glGetUniformLocation(prog, "u_color");
        try std.testing.expect(u_z >= 0);
        try std.testing.expect(u_color >= 0);

        var vao: gl.GLuint = 0;
        gl.glGenVertexArrays(1, &vao);
        defer gl.glDeleteVertexArrays(1, &vao);

        gl.glViewport(0, 0, size, size);
        gl.glDisable(gl.GL_BLEND);
        gl.glDisable(gl.GL_CULL_FACE);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glEnable(gl.GL_DEPTH_TEST);
        defer gl.glDisable(gl.GL_DEPTH_TEST);
        gl.glDepthMask(gl.GL_TRUE);
        gl.glDepthFunc(gl.GL_LESS);
        gl.glUseProgram(prog);
        gl.glBindVertexArray(vao);
        defer gl.glBindVertexArray(0);
        defer gl.glUseProgram(0);

        const readCenter = struct {
            fn call() [4]u8 {
                var px: [4]u8 = .{ 0, 0, 0, 0 };
                gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
                gl.glReadPixels(8, 8, 1, 1, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, &px);
                return px;
            }
        }.call;

        const drawQuad = struct {
            fn call(z_loc: gl.GLint, color_loc: gl.GLint, ndc_z: f32, r: f32, g: f32, b: f32) void {
                gl.glUniform1f(z_loc, ndc_z);
                gl.glUniform4f(color_loc, r, g, b, 1.0);
                gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);
            }
        }.call;

        // 1. Clear depth to 0.5: NDC z = +0.5 (window z = 0.75) must be rejected; NDC z = -0.5 (window z = 0.25) must pass.
        gl.glClearColor(0.0, 0.0, 0.0, 1.0);
        gl_mod.clearDepth(0.5);
        var depth_clear_val: gl.GLfloat = -1.0;
        gl.glGetFloatv(gl.GL_DEPTH_CLEAR_VALUE, &depth_clear_val);
        try std.testing.expectEqual(@as(gl.GLfloat, 0.5), depth_clear_val);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT);
        try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());

        drawQuad(u_z, u_color, 0.5, 1.0, 0.0, 0.0);
        try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, readCenter());

        drawQuad(u_z, u_color, -0.5, 0.0, 1.0, 0.0);
        try std.testing.expectEqual([4]u8{ 0, 255, 0, 255 }, readCenter());

        // 2. Clear depth to 1.0: NDC z = +0.5 (window z = 0.75) now passes.
        gl_mod.clearDepth(1.0);
        gl.glGetFloatv(gl.GL_DEPTH_CLEAR_VALUE, &depth_clear_val);
        try std.testing.expectEqual(@as(gl.GLfloat, 1.0), depth_clear_val);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT);
        drawQuad(u_z, u_color, 0.5, 1.0, 0.0, 0.0);
        try std.testing.expectEqual([4]u8{ 255, 0, 0, 255 }, readCenter());

        // 3. Khronos [0, 1] clamping: -0.25 clamps to 0.0 (rejects window z = 0.05); 1.5 clamps to 1.0 (accepts window z = 0.95).
        gl_mod.clearDepth(-0.25);
        gl.glGetFloatv(gl.GL_DEPTH_CLEAR_VALUE, &depth_clear_val);
        try std.testing.expectEqual(@as(gl.GLfloat, 0.0), depth_clear_val);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT);
        drawQuad(u_z, u_color, -0.9, 0.0, 0.0, 1.0);
        try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, readCenter());

        gl_mod.clearDepth(1.5);
        gl.glGetFloatv(gl.GL_DEPTH_CLEAR_VALUE, &depth_clear_val);
        try std.testing.expectEqual(@as(gl.GLfloat, 1.0), depth_clear_val);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT);
        drawQuad(u_z, u_color, 0.9, 0.0, 0.0, 1.0);
        try std.testing.expectEqual([4]u8{ 0, 0, 255, 255 }, readCenter());

        // 4. Direct desktop glClearDepth(GLdouble) binding on macOS OpenGL 4.1 Core.
        if (comptime gl_mod.is_macos) {
            gl.glClearDepth(0.25);
            gl.glGetFloatv(gl.GL_DEPTH_CLEAR_VALUE, &depth_clear_val);
            try std.testing.expectEqual(@as(gl.GLfloat, 0.25), depth_clear_val);
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT);
            // NDC z = 0.0 -> window z = 0.5 (rejected vs 0.25); NDC z = -0.8 -> window z = 0.1 (passes vs 0.25).
            drawQuad(u_z, u_color, 0.0, 1.0, 0.0, 0.0);
            try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, readCenter());
            drawQuad(u_z, u_color, -0.8, 0.0, 1.0, 0.0);
            try std.testing.expectEqual([4]u8{ 0, 255, 0, 255 }, readCenter());
        }
    }

    // Checked after deferred FBO/program/VAO teardown so cleanup errors cannot slip through.
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}
