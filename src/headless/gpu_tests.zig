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
