//! Headless EGL (Linux) / CGL (macOS) GPU regression tests compiled as a real `zig test`
//! binary (`builtin.is_test == true`) and linked via `linkHeadless`.
//! Kept out of `src/root.zig` so pure-CPU `zig build test` never links GL/EGL.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const gl_mod = kiln.gfx.gl;
const gl = gl_mod.c;
const DEMO_ATLAS = @embedFile("demo_atlas");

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

test "a failed EglHeadless.init leaves no context behind and the next init works" {
    // No GL implementation accepts this edge length, so the context comes up but its FBO cannot.
    const too_big = 1 << 24;
    for (0..4) |_| {
        try std.testing.expectError(error.FboIncomplete, kiln.headless.egl.EglHeadless.init(.{ .width = too_big, .height = 1 }));
        // Default caps mean no context is current.
        try std.testing.expectEqual(gl_mod.GlCaps{}, gl_mod.GlCaps.probe());
    }
    var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = 16, .height = 16 });
    defer egl.deinit();
    try std.testing.expect(gl_mod.GlCaps.probe().max_texture_size >= 4096);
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

    var app = DummyApp{};
    var driver = try kiln.headless.driver.HeadlessDriver.init(
        std.testing.allocator,
        .{ .width = 128, .height = 128, .dpr = 1.0 },
        DEMO_ATLAS,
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

test "HeadlessDriver GpuViewport describe() viewport_object inherits modal occlusion across annotated, unannotated, modal-hosted, nested, and open states (issue #41)" {
    const VpProbe = struct {
        obj_id: []const u8,
        obj_offset: [2]f32,
        obj_size: [2]f32 = .{ 60, 60 },
        emit_modal_flag: bool = false,
        downs: u32 = 0,
        describes: u32 = 0,

        fn prepare(_: *anyopaque, _: kiln.gfx.viewport.ViewportContext) kiln.gfx.viewport.CompositeResult {
            return .skip;
        }

        fn describe(raw: *anyopaque, vp: kiln.gfx.viewport.ViewportContext, out: *kiln.layout.semantics.SemanticWriter) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.describes += 1;
            out.emit(.{
                .id = self.obj_id,
                .role = .viewport_object,
                .label = self.obj_id,
                .modal = self.emit_modal_flag,
                .actions = .{ .click = true },
            }, .{
                .x = vp.logical.x + self.obj_offset[0],
                .y = vp.logical.y + self.obj_offset[1],
                .w = self.obj_size[0],
                .h = self.obj_size[1],
            });
        }

        fn onInput(raw: *anyopaque, input: kiln.gfx.viewport.ViewportInput) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (input.kind == .pointer_down) self.downs += 1;
            return true;
        }

        fn hooks(self: *@This()) kiln.gfx.viewport.ViewportHooks {
            return .{
                .ctx = self,
                .prepare = prepare,
                .describe = describe,
                .on_input = onInput,
            };
        }
    };

    const ModalVpApp = struct {
        show_modal: bool = false,
        show_nested_modal: bool = false,
        annotate_bg_vp: bool = true,
        anonymous_bg_vp: bool = false,
        annotate_modal_vp: bool = false,
        bg_vp: VpProbe = .{ .obj_id = "stage.camera_focus", .obj_offset = .{ 40, 40 }, .emit_modal_flag = true },
        modal_vp: VpProbe = .{ .obj_id = "modal.preview_focus", .obj_offset = .{ 20, 20 } },
        nested_vp: VpProbe = .{ .obj_id = "nested.preview_focus", .obj_offset = .{ 20, 20 } },

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }

        fn layout(raw: *anyopaque, l: *kiln.layout.clay.LayoutContext, sem: *kiln.layout.semantics.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const cl = kiln.layout.clay;
            const custom = kiln.layout.custom;

            cl.openElement(.{
                .id = cl.id("root"),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .backgroundColor = cl.rgba(16, 18, 24, 255),
            });

            const bg_custom = l.allocCustom(custom.CustomElement.gpuViewport(.{
                .id = 1,
                .hooks = self.bg_vp.hooks(),
                .retention = .dynamic,
            }));
            if (self.anonymous_bg_vp) {
                cl.openElement(.{
                    .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                    .custom = .{ .customData = bg_custom },
                });
                cl.closeElement();
            } else {
                const vp_id = cl.id("stage.viewport");
                cl.openElement(.{
                    .id = vp_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                    .custom = .{ .customData = bg_custom },
                });
                if (self.annotate_bg_vp) {
                    sem.annotate(vp_id, .{
                        .id = "stage.viewport",
                        .role = .viewport,
                        .label = "Stage Viewport",
                        .actions = .{ .click = true, .drag = true },
                    });
                }
                cl.closeElement();
            }

            if (self.show_modal) {
                const menu_id = cl.id("presets.menu");
                const btn_id = cl.id("preset.orbit");
                const modal_vp_id = cl.id("modal.preview_vp");
                const close_id = cl.id("presets.close");

                cl.openElement(.{
                    .id = menu_id,
                    .layout = .{
                        .sizing = .{ .width = cl.sizingFixed(260), .height = cl.sizingFixed(260) },
                        .padding = cl.paddingAll(12),
                        .layoutDirection = cl.c.CLAY_TOP_TO_BOTTOM,
                        .childGap = 8,
                    },
                    .backgroundColor = cl.rgba(28, 30, 38, 255),
                    .floating = .{ .offset = .{ .x = 180, .y = 80 }, .zIndex = 20, .attachTo = cl.c.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(menu_id, .{ .id = "presets.menu", .role = .dialog, .label = "Presets", .modal = true });

                cl.openElement(.{
                    .id = btn_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(180), .height = cl.sizingFixed(36) } },
                });
                sem.annotate(btn_id, .{ .id = "preset.orbit", .role = .button, .label = "Orbit", .actions = .{ .click = true } });
                cl.closeElement();

                const modal_custom = l.allocCustom(custom.CustomElement.gpuViewport(.{
                    .id = 2,
                    .hooks = self.modal_vp.hooks(),
                    .retention = .dynamic,
                }));
                cl.openElement(.{
                    .id = modal_vp_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(160), .height = cl.sizingFixed(110) } },
                    .custom = .{ .customData = modal_custom },
                });
                if (self.annotate_modal_vp) {
                    sem.annotate(modal_vp_id, .{
                        .id = "modal.preview_vp",
                        .role = .viewport,
                        .label = "Modal Preview",
                        .actions = .{ .click = true },
                    });
                }
                cl.closeElement();

                cl.openElement(.{
                    .id = close_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(100), .height = cl.sizingFixed(32) } },
                });
                sem.annotate(close_id, .{ .id = "presets.close", .role = .button, .label = "Close", .actions = .{ .click = true } });
                cl.closeElement();

                cl.closeElement();
            }

            if (self.show_nested_modal) {
                const nested_id = cl.id("confirm.dialog");
                const nested_vp_id = cl.id("nested.preview_vp");
                cl.openElement(.{
                    .id = nested_id,
                    .layout = .{
                        .sizing = .{ .width = cl.sizingFixed(200), .height = cl.sizingFixed(140) },
                        .padding = cl.paddingAll(10),
                    },
                    .backgroundColor = cl.rgba(40, 32, 36, 255),
                    .floating = .{ .offset = .{ .x = 240, .y = 140 }, .zIndex = 30, .attachTo = cl.c.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(nested_id, .{ .id = "confirm.dialog", .role = .dialog, .label = "Confirm", .modal = true });

                const nested_custom = l.allocCustom(custom.CustomElement.gpuViewport(.{
                    .id = 3,
                    .hooks = self.nested_vp.hooks(),
                    .retention = .dynamic,
                }));
                cl.openElement(.{
                    .id = nested_vp_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(120), .height = cl.sizingFixed(100) } },
                    .custom = .{ .customData = nested_custom },
                });
                cl.closeElement();
                cl.closeElement();
            }

            cl.closeElement();
        }
    };

    const JsonHelper = struct {
        fn findNode(root: std.json.Value, id: []const u8) ?std.json.ObjectMap {
            const nodes = root.object.get("nodes").?.array.items;
            for (nodes) |item| {
                const obj = item.object;
                if (std.mem.eql(u8, obj.get("id").?.string, id)) return obj;
            }
            return null;
        }
    };

    var app = ModalVpApp{};
    var driver = try kiln.headless.driver.HeadlessDriver.init(
        std.testing.allocator,
        .{ .width = 640, .height = 480, .dpr = 1.0 },
        null,
        .{ .ctx = &app, .update = ModalVpApp.update, .layout = ModalVpApp.layout },
    );
    defer driver.deinit();

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    while (gl.glGetError() != gl.GL_NO_ERROR) {}

    // Case 1: annotated GpuViewport painted before a visible `.modal = true` dialog. The dialog must
    // occlude both the viewport and the object its `describe()` hook projects, even though that
    // object claims `.modal` itself.
    app.show_modal = true;
    driver.stepOne();
    try std.testing.expect(app.bg_vp.describes >= 1);
    try std.testing.expect(app.modal_vp.describes >= 1);

    out.clearRetainingCapacity();
    try driver.handleCommandJson("{\"op\":\"snapshot\"}", &out.writer);
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
        defer parsed.deinit();
        const bg_vp_node = JsonHelper.findNode(parsed.value, "stage.viewport").?;
        const bg_obj_node = JsonHelper.findNode(parsed.value, "stage.camera_focus").?;
        const modal_node = JsonHelper.findNode(parsed.value, "presets.menu").?;
        const modal_obj_node = JsonHelper.findNode(parsed.value, "modal.preview_focus").?;
        try std.testing.expect(bg_vp_node.get("occluded").?.bool);
        try std.testing.expect(bg_obj_node.get("occluded").?.bool);
        try std.testing.expect(!modal_node.get("occluded").?.bool);
        try std.testing.expect(!modal_obj_node.get("occluded").?.bool);
    }

    // hitTest at `stage.camera_focus`'s center must NOT return `stage.camera_focus`.
    const bg_center = driver.semantics().find("stage.camera_focus").?.hitCenter();
    try std.testing.expect(driver.semantics().hitTest(bg_center[0], bg_center[1]) == null);

    // Agent `act` click on occluded `stage.camera_focus` must fail with `target_occluded`.
    app.bg_vp.downs = 0;
    out.clearRetainingCapacity();
    try driver.handleCommandJson("{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.camera_focus\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":false") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"target_occluded\"") != null);
    try std.testing.expectEqual(@as(u32, 0), app.bg_vp.downs);

    // Case 2: Modal-hosted GpuViewport (rendered INSIDE/AFTER `.modal = true` dialog) stays un-occluded,
    // hit-testable, and clickable even when unannotated and followed by another modal button.
    const modal_obj_center = driver.semantics().find("modal.preview_focus").?.hitCenter();
    try std.testing.expectEqualStrings("modal.preview_focus", driver.semantics().hitTest(modal_obj_center[0], modal_obj_center[1]).?.id);

    app.modal_vp.downs = 0;
    app.bg_vp.downs = 0;
    out.clearRetainingCapacity();
    try driver.handleCommandJson("{\"op\":\"act\",\"action\":\"click\",\"target\":\"modal.preview_focus\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 1), app.modal_vp.downs);
    try std.testing.expectEqual(@as(u32, 0), app.bg_vp.downs);

    // Case 3: Unannotated (and anonymous-ID) GpuViewport before a visible `.modal = true` dialog
    // still marks its projected `stage.camera_focus` as occluded.
    for ([_]bool{ false, true }) |anon| {
        app.annotate_bg_vp = false;
        app.anonymous_bg_vp = anon;
        app.show_modal = true;
        driver.stepOne();

        out.clearRetainingCapacity();
        try driver.handleCommandJson("{\"op\":\"snapshot\"}", &out.writer);
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
        defer parsed.deinit();
        try std.testing.expect(JsonHelper.findNode(parsed.value, "stage.viewport") == null);
        const bg_obj_node = JsonHelper.findNode(parsed.value, "stage.camera_focus").?;
        try std.testing.expect(bg_obj_node.get("occluded").?.bool);

        const c = driver.semantics().find("stage.camera_focus").?.hitCenter();
        try std.testing.expect(driver.semantics().hitTest(c[0], c[1]) == null);

        app.bg_vp.downs = 0;
        out.clearRetainingCapacity();
        try driver.handleCommandJson("{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.camera_focus\"}", &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"target_occluded\"") != null);
        try std.testing.expectEqual(@as(u32, 0), app.bg_vp.downs);
    }

    // Case 4: Nested modal dialog on top of first modal occludes BOTH background and first modal's
    // viewport objects while keeping the nested modal's viewport object un-occluded and clickable.
    app.annotate_bg_vp = true;
    app.anonymous_bg_vp = false;
    app.annotate_modal_vp = true;
    app.show_modal = true;
    app.show_nested_modal = true;
    driver.stepOne();

    try std.testing.expect(driver.semantics().find("stage.camera_focus").?.occluded);
    try std.testing.expect(driver.semantics().find("modal.preview_focus").?.occluded);
    try std.testing.expect(!driver.semantics().find("nested.preview_focus").?.occluded);

    app.modal_vp.downs = 0;
    out.clearRetainingCapacity();
    try driver.handleCommandJson("{\"op\":\"act\",\"action\":\"click\",\"target\":\"modal.preview_focus\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"target_occluded\"") != null);
    try std.testing.expectEqual(@as(u32, 0), app.modal_vp.downs);

    app.nested_vp.downs = 0;
    out.clearRetainingCapacity();
    try driver.handleCommandJson("{\"op\":\"act\",\"action\":\"click\",\"target\":\"nested.preview_focus\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 1), app.nested_vp.downs);

    // Case 5: No modal open -> background `stage.viewport` and `stage.camera_focus` are un-occluded,
    // hit-testable, and clickable.
    app.show_modal = false;
    app.show_nested_modal = false;
    app.bg_vp.emit_modal_flag = false;
    driver.stepOne();

    out.clearRetainingCapacity();
    try driver.handleCommandJson("{\"op\":\"snapshot\"}", &out.writer);
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
        defer parsed.deinit();
        try std.testing.expect(!JsonHelper.findNode(parsed.value, "stage.viewport").?.get("occluded").?.bool);
        try std.testing.expect(!JsonHelper.findNode(parsed.value, "stage.camera_focus").?.get("occluded").?.bool);
    }

    const open_center = driver.semantics().find("stage.camera_focus").?.hitCenter();
    try std.testing.expectEqualStrings("stage.camera_focus", driver.semantics().hitTest(open_center[0], open_center[1]).?.id);

    app.bg_vp.downs = 0;
    out.clearRetainingCapacity();
    try driver.handleCommandJson("{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.camera_focus\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 1), app.bg_vp.downs);

    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "ViewportInput.source propagates .agent through HeadlessDriver/AgentSession and defaults to .user on direct routing (issue #56)" {
    const SourceProbe = struct {
        events: [16]kiln.gfx.viewport.ViewportInput = undefined,
        count: usize = 0,
        last_prepare_time: f64 = -1.0,

        fn prepare(raw: *anyopaque, vp: kiln.gfx.viewport.ViewportContext) kiln.gfx.viewport.CompositeResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.last_prepare_time = vp.time_secs;
            return .skip;
        }
        fn onInput(raw: *anyopaque, input: kiln.gfx.viewport.ViewportInput) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.count < self.events.len) {
                self.events[self.count] = input;
                self.count += 1;
            }
            return true;
        }
        fn reset(self: *@This()) void {
            self.count = 0;
        }
        fn hooks(self: *@This()) kiln.gfx.viewport.ViewportHooks {
            return .{ .ctx = self, .prepare = prepare, .on_input = onInput };
        }
    };
    const ProbeApp = struct {
        vp: SourceProbe = .{},

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *kiln.layout.clay.LayoutContext, sem: *kiln.layout.semantics.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const cl = kiln.layout.clay;
            const custom = kiln.layout.custom;
            const vp_id = cl.id("stage.vp");
            cl.openElement(.{
                .id = cl.id("root"),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .backgroundColor = cl.rgba(16, 18, 24, 255),
            });
            cl.openElement(.{
                .id = vp_id,
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .custom = .{ .customData = l.allocCustom(custom.CustomElement.gpuViewport(.{
                    .id = 1,
                    .hooks = self.vp.hooks(),
                    .retention = .dynamic,
                })) },
            });
            sem.annotate(vp_id, .{
                .id = "stage.vp",
                .role = .viewport,
                .label = "Stage",
                .actions = .{ .click = true, .drag = true },
            });
            cl.closeElement();
            cl.closeElement();
        }
    };

    var app = ProbeApp{};
    var driver = try kiln.headless.driver.HeadlessDriver.init(
        std.testing.allocator,
        .{ .width = 200, .height = 200, .dpr = 1.0 },
        null,
        .{ .ctx = &app, .update = ProbeApp.update, .layout = ProbeApp.layout },
    );
    defer driver.deinit();

    while (gl.glGetError() != gl.GL_NO_ERROR) {}
    driver.stepOne();

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    // 1. Agent `act` drag (including move/down/drag steps/up) and wheel all carry `.agent`.
    app.vp.reset();
    try driver.handleCommandJson("{\"op\":\"act\",\"action\":\"drag\",\"target\":\"stage.vp\",\"from\":[0.5,0.5],\"dx\":180,\"dy\":0,\"steps\":2}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(usize, 5), app.vp.count); // move + down + 2 drag moves (one clamped out of bounds) + up
    for (app.vp.events[0..app.vp.count]) |ev| {
        try std.testing.expectEqual(kiln.host.types.InputSource.agent, ev.source);
    }

    app.vp.reset();
    out.clearRetainingCapacity();
    try driver.handleCommandJson("{\"op\":\"act\",\"action\":\"wheel\",\"target\":\"stage.vp\",\"dy\":-60}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(usize, 1), app.vp.count);
    try std.testing.expectEqual(kiln.host.types.InputSource.agent, app.vp.events[0].source);

    // 2. Direct `Renderer.routeViewportInput` and `routeViewportInputChecked` default to `.user` (including captured drag).
    app.vp.reset();
    try std.testing.expect(driver.renderer.routeViewportInput(.pointer_down, 100, 100, .{ 0, 0 }, 1, 0));
    try std.testing.expect(driver.renderer.routeViewportInputChecked(driver.layout_ctx, driver.semantics(), .pointer_down, 100, 100, .{ 0, 0 }, 1, 0));
    try std.testing.expect(driver.renderer.routeViewportInputChecked(driver.layout_ctx, driver.semantics(), .pointer_move, 260, 100, .{ 160, 0 }, 1, 0));
    try std.testing.expect(driver.renderer.routeViewportInputChecked(driver.layout_ctx, driver.semantics(), .pointer_up, 260, 100, .{ 0, 0 }, 1, 0));
    try std.testing.expectEqual(@as(usize, 4), app.vp.count);
    for (app.vp.events[0..app.vp.count]) |ev| {
        try std.testing.expectEqual(kiln.host.types.InputSource.user, ev.source);
    }

    // 3. Explicit `.programmatic` source propagates through both unchecked and checked (including captured drag).
    app.vp.reset();
    try std.testing.expect(driver.renderer.routeViewportInputWithSource(.wheel, 100, 100, .{ 0, 12 }, 0, 0, .programmatic));
    try std.testing.expect(driver.renderer.routeViewportInputCheckedWithSource(driver.layout_ctx, driver.semantics(), .pointer_down, 100, 100, .{ 0, 0 }, 1, 0, .programmatic));
    try std.testing.expect(driver.renderer.routeViewportInputCheckedWithSource(driver.layout_ctx, driver.semantics(), .pointer_move, 280, 100, .{ 180, 0 }, 1, 0, .programmatic));
    try std.testing.expect(driver.renderer.routeViewportInputCheckedWithSource(driver.layout_ctx, driver.semantics(), .pointer_up, 280, 100, .{ 0, 0 }, 1, 0, .programmatic));
    try std.testing.expectEqual(@as(usize, 4), app.vp.count);
    for (app.vp.events[0..app.vp.count]) |ev| {
        try std.testing.expectEqual(kiln.host.types.InputSource.programmatic, ev.source);
    }

    // 4. `HeadlessDriver` propagates `AgentSession.timeSecs()` (with `syncClock` offset) into `ViewportContext.time_secs`.
    driver.session.syncClock(42.5);
    driver.stepOne();
    try std.testing.expectApproxEqAbs(@as(f64, 42.5), app.vp.last_prepare_time, 1e-6);

    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "FrameRecorder streams every session-stepped frame top-down with GPU privacy masking" {
    const RecApp = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *kiln.layout.clay.LayoutContext, sem: *kiln.layout.semantics.SemanticTree) void {
            const cl = kiln.layout.clay;
            cl.openElement(.{ .id = cl.id("root"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .padding = cl.paddingAll(16), .childGap = 16 }, .backgroundColor = cl.rgba(200, 40, 40, 255) });
            inline for (.{ .{ "pin", .secret }, .{ "note", .hidden } }) |spec| {
                const eid = cl.id(spec[0]);
                cl.openElement(.{ .id = eid, .layout = .{ .sizing = .{ .width = cl.sizingFixed(40), .height = cl.sizingFixed(24) } }, .backgroundColor = cl.rgba(40, 200, 40, 255) });
                sem.annotate(eid, .{ .id = spec[0], .role = .input, .label = spec[0], .privacy = spec[1] });
                cl.closeElement();
            }
            cl.closeElement();
        }
    };
    var app: u8 = 0;
    const W = 160;
    const H = 80;
    var driver = try kiln.headless.driver.HeadlessDriver.init(std.testing.allocator, .{ .width = W, .height = H, .clear_color = .{ 0, 0, 1, 1 } }, null, .{ .ctx = &app, .update = RecApp.update, .layout = RecApp.layout });
    defer driver.deinit();
    var sink: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer sink.deinit();
    var rec = try kiln.headless.driver.FrameRecorder.init(std.testing.allocator, W, H, .rgba8, &sink.writer);
    defer rec.deinit();

    driver.stepOne(); // unrecorded: the fbo now holds unredacted private pixels
    // Leaked host GL state must not skip redaction.
    driver.egl.bind();
    gl.glColorMask(gl.GL_FALSE, gl.GL_FALSE, gl.GL_FALSE, gl.GL_FALSE);
    gl.glEnable(gl.GL_RASTERIZER_DISCARD);
    gl.glDrawBuffers(1, &@as(gl.GLenum, 0)); // GL_NONE
    gl.glReadBuffer(0);
    rec.capture(driver.egl.fbo, driver.egl.color_tex, W, H, 1.0, driver.semantics(), driver.clear_color);
    driver.recorder = &rec;
    driver.seekFrames(3);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try driver.handleCommandJson("{\"op\":\"seek\",\"frames\":3}", &out.writer); // agent multi-tick frames are recorded too
    driver.recorder = null;
    driver.stepOne(); // not recorded
    try std.testing.expectEqual(@as(u64, 7), try rec.finish());

    const frame_bytes = W * H * 4;
    try std.testing.expectEqual(7 * frame_bytes, sink.written().len);
    for (0..7) |f| {
        const px = sink.written()[f * frame_bytes ..][0..frame_bytes];
        const at = struct {
            fn get(buf: []const u8, x: usize, y: usize) [4]u8 {
                return buf[(y * W + x) * 4 ..][0..4].*;
            }
        }.get;
        try std.testing.expectEqual([4]u8{ 0x18, 0x18, 0x1c, 0xff }, at(px, 30, 20)); // secret: solid redaction, top rows
        try std.testing.expectEqual([4]u8{ 0, 0, 0xff, 0xff }, at(px, 85, 20)); // hidden: clear color
        const bg = at(px, 30, 70); // public background stays intact (renderer dither allows +-2)
        for (bg[0..3], [3]u8{ 200, 40, 40 }) |got, want| try std.testing.expect(@abs(@as(i16, got) - want) <= 2);
    }
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "consumer callbacks leaking GL state cannot corrupt Kiln draws, replays, uploads, or readback" {
    const sampler_gl = struct {
        extern "c" fn glGenSamplers(n: gl.GLsizei, samplers: [*c]gl.GLuint) void;
        extern "c" fn glDeleteSamplers(n: gl.GLsizei, samplers: [*c]const gl.GLuint) void;
        extern "c" fn glSamplerParameteri(sampler: gl.GLuint, pname: gl.GLenum, param: gl.GLint) void;
    };
    const desktop_gl = if (gl_mod.is_macos) struct {
        const GL_FRONT_AND_BACK: gl.GLenum = 0x0408;
        const GL_LINE: gl.GLenum = 0x1B01;
        const GL_UNPACK_SWAP_BYTES: gl.GLenum = 0x0CF0;
        const GL_PACK_SWAP_BYTES: gl.GLenum = 0x0D00;
        extern "c" fn glPolygonMode(face: gl.GLenum, mode: gl.GLenum) void;
    } else struct {};
    const Leak = struct {
        const GL_MIN = 0x8007;
        const caps = [_]gl.GLenum{
            gl.GL_DEPTH_TEST,         gl.GL_STENCIL_TEST,    gl.GL_CULL_FACE,
            gl.GL_RASTERIZER_DISCARD, gl.GL_SAMPLE_COVERAGE, gl.GL_SAMPLE_ALPHA_TO_COVERAGE,
        };
        buf: gl.GLuint = 0,
        sampler: gl.GLuint = 0,

        fn all(self: @This()) void {
            gl.glColorMask(gl.GL_FALSE, gl.GL_FALSE, gl.GL_FALSE, gl.GL_FALSE);
            inline for (caps) |cap| gl.glEnable(cap);
            if (comptime gl_mod.is_macos) desktop_gl.glPolygonMode(desktop_gl.GL_FRONT_AND_BACK, desktop_gl.GL_LINE);
            gl.glEnable(gl.GL_SCISSOR_TEST);
            gl.glScissor(0, 0, 1, 1);
            gl.glBlendEquation(GL_MIN);
            hideColorBuffer();
            for (0..9) |unit| gl.glBindSampler(@intCast(unit), self.sampler);
            pixelStore(self.buf);
        }

        fn hideColorBuffer() void {
            gl.glDrawBuffers(1, &@as(gl.GLenum, 0)); // GL_NONE
            gl.glReadBuffer(0);
        }

        fn pixelStore(buf: gl.GLuint) void {
            gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, buf);
            gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, buf);
            if (comptime gl_mod.is_macos) {
                gl.glPixelStorei(desktop_gl.GL_PACK_SWAP_BYTES, 1);
                gl.glPixelStorei(desktop_gl.GL_UNPACK_SWAP_BYTES, 1);
            }
            inline for (.{
                .{ gl.GL_PACK_ALIGNMENT, 8 },   .{ gl.GL_UNPACK_ALIGNMENT, 8 },
                .{ gl.GL_PACK_ROW_LENGTH, 7 },  .{ gl.GL_UNPACK_ROW_LENGTH, 7 },
                .{ gl.GL_PACK_SKIP_ROWS, 1 },   .{ gl.GL_UNPACK_SKIP_ROWS, 1 },
                .{ gl.GL_PACK_SKIP_PIXELS, 1 }, .{ gl.GL_UNPACK_SKIP_PIXELS, 1 },
            }) |p| gl.glPixelStorei(p[0], p[1]);
        }
    };
    const Stage = enum { prepare, composite, pass_draw, app_draw };
    const LeakApp = struct {
        const App = @This();
        stage: Stage = .prepare,
        leak: Leak = .{},
        fired: u32 = 0,
        kiln_vaos_seen: u32 = 0,
        show_image: bool = false,
        pass: kiln.gfx.pass.CustomPass = undefined,

        fn hit(self: *App, at: Stage) void {
            if (self.stage != at) return;
            self.fired += 1;
            var vao: gl.GLint = 0;
            gl.glGetIntegerv(gl.GL_VERTEX_ARRAY_BINDING, &vao);
            if (vao != 0) self.kiln_vaos_seen += 1;
            self.leak.all();
        }
        fn prepare(raw: *anyopaque, _: kiln.gfx.viewport.ViewportContext) kiln.gfx.viewport.CompositeResult {
            @as(*App, @ptrCast(@alignCast(raw))).hit(.prepare);
            return .direct_draw;
        }
        fn composite(raw: *anyopaque, _: kiln.gfx.viewport.ViewportContext) void {
            @as(*App, @ptrCast(@alignCast(raw))).hit(.composite);
        }
        fn emit(raw: *anyopaque, r: *kiln.gfx.renderer.Renderer, box: kiln.gfx.viewport.LogicalRect, _: u32, _: ?*const anyopaque, _: *const kiln.gfx.pass.PassFrame) void {
            r.queuePassInstance(&@as(*App, @ptrCast(@alignCast(raw))).pass, box, &@as([4]u8, @splat(0)));
        }
        fn passDraw(raw: *anyopaque, _: kiln.gfx.pass.PassRun, _: *const kiln.gfx.pass.PassFrame) void {
            @as(*App, @ptrCast(@alignCast(raw))).hit(.pass_draw);
        }
        fn appDraw(raw: *anyopaque, _: kiln.gfx.viewport.LogicalRect) void {
            @as(*App, @ptrCast(@alignCast(raw))).hit(.app_draw);
        }
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *kiln.layout.clay.LayoutContext, _: *kiln.layout.semantics.SemanticTree) void {
            const self: *App = @ptrCast(@alignCast(raw));
            const cl = kiln.layout.clay;
            const custom = kiln.layout.custom;
            cl.openElement(.{ .id = cl.id("root"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } }, .backgroundColor = cl.rgba(16, 20, 28, 255) });
            cl.openElement(.{
                .id = cl.id("leaky"),
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(40), .height = cl.sizingFixed(40) } },
                .custom = .{ .customData = l.allocCustom(switch (self.stage) {
                    .prepare, .composite => custom.CustomElement.gpuViewport(.{
                        .id = 1,
                        .hooks = .{ .ctx = self, .prepare = prepare, .composite = composite },
                        .retention = .{ .keyed = 1 },
                    }),
                    .pass_draw => custom.CustomElement.customPass(&self.pass, null),
                    .app_draw => custom.CustomElement.appCustom(.{ .ctx = self, .draw = appDraw }),
                }) },
            });
            // Painted after (and overlapping) the leaking element, so it lands in a later batch.
            cl.openElement(.{ .id = cl.id("badge"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(20), .height = cl.sizingFixed(20) } }, .backgroundColor = cl.rgba(40, 200, 40, 255) });
            cl.closeElement();
            cl.closeElement();
            if (self.show_image) {
                cl.openElement(.{ .id = cl.id("img"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(20), .height = cl.sizingFixed(20) } }, .image = .{ .imageData = l.allocCustom(custom.Image{ .key = "leak/img" }) } });
                cl.closeElement();
            }
            cl.closeElement();
        }
    };
    const near = struct {
        fn check(want: [3]u8, got: [4]u8) !void {
            for (want, got[0..3]) |w, g| if (@abs(@as(i16, w) - g) > 2) return std.testing.expectEqual(want, got[0..3].*);
        }
    }.check;
    const BADGE = [3]u8{ 40, 200, 40 };
    const ROOT = [3]u8{ 16, 20, 28 };

    var app = LeakApp{};
    app.pass = .{ .ctx = &app, .instance_stride = 4, .emit = LeakApp.emit, .draw = LeakApp.passDraw };
    const W = 96;
    const H = 64;
    var driver = try kiln.headless.driver.HeadlessDriver.init(std.testing.allocator, .{ .width = W, .height = H }, null, .{ .ctx = &app, .update = LeakApp.update, .layout = LeakApp.layout });
    defer driver.deinit();
    gl.glGenBuffers(1, &app.leak.buf);
    defer gl.glDeleteBuffers(1, &app.leak.buf);
    gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, app.leak.buf);
    gl.glBufferData(gl.GL_PIXEL_PACK_BUFFER, W * H * 8, null, gl.GL_STREAM_READ);
    gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, 0);
    sampler_gl.glGenSamplers(1, &app.leak.sampler);
    defer sampler_gl.glDeleteSamplers(1, &app.leak.sampler);
    sampler_gl.glSamplerParameteri(app.leak.sampler, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
    sampler_gl.glSamplerParameteri(app.leak.sampler, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST);
    while (gl.glGetError() != gl.GL_NO_ERROR) {}

    for (std.enums.values(Stage)) |stage| {
        app.stage = stage;
        app.fired = 0;
        driver.stepOne();
        try std.testing.expectEqual(@as(u32, 1), app.fired);
        try near(BADGE, driver.probePixel(10, 10));
        try near(ROOT, driver.probePixel(60, 50));
        for (Leak.caps) |cap| {
            try std.testing.expectEqual(@as(gl.GLboolean, gl.GL_FALSE), gl.glIsEnabled(cap));
        }
        try std.testing.expect(driver.renderer.retainedFrameValid());
        // The host may run any GL between frames too. Start from red so a replay that draws nothing shows.
        gl.glClearColor(1, 0, 0, 1);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
        app.leak.all();
        driver.renderer.replayStable(.{ 0, 0, 0, 1 });
        try std.testing.expectEqual(@as(u32, if (stage == .prepare) 1 else 2), app.fired); // replay never reruns `prepare`
        try near(BADGE, driver.probePixel(10, 10));
        try near(ROOT, driver.probePixel(60, 50));
        // This frame starts with a Kiln VAO still bound by the replay.
        driver.stepOne();
        try std.testing.expectEqual(@as(u32, 0), app.kiln_vaos_seen);
    }

    // Every readback path ignores leaked pack state instead of writing past its client buffer.
    Leak.pixelStore(app.leak.buf);
    const rgba = try kiln.headless.png.readFramebufferRgba(std.testing.allocator, driver.egl.fbo, W, H);
    defer std.testing.allocator.free(rgba);
    if (comptime gl_mod.is_macos) {
        var swap: gl.GLint = 1;
        gl.glGetIntegerv(desktop_gl.GL_PACK_SWAP_BYTES, &swap);
        try std.testing.expectEqual(@as(gl.GLint, 0), swap);
    }
    try near(BADGE, rgba[(10 * W + 10) * 4 ..][0..4].*);
    try near(ROOT, rgba[(H * W - 1) * 4 ..][0..4].*);
    var ring = try kiln.headless.readback.ReadbackRing.init(std.testing.allocator, W, H, .rgba8);
    defer ring.deinit();
    Leak.pixelStore(app.leak.buf);
    try std.testing.expectEqual(null, try ring.pushAndPop(driver.egl.fbo));
    try std.testing.expectEqualSlices(u8, rgba, (try ring.flushLast()).?);

    // The GPU pack pass ignores a leaked mipmapping sampler, which would make its source texture incomplete.
    var nv12 = try kiln.headless.readback.ReadbackRing.init(std.testing.allocator, W, H, .nv12);
    defer nv12.deinit();
    if (nv12.enableGpuQuantPack()) {
        var first: [W * H * 3 / 2]u8 = undefined;
        _ = try nv12.pushTextureAndPop(driver.egl.color_tex, driver.egl.fbo);
        @memcpy(&first, (try nv12.flushLast()).?);
        sampler_gl.glSamplerParameteri(app.leak.sampler, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR);
        gl.glBindSampler(0, app.leak.sampler);
        _ = try nv12.pushTextureAndPop(driver.egl.color_tex, driver.egl.fbo);
        try std.testing.expectEqualSlices(u8, &first, (try nv12.flushLast()).?);
    }

    // Uploads ignore leaked unpack state, and the leaked NEAREST samplers never replace the texture's LINEAR filter.
    Leak.pixelStore(app.leak.buf);
    _ = try driver.renderer.textures.uploadRgba("leak/img", 2, 1, &.{ 255, 0, 0, 255, 0, 0, 255, 255 }, .{ .mipmaps = false });
    if (comptime gl_mod.is_macos) {
        var swap: gl.GLint = 1;
        gl.glGetIntegerv(desktop_gl.GL_UNPACK_SWAP_BYTES, &swap);
        try std.testing.expectEqual(@as(gl.GLint, 0), swap);
    }
    app.show_image = true;
    driver.stepOne();
    try near(.{ 255, 0, 0 }, driver.probePixel(42, 10));
    try near(.{ 0, 0, 255 }, driver.probePixel(57, 10));
    const mid = driver.probePixel(49, 10);
    try std.testing.expect(mid[0] > 64 and mid[0] < 192 and mid[2] > 64 and mid[2] < 192);

    // Resizing reallocates the FBO texture without sourcing it from the leaked (too small) unpack buffer.
    Leak.pixelStore(app.leak.buf);
    gl.glPixelStorei(gl.GL_UNPACK_ROW_LENGTH, 0);
    try driver.resize(W * 4, H * 4, 1.0);
    driver.stepOne();
    try near(BADGE, driver.probePixel(10, 10));
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "InitOptions.upload decides alone whether the atlas is uploaded, and uploaded glyphs reach the framebuffer" {
    const TextAtlas = kiln.text.atlas.TextAtlas;
    const TextApp = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *kiln.layout.clay.LayoutContext, _: *kiln.layout.semantics.SemanticTree) void {
            const cl = kiln.layout.clay;
            cl.openElement(.{ .id = cl.id("root"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } }, .backgroundColor = cl.rgba(0, 0, 0, 255) });
            cl.text("KILN", .{ .textColor = cl.rgba(255, 255, 255, 255), .fontId = 1, .fontSize = 36 });
            cl.closeElement();
        }
    };

    // Asking for an upload without a context is an error, never a silently blank atlas.
    try std.testing.expectError(error.NoGlContext, TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = true }));

    var app: u8 = 0;
    const W = 128;
    const H = 64;
    var driver = try kiln.headless.driver.HeadlessDriver.init(std.testing.allocator, .{ .width = W, .height = H }, DEMO_ATLAS, .{ .ctx = &app, .update = TextApp.update, .layout = TextApp.layout });
    defer driver.deinit();
    while (gl.glGetError() != gl.GL_NO_ERROR) {}

    const metrics_only = try TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = false });
    defer metrics_only.deinit();
    try std.testing.expectEqual(@as(gl.GLuint, 0), metrics_only.tex_id);
    if (@hasDecl(gl, "glTexStorage2D")) {
        // A texture GL rejects is an error too, and leaves no name behind.
        const width = metrics_only.width;
        defer metrics_only.width = width;
        metrics_only.width = 1 << 20;
        try std.testing.expectError(error.GlAtlasUploadFailed, metrics_only.uploadGl(true));
        try std.testing.expectEqual(@as(gl.GLuint, 0), metrics_only.tex_id);
    }

    const atlas = driver.renderer.text_atlas.?;
    const uploaded = atlas.tex_id;
    try std.testing.expect(uploaded != 0);
    try std.testing.expectEqual(@hasDecl(gl, "glTexStorage2D") and driver.renderer.caps.has_r11_eac, atlas.uploaded_compressed);

    // Both the live-caps upload and the GL_R8 fallback must put real coverage on screen.
    const fallback = try TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = true, .use_r11_eac = false });
    defer fallback.deinit();
    try std.testing.expect(fallback.tex_id != 0 and !fallback.uploaded_compressed);
    defer atlas.tex_id = uploaded;
    for ([_]gl.GLuint{ uploaded, fallback.tex_id }) |tex| {
        atlas.tex_id = tex;
        driver.stepOne();
        const rgba = try kiln.headless.png.readFramebufferRgba(std.testing.allocator, driver.egl.fbo, W, H);
        defer std.testing.allocator.free(rgba);
        var lit: usize = 0;
        var dark: usize = 0;
        var i: usize = 0;
        while (i < rgba.len) : (i += 4) {
            if (rgba[i] > 200) lit += 1;
            if (rgba[i] < 8) dark += 1;
        }
        // Strokes of four 36 px capitals: well above noise, and far from a solid quad.
        try std.testing.expect(lit > 200 and lit < W * H / 4);
        try std.testing.expect(dark > W * H / 2);
    }
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "ProgramCache reads back what it wrote, stays on the directory it opened, and never follows symlinks" {
    const shaders = kiln.gfx.shaders;
    var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = 16, .height = 16 });
    defer egl.deinit();
    const caps = gl_mod.GlCaps.probe();
    if (!caps.has_program_binary) return error.SkipZigTest; // always on macOS

    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const dir_a = try std.fs.path.join(alloc, &.{ root, "a" }); // created by the cache itself
    defer alloc.free(dir_a);
    defer shaders.setCacheDir("");

    const Link = struct {
        fn once(cache: *shaders.ProgramCache) !void {
            const prog = try cache.link(shaders.SDF_RECT_VERT_SRC, shaders.SDF_RECT_FRAG_SRC);
            gl.glDeleteProgram(prog);
        }
        /// Links once on a fresh cache and returns `{hits, misses}`.
        fn fresh(c: gl_mod.GlCaps) ![2]usize {
            var cache = shaders.ProgramCache.init(std.testing.allocator, c);
            defer cache.deinit(true);
            try std.testing.expect(cache.enabled);
            try once(&cache);
            return .{ cache.hits, cache.misses };
        }
    };

    // Retargeting (or disabling) the global directory after init must not move a live cache.
    shaders.setCacheDir(dir_a);
    {
        var cache = shaders.ProgramCache.init(alloc, caps);
        defer cache.deinit(true);
        try tmp.dir.createDir(io, "b", .default_dir);
        const dir_b = try std.fs.path.join(alloc, &.{ root, "b" });
        defer alloc.free(dir_b);
        shaders.setCacheDir(dir_b);
        try Link.once(&cache);
        try std.testing.expectEqual([2]usize{ 0, 1 }, .{ cache.hits, cache.misses });
        try Link.once(&cache);
        try std.testing.expectEqual([2]usize{ 1, 1 }, .{ cache.hits, cache.misses });
    }
    try std.testing.expectEqual([2]usize{ 0, 1 }, try Link.fresh(caps)); // "b" was still empty
    shaders.setCacheDir(dir_a);
    try std.testing.expectEqual([2]usize{ 1, 0 }, try Link.fresh(caps));

    // A symlinked entry is neither loaded nor written through; the save replaces the link.
    var a = try tmp.dir.openDir(io, "a", .{ .iterate = true });
    defer a.close(io);
    var name_buf: [64]u8 = undefined;
    var entry: []const u8 = "";
    var it = a.iterate();
    while (try it.next(io)) |e| {
        try std.testing.expect(entry.len == 0); // exactly one file: no leftover `.tmp`
        entry = try std.fmt.bufPrint(&name_buf, "{s}", .{e.name});
    }
    try std.testing.expect(std.mem.startsWith(u8, entry, "ksh1_") and std.mem.endsWith(u8, entry, ".bin"));
    const good = try a.readFileAlloc(io, entry, alloc, .unlimited);
    defer alloc.free(good);
    try tmp.dir.writeFile(io, .{ .sub_path = "outside.bin", .data = good });
    try a.deleteFile(io, entry);
    try a.symLink(io, "../outside.bin", entry, .{});
    try std.testing.expectEqual([2]usize{ 0, 1 }, try Link.fresh(caps));
    try std.testing.expectEqual([2]usize{ 1, 0 }, try Link.fresh(caps));
    const outside = try tmp.dir.readFileAlloc(io, "outside.bin", alloc, .unlimited);
    defer alloc.free(outside);
    try std.testing.expectEqualSlices(u8, good, outside);

    // A truncated entry is relinked and repaired rather than trusted.
    try a.writeFile(io, .{ .sub_path = entry, .data = good[0 .. good.len / 2] });
    try std.testing.expectEqual([2]usize{ 0, 1 }, try Link.fresh(caps));
    try std.testing.expectEqual([2]usize{ 1, 0 }, try Link.fresh(caps));

    // A symlinked or unopenable directory disables the cache instead of redirecting it.
    try tmp.dir.symLink(io, "a", "link", .{});
    for ([_][]const u8{ "link", "outside.bin", "missing/child" }) |name| {
        const path = try std.fs.path.join(alloc, &.{ root, name });
        defer alloc.free(path);
        shaders.setCacheDir(path);
        var cache = shaders.ProgramCache.init(alloc, caps);
        defer cache.deinit(true);
        try std.testing.expect(!cache.enabled);
        try Link.once(&cache);
    }
}

// -----------------------------------------------------------------------------
// GPU pixel regression gates: premultiplied translucent borders & viewport blits,
// per-side borders, single-axis clips, HiDPI dpr=1.5/2.0 AA & text, deferred
// texture deletion, floating-root privacy redaction, and clipped cards.
// -----------------------------------------------------------------------------

extern fn glIsTexture(gl.GLuint) callconv(.c) gl.GLboolean;

const PixelRig = struct {
    egl: kiln.headless.egl.EglHeadless,
    r: *kiln.gfx.renderer.Renderer,
    w: i32,
    h: i32,

    fn init(w: i32, h: i32, dpr: f32, atlas: ?[]const u8) !PixelRig {
        var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = w, .height = h, .format = .rgba8 });
        errdefer egl.deinit();
        const lw = @as(f32, @floatFromInt(w)) / dpr;
        const lh = @as(f32, @floatFromInt(h)) / dpr;
        const r = try kiln.gfx.renderer.Renderer.init(std.testing.allocator, .{
            .fb_width = w,
            .fb_height = h,
            .logical_width = lw,
            .logical_height = lh,
        }, atlas);
        r.setMainFbo(egl.fbo);
        return .{ .egl = egl, .r = r, .w = w, .h = h };
    }

    fn deinit(self: *PixelRig) void {
        self.r.deinit();
        self.egl.deinit();
    }

    fn draw(self: *PixelRig, cmds: []kiln.layout.clay.c.Clay_RenderCommand, dpr: f32) void {
        const g: f32 = 20.0 / 255.0;
        self.r.render(
            .{ .capacity = @intCast(cmds.len), .length = @intCast(cmds.len), .internalArray = cmds.ptr },
            .{
                .logical_w = @as(f32, @floatFromInt(self.w)) / dpr,
                .logical_h = @as(f32, @floatFromInt(self.h)) / dpr,
                .fb_w = self.w,
                .fb_h = self.h,
                .dpr = dpr,
                .clear_color = .{ g, g, g, 1 },
            },
        );
    }

    fn px(self: *PixelRig, x: i32, y: i32) [4]u8 {
        return kiln.headless.png.probePixel(self.egl.fbo, self.w, self.h, x, y);
    }
};

fn testCmdAt(kind: kiln.layout.clay.c.Clay_RenderCommandType, x: f32, y: f32, w: f32, h: f32) kiln.layout.clay.c.Clay_RenderCommand {
    var c = std.mem.zeroes(kiln.layout.clay.c.Clay_RenderCommand);
    c.commandType = kind;
    c.boundingBox = .{ .x = x, .y = y, .width = w, .height = h };
    return c;
}

fn testRectCmd(x: f32, y: f32, w: f32, h: f32, col: [4]f32) kiln.layout.clay.c.Clay_RenderCommand {
    var k = testCmdAt(kiln.layout.clay.c.CLAY_RENDER_COMMAND_TYPE_RECTANGLE, x, y, w, h);
    k.renderData = .{ .rectangle = .{ .backgroundColor = .{ .r = col[0], .g = col[1], .b = col[2], .a = col[3] } } };
    return k;
}

fn testBorderCmd(w: kiln.layout.clay.c.Clay_BorderWidth, a: f32) kiln.layout.clay.c.Clay_RenderCommand {
    var k = testCmdAt(kiln.layout.clay.c.CLAY_RENDER_COMMAND_TYPE_BORDER, 8, 8, 48, 48);
    k.renderData = .{ .border = .{ .color = .{ .r = 255, .g = 255, .b = 255, .a = a }, .width = w } };
    return k;
}

fn expectNearU8(want: i32, got: u8, tol: i32) !void {
    if (@abs(want - @as(i32, got)) > tol) return error.TestExpectedEqual;
}

test "translucent SDF borders blend once in premultiplied space (hollow, filled, transparent clear)" {
    var rig = try PixelRig.init(64, 64, 1.0, null);
    defer rig.deinit();

    var hollow = [_]kiln.layout.clay.c.Clay_RenderCommand{testBorderCmd(.{ .left = 4, .right = 4, .top = 4, .bottom = 4 }, 40)};
    rig.draw(&hollow, 1.0);
    try expectNearU8(57, rig.px(10, 30)[0], 2);
    try expectNearU8(20, rig.px(30, 30)[0], 0);

    var filled = [_]kiln.layout.clay.c.Clay_RenderCommand{ testRectCmd(8, 8, 48, 48, .{ 100, 100, 100, 255 }), hollow[0] };
    rig.draw(&filled, 1.0);
    try expectNearU8(124, rig.px(10, 30)[0], 2);

    // Transparent clear preserves premultiplied RGB <= A invariant and outer glow.
    var elem = kiln.layout.custom.CustomElement{ .kind = .sdf_rect, .payload = .{ .sdf_rect = .{
        .fill_top = .{ 1, 1, 1, 0.5 },
        .fill_bottom = .{ 1, 1, 1, 0.5 },
        .glow_color = .{ 1, 1, 1 },
        .glow_strength = 0.8,
        .glow_spread = 12,
    } } };
    var k = [_]kiln.layout.clay.c.Clay_RenderCommand{testCmdAt(kiln.layout.clay.c.CLAY_RENDER_COMMAND_TYPE_CUSTOM, 16, 16, 32, 32)};
    k[0].renderData = .{ .custom = .{ .customData = &elem } };
    rig.r.render(.{ .capacity = 1, .length = 1, .internalArray = &k }, .{ .logical_w = 64, .logical_h = 64, .fb_w = 64, .fb_h = 64, .transparent_clear = true });
    try expectNearU8(128, rig.px(32, 32)[3], 2);
    var glowing: usize = 0;
    for (0..64) |y| for (0..64) |x| {
        const p = rig.px(@intCast(x), @intCast(y));
        try std.testing.expect(p[0] <= @as(u16, p[3]) + 1);
        if (x < 14 and p[3] > 8) glowing += 1;
    };
    try std.testing.expect(glowing > 50);
}

test "per-side Clay borders (including rounded 3-sided tab) and single-axis Clay clips" {
    var rig = try PixelRig.init(64, 64, 1.0, null);
    defer rig.deinit();

    var top_only = [_]kiln.layout.clay.c.Clay_RenderCommand{testBorderCmd(.{ .top = 2 }, 255)};
    rig.draw(&top_only, 1.0);
    try expectNearU8(255, rig.px(30, 9)[0], 2);
    for ([_][2]i32{ .{ 8, 30 }, .{ 55, 30 }, .{ 30, 55 }, .{ 30, 11 } }) |p| try expectNearU8(20, rig.px(p[0], p[1])[0], 2);

    var asymmetric = [_]kiln.layout.clay.c.Clay_RenderCommand{testBorderCmd(.{ .left = 4, .right = 3, .top = 2, .bottom = 5 }, 40)};
    rig.draw(&asymmetric, 1.0);
    for ([_][2]i32{ .{ 8, 8 }, .{ 55, 8 }, .{ 8, 55 }, .{ 55, 55 }, .{ 9, 30 }, .{ 30, 53 } }) |p| try expectNearU8(57, rig.px(p[0], p[1])[0], 2);

    // 3-sided rounded tab (top, left, right = 2; bottom = 0; radius = 8) must draw top corner arcs.
    // Circle center is (16, 16), outer r=8, inner r=6: pixel (10, 11) center (10.5, 11.5) sits at r=7.11.
    var tab = [_]kiln.layout.clay.c.Clay_RenderCommand{testBorderCmd(.{ .left = 2, .right = 2, .top = 2, .bottom = 0 }, 255)};
    tab[0].renderData.border.cornerRadius = .{ .topLeft = 8, .topRight = 8, .bottomLeft = 0, .bottomRight = 0 };
    rig.draw(&tab, 1.0);
    try expectNearU8(255, rig.px(10, 11)[0], 5); // top-left rounded arc center
    try expectNearU8(255, rig.px(53, 11)[0], 5); // top-right rounded arc center
    try expectNearU8(20, rig.px(8, 8)[0], 2); // outside top-left rounded arc
    try expectNearU8(20, rig.px(30, 55)[0], 2); // bottom remains open

    // Translucent 4/4/4/1 r=8 alpha=40 must blend corner pixels once (57, never 86).
    var trans_rounded = [_]kiln.layout.clay.c.Clay_RenderCommand{testBorderCmd(.{ .left = 4, .right = 4, .top = 4, .bottom = 1 }, 40)};
    trans_rounded[0].renderData.border.cornerRadius = .{ .topLeft = 8, .topRight = 8, .bottomLeft = 8, .bottomRight = 8 };
    rig.draw(&trans_rounded, 1.0);
    try expectNearU8(57, rig.px(15, 8)[0], 3);
    try expectNearU8(57, rig.px(30, 8)[0], 3);

    // Thick border with smaller radius (8/8/8/0 r=4) must have zero corner/strip gap.
    var thick_r4 = [_]kiln.layout.clay.c.Clay_RenderCommand{testBorderCmd(.{ .left = 8, .right = 8, .top = 8, .bottom = 0 }, 255)};
    thick_r4[0].renderData.border.cornerRadius = .{ .topLeft = 4, .topRight = 4, .bottomLeft = 0, .bottomRight = 0 };
    rig.draw(&thick_r4, 1.0);
    for ([_][2]i32{ .{ 9, 13 }, .{ 10, 14 }, .{ 53, 14 } }) |p| try expectNearU8(255, rig.px(p[0], p[1])[0], 3);

    var s = testCmdAt(kiln.layout.clay.c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START, 16, 16, 16, 16);
    s.renderData = .{ .clip = .{ .vertical = true } };
    var clipped = [_]kiln.layout.clay.c.Clay_RenderCommand{
        s,
        testRectCmd(0, 0, 64, 64, .{ 200, 200, 200, 255 }),
        testCmdAt(kiln.layout.clay.c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END, 0, 0, 0, 0),
    };
    rig.draw(&clipped, 1.0);
    try expectNearU8(200, rig.px(60, 20)[0], 1);
    try expectNearU8(20, rig.px(20, 40)[0], 0);
}

test "premultiplied GpuViewport blits and deferred mid-emit texture deletion" {
    const Vp = struct {
        tex: gl.GLuint,
        premul: bool,
        fn prepare(raw: *anyopaque, _: kiln.gfx.viewport.ViewportContext) kiln.gfx.viewport.CompositeResult {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return .{ .texture = .{ .tex_id = s.tex, .premultiplied = s.premul, .opacity = 0.5, .corner_radius = @splat(16) } };
        }
    };
    const Swap = struct {
        first: gl.GLuint = 0,
        alive_in_emit: bool = false,
        fn emit(raw: *anyopaque, r: *kiln.gfx.renderer.Renderer, box: kiln.gfx.viewport.LogicalRect, _: u32, _: ?*const anyopaque, _: *const kiln.gfx.pass.PassFrame) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            r.queueImage(box, .{ .key = "swap" }, @splat(255), @splat(0));
            _ = r.textures.uploadRgba("swap", 1, 1, &.{ 0, 0, 255, 255 }, .{ .mipmaps = false }) catch unreachable;
            s.alive_in_emit = glIsTexture(s.first) == gl.GL_TRUE;
        }
    };

    var rig = try PixelRig.init(64, 64, 1.0, null);
    defer rig.deinit();

    const t = try rig.r.textures.uploadRgba("vp", 1, 1, &.{ 100, 100, 100, 255 }, .{ .mipmaps = false });
    for ([_]bool{ true, false }) |premul| {
        var vp = Vp{ .tex = t.tex_id, .premul = premul };
        var e = kiln.layout.custom.CustomElement{ .kind = .gpu_viewport, .payload = .{ .gpu_viewport = .{ .id = 1, .hooks = .{ .ctx = &vp, .prepare = Vp.prepare } } } };
        var k = [_]kiln.layout.clay.c.Clay_RenderCommand{testCmdAt(kiln.layout.clay.c.CLAY_RENDER_COMMAND_TYPE_CUSTOM, 8, 8, 48, 48)};
        k[0].renderData = .{ .custom = .{ .customData = &e } };
        rig.draw(&k, 1.0);
        try expectNearU8(60, rig.px(32, 32)[0], 1);
        try expectNearU8(20, rig.px(8, 8)[0], 0);
    }

    const swap_tex = try rig.r.textures.uploadRgba("swap", 1, 1, &.{ 255, 0, 0, 255 }, .{ .mipmaps = false });
    var swap = Swap{ .first = swap_tex.tex_id };
    const pass = kiln.gfx.pass.CustomPass{ .ctx = &swap, .emit = Swap.emit };
    var pe = kiln.layout.custom.CustomElement.customPass(&pass, null);
    var pk = [_]kiln.layout.clay.c.Clay_RenderCommand{testCmdAt(kiln.layout.clay.c.CLAY_RENDER_COMMAND_TYPE_CUSTOM, 8, 8, 48, 48)};
    pk[0].renderData = .{ .custom = .{ .customData = &pe } };
    rig.draw(&pk, 1.0);
    try std.testing.expectEqual([4]u8{ 255, 0, 0, 255 }, rig.px(32, 32));
    try std.testing.expect(swap.alive_in_emit);
    try std.testing.expect(glIsTexture(swap_tex.tex_id) == gl.GL_FALSE);
    try std.testing.expect(!rig.r.retainedFrameValid());
}

test "HiDPI dpr=1.5 and dpr=2.0 device-pixel AA and 2x native glyph sampling" {
    // dpr = 1.5 device-pixel AA edge check (logical 16..32 => device 24..48)
    {
        var rig = try PixelRig.init(96, 96, 1.5, null);
        defer rig.deinit();
        var c = [_]kiln.layout.clay.c.Clay_RenderCommand{testRectCmd(16, 16, 16, 16, .{ 255, 255, 255, 255 })};
        rig.draw(&c, 1.5);
        try expectNearU8(255, rig.px(24, 36)[0], 3);
        try expectNearU8(20, rig.px(23, 36)[0], 3);
    }

    // dpr = 2.0 device-pixel AA + 2x face sampling (14 px logical -> 28 px baked face)
    {
        var rig = try PixelRig.init(64, 64, 2.0, DEMO_ATLAS);
        defer rig.deinit();
        var rect = [_]kiln.layout.clay.c.Clay_RenderCommand{testRectCmd(8, 8, 16, 16, .{ 255, 255, 255, 255 })};
        rig.draw(&rect, 2.0);
        try expectNearU8(255, rig.px(16, 32)[0], 3);
        try expectNearU8(20, rig.px(15, 32)[0], 3);

        var tk = [_]kiln.layout.clay.c.Clay_RenderCommand{testCmdAt(kiln.layout.clay.c.CLAY_RENDER_COMMAND_TYPE_TEXT, 2, 2, 28, 18)};
        tk[0].renderData = .{ .text = .{
            .stringContents = .{ .length = 2, .chars = "Hi", .baseChars = "Hi" },
            .textColor = .{ .r = 255, .g = 255, .b = 255, .a = 255 },
            .fontId = 0,
            .fontSize = 14,
        } };
        rig.draw(&tk, 2.0);
        const atlas = rig.r.text_atlas.?;
        try std.testing.expectEqual(@as(f32, 28), atlas.pickFaceForDpr(0, 14, 2.0).face.px);
        const bmp = try kiln.text.atlas.inflateAtlasBitmap(std.testing.allocator, try kiln.text.atlas.parseAtlasBlob(DEMO_ATLAS));
        defer std.testing.allocator.free(bmp);
        const inst = rig.r.text_instances.items[0];
        const u: usize = @intFromFloat(@round(inst.uv[0] * @as(f32, @floatFromInt(atlas.width))));
        const v: usize = @intFromFloat(@round(inst.uv[1] * @as(f32, @floatFromInt(atlas.height))));
        const x0: i32 = @intFromFloat(@round(inst.pos[0] * 2));
        const y0: i32 = @intFromFloat(@round(inst.pos[1] * 2));
        const h: usize = @intFromFloat(@round((inst.pos[3] - inst.pos[1]) * 2));
        const w: usize = @intFromFloat(@round((inst.pos[2] - inst.pos[0]) * 2));
        for (0..h) |y| for (0..w) |x| {
            const cov: f32 = @as(f32, @floatFromInt(bmp[(v + y) * atlas.width + u + x])) / 255.0;
            try expectNearU8(@intFromFloat(@round(20 + 235 * cov)), rig.px(x0 + @as(i32, @intCast(x)), y0 + @as(i32, @intCast(y)))[0], 3);
        };
    }
}

test "floating secret element outside clipped parent is fully redacted in GPU snapshot probes" {
    const FloatSecretApp = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *kiln.layout.clay.LayoutContext, sem: *kiln.layout.semantics.SemanticTree) void {
            const cl = kiln.layout.clay;
            cl.openElement(.{
                .id = cl.id("root"),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .backgroundColor = cl.rgba(10, 10, 10, 255),
            });
            // Small clipped container at (0,0,40,40)
            cl.openElement(.{
                .id = cl.id("small.clip"),
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(40), .height = cl.sizingFixed(40) } },
                .clip = .{ .horizontal = true, .vertical = true },
            });
            // Floating secret element extending well outside (0..40) with CLIP_TO_NONE
            const sec_id = cl.id("float.secret");
            cl.openElement(.{
                .id = sec_id,
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(100), .height = cl.sizingFixed(40) } },
                .backgroundColor = cl.rgba(255, 0, 255, 255),
                .floating = .{
                    .offset = .{ .x = 20, .y = 60 },
                    .zIndex = 10,
                    .attachTo = cl.c.CLAY_ATTACH_TO_PARENT,
                    .clipTo = cl.c.CLAY_CLIP_TO_NONE,
                },
            });
            sem.annotate(sec_id, .{ .id = "float.secret", .role = .input, .label = "Secret", .value = "top-secret", .privacy = .secret });
            cl.closeElement();
            cl.closeElement();
            cl.closeElement();
        }
    };

    var app = FloatSecretApp{};
    var driver = try kiln.headless.driver.HeadlessDriver.init(
        std.testing.allocator,
        .{ .width = 160, .height = 120, .dpr = 1.0 },
        null,
        .{ .ctx = &app, .update = FloatSecretApp.update, .layout = FloatSecretApp.layout },
    );
    defer driver.deinit();
    driver.stepOne();

    // Probe pixel at (90, 80) — inside the floating secret box but OUTSIDE the (0..40) clipped parent.
    // Unmasked paint is magenta (255, 0, 255); privacy redaction must mask it to dark hatch!
    const raw_px = kiln.headless.png.probePixel(driver.egl.fbo, 160, 120, 90, 80);
    try std.testing.expect(raw_px[0] > 240 and raw_px[2] > 240);

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try driver.handleCommandJson("{\"op\":\"snapshot\",\"probes\":[[90,80]]}", &out.writer);
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
    defer parsed.deinit();
    const probe_px = parsed.value.object.get("probes").?.array.items[0].array.items;
    // Must be masked dark hatch (<= 0x2e), NEVER magenta 255!
    try std.testing.expect(probe_px[0].integer < 64);
    try std.testing.expect(probe_px[2].integer < 64);
}

test "clipped cards render with zero bleed outside clip bounds" {
    var rig = try PixelRig.init(320, 240, 1.0, DEMO_ATLAS);
    defer rig.deinit();
    const cl = kiln.layout.clay;
    const layout = try cl.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240, .max_elements = 512 }, kiln.text.atlas.TextAtlas.measureCallback, rig.r.text_atlas.?);
    defer layout.deinit();

    layout.beginLayout();
    cl.openElement(.{ .id = cl.id("root"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .layoutDirection = cl.c.CLAY_TOP_TO_BOTTOM, .childGap = 4, .padding = cl.paddingAll(4) }, .backgroundColor = cl.rgba(10, 10, 10, 255) });
    for (0..4) |row| {
        cl.openElement(.{ .id = cl.idIndexed("row", @intCast(row)), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(48) }, .layoutDirection = cl.c.CLAY_LEFT_TO_RIGHT, .childGap = 4 } });
        for (0..4) |col| {
            const idx = row * 4 + col;
            cl.openElement(.{
                .id = cl.idIndexed("card", @intCast(idx)),
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(72), .height = cl.sizingFixed(48) } },
                .backgroundColor = cl.rgba(30, 40, 60, 255),
                .clip = .{ .horizontal = true, .vertical = true },
            });
            cl.openElement(.{ .id = cl.idIndexed("overflow", @intCast(idx)), .layout = .{ .sizing = .{ .width = cl.sizingFixed(140), .height = cl.sizingFixed(80) } }, .backgroundColor = cl.rgba(255, 0, 0, 255) });
            cl.closeElement();
            cl.closeElement();
        }
        cl.closeElement();
    }
    cl.closeElement();
    const cmds = layout.endLayout();
    rig.r.render(cmds, .{ .logical_w = 320, .logical_h = 240, .fb_w = 320, .fb_h = 240, .clear_color = .{ 10.0 / 255.0, 10.0 / 255.0, 10.0 / 255.0, 1.0 } });

    // Gap between card 0 (x=4..76) and card 1 (x=80..152) at x=78, y=24 must remain dark background (10), not red (255)!
    const gap_px = rig.px(78, 24);
    try expectNearU8(10, gap_px[0], 2);
    // Inside card 0 at (20, 24) must be red (255).
    const card_px = rig.px(20, 24);
    try expectNearU8(255, card_px[0], 2);
}
