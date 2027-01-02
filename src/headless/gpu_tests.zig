//! Headless EGL (Linux) / CGL (macOS) GPU regression tests compiled as a real `zig test`
//! binary (`builtin.is_test == true`) and linked via `linkHeadless`.
//! Kept out of `src/root.zig` so pure-CPU `zig build test` never links GL/EGL.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const kiln_agent = @import("kiln-agent");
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
            for (0..2) |slot| gl.glBindBufferBase(gl.GL_UNIFORM_BUFFER, @intCast(slot), self.buf);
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
        const u: usize = inst.uv_q[0] / 4;
        const v: usize = inst.uv_q[1] / 4;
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

// -----------------------------------------------------------------------------
// Textured passes, instanced scrims, offset glows, live-clock replay, diagnostics.
// -----------------------------------------------------------------------------

const custom_mod = kiln.layout.custom;
const clay_c = kiln.layout.clay.c;
const Renderer = kiln.gfx.renderer.Renderer;
const LogicalRect = kiln.gfx.viewport.LogicalRect;
const PassFrame = kiln.gfx.pass.PassFrame;
const PassRun = kiln.gfx.pass.PassRun;

fn testCustomCmd(x: f32, y: f32, w: f32, h: f32, elem: *custom_mod.CustomElement) clay_c.Clay_RenderCommand {
    var k = testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_CUSTOM, x, y, w, h);
    k.renderData = .{ .custom = .{ .customData = elem } };
    return k;
}

fn smoothstep(e0: f32, e1: f32, x: f32) f32 {
    const t = std.math.clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/// Solid-colour textured quads whose instance mixes every supported attribute shape.
const TexturedQuads = struct {
    const COUNT = 10;
    const Instance = extern struct { pos: [2]f32, size: [3]f32, gain: f32, tint: [4]u8, slots: [4]u8 };
    const VERT =
        \\#version 300 es
        \\precision highp float;
        \\layout(location = 0) in vec2 aPos;
        \\layout(location = 1) in vec3 aSize;
        \\layout(location = 2) in float aGain;
        \\layout(location = 3) in vec4 aTint;
        \\layout(location = 4) in vec4 aSlots;
        \\uniform vec2 uVirtualRes;
        \\flat out vec4 vMul;
        \\flat out int vSlot;
        \\void main() {
        \\    vec2 c = vec2(gl_VertexID == 1 || gl_VertexID == 2 || gl_VertexID == 4, gl_VertexID == 2 || gl_VertexID == 4 || gl_VertexID == 5);
        \\    vec2 px = aPos + c * aSize.xy * aSize.z;
        \\    gl_Position = vec4(px.x / uVirtualRes.x * 2.0 - 1.0, 1.0 - px.y / uVirtualRes.y * 2.0, 0.0, 1.0);
        \\    vMul = vec4(aTint.rgb * aGain, aTint.a);
        \\    vSlot = int(aSlots.x * 255.0 + 0.5);
        \\}
    ;
    const FRAG =
        \\#version 300 es
        \\precision highp float;
        \\uniform sampler2D uTex[8];
        \\flat in vec4 vMul;
        \\flat in int vSlot;
        \\out vec4 fragColor;
        \\void main() {
        \\    vec4 t;
        \\    switch (vSlot) {
        \\        case 0: t = textureLod(uTex[0], vec2(0.5), 0.0); break;
        \\        case 1: t = textureLod(uTex[1], vec2(0.5), 0.0); break;
        \\        case 2: t = textureLod(uTex[2], vec2(0.5), 0.0); break;
        \\        case 3: t = textureLod(uTex[3], vec2(0.5), 0.0); break;
        \\        case 4: t = textureLod(uTex[4], vec2(0.5), 0.0); break;
        \\        case 5: t = textureLod(uTex[5], vec2(0.5), 0.0); break;
        \\        case 6: t = textureLod(uTex[6], vec2(0.5), 0.0); break;
        \\        default: t = textureLod(uTex[7], vec2(0.5), 0.0); break;
        \\    }
        \\    fragColor = t * vMul;
        \\}
    ;

    pass: kiln.gfx.pass.CustomPass = undefined,
    separate: bool,
    prog: gl.GLuint = 0,
    vao: gl.GLuint = 0,
    accepted: [COUNT]bool = @splat(false),
    slots: [COUNT]u8 = @splat(0xff),
    rejects_ok: bool = false,
    runs: [8]PassRun = undefined,
    run_count: usize = 0,
    units_ok: bool = true,

    fn key(buf: []u8, i: usize) []const u8 {
        return std.fmt.bufPrint(buf, "tq/{d}", .{i}) catch unreachable;
    }

    fn color(i: usize) [4]u8 {
        return .{ @intCast(10 + i * 24), @intCast(250 - i * 21), @intCast(40 + i * 13), 255 };
    }

    fn box(i: usize) LogicalRect {
        return .{ .x = @as(f32, @floatFromInt(i)) * 12.0 + 2.0, .y = 4, .w = 8, .h = 8 };
    }

    fn queue(self: *@This(), r: *Renderer, b: LogicalRect, name: []const u8, slot: *u8) bool {
        var inst = Instance{ .pos = .{ b.x, b.y }, .size = .{ b.w / 2, b.h / 2, 2 }, .gain = 1, .tint = @splat(255), .slots = @splat(0xff) };
        defer slot.* = inst.slots[0];
        return r.queuePassInstanceTextured(&self.pass, b, std.mem.asBytes(&inst), &.{name}, inst.slots[0..1]);
    }

    fn emit(raw: *anyopaque, r: *Renderer, _: LogicalRect, _: u32, _: ?*const anyopaque, _: *const PassFrame) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        var buf: [16]u8 = undefined;
        for (0..COUNT) |i| self.accepted[i] = r.isVisible(box(i)) and self.queue(r, box(i), key(&buf, i), &self.slots[i]);

        var slot: u8 = 0;
        const off = LogicalRect{ .x = -50, .y = 4, .w = 8, .h = 8 };
        const empty = LogicalRect{ .x = 4, .y = 4, .w = 0, .h = 8 };
        const bytes: [@sizeOf(Instance)]u8 = @splat(0);
        const nine: [9][]const u8 = @splat("tq/0");
        var out: [9]u8 = undefined;
        self.rejects_ok = !r.isVisible(off) and !r.isVisible(empty) and
            !self.queue(r, off, "tq/0", &slot) and
            !self.queue(r, box(0), "tq/missing", &slot) and
            !r.queuePassInstanceChecked(&self.pass, off, &bytes) and
            !r.queuePassInstanceTextured(&self.pass, box(0), &bytes, &nine, &out) and
            !r.queuePassInstanceTextured(&self.pass, box(0), &bytes, nine[0..2], out[0..1]);
    }

    fn draw(raw: *anyopaque, run: PassRun, frame: *const PassFrame) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        if (self.prog == 0) {
            self.prog = frame.program_cache.link(VERT, FRAG) catch return;
            kiln.gfx.pass.initVao(Instance, &self.vao, self.separate);
            gl.glUseProgram(self.prog);
            const units = [8]gl.GLint{ 1, 2, 3, 4, 5, 6, 7, 8 };
            gl.glUniform1iv(gl.glGetUniformLocation(self.prog, "uTex"), 8, &units);
        }
        for (run.textures[0..run.texture_count], 1..) |want, unit| {
            var got: gl.GLint = 0;
            gl.glActiveTexture(@as(gl.GLenum, gl.GL_TEXTURE0) + @as(gl.GLenum, @intCast(unit)));
            gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D, &got);
            self.units_ok = self.units_ok and got == @as(gl.GLint, @intCast(want));
        }
        gl.glUseProgram(self.prog);
        gl.glUniform2f(gl.glGetUniformLocation(self.prog, "uVirtualRes"), frame.logical_w, frame.logical_h);
        kiln.gfx.pass.bindRun(Instance, self.vao, run, self.separate);
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(run.instance_count));
        self.runs[self.run_count] = run;
        self.run_count += 1;
    }

    fn expectPixels(rig: *PixelRig) !void {
        for (0..COUNT) |i| {
            const x: i32 = @intFromFloat(box(i).x);
            for ([_][2]i32{ .{ x, 4 }, .{ x + 7, 11 } }) |p| try std.testing.expectEqual(color(i), rig.px(p[0], p[1]));
            try std.testing.expectEqual([4]u8{ 20, 20, 20, 255 }, rig.px(x + 8, 8));
        }
    }
};

test "textured CustomPass splits past 8 textures, binds units 1..8, and is invalidated by texture changes" {
    for ([_]bool{ true, false }) |separate| {
        var rig = try PixelRig.init(128, 16, 1.0, null);
        defer rig.deinit();
        const r = rig.r;
        // `false` is the GLES 3.0 / macOS GL 4.1 attribute-pointer path; it works on every context.
        var tq = TexturedQuads{ .separate = separate and r.caps.separate_vertex_bindings };
        tq.pass = .{ .ctx = &tq, .instance_stride = @sizeOf(TexturedQuads.Instance), .emit = TexturedQuads.emit, .draw = TexturedQuads.draw };
        defer {
            gl.glDeleteProgram(tq.prog);
            gl.glDeleteVertexArrays(1, &tq.vao);
        }
        var buf: [16]u8 = undefined;
        for (0..TexturedQuads.COUNT) |i| {
            _ = try r.textures.uploadRgba(TexturedQuads.key(&buf, i), 1, 1, &TexturedQuads.color(i), .{ .mipmaps = false });
        }
        var elem = custom_mod.CustomElement.customPass(&tq.pass, null);
        var k = [_]clay_c.Clay_RenderCommand{testCustomCmd(0, 0, 128, 16, &elem)};
        var diag = kiln.gfx.renderer.Diagnostics{};
        r.setDiagnostics(&diag);
        rig.draw(&k, 1.0);

        try std.testing.expectEqual(@as([10]bool, @splat(true)), tq.accepted);
        try std.testing.expect(tq.rejects_ok and tq.units_ok);
        try std.testing.expectEqual([10]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1 }, tq.slots);
        try std.testing.expectEqual(@as(usize, 2), tq.run_count);
        try std.testing.expectEqual([2]u8{ 8, 2 }, .{ tq.runs[0].texture_count, tq.runs[1].texture_count });
        try std.testing.expectEqual([2]u32{ 8, 2 }, .{ tq.runs[0].instance_count, tq.runs[1].instance_count });
        try std.testing.expectEqual(@as(usize, 1), diag.flush_texture_slots);
        try TexturedQuads.expectPixels(&rig);

        // A retained replay binds the same textures without re-running emit.
        try std.testing.expect(r.retainedFrameValid());
        r.replayStable(.{ 20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1 });
        try std.testing.expectEqual(@as(usize, 4), tq.run_count);
        try std.testing.expect(tq.units_ok and std.meta.eql(tq.runs[0..2].*, tq.runs[2..4].*));
        try TexturedQuads.expectPixels(&rig);

        // Replacing a texture kills its recorded name: an ungated replay skips the runs.
        _ = try r.textures.uploadRgba("tq/3", 1, 1, &.{ 1, 2, 3, 255 }, .{ .mipmaps = false });
        try std.testing.expect(!r.retainedFrameValid() and !r.retainedGeometryValid());
        try std.testing.expectEqual(.textures_mutated, r.replayInvalidationCause());
        r.replayStable(.{ 0, 0, 0, 1 });
        try std.testing.expectEqual(@as(usize, 4), tq.run_count);
        try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, rig.px(5, 8));
        rig.draw(&k, 1.0);
        try std.testing.expectEqual([4]u8{ 1, 2, 3, 255 }, rig.px(@as(i32, @intFromFloat(TexturedQuads.box(3).x)) + 4, 8));
        try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
    }
}

test "scrims batch with SDF rects in one draw and match the standalone scrim shader" {
    var rig = try PixelRig.init(160, 64, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    const boxes = [2][4]f32{ .{ 8, 8, 40, 48 }, .{ 64, 8, 80, 48 } };
    const top = [4]f32{ 1, 0, 0, 1 };
    const bottom = [4]f32{ 0, 0, 1, 51.0 / 255.0 };

    var elems: [2]custom_mod.CustomElement = undefined;
    var k: [4]clay_c.Clay_RenderCommand = undefined;
    k[0] = testRectCmd(0, 0, 4, 4, .{ 255, 255, 255, 255 });
    for (boxes, 0..) |b, i| {
        elems[i] = .scrim(.{ .color_top = top, .color_bottom = bottom, .horizontal = i == 1 });
        k[1 + i] = testCustomCmd(b[0], b[1], b[2], b[3], &elems[i]);
    }
    k[3] = testRectCmd(156, 60, 4, 4, .{ 255, 255, 255, 255 });
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(@as(usize, 1), r.draws);
    for ([_][2]i32{ .{ 1, 1 }, .{ 158, 62 } }) |p| try expectNearU8(255, rig.px(p[0], p[1])[0], 1);

    var got: [2][80 * 48][4]u8 = undefined;
    for (boxes, 0..) |b, i| {
        const w: usize = @intFromFloat(b[2]);
        for (0..48) |y| for (0..w) |x| {
            const p = rig.px(@as(i32, @intFromFloat(b[0])) + @as(i32, @intCast(x)), 8 + @as(i32, @intCast(y)));
            got[i][y * 80 + x] = p;
            const t = smoothstep(0, 1, if (i == 1) (@as(f32, @floatFromInt(x)) + 0.5) / b[2] else (@as(f32, @floatFromInt(y)) + 0.5) / b[3]);
            const a = top[3] + (bottom[3] - top[3]) * t;
            for (0..3) |c| {
                const straight = top[c] + (bottom[c] - top[c]) * t;
                try expectNearU8(@intFromFloat(@round(255.0 * straight * a + 20.0 * (1.0 - a))), p[c], 2);
            }
        };
        // Hard edges: the neighbours just outside the box are untouched.
        const x0: i32 = @intFromFloat(b[0]);
        for ([_][2]i32{ .{ x0 - 1, 30 }, .{ x0 + @as(i32, @intCast(w)), 30 }, .{ x0 + 4, 7 }, .{ x0 + 4, 56 } }) |p| {
            try std.testing.expectEqual([4]u8{ 20, 20, 20, 255 }, rig.px(p[0], p[1]));
        }
    }

    // `SCRIM_FRAG_SRC` is no longer linked by the renderer: draw it by hand as the reference.
    const prog = try r.program_cache.linkQuad(kiln.gfx.shaders.SCRIM_FRAG_SRC);
    defer gl.glDeleteProgram(prog);
    rig.draw(k[0..0], 1.0);
    gl.glUseProgram(prog);
    gl.glBindVertexArray(r.quad_vao);
    gl.glUniform2f(gl.glGetUniformLocation(prog, "uVirtualRes"), 160, 64);
    gl.glUniform4f(gl.glGetUniformLocation(prog, "uColorA"), top[0], top[1], top[2], top[3]);
    gl.glUniform4f(gl.glGetUniformLocation(prog, "uColorB"), bottom[0], bottom[1], bottom[2], bottom[3]);
    for (boxes, 0..) |b, i| {
        gl.glUniform4f(gl.glGetUniformLocation(prog, "uRect"), b[0], b[1], b[2], b[3]);
        gl.glUniform1f(gl.glGetUniformLocation(prog, "uHorizontal"), @floatFromInt(i));
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 6);
        for (0..48) |y| for (0..@as(usize, @intFromFloat(b[2]))) |x| {
            const want = rig.px(@as(i32, @intFromFloat(b[0])) + @as(i32, @intCast(x)), 8 + @as(i32, @intCast(y)));
            // Both are dithered, but the straight-alpha path rounds before blending, this one after.
            for (want, got[i][y * 80 + x]) |wc, gc| try expectNearU8(wc, gc, 2);
        };
    }
}

test "SDF glow_offset draws an unclipped drop shadow and glow strength above 1 survives packing" {
    const Case = struct { offset: [2]f32, strength: f32 = 1, spread: f32 = 12 };
    var rig = try PixelRig.init(112, 112, 1.0, null);
    defer rig.deinit();
    for ([_]Case{
        .{ .offset = .{ 8, 10 } },
        .{ .offset = .{ -20, 3 }, .strength = 0.6 },
        .{ .offset = .{ 0, 0 }, .strength = 1.75 },
    }) |case| {
        var elem = custom_mod.CustomElement.sdfRect(.{
            .fill_top = .{ 0, 1, 0, 1 },
            .fill_bottom = .{ 0, 1, 0, 1 },
            .glow_color = .{ 1, 1, 1 },
            .glow_strength = case.strength,
            .glow_spread = case.spread,
            .glow_offset = case.offset,
        });
        var k = [_]clay_c.Clay_RenderCommand{testCustomCmd(40, 40, 32, 32, &elem)};
        rig.draw(&k, 1.0);
        const centred = case.offset[0] == 0 and case.offset[1] == 0;
        for (0..112) |y| for (0..112) |x| {
            const px = @as(f32, @floatFromInt(x)) + 0.5;
            const py = @as(f32, @floatFromInt(y)) + 0.5;
            const got = rig.px(@intCast(x), @intCast(y));
            if (@max(@abs(px - 56), @abs(py - 56)) < 16) {
                try expectNearU8(255, got[1], 3); // edge pixels carry the AA band
                try expectNearU8(0, got[0], 4);
                continue;
            }
            const qx = @max(@abs(px - 56 - case.offset[0]) - 16, 0);
            const qy = @max(@abs(py - 56 - case.offset[1]) - 16, 0);
            const d = @sqrt(qx * qx + qy * qy);
            // A centred glow keeps its historical quad, which ends at `spread`.
            const cut = centred and @max(qx, qy) > case.spread;
            const glow = if (cut) 0 else @exp(-d / (case.spread * 0.42)) * (1 - smoothstep(case.spread * 0.55, case.spread * 1.15, d));
            const a = @min(glow * case.strength, 1);
            try expectNearU8(@intFromFloat(@round(255 * a + 20 * (1 - a))), got[0], 3);
        };
        if (case.offset[0] == 8) {
            try std.testing.expect(rig.px(76, 78)[0] > 240); // down-right: under the shadow box
            try std.testing.expectEqual([4]u8{ 20, 20, 20, 255 }, rig.px(33, 33)); // up-left: untouched
        }
    }
}

/// Consumer-owned 1x1 render target whose colour follows the clock; leaks GL state on purpose.
const ClockViewport = struct {
    fbo: gl.GLuint = 0,
    tex: gl.GLuint = 0,
    prepares: usize = 0,
    last: ?kiln.gfx.viewport.ViewportContext = null,
    /// Replaced from inside `prepare()` when set.
    mutate: ?*Renderer = null,

    fn init(self: *ClockViewport) void {
        gl.glGenTextures(1, &self.tex);
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, 1, 1, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
        gl.glGenFramebuffers(1, &self.fbo);
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo);
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self.tex, 0);
    }

    fn deinit(self: *ClockViewport) void {
        gl.glDeleteFramebuffers(1, &self.fbo);
        gl.glDeleteTextures(1, &self.tex);
    }

    fn prepare(raw: *anyopaque, vp: kiln.gfx.viewport.ViewportContext) kiln.gfx.viewport.CompositeResult {
        const self: *ClockViewport = @ptrCast(@alignCast(raw));
        self.prepares += 1;
        self.last = vp;
        if (self.mutate) |r| _ = r.textures.uploadRgba("img", 1, 1, &.{ 0, 0, 255, 255 }, .{ .mipmaps = false }) catch unreachable;
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo);
        gl.glClearColor(@floatCast(vp.time_secs), 0, 0, 1);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
        gl.glEnable(gl.GL_SCISSOR_TEST);
        gl.glScissor(0, 0, 1, 1);
        gl.glColorMask(gl.GL_FALSE, gl.GL_FALSE, gl.GL_FALSE, gl.GL_FALSE);
        return .{ .texture = .{ .tex_id = self.tex } };
    }

    fn element(self: *ClockViewport, id: u32, retention: @FieldType(kiln.gfx.viewport.GpuViewport, "retention")) custom_mod.CustomElement {
        return .gpuViewport(.{ .id = id, .hooks = .{ .ctx = self, .prepare = prepare }, .retention = retention });
    }
};

/// Fills its clip with green = `frame.time_secs`.
const ClockPass = struct {
    emits: usize = 0,
    last: ?PassFrame = null,
    pass: kiln.gfx.pass.CustomPass = undefined,

    fn emit(raw: *anyopaque, r: *Renderer, box: LogicalRect, _: u32, _: ?*const anyopaque, _: *const PassFrame) void {
        const self: *ClockPass = @ptrCast(@alignCast(raw));
        self.emits += 1;
        r.queuePassInstance(&self.pass, box, std.mem.asBytes(&[4]f32{ box.x, box.y, box.w, box.h }));
    }

    fn draw(raw: *anyopaque, _: PassRun, frame: *const PassFrame) void {
        const self: *ClockPass = @ptrCast(@alignCast(raw));
        self.last = frame.*;
        gl.glEnable(gl.GL_SCISSOR_TEST);
        gl.glScissor(16, 0, 16, 16);
        gl.glClearColor(0, @floatCast(frame.time_secs), 0, 1);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
    }
};

test "replayStableEx and replayPatchedEx rerun viewports with a live clock and no relayout" {
    var rig = try PixelRig.init(80, 16, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    var live = ClockViewport{};
    live.init();
    defer live.deinit();
    var keyed = ClockViewport{};
    keyed.init();
    defer keyed.deinit();
    var cp = ClockPass{};
    cp.pass = .{ .ctx = &cp, .instance_stride = 16, .emit = ClockPass.emit, .draw = ClockPass.draw, .retention = .dynamic };
    _ = try r.textures.uploadRgba("img", 1, 1, &.{ 9, 99, 199, 255 }, .{ .mipmaps = false });
    var image = custom_mod.Image{ .key = "img" };

    var elems = [_]custom_mod.CustomElement{ live.element(1, .dynamic), .customPass(&cp.pass, null), keyed.element(2, .{ .keyed = 7 }) };
    var k: [5]clay_c.Clay_RenderCommand = undefined;
    for (&elems, 0..) |*e, i| k[i] = testCustomCmd(@floatFromInt(i * 16), 0, 16, 16, e);
    k[3] = testRectCmd(48, 0, 16, 16, .{ 255, 255, 255, 255 });
    k[3].id = 77;
    k[4] = testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_IMAGE, 64, 0, 16, 16);
    k[4].renderData = .{ .image = .{ .imageData = &image } };
    rig.draw(&k, 1.0); // time 0
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, rig.px(8, 8));
    try std.testing.expect(!r.retainedFrameValid() and r.retainedGeometryValid());
    try std.testing.expectEqual(.dynamic_content, r.replayInvalidationCause());

    const clear = [4]f32{ 0, 0, 0, 1 };
    r.replayStableEx(.{ .clear_color = clear, .time_secs = 0.4, .dt_secs = 0.25, .frame_index = 12 });
    try std.testing.expectEqual([4]u8{ 102, 0, 0, 255 }, rig.px(8, 8));
    try std.testing.expectEqual([4]u8{ 0, 102, 0, 255 }, rig.px(24, 8));
    try std.testing.expectEqual([4]u8{ 9, 99, 199, 255 }, rig.px(72, 8));
    try std.testing.expectEqual([3]usize{ 2, 1, 1 }, .{ live.prepares, keyed.prepares, cp.emits });
    try std.testing.expectEqual(@as(u64, 12), live.last.?.frame_index);
    try std.testing.expectEqual(@as(f32, 0.25), live.last.?.dt_secs);
    try std.testing.expect(cp.last.?.replay and cp.last.?.frame_index == 12 and cp.last.?.dt_secs == 0.25);

    r.patchRectColor(r.findRectSlot(77).?, .{ 0, 0, 255, 255 }, .{ 0, 0, 255, 255 });
    r.replayPatchedEx(.{ .clear_color = clear, .time_secs = 0.8 });
    try std.testing.expectEqual([4]u8{ 204, 0, 0, 255 }, rig.px(8, 8));
    try std.testing.expectEqual([4]u8{ 0, 204, 0, 255 }, rig.px(24, 8));
    try std.testing.expectEqual([4]u8{ 0, 0, 255, 255 }, rig.px(56, 8));
    try std.testing.expectEqual(@as(u64, 12), live.last.?.frame_index); // null keeps the last value

    // Opting out moves the clock but leaves the viewport alone, and so do the plain replays.
    r.replayStableEx(.{ .clear_color = clear, .time_secs = 0.2, .rerun_viewports = false });
    try std.testing.expectEqual([4]u8{ 204, 0, 0, 255 }, rig.px(8, 8));
    try std.testing.expectEqual([4]u8{ 0, 51, 0, 255 }, rig.px(24, 8));
    r.replayStable(clear);
    try std.testing.expectEqual([4]u8{ 0, 51, 0, 255 }, rig.px(24, 8));
    try std.testing.expectEqual([3]usize{ 3, 1, 1 }, .{ live.prepares, keyed.prepares, cp.emits });

    // A keyed viewport only reruns once invalidated.
    r.invalidateViewport(2);
    for (0..2) |_| r.replayStableEx(.{ .clear_color = clear, .time_secs = 0.6 });
    try std.testing.expectEqual([2]usize{ 5, 2 }, .{ live.prepares, keyed.prepares });
    try std.testing.expectEqual([4]u8{ 153, 0, 0, 255 }, rig.px(40, 8));

    // A hook that replaces a texture mid-replay cannot break the draws that still name the old one.
    live.mutate = r;
    r.replayStableEx(.{ .clear_color = clear, .time_secs = 1 });
    try std.testing.expectEqual([4]u8{ 9, 99, 199, 255 }, rig.px(72, 8));
    try std.testing.expect(!r.retainedGeometryValid());
    try std.testing.expectEqual(.textures_mutated, r.replayInvalidationCause());
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "Diagnostics attribute draws, uploads, flushes, and replay invalidation exactly" {
    const Scene = struct {
        a: kiln.gfx.pass.CustomPass = undefined,
        b: kiln.gfx.pass.CustomPass = undefined,

        fn emit(raw: *anyopaque, r: *Renderer, _: LogicalRect, _: u32, _: ?*const anyopaque, _: *const PassFrame) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const box = LogicalRect{ .x = 4, .y = 4, .w = 8, .h = 8 };
            const inst: [16]u8 = @splat(0);
            r.queueSdfRect(box, 5, .{ .fill_top = @splat(1), .fill_bottom = @splat(1) });
            r.queueImage(box, .{ .key = "img" }, @splat(255), @splat(0));
            r.queueSdfRect(box, 0, .{ .fill_top = @splat(1), .fill_bottom = @splat(1) }); // overlap
            r.queuePassInstance(&self.a, box, &inst);
            r.queuePassInstance(&self.b, box, &inst); // pass switch
        }
        fn draw(_: *anyopaque, _: PassRun, _: *const PassFrame) void {}
        fn appDraw(_: *anyopaque, _: LogicalRect) void {}
    };
    var rig = try PixelRig.init(64, 64, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    try std.testing.expectEqual(.never_rendered, r.replayInvalidationCause());
    _ = try r.textures.uploadRgba("img", 1, 1, &@as([4]u8, @splat(255)), .{ .mipmaps = false });

    var scene = Scene{};
    scene.a = .{ .ctx = &scene, .instance_stride = 16, .emit = Scene.emit, .draw = Scene.draw };
    scene.b = scene.a;
    var elems = [_]custom_mod.CustomElement{ .customPass(&scene.a, null), .appCustom(.{ .ctx = &scene, .draw = Scene.appDraw }) };
    var k = [_]clay_c.Clay_RenderCommand{
        testCustomCmd(0, 0, 64, 64, &elems[0]),
        testCustomCmd(0, 0, 8, 8, &elems[1]), // non-batched
        testRectCmd(20, 20, 8, 8, @splat(255)),
        testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START, 0, 0, 40, 40), // joins the open batch
        testRectCmd(20, 20, 8, 8, @splat(255)),
        testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END, 0, 0, 0, 0),
        testRectCmd(20, 20, 8, 8, @splat(255)),
    };
    var diag = kiln.gfx.renderer.Diagnostics{};
    r.setDiagnostics(&diag);
    rig.draw(&k, 1.0);
    const instance_bytes: usize = 5 * 88 + 56 + 2 * 16;
    const built = kiln.gfx.renderer.Diagnostics{
        .engine_draws = 4, // 3 rect batches + 1 image
        .consumer_draws = 3,
        .uploaded_vbo_bytes = diag.uploaded_vbo_bytes,
        .uploaded_ubo_bytes = 32, // the one clip
        .batch_flushes = 4, // the causes below + the batch left open at the end
        .flush_overlap = 1,
        .flush_pass_switch = 1,
        .flush_non_batched = 1,
        .invalidation_cause = .never_rendered,
    };
    try std.testing.expectEqual(built, diag);
    if (@import("builtin").os.tag == .macos) {
        try std.testing.expectEqual(instance_bytes, diag.uploaded_vbo_bytes);
    } else {
        try std.testing.expect(diag.uploaded_vbo_bytes >= instance_bytes);
    }
    try std.testing.expectEqual(r.draws, diag.engine_draws + diag.consumer_draws);
    try std.testing.expectEqual(.none, r.replayInvalidationCause());

    r.replayStable(@splat(0));
    try std.testing.expectEqual(kiln.gfx.renderer.Diagnostics{ .engine_draws = 4, .consumer_draws = 3 }, diag);
    r.patchRectColor(r.findRectSlot(5).?, @splat(9), @splat(9));
    r.replayPatched(@splat(0));
    const expected_patch_bytes: usize = if (@import("builtin").os.tag == .macos) instance_bytes else 88;
    try std.testing.expectEqual(expected_patch_bytes, diag.uploaded_vbo_bytes);

    // Every way of losing the frame is named, both by the query and by the render() that follows.
    const Cause = kiln.gfx.renderer.InvalidationCause;
    for ([_]Cause{ .explicit, .resize, .main_fbo, .textures_mutated }) |cause| {
        switch (cause) {
            .explicit => r.invalidateRetained(),
            .resize => r.resize(32, 64, 32, 64),
            .main_fbo => {
                r.setMainFbo(0);
                r.setMainFbo(rig.egl.fbo);
                r.invalidateRetained(); // the first cause wins
            },
            else => _ = try r.textures.uploadRgba("img", 1, 1, &@as([4]u8, @splat(7)), .{ .mipmaps = false }),
        }
        try std.testing.expectEqual(cause, r.replayInvalidationCause());
        try std.testing.expect(!r.retainedGeometryValid());
        rig.draw(&k, 1.0);
        try std.testing.expectEqual(cause, diag.invalidation_cause);
    }
    var deep: [65]clay_c.Clay_RenderCommand = @splat(k[3]);
    rig.draw(&deep, 1.0);
    try std.testing.expectEqual(.frame_truncated, r.replayInvalidationCause());

    r.setDiagnostics(null);
    const before = diag;
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(before, diag);
}

// -----------------------------------------------------------------------------
// Frame tables: GPU clips, transform / opacity groups, explain(), paint contracts.
// -----------------------------------------------------------------------------

const tables = kiln.gfx.renderer.frame_tables;
const paint_contract = kiln.gfx.renderer.paint_contract;

fn testClipStart(x: f32, y: f32, w: f32, h: f32, clip: clay_c.Clay_ClipRenderData) clay_c.Clay_RenderCommand {
    var k = testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START, x, y, w, h);
    k.renderData = .{ .clip = clip };
    return k;
}

const CLIP_END = clay_c.Clay_RenderCommand{ .commandType = clay_c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END };

fn testTextCmd(x: f32, y: f32, str: []const u8, col: [4]f32) clay_c.Clay_RenderCommand {
    var k = testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_TEXT, x, y, @floatFromInt(str.len * 8), 18);
    k.renderData = .{ .text = .{
        .stringContents = .{ .length = @intCast(str.len), .chars = str.ptr, .baseChars = str.ptr },
        .textColor = .{ .r = col[0], .g = col[1], .b = col[2], .a = col[3] },
        .fontId = 0,
        .fontSize = 14,
    } };
    return k;
}

/// Opaque fills are dithered by up to one step.
fn expectPx(want: [3]u8, got: [4]u8) !void {
    for (want, got[0..3]) |w, g| if (@max(w, g) - @min(w, g) > 1) return std.testing.expectEqual(want, got[0..3].*);
}

fn withId(cmd: clay_c.Clay_RenderCommand, id: u32) clay_c.Clay_RenderCommand {
    var k = cmd;
    k.id = id;
    return k;
}

fn readRig(rig: *PixelRig) ![]u8 {
    return kiln.headless.png.readFramebufferRgba(std.testing.allocator, rig.egl.fbo, rig.w, rig.h);
}

fn isAppleSoftwareRenderer() bool {
    return builtin.os.tag == .macos and std.mem.startsWith(u8, gl_mod.getString(gl.GL_RENDERER), "Apple Software Renderer");
}

/// Renders `k` through the shader clips and again with every clip on the hardware scissor and compares the
/// pictures. Returns the draw counts and how many channels differ at all.
fn compareClipPaths(rig: *PixelRig, k: []clay_c.Clay_RenderCommand, dpr: f32, tol: u8) !struct { gpu: usize, scissor: usize, off: usize } {
    const r = rig.r;
    rig.draw(k, dpr);
    const gpu_draws = r.draws;
    if (isAppleSoftwareRenderer()) {
        // Apple's legacy software OpenGL rasterizer (GLRendererFloat) drops triangles across
        // multi-draw glScissor batches, so its scissor pass cannot serve as a pixel-parity oracle.
        r.gpu_clip_limit = 1;
        defer r.gpu_clip_limit = tables.MAX_GPU_CLIPS;
        rig.draw(k, dpr);
        return .{ .gpu = gpu_draws, .scissor = r.draws, .off = 0 };
    }
    const gpu = try readRig(rig);
    defer std.testing.allocator.free(gpu);
    r.gpu_clip_limit = 1;
    defer r.gpu_clip_limit = tables.MAX_GPU_CLIPS;
    rig.draw(k, dpr);
    const scissor = try readRig(rig);
    defer std.testing.allocator.free(scissor);
    var off: usize = 0;
    for (gpu, scissor, 0..) |a, b, i| {
        if (a != b) off += 1;
        if (@max(a, b) - @min(a, b) <= tol) continue;
        const w: usize = @intCast(rig.w);
        std.log.warn("clip parity: channel {d} of pixel ({d},{d}): gpu {d} scissor {d}", .{ i % 4, i / 4 % w, i / 4 / w, a, b });
        return error.ClipParityMismatch;
    }
    return .{ .gpu = gpu_draws, .scissor = r.draws, .off = off };
}

test "shader clips paint the same pixels as the hardware scissor at every density" {
    for ([_]f32{ 1.0, 1.5, 2.0 }) |dpr| {
        var rig = try PixelRig.init(480, 360, dpr, DEMO_ATLAS);
        defer rig.deinit();
        // Smooth texture, so a stretched UV at a cut edge would show.
        var texels: [16 * 16 * 4]u8 = undefined;
        for (0..256) |i| texels[i * 4 ..][0..4].* = .{ @intCast(i % 16 * 16), @intCast(i / 16 * 16), 90, 255 };
        _ = try rig.r.textures.uploadRgba("grad", 16, 16, &texels, .{ .mipmaps = false });
        var image = custom_mod.Image{ .key = "grad" };
        var glow = custom_mod.CustomElement.sdfRect(.{ .fill_top = .{ 1, 0.4, 0, 1 }, .fill_bottom = .{ 0, 0.4, 1, 1 }, .border_color = .{ 1, 1, 1, 0.5 }, .border_width = 2, .glow_color = .{ 1, 0, 1 }, .glow_strength = 0.8, .glow_spread = 10, .glow_offset = .{ 3, 4 }, .corner_radii = .{ 3, 6, 9, 12 } });
        var scrim = custom_mod.CustomElement.scrim(.{ .color_top = .{ 1, 1, 1, 0.9 }, .color_bottom = .{ 0, 0, 0, 0.1 }, .horizontal = true });

        var prng = std.Random.DefaultPrng.init(0x4B494C4E);
        const rand = prng.random();
        var list: std.ArrayList(clay_c.Clay_RenderCommand) = .empty;
        defer list.deinit(std.testing.allocator);
        // Cards whose content overflows a fractional clip on every side, half of them with a nested one.
        for (0..12) |i| {
            const x = @as(f32, @floatFromInt(i % 4)) * 56 + 4 + rand.float(f32);
            const y = @as(f32, @floatFromInt(i / 4)) * 56 + 4 + rand.float(f32);
            const flags: clay_c.Clay_ClipRenderData = if (i % 5 == 4) .{ .vertical = true } else .{ .horizontal = true, .vertical = true };
            try list.append(std.testing.allocator, testClipStart(x, y, 47.3, 44.7, flags));
            try list.append(std.testing.allocator, testRectCmd(x - 6, y - 6, 70, 70, .{ 40, 60, @floatFromInt(20 * i), 255 }));
            if (i % 2 == 0) try list.append(std.testing.allocator, testClipStart(x + 5.4, y - 9, 30.2, 40.1, .{}));
            try list.append(std.testing.allocator, testCustomCmd(x - 4, y + 20, 30, 40, &glow));
            try list.append(std.testing.allocator, testCustomCmd(x + 20, y - 5, 44, 20, &scrim));
            var img = testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_IMAGE, x + 22, y + 18, 40, 40);
            img.renderData = .{ .image = .{ .imageData = &image, .cornerRadius = .{ .topLeft = 7, .bottomRight = 7 } } };
            try list.append(std.testing.allocator, img);
            try list.append(std.testing.allocator, testTextCmd(x - 3, y + 3, "Clipped text", .{ 255, 255, 255, 255 }));
            var border = testBorderCmd(.{ .left = 3, .right = 1, .top = 2, .bottom = 4 }, 120);
            border.boundingBox = .{ .x = x - 2, .y = y + 2, .width = 46, .height = 40 };
            border.renderData.border.cornerRadius = .{ .topLeft = 8, .topRight = 8, .bottomLeft = 8, .bottomRight = 8 };
            try list.append(std.testing.allocator, border);
            if (i % 2 == 0) try list.append(std.testing.allocator, CLIP_END);
            try list.append(std.testing.allocator, CLIP_END);
        }
        // Coverage is identical. A re-cut quad interpolates with its own rounding, which translucent,
        // dithered layers can turn into a step or two on a handful of pixels.
        const res = try compareClipPaths(&rig, list.items, dpr, 2);
        try std.testing.expect(res.gpu * 2 < res.scissor);
        try std.testing.expect(res.off * 200 < 480 * 360 * 4);
        try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
    }
}

test "clips past the GPU table fall back to the scissor and stay in the CPU table" {
    var rig = try PixelRig.init(320, 200, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    var k: [300 * 3 + 1]clay_c.Clay_RenderCommand = undefined;
    for (0..300) |i| {
        const x: f32 = @floatFromInt(i % 30 * 10);
        const y: f32 = @floatFromInt(i / 30 * 10);
        k[i * 3] = testClipStart(x, y, 8, 8, .{});
        k[i * 3 + 1] = testRectCmd(x - 4, y - 4, 20, 20, .{ 255, @floatFromInt(i % 256), 0, 255 });
        k[i * 3 + 2] = CLIP_END;
    }
    k[900] = testRectCmd(310, 190, 8, 8, .{ 0, 0, 255, 255 }); // back to unclipped
    var diag = kiln.gfx.renderer.Diagnostics{};
    r.setDiagnostics(&diag);
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(@as(u32, 301), r.clips.len());
    // 255 clips share one draw, 45 take their own, and the last rect needs the scissor off again.
    try std.testing.expectEqual(@as(usize, 47), diag.engine_draws);
    try std.testing.expectEqual(@as(usize, 46), diag.flush_clip);
    try std.testing.expectEqual(@as(usize, 255 * 32), diag.uploaded_ubo_bytes);
    for ([_]usize{ 0, 254, 255, 299 }) |i| {
        const x: i32 = @intCast(i % 30 * 10);
        const y: i32 = @intCast(i / 30 * 10);
        try expectPx(.{ 255, @intCast(i % 256), 0 }, rig.px(x + 7, y + 7));
        try std.testing.expectEqual([4]u8{ 20, 20, 20, 255 }, rig.px(x + 8, y + 7));
    }
    try expectPx(.{ 0, 0, 255 }, rig.px(314, 194));
    _ = try compareClipPaths(&rig, &k, 1.0, 0);
}

test "consumer callbacks keep the exact hardware scissor while built-in lanes share a batch" {
    const Probe = struct {
        pass: kiln.gfx.pass.CustomPass = undefined,
        seen: [8]?kiln.gfx.viewport.PixelRect = undefined,
        gl_seen: [8][4]i32 = undefined,
        count: usize = 0,

        fn emit(raw: *anyopaque, r: *Renderer, box: LogicalRect, _: u32, _: ?*const anyopaque, _: *const PassFrame) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            r.queuePassInstance(&self.pass, box, &@as([4]u8, @splat(0)));
        }
        fn record(self: *@This()) void {
            gl.glGetIntegerv(0x0C10, &self.gl_seen[self.count]); // GL_SCISSOR_BOX
            if (gl.glIsEnabled(gl.GL_SCISSOR_TEST) == gl.GL_FALSE) self.gl_seen[self.count] = @splat(-1);
            self.count += 1;
        }
        fn draw(raw: *anyopaque, _: PassRun, frame: *const PassFrame) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.seen[self.count] = frame.clip;
            self.record();
        }
        fn appDraw(raw: *anyopaque, _: LogicalRect) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.seen[self.count] = null;
            self.record();
        }
    };
    var rig = try PixelRig.init(120, 60, 1.0, null);
    defer rig.deinit();
    var probe = Probe{};
    probe.pass = .{ .ctx = &probe, .instance_stride = 4, .emit = Probe.emit, .draw = Probe.draw };
    var pe = custom_mod.CustomElement.customPass(&probe.pass, null);
    var ae = custom_mod.CustomElement.appCustom(.{ .ctx = &probe, .draw = Probe.appDraw });
    var k = [_]clay_c.Clay_RenderCommand{
        testRectCmd(0, 0, 120, 60, .{ 9, 9, 9, 255 }),
        testClipStart(10.5, 10, 20, 20, .{}),
        testRectCmd(0, 0, 50, 50, .{ 200, 0, 0, 255 }),
        testCustomCmd(10, 10, 40, 40, &pe),
        CLIP_END,
        testClipStart(60, 10, 20, 20, .{}),
        testCustomCmd(60, 10, 40, 40, &pe),
        testRectCmd(100, 0, 5, 5, .{ 0, 200, 0, 255 }), // culled by the clip
        CLIP_END,
        testCustomCmd(60, 40, 10, 10, &pe),
        testClipStart(90, 10, 20, 20, .{}),
        testCustomCmd(90, 10, 40, 40, &ae),
        testRectCmd(80, 0, 100, 60, .{ 0, 0, 200, 255 }),
        CLIP_END,
        testRectCmd(90, 45, 10, 10, .{ 0, 200, 0, 255 }),
    };
    var diag = kiln.gfx.renderer.Diagnostics{};
    rig.r.setDiagnostics(&diag);
    for ([_]bool{ false, true }) |again| {
        probe.count = 0;
        if (again) rig.r.replayStable(@splat(0)) else rig.draw(&k, 1.0);
        try std.testing.expectEqual(@as(usize, 4), probe.count);
        try std.testing.expectEqual(kiln.gfx.viewport.PixelRect{ .x = 10, .y = 30, .w = 21, .h = 20 }, probe.seen[0].?);
        try std.testing.expectEqual(kiln.gfx.viewport.PixelRect{ .x = 60, .y = 30, .w = 20, .h = 20 }, probe.seen[1].?);
        try std.testing.expect(probe.seen[2] == null);
        try std.testing.expectEqual([4][4]i32{ .{ 10, 30, 21, 20 }, .{ 60, 30, 20, 20 }, @splat(-1), .{ 90, 30, 20, 20 } }, probe.gl_seen[0..4].*);
        // Built-in draws next to the callbacks are not cut by the callbacks' scissor.
        try expectPx(.{ 9, 9, 9 }, rig.px(50, 5));
        try expectPx(.{ 200, 0, 0 }, rig.px(12, 12));
        try expectPx(.{ 0, 0, 200 }, rig.px(92, 12));
        try expectPx(.{ 9, 9, 9 }, rig.px(85, 12));
        try expectPx(.{ 0, 200, 0 }, rig.px(95, 50));
    }
}

test "setElementClipRadii rounds every built-in lane and only where the corner survives" {
    var rig = try PixelRig.init(100, 100, 1.0, DEMO_ATLAS);
    defer rig.deinit();
    const r = rig.r;
    _ = try r.textures.uploadRgba("white", 1, 1, &@as([4]u8, @splat(255)), .{ .mipmaps = false });
    var image = custom_mod.Image{ .key = "white" };
    try r.setElementClipRadii(5, .{ 30, 30, 30, 0 });
    var img = testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_IMAGE, 50, 0, 50, 100);
    img.renderData = .{ .image = .{ .imageData = &image } };
    var k = [_]clay_c.Clay_RenderCommand{
        withId(testClipStart(10, 10, 80, 80, .{}), 5),
        testRectCmd(0, 0, 50, 100, .{ 255, 255, 255, 255 }),
        img,
        testTextCmd(10, 8, "MMMMMMMMMMMMMMMMMMMMMM", .{ 255, 0, 0, 255 }),
        CLIP_END,
    };
    rig.draw(&k, 1.0);
    for ([_][2]i32{ .{ 12, 12 }, .{ 87, 12 }, .{ 87, 87 } }) |p| try std.testing.expectEqual([4]u8{ 20, 20, 20, 255 }, rig.px(p[0], p[1]));
    for ([_][2]i32{ .{ 12, 87 }, .{ 30, 50 }, .{ 70, 50 } }) |p| try expectPx(@splat(255), rig.px(p[0], p[1]));
    // The corner is a circle of radius 30 around (60, 60); its 45 degree point is (81.2, 81.2).
    try expectPx(@splat(255), rig.px(79, 79));
    try std.testing.expectEqual([4]u8{ 20, 20, 20, 255 }, rig.px(83, 83));
    try r.setElementClipRadii(5, null);
    rig.draw(&k, 1.0);
    for ([_][2]i32{ .{ 11, 80 }, .{ 88, 88 } }) |p| try expectPx(@splat(255), rig.px(p[0], p[1]));
    try expectNearU8(255, rig.px(12, 12)[0], 1);
}

/// A card (clip 40 + rect + image + text) at `x, y`, plus a row it may slide over.
fn groupScene(x: f32, y: f32, image: *custom_mod.Image) [9]clay_c.Clay_RenderCommand {
    var img = testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_IMAGE, x + 4, y + 4, 16, 16);
    img.renderData = .{ .image = .{ .imageData = image } };
    return .{
        withId(testRectCmd(0, 0, 160, 20, .{ 60, 60, 60, 255 }), 1),
        withId(testTextCmd(4, 1, "Row text below", .{ 255, 255, 0, 255 }), 2),
        withId(testClipStart(x, y, 60, 30, .{}), 40),
        withId(testRectCmd(x, y, 60, 30, .{ 0, 90, 160, 255 }), 40),
        withId(testRectCmd(x + 50, y + 10, 30, 10, .{ 255, 0, 0, 255 }), 41), // cut by the card
        img,
        withId(testTextCmd(x + 24, y + 6, "Card", .{ 255, 255, 255, 255 }), 42),
        CLIP_END,
        withId(testRectCmd(150, 90, 8, 8, .{ 0, 255, 0, 255 }), 3),
    };
}

test "patchGroupTransform moves a clipped card like a relayout would, uploading only table entries" {
    var rig = try PixelRig.init(160, 100, 1.0, DEMO_ATLAS);
    defer rig.deinit();
    const r = rig.r;
    _ = try r.textures.uploadRgba("grad2", 2, 1, &.{ 255, 0, 255, 255, 0, 255, 255, 255 }, .{ .mipmaps = false });
    var image = custom_mod.Image{ .key = "grad2" };
    const clear = [4]f32{ 20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1 };
    var k = groupScene(20, 40, &image);
    try std.testing.expect(!r.patchGroupTransform(0, 1, 1, 1, 1, 0, 0));
    try r.setElementGroup(40, 9);
    try std.testing.expectEqual(@as(?u8, 9), r.findGroupForElement(40));
    var diag = kiln.gfx.renderer.Diagnostics{};
    r.setDiagnostics(&diag);
    rig.draw(&k, 1.0);
    const rest = try readRig(&rig);
    defer std.testing.allocator.free(rest);

    // Slides up over the row: its text was painted earlier but sits in a later lane.
    for ([_][2]f32{ .{ 30, -38 }, .{ -45, 5 }, .{ 0, 0 } }) |t| {
        try std.testing.expect(r.patchGroupTransform(9, t[0], t[1], 1, 1, 50, 55));
        r.replayPatched(clear);
        try std.testing.expectEqual(@as(usize, 0), diag.uploaded_vbo_bytes);
        try std.testing.expectEqual(@as(usize, 64), diag.uploaded_ubo_bytes); // one group, one clip
        const moved = try readRig(&rig);
        defer std.testing.allocator.free(moved);
        if (t[0] == 0) try std.testing.expectEqualSlices(u8, rest, moved);
        var other = groupScene(20 + t[0], 40 + t[1], &image);
        try std.testing.expect(!r.patchGroupTransform(9, std.math.nan(f32), 0, 1, 1, 0, 0));
        try std.testing.expect(r.patchGroupTransform(9, 0, 0, 1, 1, 0, 0));
        rig.draw(&other, 1.0);
        const fresh = try readRig(&rig);
        defer std.testing.allocator.free(fresh);
        for (fresh, moved) |a, b| try expectNearU8(a, b, 1);
        rig.draw(&k, 1.0);
    }

    // A replay without a new pose uploads nothing.
    r.replayPatched(clear);
    try std.testing.expectEqual(@as(usize, 0), diag.uploaded_ubo_bytes + diag.uploaded_vbo_bytes);

    // Half size around the card centre: edges stay sharp and the clip shrinks with the card.
    try std.testing.expect(r.patchGroupTransform(9, 0, 0, 0.5, 0.5, 50, 55));
    r.replayPatched(clear);
    try expectNearU8(160, rig.px(36, 48)[2], 3);
    try expectNearU8(20, rig.px(34, 55)[2], 1);
    try expectNearU8(20, rig.px(66, 55)[0], 1); // the red overflow is still cut at the card edge
    try expectNearU8(255, rig.px(63, 55)[0], 2);

    // Opacity multiplies per instance, and the pose survives a full render().
    try std.testing.expect(r.patchGroupTransform(9, 0, 0, 1, 1, 50, 55));
    try std.testing.expect(r.patchGroupOpacity(9, 0.5));
    rig.draw(&k, 1.0);
    try expectNearU8((160 + 20) / 2, rig.px(22, 66)[2], 2);
    for ([4]u8{ 0, 255, 0, 255 }, rig.px(154, 94)) |want, got| try expectNearU8(want, got, 1); // dithered
    try std.testing.expect(r.patchGroupOpacity(9, 0));
    r.replayPatched(clear);
    try std.testing.expectEqual([4]u8{ 20, 20, 20, 255 }, rig.px(22, 66));

    // Untagging returns the group to rest.
    try r.setElementGroup(40, 0);
    rig.draw(&k, 1.0);
    const back = try readRig(&rig);
    defer std.testing.allocator.free(back);
    try std.testing.expectEqualSlices(u8, rest, back);
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "content that starts outside its clip or the canvas is kept when its group can bring it in" {
    var rig = try PixelRig.init(100, 40, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    try r.setElementGroup(7, 1);
    var k = [_]clay_c.Clay_RenderCommand{
        testClipStart(0, 0, 50, 40, .{}),
        withId(testRectCmd(60, 10, 20, 20, .{ 255, 255, 255, 255 }), 7),
        CLIP_END,
    };
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(@as(u8, 20), rig.px(70, 20)[0]); // the scroller clip does not move
    _ = r.patchGroupTransform(1, -20, 0, 1, 1, 0, 0);
    r.replayPatched(.{ 0, 0, 0, 1 });
    try std.testing.expectEqual(@as(u8, 255), rig.px(45, 20)[0]);
    try std.testing.expectEqual(@as(u8, 0), rig.px(55, 20)[0]);
}

test "beginGroup scopes emitted primitives and patchInstanceColor recolors one owner" {
    const Widget = struct {
        group: u8 = 0,
        fn emit(raw: *anyopaque, r: *Renderer, box: LogicalRect, id: u32, _: ?*const anyopaque, _: *const PassFrame) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.group = r.beginGroup(id);
            r.queueSdfRect(box, 0, .{ .fill_top = .{ 1, 0, 0, 1 }, .fill_bottom = .{ 1, 0, 0, 1 } });
            r.endGroup();
            r.queueSdfRect(.{ .x = box.x, .y = box.y + 20, .w = box.w, .h = box.h }, 99, .{ .border_color = .{ 0, 1, 0, 1 }, .border_width = 3 });
        }
    };
    var rig = try PixelRig.init(100, 60, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    var w = Widget{};
    const pass = kiln.gfx.pass.CustomPass{ .ctx = &w, .emit = Widget.emit };
    var e = custom_mod.CustomElement.customPass(&pass, null);
    var k = [_]clay_c.Clay_RenderCommand{withId(testCustomCmd(10, 10, 16, 16, &e), 1234)};
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(@as(?u8, w.group), r.findGroupForElement(1234));
    try std.testing.expect(w.group != 0);
    _ = r.patchGroupTransform(w.group, 50, 0, 1, 1, 0, 0);
    try std.testing.expectEqual(@as(usize, 1), r.patchInstanceColor(r.findOwner(1234).?, .{ 0, 0, 255, 255 }));
    try std.testing.expectEqual(@as(usize, 1), r.patchInstanceColor(r.findOwner(99).?, .{ 255, 255, 255, 255 }));
    try std.testing.expectEqual(@as(usize, 0), r.patchInstanceColor(0, @splat(1)));
    r.replayPatched(.{ 0, 0, 0, 1 });
    try std.testing.expectEqual([4]u8{ 0, 0, 255, 255 }, rig.px(68, 18));
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, rig.px(18, 18));
    try std.testing.expectEqual([4]u8{ 255, 255, 255, 255 }, rig.px(11, 40)); // hollow: the border
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, rig.px(18, 38));

    // The group is remembered for the element, but still covers only the scope, not the whole emission.
    const g = w.group;
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(g, w.group);
    try expectPx(.{ 255, 0, 0 }, rig.px(68, 18));
    try expectPx(.{ 0, 255, 0 }, rig.px(11, 40));
    try r.setElementGroup(1234, 0);
    try std.testing.expectEqual(@as(?u8, null), r.findGroupForElement(1234));
}

test "explain returns the paint stack that produced each pixel" {
    var rig = try PixelRig.init(160, 100, 1.0, DEMO_ATLAS);
    defer rig.deinit();
    const r = rig.r;
    try std.testing.expectError(error.NoRetainedFrame, r.explain(std.testing.allocator, 1, 1, null));
    var glow = custom_mod.CustomElement.sdfRect(.{ .fill_top = .{ 1, 0, 0, 1 }, .fill_bottom = .{ 0, 0, 1, 1 }, .border_color = .{ 1, 1, 1, 0.5 }, .border_width = 3, .corner_radii = @splat(10), .fill_fraction = 0.4, .fill_accent = .{ 0, 1, 0, 0.5 } });
    var scrim = custom_mod.CustomElement.scrim(.{ .color_top = .{ 1, 1, 0, 0.8 }, .color_bottom = .{ 0, 0, 0, 0.2 } });
    try r.setElementGroup(12, 3);
    var k = [_]clay_c.Clay_RenderCommand{
        withId(testRectCmd(0, 0, 160, 100, .{ 30, 40, 50, 255 }), 10),
        withId(testCustomCmd(10, 10, 60, 50, &glow), 11),
        withId(testClipStart(80, 10, 60, 60, .{}), 12),
        withId(testCustomCmd(70, 20, 80, 30, &scrim), 13),
        withId(testRectCmd(100, 40, 20, 60, .{ 0, 200, 200, 128 }), 14),
        CLIP_END,
    };
    _ = r.patchGroupTransform(3, -5, 7, 1.25, 0.75, 110, 40);
    _ = r.patchGroupOpacity(3, 0.7);
    rig.draw(&k, 1.0);

    // Compositing the unclipped hits must reproduce the framebuffer wherever no edge is anti-aliased.
    var compared: usize = 0;
    var clipped_hits: usize = 0;
    for (0..50) |iy| for (0..80) |ix| {
        const x = @as(f32, @floatFromInt(ix * 2)) + 0.5;
        const y = @as(f32, @floatFromInt(iy * 2)) + 0.5;
        var res = try r.explain(std.testing.allocator, x, y, null);
        defer res.deinit(std.testing.allocator);
        var near = false;
        for ([_][2]f32{ .{ -1, 0 }, .{ 1, 0 }, .{ 0, -1 }, .{ 0, 1 } }) |o| {
            var side = try r.explain(std.testing.allocator, x + o[0], y + o[1], null);
            defer side.deinit(std.testing.allocator);
            if (side.hits.len != res.hits.len) near = true;
            for (side.hits[0..@min(side.hits.len, res.hits.len)], res.hits[0..@min(side.hits.len, res.hits.len)]) |a, b| {
                for (a.color_rgba, b.color_rgba) |ca, cb| if (@max(ca, cb) - @min(ca, cb) > 12) {
                    near = true;
                };
                if (a.clipped_out != b.clipped_out) near = true;
            }
        }
        var want = [3]f32{ 20, 20, 20 };
        for (res.hits) |h| {
            if (h.clipped_out) {
                clipped_hits += 1;
                continue;
            }
            const a = @as(f32, @floatFromInt(h.color_rgba[3])) / 255.0;
            for (&want, h.color_rgba[0..3]) |*c, v| c.* += (@as(f32, @floatFromInt(v)) - c.*) * a;
        }
        if (near) continue;
        compared += 1;
        const got = rig.px(@intCast(ix * 2), @intCast(iy * 2));
        for (want, got[0..3]) |w, g| expectNearU8(@intFromFloat(@round(w)), g, 3) catch |err| {
            std.debug.print("explain at ({d},{d}): want {any} got {any}\n", .{ x, y, want, got });
            return err;
        };
    };
    try std.testing.expect(compared > 2000 and clipped_hits > 20);

    var res = try r.explain(std.testing.allocator, 40, 35, null);
    defer res.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 2), res.hits.len);
    try std.testing.expectEqual(@as(u32, 11), res.top().?.clay_id);
    try std.testing.expectEqual(tables.Lane.sdf_rect, res.top().?.lane);
    try std.testing.expectEqual([4]f32{ 10, 10, 60, 50 }, res.top().?.bounds);
    try std.testing.expectEqual(tables.FlushReason.end_of_frame, res.top().?.flush_reason);
    try std.testing.expectError(error.InvalidPoint, r.explain(std.testing.allocator, std.math.nan(f32), 0, null));
}

/// Builds and resolves one Clay layout and renders it.
const ContractRig = struct {
    rig: PixelRig,
    layout: *kiln.layout.clay.LayoutContext,
    sem: kiln.layout.semantics.SemanticTree,

    const cl = kiln.layout.clay;

    fn init() !ContractRig {
        var rig = try PixelRig.init(320, 200, 1.0, DEMO_ATLAS);
        errdefer rig.deinit();
        const layout = try cl.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 200, .max_elements = 256 }, kiln.text.atlas.TextAtlas.measureCallback, rig.r.text_atlas.?);
        return .{ .rig = rig, .layout = layout, .sem = .init(std.testing.allocator) };
    }

    fn deinit(self: *ContractRig) void {
        self.sem.deinit();
        self.layout.deinit();
        self.rig.deinit();
    }

    fn begin(self: *ContractRig) void {
        self.sem.reset();
        self.layout.beginLayout();
        cl.openElement(.{ .id = cl.id("root"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .padding = cl.paddingAll(10), .childGap = 10, .layoutDirection = cl.c.CLAY_TOP_TO_BOTTOM }, .backgroundColor = cl.rgba(16, 18, 24, 255) });
    }

    const Box = struct { w: f32 = 120, bg: [3]f32 = .{ 40, 50, 70 }, fg: [3]f32 = .{ 240, 240, 240 }, border: cl.c.Clay_BorderWidth = .{}, clip: bool = false, ann: kiln.layout.semantics.Annotation, wrap: cl.c.Clay_TextElementConfigWrapMode = cl.c.CLAY_TEXT_WRAP_NONE };

    fn box(self: *ContractRig, text: []const u8, b: Box) cl.c.Clay_ElementId {
        const id = cl.id(b.ann.id);
        cl.openElement(.{
            .id = id,
            .layout = .{ .sizing = .{ .width = cl.sizingFixed(b.w), .height = cl.sizingFixed(28) }, .padding = cl.paddingAll(6) },
            .backgroundColor = cl.rgba(b.bg[0], b.bg[1], b.bg[2], 255),
            .cornerRadius = cl.cornerRadius(5),
            .border = .{ .color = cl.rgba(255, 255, 255, 255), .width = b.border },
            .clip = .{ .horizontal = b.clip, .vertical = b.clip },
        });
        if (text.len != 0) cl.text(text, .{ .fontId = 0, .fontSize = 14, .textColor = cl.rgba(b.fg[0], b.fg[1], b.fg[2], 255), .wrapMode = b.wrap });
        cl.closeElement();
        self.sem.annotate(id, b.ann);
        return id;
    }

    fn end(self: *ContractRig) void {
        cl.closeElement();
        const cmds = self.layout.endLayout();
        self.sem.resolve(self.layout);
        self.rig.r.render(cmds, .{ .logical_w = 320, .logical_h = 200, .fb_w = 320, .fb_h = 200, .semantics = &self.sem });
    }

    /// Blanks every rect of `collectPrivateMaskRects()` in a capture, as a host must.
    fn mask(self: *ContractRig, rgba: []u8) !void {
        const rects = try self.rig.r.collectPrivateMaskRects(std.testing.allocator, &self.sem);
        defer std.testing.allocator.free(rects);
        for (rects) |m| kiln.headless.session.maskBoundsPixels(rgba, 320, 200, 1.0, m.bounds, m.privacy, self.rig.r.last_clear_color);
    }

    fn expect(self: *ContractRig, opts: paint_contract.Options, want: []const struct { paint_contract.ViolationKind, ?[]const u8 }) !void {
        var report = try self.rig.r.verifyPaintContracts(std.testing.allocator, &self.sem, opts);
        defer report.deinit(std.testing.allocator);
        errdefer for (report.violations) |v| std.log.warn("violation: {s} {s} measured={d:.2} required={d:.2}", .{ @tagName(v.kind), v.semantic_id orelse "-", v.measured, v.required });
        try std.testing.expectEqual(want.len, report.violations.len);
        try std.testing.expectEqual(want.len == 0, report.ok);
        for (want, report.violations) |w, v| {
            try std.testing.expectEqual(w[0], v.kind);
            if (w[1]) |id| try std.testing.expectEqualStrings(id, v.semantic_id.?) else try std.testing.expect(v.semantic_id == null);
        }
        var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer out.deinit();
        try report.writeJson(&out.writer);
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
        defer parsed.deinit();
        try std.testing.expectEqual(report.ok, parsed.value.object.get("ok").?.bool);
    }
};

test "paint contract passes a sound frame and names contrast, clip, and border faults" {
    const cl = kiln.layout.clay;
    var c = try ContractRig.init();
    defer c.deinit();
    const r = c.rig.r;

    c.begin();
    _ = c.box("Render 4K", .{ .ann = .{ .id = "ok", .role = .button }, .border = cl.borderAll(2) });
    _ = c.box("Tab", .{ .ann = .{ .id = "tab", .role = .tab }, .border = .{ .left = 2, .top = 2, .right = 1 } });
    _ = c.box("A label cut by its own clip", .{ .ann = .{ .id = "scroller", .role = .list }, .clip = true });
    c.end();
    try c.expect(.{ .min_contrast = 7.0 }, &.{});

    // Dim text: fails only the stricter body minimum, and only for role .text.
    c.begin();
    _ = c.box("Dim body", .{ .ann = .{ .id = "dim", .role = .text }, .fg = .{ 135, 140, 150 } });
    _ = c.box("Dim button", .{ .ann = .{ .id = "dim.button", .role = .button }, .fg = .{ 125, 130, 140 } });
    _ = c.box("Unreadable", .{ .ann = .{ .id = "bad", .role = .button }, .fg = .{ 60, 70, 90 } });
    _ = c.box("Unreadable", .{ .ann = .{ .id = "off", .role = .button, .disabled = true }, .fg = .{ 60, 70, 90 } });
    c.end();
    try c.expect(.{ .min_contrast = 2.0 }, &.{.{ .low_contrast, "bad" }});
    try c.expect(.{ .min_contrast = 2.0, .min_body_contrast = paint_contract.BODY_TEXT_CONTRAST }, &.{ .{ .low_contrast, "dim" }, .{ .low_contrast, "bad" } });

    // A label that overflows its button and is cut by the panel around it.
    c.begin();
    cl.openElement(.{ .id = cl.id("panel"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(90), .height = cl.sizingFixed(60) } }, .clip = .{ .horizontal = true } });
    _ = c.box("A label far too long", .{ .w = 80, .ann = .{ .id = "cut", .role = .button }, .bg = .{ 16, 18, 24 } });
    cl.closeElement();
    c.end();
    try c.expect(.{}, &.{.{ .unexpected_clip, "cut" }});

    // Borders whose paint went missing after the frame was built.
    c.begin();
    const id = c.box("", .{ .ann = .{ .id = "framed", .role = .panel }, .border = .{ .left = 2, .right = 2, .top = 2, .bottom = 4 } });
    c.end();
    try c.expect(.{}, &.{});
    const decl = r.border_decls.items[0];
    try std.testing.expect(decl.end > decl.first + 4);
    for (r.rect_instances.items[decl.first..decl.end]) |*inst| if (inst.geometry[1] == 4) {
        inst.color_top[3] = 0;
        inst.color_bottom[3] = 0;
    };
    try c.expect(.{}, &.{.{ .broken_border, "framed" }});
    _ = id;
}

test "paint contract catches private content that leaves its mask or survives redaction" {
    const cl = kiln.layout.clay;
    var c = try ContractRig.init();
    defer c.deinit();
    const r = c.rig.r;
    const clear = [4]f32{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1 };

    c.begin();
    const pw = c.box("hunter2", .{ .ann = .{ .id = "password", .role = .input, .value = "hunter2", .privacy = .secret } });
    const hid = c.box("internal", .{ .ann = .{ .id = "flag.hidden", .privacy = .hidden } });
    try r.setElementGroup(pw.id, 4);
    c.end();
    try c.expect(.{}, &.{});

    // The capture: raw pixels leak, masked pixels pass.
    const raw = try readRig(&c.rig);
    defer std.testing.allocator.free(raw);
    const fb = paint_contract.Framebuffer{ .rgba = raw, .width = 320, .height = 200 };
    try c.expect(.{ .framebuffer = fb }, &.{ .{ .privacy_leak, "password" }, .{ .privacy_leak, null } });
    kiln.headless.session.maskPrivatePixels(raw, 320, 200, 1.0, &c.sem, clear);
    try c.expect(.{ .framebuffer = fb }, &.{});
    raw[(20 * 320 + 40) * 4] +%= 90;
    try c.expect(.{ .framebuffer = fb }, &.{.{ .privacy_leak, "password" }});

    // explain() never names hidden nodes, lists secret text, or reports a secret color.
    const pbox = c.layout.getElementData(pw).boundingBox;
    const hbox = c.layout.getElementData(hid).boundingBox;
    for ([_]cl.c.Clay_BoundingBox{ pbox, hbox }, 0..) |b, i| for (0..@intFromFloat(b.width)) |dx| {
        var res = try r.explain(std.testing.allocator, b.x + @as(f32, @floatFromInt(dx)) + 0.5, b.y + b.height / 2, &c.sem);
        defer res.deinit(std.testing.allocator);
        try std.testing.expect(res.redacted);
        for (res.hits) |h| {
            try std.testing.expect(h.lane != .text);
            if (h.semantic_id) |sid| {
                try std.testing.expect(i == 0 and std.mem.eql(u8, sid, "password"));
                try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, h.color_rgba);
            }
            try std.testing.expect(h.clay_id != hid.id);
        }
    };

    // Motion carries a secret out of its layout box, and a long one overflows it. Masking the layout box
    // alone leaks both; the collected rects do not.
    try std.testing.expect(!r.patchGroupTransform(4, 1, 0, 1, std.math.inf(f32), 0, 0));
    for ([_]struct { f32, f32, []const u8 }{ .{ 90, 120, "hunter2" }, .{ 0, 60, "a secret that does not fit its field" } }) |case| {
        _ = r.patchGroupTransform(4, 0, case[0], 1, 1, 0, 0);
        c.begin();
        _ = c.box(case[2], .{ .w = case[1], .clip = case[0] != 0, .ann = .{ .id = "password", .role = .input, .privacy = .secret } });
        c.end();
        try c.expect(.{}, &.{});
        const shot = try readRig(&c.rig);
        defer std.testing.allocator.free(shot);
        const moved = paint_contract.Framebuffer{ .rgba = shot, .width = 320, .height = 200 };
        kiln.headless.session.maskPrivatePixels(shot, 320, 200, 1.0, &c.sem, clear);
        try c.expect(.{ .framebuffer = moved }, &.{.{ .privacy_leak, "password" }});
        try c.mask(shot);
        try c.expect(.{ .framebuffer = moved }, &.{});
    }

    c.sem.truncated = true;
    try c.expect(.{}, &.{.{ .incomplete_frame, null }});
    var res = try r.explain(std.testing.allocator, 20, 20, &c.sem);
    defer res.deinit(std.testing.allocator);
    try std.testing.expect(res.redacted and res.hits.len == 0);
}

test "a rect clip inside a rounded ancestor keeps the ancestor's corner, still and in motion" {
    var rig = try PixelRig.init(100, 100, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    try r.setElementClipRadii(5, @splat(30));
    var k = [_]clay_c.Clay_RenderCommand{
        withId(testClipStart(10, 10, 80, 80, .{}), 5),
        withId(testClipStart(12, 12, 76, 76, .{}), 6),
        testRectCmd(0, 0, 100, 100, .{ 255, 255, 255, 255 }),
        CLIP_END,
        CLIP_END,
    };
    // Layout, then the inner clip sliding around inside the corner arcs of the ancestor that stays.
    for ([_]?[2]f32{ null, .{ 0, 0 }, .{ -6, 9 }, .{ 30, 30 } }) |motion| {
        if (motion) |t| {
            try r.setElementGroup(6, 2);
            rig.draw(&k, 1.0);
            _ = r.patchGroupTransform(2, t[0], t[1], 1, 1, 0, 0);
            r.replayPatched(.{ 20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1 });
        } else rig.draw(&k, 1.0);
        const t = motion orelse .{ 0, 0 };
        for (0..100) |iy| for (0..100) |ix| {
            const x = @as(f32, @floatFromInt(ix)) + 0.5;
            const y = @as(f32, @floatFromInt(iy)) + 0.5;
            const d = tables.sdRoundedBox(.{ x - 50, y - 50 }, .{ 40, 40 }, @splat(30));
            const cut = !tables.boxContains(.{ 12 + t[0], 12 + t[1], 88 + t[0], 88 + t[1] }, x, y);
            if (@abs(d) < 1.0 and !cut) continue; // anti-aliased
            const want: u8 = if (cut or d > 0.0) 20 else 255;
            try expectNearU8(want, rig.px(@intCast(ix), @intCast(iy))[0], if (want == 20) 0 else 1);
            var res = try r.explain(std.testing.allocator, x, y, null);
            defer res.deinit(std.testing.allocator);
            for (res.hits) |h| try std.testing.expectEqual(want == 20, h.clipped_out);
        };
        try std.testing.expectEqual([4]u8{ 20, 20, 20, 255 }, rig.px(14, 14));
    }
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

/// One row of secret or public text in a card that may move, in a panel that does not.
const SecretScene = struct {
    /// Group of the card, and where it goes.
    group: u8 = 7,
    shift: [2]f32 = .{ 0, 0 },
    /// Empty rows above the secret push it out of the panel's clip.
    above: f32 = 0,

    fn draw(self: SecretScene, c: *ContractRig, text: []const u8) !void {
        const cl = kiln.layout.clay;
        const r = c.rig.r;
        const card = cl.id("card");
        try r.setElementGroup(card.id, self.group);
        c.begin();
        cl.openElement(.{ .id = cl.id("stage"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(300), .height = cl.sizingFixed(90) }, .layoutDirection = cl.c.CLAY_TOP_TO_BOTTOM }, .clip = .{ .horizontal = true, .vertical = true } });
        cl.openElement(.{ .id = cl.id("spacer"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(10), .height = cl.sizingFixed(self.above) } } });
        cl.closeElement();
        cl.openElement(.{ .id = card, .layout = .{ .sizing = .{ .width = cl.sizingFixed(140), .height = cl.sizingFixed(40) }, .padding = cl.paddingAll(6) }, .backgroundColor = cl.rgba(60, 70, 90, 255), .clip = .{ .horizontal = true, .vertical = true } });
        // The secret itself is not tagged: it moves because the card does.
        _ = c.box(text, .{ .ann = .{ .id = "pin", .role = .input, .privacy = .secret } });
        // Paints nothing, but where it went must be masked all the same. The card cuts it at 140.
        const quiet = cl.id("quiet");
        cl.openElement(.{ .id = quiet, .layout = .{ .sizing = .{ .width = cl.sizingFixed(30), .height = cl.sizingFixed(10) } } });
        cl.closeElement();
        c.sem.annotate(quiet, .{ .id = "quiet", .privacy = .hidden });
        cl.closeElement();
        cl.closeElement();
        c.end();
        _ = r.patchGroupTransform(self.group, self.shift[0], self.shift[1], 1, 1, 0, 0);
        r.replayPatched(r.last_clear_color);
    }
};

test "collectPrivateMaskRects covers secrets a group moved or brought out of a clip" {
    const a = std.testing.allocator;
    var c = try ContractRig.init();
    defer c.deinit();
    for ([_]SecretScene{
        .{},
        .{ .shift = .{ 120, 30 } },
        .{ .shift = .{ 60, -70 }, .above = 100 }, // starts below the panel's clip, so it has no visible rect
    }, 0..) |scene, i| {
        // Two secrets must be indistinguishable once masked, and not before.
        var shots: [2][]u8 = undefined;
        for ([_][]const u8{ "hunter2", "swordfi" }, 0..) |text, n| {
            try scene.draw(&c, text);
            shots[n] = try readRig(&c.rig);
        }
        defer for (shots) |s| a.free(s);
        try std.testing.expect(!std.mem.eql(u8, shots[0], shots[1]));
        const fb = paint_contract.Framebuffer{ .rgba = shots[1], .width = 320, .height = 200 };
        try std.testing.expectEqual(i != 2, c.sem.find("pin").?.visible);
        try c.expect(.{ .framebuffer = fb }, &.{ .{ .privacy_leak, "pin" }, .{ .privacy_leak, null } });
        for (shots) |s| try c.mask(s);
        try std.testing.expectEqualSlices(u8, shots[0], shots[1]);
        try c.expect(.{ .framebuffer = fb }, &.{});
        const rects = try c.rig.r.collectPrivateMaskRects(a, &c.sem);
        defer a.free(rects);
        const quiet = c.sem.find("quiet").?.bounds;
        const want = kiln.layout.semantics.Bounds{ .x = quiet.x + scene.shift[0], .y = quiet.y + scene.shift[1], .w = 14, .h = quiet.h };
        for (rects) |m| {
            if (m.privacy == .hidden and std.meta.eql(m.bounds, want)) break;
        } else return error.MovedBoxNotMasked;
        // The card around it is still there to see.
        const card = c.layout.getElementData(kiln.layout.clay.id("card")).boundingBox;
        const x: usize = @intFromFloat(card.x + scene.shift[0] + 2);
        const y: usize = @intFromFloat(card.y + scene.shift[1] + 20);
        try expectPx(.{ 60, 70, 90 }, shots[0][(y * 320 + x) * 4 ..][0..4].*);
    }
    // What is on screen stays private after the app gives up replaying it.
    const before = try c.rig.r.collectPrivateMaskRects(a, &c.sem);
    defer a.free(before);
    c.rig.r.invalidateRetained();
    const after = try c.rig.r.collectPrivateMaskRects(a, &c.sem);
    defer a.free(after);
    try std.testing.expect(after.len > 2);
    try std.testing.expectEqualSlices(kiln.gfx.renderer.PrivateMaskRect, before, after);
    c.sem.truncated = true;
    try std.testing.expectError(error.SemanticTreeTruncated, c.rig.r.collectPrivateMaskRects(a, &c.sem));
}

test "explain withholds scrolled secret text and children that overflow a hidden ancestor" {
    const cl = kiln.layout.clay;
    var c = try ContractRig.init();
    defer c.deinit();
    c.begin();
    cl.openElement(.{ .id = cl.id("spacer"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(10), .height = cl.sizingFixed(50) } } });
    cl.closeElement();
    // Scrolled both ways: some lines only cross the field, the first ones lie over the spacer. Lines cut
    // entirely are kept in the frame because the field may move.
    const field = cl.id("notes");
    try c.rig.r.setElementGroup(field.id, 3);
    cl.openElement(.{ .id = field, .layout = .{ .sizing = .{ .width = cl.sizingFixed(60), .height = cl.sizingFixed(30) } }, .backgroundColor = cl.rgba(40, 50, 70, 255), .clip = .{ .horizontal = true, .vertical = true, .childOffset = .{ .x = -30, .y = -50 } } });
    cl.text("first secret line of many\nsecond secret line, longer\nthird\nfourth", .{ .fontId = 0, .fontSize = 14, .textColor = cl.rgba(255, 255, 255, 255), .wrapMode = cl.c.CLAY_TEXT_WRAP_NEWLINES });
    cl.closeElement();
    c.sem.annotate(field, .{ .id = "notes", .role = .input, .privacy = .secret });
    const vault = cl.id("vault");
    cl.openElement(.{ .id = vault, .layout = .{ .sizing = .{ .width = cl.sizingFixed(40), .height = cl.sizingFixed(40) } } });
    const spill = c.box("spilled", .{ .w = 200, .ann = .{ .id = "spill" } });
    cl.closeElement();
    c.sem.annotate(vault, .{ .id = "vault", .privacy = .hidden });
    c.end();

    const vb = c.layout.getElementData(vault).boundingBox;
    var withheld: usize = 0;
    for (0..50) |iy| for (0..80) |ix| {
        const x = @as(f32, @floatFromInt(ix * 4)) + 0.5;
        const y = @as(f32, @floatFromInt(iy * 4)) + 0.5;
        var all = try c.rig.r.explain(std.testing.allocator, x, y, null);
        defer all.deinit(std.testing.allocator);
        var res = try c.rig.r.explain(std.testing.allocator, x, y, &c.sem);
        defer res.deinit(std.testing.allocator);
        withheld += all.hits.len - res.hits.len;
        for (res.hits) |h| {
            try std.testing.expect(h.lane != .text and h.clay_id != spill.id);
            if (h.semantic_id) |id| try std.testing.expectEqualStrings("notes", id);
        }
        if (x > vb.x + vb.width and x < vb.x + 200 and y > vb.y and y < vb.y + 28) try std.testing.expect(res.redacted);
    };
    try std.testing.expect(withheld > 300);
}

/// Logs the clip of every `draw` and fills it.
const ClipPass = struct {
    pass: kiln.gfx.pass.CustomPass = undefined,
    counts: [4]u32 = undefined,
    clips: [4]?kiln.gfx.viewport.PixelRect = undefined,
    draws: usize = 0,

    fn emit(raw: *anyopaque, r: *Renderer, box: LogicalRect, _: u32, _: ?*const anyopaque, _: *const PassFrame) void {
        const self: *ClipPass = @ptrCast(@alignCast(raw));
        r.queuePassInstance(&self.pass, box, &@as([4]u8, @splat(0)));
    }
    fn draw(raw: *anyopaque, run: PassRun, frame: *const PassFrame) void {
        const self: *ClipPass = @ptrCast(@alignCast(raw));
        self.counts[self.draws] = run.instance_count;
        self.clips[self.draws] = frame.clip;
        self.draws += 1;
        gl.glClearColor(0, 1, 0, 1);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
    }
};

test "pass runs and viewports follow the clip they were queued under when it moves" {
    var rig = try PixelRig.init(100, 40, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    var cp = ClipPass{};
    cp.pass = .{ .ctx = &cp, .instance_stride = 4, .emit = ClipPass.emit, .draw = ClipPass.draw };
    var pe = custom_mod.CustomElement.customPass(&cp.pass, null);
    var vp = ClockViewport{};
    vp.init();
    defer vp.deinit();
    var ve = vp.element(3, .{ .keyed = 1 });
    // Two clips with the same pixels at rest, one of them movable.
    try r.setElementGroup(50, 1);
    try r.setElementGroup(60, 1);
    var k = [_]clay_c.Clay_RenderCommand{
        withId(testClipStart(10, 0, 20, 10, .{}), 49),
        testCustomCmd(0, 0, 100, 10, &pe),
        CLIP_END,
        withId(testClipStart(10, 0, 20, 10, .{}), 50),
        testCustomCmd(0, 0, 100, 10, &pe),
        CLIP_END,
        withId(testClipStart(10, 20, 20, 20, .{}), 60),
        withId(testCustomCmd(0, 20, 100, 20, &ve), 61),
        CLIP_END,
    };
    const PixelRect = kiln.gfx.viewport.PixelRect;
    const clear = [4]f32{ 0, 0, 1, 1 };
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(@as(usize, 2), cp.draws);
    try std.testing.expectEqual(PixelRect{ .x = 10, .y = 0, .w = 20, .h = 20 }, vp.last.?.clip.?);

    cp.draws = 0;
    _ = r.patchGroupTransform(1, 40, 0, 1, 1, 0, 0);
    r.replayPatchedEx(.{ .clear_color = clear, .time_secs = 1 });
    try std.testing.expectEqual([2]u32{ 1, 1 }, cp.counts[0..2].*);
    try std.testing.expectEqual(PixelRect{ .x = 10, .y = 30, .w = 20, .h = 10 }, cp.clips[0].?);
    try std.testing.expectEqual(PixelRect{ .x = 50, .y = 30, .w = 20, .h = 10 }, cp.clips[1].?);
    for ([_]i32{ 12, 52 }) |x| try std.testing.expectEqual([4]u8{ 0, 255, 0, 255 }, rig.px(x, 5));
    try std.testing.expectEqual([4]u8{ 0, 0, 255, 255 }, rig.px(40, 5));
    // The moved clip invalidates the keyed result, and a full render prepares under the moved clip at once.
    const moved = PixelRect{ .x = 50, .y = 0, .w = 20, .h = 20 };
    try std.testing.expectEqual(@as(usize, 2), vp.prepares);
    try std.testing.expectEqual(moved, vp.last.?.clip.?);
    try std.testing.expectEqual([4]u8{ 255, 0, 0, 255 }, rig.px(52, 30));
    try std.testing.expectEqual([4]u8{ 0, 0, 255, 255 }, rig.px(12, 30));
    cp.draws = 0;
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(@as(usize, 2), vp.prepares);
    r.invalidateViewport(3);
    cp.draws = 0;
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(moved, vp.last.?.clip.?);
    try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
}

test "paint contract measures what a rounded clip leaves of text and fills" {
    const cl = kiln.layout.clay;
    var c = try ContractRig.init();
    defer c.deinit();
    const card = cl.id("card");
    try c.rig.r.setElementClipRadii(card.id, @splat(40));
    for ([_]bool{ false, true }) |in_corner| {
        c.begin();
        cl.openElement(.{ .id = card, .layout = .{ .sizing = .{ .width = cl.sizingFixed(120), .height = cl.sizingFixed(120) }, .childAlignment = .{ .y = if (in_corner) cl.c.CLAY_ALIGN_Y_TOP else cl.c.CLAY_ALIGN_Y_CENTER } }, .backgroundColor = cl.rgba(40, 50, 70, 255), .cornerRadius = cl.cornerRadius(40), .clip = .{ .horizontal = true, .vertical = true } });
        _ = c.box("ok", .{ .w = 30, .ann = .{ .id = "chip", .role = .button } });
        cl.closeElement();
        c.sem.annotate(card, .{ .id = "card", .role = .panel });
        c.end();
        if (in_corner) try c.expect(.{}, &.{.{ .unexpected_clip, "chip" }}) else try c.expect(.{}, &.{});
    }
}

test "queueShapedText keeps ink that offsets carry far left of the run's origin" {
    const Shaped = struct {
        fn emit(_: *anyopaque, r: *Renderer, _: LogicalRect, _: u32, _: ?*const anyopaque, _: *const PassFrame) void {
            r.queueShapedText(&.{.{ .codepoint = 'M', .x_offset = -200, .x_advance = -10 }}, 210, 10, 20, .{ .font_id = 0, .font_size = 14, .color = @splat(255) });
            r.queueShapedText(&.{.{ .codepoint = 'M', .x_advance = 10 }}, 210, 10, 20, .{ .font_id = 0, .font_size = 14, .color = @splat(255) });
        }
    };
    var rig = try PixelRig.init(100, 40, 1.0, DEMO_ATLAS);
    defer rig.deinit();
    var unused: u8 = 0;
    const pass = kiln.gfx.pass.CustomPass{ .ctx = &unused, .emit = Shaped.emit };
    var e = custom_mod.CustomElement.customPass(&pass, null);
    var k = [_]clay_c.Clay_RenderCommand{testCustomCmd(0, 0, 100, 40, &e)};
    rig.draw(&k, 1.0);
    try std.testing.expectEqual(@as(usize, 1), rig.r.text_instances.items.len); // the offscreen one is culled
    var brightest: u8 = 0;
    for (10..26) |x| for (10..30) |y| {
        brightest = @max(brightest, rig.px(@intCast(x), @intCast(y))[0]);
    };
    try std.testing.expect(brightest > 200);
}

test "a secret projected into a viewport is masked by itself, not with the whole viewport" {
    const cl = kiln.layout.clay;
    const Scene = struct {
        fn prepare(_: *anyopaque, _: kiln.gfx.viewport.ViewportContext) kiln.gfx.viewport.CompositeResult {
            return .skip;
        }
        fn describe(_: *anyopaque, vp: kiln.gfx.viewport.ViewportContext, out: *kiln.layout.semantics.SemanticWriter) void {
            out.emit(.{ .id = "stage.token", .role = .viewport_object, .privacy = .secret }, .{ .x = vp.logical.x + 20, .y = vp.logical.y + 20, .w = 10, .h = 10 });
        }
    };
    var c = try ContractRig.init();
    defer c.deinit();
    var unused: u8 = 0;
    var e = custom_mod.CustomElement.gpuViewport(.{ .id = 1, .hooks = .{ .ctx = &unused, .prepare = Scene.prepare, .describe = Scene.describe } });
    c.begin();
    cl.openElement(.{ .id = cl.id("stage"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(100), .height = cl.sizingFixed(60) } }, .custom = .{ .customData = &e } });
    cl.closeElement();
    c.end();
    const rects = try c.rig.r.collectPrivateMaskRects(std.testing.allocator, &c.sem);
    defer std.testing.allocator.free(rects);
    try std.testing.expect(rects.len > 0);
    for (rects) |m| try std.testing.expectEqual(kiln.layout.semantics.Bounds{ .x = 30, .y = 30, .w = 10, .h = 10 }, m.bounds);
    var res = try c.rig.r.explain(std.testing.allocator, 90, 50, &c.sem);
    defer res.deinit(std.testing.allocator);
    try std.testing.expectEqual(tables.Lane.gpu_viewport, res.top().?.lane);
    try std.testing.expect(!res.redacted);
}

test "replayStable preserves pending patchRectColor for a subsequent replayPatched" {
    var rig = try PixelRig.init(64, 64, 1.0, DEMO_ATLAS);
    defer rig.deinit();
    var cmds = [_]clay_c.Clay_RenderCommand{
        testRectCmd(8, 8, 32, 32, .{ 20, 40, 220, 255 }),
    };
    cmds[0].id = 1;
    rig.draw(&cmds, 1.0);
    const slot = rig.r.findRectSlot(1).?;
    rig.r.patchRectColor(slot, .{ 220, 30, 30, 255 }, .{ 220, 30, 30, 255 });
    rig.r.replayStable(.{ 0, 0, 0, 1 });
    // replayStable did not upload the patch yet; framebuffer still shows original blue.
    try std.testing.expect(rig.px(24, 24)[2] > 200 and rig.px(24, 24)[0] < 40);
    rig.r.replayPatched(.{ 0, 0, 0, 1 });
    // Pending patch must survive replayStable and take effect on replayPatched.
    try std.testing.expect(rig.px(24, 24)[0] > 200 and rig.px(24, 24)[2] < 40);

    // Once all 3 VBO ring slots hold an identical frame, shadow-diffing uploads 0 bytes off macOS.
    var diag = kiln.gfx.renderer.Diagnostics{};
    rig.r.setDiagnostics(&diag);
    defer rig.r.setDiagnostics(null);
    for (0..4) |_| rig.draw(&cmds, 1.0);
    if (@import("builtin").os.tag != .macos) {
        try std.testing.expectEqual(@as(usize, 0), diag.uploaded_vbo_bytes);
    }
}

test "setElementGroup propagates through non-clip containers to borders, text, nested overrides, and privacy masks" {
    const cl = kiln.layout.clay;
    var c = try ContractRig.init();
    defer c.deinit();

    const card = cl.id("nonclip.card");
    const secret_box = cl.id("nonclip.secret");
    const badge = cl.id("nonclip.badge");
    try c.rig.r.setElementGroup(card.id, 1);
    try c.rig.r.setElementGroup(badge.id, 2);

    c.begin();
    // Non-clip container: no `.clip` config at all.
    cl.openElement(.{
        .id = card,
        .layout = .{
            .layoutDirection = cl.c.CLAY_TOP_TO_BOTTOM,
            .sizing = .{ .width = cl.sizingFixed(96), .height = cl.sizingFixed(72) },
            .padding = cl.paddingAll(8),
            .childGap = 6,
        },
        .backgroundColor = .{ .r = 30, .g = 80, .b = 200, .a = 255 },
        .border = .{ .color = .{ .r = 250, .g = 220, .b = 40, .a = 255 }, .width = .{ .left = 4, .right = 4, .top = 4, .bottom = 4 } },
    });
    cl.openElement(.{
        .id = secret_box,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(72), .height = cl.sizingFixed(22) } },
    });
    cl.text("PIN 9999", .{ .fontId = 0, .fontSize = 16, .textColor = .{ .r = 255, .g = 255, .b = 255, .a = 255 } });
    c.sem.annotate(secret_box, .{ .id = "pin", .role = .input, .label = "PIN", .privacy = .secret });
    cl.closeElement();
    cl.openElement(.{
        .id = badge,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(32), .height = cl.sizingFixed(18) } },
        .backgroundColor = .{ .r = 220, .g = 40, .b = 50, .a = 255 },
    });
    cl.closeElement();
    cl.closeElement();
    c.end();

    // Move outer non-clip container right by 100 px and inner badge down by 80 px independently.
    try std.testing.expect(c.rig.r.patchGroupTransform(1, 100, 0, 1, 1, 0, 0));
    try std.testing.expect(c.rig.r.patchGroupTransform(2, 0, 80, 1, 1, 0, 0));
    c.rig.r.replayPatched(.{ 20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1 });

    // Card fill moved from x=10..106 to x=110..206 (ContractRig pads root by 10).
    try std.testing.expect(c.rig.px(40, 40)[2] < 40);
    try std.testing.expect(c.rig.px(140, 60)[2] > 170);
    // Card border (derived Clay border ID) moved with group 1 to x=112, y=12.
    const border_px = c.rig.px(112, 12);
    try std.testing.expect(border_px[0] > 210 and border_px[1] > 180 and border_px[2] < 80);
    // Wrapped text (derived Clay text ID) inside secret_box moved with group 1 (lit white glyphs at x=118..180, y=18..40).
    var max_text_r: u8 = 0;
    for (118..180) |x| for (18..40) |y| {
        max_text_r = @max(max_text_r, c.rig.px(@intCast(x), @intCast(y))[0]);
    };
    try std.testing.expect(max_text_r > 200);
    // Innermost tag wins: badge moved by group 2 (dy=+80, NOT dx=+100).
    const badge_px = c.rig.px(30, 130);
    try std.testing.expect(badge_px[0] > 190 and badge_px[2] < 80);
    // Privacy masking follows the secret text to its moved non-clip container pose.
    const masks = try c.rig.r.collectPrivateMaskRects(std.testing.allocator, &c.sem);
    defer std.testing.allocator.free(masks);
    var covered_moved = false;
    for (masks) |m| {
        if (m.privacy == .secret and m.bounds.x >= 110 and m.bounds.x <= 125 and m.bounds.w >= 40) covered_moved = true;
    }
    try std.testing.expect(covered_moved);
}

test "HeadlessDriver verify_paint honors min_body_contrast and reports explain/verify_paint capabilities" {
    const cl = kiln.layout.clay;
    const App = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *cl.LayoutContext, sem: *kiln.layout.semantics.SemanticTree) void {
            const label = cl.id("body.note");
            cl.openElement(.{
                .id = cl.id("root"),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .padding = cl.paddingAll(12) },
                .backgroundColor = .{ .r = 20, .g = 20, .b = 20, .a = 255 },
            });
            cl.openElement(.{
                .id = label,
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(140), .height = cl.sizingFixed(24) } },
            });
            // ~3.5:1 contrast against rgb(20,20,20): passes default 3.0, fails body 4.5.
            cl.text("Body copy", .{ .fontId = 0, .fontSize = 16, .textColor = .{ .r = 108, .g = 108, .b = 108, .a = 255 } });
            sem.annotate(label, .{ .id = "body.note", .role = .text, .label = "Body copy" });
            cl.closeElement();
            cl.closeElement();
        }
    };
    var dummy: u8 = 0;
    var drv = try kiln.headless.driver.HeadlessDriver.init(std.testing.allocator, .{
        .width = 200,
        .height = 80,
    }, DEMO_ATLAS, .{
        .ctx = &dummy,
        .update = App.update,
        .layout = App.layout,
    });
    defer drv.deinit();

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try drv.handleCommandJson("{\"op\":\"snapshot\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"explain\":true,\"verify_paint\":true") != null);

    out.clearRetainingCapacity();
    try drv.handleCommandJson("{\"op\":\"verify_paint\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"paint\":{\"ok\":true") != null);

    out.clearRetainingCapacity();
    try drv.handleCommandJson("{\"op\":\"verify_paint\",\"min_body_contrast\":4.5}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"paint\":{\"ok\":false") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"kind\":\"low_contrast\"") != null);

    // Legacy backendHooks() keeps verify_paint_with_options null so consumer overrides and clears stay effective.
    const Custom = struct {
        fn override(_: *anyopaque, _: *const kiln.layout.semantics.SemanticTree, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":false,\"custom\":true}");
        }
    };
    var custom_hooks = drv.backendHooks();
    custom_hooks.verify_paint = Custom.override;
    out.clearRetainingCapacity();
    try drv.session.handleCommandJson(custom_hooks, "{\"op\":\"verify_paint\"}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":true,\"paint\":{\"ok\":false,\"custom\":true}}\n", out.written());

    var disabled_hooks = drv.backendHooks();
    disabled_hooks.verify_paint = null;
    out.clearRetainingCapacity();
    try drv.session.handleCommandJson(disabled_hooks, "{\"op\":\"verify_paint\"}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"verify_paint_unsupported\"}\n", out.written());
}

test "bindImageUnits pads unused uTex[0..7] slots for the built-in image lane" {
    var rig = try PixelRig.init(64, 64, 1.0, null);
    defer rig.deinit();
    const r = rig.r;
    const t1 = try r.textures.uploadRgba("slot_a", 1, 1, &.{ 255, 0, 0, 255 }, .{ .mipmaps = false });
    var img = custom_mod.Image{ .key = "slot_a" };
    var cmd = testCmdAt(clay_c.CLAY_RENDER_COMMAND_TYPE_IMAGE, 4, 4, 16, 16);
    cmd.renderData = .{ .image = .{ .imageData = &img } };
    var cmds = [_]clay_c.Clay_RenderCommand{cmd};
    rig.draw(&cmds, 1.0);

    for (1..9) |unit| {
        gl.glActiveTexture(@as(gl.GLenum, gl.GL_TEXTURE0) + @as(gl.GLenum, @intCast(unit)));
        var bound: gl.GLint = 0;
        gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D, &bound);
        try std.testing.expectEqual(@as(gl.GLint, @intCast(t1.tex_id)), bound);
    }
    gl.glActiveTexture(gl.GL_TEXTURE0);
}

test "CustomPass use_gpu_clip batches across rounded clips, follows group motion, and redacts private poses" {
    const cl = kiln.layout.clay;
    const shaders = kiln.gfx.shaders;
    const pass_mod = kiln.gfx.pass;

    const GpuPass = struct {
        const Inst = extern struct {
            rect: [4]f32,
            color: [4]u8,
            meta: [4]u8,
        };
        const VERT = "#version 300 es\nprecision highp float;\n" ++ shaders.FRAME_VERT_GLSL ++
            \\layout(location=0) in vec4 aRect;
            \\layout(location=1) in vec4 aColor;
            \\layout(location=2) in vec4 aMeta;
            \\uniform vec2 uCanvas;
            \\flat out vec4 vColor;
            \\void main() {
            \\    vec2 c = vec2((gl_VertexID == 1 || gl_VertexID == 2 || gl_VertexID == 5) ? 1.0 : 0.0,
            \\                  (gl_VertexID == 2 || gl_VertexID == 4 || gl_VertexID == 5) ? 1.0 : 0.0);
            \\    placeCorner(aRect.xy, aRect.zw, c, aMeta, uCanvas);
            \\    vColor = aColor;
            \\}
        ;
        const FRAG = "#version 300 es\nprecision highp float;\n" ++ shaders.SD_ROUNDED_BOX_GLSL ++
            \\uniform float uPxScale;
        ++ shaders.FRAME_FRAG_GLSL ++
            \\flat in vec4 vColor;
            \\out vec4 oColor;
            \\void main() {
            \\    float m = frameMask();
            \\    oColor = vec4(vColor.rgb, vColor.a * m);
            \\}
        ;

        prog: gl.GLuint = 0,
        vao: gl.GLuint = 0,
        loc_canvas: gl.GLint = -1,
        loc_px_scale: gl.GLint = -1,
        pass: pass_mod.CustomPass = undefined,
        draw_calls: u32 = 0,

        fn init(self: *@This(), use_gpu_clip: bool) void {
            self.pass = .{
                .ctx = self,
                .instance_stride = @sizeOf(Inst),
                .emit = emit,
                .draw = draw,
                .use_gpu_clip = use_gpu_clip,
            };
        }

        fn deinit(self: *@This()) void {
            if (self.vao != 0) gl.glDeleteVertexArrays(1, &self.vao);
            if (self.prog != 0) gl.glDeleteProgram(self.prog);
        }

        const EmitSpec = struct {
            color: [4]u8,
            overflow_right: f32 = 0,
        };

        fn emit(raw: *anyopaque, r: *kiln.gfx.renderer.Renderer, box: kiln.gfx.viewport.LogicalRect, _: u32, data: ?*const anyopaque, frame: *const pass_mod.PassFrame) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const spec: *const EmitSpec = @ptrCast(@alignCast(data.?));
            const meta = r.activeFrameMeta();
            std.debug.assert(meta[2] == frame.clip_id and meta[3] == frame.group_id);
            const paint_box = kiln.gfx.viewport.LogicalRect{ .x = box.x, .y = box.y, .w = box.w + spec.overflow_right, .h = box.h };
            const inst = Inst{
                .rect = .{ paint_box.x, paint_box.y, paint_box.w, paint_box.h },
                .color = spec.color,
                .meta = if (self.pass.use_gpu_clip) meta else .{ 0, 0, 0, 0 },
            };
            r.queuePassInstance(&self.pass, paint_box, std.mem.asBytes(&inst));
        }

        fn draw(raw: *anyopaque, run: pass_mod.PassRun, frame: *const pass_mod.PassFrame) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.prog == 0) {
                self.prog = frame.program_cache.link(VERT, FRAG) catch unreachable;
                shaders.bindFrameBlocks(self.prog);
                self.loc_canvas = gl.glGetUniformLocation(self.prog, "uCanvas");
                self.loc_px_scale = gl.glGetUniformLocation(self.prog, "uPxScale");
                pass_mod.initVao(Inst, &self.vao, frame.caps.separate_vertex_bindings);
            }
            gl.glUseProgram(self.prog);
            gl.glUniform2f(self.loc_canvas, frame.logical_w, frame.logical_h);
            gl.glUniform1f(self.loc_px_scale, frame.dpr);
            pass_mod.bindRun(Inst, self.vao, run, frame.caps.separate_vertex_bindings);
            gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(run.instance_count));
            self.draw_calls += 1;
        }
    };

    var c = try ContractRig.init();
    defer c.deinit();
    const r = c.rig.r;
    var gpu_pass = GpuPass{};
    gpu_pass.init(true);
    defer gpu_pass.deinit();
    var legacy_pass = GpuPass{};
    legacy_pass.init(false);
    defer legacy_pass.deinit();

    const red = GpuPass.EmitSpec{ .color = .{ 220, 40, 40, 255 } };
    // Overflow 20px past the 30px semantic box inside the 50px clip so privacy relies on PassMark's group_id.
    const green = GpuPass.EmitSpec{ .color = .{ 40, 210, 80, 255 }, .overflow_right = 20 };
    const blue = GpuPass.EmitSpec{ .color = .{ 40, 120, 230, 255 } };

    // 1. Two distinct rounded clips + a moved group batch into 1 pass_draws call for use_gpu_clip=true.
    const card_a = cl.id("gp.card_a");
    const card_b = cl.id("gp.card_b");
    const secret_el = cl.id("gp.secret");
    const legacy_card = cl.id("gp.legacy");
    try r.setElementClipRadii(card_a.id, .{ 16, 16, 16, 16 });
    try r.setElementClipRadii(card_b.id, .{ 12, 12, 12, 12 });
    try r.setElementGroup(card_b.id, 3);
    try r.setElementGroup(legacy_card.id, 3);

    c.begin();
    // Card A at (10,10) 60x60 with rounded clip radius 16.
    cl.openElement(.{
        .id = card_a,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(60), .height = cl.sizingFixed(60) } },
        .clip = .{ .horizontal = true, .vertical = true },
    });
    const el_a = c.layout.allocCustom(custom_mod.CustomElement.customPass(&gpu_pass.pass, &red));
    cl.openElement(.{
        .id = cl.id("gp.a_item"),
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(60), .height = cl.sizingFixed(60) } },
        .custom = .{ .customData = el_a },
    });
    cl.closeElement();
    cl.closeElement();

    // Card B at (10,80) 50x40 in group 3, containing a 30px .secret element whose CustomPass overflows +20px right.
    cl.openElement(.{
        .id = card_b,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(50), .height = cl.sizingFixed(40) } },
        .clip = .{ .horizontal = true, .vertical = true },
    });
    const el_b = c.layout.allocCustom(custom_mod.CustomElement.customPass(&gpu_pass.pass, &green));
    cl.openElement(.{
        .id = secret_el,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(30), .height = cl.sizingFixed(40) } },
        .custom = .{ .customData = el_b },
    });
    c.sem.annotate(secret_el, .{ .id = "gp.secret", .role = .custom, .label = "Secret pass", .privacy = .secret });
    cl.closeElement();
    cl.closeElement();

    // Legacy pass (use_gpu_clip=false) at (10,110) 40x30 inside non-clip group 3: must NOT move or fade.
    cl.openElement(.{
        .id = legacy_card,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(40), .height = cl.sizingFixed(30) } },
    });
    const el_leg = c.layout.allocCustom(custom_mod.CustomElement.customPass(&legacy_pass.pass, &blue));
    cl.openElement(.{
        .id = cl.id("gp.leg_item"),
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(40), .height = cl.sizingFixed(30) } },
        .custom = .{ .customData = el_leg },
    });
    cl.closeElement();
    cl.closeElement();
    c.end();

    // gpu_pass batched both card_a and card_b into a single draw call across two distinct rounded clips.
    try std.testing.expectEqual(@as(u32, 1), gpu_pass.draw_calls);
    const bg = c.rig.px(310, 190);
    // Card A's top-left rounded corner (11,11) is clipped out (allowing ±1 LSB background dither), while center (40,40) is red.
    for (bg, c.rig.px(11, 11)) |want, got| try expectNearU8(want, got, 1);
    try std.testing.expect(c.rig.px(40, 40)[0] > 200 and c.rig.px(40, 40)[1] < 60);

    // explain() respects rounded clips on use_gpu_clip=true CustomPass items.
    var ex_corner = try r.explain(std.testing.allocator, 11.5, 11.5, &c.sem);
    defer ex_corner.deinit(std.testing.allocator);
    var saw_clipped_corner = false;
    for (ex_corner.hits) |h| if (h.lane == .custom_pass and h.clipped_out) {
        saw_clipped_corner = true;
    };
    try std.testing.expect(saw_clipped_corner);

    // 2. Group transform + opacity on replayPatched moves gpu_pass with 0 VBO upload, while legacy stays put.
    var diag = kiln.gfx.renderer.Diagnostics{};
    r.setDiagnostics(&diag);
    defer r.setDiagnostics(null);
    const clear = [4]f32{ 20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1 };
    try std.testing.expect(r.patchGroupTransform(3, 120, 0, 1, 1, 0, 0));
    try std.testing.expect(r.patchGroupOpacity(3, 0.5));
    r.replayPatched(clear);
    try std.testing.expectEqual(@as(usize, 0), diag.uploaded_vbo_bytes);
    try std.testing.expect(diag.uploaded_ubo_bytes > 0);

    // Secret gpu_pass moved from x=10..60, y=80..120 to x=130..180 at 50% opacity over the root background.
    for (bg, c.rig.px(30, 100)) |want, got| try expectNearU8(want, got, 1);
    try std.testing.expect(c.rig.px(155, 100)[1] >= 100 and c.rig.px(155, 100)[1] <= 125);
    // Legacy pass (use_gpu_clip=false) stayed at layout x=10..50, y=130..160 (still solid blue, NOT at x=150).
    try std.testing.expect(c.rig.px(30, 145)[2] > 200);
    for (bg, c.rig.px(150, 145)) |want, got| try expectNearU8(want, got, 1);

    // 3. collectPrivateMaskRects covers the moved overflow (+20px) of the secret CustomPass, and
    // explain() at the moved pose sets redacted=true while withholding the secret custom_pass hit.
    var ex_secret = try r.explain(std.testing.allocator, 170.5, 100.5, &c.sem);
    defer ex_secret.deinit(std.testing.allocator);
    try std.testing.expect(ex_secret.redacted);
    for (ex_secret.hits) |h| try std.testing.expect(h.lane != .custom_pass);

    const raw_fb = try readRig(&c.rig);
    defer std.testing.allocator.free(raw_fb);
    var leak_rep = try r.verifyPaintContracts(std.testing.allocator, &c.sem, .{
        .framebuffer = .{ .rgba = raw_fb, .width = c.rig.egl.width, .height = c.rig.egl.height },
    });
    defer leak_rep.deinit(std.testing.allocator);
    try std.testing.expect(!leak_rep.ok);

    const masks = try r.collectPrivateMaskRects(std.testing.allocator, &c.sem);
    defer std.testing.allocator.free(masks);
    var covered_overflow = false;
    for (masks) |m| {
        if (m.privacy == .secret and m.bounds.x <= 170 and m.bounds.x + m.bounds.w >= 175 and m.bounds.y <= 100.5 and m.bounds.y + m.bounds.h >= 100.5) covered_overflow = true;
        kiln.headless.session.maskBoundsPixelsXY(raw_fb, c.rig.egl.width, c.rig.egl.height, 1.0, 1.0, m.bounds, m.privacy, clear);
    }
    try std.testing.expect(covered_overflow);
    var masked_rep = try r.verifyPaintContracts(std.testing.allocator, &c.sem, .{
        .framebuffer = .{ .rgba = raw_fb, .width = c.rig.egl.width, .height = c.rig.egl.height },
    });
    defer masked_rep.deinit(std.testing.allocator);
    try std.testing.expect(masked_rep.ok);

    // 4. Nested square clip cutting a rounded ancestor's corner + gpu_clip_limit=1 fallback.
    const outer_round = cl.id("gp.outer_round");
    const inner_sq = cl.id("gp.inner_sq");
    try r.setElementClipRadii(outer_round.id, .{ 24, 24, 24, 24 });
    c.begin();
    cl.openElement(.{
        .id = outer_round,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(80), .height = cl.sizingFixed(80) } },
        .clip = .{ .horizontal = true, .vertical = true },
    });
    cl.openElement(.{
        .id = inner_sq,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(50), .height = cl.sizingFixed(50) } },
        .clip = .{ .horizontal = true, .vertical = true },
    });
    const el_nested = c.layout.allocCustom(custom_mod.CustomElement.customPass(&gpu_pass.pass, &red));
    cl.openElement(.{
        .id = cl.id("gp.nested_item"),
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(80), .height = cl.sizingFixed(80) } },
        .custom = .{ .customData = el_nested },
    });
    cl.closeElement();
    cl.closeElement();
    cl.closeElement();
    c.end();
    // Rounded outer corner (12,12) is clipped by shader; square inner edge (65,30) is cut by hardware scissor; (35,35) is red.
    for (bg, c.rig.px(12, 12)) |want, got| try expectNearU8(want, got, 1);
    for (bg, c.rig.px(65, 30)) |want, got| try expectNearU8(want, got, 1);
    try std.testing.expect(c.rig.px(35, 35)[0] > 200);

    // gpu_clip_limit=1 forces hardware scissor fallback cleanly.
    const saved_limit = r.gpu_clip_limit;
    r.gpu_clip_limit = 1;
    defer r.gpu_clip_limit = saved_limit;
    c.begin();
    cl.openElement(.{
        .id = inner_sq,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(40), .height = cl.sizingFixed(40) } },
        .clip = .{ .horizontal = true, .vertical = true },
    });
    const el_fb = c.layout.allocCustom(custom_mod.CustomElement.customPass(&gpu_pass.pass, &red));
    cl.openElement(.{
        .id = cl.id("gp.fb_item"),
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(80), .height = cl.sizingFixed(80) } },
        .custom = .{ .customData = el_fb },
    });
    cl.closeElement();
    cl.closeElement();
    c.end();
    try std.testing.expect(c.rig.px(25, 25)[0] > 200);
    for (bg, c.rig.px(60, 25)) |want, got| try expectNearU8(want, got, 1);
}

test "LiveCaptureFbo.verifyPaintWithOptions masks group-moved secrets and honors thresholds" {
    const cl = kiln.layout.clay;
    const clear = [4]f32{ 0.08, 0.08, 0.08, 1.0 };
    var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = 240, .height = 120, .format = .rgba8 });
    defer egl.deinit();
    const r = try kiln.gfx.renderer.Renderer.init(std.testing.allocator, .{
        .fb_width = 240,
        .fb_height = 120,
        .logical_width = 240,
        .logical_height = 120,
    }, DEMO_ATLAS);
    defer r.deinit();
    const layout = try cl.LayoutContext.init(std.testing.allocator, .{ .width = 240, .height = 120 }, kiln.text.atlas.TextAtlas.measureCallback, r.text_atlas);
    defer layout.deinit();
    var sem = kiln.layout.semantics.SemanticTree.init(std.testing.allocator);
    defer sem.deinit();

    var fbo = kiln_agent.live_host.LiveCaptureFbo(gl){};
    defer fbo.deinit();

    // Uninitialized FBO fails cleanly with InvalidDimensions.
    var uninit_out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer uninit_out.deinit();
    try std.testing.expectError(error.InvalidDimensions, fbo.verifyPaintWithOptions(
        std.testing.allocator,
        r,
        &sem,
        1.0,
        clear,
        .{},
        &uninit_out.writer,
    ));

    try fbo.ensureSize(240, 120);
    const secret_id = cl.id("live.secret");
    const body_id = cl.id("live.body");
    try r.setElementGroup(secret_id.id, 1);

    layout.beginLayout();
    sem.reset();
    cl.openElement(.{
        .id = cl.id("live.root"),
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(240), .height = cl.sizingFixed(120) }, .layoutDirection = cl.c.CLAY_TOP_TO_BOTTOM, .childGap = 8, .padding = cl.paddingAll(8) },
        .backgroundColor = cl.rgba(20, 20, 20, 255),
    });
    cl.openElement(.{
        .id = secret_id,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(60), .height = cl.sizingFixed(24) } },
        .backgroundColor = cl.rgba(240, 40, 40, 255),
    });
    sem.annotate(secret_id, .{ .id = "live.secret", .role = .panel, .privacy = .secret });
    cl.closeElement();
    cl.openElement(.{
        .id = body_id,
        .layout = .{ .sizing = .{ .width = cl.sizingFixed(200), .height = cl.sizingFixed(24) } },
        .backgroundColor = cl.rgba(20, 20, 20, 255),
    });
    // Mid-gray text on dark gray background: contrast ~3.6:1 (passes 3.0, fails 4.5).
    cl.text("Body copy", .{ .fontId = 0, .fontSize = 14, .textColor = cl.rgba(115, 115, 115, 255) });
    sem.annotate(body_id, .{ .id = "live.body", .role = .text, .label = "Body copy" });
    cl.closeElement();
    cl.closeElement();
    const cmds = layout.endLayout();
    sem.resolve(layout);

    r.setMainFbo(fbo.fbo);
    fbo.bind();
    r.render(cmds, .{
        .logical_w = 240,
        .logical_h = 120,
        .fb_w = 240,
        .fb_h = 120,
        .dpr = 1.0,
        .clear_color = clear,
        .semantics = &sem,
    });
    // Move the .secret element via group transform and replay before verifyPaintWithOptions.
    try std.testing.expect(r.patchGroupTransform(1, 80, 0, 1, 1, 0, 0));
    try std.testing.expect(r.retainedFrameValid());
    fbo.bind();
    r.replayPatched(clear);

    // Default thresholds pass (contrast ~3.6 >= 3.0, and moved secret is masked so no privacy_leak).
    var rep_default: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer rep_default.deinit();
    try fbo.verifyPaintWithOptions(std.testing.allocator, r, &sem, 1.0, clear, .{}, &rep_default.writer);
    try std.testing.expect(std.mem.find(u8, rep_default.written(), "\"ok\":true") != null);

    // Stricter min_body_contrast=4.5 reports low_contrast while still passing privacy_leak.
    var rep_strict: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer rep_strict.deinit();
    try fbo.verifyPaintWithOptions(std.testing.allocator, r, &sem, 1.0, clear, .{ .min_body_contrast = 4.5 }, &rep_strict.writer);
    try std.testing.expect(std.mem.find(u8, rep_strict.written(), "\"ok\":false") != null);
    try std.testing.expect(std.mem.find(u8, rep_strict.written(), "\"low_contrast\"") != null);
    try std.testing.expect(std.mem.find(u8, rep_strict.written(), "\"privacy_leak\"") == null);
}
