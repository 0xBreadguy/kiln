//! Flagship Kiln demo & end-to-end headless EGL/CGL verification suite.
//! Proves:
//! - Clay v0.14 layout + KLA1 pre-baked EAC-R11 font atlas + instanced SDF rects
//! - Two-phase multi-pass custom GPU viewport (`GL_RGBA16F` HDR + bloom composite) sharing `ProgramCache`
//! - `ViewportInput` normalized UV click-to-focus + `describe()` 3D semantic projection
//! - Deterministic headless EGL `snapshot / act / seek / resize / export_frame` (1080p & 4K) + PBO `ReadbackRing`
//! - Interactive 60 fps SDL3 desktop host with 4 Hz idle pacing
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const kiln = @import("kiln");
const gl_mod = kiln.gfx.gl;
const gl = gl_mod.c;
const clay_mod = kiln.layout.clay;
const clay = clay_mod.c;
const custom = kiln.layout.custom;
const semantics_mod = kiln.layout.semantics;
const viewport_mod = kiln.gfx.viewport;
const motion = kiln.motion;
const host_types = kiln.host.types;

const debug_mode = builtin.mode == .debug or builtin.mode == .safe;
pub const std_options: std.Options = .{
    .allow_stack_tracing = debug_mode,
    .networking = false,
    .signal_stack_size = if (debug_mode) 1 << 18 else null,
};

const DEMO_USAGE = if (build_options.enable_sdl3)
    "usage: kiln-demo [--verify-headless | --ndjson] (default: interactive SDL3)\n"
else
    "usage: kiln-headless-verify [--verify-headless | --ndjson] (default: --verify-headless)\n";

const DEMO_ATLAS = @embedFile("demo_atlas");
const gpu_checks_renderer = @import("gpu_checks_renderer.zig");

const FULLSCREEN_VERT =
    \\#version 300 es
    \\precision highp float;
    \\const vec2 POS[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    \\out vec2 vUv;
    \\void main() {
    \\    vec2 p = POS[gl_VertexID];
    \\    vUv = p * 0.5 + 0.5;
    \\    gl_Position = vec4(p, 0.0, 1.0);
    \\}
;

/// Pass 1: Renders an HDR (`GL_RGBA16F`) procedural 3D studio stage with depth in alpha
/// and a luminous focus beacon centered at `uFocusUv` (top-left UV).
const HDR_SCENE_FRAG =
    \\#version 300 es
    \\precision highp float;
    \\in vec2 vUv;
    \\uniform vec2 uFocusUv;
    \\uniform float uTime;
    \\uniform float uBoost;
    \\out vec4 fragColor;
    \\void main() {
    \\    vec2 uv = vec2(vUv.x, 1.0 - vUv.y); // top-left UV
    \\    vec3 bg = mix(vec3(0.03, 0.035, 0.055), vec3(0.11, 0.09, 0.14), 1.0 - uv.y);
    \\    // Subtle perspective grid
    \\    vec2 g = abs(fract(uv * vec2(12.0, 8.0) - 0.5) - 0.5);
    \\    float grid = 1.0 - smoothstep(0.0, 0.035, min(g.x, g.y));
    \\    bg += vec3(0.05, 0.07, 0.10) * grid;
    \\    // HDR focus beacon (> 1.0 luminance to exercise RGBA16F + bloom)
    \\    float d = length((uv - uFocusUv) * vec2(1.777, 1.0));
    \\    float core = exp(-d * 18.0) * (2.6 + uBoost * 1.4);
    \\    float ring = exp(-abs(d - 0.11 - 0.01 * sin(uTime * 2.0)) * 90.0) * 1.5;
    \\    vec3 hdr = bg + vec3(1.0, 0.72, 0.34) * core + vec3(0.35, 0.78, 1.0) * ring;
    \\    float depth = clamp(d, 0.0, 1.0);
    \\    fragColor = vec4(hdr, depth);
    \\}
;

/// Pass 2: Simple bloom + ACES-like filmic tonemap from HDR `RGBA16F` -> resolved `RGBA8`.
const TONEMAP_BLOOM_FRAG =
    \\#version 300 es
    \\precision highp float;
    \\in vec2 vUv;
    \\uniform sampler2D uHdrTex;
    \\uniform vec2 uTexelSize;
    \\out vec4 fragColor;
    \\vec3 aces(vec3 x) {
    \\    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    \\}
    \\void main() {
    \\    vec3 center = texture(uHdrTex, vUv).rgb;
    \\    vec3 bloom = vec3(0.0);
    \\    for (int i = -2; i <= 2; i++) {
    \\        float w = 1.0 - abs(float(i)) * 0.18;
    \\        vec3 sh = texture(uHdrTex, vUv + vec2(float(i) * 4.0 * uTexelSize.x, 0.0)).rgb;
    \\        vec3 sv = texture(uHdrTex, vUv + vec2(0.0, float(i) * 4.0 * uTexelSize.y)).rgb;
    \\        bloom += max(sh - vec3(1.0), vec3(0.0)) * w + max(sv - vec3(1.0), vec3(0.0)) * w;
    \\    }
    \\    vec3 col = aces(center + bloom * 0.14);
    \\    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
    \\}
;

/// Custom multi-pass HDR + Bloom GPU viewport.
const HdrStageViewport = struct {
    const ColorTarget = struct {
        fbo: gl.GLuint = 0,
        tex: gl.GLuint = 0,

        fn delete(self: *ColorTarget) void {
            if (self.fbo != 0) gl.glDeleteFramebuffers(1, &self.fbo);
            if (self.tex != 0) gl.glDeleteTextures(1, &self.tex);
            self.* = .{};
        }
    };

    const GlRes = struct {
        generation: u32 = 0,
        width: i32 = 0,
        height: i32 = 0,
        empty_vao: gl.GLuint = 0,
        prog_scene: gl.GLuint = 0,
        prog_tonemap: gl.GLuint = 0,
        loc_focus_uv: gl.GLint = -1,
        loc_time: gl.GLint = -1,
        loc_boost: gl.GLint = -1,
        loc_hdr_tex: gl.GLint = -1,
        loc_texel_size: gl.GLint = -1,
        hdr: ColorTarget = .{},
        out: ColorTarget = .{},
    };

    gl: GlRes = .{},
    focus_x: motion.Spring = motion.Spring.init(0.5),
    focus_y: motion.Spring = motion.Spring.init(0.5),
    boost: motion.SmoothFloat = motion.SmoothFloat.init(0.0, 0.25),
    clicks: u32 = 0,
    prepare_calls: u32 = 0,
    teardown_called: bool = false,

    pub fn update(self: *HdrStageViewport, dt: f32) bool {
        self.focus_x.step(dt, false);
        self.focus_y.step(dt, false);
        self.boost.step(dt, false);
        return !self.focus_x.isSettled() or !self.focus_y.isSettled() or !self.boost.isSettled();
    }

    pub fn hooks(self: *HdrStageViewport) viewport_mod.ViewportHooks {
        return .{ .ctx = self, .prepare = prepareCb, .describe = describeCb, .on_input = onInputCb, .teardown = teardownCb };
    }

    fn ensureGl(self: *HdrStageViewport, vp: viewport_mod.ViewportContext) bool {
        if (self.gl.generation != vp.gl_generation) {
            self.releaseGl(false);
            self.gl.generation = vp.gl_generation;
        }
        if (self.gl.empty_vao == 0) gl.glGenVertexArrays(1, &self.gl.empty_vao);
        if (self.gl.prog_scene == 0) {
            self.gl.prog_scene = vp.program_cache.link(FULLSCREEN_VERT, HDR_SCENE_FRAG) catch return false;
            self.gl.loc_focus_uv = gl.glGetUniformLocation(self.gl.prog_scene, "uFocusUv");
            self.gl.loc_time = gl.glGetUniformLocation(self.gl.prog_scene, "uTime");
            self.gl.loc_boost = gl.glGetUniformLocation(self.gl.prog_scene, "uBoost");
        }
        if (self.gl.prog_tonemap == 0) {
            self.gl.prog_tonemap = vp.program_cache.link(FULLSCREEN_VERT, TONEMAP_BLOOM_FRAG) catch return false;
            self.gl.loc_hdr_tex = gl.glGetUniformLocation(self.gl.prog_tonemap, "uHdrTex");
            self.gl.loc_texel_size = gl.glGetUniformLocation(self.gl.prog_tonemap, "uTexelSize");
        }
        const w = @max(vp.physical.w, 1);
        const h = @max(vp.physical.h, 1);
        if (self.gl.width != w or self.gl.height != h or self.gl.hdr.fbo == 0 or self.gl.out.fbo == 0) {
            self.rebuildTargets(w, h, vp.caps.ext_color_buffer_float) catch return false;
        }
        return true;
    }

    fn createColorTarget(w: i32, h: i32, use_f16: bool) !ColorTarget {
        var tex: gl.GLuint = 0;
        var fbo: gl.GLuint = 0;
        gl.glGenTextures(1, &tex);
        errdefer gl.glDeleteTextures(1, &tex);
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex);
        if (use_f16) {
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, @intCast(gl_mod.GL_RGBA16F), w, h, 0, gl.GL_RGBA, gl_mod.GL_HALF_FLOAT, null);
        } else {
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
        }
        inline for (.{ .{ gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR }, .{ gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR }, .{ gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE }, .{ gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE } }) |p| gl.glTexParameteri(gl.GL_TEXTURE_2D, p[0], @intCast(p[1]));
        gl.glGenFramebuffers(1, &fbo);
        errdefer gl.glDeleteFramebuffers(1, &fbo);
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo);
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, tex, 0);
        if (gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE) return error.FboIncomplete;
        return .{ .fbo = fbo, .tex = tex };
    }

    fn rebuildTargets(self: *HdrStageViewport, w: i32, h: i32, use_f16: bool) !void {
        self.gl.hdr.delete();
        self.gl.out.delete();
        self.gl.hdr = createColorTarget(w, h, use_f16) catch return error.HdrFboIncomplete;
        self.gl.out = createColorTarget(w, h, false) catch {
            self.gl.hdr.delete();
            return error.OutFboIncomplete;
        };
        self.gl.width = w;
        self.gl.height = h;
    }

    fn releaseGl(self: *HdrStageViewport, gl_valid: bool) void {
        if (gl_valid) {
            self.gl.hdr.delete();
            self.gl.out.delete();
            if (self.gl.prog_scene != 0) gl.glDeleteProgram(self.gl.prog_scene);
            if (self.gl.prog_tonemap != 0) gl.glDeleteProgram(self.gl.prog_tonemap);
            if (self.gl.empty_vao != 0) gl.glDeleteVertexArrays(1, &self.gl.empty_vao);
        }
        self.gl = .{};
    }

    fn prepareCb(raw: *anyopaque, vp: viewport_mod.ViewportContext) viewport_mod.CompositeResult {
        const self: *HdrStageViewport = @ptrCast(@alignCast(raw));
        if (!self.ensureGl(vp)) return .skip;
        self.prepare_calls += 1;

        gl.glDisable(gl.GL_BLEND);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glBindVertexArray(self.gl.empty_vao);
        gl.glViewport(0, 0, self.gl.width, self.gl.height);

        // Pass 1: HDR RGBA16F scene + depth-in-alpha
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.gl.hdr.fbo);
        gl.glUseProgram(self.gl.prog_scene);
        gl.glUniform2f(self.gl.loc_focus_uv, self.focus_x.value, self.focus_y.value);
        gl.glUniform1f(self.gl.loc_time, @floatCast(vp.time_secs));
        gl.glUniform1f(self.gl.loc_boost, self.boost.value);
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);

        // Pass 2: Bloom + filmic tonemap -> RGBA8 resolved texture
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.gl.out.fbo);
        gl.glUseProgram(self.gl.prog_tonemap);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.gl.hdr.tex);
        gl.glUniform1i(self.gl.loc_hdr_tex, 0);
        gl.glUniform2f(self.gl.loc_texel_size, 1.0 / @as(f32, @floatFromInt(self.gl.width)), 1.0 / @as(f32, @floatFromInt(self.gl.height)));
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);

        return .{ .texture = .{ .tex_id = self.gl.out.tex, .uv_flip_y = true, .corner_radius = .{ 16, 16, 16, 16 }, .opacity = 1.0 } };
    }

    fn describeCb(raw: *anyopaque, vp: viewport_mod.ViewportContext, out: *semantics_mod.SemanticWriter) void {
        const self: *HdrStageViewport = @ptrCast(@alignCast(raw));
        const cx = vp.logical.x + vp.logical.w * self.focus_x.value;
        const cy = vp.logical.y + vp.logical.h * self.focus_y.value;
        var val_buf: [64]u8 = undefined;
        const val = std.fmt.bufPrint(&val_buf, "{d:.2},{d:.2}", .{ self.focus_x.value, self.focus_y.value }) catch "";
        out.emit(.{ .id = "stage.focus_target", .role = .viewport_object, .label = "HDR Focus Beacon", .value = val, .actions = .{ .click = true } }, .{ .x = cx - 24, .y = cy - 24, .w = 48, .h = 48 });
    }

    fn onInputCb(raw: *anyopaque, input: viewport_mod.ViewportInput) bool {
        const self: *HdrStageViewport = @ptrCast(@alignCast(raw));
        if (input.kind == .pointer_down) {
            self.focus_x.setTarget(input.uv[0], false);
            self.focus_y.setTarget(input.uv[1], false);
            self.clicks += 1;
            return true;
        }
        return false;
    }

    fn teardownCb(raw: *anyopaque, gl_valid: bool) void {
        const self: *HdrStageViewport = @ptrCast(@alignCast(raw));
        self.releaseGl(gl_valid);
        self.teardown_called = true;
    }
};

const DemoApp = struct {
    stage: HdrStageViewport = .{},
    boost_on: bool = false,
    boost_btn_bounds: viewport_mod.LogicalRect = .{ .x = 0, .y = 0, .w = 0, .h = 0 },

    fn updateCb(raw: *anyopaque, dt: f32, _: f64, _: u64) bool {
        const self: *DemoApp = @ptrCast(@alignCast(raw));
        return self.stage.update(dt);
    }

    fn onEventCb(raw: *anyopaque, ev: host_types.Event) void {
        const self: *DemoApp = @ptrCast(@alignCast(raw));
        switch (ev) {
            .pointer_down => |p| if (viewport_mod.mapPointerToViewport(self.boost_btn_bounds, p.x, p.y) != null) self.toggleBoost(),
            .key_down => |k| if (k.key == .space) self.toggleBoost(),
            else => {},
        }
    }

    fn toggleBoost(self: *DemoApp) void {
        self.boost_on = !self.boost_on;
        self.stage.boost.setTarget(if (self.boost_on) 1.0 else 0.0, false);
    }

    fn layoutCb(raw: *anyopaque, layout: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
        const self: *DemoApp = @ptrCast(@alignCast(raw));
        const cl = clay_mod;
        const boost_btn_id = cl.id("controls.boost");
        const vp_id = cl.id("stage.viewport");

        cl.openElement(.{ .id = cl.id("root"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .padding = cl.paddingAll(24), .childGap = 20, .layoutDirection = clay.CLAY_LEFT_TO_RIGHT }, .backgroundColor = cl.rgba(12, 11, 14, 255) });
        cl.openElement(.{ .id = cl.id("sidebar"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(300), .height = cl.sizingGrow() }, .padding = cl.paddingAll(20), .childGap = 16, .layoutDirection = clay.CLAY_TOP_TO_BOTTOM }, .backgroundColor = cl.rgba(22, 20, 26, 255), .cornerRadius = cl.cornerRadius(16) });
        cl.text("KILN STUDIO", .{ .textColor = cl.rgba(242, 239, 234, 255), .fontId = kiln.text.atlas.trackedEm(1, 20, 0.10), .fontSize = 20 });
        cl.text(layout.fmt("Focus UV: {d:.2}, {d:.2}", .{ self.stage.focus_x.value, self.stage.focus_y.value }), .{ .textColor = cl.rgba(184, 177, 167, 255), .fontId = 2, .fontSize = 14 });
        const btn_bg = if (self.boost_on) cl.rgba(230, 165, 74, 255) else cl.rgba(44, 40, 52, 255);
        const btn_fg = if (self.boost_on) cl.rgba(16, 14, 18, 255) else cl.rgba(242, 239, 234, 255);
        cl.openElement(.{ .id = boost_btn_id, .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(44) }, .padding = .{ .left = 16, .right = 16, .top = 10, .bottom = 10 }, .childAlignment = .{ .x = clay.CLAY_ALIGN_X_CENTER, .y = clay.CLAY_ALIGN_Y_CENTER } }, .backgroundColor = btn_bg, .cornerRadius = cl.cornerRadius(10) });
        cl.text(if (self.boost_on) "HDR Bloom: HIGH" else "HDR Bloom: NORMAL", .{ .textColor = btn_fg, .fontId = 1, .fontSize = 16 });
        sem.annotate(boost_btn_id, .{ .id = "controls.boost", .role = .toggle, .label = "HDR Bloom Boost", .value = if (self.boost_on) "high" else "normal", .focused = true, .actions = .{ .click = true } });
        cl.closeElement();
        cl.closeElement(); // sidebar
        const vp_elem = layout.allocCustom(custom.CustomElement.gpuViewport(.{ .id = 1, .hooks = self.stage.hooks(), .retention = .dynamic }));
        cl.openElement(.{ .id = vp_id, .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } }, .custom = .{ .customData = vp_elem } });
        sem.annotate(vp_id, .{ .id = "stage.viewport", .role = .viewport, .label = "HDR Multi-Pass Stage", .actions = .{ .click = true, .drag = true } });
        cl.closeElement();
        cl.closeElement(); // root
        const bd = layout.getElementData(boost_btn_id);
        if (bd.found) self.boost_btn_bounds = .{ .x = bd.boundingBox.x, .y = bd.boundingBox.y, .w = bd.boundingBox.width, .h = bd.boundingBox.height };
    }

    fn callbacks(self: *DemoApp) kiln.headless.driver.AppCallbacks {
        return .{ .ctx = self, .update = updateCb, .layout = layoutCb, .on_event = onEventCb };
    }
};

fn runDriverCmd(driver: *kiln.headless.driver.HeadlessDriver, resp: *std.Io.Writer.Allocating, cmd_json: []const u8, needle: ?[]const u8, err: anytype) ![]const u8 {
    resp.clearRetainingCapacity();
    try driver.handleCommandJson(cmd_json, &resp.writer);
    const out = resp.written();
    if (needle) |n| if (std.mem.find(u8, out, n) == null) return err;
    return out;
}

fn verifyHeadlessMaxElements(allocator: std.mem.Allocator) !void {
    const DenseApp = struct {
        const CELL_COUNT: u32 = 2500;
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const cl = clay_mod;
            cl.openElement(.{
                .id = cl.id("dense.root"),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .backgroundColor = cl.rgba(10, 10, 12, 255),
            });
            for (0..CELL_COUNT) |i| {
                const cell_id = cl.idIndexed("dense.cell", @intCast(i));
                cl.openElement(.{
                    .id = cell_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(4), .height = cl.sizingFixed(4) } },
                });
                if (i == CELL_COUNT - 1) {
                    sem.annotate(cell_id, .{ .id = "dense.last", .role = .list_item, .label = "Last Dense Cell" });
                }
                cl.closeElement();
            }
            cl.closeElement();
        }
    };

    var app = DenseApp{};
    const cbs: kiln.headless.driver.AppCallbacks = .{
        .ctx = &app,
        .update = DenseApp.update,
        .layout = DenseApp.layout,
    };
    for ([_]i32{ std.math.minInt(i32), -1, 0, clay_mod.MIN_LAYOUT_ELEMENTS - 1, clay_mod.MAX_LAYOUT_ELEMENTS + 1, std.math.maxInt(i32) }) |bad| {
        if (kiln.headless.driver.HeadlessDriver.init(allocator, .{ .width = 320, .height = 240, .max_elements = bad }, null, cbs)) |drv_val| {
            var drv = drv_val;
            drv.deinit();
            return error.ExpectedInvalidMaxElements;
        } else |err| if (err != error.InvalidMaxElements) return err;
    }

    var driver = try kiln.headless.driver.HeadlessDriver.init(
        allocator,
        .{ .width = 320, .height = 240, .dpr = 1.0, .max_elements = 8192 },
        null,
        cbs,
    );
    defer driver.deinit();
    if (driver.layout_ctx.maxElements() != 8192) return error.MaxElementsNotApplied;

    driver.stepOne();
    if (driver.layout_ctx.elementCount() < @as(i32, @intCast(DenseApp.CELL_COUNT)) + 2) return error.DenseLayoutTruncated;
    const last = driver.semantics().find("dense.last") orelse return error.DenseLastNodeMissing;
    if (@abs(last.bounds.w - 4.0) > 0.5) return error.DenseLastBoundsMismatch;

    var resp: std.Io.Writer.Allocating = .init(allocator);
    defer resp.deinit();
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"snapshot\",\"include_hidden\":true}", "\"id\":\"dense.last\"", error.DenseSnapshotMissingNode);
}

fn verifyHeadlessOverlayPointerRouting(allocator: std.mem.Allocator) !void {
    const StageProbe = struct {
        downs: u32 = 0,
        moves: u32 = 0,
        ups: u32 = 0,
        wheels: u32 = 0,
        emit_beacon: bool = true,

        fn prepare(_: *anyopaque, _: viewport_mod.ViewportContext) viewport_mod.CompositeResult {
            return .skip;
        }
        fn describe(raw: *anyopaque, vp: viewport_mod.ViewportContext, out: *semantics_mod.SemanticWriter) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (!self.emit_beacon) return;
            const cx = vp.logical.x + vp.logical.w * 0.5;
            const cy = vp.logical.y + vp.logical.h * 0.5;
            out.emit(.{
                .id = "stage.focus_target",
                .role = .viewport_object,
                .label = "Focus Beacon",
                .actions = .{ .click = true, .drag = true },
            }, .{ .x = cx - 40, .y = cy - 40, .w = 80, .h = 80 });
        }
        fn onInput(raw: *anyopaque, input: viewport_mod.ViewportInput) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (input.kind) {
                .pointer_down => self.downs += 1,
                .pointer_move => self.moves += 1,
                .pointer_up => self.ups += 1,
                .wheel => self.wheels += 1,
            }
            return true;
        }
        fn hooks(self: *@This()) viewport_mod.ViewportHooks {
            return .{ .ctx = self, .prepare = prepare, .describe = describe, .on_input = onInput };
        }
        fn reset(self: *@This()) void {
            self.downs = 0;
            self.moves = 0;
            self.ups = 0;
            self.wheels = 0;
        }
    };

    const OverlayApp = struct {
        stage: StageProbe = .{},
        show_modal: bool = false,
        close_modal_on_down: bool = false,
        show_toast: bool = false,
        show_disabled: bool = false,
        show_slider: bool = false,
        annotate_viewport: bool = true,
        app_downs: u32 = 0,
        app_moves: u32 = 0,
        app_ups: u32 = 0,
        app_wheels: u32 = 0,

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const cl = clay_mod;
            const vp_id = cl.id("stage.viewport");
            cl.openElement(.{
                .id = cl.id("ov.root"),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .backgroundColor = cl.rgba(12, 11, 14, 255),
            });
            const vp_elem = l.allocCustom(custom.CustomElement.gpuViewport(.{
                .id = 77,
                .hooks = self.stage.hooks(),
                .retention = .dynamic,
            }));
            cl.openElement(.{
                .id = vp_id,
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .custom = .{ .customData = vp_elem },
            });
            if (self.annotate_viewport) {
                sem.annotate(vp_id, .{
                    .id = "stage.viewport",
                    .role = .viewport,
                    .label = "Stage",
                    .actions = .{ .click = true, .drag = true },
                });
            }
            cl.closeElement();

            if (self.show_toast) {
                const bar_id = cl.id("notice.bar");
                const undo_id = cl.id("notice.undo");
                cl.openElement(.{
                    .id = bar_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(200), .height = cl.sizingFixed(48) }, .padding = cl.paddingAll(6) },
                    .backgroundColor = cl.rgba(30, 30, 36, 255),
                    .floating = .{ .offset = .{ .x = 220, .y = 216 }, .zIndex = 10, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(bar_id, .{ .id = "notice.bar", .role = .panel, .label = "Undo Notice" });
                cl.openElement(.{
                    .id = undo_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(100), .height = cl.sizingFixed(36) } },
                    .backgroundColor = cl.rgba(220, 160, 64, 255),
                });
                sem.annotate(undo_id, .{ .id = "notice.undo", .role = .button, .label = "Undo", .actions = .{ .click = true } });
                cl.closeElement();
                cl.closeElement();
            }

            if (self.show_disabled) {
                const dis_id = cl.id("overlay.disabled");
                cl.openElement(.{
                    .id = dis_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(100), .height = cl.sizingFixed(40) } },
                    .backgroundColor = cl.rgba(50, 50, 56, 255),
                    .floating = .{ .offset = .{ .x = 40, .y = 40 }, .zIndex = 10, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(dis_id, .{ .id = "overlay.disabled", .role = .button, .label = "Disabled", .disabled = true, .actions = .{ .click = true } });
                cl.closeElement();
            }

            if (self.show_slider) {
                const sld_id = cl.id("overlay.slider");
                cl.openElement(.{
                    .id = sld_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(120), .height = cl.sizingFixed(32) } },
                    .backgroundColor = cl.rgba(60, 70, 90, 255),
                    .floating = .{ .offset = .{ .x = 80, .y = 120 }, .zIndex = 10, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(sld_id, .{ .id = "overlay.slider", .role = .slider, .label = "Exposure", .actions = .{ .drag = true } });
                cl.closeElement();
            }

            if (self.show_modal) {
                const menu_id = cl.id("presets.menu");
                const item_id = cl.id("preset.cinematic_orbit");
                cl.openElement(.{
                    .id = menu_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(240), .height = cl.sizingFixed(140) }, .padding = cl.paddingAll(12) },
                    .backgroundColor = cl.rgba(24, 24, 30, 255),
                    .floating = .{ .offset = .{ .x = 200, .y = 170 }, .zIndex = 20, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(menu_id, .{ .id = "presets.menu", .role = .dialog, .label = "Presets", .modal = true });
                cl.openElement(.{
                    .id = item_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(200), .height = cl.sizingFixed(40) } },
                    .backgroundColor = cl.rgba(80, 120, 200, 255),
                });
                sem.annotate(item_id, .{ .id = "preset.cinematic_orbit", .role = .button, .label = "Cinematic Orbit", .actions = .{ .click = true } });
                cl.closeElement();
                cl.closeElement();
            }
            cl.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_types.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev) {
                .pointer_down => {
                    self.app_downs += 1;
                    if (self.close_modal_on_down) self.show_modal = false;
                },
                .pointer_move => self.app_moves += 1,
                .pointer_up => self.app_ups += 1,
                .wheel => self.app_wheels += 1,
                else => {},
            }
        }
        fn reset(self: *@This()) void {
            self.stage.reset();
            self.app_downs = 0;
            self.app_moves = 0;
            self.app_ups = 0;
            self.app_wheels = 0;
        }
    };

    var app = OverlayApp{};
    var driver = try kiln.headless.driver.HeadlessDriver.init(allocator, .{ .width = 640, .height = 480, .dpr = 1.0 }, null, .{
        .ctx = &app,
        .update = OverlayApp.update,
        .layout = OverlayApp.layout,
        .on_event = OverlayApp.onEvent,
    });
    defer driver.deinit();

    var resp: std.Io.Writer.Allocating = .init(allocator);
    defer resp.deinit();

    // 1. Modal dialog over real GpuViewport (with ViewportHooks.describe beacon + modal closing on pointer_down)
    app.show_modal = true;
    app.close_modal_on_down = true;
    driver.stepOne();
    const beacon = driver.semantics().find("stage.focus_target") orelse return error.MissingBeacon;
    if (!beacon.occluded) return error.BeaconNotOccludedByModal;
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.focus_target\"}", "\"error\":\"target_occluded\"", error.OccludedBeaconClicked);

    app.reset();
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"preset.cinematic_orbit\"}", "\"ok\":true", error.ModalClickFailed);
    if (app.stage.downs != 0 or app.stage.moves != 0 or app.stage.ups != 0) return error.ModalClickStolenByViewport;
    if (app.app_downs != 1 or app.app_ups != 1) return error.ModalClickMissedApp;

    // 2. Modal backdrop raw click must NOT reach occluded GpuViewport.
    app.show_modal = true;
    app.close_modal_on_down = false;
    driver.stepOne();
    app.reset();
    driver.dispatchPointer(.pointer_down, 16, 16, .{ 0, 0 }, 1, .{});
    driver.dispatchPointer(.pointer_up, 16, 16, .{ 0, 0 }, 1, .{});
    if (app.stage.downs != 0 or app.stage.ups != 0 or app.app_downs != 1 or app.app_ups != 1) return error.ModalBackdropStolenByViewport;

    // 3. Non-modal floating toast overlapping GpuViewport AND stage.focus_target + disabled overlay + floating slider drag.
    app.show_modal = false;
    app.show_toast = true;
    app.show_disabled = true;
    app.show_slider = true;
    driver.stepOne();
    app.reset();
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"notice.undo\"}", "\"ok\":true", error.ToastClickFailed);
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"wheel\",\"target\":\"notice.bar\",\"dy\":-90}", "\"ok\":true", error.ToastWheelFailed);
    // Raw click over notice.undo (270, 240 — also inside stage.focus_target!)
    driver.dispatchPointer(.pointer_down, 270, 240, .{ 0, 0 }, 1, .{});
    driver.dispatchPointer(.pointer_up, 270, 240, .{ 0, 0 }, 1, .{});
    // Raw click over disabled overlay (80, 60)
    driver.dispatchPointer(.pointer_down, 80, 60, .{ 0, 0 }, 1, .{});
    driver.dispatchPointer(.pointer_up, 80, 60, .{ 0, 0 }, 1, .{});
    if (app.stage.downs != 0 or app.stage.ups != 0 or app.stage.wheels != 0) return error.OverlayStolenByViewport;
    if (app.app_downs != 3 or app.app_ups != 3 or app.app_wheels != 1) return error.OverlayMissedApp;

    // Targeted drag from floating slider off onto GpuViewport
    app.reset();
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"overlay.slider\",\"dx\":300,\"dy\":150,\"steps\":4}", "\"ok\":true", error.OverlayDragFailed);
    if (app.stage.downs != 0 or app.stage.moves != 0 or app.stage.ups != 0) return error.OverlayDragStolenByViewport;
    if (app.app_downs != 1 or app.app_moves != 5 or app.app_ups != 1) return error.OverlayDragMissedApp;

    // 4. Unoccluded click, wheel, and drag on GpuViewport / viewport_object STILL route to viewport.
    app.show_toast = false;
    app.show_disabled = false;
    app.show_slider = false;
    driver.stepOne();
    app.reset();
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.focus_target\"}", "\"ok\":true", error.BeaconClickFailed);
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"wheel\",\"target\":\"stage.viewport\",\"dy\":-120}", "\"ok\":true", error.ViewportWheelFailed);
    if (app.stage.downs != 1 or app.stage.wheels != 1 or app.app_downs != 0 or app.app_wheels != 0) return error.UnoccludedViewportRoutingBroken;

    // 5. Unannotated GpuViewport with no covering overlay still receives raw routed input.
    app.annotate_viewport = false;
    app.stage.emit_beacon = false;
    driver.stepOne();
    app.reset();
    driver.dispatchPointer(.pointer_down, 320, 240, .{ 0, 0 }, 1, .{});
    driver.dispatchPointer(.pointer_up, 320, 240, .{ 0, 0 }, 1, .{});
    if (app.stage.downs != 1 or app.stage.ups != 1 or app.app_downs != 0) return error.UnannotatedViewportRoutingBroken;

    // 6. H3: Viewport drag capture holds with clamped UVs after pointer leaves the viewport box
    //    (e.g. drags onto sidebar/outside window) and NEVER leaks stray pointer_up to app.on_event.
    app.annotate_viewport = true;
    app.stage.emit_beacon = true;
    driver.stepOne();
    app.reset();
    driver.dispatchPointer(.pointer_down, 320, 240, .{ 0, 0 }, 1, .{});
    driver.dispatchPointer(.pointer_move, -50, 700, .{ -370, 460 }, 1, .{});
    driver.dispatchPointer(.pointer_up, -50, 700, .{ 0, 0 }, 1, .{});
    if (app.stage.downs != 1 or app.stage.moves != 1 or app.stage.ups != 1) return error.OutOfBoundsViewportDragDropped;
    if (app.app_downs != 0 or app.app_moves != 0 or app.app_ups != 0) return error.OutOfBoundsViewportDragLeakedToApp;

    // 7. M3: Targeted click on viewport whose `from` point lands on floating overlay returns `target_occluded`.
    app.show_toast = true;
    driver.stepOne();
    app.reset();
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.viewport\",\"from\":[0.42,0.5]}", "\"error\":\"target_occluded\"", error.OccludedViewportPointNotRejected);
    if (app.stage.downs != 0 or app.app_downs != 0) return error.OccludedViewportPointDispatched;

    // 8. ADV-A & ADV-F: Floating modal declared BEFORE background viewport + unannotated GpuViewport
    //    inside modal dialog + unannotated capturing floating overlay.
    const AdvApp = struct {
        bg_stage: StageProbe = .{},
        modal_stage: StageProbe = .{},
        app_downs: u32 = 0,

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const cl = clay_mod;
            cl.openElement(.{
                .id = cl.id("adv.root"),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .layoutDirection = clay.CLAY_TOP_TO_BOTTOM },
                .backgroundColor = cl.rgba(12, 11, 14, 255),
            });
            // Toolbar declared BEFORE stage.viewport, owning a floating modal with an unannotated GpuViewport inside!
            cl.openElement(.{ .id = cl.id("adv.toolbar"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(32) } } });
            const modal_id = cl.id("adv.modal");
            cl.openElement(.{
                .id = modal_id,
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(260), .height = cl.sizingFixed(180) }, .padding = cl.paddingAll(10) },
                .floating = .{ .offset = .{ .x = 180, .y = 140 }, .zIndex = 20, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
            });
            sem.annotate(modal_id, .{ .id = "adv.modal", .role = .dialog, .modal = true });
            const mvp_elem = l.allocCustom(custom.CustomElement.gpuViewport(.{ .id = 88, .hooks = self.modal_stage.hooks(), .retention = .dynamic }));
            cl.openElement(.{ .id = cl.id("adv.modal_vp"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(200), .height = cl.sizingFixed(120) } }, .custom = .{ .customData = mvp_elem } });
            cl.closeElement();
            cl.closeElement();
            cl.closeElement(); // toolbar

            // Unannotated capturing floating pill over (50, 350, 80, 40)
            cl.openElement(.{
                .id = cl.id("adv.unannotated_float"),
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(80), .height = cl.sizingFixed(40) } },
                .floating = .{ .offset = .{ .x = 190, .y = 150 }, .zIndex = 30, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
            });
            cl.closeElement();

            // Background viewport declared AFTER modal in layout order, inside a .list container!
            const list_id = cl.id("adv.list");
            const bg_vp_id = cl.id("adv.bg_vp");
            cl.openElement(.{ .id = list_id, .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } } });
            const bg_elem = l.allocCustom(custom.CustomElement.gpuViewport(.{ .id = 89, .hooks = self.bg_stage.hooks(), .retention = .dynamic }));
            cl.openElement(.{ .id = bg_vp_id, .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } }, .custom = .{ .customData = bg_elem } });
            sem.annotate(bg_vp_id, .{ .id = "adv.bg_vp", .role = .viewport, .actions = .{ .click = true } });
            cl.closeElement();
            sem.annotate(list_id, .{ .id = "adv.list", .role = .list }); // annotated AFTER child!
            cl.closeElement();
            cl.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_types.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev == .pointer_down) self.app_downs += 1;
        }
    };

    var adv = AdvApp{ .bg_stage = .{ .emit_beacon = false }, .modal_stage = .{ .emit_beacon = false } };
    var adv_drv = try kiln.headless.driver.HeadlessDriver.init(allocator, .{ .width = 640, .height = 480, .dpr = 1.0 }, null, .{
        .ctx = &adv,
        .update = AdvApp.update,
        .layout = AdvApp.layout,
        .on_event = AdvApp.onEvent,
    });
    defer adv_drv.deinit();
    adv_drv.stepOne();

    // Background viewport declared AFTER modal in layout order must still be occluded by the higher-zIndex modal!
    if (!(adv_drv.semantics().find("adv.bg_vp") orelse return error.MissingBgVp).occluded) return error.AdvABgVpNotOccluded;
    // Backdrop click outside modal must NOT hit bg_stage!
    adv_drv.dispatchPointer(.pointer_down, 550, 420, .{ 0, 0 }, 1, .{});
    adv_drv.dispatchPointer(.pointer_up, 550, 420, .{ 0, 0 }, 1, .{});
    if (adv.bg_stage.downs != 0 or adv.modal_stage.downs != 0 or adv.app_downs != 1) return error.AdvABackdropStolen;
    // Click on unannotated viewport INSIDE modal works where unoccluded!
    adv_drv.dispatchPointer(.pointer_down, 320, 220, .{ 0, 0 }, 1, .{});
    adv_drv.dispatchPointer(.pointer_up, 320, 220, .{ 0, 0 }, 1, .{});
    if (adv.modal_stage.downs != 1 or adv.bg_stage.downs != 0) return error.AdvFModalViewportBlocked;
    // Click on unannotated higher-zIndex floating overlay over modal viewport is blocked!
    adv_drv.dispatchPointer(.pointer_down, 220, 170, .{ 0, 0 }, 1, .{});
    adv_drv.dispatchPointer(.pointer_up, 220, 170, .{ 0, 0 }, 1, .{});
    if (adv.modal_stage.downs != 1 or adv.app_downs != 2) return error.UnannotatedFloatStolenByViewport;

    // 9. Round 2 #1, #3, #4, #5:
    //    - Top pass-through viewport declining click over intervening button must NOT fall through to bottom viewport.
    //    - Targeted `act` on bottom viewport covered by top viewport must return `target_occluded`.
    //    - Drag captured by top viewport that disappears mid-drag must NOT transfer move/up to bottom viewport.
    //    - Disabled viewport propagates disabled to projected `.viewport_object`.
    const StackApp = struct {
        bot: StageProbe = .{ .emit_beacon = true },
        top: StageProbe = .{ .emit_beacon = false },
        show_top: bool = true,
        top_accepts: bool = false,
        show_mid_btn: bool = true,
        bot_disabled: bool = false,
        app_downs: u32 = 0,
        app_moves: u32 = 0,
        app_ups: u32 = 0,

        fn topInput(raw: *anyopaque, input: viewport_mod.ViewportInput) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (!self.top_accepts) return false;
            return StageProbe.onInput(&self.top, input);
        }
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const cl = clay_mod;
            cl.openElement(.{ .id = cl.id("stk.root"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } } });
            const bot_id = cl.id("stk.bot");
            const bot_elem = l.allocCustom(custom.CustomElement.gpuViewport(.{ .id = 91, .hooks = self.bot.hooks(), .retention = .dynamic }));
            cl.openElement(.{ .id = bot_id, .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } }, .custom = .{ .customData = bot_elem } });
            sem.annotate(bot_id, .{ .id = "stk.bot", .role = .viewport, .disabled = self.bot_disabled, .actions = .{ .click = true, .drag = true } });
            cl.closeElement();

            if (self.show_mid_btn) {
                const btn_id = cl.id("stk.mid_btn");
                cl.openElement(.{
                    .id = btn_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(100), .height = cl.sizingFixed(60) } },
                    .floating = .{ .offset = .{ .x = 200, .y = 180 }, .zIndex = 5, .pointerCaptureMode = clay.CLAY_POINTER_CAPTURE_MODE_PASSTHROUGH, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(btn_id, .{ .id = "stk.mid_btn", .role = .button, .actions = .{ .click = true } });
                cl.closeElement();
            }

            if (self.show_top) {
                const top_id = cl.id("stk.top");
                var top_hooks = self.top.hooks();
                top_hooks.ctx = self;
                top_hooks.on_input = topInput;
                const top_elem = l.allocCustom(custom.CustomElement.gpuViewport(.{ .id = 92, .hooks = top_hooks, .retention = .dynamic }));
                cl.openElement(.{
                    .id = top_id,
                    .layout = .{ .sizing = .{ .width = cl.sizingFixed(300), .height = cl.sizingFixed(300) } },
                    .floating = .{ .offset = .{ .x = 120, .y = 100 }, .zIndex = 10, .pointerCaptureMode = clay.CLAY_POINTER_CAPTURE_MODE_PASSTHROUGH, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
                    .custom = .{ .customData = top_elem },
                });
                sem.annotate(top_id, .{ .id = "stk.top", .role = .viewport, .actions = .{ .click = true, .drag = true } });
                cl.closeElement();
            }
            cl.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_types.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev) {
                .pointer_down => self.app_downs += 1,
                .pointer_move => self.app_moves += 1,
                .pointer_up => self.app_ups += 1,
                else => {},
            }
        }
        fn reset(self: *@This()) void {
            self.bot.reset();
            self.top.reset();
            self.app_downs = 0;
            self.app_moves = 0;
            self.app_ups = 0;
        }
    };

    var stk = StackApp{};
    var stk_drv = try kiln.headless.driver.HeadlessDriver.init(allocator, .{ .width = 640, .height = 480, .dpr = 1.0 }, null, .{
        .ctx = &stk,
        .update = StackApp.update,
        .layout = StackApp.layout,
        .on_event = StackApp.onEvent,
    });
    defer stk_drv.deinit();
    stk_drv.stepOne();

    // #1: Top pass-through viewport declines click over intervening button -> must go to app, NOT bottom viewport!
    stk_drv.dispatchPointer(.pointer_down, 240, 200, .{ 0, 0 }, 1, .{});
    stk_drv.dispatchPointer(.pointer_up, 240, 200, .{ 0, 0 }, 1, .{});
    if (stk.bot.downs != 0 or stk.top.downs != 0 or stk.app_downs != 1) return error.InterveningButtonBypassed;

    // #3: Targeted click on bottom viewport at point covered by top viewport must fail with `target_occluded`!
    stk.show_mid_btn = false;
    stk.top_accepts = true;
    stk_drv.stepOne();
    stk.reset();
    _ = try runDriverCmd(&stk_drv, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stk.bot\",\"from\":[0.5,0.5]}", "\"error\":\"target_occluded\"", error.CoveredBottomViewportClickedTop);
    if (stk.top.downs != 0 or stk.bot.downs != 0) return error.CoveredBottomViewportDispatched;

    // #4: Drag captured by top viewport that disappears mid-drag must NOT transfer move/up to bottom viewport!
    stk.reset();
    stk_drv.dispatchPointer(.pointer_down, 250, 220, .{ 0, 0 }, 1, .{});
    if (stk.top.downs != 1) return error.TopViewportDidNotCapture;
    stk.show_top = false;
    stk_drv.stepOne();
    stk_drv.dispatchPointer(.pointer_move, 260, 230, .{ 10, 10 }, 1, .{});
    stk_drv.dispatchPointer(.pointer_up, 260, 230, .{ 0, 0 }, 1, .{});
    if (stk.bot.moves != 0 or stk.bot.ups != 0 or stk.app_moves != 0 or stk.app_ups != 0) return error.VanishedViewportDragTransferred;

    // #5: Disabled bottom viewport disables its projected `stage.focus_target` too!
    stk.bot_disabled = true;
    stk_drv.stepOne();
    stk.reset();
    _ = try runDriverCmd(&stk_drv, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.focus_target\"}", "\"error\":\"target_disabled\"", error.DisabledViewportObjectNotBlocked);
    stk_drv.dispatchPointer(.pointer_down, 320, 240, .{ 0, 0 }, 1, .{});
    stk_drv.dispatchPointer(.pointer_up, 320, 240, .{ 0, 0 }, 1, .{});
    if (stk.bot.downs != 0) return error.DisabledViewportReceivedRawClick;
}

fn verifyHeadlessTruncatedFailClosed(allocator: std.mem.Allocator, io: std.Io) !void {
    const BrightSecretApp = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const sec_id = clay_mod.id("gpu.secret");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = sec_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(64), .height = clay_mod.sizingFixed(64) } } });
            sem.annotate(sec_id, .{ .id = "gpu.secret", .role = .input, .label = "Secret", .value = "topsecret", .privacy = .secret });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
    };

    var app = BrightSecretApp{};
    var driver = try kiln.headless.driver.HeadlessDriver.init(allocator, .{
        .width = 64,
        .height = 64,
        .dpr = 1.0,
        .clear_color = .{ 1.0, 0.0, 0.0, 1.0 },
        .output_dir = "zig-out",
    }, null, .{
        .ctx = &app,
        .update = BrightSecretApp.update,
        .layout = BrightSecretApp.layout,
    });
    defer driver.deinit();

    // Force deterministic OOM inside SemanticTree using a zero-byte FixedBufferAllocator.
    var zero_buf: [0]u8 = .{};
    var oom_fba = std.heap.FixedBufferAllocator.init(&zero_buf);
    driver.session.semantics.deinit();
    driver.session.semantics = semantics_mod.SemanticTree.init(oom_fba.allocator());

    driver.stepOne();
    if (!driver.semantics().truncated) return error.ExpectedTruncatedSemantics;

    // Direct capturePng must fail closed with error.SemanticTreeTruncated and write no file.
    const leak_name = "verify_truncated_must_not_exist.png";
    driver.output_dir_fd.deleteFile(io, leak_name) catch {};
    if (driver.capturePng(leak_name)) |_| {
        return error.TruncatedCaptureDidNotFailClosed;
    } else |err| {
        if (err != error.SemanticTreeTruncated) return error.UnexpectedTruncatedCaptureError;
    }
    if (driver.output_dir_fd.openFile(io, leak_name, .{})) |f| {
        f.close(io);
        return error.TruncatedCaptureWroteFile;
    } else |err| {
        if (err != error.FileNotFound) return err;
    }

    // Direct probePixel must fail closed (hatched redaction, never bright red clear color 255,0,0,255).
    const px = driver.probePixel(10, 10);
    if (px[0] > 0x40 or px[3] != 0xff) return error.TruncatedProbeLeakedPixels;

    // NDJSON snapshot with png / probe and export_frame must fail closed without writing a file.
    var resp: std.Io.Writer.Allocating = .init(allocator);
    defer resp.deinit();
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"snapshot\",\"png\":\"verify_truncated_must_not_exist.png\"}", "\"error\":\"semantic_tree_truncated\"", error.TruncatedSnapshotPngNotBlocked);
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"snapshot\",\"probe\":[[10,10]]}", "\"error\":\"semantic_tree_truncated\"", error.TruncatedSnapshotProbeNotBlocked);
    _ = try runDriverCmd(&driver, &resp, "{\"op\":\"export_frame\",\"width\":128,\"height\":128,\"png\":\"verify_truncated_must_not_exist.png\"}", "\"error\":\"semantic_tree_truncated\"", error.TruncatedExportNotBlocked);
    if (driver.egl.width != 64 or driver.egl.height != 64) return error.TruncatedExportDidNotRestoreSize;
    if (driver.output_dir_fd.openFile(io, leak_name, .{})) |f| {
        f.close(io);
        return error.TruncatedNdjsonWroteFile;
    } else |err| {
        if (err != error.FileNotFound) return err;
    }
}

fn verifyHeadless(allocator: std.mem.Allocator, io: std.Io) !void {
    try gpu_checks_renderer.verifyRendererExtensions(allocator, DEMO_ATLAS);
    try verifyHeadlessMaxElements(allocator);
    try verifyHeadlessOverlayPointerRouting(allocator);
    try verifyHeadlessTruncatedFailClosed(allocator, io);
    var app = DemoApp{};
    var caps: gl_mod.GlCaps = .{};

    {
        // Start at 640x480 for the ~35-frame spring settle (~5.3x fewer HDR+bloom pixels on software GL),
        // then exercise `{"op":"resize"}` up to 1280x720 before 720p snapshot, 4K export, and banding checks.
        var driver = try kiln.headless.driver.HeadlessDriver.init(allocator, .{ .width = 640, .height = 480, .dpr = 1.0 }, DEMO_ATLAS, app.callbacks());
        defer driver.deinit();

        var resp: std.Io.Writer.Allocating = .init(allocator);
        defer resp.deinit();

        // 1. Semantic click on viewport at [0.75, 0.25] -> normalized UV click-to-focus + spring settle
        _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.viewport\",\"from\":[0.75,0.25]}", "\"ok\":true", error.ViewportClickFailed);

        _ = try runDriverCmd(&driver, &resp, "{\"op\":\"seek\",\"settle\":true,\"max_frames\":180}", "\"settled\":true", error.DidNotSettle);
        if (@abs(app.stage.focus_x.value - 0.75) > 0.01 or @abs(app.stage.focus_y.value - 0.25) > 0.01) return error.FocusUvMismatch;

        // 2. Semantic click on sidebar toggle button
        _ = try runDriverCmd(&driver, &resp, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"controls.boost\"}", null, error.ToggleClickDidNotFire);
        if (!app.boost_on) return error.ToggleClickDidNotFire;

        // 3. Resize to 1280x720 (exercises `resize` op + FBO reallocation + semantic layout refresh)
        _ = try runDriverCmd(&driver, &resp, "{\"op\":\"resize\",\"width\":1280,\"height\":720,\"dpr\":1.0}", "\"ok\":true", error.ResizeFailed);
        if (driver.egl.width != 1280 or driver.egl.height != 720) return error.ResizeDidNotApply;

        // 4. 720p snapshot + PNG capture + semantic tree check + beacon pixel probe at settled focus target
        const snap = try runDriverCmd(&driver, &resp, "{\"op\":\"snapshot\",\"png\":\"zig-out/verify_720p.png\",\"probe\":[[60,60]]}", "\"ok\":true", error.SnapshotFailed);
        if (std.mem.find(u8, snap, "\"id\":\"stage.focus_target\"") == null) return error.Missing3DSemanticNode;
        if (std.mem.find(u8, snap, "\"id\":\"controls.boost\"") == null) return error.MissingUiSemanticNode;
        const target_node = driver.semantics().find("stage.focus_target") orelse return error.Missing3DSemanticNode;
        const bx: i32 = @trunc(target_node.bounds.x + target_node.bounds.w * 0.5);
        const by: i32 = @trunc(target_node.bounds.y + target_node.bounds.h * 0.5);
        const beacon_px = driver.probePixel(bx, by);
        if (beacon_px[0] < 80) return error.ViewportBeaconNotRendered;

        // 5. Deterministic 4K export_frame (3840x2160) without disturbing interactive size
        _ = try runDriverCmd(&driver, &resp, "{\"op\":\"export_frame\",\"width\":3840,\"height\":2160,\"dpr\":2.0,\"time_ms\":1000.0,\"png\":\"zig-out/verify_4k.png\"}", "\"ok\":true", error.Export4kFailed);
        if (driver.egl.width != 1280 or driver.egl.height != 720) return error.Export4kDidNotRestoreSize;

        // 6. Async PBO ReadbackRing (3 pipelined frames)
        var ring = try kiln.headless.readback.ReadbackRing.init(allocator, driver.egl.width, driver.egl.height, .rgba8);
        defer ring.deinit();
        var received_frames: usize = 0;
        for (0..3) |_| {
            driver.stepOne();
            if (try ring.pushAndPop(driver.egl.fbo)) |buf| {
                if (buf.len != @as(usize, @intCast(driver.egl.width * driver.egl.height * 4))) return error.PboSizeMismatch;
                received_frames += 1;
            }
        }
        if (try ring.flushLast()) |_| received_frames += 1;
        if (received_frames != 3) return error.PboFrameCountMismatch;

        try @import("gpu_checks_tex_banding.zig").verifyTextureSubRectAndBanding(allocator, io, driver.renderer);
        caps = driver.renderer.caps;
    }

    if (!app.stage.teardown_called) return error.ViewportTeardownNotCalled;

    std.debug.print(
        "[kiln-verify] PASS: GLES {d}.{d} (RGBA16F={}, R11_EAC={}), prepares={d}, clicks={d}, resize + 4K export + 3-frame PBO ring + teardown OK\n",
        .{ caps.gl_major, caps.gl_minor, caps.ext_color_buffer_float, caps.has_r11_eac, app.stage.prepare_calls, app.stage.clicks },
    );
}

fn runInteractive(allocator: std.mem.Allocator, io: std.Io) !void {
    var win = try kiln.host.sdl3.DesktopWindow.init(.{
        .title = "Kiln Studio — Multi-Pass HDR Viewport Demo",
        .width = 1280,
        .height = 720,
    });
    defer win.deinit();

    var app = DemoApp{};
    const renderer = try kiln.gfx.renderer.Renderer.init(allocator, .{
        .fb_width = win.fb_w,
        .fb_height = win.fb_h,
        .logical_width = win.logical_w,
        .logical_height = win.logical_h,
    }, DEMO_ATLAS);
    defer renderer.deinit();

    const layout = try clay_mod.LayoutContext.init(
        allocator,
        .{ .width = win.logical_w, .height = win.logical_h },
        kiln.text.atlas.TextAtlas.measureCallback,
        renderer.text_atlas,
    );
    defer layout.deinit();

    var sem = semantics_mod.SemanticTree.init(allocator);
    defer sem.deinit();
    var pacer = kiln.loop.FramePacer{};

    var running = true;
    var last_ts = std.Io.Clock.awake.now(io);
    var elapsed: f64 = 0.0;
    var frame_idx: u64 = 0;
    var pressed_buttons: std.StaticBitSet(256) = .empty;
    var app_captured_pointer = false;

    while (running) {
        const wait_ms = pacer.status.waitTimeoutMs();
        if (win.nextEvent(wait_ms)) |first_ev| {
            var ev: ?host_types.Event = first_ev;
            while (ev) |cur| : (ev = win.pollEvent()) {
                pacer.invalidate();
                switch (cur) {
                    .quit => running = false,
                    .resize => |r| layout.setDimensions(r.logical_w, r.logical_h),
                    .pointer_move => |p| {
                        layout.setPointerState(p.x, p.y, pressed_buttons.count() > 0);
                        if (app_captured_pointer or frame_idx == 0 or
                            !renderer.routeViewportInputChecked(layout, &sem, .pointer_move, p.x, p.y, .{ p.dx, p.dy }, 0, 0))
                        {
                            DemoApp.onEventCb(&app, cur);
                        }
                    },
                    .pointer_down => |p| {
                        const first_press = pressed_buttons.count() == 0;
                        const btn = @backingInt(p.button);
                        pressed_buttons.set(btn);
                        layout.setPointerState(p.x, p.y, true);
                        if (app_captured_pointer or frame_idx == 0 or
                            !renderer.routeViewportInputChecked(layout, &sem, .pointer_down, p.x, p.y, .{ 0, 0 }, btn, @backingInt(p.mods)))
                        {
                            if (first_press) app_captured_pointer = true;
                            DemoApp.onEventCb(&app, cur);
                        }
                    },
                    .pointer_up => |p| {
                        const btn = @backingInt(p.button);
                        pressed_buttons.unset(btn);
                        const still_down = pressed_buttons.count() > 0;
                        layout.setPointerState(p.x, p.y, still_down);
                        const was_app = app_captured_pointer;
                        if (!still_down) app_captured_pointer = false;
                        if (was_app or frame_idx == 0 or
                            !renderer.routeViewportInputChecked(layout, &sem, .pointer_up, p.x, p.y, .{ 0, 0 }, btn, @backingInt(p.mods)))
                        {
                            DemoApp.onEventCb(&app, cur);
                        }
                    },
                    .wheel => |w| if (frame_idx == 0 or
                        !renderer.routeViewportInputChecked(layout, &sem, .wheel, w.x, w.y, .{ w.dx, w.dy }, 0, @backingInt(w.mods)))
                    {
                        DemoApp.onEventCb(&app, cur);
                    },
                    .key_down => |k| if (k.key == .escape) {
                        running = false;
                    } else DemoApp.onEventCb(&app, cur),
                    .key_up, .window_focus, .text_input, .paste, .file_drop => {},
                }
            }
        }
        if (!running) break;

        const now_ts = std.Io.Clock.awake.now(io);
        const dt_ns = last_ts.durationTo(now_ts).toNanoseconds();
        last_ts = now_ts;
        const raw_dt: f32 = @floatCast(@as(f64, @floatFromInt(@max(0, dt_ns))) / 1_000_000_000.0);
        const dt = pacer.motionDt(raw_dt);
        elapsed += raw_dt;

        const moving = app.stage.update(dt);
        layout.beginLayout();
        sem.reset();
        DemoApp.layoutCb(&app, layout, &sem);
        const cmds = layout.endLayout();
        sem.resolve(layout);

        renderer.render(cmds, .{
            .logical_w = win.logical_w,
            .logical_h = win.logical_h,
            .fb_w = win.fb_w,
            .fb_h = win.fb_h,
            .dpr = win.dpr,
            .time_secs = elapsed,
            .dt_secs = dt,
            .frame_index = frame_idx,
            .headless = false,
            .semantics = &sem,
        });
        win.swapBuffers();
        frame_idx += 1;
        _ = pacer.finishFrame(false, null, moving, true, false, false);
    }
}

pub fn main(init: std.process.Init.Minimal) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var safe_alloc: if (debug_mode) std.heap.SafeAllocator else void = if (debug_mode) .init(std.heap.page_allocator, .{}) else {};
    defer if (comptime debug_mode) {
        _ = safe_alloc.deinit();
    };
    const allocator = if (comptime debug_mode) safe_alloc.allocator() else std.heap.c_allocator;

    var arg_it = try init.args.iterateAllocator(allocator);
    defer arg_it.deinit();
    _ = arg_it.next();
    var mode: ?enum { verify, ndjson } = null;
    while (arg_it.next()) |a| {
        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            var buf: [256]u8 = undefined;
            var w = std.Io.File.stdout().writerStreaming(io, &buf);
            try w.interface.writeAll(DEMO_USAGE);
            try w.interface.flush();
            return;
        }
        const next_mode: @TypeOf(mode.?) = if (std.mem.eql(u8, a, "--verify-headless"))
            .verify
        else if (std.mem.eql(u8, a, "--ndjson"))
            .ndjson
        else {
            std.debug.print("unknown arg: {s}\n" ++ DEMO_USAGE, .{a});
            return error.InvalidArguments;
        };
        if (mode != null) {
            std.debug.print("conflicting or duplicate mode arg: {s}\n" ++ DEMO_USAGE, .{a});
            return error.InvalidArguments;
        }
        mode = next_mode;
    }

    if (mode) |m| switch (m) {
        .verify => return verifyHeadless(allocator, io),
        .ndjson => {
            var app = DemoApp{};
            var driver = try kiln.headless.driver.HeadlessDriver.init(allocator, .{}, DEMO_ATLAS, app.callbacks());
            defer driver.deinit();
            return driver.runStdioLoop();
        },
    };
    return if (comptime build_options.enable_sdl3) runInteractive(allocator, io) else verifyHeadless(allocator, io);
}
