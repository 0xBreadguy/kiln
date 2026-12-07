//! Headless GPU correctness checks for the renderer extensions: the instanced image lane
//! (`CLAY_RENDER_COMMAND_TYPE_IMAGE` + `Renderer.queueImage`), batchable `CustomPass`es,
//! paint-ordered `queue*` calls, 4-lane overlap-aware batching, and retained-replay safety.
//!
//! Lives next to `demo_viewport.zig` because Zig roots that module at `examples/`; it runs as part
//! of `zig build test-headless` in both Debug and ReleaseFast.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const gl = kiln.gfx.gl.c;
const cl = kiln.layout.clay;
const clay = cl.c;
const custom = kiln.layout.custom;
const pass_mod = kiln.gfx.pass;
const Renderer = kiln.gfx.renderer.Renderer;
const LogicalRect = kiln.gfx.viewport.LogicalRect;

const W: i32 = 640;
const H: i32 = 480;
const BG = [4]u8{ 12, 14, 18, 255 };
const CLEAR = [4]f32{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1.0 };
const PARAMS = kiln.gfx.renderer.RenderFrameParams{ .logical_w = W, .logical_h = H, .fb_w = W, .fb_h = H, .headless = true };

const CheckEnv = struct {
    allocator: std.mem.Allocator,
    fbo: gl.GLuint,
    r: *Renderer,
    layout: *cl.LayoutContext,
};

fn openRoot(id_str: []const u8, pad: u16, gap: u16, custom_data: ?*anyopaque) void {
    cl.openElement(.{
        .id = cl.id(id_str),
        .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .layoutDirection = clay.CLAY_TOP_TO_BOTTOM, .padding = cl.paddingAll(pad), .childGap = gap },
        .backgroundColor = cl.rgba(BG[0], BG[1], BG[2], 255),
        .custom = .{ .customData = custom_data },
    });
}

fn elemRect(layout: *cl.LayoutContext, id_val: clay.Clay_ElementId) LogicalRect {
    const bb = layout.getElementData(id_val).boundingBox;
    return .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height };
}

fn clampAxis(v: f32, limit: i32) usize {
    return @intCast(std.math.clamp(@as(i32, @ceil(v)), 0, limit));
}

fn fail(comptime fmt: []const u8, args: anytype) error{RendererExtensionCheckFailed} {
    std.debug.print("[kiln-verify:renderer-ext] FAIL: " ++ fmt ++ "\n", args);
    return error.RendererExtensionCheckFailed;
}

// -----------------------------------------------------------------------------
// Framebuffer readback helpers (top-left origin)
// -----------------------------------------------------------------------------
const Shot = struct {
    px: []u8,

    fn take(allocator: std.mem.Allocator, fbo: gl.GLuint) !Shot {
        return .{ .px = try kiln.headless.png.readFramebufferRgba(allocator, fbo, W, H) };
    }

    fn deinit(self: Shot, allocator: std.mem.Allocator) void {
        allocator.free(self.px);
    }

    fn at(self: Shot, x: i32, y: i32) [4]u8 {
        const i: usize = @intCast((y * W + x) * 4);
        return self.px[i..][0..4].*;
    }

    fn expectSame(self: Shot, env: CheckEnv, msg: []const u8) !void {
        const again = try take(env.allocator, env.fbo);
        defer again.deinit(env.allocator);
        if (!std.mem.eql(u8, self.px, again.px)) return fail("{s}", .{msg});
    }

    fn maxRed(self: Shot, x0: i32, y0: i32, x1: i32, y1: i32) u8 {
        var brightest: u8 = 0;
        var y = y0;
        while (y < y1) : (y += 1) {
            var x = x0;
            while (x < x1) : (x += 1) brightest = @max(brightest, self.at(x, y)[0]);
        }
        return brightest;
    }
};

fn near(a: [4]u8, b: [4]u8, tol: i32) bool {
    for (a, b) |ca, cb| {
        if (@abs(@as(i32, ca) - @as(i32, cb)) > tol) return false;
    }
    return true;
}

/// Every pixel of `r` inset by `inset` must be within `tol` of `want`.
noinline fn expectRegion(shot: Shot, what: []const u8, r: LogicalRect, inset: f32, want: [4]u8, tol: i32) !void {
    const x0: i32 = @ceil(r.x + inset);
    const y0: i32 = @ceil(r.y + inset);
    const x1: i32 = @floor(r.x + r.w - inset);
    const y1: i32 = @floor(r.y + r.h - inset);
    var y = y0;
    while (y < y1) : (y += 1) {
        var x = x0;
        while (x < x1) : (x += 1) {
            const got = shot.at(x, y);
            if (!near(got, want, tol)) {
                return fail("{s}: pixel ({d},{d}) = ({d},{d},{d},{d}), want ({d},{d},{d},{d}) +-{d}", .{
                    what, x, y, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3], tol,
                });
            }
        }
    }
}

fn expectNoGlError(what: []const u8) !void {
    const err = gl.glGetError();
    if (err != gl.GL_NO_ERROR) return fail("{s}: glGetError() = 0x{x}", .{ what, err });
}

/// Kiln binds image textures on units 1..8 but must hand GL back with unit 0 active, so host and
/// consumer texture code (and `TextureCache` uploads) never lands on an image slot.
fn expectUnit0Active(comptime what: []const u8) !void {
    var unit: gl.GLint = 0;
    gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE, &unit);
    if (unit != gl.GL_TEXTURE0) return fail(what ++ ": left texture unit {d} active, want unit 0", .{unit - gl.GL_TEXTURE0});
}

fn uploadSolid(r: *Renderer, key: []const u8, rgba: [4]u8) !void {
    var texels: [4 * 4 * 4]u8 = undefined;
    for (0..16) |i| texels[i * 4 ..][0..4].* = rgba;
    _ = try r.textures.uploadRgba(key, 4, 4, &texels, .{ .mipmaps = false, .nearest = true });
}

// -----------------------------------------------------------------------------
// Consumer-side test material: instanced rounded quads built on `SD_ROUNDED_BOX_GLSL`
// -----------------------------------------------------------------------------
const QuadInstance = extern struct {
    rect: [4]f32,
    color: [4]f32,
};

const QUAD_VERT =
    \\#version 300 es
    \\precision highp float;
    \\layout(location = 0) in vec4 aRect;
    \\layout(location = 1) in vec4 aColor;
    \\uniform vec2 uVirtualRes;
    \\out vec2 vLocalPx;
    \\flat out vec2 vSize;
    \\flat out vec4 vColor;
    \\const vec2 CORNER[6] = vec2[](vec2(0,0), vec2(1,0), vec2(1,1), vec2(0,0), vec2(1,1), vec2(0,1));
    \\void main() {
    \\    vec2 c = CORNER[gl_VertexID];
    \\    vLocalPx = c * aRect.zw;
    \\    vec2 px = aRect.xy + vLocalPx;
    \\    gl_Position = vec4((px.x / uVirtualRes.x) * 2.0 - 1.0, 1.0 - (px.y / uVirtualRes.y) * 2.0, 0.0, 1.0);
    \\    vSize = aRect.zw;
    \\    vColor = aColor;
    \\}
;

const QUAD_FRAG = "#version 300 es\nprecision highp float;\n" ++ kiln.gfx.shaders.SD_ROUNDED_BOX_GLSL ++
    \\in vec2 vLocalPx;
    \\flat in vec2 vSize;
    \\flat in vec4 vColor;
    \\out vec4 fragColor;
    \\void main() {
    \\    float d = sdRoundedBox(vLocalPx - vSize * 0.5, vSize * 0.5, vec4(6.0));
    \\    fragColor = vec4(vColor.rgb, vColor.a * (1.0 - smoothstep(-0.55, 0.55, d)));
    \\}
;

const QuadPass = struct {
    pass: pass_mod.CustomPass = undefined,
    prog: gl.GLuint = 0,
    vao: gl.GLuint = 0,
    loc_res: gl.GLint = -1,
    emit_calls: usize = 0,
    draw_calls: usize = 0,
    last_count: u32 = 0,
    last_replay: bool = false,
    last_run: ?pass_mod.PassRun = null,
    same_run_as_before: bool = false,
    /// When set, the next emit tries to re-enter the renderer (must be ignored safely).
    probe_reentry: bool = false,

    const CARD_FILL = [4]u8{ 40, 44, 58, 255 };
    const QUAD_RGBA = [4]u8{ 51, 102, 204, 255 };

    fn init(self: *QuadPass) void {
        self.* = .{};
        self.pass = .{ .ctx = self, .instance_stride = @sizeOf(QuadInstance), .emit = emitCard, .draw = draw };
    }

    fn deinit(self: *QuadPass) void {
        if (self.prog != 0) gl.glDeleteProgram(self.prog);
        if (self.vao != 0) gl.glDeleteVertexArrays(1, &self.vao);
    }

    fn resetCounters(self: *QuadPass) void {
        self.emit_calls = 0;
        self.draw_calls = 0;
    }

    fn quad(self: *const QuadPass, r: *Renderer, rect: LogicalRect, rgba: [4]u8) void {
        var col: [4]f32 = undefined;
        for (&col, rgba) |*dst, c| dst.* = @as(f32, @floatFromInt(c)) / 255.0;
        const inst = QuadInstance{ .rect = .{ rect.x, rect.y, rect.w, rect.h }, .color = col };
        r.queuePassInstance(&self.pass, rect, std.mem.asBytes(&inst));
    }

    /// One "card": SDF rect background, pass-material quad, text label on top.
    fn emitCard(raw: *anyopaque, r: *Renderer, box: LogicalRect, elem_id: u32, data: ?*const anyopaque, frame: *const pass_mod.PassFrame) void {
        const self: *QuadPass = @ptrCast(@alignCast(raw));
        self.emit_calls += 1;
        if (self.probe_reentry) {
            self.probe_reentry = false;
            r.render(std.mem.zeroes(clay.Clay_RenderCommandArray), .{ .logical_w = 8, .logical_h = 8, .fb_w = 8, .fb_h = 8 });
            r.replayStable(CLEAR);
            r.replayPatched(CLEAR);
        }
        std.debug.assert(!frame.replay);
        const label: *const []const u8 = @ptrCast(@alignCast(data.?));
        const fill = [4]f32{ 40.0 / 255.0, 44.0 / 255.0, 58.0 / 255.0, 1.0 };
        r.queueSdfRect(box, elem_id, .{ .fill_top = fill, .fill_bottom = fill, .corner_radii = .{ 8, 8, 8, 8 } });
        const inner = LogicalRect{ .x = box.x + 8, .y = box.y + 8, .w = box.w - 16, .h = box.h - 16 };
        self.quad(r, inner, QUAD_RGBA);
        r.queueText(label.*, inner.x + 6, inner.y + 6, 20, .{ .font_id = 2, .font_size = 14, .color = .{ 255, 255, 255, 255 } });
    }

    fn draw(raw: *anyopaque, run: pass_mod.PassRun, frame: *const pass_mod.PassFrame) void {
        const self: *QuadPass = @ptrCast(@alignCast(raw));
        if (self.prog == 0) {
            self.prog = frame.program_cache.link(QUAD_VERT, QUAD_FRAG) catch return;
            self.loc_res = gl.glGetUniformLocation(self.prog, "uVirtualRes");
            gl.glGenVertexArrays(1, &self.vao);
        }
        gl.glUseProgram(self.prog);
        gl.glUniform2f(self.loc_res, frame.logical_w, frame.logical_h);
        gl.glBindVertexArray(self.vao);
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, run.vbo);
        const stride = @sizeOf(QuadInstance);
        inline for (.{ "rect", "color" }, 0..) |name, attr| {
            gl.glEnableVertexAttribArray(attr);
            gl.glVertexAttribPointer(attr, 4, gl.GL_FLOAT, gl.GL_FALSE, stride, @ptrFromInt(run.byte_offset + @offsetOf(QuadInstance, name)));
            gl.glVertexAttribDivisor(attr, 1);
        }
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(run.instance_count));

        self.draw_calls += 1;
        self.last_count = run.instance_count;
        self.last_replay = frame.replay;
        self.same_run_as_before = if (self.last_run) |prev| std.meta.eql(prev, run) else false;
        self.last_run = run;
    }
};

// -----------------------------------------------------------------------------
// Check 1 + 3: image lane (Clay IMAGE + queueImage), 8-unit batching, stale-texture replay
// -----------------------------------------------------------------------------
const IMAGE_COUNT = 16;

fn imageColor(i: usize) [4]u8 {
    return switch (i) {
        7 => .{ 255, 255, 255, 255 }, // tinted by Clay backgroundColor
        14 => .{ 200, 100, 50, 128 }, // straight alpha
        15 => .{ 100, 50, 25, 128 }, // the same colour, premultiplied
        else => .{ @intCast(20 + i * 15), @intCast(240 - i * 13), @intCast(60 + i * 7), 255 },
    };
}

fn imageKey(buf: []u8, i: usize) []const u8 {
    return std.fmt.bufPrint(buf, "chk/img/{d}", .{i}) catch unreachable;
}

/// Emit-only widget (`instance_stride == 0`, no `draw`): the second row of images.
const ImageRow = struct {
    pass: pass_mod.CustomPass = undefined,
    boxes: [IMAGE_COUNT]LogicalRect = undefined,

    fn init(self: *ImageRow) void {
        self.pass = .{ .ctx = self, .emit = emit };
    }

    fn emit(raw: *anyopaque, r: *Renderer, box: LogicalRect, _: u32, _: ?*const anyopaque, _: *const pass_mod.PassFrame) void {
        const self: *ImageRow = @ptrCast(@alignCast(raw));
        var key_buf: [16]u8 = undefined;
        for (8..IMAGE_COUNT) |i| {
            const b = LogicalRect{ .x = box.x + @as(f32, @floatFromInt(i - 8)) * 50.0, .y = box.y, .w = 40, .h = 40 };
            self.boxes[i] = b;
            r.queueImage(b, .{ .key = imageKey(&key_buf, i), .premultiplied = i == 15 }, .{ 255, 255, 255, 255 }, .{ 0, 0, 0, 0 });
        }
        // Unknown keys and fully clipped boxes draw nothing.
        r.queueImage(.{ .x = box.x, .y = box.y + 60, .w = 40, .h = 40 }, .{ .key = "chk/img/missing" }, .{ 255, 255, 255, 255 }, .{ 0, 0, 0, 0 });
        r.queueImage(.{ .x = -500, .y = box.y, .w = 40, .h = 40 }, .{ .key = "chk/img/8" }, .{ 255, 255, 255, 255 }, .{ 0, 0, 0, 0 });
    }
};

fn buildImageScene(layout: *cl.LayoutContext, row: *ImageRow) clay.Clay_RenderCommandArray {
    layout.beginLayout();
    openRoot("img-root", 20, 10, null);
    cl.openElement(.{
        .id = cl.id("img-row"),
        .layout = .{ .layoutDirection = clay.CLAY_LEFT_TO_RIGHT, .childGap = 10 },
    });
    for (0..8) |i| {
        cl.openElement(.{ .id = cl.idIndexed("img", @intCast(i)), .layout = .{ .sizing = .{ .width = cl.sizingFixed(40), .height = cl.sizingFixed(40) } }, .backgroundColor = if (i == 7) cl.rgba(255, 128, 0, 255) else cl.rgba(0, 0, 0, 0), .cornerRadius = cl.cornerRadius(if (i == 6) 14 else 0), .image = .{ .imageData = layout.allocCustom(custom.Image{ .key = layout.fmt("chk/img/{d}", .{i}) }) } });
        cl.closeElement();
    }
    cl.closeElement();
    cl.openElement(.{ .id = cl.id("img-emit-row"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(390), .height = cl.sizingFixed(40) } }, .custom = .{ .customData = layout.allocCustom(custom.CustomElement.customPass(&row.pass, null)) } });
    cl.closeElement();
    cl.closeElement();
    return layout.endLayout();
}

fn checkImages(env: CheckEnv) !void {
    const r = env.r;
    const layout = env.layout;
    var key_buf: [16]u8 = undefined;
    for (0..IMAGE_COUNT) |i| try uploadSolid(r, imageKey(&key_buf, i), imageColor(i));

    var row = ImageRow{};
    row.init();
    r.render(buildImageScene(layout, &row), PARAMS);
    try expectNoGlError("image frame");
    try expectUnit0Active("image frame");

    // 16 distinct textures across the Clay IMAGE path and queueImage -> two 8-unit draws.
    if (r.image_draws > 2 or r.image_draws == 0) return fail("16 textures took {d} image draws, want <= 2", .{r.image_draws});
    if (r.draws != 1 + r.image_draws) return fail("image frame took {d} draws, want 1 rect + {d} image", .{ r.draws, r.image_draws });
    if (!r.retainedFrameValid()) return fail("fresh image frame reports retainedFrameValid() == false", .{});
    if (r.hasDynamicContent()) return fail("static image frame reports dynamic content", .{});

    var boxes: [IMAGE_COUNT]LogicalRect = row.boxes;
    for (0..8) |i| boxes[i] = elemRect(layout, cl.idIndexed("img", @intCast(i)));

    const shot = try Shot.take(env.allocator, env.fbo);
    defer shot.deinit(env.allocator);
    for (0..14) |i| {
        // Opaque, untinted, nearest-sampled textures must read back bit-exact.
        const want: [4]u8 = if (i == 7) .{ 255, 128, 0, 255 } else imageColor(i);
        try expectRegion(shot, "image texel", boxes[i], if (i == 6) 12 else 0, want, 0);
    }
    // Rounded image: the corner is masked back to the background.
    const corner = shot.at(@trunc(boxes[6].x + 1), @trunc(boxes[6].y + 1));
    if (!near(corner, BG, 2)) return fail("rounded image corner not masked: ({d},{d},{d})", .{ corner[0], corner[1], corner[2] });
    // Straight-alpha and premultiplied textures of the same colour composite identically.
    const straight = shot.at(@trunc(boxes[14].x + 20), @trunc(boxes[14].y + 20));
    const premul = shot.at(@trunc(boxes[15].x + 20), @trunc(boxes[15].y + 20));
    if (!near(straight, premul, 1)) return fail("straight vs premultiplied mismatch: ({d},{d},{d}) vs ({d},{d},{d})", .{ straight[0], straight[1], straight[2], premul[0], premul[1], premul[2] });
    if (!near(straight, .{ 106, 57, 34, 255 }, 2)) return fail("half-alpha image blended to ({d},{d},{d}), want ~(106,57,34)", .{ straight[0], straight[1], straight[2] });
    // Unknown key drew nothing.
    try expectRegion(shot, "missing-key image", .{ .x = row.boxes[8].x, .y = row.boxes[8].y + 60, .w = 40, .h = 40 }, 0, BG, 2);

    // Replay of an untouched frame is pixel-identical and uses the same two image draws.
    r.replayStable(CLEAR);
    try expectUnit0Active("image replay");
    if (r.image_draws != 2) return fail("valid replay issued {d} image draws, want 2", .{r.image_draws});
    try shot.expectSame(env, "replayStable() of the image frame is not pixel-identical");

    // Check 3: removing a texture invalidates the retained frame, and a stale replay skips the
    // image draws instead of binding a deleted (possibly recycled) GL texture name.
    r.textures.remove(imageKey(&key_buf, 3), true);
    if (r.retainedFrameValid()) return fail("retainedFrameValid() still true after texture removal", .{});
    r.replayStable(CLEAR);
    try expectNoGlError("stale replayStable");
    if (r.image_draws != 0) return fail("stale replay issued {d} image draws, want 0", .{r.image_draws});
    r.replayPatched(CLEAR);
    try expectNoGlError("stale replayPatched");
    if (r.image_draws != 0) return fail("stale replayPatched issued {d} image draws, want 0", .{r.image_draws});
    {
        const stale = try Shot.take(env.allocator, env.fbo);
        defer stale.deinit(env.allocator);
        for (0..IMAGE_COUNT) |i| try expectRegion(stale, "stale replay image area", boxes[i], 0, BG, 2);
    }

    // A fresh render() recovers: 15 images draw, the removed key is skipped cleanly.
    r.render(buildImageScene(layout, &row), PARAMS);
    try expectNoGlError("image frame after removal");
    if (!r.retainedFrameValid()) return fail("re-rendered image frame reports retainedFrameValid() == false", .{});
    {
        const fresh = try Shot.take(env.allocator, env.fbo);
        defer fresh.deinit(env.allocator);
        try expectRegion(fresh, "removed image area", boxes[3], 0, BG, 2);
        try expectRegion(fresh, "surviving image", boxes[4], 0, imageColor(4), 0);
        try expectRegion(fresh, "surviving queued image", boxes[9], 0, imageColor(9), 0);
    }
    // Any other texture-cache change (a new upload can evict) also invalidates the image frame.
    try uploadSolid(r, "chk/img/late", .{ 1, 2, 3, 255 });
    if (r.retainedFrameValid()) return fail("retainedFrameValid() still true after a texture upload", .{});
}

// -----------------------------------------------------------------------------
// Check 2: 40 batched cards (queueSdfRect + queuePassInstance + queueText), replay, patch
// -----------------------------------------------------------------------------
const CARD_COUNT = 40;

fn buildCardScene(layout: *cl.LayoutContext, qp: *QuadPass, labels: *const [CARD_COUNT][]const u8) clay.Clay_RenderCommandArray {
    layout.beginLayout();
    openRoot("card-root", 20, 8, null);
    for (0..5) |row_i| {
        cl.openElement(.{ .id = cl.idIndexed("card-row", @intCast(row_i)), .layout = .{ .layoutDirection = clay.CLAY_LEFT_TO_RIGHT, .childGap = 8 } });
        for (0..8) |col_i| {
            const i = row_i * 8 + col_i;
            cl.openElement(.{ .id = cl.idIndexed("card", @intCast(i)), .layout = .{ .sizing = .{ .width = cl.sizingFixed(64), .height = cl.sizingFixed(64) } }, .custom = .{ .customData = layout.allocCustom(custom.CustomElement.customPass(&qp.pass, @ptrCast(&labels[i]))) } });
            cl.closeElement();
        }
        cl.closeElement();
    }
    cl.closeElement();
    return layout.endLayout();
}

/// Left gutter of a card: SDF rect only (no quad, no text).
fn cardGutter(box: LogicalRect) LogicalRect {
    return .{ .x = box.x + 2, .y = box.y + 12, .w = 5, .h = 40 };
}

/// Lower half of a card's quad: pass material only (below the text label).
fn cardQuadArea(box: LogicalRect) LogicalRect {
    return .{ .x = box.x + 16, .y = box.y + 38, .w = 32, .h = 12 };
}

fn checkCards(env: CheckEnv) !void {
    const r = env.r;
    const layout = env.layout;
    var label_bufs: [CARD_COUNT][8]u8 = undefined;
    var labels: [CARD_COUNT][]const u8 = undefined;
    for (0..CARD_COUNT) |i| labels[i] = std.fmt.bufPrint(&label_bufs[i], "C{d}", .{i}) catch unreachable;

    var qp: QuadPass = undefined;
    qp.init();
    defer qp.deinit();

    // queue* calls outside a frame are ignored (Debug logs a warning) instead of corrupting state.
    const before = [_]usize{ r.text_instances.items.len, r.rect_instances.items.len, r.image_instances.items.len, r.pass_bytes.items.len, r.draw_list.items.len };
    try uploadSolid(r, "chk/stray", .{ 255, 0, 0, 255 });
    r.queueText("stray", 10, 10, 20, .{ .font_id = 0, .font_size = 16, .color = .{ 255, 0, 0, 255 } });
    r.queueSdfRect(.{ .x = 0, .y = 0, .w = 50, .h = 50 }, 0, .{ .fill_top = .{ 1, 0, 0, 1 }, .fill_bottom = .{ 1, 0, 0, 1 } });
    r.queueImage(.{ .x = 0, .y = 0, .w = 50, .h = 50 }, .{ .key = "chk/stray" }, .{ 255, 255, 255, 255 }, .{ 0, 0, 0, 0 });
    qp.quad(r, .{ .x = 0, .y = 0, .w = 50, .h = 50 }, .{ 255, 0, 0, 255 });
    const after = [_]usize{ r.text_instances.items.len, r.rect_instances.items.len, r.image_instances.items.len, r.pass_bytes.items.len, r.draw_list.items.len };
    if (!std.mem.eql(usize, &before, &after)) return fail("queue* calls outside render() mutated the retained frame", .{});

    // A `.dynamic` pass marks the frame as not replayable.
    qp.pass.retention = .dynamic;
    r.render(buildCardScene(layout, &qp, &labels), PARAMS);
    if (!r.hasDynamicContent() or r.retainedFrameValid()) return fail("dynamic pass did not report dynamic content", .{});
    qp.pass.retention = .retained;

    // The frame under test; the first emit also tries to re-enter render()/replay*().
    qp.resetCounters();
    qp.probe_reentry = true;
    r.render(buildCardScene(layout, &qp, &labels), PARAMS);
    try expectNoGlError("card frame");

    if (qp.emit_calls != CARD_COUNT) return fail("emit ran {d} times, want {d}", .{ qp.emit_calls, CARD_COUNT });
    if (qp.draw_calls != 1 or r.pass_draws != 1) return fail("40 cards took {d} pass.draw calls ({d} pass draws), want 1", .{ qp.draw_calls, r.pass_draws });
    if (qp.last_count != CARD_COUNT) return fail("pass run holds {d} instances, want {d}", .{ qp.last_count, CARD_COUNT });
    if (qp.last_replay) return fail("render() passed frame.replay == true to draw", .{});
    // One batch: [41 rects][40 pass instances][40 labels].
    if (r.draws != 3 or r.text_draws != 1) return fail("card frame took {d} draws ({d} text), want 3 (1 text)", .{ r.draws, r.text_draws });
    if (r.hasDynamicContent() or !r.retainedFrameValid()) return fail("retained card frame reports invalid/dynamic", .{});

    const base = try Shot.take(env.allocator, env.fbo);
    defer base.deinit(env.allocator);
    for ([_]usize{ 0, 7, 19, 39 }) |i| {
        const box = elemRect(layout, cl.idIndexed("card", @intCast(i)));
        try expectRegion(base, "card SDF rect", cardGutter(box), 0, QuadPass.CARD_FILL, 2);
        try expectRegion(base, "card pass quad", cardQuadArea(box), 0, QuadPass.QUAD_RGBA, 0);
        // The label is drawn after (on top of) the quad.
        const brightest = base.maxRed(@trunc(box.x + 14), @trunc(box.y + 14), @trunc(box.x + 50), @trunc(box.y + 34));
        if (brightest < 200) return fail("card {d} label missing over the pass quad (max red {d})", .{ i, brightest });
    }

    // A consumer texture upload between frames rebinds unit 0 behind the renderer's cache;
    // replay must still sample the text atlas, rerun draw (not emit), and match render() exactly.
    try uploadSolid(r, "chk/clobber", .{ 255, 0, 255, 255 });
    r.replayStable(CLEAR);
    try expectNoGlError("card replayStable");
    if (qp.emit_calls != CARD_COUNT) return fail("replayStable() reran emit", .{});
    if (qp.draw_calls != 2 or !qp.last_replay) return fail("replayStable(): draw_calls={d} replay={}, want 2/true", .{ qp.draw_calls, qp.last_replay });
    if (!qp.same_run_as_before or qp.last_count != CARD_COUNT) return fail("replayStable() changed the PassRun", .{});
    try base.expectSame(env, "replayStable() of the card frame is not pixel-identical to render()");

    // Patch one queueSdfRect slot by its Clay element id and replay.
    const patched_card: usize = 13;
    const slot = r.findRectSlot(cl.idIndexed("card", @intCast(patched_card)).id) orelse return fail("queueSdfRect did not record its elem_id", .{});
    const green = [4]u8{ 20, 200, 90, 255 };
    r.patchRectColor(slot, green, green);
    r.replayPatched(CLEAR);
    try expectNoGlError("card replayPatched");
    if (qp.draw_calls != 3 or !qp.last_replay or !qp.same_run_as_before) return fail("replayPatched(): draw_calls={d} replay={}", .{ qp.draw_calls, qp.last_replay });
    if (qp.emit_calls != CARD_COUNT) return fail("replayPatched() reran emit", .{});
    {
        const patched = try Shot.take(env.allocator, env.fbo);
        defer patched.deinit(env.allocator);
        const pbox = elemRect(layout, cl.idIndexed("card", @intCast(patched_card)));
        try expectRegion(patched, "patched card rect", cardGutter(pbox), 0, green, 2);
        try expectRegion(patched, "patched card quad", cardQuadArea(pbox), 0, QuadPass.QUAD_RGBA, 0);
        // Every pixel outside the patched card is untouched.
        const ex_x0 = clampAxis(pbox.x - 2, W);
        const ex_x1 = clampAxis(pbox.x + pbox.w + 2, W);
        const ex_y0 = clampAxis(pbox.y - 2, H);
        const ex_y1 = clampAxis(pbox.y + pbox.h + 2, H);
        const row_bytes: usize = @intCast(W * 4);
        for (0..@intCast(H)) |y| {
            const row_off = y * row_bytes;
            const brow = base.px[row_off..][0..row_bytes];
            const prow = patched.px[row_off..][0..row_bytes];
            const in_excl_y = ex_x0 < ex_x1 and y >= ex_y0 and y < ex_y1;
            const row_ok = if (!in_excl_y)
                std.mem.eql(u8, brow, prow)
            else
                std.mem.eql(u8, brow[0 .. ex_x0 * 4], prow[0 .. ex_x0 * 4]) and
                    std.mem.eql(u8, brow[ex_x1 * 4 ..], prow[ex_x1 * 4 ..]);
            if (!row_ok) for (0..@intCast(W)) |x| {
                if (!(in_excl_y and x >= ex_x0 and x < ex_x1) and !std.mem.eql(u8, brow[x * 4 ..][0..4], prow[x * 4 ..][0..4])) {
                    return fail("replayPatched() changed pixel ({d},{d}) outside the patched card", .{ x, y });
                }
            };
        }
    }
}

// -----------------------------------------------------------------------------
// Paint order across the four lanes (rects -> images -> pass -> text)
// -----------------------------------------------------------------------------
const OrderScene = struct {
    pass: pass_mod.CustomPass = undefined,
    quads: *QuadPass,

    const RED = [4]u8{ 255, 0, 0, 255 };
    const GREEN = [4]u8{ 0, 255, 0, 255 };
    const BLUE = [4]u8{ 0, 0, 255, 255 };
    const WHITE = [4]u8{ 255, 255, 255, 255 };
    const GREEN_F = [4]f32{ 0, 1, 0, 1 };

    fn cell(i: usize) LogicalRect {
        return .{ .x = 20 + @as(f32, @floatFromInt(i)) * 80, .y = 30, .w = 60, .h = 60 };
    }

    fn text(r: *Renderer, c: LogicalRect) void {
        r.queueText("MMM", c.x + 2, c.y + 12, 36, .{ .font_id = 1, .font_size = 28, .color = WHITE });
    }

    fn emit(raw: *anyopaque, r: *Renderer, _: LogicalRect, _: u32, _: ?*const anyopaque, _: *const pass_mod.PassFrame) void {
        const self: *OrderScene = @ptrCast(@alignCast(raw));
        const none = [4]f32{ 0, 0, 0, 0 };
        const red = custom.Image{ .key = "chk/order/red" };
        const green_s = custom.SdfRect{ .fill_top = GREEN_F, .fill_bottom = GREEN_F };
        // Each cell queues an earlier-lane primitive on top of a later-lane one, splitting the batch.
        text(r, cell(0)); // text, then image over it
        r.queueImage(cell(0), red, WHITE, none);
        self.quads.quad(r, cell(1), BLUE); // pass, then rect over it
        r.queueSdfRect(cell(1), 0, green_s);
        r.queueImage(cell(2), red, WHITE, none); // image, then rect over it
        r.queueSdfRect(cell(2), 0, green_s);
        self.quads.quad(r, cell(3), BLUE); // pass, then image over it
        r.queueImage(cell(3), red, WHITE, none);
        text(r, cell(4)); // text, then pass over it
        self.quads.quad(r, cell(4), BLUE);
        text(r, cell(5)); // text, then rect over it (the pre-existing rule)
        r.queueSdfRect(cell(5), 0, green_s);
        // Natural lane order stacks without help: rect < image < pass.
        const c6 = cell(6);
        r.queueSdfRect(c6, 0, green_s);
        r.queueImage(.{ .x = c6.x + 20, .y = c6.y, .w = 40, .h = 60 }, red, WHITE, none);
        self.quads.quad(r, .{ .x = c6.x + 40, .y = c6.y, .w = 20, .h = 60 }, BLUE);
        // Fully clipped instances are culled before they reach the pass.
        self.quads.quad(r, .{ .x = -400, .y = 0, .w = 50, .h = 50 }, BLUE);
    }
};

fn checkPaintOrder(env: CheckEnv) !void {
    const r = env.r;
    const layout = env.layout;
    try uploadSolid(r, "chk/order/red", OrderScene.RED);
    var qp: QuadPass = undefined;
    qp.init();
    defer qp.deinit();
    var scene = OrderScene{ .quads = &qp };
    scene.pass = .{ .ctx = &scene, .emit = OrderScene.emit };

    layout.beginLayout();
    openRoot("order-root", 0, 0, layout.allocCustom(custom.CustomElement.customPass(&scene.pass, null)));
    cl.closeElement();
    r.render(layout.endLayout(), PARAMS);
    try expectNoGlError("paint-order frame");

    const shot = try Shot.take(env.allocator, env.fbo);
    defer shot.deinit(env.allocator);
    const c6 = OrderScene.cell(6);
    const checks = [_]struct { []const u8, LogicalRect, f32, [4]u8, i32 }{
        .{ "image over text", OrderScene.cell(0), 0, OrderScene.RED, 0 },
        .{ "rect over pass", OrderScene.cell(1), 2, OrderScene.GREEN, 2 },
        .{ "rect over image", OrderScene.cell(2), 2, OrderScene.GREEN, 2 },
        .{ "image over pass", OrderScene.cell(3), 0, OrderScene.RED, 0 },
        .{ "pass over text", OrderScene.cell(4), 8, OrderScene.BLUE, 0 },
        .{ "rect over text", OrderScene.cell(5), 2, OrderScene.GREEN, 2 },
        .{ "rect under image", LogicalRect{ .x = c6.x, .y = c6.y, .w = 20, .h = 60 }, 2, OrderScene.GREEN, 2 },
        .{ "image over rect", LogicalRect{ .x = c6.x + 20, .y = c6.y, .w = 20, .h = 60 }, 0, OrderScene.RED, 0 },
        .{ "pass over image", LogicalRect{ .x = c6.x + 40, .y = c6.y, .w = 20, .h = 60 }, 8, OrderScene.BLUE, 0 },
    };
    for (checks) |chk| try expectRegion(shot, chk[0], chk[1], chk[2], chk[3], chk[4]);

    // 4 visible quads reached the pass; the off-screen one was culled.
    var total: usize = 0;
    for (r.draw_list.items) |op| switch (op) {
        .pass => |p| total += p.count,
        else => {},
    };
    if (total != 4) return fail("paint-order frame queued {d} pass instances, want 4 (1 culled)", .{total});

    // The whole ordered frame replays identically.
    r.replayStable(CLEAR);
    try shot.expectSame(env, "replayStable() of the paint-order frame is not pixel-identical");
}

// -----------------------------------------------------------------------------
// Clay scissor: pass instances and images are clipped, and callbacks see the clip rect
// -----------------------------------------------------------------------------
const ClipScene = struct {
    pass: pass_mod.CustomPass = undefined,
    quads: *QuadPass,
    emit_clip: ?kiln.gfx.viewport.PixelRect = null,
    box: LogicalRect = undefined,

    fn emit(raw: *anyopaque, r: *Renderer, box: LogicalRect, _: u32, _: ?*const anyopaque, frame: *const pass_mod.PassFrame) void {
        const self: *ClipScene = @ptrCast(@alignCast(raw));
        self.emit_clip = frame.clip;
        self.box = box;
        // The element is 240 px wide inside a 120 px clip: the quad straddles the clip edge, the
        // image sits entirely beyond it (culled before it costs a draw).
        self.quads.quad(r, .{ .x = box.x, .y = box.y, .w = 240, .h = 60 }, OrderScene.BLUE);
        r.queueImage(.{ .x = box.x + 160, .y = box.y, .w = 40, .h = 40 }, .{ .key = "chk/order/red" }, OrderScene.WHITE, .{ 0, 0, 0, 0 });
        // Text draws after the pass in the same batch, so it only stays clipped if Kiln re-applies
        // the scissor once `pass.draw` returns.
        r.queueText("MMMMMMMMMMMM", box.x + 4, box.y + 32, 24, .{ .font_id = 1, .font_size = 20, .color = OrderScene.WHITE });
    }
};

fn checkClip(env: CheckEnv) !void {
    const r = env.r;
    const layout = env.layout;
    var qp: QuadPass = undefined;
    qp.init();
    defer qp.deinit();
    var scene = ClipScene{ .quads = &qp };
    scene.pass = .{ .ctx = &scene, .emit = ClipScene.emit };

    layout.beginLayout();
    openRoot("clip-root", 40, 0, null);
    cl.openElement(.{ .id = cl.id("clip-box"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(120), .height = cl.sizingFixed(60) } }, .clip = .{ .horizontal = true, .vertical = true } });
    cl.openElement(.{ .id = cl.id("clip-child"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(240), .height = cl.sizingFixed(60) } }, .custom = .{ .customData = layout.allocCustom(custom.CustomElement.customPass(&scene.pass, null)) } });
    cl.closeElement();
    cl.closeElement();
    cl.closeElement();
    r.render(layout.endLayout(), PARAMS);
    try expectNoGlError("clip frame");

    // GL pixel rect (bottom-left origin) of the 120x60 clip box at logical (40, 40).
    const want_clip = kiln.gfx.viewport.PixelRect{ .x = 40, .y = H - 100, .w = 120, .h = 60 };
    const got = scene.emit_clip orelse return fail("emit saw frame.clip == null inside a Clay clip element", .{});
    if (!std.meta.eql(got, want_clip)) return fail("emit frame.clip = ({d},{d},{d},{d}), want (40,{d},120,60)", .{ got.x, got.y, got.w, got.h, H - 100 });
    if (qp.draw_calls != 1 or r.image_draws != 0) return fail("clip frame: pass.draw={d} image_draws={d}, want 1 / 0", .{ qp.draw_calls, r.image_draws });

    const shot = try Shot.take(env.allocator, env.fbo);
    defer shot.deinit(env.allocator);
    try expectRegion(shot, "pass quad inside clip", .{ .x = 40, .y = 40, .w = 120, .h = 28 }, 8, OrderScene.BLUE, 0);
    try expectRegion(shot, "pass quad and text beyond clip", .{ .x = 160, .y = 40, .w = 120, .h = 60 }, 0, BG, 2);
    if (shot.maxRed(44, 72, 156, 100) <= 200) return fail("clip frame: text queued after the pass is missing inside the clip", .{});

    // The scissor is re-applied around the pass on replay as well.
    r.replayStable(CLEAR);
    try shot.expectSame(env, "replayStable() of the clip frame is not pixel-identical");
}

// -----------------------------------------------------------------------------
// Retained replay after the consumer touched texture unit 0 between frames
// -----------------------------------------------------------------------------
fn checkReplayAfterUpload(env: CheckEnv) !void {
    const r = env.r;
    const layout = env.layout;
    layout.beginLayout();
    openRoot("text-root", 40, 0, null);
    cl.text("Retained text survives uploads", .{ .fontId = 1, .fontSize = 28, .textColor = cl.rgba(240, 244, 250, 255) });
    cl.closeElement();
    r.render(layout.endLayout(), PARAMS);
    if (r.text_draws != 1) return fail("text frame took {d} text draws, want 1", .{r.text_draws});
    const base = try Shot.take(env.allocator, env.fbo);
    defer base.deinit(env.allocator);

    // No pass / viewport runs in this frame, so nothing but replay itself can notice that the
    // upload left a different texture bound on unit 0 than the binding cache remembers.
    try uploadSolid(r, "chk/unit0-clobber", .{ 255, 255, 255, 255 });
    if (!r.retainedFrameValid()) return fail("a texture upload invalidated a frame that draws no images", .{});
    r.replayStable(CLEAR);
    try base.expectSame(env, "replayStable() after a texture upload sampled the wrong texture for text");
    try uploadSolid(r, "chk/unit0-clobber-2", .{ 255, 255, 255, 255 });
    r.replayPatched(CLEAR);
    try base.expectSame(env, "replayPatched() after a texture upload sampled the wrong texture for text");
}

// -----------------------------------------------------------------------------
// glProgramBinary disk cache: cold write (temp file + atomic rename) then warm reload
// -----------------------------------------------------------------------------
fn checkProgramBinaryCache(allocator: std.mem.Allocator, caps: kiln.gfx.gl.GlCaps) !void {
    const shaders = kiln.gfx.shaders;
    if (!caps.has_program_binary) {
        std.debug.print("[kiln-verify:renderer-ext] note: GL_NUM_PROGRAM_BINARY_FORMATS == 0; program-binary cache check skipped\n", .{});
        return;
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    var name_buf: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&name_buf, ".kiln-progcache-check-{d}", .{std.Io.Clock.real.now(io).nanoseconds});
    const cwd = std.Io.Dir.cwd();
    try cwd.createDir(io, name, .default_dir);
    defer cwd.deleteTree(io, name) catch {};
    const abs = try cwd.realPathFileAlloc(io, name, allocator);
    defer allocator.free(abs);

    shaders.setCacheDir(abs);
    defer shaders.setCacheDir("");

    var cold = shaders.ProgramCache.init(allocator, caps);
    if (!cold.enabled) return fail("program cache not enabled for {s}", .{abs});
    const cold_prog = try cold.link(shaders.SDF_RECT_VERT_SRC, shaders.SDF_RECT_FRAG_SRC);
    gl.glDeleteProgram(cold_prog);
    cold.deinit(true);
    if (cold.misses != 1 or cold.hits != 0) return fail("cold link: hits={d} misses={d}, want 0/1", .{ cold.hits, cold.misses });

    var dir = try cwd.openDir(io, name, .{ .iterate = true });
    defer dir.close(io);
    var bins: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (std.mem.endsWith(u8, e.name, ".tmp")) return fail("leftover temp file {s}", .{e.name});
        if (std.mem.startsWith(u8, e.name, "ksh1_") and std.mem.endsWith(u8, e.name, ".bin")) bins += 1;
    }
    if (bins != 1) return fail("cold link wrote {d} cache files, want 1", .{bins});

    var warm = shaders.ProgramCache.init(allocator, caps);
    const warm_prog = try warm.link(shaders.SDF_RECT_VERT_SRC, shaders.SDF_RECT_FRAG_SRC);
    gl.glDeleteProgram(warm_prog);
    warm.deinit(true);
    if (warm.hits != 1 or warm.misses != 0) return fail("warm link: hits={d} misses={d}, want 1/0", .{ warm.hits, warm.misses });
}

fn checkInvalidateFramebuffer(main_fbo: gl.GLuint) !void {
    if (comptime !@hasDecl(gl, "glInvalidateFramebuffer")) return;
    comptime {
        std.debug.assert(@TypeOf(gl.glInvalidateFramebuffer) == fn (gl.GLenum, gl.GLsizei, [*c]const gl.GLenum) callconv(.c) void);
        std.debug.assert(@TypeOf(gl.glInvalidateSubFramebuffer) == fn (gl.GLenum, gl.GLsizei, [*c]const gl.GLenum, gl.GLint, gl.GLint, gl.GLsizei, gl.GLsizei) callconv(.c) void);
    }
    // Exercise both GLES 3.0 tile-discard entry points on a scratch FBO so Linux Mesa CI
    // proves the C ABI bindings link and execute cleanly with zero GL errors.
    var fbo: gl.GLuint = 0;
    var tex: gl.GLuint = 0;
    gl.glGenFramebuffers(1, &fbo);
    defer gl.glDeleteFramebuffers(1, &fbo);
    gl.glGenTextures(1, &tex);
    defer gl.glDeleteTextures(1, &tex);

    var prev_tex: gl.GLint = 0;
    gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D, &prev_tex);
    gl.glBindTexture(gl.GL_TEXTURE_2D, tex);
    defer gl.glBindTexture(gl.GL_TEXTURE_2D, @intCast(prev_tex));
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, 16, 16, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);

    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo);
    defer gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, main_fbo);
    gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, tex, 0);
    if (gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE) {
        return fail("invalidate scratch FBO incomplete", .{});
    }

    const attachments = [_]gl.GLenum{ gl.GL_COLOR_ATTACHMENT0, gl.GL_DEPTH_STENCIL_ATTACHMENT };
    gl.glInvalidateSubFramebuffer(gl.GL_FRAMEBUFFER, attachments.len, &attachments, 0, 0, 8, 8);
    gl.glInvalidateFramebuffer(gl.GL_FRAMEBUFFER, attachments.len, &attachments);
    try expectNoGlError("glInvalidateFramebuffer / glInvalidateSubFramebuffer");
}

/// Runs every renderer-extension GPU check on its own headless context.
/// Call before creating any other GL context; returns an error on the first failed check.
pub fn verifyRendererExtensions(allocator: std.mem.Allocator, atlas_blob: []const u8) !void {
    var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = W, .height = H, .format = .rgba8 });
    defer egl.deinit();
    egl.bind();

    const r = try Renderer.init(allocator, .{ .fb_width = W, .fb_height = H, .logical_width = W, .logical_height = H }, atlas_blob);
    defer r.deinit();
    r.setMainFbo(egl.fbo);

    const layout = try cl.LayoutContext.init(allocator, .{ .width = W, .height = H, .max_elements = 1024 }, kiln.text.atlas.TextAtlas.measureCallback, r.text_atlas.?);
    defer layout.deinit();

    while (gl.glGetError() != gl.GL_NO_ERROR) {}
    if (builtin.optimize == .debug) {
        std.debug.print("[kiln-verify:renderer-ext] note: 7 `kiln.gfx.renderer: ... ignored` warnings below are expected (misuse guards under test)\n", .{});
    }
    const env = CheckEnv{ .allocator = allocator, .fbo = egl.fbo, .r = r, .layout = layout };
    try checkCards(env);
    try checkReplayAfterUpload(env);
    try checkPaintOrder(env);
    try checkClip(env);
    try checkImages(env);
    try checkProgramBinaryCache(allocator, r.caps);
    try checkInvalidateFramebuffer(env.fbo);
    try expectNoGlError("renderer extension checks");

    std.debug.print(
        "[kiln-verify:renderer-ext] PASS: 16 textures -> 2 image draws (bit-exact), 40-card CustomPass -> 1 draw, 4-lane paint order, replayStable/replayPatched pixel-identical, stale-texture replay skipped safely, program-binary cache write+reload\n",
        .{},
    );
}
