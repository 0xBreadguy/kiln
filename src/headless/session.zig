//! Renderer-agnostic agent protocol engine (`snapshot / act / seek / resize / export_frame / query / wait / assert`),
//! decoupled from EGL/GL so `HeadlessDriver`, pure-CPU `CpuDriver`, and live interactive hosts
//! share one deterministic semantic actuation and privacy-masking contract.
const std = @import("std");
/// Legacy alias for `kiln.headless.trace` retained for `v1.3.x` compatibility.
pub const interaction_trace = @import("trace.zig");
const clock_mod = @import("kiln-core").headless.clock;
const cursor_mod = @import("kiln-core").json.cursor;
const loop_mod = @import("kiln-core").loop;
const clay_mod = @import("../layout/clay.zig");
const semantics_mod = @import("../layout/semantics.zig");
const host_mod = @import("../host/host.zig");
const viewport_mod = @import("../gfx/viewport.zig");
const tmp_name = @import("../tmp_name.zig");

pub const MAX_VIEWPORT_DIM: i32 = 8192;
pub const MAX_VIEWPORT_PIXELS: u64 = 8192 * 4320; // 8K UHD budget
pub const MIN_VIEWPORT_DPR: f32 = 0.25;
pub const MAX_VIEWPORT_DPR: f32 = 8.0;
pub const MAX_PROBES_PER_SNAPSHOT: usize = 256;
pub const MAX_SEEK_FRAMES: u64 = 3_600;
pub const MAX_SETTLE_FRAMES: u64 = 600;
pub const MAX_DRAG_STEPS: u32 = 120;
pub const MAX_BATCH_STEPS: usize = 64;
pub const MAX_ACTION_ARGS: usize = 16;
pub const MAX_ACTION_DELTA: f32 = 16_384.0;
/// Upper clamp for live-host clock timestamps so `timeMs()` always stays finite and JSON-safe.
pub const MAX_LIVE_TIME_SECS: f64 = 1.0e12;

pub const SemanticAction = struct {
    /// Target node ID (`""` for unfocused/global actions).
    target: []const u8 = "",
    /// Action name (`"focus"`, `"adjust"`, `"text"`, or a consumer-defined semantic action).
    action: []const u8,
    /// Optional string payload (e.g. text to insert, target value string).
    value: ?[]const u8 = null,
    /// Optional numeric payload/delta (e.g. slider step or normalized value).
    delta: ?f32 = null,
    /// Optional string arguments for custom semantic actions.
    args: []const []const u8 = &.{},
    source: host_mod.InputSource = .agent,
};

pub const ActionResult = union(enum) {
    ok,
    err: []const u8,
};

/// Resolved step descriptor passed to `AllowFn` before executing any agent step.
pub const PolicyAction = struct {
    target_id: []const u8 = "",
    role: ?semantics_mod.Role = null,
    label: []const u8 = "",
    /// Pointer coordinates are normalized within the named target, with drag/wheel deltas in logical pixels.
    from_uv: [2]f32 = .{ 0.5, 0.5 },
    dx: f32 = 0,
    dy: f32 = 0,
    drag_steps: u32 = 0,
    delivery: enum { pointer, focused_event, semantic } = .semantic,
    key: ?host_mod.Key = null,
    mods: host_mod.Modifiers = .{},
    args: []const []const u8 = &.{},
    /// Step action name; empty for an action-less `move_to` hover step.
    action: []const u8,
    value: ?[]const u8 = null,
    delta: ?f32 = null,
};

pub const AllowFn = *const fn (ctx: ?*anyopaque, act: PolicyAction) bool;

/// Descriptor passed to `AppCallbacks.on_batch_begin` before step 0 of a non-empty `act.steps` batch.
pub const BatchBegin = struct {
    step_count: usize,
    source: host_mod.InputSource = .agent,
};

/// Descriptor passed to `AppCallbacks.on_batch_end` after a non-empty `act.steps` batch completes or stops on error.
/// `error_code` may borrow a consumer-returned `ActionResult.err` slice and is only guaranteed valid during the callback.
pub const BatchEnd = struct {
    step_count: usize,
    steps_executed: usize,
    ok: bool,
    failed_step: ?usize = null,
    error_code: ?[]const u8 = null,
    source: host_mod.InputSource = .agent,
};

pub const AppCallbacks = struct {
    ctx: *anyopaque,
    /// Advance app simulation/springs by `dt_secs` at `time_secs`; return `true` while animating.
    update: *const fn (ctx: *anyopaque, dt_secs: f32, time_secs: f64, frame_index: u64) bool,
    /// Build the Clay layout and emit `semantics.annotate(...)` entries.
    layout: *const fn (ctx: *anyopaque, layout: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void,
    /// Optional event handler for synthesized pointer/wheel/key/text events.
    on_event: ?*const fn (ctx: *anyopaque, event: host_mod.Event) void = null,
    /// Optional semantic action handler for `focus`, `adjust`, `text`, and custom actions.
    on_action: ?*const fn (ctx: *anyopaque, action: SemanticAction) ActionResult = null,
    /// Optional hook invoked once before step 0 of a non-empty batched `{"op":"act","steps":[...]}` request.
    /// Always paired with `on_batch_end` (even when a step errors or is refused by `allow`).
    on_batch_begin: ?*const fn (ctx: *anyopaque, batch: BatchBegin) void = null,
    /// Optional hook invoked once after a non-empty batched `{"op":"act","steps":[...]}` request finishes or fails,
    /// strictly before response / `include_snapshot` serialization.
    on_batch_end: ?*const fn (ctx: *anyopaque, batch: BatchEnd) void = null,
    /// Reveal a fully clipped target using app-owned scroll state. Return true to re-layout once.
    /// The resolved node and its strings are borrowed for the duration of this callback.
    scroll_into_view: ?*const fn (ctx: *anyopaque, node: *const semantics_mod.ResolvedNode) bool = null,
    /// Optional live-host monotonic clock returning elapsed seconds (`>= 0`). When set,
    /// `AgentSession` monotonically syncs its clock floor before stepping frames so live
    /// interactive hosts do not rewind `time_secs` to `0.0` (explicit `seek`/`export_frame`
    /// `time_ms` requests still target their requested timestamp). Drive subsequent host frames
    /// with `@max(elapsed_secs, session.timeSecs())` after `pollOnce()`. Leave `null` in headless
    /// mode for 100% deterministic `VirtualClock` timing.
    now_secs: ?*const fn (ctx: *anyopaque) f64 = null,
    /// Optional app-owned quiescence hook. When set, `settle` / `wait` treat the session as
    /// settled only when animations have stopped AND this returns true (async decode, network, etc.).
    is_quiescent: ?*const fn (ctx: *anyopaque) bool = null,
};

pub const ViewportInfo = struct {
    width: i32,
    height: i32,
    dpr: f32,
    draws: usize = 0,
    vram_bytes: usize = 0,
};

/// Distinguishes the four frame counters used by headless, live, and recorded pipelines.
pub const FrameObservation = struct {
    sim_index: u64,
    session_cursor: u64,
    present_ordinal: u64,
    record_ordinal: ?u64,
    time_secs: f64,
    settled: bool,
    draws: u32,
    truncated: bool,
};

/// Optional threshold overrides for NDJSON/MCP `verify_paint`.
/// Null fields inherit `paint_contract.Options` defaults (`min_contrast = 3.0`,
/// `min_body_contrast = null`, `max_clipped = 0.1`).
pub const VerifyPaintParams = struct {
    min_contrast: ?f32 = null,
    min_body_contrast: ?f32 = null,
    max_clipped: ?f32 = null,

    pub fn hasOverrides(self: VerifyPaintParams) bool {
        return self.min_contrast != null or self.min_body_contrast != null or self.max_clipped != null;
    }
};

pub const BackendHooks = struct {
    ctx: *anyopaque,
    render_frame: *const fn (ctx: *anyopaque, cmds: clay_mod.c.Clay_RenderCommandArray, sem: *semantics_mod.SemanticTree) void,
    viewport_info: *const fn (ctx: *anyopaque) ViewportInfo,
    route_viewport_input: ?*const fn (ctx: *anyopaque, kind: @FieldType(viewport_mod.ViewportInput, "kind"), x: f32, y: f32, delta: [2]f32, button: u8, mods: u8, source: host_mod.InputSource) bool = null,
    /// When true, `route_viewport_input` performs its own per-viewport Clay + `SemanticTree`
    /// occlusion gating (e.g. `Renderer.routeViewportInputChecked`), so raw-coordinate pointer
    /// dispatch lets the backend evaluate per-viewport paint rank directly.
    viewport_input_gated: bool = false,
    resize: *const fn (ctx: *anyopaque, width: i32, height: i32, dpr: f32) anyerror!void,
    capture_png: ?*const fn (ctx: *anyopaque, rel_path: []const u8, sem: *const semantics_mod.SemanticTree) anyerror!void = null,
    probe_pixel: ?*const fn (ctx: *anyopaque, x: i32, y: i32, sem: *const semantics_mod.SemanticTree) [4]u8 = null,
    /// Optional combined PNG capture + probe sampling. When set, `snapshot` with both `png` and
    /// `probe`/`probes` reads the masked framebuffer once. Default `null` keeps custom backends unchanged.
    capture_png_and_probe: ?*const fn (ctx: *anyopaque, rel_path: []const u8, probes: []const [2]i32, out_pixels: [][4]u8, sem: *const semantics_mod.SemanticTree) anyerror!void = null,
    /// Optional hook invoked after each frame the session steps (`stepOne`, `seek`, `settle`, and every
    /// tick of agent `act` commands), never for `export_frame` renders, with the rendered frame's
    /// resolved semantics and `VirtualClock` index. Lets hosts record exactly the frames agents drive
    /// (see `driver.FrameRecorder`).
    frame_stepped: ?*const fn (ctx: *anyopaque, sem: *const semantics_mod.SemanticTree, frame_index: u64) void = null,
    /// Optional hook invoked after every presented frame (`renderCurrent` / `stepOne`), never for
    /// `export_frame` renders. `observe_ctx` is used when set so a recorder can share driver hooks.
    on_frame_observed: ?*const fn (ctx: *anyopaque, obs: FrameObservation, sem: *const semantics_mod.SemanticTree) void = null,
    observe_ctx: ?*anyopaque = null,
    /// Optional recording ordinal after `frame_stepped`. Null when not recording or the frame was skipped.
    current_record_ordinal: ?*const fn (ctx: *anyopaque) ?u64 = null,
    /// Optional pixel-explain hook. When omitted, NDJSON `explain` returns `explain_unsupported`.
    explain_pixel: ?*const fn (ctx: *anyopaque, x: i32, y: i32, sem: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) anyerror!void = null,
    /// Optional paint-contract hook. When omitted, NDJSON `verify_paint` returns `verify_paint_unsupported`.
    verify_paint: ?*const fn (ctx: *anyopaque, sem: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) anyerror!void = null,
    /// Optional paint-contract hook that honors `VerifyPaintParams` overrides (`min_contrast`,
    /// `min_body_contrast`, `max_clipped`). Used when threshold overrides are supplied or when
    /// `verify_paint` is `null`; plain `verify_paint` requests still call `verify_paint` first so
    /// consumer overrides of `verify_paint` remain effective.
    verify_paint_with_options: ?*const fn (ctx: *anyopaque, sem: *const semantics_mod.SemanticTree, params: VerifyPaintParams, writer: *std.Io.Writer) anyerror!void = null,
};

/// Route trusted host events against the session's current layout and semantics.
pub const InputRoute = union(enum) {
    renderer: *@import("../gfx/renderer.zig").Renderer,
    backend: BackendHooks,
};

pub const StepSpec = struct {
    action_buf: [32]u8 = undefined,
    action: []const u8 = "",
    decoded_action: ?[]u8 = null,
    target: ?[]u8 = null,
    key_name: ?[]u8 = null,
    text: ?[]u8 = null,
    value: ?[]u8 = null,
    delta: ?f32 = null,
    mods: host_mod.Modifiers = .{},
    dx: f32 = 0,
    dy: f32 = 0,
    steps: u32 = 1,
    move_to: ?[2]f32 = null,
    from_uv: [2]f32 = .{ 0.5, 0.5 },
    args: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *StepSpec, a: std.mem.Allocator) void {
        inline for (.{ self.decoded_action, self.target, self.key_name, self.text, self.value }) |s| if (s) |p| a.free(p);
        for (self.args.items) |arg| a.free(arg);
        self.args.deinit(a);
    }
};

const NodeSnap = struct {
    id: []u8,
    value: []u8,
    label: []u8,
    role: semantics_mod.Role,
    bounds: semantics_mod.Bounds,
    focused: bool,
    visible: bool,
    occluded: bool,
    disabled: bool,
};

const SemanticDiff = struct {
    allocator: std.mem.Allocator,
    before: std.ArrayList(NodeSnap) = .empty,
    index: std.StringHashMapUnmanaged(usize) = .empty,
    seen: []bool = &.{},

    fn capture(allocator: std.mem.Allocator, sem: *const semantics_mod.SemanticTree) !SemanticDiff {
        var diff = SemanticDiff{ .allocator = allocator };
        errdefer diff.deinit();
        for (sem.nodes.items) |n| {
            if (n.privacy == .hidden) continue;
            const id_copy = try allocator.dupe(u8, n.id);
            errdefer allocator.free(id_copy);
            const val_copy = try allocator.dupe(u8, publicValue(n));
            errdefer allocator.free(val_copy);
            const label_copy = try allocator.dupe(u8, n.label);
            errdefer allocator.free(label_copy);
            try diff.before.append(allocator, .{
                .id = id_copy,
                .value = val_copy,
                .label = label_copy,
                .role = n.role,
                .bounds = n.bounds,
                .focused = n.focused,
                .visible = n.visible,
                .occluded = n.occluded,
                .disabled = n.disabled,
            });
        }
        try diff.index.ensureTotalCapacity(allocator, @intCast(diff.before.items.len));
        for (diff.before.items, 0..) |item, i| {
            const gop = diff.index.getOrPutAssumeCapacity(item.id);
            if (!gop.found_existing) gop.value_ptr.* = i;
        }
        diff.seen = try allocator.alloc(bool, diff.before.items.len);
        return diff;
    }

    fn deinit(self: *SemanticDiff) void {
        if (self.seen.len > 0) self.allocator.free(self.seen);
        self.index.deinit(self.allocator);
        for (self.before.items) |item| {
            self.allocator.free(item.id);
            self.allocator.free(item.value);
            self.allocator.free(item.label);
        }
        self.before.deinit(self.allocator);
    }

    fn writeChangesJson(self: *const SemanticDiff, after: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) !void {
        @memset(self.seen, false);
        try writer.writeByte('[');
        var first = true;
        for (after.nodes.items) |n| {
            if (n.privacy == .hidden) continue;
            const cur_val = publicValue(n);
            if (self.index.get(n.id)) |idx| {
                self.seen[idx] = true;
                try writeModifiedChange(writer, &first, n, self.before.items[idx], cur_val);
            } else {
                try writeChangePrefix(writer, &first, n.id);
                try writer.writeAll(",\"added\":true,\"value\":");
                try std.json.Stringify.encodeJsonString(cur_val, .{}, writer);
                try writer.print(",\"focused\":{},\"visible\":{}}}", .{ n.focused, n.visible });
            }
        }
        for (self.before.items, 0..) |prev, i| {
            if (self.index.get(prev.id) != i or self.seen[i]) continue;
            try writeChangePrefix(writer, &first, prev.id);
            try writer.writeAll(",\"removed\":true}");
        }
        try writer.writeByte(']');
    }
};

fn publicValue(n: semantics_mod.ResolvedNode) []const u8 {
    return if (n.privacy == .secret) semantics_mod.REDACTED_VALUE else n.value;
}

fn writeChangePrefix(writer: *std.Io.Writer, first: *bool, id: []const u8) !void {
    if (!first.*) try writer.writeByte(',');
    first.* = false;
    try writer.writeAll("{\"id\":");
    try std.json.Stringify.encodeJsonString(id, .{}, writer);
}

fn boundsDiffer(a: semantics_mod.Bounds, b: semantics_mod.Bounds) bool {
    return a.x != b.x or a.y != b.y or a.w != b.w or a.h != b.h;
}

fn nodeSnapChanged(n: semantics_mod.ResolvedNode, prev: NodeSnap, cur_val: []const u8) bool {
    return !std.mem.eql(u8, prev.value, cur_val) or prev.focused != n.focused or prev.visible != n.visible or
        prev.occluded != n.occluded or prev.disabled != n.disabled or prev.role != n.role or
        !std.mem.eql(u8, prev.label, n.label) or boundsDiffer(prev.bounds, n.bounds);
}

fn writeModifiedChange(
    writer: *std.Io.Writer,
    first: *bool,
    n: semantics_mod.ResolvedNode,
    prev: NodeSnap,
    cur_val: []const u8,
) !void {
    if (!nodeSnapChanged(n, prev, cur_val)) return;
    try writeChangePrefix(writer, first, n.id);
    if (!std.mem.eql(u8, prev.value, cur_val)) {
        try writer.writeAll(",\"value\":");
        try std.json.Stringify.encodeJsonString(cur_val, .{}, writer);
    }
    if (prev.focused != n.focused) try writer.print(",\"focused\":{}", .{n.focused});
    if (prev.visible != n.visible) try writer.print(",\"visible\":{}", .{n.visible});
    if (boundsDiffer(prev.bounds, n.bounds)) {
        try writer.print(",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}]", .{ n.bounds.x, n.bounds.y, n.bounds.w, n.bounds.h });
    }
    if (prev.occluded != n.occluded) try writer.print(",\"occluded\":{}", .{n.occluded});
    if (prev.disabled != n.disabled) try writer.print(",\"disabled\":{}", .{n.disabled});
    if (!std.mem.eql(u8, prev.label, n.label)) {
        try writer.writeAll(",\"label\":");
        try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
    }
    if (prev.role != n.role) try writer.print(",\"role\":\"{s}\"", .{n.role.name()});
    try writer.writeByte('}');
}

pub fn validateViewport(width: i32, height: i32, dpr: f32) !f32 {
    if (width <= 0 or height <= 0 or width > MAX_VIEWPORT_DIM or height > MAX_VIEWPORT_DIM) return error.InvalidDimensions;
    const pixels = @as(u64, @intCast(width)) * @as(u64, @intCast(height));
    if (pixels > MAX_VIEWPORT_PIXELS) return error.InvalidDimensions;
    if (!std.math.isFinite(dpr) or dpr < MIN_VIEWPORT_DPR or dpr > MAX_VIEWPORT_DPR) return error.InvalidDimensions;
    return dpr;
}

fn colorToRgba8(c: [4]f32) [4]u8 {
    var out: [4]u8 = undefined;
    inline for (0..4) |i| out[i] = @intFromFloat(@round(std.math.clamp(c[i], 0.0, 1.0) * 255.0));
    return out;
}

fn secretHatchPixel(px: usize, py: usize) [4]u8 {
    return if (((px ^ py) & 4) != 0) .{ 0x26, 0x26, 0x2e, 0xff } else .{ 0x18, 0x18, 0x1c, 0xff };
}

/// Physical top-left-origin pixel rect `{x0, y0, x1, y1}` (exclusive max) covering `n.visible_bounds`
/// in a `width` x `height` framebuffer at `dpr`, or `null` when nothing is visible.
pub fn nodePhysicalRect(n: semantics_mod.ResolvedNode, width: i32, height: i32, dpr: f32) ?[4]usize {
    if (!n.visible or width <= 0 or height <= 0) return null;
    const scale = @max(dpr, 0.001);
    const fw: f32 = @floatFromInt(width);
    const fh: f32 = @floatFromInt(height);
    const x0: usize = @intFromFloat(std.math.clamp(@floor(n.visible_bounds.x * scale), 0.0, fw));
    const y0: usize = @intFromFloat(std.math.clamp(@floor(n.visible_bounds.y * scale), 0.0, fh));
    const x1: usize = @intFromFloat(std.math.clamp(@ceil((n.visible_bounds.x + n.visible_bounds.w) * scale), 0.0, fw));
    const y1: usize = @intFromFloat(std.math.clamp(@ceil((n.visible_bounds.y + n.visible_bounds.h) * scale), 0.0, fh));
    return if (x1 > x0 and y1 > y0) .{ x0, y0, x1, y1 } else null;
}

fn rgbaBufferDims(buf: []const u8, width: i32, height: i32) ?[2]usize {
    if (width <= 0 or height <= 0) return null;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const px = std.math.mul(usize, uw, uh) catch return null;
    const bytes = std.math.mul(usize, px, 4) catch return null;
    return if (buf.len >= bytes) .{ uw, uh } else null;
}

fn fillMaskRect(rgba: []u8, stride_px: usize, rect: [4]usize, solid: ?[4]u8) void {
    for (rect[1]..rect[3]) |py| {
        const row_off = py * stride_px * 4;
        for (rect[0]..rect[2]) |px| {
            const col = solid orelse secretHatchPixel(px, py);
            @memcpy(rgba[row_off + px * 4 ..][0..4], &col);
        }
    }
}

/// Applies deterministic readback-time privacy masking over `.secret` (hatched redaction)
/// and `.hidden` (background fill) semantic rects in a top-row-first RGBA8 framebuffer copy.
/// Fails closed by redacting the entire framebuffer when `sem.truncated` is true.
/// Zero cost during interactive rendering.
pub fn maskPrivatePixels(
    rgba_top_down: []u8,
    width: i32,
    height: i32,
    dpr: f32,
    sem: *const semantics_mod.SemanticTree,
    clear_color: [4]f32,
) void {
    const dims = rgbaBufferDims(rgba_top_down, width, height) orelse {
        if (sem.truncated) @memset(rgba_top_down, 0);
        return;
    };
    if (sem.truncated) {
        fillMaskRect(rgba_top_down, dims[0], .{ 0, 0, dims[0], dims[1] }, null);
        return;
    }
    const bg = colorToRgba8(clear_color);
    for (sem.nodes.items) |n| {
        if (n.privacy == .public) continue;
        const rect = nodePhysicalRect(n, width, height, dpr) orelse continue;
        fillMaskRect(rgba_top_down, dims[0], rect, if (n.privacy == .hidden) bg else null);
    }
}

pub fn boundsPhysicalRectXY(bounds: semantics_mod.Bounds, width: i32, height: i32, scale_x: f32, scale_y: f32) ?[4]usize {
    if (width <= 0 or height <= 0 or bounds.w <= 0 or bounds.h <= 0) return null;
    const sx = if (std.math.isFinite(scale_x) and scale_x > 0.0) scale_x else 1.0;
    const sy = if (std.math.isFinite(scale_y) and scale_y > 0.0) scale_y else 1.0;
    const fw: f32 = @floatFromInt(width);
    const fh: f32 = @floatFromInt(height);
    const x0: usize = @intFromFloat(std.math.clamp(@floor(bounds.x * sx), 0.0, fw));
    const y0: usize = @intFromFloat(std.math.clamp(@floor(bounds.y * sy), 0.0, fh));
    const x1: usize = @intFromFloat(std.math.clamp(@ceil((bounds.x + bounds.w) * sx), 0.0, fw));
    const y1: usize = @intFromFloat(std.math.clamp(@ceil((bounds.y + bounds.h) * sy), 0.0, fh));
    return if (x1 > x0 and y1 > y0) .{ x0, y0, x1, y1 } else null;
}

pub fn boundsPhysicalRect(bounds: semantics_mod.Bounds, width: i32, height: i32, dpr: f32) ?[4]usize {
    return boundsPhysicalRectXY(bounds, width, height, dpr, dpr);
}

pub fn maskBoundsPixelsXY(
    rgba_top_down: []u8,
    width: i32,
    height: i32,
    scale_x: f32,
    scale_y: f32,
    bounds: semantics_mod.Bounds,
    privacy: semantics_mod.Privacy,
    clear_color: [4]f32,
) void {
    const dims = rgbaBufferDims(rgba_top_down, width, height) orelse return;
    const rect = boundsPhysicalRectXY(bounds, width, height, scale_x, scale_y) orelse return;
    fillMaskRect(rgba_top_down, dims[0], rect, if (privacy == .hidden) colorToRgba8(clear_color) else null);
}

pub fn maskBoundsPixels(
    rgba_top_down: []u8,
    width: i32,
    height: i32,
    dpr: f32,
    bounds: semantics_mod.Bounds,
    privacy: semantics_mod.Privacy,
    clear_color: [4]f32,
) void {
    maskBoundsPixelsXY(rgba_top_down, width, height, dpr, dpr, bounds, privacy, clear_color);
}

pub fn maskedBoundsPixelAtXY(
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    scale_x: f32,
    scale_y: f32,
    bounds: semantics_mod.Bounds,
    privacy: semantics_mod.Privacy,
    clear_color: [4]f32,
) ?[4]u8 {
    if (x < 0 or y < 0 or x >= width or y >= height) return null;
    const ux: usize = @intCast(x);
    const uy: usize = @intCast(y);
    const rect = boundsPhysicalRectXY(bounds, width, height, scale_x, scale_y) orelse return null;
    if (ux >= rect[0] and ux < rect[2] and uy >= rect[1] and uy < rect[3]) {
        return if (privacy == .hidden) colorToRgba8(clear_color) else secretHatchPixel(ux, uy);
    }
    return null;
}

pub fn maskedBoundsPixelAt(
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    dpr: f32,
    bounds: semantics_mod.Bounds,
    privacy: semantics_mod.Privacy,
    clear_color: [4]f32,
) ?[4]u8 {
    return maskedBoundsPixelAtXY(x, y, width, height, dpr, dpr, bounds, privacy, clear_color);
}

/// If physical top-left pixel `(x, y)` lies inside a visible `.secret` or `.hidden` node,
/// returns the masked RGBA8 value without exposing underlying framebuffer pixels.
/// Fails closed by returning the hatched redaction pixel for every in-bounds coordinate
/// when `sem.truncated` is true.
pub fn maskedPixelAt(
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    dpr: f32,
    sem: *const semantics_mod.SemanticTree,
    clear_color: [4]f32,
) ?[4]u8 {
    if (x < 0 or y < 0 or x >= width or y >= height) return null;
    const ux: usize = @intCast(x);
    const uy: usize = @intCast(y);
    if (sem.truncated) return secretHatchPixel(ux, uy);
    var i = sem.nodes.items.len;
    while (i > 0) {
        i -= 1;
        const n = sem.nodes.items[i];
        if (n.privacy == .public) continue;
        const rect = nodePhysicalRect(n, width, height, dpr) orelse continue;
        if (ux >= rect[0] and ux < rect[2] and uy >= rect[1] and uy < rect[3]) {
            return if (n.privacy == .hidden) colorToRgba8(clear_color) else secretHatchPixel(ux, uy);
        }
    }
    return null;
}

const ButtonSet = std.StaticBitSet(256);

const PointerCapture = union(enum) {
    none,
    viewport: ButtonSet,
    app: ButtonSet,

    fn heldButtons(self: PointerCapture) ButtonSet {
        return switch (self) {
            .none => .empty,
            .viewport, .app => |set| set,
        };
    }

    fn anyHeld(self: PointerCapture) bool {
        return self != .none;
    }

    fn setButton(self: *PointerCapture, button: u8) void {
        switch (self.*) {
            .none => unreachable,
            .viewport, .app => |*set| set.set(button),
        }
    }

    fn unsetButton(self: *PointerCapture, button: u8) void {
        switch (self.*) {
            .none => {},
            .viewport, .app => |*set| {
                set.unset(button);
                if (set.count() == 0) self.* = .none;
            },
        }
    }
};

const StepOutcome = union(enum) {
    ok: ?[2]f32,
    err: []const u8,
};

const RequiredAction = enum { none, click, drag, focus, adjust, text };

const TargetCheck = union(enum) {
    node: *const semantics_mod.ResolvedNode,
    err: []const u8,
};

const BuiltinAction = enum { click, drag, wheel, key, text, focus, adjust };
/// Pointer steps; `hover` is the action-less `move_to` form, so every custom action name stays app-owned.
const PointerAction = enum { click, drag, wheel, hover };
const Op = enum { snapshot, seek, resize, export_frame, act, query, wait, assert, explain, verify_paint };
const WaitUntil = enum { settled, exists, gone, value, visible };

const CommandReq = struct {
    op: ?Op = null,
    png_path: ?[]u8 = null,
    include_hidden: bool = false,
    include_snapshot: bool = false,
    probes: std.ArrayList([2]i32) = .empty,
    seen: u64 = 0,
    single: StepSpec = .{},
    batch: std.ArrayList(StepSpec) = .empty,
    has_batch: bool = false,
    frames: ?u64 = null,
    time_ms: ?f64 = null,
    do_settle: bool = false,
    max_frames: u64 = 180,
    has_max_frames: bool = false,
    width: ?i32 = null,
    height: ?i32 = null,
    dpr: f32,
    role: ?[]u8 = null,
    id_prefix: ?[]u8 = null,
    visible: ?bool = null,
    occluded: ?bool = null,
    disabled: ?bool = null,
    focused: ?bool = null,
    limit: u32 = 20,
    until: ?WaitUntil = null,
    exists: ?bool = null,
    label: ?[]u8 = null,
    x: ?i32 = null,
    y: ?i32 = null,
    verify_paint: VerifyPaintParams = .{},

    fn deinit(r: *CommandReq, a: std.mem.Allocator) void {
        if (r.png_path) |p| a.free(p);
        if (r.role) |p| a.free(p);
        if (r.id_prefix) |p| a.free(p);
        if (r.label) |p| a.free(p);
        r.probes.deinit(a);
        r.single.deinit(a);
        for (r.batch.items) |*s| s.deinit(a);
        r.batch.deinit(a);
    }
};

pub const AgentSession = struct {
    allocator: std.mem.Allocator,
    layout_ctx: *clay_mod.LayoutContext,
    semantics: semantics_mod.SemanticTree,
    clock: clock_mod.VirtualClock,
    /// Non-negative monotonic floor offset applied over `clock.timeSecs()` for live interactive hosts.
    /// Remains `0.0` in pure headless sessions so `VirtualClock` timing is bit-identical.
    time_offset_secs: f64 = 0.0,
    /// True while `export_frame` renders an out-of-band frame (suppresses `BackendHooks.frame_stepped`).
    exporting: bool = false,
    pacer: loop_mod.FramePacer = .{},
    app: AppCallbacks,
    observed: bool = false,
    settled: bool = false,
    allow: ?AllowFn = null,
    allow_ctx: ?*anyopaque = null,
    pointer_capture: PointerCapture = .none,
    /// Source of the press that owns `pointer_capture`; other sources wait until every button is up.
    press_source: host_mod.InputSource = .agent,
    last_pointer_pos: [2]f32 = .{ 0, 0 },
    /// Aggregate `stepOne` budget for one `act`/`seek` command (`0` = unlimited).
    max_ticks_per_command: u32 = 0,
    ticks_this_command: u32 = 0,
    tick_budget_active: bool = false,
    tick_budget_hit: bool = false,
    /// When true, `key` / untargeted `text` fail closed without `on_event`, and unknown keys error.
    strict_delivery: bool = false,
    /// Count of frames presented through `renderCurrent` / `stepOne`, including export renders.
    present_ordinal: u64 = 0,
    in_step: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        layout_ctx: *clay_mod.LayoutContext,
        clock: clock_mod.VirtualClock,
        app: AppCallbacks,
    ) AgentSession {
        return .{
            .allocator = allocator,
            .layout_ctx = layout_ctx,
            .semantics = semantics_mod.SemanticTree.init(allocator),
            .clock = clock,
            .app = app,
        };
    }

    pub fn deinit(self: *AgentSession) void {
        self.semantics.deinit();
    }

    pub fn setPolicyGate(self: *AgentSession, allow_fn: ?AllowFn, ctx: ?*anyopaque) void {
        self.allow = allow_fn;
        self.allow_ctx = ctx;
    }

    pub fn setMaxTicksPerCommand(self: *AgentSession, max_ticks: u32) void {
        self.max_ticks_per_command = max_ticks;
    }

    pub fn setStrictDelivery(self: *AgentSession, strict: bool) void {
        self.strict_delivery = strict;
    }

    /// Effective session timestamp in seconds (`clock.timeSecs()` bit-identically when unsynced).
    pub fn timeSecs(self: *const AgentSession) f64 {
        const base = self.clock.timeSecs();
        return if (self.time_offset_secs == 0.0) base else self.time_offset_secs + base;
    }

    /// Effective session timestamp in milliseconds (`clock.timeMs()` bit-identically when unsynced).
    pub fn timeMs(self: *const AgentSession) f64 {
        return if (self.time_offset_secs == 0.0) self.clock.timeMs() else self.timeSecs() * 1000.0;
    }

    /// Monotonically advances the session clock floor to at least `live_time_secs` without
    /// rewinding time or mutating `clock.frame_index`. Non-finite or negative values are ignored;
    /// values above `MAX_LIVE_TIME_SECS` clamp to `MAX_LIVE_TIME_SECS`.
    pub fn syncClock(self: *AgentSession, live_time_secs: f64) void {
        if (!std.math.isFinite(live_time_secs) or live_time_secs < 0.0) return;
        const clamped = @min(live_time_secs, MAX_LIVE_TIME_SECS);
        if (clamped <= self.timeSecs()) return;
        self.time_offset_secs = @max(0.0, clamped - self.clock.timeSecs());
    }

    fn syncFromLiveClock(self: *AgentSession) void {
        if (self.app.now_secs) |now_fn| self.syncClock(now_fn(self.app.ctx));
    }

    pub fn stepOne(self: *AgentSession, backend: BackendHooks) void {
        self.syncFromLiveClock();
        self.stepOneUnsynced(backend);
    }

    fn beginTickBudget(self: *AgentSession) void {
        self.ticks_this_command = 0;
        self.tick_budget_hit = false;
        self.tick_budget_active = self.max_ticks_per_command != 0;
    }

    fn endTickBudget(self: *AgentSession) void {
        self.tick_budget_active = false;
    }

    fn hasTickBudget(self: *AgentSession, need: u64) bool {
        if (!self.tick_budget_active) return true;
        const rem: u64 = self.max_ticks_per_command -| self.ticks_this_command;
        if (need <= rem) return true;
        self.tick_budget_hit = true;
        return false;
    }

    fn consumeTick(self: *AgentSession) bool {
        if (!self.tick_budget_active) return true;
        if (self.ticks_this_command >= self.max_ticks_per_command) {
            self.tick_budget_hit = true;
            return false;
        }
        self.ticks_this_command += 1;
        return true;
    }

    fn stepTick(self: *AgentSession, backend: BackendHooks) bool {
        if (!self.consumeTick()) return false;
        self.stepOne(backend);
        return true;
    }

    fn stepOneUnsynced(self: *AgentSession, backend: BackendHooks) void {
        const sim_index = self.clock.frame_index;
        const moving = self.app.update(self.app.ctx, self.clock.dtSecs(), self.timeSecs(), sim_index);
        const quiescent = self.app.is_quiescent == null or self.app.is_quiescent.?(self.app.ctx);
        self.settled = !moving and quiescent;
        self.in_step = true;
        self.renderCurrent(backend);
        self.in_step = false;
        if (!self.exporting) if (backend.frame_stepped) |cb| cb(backend.ctx, &self.semantics, sim_index);
        self.clock.step(1);
        if (!self.exporting) self.notifyFrameObserved(backend, sim_index);
    }

    /// Re-layouts and renders the current frame without advancing simulation or virtual clock.
    pub fn renderCurrent(self: *AgentSession, backend: BackendHooks) void {
        self.layout_ctx.beginLayout();
        self.semantics.reset();
        self.app.layout(self.app.ctx, self.layout_ctx, &self.semantics);
        const cmds = self.layout_ctx.endLayout();
        self.semantics.resolve(self.layout_ctx);
        backend.render_frame(backend.ctx, cmds, &self.semantics);
        self.observed = true;
        self.present_ordinal += 1;
        if (!self.in_step and !self.exporting) self.notifyFrameObserved(backend, self.clock.frame_index);
    }

    fn notifyFrameObserved(self: *AgentSession, backend: BackendHooks, sim_index: u64) void {
        const cb = backend.on_frame_observed orelse return;
        const vp = backend.viewport_info(backend.ctx);
        const rec = if (backend.current_record_ordinal) |f| f(backend.ctx) else null;
        const obs = FrameObservation{
            .sim_index = sim_index,
            .session_cursor = self.clock.frame_index,
            .present_ordinal = self.present_ordinal,
            .record_ordinal = rec,
            .time_secs = self.timeSecs(),
            .settled = self.settled,
            .draws = @intCast(@min(vp.draws, std.math.maxInt(u32))),
            .truncated = self.semantics.truncated,
        };
        cb(backend.observe_ctx orelse backend.ctx, obs, &self.semantics);
    }

    pub fn seekFrames(self: *AgentSession, backend: BackendHooks, frames: u64) void {
        for (0..frames) |_| self.stepOne(backend);
    }

    /// Explicitly seeks `VirtualClock` to `time_ms` (clearing any live-clock offset) and steps one frame.
    pub fn seekTimeMs(self: *AgentSession, backend: BackendHooks, time_ms: f64) void {
        self.time_offset_secs = 0.0;
        self.clock.seekTimeMs(time_ms);
        self.stepOneUnsynced(backend);
    }

    pub fn settle(self: *AgentSession, backend: BackendHooks, max_frames: u64) u64 {
        return self.settleInternal(backend, max_frames, true);
    }

    fn settleInternal(self: *AgentSession, backend: BackendHooks, max_frames: u64, comptime sync_live: bool) u64 {
        var steps: u64 = 0;
        while (steps < max_frames) {
            if (sync_live) self.stepOne(backend) else self.stepOneUnsynced(backend);
            steps += 1;
            if (self.settled) break;
        }
        return steps;
    }

    fn readPair(cur: *cursor_mod.Cursor, comptime T: type, default: [2]T) !?[2]T {
        if (!try cur.begin('[')) return null;
        var pair = cursor_mod.Array{};
        var out = default;
        for (&out) |*slot| {
            if (!try cur.nextElement(&pair)) return out;
            slot.* = if (T == i32)
                (try cur.signed(i32)) orelse 0
            else
                std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, 0.0, 1.0);
        }
        while (try cur.nextElement(&pair)) try cur.skip();
        return out;
    }

    /// Exactly two finite numbers (clamped to 0..1), else null. Never fails on well-formed JSON, so
    /// steps with an explicit `action` still ignore `move_to` as they did before hover existed.
    fn readUv(cur: *cursor_mod.Cursor) !?[2]f32 {
        if (!try cur.begin('[')) return null;
        var arr = cursor_mod.Array{};
        var uv: [2]f32 = undefined;
        var n: usize = 0; // 3 marks a malformed pair
        while (try cur.nextElement(&arr)) {
            const v = try cur.real32();
            if (v != null and n < 2) {
                uv[n] = std.math.clamp(v.?, 0.0, 1.0);
                n += 1;
            } else n = 3;
        }
        return if (n == 2) uv else null;
    }

    fn parseModsArray(cur: *cursor_mod.Cursor) !host_mod.Modifiers {
        var mods: host_mod.Modifiers = .{};
        if (!try cur.begin('[')) return mods;
        var arr = cursor_mod.Array{};
        var buf: [16]u8 = undefined;
        while (try cur.nextElement(&arr)) {
            _ = mods.applyName(try (try cur.text()).view(&buf));
        }
        return mods;
    }

    fn parseArgsArray(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor, out: *std.ArrayList([]u8)) !void {
        if (!try cur.begin('[')) return;
        var arr = cursor_mod.Array{};
        while (try cur.nextElement(&arr)) {
            if (out.items.len >= MAX_ACTION_ARGS) return error.TooManyArgs;
            if (try cur.optString()) |s| {
                errdefer allocator.free(s);
                try out.append(allocator, s);
            }
        }
    }

    const StepField = enum { action, target, ref, key, text, value, delta, mods, dx, dy, steps, from, move_to, args };

    fn parseStepField(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor, spec: *StepSpec, f: StepField) !void {
        switch (f) {
            .action => {
                const name = try cur.text();
                const view = try name.view(&spec.action_buf);
                // Specs are copied after parsing, so escaped names cannot stay in the inline buffer.
                if (name.raw.len != name.len) spec.decoded_action = try allocator.dupe(u8, view);
                spec.action = spec.decoded_action orelse view;
            },
            .target, .ref => {
                // A nullable target from a typed client is absent. It cannot clear a supplied alias.
                if (cur.rest.len > 0 and cur.rest[0] == 'n') return cur.skip();
                if (spec.target != null) return error.InvalidActionParam;
                spec.target = (try cur.optString()) orelse return error.InvalidActionParam;
            },
            .key => spec.key_name = try cur.optString(),
            .text => spec.text = try cur.optString(),
            .value => spec.value = try cur.optString(),
            .delta => spec.delta = try readClampedDelta(cur),
            .mods => spec.mods = try parseModsArray(cur),
            .dx => spec.dx = try readClampedDelta(cur),
            .dy => spec.dy = try readClampedDelta(cur),
            .steps => spec.steps = @max(1, (try cur.uint(u32, MAX_DRAG_STEPS)) orelse 1),
            .move_to => spec.move_to = try readUv(cur),
            .from => if (try readPair(cur, f32, spec.from_uv)) |uv| {
                spec.from_uv = uv;
            },
            .args => try parseArgsArray(allocator, cur, &spec.args),
        }
    }

    fn readClampedDelta(cur: *cursor_mod.Cursor) !f32 {
        const v = (try cur.real32()) orelse return error.InvalidActionParam;
        return std.math.clamp(v, -MAX_ACTION_DELTA, MAX_ACTION_DELTA);
    }

    fn parseStepObject(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor) !StepSpec {
        var spec: StepSpec = .{};
        errdefer spec.deinit(allocator);
        var obj = cursor_mod.Object{};
        defer obj.deinit(allocator);
        while (try cur.field(StepField, &obj)) |f| try parseStepField(allocator, cur, &spec, f);
        if (hasUnknownFields(&obj)) return error.UnknownField;
        return spec;
    }

    fn hasUnknownFields(obj: *const cursor_mod.Object) bool {
        return obj.extra.len != 0 or obj.extra.map.count() != 0;
    }

    fn markSeen(req: *CommandReq, field: anytype) void {
        req.seen |= @as(u64, 1) << @as(u6, @intCast(@backingInt(field)));
    }

    fn fieldAllowed(op: Op, field: anytype) bool {
        return switch (field) {
            .op => true,
            .png => op == .snapshot or op == .export_frame,
            .include_hidden => op == .snapshot or op == .act or op == .query,
            .probe, .probes => op == .snapshot,
            .include_snapshot => op == .act,
            .frames, .settle => op == .seek,
            .max_frames => op == .seek or op == .wait,
            .time_ms => op == .seek or op == .export_frame,
            .width, .height, .dpr => op == .resize or op == .export_frame,
            .role => op == .query or op == .assert,
            .id_prefix, .limit => op == .query,
            .visible, .occluded, .disabled, .focused => op == .query or op == .assert,
            .until => op == .wait,
            .exists, .label => op == .assert,
            .target, .ref => op == .act or op == .wait or op == .assert,
            .value => op == .act or op == .wait or op == .assert,
            .text => op == .act or op == .query,
            .x, .y => op == .explain,
            .min_contrast, .min_body_contrast, .max_clipped => op == .verify_paint,
            else => op == .act,
        };
    }

    fn rejectDisallowedFields(comptime ReqField: type, req: *const CommandReq, op: Op) error{UnknownField}!void {
        inline for (@typeInfo(ReqField).@"enum".field_names, @typeInfo(ReqField).@"enum".field_values) |name, value| {
            const bit = @as(u64, 1) << @as(u6, @intCast(value));
            if ((req.seen & bit) != 0 and !fieldAllowed(op, @field(ReqField, name))) return error.UnknownField;
        }
    }

    fn writeSnapshotObject(
        self: *AgentSession,
        backend: BackendHooks,
        png_path: ?[]const u8,
        include_hidden: bool,
        probes: []const [2]i32,
        sampled: ?[]const [4]u8,
        writer: *std.Io.Writer,
    ) !void {
        const vp = backend.viewport_info(backend.ctx);
        try writer.print(
            "{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}},\"settled\":{},\"draws\":{d},\"vram_bytes\":{d},\"focus\":",
            .{ self.clock.frame_index, self.timeMs(), vp.width, vp.height, vp.dpr, self.settled, vp.draws, vp.vram_bytes },
        );
        if (self.semantics.publicFocusId()) |fid| try std.json.Stringify.encodeJsonString(fid, .{}, writer) else try writer.writeAll("null");
        if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
        try self.writeCapabilitiesJson(backend, writer);
        if (png_path) |p| {
            try writer.writeAll(",\"png\":");
            try std.json.Stringify.encodeJsonString(p, .{}, writer);
        }
        if (probes.len > 0) try self.writeProbesJson(backend, probes, sampled, writer);
        try writer.writeAll(",\"nodes\":");
        try self.semantics.writeNodesJson(writer, include_hidden);
        try writer.writeByte('}');
    }

    fn writeCapabilitiesJson(self: *const AgentSession, backend: BackendHooks, writer: *std.Io.Writer) !void {
        try writer.print(
            ",\"capabilities\":{{\"events\":{},\"actions\":{},\"capture\":{},\"probe\":{},\"scroll_into_view\":{},\"explain\":{},\"verify_paint\":{}}}",
            .{
                self.app.on_event != null,
                self.app.on_action != null,
                backend.capture_png != null,
                backend.probe_pixel != null,
                self.app.scroll_into_view != null,
                backend.explain_pixel != null,
                backend.verify_paint != null or backend.verify_paint_with_options != null,
            },
        );
    }

    fn writeProbesJson(self: *AgentSession, backend: BackendHooks, probes: []const [2]i32, sampled: ?[]const [4]u8, writer: *std.Io.Writer) !void {
        if (sampled == null and backend.probe_pixel == null) return;
        try writer.writeAll(",\"probes\":[");
        for (probes, 0..) |pt, pi| {
            if (pi > 0) try writer.writeByte(',');
            const px = if (sampled) |pix| pix[pi] else backend.probe_pixel.?(backend.ctx, pt[0], pt[1], &self.semantics);
            try writer.print("[{d},{d},{d},{d}]", .{ px[0], px[1], px[2], px[3] });
        }
        try writer.writeByte(']');
    }

    fn checkPolicy(self: *const AgentSession, node: ?*const semantics_mod.ResolvedNode, act: *PolicyAction) bool {
        act.target_id = if (node) |n| n.id else "";
        act.role = if (node) |n| n.role else null;
        act.label = if (node) |n| n.label else "";
        return if (self.allow) |gate| gate(self.allow_ctx, act.*) else true;
    }

    fn policyFocus(self: *const AgentSession) ?*const semantics_mod.ResolvedNode {
        if (self.allow == null) return null;
        return self.semantics.find(self.semantics.focus_id orelse return null);
    }

    fn validateTarget(self: *const AgentSession, tid: []const u8, req: RequiredAction, allow_clipped: bool) TargetCheck {
        const node = switch (self.semantics.resolveTarget(tid)) {
            .found => |n| n,
            .not_found => return .{ .err = "target_not_found" },
            .ambiguous => return .{ .err = "target_ambiguous" },
        };
        if (!node.visible and !allow_clipped) return .{ .err = "target_clipped" };
        if (node.occluded) return .{ .err = "target_occluded" };
        if (node.disabled) return .{ .err = "target_disabled" };
        const supported = switch (req) {
            .none => true,
            .click => node.actions.click,
            .drag => node.actions.drag,
            .focus => node.actions.focus,
            .adjust => node.actions.adjust,
            .text => node.actions.text,
        };
        return if (supported) .{ .node = node } else .{ .err = "action_not_supported" };
    }

    /// Validates a step target. A fully clipped one is offered once to `scroll_into_view`: the policy
    /// sees it before anything scrolls, and after re-layout the query must still name a visible node
    /// with the same id. Callers check the policy again on the returned node.
    fn stepTarget(self: *AgentSession, backend: BackendHooks, act: *PolicyAction, tid: []const u8, req: RequiredAction) TargetCheck {
        const reveal = self.app.scroll_into_view;
        const node = switch (self.validateTarget(tid, req, reveal != null)) {
            .node => |n| n,
            .err => |e| return .{ .err = e },
        };
        if (node.visible) return .{ .node = node };
        if (!self.checkPolicy(node, act)) return .{ .err = "action_refused" };
        const id = self.allocator.dupe(u8, node.id) catch return .{ .err = "out_of_memory" };
        defer self.allocator.free(id);
        if (!reveal.?(self.app.ctx, node)) return .{ .err = "target_clipped" };
        self.renderCurrent(backend);
        if (self.semantics.truncated) return .{ .err = "semantic_tree_truncated" };
        const again = switch (self.validateTarget(tid, req, true)) {
            .node => |n| n,
            .err => |e| return .{ .err = e },
        };
        if (!std.mem.eql(u8, again.id, id)) return .{ .err = "target_not_found" };
        return if (again.visible) .{ .node = again } else .{ .err = "target_clipped" };
    }

    fn invokeSemanticAction(self: *AgentSession, backend: BackendHooks, cb: @typeInfo(@FieldType(AppCallbacks, "on_action")).optional.child, act: SemanticAction) StepOutcome {
        if (!self.hasTickBudget(1)) return .{ .err = "tick_budget_exceeded" };
        return switch (cb(self.app.ctx, act)) {
            .ok => {
                if (!self.stepTick(backend)) return .{ .err = "tick_budget_exceeded" };
                return .{ .ok = null };
            },
            .err => |msg| .{ .err = msg },
        };
    }

    fn executeStep(self: *AgentSession, backend: BackendHooks, step: *const StepSpec) StepOutcome {
        if (self.semantics.truncated) return .{ .err = "semantic_tree_truncated" };
        if (step.action.len == 0 and step.move_to != null) return self.execPointerAction(backend, .hover, step);
        const kind = std.meta.stringToEnum(BuiltinAction, step.action) orelse return self.execSemanticAction(backend, step, .none);
        return switch (kind) {
            inline .click, .drag, .wheel => |k| self.execPointerAction(backend, @field(PointerAction, @tagName(k)), step),
            .key => self.execKeyAction(backend, step),
            .text => self.execTextAction(backend, step),
            .focus => self.execSemanticAction(backend, step, .focus),
            .adjust => self.execSemanticAction(backend, step, .adjust),
        };
    }

    fn pointerAction(kind: PointerAction, step: *const StepSpec) PolicyAction {
        const offset = kind == .wheel or kind == .drag;
        return .{
            .delivery = .pointer,
            .action = step.action,
            .mods = step.mods,
            .from_uv = if (kind == .hover) step.move_to.? else step.from_uv,
            .dx = if (offset) step.dx else 0,
            .dy = if (offset) step.dy else 0,
            .drag_steps = if (kind == .drag) step.steps else 0,
        };
    }

    fn pointerTicksNeeded(kind: PointerAction, drag_steps: u32) u64 {
        return switch (kind) {
            .wheel, .hover => 1,
            .click => 2,
            .drag => @as(u64, drag_steps) + 1,
        };
    }

    fn execPointerAction(self: *AgentSession, backend: BackendHooks, kind: PointerAction, step: *const StepSpec) StepOutcome {
        // Hover never interrupts a press; clicks and drags only replace an earlier agent press.
        if (kind != .wheel and self.pointer_capture != .none and (kind == .hover or self.press_source != .agent)) return .{ .err = "pointer_busy" };
        const tid = step.target orelse return .{ .err = "missing_target" };
        const req: RequiredAction = switch (kind) {
            .click => .click,
            .drag => .drag,
            else => .none,
        };
        var act = pointerAction(kind, step);
        if (!self.hasTickBudget(pointerTicksNeeded(kind, act.drag_steps))) return .{ .err = "tick_budget_exceeded" };
        const node = switch (self.stepTarget(backend, &act, tid, req)) {
            .node => |n| n,
            .err => |e| return .{ .err = e },
        };
        if (!self.checkPolicy(node, &act)) return .{ .err = "action_refused" };

        const hit_box = node.visible_bounds;
        const start_x = hit_box.x + hit_box.w * act.from_uv[0];
        const start_y = hit_box.y + hit_box.h * act.from_uv[1];
        if (!self.pointerPathAllowed(node, act, start_x, start_y))
            return .{ .err = "action_refused" };
        const allow_viewport = node.role.isViewport();
        if (allow_viewport) {
            const cid = self.semantics.clayIdForNode(node);
            const ok = if (cid != 0) self.semantics.canRouteToViewportTarget(self.layout_ctx, cid, start_x, start_y) else self.semantics.canRouteToViewport(start_x, start_y);
            if (!ok) return .{ .err = "target_occluded" };
        }
        if (kind == .wheel or kind == .hover) {
            const delta = if (kind == .wheel) [2]f32{ act.dx, act.dy } else [2]f32{ start_x - self.last_pointer_pos[0], start_y - self.last_pointer_pos[1] };
            self.dispatchPointerWithPolicy(.{ .backend = backend }, .agent, if (kind == .wheel) .wheel else .pointer_move, start_x, start_y, delta, 0, act.mods, allow_viewport);
            if (!self.stepTick(backend)) return .{ .err = "tick_budget_exceeded" };
            return .{ .ok = .{ start_x, start_y } };
        }
        if (!self.runClickOrDrag(backend, start_x, start_y, act, allow_viewport)) return .{ .err = "tick_budget_exceeded" };
        return .{ .ok = .{ start_x, start_y } };
    }

    /// Check the gesture against the current semantic layout before the first host event.
    fn pointerPathAllowed(self: *const AgentSession, named: *const semantics_mod.ResolvedNode, action: PolicyAction, x: f32, y: f32) bool {
        const steps = action.drag_steps;
        if (self.allow == null) return true;
        var act = action;
        var previous: ?*const semantics_mod.ResolvedNode = named;
        for (0..steps + 1) |i| {
            const fraction = if (steps == 0) 0 else @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(steps));
            const hit = self.semantics.hitTest(x + act.dx * fraction, y + act.dy * fraction);
            if (hit) |node| {
                if (node.privacy == .hidden) return false;
                if (node != named and node != previous and !self.checkPolicy(node, &act)) return false;
            }
            previous = hit;
        }
        return true;
    }

    fn runClickOrDrag(self: *AgentSession, backend: BackendHooks, x: f32, y: f32, act: PolicyAction, allow_vp: bool) bool {
        const route: InputRoute = .{ .backend = backend };
        self.releaseActivePointer(route);
        self.dispatchPointerWithPolicy(route, .agent, .pointer_move, x, y, .{ 0, 0 }, 0, act.mods, allow_vp);
        self.dispatchPointerWithPolicy(route, .agent, .pointer_down, x, y, .{ 0, 0 }, 0, act.mods, allow_vp);
        if (act.drag_steps != 0) {
            const fsteps: f32 = @floatFromInt(act.drag_steps);
            for (1..act.drag_steps + 1) |si| {
                const frac = @as(f32, @floatFromInt(si)) / fsteps;
                self.dispatchPointerWithPolicy(route, .agent, .pointer_move, x + act.dx * frac, y + act.dy * frac, .{ act.dx / fsteps, act.dy / fsteps }, 0, act.mods, allow_vp);
                if (!self.stepTick(backend)) {
                    self.releaseActivePointer(route);
                    return false;
                }
            }
        } else if (!self.stepTick(backend)) {
            self.releaseActivePointer(route);
            return false;
        }
        const ex = x + act.dx;
        const ey = y + act.dy;
        self.dispatchPointerWithPolicy(route, .agent, .pointer_up, ex, ey, .{ 0, 0 }, 0, act.mods, allow_vp);
        return self.stepTick(backend);
    }

    fn execKeyAction(self: *AgentSession, backend: BackendHooks, step: *const StepSpec) StepOutcome {
        const kname = step.key_name orelse return .{ .err = "missing_key" };
        if (step.target != null) return .{ .err = "targeted_key_unsupported" };
        const chord = host_mod.KeyShortcut.parse(kname);
        if (self.strict_delivery and chord.key == .unknown) return .{ .err = "unknown_key" };
        if (self.strict_delivery and self.app.on_event == null) return .{ .err = "events_unsupported" };
        var act: PolicyAction = .{ .delivery = .focused_event, .action = step.action, .value = kname, .key = chord.key, .mods = host_mod.Modifiers.merge(chord.mods, step.mods) };
        if (!self.checkPolicy(self.policyFocus(), &act)) return .{ .err = "action_refused" };
        if (!self.hasTickBudget(1)) return .{ .err = "tick_budget_exceeded" };
        if (self.app.on_event) |cb| {
            cb(self.app.ctx, .{ .key_down = .{ .key = act.key.?, .repeat = false, .mods = act.mods, .source = .agent } });
            cb(self.app.ctx, .{ .key_up = .{ .key = act.key.?, .mods = act.mods, .source = .agent } });
        }
        if (!self.stepTick(backend)) return .{ .err = "tick_budget_exceeded" };
        return .{ .ok = null };
    }

    fn execTextAction(self: *AgentSession, backend: BackendHooks, step: *const StepSpec) StepOutcome {
        if (step.target != null) return self.execSemanticAction(backend, step, .text);
        if (self.strict_delivery and self.app.on_event == null) return .{ .err = "events_unsupported" };
        var act: PolicyAction = .{ .delivery = .focused_event, .action = step.action, .value = step.text orelse step.value orelse return .{ .err = "missing_text" } };
        if (!self.checkPolicy(self.policyFocus(), &act)) return .{ .err = "action_refused" };
        if (!self.hasTickBudget(1)) return .{ .err = "tick_budget_exceeded" };
        if (self.app.on_event) |cb| cb(self.app.ctx, .{ .text_input = .{ .text = act.value.?, .source = .agent } });
        if (!self.stepTick(backend)) return .{ .err = "tick_budget_exceeded" };
        return .{ .ok = null };
    }

    fn semanticActionValue(step: *const StepSpec, req: RequiredAction) ?[]const u8 {
        return switch (req) {
            .text, .none => step.text orelse step.value,
            else => step.value,
        };
    }

    fn execSemanticAction(self: *AgentSession, backend: BackendHooks, step: *const StepSpec, req: RequiredAction) StepOutcome {
        if (step.action.len == 0) return .{ .err = "unknown_action" };
        if (req != .none and step.target == null) return .{ .err = "missing_target" };
        const cb = self.app.on_action orelse return .{ .err = if (req == .none) "unknown_action" else "action_not_handled" };
        if (!self.hasTickBudget(1)) return .{ .err = "tick_budget_exceeded" };
        const val = if (req == .none) (step.value orelse step.text) else semanticActionValue(step, req);
        if (req == .text and val == null) return .{ .err = "missing_text" };
        var act: PolicyAction = .{
            .delivery = .semantic,
            .action = step.action,
            .value = val,
            .delta = if (req == .text) null else step.delta,
            .args = step.args.items,
        };
        const node = if (step.target) |tid| switch (self.stepTarget(backend, &act, tid, req)) {
            .node => |n| n,
            .err => |e| return .{ .err = e },
        } else null;
        // Global callbacks receive an empty target, but may operate on the app's focus.
        // Authorize both contexts, keeping focus-based gates effective.
        if (node == null) if (self.policyFocus()) |focus| {
            if (!self.checkPolicy(focus, &act)) return .{ .err = "action_refused" };
        };
        if (!self.checkPolicy(node, &act)) return .{ .err = "action_refused" };
        return self.invokeSemanticAction(backend, cb, .{
            .target = act.target_id,
            .action = act.action,
            .value = act.value,
            .delta = act.delta,
            .args = act.args,
        });
    }

    /// Dispatches a raw-coordinate pointer or wheel event, routing to `backend.route_viewport_input`
    /// only when no active modal barrier or overlying non-viewport semantic node blocks `(x, y)`
    /// (and keeping press/drag capture consistent from `pointer_down` through `pointer_up`).
    pub fn dispatchPointer(
        self: *AgentSession,
        backend: BackendHooks,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        x: f32,
        y: f32,
        delta: [2]f32,
        button: u8,
        mods: host_mod.Modifiers,
    ) void {
        self.dispatchPointerWithPolicy(.{ .backend = backend }, .agent, kind, x, y, delta, button, mods, null);
    }

    fn releaseActivePointer(self: *AgentSession, route: InputRoute) void {
        const held = self.pointer_capture.heldButtons();
        var it = held.iterator(.{});
        while (it.next()) |btn_idx| {
            self.dispatchPointerWithPolicy(route, self.press_source, .pointer_up, self.last_pointer_pos[0], self.last_pointer_pos[1], .{ 0, 0 }, @intCast(btn_idx), .{}, null);
        }
        self.pointer_capture = .none;
    }

    /// Inject a trusted logical-coordinate host event without advancing simulation. Source comes
    /// from the event. Viewport capture lasts until all buttons are up. Other events reach on_event.
    pub fn injectEvent(self: *AgentSession, route: InputRoute, event: host_mod.Event) void {
        switch (event) {
            inline .pointer_down, .pointer_up => |p| self.dispatchPointerWithPolicy(route, p.source, if (event == .pointer_down) .pointer_down else .pointer_up, p.x, p.y, .{ 0, 0 }, @backingInt(p.button), p.mods, null),
            .pointer_move => |p| self.dispatchPointerWithPolicy(route, p.source, .pointer_move, p.x, p.y, .{ p.dx, p.dy }, 0, .{}, null),
            .wheel => |p| self.dispatchPointerWithPolicy(route, p.source, .wheel, p.x, p.y, .{ p.dx, p.dy }, 0, p.mods, null),
            else => {
                if (self.app.on_event) |cb| cb(self.app.ctx, event);
                if (event == .window_focus and !event.window_focus.focused) self.releaseActivePointer(route);
            },
        }
    }

    const ViewportRouteDecision = struct { try_viewport: bool, owned_by_viewport: bool, started_capture: bool };

    fn updateCapture(
        self: *AgentSession,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        button: u8,
        default_allow: bool,
    ) ViewportRouteDecision {
        switch (kind) {
            .wheel => return .{ .try_viewport = default_allow, .owned_by_viewport = false, .started_capture = false },
            .pointer_move => return switch (self.pointer_capture) {
                .viewport => .{ .try_viewport = true, .owned_by_viewport = true, .started_capture = false },
                .app => .{ .try_viewport = false, .owned_by_viewport = false, .started_capture = false },
                .none => .{ .try_viewport = default_allow, .owned_by_viewport = false, .started_capture = false },
            },
            .pointer_down => {
                if (self.pointer_capture != .none) {
                    self.pointer_capture.setButton(button);
                    const vp_owned = self.pointer_capture == .viewport;
                    return .{ .try_viewport = vp_owned, .owned_by_viewport = vp_owned, .started_capture = false };
                }
                var set: ButtonSet = .empty;
                set.set(button);
                self.pointer_capture = if (default_allow) .{ .viewport = set } else .{ .app = set };
                return .{ .try_viewport = default_allow, .owned_by_viewport = false, .started_capture = true };
            },
            .pointer_up => {
                const prev_tag = std.meta.activeTag(self.pointer_capture);
                self.pointer_capture.unsetButton(button);
                return switch (prev_tag) {
                    .viewport => .{ .try_viewport = true, .owned_by_viewport = true, .started_capture = false },
                    .app => .{ .try_viewport = false, .owned_by_viewport = false, .started_capture = false },
                    .none => .{ .try_viewport = default_allow, .owned_by_viewport = false, .started_capture = false },
                };
            },
        }
    }

    fn routeToViewport(self: *AgentSession, route: InputRoute, source: host_mod.InputSource, kind: @FieldType(viewport_mod.ViewportInput, "kind"), x: f32, y: f32, delta: [2]f32, button: u8, mods: host_mod.Modifiers) bool {
        return switch (route) {
            .renderer => |r| r.routeViewportInputCheckedWithSource(self.layout_ctx, &self.semantics, kind, x, y, delta, button, @backingInt(mods), source),
            .backend => |b| if (b.route_viewport_input) |cb| cb(b.ctx, kind, x, y, delta, button, @backingInt(mods), source) else false,
        };
    }

    fn dispatchPointerWithPolicy(
        self: *AgentSession,
        route: InputRoute,
        source: host_mod.InputSource,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        x: f32,
        y: f32,
        delta: [2]f32,
        button: u8,
        mods: host_mod.Modifiers,
        allow_viewport_override: ?bool,
    ) void {
        // A press belongs to the source that started it until every button is up.
        if (kind != .wheel and self.pointer_capture != .none and self.press_source != source) return;
        if (kind != .wheel) self.last_pointer_pos = .{ x, y };
        if (kind == .pointer_down and self.pointer_capture == .none) self.press_source = source;
        const default_allow = allow_viewport_override orelse (!self.semantics.truncated and switch (route) {
            .renderer => true, // `routeViewportInputChecked` gates occlusion per viewport
            .backend => |b| b.viewport_input_gated or self.semantics.canRouteToViewport(x, y),
        });
        const decision = self.updateCapture(kind, button, default_allow);

        if (kind != .wheel) {
            const down = kind == .pointer_down or self.pointer_capture.anyHeld() or (kind == .pointer_move and button != 0);
            self.layout_ctx.setPointerState(x, y, down);
        }
        if (decision.try_viewport) {
            if (self.routeToViewport(route, source, kind, x, y, delta, button, mods)) return;
            if (decision.owned_by_viewport) return;
            if (decision.started_capture) switch (self.pointer_capture) {
                .viewport => |set| self.pointer_capture = .{ .app = set },
                else => {},
            };
        }
        const cb = self.app.on_event orelse return;
        const btn: host_mod.MouseButton = @fromBackingInt(@min(button, @backingInt(host_mod.MouseButton.x2)));
        cb(self.app.ctx, switch (kind) {
            .pointer_move => .{ .pointer_move = .{ .x = x, .y = y, .dx = delta[0], .dy = delta[1], .source = source } },
            .pointer_down => .{ .pointer_down = .{ .x = x, .y = y, .button = btn, .mods = mods, .source = source } },
            .pointer_up => .{ .pointer_up = .{ .x = x, .y = y, .button = btn, .mods = mods, .source = source } },
            .wheel => .{ .wheel = .{ .x = x, .y = y, .dx = delta[0], .dy = delta[1], .mods = mods, .source = source } },
        });
    }

    fn restoreExportState(self: *AgentSession, backend: BackendHooks, prev: ViewportInfo, prev_frame: u64, prev_offset: f64, sought_time: bool) !void {
        self.clock.seekFrame(prev_frame);
        self.time_offset_secs = prev_offset;
        const cur = backend.viewport_info(backend.ctx);
        const resized_back = cur.width != prev.width or cur.height != prev.height or cur.dpr != prev.dpr;
        if (resized_back) try backend.resize(backend.ctx, prev.width, prev.height, prev.dpr);
        if (resized_back or sought_time) self.renderCurrent(backend);
    }

    fn parseCommandReq(self: *AgentSession, cur: *cursor_mod.Cursor, default_dpr: f32) !CommandReq {
        const ReqField = enum {
            op,
            png,
            include_hidden,
            include_snapshot,
            probe,
            probes,
            action,
            target,
            ref,
            key,
            text,
            value,
            delta,
            mods,
            args,
            frames,
            time_ms,
            settle,
            max_frames,
            width,
            height,
            dpr,
            dx,
            dy,
            steps,
            from,
            move_to,
            role,
            id_prefix,
            visible,
            occluded,
            disabled,
            focused,
            limit,
            until,
            exists,
            label,
            x,
            y,
            min_contrast,
            min_body_contrast,
            max_clipped,
        };
        var req = CommandReq{ .dpr = default_dpr };
        errdefer req.deinit(self.allocator);
        var obj = cursor_mod.Object{};
        defer obj.deinit(self.allocator);

        while (try cur.field(ReqField, &obj)) |f| {
            markSeen(&req, f);
            try self.parseReqField(cur, &req, f);
        }
        if (hasUnknownFields(&obj)) return error.UnknownField;
        const probe_bit = @as(u64, 1) << @backingInt(ReqField.probe);
        const probes_bit = @as(u64, 1) << @backingInt(ReqField.probes);
        if ((req.seen & probe_bit) != 0 and (req.seen & probes_bit) != 0) return error.DuplicateField;
        if (req.op) |op| try rejectDisallowedFields(ReqField, &req, op);
        return req;
    }

    fn parseReqField(self: *AgentSession, cur: *cursor_mod.Cursor, req: *CommandReq, f: anytype) !void {
        switch (f) {
            .op => {
                var buf: [32]u8 = undefined;
                const name = try cur.text();
                req.op = std.meta.stringToEnum(Op, name.view(&buf) catch "");
            },
            .png => req.png_path = try cur.optString(),
            .include_hidden => req.include_hidden = (try cur.boolean()) orelse false,
            .include_snapshot => req.include_snapshot = (try cur.boolean()) orelse false,
            .probe, .probes => try self.parseProbesArray(cur, &req.probes),
            .frames => req.frames = try cur.uint(u64, MAX_SEEK_FRAMES),
            .time_ms => req.time_ms = try cur.real(),
            .settle => req.do_settle = (try cur.boolean()) orelse false,
            .max_frames => {
                req.max_frames = (try cur.uint(u64, MAX_SETTLE_FRAMES)) orelse 180;
                req.has_max_frames = true;
            },
            .width => req.width = try cur.signed(i32),
            .height => req.height = try cur.signed(i32),
            .dpr => req.dpr = (try cur.real32()) orelse return error.InvalidDimensions,
            .steps => try self.parseStepsField(cur, req),
            .role => req.role = try cur.optString(),
            .id_prefix => req.id_prefix = try cur.optString(),
            .visible => req.visible = try cur.boolean(),
            .occluded => req.occluded = try cur.boolean(),
            .disabled => req.disabled = try cur.boolean(),
            .focused => req.focused = try cur.boolean(),
            .limit => req.limit = (try cur.uint(u32, 256)) orelse 20,
            .until => {
                var buf: [16]u8 = undefined;
                const name = try cur.text();
                req.until = std.meta.stringToEnum(WaitUntil, name.view(&buf) catch "");
            },
            .exists => req.exists = try cur.boolean(),
            .label => req.label = try cur.optString(),
            .x => req.x = try cur.signed(i32),
            .y => req.y = try cur.signed(i32),
            .min_contrast => req.verify_paint.min_contrast = try readBoundedFloat(cur, 1.0, 21.0),
            .min_body_contrast => req.verify_paint.min_body_contrast = try readBoundedFloat(cur, 1.0, 21.0),
            .max_clipped => req.verify_paint.max_clipped = try readBoundedFloat(cur, 0.0, 1.0),
            inline .action, .target, .ref, .key, .text, .value, .delta, .mods, .args, .dx, .dy, .from, .move_to => |sf| {
                try parseStepField(self.allocator, cur, &req.single, @field(StepField, @tagName(sf)));
            },
        }
    }

    fn readBoundedFloat(cur: *cursor_mod.Cursor, min_val: f32, max_val: f32) !f32 {
        const v = (try cur.real32()) orelse return error.InvalidPaintParam;
        if (!std.math.isFinite(v) or v < min_val or v > max_val) return error.InvalidPaintParam;
        return v;
    }

    fn parseProbesArray(self: *AgentSession, cur: *cursor_mod.Cursor, out: *std.ArrayList([2]i32)) !void {
        if (!try cur.begin('[')) return;
        var arr = cursor_mod.Array{};
        while (try cur.nextElement(&arr)) {
            const pt = (try readPair(cur, i32, .{ 0, 0 })) orelse continue;
            if (out.items.len >= MAX_PROBES_PER_SNAPSHOT) return error.TooManyProbes;
            try out.append(self.allocator, pt);
        }
    }

    fn parseStepsField(self: *AgentSession, cur: *cursor_mod.Cursor, req: *CommandReq) !void {
        // `"steps"` is overloaded: integer for drag steps, array for multi-step batched `act`.
        if (cur.rest.len > 0 and cur.rest[0] == '[') {
            _ = try cur.begin('[');
            req.has_batch = true;
            var arr = cursor_mod.Array{};
            while (try cur.nextElement(&arr)) {
                if (req.batch.items.len >= MAX_BATCH_STEPS) return error.TooManySteps;
                if (!try cur.begin('{')) return error.InvalidActionParam;
                var spec = try parseStepObject(self.allocator, cur);
                errdefer spec.deinit(self.allocator);
                try req.batch.append(self.allocator, spec);
            }
        } else {
            req.single.steps = @max(1, (try cur.uint(u32, MAX_DRAG_STEPS)) orelse 1);
        }
    }

    /// Executes a single NDJSON request line (`snapshot`, `act`, `seek`, `resize`, `export_frame`, `query`, `wait`, `assert`, `explain`, `verify_paint`)
    /// and writes the single-line JSON response to `writer`.
    pub fn handleCommandJson(self: *AgentSession, backend: BackendHooks, line: []const u8, writer: *std.Io.Writer) !void {
        var cur = cursor_mod.Cursor{ .a = self.allocator, .rest = line };
        cur.space();
        if (!try cur.begin('{')) return writeErr(writer, "invalid_json");
        var req = self.parseCommandReq(&cur, backend.viewport_info(backend.ctx).dpr) catch |err| switch (err) {
            error.UnknownField => return writeErr(writer, "unknown_field"),
            error.DuplicateField => return writeErr(writer, "duplicate_field"),
            error.InvalidPaintParam => return writeErr(writer, "invalid_paint_param"),
            else => return err,
        };
        defer req.deinit(self.allocator);

        cur.finish() catch return writeErr(writer, "invalid_json");
        const op = req.op orelse return writeErr(writer, "unknown_op");
        switch (op) {
            .snapshot => try self.execSnapshot(backend, &req, writer),
            .seek => try self.execSeek(backend, &req, writer),
            .resize => try self.execResize(backend, &req, writer),
            .export_frame => try self.execExportFrame(backend, &req, writer),
            .act => try self.execAct(backend, &req, writer),
            .query => try self.execQuery(backend, &req, writer),
            .wait => try self.execWait(backend, &req, writer),
            .assert => try self.execAssert(backend, &req, writer),
            .explain => try self.execExplain(backend, &req, writer),
            .verify_paint => try self.execVerifyPaint(backend, &req, writer),
        }
    }

    fn execExplain(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        const x = req.x orelse return writeErr(writer, "missing_pixel");
        const y = req.y orelse return writeErr(writer, "missing_pixel");
        const hook = backend.explain_pixel orelse return writeErr(writer, "explain_unsupported");
        self.ensureObserved(backend);
        if (self.semantics.truncated) return writeErr(writer, "semantic_tree_truncated");
        var payload: std.Io.Writer.Allocating = .init(self.allocator);
        defer payload.deinit();
        hook(backend.ctx, x, y, &self.semantics, &payload.writer) catch |err| return writeErr(writer, @errorName(err));
        try writer.print("{{\"ok\":true,\"x\":{d},\"y\":{d},\"explain\":{s}}}\n", .{ x, y, payload.written() });
    }

    fn execVerifyPaint(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        if (backend.verify_paint_with_options == null and backend.verify_paint == null) {
            return writeErr(writer, "verify_paint_unsupported");
        }
        if (backend.verify_paint_with_options == null and req.verify_paint.hasOverrides()) {
            return writeErr(writer, "verify_paint_options_unsupported");
        }
        self.ensureObserved(backend);
        if (self.semantics.truncated) return writeErr(writer, "semantic_tree_truncated");
        var payload: std.Io.Writer.Allocating = .init(self.allocator);
        defer payload.deinit();
        const use_opts = req.verify_paint.hasOverrides() or backend.verify_paint == null;
        const res = if (use_opts)
            backend.verify_paint_with_options.?(backend.ctx, &self.semantics, req.verify_paint, &payload.writer)
        else
            backend.verify_paint.?(backend.ctx, &self.semantics, &payload.writer);
        res catch |err| return writeErr(writer, @errorName(err));
        try writer.print("{{\"ok\":true,\"paint\":{s}}}\n", .{payload.written()});
    }

    fn execSnapshot(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        if (self.clock.frame_index == 0) self.stepOne(backend);
        if (self.semantics.truncated and (req.png_path != null or req.probes.items.len > 0)) {
            return writeErr(writer, "semantic_tree_truncated");
        }
        var sampled_buf: [MAX_PROBES_PER_SNAPSHOT][4]u8 = undefined;
        var sampled: ?[]const [4]u8 = null;
        if (req.png_path) |p| {
            if (!try self.captureSnapshotPng(backend, p, req.probes.items, &sampled_buf, &sampled, writer)) return;
        }
        try self.writeSnapshotObject(backend, req.png_path, req.include_hidden, req.probes.items, sampled, writer);
        try writer.writeByte('\n');
    }

    fn captureSnapshotPng(
        self: *AgentSession,
        backend: BackendHooks,
        path: []const u8,
        probes: []const [2]i32,
        sampled_buf: *[MAX_PROBES_PER_SNAPSHOT][4]u8,
        sampled: *?[]const [4]u8,
        writer: *std.Io.Writer,
    ) !bool {
        if (probes.len > 0) {
            if (backend.capture_png_and_probe) |both| {
                try both(backend.ctx, path, probes, sampled_buf[0..probes.len], &self.semantics);
                sampled.* = sampled_buf[0..probes.len];
                return true;
            }
        }
        const cap = backend.capture_png orelse {
            try writeErr(writer, "capture_unsupported");
            return false;
        };
        try cap(backend.ctx, path, &self.semantics);
        return true;
    }

    fn execSeek(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        self.beginTickBudget();
        defer self.endTickBudget();
        var steps_taken: u64 = 0;
        if (req.time_ms) |ms| {
            if (!self.consumeTick()) return writeErr(writer, "tick_budget_exceeded");
            self.seekTimeMs(backend, ms);
            steps_taken = 1;
            if (req.do_settle) steps_taken += try self.settleBudgeted(backend, req.max_frames, false, writer) orelse return;
        } else {
            if (req.frames) |n| {
                if (!self.hasTickBudget(n)) return writeErr(writer, "tick_budget_exceeded");
                var i: u64 = 0;
                while (i < n) : (i += 1) {
                    if (!self.stepTick(backend)) return writeErr(writer, "tick_budget_exceeded");
                }
                steps_taken = n;
            }
            if (req.do_settle) steps_taken += try self.settleBudgeted(backend, req.max_frames, true, writer) orelse return;
        }
        try writer.print("{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"settled\":{},\"steps_taken\":{d}", .{ self.clock.frame_index, self.timeMs(), self.settled, steps_taken });
        if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
        try writer.writeAll("}\n");
    }

    fn settleBudgeted(self: *AgentSession, backend: BackendHooks, max_frames: u64, comptime sync_live: bool, writer: *std.Io.Writer) !?u64 {
        var steps: u64 = 0;
        while (steps < max_frames) {
            if (!self.consumeTick()) {
                try writeErr(writer, "tick_budget_exceeded");
                return null;
            }
            if (sync_live) self.stepOne(backend) else self.stepOneUnsynced(backend);
            steps += 1;
            if (self.settled) break;
        }
        return steps;
    }

    fn execResize(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        const nw = req.width orelse return writeErr(writer, "missing_dimensions");
        const nh = req.height orelse return writeErr(writer, "missing_dimensions");
        try backend.resize(backend.ctx, nw, nh, req.dpr);
        self.stepOne(backend);
        const vp = backend.viewport_info(backend.ctx);
        try writer.print("{{\"ok\":true,\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}}", .{ vp.width, vp.height, vp.dpr });
        if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
        try writer.writeAll("}\n");
    }

    fn execExportFrame(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        const p = req.png_path orelse return writeErr(writer, "missing_png_path");
        const cap = backend.capture_png orelse return writeErr(writer, "capture_unsupported");
        if ((req.width != null) != (req.height != null)) return writeErr(writer, "missing_dimensions");
        if (req.time_ms == null) self.syncFromLiveClock();

        const prev_vp = backend.viewport_info(backend.ctx);
        const prev_frame = self.clock.frame_index;
        const prev_offset = self.time_offset_secs;
        const start_ns = tmp_name.monotonicNs();
        var restored = false;
        errdefer if (!restored) self.restoreExportState(backend, prev_vp, prev_frame, prev_offset, req.time_ms != null) catch {};
        self.exporting = true;
        defer self.exporting = false;

        if (req.width != null or req.dpr != prev_vp.dpr) {
            try backend.resize(backend.ctx, req.width orelse prev_vp.width, req.height orelse prev_vp.height, req.dpr);
        }
        if (req.time_ms) |ms| self.seekTimeMs(backend, ms) else self.stepOne(backend);

        const exported_frame = self.clock.frame_index;
        if (self.semantics.truncated) {
            restored = true;
            try self.restoreExportState(backend, prev_vp, prev_frame, prev_offset, req.time_ms != null);
            return writeErr(writer, "semantic_tree_truncated");
        }
        try cap(backend.ctx, p, &self.semantics);
        const render_ms = loop_mod.FrameTelemetry.nsToMs(tmp_name.monotonicNs() -| start_ns);
        restored = true;
        try self.restoreExportState(backend, prev_vp, prev_frame, prev_offset, req.time_ms != null);

        try writer.print("{{\"ok\":true,\"frame\":{d},\"png\":", .{exported_frame});
        try std.json.Stringify.encodeJsonString(p, .{}, writer);
        try writer.print(",\"render_ms\":{d:.2}}}\n", .{render_ms});
    }

    const ActSummary = struct {
        failed_code: ?[]const u8 = null,
        failed_step: ?usize = null,
        last_hit: ?[2]f32 = null,
        steps_executed: usize = 0,
    };

    fn execAct(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        self.beginTickBudget();
        defer self.endTickBudget();
        if (self.clock.frame_index == 0 and !self.stepTick(backend)) return writeErr(writer, "tick_budget_exceeded");
        var diff = try SemanticDiff.capture(self.allocator, &self.semantics);
        defer diff.deinit();

        const summary = if (req.has_batch) self.runBatchAct(backend, req.batch.items) else self.runSingleAct(backend, &req.single);
        try self.writeActResponse(backend, req, &diff, summary, writer);
    }

    fn runBatchAct(self: *AgentSession, backend: BackendHooks, steps: []const StepSpec) ActSummary {
        var res = ActSummary{};
        if (steps.len == 0) return res;
        if (self.app.on_batch_begin) |begin_fn| begin_fn(self.app.ctx, .{ .step_count = steps.len, .source = .agent });
        defer if (self.app.on_batch_end) |end_fn| end_fn(self.app.ctx, .{
            .step_count = steps.len,
            .steps_executed = res.steps_executed,
            .ok = res.failed_code == null,
            .failed_step = res.failed_step,
            .error_code = res.failed_code,
            .source = .agent,
        });
        for (steps, 0..) |*st, idx| {
            switch (self.executeStep(backend, st)) {
                .ok => |hp| {
                    if (hp) |p| res.last_hit = p;
                    res.steps_executed += 1;
                },
                .err => |ec| {
                    res.failed_code = ec;
                    res.failed_step = idx;
                    break;
                },
            }
        }
        return res;
    }

    fn runSingleAct(self: *AgentSession, backend: BackendHooks, step: *const StepSpec) ActSummary {
        return switch (self.executeStep(backend, step)) {
            .ok => |hp| .{ .last_hit = hp, .steps_executed = 1 },
            .err => |ec| .{ .failed_code = ec },
        };
    }

    fn writeActResponse(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, diff: *const SemanticDiff, s: ActSummary, writer: *std.Io.Writer) !void {
        if (s.failed_code) |ec| {
            try writer.writeAll("{\"ok\":false,\"error\":");
            try writeErrorCode(writer, ec);
            if (s.failed_step) |idx| try writer.print(",\"failed_step\":{d}", .{idx});
            try writer.print(",\"steps_executed\":{d},\"frame\":{d},\"settled\":{}", .{ s.steps_executed, self.clock.frame_index, self.settled });
        } else {
            try writer.print("{{\"ok\":true,\"frame\":{d}", .{self.clock.frame_index});
            if (s.last_hit) |hp| try writer.print(",\"hit_pos\":[{d:.1},{d:.1}]", .{ hp[0], hp[1] });
            if (req.has_batch) try writer.print(",\"steps_executed\":{d}", .{s.steps_executed});
            try writer.print(",\"settled\":{}", .{self.settled});
        }
        if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
        try writer.writeAll(",\"changes\":");
        try diff.writeChangesJson(&self.semantics, writer);
        if (req.include_snapshot) {
            try writer.writeAll(",\"snapshot\":");
            try self.writeSnapshotObject(backend, null, req.include_hidden, &.{}, null, writer);
        }
        try writer.writeAll("}\n");
    }

    fn ensureObserved(self: *AgentSession, backend: BackendHooks) void {
        if (!self.observed) self.renderCurrent(backend);
    }

    fn queryNodeVisible(n: semantics_mod.ResolvedNode, include_hidden: bool, explicit_visible: ?bool) bool {
        if (n.privacy == .hidden) return false;
        if (explicit_visible == false) return true;
        return include_hidden or n.visible;
    }

    fn queryNodeMatches(req: *const CommandReq, n: semantics_mod.ResolvedNode) bool {
        if (!queryNodeVisible(n, req.include_hidden, req.visible)) return false;
        if (req.role) |role| if (!std.mem.eql(u8, n.role.name(), role)) return false;
        if (req.id_prefix) |prefix| if (!std.mem.startsWith(u8, n.id, prefix)) return false;
        if (req.visible) |v| if (n.visible != v) return false;
        if (req.occluded) |v| if (n.occluded != v) return false;
        if (req.disabled) |v| if (n.disabled != v) return false;
        if (req.focused) |v| if (n.focused != v) return false;
        if (req.single.text) |text| {
            const val = publicValue(n);
            if (std.mem.find(u8, n.id, text) == null and std.mem.find(u8, n.label, text) == null and std.mem.find(u8, val, text) == null) return false;
        }
        return true;
    }

    fn queryParentId(self: *const AgentSession, n: semantics_mod.ResolvedNode) ?[]const u8 {
        var parent = n.parent_id orelse return null;
        for (0..64) |_| {
            var hidden: ?*const semantics_mod.ResolvedNode = null;
            for (self.semantics.nodes.items) |*candidate| {
                if (!std.mem.eql(u8, candidate.id, parent)) continue;
                if (candidate.privacy != .hidden) return parent;
                if (hidden == null) hidden = candidate;
            }
            const ancestor = hidden orelse return parent;
            parent = ancestor.parent_id orelse return null;
        }
        return null;
    }

    fn writeQueryNodeJson(self: *const AgentSession, writer: *std.Io.Writer, n: semantics_mod.ResolvedNode) !void {
        try writer.writeAll("{\"id\":");
        try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
        try writer.print(",\"role\":\"{s}\",\"label\":", .{n.role.name()});
        try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
        try writer.writeAll(",\"value\":");
        try std.json.Stringify.encodeJsonString(publicValue(n), .{}, writer);
        try writer.print(
            ",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible_bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible\":{},\"clipped\":{},\"occluded\":{},\"focused\":{},\"disabled\":{}",
            .{ n.bounds.x, n.bounds.y, n.bounds.w, n.bounds.h, n.visible_bounds.x, n.visible_bounds.y, n.visible_bounds.w, n.visible_bounds.h, n.visible, n.clipped, n.occluded, n.focused, n.disabled },
        );
        if (n.modal) try writer.writeAll(",\"modal\":true");
        if (n.privacy == .secret) try writer.writeAll(",\"privacy\":\"secret\"");
        try writer.writeAll(",\"actions\":[");
        var afirst = true;
        inline for (.{ "click", "adjust", "drag", "focus", "text" }) |act| {
            if (@field(n.actions, act)) {
                if (!afirst) try writer.writeByte(',');
                afirst = false;
                try writer.writeAll("\"" ++ act ++ "\"");
            }
        }
        try writer.writeByte(']');
        if (n.privacy != .secret) {
            if (self.queryParentId(n)) |parent| {
                try writer.writeAll(",\"parent_id\":");
                try std.json.Stringify.encodeJsonString(parent, .{}, writer);
            }
            inline for (.{ "value_min", "value_max", "value_now" }) |field| {
                if (@field(n, field)) |v| if (std.math.isFinite(v)) try writer.print(",\"" ++ field ++ "\":{d}", .{v});
            }
            inline for (.{ "checked", "selected" }) |field| {
                if (@field(n, field)) |v| try writer.print(",\"" ++ field ++ "\":{}", .{v});
            }
            if (n.meta_json) |m| if (m.len > 0) {
                try writer.writeAll(",\"meta\":");
                try writer.writeAll(m);
            };
        }
        try writer.writeByte('}');
    }

    fn execQuery(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        self.ensureObserved(backend);
        try writer.print("{{\"ok\":true,\"frame\":{d},\"count\":", .{self.clock.frame_index});
        var count: u32 = 0;
        var nodes_buf: std.Io.Writer.Allocating = .init(self.allocator);
        defer nodes_buf.deinit();
        try nodes_buf.writer.writeByte('[');
        var first = true;
        for (self.semantics.nodes.items) |n| {
            if (count >= req.limit) break;
            if (!queryNodeMatches(req, n)) continue;
            if (!first) try nodes_buf.writer.writeByte(',');
            first = false;
            try self.writeQueryNodeJson(&nodes_buf.writer, n);
            count += 1;
        }
        try nodes_buf.writer.writeByte(']');
        try writer.print("{d}", .{count});
        if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
        try writer.print(",\"nodes\":{s}}}\n", .{nodes_buf.written()});
    }

    fn resolveWaitTarget(self: *const AgentSession, target: ?[]const u8) ?*const semantics_mod.ResolvedNode {
        const q = target orelse return null;
        return switch (self.semantics.resolveTarget(q)) {
            .found => |n| n,
            else => null,
        };
    }

    fn waitHolds(self: *const AgentSession, req: *const CommandReq) bool {
        const until = req.until orelse return false;
        return switch (until) {
            .settled => self.settled,
            .exists => self.resolveWaitTarget(req.single.target) != null,
            .gone => blk: {
                if (self.semantics.truncated) break :blk false;
                const q = req.single.target orelse break :blk false;
                break :blk self.semantics.resolveTarget(q) == .not_found;
            },
            .visible => if (self.resolveWaitTarget(req.single.target)) |n| n.visible else false,
            .value => blk: {
                const n = self.resolveWaitTarget(req.single.target) orelse break :blk false;
                const want = req.single.value orelse break :blk false;
                break :blk std.mem.eql(u8, publicValue(n.*), want);
            },
        };
    }

    fn execWait(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        const until = req.until orelse return writeErr(writer, "missing_until");
        if (until != .settled and req.single.target == null) return writeErr(writer, "missing_target");
        if (until == .value and req.single.value == null) return writeErr(writer, "missing_value");
        self.beginTickBudget();
        defer self.endTickBudget();
        self.ensureObserved(backend);
        const max_frames = if (!req.has_max_frames and self.max_ticks_per_command > 0)
            @min(req.max_frames, self.max_ticks_per_command)
        else
            req.max_frames;
        var steps_taken: u64 = 0;
        if (until == .settled and max_frames > 0) {
            if (!self.stepTick(backend)) return writeErr(writer, "tick_budget_exceeded");
            steps_taken = 1;
        }
        while (!self.waitHolds(req) and steps_taken < max_frames) {
            if (until == .gone and self.semantics.truncated) return writeErr(writer, "semantic_tree_truncated");
            if (!self.stepTick(backend)) return writeErr(writer, "tick_budget_exceeded");
            steps_taken += 1;
        }
        if (until == .gone and self.semantics.truncated) return writeErr(writer, "semantic_tree_truncated");
        if (!self.waitHolds(req)) {
            try writer.print("{{\"ok\":false,\"error\":\"wait_timeout\",\"steps_taken\":{d}}}\n", .{steps_taken});
            return;
        }
        try writer.print("{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"settled\":{},\"steps_taken\":{d}", .{ self.clock.frame_index, self.timeMs(), self.settled, steps_taken });
        if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
        try writer.writeAll("}\n");
    }

    fn appendMismatch(writer: *std.Io.Writer, first: *bool, name: []const u8) !void {
        if (!first.*) try writer.writeByte(',');
        first.* = false;
        try std.json.Stringify.encodeJsonString(name, .{}, writer);
    }

    fn execAssert(self: *AgentSession, backend: BackendHooks, req: *const CommandReq, writer: *std.Io.Writer) !void {
        const target = req.single.target orelse return writeErr(writer, "missing_target");
        self.ensureObserved(backend);
        const want_exists = req.exists orelse true;
        const found: ?*const semantics_mod.ResolvedNode = switch (self.semantics.resolveTarget(target)) {
            .found => |n| n,
            .not_found => null,
            .ambiguous => return writeErr(writer, "target_ambiguous"),
        };
        if (self.semantics.truncated and found == null) return writeErr(writer, "semantic_tree_truncated");
        var buf: std.Io.Writer.Allocating = .init(self.allocator);
        defer buf.deinit();
        try buf.writer.writeByte('[');
        var first = true;
        if (want_exists != (found != null)) try appendMismatch(&buf.writer, &first, "exists");
        if (found) |n| try self.collectAssertMismatches(req, n.*, &buf.writer, &first);
        try buf.writer.writeByte(']');
        if (!first) {
            try writer.writeAll("{\"ok\":false,\"error\":\"assertion_failed\",\"mismatches\":");
            try writer.writeAll(buf.written());
            if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
            try writer.writeAll("}\n");
            return;
        }
        try writer.print("{{\"ok\":true,\"frame\":{d}", .{self.clock.frame_index});
        if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
        try writer.writeAll("}\n");
    }

    fn collectAssertMismatches(self: *const AgentSession, req: *const CommandReq, n: semantics_mod.ResolvedNode, writer: *std.Io.Writer, first: *bool) !void {
        _ = self;
        if (req.visible) |v| if (n.visible != v) try appendMismatch(writer, first, "visible");
        if (req.occluded) |v| if (n.occluded != v) try appendMismatch(writer, first, "occluded");
        if (req.disabled) |v| if (n.disabled != v) try appendMismatch(writer, first, "disabled");
        if (req.focused) |v| if (n.focused != v) try appendMismatch(writer, first, "focused");
        if (req.role) |role| if (!std.mem.eql(u8, n.role.name(), role)) try appendMismatch(writer, first, "role");
        if (req.label) |label| if (!std.mem.eql(u8, n.label, label)) try appendMismatch(writer, first, "label");
        if (req.single.value) |value| if (!std.mem.eql(u8, publicValue(n), value)) try appendMismatch(writer, first, "value");
    }
};

fn writeErrorCode(writer: *std.Io.Writer, code: []const u8) !void {
    try std.json.Stringify.encodeJsonString(if (std.unicode.utf8ValidateSlice(code)) code else "invalid_error_code", .{}, writer);
}

pub fn writeErr(writer: *std.Io.Writer, code: []const u8) !void {
    try writer.writeAll("{\"ok\":false,\"error\":");
    try writeErrorCode(writer, code);
    try writer.writeAll("}\n");
}

test "error codes occupy exactly one NDJSON record" {
    var buf: [128]u8 = undefined;
    var out = std.Io.Writer.fixed(&buf);
    try writeErr(&out, "a\"b\\c\n\r\t");
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"a\\\"b\\\\c\\n\\r\\t\"}\n", out.buffered());
    out.end = 0;
    try writeErr(&out, "\xff");
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"invalid_error_code\"}\n", out.buffered());
}

fn testMeasureText(s: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
    return .{ .width = @as(f32, @floatFromInt(s.len * sz)) * 0.5, .height = @floatFromInt(sz) };
}

fn testMeasureFixed(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
    return .{ .width = 16, .height = @floatFromInt(sz) };
}

test "maskPrivatePixels and maskedPixelAt redact secret and hide hidden regions" {
    var tree = semantics_mod.SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    var w = semantics_mod.SemanticWriter{
        .tree = &tree,
        .clip_bounds = .{ .x = 0, .y = 0, .w = 16, .h = 16 },
    };
    w.emit(.{ .id = "pub", .role = .text, .value = "ok", .privacy = .public }, .{ .x = 0, .y = 0, .w = 4, .h = 4 });
    w.emit(.{ .id = "sec", .role = .input, .value = "1234", .privacy = .secret }, .{ .x = 4, .y = 0, .w = 4, .h = 4 });
    w.emit(.{ .id = "hid", .role = .text, .value = "tok", .privacy = .hidden }, .{ .x = 8, .y = 0, .w = 4, .h = 4 });

    var fb: [16 * 16 * 4]u8 = @splat(0xEE);
    const clear = [4]f32{ 10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0 };
    maskPrivatePixels(&fb, 16, 16, 1.0, &tree, clear);

    // Public pixel untouched
    try std.testing.expectEqual([4]u8{ 0xEE, 0xEE, 0xEE, 0xEE }, fb[0..4].*);
    try std.testing.expect(maskedPixelAt(1, 1, 16, 16, 1.0, &tree, clear) == null);

    // Secret pixel replaced with dark hatch
    const sec_off = (1 * 16 + 5) * 4;
    try std.testing.expectEqual(secretHatchPixel(5, 1), fb[sec_off..][0..4].*);
    try std.testing.expectEqual(secretHatchPixel(5, 1), maskedPixelAt(5, 1, 16, 16, 1.0, &tree, clear).?);

    // Hidden pixel replaced with clear color
    const hid_off = (1 * 16 + 9) * 4;
    try std.testing.expectEqual([4]u8{ 10, 20, 30, 255 }, fb[hid_off..][0..4].*);
    try std.testing.expectEqual([4]u8{ 10, 20, 30, 255 }, maskedPixelAt(9, 1, 16, 16, 1.0, &tree, clear).?);
}

test "maskPrivatePixels and maskedPixelAt fail closed when SemanticTree is truncated" {
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var tree = semantics_mod.SemanticTree.init(fa.allocator());
    defer tree.deinit();

    var w = semantics_mod.SemanticWriter{
        .tree = &tree,
        .clip_bounds = .{ .x = 0, .y = 0, .w = 16, .h = 16 },
    };
    w.emit(.{ .id = "sec", .role = .input, .value = "1234", .privacy = .secret }, .{ .x = 4, .y = 0, .w = 4, .h = 4 });
    try std.testing.expect(tree.truncated);
    try std.testing.expectEqual(@as(usize, 0), tree.nodes.items.len);

    var fb: [16 * 16 * 4]u8 = @splat(0xEE);
    const clear = [4]f32{ 10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0 };
    maskPrivatePixels(&fb, 16, 16, 1.0, &tree, clear);

    for (0..16) |py| {
        for (0..16) |px| {
            const off = (py * 16 + px) * 4;
            try std.testing.expectEqual(secretHatchPixel(px, py), fb[off..][0..4].*);
            try std.testing.expectEqual(
                secretHatchPixel(px, py),
                maskedPixelAt(@intCast(px), @intCast(py), 16, 16, 1.0, &tree, clear).?,
            );
        }
    }
    try std.testing.expect(maskedPixelAt(-1, 0, 16, 16, 1.0, &tree, clear) == null);
    try std.testing.expect(maskedPixelAt(16, 0, 16, 16, 1.0, &tree, clear) == null);
    try std.testing.expect(maskedPixelAt(0, -1, 16, 16, 1.0, &tree, clear) == null);
    try std.testing.expect(maskedPixelAt(0, 16, 16, 16, 1.0, &tree, clear) == null);

    // Even if a caller passes a short or mismatched buffer when truncated, fail closed by zeroing it.
    var short_fb: [12]u8 = @splat(0xEE);
    maskPrivatePixels(&short_fb, 16, 16, 1.0, &tree, clear);
    try std.testing.expectEqual([12]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, short_fb);
}

test "AgentSession.settle reports exact steps taken matching VirtualClock across boundary cases" {
    const SettleApp = struct {
        moving_frames: u64 = 0,
        update_calls: u64 = 0,

        fn update(raw: *anyopaque, _: f32, _: f64, _: u64) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.update_calls += 1;
            if (self.moving_frames > 0) {
                self.moving_frames -= 1;
                return true;
            }
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, _: *semantics_mod.SemanticTree) void {
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.closeElement();
        }
    };
    const NullBackend = struct {
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 320, .height = 240, .dpr = 1.0 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
        fn hooks(b: *@This()) BackendHooks {
            return .{ .ctx = b, .render_frame = render, .viewport_info = vp, .resize = resize };
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240 }, testMeasureFixed, null);
    defer layout_ctx.deinit();

    var app = SettleApp{};
    var backend = NullBackend{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = SettleApp.update,
        .layout = SettleApp.layout,
    });
    defer sess.deinit();

    // 1. max_frames == 0 -> 0 steps taken, clock does not advance.
    try std.testing.expectEqual(@as(u64, 0), sess.settle(backend.hooks(), 0));
    try std.testing.expectEqual(@as(u64, 0), sess.clock.frame_index);
    try std.testing.expectEqual(@as(u64, 0), app.update_calls);

    // 2. Settles on the very first step -> returns 1 and advances clock by 1.
    app.moving_frames = 0;
    try std.testing.expectEqual(@as(u64, 1), sess.settle(backend.hooks(), 10));
    try std.testing.expect(sess.settled);
    try std.testing.expectEqual(@as(u64, 1), sess.clock.frame_index);
    try std.testing.expectEqual(@as(u64, 1), app.update_calls);

    // 3. Settles on step k < max_frames (3 moving + 1 settling = 4 steps).
    app.moving_frames = 3;
    const before_k = sess.clock.frame_index;
    try std.testing.expectEqual(@as(u64, 4), sess.settle(backend.hooks(), 10));
    try std.testing.expect(sess.settled);
    try std.testing.expectEqual(before_k + 4, sess.clock.frame_index);

    // 4. Settles on exact max_frames boundary (2 moving + 1 settling = 3 steps == max_frames).
    app.moving_frames = 2;
    const before_exact = sess.clock.frame_index;
    try std.testing.expectEqual(@as(u64, 3), sess.settle(backend.hooks(), 3));
    try std.testing.expect(sess.settled);
    try std.testing.expectEqual(before_exact + 3, sess.clock.frame_index);

    // 5. Never settles within max_frames -> returns max_frames, settled == false.
    app.moving_frames = 100;
    const before_cap = sess.clock.frame_index;
    try std.testing.expectEqual(@as(u64, 5), sess.settle(backend.hooks(), 5));
    try std.testing.expect(!sess.settled);
    try std.testing.expectEqual(before_cap + 5, sess.clock.frame_index);

    // 6. NDJSON `seek` with `settle: true`: both max_frames=0 and 1-step settle match VirtualClock.
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    app.moving_frames = 0;
    const before_ndjson_zero = sess.clock.frame_index;
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"seek\",\"settle\":true,\"max_frames\":0}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"steps_taken\":0") != null);
    try std.testing.expectEqual(before_ndjson_zero, sess.clock.frame_index);

    out.clearRetainingCapacity();
    const before_ndjson_one = sess.clock.frame_index;
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"seek\",\"settle\":true,\"max_frames\":10}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"settled\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"steps_taken\":1") != null);
    try std.testing.expectEqual(before_ndjson_one + 1, sess.clock.frame_index);
}

test "AgentSession fails closed on snapshot png/probe and export_frame when SemanticTree is truncated by OOM" {
    const SecretApp = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const sec_id = clay_mod.id("sec.pin");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = sec_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(120), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(sec_id, .{
                .id = "sec.pin",
                .role = .input,
                .label = "PIN",
                .value = "9999",
                .privacy = .secret,
                .meta_json = "{\"secret\":true}",
                .actions = .{ .text = true },
            });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
    };
    const SpyBackend = struct {
        dir: std.Io.Dir,
        w: i32 = 400,
        h: i32 = 300,
        dpr: f32 = 1.0,
        capture_calls: usize = 0,
        probe_calls: usize = 0,

        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(raw: *anyopaque) ViewportInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return .{ .width = self.w, .height = self.h, .dpr = self.dpr };
        }
        fn resize(raw: *anyopaque, nw: i32, nh: i32, ndpr: f32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.w = nw;
            self.h = nh;
            self.dpr = ndpr;
        }
        fn capturePng(raw: *anyopaque, rel_path: []const u8, _: *const semantics_mod.SemanticTree) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.capture_calls += 1;
            try self.dir.writeFile(std.testing.io, .{ .sub_path = rel_path, .data = "PNG" });
        }
        fn probePixel(raw: *anyopaque, _: i32, _: i32, _: *const semantics_mod.SemanticTree) [4]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.probe_calls += 1;
            return .{ 0xDE, 0xAD, 0xBE, 0xEF };
        }
        fn hooks(self: *@This()) BackendHooks {
            return .{
                .ctx = self,
                .render_frame = render,
                .viewport_info = vp,
                .resize = resize,
                .capture_png = capturePng,
                .probe_pixel = probePixel,
            };
        }
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, testMeasureFixed, null);
    defer layout_ctx.deinit();

    var sem_fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var app = SecretApp{};
    var backend = SpyBackend{ .dir = tmp.dir };
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = SecretApp.update,
        .layout = SecretApp.layout,
    });
    defer sess.deinit();
    sess.semantics.deinit();
    sess.semantics = semantics_mod.SemanticTree.init(sem_fa.allocator());

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    // 1. Trigger OOM on initial frame.
    sess.stepOne(backend.hooks());
    try std.testing.expect(sem_fa.has_induced_failure);
    try std.testing.expect(sess.semantics.truncated);

    // 2. snapshot with png ONLY must fail closed and write NO file.
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\",\"png\":\"leak_png.png\"}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"semantic_tree_truncated\"}\n", out.written());
    try std.testing.expectEqual(@as(usize, 0), backend.capture_calls);
    try std.testing.expectEqual(@as(usize, 0), backend.probe_calls);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(std.testing.io, "leak_png.png", .{}));

    // 3. snapshot with probe ONLY must fail closed and call NO probe_pixel.
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\",\"probe\":[[10,10],[20,20]]}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"semantic_tree_truncated\"}\n", out.written());
    try std.testing.expectEqual(@as(usize, 0), backend.probe_calls);
    try std.testing.expect(std.mem.find(u8, out.written(), "222") == null);

    // 4. snapshot with BOTH png and probe must fail closed without touching either callback.
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\",\"png\":\"leak_both.png\",\"probe\":[[10,10]]}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"semantic_tree_truncated\"}\n", out.written());
    try std.testing.expectEqual(@as(usize, 0), backend.capture_calls);
    try std.testing.expectEqual(@as(usize, 0), backend.probe_calls);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(std.testing.io, "leak_both.png", .{}));

    // 5. Semantic-only snapshot (no png, no probe) succeeds with `"truncated":true` and valid JSON.
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"truncated\":true") != null);
    var parsed_trunc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
    parsed_trunc.deinit();
    try std.testing.expectEqual(@as(usize, 0), backend.capture_calls);
    try std.testing.expectEqual(@as(usize, 0), backend.probe_calls);

    // 6. export_frame with resize + time_ms fails closed, writes NO file, and restores viewport + clock.
    const frame_before_export = sess.clock.frame_index;
    out.clearRetainingCapacity();
    try sess.handleCommandJson(
        backend.hooks(),
        "{\"op\":\"export_frame\",\"width\":640,\"height\":480,\"dpr\":2.0,\"time_ms\":500.0,\"png\":\"leak_export.png\"}",
        &out.writer,
    );
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"semantic_tree_truncated\"}\n", out.written());
    try std.testing.expectEqual(@as(usize, 0), backend.capture_calls);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(std.testing.io, "leak_export.png", .{}));
    try std.testing.expectEqual(@as(i32, 400), backend.w);
    try std.testing.expectEqual(@as(i32, 300), backend.h);
    try std.testing.expectEqual(@as(f32, 1.0), backend.dpr);
    try std.testing.expectEqual(frame_before_export, sess.clock.frame_index);

    // 7. export_frame without resize/time_ms also fails closed and restores clock.
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"export_frame\",\"png\":\"leak_export2.png\"}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"semantic_tree_truncated\"}\n", out.written());
    try std.testing.expectEqual(@as(usize, 0), backend.capture_calls);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(std.testing.io, "leak_export2.png", .{}));
    try std.testing.expectEqual(frame_before_export, sess.clock.frame_index);

    // 7b. act, seek, resize, and raw viewport pointer routing also fail closed / surface truncated.
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"text\",\"target\":\"sec.pin\",\"text\":\"0000\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"semantic_tree_truncated\"") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"truncated\":true") != null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"seek\",\"frames\":1}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"truncated\":true") != null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"resize\",\"width\":400,\"height\":300,\"dpr\":1.0}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"truncated\":true") != null);

    // 8. Once OOM recovers on the next frame, truncated clears, "truncated" is omitted, and capture/probe succeed.
    sem_fa.fail_index = std.math.maxInt(usize);
    sess.stepOne(backend.hooks());
    try std.testing.expect(!sess.semantics.truncated);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\",\"png\":\"ok_snap.png\",\"probe\":[[10,10]]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"truncated\"") == null);
    try std.testing.expectEqual(@as(usize, 1), backend.capture_calls);
    try std.testing.expectEqual(@as(usize, 1), backend.probe_calls);
    var ok_snap = try tmp.dir.openFile(std.testing.io, "ok_snap.png", .{});
    ok_snap.close(std.testing.io);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"export_frame\",\"width\":640,\"height\":480,\"png\":\"ok_export.png\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(usize, 2), backend.capture_calls);
    var ok_exp = try tmp.dir.openFile(std.testing.io, "ok_export.png", .{});
    ok_exp.close(std.testing.io);
}

test "AgentSession executes batched steps, semantic actions, policy gates, and diffs without EGL" {
    const MockApp = struct {
        focused: []const u8 = "",
        query: [32]u8 = undefined,
        query_len: usize = 0,
        aperture: f32 = 1.4,
        wheel_dy: f32 = 0,
        last_key: host_mod.Key = .unknown,
        last_mods: host_mod.Modifiers = .{},
        last_source: host_mod.InputSource = .user,
        pressed_seen_in_layout: bool = false,
        event_count: usize = 0,
        custom_preset: []const u8 = "",

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }

        fn layout(raw: *anyopaque, l: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const btn_id = clay_mod.id("btn.go");
            const inp_id = clay_mod.id("inp.search");
            const sld_id = clay_mod.id("sld.aperture");
            const sec_id = clay_mod.id("inp.pin");
            if (l.pointerOver(btn_id)) self.pressed_seen_in_layout = true;

            clay_mod.openElement(.{
                .id = clay_mod.id("root"),
                .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() }, .layoutDirection = clay_mod.c.CLAY_TOP_TO_BOTTOM, .childGap = 8 },
            });
            clay_mod.openElement(.{ .id = btn_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(120), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(btn_id, .{ .id = "btn.go", .role = .button, .label = "Go", .actions = .{ .click = true } });
            clay_mod.closeElement();

            clay_mod.openElement(.{ .id = inp_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(inp_id, .{
                .id = "inp.search",
                .role = .input,
                .label = "Search",
                .value = self.query[0..self.query_len],
                .focused = std.mem.eql(u8, self.focused, "inp.search"),
                .actions = .{ .focus = true, .text = true },
            });
            clay_mod.closeElement();

            clay_mod.openElement(.{ .id = sld_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(sld_id, .{
                .id = "sld.aperture",
                .role = .slider,
                .label = "Aperture",
                .value = l.fmt("f/{d:.1}", .{self.aperture}),
                .actions = .{ .adjust = true },
            });
            clay_mod.closeElement();

            clay_mod.openElement(.{ .id = sec_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(sec_id, .{
                .id = "inp.pin",
                .role = .input,
                .label = "PIN",
                .value = "9999",
                .privacy = .secret,
                .actions = .{ .text = true },
            });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }

        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.event_count += 1;
            switch (ev) {
                .wheel => |w| {
                    self.wheel_dy += w.dy;
                    self.last_source = w.source;
                },
                .key_down => |k| {
                    self.last_key = k.key;
                    self.last_mods = k.mods;
                    self.last_source = k.source;
                },
                else => {},
            }
        }

        fn onAction(raw: *anyopaque, act: SemanticAction) ActionResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.last_source = act.source;
            if (std.mem.eql(u8, act.action, "focus")) {
                self.focused = if (std.mem.eql(u8, act.target, "inp.search")) "inp.search" else "";
                return .ok;
            }
            if (std.mem.eql(u8, act.action, "text") and std.mem.eql(u8, act.target, "inp.search")) {
                const v = act.value orelse return .{ .err = "missing_text" };
                const n = @min(v.len, self.query.len);
                @memcpy(self.query[0..n], v[0..n]);
                self.query_len = n;
                return .ok;
            }
            if (std.mem.eql(u8, act.action, "adjust") and std.mem.eql(u8, act.target, "sld.aperture")) {
                if (act.delta) |d| self.aperture += d;
                return .ok;
            }
            if (std.mem.eql(u8, act.action, "apply_preset")) {
                self.custom_preset = if (act.args.len > 0) act.args[0] else (act.value orelse "default");
                return .ok;
            }
            return .{ .err = "unhandled_action" };
        }
    };

    const NullBackend = struct {
        w: i32 = 800,
        h: i32 = 600,
        dpr: f32 = 1.0,
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(raw: *anyopaque) ViewportInfo {
            const b: *@This() = @ptrCast(@alignCast(raw));
            return .{ .width = b.w, .height = b.h, .dpr = b.dpr };
        }
        fn resize(raw: *anyopaque, nw: i32, nh: i32, ndpr: f32) anyerror!void {
            const b: *@This() = @ptrCast(@alignCast(raw));
            b.w = nw;
            b.h = nh;
            b.dpr = ndpr;
        }
        fn hooks(b: *@This()) BackendHooks {
            return .{ .ctx = b, .render_frame = render, .viewport_info = vp, .resize = resize };
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, testMeasureText, null);
    defer layout_ctx.deinit();

    var app = MockApp{};
    var backend = NullBackend{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = MockApp.update,
        .layout = MockApp.layout,
        .on_event = MockApp.onEvent,
        .on_action = MockApp.onAction,
    });
    defer sess.deinit();

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    // Multi-step batch: focus -> text -> adjust -> wheel -> key with chord -> custom action + inline snapshot
    try sess.handleCommandJson(
        backend.hooks(),
        "{\"op\":\"act\",\"include_snapshot\":true,\"steps\":[{\"action\":\"fo\\u0063us\",\"target\":\"Search\"},{\"action\":\"text\",\"target\":\"inp.search\",\"text\":\"dune\"},{\"action\":\"adjust\",\"target\":\"Aperture\",\"delta\":0.6},{\"action\":\"wheel\",\"target\":\"btn.go\",\"dy\":-60},{\"action\":\"key\",\"key\":\"ctrl+shift+k\"},{\"action\":\"apply_preset\",\"args\":[\"macro\"]}]}",
        &out.writer,
    );
    const r1 = out.written();
    try std.testing.expect(std.mem.find(u8, r1, "\"ok\":true") != null);
    try std.testing.expect(std.mem.find(u8, r1, "\"steps_executed\":6") != null);
    try std.testing.expect(std.mem.find(u8, r1, "\"value\":\"dune\"") != null);
    try std.testing.expect(std.mem.find(u8, r1, "\"value\":\"f/2.0\"") != null);
    try std.testing.expect(std.mem.find(u8, r1, "\"snapshot\":{") != null);
    try std.testing.expectEqualStrings("dune", app.query[0..app.query_len]);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), app.aperture, 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, -60.0), app.wheel_dy, 0.01);
    try std.testing.expectEqual(host_mod.Key.k, app.last_key);
    try std.testing.expect(app.last_mods.ctrl and app.last_mods.shift);
    try std.testing.expectEqual(host_mod.InputSource.agent, app.last_source);

    const gate = struct {
        fn allow(_: ?*anyopaque, act: PolicyAction) bool {
            if (act.delivery == .focused_event and act.key == .k and act.mods.ctrl and act.mods.shift) return false;
            return !std.mem.eql(u8, act.value orelse "", "denied");
        }
    }.allow;
    sess.setPolicyGate(gate, null);
    const before = app.event_count;
    for ([_][]const u8{
        \\{"op":"act","action":"text","target":"Search","value":"allowed","text":"denied"}
        ,
        \\{"op":"act","action":"text","value":"allowed","text":"denied"}
        ,
        \\{"op":"act","action":"key","value":"allowed","key":"ctrl+k","mods":["shift"]}
        ,
    }) |command| {
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), command, &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), "action_refused") != null);
    }
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(),
        \\{"op":"act","action":"key","target":"PIN","key":"k"}
    , &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "targeted_key_unsupported") != null);
    sess.app.on_action = null;
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(),
        \\{"op":"act","action":"text","target":"PIN","text":"allowed"}
    , &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "action_not_handled") != null);
    try std.testing.expectError(error.InvalidActionParam, sess.handleCommandJson(backend.hooks(),
        \\{"op":"act","action":"text","target":false,"text":"allowed"}
    , &out.writer));
    try std.testing.expectEqual(before, app.event_count);
    try std.testing.expectEqualStrings("dune", app.query[0..app.query_len]);
    sess.app.on_action = MockApp.onAction;
    sess.setPolicyGate(null, null);

    sess.setPolicyGate(struct {
        fn allow(_: ?*anyopaque, act: PolicyAction) bool {
            return !(act.delivery == .semantic and std.mem.eql(u8, act.target_id, "inp.search") and
                act.args.len == 1 and std.mem.eql(u8, act.args[0], "custom"));
        }
    }.allow, null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(),
        \\{"op":"act","action":"apply_preset","target":null,"args":["custom"]}
    , &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "action_refused") != null);
    sess.setPolicyGate(null, null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(),
        \\{"op":"act","action":"key","target":null,"key":"K"}
    , &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);

    for ([_][]const u8{
        \\{"op":"act","action":"text","target":"Search","ref":"PIN","text":"x"}
        ,
        \\{"op":"act","action":"text","ref":"PIN","target":"Search","text":"x"}
        ,
    }) |ambiguous| {
        try std.testing.expectError(error.InvalidActionParam, sess.handleCommandJson(backend.hooks(), ambiguous, &out.writer));
    }

    // Capability enforcement: clicking slider without `.click` fails with `action_not_supported`
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"sld.aperture\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"action_not_supported\"") != null);

    // Policy gate refusal + stop-on-first-failure in batch
    const blockPin = struct {
        fn allow(_: ?*anyopaque, act: PolicyAction) bool {
            return !std.mem.eql(u8, act.target_id, "inp.pin");
        }
    }.allow;
    sess.setPolicyGate(blockPin, null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(
        backend.hooks(),
        "{\"op\":\"act\",\"steps\":[{\"action\":\"click\",\"target\":\"btn.go\"},{\"action\":\"text\",\"target\":\"inp.pin\",\"text\":\"0000\"},{\"action\":\"adjust\",\"target\":\"sld.aperture\",\"delta\":1.0}]}",
        &out.writer,
    );
    const r2 = out.written();
    try std.testing.expect(std.mem.find(u8, r2, "\"ok\":false") != null);
    try std.testing.expect(std.mem.find(u8, r2, "\"error\":\"action_refused\"") != null);
    try std.testing.expect(std.mem.find(u8, r2, "\"failed_step\":1") != null);
    try std.testing.expect(std.mem.find(u8, r2, "\"steps_executed\":1") != null);
    // Third step must NOT have run
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), app.aperture, 0.01);

    // Hover: policy sees an empty action (no custom action can collide), steps with an explicit
    // action ignore `move_to` as before hover existed, and only an exact [u,v] number pair hovers.
    const denyHover = struct {
        fn allow(_: ?*anyopaque, act: PolicyAction) bool {
            return act.action.len != 0;
        }
    }.allow;
    sess.setPolicyGate(denyHover, null);
    for ([_][2][]const u8{
        .{ "{\"op\":\"act\",\"target\":\"btn.go\",\"move_to\":[0.25,0.5]}", "action_refused" },
        .{ "{\"op\":\"act\",\"action\":\"click\",\"target\":\"btn.go\",\"move_to\":[\"meta\"]}", "\"ok\":true" },
        .{ "{\"op\":\"act\",\"target\":\"btn.go\",\"move_to\":[0.5]}", "unknown_action" },
        .{ "{\"op\":\"act\",\"target\":\"btn.go\",\"move_to\":[0.5,0.5,0.5]}", "unknown_action" },
    }) |case| {
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), case[0], &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), case[1]) != null);
    }
    sess.setPolicyGate(null, null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"target\":\"btn.go\",\"move_to\":[0.25,0.5]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"hit_pos\":[30.0,20.0]") != null);
    try std.testing.expect(sess.pointer_capture == .none);
}

test "AgentSession parses overloaded top-level act steps as drag count or batch array" {
    const DragApp = struct {
        drag_moves: u32 = 0,
        last_button: ?host_mod.MouseButton = null,

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const box = clay_mod.id("box.drag");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = box, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(100) } } });
            sem.annotate(box, .{ .id = "box.drag", .role = .viewport, .label = "DragBox", .actions = .{ .drag = true } });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev == .pointer_move and (ev.pointer_move.dx != 0 or ev.pointer_move.dy != 0)) {
                self.drag_moves += 1;
            }
            if (ev == .pointer_down) self.last_button = ev.pointer_down.button;
        }
    };

    const NullBackend = struct {
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 400, .height = 300, .dpr = 1.0 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
        fn hooks(b: *@This()) BackendHooks {
            return .{ .ctx = b, .render_frame = render, .viewport_info = vp, .resize = resize };
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, testMeasureText, null);
    defer layout_ctx.deinit();

    var app = DragApp{};
    var backend = NullBackend{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = DragApp.update,
        .layout = DragApp.layout,
        .on_event = DragApp.onEvent,
    });
    defer sess.deinit();

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    const drag_cases = [_]struct { json: []const u8, expected_moves: u32 }{
        .{ .json = "{\"steps\":4,\"op\":\"act\",\"action\":\"drag\",\"target\":\"box.drag\",\"dx\":40}", .expected_moves = 4 },
        .{ .json = "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"box.drag\",\"dx\":40,\"steps\":4}", .expected_moves = 4 },
        .{ .json = "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"box.drag\",\"dx\":40,\"steps\" :  4}", .expected_moves = 4 },
        .{ .json = "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"box.drag\",\"dx\":40,\"steps\":0}", .expected_moves = 1 },
        .{ .json = "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"box.drag\",\"dx\":40,\"steps\":null}", .expected_moves = 1 },
        .{ .json = "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"box.drag\",\"dx\":40,\"steps\":999}", .expected_moves = MAX_DRAG_STEPS },
    };
    for (drag_cases) |case| {
        app.drag_moves = 0;
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), case.json, &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
        try std.testing.expectEqual(case.expected_moves, app.drag_moves);
        // Agent presses must look like a real primary click (SDL maps the left button to `.left`).
        try std.testing.expectEqual(@as(?host_mod.MouseButton, .left), app.last_button);
    }

    // Empty batch returns ok:true with steps_executed:0
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"steps\":[]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"steps_executed\":0") != null);

    // Non-object element inside batch array returns error.InvalidActionParam
    out.clearRetainingCapacity();
    try std.testing.expectError(
        error.InvalidActionParam,
        sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"steps\":[1]}", &out.writer),
    );
}

test "AgentSession blocks occluded GpuViewport input for modal/non-modal overlays, disabled overlays, raw coordinates, and drags" {
    const OverlayApp = struct {
        show_modal: bool = false,
        close_modal_on_down: bool = false,
        show_toast: bool = false,
        show_disabled_overlay: bool = false,
        show_slider_overlay: bool = false,
        annotate_viewport: bool = true,
        app_downs: u32 = 0,
        app_moves: u32 = 0,
        app_ups: u32 = 0,
        app_wheels: u32 = 0,
        last_app_down: [2]f32 = .{ 0, 0 },

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }

        fn layout(raw: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const vp_id = clay_mod.id("stage.viewport");
            clay_mod.openElement(.{
                .id = clay_mod.id("root"),
                .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } },
            });
            clay_mod.openElement(.{
                .id = vp_id,
                .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } },
            });
            if (self.annotate_viewport) {
                sem.annotate(vp_id, .{
                    .id = "stage.viewport",
                    .role = .viewport,
                    .label = "Stage",
                    .actions = .{ .click = true, .drag = true },
                });
            }
            clay_mod.closeElement();

            if (self.show_toast) {
                const toast_id = clay_mod.id("notice.bar");
                const undo_id = clay_mod.id("notice.undo");
                clay_mod.openElement(.{
                    .id = toast_id,
                    .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(48) }, .padding = clay_mod.paddingAll(6) },
                    .floating = .{ .offset = .{ .x = 200, .y = 200 }, .zIndex = 10, .attachTo = clay_mod.c.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(toast_id, .{ .id = "notice.bar", .role = .panel, .label = "Undo Toast" });
                clay_mod.openElement(.{
                    .id = undo_id,
                    .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(90), .height = clay_mod.sizingFixed(36) } },
                });
                sem.annotate(undo_id, .{ .id = "notice.undo", .role = .button, .label = "Undo", .actions = .{ .click = true } });
                clay_mod.closeElement();
                clay_mod.closeElement();
            }

            if (self.show_disabled_overlay) {
                const dis_id = clay_mod.id("overlay.disabled_btn");
                clay_mod.openElement(.{
                    .id = dis_id,
                    .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(40) } },
                    .floating = .{ .offset = .{ .x = 40, .y = 40 }, .zIndex = 10, .attachTo = clay_mod.c.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(dis_id, .{ .id = "overlay.disabled_btn", .role = .button, .label = "Locked", .disabled = true, .actions = .{ .click = true } });
                clay_mod.closeElement();
            }

            if (self.show_slider_overlay) {
                const sld_id = clay_mod.id("overlay.slider");
                clay_mod.openElement(.{
                    .id = sld_id,
                    .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(32) } },
                    .floating = .{ .offset = .{ .x = 120, .y = 120 }, .zIndex = 10, .attachTo = clay_mod.c.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(sld_id, .{ .id = "overlay.slider", .role = .slider, .label = "Exposure", .actions = .{ .drag = true } });
                clay_mod.closeElement();
            }

            if (self.show_modal) {
                const menu_id = clay_mod.id("presets.menu");
                const item_id = clay_mod.id("preset.cinematic_orbit");
                clay_mod.openElement(.{
                    .id = menu_id,
                    .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(220), .height = clay_mod.sizingFixed(140) }, .padding = clay_mod.paddingAll(12) },
                    .floating = .{ .offset = .{ .x = 180, .y = 140 }, .zIndex = 20, .attachTo = clay_mod.c.CLAY_ATTACH_TO_ROOT },
                });
                sem.annotate(menu_id, .{ .id = "presets.menu", .role = .dialog, .label = "Presets", .modal = true });
                clay_mod.openElement(.{
                    .id = item_id,
                    .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(180), .height = clay_mod.sizingFixed(40) } },
                });
                sem.annotate(item_id, .{ .id = "preset.cinematic_orbit", .role = .button, .label = "Cinematic Orbit", .actions = .{ .click = true } });
                clay_mod.closeElement();
                clay_mod.closeElement();
            }
            clay_mod.closeElement();
        }

        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev) {
                .pointer_down => |p| {
                    self.app_downs += 1;
                    self.last_app_down = .{ p.x, p.y };
                    if (self.close_modal_on_down) self.show_modal = false;
                },
                .pointer_move => self.app_moves += 1,
                .pointer_up => self.app_ups += 1,
                .wheel => self.app_wheels += 1,
                else => {},
            }
        }

        fn resetCounts(self: *@This()) void {
            self.app_downs = 0;
            self.app_moves = 0;
            self.app_ups = 0;
            self.app_wheels = 0;
        }
    };

    const ViewportMockBackend = struct {
        vp_downs: u32 = 0,
        vp_moves: u32 = 0,
        vp_ups: u32 = 0,
        vp_wheels: u32 = 0,
        last_source: host_mod.InputSource = .user,
        emit_object: bool = false,

        fn render(raw: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, sem: *semantics_mod.SemanticTree) void {
            const b: *@This() = @ptrCast(@alignCast(raw));
            if (b.emit_object) {
                var w = sem.viewportWriter(clay_mod.id("stage.viewport").id, .{ .x = 0, .y = 0, .w = 600, .h = 400 });
                defer w.finish();
                w.emit(.{ .id = "stage.focus_target", .role = .viewport_object, .label = "Focus", .actions = .{ .click = true, .drag = true } }, .{ .x = 200, .y = 200, .w = 80, .h = 80 });
            }
        }
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 600, .height = 400, .dpr = 1.0 };
        }
        fn route(raw: *anyopaque, kind: @FieldType(viewport_mod.ViewportInput, "kind"), x: f32, y: f32, _: [2]f32, _: u8, _: u8, source: host_mod.InputSource) bool {
            const b: *@This() = @ptrCast(@alignCast(raw));
            if (x < 0 or x > 600 or y < 0 or y > 400) return false;
            b.last_source = source;
            switch (kind) {
                .pointer_down => b.vp_downs += 1,
                .pointer_move => b.vp_moves += 1,
                .pointer_up => b.vp_ups += 1,
                .wheel => b.vp_wheels += 1,
            }
            return true;
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
        fn hooks(b: *@This()) BackendHooks {
            return .{ .ctx = b, .render_frame = render, .viewport_info = vp, .route_viewport_input = route, .resize = resize };
        }
        fn resetCounts(b: *@This()) void {
            b.vp_downs = 0;
            b.vp_moves = 0;
            b.vp_ups = 0;
            b.vp_wheels = 0;
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 600, .height = 400 }, testMeasureText, null);
    defer layout_ctx.deinit();

    var app = OverlayApp{};
    var backend = ViewportMockBackend{ .emit_object = true };
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = OverlayApp.update,
        .layout = OverlayApp.layout,
        .on_event = OverlayApp.onEvent,
    });
    defer sess.deinit();

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    sess.stepOne(backend.hooks());
    sess.setPolicyGate(struct {
        fn allow(_: ?*anyopaque, act: PolicyAction) bool {
            return !(act.delivery == .pointer and std.mem.eql(u8, act.target_id, "stage.focus_target"));
        }
    }.allow, null);
    for ([_][]const u8{
        \\{"op":"act","action":"click","target":"Stage","from":[0.4,0.6]}
        ,
        \\{"op":"act","action":"drag","target":"Stage","from":[0.2,0.6],"dx":240,"steps":2}
        ,
    }) |command| {
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), command, &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), "action_refused") != null);
        try std.testing.expectEqual(@as(u32, 0), app.app_downs + backend.vp_downs);
    }
    sess.setPolicyGate(null, null);
    out.clearRetainingCapacity();

    // 1. Modal dialog button over GpuViewport (even closing modal on pointer_down!):
    //    must deliver move/down/up to app.on_event and NEVER touch route_viewport_input.
    app.show_modal = true;
    app.close_modal_on_down = true;
    sess.stepOne(backend.hooks());
    // Clicking occluded viewport_object fails with target_occluded.
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.focus_target\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"target_occluded\"") != null);

    app.resetCounts();
    backend.resetCounts();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"preset.cinematic_orbit\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_downs);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_moves);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_ups);
    try std.testing.expectEqual(@as(u32, 1), app.app_downs);
    try std.testing.expectEqual(@as(u32, 1), app.app_ups);

    // 2. Modal backdrop raw click (outside dialog box, over stage.viewport): must NOT route to viewport.
    app.show_modal = true;
    app.close_modal_on_down = false;
    sess.stepOne(backend.hooks());
    app.resetCounts();
    backend.resetCounts();
    sess.dispatchPointer(backend.hooks(), .pointer_down, 10, 10, .{ 0, 0 }, 1, .{});
    sess.dispatchPointer(backend.hooks(), .pointer_up, 10, 10, .{ 0, 0 }, 1, .{});
    sess.dispatchPointer(backend.hooks(), .wheel, 10, 10, .{ 0, -120 }, 0, .{});
    try std.testing.expectEqual(@as(u32, 0), backend.vp_downs);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_ups);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_wheels);
    try std.testing.expectEqual(@as(u32, 1), app.app_downs);
    try std.testing.expectEqual(@as(u32, 1), app.app_ups);
    try std.testing.expectEqual(@as(u32, 1), app.app_wheels);

    // 3. Non-modal floating toast overlapping stage.viewport AND stage.focus_target:
    //    targeted click, targeted wheel, and raw coordinate click/wheel all go to app.on_event.
    app.show_modal = false;
    app.show_toast = true;
    app.show_disabled_overlay = true;
    app.show_slider_overlay = true;
    sess.stepOne(backend.hooks());
    app.resetCounts();
    backend.resetCounts();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"notice.undo\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"wheel\",\"target\":\"notice.bar\",\"dy\":-60}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    // Raw click inside notice.undo (220, 220 — also overlapping stage.focus_target!)
    sess.dispatchPointer(backend.hooks(), .pointer_down, 220, 220, .{ 0, 0 }, 1, .{});
    sess.dispatchPointer(backend.hooks(), .pointer_up, 220, 220, .{ 0, 0 }, 1, .{});
    // Raw click on disabled floating overlay (60, 60)
    sess.dispatchPointer(backend.hooks(), .pointer_down, 60, 60, .{ 0, 0 }, 1, .{});
    sess.dispatchPointer(backend.hooks(), .pointer_up, 60, 60, .{ 0, 0 }, 1, .{});
    try std.testing.expectEqual(@as(u32, 0), backend.vp_downs);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_ups);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_wheels);
    try std.testing.expectEqual(@as(u32, 3), app.app_downs);
    try std.testing.expectEqual(@as(u32, 3), app.app_ups);
    try std.testing.expectEqual(@as(u32, 1), app.app_wheels);

    // 4. Drag starting on floating slider over viewport and ending out on stage.viewport:
    //    entire sequence (targeted AND raw) routes consistently to app.on_event.
    app.resetCounts();
    backend.resetCounts();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"overlay.slider\",\"dx\":250,\"dy\":100,\"steps\":4}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_downs);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_moves);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_ups);
    try std.testing.expectEqual(@as(u32, 1), app.app_downs);
    try std.testing.expectEqual(@as(u32, 5), app.app_moves); // 1 initial move + 4 drag steps
    try std.testing.expectEqual(@as(u32, 1), app.app_ups);

    app.resetCounts();
    backend.resetCounts();
    const app_route = InputRoute{ .backend = backend.hooks() };
    sess.injectEvent(app_route, .{ .pointer_down = .{ .x = 150, .y = 130, .button = .left, .mods = .{} } });
    sess.injectEvent(app_route, .{ .pointer_move = .{ .x = 450, .y = 350, .dx = 300, .dy = 220 } });
    sess.injectEvent(app_route, .{ .pointer_up = .{ .x = 450, .y = 350, .button = .left, .mods = .{} } });
    try std.testing.expectEqual(@as(u32, 0), backend.vp_downs);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_moves);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_ups);
    try std.testing.expectEqual(@as(u32, 1), app.app_downs);
    try std.testing.expectEqual(@as(u32, 1), app.app_moves);
    try std.testing.expectEqual(@as(u32, 1), app.app_ups);

    // 5. Unoccluded click, wheel, and drag on stage.viewport & stage.focus_target STILL route to viewport
    //    (including a viewport drag that crosses over a floating overlay mid-drag!).
    app.show_toast = false;
    app.show_disabled_overlay = false;
    sess.stepOne(backend.hooks());
    app.resetCounts();
    backend.resetCounts();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.focus_target\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"wheel\",\"target\":\"stage.viewport\",\"from\":[0.8,0.8],\"dy\":-120}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"stage.viewport\",\"from\":[0.05,0.05],\"dx\":120,\"dy\":110,\"steps\":3}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 2), backend.vp_downs);
    try std.testing.expectEqual(@as(u32, 2), backend.vp_ups);
    try std.testing.expectEqual(@as(u32, 1), backend.vp_wheels);
    try std.testing.expectEqual(@as(u32, 5), backend.vp_moves); // 1 initial move for click + 1 initial + 3 drag steps
    try std.testing.expectEqual(@as(u32, 0), app.app_downs);
    try std.testing.expectEqual(@as(u32, 0), app.app_wheels);

    // 6. Unannotated GpuViewport with no covering overlay still receives routed input.
    app.annotate_viewport = false;
    app.show_slider_overlay = false;
    backend.emit_object = false;
    sess.stepOne(backend.hooks());
    app.resetCounts();
    backend.resetCounts();
    const route = InputRoute{ .backend = backend.hooks() };
    sess.injectEvent(route, .{ .pointer_down = .{ .x = 300, .y = 200, .button = .left, .mods = .{}, .source = .programmatic } });
    try std.testing.expectEqual(host_mod.InputSource.programmatic, backend.last_source);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"target\":\"stage.viewport\",\"move_to\":[0.2,0.7]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "pointer_busy") != null);
    sess.injectEvent(route, .{ .window_focus = .{ .focused = false } });
    try std.testing.expectEqual(host_mod.InputSource.programmatic, backend.last_source);
    try std.testing.expect(sess.pointer_capture == .none);
    sess.dispatchPointer(backend.hooks(), .wheel, 300, 200, .{ 0, 60 }, 0, .{});
    try std.testing.expectEqual(@as(u32, 1), backend.vp_downs);
    try std.testing.expectEqual(@as(u32, 1), backend.vp_ups);
    try std.testing.expectEqual(@as(u32, 1), backend.vp_wheels);
    try std.testing.expectEqual(@as(u32, 0), app.app_downs);

    // 7. M3: Targeted click on viewport whose `from` point is covered by a non-modal overlay
    //    must return `target_occluded` rather than silently clicking the overlay underneath.
    app.annotate_viewport = true;
    app.show_toast = true;
    sess.stepOne(backend.hooks());
    app.resetCounts();
    backend.resetCounts();
    out.clearRetainingCapacity();
    // notice.bar sits at (200, 200, 200, 48) inside 600x400 -> (0.4, 0.55) = (240, 220)
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.viewport\",\"from\":[0.4,0.55]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"target_occluded\"") != null);
    try std.testing.expectEqual(@as(u32, 0), app.app_downs);
    try std.testing.expectEqual(@as(u32, 0), backend.vp_downs);

    // 8. H3 + L1 + L2 + L3: Viewport drag capture moving out of bounds (x=700 > 600),
    //    multi-button >= 7 without aliasing, secondary button not leaking to app, and
    //    `act` cleanly releasing an in-progress raw viewport drag.
    app.show_toast = false;
    sess.stepOne(backend.hooks());
    app.resetCounts();
    backend.resetCounts();
    sess.dispatchPointer(backend.hooks(), .pointer_down, 300, 200, .{ 0, 0 }, 8, .{});
    sess.dispatchPointer(backend.hooks(), .pointer_down, 700, 200, .{ 0, 0 }, 9, .{}); // out of bounds secondary button
    sess.dispatchPointer(backend.hooks(), .pointer_move, 700, 200, .{ 400, 0 }, 8, .{}); // out of bounds move
    sess.dispatchPointer(backend.hooks(), .pointer_up, 700, 200, .{ 0, 0 }, 8, .{}); // button 9 still held!
    try std.testing.expectEqual(std.meta.Tag(PointerCapture).viewport, std.meta.activeTag(sess.pointer_capture));
    try std.testing.expectEqual(@as(u32, 0), app.app_downs);
    try std.testing.expectEqual(@as(u32, 0), app.app_moves);
    try std.testing.expectEqual(@as(u32, 0), app.app_ups);
    // Interrupting raw drag with `act click` releases held button 9 cleanly before starting the click.
    sess.last_pointer_pos = .{ 300, 200 };
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.viewport\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(std.meta.Tag(PointerCapture).none, std.meta.activeTag(sess.pointer_capture));
    try std.testing.expectEqual(@as(u32, 2), backend.vp_ups); // 1 released raw drag + 1 from act click
    try std.testing.expectEqual(@as(u32, 0), app.app_ups);
    try std.testing.expectEqual(host_mod.InputSource.agent, backend.last_source);
}

test "AgentSession pairs on_batch_begin and on_batch_end across success, error, refusal, empty, and single-step act" {
    const TraceApp = struct {
        events: [16]u8 = undefined,
        event_len: usize = 0,
        begins: u32 = 0,
        ends: u32 = 0,
        last_begin: BatchBegin = .{ .step_count = 0 },
        last_end: BatchEnd = .{ .step_count = 0, .steps_executed = 0, .ok = false },
        value: f32 = 1.0,

        fn push(self: *@This(), ch: u8) void {
            if (self.event_len < self.events.len) {
                self.events[self.event_len] = ch;
                self.event_len += 1;
            }
        }
        fn trace(self: *const @This()) []const u8 {
            return self.events[0..self.event_len];
        }
        fn clearTrace(self: *@This()) void {
            self.event_len = 0;
            self.begins = 0;
            self.ends = 0;
        }
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const sld_id = clay_mod.id("sld.gain");
            const btn_id = clay_mod.id("btn.locked");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = sld_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(120), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(sld_id, .{
                .id = "sld.gain",
                .role = .slider,
                .label = "Gain",
                .value = l.fmt("{d:.1}", .{self.value}),
                .actions = .{ .adjust = true },
            });
            clay_mod.closeElement();
            clay_mod.openElement(.{ .id = btn_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(120), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(btn_id, .{
                .id = "btn.locked",
                .role = .button,
                .label = "Locked",
                .actions = .{ .click = true },
            });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn onAction(raw: *anyopaque, act: SemanticAction) ActionResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.push('A');
            if (std.mem.eql(u8, act.action, "adjust") and std.mem.eql(u8, act.target, "sld.gain")) {
                if (act.delta) |d| self.value += d;
                return .ok;
            }
            return .{ .err = "custom_fail" };
        }
        fn onBatchBegin(raw: *anyopaque, batch: BatchBegin) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.begins += 1;
            self.last_begin = batch;
            self.push('B');
        }
        fn onBatchEnd(raw: *anyopaque, batch: BatchEnd) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.ends += 1;
            self.last_end = batch;
            self.push(if (batch.ok) 'E' else 'F');
        }
    };
    const NullBackend = struct {
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 320, .height = 240, .dpr = 1.0 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
        fn hooks(b: *@This()) BackendHooks {
            return .{ .ctx = b, .render_frame = render, .viewport_info = vp, .resize = resize };
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240 }, testMeasureFixed, null);
    defer layout_ctx.deinit();

    var app = TraceApp{};
    var backend = NullBackend{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = TraceApp.update,
        .layout = TraceApp.layout,
        .on_action = TraceApp.onAction,
        .on_batch_begin = TraceApp.onBatchBegin,
        .on_batch_end = TraceApp.onBatchEnd,
    });
    defer sess.deinit();

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    // 1. Multi-step success: begin before step 0, end after last step.
    try sess.handleCommandJson(
        backend.hooks(),
        "{\"op\":\"act\",\"steps\":[{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":0.5},{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":1.0}]}",
        &out.writer,
    );
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqualStrings("BAAE", app.trace());
    try std.testing.expectEqual(@as(u32, 1), app.begins);
    try std.testing.expectEqual(@as(u32, 1), app.ends);
    try std.testing.expectEqual(@as(usize, 2), app.last_begin.step_count);
    try std.testing.expectEqual(host_mod.InputSource.agent, app.last_begin.source);
    try std.testing.expectEqual(@as(usize, 2), app.last_end.step_count);
    try std.testing.expectEqual(@as(usize, 2), app.last_end.steps_executed);
    try std.testing.expect(app.last_end.ok);
    try std.testing.expectEqual(@as(?usize, null), app.last_end.failed_step);
    try std.testing.expectEqual(@as(?[]const u8, null), app.last_end.error_code);
    try std.testing.expectEqual(host_mod.InputSource.agent, app.last_end.source);

    // 2. Mid-batch failure (consumer returns `.err`) still pairs on_batch_end with ok=false.
    app.clearTrace();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(
        backend.hooks(),
        "{\"op\":\"act\",\"steps\":[{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":0.5},{\"action\":\"boom\"},{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":1.0}]}",
        &out.writer,
    );
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"custom_fail\"") != null);
    try std.testing.expectEqualStrings("BAAF", app.trace());
    try std.testing.expectEqual(@as(u32, 1), app.begins);
    try std.testing.expectEqual(@as(u32, 1), app.ends);
    try std.testing.expectEqual(@as(usize, 3), app.last_end.step_count);
    try std.testing.expectEqual(@as(usize, 1), app.last_end.steps_executed);
    try std.testing.expect(!app.last_end.ok);
    try std.testing.expectEqual(@as(?usize, 1), app.last_end.failed_step);
    try std.testing.expectEqualStrings("custom_fail", app.last_end.error_code.?);

    // 3. Policy refusal mid-batch pairs on_batch_end with ok=false and error_code="action_refused".
    const denyLocked = struct {
        fn allow(_: ?*anyopaque, act: PolicyAction) bool {
            return !std.mem.eql(u8, act.target_id, "btn.locked");
        }
    }.allow;
    sess.setPolicyGate(denyLocked, null);
    defer sess.setPolicyGate(null, null);

    app.clearTrace();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(
        backend.hooks(),
        "{\"op\":\"act\",\"steps\":[{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":0.5},{\"action\":\"click\",\"target\":\"btn.locked\"}]}",
        &out.writer,
    );
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"action_refused\"") != null);
    try std.testing.expectEqualStrings("BAF", app.trace());
    try std.testing.expectEqual(@as(u32, 1), app.begins);
    try std.testing.expectEqual(@as(u32, 1), app.ends);
    try std.testing.expectEqual(@as(usize, 1), app.last_end.steps_executed);
    try std.testing.expect(!app.last_end.ok);
    try std.testing.expectEqual(@as(?usize, 1), app.last_end.failed_step);
    try std.testing.expectEqualStrings("action_refused", app.last_end.error_code.?);

    // 4. Single-step act (no `steps` array) does NOT fire batch hooks.
    app.clearTrace();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":0.5}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqualStrings("A", app.trace());
    try std.testing.expectEqual(@as(u32, 0), app.begins);
    try std.testing.expectEqual(@as(u32, 0), app.ends);

    // 5. Empty `steps: []` does NOT fire batch hooks.
    app.clearTrace();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"steps\":[]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"steps_executed\":0") != null);
    try std.testing.expectEqualStrings("", app.trace());
    try std.testing.expectEqual(@as(u32, 0), app.begins);
    try std.testing.expectEqual(@as(u32, 0), app.ends);

    // 6. 1-element `steps` array fires paired begin + end with step_count=1.
    app.clearTrace();
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"steps\":[{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":0.5}]}", &out.writer);
    try std.testing.expectEqualStrings("BAE", app.trace());
    try std.testing.expectEqual(@as(usize, 1), app.last_begin.step_count);
    try std.testing.expectEqual(@as(usize, 1), app.last_end.steps_executed);
    try std.testing.expect(app.last_end.ok);

    // 7. Malformed batch JSON or non-act command with stray `steps` fires neither hook.
    app.clearTrace();
    out.clearRetainingCapacity();
    try std.testing.expectError(
        error.InvalidActionParam,
        sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"steps\":[123]}", &out.writer),
    );
    try std.testing.expectEqual(@as(u32, 0), app.begins);
    try std.testing.expectEqual(@as(u32, 0), app.ends);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\",\"steps\":[{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":1.0}]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"unknown_field\"") != null);
    try std.testing.expectEqual(@as(u32, 0), app.begins);
    try std.testing.expectEqual(@as(u32, 0), app.ends);

    // 8. Truncated semantic tree on step 0 still pairs begin and end cleanly.
    app.clearTrace();
    out.clearRetainingCapacity();
    sess.semantics.truncated = true;
    try sess.handleCommandJson(
        backend.hooks(),
        "{\"op\":\"act\",\"steps\":[{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":0.5}]}",
        &out.writer,
    );
    try std.testing.expectEqualStrings("BF", app.trace());
    try std.testing.expectEqual(@as(u32, 1), app.begins);
    try std.testing.expectEqual(@as(u32, 1), app.ends);
    try std.testing.expectEqual(@as(usize, 0), app.last_end.steps_executed);
    try std.testing.expectEqual(@as(?usize, 0), app.last_end.failed_step);
    try std.testing.expectEqualStrings("semantic_tree_truncated", app.last_end.error_code.?);
    sess.semantics.truncated = false;

    // 9. `on_batch_end` fires BEFORE response / `include_snapshot` serialization, even if the writer fails.
    const FailingWriter = struct {
        app: *TraceApp,
        ends_observed_at_write: u32 = 0,
        fail: bool = false,
        w: std.Io.Writer,

        fn drain(io_w: *std.Io.Writer, _: []const []const u8, _: usize) std.Io.Writer.Error!usize {
            const self: *@This() = @fieldParentPtr("w", io_w);
            self.ends_observed_at_write = self.app.ends;
            if (self.fail) return error.WriteFailed;
            io_w.end = 0;
            return 1;
        }
    };
    app.clearTrace();
    var w_buf: [1]u8 = undefined;
    var fw = FailingWriter{
        .app = &app,
        .fail = true,
        .w = .{ .vtable = &.{ .drain = FailingWriter.drain }, .buffer = &w_buf },
    };
    try std.testing.expectError(
        error.WriteFailed,
        sess.handleCommandJson(
            backend.hooks(),
            "{\"op\":\"act\",\"include_snapshot\":true,\"steps\":[{\"action\":\"adjust\",\"target\":\"sld.gain\",\"delta\":0.5}]}",
            &fw.w,
        ),
    );
    try std.testing.expectEqual(@as(u32, 1), app.begins);
    try std.testing.expectEqual(@as(u32, 1), app.ends);
    try std.testing.expectEqual(@as(u32, 1), fw.ends_observed_at_write);
    try std.testing.expectEqualStrings("BAE", app.trace());
}

test "AgentSession live-clock sync prevents rewinds while preserving deterministic headless VirtualClock and export_frame restore" {
    const ClockApp = struct {
        live_now: f64 = 42.5,
        last_update_time: f64 = -1.0,
        last_update_dt: f32 = 0.0,
        min_update_time: f64 = std.math.inf(f64),
        update_calls: u32 = 0,
        moving_frames: u32 = 0,
        clicks: u32 = 0,

        fn nowSecs(raw: *anyopaque) f64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.live_now;
        }
        fn update(raw: *anyopaque, dt: f32, time_secs: f64, _: u64) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.update_calls += 1;
            self.last_update_dt = dt;
            self.last_update_time = time_secs;
            if (time_secs < self.min_update_time) self.min_update_time = time_secs;
            if (self.moving_frames > 0) {
                self.moving_frames -= 1;
                return true;
            }
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const btn = clay_mod.id("btn.ok");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(btn, .{ .id = "btn.ok", .role = .button, .label = "OK", .actions = .{ .click = true } });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev == .pointer_down) self.clicks += 1;
        }
    };
    const CaptureBackend = struct {
        fail_capture: bool = false,
        captures: u32 = 0,
        w: i32 = 320,
        h: i32 = 240,
        dpr: f32 = 1.0,

        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(raw: *anyopaque) ViewportInfo {
            const b: *@This() = @ptrCast(@alignCast(raw));
            return .{ .width = b.w, .height = b.h, .dpr = b.dpr };
        }
        fn resize(raw: *anyopaque, nw: i32, nh: i32, ndpr: f32) anyerror!void {
            const b: *@This() = @ptrCast(@alignCast(raw));
            b.w = nw;
            b.h = nh;
            b.dpr = ndpr;
        }
        fn capturePng(raw: *anyopaque, _: []const u8, _: *const semantics_mod.SemanticTree) anyerror!void {
            const b: *@This() = @ptrCast(@alignCast(raw));
            if (b.fail_capture) return error.CaptureFailed;
            b.captures += 1;
        }
        fn hooks(b: *@This()) BackendHooks {
            return .{
                .ctx = b,
                .render_frame = render,
                .viewport_info = vp,
                .resize = resize,
                .capture_png = capturePng,
            };
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240 }, testMeasureFixed, null);
    defer layout_ctx.deinit();

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    // 1. Default headless mode (no `now_secs`, no `syncClock`): bit-identical VirtualClock from 0.0.
    {
        var app = ClockApp{};
        var backend = CaptureBackend{};
        var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
            .ctx = &app,
            .update = ClockApp.update,
            .layout = ClockApp.layout,
        });
        defer sess.deinit();

        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\"} trailing", &out.writer);
        try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"invalid_json\"}\n", out.written());
        try std.testing.expectEqual(@as(u64, 0), sess.clock.frame_index);
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"sn\\u0061p\"}", &out.writer);
        try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_op\"}\n", out.written());
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"sn\\u0061pshot\"} \r\t", &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
        try std.testing.expectEqual(@as(u64, 1), sess.clock.frame_index);
        out.clearRetainingCapacity();
        try std.testing.expectEqual(@as(f64, 0.0), app.last_update_time);
        try std.testing.expectEqual(sess.clock.timeSecs(), sess.timeSecs());
        try std.testing.expectEqual(sess.clock.timeMs(), sess.timeMs());
    }

    // 2. Push mode via `syncClock(42.5)` + invalid/non-monotonic timestamp guards.
    {
        var app = ClockApp{};
        var backend = CaptureBackend{};
        var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
            .ctx = &app,
            .update = ClockApp.update,
            .layout = ClockApp.layout,
            .on_event = ClockApp.onEvent,
        });
        defer sess.deinit();

        // Non-finite and negative values are ignored before any sync.
        sess.syncClock(std.math.nan(f64));
        sess.syncClock(std.math.inf(f64));
        sess.syncClock(-std.math.inf(f64));
        sess.syncClock(-5.0);
        sess.syncClock(-0.0);
        try std.testing.expectEqual(@as(f64, 0.0), sess.timeSecs());

        // Sync to live monotonic wall time 42.5 s; frame_index stays 0 so initial act/snapshot populates semantics.
        sess.syncClock(42.5);
        try std.testing.expectEqual(@as(u64, 0), sess.clock.frame_index);
        try std.testing.expectApproxEqAbs(@as(f64, 42.5), sess.timeSecs(), 1e-9);

        // Backwards and invalid syncs never rewind.
        sess.syncClock(10.0);
        sess.syncClock(std.math.nan(f64));
        sess.syncClock(-1.0);
        try std.testing.expectApproxEqAbs(@as(f64, 42.5), sess.timeSecs(), 1e-9);

        // `act click` runs initial stepOne + press/release ticks without ever rewinding below 42.5 s.
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"btn.ok\"}", &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
        try std.testing.expectEqual(@as(u32, 1), app.clicks);
        try std.testing.expect(app.min_update_time >= 42.5);
        try std.testing.expect(app.last_update_time > 42.5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 60.0), app.last_update_dt, 1e-6);

        // Export frame with explicit time_ms temporarily renders at 1.0s and restores live time_offset_secs + frame_index.
        const pre_frame = sess.clock.frame_index;
        const pre_time = sess.timeSecs();
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"export_frame\",\"time_ms\":1000.0,\"png\":\"f.png\"}", &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
        try std.testing.expect(std.mem.find(u8, out.written(), "\"frame\":61,") != null);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), app.last_update_time, 1e-6);
        try std.testing.expectEqual(pre_frame, sess.clock.frame_index);
        try std.testing.expectApproxEqAbs(pre_time, sess.timeSecs(), 1e-9);

        // Export frame error path also restores both frame_index and time_offset_secs via errdefer.
        backend.fail_capture = true;
        out.clearRetainingCapacity();
        try std.testing.expectError(
            error.CaptureFailed,
            sess.handleCommandJson(backend.hooks(), "{\"op\":\"export_frame\",\"time_ms\":2000.0,\"png\":\"fail.png\"}", &out.writer),
        );
        try std.testing.expectEqual(pre_frame, sess.clock.frame_index);
        try std.testing.expectApproxEqAbs(pre_time, sess.timeSecs(), 1e-9);
        backend.fail_capture = false;

        // Explicit `seek(time_ms: 50000.0)` targets 50.0s (NOT 42.5 + 50.0 = 92.5s!).
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"seek\",\"time_ms\":50000.0}", &out.writer);
        try std.testing.expectApproxEqAbs(@as(f64, 50.0), app.last_update_time, 1e-6);
        try std.testing.expect(sess.timeSecs() >= 50.0 and sess.timeSecs() < 51.0);

        // Huge finite value clamps to MAX_LIVE_TIME_SECS so JSON stays valid and finite.
        sess.syncClock(1.0e300);
        try std.testing.expectApproxEqAbs(MAX_LIVE_TIME_SECS, sess.timeSecs(), 1.0);
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\"}", &out.writer);
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
        parsed.deinit();
    }

    // 3. Pull mode via `AppCallbacks.now_secs`: automatic sync across snapshot, act, settle, and export_frame.
    {
        var app = ClockApp{ .live_now = 42.5 };
        var backend = CaptureBackend{};
        var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
            .ctx = &app,
            .update = ClockApp.update,
            .layout = ClockApp.layout,
            .on_event = ClockApp.onEvent,
            .now_secs = ClockApp.nowSecs,
        });
        defer sess.deinit();

        // Snapshot auto-syncs to 42.5s before first stepOne.
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\"}", &out.writer);
        try std.testing.expectApproxEqAbs(@as(f64, 42.5), app.last_update_time, 1e-6);
        try std.testing.expect(std.mem.find(u8, out.written(), "\"time_ms\":42516.67") != null);

        // Multiple stepOne() calls while live_now stays at 42.5 still advance monotonically without rewinding.
        const t_after_snap = sess.timeSecs();
        app.moving_frames = 2;
        const settled_steps = sess.settle(backend.hooks(), 10);
        try std.testing.expectEqual(@as(u64, 3), settled_steps);
        try std.testing.expect(app.min_update_time >= 42.5);
        try std.testing.expect(sess.timeSecs() > t_after_snap);

        // Live wall clock jumps forward to 60.0s: without stepping, `snapshot` truthfully reports the
        // last rendered frame's time rather than mislabeling stale semantics with 60000.00 ms.
        app.live_now = 60.0;
        const t_before_snap = sess.timeMs();
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\"}", &out.writer);
        var exp_ms_buf: [64]u8 = undefined;
        const exp_ms_str = try std.fmt.bufPrint(&exp_ms_buf, "\"time_ms\":{d:.2}", .{t_before_snap});
        try std.testing.expect(std.mem.find(u8, out.written(), exp_ms_str) != null);

        // Next live stepOne syncs to 60.0s, and subsequent snapshot reflects the new rendered frame.
        sess.stepOne(backend.hooks());
        try std.testing.expectApproxEqAbs(@as(f64, 60.0), app.last_update_time, 1e-6);

        // Export frame WITHOUT time_ms syncs to live clock 65.0s, renders at 65.0s, and preserves 65.0s afterward.
        app.live_now = 65.0;
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"export_frame\",\"png\":\"live.png\"}", &out.writer);
        try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
        try std.testing.expectApproxEqAbs(@as(f64, 65.0), app.last_update_time, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 65.0), sess.timeSecs(), 1e-6);

        // Explicit `seek(time_ms: 1000.0, settle: true)` does not snap back to live_now mid-settle,
        // and an immediate `snapshot` truthfully reports the sought timestamp rather than 65.0s.
        app.moving_frames = 2;
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"seek\",\"time_ms\":1000.0,\"settle\":true,\"max_frames\":10}", &out.writer);
        try std.testing.expect(app.last_update_time >= 1.0 and app.last_update_time < 2.0);
        const sought_ms = sess.timeMs();
        try std.testing.expect(sought_ms >= 1000.0 and sought_ms < 2000.0);

        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend.hooks(), "{\"op\":\"snapshot\"}", &out.writer);
        const exp_sought_str = try std.fmt.bufPrint(&exp_ms_buf, "\"time_ms\":{d:.2}", .{sought_ms});
        try std.testing.expect(std.mem.find(u8, out.written(), exp_sought_str) != null);

        // Subsequent live stepOne automatically resyncs back up to live_now (65.0s).
        sess.stepOne(backend.hooks());
        try std.testing.expectApproxEqAbs(@as(f64, 65.0), app.last_update_time, 1e-6);
    }
}

test "AgentSession reveal keeps the target identity and a press stays with its source" {
    const SwapApp = struct {
        offset: f32 = 0,
        swapped: bool = false,
        downs: u32 = 0,
        moves: u32 = 0,
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn row(sem: *semantics_mod.SemanticTree, name: []const u8, label: []const u8) void {
            const cid = clay_mod.id(name);
            clay_mod.openElement(.{ .id = cid, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(cid, .{ .id = name, .role = .button, .label = label, .actions = .{ .click = true } });
            clay_mod.closeElement();
        }
        fn layout(raw: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .layoutDirection = clay_mod.c.CLAY_TOP_TO_BOTTOM } });
            clay_mod.openElement(.{ .id = clay_mod.id("panel"), .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(40) }, .layoutDirection = clay_mod.c.CLAY_TOP_TO_BOTTOM }, .clip = .{ .vertical = true, .childOffset = .{ .x = 0, .y = -self.offset } } });
            row(sem, "row.filler", "Filler");
            row(sem, "row.target", if (self.swapped) "Row" else "Target");
            clay_mod.closeElement();
            row(sem, "decoy", if (self.swapped) "Target" else "Decoy"); // always visible
            clay_mod.closeElement();
        }
        fn reveal(raw: *anyopaque, _: *const semantics_mod.ResolvedNode) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.offset = 40;
            self.swapped = true; // the label now names a different, visible node
            return true;
        }
        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev == .pointer_down) self.downs += 1;
            if (ev == .pointer_move) self.moves += 1;
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 320, .height = 240, .dpr = 1 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
    };
    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240 }, testMeasureFixed, null);
    defer layout_ctx.deinit();
    var app = SwapApp{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{ .ctx = &app, .update = SwapApp.update, .layout = SwapApp.layout, .on_event = SwapApp.onEvent, .scroll_into_view = SwapApp.reveal });
    defer sess.deinit();
    const backend = BackendHooks{ .ctx = &app, .render_frame = SwapApp.render, .viewport_info = SwapApp.vp, .resize = SwapApp.resize };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"Target\"}", &out.writer);
    try std.testing.expect(app.swapped);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"error\":\"target_not_found\"") != null);
    try std.testing.expectEqual(@as(u32, 0), app.downs);

    const route = InputRoute{ .backend = backend };
    sess.injectEvent(route, .{ .pointer_down = .{ .x = 10, .y = 10, .button = .left, .mods = .{}, .source = .user } });
    sess.injectEvent(route, .{ .pointer_move = .{ .x = 20, .y = 10, .dx = 10, .dy = 0, .source = .programmatic } });
    try std.testing.expectEqual(@as(u32, 0), app.moves); // another source cannot steer a held press
    sess.injectEvent(route, .{ .pointer_move = .{ .x = 30, .y = 10, .dx = 10, .dy = 0, .source = .user } });
    sess.injectEvent(route, .{ .pointer_up = .{ .x = 30, .y = 10, .button = .left, .mods = .{}, .source = .user } });
    try std.testing.expectEqual(@as(u32, 1), app.moves);
    try std.testing.expect(sess.pointer_capture == .none);
}

test "AgentSession rejects unknown NDJSON fields, accepts probes alias, and reports capabilities" {
    const CapApp = struct {
        clicks: u32 = 0,
        value: []const u8 = "a",
        show_extra: bool = false,
        hide_secret: bool = false,
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const btn = clay_mod.id("btn");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(20) } } });
            sem.annotate(btn, .{ .id = "btn", .role = .button, .value = self.value, .actions = .{ .click = true } });
            clay_mod.closeElement();
            const sec = clay_mod.id("sec");
            clay_mod.openElement(.{ .id = sec, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(20) } } });
            sem.annotate(sec, .{ .id = "sec", .role = .input, .value = "s3cr3t", .privacy = if (self.hide_secret) .hidden else .secret });
            clay_mod.closeElement();
            if (self.show_extra) {
                const extra = clay_mod.id("extra");
                clay_mod.openElement(.{ .id = extra, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(20) } } });
                sem.annotate(extra, .{ .id = "extra", .role = .text, .value = "new" });
                clay_mod.closeElement();
            }
            clay_mod.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev != .pointer_down) return;
            self.clicks += 1;
            if (self.clicks == 1) {
                self.value = "b";
                self.show_extra = true;
            } else {
                self.show_extra = false;
                self.hide_secret = true;
            }
        }
        fn onAction(_: *anyopaque, _: SemanticAction) ActionResult {
            return .ok;
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 80, .height = 40, .dpr = 1 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
        fn capture(_: *anyopaque, _: []const u8, _: *const semantics_mod.SemanticTree) anyerror!void {}
        fn probe(_: *anyopaque, _: i32, _: i32, _: *const semantics_mod.SemanticTree) [4]u8 {
            return .{ 1, 2, 3, 4 };
        }
        fn both(_: *anyopaque, _: []const u8, probes: []const [2]i32, out_pixels: [][4]u8, _: *const semantics_mod.SemanticTree) anyerror!void {
            for (probes, 0..) |_, i| out_pixels[i] = .{ 9, 8, 7, 6 };
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 80, .height = 40 }, testMeasureFixed, null);
    defer layout_ctx.deinit();
    var app = CapApp{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = CapApp.update,
        .layout = CapApp.layout,
        .on_event = CapApp.onEvent,
        .on_action = CapApp.onAction,
    });
    defer sess.deinit();
    const backend = BackendHooks{
        .ctx = &app,
        .render_frame = CapApp.render,
        .viewport_info = CapApp.vp,
        .resize = CapApp.resize,
        .capture_png = CapApp.capture,
        .probe_pixel = CapApp.probe,
        .capture_png_and_probe = CapApp.both,
    };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    try sess.handleCommandJson(backend, "{\"op\":\"snapshot\",\"nope\":1}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"btn\",\"zzz\":true}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"steps\":[{\"action\":\"click\",\"target\":\"btn\",\"oops\":1}]}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"seek\",\"frames\":1,\"png\":\"x.png\"}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"resize\",\"width\":80,\"height\":40,\"foo\":1}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"export_frame\",\"png\":\"x.png\",\"probe\":[[1,1]]}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"snapshot\",\"probes\":[[1,2]]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"probes\":[[1,2,3,4]]") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"capabilities\":{\"events\":true,\"actions\":true,\"capture\":true,\"probe\":true,\"scroll_into_view\":false,\"explain\":false,\"verify_paint\":false}") != null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"snapshot\",\"probe\":[[1,2]],\"probes\":[[3,4]]}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"duplicate_field\"}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"snapshot\",\"png\":\"both.png\",\"probes\":[[4,5]]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"probes\":[[9,8,7,6]]") != null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"btn\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"id\":\"btn\"") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"value\":\"b\"") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"id\":\"extra\",\"added\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "s3cr3t") == null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"btn\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"id\":\"extra\",\"removed\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"id\":\"sec\",\"removed\":true") != null);
}

test "AgentSession enforces max_ticks_per_command and strict delivery" {
    const TickApp = struct {
        begins: u32 = 0,
        ends: u32 = 0,
        last_ok: bool = true,
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const box = clay_mod.id("box");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = box, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(20) } } });
            sem.annotate(box, .{ .id = "box", .role = .button, .actions = .{ .click = true, .drag = true } });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn begin(raw: *anyopaque, _: BatchBegin) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.begins += 1;
        }
        fn end(raw: *anyopaque, batch: BatchEnd) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.ends += 1;
            self.last_ok = batch.ok;
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 80, .height = 40, .dpr = 1 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
    };
    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 80, .height = 40 }, testMeasureFixed, null);
    defer layout_ctx.deinit();
    var app = TickApp{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = TickApp.update,
        .layout = TickApp.layout,
        .on_batch_begin = TickApp.begin,
        .on_batch_end = TickApp.end,
    });
    defer sess.deinit();
    const backend = BackendHooks{ .ctx = &app, .render_frame = TickApp.render, .viewport_info = TickApp.vp, .resize = TickApp.resize };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    sess.stepOne(backend);
    sess.setMaxTicksPerCommand(2);
    try sess.handleCommandJson(backend, "{\"op\":\"seek\",\"frames\":8}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "tick_budget_exceeded") != null);
    try std.testing.expectEqual(@as(u64, 1), sess.clock.frame_index);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"drag\",\"target\":\"box\",\"dx\":10,\"steps\":8}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "tick_budget_exceeded") != null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"steps\":[{\"action\":\"click\",\"target\":\"box\"},{\"action\":\"click\",\"target\":\"box\"}]}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "tick_budget_exceeded") != null);
    try std.testing.expectEqual(app.begins, app.ends);
    try std.testing.expect(!app.last_ok);

    sess.setMaxTicksPerCommand(0);
    sess.setStrictDelivery(true);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"key\",\"key\":\"k\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "events_unsupported") != null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"text\",\"text\":\"hi\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "events_unsupported") != null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"key\",\"key\":\"not-a-key\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "unknown_key") != null);
}

test "injectEvent preserves x1/x2 side buttons, tick budget rejects before events, and duplicate IDs do not fake removals" {
    const App = struct {
        events: usize = 0,
        last_btn: ?host_mod.MouseButton = null,
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            const id1 = clay_mod.id("box1");
            clay_mod.openElement(.{ .id = id1, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(id1, .{ .id = "dup", .role = .button, .label = "One", .actions = .{ .click = true, .drag = true } });
            clay_mod.closeElement();
            const id2 = clay_mod.id("box2");
            clay_mod.openElement(.{ .id = id2, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(id2, .{ .id = "dup", .role = .button, .label = "Two", .actions = .{ .click = true } });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.events += 1;
            switch (ev) {
                .pointer_down => |p| self.last_btn = p.button,
                else => {},
            }
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 100, .height = 60, .dpr = 1 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 100, .height = 60 }, testMeasureFixed, null);
    defer layout_ctx.deinit();
    var app = App{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
    });
    defer sess.deinit();
    const backend = BackendHooks{ .ctx = &app, .render_frame = App.render, .viewport_info = App.vp, .resize = App.resize };
    sess.stepOne(backend);

    // Side mouse buttons .x1 and .x2 arrive intact (never clamped to .right).
    sess.injectEvent(.{ .backend = backend }, .{ .pointer_down = .{ .x = 10, .y = 10, .button = .x1, .mods = .{} } });
    try std.testing.expectEqual(host_mod.MouseButton.x1, app.last_btn.?);
    sess.injectEvent(.{ .backend = backend }, .{ .pointer_up = .{ .x = 10, .y = 10, .button = .x1, .mods = .{} } });
    sess.injectEvent(.{ .backend = backend }, .{ .pointer_down = .{ .x = 10, .y = 10, .button = .x2, .mods = .{} } });
    try std.testing.expectEqual(host_mod.MouseButton.x2, app.last_btn.?);
    sess.injectEvent(.{ .backend = backend }, .{ .pointer_up = .{ .x = 10, .y = 10, .button = .x2, .mods = .{} } });

    // Pre-checked tick budget delivers zero events when a click (needs 2) exceeds budget 1.
    app.events = 0;
    sess.setMaxTicksPerCommand(1);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"One\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "tick_budget_exceeded") != null);
    try std.testing.expectEqual(@as(usize, 0), app.events);

    // Duplicate semantic IDs still on screen must not be reported as removed.
    sess.setMaxTicksPerCommand(0);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"key\",\"key\":\"a\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"removed\":true") == null);
}

test "AgentSession query/wait/assert, app quiescence, and wider semantic changes" {
    const App = struct {
        clicks: u32 = 0,
        busy: bool = false,
        secret: []const u8 = "s3cr3t-value",
        show_secret: bool = true,
        hide_btn: bool = false,

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn quiescent(raw: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return !self.busy;
        }
        fn layout(raw: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const root = clay_mod.id("root");
            clay_mod.openElement(.{ .id = root, .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            sem.annotate(root, .{ .id = "panel", .role = .panel });
            if (!self.hide_btn) {
                const btn = clay_mod.id("nav.save");
                clay_mod.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(80), .height = clay_mod.sizingFixed(24) } } });
                sem.annotate(btn, .{
                    .id = "nav.save",
                    .role = .button,
                    .label = "Save",
                    .value = "go",
                    .actions = .{ .click = true },
                    .parent_id = "internal.flag",
                    .value_min = 0,
                    .value_max = 1,
                    .value_now = 0.25,
                    .checked = false,
                    .selected = true,
                });
                clay_mod.closeElement();
            }
            if (self.show_secret) {
                const sec = clay_mod.id("api.token");
                clay_mod.openElement(.{ .id = sec, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(80), .height = clay_mod.sizingFixed(24) } } });
                sem.annotate(sec, .{
                    .id = "api.token",
                    .role = .input,
                    .label = "Token",
                    .value = self.secret,
                    .privacy = .secret,
                    .value_min = 0,
                    .value_max = 99,
                    .value_now = 42,
                    .checked = true,
                    .selected = false,
                });
                clay_mod.closeElement();
            }
            const hid = clay_mod.id("internal.flag");
            clay_mod.openElement(.{ .id = hid, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(80), .height = clay_mod.sizingFixed(24) } } });
            sem.annotate(hid, .{ .id = "internal.flag", .role = .text, .label = "Flag", .value = "hidden-secret", .privacy = .hidden });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev != .pointer_down) return;
            self.clicks += 1;
            self.hide_btn = true;
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 160, .height = 80, .dpr = 1 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 160, .height = 80 }, testMeasureFixed, null);
    defer layout_ctx.deinit();
    var app = App{};
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
        .is_quiescent = App.quiescent,
    });
    defer sess.deinit();
    const backend = BackendHooks{ .ctx = &app, .render_frame = App.render, .viewport_info = App.vp, .resize = App.resize };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    try sess.handleCommandJson(backend, "{\"op\":\"query\",\"role\":\"button\",\"text\":\"Save\",\"id_prefix\":\"nav.\",\"visible\":true}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"id\":\"nav.save\"") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "internal.flag") == null);
    try std.testing.expect(std.mem.find(u8, out.written(), "s3cr3t-value") == null);
    for ([_][]const u8{ "\"parent_id\":\"panel\"", "\"value_min\":0", "\"value_max\":1", "\"value_now\":0.25", "\"checked\":false", "\"selected\":true" }) |field| {
        try std.testing.expect(std.mem.find(u8, out.written(), field) != null);
    }

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"query\",\"role\":\"input\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "s3cr3t-value") == null);
    try std.testing.expect(std.mem.find(u8, out.written(), "[redacted]") != null);
    for ([_][]const u8{ "\"parent_id\"", "\"value_min\"", "\"value_max\"", "\"value_now\"", "\"checked\"", "\"selected\"" }) |field| {
        try std.testing.expect(std.mem.find(u8, out.written(), field) == null);
    }

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"query\",\"include_hidden\":true,\"limit\":20}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "internal.flag") == null);
    try std.testing.expect(std.mem.find(u8, out.written(), "hidden-secret") == null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"query\",\"nope\":1}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"assert\",\"target\":\"Save\",\"exists\":true,\"role\":\"button\",\"label\":\"Save\",\"visible\":true}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"assert\",\"target\":\"Save\",\"focused\":true}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "assertion_failed") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "focused") != null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"assert\",\"extra\":1,\"target\":\"Save\"}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());

    app.busy = true;
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"wait\",\"until\":\"settled\",\"max_frames\":3}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "wait_timeout") != null);

    app.busy = false;
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"wait\",\"until\":\"exists\",\"target\":\"Save\",\"max_frames\":4}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"wait\",\"until\":\"settled\",\"foo\":1}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"unknown_field\"}\n", out.written());

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"Save\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"removed\":true") != null);

    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"wait\",\"until\":\"gone\",\"target\":\"nav.save\",\"max_frames\":4}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);

    // Read-only query/assert must observe via renderCurrent without advancing frame index.
    var ro_app = App{};
    var ro_sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &ro_app,
        .update = App.update,
        .layout = App.layout,
        .is_quiescent = App.quiescent,
    });
    defer ro_sess.deinit();
    const ro_backend = BackendHooks{ .ctx = &ro_app, .render_frame = App.render, .viewport_info = App.vp, .resize = App.resize };
    out.clearRetainingCapacity();
    try ro_sess.handleCommandJson(ro_backend, "{\"op\":\"query\",\"role\":\"button\"}", &out.writer);
    try std.testing.expectEqual(@as(u64, 0), ro_sess.clock.frame_index);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"id\":\"nav.save\"") != null);

    // Truncated semantic tree must fail closed on absence predicates and mark query truncated.
    ro_sess.semantics.truncated = true;
    out.clearRetainingCapacity();
    try ro_sess.handleCommandJson(ro_backend, "{\"op\":\"query\",\"role\":\"button\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"truncated\":true") != null);
    out.clearRetainingCapacity();
    try ro_sess.handleCommandJson(ro_backend, "{\"op\":\"assert\",\"target\":\"missing\",\"exists\":false}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"semantic_tree_truncated\"}\n", out.written());
    out.clearRetainingCapacity();
    try ro_sess.handleCommandJson(ro_backend, "{\"op\":\"wait\",\"until\":\"gone\",\"target\":\"missing\",\"max_frames\":0}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"semantic_tree_truncated\"}\n", out.written());
}

test "AgentSession tracks present_ordinal and stages explain and verify_paint replies" {
    const App = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const btn = clay_mod.id("btn");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(20) } } });
            sem.annotate(btn, .{ .id = "btn", .role = .button, .label = "Go", .actions = .{ .click = true } });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) ViewportInfo {
            return .{ .width = 80, .height = 40, .dpr = 1, .draws = 3 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
        const Obs = struct {
            last: ?FrameObservation = null,
            count: u32 = 0,
            fn on(raw: *anyopaque, obs: FrameObservation, _: *const semantics_mod.SemanticTree) void {
                const self: *@This() = @ptrCast(@alignCast(raw));
                self.last = obs;
                self.count += 1;
            }
        };
        fn explain(_: *anyopaque, x: i32, y: i32, _: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) anyerror!void {
            try writer.print("{{\"x\":{d},\"y\":{d}}}", .{ x, y });
        }
        fn verify(_: *anyopaque, _: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) anyerror!void {
            try writer.writeAll("{\"ok\":true}");
        }
        fn verifyWithOpts(_: *anyopaque, _: *const semantics_mod.SemanticTree, params: VerifyPaintParams, writer: *std.Io.Writer) anyerror!void {
            try writer.print("{{\"ok\":true,\"min_contrast\":{d:.1},\"min_body_contrast\":{d:.1},\"max_clipped\":{d:.2}}}", .{
                params.min_contrast orelse 3.0,
                params.min_body_contrast orelse 0.0,
                params.max_clipped orelse 0.1,
            });
        }
        fn failExplain(ctx: *anyopaque, _: i32, _: i32, sem: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) anyerror!void {
            return failVerify(ctx, sem, writer);
        }
        fn failVerify(_: *anyopaque, _: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) anyerror!void {
            try writer.writeAll("{\"partial\":");
            return error.PaintHookFailed;
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 80, .height = 40 }, testMeasureFixed, null);
    defer layout_ctx.deinit();
    var dummy: u8 = 0;
    var sess = AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &dummy,
        .update = App.update,
        .layout = App.layout,
    });
    defer sess.deinit();
    var obs = App.Obs{};
    var backend = BackendHooks{
        .ctx = &dummy,
        .render_frame = App.render,
        .viewport_info = App.vp,
        .resize = App.resize,
        .on_frame_observed = App.Obs.on,
        .observe_ctx = &obs,
    };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    sess.renderCurrent(backend);
    try std.testing.expectEqual(@as(u64, 1), sess.present_ordinal);
    try std.testing.expectEqual(@as(u32, 1), obs.count);
    try std.testing.expectEqual(@as(u64, 0), obs.last.?.sim_index);
    try std.testing.expectEqual(@as(u64, 0), obs.last.?.session_cursor);
    try std.testing.expectEqual(@as(u32, 3), obs.last.?.draws);

    sess.stepOne(backend);
    try std.testing.expectEqual(@as(u64, 2), sess.present_ordinal);
    try std.testing.expectEqual(@as(u64, 0), obs.last.?.sim_index);
    try std.testing.expectEqual(@as(u64, 1), obs.last.?.session_cursor);
    try std.testing.expectEqual(@as(u64, 1), sess.clock.frame_index);

    try sess.handleCommandJson(backend, "{\"op\":\"explain\",\"x\":10,\"y\":4}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"explain_unsupported\"}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"verify_paint\"}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"verify_paint_unsupported\"}\n", out.written());

    backend.explain_pixel = App.explain;
    backend.verify_paint = App.verify;
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"explain\",\"x\":10,\"y\":4}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"explain\":{\"x\":10,\"y\":4}") != null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"verify_paint\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"paint\":{\"ok\":true}") != null);

    // Legacy verify_paint hook fails closed when threshold overrides are supplied.
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"verify_paint\",\"min_body_contrast\":4.5}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"verify_paint_options_unsupported\"}\n", out.written());

    // verify_paint_with_options handles thresholded calls while plain verify_paint keeps legacy precedence.
    backend.verify_paint_with_options = App.verifyWithOpts;
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"verify_paint\"}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":true,\"paint\":{\"ok\":true}}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"verify_paint\",\"min_contrast\":3.5,\"min_body_contrast\":4.5,\"max_clipped\":0.25}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"min_contrast\":3.5,\"min_body_contrast\":4.5,\"max_clipped\":0.25") != null);
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"verify_paint\",\"min_contrast\":0.5}", &out.writer);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"invalid_paint_param\"}\n", out.written());
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"snapshot\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"explain\":true,\"verify_paint\":true") != null);
    backend.verify_paint_with_options = null;

    backend.explain_pixel = App.failExplain;
    backend.verify_paint = App.failVerify;
    for ([_][]const u8{ "{\"op\":\"explain\",\"x\":10,\"y\":4}", "{\"op\":\"verify_paint\"}" }) |request| {
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend, request, &out.writer);
        try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"PaintHookFailed\"}\n", out.written());
        sess.semantics.truncated = true;
        out.clearRetainingCapacity();
        try sess.handleCommandJson(backend, request, &out.writer);
        try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"semantic_tree_truncated\"}\n", out.written());
        sess.semantics.truncated = false;
    }
}

test {
    _ = interaction_trace;
}
