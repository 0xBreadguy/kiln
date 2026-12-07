//! Renderer-agnostic agent protocol engine (`snapshot / act / seek / resize / export_frame`),
//! decoupled from EGL/GL so `HeadlessDriver`, pure-CPU `CpuDriver`, and live interactive hosts
//! share one deterministic semantic actuation and privacy-masking contract.
const std = @import("std");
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
    target_id: []const u8,
    role: ?semantics_mod.Role,
    label: []const u8,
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
    /// Optional live-host monotonic clock returning elapsed seconds (`>= 0`). When set,
    /// `AgentSession` monotonically syncs its clock floor before stepping frames so live
    /// interactive hosts do not rewind `time_secs` to `0.0` (explicit `seek`/`export_frame`
    /// `time_ms` requests still target their requested timestamp). Drive subsequent host frames
    /// with `@max(elapsed_secs, session.timeSecs())` after `pollOnce()`. Leave `null` in headless
    /// mode for 100% deterministic `VirtualClock` timing.
    now_secs: ?*const fn (ctx: *anyopaque) f64 = null,
};

pub const ViewportInfo = struct {
    width: i32,
    height: i32,
    dpr: f32,
    draws: usize = 0,
    vram_bytes: usize = 0,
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
};

pub const StepSpec = struct {
    action_buf: [32]u8 = undefined,
    action: []const u8 = "",
    target: ?[]u8 = null,
    key_name: ?[]u8 = null,
    text: ?[]u8 = null,
    value: ?[]u8 = null,
    delta: ?f32 = null,
    mods: host_mod.Modifiers = .{},
    dx: f32 = 0,
    dy: f32 = 0,
    steps: u32 = 1,
    from_uv: [2]f32 = .{ 0.5, 0.5 },
    args: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *StepSpec, a: std.mem.Allocator) void {
        inline for (.{ self.target, self.key_name, self.text, self.value }) |s| if (s) |p| a.free(p);
        for (self.args.items) |arg| a.free(arg);
        self.args.deinit(a);
    }
};

const NodeSnap = struct {
    id: []u8,
    value: []u8,
    focused: bool,
    visible: bool,
};

const SemanticDiff = struct {
    allocator: std.mem.Allocator,
    before: std.ArrayList(NodeSnap) = .empty,

    fn capture(allocator: std.mem.Allocator, sem: *const semantics_mod.SemanticTree) !SemanticDiff {
        var diff = SemanticDiff{ .allocator = allocator };
        errdefer diff.deinit();
        for (sem.nodes.items) |n| {
            if (n.privacy == .hidden) continue;
            const id_copy = try allocator.dupe(u8, n.id);
            errdefer allocator.free(id_copy);
            const raw_val = if (n.privacy == .secret) semantics_mod.REDACTED_VALUE else n.value;
            const val_copy = try allocator.dupe(u8, raw_val);
            errdefer allocator.free(val_copy);
            try diff.before.append(allocator, .{
                .id = id_copy,
                .value = val_copy,
                .focused = n.focused,
                .visible = n.visible,
            });
        }
        return diff;
    }

    fn deinit(self: *SemanticDiff) void {
        for (self.before.items) |item| {
            self.allocator.free(item.id);
            self.allocator.free(item.value);
        }
        self.before.deinit(self.allocator);
    }

    fn findBefore(self: *const SemanticDiff, id: []const u8) ?NodeSnap {
        for (self.before.items) |item| {
            if (std.mem.eql(u8, item.id, id)) return item;
        }
        return null;
    }

    fn writeChangesJson(self: *const SemanticDiff, after: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) !void {
        try writer.writeByte('[');
        var first = true;
        for (after.nodes.items) |n| {
            if (n.privacy == .hidden) continue;
            const cur_val = if (n.privacy == .secret) semantics_mod.REDACTED_VALUE else n.value;
            if (self.findBefore(n.id)) |prev| {
                const val_changed = !std.mem.eql(u8, prev.value, cur_val);
                const foc_changed = prev.focused != n.focused;
                const vis_changed = prev.visible != n.visible;
                if (!val_changed and !foc_changed and !vis_changed) continue;
                if (!first) try writer.writeByte(',');
                first = false;
                try writer.writeAll("{\"id\":");
                try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
                if (val_changed) {
                    try writer.writeAll(",\"value\":");
                    try std.json.Stringify.encodeJsonString(cur_val, .{}, writer);
                }
                if (foc_changed) try writer.print(",\"focused\":{}", .{n.focused});
                if (vis_changed) try writer.print(",\"visible\":{}", .{n.visible});
                try writer.writeByte('}');
            } else {
                if (!first) try writer.writeByte(',');
                first = false;
                try writer.writeAll("{\"id\":");
                try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
                try writer.writeAll(",\"added\":true,\"value\":");
                try std.json.Stringify.encodeJsonString(cur_val, .{}, writer);
                try writer.print(",\"focused\":{},\"visible\":{}}}", .{ n.focused, n.visible });
            }
        }
        for (self.before.items) |prev| {
            var still_present = false;
            for (after.nodes.items) |n| {
                if (n.privacy != .hidden and std.mem.eql(u8, n.id, prev.id)) {
                    still_present = true;
                    break;
                }
            }
            if (!still_present) {
                if (!first) try writer.writeByte(',');
                first = false;
                try writer.writeAll("{\"id\":");
                try std.json.Stringify.encodeJsonString(prev.id, .{}, writer);
                try writer.writeAll(",\"removed\":true}");
            }
        }
        try writer.writeByte(']');
    }
};

pub fn validateViewport(width: i32, height: i32, dpr: f32) !f32 {
    if (width <= 0 or height <= 0 or width > MAX_VIEWPORT_DIM or height > MAX_VIEWPORT_DIM) {
        return error.InvalidDimensions;
    }
    const pixels = @as(u64, @intCast(width)) * @as(u64, @intCast(height));
    if (pixels > MAX_VIEWPORT_PIXELS) return error.InvalidDimensions;
    if (!std.math.isFinite(dpr) or dpr < MIN_VIEWPORT_DPR or dpr > MAX_VIEWPORT_DPR) return error.InvalidDimensions;
    return dpr;
}

fn colorToRgba8(c: [4]f32) [4]u8 {
    return .{
        @intFromFloat(@round(std.math.clamp(c[0], 0.0, 1.0) * 255.0)),
        @intFromFloat(@round(std.math.clamp(c[1], 0.0, 1.0) * 255.0)),
        @intFromFloat(@round(std.math.clamp(c[2], 0.0, 1.0) * 255.0)),
        @intFromFloat(@round(std.math.clamp(c[3], 0.0, 1.0) * 255.0)),
    };
}

fn secretHatchPixel(px: usize, py: usize) [4]u8 {
    const hi = ((px ^ py) & 4) != 0;
    return if (hi) .{ 0x26, 0x26, 0x2e, 0xff } else .{ 0x18, 0x18, 0x1c, 0xff };
}

fn nodePhysicalRect(n: semantics_mod.ResolvedNode, width: i32, height: i32, dpr: f32) ?[4]usize {
    if (!n.visible or width <= 0 or height <= 0) return null;
    const scale = @max(dpr, 0.001);
    const x0_f = @floor(n.visible_bounds.x * scale);
    const y0_f = @floor(n.visible_bounds.y * scale);
    const x1_f = @ceil((n.visible_bounds.x + n.visible_bounds.w) * scale);
    const y1_f = @ceil((n.visible_bounds.y + n.visible_bounds.h) * scale);
    const fw: f32 = @floatFromInt(width);
    const fh: f32 = @floatFromInt(height);
    const x0: usize = @intFromFloat(std.math.clamp(x0_f, 0.0, fw));
    const y0: usize = @intFromFloat(std.math.clamp(y0_f, 0.0, fh));
    const x1: usize = @intFromFloat(std.math.clamp(x1_f, 0.0, fw));
    const y1: usize = @intFromFloat(std.math.clamp(y1_f, 0.0, fh));
    if (x1 <= x0 or y1 <= y0) return null;
    return .{ x0, y0, x1, y1 };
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
    if (sem.truncated) {
        if (width <= 0 or height <= 0) {
            @memset(rgba_top_down, 0);
            return;
        }
        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const px_count = std.math.mul(usize, uw, uh) catch {
            @memset(rgba_top_down, 0);
            return;
        };
        const byte_count = std.math.mul(usize, px_count, 4) catch {
            @memset(rgba_top_down, 0);
            return;
        };
        if (rgba_top_down.len < byte_count) {
            @memset(rgba_top_down, 0);
            return;
        }
        for (0..uh) |py| {
            const row_off = py * uw * 4;
            for (0..uw) |px| {
                const col = secretHatchPixel(px, py);
                @memcpy(rgba_top_down[row_off + px * 4 ..][0..4], &col);
            }
        }
        return;
    }

    if (width <= 0 or height <= 0) return;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const px_count = std.math.mul(usize, uw, uh) catch return;
    const byte_count = std.math.mul(usize, px_count, 4) catch return;
    if (rgba_top_down.len < byte_count) return;

    const bg = colorToRgba8(clear_color);

    for (sem.nodes.items) |n| {
        if (n.privacy == .public) continue;
        const rect = nodePhysicalRect(n, width, height, dpr) orelse continue;
        for (rect[1]..rect[3]) |py| {
            const row_off = py * uw * 4;
            for (rect[0]..rect[2]) |px| {
                const col = if (n.privacy == .hidden) bg else secretHatchPixel(px, py);
                @memcpy(rgba_top_down[row_off + px * 4 ..][0..4], &col);
            }
        }
    }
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

const PointerCapture = enum(u8) { none, viewport, app };

pub const AgentSession = struct {
    allocator: std.mem.Allocator,
    layout_ctx: *clay_mod.LayoutContext,
    semantics: semantics_mod.SemanticTree,
    clock: clock_mod.VirtualClock,
    /// Non-negative monotonic floor offset applied over `clock.timeSecs()` for live interactive hosts.
    /// Remains `0.0` in pure headless sessions so `VirtualClock` timing is bit-identical.
    time_offset_secs: f64 = 0.0,
    pacer: loop_mod.FramePacer = .{},
    app: AppCallbacks,
    settled: bool = false,
    allow: ?AllowFn = null,
    allow_ctx: ?*anyopaque = null,
    pointer_capture: PointerCapture = .none,
    pressed_buttons: std.StaticBitSet(256) = .empty,
    last_pointer_pos: [2]f32 = .{ 0, 0 },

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
    /// After polling agent commands that may step multiple frames, live hosts should pass
    /// `@max(elapsed_secs, session.timeSecs())` to their own `update()` loop so host frames never
    /// step backwards behind multi-tick agent commands.
    pub fn syncClock(self: *AgentSession, live_time_secs: f64) void {
        if (!std.math.isFinite(live_time_secs) or live_time_secs < 0.0) return;
        const clamped = @min(live_time_secs, MAX_LIVE_TIME_SECS);
        const cur = self.timeSecs();
        if (clamped <= cur) return;
        const base = self.clock.timeSecs();
        self.time_offset_secs = @max(0.0, clamped - base);
    }

    fn syncFromLiveClock(self: *AgentSession) void {
        if (self.app.now_secs) |now_fn| {
            self.syncClock(now_fn(self.app.ctx));
        }
    }

    pub fn stepOne(self: *AgentSession, backend: BackendHooks) void {
        self.syncFromLiveClock();
        self.stepOneUnsynced(backend);
    }

    fn stepOneUnsynced(self: *AgentSession, backend: BackendHooks) void {
        const dt = self.clock.dtSecs();
        const moving = self.app.update(self.app.ctx, dt, self.timeSecs(), self.clock.frame_index);
        self.settled = !moving;
        self.renderCurrent(backend);
        self.clock.step(1);
    }

    /// Re-layouts and renders the current frame without advancing simulation or virtual clock.
    pub fn renderCurrent(self: *AgentSession, backend: BackendHooks) void {
        self.layout_ctx.beginLayout();
        self.semantics.reset();
        self.app.layout(self.app.ctx, self.layout_ctx, &self.semantics);
        const cmds = self.layout_ctx.endLayout();
        self.semantics.resolve(self.layout_ctx);
        backend.render_frame(backend.ctx, cmds, &self.semantics);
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

    fn parseModsArray(cur: *cursor_mod.Cursor) !host_mod.Modifiers {
        var mods: host_mod.Modifiers = .{};
        if (!try cur.begin('[')) return mods;
        var arr = cursor_mod.Array{};
        var buf: [16]u8 = undefined;
        while (try cur.nextElement(&arr)) {
            const tok = try (try cur.text()).view(&buf);
            if (std.ascii.eqlIgnoreCase(tok, "ctrl") or std.ascii.eqlIgnoreCase(tok, "control")) mods.ctrl = true;
            if (std.ascii.eqlIgnoreCase(tok, "shift")) mods.shift = true;
            if (std.ascii.eqlIgnoreCase(tok, "alt") or std.ascii.eqlIgnoreCase(tok, "option")) mods.alt = true;
            if (std.ascii.eqlIgnoreCase(tok, "super") or std.ascii.eqlIgnoreCase(tok, "cmd") or std.ascii.eqlIgnoreCase(tok, "meta")) mods.super = true;
        }
        return mods;
    }

    fn parseArgsArray(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor, out: *std.ArrayList([]u8)) !void {
        if (!try cur.begin('[')) return;
        var arr = cursor_mod.Array{};
        while (try cur.nextElement(&arr)) {
            if (out.items.len >= MAX_ACTION_ARGS) return error.TooManyArgs;
            if (try cur.optString()) |s| {
                try out.append(allocator, s);
            }
        }
    }

    fn parseStepObject(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor) !StepSpec {
        const StepField = enum { action, target, ref, key, text, value, delta, mods, dx, dy, steps, from, args };
        var spec: StepSpec = .{};
        errdefer spec.deinit(allocator);
        var obj = cursor_mod.Object{};
        defer obj.deinit(allocator);
        while (try cur.field(StepField, &obj)) |f| switch (f) {
            .action => spec.action = try (try cur.text()).view(&spec.action_buf),
            .target, .ref => {
                if (spec.target) |old| allocator.free(old);
                spec.target = try cur.optString();
            },
            .key => spec.key_name = try cur.optString(),
            .text => spec.text = try cur.optString(),
            .value => spec.value = try cur.optString(),
            .delta => spec.delta = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .mods => spec.mods = try parseModsArray(cur),
            .dx => spec.dx = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .dy => spec.dy = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .steps => spec.steps = @max(1, (try cur.uint(u32, MAX_DRAG_STEPS)) orelse 1),
            .from => if (try readPair(cur, f32, spec.from_uv)) |uv| {
                spec.from_uv = uv;
            },
            .args => try parseArgsArray(allocator, cur, &spec.args),
        };
        return spec;
    }

    fn writeSnapshotObject(
        self: *AgentSession,
        backend: BackendHooks,
        png_path: ?[]const u8,
        include_hidden: bool,
        probes: []const [2]i32,
        writer: *std.Io.Writer,
    ) !void {
        const vp = backend.viewport_info(backend.ctx);
        try writer.print(
            "{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}},\"settled\":{},\"draws\":{d},\"vram_bytes\":{d},\"focus\":",
            .{ self.clock.frame_index, self.timeMs(), vp.width, vp.height, vp.dpr, self.settled, vp.draws, vp.vram_bytes },
        );
        if (self.semantics.publicFocusId()) |fid| try std.json.Stringify.encodeJsonString(fid, .{}, writer) else try writer.writeAll("null");
        if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
        if (png_path) |p| {
            try writer.writeAll(",\"png\":");
            try std.json.Stringify.encodeJsonString(p, .{}, writer);
        }
        if (probes.len > 0) {
            if (backend.probe_pixel) |probe_fn| {
                try writer.writeAll(",\"probes\":[");
                for (probes, 0..) |pt, pi| {
                    if (pi > 0) try writer.writeByte(',');
                    const px = probe_fn(backend.ctx, pt[0], pt[1], &self.semantics);
                    try writer.print("[{d},{d},{d},{d}]", .{ px[0], px[1], px[2], px[3] });
                }
                try writer.writeByte(']');
            }
        }
        try writer.writeAll(",\"nodes\":");
        try self.semantics.writeNodesJson(writer, include_hidden);
        try writer.writeByte('}');
    }

    const StepOutcome = struct {
        err_code: ?[]const u8 = null,
        hit_pos: ?[2]f32 = null,
    };

    fn checkPolicy(self: *const AgentSession, node: ?*const semantics_mod.ResolvedNode, step: *const StepSpec) bool {
        const gate = self.allow orelse return true;
        const target_node = node orelse if (self.semantics.focus_id) |fid| self.semantics.find(fid) else null;
        return gate(self.allow_ctx, .{
            .target_id = if (target_node) |n| n.id else "",
            .role = if (target_node) |n| n.role else null,
            .label = if (target_node) |n| n.label else "",
            .action = step.action,
            .value = step.value orelse step.text orelse step.key_name,
            .delta = step.delta,
        });
    }

    fn executeStep(self: *AgentSession, backend: BackendHooks, step: *const StepSpec) StepOutcome {
        if (self.semantics.truncated) return .{ .err_code = "semantic_tree_truncated" };
        const Builtin = enum { click, drag, wheel, key, text, focus, adjust };
        const maybe_builtin = std.meta.stringToEnum(Builtin, step.action);

        if (maybe_builtin) |kind| switch (kind) {
            .click, .drag, .wheel => {
                const tid = step.target orelse return .{ .err_code = "missing_target" };
                const node = switch (self.semantics.resolveTarget(tid)) {
                    .found => |n| n,
                    .not_found => return .{ .err_code = "target_not_found" },
                    .ambiguous => return .{ .err_code = "target_ambiguous" },
                };
                if (!node.visible) return .{ .err_code = "target_clipped" };
                if (node.occluded) return .{ .err_code = "target_occluded" };
                if (node.disabled) return .{ .err_code = "target_disabled" };
                if (kind == .click and !node.actions.click) return .{ .err_code = "action_not_supported" };
                if (kind == .drag and !node.actions.drag) return .{ .err_code = "action_not_supported" };
                if (!self.checkPolicy(node, step)) return .{ .err_code = "action_refused" };

                const hit_box = node.visible_bounds;
                const start_x = hit_box.x + hit_box.w * step.from_uv[0];
                const start_y = hit_box.y + hit_box.h * step.from_uv[1];
                var allow_viewport = false;
                if (node.role.isViewport()) {
                    const node_clay_id = self.semantics.clayIdForNode(node);
                    const allowed = if (node_clay_id != 0)
                        self.semantics.canRouteToViewportTarget(self.layout_ctx, node_clay_id, start_x, start_y)
                    else
                        self.semantics.canRouteToViewport(start_x, start_y);
                    if (!allowed) return .{ .err_code = "target_occluded" };
                    allow_viewport = true;
                }

                if (kind == .wheel) {
                    self.dispatchPointerWithPolicy(backend, .wheel, start_x, start_y, .{ step.dx, step.dy }, 0, step.mods, allow_viewport);
                    self.stepOne(backend);
                    return .{ .hit_pos = .{ start_x, start_y } };
                }

                self.releaseActivePointer(backend);
                self.dispatchPointerWithPolicy(backend, .pointer_move, start_x, start_y, .{ 0, 0 }, 0, step.mods, allow_viewport);
                self.dispatchPointerWithPolicy(backend, .pointer_down, start_x, start_y, .{ 0, 0 }, 1, step.mods, allow_viewport);
                if (kind == .drag) {
                    const fsteps: f32 = @floatFromInt(step.steps);
                    for (1..step.steps + 1) |si| {
                        const frac = @as(f32, @floatFromInt(si)) / fsteps;
                        self.dispatchPointerWithPolicy(backend, .pointer_move, start_x + step.dx * frac, start_y + step.dy * frac, .{ step.dx / fsteps, step.dy / fsteps }, 1, step.mods, allow_viewport);
                        self.stepOne(backend);
                    }
                } else {
                    // Hold pointer_down across one layout/update tick so Clay hover/pressed states match live clicks.
                    self.stepOne(backend);
                }
                const end_x = if (kind == .drag) start_x + step.dx else start_x;
                const end_y = if (kind == .drag) start_y + step.dy else start_y;
                self.dispatchPointerWithPolicy(backend, .pointer_up, end_x, end_y, .{ 0, 0 }, 1, step.mods, allow_viewport);
                self.stepOne(backend);
                return .{ .hit_pos = .{ start_x, start_y } };
            },
            .key => {
                const kname = step.key_name orelse return .{ .err_code = "missing_key" };
                var target_node: ?*const semantics_mod.ResolvedNode = null;
                if (step.target) |tid| {
                    target_node = switch (self.semantics.resolveTarget(tid)) {
                        .found => |n| n,
                        .not_found => return .{ .err_code = "target_not_found" },
                        .ambiguous => return .{ .err_code = "target_ambiguous" },
                    };
                    if (!target_node.?.visible) return .{ .err_code = "target_clipped" };
                    if (target_node.?.occluded) return .{ .err_code = "target_occluded" };
                    if (target_node.?.disabled) return .{ .err_code = "target_disabled" };
                }
                if (!self.checkPolicy(target_node, step)) return .{ .err_code = "action_refused" };

                const chord = host_mod.KeyShortcut.parse(kname);
                const mods = host_mod.Modifiers{
                    .shift = chord.mods.shift or step.mods.shift,
                    .ctrl = chord.mods.ctrl or step.mods.ctrl,
                    .alt = chord.mods.alt or step.mods.alt,
                    .super = chord.mods.super or step.mods.super,
                };
                if (self.app.on_event) |cb| {
                    cb(self.app.ctx, .{ .key_down = .{ .key = chord.key, .repeat = false, .mods = mods, .source = .agent } });
                    cb(self.app.ctx, .{ .key_up = .{ .key = chord.key, .mods = mods, .source = .agent } });
                }
                self.stepOne(backend);
                return .{};
            },
            .text => {
                const txt = step.text orelse step.value orelse return .{ .err_code = "missing_text" };
                var target_node: ?*const semantics_mod.ResolvedNode = null;
                if (step.target) |tid| {
                    target_node = switch (self.semantics.resolveTarget(tid)) {
                        .found => |n| n,
                        .not_found => return .{ .err_code = "target_not_found" },
                        .ambiguous => return .{ .err_code = "target_ambiguous" },
                    };
                    if (!target_node.?.visible) return .{ .err_code = "target_clipped" };
                    if (target_node.?.occluded) return .{ .err_code = "target_occluded" };
                    if (target_node.?.disabled) return .{ .err_code = "target_disabled" };
                    if (!target_node.?.actions.text) return .{ .err_code = "action_not_supported" };
                }
                if (!self.checkPolicy(target_node, step)) return .{ .err_code = "action_refused" };

                if (target_node) |tn| {
                    if (self.app.on_action) |cb| {
                        switch (cb(self.app.ctx, .{
                            .target = tn.id,
                            .action = "text",
                            .value = txt,
                            .args = step.args.items,
                            .source = .agent,
                        })) {
                            .ok => {
                                self.stepOne(backend);
                                return .{};
                            },
                            .err => |msg| return .{ .err_code = msg },
                        }
                    }
                }
                if (self.app.on_event) |cb| {
                    cb(self.app.ctx, .{ .text_input = .{ .text = txt, .source = .agent } });
                }
                self.stepOne(backend);
                return .{};
            },
            .focus, .adjust => {
                const tid = step.target orelse return .{ .err_code = "missing_target" };
                const node = switch (self.semantics.resolveTarget(tid)) {
                    .found => |n| n,
                    .not_found => return .{ .err_code = "target_not_found" },
                    .ambiguous => return .{ .err_code = "target_ambiguous" },
                };
                if (!node.visible) return .{ .err_code = "target_clipped" };
                if (node.occluded) return .{ .err_code = "target_occluded" };
                if (node.disabled) return .{ .err_code = "target_disabled" };
                if (kind == .focus and !node.actions.focus) return .{ .err_code = "action_not_supported" };
                if (kind == .adjust and !node.actions.adjust) return .{ .err_code = "action_not_supported" };
                if (!self.checkPolicy(node, step)) return .{ .err_code = "action_refused" };

                const cb = self.app.on_action orelse return .{ .err_code = "action_not_handled" };
                switch (cb(self.app.ctx, .{
                    .target = node.id,
                    .action = step.action,
                    .value = step.value,
                    .delta = step.delta,
                    .args = step.args.items,
                    .source = .agent,
                })) {
                    .ok => {
                        self.stepOne(backend);
                        return .{};
                    },
                    .err => |msg| return .{ .err_code = msg },
                }
            },
        };

        // Custom consumer-defined semantic action (requires `on_action`).
        if (step.action.len == 0) return .{ .err_code = "unknown_action" };
        const cb = self.app.on_action orelse return .{ .err_code = "unknown_action" };
        var target_node: ?*const semantics_mod.ResolvedNode = null;
        if (step.target) |tid| {
            target_node = switch (self.semantics.resolveTarget(tid)) {
                .found => |n| n,
                .not_found => return .{ .err_code = "target_not_found" },
                .ambiguous => return .{ .err_code = "target_ambiguous" },
            };
            if (!target_node.?.visible) return .{ .err_code = "target_clipped" };
            if (target_node.?.occluded) return .{ .err_code = "target_occluded" };
            if (target_node.?.disabled) return .{ .err_code = "target_disabled" };
        }
        if (!self.checkPolicy(target_node, step)) return .{ .err_code = "action_refused" };

        switch (cb(self.app.ctx, .{
            .target = if (target_node) |n| n.id else "",
            .action = step.action,
            .value = step.value orelse step.text,
            .delta = step.delta,
            .args = step.args.items,
            .source = .agent,
        })) {
            .ok => {
                self.stepOne(backend);
                return .{};
            },
            .err => |msg| return .{ .err_code = msg },
        }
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
        self.dispatchPointerWithPolicy(backend, kind, x, y, delta, button, mods, null);
    }

    fn releaseActivePointer(self: *AgentSession, backend: BackendHooks) void {
        if (self.pressed_buttons.count() == 0) {
            self.pointer_capture = .none;
            return;
        }
        const held = self.pressed_buttons;
        var it = held.iterator(.{});
        while (it.next()) |btn_idx| {
            self.dispatchPointerWithPolicy(
                backend,
                .pointer_up,
                self.last_pointer_pos[0],
                self.last_pointer_pos[1],
                .{ 0, 0 },
                @intCast(btn_idx),
                .{},
                null,
            );
        }
        self.pointer_capture = .none;
        self.pressed_buttons = .empty;
    }

    fn dispatchPointerWithPolicy(
        self: *AgentSession,
        backend: BackendHooks,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        x: f32,
        y: f32,
        delta: [2]f32,
        button: u8,
        mods: host_mod.Modifiers,
        allow_viewport_override: ?bool,
    ) void {
        if (kind != .wheel) {
            self.last_pointer_pos = .{ x, y };
        }
        const had_pressed = self.pressed_buttons.count() > 0;
        const was_first_press = (kind == .pointer_down) and (!had_pressed or self.pointer_capture == .none);
        const raw_allow = if (self.semantics.truncated)
            false
        else if (backend.viewport_input_gated)
            true
        else
            self.semantics.canRouteToViewport(x, y);

        var owned_by_viewport = false;
        const try_viewport: bool = switch (kind) {
            .wheel => allow_viewport_override orelse raw_allow,
            .pointer_move => switch (self.pointer_capture) {
                .viewport => blk: {
                    owned_by_viewport = true;
                    break :blk true;
                },
                .app => false,
                .none => allow_viewport_override orelse raw_allow,
            },
            .pointer_down => blk: {
                if (!was_first_press) {
                    self.pressed_buttons.set(button);
                    owned_by_viewport = self.pointer_capture == .viewport;
                    break :blk owned_by_viewport;
                }
                const allow = allow_viewport_override orelse raw_allow;
                self.pressed_buttons.set(button);
                self.pointer_capture = if (allow) .viewport else .app;
                break :blk allow;
            },
            .pointer_up => blk: {
                const active = self.pointer_capture;
                self.pressed_buttons.unset(button);
                if (self.pressed_buttons.count() == 0) self.pointer_capture = .none;
                break :blk switch (active) {
                    .viewport => inner: {
                        owned_by_viewport = true;
                        break :inner true;
                    },
                    .app => false,
                    .none => allow_viewport_override orelse raw_allow,
                };
            },
        };

        if (kind != .wheel) {
            const pointer_down = kind == .pointer_down or
                (kind == .pointer_move and (button != 0 or self.pressed_buttons.count() > 0)) or
                (kind == .pointer_up and self.pressed_buttons.count() > 0);
            self.layout_ctx.setPointerState(x, y, pointer_down);
        }

        if (try_viewport) {
            if (backend.route_viewport_input) |route_fn| {
                if (route_fn(backend.ctx, kind, x, y, delta, button, @backingInt(mods), .agent)) return;
            }
            // While an active press/drag is captured by a viewport, never leak stray move,
            // secondary-button down, or pointer_up events to `app.on_event`.
            if (owned_by_viewport) return;
            // Initial press was not consumed by any viewport: hand off capture to `app.on_event`.
            if (was_first_press and self.pointer_capture == .viewport) {
                self.pointer_capture = .app;
            }
        }
        const cb = self.app.on_event orelse return;
        const btn: host_mod.MouseButton = @fromBackingInt(@min(button, 2));
        switch (kind) {
            .pointer_move => cb(self.app.ctx, .{ .pointer_move = .{ .x = x, .y = y, .dx = delta[0], .dy = delta[1], .source = .agent } }),
            .pointer_down => cb(self.app.ctx, .{ .pointer_down = .{ .x = x, .y = y, .button = btn, .mods = mods, .source = .agent } }),
            .pointer_up => cb(self.app.ctx, .{ .pointer_up = .{ .x = x, .y = y, .button = btn, .mods = mods, .source = .agent } }),
            .wheel => cb(self.app.ctx, .{ .wheel = .{ .x = x, .y = y, .dx = delta[0], .dy = delta[1], .mods = mods, .source = .agent } }),
        }
    }

    fn restoreExportState(self: *AgentSession, backend: BackendHooks, prev: ViewportInfo, prev_frame: u64, prev_offset: f64, sought_time: bool) !void {
        self.clock.seekFrame(prev_frame);
        self.time_offset_secs = prev_offset;
        const cur = backend.viewport_info(backend.ctx);
        const resized_back = cur.width != prev.width or cur.height != prev.height or cur.dpr != prev.dpr;
        if (resized_back) try backend.resize(backend.ctx, prev.width, prev.height, prev.dpr);
        if (resized_back or sought_time) self.renderCurrent(backend);
    }

    /// Executes a single NDJSON request line (`snapshot`, `act`, `seek`, `resize`, `export_frame`)
    /// and writes the single-line JSON response to `writer`.
    pub fn handleCommandJson(self: *AgentSession, backend: BackendHooks, line: []const u8, writer: *std.Io.Writer) !void {
        const ReqField = enum {
            op,
            png,
            include_hidden,
            include_snapshot,
            probe,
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
        };
        const Req = struct {
            op_buf: [32]u8 = undefined,
            op: []const u8 = "",
            png_path: ?[]u8 = null,
            include_hidden: bool = false,
            include_snapshot: bool = false,
            probes: std.ArrayList([2]i32) = .empty,
            single: StepSpec = .{},
            batch: std.ArrayList(StepSpec) = .empty,
            has_batch: bool = false,
            frames: ?u64 = null,
            time_ms: ?f64 = null,
            do_settle: bool = false,
            max_frames: u64 = 180,
            width: ?i32 = null,
            height: ?i32 = null,
            dpr: f32,

            fn deinit(r: *@This(), a: std.mem.Allocator) void {
                if (r.png_path) |p| a.free(p);
                r.probes.deinit(a);
                r.single.deinit(a);
                for (r.batch.items) |*s| s.deinit(a);
                r.batch.deinit(a);
            }
        };

        var cur = cursor_mod.Cursor{ .a = self.allocator, .rest = line };
        cur.space();
        if (!try cur.begin('{')) return writeErr(writer, "invalid_json");
        var obj = cursor_mod.Object{};
        defer obj.deinit(self.allocator);
        const vp_before = backend.viewport_info(backend.ctx);
        var req = Req{ .dpr = vp_before.dpr };
        defer req.deinit(self.allocator);

        while (try cur.field(ReqField, &obj)) |f| switch (f) {
            .op => req.op = try (try cur.text()).view(&req.op_buf),
            .png => req.png_path = try cur.optString(),
            .include_hidden => req.include_hidden = (try cur.boolean()) orelse false,
            .include_snapshot => req.include_snapshot = (try cur.boolean()) orelse false,
            .probe => if (try cur.begin('[')) {
                var arr = cursor_mod.Array{};
                while (try cur.nextElement(&arr)) {
                    const pt = (try readPair(&cur, i32, .{ 0, 0 })) orelse continue;
                    if (req.probes.items.len >= MAX_PROBES_PER_SNAPSHOT) return error.TooManyProbes;
                    try req.probes.append(self.allocator, pt);
                }
            },
            .action => req.single.action = try (try cur.text()).view(&req.single.action_buf),
            .target, .ref => {
                if (req.single.target) |old| self.allocator.free(old);
                req.single.target = try cur.optString();
            },
            .key => req.single.key_name = try cur.optString(),
            .text => req.single.text = try cur.optString(),
            .value => req.single.value = try cur.optString(),
            .delta => req.single.delta = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .mods => req.single.mods = try parseModsArray(&cur),
            .args => try parseArgsArray(self.allocator, &cur, &req.single.args),
            .frames => req.frames = try cur.uint(u64, MAX_SEEK_FRAMES),
            .time_ms => req.time_ms = try cur.real(),
            .settle => req.do_settle = (try cur.boolean()) orelse false,
            .max_frames => req.max_frames = (try cur.uint(u64, MAX_SETTLE_FRAMES)) orelse 180,
            .width => req.width = try cur.signed(i32),
            .height => req.height = try cur.signed(i32),
            .dpr => req.dpr = (try cur.real32()) orelse return error.InvalidDimensions,
            .dx => req.single.dx = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .dy => req.single.dy = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .steps => {
                // `"steps"` is overloaded cleanly: integer for drag steps, array for multi-step batched `act`.
                if (cur.rest.len > 0 and cur.rest[0] == '[') {
                    _ = try cur.begin('[');
                    req.has_batch = true;
                    var arr = cursor_mod.Array{};
                    while (try cur.nextElement(&arr)) {
                        if (req.batch.items.len >= MAX_BATCH_STEPS) return error.TooManySteps;
                        if (!try cur.begin('{')) return error.InvalidActionParam;
                        const s = try parseStepObject(self.allocator, &cur);
                        try req.batch.append(self.allocator, s);
                    }
                } else {
                    req.single.steps = @max(1, (try cur.uint(u32, MAX_DRAG_STEPS)) orelse 1);
                }
            },
            .from => if (try readPair(&cur, f32, req.single.from_uv)) |uv| {
                req.single.from_uv = uv;
            },
        };

        switch (std.meta.stringToEnum(enum { snapshot, seek, resize, export_frame, act }, req.op) orelse return writeErr(writer, "unknown_op")) {
            .snapshot => {
                if (self.clock.frame_index == 0) self.stepOne(backend);
                if (self.semantics.truncated and (req.png_path != null or req.probes.items.len > 0)) {
                    return writeErr(writer, "semantic_tree_truncated");
                }
                if (req.png_path) |p| {
                    const cap = backend.capture_png orelse return writeErr(writer, "capture_unsupported");
                    try cap(backend.ctx, p, &self.semantics);
                }
                try self.writeSnapshotObject(backend, req.png_path, req.include_hidden, req.probes.items, writer);
                try writer.writeByte('\n');
            },
            .seek => {
                var steps_taken: u64 = 0;
                if (req.time_ms) |ms| {
                    self.seekTimeMs(backend, ms);
                    steps_taken = 1;
                    if (req.do_settle) steps_taken += self.settleInternal(backend, req.max_frames, false);
                } else {
                    if (req.frames) |n| {
                        self.seekFrames(backend, n);
                        steps_taken = n;
                    }
                    if (req.do_settle) steps_taken += self.settle(backend, req.max_frames);
                }
                try writer.print("{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"settled\":{},\"steps_taken\":{d}", .{ self.clock.frame_index, self.timeMs(), self.settled, steps_taken });
                if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
                try writer.writeAll("}\n");
            },
            .resize => {
                const nw = req.width orelse return writeErr(writer, "missing_dimensions");
                const nh = req.height orelse return writeErr(writer, "missing_dimensions");
                try backend.resize(backend.ctx, nw, nh, req.dpr);
                self.stepOne(backend);
                const vp = backend.viewport_info(backend.ctx);
                try writer.print("{{\"ok\":true,\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}}", .{ vp.width, vp.height, vp.dpr });
                if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
                try writer.writeAll("}\n");
            },
            .export_frame => {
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
                if (req.width != null or req.dpr != prev_vp.dpr) {
                    try backend.resize(backend.ctx, req.width orelse prev_vp.width, req.height orelse prev_vp.height, req.dpr);
                }
                if (req.time_ms) |ms| {
                    self.seekTimeMs(backend, ms);
                } else {
                    self.stepOne(backend);
                }
                const exported_frame = self.clock.frame_index;
                if (self.semantics.truncated) {
                    restored = true;
                    try self.restoreExportState(backend, prev_vp, prev_frame, prev_offset, req.time_ms != null);
                    return writeErr(writer, "semantic_tree_truncated");
                }
                try cap(backend.ctx, p, &self.semantics);
                const end_ns = tmp_name.monotonicNs();
                const render_ms = loop_mod.FrameTelemetry.nsToMs(end_ns -| start_ns);

                restored = true;
                try self.restoreExportState(backend, prev_vp, prev_frame, prev_offset, req.time_ms != null);
                try writer.print("{{\"ok\":true,\"frame\":{d},\"png\":", .{exported_frame});
                try std.json.Stringify.encodeJsonString(p, .{}, writer);
                try writer.print(",\"render_ms\":{d:.2}}}\n", .{render_ms});
            },
            .act => {
                if (self.clock.frame_index == 0) self.stepOne(backend);
                var diff = try SemanticDiff.capture(self.allocator, &self.semantics);
                defer diff.deinit();

                var failed_code: ?[]const u8 = null;
                var failed_step_idx: ?usize = null;
                var last_hit: ?[2]f32 = null;
                var steps_executed: usize = 0;

                if (req.has_batch) {
                    if (req.batch.items.len > 0) {
                        if (self.app.on_batch_begin) |begin_fn| {
                            begin_fn(self.app.ctx, .{
                                .step_count = req.batch.items.len,
                                .source = .agent,
                            });
                        }
                        defer if (self.app.on_batch_end) |end_fn| {
                            end_fn(self.app.ctx, .{
                                .step_count = req.batch.items.len,
                                .steps_executed = steps_executed,
                                .ok = failed_code == null,
                                .failed_step = failed_step_idx,
                                .error_code = failed_code,
                                .source = .agent,
                            });
                        };

                        for (req.batch.items, 0..) |*st, idx| {
                            const out = self.executeStep(backend, st);
                            if (out.hit_pos) |hp| last_hit = hp;
                            if (out.err_code) |ec| {
                                failed_code = ec;
                                failed_step_idx = idx;
                                break;
                            }
                            steps_executed += 1;
                        }
                    }
                } else {
                    const out = self.executeStep(backend, &req.single);
                    last_hit = out.hit_pos;
                    failed_code = out.err_code;
                    if (failed_code == null) steps_executed = 1;
                }

                if (failed_code) |ec| {
                    try writer.writeAll("{\"ok\":false,\"error\":");
                    try std.json.Stringify.encodeJsonString(ec, .{}, writer);
                    if (failed_step_idx) |idx| try writer.print(",\"failed_step\":{d}", .{idx});
                    try writer.print(",\"steps_executed\":{d},\"frame\":{d},\"settled\":{}", .{ steps_executed, self.clock.frame_index, self.settled });
                    if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
                    try writer.writeAll(",\"changes\":");
                    try diff.writeChangesJson(&self.semantics, writer);
                    if (req.include_snapshot) {
                        try writer.writeAll(",\"snapshot\":");
                        try self.writeSnapshotObject(backend, null, req.include_hidden, &.{}, writer);
                    }
                    try writer.writeAll("}\n");
                } else {
                    try writer.print("{{\"ok\":true,\"frame\":{d}", .{self.clock.frame_index});
                    if (last_hit) |hp| try writer.print(",\"hit_pos\":[{d:.1},{d:.1}]", .{ hp[0], hp[1] });
                    if (req.has_batch) try writer.print(",\"steps_executed\":{d}", .{steps_executed});
                    try writer.print(",\"settled\":{}", .{self.settled});
                    if (self.semantics.truncated) try writer.writeAll(",\"truncated\":true");
                    try writer.writeAll(",\"changes\":");
                    try diff.writeChangesJson(&self.semantics, writer);
                    if (req.include_snapshot) {
                        try writer.writeAll(",\"snapshot\":");
                        try self.writeSnapshotObject(backend, null, req.include_hidden, &.{}, writer);
                    }
                    try writer.writeAll("}\n");
                }
            },
        }
    }
};

pub fn writeErr(writer: *std.Io.Writer, code: []const u8) !void {
    try writer.print("{{\"ok\":false,\"error\":\"{s}\"}}\n", .{code});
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
    const measure = struct {
        fn call(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = 16, .height = @floatFromInt(sz) };
        }
    }.call;

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240 }, measure, null);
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
    const measure = struct {
        fn call(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = 16, .height = @floatFromInt(sz) };
        }
    }.call;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, measure, null);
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

    const measure = struct {
        fn call(s: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = @as(f32, @floatFromInt(s.len * sz)) * 0.5, .height = @floatFromInt(sz) };
        }
    }.call;

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, measure, null);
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
        "{\"op\":\"act\",\"include_snapshot\":true,\"steps\":[{\"action\":\"focus\",\"target\":\"Search\"},{\"action\":\"text\",\"target\":\"inp.search\",\"text\":\"dune\"},{\"action\":\"adjust\",\"target\":\"Aperture\",\"delta\":0.6},{\"action\":\"wheel\",\"target\":\"btn.go\",\"dy\":-60},{\"action\":\"key\",\"key\":\"ctrl+shift+k\"},{\"action\":\"apply_preset\",\"args\":[\"macro\"]}]}",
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
}

test "AgentSession parses overloaded top-level act steps as drag count or batch array" {
    const DragApp = struct {
        drag_moves: u32 = 0,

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

    const measure = struct {
        fn call(s: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = @as(f32, @floatFromInt(s.len * sz)) * 0.5, .height = @floatFromInt(sz) };
        }
    }.call;

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, measure, null);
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

    const measure = struct {
        fn call(s: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = @as(f32, @floatFromInt(s.len * sz)) * 0.5, .height = @floatFromInt(sz) };
        }
    }.call;

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 600, .height = 400 }, measure, null);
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
    sess.dispatchPointer(backend.hooks(), .pointer_down, 150, 130, .{ 0, 0 }, 1, .{});
    sess.dispatchPointer(backend.hooks(), .pointer_move, 450, 350, .{ 300, 220 }, 1, .{});
    sess.dispatchPointer(backend.hooks(), .pointer_up, 450, 350, .{ 0, 0 }, 1, .{});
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
    sess.dispatchPointer(backend.hooks(), .pointer_down, 300, 200, .{ 0, 0 }, 1, .{});
    sess.dispatchPointer(backend.hooks(), .pointer_up, 300, 200, .{ 0, 0 }, 1, .{});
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
    try std.testing.expectEqual(PointerCapture.viewport, sess.pointer_capture);
    try std.testing.expectEqual(@as(u32, 0), app.app_downs);
    try std.testing.expectEqual(@as(u32, 0), app.app_moves);
    try std.testing.expectEqual(@as(u32, 0), app.app_ups);
    // Interrupting raw drag with `act click` releases held button 9 cleanly before starting the click.
    sess.last_pointer_pos = .{ 300, 200 };
    out.clearRetainingCapacity();
    try sess.handleCommandJson(backend.hooks(), "{\"op\":\"act\",\"action\":\"click\",\"target\":\"stage.viewport\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"ok\":true") != null);
    try std.testing.expectEqual(PointerCapture.none, sess.pointer_capture);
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
    const measure = struct {
        fn call(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = 16, .height = @floatFromInt(sz) };
        }
    }.call;

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240 }, measure, null);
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
    const measure = struct {
        fn call(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = 16, .height = @floatFromInt(sz) };
        }
    }.call;

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240 }, measure, null);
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

        sess.stepOne(backend.hooks());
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
