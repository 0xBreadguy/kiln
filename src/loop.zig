//! Frame pacing, retained settled-frame tracking, 4 Hz idle pulse cadence, and
//! p50/p95 frame telemetry. Extracted from Velvet's engine loop.
const std = @import("std");

pub const FrameStatus = packed struct(u32) {
    /// Active animations/physics require 60 Hz+ stepping.
    moving: bool = false,
    /// Outbound host commands are queued.
    has_commands: bool = false,
    /// Surface is cleared transparent with zero UI draws.
    transparent_idle: bool = false,
    /// Settled UI requesting a slow (~4 Hz / 250 ms) idle tick (e.g. subtle pulse/clock).
    low_rate: bool = false,
    _pad: u28 = 0,

    pub fn toMask(self: FrameStatus) i32 {
        return @bitCast(self);
    }

    pub fn waitTimeoutMs(self: FrameStatus) i32 {
        if (self.moving) return 0;
        if (self.low_rate) return 250;
        return -1; // block until next input event
    }
};

/// Decides whether a settled frame can replay retained GPU geometry instead of
/// re-running Clay layout and re-uploading vertex buffers, and clamps the first
/// motion dt after waking from 4 Hz idle so springs never visibly jump.
pub const FramePacer = struct {
    retained_key: ?u64 = null,
    retained_replays: u32 = 0,
    was_low_rate: bool = false,
    status: FrameStatus = .{},

    /// Call whenever external state or GPU resources mutate so retained layout is invalidated.
    pub fn invalidate(self: *FramePacer) void {
        self.retained_key = null;
        self.retained_replays = 0;
    }

    /// Returns the motion dt cap for the upcoming frame (`1/60s` when waking from 4 Hz idle,
    /// `0.1s` otherwise). Wall-clock timers may still consume full `dt_seconds`.
    pub fn motionDt(self: *const FramePacer, dt_seconds: f32) f32 {
        const cap: f32 = if (self.was_low_rate) 1.0 / 60.0 else 0.1;
        return std.math.clamp(dt_seconds, 0.0, cap);
    }

    /// Evaluates whether the frame can replay retained draw ops.
    /// Pass `stable_key == null` whenever the frame is moving or has a dynamic GPU viewport.
    pub fn canReplay(self: *const FramePacer, stable_key: ?u64, force_relayout: bool) bool {
        if (force_relayout) return false;
        const k = stable_key orelse return false;
        const prev = self.retained_key orelse return false;
        return k == prev;
    }

    /// Commit frame outcome after layout/render.
    pub fn finishFrame(
        self: *FramePacer,
        replayed: bool,
        stable_key: ?u64,
        moving: bool,
        wants_low_rate: bool,
        has_commands: bool,
        transparent_idle: bool,
    ) FrameStatus {
        if (transparent_idle) {
            self.retained_key = null;
            self.retained_replays = 0;
        } else if (replayed) {
            self.retained_replays +|= 1;
            self.retained_key = stable_key;
        } else {
            self.retained_replays = 0;
            self.retained_key = stable_key;
        }

        const low_rate = !moving and !transparent_idle and wants_low_rate;
        self.status = .{
            .moving = moving,
            .has_commands = has_commands,
            .transparent_idle = transparent_idle,
            .low_rate = low_rate,
        };
        self.was_low_rate = low_rate;
        return self.status;
    }
};

pub const FrameTelemetry = struct {
    pub const WINDOW: usize = 120;

    pub const Summary = struct {
        fps: f64,
        p50_ms: f64,
        p95_ms: f64,
        update_ms: f64,
        layout_ms: f64,
        render_ms: f64,
        avg_draws: usize,
        avg_text_draws: usize,
    };

    frames: [WINDOW]u64 = undefined,
    count: usize = 0,
    seconds: f32 = 0,
    update_ns: u64 = 0,
    layout_ns: u64 = 0,
    render_ns: u64 = 0,
    draws: usize = 0,
    text_draws: usize = 0,

    pub fn record(
        self: *FrameTelemetry,
        dt: f32,
        update_ns: u64,
        layout_ns: u64,
        render_ns: u64,
        draws: usize,
        text_draws: usize,
    ) ?Summary {
        self.frames[self.count] = update_ns + layout_ns + render_ns;
        self.count += 1;
        self.seconds += std.math.clamp(dt, 0.0, 1.0);
        self.update_ns += update_ns;
        self.layout_ns += layout_ns;
        self.render_ns += render_ns;
        self.draws += draws;
        self.text_draws += text_draws;
        if (self.count < WINDOW and self.seconds < 2.0) return null;

        const samples = self.frames[0..self.count];
        std.mem.sort(u64, samples, {}, std.sort.asc(u64));
        const n: f64 = @floatFromInt(self.count);
        const summary = Summary{
            .fps = n / @max(@as(f64, self.seconds), 0.001),
            .p50_ms = nsToMs(samples[(self.count - 1) / 2]),
            .p95_ms = nsToMs(samples[(self.count * 95 + 99) / 100 - 1]),
            .update_ms = nsToMs(self.update_ns) / n,
            .layout_ms = nsToMs(self.layout_ns) / n,
            .render_ms = nsToMs(self.render_ns) / n,
            .avg_draws = self.draws / self.count,
            .avg_text_draws = self.text_draws / self.count,
        };
        self.* = .{};
        return summary;
    }

    pub fn nsToMs(ns: u64) f64 {
        return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
    }
};

test "FramePacer retains settled frames, caps wake dt after 4 Hz idle, and invalidates cleanly" {
    var p = FramePacer{};
    try std.testing.expect(!p.canReplay(0x1234, false));

    // Frame 1: settled, wants 4 Hz idle tick -> establishes retained key.
    const st1 = p.finishFrame(false, 0x1234, false, true, false, false);
    try std.testing.expect(st1.low_rate);
    try std.testing.expectEqual(@as(i32, 250), st1.waitTimeoutMs());

    // Waking out of 4 Hz idle clamps motion dt to 1/60 s even if wall dt was 0.25 s.
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 60.0), p.motionDt(0.25), 1e-6);

    // Frame 2: same stable key replays without relayout.
    try std.testing.expect(p.canReplay(0x1234, false));
    _ = p.finishFrame(true, 0x1234, false, true, false, false);
    try std.testing.expectEqual(@as(u32, 1), p.retained_replays);

    // External state mutation invalidates retained frame.
    p.invalidate();
    try std.testing.expect(!p.canReplay(0x1234, false));
}
