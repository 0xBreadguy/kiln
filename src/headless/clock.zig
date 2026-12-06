//! Exact rational virtual clock and seeded RNG for deterministic headless rendering
//! and drift-free 4K frame-by-frame video export.
const std = @import("std");

pub const VirtualClock = struct {
    fps_num: u64 = 60,
    fps_den: u64 = 1,
    frame_index: u64 = 0,
    seed: u64 = 0x4B49_4C4E_0000_0001,

    pub fn init(fps_num: u64, fps_den: u64, seed: u64) VirtualClock {
        return .{
            .fps_num = @max(fps_num, 1),
            .fps_den = @max(fps_den, 1),
            .frame_index = 0,
            .seed = seed,
        };
    }

    pub fn timeNs(self: VirtualClock) u64 {
        // Exact integer math: frame_index * fps_den * 1e9 / fps_num (using u128 to prevent overflow).
        const num: u128 = @as(u128, self.frame_index) * @as(u128, self.fps_den) * 1_000_000_000;
        return @intCast(num / @as(u128, self.fps_num));
    }

    pub fn timeSecs(self: VirtualClock) f64 {
        return @as(f64, @floatFromInt(self.frame_index * self.fps_den)) / @as(f64, @floatFromInt(self.fps_num));
    }

    pub fn timeMs(self: VirtualClock) f64 {
        return self.timeSecs() * 1000.0;
    }

    pub fn dtSecs(self: VirtualClock) f32 {
        return @floatCast(@as(f64, @floatFromInt(self.fps_den)) / @as(f64, @floatFromInt(self.fps_num)));
    }

    pub fn step(self: *VirtualClock, frames: u64) void {
        self.frame_index += frames;
    }

    pub fn seekFrame(self: *VirtualClock, target_frame: u64) void {
        self.frame_index = target_frame;
    }

    pub fn seekTimeMs(self: *VirtualClock, time_ms: f64) void {
        if (!std.math.isFinite(time_ms) or time_ms <= 0.0) {
            self.frame_index = 0;
            return;
        }
        const exact = @round((time_ms / 1000.0) * @as(f64, @floatFromInt(self.fps_num)) / @as(f64, @floatFromInt(self.fps_den)));
        if (!std.math.isFinite(exact) or exact <= 0.0) {
            self.frame_index = 0;
            return;
        }
        const max_safe: f64 = 1.0e15; // well below u64 max and timeNs u128 overflow
        self.frame_index = @intFromFloat(@min(exact, max_safe));
    }

    pub fn frameRng(self: VirtualClock) std.Random.DefaultPrng {
        return std.Random.DefaultPrng.init(self.seed ^ (self.frame_index *% 0x9E37_79B9_7F4A_7C15));
    }
};

test "VirtualClock rational stepping has zero drift at 60fps and 23.976fps" {
    var c60 = VirtualClock.init(60, 1, 42);
    c60.step(600);
    try std.testing.expectEqual(@as(u64, 10_000_000_000), c60.timeNs());
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), c60.timeSecs(), 1e-12);

    var c23976 = VirtualClock.init(24000, 1001, 42);
    c23976.step(24000);
    try std.testing.expectEqual(@as(u64, 1001_000_000_000), c23976.timeNs());

    c60.seekTimeMs(2500.0);
    try std.testing.expectEqual(@as(u64, 150), c60.frame_index);

    // Non-finite and huge seek inputs clamp safely without UB
    c60.seekTimeMs(std.math.nan(f64));
    try std.testing.expectEqual(@as(u64, 0), c60.frame_index);
    c60.seekTimeMs(std.math.inf(f64));
    try std.testing.expectEqual(@as(u64, 0), c60.frame_index);
    c60.seekTimeMs(1.0e300);
    try std.testing.expect(c60.frame_index > 0);
}
