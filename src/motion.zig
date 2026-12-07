//! Frame-rate-independent motion primitives: critically-damped springs, exponential
//! smooth floats/RGBs, delayed reversible fades, and fixed-duration cubic tweens.
const std = @import("std");

pub const Rgb = struct {
    r: f32,
    g: f32,
    b: f32,

    pub fn fromU8(rgb: [3]u8) Rgb {
        return .{
            .r = @as(f32, @floatFromInt(rgb[0])) / 255.0,
            .g = @as(f32, @floatFromInt(rgb[1])) / 255.0,
            .b = @as(f32, @floatFromInt(rgb[2])) / 255.0,
        };
    }

    pub fn lerp(a: Rgb, b: Rgb, t: f32) Rgb {
        const k = std.math.clamp(t, 0.0, 1.0);
        return .{
            .r = a.r + (b.r - a.r) * k,
            .g = a.g + (b.g - a.g) * k,
            .b = a.b + (b.b - a.b) * k,
        };
    }
};

/// Critically-damped spring (default ~180 ms tactile settle, fully interruptible).
pub const Spring = struct {
    value: f32 = 1.0,
    target: f32 = 1.0,
    velocity: f32 = 0.0,
    stiffness: f32 = 260.0,
    damping: f32 = 28.0,

    pub fn init(initial: f32) Spring {
        return .{ .value = initial, .target = initial, .velocity = 0.0 };
    }

    pub fn snap(self: *Spring, v: f32) void {
        self.value = v;
        self.target = v;
        self.velocity = 0.0;
    }

    pub fn setTarget(self: *Spring, new_target: f32, reduced_motion: bool) void {
        self.target = new_target;
        if (reduced_motion) {
            self.value = new_target;
            self.velocity = 0.0;
        }
    }

    fn applySubsteps(self: *Spring, steps: u64, h: f64) void {
        if (steps == 0) return;
        const k: f64 = self.stiffness;
        const c: f64 = self.damping;
        // One semi-implicit Euler step on state [dx, v] where dx = value - target:
        //   v'  = (-k*h)*dx + (1 - c*h)*v
        //   dx' = (1 - k*h^2)*dx + (h - c*h^2)*v
        var a00: f64 = 1.0 - k * h * h;
        var a01: f64 = h - c * h * h;
        var a10: f64 = -k * h;
        var a11: f64 = 1.0 - c * h;

        // 2x2 matrix binary exponentiation in O(log steps)
        var r00: f64 = 1.0;
        var r01: f64 = 0.0;
        var r10: f64 = 0.0;
        var r11: f64 = 1.0;
        var n = steps;
        while (n > 0) {
            if ((n & 1) != 0) {
                const n00 = r00 * a00 + r01 * a10;
                const n01 = r00 * a01 + r01 * a11;
                const n10 = r10 * a00 + r11 * a10;
                const n11 = r10 * a01 + r11 * a11;
                r00 = n00;
                r01 = n01;
                r10 = n10;
                r11 = n11;
            }
            n >>= 1;
            if (n == 0) break;
            const m00 = a00 * a00 + a01 * a10;
            const m01 = a00 * a01 + a01 * a11;
            const m10 = a10 * a00 + a11 * a10;
            const m11 = a10 * a01 + a11 * a11;
            a00 = m00;
            a01 = m01;
            a10 = m10;
            a11 = m11;
        }
        const dx: f64 = @as(f64, self.value) - @as(f64, self.target);
        const v: f64 = self.velocity;
        self.value = @floatCast(@as(f64, self.target) + r00 * dx + r01 * v);
        self.velocity = @floatCast(r10 * dx + r11 * v);
    }

    /// Semi-implicit Euler sub-stepped to <= 1/120 s for rock-solid stability at any frame rate.
    /// Uses O(log n) 2x2 matrix exponentiation for multi-substep intervals.
    pub fn step(self: *Spring, dt: f32, reduced_motion: bool) void {
        if (self.value == self.target and self.velocity == 0.0) return;
        if (reduced_motion) {
            self.value = self.target;
            self.velocity = 0.0;
            return;
        }
        const clamped_dt = std.math.clamp(dt, 0.0, 0.1);
        if (clamped_dt <= 0.0) return;
        self.advance(@floatCast(clamped_dt), false);
    }

    /// Advances the spring by an arbitrary non-negative duration `dt` in O(log n) time
    /// (exact match to 120 Hz semi-implicit Euler; ideal for headless `seek_ms` jumps).
    pub fn advance(self: *Spring, dt: f64, reduced_motion: bool) void {
        if (self.value == self.target and self.velocity == 0.0) return;
        if (reduced_motion) {
            self.value = self.target;
            self.velocity = 0.0;
            return;
        }
        if (!std.math.isFinite(dt) or dt <= 0.0) return;

        const fixed_h: f64 = 1.0 / 120.0;
        const full_steps_f = @floor(dt / fixed_h);
        if (full_steps_f >= 1e9) {
            self.value = self.target;
            self.velocity = 0.0;
            return;
        }
        const full_steps: u64 = @intFromFloat(full_steps_f);
        const rem: f64 = dt - @as(f64, @floatFromInt(full_steps)) * fixed_h;
        if (full_steps > 0) self.applySubsteps(full_steps, fixed_h);
        if (rem > 1e-9) self.applySubsteps(1, rem);

        if (@abs(self.target - self.value) < 0.0005 and @abs(self.velocity) < 0.001) {
            self.value = self.target;
            self.velocity = 0.0;
        }
    }

    pub fn isSettled(self: *const Spring) bool {
        return self.value == self.target and self.velocity == 0.0;
    }
};

/// Exponential ease-out scalar interpolation (frame-rate independent).
pub const SmoothFloat = struct {
    value: f32 = 0.0,
    target: f32 = 0.0,
    duration_secs: f32 = 0.22,
    settle_epsilon: f32 = 0.0008,

    pub fn init(initial: f32, duration_secs: f32) SmoothFloat {
        return .{ .value = initial, .target = initial, .duration_secs = duration_secs };
    }

    pub fn initPixels(initial: f32, duration_secs: f32) SmoothFloat {
        var result = init(initial, duration_secs);
        result.settle_epsilon = 0.15;
        return result;
    }

    pub fn snap(self: *SmoothFloat, v: f32) void {
        self.value = v;
        self.target = v;
    }

    pub fn setTarget(self: *SmoothFloat, next: f32, reduced_motion: bool) void {
        self.target = next;
        if (reduced_motion) self.value = next;
    }

    pub fn step(self: *SmoothFloat, dt: f32, reduced_motion: bool) void {
        if (reduced_motion) {
            const fast_dur: f32 = @min(self.duration_secs, 0.08);
            self.stepWithDuration(dt, fast_dur);
            return;
        }
        self.stepWithDuration(dt, self.duration_secs);
    }

    pub fn isSettled(self: *const SmoothFloat) bool {
        return self.value == self.target;
    }

    fn stepWithDuration(self: *SmoothFloat, dt: f32, dur: f32) void {
        if (self.isSettled()) return;
        const clamped_dt = std.math.clamp(dt, 0.0, 0.1);
        if (dur <= 0.001 or clamped_dt <= 0.0) {
            self.value = self.target;
            return;
        }
        const alpha = 1.0 - @exp(-4.0 * clamped_dt / dur);
        self.value += (self.target - self.value) * alpha;
        if (@abs(self.target - self.value) < self.settle_epsilon) {
            self.value = self.target;
        }
    }
};

/// Smooth RGB crossfade (80 ms under reduced motion).
pub const SmoothRgb = struct {
    current: Rgb,
    target: Rgb,
    duration_secs: f32 = 0.28,
    settle_distance: f32 = 0.0,

    pub fn init(rgb: [3]u8, duration_secs: f32) SmoothRgb {
        const c = Rgb.fromU8(rgb);
        return .{ .current = c, .target = c, .duration_secs = duration_secs };
    }

    pub fn setTarget(self: *SmoothRgb, rgb: [3]u8) void {
        const target = Rgb.fromU8(rgb);
        if (distance(self.target, target) == 0.0) return;
        self.target = target;
        self.settle_distance = @max(distance(self.current, target) * 0.0005, 8.0 * std.math.floatEps(f32));
    }

    pub fn snap(self: *SmoothRgb, rgb: [3]u8) void {
        const c = Rgb.fromU8(rgb);
        self.current = c;
        self.target = c;
    }

    pub fn isSettled(self: *const SmoothRgb) bool {
        return distance(self.current, self.target) == 0.0;
    }

    pub fn step(self: *SmoothRgb, dt: f32, reduced_motion: bool) void {
        if (self.isSettled()) return;
        const clamped_dt = std.math.clamp(dt, 0.0, 0.1);
        if (clamped_dt <= 0.0) return;
        const dur: f32 = if (reduced_motion) 0.08 else self.duration_secs;
        const alpha = 1.0 - @exp(-4.2 * clamped_dt / @max(dur, 0.01));
        self.current = Rgb.lerp(self.current, self.target, alpha);
        if (distance(self.current, self.target) <= self.settle_distance) self.current = self.target;
    }

    fn distance(a: Rgb, b: Rgb) f32 {
        return @max(@abs(a.r - b.r), @abs(a.g - b.g), @abs(a.b - b.b));
    }
};

pub fn easeInOutCubic(t_in: f32) f32 {
    const t = std.math.clamp(t_in, 0.0, 1.0);
    if (t < 0.5) return 4.0 * t * t * t;
    const f = -2.0 * t + 2.0;
    return 1.0 - f * f * f * 0.5;
}

pub fn easeOutCubic(t_in: f32) f32 {
    const inv = 1.0 - std.math.clamp(t_in, 0.0, 1.0);
    return 1.0 - inv * inv * inv;
}

/// Delayed cubic in-out fade in / cubic ease-out fade out, continuous when reversed mid-flight.
pub const Fade = struct {
    on: bool = false,
    from: f32 = 0.0,
    elapsed: f32 = 0.0,
    level: f32 = 0.0,

    pub fn set(self: *Fade, on: bool) void {
        if (self.on == on) return;
        self.on = on;
        self.from = self.level;
        self.elapsed = 0.0;
    }

    pub fn snap(self: *Fade, on: bool) void {
        self.on = on;
        self.level = if (on) 1.0 else 0.0;
        self.from = self.level;
        self.elapsed = 0.0;
    }

    pub fn step(self: *Fade, dt: f32, in_delay: f32, in_secs: f32, out_secs: f32) void {
        if (self.isSettled()) return;
        self.elapsed = @min(self.elapsed + std.math.clamp(dt, 0.0, 0.1), 60.0);
        if (self.on) {
            const t = if (in_secs <= 0.001)
                (if (self.elapsed >= in_delay) @as(f32, 1.0) else 0.0)
            else
                std.math.clamp((self.elapsed - in_delay) / in_secs, 0.0, 1.0);
            self.level = self.from + (1.0 - self.from) * easeInOutCubic(t);
            if (t >= 1.0) self.level = 1.0;
        } else {
            const t = if (out_secs <= 0.001) 1.0 else std.math.clamp(self.elapsed / out_secs, 0.0, 1.0);
            self.level = self.from * (1.0 - easeOutCubic(t));
            if (t >= 1.0) self.level = 0.0;
        }
    }

    pub fn isSettled(self: *const Fade) bool {
        return (self.on and self.level >= 1.0) or (!self.on and self.level <= 0.0);
    }

    pub fn visible(self: *const Fade) bool {
        return self.on or self.level > 0.0;
    }
};

/// Fixed-duration open/close tween with cubic ease-out, continuous when reversed mid-flight.
pub const Tween = struct {
    progress: f32 = 0.0,
    open: bool = false,
    in_secs: f32 = 0.24,
    out_secs: f32 = 0.18,

    pub fn init(in_secs: f32, out_secs: f32) Tween {
        return .{ .in_secs = in_secs, .out_secs = out_secs };
    }

    pub fn set(self: *Tween, open: bool, reduced_motion: bool) void {
        self.open = open;
        if (reduced_motion) self.progress = if (open) 1.0 else 0.0;
    }

    pub fn snap(self: *Tween, open: bool) void {
        self.open = open;
        self.progress = if (open) 1.0 else 0.0;
    }

    pub fn step(self: *Tween, dt: f32, reduced_motion: bool) void {
        const clamped = std.math.clamp(dt, 0.0, 0.1);
        if (reduced_motion) {
            self.progress = if (self.open) 1.0 else 0.0;
            return;
        }
        if (self.open) {
            self.progress = @min(1.0, self.progress + clamped / @max(self.in_secs, 0.001));
        } else {
            self.progress = @max(0.0, self.progress - clamped / @max(self.out_secs, 0.001));
        }
    }

    pub fn stepFade(self: *Tween, dt: f32, reduced_motion: bool) void {
        const clamped = std.math.clamp(dt, 0.0, 0.1);
        const dur = if (reduced_motion)
            0.08
        else if (self.open)
            self.in_secs
        else
            self.out_secs;
        if (self.open) {
            self.progress = @min(1.0, self.progress + clamped / @max(dur, 0.001));
        } else {
            self.progress = @max(0.0, self.progress - clamped / @max(dur, 0.001));
        }
    }

    pub fn eased(self: *const Tween) f32 {
        return easeOutCubic(self.progress);
    }

    pub fn isSettled(self: *const Tween) bool {
        return (self.open and self.progress >= 1.0) or (!self.open and self.progress <= 0.0);
    }
};

test "Spring converges deterministically and snaps under reduced motion" {
    var s = Spring.init(0.0);
    s.setTarget(100.0, false);
    var steps: usize = 0;
    while (!s.isSettled() and steps < 120) : (steps += 1) {
        s.step(1.0 / 60.0, false);
    }
    try std.testing.expect(s.isSettled());
    try std.testing.expectEqual(@as(f32, 100.0), s.value);

    s.setTarget(25.0, true);
    try std.testing.expect(s.isSettled());
    try std.testing.expectEqual(@as(f32, 25.0), s.value);

    // O(log n) matrix-squaring advance matches iterative 120 Hz semi-implicit Euler.
    var fast = Spring.init(0.0);
    fast.setTarget(100.0, false);
    fast.advance(50.0 / 120.0, false);

    var ref_val: f64 = 0.0;
    var ref_vel: f64 = 0.0;
    const h: f64 = 1.0 / 120.0;
    for (0..50) |_| {
        const force = (100.0 - ref_val) * 260.0 - ref_vel * 28.0;
        ref_vel += force * h;
        ref_val += ref_vel * h;
    }
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_val)), fast.value, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_vel)), fast.velocity, 1e-3);

    // Huge headless seek settles immediately without looping.
    fast.setTarget(-42.0, false);
    fast.advance(100.0, false);
    try std.testing.expect(fast.isSettled());
    try std.testing.expectEqual(@as(f32, -42.0), fast.value);
}

test "SmoothFloat, SmoothRgb, Fade, and Tween settle cleanly" {
    var sf = SmoothFloat.initPixels(0.0, 0.2);
    sf.setTarget(200.0, false);
    for (0..60) |_| sf.step(1.0 / 60.0, false);
    try std.testing.expect(sf.isSettled());

    var rgb = SmoothRgb.init(.{ 0, 0, 0 }, 0.28);
    rgb.setTarget(.{ 255, 128, 64 });
    for (0..120) |_| rgb.step(1.0 / 60.0, false);
    try std.testing.expect(rgb.isSettled());

    var fade = Fade{};
    fade.set(true);
    for (0..40) |_| fade.step(1.0 / 60.0, 0.05, 0.2, 0.15);
    try std.testing.expect(fade.isSettled());
    try std.testing.expectEqual(@as(f32, 1.0), fade.level);

    var tw = Tween.init(0.24, 0.18);
    tw.set(true, false);
    for (0..20) |_| tw.step(1.0 / 60.0, false);
    try std.testing.expect(tw.isSettled());
    try std.testing.expectEqual(@as(f32, 1.0), tw.eased());
}
