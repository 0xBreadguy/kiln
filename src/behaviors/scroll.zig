//! Pure, freestanding 2D scroll state machine (`ScrollState`).
//! Handles viewport/content clamping, wheel impulses, exponential momentum decay,
//! and ensure-visible rect math for keyboard navigation.
const std = @import("std");

pub const ScrollState = struct {
    offset: [2]f32 = .{ 0.0, 0.0 },
    velocity: [2]f32 = .{ 0.0, 0.0 },
    viewport: [2]f32 = .{ 0.0, 0.0 },
    content: [2]f32 = .{ 0.0, 0.0 },
    /// Exponential velocity damping rate (`1/s`).
    friction: f32 = 12.0,
    /// Velocity threshold (`px/s`) below which momentum snaps to rest.
    stop_epsilon: f32 = 2.0,

    fn finiteNonNeg(v: f32) f32 {
        return if (std.math.isFinite(v) and v > 0.0) v else 0.0;
    }

    fn effectiveStopEpsilon(self: ScrollState) f32 {
        return if (std.math.isFinite(self.stop_epsilon) and self.stop_epsilon > 0.0) self.stop_epsilon else 0.0;
    }

    pub fn maxScroll(self: ScrollState) [2]f32 {
        return .{
            @max(0.0, finiteNonNeg(self.content[0]) - finiteNonNeg(self.viewport[0])),
            @max(0.0, finiteNonNeg(self.content[1]) - finiteNonNeg(self.viewport[1])),
        };
    }

    pub fn canScrollX(self: ScrollState) bool {
        return finiteNonNeg(self.content[0]) > finiteNonNeg(self.viewport[0]) + 0.5;
    }

    pub fn canScrollY(self: ScrollState) bool {
        return finiteNonNeg(self.content[1]) > finiteNonNeg(self.viewport[1]) + 0.5;
    }

    pub fn normalized(self: ScrollState) [2]f32 {
        const m = self.maxScroll();
        const ox = if (std.math.isFinite(self.offset[0])) self.offset[0] else 0.0;
        const oy = if (std.math.isFinite(self.offset[1])) self.offset[1] else 0.0;
        return .{
            if (m[0] > 0.0) std.math.clamp(ox / m[0], 0.0, 1.0) else 0.0,
            if (m[1] > 0.0) std.math.clamp(oy / m[1], 0.0, 1.0) else 0.0,
        };
    }

    pub fn setExtents(self: *ScrollState, viewport_w: f32, viewport_h: f32, content_w: f32, content_h: f32) void {
        self.viewport = .{ finiteNonNeg(viewport_w), finiteNonNeg(viewport_h) };
        self.content = .{ finiteNonNeg(content_w), finiteNonNeg(content_h) };
        self.clampOffset();
    }

    pub fn scrollTo(self: *ScrollState, x: f32, y: f32) bool {
        const prev = self.offset;
        if (std.math.isFinite(x)) self.offset[0] = x;
        if (std.math.isFinite(y)) self.offset[1] = y;
        self.clampOffset();
        return self.offset[0] != prev[0] or self.offset[1] != prev[1];
    }

    pub fn scrollBy(self: *ScrollState, dx: f32, dy: f32) bool {
        const m = self.maxScroll();
        const cur_x: f64 = if (std.math.isFinite(self.offset[0])) self.offset[0] else 0.0;
        const cur_y: f64 = if (std.math.isFinite(self.offset[1])) self.offset[1] else 0.0;
        const nx: f32 = if (std.math.isFinite(dx))
            @floatCast(std.math.clamp(cur_x + @as(f64, dx), 0.0, @as(f64, m[0])))
        else
            self.offset[0];
        const ny: f32 = if (std.math.isFinite(dy))
            @floatCast(std.math.clamp(cur_y + @as(f64, dy), 0.0, @as(f64, m[1])))
        else
            self.offset[1];
        return self.scrollTo(nx, ny);
    }

    pub fn addImpulse(self: *ScrollState, vx: f32, vy: f32) void {
        if (std.math.isFinite(vx)) {
            const cur = if (std.math.isFinite(self.velocity[0])) self.velocity[0] else 0.0;
            const sum = cur + vx;
            if (std.math.isFinite(sum)) self.velocity[0] = sum;
        }
        if (std.math.isFinite(vy)) {
            const cur = if (std.math.isFinite(self.velocity[1])) self.velocity[1] else 0.0;
            const sum = cur + vy;
            if (std.math.isFinite(sum)) self.velocity[1] = sum;
        }
    }

    pub fn isMoving(self: ScrollState) bool {
        const eps = self.effectiveStopEpsilon();
        const vx = if (std.math.isFinite(self.velocity[0])) @abs(self.velocity[0]) else 0.0;
        const vy = if (std.math.isFinite(self.velocity[1])) @abs(self.velocity[1]) else 0.0;
        return (vx > 0.0 and vx >= eps) or (vy > 0.0 and vy >= eps);
    }

    /// Advances inertial scroll by `dt` seconds. Returns `true` while momentum is still active.
    pub fn step(self: *ScrollState, dt: f32) bool {
        if (dt <= 0.0 or !std.math.isFinite(dt)) return self.isMoving();
        if (!std.math.isFinite(self.velocity[0])) self.velocity[0] = 0.0;
        if (!std.math.isFinite(self.velocity[1])) self.velocity[1] = 0.0;
        if (!self.isMoving()) {
            self.velocity = .{ 0.0, 0.0 };
            return false;
        }
        const m = self.maxScroll();
        const ox: f64 = if (std.math.isFinite(self.offset[0])) self.offset[0] else 0.0;
        const oy: f64 = if (std.math.isFinite(self.offset[1])) self.offset[1] else 0.0;
        const raw_x = ox + @as(f64, self.velocity[0]) * @as(f64, dt);
        const raw_y = oy + @as(f64, self.velocity[1]) * @as(f64, dt);
        const max_x: f64 = m[0];
        const max_y: f64 = m[1];
        self.offset[0] = @floatCast(std.math.clamp(raw_x, 0.0, max_x));
        self.offset[1] = @floatCast(std.math.clamp(raw_y, 0.0, max_y));
        // Zero outward velocity on axes that hit a boundary.
        if ((raw_x <= 0.0 and self.velocity[0] < 0.0) or (raw_x >= max_x and self.velocity[0] > 0.0)) {
            self.velocity[0] = 0.0;
        }
        if ((raw_y <= 0.0 and self.velocity[1] < 0.0) or (raw_y >= max_y and self.velocity[1] > 0.0)) {
            self.velocity[1] = 0.0;
        }

        const friction = if (std.math.isFinite(self.friction)) @max(0.1, self.friction) else 12.0;
        const decay = @exp(-friction * dt);
        const eps = self.effectiveStopEpsilon();
        self.velocity[0] *= decay;
        self.velocity[1] *= decay;
        if (@abs(self.velocity[0]) < eps) self.velocity[0] = 0.0;
        if (@abs(self.velocity[1]) < eps) self.velocity[1] = 0.0;
        return self.isMoving();
    }

    /// Adjusts vertical scroll offset minimally so `[item_y, item_y + item_h]` is visible with `margin`.
    pub fn ensureVisibleY(self: *ScrollState, item_y: f32, item_h: f32, margin: f32) bool {
        if (!std.math.isFinite(item_y) or !std.math.isFinite(item_h) or !std.math.isFinite(margin)) return false;
        const m: f64 = @max(0.0, margin);
        const h: f64 = @max(0.0, item_h);
        const top = @as(f64, item_y) - m;
        const bot = @as(f64, item_y) + h + m;
        const vp: f64 = finiteNonNeg(self.viewport[1]);
        var next_y: f64 = if (std.math.isFinite(self.offset[1])) self.offset[1] else 0.0;
        if (top < next_y) {
            next_y = top;
        } else if (bot > next_y + vp) {
            next_y = @min(top, bot - vp);
        }
        const clamped: f32 = @floatCast(std.math.clamp(next_y, 0.0, @as(f64, self.maxScroll()[1])));
        return self.scrollTo(self.offset[0], clamped);
    }

    /// Adjusts horizontal scroll offset minimally so `[item_x, item_x + item_w]` is visible with `margin`.
    pub fn ensureVisibleX(self: *ScrollState, item_x: f32, item_w: f32, margin: f32) bool {
        if (!std.math.isFinite(item_x) or !std.math.isFinite(item_w) or !std.math.isFinite(margin)) return false;
        const m: f64 = @max(0.0, margin);
        const w: f64 = @max(0.0, item_w);
        const left = @as(f64, item_x) - m;
        const right = @as(f64, item_x) + w + m;
        const vp: f64 = finiteNonNeg(self.viewport[0]);
        var next_x: f64 = if (std.math.isFinite(self.offset[0])) self.offset[0] else 0.0;
        if (left < next_x) {
            next_x = left;
        } else if (right > next_x + vp) {
            next_x = @min(left, right - vp);
        }
        const clamped: f32 = @floatCast(std.math.clamp(next_x, 0.0, @as(f64, self.maxScroll()[0])));
        return self.scrollTo(clamped, self.offset[1]);
    }

    fn clampOffset(self: *ScrollState) void {
        const m = self.maxScroll();
        self.offset[0] = if (std.math.isFinite(self.offset[0])) std.math.clamp(self.offset[0], 0.0, m[0]) else 0.0;
        self.offset[1] = if (std.math.isFinite(self.offset[1])) std.math.clamp(self.offset[1], 0.0, m[1]) else 0.0;
    }
};

test "ScrollState clamps extents, steps momentum to rest, and keeps items visible" {
    var sc = ScrollState{};
    sc.setExtents(300, 200, 300, 800);
    try std.testing.expect(!sc.canScrollX());
    try std.testing.expect(sc.canScrollY());
    try std.testing.expectEqual(@as(f32, 600.0), sc.maxScroll()[1]);

    try std.testing.expect(sc.ensureVisibleY(450, 40, 10));
    try std.testing.expectEqual(@as(f32, 300.0), sc.offset[1]);
    // Already visible -> no change
    try std.testing.expect(!sc.ensureVisibleY(340, 40, 10));

    sc.addImpulse(0.0, 600.0);
    var ticks: usize = 0;
    while (sc.step(1.0 / 60.0) and ticks < 120) : (ticks += 1) {}
    try std.testing.expect(ticks > 0 and !sc.isMoving());
    try std.testing.expect(sc.offset[1] > 300.0 and sc.offset[1] <= 600.0);
}

test "ScrollState ignores non-finite inputs, avoids oversized-item oscillation, and settles with zero stop_epsilon" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);

    var sc = ScrollState{};
    sc.setExtents(300, 200, 300, 1000);
    try std.testing.expect(sc.scrollTo(0.0, 300.0));

    // Non-finite scroll/ensureVisible inputs must not reset offset to 0
    try std.testing.expect(!sc.scrollTo(0.0, nan));
    try std.testing.expect(!sc.scrollTo(0.0, inf));
    try std.testing.expect(!sc.scrollBy(0.0, nan));
    try std.testing.expect(!sc.scrollBy(0.0, inf));
    try std.testing.expect(!sc.ensureVisibleY(nan, 40, 0));
    try std.testing.expectEqual(@as(f32, 300.0), sc.offset[1]);

    // Huge finite delta clamps to maxScroll rather than overflowing and resetting to 0
    try std.testing.expect(sc.scrollBy(0.0, 3.0e38));
    try std.testing.expectEqual(@as(f32, 800.0), sc.offset[1]);

    // Oversized item taller than viewport aligns to its top once and stays idempotent
    try std.testing.expect(sc.scrollTo(0.0, 0.0));
    try std.testing.expect(sc.ensureVisibleY(300.0, 500.0, 0.0));
    try std.testing.expectEqual(@as(f32, 300.0), sc.offset[1]);
    try std.testing.expect(!sc.ensureVisibleY(300.0, 500.0, 0.0));

    // stop_epsilon <= 0 must not report resting velocity as moving
    sc.stop_epsilon = 0.0;
    try std.testing.expect(!sc.isMoving());
    try std.testing.expect(!sc.step(1.0 / 60.0));

    // Impulse overflow does not corrupt velocity to Inf/NaN
    sc.addImpulse(0.0, 3.0e38);
    sc.addImpulse(0.0, 3.0e38);
    try std.testing.expect(std.math.isFinite(sc.velocity[1]));

    // Boundary impact zeroes outward velocity immediately, while tiny interior dt preserves it
    var b = ScrollState{};
    b.setExtents(100, 100, 100, 200);
    _ = b.scrollTo(0.0, 99.0);
    b.addImpulse(0.0, 200.0);
    try std.testing.expect(!b.step(0.01));
    try std.testing.expectEqual(@as(f32, 100.0), b.offset[1]);
    try std.testing.expectEqual(@as(f32, 0.0), b.velocity[1]);

    b.setExtents(100, 100, 100, 500);
    _ = b.scrollTo(0.0, 100.0);
    b.addImpulse(0.0, 200.0);
    try std.testing.expect(b.step(1e-8));
    try std.testing.expect(b.velocity[1] > 199.0);

    // Extreme finite item/margin in ensureVisible clamps cleanly instead of overflowing to -Inf
    try std.testing.expect(b.ensureVisibleY(-std.math.floatMax(f32), 0.0, std.math.floatMax(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), b.offset[1]);
}
