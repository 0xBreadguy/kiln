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

    pub fn maxScroll(self: ScrollState) [2]f32 {
        return .{
            @max(0.0, self.content[0] - self.viewport[0]),
            @max(0.0, self.content[1] - self.viewport[1]),
        };
    }

    pub fn canScrollX(self: ScrollState) bool {
        return self.content[0] > self.viewport[0] + 0.5;
    }

    pub fn canScrollY(self: ScrollState) bool {
        return self.content[1] > self.viewport[1] + 0.5;
    }

    pub fn normalized(self: ScrollState) [2]f32 {
        const m = self.maxScroll();
        return .{
            if (m[0] > 0.0) std.math.clamp(self.offset[0] / m[0], 0.0, 1.0) else 0.0,
            if (m[1] > 0.0) std.math.clamp(self.offset[1] / m[1], 0.0, 1.0) else 0.0,
        };
    }

    pub fn setExtents(self: *ScrollState, viewport_w: f32, viewport_h: f32, content_w: f32, content_h: f32) void {
        self.viewport = .{ @max(0.0, viewport_w), @max(0.0, viewport_h) };
        self.content = .{ @max(0.0, content_w), @max(0.0, content_h) };
        self.clampOffset();
    }

    pub fn scrollTo(self: *ScrollState, x: f32, y: f32) bool {
        const prev = self.offset;
        self.offset = .{ x, y };
        self.clampOffset();
        return self.offset[0] != prev[0] or self.offset[1] != prev[1];
    }

    pub fn scrollBy(self: *ScrollState, dx: f32, dy: f32) bool {
        return self.scrollTo(self.offset[0] + dx, self.offset[1] + dy);
    }

    pub fn addImpulse(self: *ScrollState, vx: f32, vy: f32) void {
        if (std.math.isFinite(vx)) self.velocity[0] += vx;
        if (std.math.isFinite(vy)) self.velocity[1] += vy;
    }

    pub fn isMoving(self: ScrollState) bool {
        return @abs(self.velocity[0]) >= self.stop_epsilon or @abs(self.velocity[1]) >= self.stop_epsilon;
    }

    /// Advances inertial scroll by `dt` seconds. Returns `true` while momentum is still active.
    pub fn step(self: *ScrollState, dt: f32) bool {
        if (dt <= 0.0 or !std.math.isFinite(dt)) return self.isMoving();
        if (!self.isMoving()) {
            self.velocity = .{ 0.0, 0.0 };
            return false;
        }
        const prev = self.offset;
        self.offset[0] += self.velocity[0] * dt;
        self.offset[1] += self.velocity[1] * dt;
        self.clampOffset();
        // Zero velocity on axes that hit a boundary.
        if (self.offset[0] == prev[0] and @abs(self.velocity[0]) > 0.0) self.velocity[0] = 0.0;
        if (self.offset[1] == prev[1] and @abs(self.velocity[1]) > 0.0) self.velocity[1] = 0.0;

        const decay = @exp(-@max(0.1, self.friction) * dt);
        self.velocity[0] *= decay;
        self.velocity[1] *= decay;
        if (@abs(self.velocity[0]) < self.stop_epsilon) self.velocity[0] = 0.0;
        if (@abs(self.velocity[1]) < self.stop_epsilon) self.velocity[1] = 0.0;
        return self.isMoving();
    }

    /// Adjusts vertical scroll offset minimally so `[item_y, item_y + item_h]` is visible with `margin`.
    pub fn ensureVisibleY(self: *ScrollState, item_y: f32, item_h: f32, margin: f32) bool {
        const m = @max(0.0, margin);
        const top = item_y - m;
        const bot = item_y + item_h + m;
        var next_y = self.offset[1];
        if (top < next_y) {
            next_y = top;
        } else if (bot > next_y + self.viewport[1]) {
            next_y = bot - self.viewport[1];
        }
        return self.scrollTo(self.offset[0], next_y);
    }

    /// Adjusts horizontal scroll offset minimally so `[item_x, item_x + item_w]` is visible with `margin`.
    pub fn ensureVisibleX(self: *ScrollState, item_x: f32, item_w: f32, margin: f32) bool {
        const m = @max(0.0, margin);
        const left = item_x - m;
        const right = item_x + item_w + m;
        var next_x = self.offset[0];
        if (left < next_x) {
            next_x = left;
        } else if (right > next_x + self.viewport[0]) {
            next_x = right - self.viewport[0];
        }
        return self.scrollTo(next_x, self.offset[1]);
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
