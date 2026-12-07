//! Pure, freestanding scalar slider state machine (`SliderState`).
//! Handles clamped ranges, optional step quantization, fine nudging, and pointer drag mapping.
const std = @import("std");

pub const SliderState = struct {
    min: f32 = 0.0,
    max: f32 = 1.0,
    value: f32 = 0.0,
    /// Optional quantization step (`0` = continuous).
    step: f32 = 0.0,
    /// Divisor applied when `fine = true` in `nudge()`.
    fine_divisor: f32 = 10.0,
    dragging: bool = false,
    drag_origin_value: f32 = 0.0,

    pub fn init(min: f32, max: f32, initial: f32, step: f32) SliderState {
        const lo = if (std.math.isFinite(min)) min else 0.0;
        const hi = if (std.math.isFinite(max) and max >= lo) max else lo;
        const s = if (std.math.isFinite(step) and step > 0.0) step else 0.0;
        var st = SliderState{ .min = lo, .max = hi, .value = lo, .step = s };
        _ = st.setValue(initial);
        return st;
    }

    pub fn span(self: SliderState) f32 {
        return self.max - self.min;
    }

    pub fn normalized(self: SliderState) f32 {
        const sp = self.span();
        if (sp <= 0.0) return 0.0;
        return std.math.clamp((self.value - self.min) / sp, 0.0, 1.0);
    }

    pub fn quantize(self: SliderState, raw: f32) f32 {
        if (!std.math.isFinite(raw)) return self.value;
        var v = std.math.clamp(raw, self.min, self.max);
        if (self.step > 0.0) {
            const k = @round((v - self.min) / self.step);
            v = std.math.clamp(self.min + k * self.step, self.min, self.max);
        }
        return v;
    }

    /// Sets the value (clamped & quantized). Returns `true` if `self.value` changed.
    pub fn setValue(self: *SliderState, raw: f32) bool {
        const next = self.quantize(raw);
        if (next == self.value) return false;
        self.value = next;
        return true;
    }

    /// Sets the value from a normalized `0.0..1.0` position.
    pub fn setNormalized(self: *SliderState, t: f32) bool {
        if (!std.math.isFinite(t)) return false;
        const clamped_t = std.math.clamp(t, 0.0, 1.0);
        return self.setValue(self.min + clamped_t * self.span());
    }

    /// Increments or decrements by `units` steps (or 1% of span when continuous).
    pub fn nudge(self: *SliderState, units: f32, fine: bool) bool {
        if (!std.math.isFinite(units) or units == 0.0) return false;
        const base_step = if (self.step > 0.0) self.step else self.span() * 0.01;
        const div = if (fine and self.fine_divisor > 0.0) self.fine_divisor else 1.0;
        const delta = units * (base_step / div);
        if (fine and self.step > 0.0) {
            // Fine nudge bypasses coarse step snapping while staying clamped.
            const next = std.math.clamp(self.value + delta, self.min, self.max);
            if (next == self.value) return false;
            self.value = next;
            return true;
        }
        return self.setValue(self.value + delta);
    }

    pub fn valueFromPosition(self: SliderState, pointer_x: f32, track_x: f32, track_w: f32) f32 {
        if (track_w <= 0.0 or !std.math.isFinite(pointer_x)) return self.value;
        const t = std.math.clamp((pointer_x - track_x) / track_w, 0.0, 1.0);
        return self.quantize(self.min + t * self.span());
    }

    pub fn beginDrag(self: *SliderState, pointer_x: f32, track_x: f32, track_w: f32) bool {
        self.dragging = true;
        self.drag_origin_value = self.value;
        return self.setValue(self.valueFromPosition(pointer_x, track_x, track_w));
    }

    pub fn updateDrag(self: *SliderState, pointer_x: f32, track_x: f32, track_w: f32) bool {
        if (!self.dragging) return false;
        return self.setValue(self.valueFromPosition(pointer_x, track_x, track_w));
    }

    pub fn endDrag(self: *SliderState) void {
        self.dragging = false;
    }

    pub fn cancelDrag(self: *SliderState) bool {
        if (!self.dragging) return false;
        self.dragging = false;
        return self.setValue(self.drag_origin_value);
    }
};

test "SliderState clamps, quantizes, nudges, and maps pointer drags" {
    var s = SliderState.init(0.0, 100.0, 23.0, 5.0);
    try std.testing.expectEqual(@as(f32, 25.0), s.value);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), s.normalized(), 1e-5);

    try std.testing.expect(s.nudge(2.0, false));
    try std.testing.expectEqual(@as(f32, 35.0), s.value);

    try std.testing.expect(s.nudge(1.0, true));
    try std.testing.expectApproxEqAbs(@as(f32, 35.5), s.value, 1e-5);

    try std.testing.expect(s.beginDrag(150.0, 100.0, 200.0));
    try std.testing.expectEqual(@as(f32, 25.0), s.value);
    try std.testing.expect(s.updateDrag(260.0, 100.0, 200.0));
    try std.testing.expectEqual(@as(f32, 80.0), s.value);
    try std.testing.expect(s.cancelDrag());
    try std.testing.expectApproxEqAbs(@as(f32, 35.5), s.value, 2.5);
    try std.testing.expect(!s.dragging);
}
