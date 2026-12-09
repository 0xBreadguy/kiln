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

    const Bounds = struct { lo: f32, hi: f32 };

    fn validBounds(self: SliderState) ?Bounds {
        if (!std.math.isFinite(self.min) or !std.math.isFinite(self.max)) return null;
        return .{ .lo = self.min, .hi = @max(self.min, self.max) };
    }

    pub fn init(min: f32, max: f32, initial: f32, step: f32) SliderState {
        const lo = if (std.math.isFinite(min)) min else 0.0;
        const hi = if (std.math.isFinite(max) and max >= lo) max else lo;
        const s = if (std.math.isFinite(step) and step > 0.0) step else 0.0;
        var st = SliderState{ .min = lo, .max = hi, .value = lo, .step = s };
        _ = st.setValue(initial);
        st.drag_origin_value = st.value;
        return st;
    }

    pub fn span(self: SliderState) f32 {
        const b = self.validBounds() orelse return 0.0;
        const sp = b.hi - b.lo;
        if (sp <= 0.0) return 0.0;
        return if (std.math.isFinite(sp)) sp else std.math.floatMax(f32);
    }

    pub fn normalized(self: SliderState) f32 {
        const b = self.validBounds() orelse return 0.0;
        if (!std.math.isFinite(self.value)) return 0.0;
        const sp = @as(f64, b.hi) - @as(f64, b.lo);
        if (sp <= 0.0) return 0.0;
        const t: f32 = @floatCast((@as(f64, self.value) - @as(f64, b.lo)) / sp);
        return std.math.clamp(t, 0.0, 1.0);
    }

    pub fn quantize(self: SliderState, raw: f32) f32 {
        const b = self.validBounds() orelse return self.value;
        if (!std.math.isFinite(raw)) return self.value;
        var v = std.math.clamp(raw, b.lo, b.hi);
        if (std.math.isFinite(self.step) and self.step > 0.0) {
            const lo64: f64 = b.lo;
            const step64: f64 = self.step;
            const origin = @rem(lo64, step64);
            const k = @round((@as(f64, v) - origin) / step64);
            v = @floatCast(std.math.clamp(origin + k * step64, lo64, @as(f64, b.hi)));
        }
        return v;
    }

    /// Sets the value (clamped & quantized). Returns `true` if `self.value` changed.
    pub fn setValue(self: *SliderState, raw: f32) bool {
        if (!std.math.isFinite(raw) or self.validBounds() == null) return false;
        const next = self.quantize(raw);
        if (next == self.value) return false;
        self.value = next;
        return true;
    }

    /// Sets the value from a normalized `0.0..1.0` position.
    pub fn setNormalized(self: *SliderState, t: f32) bool {
        const b = self.validBounds() orelse return false;
        if (!std.math.isFinite(t)) return false;
        const clamped_t: f64 = std.math.clamp(t, 0.0, 1.0);
        const raw: f32 = @floatCast((1.0 - clamped_t) * @as(f64, b.lo) + clamped_t * @as(f64, b.hi));
        return self.setValue(raw);
    }

    /// Increments or decrements by `units` steps (or 1% of span when continuous).
    pub fn nudge(self: *SliderState, units: f32, fine: bool) bool {
        const b = self.validBounds() orelse return false;
        if (!std.math.isFinite(units) or units == 0.0 or !std.math.isFinite(self.value)) return false;
        const has_step = std.math.isFinite(self.step) and self.step > 0.0;
        const base_step: f64 = if (has_step)
            @as(f64, self.step)
        else
            (@as(f64, b.hi) - @as(f64, b.lo)) * 0.01;
        const div: f64 = if (fine and std.math.isFinite(self.fine_divisor) and self.fine_divisor > 0.0)
            @as(f64, self.fine_divisor)
        else
            1.0;
        const raw: f32 = @floatCast(std.math.clamp(
            @as(f64, self.value) + @as(f64, units) * (base_step / div),
            @as(f64, b.lo),
            @as(f64, b.hi),
        ));
        if (fine and has_step) {
            // Fine nudge bypasses coarse step snapping while staying clamped.
            if (raw == self.value) return false;
            self.value = raw;
            return true;
        }
        return self.setValue(raw);
    }

    pub fn valueFromPosition(self: SliderState, pointer_x: f32, track_x: f32, track_w: f32) f32 {
        const b = self.validBounds() orelse return self.value;
        if (!std.math.isFinite(pointer_x) or !std.math.isFinite(track_x) or !std.math.isFinite(track_w) or track_w <= 0.0) {
            return self.value;
        }
        const t = std.math.clamp((@as(f64, pointer_x) - @as(f64, track_x)) / @as(f64, track_w), 0.0, 1.0);
        const raw: f32 = @floatCast((1.0 - t) * @as(f64, b.lo) + t * @as(f64, b.hi));
        return self.quantize(raw);
    }

    pub fn beginDrag(self: *SliderState, pointer_x: f32, track_x: f32, track_w: f32) bool {
        if (!self.dragging) {
            self.dragging = true;
            self.drag_origin_value = self.value;
        }
        const next = self.valueFromPosition(pointer_x, track_x, track_w);
        if (!std.math.isFinite(next) or next == self.value) return false;
        self.value = next;
        return true;
    }

    pub fn updateDrag(self: *SliderState, pointer_x: f32, track_x: f32, track_w: f32) bool {
        if (!self.dragging) return false;
        const next = self.valueFromPosition(pointer_x, track_x, track_w);
        if (!std.math.isFinite(next) or next == self.value) return false;
        self.value = next;
        return true;
    }

    pub fn endDrag(self: *SliderState) void {
        self.dragging = false;
    }

    /// Cancels an active drag and restores the exact pre-drag value (clamped to current
    /// bounds without re-quantizing through coarse `step`). Returns `true` if `value` changed.
    pub fn cancelDrag(self: *SliderState) bool {
        if (!self.dragging) return false;
        self.dragging = false;
        const b = self.validBounds() orelse return false;
        const origin = if (std.math.isFinite(self.drag_origin_value))
            self.drag_origin_value
        else if (std.math.isFinite(self.value))
            self.value
        else
            b.lo;
        const next = std.math.clamp(origin, b.lo, b.hi);
        if (next == self.value) return false;
        self.value = next;
        return true;
    }
};

test "SliderState clamps, quantizes, nudges, and maps pointer drags" {
    var s = SliderState.init(0.0, 100.0, 23.0, 5.0);
    try std.testing.expectEqual(@as(f32, 25.0), s.value);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), s.normalized(), 1e-5);

    try std.testing.expect(s.nudge(2.0, false));
    try std.testing.expectEqual(@as(f32, 35.0), s.value);

    try std.testing.expect(s.nudge(1.0, true));
    try std.testing.expectEqual(@as(f32, 35.5), s.value);

    try std.testing.expect(s.beginDrag(150.0, 100.0, 200.0));
    try std.testing.expectEqual(@as(f32, 25.0), s.value);
    try std.testing.expect(s.updateDrag(260.0, 100.0, 200.0));
    try std.testing.expectEqual(@as(f32, 80.0), s.value);
    try std.testing.expect(s.cancelDrag());
    try std.testing.expectEqual(@as(f32, 35.5), s.value);
    try std.testing.expect(!s.dragging);
    // Cancelling again when not dragging is a no-op
    try std.testing.expect(!s.cancelDrag());
}

test "SliderState cancelDrag restores exact fine-nudged value and respects mutated bounds" {
    var s = SliderState.init(0.0, 100.0, 35.0, 5.0);
    try std.testing.expect(s.nudge(1.0, true));
    try std.testing.expectEqual(@as(f32, 35.5), s.value);

    // Invalid track geometry during drag does not snap fine-nudged value or report change
    try std.testing.expect(!s.beginDrag(150.0, 100.0, 0.0));
    try std.testing.expectEqual(@as(f32, 35.5), s.value);
    try std.testing.expect(!s.updateDrag(std.math.nan(f32), 100.0, 200.0));
    try std.testing.expectEqual(@as(f32, 35.5), s.value);
    // Cancelling when value never diverged from origin returns false
    try std.testing.expect(!s.cancelDrag());
    try std.testing.expectEqual(@as(f32, 35.5), s.value);

    // Drag to a different value, repeat beginDrag while dragging, then cancel restores original 35.5
    try std.testing.expect(s.beginDrag(120.0, 100.0, 200.0));
    try std.testing.expectEqual(@as(f32, 10.0), s.value);
    try std.testing.expect(s.beginDrag(140.0, 100.0, 200.0));
    try std.testing.expectEqual(@as(f32, 20.0), s.value);
    try std.testing.expect(s.cancelDrag());
    try std.testing.expectEqual(@as(f32, 35.5), s.value);

    // Drag to a different value, then shrink bounds before cancelling
    try std.testing.expect(s.beginDrag(120.0, 100.0, 200.0));
    try std.testing.expectEqual(@as(f32, 10.0), s.value);
    s.max = 30.0;
    try std.testing.expect(s.cancelDrag());
    try std.testing.expectEqual(@as(f32, 30.0), s.value);
}

test "SliderState handles NaN, Inf, and degenerate bounds safely" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);

    // Degenerate min >= max and non-finite inputs
    var deg = SliderState.init(10.0, 5.0, 7.0, -2.0);
    try std.testing.expectEqual(@as(f32, 10.0), deg.min);
    try std.testing.expectEqual(@as(f32, 10.0), deg.max);
    try std.testing.expectEqual(@as(f32, 10.0), deg.value);
    try std.testing.expectEqual(@as(f32, 0.0), deg.span());
    try std.testing.expectEqual(@as(f32, 0.0), deg.normalized());
    try std.testing.expect(!deg.setValue(nan));
    try std.testing.expect(!deg.setNormalized(inf));
    try std.testing.expect(!deg.nudge(1.0, false));

    // Mutated inverted bounds & non-finite step/track args never panic or produce NaN
    var s = SliderState{ .min = 20.0, .max = 10.0, .value = 20.0, .step = inf, .fine_divisor = inf };
    try std.testing.expectEqual(@as(f32, 0.0), s.span());
    try std.testing.expectEqual(@as(f32, 20.0), s.quantize(15.0));
    try std.testing.expectEqual(@as(f32, 20.0), s.valueFromPosition(50.0, nan, 100.0));
    try std.testing.expectEqual(@as(f32, 20.0), s.valueFromPosition(50.0, 0.0, nan));
    try std.testing.expectEqual(@as(f32, 20.0), s.valueFromPosition(50.0, 0.0, inf));
    try std.testing.expect(!s.nudge(1.0, true));

    // Extreme finite range whose f32 difference overflows does not produce NaN/Inf
    const wide_lo: f32 = -0x1.0p127;
    const wide_hi: f32 = 0x1.0p127;
    var wide = SliderState.init(wide_lo, wide_hi, 0.0, 0x1.0p126);
    try std.testing.expect(std.math.isFinite(wide.span()));
    try std.testing.expectEqual(@as(f32, 0.5), wide.normalized());
    try std.testing.expect(wide.setNormalized(1.0));
    try std.testing.expectEqual(wide_hi, wide.value);

    // Asymmetric extreme range preserves upper endpoint and fine quantization
    var asym = SliderState.init(-0x1.0p80, 1.0, 0.0, 0.0);
    try std.testing.expect(asym.setNormalized(1.0));
    try std.testing.expectEqual(@as(f32, 1.0), asym.value);
    var asym_step = SliderState.init(-0x1.0p80, 100.0, 0.0, 1.0);
    try std.testing.expectEqual(@as(f32, 42.0), asym_step.quantize(42.0));
}
