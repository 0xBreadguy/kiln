//! Pure, freestanding list highlight/selection navigation state machine (`ListNav`).
const std = @import("std");

pub const ListNav = struct {
    count: usize = 0,
    active: ?usize = null,
    selected: ?usize = null,
    wrap: bool = false,

    pub fn setCount(self: *ListNav, count: usize) void {
        self.count = count;
        if (count == 0) {
            self.active = null;
            self.selected = null;
            return;
        }
        if (self.active) |a| if (a >= count) {
            self.active = count - 1;
        };
        if (self.selected) |s| if (s >= count) {
            self.selected = count - 1;
        };
    }

    pub fn first(self: *ListNav) bool {
        if (self.count == 0) return false;
        const prev = self.active;
        self.active = 0;
        return prev != self.active;
    }

    pub fn last(self: *ListNav) bool {
        if (self.count == 0) return false;
        const prev = self.active;
        self.active = self.count - 1;
        return prev != self.active;
    }

    pub fn activate(self: *ListNav, index: usize) bool {
        if (index >= self.count) return false;
        const prev = self.active;
        self.active = index;
        return prev != self.active;
    }

    pub fn move(self: *ListNav, delta: i32) bool {
        if (self.count == 0 or delta == 0) return false;
        const prev = self.active;
        const mag: usize = @intCast(@abs(delta));
        self.active = if (delta > 0) self.stepForward(mag) else self.stepBackward(mag);
        return prev != self.active;
    }

    fn stepForward(self: ListNav, mag: usize) usize {
        if (self.active) |a| {
            const cur = @min(a, self.count - 1);
            if (!self.wrap) return @min(cur +| mag, self.count - 1);
            const step = mag % self.count;
            const dist = self.count - cur;
            return if (step < dist) cur + step else step - dist;
        }
        return if (self.wrap) (mag - 1) % self.count else @min(mag - 1, self.count - 1);
    }

    fn stepBackward(self: ListNav, mag: usize) usize {
        if (self.active) |a| {
            const cur = @min(a, self.count - 1);
            if (!self.wrap) return cur -| mag;
            const step = mag % self.count;
            return if (cur >= step) cur - step else self.count - (step - cur);
        }
        if (self.wrap) return self.count - 1 - ((mag - 1) % self.count);
        return (self.count - 1) -| (mag - 1);
    }

    pub fn page(self: *ListNav, page_size: usize, down: bool) bool {
        if (self.count == 0) return false;
        const prev = self.active;
        const mag = @max(@as(usize, 1), page_size);
        self.active = if (down) self.stepForward(mag) else self.stepBackward(mag);
        return prev != self.active;
    }

    pub fn commitActive(self: *ListNav) ?usize {
        const a = self.active orelse return null;
        if (a >= self.count) return null;
        self.selected = a;
        return a;
    }

    /// Case-insensitive ASCII prefix match starting after `active` (wrapping around).
    /// Updates `active` and returns the matched index if found.
    pub fn typeahead(self: *ListNav, labels: []const []const u8, prefix: []const u8) ?usize {
        if (labels.len == 0) {
            self.setCount(0);
            return null;
        }
        if (prefix.len == 0) return null;
        self.setCount(labels.len);
        const start = if (self.active) |a| (a + 1) % labels.len else 0;
        for (0..labels.len) |offset| {
            const idx = (start + offset) % labels.len;
            if (startsWithAsciiIgnoreCase(labels[idx], prefix)) {
                self.active = idx;
                return idx;
            }
        }
        return null;
    }
};

fn startsWithAsciiIgnoreCase(haystack: []const u8, prefix: []const u8) bool {
    if (haystack.len < prefix.len) return false;
    for (haystack[0..prefix.len], prefix) |a, b| {
        if (std.ascii.toLower(a) != std.ascii.toLower(b)) return false;
    }
    return true;
}

test "ListNav moves with clamp/wrap, pages, commits, and supports typeahead" {
    var nav = ListNav{ .wrap = true };
    const labels = [_][]const u8{ "Alpha", "Beta", "Gamma", "Garage" };
    nav.setCount(labels.len);

    try std.testing.expect(nav.move(1));
    try std.testing.expectEqual(@as(?usize, 0), nav.active);
    try std.testing.expect(nav.move(-1));
    try std.testing.expectEqual(@as(?usize, 3), nav.active);
    try std.testing.expectEqual(@as(?usize, 3), nav.commitActive());
    try std.testing.expectEqual(@as(?usize, 3), nav.selected);

    // Typeahead wraps around and advances through matching prefixes
    try std.testing.expectEqual(@as(?usize, 2), nav.typeahead(&labels, "ga"));
    try std.testing.expectEqual(@as(?usize, 3), nav.typeahead(&labels, "ga"));

    // Shrinking count clamps safely
    nav.setCount(2);
    try std.testing.expectEqual(@as(?usize, 1), nav.active);
    try std.testing.expectEqual(@as(?usize, 1), nav.selected);
}

test "ListNav move handles extreme counts and minInt(i32) deltas without overflow" {
    const max_count = std.math.maxInt(usize);
    var nav = ListNav{ .wrap = true };
    nav.setCount(max_count);

    try std.testing.expect(nav.move(-1));
    try std.testing.expectEqual(@as(?usize, max_count - 1), nav.active);
    try std.testing.expect(nav.move(1));
    try std.testing.expectEqual(@as(?usize, 0), nav.active);

    // minInt(i32) backward wrap & clamp must not overflow
    try std.testing.expect(nav.move(std.math.minInt(i32)));
    const expected_wrap = max_count - (@as(usize, @intCast(@abs(std.math.minInt(i32)))) % max_count);
    try std.testing.expectEqual(@as(?usize, expected_wrap), nav.active);

    nav.wrap = false;
    try std.testing.expect(nav.activate(0));
    try std.testing.expect(!nav.move(std.math.minInt(i32)));
    try std.testing.expectEqual(@as(?usize, 0), nav.active);
    try std.testing.expect(nav.activate(max_count - 1));
    try std.testing.expect(!nav.move(std.math.maxInt(i32)));
    try std.testing.expectEqual(@as(?usize, max_count - 1), nav.active);

    // page() honors full usize distances without i32 truncation
    const large_page: usize = @as(usize, std.math.maxInt(i32)) + 1;
    try std.testing.expect(nav.activate(0));
    try std.testing.expect(nav.page(large_page, true));
    try std.testing.expectEqual(@as(?usize, large_page), nav.active);

    // Empty typeahead clears stale active/selected state; commitActive rejects stale indices
    const empty: []const []const u8 = &.{};
    try std.testing.expectEqual(@as(?usize, null), nav.typeahead(empty, "a"));
    try std.testing.expectEqual(@as(?usize, null), nav.commitActive());
    nav.count = 1;
    nav.active = 4;
    try std.testing.expectEqual(@as(?usize, null), nav.commitActive());
}
