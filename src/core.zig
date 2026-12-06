//! `kiln-core`: the libc-free, thread-free, OS-free pure-Zig subset of Kiln.
//!
//! Builds for any target Zig supports, including `wasm32-freestanding` with
//! `.link_libc = false` (verified by `zig build smoke-core`). The module leaves `.target`
//! and `.link_libc` unset so it inherits whatever its importer uses.
//!
//! Native consumers get the same declarations through `kiln.core` and the matching
//! `kiln.*` re-exports (`kiln.motion == kiln.core.motion`, etc.).
pub const json = struct {
    pub const cursor = @import("json/cursor.zig");
    pub const scan = @import("json/scan.zig");
};

pub const motion = @import("motion.zig");
pub const loop = @import("loop.zig");

pub const layout = struct {
    pub const format = @import("layout/format.zig");
};

pub const headless = struct {
    pub const clock = @import("headless/clock.zig");
};

pub const text = struct {
    pub const lz4 = @import("text/lz4.zig");
    pub const eac_r11 = @import("text/eac_r11_codec.zig");
};

/// Number of `test` declarations `zig build test` must collect from this module.
/// Guards against moved tests silently dropping out of collection.
pub const min_test_count: usize = 12;

test {
    _ = json.cursor;
    _ = json.scan;
    _ = motion;
    _ = loop;
    _ = layout.format;
    _ = headless.clock;
    _ = text.lz4;
    _ = text.eac_r11;
}

test "kiln-core collects every moved unit test" {
    const builtin = @import("builtin");
    try @import("std").testing.expect(builtin.test_functions.len >= min_test_count);
}
