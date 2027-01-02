//! Kiln: Standalone Zig + Clay v0.14 + Instanced GLES3/OpenGL micro-engine.
const std = @import("std");

/// Libc-free pure-Zig subset (also consumable on its own as the `kiln-core` module).
pub const core = @import("kiln-core");

pub const layout = struct {
    pub const clay = @import("layout/clay.zig");
    pub const custom = @import("layout/custom.zig");
    pub const format = core.layout.format;
    pub const semantics = @import("layout/semantics.zig");
};

pub const gfx = struct {
    pub const gl = @import("gfx/gl.zig");
    pub const shaders = @import("gfx/shaders.zig");
    pub const textures = @import("gfx/textures.zig");
    pub const viewport = @import("gfx/viewport.zig");
    pub const frame_tables = @import("gfx/frame_tables.zig");
    pub const renderer = @import("gfx/renderer.zig");
    pub const pass = @import("gfx/pass.zig");
};

pub const text = struct {
    pub const lz4 = core.text.lz4;
    /// Strict superset of `core.text.eac_r11` plus native parallel encode/compress.
    pub const eac_r11 = @import("text/eac_r11.zig");
    pub const atlas = @import("text/atlas.zig");
    pub const wrap = @import("text/wrap.zig");
};

pub const json = core.json;

pub const host = struct {
    pub const types = @import("host/host.zig");
    pub const sdl3 = @import("host/sdl3.zig");
};

pub const headless = struct {
    pub const clock = core.headless.clock;
    pub const egl = @import("headless/egl.zig");
    pub const readback = @import("headless/readback.zig");
    pub const png = @import("headless/png.zig");
    pub const session = @import("headless/session.zig");
    pub const cpu_driver = @import("headless/cpu_driver.zig");
    pub const driver = @import("headless/driver.zig");
    pub const paint_contract = @import("headless/paint_contract.zig");
    pub const trace = @import("headless/trace.zig");
};

pub const motion = core.motion;
pub const loop = core.loop;
pub const pool = @import("pool.zig");

/// Number of `test` declarations `zig build test` must collect from this (native) module.
/// Together with `core.min_test_count` (12) and the 3 baked-atlas tests this keeps the host
/// suite pinned at >= 40 tests across native, core, and atlas artifacts.
const min_test_count: usize = 25;

test {
    // Core-owned tests run in the dedicated `kiln-core` test artifact (`src/core.zig`).
    _ = layout.clay;
    _ = layout.semantics;
    _ = text.eac_r11;
    _ = text.atlas;
    _ = text.wrap;
    _ = gfx.gl;
    _ = gfx.shaders;
    _ = gfx.textures;
    _ = gfx.viewport;
    _ = gfx.frame_tables;
    _ = headless.png;
    _ = headless.readback;
    _ = headless.session;
    _ = headless.cpu_driver;
    _ = headless.driver;
    _ = headless.paint_contract;
    _ = headless.trace;
    _ = host.types;
    _ = host.sdl3;
    _ = pool;
    _ = @import("tmp_name.zig");
}

test "kiln re-exports kiln-core declarations with identical types" {
    try std.testing.expect(motion.Spring == core.motion.Spring);
    try std.testing.expect(loop.FramePacer == core.loop.FramePacer);
    try std.testing.expect(json.cursor.Cursor == core.json.cursor.Cursor);
    try std.testing.expect(headless.clock.VirtualClock == core.headless.clock.VirtualClock);
    try std.testing.expect(text.eac_r11.QualityStats == core.text.eac_r11.QualityStats);
    try std.testing.expect(text.eac_r11.decodeBlock == core.text.eac_r11.decodeBlock);
    try std.testing.expect(@TypeOf(text.lz4.decompress) == @TypeOf(core.text.lz4.decompress));
    // Native superset still owns the threaded encoders.
    try std.testing.expect(@hasDecl(text.eac_r11, "encodeImage"));
    try std.testing.expect(@hasDecl(text.eac_r11, "compressStream"));
    try std.testing.expect(!@hasDecl(core.text.eac_r11, "encodeImage"));
}

test "kiln host suite collects its native unit tests" {
    const builtin = @import("builtin");
    try std.testing.expect(builtin.test_functions.len >= min_test_count);
}
