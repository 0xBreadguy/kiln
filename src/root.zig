//! Kiln: Standalone Zig + Clay v0.14 + Instanced GLES3/OpenGL micro-engine.
pub const layout = struct {
    pub const clay = @import("layout/clay.zig");
    pub const custom = @import("layout/custom.zig");
    pub const format = @import("layout/format.zig");
    pub const semantics = @import("layout/semantics.zig");
};

pub const gfx = struct {
    pub const gl = @import("gfx/gl.zig");
    pub const shaders = @import("gfx/shaders.zig");
    pub const textures = @import("gfx/textures.zig");
    pub const viewport = @import("gfx/viewport.zig");
    pub const renderer = @import("gfx/renderer.zig");
};

pub const text = struct {
    pub const lz4 = @import("text/lz4.zig");
    pub const eac_r11 = @import("text/eac_r11.zig");
    pub const atlas = @import("text/atlas.zig");
    pub const wrap = @import("text/wrap.zig");
};

pub const json = struct {
    pub const cursor = @import("json/cursor.zig");
    pub const scan = @import("json/scan.zig");
};

pub const host = struct {
    pub const types = @import("host/host.zig");
    pub const sdl3 = @import("host/sdl3.zig");
};

pub const headless = struct {
    pub const clock = @import("headless/clock.zig");
    pub const egl = @import("headless/egl.zig");
    pub const readback = @import("headless/readback.zig");
    pub const png = @import("headless/png.zig");
    pub const driver = @import("headless/driver.zig");
};

pub const motion = @import("motion.zig");
pub const loop = @import("loop.zig");
pub const pool = @import("pool.zig");

test {
    _ = json.scan;
    _ = json.cursor;
    _ = motion;
    _ = loop;
    _ = layout.format;
    _ = layout.clay;
    _ = layout.semantics;
    _ = text.lz4;
    _ = text.eac_r11;
    _ = text.atlas;
    _ = text.wrap;
    _ = gfx.shaders;
    _ = gfx.textures;
    _ = gfx.viewport;
    _ = headless.clock;
    _ = headless.png;
    _ = headless.driver;
}
