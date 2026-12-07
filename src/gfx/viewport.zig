//! First-class two-phase custom multi-pass GPU viewport hook API.
//! Allows arbitrary HDR/DoF/bloom/3D render pipelines to execute inside
//! any Clay layout region with hard GL state isolation, shared shader caching, semantic
//! observability, and viewport-local normalized UV input routing.
const std = @import("std");
const gl_mod = @import("gl.zig");
const shaders_mod = @import("shaders.zig");
const semantics_mod = @import("../layout/semantics.zig");
const host_mod = @import("../host/host.zig");

pub const LogicalRect = struct { x: f32, y: f32, w: f32, h: f32 };
pub const PixelRect = struct { x: i32, y: i32, w: i32, h: i32 }; // GL bottom-left origin

pub const ViewportContext = struct {
    /// Clay layout box in logical coordinates (top-left origin).
    logical: LogicalRect,
    /// Exact integer physical framebuffer rect (bottom-left GL origin, scaled by DPR).
    physical: PixelRect,
    /// Active Clay scissor intersection in physical GL pixels (null = unclipped).
    clip: ?PixelRect,
    /// Full framebuffer dimensions (e.g. 3840x2160 in 4K headless export).
    fb_width: i32,
    fb_height: i32,
    dpr: f32,
    /// Target FBO that Kiln is compositing into (0 for default window, offscreen FBO in headless).
    main_fbo: u32,
    /// Deterministic time & frame counters (virtual clock in headless, monotonic in desktop).
    time_secs: f64,
    dt_secs: f32,
    frame_index: u64,
    /// Increments on every EGL/GL context recreation so the consumer rebuilds FBOs/shaders.
    gl_generation: u32,
    headless: bool,
    /// Probed GPU capabilities (`ext_color_buffer_float`, `max_texture_size`, anisotropy, EAC/ETC2).
    caps: gl_mod.GlCaps,
    /// Shared `glProgramBinary` disk cache so custom viewport shaders reuse Kiln's binary cache.
    program_cache: *shaders_mod.ProgramCache,
};

pub const ViewportInput = struct {
    kind: enum(u8) { pointer_move, pointer_down, pointer_up, wheel },
    /// Normalized [0..1, 0..1] top-left UV inside the viewport box.
    uv: [2]f32,
    /// Pixel delta for drag or wheel scroll.
    delta: [2]f32 = .{ 0, 0 },
    button: u8 = 0,
    modifiers: u8 = 0,
    /// Input provenance (`.user`, `.agent`, or `.programmatic`).
    source: host_mod.InputSource = .user,
};

pub const CompositeResult = union(enum) {
    /// Kiln composites this resolved 2D texture into the Clay box (respects corner_radius & scissor).
    texture: struct {
        tex_id: u32,
        uv_flip_y: bool = true,
        premultiplied: bool = false,
        corner_radius: [4]f32 = .{ 0, 0, 0, 0 },
        opacity: f32 = 1.0,
    },
    /// Consumer will draw directly into `main_fbo` during the paint-order `composite` callback.
    direct_draw,
    /// Nothing to composite this frame (e.g. hidden/skipped).
    skip,
};

pub const ViewportHooks = struct {
    ctx: *anyopaque,
    /// Phase 1: Runs AFTER Clay layout resolves PixelRect and BEFORE Kiln clears main_fbo.
    prepare: *const fn (ctx: *anyopaque, vp: ViewportContext) CompositeResult,
    /// Optional Phase 2: Called in exact Clay paint order only when `prepare` returned `.direct_draw`.
    composite: ?*const fn (ctx: *anyopaque, vp: ViewportContext) void = null,
    /// Optional: emit projected 2D bounds / 3D telemetry into Kiln's semantic snapshot tree.
    describe: ?*const fn (ctx: *anyopaque, vp: ViewportContext, out: *semantics_mod.SemanticWriter) void = null,
    /// Optional: viewport-local pointer/drag/wheel input with normalized [0..1, 0..1] UVs.
    on_input: ?*const fn (ctx: *anyopaque, input: ViewportInput) bool = null,
    /// Optional: called before EGL teardown or context loss so consumer frees FBOs/VAOs cleanly.
    teardown: ?*const fn (ctx: *anyopaque, gl_valid: bool) void = null,
};

pub const GpuViewport = struct {
    id: u32,
    hooks: ViewportHooks,
    /// `.dynamic` bypasses retained-frame skip; `.keyed` lets Kiln replay retained frames
    /// at 4 Hz idle until the content key changes.
    retention: union(enum) { dynamic, keyed: u64 } = .dynamic,
};

/// Maps a logical canvas pointer coordinate `(x, y)` into normalized `[0..1, 0..1]` UV inside `rect`.
/// Returns `null` when outside `rect` or if `rect` is degenerate.
pub fn mapPointerToViewport(rect: LogicalRect, x: f32, y: f32) ?[2]f32 {
    if (rect.w <= 0.0 or rect.h <= 0.0) return null;
    if (x < rect.x or x > rect.x + rect.w or y < rect.y or y > rect.y + rect.h) return null;
    return .{
        std.math.clamp((x - rect.x) / rect.w, 0.0, 1.0),
        std.math.clamp((y - rect.y) / rect.h, 0.0, 1.0),
    };
}

/// Maps a logical canvas pointer coordinate `(x, y)` into clamped `[0..1, 0..1]` UV inside `rect`,
/// even when `(x, y)` lies outside `rect` (for captured drag moves and releases).
/// Returns `null` only if `rect` is degenerate.
pub fn mapPointerToViewportClamped(rect: LogicalRect, x: f32, y: f32) ?[2]f32 {
    if (rect.w <= 0.0 or rect.h <= 0.0) return null;
    return .{
        std.math.clamp((x - rect.x) / rect.w, 0.0, 1.0),
        std.math.clamp((y - rect.y) / rect.h, 0.0, 1.0),
    };
}

test "mapPointerToViewport maps in-bounds logical points to normalized [0..1] UVs" {
    const r = LogicalRect{ .x = 100, .y = 50, .w = 800, .h = 400 };
    const uv = mapPointerToViewport(r, 500, 250).?;
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), uv[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), uv[1], 1e-5);
    try std.testing.expectEqual(@as(?[2]f32, null), mapPointerToViewport(r, 99.9, 250));
}

test "ViewportInput defaults source to .user and preserves explicit InputSource" {
    const def: ViewportInput = .{ .kind = .pointer_down, .uv = .{ 0.5, 0.5 } };
    try std.testing.expectEqual(host_mod.InputSource.user, def.source);

    const agent_in: ViewportInput = .{ .kind = .pointer_move, .uv = .{ 0.25, 0.75 }, .source = .agent };
    try std.testing.expectEqual(host_mod.InputSource.agent, agent_in.source);

    const prog_in: ViewportInput = .{ .kind = .wheel, .uv = .{ 0.5, 0.5 }, .source = .programmatic };
    try std.testing.expectEqual(host_mod.InputSource.programmatic, prog_in.source);
}
