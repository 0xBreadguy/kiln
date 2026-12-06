//! Tagged custom render payloads passed from Clay layout to Kiln's instanced renderer.
//!
//! IMPORTANT GUARDRAIL: Keep `payload` a tagged union (`union(CustomKind)`):
//! Zig 0.14.1 `ReleaseFast` miscompiles comptime-constant bare-union literals inside structs.
const viewport = @import("../gfx/viewport.zig");

pub const CustomKind = enum(u8) {
    sdf_rect,
    scrim,
    alpha_hole,
    gpu_viewport,
    app_custom,
};

pub const CustomElement = struct {
    kind: CustomKind,
    payload: union(CustomKind) {
        sdf_rect: SdfRect,
        scrim: ScrimGradient,
        alpha_hole: AlphaHole,
        gpu_viewport: viewport.GpuViewport,
        app_custom: AppCustomDraw,
    },

    pub fn sdfRect(v: SdfRect) CustomElement {
        return .{ .kind = .sdf_rect, .payload = .{ .sdf_rect = v } };
    }

    pub fn scrim(v: ScrimGradient) CustomElement {
        return .{ .kind = .scrim, .payload = .{ .scrim = v } };
    }

    pub fn alphaHole(active: bool) CustomElement {
        return .{ .kind = .alpha_hole, .payload = .{ .alpha_hole = .{ .active = active } } };
    }

    pub fn gpuViewport(v: viewport.GpuViewport) CustomElement {
        return .{ .kind = .gpu_viewport, .payload = .{ .gpu_viewport = v } };
    }

    pub fn appCustom(v: AppCustomDraw) CustomElement {
        return .{ .kind = .app_custom, .payload = .{ .app_custom = v } };
    }
};

pub const SdfRect = struct {
    fill_top: [4]f32 = .{ 0, 0, 0, 0 },
    fill_bottom: [4]f32 = .{ 0, 0, 0, 0 },
    border_color: [4]f32 = .{ 0, 0, 0, 0 },
    border_width: f32 = 0.0,
    glow_color: [3]f32 = .{ 0, 0, 0 },
    glow_strength: f32 = 0.0,
    glow_spread: f32 = 0.0,
    corner_radii: [4]f32 = .{ 0, 0, 0, 0 }, // tl, tr, br, bl
    fill_fraction: f32 = 0.0,
    fill_accent: [4]f32 = .{ 0, 0, 0, 0 },
};

pub const ScrimGradient = struct {
    color_top: [4]f32,
    color_bottom: [4]f32,
    horizontal: bool = false,
};

/// Writes alpha=0 (blending off) so an underlying native video/camera surface punches through.
pub const AlphaHole = struct {
    active: bool = true,
};

/// Escape hatch for consumer-defined 2D paint-order callbacks (Kiln restores GL state after).
pub const AppCustomDraw = struct {
    ctx: *anyopaque,
    draw: *const fn (ctx: *anyopaque, box: viewport.LogicalRect) void,
};
