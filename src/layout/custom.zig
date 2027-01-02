//! Tagged custom render payloads passed from Clay layout to Kiln's instanced renderer.
//!
//! IMPORTANT GUARDRAIL: Keep `payload` a tagged union (`union(CustomKind)`):
//! Zig 0.14.1 `ReleaseFast` miscompiles comptime-constant bare-union literals inside structs.
const viewport = @import("../gfx/viewport.zig");
const pass_mod = @import("../gfx/pass.zig");

pub const CustomKind = enum(u8) {
    sdf_rect,
    scrim,
    alpha_hole,
    gpu_viewport,
    app_custom,
    pass,
};

pub const CustomElement = struct {
    kind: CustomKind,
    payload: union(CustomKind) {
        sdf_rect: SdfRect,
        scrim: ScrimGradient,
        alpha_hole: AlphaHole,
        gpu_viewport: viewport.GpuViewport,
        app_custom: AppCustomDraw,
        pass: CustomPassRef,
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

    /// Batchable custom pass element: Kiln calls `p.emit` for this element in paint order and
    /// merges its `queuePassInstance` output with other elements that use the same `p`.
    /// `p` must outlive the retained frame; `data` must stay valid until `render()` returns.
    pub fn customPass(p: *const pass_mod.CustomPass, data: ?*const anyopaque) CustomElement {
        return .{ .kind = .pass, .payload = .{ .pass = .{ .pass = p, .data = data } } };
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
    /// Shifts the glow in logical px (+x right, +y down), turning it into a drop shadow. Like a CSS
    /// `box-shadow`, it is only painted outside the box itself.
    glow_offset: [2]f32 = .{ 0.0, 0.0 },
    corner_radii: [4]f32 = .{ 0, 0, 0, 0 }, // tl, tr, br, bl
    fill_fraction: f32 = 0.0,
    fill_accent: [4]f32 = .{ 0, 0, 0, 0 },
};

/// Smoothstep gradient over the whole box (hard edges, no corner radius). Scrims batch into the same
/// instanced draw as SDF rects; colors are quantized to RGBA8 before interpolation.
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
/// Costs one draw call and one GL state reset per element; prefer `CustomPassRef` for anything
/// that repeats.
pub const AppCustomDraw = struct {
    ctx: *anyopaque,
    draw: *const fn (ctx: *anyopaque, box: viewport.LogicalRect) void,
};

/// Payload for `CustomKind.pass`: a batchable `CustomPass` plus an optional per-element pointer
/// handed back to `CustomPass.emit`.
pub const CustomPassRef = struct {
    pass: *const pass_mod.CustomPass,
    data: ?*const anyopaque = null,
};

/// Image description for Clay image elements (`.image = .{ .imageData = layout.allocCustom(Image{...}) }`)
/// and `Renderer.queueImage`. `key` names a texture already uploaded to `Renderer.textures`;
/// an unknown key draws nothing.
pub const Image = struct {
    key: []const u8,
    /// Texture sub-rect `(u0, v0, u1, v1)`; v = 0 is the first uploaded row (top).
    uv: [4]f32 = .{ 0, 0, 1, 1 },
    /// True when the texture's RGB is already multiplied by its alpha.
    premultiplied: bool = false,
};
