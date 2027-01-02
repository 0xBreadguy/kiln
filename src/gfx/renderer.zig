//! Unified instanced GLES3 / OpenGL 4.1 Core renderer for Clay render commands,
//! two-phase custom multi-pass GPU viewports (`GpuViewport`), and batchable consumer passes
//! (`CustomPass`).
//!
//! Frame VBO layout: `[glyphs][sdf rects][images][custom pass bytes]`. SDF rects stay immediately
//! after the glyphs so `replayPatched()` can address a rect slot without knowing about the later
//! lanes.
//!
//! Batching: primitives accumulate in four lanes that are drawn in a fixed order per batch,
//! `rects -> images -> custom pass -> text`. A primitive may join the open batch unless it
//! overlaps a pending primitive in a later lane (which Clay painted earlier but the batch would
//! draw later); in that case the batch is flushed first so paint order is preserved.
const std = @import("std");
const builtin = @import("builtin");
const gl_mod = @import("gl.zig");
const gl = gl_mod.c;
const shaders = @import("shaders.zig");
const textures_mod = @import("textures.zig");
const viewport_mod = @import("viewport.zig");
const pass_mod = @import("pass.zig");
const text_mod = @import("../text/atlas.zig");
const clay_mod = @import("../layout/clay.zig");
const clay = clay_mod.c;
const custom = @import("../layout/custom.zig");
const semantics_mod = @import("../layout/semantics.zig");
const host_mod = @import("../host/host.zig");

/// Matches Clay's scroll container cap, the deepest nesting its own clip elements can produce.
const SCISSOR_STACK_MAX: usize = 64;
const FRAME_RING_SLOTS: usize = 3;
/// Textures per instanced image draw (GL units `1..8`); unit 0 belongs to the text atlas.
const IMAGE_SLOTS: usize = shaders.IMAGE_TEXTURE_SLOTS;
const TEXTURE_UNITS: usize = 1 + IMAGE_SLOTS;

/// Compact SDF rect instance (88 bytes vs 136 bytes): 8-bit normalized RGBA colors
/// unpack directly into `vec4` attributes on GLES 3.0 and Desktop OpenGL 4.1 Core.
const SdfInstance = extern struct {
    rect: [4]f32,
    geometry: [4]f32,
    radii: [4]f32,
    color_top: [4]u8,
    color_bottom: [4]u8,
    border_color: [4]u8,
    glow: [4]f32,
    params: [2]f32,
    fill_accent: [4]u8,
};

comptime {
    // 88 bytes is a deliberate budget (dense UIs upload thousands of these per frame) and
    // `replayPatched()` addresses the frame VBO by this stride: materials belong in a `CustomPass`.
    if (@sizeOf(SdfInstance) != 88) @compileError("SdfInstance must stay exactly 88 bytes");
}

/// Instanced image payload (56 bytes): one textured, tinted, optionally rounded quad.
const ImageInstance = extern struct {
    rect: [4]f32, // x, y, w, h in logical coordinates
    uv: [4]f32, // u0, v0, u1, v1
    radii: [4]f32, // tl, tr, br, bl
    tint: [4]u8, // straight-alpha RGBA8
    aux: [4]u8, // x = texture slot 0..7 within the draw, y = 255 when the texture is premultiplied
};

comptime {
    if (@sizeOf(ImageInstance) != 56) @compileError("ImageInstance must stay exactly 56 bytes");
}

/// One instanced image draw: a span of `ImageInstance`s and the textures its slots refer to.
const ImageGroup = struct {
    first: u32,
    end: u32,
    tex: [IMAGE_SLOTS]gl.GLuint = @splat(0),
    tex_count: u8 = 0,
};

const Bounds = struct {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,

    fn fromRect(r: [4]f32) Bounds {
        return .{ .x0 = r[0], .y0 = r[1], .x1 = r[0] + r[2], .y1 = r[1] + r[3] };
    }

    fn fromLogical(r: viewport_mod.LogicalRect) Bounds {
        return .{ .x0 = r.x, .y0 = r.y, .x1 = r.x + r.w, .y1 = r.y + r.h };
    }

    inline fn intersects(a: Bounds, b: Bounds) bool {
        if (a.x0 >= b.x1 or a.x1 <= b.x0) return false;
        return a.y0 < b.y1 and a.y1 > b.y0;
    }

    fn merge(a: Bounds, b: Bounds) Bounds {
        return .{ .x0 = @min(a.x0, b.x0), .y0 = @min(a.y0, b.y0), .x1 = @max(a.x1, b.x1), .y1 = @max(a.y1, b.y1) };
    }
};

const SdfStyle = struct {
    col_top: [4]u8 = .{ 0, 0, 0, 0 },
    col_bot: [4]u8 = .{ 0, 0, 0, 0 },
    border_col: [4]u8 = .{ 0, 0, 0, 0 },
    border_w: f32 = 0.0,
    glow_col: [3]f32 = .{ 0, 0, 0 },
    glow_str: f32 = 0.0,
    glow_spread: f32 = 0.0,
    radii: [4]f32 = .{ 0, 0, 0, 0 },
    fill_frac: f32 = 0.0,
    fill_accent: [4]u8 = .{ 0, 0, 0, 0 },
};

const ScrimLocs = struct {
    uRect: gl.GLint = -1,
    uColorA: gl.GLint = -1,
    uColorB: gl.GLint = -1,
    uHorizontal: gl.GLint = -1,
};

const HoleLocs = struct {
    uRect: gl.GLint = -1,
};

const BlitLocs = struct {
    uRect: gl.GLint = -1,
    uBoxSize: gl.GLint = -1,
    uRadii: gl.GLint = -1,
    uFlipY: gl.GLint = -1,
    uOpacity: gl.GLint = -1,
    uPremultiplied: gl.GLint = -1,
};

const PreparedViewport = struct {
    id: u32,
    elem_id: u32,
    logical_clip: ?viewport_mod.LogicalRect,
    hooks: viewport_mod.ViewportHooks,
    ctx: viewport_mod.ViewportContext,
    result: viewport_mod.CompositeResult,
};

const CachedViewport = struct {
    id: u32,
    key: u64,
    hooks_ctx: *anyopaque,
    physical: viewport_mod.PixelRect,
    clip: ?viewport_mod.PixelRect,
    gl_generation: u32,
    result: viewport_mod.CompositeResult,
};

/// 8x8 tile index over the bounds pending in one batch lane (images, custom pass, or text).
/// An empty layer (`extent == null`) answers every query and clear with a single branch, so
/// frames that never use a lane pay nothing for it.
const SpatialLayer = struct {
    // Keep each tile's candidates contiguous. Bounds spanning tiles are copied to each
    // so a query scans just one slice per tile, with no node or bounds-index lookups.
    tiles: [64]std.ArrayList(Bounds) = @splat(.empty),
    mask: u64 = 0,
    extent: ?Bounds = null,

    fn deinit(self: *SpatialLayer, allocator: std.mem.Allocator) void {
        for (&self.tiles) |*tile| tile.deinit(allocator);
    }

    fn clear(self: *SpatialLayer) void {
        if (self.extent == null) return;
        var mask = self.mask;
        while (mask != 0) {
            const tile: usize = @ctz(mask);
            mask &= mask - 1;
            self.tiles[tile].clearRetainingCapacity();
        }
        self.mask = 0;
        self.extent = null;
    }

    /// Returns false when the entry could not be fully indexed (out of memory); the caller must
    /// then flush the batch so a missing entry can never hide an overlap.
    inline fn insert(self: *SpatialLayer, allocator: std.mem.Allocator, b: Bounds, tile_mask: u64) bool {
        self.extent = if (self.extent) |old| old.merge(b) else b;
        var mask = tile_mask;
        // Mark every touched tile before appending so clear also covers partial inserts.
        self.mask |= mask;
        while (mask != 0) {
            const tile: usize = @ctz(mask);
            mask &= mask - 1;
            self.tiles[tile].append(allocator, b) catch return false;
        }
        return true;
    }

    inline fn overlaps(self: *const SpatialLayer, bounds: Bounds, mask: u64) bool {
        return self.layerAnyMatch(bounds, mask, bounds, Bounds.intersects);
    }

    inline fn layerAnyMatch(self: *const SpatialLayer, bounds: Bounds, tile_mask: u64, ctx: anytype, comptime pred: anytype) bool {
        const extent = self.extent orelse return false;
        if (!bounds.intersects(extent)) return false;
        var mask = tile_mask & self.mask;
        while (mask != 0) {
            const tile: usize = @ctz(mask);
            mask &= mask - 1;
            for (self.tiles[tile].items) |item| {
                if (pred(ctx, item)) return true;
            }
        }
        return false;
    }
};

test "tile mask includes both endpoints, clamps offscreen edges and rejects inverted tile ranges" {
    var renderer: Renderer = undefined;
    renderer.setDimensions(1920, 1080, 1920, 1080);
    const edges = [_]f32{ -1, 0, 0.999, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    for (edges) |x0| {
        for (edges) |y0| {
            for (edges) |x1| {
                for (edges) |y1| {
                    const bounds = Bounds{ .x0 = x0 * 240, .y0 = y0 * 135, .x1 = x1 * 240, .y1 = y1 * 135 };
                    var expected: u64 = 0;
                    for (0..64) |i| {
                        const x: f32 = @floatFromInt(i % 8);
                        const y: f32 = @floatFromInt(i / 8);
                        if (x >= @floor(std.math.clamp(x0, 0, 7)) and x <= @floor(std.math.clamp(x1, 0, 7)) and
                            y >= @floor(std.math.clamp(y0, 0, 7)) and y <= @floor(std.math.clamp(y1, 0, 7)))
                            expected |= @as(u64, 1) << @intCast(i);
                    }
                    try std.testing.expectEqual(expected, renderer.boundsTileMask(bounds));
                }
            }
        }
    }
}

test "spatial layer agrees with a flat scan for solids and rounded borders across clears" {
    var renderer: Renderer = undefined;
    renderer.setDimensions(800, 800, 800, 800);
    var layer: SpatialLayer = .{};
    defer layer.deinit(std.testing.allocator);
    var items: [96]Bounds = undefined;
    for (0..2) |batch| {
        for (&items, 0..) |*item, i| {
            const x: f32 = @floatFromInt((i * 73 + batch * 29) % 800);
            const y: f32 = @floatFromInt((i * 37 + batch * 13) % 800);
            item.* = Bounds.fromRect(.{ x, y, 30, 12 });
            try std.testing.expect(layer.insert(std.testing.allocator, item.*, renderer.boundsTileMask(item.*)));
        }
        for (0..400) |i| {
            const x: f32 = @floatFromInt(i % 20 * 40);
            const y: f32 = @floatFromInt(i / 20 * 40);
            const outer = Bounds.fromRect(.{ x, y, 44, 44 });
            const q = Renderer.BorderQuery{
                .bb = .{ .x = x + 1, .y = y + 1, .width = 42, .height = 42 },
                .margin = 1,
                .border_w = 2,
                .radii = .{ 4, 8, 12, 16 },
                .outer = outer,
            };
            var solid = false;
            var border = false;
            for (items) |ink| {
                solid = solid or outer.intersects(ink);
                border = border or q.touchesInk(ink);
            }
            const mask = renderer.boundsTileMask(outer);
            try std.testing.expectEqual(solid, layer.overlaps(outer, mask));
            try std.testing.expectEqual(border, layer.layerAnyMatch(outer, mask, &q, Renderer.BorderQuery.touchesInk));
        }
        layer.clear();
        try std.testing.expect(!layer.overlaps(Bounds.fromRect(.{ 0, 0, 800, 800 }), ~@as(u64, 0)));
    }
}

test "spatial layer reports partial insert failure and clears every touched tile" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    var layer: SpatialLayer = .{};
    defer layer.deinit(failing.allocator());
    const b = Bounds.fromRect(.{ 90, 10, 20, 20 });
    try std.testing.expect(!layer.insert(failing.allocator(), b, 0b11));
    try std.testing.expectEqual(1, layer.tiles[0].items.len);
    layer.clear();
    try std.testing.expectEqual(0, layer.tiles[0].items.len);
    try std.testing.expectEqual(0, layer.mask);
    try std.testing.expect(layer.extent == null);
}

const ScissorStack = struct {
    stack: [SCISSOR_STACK_MAX][4]f32,
    depth: usize,
    excess: usize,

    inline fn init() ScissorStack {
        var s: ScissorStack = undefined;
        s.depth = 0;
        s.excess = 0;
        return s;
    }

    /// Intersects the clipped axes of `bb` with the enclosing clip. An unclipped axis inherits the
    /// enclosing clip (the whole canvas at depth 0). No flags at all means both axes: raw commands
    /// and Clay's clipped floating roots leave them unset.
    fn push(self: *ScissorStack, bb: clay.Clay_BoundingBox, clip: clay.Clay_ClipRenderData, logical_w: f32, logical_h: f32) [4]f32 {
        const clip_x = clip.horizontal or !clip.vertical;
        const clip_y = clip.vertical or !clip.horizontal;
        var r = self.current() orelse [4]f32{
            if (clip_x) bb.x else 0.0,
            if (clip_y) bb.y else 0.0,
            if (clip_x) bb.x + bb.width else logical_w,
            if (clip_y) bb.y + bb.height else logical_h,
        };
        if (clip_x) {
            r[0] = @max(r[0], bb.x);
            r[2] = @min(r[2], bb.x + bb.width);
        }
        if (clip_y) {
            r[1] = @max(r[1], bb.y);
            r[3] = @min(r[3], bb.y + bb.height);
        }
        if (self.depth < self.stack.len) {
            self.stack[self.depth] = r;
            self.depth += 1;
        } else {
            self.excess += 1;
        }
        return r;
    }

    fn pop(self: *ScissorStack) ?[4]f32 {
        if (self.excess > 0) {
            self.excess -= 1;
        } else if (self.depth > 0) {
            self.depth -= 1;
        }
        return self.current();
    }

    fn current(self: *const ScissorStack) ?[4]f32 {
        return if (self.depth > 0) self.stack[self.depth - 1] else null;
    }
};

const DrawSpan = struct { first: usize, end: usize };

const DrawOp = union(enum) {
    text: DrawSpan,
    rects: DrawSpan,
    /// Index into `image_groups`.
    images: u32,
    pass: struct { pass: *const pass_mod.CustomPass, byte_first: usize, count: u32 },
    clip: ?[4]i32,
    scrim: struct { box: [4]f32, sg: custom.ScrimGradient },
    hole: [4]f32,
    viewport_idx: usize,
    app_custom: struct { box: viewport_mod.LogicalRect, cb: custom.AppCustomDraw },
};

pub const RenderFrameParams = struct {
    logical_w: f32,
    logical_h: f32,
    fb_w: i32,
    fb_h: i32,
    dpr: f32 = 1.0,
    clear_color: [4]f32 = .{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1.0 },
    transparent_clear: bool = false,
    time_secs: f64 = 0.0,
    dt_secs: f32 = 1.0 / 60.0,
    frame_index: u64 = 0,
    headless: bool = false,
    semantics: ?*semantics_mod.SemanticTree = null,
};

pub const RendererConfig = struct {
    fb_width: i32 = 1920,
    fb_height: i32 = 1080,
    logical_width: f32 = 1920.0,
    logical_height: f32 = 1080.0,
    textures: textures_mod.Config = .{},
    gl_generation: u32 = 1,
};

/// Text style for `Renderer.queueText` (same fields as a Clay text element config).
pub const TextStyle = struct {
    font_id: u16,
    font_size: u16,
    letter_spacing: u16 = 0,
    color: [4]u8,
};

fn resolveLocs(comptime T: type, prog: gl.GLuint) T {
    var locs: T = .{};
    inline for (@typeInfo(T).@"struct".field_names) |name| {
        @field(locs, name) = gl.glGetUniformLocation(prog, name.ptr);
    }
    return locs;
}

pub const Renderer = struct {
    allocator: std.mem.Allocator,
    caps: gl_mod.GlCaps,
    program_cache: shaders.ProgramCache,
    gl_generation: u32 = 1,

    fb_w: i32 = 1920,
    fb_h: i32 = 1080,
    logical_w: f32 = 1920.0,
    logical_h: f32 = 1080.0,
    inv_tile_w: f32 = 8.0 / 1920.0,
    inv_tile_h: f32 = 8.0 / 1080.0,
    /// Device px per logical px (>= 1), the `uPxScale` edge anti-aliasing uniform.
    px_scale: f32 = 1.0,
    uploaded_logical_w: f32 = 0.0,
    uploaded_logical_h: f32 = 0.0,
    uploaded_px_scale: f32 = 0.0,

    // Built-in shader programs
    prog_sdf_rect: gl.GLuint = 0,
    prog_text: gl.GLuint = 0,
    prog_scrim: gl.GLuint = 0,
    prog_hole: gl.GLuint = 0,
    prog_blit: gl.GLuint = 0,
    prog_image: gl.GLuint = 0,

    loc_scrim: ScrimLocs = .{},
    loc_hole: HoleLocs = .{},
    loc_blit: BlitLocs = .{},

    // Geometry buffers
    quad_vao: gl.GLuint = 0,
    quad_vbo: gl.GLuint = 0,
    frame_vbos: [FRAME_RING_SLOTS]gl.GLuint = @splat(0),
    frame_vbo_caps: [FRAME_RING_SLOTS]usize = @splat(0),
    frame_ring_idx: usize = 0,
    text_vao: gl.GLuint = 0,
    rect_vao: gl.GLuint = 0,
    image_vao: gl.GLuint = 0,

    // Per-frame batch storage, one lane per primitive kind (drawn rects -> images -> pass -> text).
    text_instances: std.ArrayList(text_mod.GlyphInstance) = .empty,
    text_layer: SpatialLayer = .{},
    text_batch_start: usize = 0,
    rect_instances: std.ArrayList(SdfInstance) = .empty,
    rect_elem_ids: std.ArrayList(u32) = .empty,
    rects_dirty: bool = false,
    rect_batch_start: usize = 0,
    image_instances: std.ArrayList(ImageInstance) = .empty,
    image_groups: std.ArrayList(ImageGroup) = .empty,
    image_group_batch_start: usize = 0,
    image_layer: SpatialLayer = .{},
    /// `textures.revision_counter` when the retained frame was built; any later upload, removal,
    /// or eviction may have deleted or recycled a GL texture name recorded in `image_groups`.
    image_revision_snapshot: u32 = 0,
    pass_bytes: std.ArrayList(u8) = .empty,
    pass_batch_pass: ?*const pass_mod.CustomPass = null,
    pass_batch_start: usize = 0,
    pass_batch_count: u32 = 0,
    pass_layer: SpatialLayer = .{},
    draw_list: std.ArrayList(DrawOp) = .empty,
    prepared_viewports: std.ArrayList(PreparedViewport) = .empty,
    cached_viewports: std.ArrayList(CachedViewport) = .empty,
    active_teardowns: std.ArrayList(viewport_mod.ViewportHooks) = .empty,

    pending_clip: ?[4]i32 = null,
    visible_bounds: Bounds = .{ .x0 = 0, .y0 = 0, .x1 = 1920, .y1 = 1080 },

    // Cached GL state (invalidated after every custom viewport / app callback)
    bound_program: gl.GLuint = 0,
    bound_vao: gl.GLuint = 0,
    /// `GL_TEXTURE_2D` binding per unit: 0 = text atlas / viewport blit, 1..8 = image slots.
    bound_tex: [TEXTURE_UNITS]?gl.GLuint = @splat(null),
    active_unit: usize = 0,
    blend_enabled: bool = false,
    /// Current blend function: premultiplied, straight alpha, or unknown after consumer GL code.
    blend_premul: ?bool = null,
    scissor_enabled: bool = false,
    scissor_rect: ?[4]i32 = null,
    main_fbo: gl.GLuint = 0,

    draws: usize = 0,
    text_draws: usize = 0,
    image_draws: usize = 0,
    pass_draws: usize = 0,
    has_retained_frame: bool = false,
    /// See `frameTruncated()`.
    frame_truncated: bool = false,
    has_dynamic_viewport: bool = false,
    has_dynamic_pass: bool = false,
    /// True when the retained frame may depend on `textures` (built-in images or a `draw`-bearing
    /// `CustomPass`). Emit-only `CustomPass`es that never call `queueImage` / `queuePassInstance`
    /// and `AppCustomDraw` callbacks (which rerun on every replay) do not set this flag.
    has_texture_deps: bool = false,
    /// `params.transparent_clear` from the last `render()`, preserved by `replayStable` / `replayPatched`.
    last_transparent_clear: bool = false,

    /// True while `render()` walks the Clay command list: the only time `queue*` calls are valid.
    frame_open: bool = false,
    /// True for the whole of `render()` / `replayStable()` / `replayPatched()`, including every
    /// consumer callback they run (viewport hooks, `CustomPass.emit` / `draw`, `app_custom`).
    in_frame: bool = false,
    /// Set when a `CustomPass.emit` ran this frame (it may have touched GL state).
    emit_ran: bool = false,
    /// Clock and scale of the retained frame, replayed to `CustomPass.draw`.
    frame_time_secs: f64 = 0.0,
    frame_dt_secs: f32 = 0.0,
    frame_index: u64 = 0,
    frame_dpr: f32 = 1.0,

    text_atlas: ?*text_mod.TextAtlas = null,
    owns_atlas: bool = false,
    textures: textures_mod.TextureCache,
    /// Active viewport pointer-capture state for `routeViewportInputChecked()` so drags started
    /// inside a `GpuViewport` keep delivering clamped moves and the matching `pointer_up` even
    /// after the pointer leaves the viewport or its scissor clip.
    viewport_capture: ViewportCapture = .idle,

    const ButtonSet = std.StaticBitSet(256);
    const ViewportCapture = union(enum) {
        idle,
        active: struct { id: u32, buttons: ButtonSet },
    };

    pub fn init(allocator: std.mem.Allocator, cfg: RendererConfig, atlas_blob: ?[]const u8) !*Renderer {
        const caps = gl_mod.GlCaps.probe();
        var atlas: ?*text_mod.TextAtlas = null;
        if (atlas_blob) |blob| {
            atlas = try text_mod.TextAtlas.init(allocator, blob, .{
                .upload = true,
                .use_r11_eac = caps.has_r11_eac,
            });
        }
        errdefer if (atlas) |a| a.deinitEx(true);
        const r = try initWithAtlas(allocator, cfg, atlas, caps);
        r.owns_atlas = atlas != null;
        return r;
    }

    pub fn initWithAtlas(
        allocator: std.mem.Allocator,
        cfg: RendererConfig,
        atlas: ?*text_mod.TextAtlas,
        caps_in: ?gl_mod.GlCaps,
    ) !*Renderer {
        const caps = caps_in orelse gl_mod.GlCaps.probe();
        const self = try allocator.create(Renderer);

        self.* = .{
            .allocator = allocator,
            .caps = caps,
            .program_cache = shaders.ProgramCache.init(allocator, caps),
            .gl_generation = cfg.gl_generation,
            .text_atlas = atlas,
            .owns_atlas = false,
            .textures = textures_mod.TextureCache.init(allocator, cfg.textures, caps),
        };
        errdefer self.deinitEx(true);
        self.setDimensions(cfg.fb_width, cfg.fb_height, cfg.logical_width, cfg.logical_height);

        self.prog_sdf_rect = try self.program_cache.link(shaders.SDF_RECT_VERT_SRC, shaders.SDF_RECT_FRAG_SRC);
        self.prog_text = try self.program_cache.link(shaders.TEXT_VERT_SRC, shaders.TEXT_FRAG_SRC);
        self.prog_scrim = try self.program_cache.linkQuad(shaders.SCRIM_FRAG_SRC);
        self.prog_hole = try self.program_cache.linkQuad(shaders.ALPHA_HOLE_FRAG_SRC);
        self.prog_blit = try self.program_cache.linkQuad(shaders.VIEWPORT_BLIT_FRAG_SRC);
        self.prog_image = try self.program_cache.link(shaders.IMAGE_VERT_SRC, shaders.IMAGE_FRAG_SRC);

        self.cacheUniformLocations();
        self.uploadCanvasUniforms();

        // Unit quad VAO/VBO
        const quad_verts = [_]f32{ 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1 };
        gl.glGenVertexArrays(1, &self.quad_vao);
        gl.glGenBuffers(1, &self.quad_vbo);
        gl.glBindVertexArray(self.quad_vao);
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.quad_vbo);
        gl.glBufferData(gl.GL_ARRAY_BUFFER, @sizeOf(@TypeOf(quad_verts)), &quad_verts, gl.GL_STATIC_DRAW);
        gl.glEnableVertexAttribArray(0);
        gl.glVertexAttribPointer(0, 2, gl.GL_FLOAT, gl.GL_FALSE, 2 * @sizeOf(f32), null);

        // Triple-buffered frame VBO ring + instanced text, SDF rect & image VAOs
        gl.glGenBuffers(FRAME_RING_SLOTS, &self.frame_vbos);
        initInstanceVao(text_mod.GlyphInstance, &self.text_vao, self.caps.separate_vertex_bindings);
        initInstanceVao(SdfInstance, &self.rect_vao, self.caps.separate_vertex_bindings);
        initInstanceVao(ImageInstance, &self.image_vao, self.caps.separate_vertex_bindings);
        gl.glBindVertexArray(0);

        var saved_fbo: gl.GLint = 0;
        gl.glGetIntegerv(gl.GL_DRAW_FRAMEBUFFER_BINDING, &saved_fbo);
        self.main_fbo = @bitCast(saved_fbo);
        self.restoreBaselineGlState();
        return self;
    }

    pub fn glContextValid(self: *const Renderer) bool {
        if (self.prog_sdf_rect == 0) return false;
        return gl.glIsProgram(self.prog_sdf_rect) == gl.GL_TRUE;
    }

    pub fn setMainFbo(self: *Renderer, fbo: gl.GLuint) void {
        if (self.main_fbo == fbo) return;
        self.main_fbo = fbo;
        self.invalidateRetained();
    }

    pub fn deinit(self: *Renderer) void {
        self.deinitEx(self.glContextValid());
    }

    pub fn deinitEx(self: *Renderer, gl_valid: bool) void {
        for (self.active_teardowns.items) |hooks| {
            if (hooks.teardown) |td| td(hooks.ctx, gl_valid);
        }
        self.active_teardowns.deinit(self.allocator);

        if (gl_valid) {
            for ([_]gl.GLuint{ self.prog_sdf_rect, self.prog_text, self.prog_scrim, self.prog_hole, self.prog_blit, self.prog_image }) |p| {
                if (p != 0) gl.glDeleteProgram(p);
            }
            if (self.quad_vbo != 0) gl.glDeleteBuffers(1, &self.quad_vbo);
            if (self.frame_vbos[0] != 0) gl.glDeleteBuffers(FRAME_RING_SLOTS, &self.frame_vbos);
            inline for (.{ &self.quad_vao, &self.text_vao, &self.rect_vao, &self.image_vao }) |vao| {
                if (vao.* != 0) gl.glDeleteVertexArrays(1, vao);
            }
        }
        self.program_cache.deinit(gl_valid);
        self.textures.deinitEx(gl_valid);
        if (self.owns_atlas) {
            if (self.text_atlas) |a| a.deinitEx(gl_valid);
        }
        inline for (.{
            "text_instances",     "text_layer",
            "rect_instances",     "rect_elem_ids",
            "image_instances",    "image_groups",
            "image_layer",        "pass_bytes",
            "pass_layer",         "draw_list",
            "prepared_viewports", "cached_viewports",
        }) |name| @field(self, name).deinit(self.allocator);
        self.allocator.destroy(self);
    }

    /// Invalidates all cached GL bindings after a consumer viewport hook runs arbitrary GL calls,
    /// and returns the active texture unit to `GL_TEXTURE0` (the unit texture uploads and the
    /// text atlas use; image draws leave units `1..8` bound but never leave them active).
    pub fn invalidateGlState(self: *Renderer) void {
        self.bound_program = 0;
        self.bound_vao = 0;
        self.bound_tex = @splat(null);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        self.active_unit = 0;
        self.blend_enabled = false;
        self.blend_premul = null;
        self.scissor_enabled = false;
        self.scissor_rect = null;
    }

    /// Restores everything Kiln's clears and draws depend on after consumer GL code ran. Pixel-store
    /// state is reset where it matters instead (`gl.resetPixelPack` / `gl.resetPixelUnpack`).
    fn restoreBaselineGlState(self: *Renderer) void {
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.main_fbo);
        gl_mod.selectColorBuffer(self.main_fbo);
        gl.glViewport(0, 0, self.fb_w, self.fb_h);
        gl.glColorMask(gl.GL_TRUE, gl.GL_TRUE, gl.GL_TRUE, gl.GL_TRUE);
        inline for (.{
            gl.GL_DEPTH_TEST,         gl.GL_STENCIL_TEST,    gl.GL_CULL_FACE,                gl.GL_SCISSOR_TEST,
            gl.GL_RASTERIZER_DISCARD, gl.GL_SAMPLE_COVERAGE, gl.GL_SAMPLE_ALPHA_TO_COVERAGE,
        }) |cap| gl.glDisable(cap);
        gl_mod.resetPolygonMode();
        gl.glEnable(gl.GL_BLEND);
        gl.glBlendEquation(gl.GL_FUNC_ADD);
        self.invalidateGlState();
        self.setPremulBlend(false);
        self.blend_enabled = true;
    }

    fn clipContains(clip: ?viewport_mod.LogicalRect, x: f32, y: f32) bool {
        const r = clip orelse return true;
        return r.w > 0.0 and r.h > 0.0 and x >= r.x and x <= r.x + r.w and y >= r.y and y <= r.y + r.h;
    }

    fn findPreparedViewport(self: *const Renderer, vp_id: u32) ?PreparedViewport {
        var i = self.prepared_viewports.items.len;
        while (i > 0) {
            i -= 1;
            const vp = self.prepared_viewports.items[i];
            if (vp.id == vp_id) return vp;
        }
        return null;
    }

    /// Clears any active viewport drag capture held by `routeViewportInputChecked()`.
    pub fn releaseViewportCapture(self: *Renderer) void {
        self.viewport_capture = .idle;
    }

    fn deliverViewportInput(
        vp: PreparedViewport,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        uv: [2]f32,
        delta: [2]f32,
        button: u8,
        modifiers: u8,
        source: host_mod.InputSource,
    ) bool {
        const handler = vp.hooks.on_input orelse return false;
        return handler(vp.hooks.ctx, .{ .kind = kind, .uv = uv, .delta = delta, .button = button, .modifiers = modifiers, .source = source });
    }

    /// Routes a logical canvas pointer/scroll event to the topmost matching `GpuViewport`
    /// with normalized `[0..1, 0..1]` UV coordinates (respecting active Clay scissor clips)
    /// using default `.user` input provenance.
    pub fn routeViewportInput(
        self: *const Renderer,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        logical_x: f32,
        logical_y: f32,
        delta: [2]f32,
        button: u8,
        modifiers: u8,
    ) bool {
        return self.routeViewportInputWithSource(kind, logical_x, logical_y, delta, button, modifiers, .user);
    }

    /// Routes a logical canvas pointer/scroll event to the topmost matching `GpuViewport`
    /// with explicit `InputSource` provenance (respecting active Clay scissor clips).
    pub fn routeViewportInputWithSource(
        self: *const Renderer,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        logical_x: f32,
        logical_y: f32,
        delta: [2]f32,
        button: u8,
        modifiers: u8,
        source: host_mod.InputSource,
    ) bool {
        var i = self.prepared_viewports.items.len;
        while (i > 0) {
            i -= 1;
            const vp = self.prepared_viewports.items[i];
            if (vp.hooks.on_input == null or !clipContains(vp.logical_clip, logical_x, logical_y)) continue;
            const uv = viewport_mod.mapPointerToViewport(vp.ctx.logical, logical_x, logical_y) orelse continue;
            if (deliverViewportInput(vp, kind, uv, delta, button, modifiers, source)) return true;
        }
        return false;
    }

    /// Occlusion-aware, drag-capturing viewport input router for both `HeadlessDriver` and live
    /// desktop hosts. Defaults `ViewportInput.source` to `.user`; use
    /// `routeViewportInputCheckedWithSource` to propagate `.agent` or `.programmatic` provenance.
    pub fn routeViewportInputChecked(
        self: *Renderer,
        layout: *clay_mod.LayoutContext,
        sem: *const semantics_mod.SemanticTree,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        logical_x: f32,
        logical_y: f32,
        delta: [2]f32,
        button: u8,
        modifiers: u8,
    ) bool {
        return self.routeViewportInputCheckedWithSource(layout, sem, kind, logical_x, logical_y, delta, button, modifiers, .user);
    }

    /// Same as `routeViewportInputChecked`, propagating an explicit `InputSource` into
    /// `ViewportInput.source` across both initial hits and captured drag updates.
    pub fn routeViewportInputCheckedWithSource(
        self: *Renderer,
        layout: *clay_mod.LayoutContext,
        sem: *const semantics_mod.SemanticTree,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        logical_x: f32,
        logical_y: f32,
        delta: [2]f32,
        button: u8,
        modifiers: u8,
        source: host_mod.InputSource,
    ) bool {
        if (kind != .wheel and self.viewport_capture == .active) {
            return self.routeCapturedViewportInput(kind, logical_x, logical_y, delta, button, modifiers, source);
        }
        var i = self.prepared_viewports.items.len;
        while (i > 0) {
            i -= 1;
            const vp = self.prepared_viewports.items[i];
            if (vp.hooks.on_input == null or !clipContains(vp.logical_clip, logical_x, logical_y)) continue;
            const uv = viewport_mod.mapPointerToViewport(vp.ctx.logical, logical_x, logical_y) orelse continue;
            if (!sem.canRouteToViewportElement(layout, vp.elem_id, logical_x, logical_y)) continue;
            if (deliverViewportInput(vp, kind, uv, delta, button, modifiers, source)) {
                if (kind == .pointer_down) {
                    var btns: ButtonSet = .empty;
                    btns.set(button);
                    self.viewport_capture = .{ .active = .{ .id = vp.id, .buttons = btns } };
                }
                return true;
            }
        }
        return false;
    }

    fn routeCapturedViewportInput(
        self: *Renderer,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        logical_x: f32,
        logical_y: f32,
        delta: [2]f32,
        button: u8,
        modifiers: u8,
        source: host_mod.InputSource,
    ) bool {
        const cap = &self.viewport_capture.active;
        const maybe_vp = self.findPreparedViewport(cap.id);
        switch (kind) {
            .pointer_down => cap.buttons.set(button),
            .pointer_up => {
                cap.buttons.unset(button);
                if (cap.buttons.count() == 0) self.viewport_capture = .idle;
            },
            .pointer_move => {},
            .wheel => unreachable,
        }
        // Keep tombstone latched if captured viewport vanished mid-drag until buttons release.
        const vp = maybe_vp orelse return true;
        const uv = viewport_mod.mapPointerToViewportClamped(vp.ctx.logical, logical_x, logical_y) orelse .{ 0.0, 0.0 };
        _ = deliverViewportInput(vp, kind, uv, delta, button, modifiers, source);
        return true;
    }

    pub fn clear(self: *Renderer, clear_color: [4]f32, transparent_clear: bool) void {
        self.draws = 0;
        self.text_draws = 0;
        self.image_draws = 0;
        self.pass_draws = 0;
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.main_fbo);
        gl.glViewport(0, 0, self.fb_w, self.fb_h);
        self.setScissor(false);
        const col: [4]f32 = if (transparent_clear) .{ 0, 0, 0, 0 } else clear_color;
        gl.glClearColor(col[0], col[1], col[2], col[3]);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
    }

    fn setDimensions(self: *Renderer, fb_w: i32, fb_h: i32, logical_w: f32, logical_h: f32) void {
        self.fb_w = @max(fb_w, 1);
        self.fb_h = @max(fb_h, 1);
        self.logical_w = @max(logical_w, 1.0);
        self.logical_h = @max(logical_h, 1.0);
        self.inv_tile_w = 8.0 / self.logical_w;
        self.inv_tile_h = 8.0 / self.logical_h;
        const sx = @as(f32, @floatFromInt(self.fb_w)) / self.logical_w;
        const sy = @as(f32, @floatFromInt(self.fb_h)) / self.logical_h;
        self.px_scale = @max(1.0, @min(sx, sy));
    }

    /// Full frame execution:
    /// 1. Phase 1: run all `GpuViewport.prepare()` offscreen passes before touching `main_fbo`.
    /// 2. Clear `main_fbo` and build instanced SDF / text / custom draw batches.
    /// 3. Upload single triple-buffered frame VBO and submit in exact Clay paint order.
    pub fn render(self: *Renderer, cmds: clay.Clay_RenderCommandArray, params: RenderFrameParams) void {
        if (self.busy("render")) return;
        self.in_frame = true;
        defer self.in_frame = false;
        self.resetFrameState(params);
        // `emit` and viewport hooks may replace or evict textures that earlier draws of this frame use.
        self.textures.beginFrameDeferDeletes();
        defer self.textures.flushDeferredDeletes(true);

        const len: usize = @intCast(@max(0, @min(cmds.length, cmds.capacity)));
        const list: []const clay.Clay_RenderCommand = if (cmds.internalArray != null) cmds.internalArray[0..len] else &.{};

        // Phase 1: Execute custom GpuViewport offscreen passes before clearing main_fbo.
        self.prepareViewports(list, params);

        // Phase 2: Clear main_fbo and accumulate paint-order commands.
        self.restoreBaselineGlState();
        self.clear(params.clear_color, params.transparent_clear);
        self.setBlend(true);

        // Snapshot texture revision before the command walk so any in-emit replacement/eviction
        // invalidates retained replay rather than risking a deleted GL texture name.
        self.image_revision_snapshot = self.textures.revision_counter;
        self.frame_open = true;
        self.walkClayCommands(list);
        self.flushBatches();
        self.frame_open = false;
        // `emit` may have uploaded textures or otherwise touched GL state behind the binding cache.
        if (self.emit_ran) self.restoreBaselineGlState();
        self.submitFrame(true, false);
        self.setScissor(false);
    }

    fn resetFrameState(self: *Renderer, params: RenderFrameParams) void {
        self.setDimensions(params.fb_w, params.fb_h, params.logical_w, params.logical_h);
        if (self.logical_w != self.uploaded_logical_w or self.logical_h != self.uploaded_logical_h or
            self.px_scale != self.uploaded_px_scale) self.uploadCanvasUniforms();
        self.frame_ring_idx = (self.frame_ring_idx + 1) % FRAME_RING_SLOTS;
        inline for (.{
            "text_instances",  "rect_instances",     "rect_elem_ids",
            "image_instances", "image_groups",       "pass_bytes",
            "draw_list",       "prepared_viewports",
        }) |name| @field(self, name).clearRetainingCapacity();
        inline for (.{ "text_layer", "image_layer", "pass_layer" }) |name| @field(self, name).clear();
        self.rects_dirty = false;
        self.image_group_batch_start = 0;
        self.pass_batch_pass = null;
        self.pass_batch_start = 0;
        self.pass_batch_count = 0;
        self.text_batch_start = 0;
        self.rect_batch_start = 0;
        self.pending_clip = null;
        self.has_retained_frame = true;
        self.frame_truncated = false;
        self.has_dynamic_viewport = false;
        self.has_dynamic_pass = false;
        self.has_texture_deps = false;
        self.last_transparent_clear = params.transparent_clear;
        self.emit_ran = false;
        self.frame_time_secs = params.time_secs;
        self.frame_dt_secs = params.dt_secs;
        self.frame_index = params.frame_index;
        self.frame_dpr = params.dpr;
        self.visible_bounds = .{ .x0 = 0, .y0 = 0, .x1 = self.logical_w, .y1 = self.logical_h };
        self.textures.nextFrame();
    }

    inline fn walkClayCommands(self: *Renderer, list: []const clay.Clay_RenderCommand) void {
        var scissors = ScissorStack.init();
        var next_vp_idx: usize = 0;
        for (list) |*cmd| {
            const bb = cmd.boundingBox;
            switch (cmd.commandType) {
                clay.CLAY_RENDER_COMMAND_TYPE_RECTANGLE => {
                    const rd = cmd.renderData.rectangle;
                    const col = clayColorU8(rd.backgroundColor);
                    if (col[3] > 0) {
                        self.drawClayRect(bb, cmd.id, col, .{ rd.cornerRadius.topLeft, rd.cornerRadius.topRight, rd.cornerRadius.bottomRight, rd.cornerRadius.bottomLeft });
                    }
                },
                clay.CLAY_RENDER_COMMAND_TYPE_BORDER => self.drawClayBorder(bb, cmd.renderData.border),
                clay.CLAY_RENDER_COMMAND_TYPE_TEXT => {
                    const td = cmd.renderData.text;
                    const slen: usize = if (td.stringContents.length > 0) @intCast(td.stringContents.length) else 0;
                    if (slen > 0 and td.stringContents.chars != null) {
                        const effective_box_h: f32 = if (td.lineHeight > 0)
                            (if (self.text_atlas) |a| a.naturalLineHeight(td.fontId, td.fontSize) else bb.height)
                        else
                            bb.height;
                        self.drawText(td.stringContents.chars[0..slen], bb.x, bb.y, effective_box_h, td.fontId, td.fontSize, td.letterSpacing, clayColorU8(td.textColor));
                    }
                },
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START => {
                    self.queueScissor(scissors.push(bb, cmd.renderData.clip, self.logical_w, self.logical_h));
                    if (scissors.excess > 0) self.markTruncated();
                },
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END => {
                    if (scissors.pop()) |r| self.queueScissor(r) else self.queueClip(null);
                },
                clay.CLAY_RENDER_COMMAND_TYPE_IMAGE => self.queueClayImage(cmd),
                clay.CLAY_RENDER_COMMAND_TYPE_CUSTOM => {
                    if (cmd.renderData.custom.customData) |raw_ptr| {
                        const elem: *const custom.CustomElement = @ptrCast(@alignCast(raw_ptr));
                        self.queueCustom(bb, cmd.id, elem, &next_vp_idx);
                    }
                },
                else => {},
            }
        }
    }

    /// Replays retained GPU geometry and paint list with zero layout or VBO re-upload, preserving
    /// `transparent_clear` from the last `render()` (so `clear_color` is ignored when the last
    /// `render()` used `transparent_clear = true`). `CustomPass.emit` does not rerun;
    /// `CustomPass.draw` reruns with the same `PassRun` and `frame.replay == true`. Check
    /// `retainedFrameValid()` first: calls before the first `render()` or after
    /// `invalidateRetained()` / `resize()` / `setMainFbo()` are ignored, and if textures changed
    /// since the frame was built, built-in image draws are skipped rather than sampling a stale GL
    /// texture name (consumer `CustomPass.draw` callbacks still run if the gate is bypassed).
    pub fn replayStable(self: *Renderer, clear_color: [4]f32) void {
        self.replay("replayStable", clear_color, false);
    }

    /// Marks the retained frame invalid so `retainedFrameValid()` returns `false` until the next
    /// `render()`. Safe to call without a current GL context (zero allocations, zero GL calls) and
    /// safe to call from inside `render()` callbacks (e.g. `CustomPass.emit` / `draw`) to mark the
    /// current frame non-replayable.
    pub fn invalidateRetained(self: *Renderer) void {
        self.has_retained_frame = false;
        self.rects_dirty = false;
    }

    /// True when the last `render()` had to drop content: a per-frame buffer could not grow (out of
    /// memory) or scissors nested past `SCISSOR_STACK_MAX`. What fit was still drawn, but the frame is
    /// never reported as retained, so hosts can only recover by calling `render()` again.
    pub fn frameTruncated(self: *const Renderer) bool {
        return self.frame_truncated;
    }

    noinline fn markTruncated(self: *Renderer) void {
        @branchHint(.cold);
        self.frame_truncated = true;
        self.has_retained_frame = false;
    }

    /// Updates framebuffer and logical canvas dimensions and, when they change, invalidates the
    /// retained frame so `retainedFrameValid()` returns `false` until the next `render()`.
    /// Unchanged dimensions are a no-op so hosts forwarding redundant configure events keep replay.
    /// Safe to call without a current GL context; the updated virtual resolution uniform is
    /// uploaded on the next `render()`.
    pub fn resize(self: *Renderer, fb_w: i32, fb_h: i32, logical_w: f32, logical_h: f32) void {
        if (self.busy("resize")) return;
        const new_fb_w = @max(fb_w, 1);
        const new_fb_h = @max(fb_h, 1);
        const new_lw = @max(logical_w, 1.0);
        const new_lh = @max(logical_h, 1.0);
        if (new_fb_w == self.fb_w and new_fb_h == self.fb_h and
            new_lw == self.logical_w and new_lh == self.logical_h) return;
        self.setDimensions(new_fb_w, new_fb_h, new_lw, new_lh);
        self.invalidateRetained();
    }

    /// True when the retained frame contains content that must be rebuilt every frame
    /// (a `.dynamic` `GpuViewport` or a `.dynamic` `CustomPass`).
    pub fn hasDynamicContent(self: *const Renderer) bool {
        return self.has_dynamic_viewport or self.has_dynamic_pass;
    }

    /// True when `replayStable()` / `replayPatched()` would reproduce the last `render()`.
    /// False before the first `render()`, after `invalidateRetained()`, `resize()` (when dimensions
    /// change), or `setMainFbo()` (when the FBO changes), while a frame is active, when the frame
    /// has dynamic content, or when the frame references textures (built-in images or a
    /// `draw`-bearing `CustomPass`) and `textures` has changed since (any upload, removal, or
    /// eviction), or when it was truncated (`frameTruncated()`): call `render()` again instead.
    pub fn retainedFrameValid(self: *const Renderer) bool {
        if (!self.has_retained_frame or self.in_frame or self.hasDynamicContent()) return false;
        return !self.texturesStale();
    }

    fn texturesStale(self: *const Renderer) bool {
        return self.has_texture_deps and self.textures.revision_counter != self.image_revision_snapshot;
    }

    /// Narrower than `texturesStale()`: `submitFrame` skips only Kiln-owned built-in `.images`
    /// draws (whose raw GL texture names were recorded in `image_groups`), whereas consumer
    /// `CustomPass.draw` callbacks still execute if a caller bypasses `retainedFrameValid()`.
    fn imagesStale(self: *const Renderer) bool {
        return self.image_groups.items.len != 0 and self.textures.revision_counter != self.image_revision_snapshot;
    }

    /// Rejects a call that arrived while a frame is being built or submitted (for example
    /// `render()` invoked from inside `CustomPass.emit`, a draw callback, or a viewport hook).
    fn busy(self: *const Renderer, comptime what: []const u8) bool {
        if (!self.in_frame) return false;
        misuse(what ++ "() ignored: called re-entrantly while a frame is being built or submitted");
        return true;
    }

    /// `queue*` calls are only meaningful while `render()` walks the Clay command list.
    fn frameOpen(self: *const Renderer, comptime what: []const u8) bool {
        if (self.frame_open) return true;
        misuse(what ++ "() ignored: only valid inside CustomPass.emit during Renderer.render()");
        return false;
    }

    fn passFrame(self: *Renderer, clip: ?[4]i32, is_replay: bool) pass_mod.PassFrame {
        return .{
            .time_secs = self.frame_time_secs,
            .dt_secs = self.frame_dt_secs,
            .frame_index = self.frame_index,
            .logical_w = self.logical_w,
            .logical_h = self.logical_h,
            .fb_w = self.fb_w,
            .fb_h = self.fb_h,
            .dpr = self.frame_dpr,
            .gl_generation = self.gl_generation,
            .clip = clipToPixelRect(clip),
            .replay = is_replay,
            .program_cache = &self.program_cache,
            .caps = self.caps,
        };
    }

    // -------------------------------------------------------------------------
    // Paint-ordered queueing for `CustomPass.emit`
    // -------------------------------------------------------------------------

    /// Queues one line of text at `(x, y)`, vertically centred in `box_h`, exactly like a Clay text
    /// command. Text is the last lane of a batch, so it never splits a run.
    pub fn queueText(self: *Renderer, str: []const u8, x: f32, y: f32, box_h: f32, style: TextStyle) void {
        if (!self.frameOpen("queueText") or str.len == 0) return;
        self.drawText(str, x, y, box_h, style.font_id, style.font_size, style.letter_spacing, style.color);
    }

    /// Queues an SDF rect identical to a Clay `sdf_rect` custom element. A non-zero `elem_id` is
    /// recorded for `findRectSlot()` so the rect can be patched and replayed with `replayPatched()`.
    pub fn queueSdfRect(self: *Renderer, box: viewport_mod.LogicalRect, elem_id: u32, rect: custom.SdfRect) void {
        if (!self.frameOpen("queueSdfRect")) return;
        self.drawSdfRect(.{ .x = box.x, .y = box.y, .width = box.w, .height = box.h }, elem_id, sdfStyleFromCustom(rect));
    }

    /// Queues a textured quad. `image.key` must already be uploaded to `self.textures`; an unknown
    /// key draws nothing. `tint` is straight-alpha RGBA8 (`255,255,255,255` = untinted) and `radii`
    /// is `tl, tr, br, bl`. Up to 8 distinct textures share one draw call.
    pub fn queueImage(self: *Renderer, box: viewport_mod.LogicalRect, image: custom.Image, tint: [4]u8, radii: [4]f32) void {
        if (!self.frameOpen("queueImage")) return;
        self.drawImage(box, image, tint, radii);
    }

    /// Queues `instance` (one or more whole `pass.instance_stride`-byte instances) for `pass`.
    /// `bounds` is the logical area the instances can touch: it drives clip culling and
    /// overlap-aware batching, so it must cover everything `pass.draw` will paint for them.
    /// Instances of the same `pass` merge into one `PassRun` until paint order forces a split.
    pub fn queuePassInstance(self: *Renderer, pass: *const pass_mod.CustomPass, bounds: viewport_mod.LogicalRect, instance: []const u8) void {
        if (!self.frameOpen("queuePassInstance")) return;
        const stride: usize = pass.instance_stride;
        if (stride == 0 or stride % 4 != 0 or pass.draw == null) {
            misuse("queuePassInstance() ignored: pass needs a draw callback and an instance_stride that is a non-zero multiple of 4");
            return;
        }
        if (instance.len == 0 or instance.len % stride != 0) {
            misuse("queuePassInstance() ignored: instance length is not a whole number of instance_stride bytes");
            return;
        }
        if (bounds.w <= 0.0 or bounds.h <= 0.0) return;
        const b = Bounds.fromLogical(bounds);
        if (self.isClipped(b)) return;
        if (pass.retention == .dynamic) self.has_dynamic_pass = true;
        self.has_texture_deps = true;

        // One pass pointer per batch; text already pending under this instance must draw first.
        if (self.pass_batch_pass) |active| {
            if (active != pass) self.flushBatches();
        }
        const mask = self.boundsTileMask(b);
        if (self.text_layer.overlaps(b, mask)) self.flushBatches();

        self.pass_bytes.appendSlice(self.allocator, instance) catch return self.markTruncated();
        self.pass_batch_pass = pass;
        self.pass_batch_count += @intCast(instance.len / stride);
        if (!self.pass_layer.insert(self.allocator, b, mask)) self.flushBatches();
    }

    /// Returns the retained `SdfInstance` slot index for a Clay element ID from the last `render()`,
    /// or `null` when no retained frame is active (before `render()`, after `invalidateRetained()` /
    /// `resize()`, or while a frame is being built/replayed).
    pub fn findRectSlot(self: *const Renderer, elem_id: u32) ?usize {
        if (!self.has_retained_frame or self.in_frame or elem_id == 0) return null;
        for (self.rect_elem_ids.items, 0..) |id, idx| {
            if (id == elem_id) return idx;
        }
        return null;
    }

    fn editableRect(self: *Renderer, comptime what: []const u8, slot: usize) ?*SdfInstance {
        if (self.busy(what)) return null;
        if (!self.has_retained_frame) {
            misuse(what ++ "() ignored: no valid retained frame; call render() first");
            return null;
        }
        return if (slot < self.rect_instances.items.len) &self.rect_instances.items[slot] else null;
    }

    /// Updates a retained SDF rect's fill color in-place for `replayPatched()`.
    /// Ignored when no retained frame is active or while a frame is being built/replayed.
    pub fn patchRectColor(self: *Renderer, slot: usize, fill_top: [4]u8, fill_bottom: [4]u8) void {
        const inst = self.editableRect("patchRectColor", slot) orelse return;
        if (std.mem.eql(u8, &inst.color_top, &fill_top) and std.mem.eql(u8, &inst.color_bottom, &fill_bottom)) return;
        inst.color_top = fill_top;
        inst.color_bottom = fill_bottom;
        self.rects_dirty = true;
    }

    /// Updates a retained SDF rect's progress/meter fill fraction and accent color in-place.
    /// Ignored when no retained frame is active or while a frame is being built/replayed.
    pub fn patchRectFillFraction(self: *Renderer, slot: usize, fill_frac: f32, accent: [4]u8) void {
        const inst = self.editableRect("patchRectFillFraction", slot) orelse return;
        inst.params[1] = fill_frac;
        inst.fill_accent = accent;
        self.rects_dirty = true;
    }

    /// Re-uploads patched retained instance buffers via non-blocking VBO orphaning (skipping
    /// Clay layout and batch construction) and replays the retained GPU draw list, preserving
    /// `transparent_clear` from the last `render()`.
    pub fn replayPatched(self: *Renderer, clear_color: [4]f32) void {
        self.replay("replayPatched", clear_color, true);
    }

    fn replay(self: *Renderer, comptime what: []const u8, clear_color: [4]f32, comptime patch: bool) void {
        if (self.busy(what)) return;
        if (!self.has_retained_frame) {
            misuse(what ++ "() ignored: no valid retained frame; call render() first");
            return;
        }
        self.in_frame = true;
        defer self.in_frame = false;
        // The host may have run any GL between frames (texture uploads, its own scissor, ...).
        self.restoreBaselineGlState();
        const reupload = patch and self.rects_dirty and self.rect_instances.items.len > 0;
        if (reupload) {
            // Rotate the ring when no CustomPass depends on the prior PassRun.vbo name;
            // either way uploadFrameVbo(true) orphans with glBufferData(NULL) + unsynchronized
            // map instead of in-place glBufferSubData, avoiding CPU<->GPU stalls on in-flight VBOs.
            if (self.pass_bytes.items.len == 0) {
                self.frame_ring_idx = (self.frame_ring_idx + 1) % FRAME_RING_SLOTS;
            }
            self.rects_dirty = false;
        }
        self.clear(clear_color, self.last_transparent_clear);
        self.setBlend(true);
        // `CustomPass.draw` reruns here and may replace textures that later retained draws still name.
        self.textures.beginFrameDeferDeletes();
        defer self.textures.flushDeferredDeletes(true);
        self.submitFrame(reupload, true);
        self.setScissor(false);
    }

    fn findCachedViewport(self: *const Renderer, id: u32) ?usize {
        for (self.cached_viewports.items, 0..) |entry, idx| {
            if (entry.id == id) return idx;
        }
        return null;
    }

    fn prepareViewports(self: *Renderer, list: []const clay.Clay_RenderCommand, params: RenderFrameParams) void {
        var scissors = ScissorStack.init();
        for (list) |*cmd| {
            const bb = cmd.boundingBox;
            switch (cmd.commandType) {
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START => {
                    _ = scissors.push(bb, cmd.renderData.clip, self.logical_w, self.logical_h);
                    if (scissors.excess > 0) self.markTruncated();
                },
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END => _ = scissors.pop(),
                clay.CLAY_RENDER_COMMAND_TYPE_CUSTOM => {
                    const raw_ptr = cmd.renderData.custom.customData orelse continue;
                    const elem: *const custom.CustomElement = @ptrCast(@alignCast(raw_ptr));
                    if (elem.kind == .gpu_viewport) self.prepareOneViewport(cmd.id, bb, scissors.current(), elem.payload.gpu_viewport, params);
                },
                else => {},
            }
        }
    }

    fn prepareOneViewport(
        self: *Renderer,
        elem_id: u32,
        bb: clay.Clay_BoundingBox,
        scissor: ?[4]f32,
        gv: viewport_mod.GpuViewport,
        params: RenderFrameParams,
    ) void {
        if (gv.retention == .dynamic) self.has_dynamic_viewport = true;
        self.registerTeardown(gv.hooks);

        const box = boxRect(bb);
        const logical_clip: ?viewport_mod.LogicalRect = if (scissor) |r| .{
            .x = r[0],
            .y = r[1],
            .w = @max(0.0, r[2] - r[0]),
            .h = @max(0.0, r[3] - r[1]),
        } else null;
        const vp_ctx = viewport_mod.ViewportContext{
            .logical = box,
            .physical = self.logicalToPixelRect(box),
            .clip = if (scissor) |r| self.scissorToPixelRect(r) else null,
            .fb_width = self.fb_w,
            .fb_height = self.fb_h,
            .dpr = params.dpr,
            .main_fbo = self.main_fbo,
            .time_secs = params.time_secs,
            .dt_secs = params.dt_secs,
            .frame_index = params.frame_index,
            .gl_generation = self.gl_generation,
            .headless = params.headless,
            .caps = self.caps,
            .program_cache = &self.program_cache,
        };
        const result = self.resolveViewportComposite(gv, vp_ctx);
        if (params.semantics) |sem| self.describeViewport(sem, elem_id, gv, box, logical_clip, vp_ctx);
        self.prepared_viewports.append(self.allocator, .{
            .id = gv.id,
            .elem_id = elem_id,
            .logical_clip = logical_clip,
            .hooks = gv.hooks,
            .ctx = vp_ctx,
            .result = result,
        }) catch self.markTruncated();
    }

    fn resolveViewportComposite(self: *Renderer, gv: viewport_mod.GpuViewport, vp_ctx: viewport_mod.ViewportContext) viewport_mod.CompositeResult {
        const keyed: ?u64 = switch (gv.retention) {
            .keyed => |k| k,
            .dynamic => null,
        };
        if (keyed) |key| {
            if (self.findCachedViewport(gv.id)) |idx| {
                const c = self.cached_viewports.items[idx];
                if (c.key == key and c.hooks_ctx == gv.hooks.ctx and c.gl_generation == self.gl_generation and
                    std.meta.eql(c.physical, vp_ctx.physical) and std.meta.eql(c.clip, vp_ctx.clip) and c.result == .texture)
                {
                    return c.result;
                }
            }
        }
        gl.glBindVertexArray(0); // the hook must not edit a Kiln VAO
        const fresh = gv.hooks.prepare(gv.hooks.ctx, vp_ctx);
        self.restoreBaselineGlState();
        if (keyed) |key| if (fresh == .texture) {
            const entry = CachedViewport{
                .id = gv.id,
                .key = key,
                .hooks_ctx = gv.hooks.ctx,
                .physical = vp_ctx.physical,
                .clip = vp_ctx.clip,
                .gl_generation = self.gl_generation,
                .result = fresh,
            };
            if (self.findCachedViewport(gv.id)) |idx| {
                self.cached_viewports.items[idx] = entry;
            } else {
                self.cached_viewports.append(self.allocator, entry) catch {};
            }
            return fresh;
        };
        if (self.findCachedViewport(gv.id)) |idx| _ = self.cached_viewports.swapRemove(idx);
        return fresh;
    }

    fn describeViewport(
        self: *const Renderer,
        sem: *semantics_mod.SemanticTree,
        elem_id: u32,
        gv: viewport_mod.GpuViewport,
        box: viewport_mod.LogicalRect,
        logical_clip: ?viewport_mod.LogicalRect,
        vp_ctx: viewport_mod.ViewportContext,
    ) void {
        const desc_fn = gv.hooks.describe orelse return;
        var clip_bounds = semantics_mod.Bounds.intersect(
            .{ .x = box.x, .y = box.y, .w = box.w, .h = box.h },
            .{ .x = 0, .y = 0, .w = self.logical_w, .h = self.logical_h },
        );
        if (logical_clip) |lc| {
            clip_bounds = semantics_mod.Bounds.intersect(clip_bounds, .{ .x = lc.x, .y = lc.y, .w = lc.w, .h = lc.h });
        }
        var writer = sem.viewportWriter(elem_id, clip_bounds);
        defer writer.finish();
        desc_fn(gv.hooks.ctx, vp_ctx, &writer);
    }

    fn registerTeardown(self: *Renderer, hooks: viewport_mod.ViewportHooks) void {
        if (hooks.teardown == null) return;
        for (self.active_teardowns.items) |existing| {
            if (existing.ctx == hooks.ctx and existing.teardown == hooks.teardown) return;
        }
        self.active_teardowns.append(self.allocator, hooks) catch {};
    }

    fn logicalToPixelRect(self: *const Renderer, r: viewport_mod.LogicalRect) viewport_mod.PixelRect {
        const vw: f32 = @floatFromInt(self.fb_w);
        const vh: f32 = @floatFromInt(self.fb_h);
        const sx = vw / self.logical_w;
        const sy = vh / self.logical_h;
        const x0 = std.math.clamp(@floor(r.x * sx), 0.0, vw);
        const x1 = std.math.clamp(@ceil((r.x + r.w) * sx), 0.0, vw);
        const top = std.math.clamp(@floor(r.y * sy), 0.0, vh);
        const bottom = std.math.clamp(@ceil((r.y + r.h) * sy), 0.0, vh);
        return .{
            .x = @intFromFloat(x0),
            .y = @intFromFloat(vh - bottom),
            .w = @intFromFloat(@max(x1 - x0, 0.0)),
            .h = @intFromFloat(@max(bottom - top, 0.0)),
        };
    }

    fn scissorToPixelRect(self: *const Renderer, r: [4]f32) viewport_mod.PixelRect {
        return self.logicalToPixelRect(.{ .x = r[0], .y = r[1], .w = @max(0.0, r[2] - r[0]), .h = @max(0.0, r[3] - r[1]) });
    }

    fn queueCustom(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, elem: *const custom.CustomElement, next_vp_idx: *usize) void {
        switch (elem.kind) {
            .sdf_rect => self.drawSdfRect(bb, elem_id, sdfStyleFromCustom(elem.payload.sdf_rect)),
            .scrim => self.queueDraw(.{ .scrim = .{ .box = .{ bb.x, bb.y, bb.width, bb.height }, .sg = elem.payload.scrim } }),
            .alpha_hole => if (elem.payload.alpha_hole.active) self.queueDraw(.{ .hole = .{ bb.x, bb.y, bb.width, bb.height } }),
            .gpu_viewport => {
                // Same paint order as `prepareViewports()`, minus any entry it had to drop.
                const idx = next_vp_idx.*;
                if (idx < self.prepared_viewports.items.len and self.prepared_viewports.items[idx].elem_id == elem_id) {
                    next_vp_idx.* += 1;
                    self.queueDraw(.{ .viewport_idx = idx });
                }
            },
            .app_custom => self.queueDraw(.{ .app_custom = .{
                .box = boxRect(bb),
                .cb = elem.payload.app_custom,
            } }),
            .pass => self.emitPass(bb, elem_id, elem.payload.pass),
        }
    }

    noinline fn emitPass(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, ref: custom.CustomPassRef) void {
        if (ref.pass.retention == .dynamic) self.has_dynamic_pass = true;
        if (ref.pass.draw != null) self.has_texture_deps = true;
        const frame = self.passFrame(self.pending_clip, false);
        ref.pass.emit(ref.pass.ctx, self, boxRect(bb), elem_id, ref.data, &frame);
        self.emit_ran = true;
    }

    noinline fn queueClayImage(self: *Renderer, cmd: *const clay.Clay_RenderCommand) void {
        const idata = cmd.renderData.image;
        const raw_ptr = idata.imageData orelse return;
        const image: *const custom.Image = @ptrCast(@alignCast(raw_ptr));
        const bg = idata.backgroundColor;
        // Clay's default tint is 0,0,0,0, which it documents as "untinted".
        const untinted = bg.r == 0 and bg.g == 0 and bg.b == 0 and bg.a == 0;
        self.drawImage(
            boxRect(cmd.boundingBox),
            image.*,
            if (untinted) .{ 255, 255, 255, 255 } else clayColorU8(bg),
            .{ idata.cornerRadius.topLeft, idata.cornerRadius.topRight, idata.cornerRadius.bottomRight, idata.cornerRadius.bottomLeft },
        );
    }

    fn queueScissor(self: *Renderer, r: [4]f32) void {
        const px = self.scissorToPixelRect(r);
        self.queueClip(.{ px.x, px.y, px.w, px.h });
    }

    fn queueClip(self: *Renderer, rect: ?[4]i32) void {
        if (std.meta.eql(self.pending_clip, rect)) return;
        self.queueDraw(.{ .clip = rect });
        self.pending_clip = rect;
        const vw: f32 = @floatFromInt(self.fb_w);
        const vh: f32 = @floatFromInt(self.fb_h);
        self.visible_bounds = if (rect) |r| .{
            .x0 = @as(f32, @floatFromInt(r[0])) * (self.logical_w / vw),
            .x1 = @as(f32, @floatFromInt(r[0] + r[2])) * (self.logical_w / vw),
            .y0 = @as(f32, @floatFromInt(self.fb_h - r[1] - r[3])) * (self.logical_h / vh),
            .y1 = @as(f32, @floatFromInt(self.fb_h - r[1])) * (self.logical_h / vh),
        } else .{ .x0 = 0, .y0 = 0, .x1 = self.logical_w, .y1 = self.logical_h };
    }

    fn queueDraw(self: *Renderer, op: DrawOp) void {
        self.flushBatches();
        self.appendDrawOp(op);
    }

    fn appendDrawOp(self: *Renderer, op: DrawOp) void {
        self.draw_list.append(self.allocator, op) catch self.markTruncated();
    }

    inline fn pushSdfInstance(self: *Renderer, rect: [4]f32, bounds: Bounds, bb: clay.Clay_BoundingBox, elem_id: u32, margin: f32, s: SdfStyle) void {
        // All later lanes test the same outer bounds. Only text can sit inside a hollow border.
        if (self.text_layer.extent != null or self.image_layer.extent != null or self.pass_layer.extent != null) {
            const mask = self.boundsTileMask(bounds);
            const hollow = self.text_layer.extent != null and s.col_top[3] == 0 and
                s.col_bot[3] == 0 and
                s.glow_str <= 0.001 and
                s.fill_frac <= 0.001 and
                s.border_w > 0.0;
            const hits_text = if (hollow)
                self.borderOverlapsText(bb, margin, s.border_w, s.radii, bounds, mask)
            else
                self.text_layer.overlaps(bounds, mask);
            if (hits_text or self.image_layer.overlaps(bounds, mask) or self.pass_layer.overlaps(bounds, mask)) self.flushBatches();
        }

        if (self.rect_instances.items.len == self.rect_instances.capacity) {
            self.rect_instances.ensureUnusedCapacity(self.allocator, 1) catch return self.markTruncated();
        }
        if (self.rect_elem_ids.items.len == self.rect_elem_ids.capacity) {
            self.rect_elem_ids.ensureUnusedCapacity(self.allocator, 1) catch return self.markTruncated();
        }
        self.rect_instances.appendAssumeCapacity(.{
            .rect = rect,
            .geometry = .{ bb.width, bb.height, margin, s.border_w },
            .radii = s.radii,
            .color_top = s.col_top,
            .color_bottom = s.col_bot,
            .border_color = s.border_col,
            .glow = .{ s.glow_col[0], s.glow_col[1], s.glow_col[2], s.glow_str },
            .params = .{ s.glow_spread, s.fill_frac },
            .fill_accent = s.fill_accent,
        });
        self.rect_elem_ids.appendAssumeCapacity(elem_id);
    }

    fn drawClayRect(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, col: [4]u8, radii: [4]f32) void {
        const margin: f32 = 1.5;
        const rect = [4]f32{ bb.x - margin, bb.y - margin, bb.width + margin * 2.0, bb.height + margin * 2.0 };
        const bounds = Bounds.fromRect(rect);
        if (self.isClipped(bounds)) return;
        self.pushSdfInstance(rect, bounds, bb, elem_id, margin, .{ .col_top = col, .col_bot = col, .radii = radii });
    }

    /// Equal widths draw as one rounded SDF ring. Otherwise each pixel belongs to exactly one owner:
    /// square corners use 4 non-overlapping strips; rounded corners draw one scissored SDF corner arc
    /// per active corner with straight strips tiled cleanly between the corner extents.
    fn drawClayBorder(self: *Renderer, bb: clay.Clay_BoundingBox, bd: clay.Clay_BorderRenderData) void {
        const col = clayColorU8(bd.color);
        const w = bd.width;
        if (col[3] == 0 or @max(w.left, w.right, w.top, w.bottom) == 0) return;
        const radii = [4]f32{ bd.cornerRadius.topLeft, bd.cornerRadius.topRight, bd.cornerRadius.bottomRight, bd.cornerRadius.bottomLeft };
        if (w.left == w.right and w.top == w.bottom and w.left == w.top) {
            return self.drawSdfRect(bb, 0, .{ .border_col = col, .border_w = @floatFromInt(w.left), .radii = radii });
        }
        const extents = self.drawAsymmetricCorners(bb, w, radii, col);
        for (borderStripsTiled(bb, w, extents)) |strip| {
            if (strip.width > 0.0 and strip.height > 0.0) self.drawClayRect(strip, 0, col, @splat(0.0));
        }
    }

    /// Draws each active rounded corner once at `min(adj_x, adj_y)` scissored to a device-pixel-aligned
    /// quadrant so corner arcs and straight strips share an exact pixel boundary without double-blending.
    /// Returns `{tl, tr, br, bl}` corner `[x_extent, y_extent]` pairs for tiling the straight strips.
    fn drawAsymmetricCorners(self: *Renderer, bb: clay.Clay_BoundingBox, w: clay.Clay_BorderWidth, radii: [4]f32, col: [4]u8) [4][2]f32 {
        var ext: [4][2]f32 = @splat(.{ 0.0, 0.0 });
        if (@max(radii[0], radii[1], radii[2], radii[3]) <= 0.0) return ext;
        const max_r = @min(bb.width, bb.height) * 0.5;
        const specs = [4]struct { r: f32, wx: u16, wy: u16, rx: f32, ry: f32 }{
            .{ .r = @min(radii[0], max_r), .wx = w.left, .wy = w.top, .rx = bb.x, .ry = bb.y },
            .{ .r = @min(radii[1], max_r), .wx = w.right, .wy = w.top, .rx = bb.x + bb.width, .ry = bb.y },
            .{ .r = @min(radii[2], max_r), .wx = w.right, .wy = w.bottom, .rx = bb.x + bb.width, .ry = bb.y + bb.height },
            .{ .r = @min(radii[3], max_r), .wx = w.left, .wy = w.bottom, .rx = bb.x, .ry = bb.y + bb.height },
        };
        const scale = @max(self.px_scale, 1.0);
        const saved = self.pending_clip;
        for (specs, 0..) |c, idx| {
            if (c.r <= 0.0) continue;
            const bw = @min(c.wx, c.wy);
            if (bw == 0) {
                ext[idx] = .{ c.r, c.r };
                continue;
            }
            const sx = @min(@max(c.r, @as(f32, @floatFromInt(c.wx))), bb.width * 0.5);
            const sy = @min(@max(c.r, @as(f32, @floatFromInt(c.wy))), bb.height * 0.5);
            // Snap the inner split boundary to a device pixel so corner scissor and adjacent strip meet cleanly.
            const raw_split_x = if (idx == 1 or idx == 2) c.rx - sx else c.rx + sx;
            const raw_split_y = if (idx == 2 or idx == 3) c.ry - sy else c.ry + sy;
            const split_x = @round(raw_split_x * scale) / scale;
            const split_y = @round(raw_split_y * scale) / scale;
            ext[idx] = .{ @abs(split_x - c.rx), @abs(split_y - c.ry) };
            const x0 = @min(c.rx, split_x);
            const x1 = @max(c.rx, split_x);
            const y0 = @min(c.ry, split_y);
            const y1 = @max(c.ry, split_y);
            const quad = self.scissorToPixelRect(.{ x0, y0, x1, y1 });
            self.queueClip(intersectPixelClip(saved, .{ quad.x, quad.y, quad.w, quad.h }));
            self.drawSdfRect(bb, 0, .{ .border_col = col, .border_w = @floatFromInt(bw), .radii = radii });
            self.queueClip(saved);
        }
        return ext;
    }

    fn intersectPixelClip(base: ?[4]i32, add: [4]i32) [4]i32 {
        const b = base orelse return add;
        const x0 = @max(b[0], add[0]);
        const y0 = @max(b[1], add[1]);
        const x1 = @min(b[0] + b[2], add[0] + add[2]);
        const y1 = @min(b[1] + b[3], add[1] + add[3]);
        return .{ x0, y0, @max(0, x1 - x0), @max(0, y1 - y0) };
    }

    fn drawSdfRect(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, s: SdfStyle) void {
        const margin: f32 = if (s.glow_str > 0.001) @max(s.glow_spread, 4.0) else 1.5;
        const rect = [4]f32{ bb.x - margin, bb.y - margin, bb.width + margin * 2.0, bb.height + margin * 2.0 };
        const bounds = Bounds.fromRect(rect);
        if (self.isClipped(bounds)) return;
        self.pushSdfInstance(rect, bounds, bb, elem_id, margin, s);
    }

    fn drawText(self: *Renderer, str: []const u8, x: f32, y: f32, box_h: f32, font_id: u16, font_size: u16, letter_spacing: u16, color: [4]u8) void {
        const atlas = self.text_atlas orelse return;
        const vis = self.visible_bounds;
        if (vis.x0 >= vis.x1 or vis.y0 >= vis.y1) return;
        // Fast conservative vertical cull before shaping glyphs
        if (y + box_h + 16.0 < vis.y0 or y - 16.0 > vis.y1 or x > vis.x1 + 16.0) return;

        // The atlas never emits more glyphs than bytes, so a failed reserve is the only way to lose any.
        self.text_instances.ensureUnusedCapacity(self.allocator, str.len) catch self.markTruncated();
        const first = self.text_instances.items.len;
        const raw_ink = atlas.appendGlyphInstancesBoundedDpr(self.allocator, &self.text_instances, str, x, y, box_h, font_id, font_size, letter_spacing, color, self.px_scale) orelse return;
        const ink = Bounds{ .x0 = raw_ink.x0, .y0 = raw_ink.y0, .x1 = raw_ink.x1, .y1 = raw_ink.y1 };
        if (self.isClipped(ink)) {
            self.text_instances.shrinkRetainingCapacity(first);
            return;
        }
        if (!self.text_layer.insert(self.allocator, ink, self.boundsTileMask(ink))) self.flushBatches();
    }

    fn drawImage(self: *Renderer, box: viewport_mod.LogicalRect, image: custom.Image, tint: [4]u8, radii: [4]f32) void {
        if (box.w <= 0.0 or box.h <= 0.0 or tint[3] == 0) return;
        const bounds = Bounds.fromLogical(box);
        if (self.isClipped(bounds)) return;
        self.has_texture_deps = true;
        // Resolving by key every frame keeps the entry's LRU stamp fresh and never trusts a raw
        // GL name across frames.
        const tex = self.textures.lookup(image.key) orelse return;

        // Images are the second lane: pending pass instances or text under this image draw first.
        const mask = self.boundsTileMask(bounds);
        if (self.pass_layer.overlaps(bounds, mask) or self.text_layer.overlaps(bounds, mask)) {
            self.flushBatches();
        }

        const inst_idx: u32 = @intCast(self.image_instances.items.len);
        var slot: ?u8 = null;
        if (self.image_groups.items.len > self.image_group_batch_start) {
            const open = &self.image_groups.items[self.image_groups.items.len - 1];
            if (std.mem.findScalar(gl.GLuint, open.tex[0..open.tex_count], tex.tex_id)) |i| {
                slot = @intCast(i);
            } else if (open.tex_count < IMAGE_SLOTS) {
                slot = open.tex_count;
                open.tex[open.tex_count] = tex.tex_id;
                open.tex_count += 1;
            }
        }
        if (slot == null) {
            // First image of the batch, or a 9th distinct texture: start another draw in the same
            // lane (image draws inside a batch keep their queue order, so no flush is needed).
            var group = ImageGroup{ .first = inst_idx, .end = inst_idx, .tex_count = 1 };
            group.tex[0] = tex.tex_id;
            self.image_groups.append(self.allocator, group) catch return self.markTruncated();
            slot = 0;
        }

        self.image_instances.append(self.allocator, .{
            .rect = .{ box.x, box.y, box.w, box.h },
            .uv = image.uv,
            .radii = radii,
            .tint = tint,
            .aux = .{ slot.?, if (image.premultiplied) 255 else 0, 0, 0 },
        }) catch return self.markTruncated();
        self.image_groups.items[self.image_groups.items.len - 1].end = inst_idx + 1;
        if (!self.image_layer.insert(self.allocator, bounds, mask)) self.flushBatches();
    }

    inline fn boundsTileMask(self: *const Renderer, bounds: Bounds) u64 {
        const Vec = @Vector(4, f32);
        const scaled = Vec{ bounds.x0, bounds.y0, bounds.x1, bounds.y1 } *
            Vec{ self.inv_tile_w, self.inv_tile_h, self.inv_tile_w, self.inv_tile_h };
        // Truncation after clamping to nonnegative coordinates is floor.
        const t: @Vector(4, i32) = @intFromFloat(std.math.clamp(scaled, @as(Vec, @splat(0)), @as(Vec, @splat(7))));
        const x0: u3 = @intCast(t[0]);
        const y0: u3 = @intCast(t[1]);
        const x1: u3 = @intCast(t[2]);
        const y1: u3 = @intCast(t[3]);
        // Intersect the endpoint masks on each axis. Inverted tile ranges yield zero.
        const row = (@as(u8, 0xff) << x0) & (@as(u8, 0xff) >> (7 - x1));
        const column: u64 = 0x0101_0101_0101_0101;
        const rows = (column << (@as(u6, y0) * 8)) & (column >> (@as(u6, 7 - y1) * 8));
        return rows * row;
    }

    fn isClipped(self: *const Renderer, bounds: Bounds) bool {
        const vis = self.visible_bounds;
        return vis.x0 >= vis.x1 or vis.y0 >= vis.y1 or !vis.intersects(bounds);
    }

    const BorderQuery = struct {
        bb: clay.Clay_BoundingBox,
        margin: f32,
        border_w: f32,
        radii: [4]f32,
        outer: Bounds,

        inline fn touchesInk(q: *const BorderQuery, ink: Bounds) bool {
            if (!q.outer.intersects(ink)) return false;
            const inset = q.border_w + q.margin;
            if (ink.x0 < q.bb.x + inset or
                ink.y0 < q.bb.y + inset or
                ink.x1 > q.bb.x + q.bb.width - inset or
                ink.y1 > q.bb.y + q.bb.height - inset)
            {
                return true;
            }
            if (q.radii[0] > inset and ink.x0 < q.bb.x + q.radii[0] and ink.y0 < q.bb.y + q.radii[0]) return true;
            if (q.radii[1] > inset and ink.x1 > q.bb.x + q.bb.width - q.radii[1] and ink.y0 < q.bb.y + q.radii[1]) return true;
            if (q.radii[2] > inset and ink.x1 > q.bb.x + q.bb.width - q.radii[2] and ink.y1 > q.bb.y + q.bb.height - q.radii[2]) return true;
            if (q.radii[3] > inset and ink.x0 < q.bb.x + q.radii[3] and ink.y1 > q.bb.y + q.bb.height - q.radii[3]) return true;
            return false;
        }
    };

    noinline fn borderOverlapsText(self: *const Renderer, bb: clay.Clay_BoundingBox, margin: f32, border_w: f32, radii: [4]f32, outer: Bounds, mask: u64) bool {
        const q = BorderQuery{ .bb = bb, .margin = margin, .border_w = border_w, .radii = radii, .outer = outer };
        return self.text_layer.layerAnyMatch(outer, mask, &q, BorderQuery.touchesInk);
    }

    /// Closes the open batch, emitting its lanes in draw order: rects, images, custom pass, text.
    fn flushBatches(self: *Renderer) void {
        const rect_end = self.rect_instances.items.len;
        if (self.rect_batch_start != rect_end) {
            self.appendDrawOp(.{ .rects = .{ .first = self.rect_batch_start, .end = rect_end } });
            self.rect_batch_start = rect_end;
        }
        const group_end = self.image_groups.items.len;
        if (self.image_group_batch_start != group_end) {
            for (self.image_group_batch_start..group_end) |gi| {
                self.appendDrawOp(.{ .images = @intCast(gi) });
            }
            self.image_group_batch_start = group_end;
            self.image_layer.clear();
        }
        if (self.pass_batch_pass) |pass| {
            self.appendDrawOp(.{ .pass = .{
                .pass = pass,
                .byte_first = self.pass_batch_start,
                .count = self.pass_batch_count,
            } });
            self.pass_batch_pass = null;
            self.pass_batch_start = self.pass_bytes.items.len;
            self.pass_batch_count = 0;
            self.pass_layer.clear();
        }
        const text_end = self.text_instances.items.len;
        if (self.text_batch_start != text_end) {
            self.appendDrawOp(.{ .text = .{ .first = self.text_batch_start, .end = text_end } });
            self.text_batch_start = text_end;
        }
        self.text_layer.clear();
    }

    fn restoreAfterCallback(self: *Renderer, active_clip: ?[4]i32, vbo: gl.GLuint) void {
        self.restoreBaselineGlState();
        self.setClip(active_clip);
        if (vbo != 0) gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo);
        self.draws += 1;
    }

    const FrameVboLayout = struct {
        vbo: gl.GLuint,
        rect_base: usize,
        image_base: usize,
        pass_base: usize,
        byte_count: usize,
    };

    fn uploadFrameVbo(self: *Renderer, upload: bool) FrameVboLayout {
        const slot = self.frame_ring_idx;
        const text_bytes = std.mem.sliceAsBytes(self.text_instances.items);
        const rect_bytes = std.mem.sliceAsBytes(self.rect_instances.items);
        const image_bytes = std.mem.sliceAsBytes(self.image_instances.items);
        const pass_bytes = self.pass_bytes.items;
        // [glyphs][sdf rects][images][pass bytes]: `rect_base` stays right after glyphs for `replayPatched()`.
        const rect_base = text_bytes.len;
        const image_base = rect_base + rect_bytes.len;
        const pass_base = std.mem.alignForward(usize, image_base + image_bytes.len, 8);
        const byte_count = if (pass_bytes.len != 0) pass_base + pass_bytes.len else image_base + image_bytes.len;
        const vbo = self.frame_vbos[slot];
        const layout = FrameVboLayout{ .vbo = vbo, .rect_base = rect_base, .image_base = image_base, .pass_base = pass_base, .byte_count = byte_count };
        if (byte_count == 0) return layout;

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo);
        if (!upload) return layout;

        const cap = &self.frame_vbo_caps[slot];
        if (byte_count > cap.*) cap.* = std.math.ceilPowerOfTwo(usize, byte_count) catch byte_count;
        gl.glBufferData(gl.GL_ARRAY_BUFFER, @intCast(cap.*), null, gl.GL_STREAM_DRAW);
        const slices = .{ .{ 0, text_bytes }, .{ rect_base, rect_bytes }, .{ image_base, image_bytes }, .{ pass_base, pass_bytes } };
        const mapped = gl.glMapBufferRange(gl.GL_ARRAY_BUFFER, 0, @intCast(byte_count), gl.GL_MAP_WRITE_BIT | gl.GL_MAP_UNSYNCHRONIZED_BIT);
        var uploaded = false;
        if (mapped) |ptr| {
            const dst: [*]u8 = @ptrCast(ptr);
            inline for (slices) |s| if (s[1].len != 0) @memcpy(dst[s[0]..][0..s[1].len], s[1]);
            uploaded = gl.glUnmapBuffer(gl.GL_ARRAY_BUFFER) == gl.GL_TRUE;
        }
        if (!uploaded) {
            if (mapped != null) gl.glBufferData(gl.GL_ARRAY_BUFFER, @intCast(cap.*), null, gl.GL_STREAM_DRAW);
            inline for (slices) |s| if (s[1].len != 0) gl.glBufferSubData(gl.GL_ARRAY_BUFFER, @intCast(s[0]), @intCast(s[1].len), s[1].ptr);
        }
        return layout;
    }

    fn submitFrame(self: *Renderer, upload: bool, is_replay: bool) void {
        const lay = self.uploadFrameVbo(upload);
        // A replay after the texture cache changed must not bind names recorded in the retained frame.
        const skip_images = is_replay and self.imagesStale();
        var active_clip: ?[4]i32 = null;
        for (self.draw_list.items) |op| {
            self.execDrawOp(op, lay, is_replay, skip_images, &active_clip);
        }
        self.setPremulBlend(false); // hosts see Kiln's straight-alpha baseline between frames
    }

    inline fn execDrawOp(self: *Renderer, op: DrawOp, lay: FrameVboLayout, is_replay: bool, skip_images: bool, active_clip: *?[4]i32) void {
        const rebind_vbo: gl.GLuint = if (lay.byte_count != 0) lay.vbo else 0;
        // The rect and image shaders write premultiplied RGBA; everything else, consumer callbacks
        // included, starts from straight alpha.
        switch (op) {
            .rects, .images => self.setPremulBlend(true),
            .clip, .hole => {}, // no blended draw
            else => self.setPremulBlend(false),
        }
        switch (op) {
            .text => |s| self.submitText(s.first, s.end),
            .rects => |s| self.drawInstanced(SdfInstance, self.prog_sdf_rect, self.rect_vao, lay.rect_base + s.first * @sizeOf(SdfInstance), s.end - s.first),
            .images => |gi| if (!skip_images) self.submitImages(lay.image_base, self.image_groups.items[gi]),
            .pass => |p| {
                const draw_fn = p.pass.draw orelse return;
                gl.glBindVertexArray(0);
                const frame = self.passFrame(active_clip.*, is_replay);
                draw_fn(p.pass.ctx, .{ .vbo = lay.vbo, .byte_offset = lay.pass_base + p.byte_first, .instance_count = p.count }, &frame);
                self.restoreAfterCallback(active_clip.*, lay.vbo);
                self.pass_draws += 1;
            },
            .clip => |r| {
                active_clip.* = r;
                self.setClip(r);
            },
            .scrim => |sc| {
                self.useProgram(self.prog_scrim);
                setLoc(self.loc_scrim.uRect, sc.box);
                setLoc(self.loc_scrim.uColorA, sc.sg.color_top);
                setLoc(self.loc_scrim.uColorB, sc.sg.color_bottom);
                setLoc(self.loc_scrim.uHorizontal, @as(f32, if (sc.sg.horizontal) 1.0 else 0.0));
                self.drawQuad();
            },
            .hole => |box| {
                self.setBlend(false);
                self.useProgram(self.prog_hole);
                setLoc(self.loc_hole.uRect, box);
                self.drawQuad();
                self.setBlend(true);
            },
            .viewport_idx => |vp_i| self.submitViewport(self.prepared_viewports.items[vp_i], active_clip.*, rebind_vbo),
            .app_custom => |ac| {
                gl.glBindVertexArray(0);
                ac.cb.draw(ac.cb.ctx, ac.box);
                self.restoreAfterCallback(active_clip.*, rebind_vbo);
            },
        }
    }

    fn submitViewport(self: *Renderer, vp: PreparedViewport, active_clip: ?[4]i32, rebind_vbo: gl.GLuint) void {
        switch (vp.result) {
            .skip => {},
            .texture => |tex| {
                if (tex.tex_id == 0) return;
                self.setPremulBlend(tex.premultiplied);
                self.useProgram(self.prog_blit);
                self.bindTextureUnit(0, tex.tex_id);
                setLoc(self.loc_blit.uRect, [4]f32{ vp.ctx.logical.x, vp.ctx.logical.y, vp.ctx.logical.w, vp.ctx.logical.h });
                setLoc(self.loc_blit.uBoxSize, [2]f32{ vp.ctx.logical.w, vp.ctx.logical.h });
                setLoc(self.loc_blit.uRadii, tex.corner_radius);
                setLoc(self.loc_blit.uFlipY, @as(f32, if (tex.uv_flip_y) 1.0 else 0.0));
                setLoc(self.loc_blit.uOpacity, tex.opacity);
                setLoc(self.loc_blit.uPremultiplied, @as(f32, if (tex.premultiplied) 1.0 else 0.0));
                self.drawQuad();
            },
            .direct_draw => if (vp.hooks.composite) |comp_fn| {
                gl.glBindVertexArray(0);
                comp_fn(vp.hooks.ctx, vp.ctx);
                self.restoreAfterCallback(active_clip, rebind_vbo);
            },
        }
    }

    fn setPremulBlend(self: *Renderer, premul: bool) void {
        if (self.blend_premul == premul) return;
        self.blend_premul = premul;
        gl.glBlendFuncSeparate(if (premul) gl.GL_ONE else gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA);
    }

    fn drawQuad(self: *Renderer) void {
        self.bindVao(self.quad_vao);
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 6);
        self.draws += 1;
    }

    fn drawInstanced(self: *Renderer, comptime Instance: type, prog: gl.GLuint, vao: gl.GLuint, offset: usize, count: usize) void {
        self.useProgram(prog);
        self.bindVao(vao);
        bindInstanceBuffer(Instance, self.frame_vbos[self.frame_ring_idx], offset, self.caps.separate_vertex_bindings);
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(count));
        self.draws += 1;
    }

    fn submitImages(self: *Renderer, byte_base: usize, group: ImageGroup) void {
        if (group.end == group.first) return;
        for (group.tex[0..group.tex_count], 1..) |tex, unit| self.bindTextureUnit(unit, tex);
        // Leave unit 0 active so texture uploads and the atlas never land on an image slot.
        self.setActiveUnit(0);
        self.drawInstanced(ImageInstance, self.prog_image, self.image_vao, byte_base + @as(usize, group.first) * @sizeOf(ImageInstance), group.end - group.first);
        self.image_draws += 1;
    }

    fn submitText(self: *Renderer, first: usize, end: usize) void {
        const atlas = self.text_atlas orelse return;
        self.bindTextureUnit(0, atlas.tex_id);
        self.drawInstanced(text_mod.GlyphInstance, self.prog_text, self.text_vao, first * @sizeOf(text_mod.GlyphInstance), end - first);
        self.text_draws += 1;
    }

    fn useProgram(self: *Renderer, program: gl.GLuint) void {
        if (self.bound_program == program) return;
        gl.glUseProgram(program);
        self.bound_program = program;
    }

    fn bindVao(self: *Renderer, vao: gl.GLuint) void {
        if (self.bound_vao == vao) return;
        gl.glBindVertexArray(vao);
        self.bound_vao = vao;
    }

    fn setActiveUnit(self: *Renderer, unit: usize) void {
        if (self.active_unit == unit) return;
        gl.glActiveTexture(@as(gl.GLenum, gl.GL_TEXTURE0) + @as(gl.GLenum, @intCast(unit)));
        self.active_unit = unit;
    }

    /// Binds `tex` to texture `unit` (0..8) through the binding cache. Unit 0 is the only unit
    /// left active between draws; callers that bind image units must `setActiveUnit(0)` after.
    fn bindTextureUnit(self: *Renderer, unit: usize, tex: gl.GLuint) void {
        if (self.bound_tex[unit] == tex) return;
        self.setActiveUnit(unit);
        // Unknown unit (first use, or consumer GL ran): a leaked sampler object would override Kiln's texture parameters.
        if (self.bound_tex[unit] == null) gl.glBindSampler(@intCast(unit), 0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex);
        self.bound_tex[unit] = tex;
    }

    inline fn setCap(cached: *bool, comptime cap: gl.GLenum, enabled: bool) void {
        if (cached.* == enabled) return;
        if (enabled) gl.glEnable(cap) else gl.glDisable(cap);
        cached.* = enabled;
    }

    fn setBlend(self: *Renderer, enabled: bool) void {
        setCap(&self.blend_enabled, gl.GL_BLEND, enabled);
    }

    fn setScissor(self: *Renderer, enabled: bool) void {
        setCap(&self.scissor_enabled, gl.GL_SCISSOR_TEST, enabled);
    }

    fn setClip(self: *Renderer, clip: ?[4]i32) void {
        self.setScissor(clip != null);
        if (clip) |rect| {
            if (!std.meta.eql(self.scissor_rect, clip)) {
                gl.glScissor(rect[0], rect[1], rect[2], rect[3]);
                self.scissor_rect = rect;
            }
        }
    }

    fn cacheUniformLocations(self: *Renderer) void {
        self.loc_scrim = resolveLocs(ScrimLocs, self.prog_scrim);
        self.loc_hole = resolveLocs(HoleLocs, self.prog_hole);
        self.loc_blit = resolveLocs(BlitLocs, self.prog_blit);
        gl.glUseProgram(self.prog_text);
        setLoc(gl.glGetUniformLocation(self.prog_text, "uAtlas"), 0);
        gl.glUseProgram(self.prog_blit);
        setLoc(gl.glGetUniformLocation(self.prog_blit, "uTex"), 0);
        gl.glUseProgram(self.prog_image);
        const image_units = comptime blk: {
            var units: [IMAGE_SLOTS]gl.GLint = undefined;
            for (&units, 1..) |*u, unit| u.* = @intCast(unit);
            break :blk units;
        };
        const loc_tex = gl.glGetUniformLocation(self.prog_image, "uTex");
        if (loc_tex >= 0) gl.glUniform1iv(loc_tex, IMAGE_SLOTS, &image_units);
        gl.glUseProgram(0);
    }

    /// Uploads `uVirtualRes` and `uPxScale` to every built-in program that declares them.
    fn uploadCanvasUniforms(self: *Renderer) void {
        for ([_]gl.GLuint{ self.prog_sdf_rect, self.prog_text, self.prog_scrim, self.prog_hole, self.prog_blit, self.prog_image }) |p| {
            gl.glUseProgram(p);
            setLoc(gl.glGetUniformLocation(p, "uVirtualRes"), [2]f32{ self.logical_w, self.logical_h });
            setLoc(gl.glGetUniformLocation(p, "uPxScale"), self.px_scale);
        }
        gl.glUseProgram(0);
        self.bound_program = 0;
        self.uploaded_logical_w = self.logical_w;
        self.uploaded_logical_h = self.logical_h;
        self.uploaded_px_scale = self.px_scale;
    }
};

/// Top, bottom, left, right strips of an unequal border, clamped to the box and free of overlap.
/// `inset` px on every side are already covered by a ring, so strips only add what lies inside it.
fn borderStripsTiled(bb: clay.Clay_BoundingBox, width: clay.Clay_BorderWidth, ext: [4][2]f32) [4]clay.Clay_BoundingBox {
    const top = @min(@as(f32, @floatFromInt(width.top)), bb.height);
    const bottom = @min(@as(f32, @floatFromInt(width.bottom)), bb.height - top);
    const left = @min(@as(f32, @floatFromInt(width.left)), bb.width);
    const right = @min(@as(f32, @floatFromInt(width.right)), bb.width - left);
    const x1 = bb.x + bb.width;
    const y1 = bb.y + bb.height;
    const left_y = bb.y + @max(top, ext[0][1]);
    const right_y = bb.y + @max(top, ext[1][1]);
    return .{
        .{ .x = bb.x + ext[0][0], .y = bb.y, .width = bb.width - ext[0][0] - ext[1][0], .height = top },
        .{ .x = bb.x + ext[3][0], .y = y1 - bottom, .width = bb.width - ext[3][0] - ext[2][0], .height = bottom },
        .{ .x = bb.x, .y = left_y, .width = left, .height = y1 - @max(bottom, ext[3][1]) - left_y },
        .{ .x = x1 - right, .y = right_y, .width = right, .height = y1 - @max(bottom, ext[2][1]) - right_y },
    };
}

fn fieldAttribSpec(comptime FieldType: type) struct { len: gl.GLint, gl_type: gl.GLenum, normalized: gl.GLboolean } {
    const info = @typeInfo(FieldType).array;
    return switch (info.child) {
        f32 => .{ .len = info.len, .gl_type = gl.GL_FLOAT, .normalized = gl.GL_FALSE },
        u8 => .{ .len = info.len, .gl_type = gl.GL_UNSIGNED_BYTE, .normalized = gl.GL_TRUE },
        else => @compileError("unsupported instance attribute field type"),
    };
}

fn initInstanceVao(comptime Instance: type, vao: *gl.GLuint, separate_bindings: bool) void {
    const info = @typeInfo(Instance).@"struct";
    gl.glGenVertexArrays(1, vao);
    gl.glBindVertexArray(vao.*);
    inline for (info.field_names, info.field_types, 0..) |name, FieldType, attr| {
        const spec = comptime fieldAttribSpec(FieldType);
        gl.glEnableVertexAttribArray(attr);
        if ((comptime !gl_mod.is_macos) and separate_bindings) {
            gl.glVertexAttribFormat(attr, spec.len, spec.gl_type, spec.normalized, @offsetOf(Instance, name));
            gl.glVertexAttribBinding(attr, 0);
        } else {
            gl.glVertexAttribDivisor(attr, 1);
        }
    }
    if ((comptime !gl_mod.is_macos) and separate_bindings) gl.glVertexBindingDivisor(0, 1);
}

fn bindInstanceBuffer(comptime Instance: type, vbo: gl.GLuint, offset: usize, separate_bindings: bool) void {
    const stride = @sizeOf(Instance);
    if (comptime !gl_mod.is_macos) if (separate_bindings) {
        gl.glBindVertexBuffer(0, vbo, @intCast(offset), stride);
        return;
    };
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo);
    const info = @typeInfo(Instance).@"struct";
    inline for (info.field_names, info.field_types, 0..) |name, FieldType, attr| {
        const spec = comptime fieldAttribSpec(FieldType);
        gl.glVertexAttribPointer(attr, spec.len, spec.gl_type, spec.normalized, stride, @ptrFromInt(offset + @offsetOf(Instance, name)));
    }
}

/// Runtime caller errors are reported in Debug builds and otherwise ignored safely; they never
/// assert, because a misbehaving consumer callback must not take the renderer down.
fn misuse(comptime msg: []const u8) void {
    if (builtin.optimize == .debug) std.log.warn("kiln.gfx.renderer: " ++ msg, .{});
}

fn boxRect(bb: clay.Clay_BoundingBox) viewport_mod.LogicalRect {
    return .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height };
}

fn clipToPixelRect(clip: ?[4]i32) ?viewport_mod.PixelRect {
    const r = clip orelse return null;
    return .{ .x = r[0], .y = r[1], .w = r[2], .h = r[3] };
}

/// Shared by the Clay `sdf_rect` custom element and `Renderer.queueSdfRect`.
fn sdfStyleFromCustom(p: custom.SdfRect) SdfStyle {
    return .{
        .col_top = floatColorU8(p.fill_top),
        .col_bot = floatColorU8(p.fill_bottom),
        .border_col = floatColorU8(p.border_color),
        .border_w = p.border_width,
        .glow_col = p.glow_color,
        .glow_str = p.glow_strength,
        .glow_spread = p.glow_spread,
        .radii = p.corner_radii,
        .fill_frac = p.fill_fraction,
        .fill_accent = floatColorU8(p.fill_accent),
    };
}

inline fn quantizeColor(c: [4]f32, comptime max_in: f32, comptime scale: f32) [4]u8 {
    var out: [4]u8 = undefined;
    inline for (0..4) |i| out[i] = @intFromFloat(@round(std.math.clamp(c[i], 0.0, max_in) * scale));
    return out;
}

fn clayColorU8(c: clay.Clay_Color) [4]u8 {
    return quantizeColor(.{ c.r, c.g, c.b, c.a }, 255.0, 1.0);
}

fn floatColorU8(c: [4]f32) [4]u8 {
    return quantizeColor(c, 1.0, 255.0);
}

fn setLoc(loc: gl.GLint, v: anytype) void {
    if (loc < 0) return;
    switch (@TypeOf(v)) {
        i32, comptime_int => gl.glUniform1i(loc, v),
        f32, comptime_float => gl.glUniform1f(loc, v),
        [2]f32 => gl.glUniform2f(loc, v[0], v[1]),
        [4]f32 => gl.glUniform4f(loc, v[0], v[1], v[2], v[3]),
        else => @compileError("unsupported uniform value type"),
    }
}

/// Queue-only renderer for CPU tests: nothing below `submitFrame` may run, so no GL is linked.
fn cpuTestRenderer(allocator: std.mem.Allocator) Renderer {
    var r = Renderer{
        .allocator = allocator,
        .caps = .{},
        .program_cache = undefined,
        .textures = textures_mod.TextureCache.init(allocator, .{}, .{}),
        .has_retained_frame = true,
    };
    r.setDimensions(800, 600, 800, 600);
    r.visible_bounds = .{ .x0 = 0, .y0 = 0, .x1 = 800, .y1 = 600 };
    return r;
}

fn deinitCpuTestRenderer(r: *Renderer) void {
    inline for (.{
        "text_instances", "text_layer", "rect_instances", "rect_elem_ids", "image_instances",    "image_groups",
        "image_layer",    "pass_bytes", "pass_layer",     "draw_list",     "prepared_viewports",
    }) |name| @field(r, name).deinit(r.allocator);
}

fn borderCommand(width: clay.Clay_BorderWidth, radius: f32) clay.Clay_RenderCommand {
    var cmd = std.mem.zeroes(clay.Clay_RenderCommand);
    cmd.boundingBox = .{ .x = 10, .y = 20, .width = 100, .height = 50 };
    cmd.commandType = clay.CLAY_RENDER_COMMAND_TYPE_BORDER;
    cmd.renderData = .{ .border = .{
        .color = .{ .r = 255, .g = 255, .b = 255, .a = 40 },
        .cornerRadius = .{ .topLeft = radius, .topRight = radius, .bottomLeft = radius, .bottomRight = radius },
        .width = width,
    } };
    return cmd;
}

test "Clay borders draw one ring when equal and non-overlapping strips per side otherwise" {
    const Case = struct { width: clay.Clay_BorderWidth, radius: f32 = 0, rings: usize = 0, strips: []const [4]f32 };
    for ([_]Case{
        .{ .width = .{ .left = 2, .right = 2, .top = 2, .bottom = 2 }, .radius = 8, .rings = 1, .strips = &.{} },
        .{ .width = .{}, .strips = &.{} },
        .{ .width = .{ .top = 1 }, .strips = &.{.{ 10, 20, 100, 1 }} },
        .{ .width = .{ .right = 3 }, .strips = &.{.{ 107, 20, 3, 50 }} },
        .{ .width = .{ .left = 4, .right = 3, .top = 1, .bottom = 2 }, .strips = &.{ .{ 10, 20, 100, 1 }, .{ 10, 68, 100, 2 }, .{ 10, 21, 4, 47 }, .{ 107, 21, 3, 47 } } },
        // Oversized widths clamp to the box instead of crossing over.
        .{ .width = .{ .top = 40, .bottom = 40 }, .strips = &.{ .{ 10, 20, 100, 40 }, .{ 10, 60, 100, 10 } } },
        // Rounded: each active corner owns its quadrant once; straight strips tile between them.
        .{ .width = .{ .left = 4 }, .radius = 8, .strips = &.{.{ 10, 28, 4, 34 }} },
        .{ .width = .{ .left = 1, .right = 1, .top = 1, .bottom = 3 }, .radius = 8, .rings = 4, .strips = &.{ .{ 18, 20, 84, 1 }, .{ 18, 67, 84, 3 }, .{ 10, 28, 1, 34 }, .{ 109, 28, 1, 34 } } },
    }) |case| {
        var r = cpuTestRenderer(std.testing.allocator);
        defer deinitCpuTestRenderer(&r);
        r.walkClayCommands(&.{borderCommand(case.width, case.radius)});
        r.flushBatches();
        const items = r.rect_instances.items;
        try std.testing.expectEqual(case.rings + case.strips.len, items.len);
        for (items[0..case.rings]) |ring| {
            try std.testing.expect(ring.geometry[3] > 0);
            try std.testing.expectEqual(@as(u8, 0), ring.color_top[3]);
        }
        for (items[case.rings..], case.strips) |inst, want| {
            const m = inst.geometry[2];
            try std.testing.expectEqual(want, [4]f32{ inst.rect[0] + m, inst.rect[1] + m, inst.geometry[0], inst.geometry[1] });
            try std.testing.expectEqual(@as(u8, 40), inst.color_top[3]);
        }
    }
}

test "ScissorStack clips only the flagged axes and nests 64 deep" {
    const bb = clay.Clay_BoundingBox{ .x = 100, .y = 50, .width = 200, .height = 100 };
    var s = ScissorStack.init();
    try std.testing.expectEqual([4]f32{ 0, 50, 800, 150 }, s.push(bb, .{ .vertical = true }, 800, 600));
    // Nested: the free axis inherits the parent, the clipped one intersects it.
    try std.testing.expectEqual([4]f32{ 100, 50, 300, 150 }, s.push(.{ .x = 100, .y = 0, .width = 200, .height = 10 }, .{ .horizontal = true }, 800, 600));
    try std.testing.expectEqual([4]f32{ 250, 60, 300, 150 }, s.push(.{ .x = 250, .y = 60, .width = 900, .height = 900 }, .{}, 800, 600));
    try std.testing.expectEqual(@as(?[4]f32, .{ 100, 50, 300, 150 }), s.pop());
    _ = s.pop();
    try std.testing.expectEqual(@as(?[4]f32, null), s.pop());

    try std.testing.expectEqual([4]f32{ 100, 0, 300, 600 }, s.push(bb, .{ .horizontal = true }, 800, 600));
    _ = s.pop();
    for ([_]clay.Clay_ClipRenderData{ .{}, .{ .horizontal = true, .vertical = true } }) |both| {
        try std.testing.expectEqual([4]f32{ 100, 50, 300, 150 }, s.push(bb, both, 800, 600));
        _ = s.pop();
    }

    for (0..65) |depth| {
        try std.testing.expectEqual(@as(usize, 0), s.excess);
        _ = s.push(bb, .{}, 800, 600);
        try std.testing.expectEqual(@min(depth + 1, 64), s.depth);
    }
    try std.testing.expectEqual(@as(usize, 1), s.excess);
}

test "scissor overflow and every failed frame allocation fail closed instead of staying retained" {
    var scissor = std.mem.zeroes(clay.Clay_RenderCommand);
    scissor.commandType = clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START;
    scissor.boundingBox = .{ .x = 0, .y = 0, .width = 800, .height = 600 };
    const nested: [65]clay.Clay_RenderCommand = @splat(scissor);
    {
        var r = cpuTestRenderer(std.testing.allocator);
        defer deinitCpuTestRenderer(&r);
        r.walkClayCommands(nested[0..64]);
        try std.testing.expect(!r.frameTruncated() and r.retainedFrameValid());
        r.walkClayCommands(&nested);
        try std.testing.expect(r.frameTruncated() and !r.retainedFrameValid());
    }

    const Pass = struct {
        fn emit(_: *anyopaque, _: *Renderer, _: viewport_mod.LogicalRect, _: u32, _: ?*const anyopaque, _: *const pass_mod.PassFrame) void {}
        fn draw(_: *anyopaque, _: pass_mod.PassRun, _: *const pass_mod.PassFrame) void {}
    };
    var unused: u8 = 0;
    const pass = pass_mod.CustomPass{ .ctx = &unused, .instance_stride = 16, .emit = Pass.emit, .draw = Pass.draw };
    const box = viewport_mod.LogicalRect{ .x = 10, .y = 10, .w = 40, .h = 40 };

    // Fail each allocation in turn; only an index past the last one may report a complete frame.
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var r = cpuTestRenderer(failing.allocator());
        defer deinitCpuTestRenderer(&r);
        r.textures.allocator = std.testing.allocator;
        defer r.textures.entries.deinit();
        var key = "img".*;
        r.textures.entries.allocator = std.testing.allocator;
        try r.textures.entries.put(&key, .{ .key = &key, .tex_id = 7, .width = 4, .height = 4 });
        r.frame_open = true;
        r.queueSdfRect(box, 0, .{});
        r.queueImage(box, .{ .key = &key }, @splat(255), @splat(0));
        r.queuePassInstance(&pass, box, &@as([16]u8, @splat(0)));
        r.flushBatches();
        if (!failing.has_induced_failure) break;
        // Losing only a spatial index entry flushes early without dropping anything.
        const complete = r.rect_instances.items.len == 1 and r.image_instances.items.len == 1 and
            r.pass_bytes.items.len == 16 and r.draw_list.items.len >= 3;
        try std.testing.expectEqual(!complete, r.frameTruncated());
        try std.testing.expectEqual(complete, r.has_retained_frame);
    }
    try std.testing.expect(fail_index >= 6);
}
