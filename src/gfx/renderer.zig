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

const SCISSOR_STACK_MAX: usize = 32;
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
    tex: [IMAGE_SLOTS]gl.GLuint = .{0} ** IMAGE_SLOTS,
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

    fn intersects(a: Bounds, b: Bounds) bool {
        return a.x0 < b.x1 and a.x1 > b.x0 and a.y0 < b.y1 and a.y1 > b.y0;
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
};

const PreparedViewport = struct {
    id: u32,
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

const TILE_NONE: u32 = std.math.maxInt(u32);
const TileNode = struct {
    bounds_idx: u32,
    next: u32,
};

/// 8x8 tile index over the bounds pending in one batch lane (images, custom pass, or text).
/// An empty layer (`extent == null`) answers every query and clear with a single branch, so
/// frames that never use a lane pay nothing for it.
const SpatialLayer = struct {
    bounds: std.ArrayList(Bounds),
    nodes: std.ArrayList(TileNode),
    heads: [64]u32 = .{TILE_NONE} ** 64,
    mask: u64 = 0,
    extent: ?Bounds = null,

    fn init(allocator: std.mem.Allocator) SpatialLayer {
        return .{
            .bounds = std.ArrayList(Bounds).init(allocator),
            .nodes = std.ArrayList(TileNode).init(allocator),
        };
    }

    fn deinit(self: *SpatialLayer) void {
        self.bounds.deinit();
        self.nodes.deinit();
    }

    fn clear(self: *SpatialLayer) void {
        if (self.extent == null) return;
        var mask = self.mask;
        while (mask != 0) {
            const tile: usize = @ctz(mask);
            mask &= mask - 1;
            self.heads[tile] = TILE_NONE;
        }
        self.mask = 0;
        self.bounds.clearRetainingCapacity();
        self.nodes.clearRetainingCapacity();
        self.extent = null;
    }

    /// Returns false when the entry could not be fully indexed (out of memory); the caller must
    /// then flush the batch so a missing entry can never hide an overlap.
    inline fn insert(self: *SpatialLayer, b: Bounds, tile_mask: u64) bool {
        const idx: u32 = @intCast(self.bounds.items.len);
        self.bounds.append(b) catch return false;
        self.extent = if (self.extent) |old| old.merge(b) else b;
        var mask = tile_mask;
        self.mask |= mask;
        while (mask != 0) {
            const tile: usize = @ctz(mask);
            mask &= mask - 1;
            const node_idx: u32 = @intCast(self.nodes.items.len);
            self.nodes.append(.{ .bounds_idx = idx, .next = self.heads[tile] }) catch return false;
            self.heads[tile] = node_idx;
        }
        return true;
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
    inline for (@typeInfo(T).@"struct".fields) |f| {
        @field(locs, f.name) = gl.glGetUniformLocation(prog, f.name.ptr);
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
    uploaded_logical_w: f32 = 0.0,
    uploaded_logical_h: f32 = 0.0,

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
    frame_vbos: [FRAME_RING_SLOTS]gl.GLuint = .{0} ** FRAME_RING_SLOTS,
    frame_vbo_caps: [FRAME_RING_SLOTS]usize = .{0} ** FRAME_RING_SLOTS,
    frame_ring_idx: usize = 0,
    text_vao: gl.GLuint = 0,
    rect_vao: gl.GLuint = 0,
    image_vao: gl.GLuint = 0,

    // Per-frame batch storage, one lane per primitive kind (drawn rects -> images -> pass -> text).
    text_instances: std.ArrayList(text_mod.GlyphInstance),
    text_layer: SpatialLayer,
    text_batch_start: usize = 0,
    rect_instances: std.ArrayList(SdfInstance),
    rect_elem_ids: std.ArrayList(u32),
    dirty_rect_ranges: [8]DrawSpan = undefined,
    dirty_rect_count: usize = 0,
    rect_batch_start: usize = 0,
    image_instances: std.ArrayList(ImageInstance),
    image_groups: std.ArrayList(ImageGroup),
    image_group_batch_start: usize = 0,
    image_layer: SpatialLayer,
    /// `textures.revision_counter` when the retained frame was built; any later upload, removal,
    /// or eviction may have deleted or recycled a GL texture name recorded in `image_groups`.
    image_revision_snapshot: u32 = 0,
    pass_bytes: std.ArrayList(u8),
    pass_batch_pass: ?*const pass_mod.CustomPass = null,
    pass_batch_start: usize = 0,
    pass_batch_count: u32 = 0,
    pass_layer: SpatialLayer,
    draw_list: std.ArrayList(DrawOp),
    prepared_viewports: std.ArrayList(PreparedViewport),
    cached_viewports: std.ArrayList(CachedViewport),
    active_teardowns: std.ArrayList(viewport_mod.ViewportHooks),

    pending_clip: ?[4]i32 = null,
    visible_bounds: Bounds = .{ .x0 = 0, .y0 = 0, .x1 = 1920, .y1 = 1080 },

    // Cached GL state (invalidated after every custom viewport / app callback)
    bound_program: gl.GLuint = 0,
    bound_vao: gl.GLuint = 0,
    /// `GL_TEXTURE_2D` binding per unit: 0 = text atlas / viewport blit, 1..8 = image slots.
    bound_tex: [TEXTURE_UNITS]?gl.GLuint = .{null} ** TEXTURE_UNITS,
    active_unit: usize = 0,
    blend_enabled: bool = false,
    scissor_enabled: bool = false,
    scissor_rect: ?[4]i32 = null,
    main_fbo: gl.GLuint = 0,

    draws: usize = 0,
    text_draws: usize = 0,
    image_draws: usize = 0,
    pass_draws: usize = 0,
    has_dynamic_viewport: bool = false,
    has_dynamic_pass: bool = false,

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
            .fb_w = @max(cfg.fb_width, 1),
            .fb_h = @max(cfg.fb_height, 1),
            .logical_w = @max(cfg.logical_width, 1.0),
            .logical_h = @max(cfg.logical_height, 1.0),
            .text_instances = std.ArrayList(text_mod.GlyphInstance).init(allocator),
            .text_layer = SpatialLayer.init(allocator),
            .rect_instances = std.ArrayList(SdfInstance).init(allocator),
            .rect_elem_ids = std.ArrayList(u32).init(allocator),
            .image_instances = std.ArrayList(ImageInstance).init(allocator),
            .image_groups = std.ArrayList(ImageGroup).init(allocator),
            .image_layer = SpatialLayer.init(allocator),
            .pass_bytes = std.ArrayList(u8).init(allocator),
            .pass_layer = SpatialLayer.init(allocator),
            .draw_list = std.ArrayList(DrawOp).init(allocator),
            .prepared_viewports = std.ArrayList(PreparedViewport).init(allocator),
            .cached_viewports = std.ArrayList(CachedViewport).init(allocator),
            .active_teardowns = std.ArrayList(viewport_mod.ViewportHooks).init(allocator),
            .text_atlas = atlas,
            .owns_atlas = false,
            .textures = textures_mod.TextureCache.init(allocator, cfg.textures, caps),
        };
        errdefer self.deinitEx(true);

        self.prog_sdf_rect = try self.program_cache.link(shaders.SDF_RECT_VERT_SRC, shaders.SDF_RECT_FRAG_SRC);
        self.prog_text = try self.program_cache.link(shaders.TEXT_VERT_SRC, shaders.TEXT_FRAG_SRC);
        self.prog_scrim = try self.program_cache.linkQuad(shaders.SCRIM_FRAG_SRC);
        self.prog_hole = try self.program_cache.linkQuad(shaders.ALPHA_HOLE_FRAG_SRC);
        self.prog_blit = try self.program_cache.linkQuad(shaders.VIEWPORT_BLIT_FRAG_SRC);
        self.prog_image = try self.program_cache.link(shaders.IMAGE_VERT_SRC, shaders.IMAGE_FRAG_SRC);

        self.cacheUniformLocations();
        self.uploadVirtualRes(self.logical_w, self.logical_h);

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
        self.main_fbo = fbo;
    }

    pub fn deinit(self: *Renderer) void {
        self.deinitEx(self.glContextValid());
    }

    pub fn deinitEx(self: *Renderer, gl_valid: bool) void {
        for (self.active_teardowns.items) |hooks| {
            if (hooks.teardown) |td| td(hooks.ctx, gl_valid);
        }
        self.active_teardowns.deinit();

        if (gl_valid) {
            for ([_]gl.GLuint{ self.prog_sdf_rect, self.prog_text, self.prog_scrim, self.prog_hole, self.prog_blit, self.prog_image }) |p| {
                if (p != 0) gl.glDeleteProgram(p);
            }
            if (self.quad_vao != 0) gl.glDeleteVertexArrays(1, &self.quad_vao);
            if (self.quad_vbo != 0) gl.glDeleteBuffers(1, &self.quad_vbo);
            if (self.frame_vbos[0] != 0) gl.glDeleteBuffers(FRAME_RING_SLOTS, &self.frame_vbos);
            if (self.text_vao != 0) gl.glDeleteVertexArrays(1, &self.text_vao);
            if (self.rect_vao != 0) gl.glDeleteVertexArrays(1, &self.rect_vao);
            if (self.image_vao != 0) gl.glDeleteVertexArrays(1, &self.image_vao);
        }
        self.program_cache.deinit(gl_valid);
        self.textures.deinitEx(gl_valid);
        if (self.owns_atlas) {
            if (self.text_atlas) |a| a.deinitEx(gl_valid);
        }
        self.text_instances.deinit();
        self.text_layer.deinit();
        self.rect_instances.deinit();
        self.rect_elem_ids.deinit();
        self.image_instances.deinit();
        self.image_groups.deinit();
        self.image_layer.deinit();
        self.pass_bytes.deinit();
        self.pass_layer.deinit();
        self.draw_list.deinit();
        self.prepared_viewports.deinit();
        self.cached_viewports.deinit();
        self.allocator.destroy(self);
    }

    /// Invalidates all cached GL bindings after a consumer viewport hook runs arbitrary GL calls,
    /// and returns the active texture unit to `GL_TEXTURE0` (the unit texture uploads and the
    /// text atlas use; image draws leave units `1..8` bound but never leave them active).
    pub fn invalidateGlState(self: *Renderer) void {
        self.bound_program = 0;
        self.bound_vao = 0;
        self.bound_tex = .{null} ** TEXTURE_UNITS;
        gl.glActiveTexture(gl.GL_TEXTURE0);
        self.active_unit = 0;
        self.blend_enabled = false;
        self.scissor_enabled = false;
        self.scissor_rect = null;
    }

    fn restoreBaselineGlState(self: *Renderer) void {
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.main_fbo);
        gl.glViewport(0, 0, self.fb_w, self.fb_h);
        gl.glDisable(gl.GL_DEPTH_TEST);
        gl.glDisable(gl.GL_CULL_FACE);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glEnable(gl.GL_BLEND);
        gl.glBlendFuncSeparate(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA);
        self.invalidateGlState();
        self.blend_enabled = true;
    }

    /// Routes a logical canvas pointer/scroll event to the topmost matching `GpuViewport`
    /// with normalized `[0..1, 0..1]` UV coordinates.
    pub fn routeViewportInput(
        self: *const Renderer,
        kind: @TypeOf(@as(viewport_mod.ViewportInput, undefined).kind),
        logical_x: f32,
        logical_y: f32,
        delta: [2]f32,
        button: u8,
        modifiers: u8,
    ) bool {
        var i = self.prepared_viewports.items.len;
        while (i > 0) {
            i -= 1;
            const vp = self.prepared_viewports.items[i];
            if (vp.hooks.on_input) |handler| {
                if (viewport_mod.mapPointerToViewport(vp.ctx.logical, logical_x, logical_y)) |uv| {
                    if (handler(vp.hooks.ctx, .{
                        .kind = kind,
                        .uv = uv,
                        .delta = delta,
                        .button = button,
                        .modifiers = modifiers,
                    })) return true;
                }
            }
        }
        return false;
    }

    pub fn clear(self: *Renderer, clear_color: [4]f32, transparent_clear: bool) void {
        self.draws = 0;
        self.text_draws = 0;
        self.image_draws = 0;
        self.pass_draws = 0;
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.main_fbo);
        gl.glViewport(0, 0, self.fb_w, self.fb_h);
        self.setScissor(false);
        if (transparent_clear) {
            gl.glClearColor(0.0, 0.0, 0.0, 0.0);
        } else {
            gl.glClearColor(clear_color[0], clear_color[1], clear_color[2], clear_color[3]);
        }
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
    }

    /// Full frame execution:
    /// 1. Phase 1: run all `GpuViewport.prepare()` offscreen passes before touching `main_fbo`.
    /// 2. Clear `main_fbo` and build instanced SDF / text / custom draw batches.
    /// 3. Upload single triple-buffered frame VBO and submit in exact Clay paint order.
    pub fn render(self: *Renderer, cmds: clay.Clay_RenderCommandArray, params: RenderFrameParams) void {
        if (self.busy("render")) return;
        self.in_frame = true;
        defer self.in_frame = false;
        self.fb_w = @max(params.fb_w, 1);
        self.fb_h = @max(params.fb_h, 1);
        self.logical_w = @max(params.logical_w, 1.0);
        self.logical_h = @max(params.logical_h, 1.0);
        if (self.logical_w != self.uploaded_logical_w or self.logical_h != self.uploaded_logical_h) {
            self.uploadVirtualRes(self.logical_w, self.logical_h);
        }

        self.frame_ring_idx = (self.frame_ring_idx + 1) % FRAME_RING_SLOTS;
        self.text_instances.clearRetainingCapacity();
        self.text_layer.clear();
        self.rect_instances.clearRetainingCapacity();
        self.rect_elem_ids.clearRetainingCapacity();
        self.dirty_rect_count = 0;
        self.image_instances.clearRetainingCapacity();
        self.image_groups.clearRetainingCapacity();
        self.image_group_batch_start = 0;
        self.image_layer.clear();
        self.pass_bytes.clearRetainingCapacity();
        self.pass_batch_pass = null;
        self.pass_batch_start = 0;
        self.pass_batch_count = 0;
        self.pass_layer.clear();
        self.draw_list.clearRetainingCapacity();
        self.prepared_viewports.clearRetainingCapacity();
        self.text_batch_start = 0;
        self.rect_batch_start = 0;
        self.pending_clip = null;
        self.has_dynamic_viewport = false;
        self.has_dynamic_pass = false;
        self.emit_ran = false;
        self.frame_time_secs = params.time_secs;
        self.frame_dt_secs = params.dt_secs;
        self.frame_index = params.frame_index;
        self.frame_dpr = params.dpr;
        self.visible_bounds = .{ .x0 = 0, .y0 = 0, .x1 = self.logical_w, .y1 = self.logical_h };
        self.textures.nextFrame();

        const len: usize = @intCast(@max(0, @min(cmds.length, cmds.capacity)));
        const list: []const clay.Clay_RenderCommand = if (cmds.internalArray != null) cmds.internalArray[0..len] else &.{};

        // Phase 1: Execute custom GpuViewport offscreen passes before clearing main_fbo.
        _ = self.prepareViewports(list, params);

        // Phase 2: Clear main_fbo and accumulate paint-order commands.
        self.restoreBaselineGlState();
        self.clear(params.clear_color, params.transparent_clear);
        self.setBlend(true);

        var scissor_stack: [SCISSOR_STACK_MAX][4]f32 = undefined;
        var scissor_depth: usize = 0;
        var scissor_excess: usize = 0;
        var next_vp_idx: usize = 0;

        // Snapshot texture revision before the command walk so any in-emit replacement/eviction
        // invalidates retained replay rather than risking a deleted GL texture name.
        self.image_revision_snapshot = self.textures.revision_counter;
        // New command kinds are handled out of line (`queueClayImage`, `emitPass`) so this loop
        // stays as tight for rect/text-only UIs as it was before images and passes existed.
        self.frame_open = true;
        for (list) |*cmd| {
            const bb = cmd.boundingBox;
            switch (cmd.commandType) {
                clay.CLAY_RENDER_COMMAND_TYPE_RECTANGLE => {
                    const rd = cmd.renderData.rectangle;
                    const col = clayColorU8(rd.backgroundColor);
                    if (col[3] > 0) {
                        self.drawSdfRect(bb, cmd.id, .{
                            .col_top = col,
                            .col_bot = col,
                            .radii = .{ rd.cornerRadius.topLeft, rd.cornerRadius.topRight, rd.cornerRadius.bottomRight, rd.cornerRadius.bottomLeft },
                        });
                    }
                },
                clay.CLAY_RENDER_COMMAND_TYPE_BORDER => {
                    const bd = cmd.renderData.border;
                    const bw: f32 = @floatFromInt(@max(bd.width.left, @max(bd.width.top, @max(bd.width.right, bd.width.bottom))));
                    const col = clayColorU8(bd.color);
                    if (bw > 0.0 and col[3] > 0) {
                        self.drawSdfRect(bb, 0, .{
                            .border_col = col,
                            .border_w = bw,
                            .radii = .{ bd.cornerRadius.topLeft, bd.cornerRadius.topRight, bd.cornerRadius.bottomRight, bd.cornerRadius.bottomLeft },
                        });
                    }
                },
                clay.CLAY_RENDER_COMMAND_TYPE_TEXT => {
                    const td = cmd.renderData.text;
                    const slen: usize = if (td.stringContents.length > 0) @intCast(td.stringContents.length) else 0;
                    if (slen > 0 and td.stringContents.chars != null) {
                        // When Clay has an explicit lineHeight > 0, Clay already offsets bb.y by
                        // (lineHeight - naturalLineHeight)/2; pass naturalLineHeight to avoid double-centering.
                        const effective_box_h: f32 = if (td.lineHeight > 0) blk: {
                            break :blk if (self.text_atlas) |a| a.naturalLineHeight(td.fontId, td.fontSize) else bb.height;
                        } else bb.height;
                        self.drawText(
                            td.stringContents.chars[0..slen],
                            bb.x,
                            bb.y,
                            effective_box_h,
                            td.fontId,
                            td.fontSize,
                            td.letterSpacing,
                            clayColorU8(td.textColor),
                        );
                    }
                },
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START => {
                    var r = [4]f32{ bb.x, bb.y, bb.x + bb.width, bb.y + bb.height };
                    if (scissor_depth > 0) {
                        const top = scissor_stack[scissor_depth - 1];
                        r = .{ @max(r[0], top[0]), @max(r[1], top[1]), @min(r[2], top[2]), @min(r[3], top[3]) };
                    }
                    if (scissor_depth < scissor_stack.len) {
                        scissor_stack[scissor_depth] = r;
                        scissor_depth += 1;
                    } else {
                        scissor_excess += 1;
                    }
                    self.queueScissor(r);
                },
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END => {
                    if (scissor_excess > 0) {
                        scissor_excess -= 1;
                        if (scissor_depth > 0) self.queueScissor(scissor_stack[scissor_depth - 1]);
                        continue;
                    }
                    if (scissor_depth > 0) scissor_depth -= 1;
                    if (scissor_depth > 0) {
                        self.queueScissor(scissor_stack[scissor_depth - 1]);
                    } else {
                        self.queueClip(null);
                    }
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
        self.flushBatches();
        self.frame_open = false;
        // `emit` may have uploaded textures or otherwise touched GL state behind the binding cache.
        if (self.emit_ran) self.restoreBaselineGlState();
        self.submitFrame(true);
        self.setScissor(false);
    }

    /// Replays retained GPU geometry and paint list with zero layout or VBO re-upload.
    /// `CustomPass.emit` does not rerun; `CustomPass.draw` reruns with the same `PassRun` and
    /// `frame.replay == true`. Check `retainedFrameValid()` first: if textures changed since the
    /// frame was built, its image draws are skipped rather than sampling a stale GL texture name.
    pub fn replayStable(self: *Renderer, clear_color: [4]f32) void {
        if (self.busy("replayStable")) return;
        self.in_frame = true;
        defer self.in_frame = false;
        // Texture uploads between frames rebind unit 0 behind the binding cache.
        self.invalidateGlState();
        self.clear(clear_color, false);
        self.setBlend(true);
        self.submitFrame(false);
        self.setScissor(false);
    }

    /// True when the retained frame contains content that must be rebuilt every frame
    /// (a `.dynamic` `GpuViewport` or a `.dynamic` `CustomPass`).
    pub fn hasDynamicContent(self: *const Renderer) bool {
        return self.has_dynamic_viewport or self.has_dynamic_pass;
    }

    /// True when `replayStable()` / `replayPatched()` would reproduce the last `render()`.
    /// False when the frame has dynamic content, or when it draws images and the texture cache
    /// has changed since (any upload, removal, or eviction): call `render()` again instead.
    pub fn retainedFrameValid(self: *const Renderer) bool {
        if (self.in_frame or self.hasDynamicContent()) return false;
        return !self.imagesStale();
    }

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

    fn passFrame(self: *Renderer, clip: ?[4]i32, replay: bool) pass_mod.PassFrame {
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
            .replay = replay,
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
        if (!self.frameOpen("queueText")) return;
        if (str.len == 0) return;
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
        const b = Bounds{ .x0 = bounds.x, .y0 = bounds.y, .x1 = bounds.x + bounds.w, .y1 = bounds.y + bounds.h };
        if (self.isClipped(b)) return;
        if (pass.retention == .dynamic) self.has_dynamic_pass = true;

        // One pass pointer per batch; text already pending under this instance must draw first.
        if (self.pass_batch_pass) |active| {
            if (active != pass) self.flushBatches();
        }
        if (self.overlapsLayer(&self.text_layer, b)) self.flushBatches();

        self.pass_bytes.appendSlice(instance) catch return;
        self.pass_batch_pass = pass;
        self.pass_batch_count += @intCast(instance.len / stride);
        if (!self.pass_layer.insert(b, self.boundsTileMask(b))) self.flushBatches();
    }

    /// Returns the retained `SdfInstance` slot index for a Clay element ID from the last `render()`.
    pub fn findRectSlot(self: *const Renderer, elem_id: u32) ?usize {
        if (elem_id == 0) return null;
        for (self.rect_elem_ids.items, 0..) |id, idx| {
            if (id == elem_id) return idx;
        }
        return null;
    }

    fn markRectDirty(self: *Renderer, slot: usize) void {
        if (self.dirty_rect_count < self.dirty_rect_ranges.len) {
            // Coalesce with last range if adjacent or overlapping.
            if (self.dirty_rect_count > 0) {
                const last = &self.dirty_rect_ranges[self.dirty_rect_count - 1];
                if (slot >= last.first and slot <= last.end) {
                    if (slot == last.end) last.end = slot + 1;
                    return;
                }
            }
            self.dirty_rect_ranges[self.dirty_rect_count] = .{ .first = slot, .end = slot + 1 };
            self.dirty_rect_count += 1;
        } else {
            var lo = slot;
            var hi = slot + 1;
            for (self.dirty_rect_ranges[0..self.dirty_rect_count]) |r| {
                lo = @min(lo, r.first);
                hi = @max(hi, r.end);
            }
            self.dirty_rect_ranges[0] = .{ .first = lo, .end = hi };
            self.dirty_rect_count = 1;
        }
    }

    /// Updates a retained SDF rect's fill color in-place for O(dirty) `replayPatched()` uploads.
    pub fn patchRectColor(self: *Renderer, slot: usize, fill_top: [4]u8, fill_bottom: [4]u8) void {
        if (slot >= self.rect_instances.items.len) return;
        const inst = &self.rect_instances.items[slot];
        if (std.mem.eql(u8, &inst.color_top, &fill_top) and std.mem.eql(u8, &inst.color_bottom, &fill_bottom)) return;
        inst.color_top = fill_top;
        inst.color_bottom = fill_bottom;
        self.markRectDirty(slot);
    }

    /// Updates a retained SDF rect's progress/meter fill fraction and accent color in-place.
    pub fn patchRectFillFraction(self: *Renderer, slot: usize, fill_frac: f32, accent: [4]u8) void {
        if (slot >= self.rect_instances.items.len) return;
        const inst = &self.rect_instances.items[slot];
        inst.params[1] = fill_frac;
        inst.fill_accent = accent;
        self.markRectDirty(slot);
    }

    /// Uploads only dirty patched `SdfInstance` ranges via `glBufferSubData` and replays the
    /// retained GPU draw list without running Clay layout or rebuilding/orphaning the frame VBO.
    pub fn replayPatched(self: *Renderer, clear_color: [4]f32) void {
        if (self.busy("replayPatched")) return;
        self.in_frame = true;
        defer self.in_frame = false;
        self.invalidateGlState();
        if (self.dirty_rect_count > 0 and self.rect_instances.items.len > 0) {
            const vbo_slot = self.frame_ring_idx;
            const rect_base = std.mem.sliceAsBytes(self.text_instances.items).len;
            const stride = @sizeOf(SdfInstance);
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.frame_vbos[vbo_slot]);
            for (self.dirty_rect_ranges[0..self.dirty_rect_count]) |r| {
                const slice = std.mem.sliceAsBytes(self.rect_instances.items[r.first..r.end]);
                gl.glBufferSubData(gl.GL_ARRAY_BUFFER, @intCast(rect_base + r.first * stride), @intCast(slice.len), slice.ptr);
            }
            self.dirty_rect_count = 0;
        }
        self.clear(clear_color, false);
        self.setBlend(true);
        self.submitFrame(false);
        self.setScissor(false);
    }

    fn lookupCachedViewport(self: *Renderer, id: u32) ?*CachedViewport {
        for (self.cached_viewports.items) |*entry| {
            if (entry.id == id) return entry;
        }
        return null;
    }

    fn invalidateCachedViewport(self: *Renderer, id: u32) void {
        for (self.cached_viewports.items, 0..) |entry, idx| {
            if (entry.id == id) {
                _ = self.cached_viewports.swapRemove(idx);
                return;
            }
        }
    }

    fn prepareViewports(self: *Renderer, list: []const clay.Clay_RenderCommand, params: RenderFrameParams) bool {
        var scissor_stack: [SCISSOR_STACK_MAX][4]f32 = undefined;
        var scissor_depth: usize = 0;
        var any_prepared = false;

        for (list) |*cmd| {
            const bb = cmd.boundingBox;
            switch (cmd.commandType) {
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START => {
                    var r = [4]f32{ bb.x, bb.y, bb.x + bb.width, bb.y + bb.height };
                    if (scissor_depth > 0) {
                        const top = scissor_stack[scissor_depth - 1];
                        r = .{ @max(r[0], top[0]), @max(r[1], top[1]), @min(r[2], top[2]), @min(r[3], top[3]) };
                    }
                    if (scissor_depth < scissor_stack.len) {
                        scissor_stack[scissor_depth] = r;
                        scissor_depth += 1;
                    }
                },
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END => {
                    if (scissor_depth > 0) scissor_depth -= 1;
                },
                clay.CLAY_RENDER_COMMAND_TYPE_CUSTOM => {
                    const raw_ptr = cmd.renderData.custom.customData orelse continue;
                    const elem: *const custom.CustomElement = @ptrCast(@alignCast(raw_ptr));
                    if (elem.kind != .gpu_viewport) continue;

                    const gv = elem.payload.gpu_viewport;
                    if (gv.retention == .dynamic) self.has_dynamic_viewport = true;
                    self.registerTeardown(gv.hooks);

                    const phys = self.logicalToPixelRect(.{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height });
                    const clip_px: ?viewport_mod.PixelRect = if (scissor_depth > 0) blk: {
                        const r = scissor_stack[scissor_depth - 1];
                        break :blk self.logicalToPixelRect(.{ .x = r[0], .y = r[1], .w = @max(0.0, r[2] - r[0]), .h = @max(0.0, r[3] - r[1]) });
                    } else null;

                    const vp_ctx = viewport_mod.ViewportContext{
                        .logical = .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height },
                        .physical = phys,
                        .clip = clip_px,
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

                    const result: viewport_mod.CompositeResult = switch (gv.retention) {
                        .keyed => |key| blk: {
                            if (self.lookupCachedViewport(gv.id)) |cached| {
                                if (cached.key == key and
                                    cached.hooks_ctx == gv.hooks.ctx and
                                    cached.gl_generation == self.gl_generation and
                                    std.meta.eql(cached.physical, phys) and
                                    std.meta.eql(cached.clip, clip_px) and
                                    cached.result == .texture)
                                {
                                    break :blk cached.result;
                                }
                            }
                            const fresh = gv.hooks.prepare(gv.hooks.ctx, vp_ctx);
                            self.restoreBaselineGlState();
                            any_prepared = true;
                            if (fresh == .texture) {
                                if (self.lookupCachedViewport(gv.id)) |cached| {
                                    cached.* = .{
                                        .id = gv.id,
                                        .key = key,
                                        .hooks_ctx = gv.hooks.ctx,
                                        .physical = phys,
                                        .clip = clip_px,
                                        .gl_generation = self.gl_generation,
                                        .result = fresh,
                                    };
                                } else {
                                    self.cached_viewports.append(.{
                                        .id = gv.id,
                                        .key = key,
                                        .hooks_ctx = gv.hooks.ctx,
                                        .physical = phys,
                                        .clip = clip_px,
                                        .gl_generation = self.gl_generation,
                                        .result = fresh,
                                    }) catch {};
                                }
                            } else {
                                self.invalidateCachedViewport(gv.id);
                            }
                            break :blk fresh;
                        },
                        .dynamic => blk: {
                            self.invalidateCachedViewport(gv.id);
                            const fresh = gv.hooks.prepare(gv.hooks.ctx, vp_ctx);
                            self.restoreBaselineGlState();
                            any_prepared = true;
                            break :blk fresh;
                        },
                    };

                    if (params.semantics) |sem| {
                        if (gv.hooks.describe) |desc_fn| {
                            var writer = semantics_mod.SemanticWriter{
                                .tree = sem,
                                .clip_bounds = .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height },
                            };
                            desc_fn(gv.hooks.ctx, vp_ctx, &writer);
                        }
                    }

                    self.prepared_viewports.append(.{
                        .id = gv.id,
                        .hooks = gv.hooks,
                        .ctx = vp_ctx,
                        .result = result,
                    }) catch {};
                },
                else => {},
            }
        }
        return any_prepared;
    }

    fn registerTeardown(self: *Renderer, hooks: viewport_mod.ViewportHooks) void {
        if (hooks.teardown == null) return;
        for (self.active_teardowns.items) |existing| {
            if (existing.ctx == hooks.ctx and existing.teardown == hooks.teardown) return;
        }
        self.active_teardowns.append(hooks) catch {};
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

    fn queueCustom(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, elem: *const custom.CustomElement, next_vp_idx: *usize) void {
        switch (elem.kind) {
            .sdf_rect => self.drawSdfRect(bb, elem_id, sdfStyleFromCustom(elem.payload.sdf_rect)),
            .scrim => self.queueDraw(.{ .scrim = .{ .box = .{ bb.x, bb.y, bb.width, bb.height }, .sg = elem.payload.scrim } }),
            .alpha_hole => if (elem.payload.alpha_hole.active) self.queueDraw(.{ .hole = .{ bb.x, bb.y, bb.width, bb.height } }),
            .gpu_viewport => {
                const idx = next_vp_idx.*;
                next_vp_idx.* += 1;
                if (idx < self.prepared_viewports.items.len) {
                    self.queueDraw(.{ .viewport_idx = idx });
                }
            },
            .app_custom => self.queueDraw(.{ .app_custom = .{
                .box = .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height },
                .cb = elem.payload.app_custom,
            } }),
            .pass => self.emitPass(bb, elem_id, elem.payload.pass),
        }
    }

    noinline fn emitPass(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, ref: custom.CustomPassRef) void {
        if (ref.pass.retention == .dynamic) self.has_dynamic_pass = true;
        const frame = self.passFrame(self.pending_clip, false);
        ref.pass.emit(ref.pass.ctx, self, .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height }, elem_id, ref.data, &frame);
        self.emit_ran = true;
    }

    noinline fn queueClayImage(self: *Renderer, cmd: *const clay.Clay_RenderCommand) void {
        const idata = cmd.renderData.image;
        const raw_ptr = idata.imageData orelse return;
        const image: *const custom.Image = @ptrCast(@alignCast(raw_ptr));
        const bb = cmd.boundingBox;
        const bg = idata.backgroundColor;
        // Clay's default tint is 0,0,0,0, which it documents as "untinted".
        const untinted = bg.r == 0 and bg.g == 0 and bg.b == 0 and bg.a == 0;
        self.drawImage(
            .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height },
            image.*,
            if (untinted) .{ 255, 255, 255, 255 } else clayColorU8(bg),
            .{ idata.cornerRadius.topLeft, idata.cornerRadius.topRight, idata.cornerRadius.bottomRight, idata.cornerRadius.bottomLeft },
        );
    }

    fn queueScissor(self: *Renderer, r: [4]f32) void {
        const px = self.logicalToPixelRect(.{ .x = r[0], .y = r[1], .w = @max(0.0, r[2] - r[0]), .h = @max(0.0, r[3] - r[1]) });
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
        self.draw_list.append(op) catch {};
    }

    fn drawSdfRect(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, s: SdfStyle) void {
        const margin: f32 = if (s.glow_str > 0.001) @max(s.glow_spread, 4.0) else 1.5;
        const rect = [4]f32{ bb.x - margin, bb.y - margin, bb.width + margin * 2.0, bb.height + margin * 2.0 };
        const bounds = Bounds.fromRect(rect);
        if (self.isClipped(bounds)) return;

        const is_hollow_border = s.col_top[3] == 0 and
            s.col_bot[3] == 0 and
            s.glow_str <= 0.001 and
            s.fill_frac <= 0.001 and
            s.border_w > 0.0;

        // Rects are the first lane: anything pending in a later lane under this rect draws first.
        if (is_hollow_border) {
            if (self.borderOverlapsText(bb, margin, s.border_w, s.radii, bounds)) self.flushBatches();
        } else {
            if (self.overlapsLayer(&self.text_layer, bounds)) self.flushBatches();
        }
        // Rect/text-only UIs never populate these lanes: one combined branch, no call.
        if (self.image_layer.extent != null or self.pass_layer.extent != null) {
            if (self.overlapsLayer(&self.image_layer, bounds) or self.overlapsLayer(&self.pass_layer, bounds)) self.flushBatches();
        }

        self.rect_instances.append(.{
            .rect = rect,
            .geometry = .{ bb.width, bb.height, margin, s.border_w },
            .radii = s.radii,
            .color_top = s.col_top,
            .color_bottom = s.col_bot,
            .border_color = s.border_col,
            .glow = .{ s.glow_col[0], s.glow_col[1], s.glow_col[2], s.glow_str },
            .params = .{ s.glow_spread, s.fill_frac },
            .fill_accent = s.fill_accent,
        }) catch return;
        self.rect_elem_ids.append(elem_id) catch {
            _ = self.rect_instances.pop();
        };
    }

    fn drawText(
        self: *Renderer,
        str: []const u8,
        x: f32,
        y: f32,
        box_h: f32,
        font_id: u16,
        font_size: u16,
        letter_spacing: u16,
        color: [4]u8,
    ) void {
        const atlas = self.text_atlas orelse return;
        const vis = self.visible_bounds;
        if (vis.x0 >= vis.x1 or vis.y0 >= vis.y1) return;
        // Fast conservative vertical cull before shaping glyphs
        if (y + box_h + 16.0 < vis.y0 or y - 16.0 > vis.y1 or x > vis.x1 + 16.0) return;

        const first = self.text_instances.items.len;
        const raw_ink = atlas.appendGlyphInstancesBounded(&self.text_instances, str, x, y, box_h, font_id, font_size, letter_spacing, color) orelse return;
        const ink = Bounds{ .x0 = raw_ink.x0, .y0 = raw_ink.y0, .x1 = raw_ink.x1, .y1 = raw_ink.y1 };
        if (self.isClipped(ink)) {
            self.text_instances.shrinkRetainingCapacity(first);
            return;
        }
        if (!self.text_layer.insert(ink, self.boundsTileMask(ink))) self.flushBatches();
    }

    fn drawImage(self: *Renderer, box: viewport_mod.LogicalRect, image: custom.Image, tint: [4]u8, radii: [4]f32) void {
        if (box.w <= 0.0 or box.h <= 0.0 or tint[3] == 0) return;
        const bounds = Bounds{ .x0 = box.x, .y0 = box.y, .x1 = box.x + box.w, .y1 = box.y + box.h };
        if (self.isClipped(bounds)) return;
        // Resolving by key every frame keeps the entry's LRU stamp fresh and never trusts a raw
        // GL name across frames.
        const tex = self.textures.lookup(image.key) orelse return;

        // Images are the second lane: pending pass instances or text under this image draw first.
        if (self.overlapsLayer(&self.pass_layer, bounds) or self.overlapsLayer(&self.text_layer, bounds)) {
            self.flushBatches();
        }

        const inst_idx: u32 = @intCast(self.image_instances.items.len);
        var slot: ?u8 = null;
        if (self.image_groups.items.len > self.image_group_batch_start) {
            const open = &self.image_groups.items[self.image_groups.items.len - 1];
            for (open.tex[0..open.tex_count], 0..) |t, i| {
                if (t == tex.tex_id) {
                    slot = @intCast(i);
                    break;
                }
            }
            if (slot == null and open.tex_count < IMAGE_SLOTS) {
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
            self.image_groups.append(group) catch return;
            slot = 0;
        }

        self.image_instances.append(.{
            .rect = .{ box.x, box.y, box.w, box.h },
            .uv = image.uv,
            .radii = radii,
            .tint = tint,
            .aux = .{ slot.?, if (image.premultiplied) 255 else 0, 0, 0 },
        }) catch return;
        self.image_groups.items[self.image_groups.items.len - 1].end = inst_idx + 1;
        if (!self.image_layer.insert(bounds, self.boundsTileMask(bounds))) self.flushBatches();
    }

    fn boundsTileMask(self: *const Renderer, bounds: Bounds) u64 {
        const inv_w = 8.0 / self.logical_w;
        const inv_h = 8.0 / self.logical_h;
        const x0: u3 = @intFromFloat(std.math.clamp(@floor(bounds.x0 * inv_w), 0.0, 7.0));
        const x1: u3 = @intFromFloat(std.math.clamp(@floor(bounds.x1 * inv_w), 0.0, 7.0));
        const y0: u3 = @intFromFloat(std.math.clamp(@floor(bounds.y0 * inv_h), 0.0, 7.0));
        const y1: u3 = @intFromFloat(std.math.clamp(@floor(bounds.y1 * inv_h), 0.0, 7.0));
        const row_bits: u8 = (@as(u8, 0xFF) >> @intCast(7 - (x1 - x0))) << x0;
        var mask: u64 = 0;
        var ty: usize = y0;
        while (ty <= y1) : (ty += 1) {
            mask |= @as(u64, row_bits) << @intCast(ty * 8);
        }
        return mask;
    }

    fn isClipped(self: *const Renderer, bounds: Bounds) bool {
        const vis = self.visible_bounds;
        return vis.x0 >= vis.x1 or vis.y0 >= vis.y1 or !vis.intersects(bounds);
    }

    /// True when `bounds` intersects any primitive pending in `layer` for the open batch.
    /// An unused lane (`extent == null`) is rejected by the first branch. Inlined so each caller
    /// gets a query specialised to its layer (this is the hottest loop of dense rect/text UIs).
    inline fn overlapsLayer(self: *const Renderer, layer: *const SpatialLayer, bounds: Bounds) bool {
        const extent = layer.extent orelse return false;
        if (!bounds.intersects(extent)) return false;
        var mask = self.boundsTileMask(bounds) & layer.mask;
        if (mask == 0) return false;
        const items = layer.bounds.items;
        const nodes = layer.nodes.items;
        while (mask != 0) {
            const tile: usize = @ctz(mask);
            mask &= mask - 1;
            var cur = layer.heads[tile];
            while (cur != TILE_NONE) {
                const node = nodes[cur];
                if (bounds.intersects(items[node.bounds_idx])) return true;
                cur = node.next;
            }
        }
        return false;
    }

    fn borderTouchesInk(bb: clay.Clay_BoundingBox, margin: f32, border_w: f32, radii: [4]f32, outer: Bounds, ink: Bounds) bool {
        if (!outer.intersects(ink)) return false;
        const inset = border_w + margin;
        if (ink.x0 < bb.x + inset or
            ink.y0 < bb.y + inset or
            ink.x1 > bb.x + bb.width - inset or
            ink.y1 > bb.y + bb.height - inset)
        {
            return true;
        }
        if (radii[0] > inset and ink.x0 < bb.x + radii[0] and ink.y0 < bb.y + radii[0]) return true;
        if (radii[1] > inset and ink.x1 > bb.x + bb.width - radii[1] and ink.y0 < bb.y + radii[1]) return true;
        if (radii[2] > inset and ink.x1 > bb.x + bb.width - radii[2] and ink.y1 > bb.y + bb.height - radii[2]) return true;
        if (radii[3] > inset and ink.x0 < bb.x + radii[3] and ink.y1 > bb.y + bb.height - radii[3]) return true;
        return false;
    }

    fn borderOverlapsText(self: *const Renderer, bb: clay.Clay_BoundingBox, margin: f32, border_w: f32, radii: [4]f32, outer: Bounds) bool {
        const layer = &self.text_layer;
        const extent = layer.extent orelse return false;
        if (!outer.intersects(extent)) return false;
        var mask = self.boundsTileMask(outer) & layer.mask;
        if (mask == 0) return false;
        const items = layer.bounds.items;
        const nodes = layer.nodes.items;
        while (mask != 0) {
            const tile: usize = @ctz(mask);
            mask &= mask - 1;
            var cur = layer.heads[tile];
            while (cur != TILE_NONE) {
                const node = nodes[cur];
                if (borderTouchesInk(bb, margin, border_w, radii, outer, items[node.bounds_idx])) return true;
                cur = node.next;
            }
        }
        return false;
    }

    /// Closes the open batch, emitting its lanes in draw order: rects, images, custom pass, text.
    fn flushBatches(self: *Renderer) void {
        const rect_end = self.rect_instances.items.len;
        if (self.rect_batch_start != rect_end) {
            self.draw_list.append(.{ .rects = .{ .first = self.rect_batch_start, .end = rect_end } }) catch {};
            self.rect_batch_start = rect_end;
        }
        const group_end = self.image_groups.items.len;
        if (self.image_group_batch_start != group_end) {
            for (self.image_group_batch_start..group_end) |gi| {
                self.draw_list.append(.{ .images = @intCast(gi) }) catch {};
            }
            self.image_group_batch_start = group_end;
            self.image_layer.clear();
        }
        if (self.pass_batch_pass) |pass| {
            self.draw_list.append(.{ .pass = .{
                .pass = pass,
                .byte_first = self.pass_batch_start,
                .count = self.pass_batch_count,
            } }) catch {};
            self.pass_batch_pass = null;
            self.pass_batch_start = self.pass_bytes.items.len;
            self.pass_batch_count = 0;
            self.pass_layer.clear();
        }
        const text_end = self.text_instances.items.len;
        if (self.text_batch_start != text_end) {
            self.draw_list.append(.{ .text = .{ .first = self.text_batch_start, .end = text_end } }) catch {};
            self.text_batch_start = text_end;
        }
        self.text_layer.clear();
    }

    fn submitFrame(self: *Renderer, upload: bool) void {
        const slot = self.frame_ring_idx;
        const text_bytes = std.mem.sliceAsBytes(self.text_instances.items);
        const rect_bytes = std.mem.sliceAsBytes(self.rect_instances.items);
        const image_bytes = std.mem.sliceAsBytes(self.image_instances.items);
        const pass_bytes = self.pass_bytes.items;
        // [glyphs][sdf rects][images][pass bytes]: `rect_base` must stay right after the glyphs
        // because `replayPatched()` derives it from the glyph count alone.
        const rect_base = text_bytes.len;
        const image_base = rect_base + rect_bytes.len;
        const pass_base = std.mem.alignForward(usize, image_base + image_bytes.len, 8);
        const byte_count = if (pass_bytes.len != 0) pass_base + pass_bytes.len else image_base + image_bytes.len;

        if (byte_count != 0) gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.frame_vbos[slot]);
        if (upload and byte_count != 0) {
            const cap = &self.frame_vbo_caps[slot];
            if (byte_count > cap.*) cap.* = std.math.ceilPowerOfTwo(usize, byte_count) catch byte_count;
            gl.glBufferData(gl.GL_ARRAY_BUFFER, @intCast(cap.*), null, gl.GL_STREAM_DRAW);
            const flags = gl.GL_MAP_WRITE_BIT | gl.GL_MAP_UNSYNCHRONIZED_BIT;
            const mapped = gl.glMapBufferRange(gl.GL_ARRAY_BUFFER, 0, @intCast(byte_count), flags);
            var uploaded = false;
            if (mapped) |ptr| {
                const dst: [*]u8 = @ptrCast(ptr);
                if (text_bytes.len != 0) @memcpy(dst[0..rect_base], text_bytes);
                if (rect_bytes.len != 0) @memcpy(dst[rect_base..image_base], rect_bytes);
                if (image_bytes.len != 0) @memcpy(dst[image_base..][0..image_bytes.len], image_bytes);
                if (pass_bytes.len != 0) @memcpy(dst[pass_base..][0..pass_bytes.len], pass_bytes);
                uploaded = gl.glUnmapBuffer(gl.GL_ARRAY_BUFFER) == gl.GL_TRUE;
            }
            if (!uploaded) {
                if (mapped != null) gl.glBufferData(gl.GL_ARRAY_BUFFER, @intCast(cap.*), null, gl.GL_STREAM_DRAW);
                if (text_bytes.len != 0) gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, @intCast(text_bytes.len), text_bytes.ptr);
                if (rect_bytes.len != 0) gl.glBufferSubData(gl.GL_ARRAY_BUFFER, @intCast(rect_base), @intCast(rect_bytes.len), rect_bytes.ptr);
                if (image_bytes.len != 0) gl.glBufferSubData(gl.GL_ARRAY_BUFFER, @intCast(image_base), @intCast(image_bytes.len), image_bytes.ptr);
                if (pass_bytes.len != 0) gl.glBufferSubData(gl.GL_ARRAY_BUFFER, @intCast(pass_base), @intCast(pass_bytes.len), pass_bytes.ptr);
            }
        }

        // A replay after the texture cache changed must not bind names recorded in the retained
        // frame: they may have been deleted or recycled for a different texture.
        const skip_images = !upload and self.imagesStale();

        var active_clip: ?[4]i32 = null;
        for (self.draw_list.items) |op| switch (op) {
            .text => |s| self.submitText(s.first, s.end),
            .rects => |s| self.submitRects(rect_base, s),
            .images => |gi| if (!skip_images) self.submitImages(image_base, self.image_groups.items[gi]),
            .pass => |p| {
                const draw_fn = p.pass.draw orelse continue;
                // VAO 0 keeps consumer attribute setup from landing in one of Kiln's VAOs.
                gl.glBindVertexArray(0);
                const frame = self.passFrame(active_clip, !upload);
                draw_fn(p.pass.ctx, .{
                    .vbo = self.frame_vbos[slot],
                    .byte_offset = pass_base + p.byte_first,
                    .instance_count = p.count,
                }, &frame);
                self.restoreBaselineGlState();
                self.setClip(active_clip);
                gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.frame_vbos[slot]);
                self.draws += 1;
                self.pass_draws += 1;
            },
            .clip => |r| {
                active_clip = r;
                self.setClip(r);
            },
            .scrim => |sc| {
                self.useProgram(self.prog_scrim);
                self.bindVao(self.quad_vao);
                setLoc4f(self.loc_scrim.uRect, sc.box[0], sc.box[1], sc.box[2], sc.box[3]);
                setLoc4f(self.loc_scrim.uColorA, sc.sg.color_top[0], sc.sg.color_top[1], sc.sg.color_top[2], sc.sg.color_top[3]);
                setLoc4f(self.loc_scrim.uColorB, sc.sg.color_bottom[0], sc.sg.color_bottom[1], sc.sg.color_bottom[2], sc.sg.color_bottom[3]);
                setLoc1f(self.loc_scrim.uHorizontal, if (sc.sg.horizontal) 1.0 else 0.0);
                gl.glDrawArrays(gl.GL_TRIANGLES, 0, 6);
                self.draws += 1;
            },
            .hole => |box| {
                self.setBlend(false);
                self.useProgram(self.prog_hole);
                self.bindVao(self.quad_vao);
                setLoc4f(self.loc_hole.uRect, box[0], box[1], box[2], box[3]);
                gl.glDrawArrays(gl.GL_TRIANGLES, 0, 6);
                self.draws += 1;
                self.setBlend(true);
            },
            .viewport_idx => |vp_i| {
                const vp = self.prepared_viewports.items[vp_i];
                switch (vp.result) {
                    .skip => {},
                    .texture => |tex| {
                        if (tex.tex_id == 0) continue;
                        if (tex.premultiplied) {
                            gl.glBlendFuncSeparate(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA);
                        }
                        self.useProgram(self.prog_blit);
                        self.bindVao(self.quad_vao);
                        self.bindTextureUnit(0, tex.tex_id);
                        setLoc4f(self.loc_blit.uRect, vp.ctx.logical.x, vp.ctx.logical.y, vp.ctx.logical.w, vp.ctx.logical.h);
                        setLoc2f(self.loc_blit.uBoxSize, vp.ctx.logical.w, vp.ctx.logical.h);
                        setLoc4f(self.loc_blit.uRadii, tex.corner_radius[0], tex.corner_radius[1], tex.corner_radius[2], tex.corner_radius[3]);
                        setLoc1f(self.loc_blit.uFlipY, if (tex.uv_flip_y) 1.0 else 0.0);
                        setLoc1f(self.loc_blit.uOpacity, tex.opacity);
                        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 6);
                        self.draws += 1;
                        if (tex.premultiplied) {
                            gl.glBlendFuncSeparate(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA);
                        }
                    },
                    .direct_draw => {
                        if (vp.hooks.composite) |comp_fn| {
                            comp_fn(vp.hooks.ctx, vp.ctx);
                            self.restoreBaselineGlState();
                            self.setClip(active_clip);
                            if (byte_count != 0) gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.frame_vbos[slot]);
                            self.draws += 1;
                        }
                    },
                }
            },
            .app_custom => |ac| {
                gl.glBindVertexArray(0);
                ac.cb.draw(ac.cb.ctx, ac.box);
                self.restoreBaselineGlState();
                self.setClip(active_clip);
                if (byte_count != 0) gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.frame_vbos[slot]);
                self.draws += 1;
            },
        };
    }

    fn submitImages(self: *Renderer, byte_base: usize, group: ImageGroup) void {
        if (group.end == group.first) return;
        self.useProgram(self.prog_image);
        self.bindVao(self.image_vao);
        for (group.tex[0..group.tex_count], 1..) |tex, unit| self.bindTextureUnit(unit, tex);
        // Leave unit 0 active so texture uploads and the atlas never land on an image slot.
        self.setActiveUnit(0);
        bindInstanceBuffer(ImageInstance, self.frame_vbos[self.frame_ring_idx], byte_base + @as(usize, group.first) * @sizeOf(ImageInstance), self.caps.separate_vertex_bindings);
        // The image shader writes premultiplied RGBA so straight and premultiplied textures share
        // the draw; Kiln's baseline is straight alpha, so restore it straight after.
        gl.glBlendFuncSeparate(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA);
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(group.end - group.first));
        gl.glBlendFuncSeparate(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA);
        self.draws += 1;
        self.image_draws += 1;
    }

    fn submitRects(self: *Renderer, byte_base: usize, span: DrawSpan) void {
        self.useProgram(self.prog_sdf_rect);
        self.bindVao(self.rect_vao);
        bindInstanceBuffer(SdfInstance, self.frame_vbos[self.frame_ring_idx], byte_base + span.first * @sizeOf(SdfInstance), self.caps.separate_vertex_bindings);
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(span.end - span.first));
        self.draws += 1;
    }

    fn submitText(self: *Renderer, first: usize, end: usize) void {
        const atlas = self.text_atlas orelse return;
        self.useProgram(self.prog_text);
        self.bindVao(self.text_vao);
        self.bindTextureUnit(0, atlas.tex_id);
        bindInstanceBuffer(text_mod.GlyphInstance, self.frame_vbos[self.frame_ring_idx], first * @sizeOf(text_mod.GlyphInstance), self.caps.separate_vertex_bindings);
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(end - first));
        self.draws += 1;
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
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex);
        self.bound_tex[unit] = tex;
    }

    fn setBlend(self: *Renderer, enabled: bool) void {
        if (self.blend_enabled == enabled) return;
        if (enabled) gl.glEnable(gl.GL_BLEND) else gl.glDisable(gl.GL_BLEND);
        self.blend_enabled = enabled;
    }

    fn setScissor(self: *Renderer, enabled: bool) void {
        if (self.scissor_enabled == enabled) return;
        if (enabled) gl.glEnable(gl.GL_SCISSOR_TEST) else gl.glDisable(gl.GL_SCISSOR_TEST);
        self.scissor_enabled = enabled;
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
        setLoc1i(gl.glGetUniformLocation(self.prog_text, "uAtlas"), 0);
        gl.glUseProgram(self.prog_blit);
        setLoc1i(gl.glGetUniformLocation(self.prog_blit, "uTex"), 0);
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

    fn uploadVirtualRes(self: *Renderer, w: f32, h: f32) void {
        for ([_]gl.GLuint{ self.prog_sdf_rect, self.prog_text, self.prog_scrim, self.prog_hole, self.prog_blit, self.prog_image }) |p| {
            gl.glUseProgram(p);
            setLoc2f(gl.glGetUniformLocation(p, "uVirtualRes"), w, h);
        }
        gl.glUseProgram(0);
        self.bound_program = 0;
        self.uploaded_logical_w = w;
        self.uploaded_logical_h = h;
    }
};

fn fieldAttribSpec(comptime FieldType: type) struct { len: gl.GLint, gl_type: gl.GLenum, normalized: gl.GLboolean } {
    const info = @typeInfo(FieldType).array;
    return switch (info.child) {
        f32 => .{ .len = info.len, .gl_type = gl.GL_FLOAT, .normalized = gl.GL_FALSE },
        u8 => .{ .len = info.len, .gl_type = gl.GL_UNSIGNED_BYTE, .normalized = gl.GL_TRUE },
        else => @compileError("unsupported instance attribute field type"),
    };
}

fn initInstanceVao(comptime Instance: type, vao: *gl.GLuint, separate_bindings: bool) void {
    gl.glGenVertexArrays(1, vao);
    gl.glBindVertexArray(vao.*);
    inline for (@typeInfo(Instance).@"struct".fields, 0..) |field, attr| {
        const spec = comptime fieldAttribSpec(field.type);
        gl.glEnableVertexAttribArray(attr);
        if (separate_bindings and @hasDecl(gl, "glVertexAttribFormat")) {
            gl.glVertexAttribFormat(attr, spec.len, spec.gl_type, spec.normalized, @offsetOf(Instance, field.name));
            gl.glVertexAttribBinding(attr, 0);
        } else gl.glVertexAttribDivisor(attr, 1);
    }
    if (separate_bindings and @hasDecl(gl, "glVertexBindingDivisor")) gl.glVertexBindingDivisor(0, 1);
}

fn bindInstanceBuffer(comptime Instance: type, vbo: gl.GLuint, offset: usize, separate_bindings: bool) void {
    const stride = @sizeOf(Instance);
    if (separate_bindings and @hasDecl(gl, "glBindVertexBuffer")) {
        gl.glBindVertexBuffer(0, vbo, @intCast(offset), stride);
    } else {
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo);
        inline for (@typeInfo(Instance).@"struct".fields, 0..) |field, attr| {
            const spec = comptime fieldAttribSpec(field.type);
            gl.glVertexAttribPointer(attr, spec.len, spec.gl_type, spec.normalized, stride, @ptrFromInt(offset + @offsetOf(Instance, field.name)));
        }
    }
}

/// Runtime caller errors are reported in Debug builds and otherwise ignored safely; they never
/// assert, because a misbehaving consumer callback must not take the renderer down.
fn misuse(comptime msg: []const u8) void {
    if (builtin.mode == .Debug) std.log.warn("kiln.gfx.renderer: " ++ msg, .{});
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

fn clayColorU8(c: clay.Clay_Color) [4]u8 {
    return .{
        @intFromFloat(@round(std.math.clamp(c.r, 0.0, 255.0))),
        @intFromFloat(@round(std.math.clamp(c.g, 0.0, 255.0))),
        @intFromFloat(@round(std.math.clamp(c.b, 0.0, 255.0))),
        @intFromFloat(@round(std.math.clamp(c.a, 0.0, 255.0))),
    };
}

fn floatColorU8(c: [4]f32) [4]u8 {
    return .{
        @intFromFloat(@round(std.math.clamp(c[0], 0.0, 1.0) * 255.0)),
        @intFromFloat(@round(std.math.clamp(c[1], 0.0, 1.0) * 255.0)),
        @intFromFloat(@round(std.math.clamp(c[2], 0.0, 1.0) * 255.0)),
        @intFromFloat(@round(std.math.clamp(c[3], 0.0, 1.0) * 255.0)),
    };
}

fn setLoc1i(loc: gl.GLint, v: i32) void {
    if (loc >= 0) gl.glUniform1i(loc, v);
}
fn setLoc1f(loc: gl.GLint, v: f32) void {
    if (loc >= 0) gl.glUniform1f(loc, v);
}
fn setLoc2f(loc: gl.GLint, a: f32, b: f32) void {
    if (loc >= 0) gl.glUniform2f(loc, a, b);
}
fn setLoc4f(loc: gl.GLint, a: f32, b: f32, c: f32, d: f32) void {
    if (loc >= 0) gl.glUniform4f(loc, a, b, c, d);
}
