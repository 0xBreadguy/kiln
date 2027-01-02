//! Unified instanced GLES3 / OpenGL 4.1 Core renderer for Clay render commands,
//! two-phase custom multi-pass GPU viewports (`GpuViewport`), and batchable consumer passes
//! (`CustomPass`).
//!
//! Frame VBO layout: each slot in the triple-buffered `frame_vbos` ring holds four lanes
//! (`glyphs`, `sdf rects`, `images`, `custom pass bytes`). On Linux/Android/Windows each lane floats
//! inside its own aligned region backed by a CPU shadow copy so unchanged frames upload zero bytes
//! and changed frames upload only dirty spans; on macOS, changed frames orphan and unsynchronized-map
//! the VBO directly to avoid GL-on-Metal stalls. `CustomPass` callbacks must always read `PassRun.byte_offset`.
//!
//! Batching: primitives accumulate in four lanes that are drawn in a fixed order per batch,
//! `rects -> images -> custom pass -> text`. A primitive may join the open batch unless it
//! overlaps a pending primitive in a later lane (which Clay painted earlier but the batch would
//! draw later); in that case the batch is flushed first so paint order is preserved.
//!
//! Clips and groups: instances of the built-in lanes—and opt-in `CustomPass`es with `use_gpu_clip = true`—
//! carry a clip id and a group id into two uniform blocks (`frame_tables.zig`), so a Clay scissor costs
//! no draw call and moving a group uploads no instances. Lanes of different groups do not share a batch
//! where paint order could change once one of them moves. The hardware scissor still applies to default
//! `CustomPass`es (`use_gpu_clip = false`), `GpuViewport`, `AppCustomDraw`, clips past the GPU table,
//! and clips that cut through the rounded corner of an ancestor.
const std = @import("std");
const builtin = @import("builtin");
const gl_mod = @import("gl.zig");
const gl = gl_mod.c;
const shaders = @import("shaders.zig");
const textures_mod = @import("textures.zig");
const viewport_mod = @import("viewport.zig");
const pass_mod = @import("pass.zig");
pub const frame_tables = @import("frame_tables.zig");
pub const paint_contract = @import("../headless/paint_contract.zig");
const text_mod = @import("../text/atlas.zig");
const clay_mod = @import("../layout/clay.zig");
const clay = clay_mod.c;
const custom = @import("../layout/custom.zig");
const semantics_mod = @import("../layout/semantics.zig");
const host_mod = @import("../host/host.zig");

/// Matches Clay's scroll container cap, the deepest nesting its own clip elements can produce.
const SCISSOR_STACK_MAX: usize = 64;
const FRAME_RING_SLOTS: usize = 3;
/// Uniform buffer ring depth for clip/group tables so back-to-back updates never stall on
/// drivers that sync `glBufferSubData` against in-flight GPU frames (notably macOS GL-on-Metal).
const UBO_RING_SLOTS: usize = 8;
/// Textures per instanced image draw (GL units `1..8`); unit 0 belongs to the text atlas.
const IMAGE_SLOTS: usize = shaders.IMAGE_TEXTURE_SLOTS;
const TEXTURE_UNITS: usize = 1 + IMAGE_SLOTS;
const GROUP_STACK_MAX: usize = 32;
const TABLE_BYTES = frame_tables.MAX_GPU_CLIPS * @sizeOf(frame_tables.ClipEntry);

comptime {
    // `uClipData[512]` / `uGroupData[512]` in `shaders.zig`.
    if (TABLE_BYTES != 512 * 16 or @sizeOf(frame_tables.FrameGroupTable) < TABLE_BYTES or
        frame_tables.MAX_GPU_GROUPS != frame_tables.MAX_GPU_CLIPS) @compileError("uniform block size mismatch");
}

/// Compact SDF rect instance (88 bytes vs 136 bytes): 8-bit normalized RGBA colors
/// unpack directly into `vec4` attributes on GLES 3.0 and Desktop OpenGL 4.1 Core.
const SdfInstance = extern struct {
    rect: [4]f32,
    geometry: [4]f32,
    radii_q: [4]u16, // tl, tr, br, bl in quarter px
    color_top: [4]u8,
    color_bottom: [4]u8,
    border_color: [4]u8,
    /// Glow RGB + strength, each divided by its `flags` scale so values above 1.0 survive.
    glow: [4]u8,
    glow_offset: [2]f32,
    params: [2]f32, // glow spread, fill fraction
    fill_accent: [4]u8,
    flags: [4]u8, // `SdfMode`, glow strength scale, glow color scale, unused
    meta: [4]u8 = @splat(0), // owner_lo, owner_hi, clip_id, group_id
    reserved: [4]u8 = @splat(0),
};

/// `SdfInstance.flags[0]`: what the shared rect shader evaluates for the instance.
const SdfMode = enum(u8) { rect = 0, scrim_vertical = 1, scrim_horizontal = 2 };

comptime {
    // 88 bytes is a deliberate budget (dense UIs upload thousands of these per frame) and
    // `replayPatched()` addresses the frame VBO by this stride: materials belong in a `CustomPass`.
    if (@sizeOf(SdfInstance) != 88) @compileError("SdfInstance must stay exactly 88 bytes");
}

/// Instanced image payload (56 bytes): one textured, tinted, optionally rounded quad.
const ImageInstance = extern struct {
    rect: [4]f32, // x, y, w, h in logical coordinates
    uv: [4]f32, // u0, v0, u1, v1
    radii_q: [4]u16, // tl, tr, br, bl in quarter px
    tint: [4]u8, // straight-alpha RGBA8
    aux: [4]u8, // x = texture slot 0..7 within the draw, y = 255 when the texture is premultiplied
    meta: [4]u8 = @splat(0), // owner_lo, owner_hi, clip_id, group_id
    reserved: [4]u8 = @splat(0),
};

comptime {
    if (@sizeOf(ImageInstance) != 56) @compileError("ImageInstance must stay exactly 56 bytes");
}

/// Ring of full-size uniform buffers with per-slot dirty tracking so each update rotates
/// onto an unreferenced buffer while still uploading only the changed byte range.
const UboRing = struct {
    bufs: [UBO_RING_SLOTS]gl.GLuint = @splat(0),
    dirty: [UBO_RING_SLOTS]frame_tables.DirtyRange = @splat(.{}),
    idx: usize = 0,

    fn init(self: *UboRing, initial: anytype) void {
        gl.glGenBuffers(UBO_RING_SLOTS, &self.bufs);
        for (self.bufs) |ubo| {
            gl.glBindBuffer(gl.GL_UNIFORM_BUFFER, ubo);
            gl.glBufferData(gl.GL_UNIFORM_BUFFER, TABLE_BYTES, initial, gl.GL_DYNAMIC_DRAW);
        }
        self.dirty = @splat(.{});
        self.idx = 0;
    }

    fn deinit(self: *UboRing) void {
        if (self.bufs[0] != 0) gl.glDeleteBuffers(UBO_RING_SLOTS, &self.bufs);
        self.bufs = @splat(0);
    }

    fn current(self: *const UboRing) gl.GLuint {
        return self.bufs[self.idx];
    }

    fn sync(
        self: *UboRing,
        binding: gl.GLuint,
        pending: frame_tables.DirtyRange,
        entries: anytype,
        base_index: u32,
    ) usize {
        if (!pending.any()) return 0;
        for (&self.dirty) |*d| {
            if (!d.any()) {
                d.* = pending;
            } else {
                d.lo = @min(d.lo, pending.lo);
                d.hi = @max(d.hi, pending.hi);
            }
        }
        self.idx = (self.idx + 1) % UBO_RING_SLOTS;
        var slot_dirty = self.dirty[self.idx];
        self.dirty[self.idx] = .{};
        const ubo = self.bufs[self.idx];
        gl.glBindBufferBase(gl.GL_UNIFORM_BUFFER, binding, ubo);
        const max_hi = base_index + @as(u32, @intCast(entries.len));
        slot_dirty.hi = @min(slot_dirty.hi, max_hi);
        if (slot_dirty.lo < base_index) slot_dirty.lo = base_index;
        if (!slot_dirty.any()) return 0;
        const Elem = std.meta.Elem(@TypeOf(entries));
        const bytes = std.mem.sliceAsBytes(entries[slot_dirty.lo - base_index .. slot_dirty.hi - base_index]);
        // `glBindBufferBase` already binds `ubo` to the generic `GL_UNIFORM_BUFFER` target.
        gl.glBufferSubData(gl.GL_UNIFORM_BUFFER, @intCast(slot_dirty.lo * @sizeOf(Elem)), @intCast(bytes.len), bytes.ptr);
        return bytes.len;
    }
};

/// Frame VBO lanes in buffer order: glyphs, sdf rects, images, custom pass bytes.
const VBO_LANES: usize = 4;
const VBO_LANE_ALIGN = [VBO_LANES]usize{ 4, 4, 4, 8 };
/// Instance strides of the lanes `replayPatched()` can edit (glyphs, rects, images).
const VBO_PATCH_STRIDES = [3]usize{ @sizeOf(text_mod.GlyphInstance), @sizeOf(SdfInstance), @sizeOf(ImageInstance) };
/// Granularity of the frame VBO diff, and the most `glBufferSubData` calls one upload makes.
const VBO_BLOCK: usize = 256;
const VBO_MAX_SPANS: usize = 16;

/// One buffer of the frame VBO ring and a CPU copy of every byte it holds. Each lane floats inside a
/// region of its own, so a lane that grows or shrinks at one end keeps the rest of its bytes where the
/// buffer already has them, and a frame uploads only the blocks that differ from the buffer.
const VboSlot = struct {
    /// Same size as the GL buffer; empty until the first upload (or after running out of memory).
    shadow: []u8 = &.{},
    base: [VBO_LANES]usize = @splat(0),
    len: [VBO_LANES]usize = @splat(0),
    /// End of each lane's region; a region starts where the previous one ends.
    ends: [VBO_LANES]usize = @splat(0),
    /// Retained frame generation this GL buffer currently holds, plus unuploaded patches for it.
    frame_version: u64 = 0,
    patched: [3]frame_tables.DirtyRange = @splat(.{}),

    fn deinit(self: *VboSlot, allocator: std.mem.Allocator) void {
        allocator.free(self.shadow);
        self.* = .{};
    }

    fn regionStart(self: *const VboSlot, lane: usize) usize {
        return if (lane == 0) 0 else self.ends[lane - 1];
    }

    /// Offset for `bytes` of `lane` within its current region: aligned with the old start or the old end
    /// of the lane, whichever keeps more bytes in place. Null when the region is too small.
    fn place(self: *const VboSlot, lane: usize, bytes: []const u8) ?usize {
        const lo = self.regionStart(lane);
        const hi = self.ends[lane];
        const n = bytes.len;
        if (self.shadow.len == 0 or n > hi - lo) return null;
        const align_n = VBO_LANE_ALIGN[lane];
        const max_head = std.mem.alignBackward(usize, hi - n, align_n);
        const head = std.math.clamp(self.base[lane], lo, max_head);
        const old_end = self.base[lane] + self.len[lane];
        if (n == self.len[lane] or old_end < lo + n or old_end > hi) return head;
        const tail = old_end - n;
        if (tail % align_n != 0) return head;
        return if (self.sharedSuffix(tail, bytes) > self.sharedPrefix(head, bytes)) tail else head;
    }

    fn sharedPrefix(self: *const VboSlot, at: usize, bytes: []const u8) usize {
        var i: usize = 0;
        while (i < bytes.len) : (i += VBO_BLOCK) {
            const n = @min(VBO_BLOCK, bytes.len - i);
            if (!std.mem.eql(u8, self.shadow[at + i ..][0..n], bytes[i..][0..n])) return i;
        }
        return bytes.len;
    }

    fn sharedSuffix(self: *const VboSlot, at: usize, bytes: []const u8) usize {
        var end = bytes.len;
        while (end > 0) {
            const n = @min(VBO_BLOCK, end);
            if (!std.mem.eql(u8, self.shadow[at + end - n ..][0..n], bytes[end - n ..][0..n])) break;
            end -= n;
        }
        return bytes.len - end;
    }

    /// New regions with headroom at both ends of every lane, each lane centred in its region. Returns the
    /// buffer size they need.
    fn layout(self: *VboSlot, lanes: [VBO_LANES][]const u8) usize {
        var start: usize = 0;
        for (lanes, 0..) |bytes, i| {
            const room = std.mem.alignForward(usize, bytes.len + bytes.len / 2 + 512, 64);
            self.base[i] = start + std.mem.alignBackward(usize, (room - bytes.len) / 2, 8);
            self.len[i] = bytes.len;
            start += room;
            self.ends[i] = start;
        }
        return start;
    }
};

/// Byte ranges of a frame VBO that differ from what the buffer holds; the bytes are already in the
/// slot's shadow, so merging two spans only re-sends bytes that are correct anyway.
const VboSpans = struct {
    lo: [VBO_MAX_SPANS]usize = undefined,
    hi: [VBO_MAX_SPANS]usize = undefined,
    count: usize = 0,

    fn add(self: *VboSpans, lo: usize, hi: usize) void {
        if (self.count != 0 and (lo <= self.hi[self.count - 1] + VBO_BLOCK or self.count == VBO_MAX_SPANS)) {
            self.hi[self.count - 1] = hi;
            return;
        }
        self.lo[self.count] = lo;
        self.hi[self.count] = hi;
        self.count += 1;
    }

    /// Copies the blocks of `bytes` that differ from `shadow` at `at` into it and records them.
    fn diff(self: *VboSpans, shadow: []u8, at: usize, bytes: []const u8) void {
        var i: usize = 0;
        while (i < bytes.len) : (i += VBO_BLOCK) {
            const n = @min(VBO_BLOCK, bytes.len - i);
            const dst = shadow[at + i ..][0..n];
            if (std.mem.eql(u8, dst, bytes[i..][0..n])) continue;
            @memcpy(dst, bytes[i..][0..n]);
            self.add(at + i, at + i + n);
        }
    }

    fn upload(self: *const VboSpans, shadow: []const u8) usize {
        var sent: usize = 0;
        for (self.lo[0..self.count], self.hi[0..self.count]) |lo, hi| {
            const len = hi - lo;
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, @intCast(lo), @intCast(len), shadow[lo..].ptr);
            sent += len;
        }
        return sent;
    }
};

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

    fn fromBox(b: frame_tables.Box) Bounds {
        return .{ .x0 = b[0], .y0 = b[1], .x1 = b[2], .y1 = b[3] };
    }

    fn toBox(self: Bounds) frame_tables.Box {
        return .{ self.x0, self.y0, self.x1, self.y1 };
    }

    inline fn intersect(a: Bounds, b: Bounds) Bounds {
        return .{ .x0 = @max(a.x0, b.x0), .y0 = @max(a.y0, b.y0), .x1 = @min(a.x1, b.x1), .y1 = @min(a.y1, b.y1) };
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
    glow: [4]u8 = .{ 0, 0, 0, 0 },
    glow_scale: [2]u8 = .{ 1, 1 }, // strength, color
    glow_spread: f32 = 0.0,
    glow_offset: [2]f32 = .{ 0, 0 },
    radii: [4]f32 = .{ 0, 0, 0, 0 },
    fill_frac: f32 = 0.0,
    fill_accent: [4]u8 = .{ 0, 0, 0, 0 },
    mode: SdfMode = .rect,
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

/// A private rect that captures and probes must blank, see `Renderer.collectPrivateMaskRects()`.
pub const PrivateMaskRect = struct {
    /// Logical canvas space, already moved by its group and cut by its clip.
    bounds: semantics_mod.Bounds,
    /// `.secret` or `.hidden`.
    privacy: semantics_mod.Privacy,
    /// Index into `SemanticTree.nodes` of the private node behind the rect.
    node: u32 = frame_tables.NO_SEMANTIC,
};

const PreparedViewport = struct {
    id: u32,
    elem_id: u32,
    /// Index into `clips` once the paint walk has queued the viewport.
    clip_id: u32 = 0,
    logical_clip: ?viewport_mod.LogicalRect,
    hooks: viewport_mod.ViewportHooks,
    retention: @FieldType(viewport_mod.GpuViewport, "retention"),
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

/// Fine 32x16 bitgrid span + coarse 8x8 tile mask computed in one SIMD pass.
const TileKey = struct {
    tile_mask: u64,
    row_mask: u32,
    y0: u4,
    y1: u4,

    const FULL: TileKey = .{ .tile_mask = ~@as(u64, 0), .row_mask = 0xFFFF_FFFF, .y0 = 0, .y1 = 15 };
};

/// 8x8 tile index + 32x16 (64-byte) fine occupancy bitgrid over bounds pending in one batch lane.
/// An empty layer (`extent == null`) answers every query and clear with a single branch, and
/// non-overlapping queries within a shared coarse tile reject in L1 via `occ` before scanning `tiles`.
const SpatialLayer = struct {
    // Keep each tile's candidates contiguous. Bounds spanning tiles are copied to each
    // so a query scans just one slice per tile, with no node or bounds-index lookups.
    tiles: [64]std.ArrayList(Bounds) = @splat(.empty),
    occ: [16]u32 = @splat(0),
    mask: u64 = 0,
    extent: ?Bounds = null,
    /// Group of the pending entries, or `mixed` when they come from several.
    group: u8 = 0,
    mixed: bool = false,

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
        self.occ = @splat(0);
        self.mask = 0;
        self.extent = null;
        self.mixed = false;
    }

    /// Records the group of the entry about to be inserted.
    inline fn join(self: *SpatialLayer, group: u8) void {
        if (self.extent == null) {
            self.group = group;
        } else if (self.group != group) self.mixed = true;
    }

    /// True when a pending entry belongs to another group. Bounds say nothing about overlap between
    /// groups, because either one may move in a later `replayPatched()` without this frame being rebuilt.
    inline fn hasOtherGroup(self: *const SpatialLayer, group: u8) bool {
        return self.extent != null and (self.mixed or self.group != group);
    }

    /// Returns false when the entry could not be fully indexed (out of memory); the caller must
    /// then flush the batch so a missing entry can never hide an overlap.
    inline fn insert(self: *SpatialLayer, allocator: std.mem.Allocator, b: Bounds, key: TileKey) bool {
        self.extent = if (self.extent) |old| old.merge(b) else b;
        if (key.row_mask != 0) {
            for (key.y0..@as(usize, key.y1) + 1) |y| self.occ[y] |= key.row_mask;
        }
        var mask = key.tile_mask;
        // Mark every touched tile before appending so clear also covers partial inserts.
        self.mask |= mask;
        while (mask != 0) {
            const tile: usize = @ctz(mask);
            mask &= mask - 1;
            self.tiles[tile].append(allocator, b) catch return false;
        }
        return true;
    }

    inline fn occHits(self: *const SpatialLayer, key: TileKey) bool {
        if (key.row_mask == 0) return false;
        for (key.y0..@as(usize, key.y1) + 1) |y| {
            if ((self.occ[y] & key.row_mask) != 0) return true;
        }
        return false;
    }

    inline fn overlaps(self: *const SpatialLayer, bounds: Bounds, key: TileKey) bool {
        return self.layerAnyMatch(bounds, key, bounds, Bounds.intersects);
    }

    inline fn layerAnyMatch(self: *const SpatialLayer, bounds: Bounds, key: TileKey, ctx: anytype, comptime pred: anytype) bool {
        const extent = self.extent orelse return false;
        if (!bounds.intersects(extent) or !self.occHits(key)) return false;
        var mask = key.tile_mask & self.mask;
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
            try std.testing.expect(layer.insert(std.testing.allocator, item.*, renderer.boundsTileKey(item.*)));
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
            const key = renderer.boundsTileKey(outer);
            try std.testing.expectEqual(solid, layer.overlaps(outer, key));
            try std.testing.expectEqual(border, layer.layerAnyMatch(outer, key, &q, Renderer.BorderQuery.touchesInk));
        }
        layer.clear();
        try std.testing.expect(!layer.overlaps(Bounds.fromRect(.{ 0, 0, 800, 800 }), TileKey.FULL));
    }
}

test "spatial layer reports partial insert failure and clears every touched tile" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    var layer: SpatialLayer = .{};
    defer layer.deinit(failing.allocator());
    const b = Bounds.fromRect(.{ 90, 10, 20, 20 });
    try std.testing.expect(!layer.insert(failing.allocator(), b, .{ .tile_mask = 0b11, .row_mask = 0b11, .y0 = 0, .y1 = 0 }));
    try std.testing.expectEqual(1, layer.tiles[0].items.len);
    layer.clear();
    try std.testing.expectEqual(0, layer.tiles[0].items.len);
    try std.testing.expectEqual(0, layer.mask);
    try std.testing.expectEqual(@as(u32, 0), layer.occ[0]);
    try std.testing.expect(layer.extent == null);
}

/// Distinct textures referenced by one `PassRun`; the index is the slot handed to the consumer.
const PassTextures = struct {
    ids: [IMAGE_SLOTS]u32 = @splat(0),
    count: u8 = 0,

    /// Writes the slot of every `tex` to `out`, adding new textures. Returns false, leaving the set
    /// unchanged, when they do not all fit.
    fn assign(self: *PassTextures, tex: []const u32, out: []u8) bool {
        var next = self.*;
        for (tex, out[0..tex.len]) |id, *slot| {
            if (std.mem.findScalar(u32, next.ids[0..next.count], id)) |i| {
                slot.* = @intCast(i);
                continue;
            }
            if (next.count == IMAGE_SLOTS) return false;
            next.ids[next.count] = id;
            slot.* = next.count;
            next.count += 1;
        }
        self.* = next;
        return true;
    }
};

const DrawSpan = struct { first: usize, end: usize };

const DrawOp = union(enum) {
    /// `runs` indexes `text_runs`, the strings behind the glyph span.
    text: struct { first: usize, end: usize, runs: DrawSpan },
    rects: DrawSpan,
    /// Index into `image_groups`.
    images: u32,
    /// `marks` indexes `pass_marks`, the boxes behind the instances.
    pass: struct { pass: *const pass_mod.CustomPass, byte_first: usize, count: u32, textures: PassTextures, marks: DrawSpan },
    /// Hardware scissor for the following draws: index into `clips`, 0 = off.
    clip: u32,
    hole: struct { box: viewport_mod.LogicalRect, owner: u16 },
    viewport_idx: usize,
    app_custom: struct { box: viewport_mod.LogicalRect, cb: custom.AppCustomDraw, owner: u16 },
};

/// One string of the text lane.
const TextRun = struct { first: u32, end: u32, ink: Bounds };

/// One accepted `queuePassInstance()` call. Kiln cannot read the instance bytes, only their box.
const PassMark = struct {
    box: Bounds,
    owner: u16,
    clip_id: u8 = 0,
    group_id: u8 = 0,
    gpu_clip: bool = false,
};

/// A border the layout asked for and the rect instances that were queued for it.
pub const BorderDecl = struct {
    clay_id: u32,
    box: frame_tables.Box,
    /// left, top, right, bottom in logical px.
    widths: [4]u16,
    radii_q: [4]u16,
    clip_id: u32,
    group_id: u8,
    /// Span of `rect_instances`.
    first: u32,
    end: u32,
};

/// Open Clay scissors during the command walk and what to return to when each closes.
const ClipScopes = struct {
    const Scope = struct { clip: u32, lost: bool, group: u8, group_depth: u8 };
    outer: [SCISSOR_STACK_MAX]Scope = undefined,
    depth: usize = 0,
    excess: usize = 0,
};

const FrameUploads = struct {
    /// Every lane of the frame VBO (a new frame) or just the patched instances.
    vbo: enum { none, patched, all } = .none,
    /// Every clip (a new frame) or just the moved ones.
    clips: enum { none, moved, all } = .none,
    groups: bool = false,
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

/// Parameters for `Renderer.replayStableEx()` / `replayPatchedEx()`.
pub const ReplayParams = struct {
    /// Ignored when the last `render()` used `transparent_clear`.
    clear_color: [4]f32,
    /// Live clock for `CustomPass.draw` and `GpuViewport` hooks; null keeps the previous value.
    time_secs: ?f64 = null,
    dt_secs: ?f32 = null,
    frame_index: ?u64 = null,
    /// Re-run `GpuViewport.prepare()` for `.dynamic` viewports, and for `.keyed` ones without a
    /// matching cached texture (the same rule as `render()`).
    rerun_viewports: bool = true,
};

/// Why the retained frame cannot be replayed, see `Renderer.replayInvalidationCause()`.
pub const InvalidationCause = enum(u8) {
    none,
    /// No `render()` has completed yet.
    never_rendered,
    /// `invalidateRetained()`.
    explicit,
    /// Framebuffer or logical canvas dimensions changed.
    resize,
    /// `setMainFbo()` switched framebuffers.
    main_fbo,
    /// A `.dynamic` viewport or pass; `replayStableEx()` can still replay the geometry.
    dynamic_content,
    /// `textures` changed after the frame recorded texture names.
    textures_mutated,
    /// See `Renderer.frameTruncated()`.
    frame_truncated,
};

/// Per-frame counters filled in while installed with `Renderer.setDiagnostics()`. Every accepted
/// `render()` / `replay*()` resets them first, so they describe the latest frame.
pub const Diagnostics = struct {
    /// Draw calls issued by Kiln: rect / scrim, image, and text batches, alpha holes, viewport blits.
    engine_draws: usize = 0,
    /// Consumer callbacks run: `CustomPass.draw`, `AppCustomDraw.draw`, `GpuViewport` `composite`.
    consumer_draws: usize = 0,
    /// Instance bytes copied into the frame VBO (0 on a replay without patches).
    uploaded_vbo_bytes: usize = 0,
    /// Clip and group table bytes written to the uniform buffers.
    uploaded_ubo_bytes: usize = 0,
    /// Non-empty batches closed while building the frame: the `flush_*` causes below, plus one when
    /// a batch was still open at the end of the frame. Always 0 on a replay.
    batch_flushes: usize = 0,
    /// A primitive had to draw above one that is pending in a later lane.
    flush_overlap: usize = 0,
    /// The hardware scissor changed: pass instances under different clips, a clip past the GPU table, or a
    /// clip that cuts through the rounded corner of an ancestor. Other clips never close a batch of
    /// built-in primitives.
    flush_clip: usize = 0,
    /// A primitive had to draw above one pending in a later lane that belongs to another group.
    flush_group: usize = 0,
    /// An instance of a different `CustomPass` was queued.
    flush_pass_switch: usize = 0,
    /// A pass run would have needed more than `IMAGE_TEXTURE_SLOTS` textures. Built-in images start
    /// another draw inside the same batch instead, which only shows up in `engine_draws`.
    flush_texture_slots: usize = 0,
    /// An alpha hole, viewport, or `app_custom` element.
    flush_non_batched: usize = 0,
    /// Out of memory while indexing pending bounds.
    flush_layer_oom: usize = 0,
    /// Why this frame could not be (or was not) a plain `replayStable()`: the state of
    /// `replayInvalidationCause()` when the frame started. `none` on a `render()` means the
    /// retained frame was still valid.
    invalidation_cause: InvalidationCause = .none,
};

const FlushCause = frame_tables.FlushReason;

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

/// Reusable scratch buffers for propagating `setElementGroup` tags through Clay's element tree.
const CmdGroupScratch = struct {
    tag_ids: std.ArrayList(u32) = .empty,
    tag_groups: std.ArrayList(u8) = .empty,
    parents: std.ArrayList(u32) = .empty,
    elem_groups: std.ArrayList(u8) = .empty,
    map_keys: std.ArrayList(u32) = .empty,
    map_vals: std.ArrayList(u8) = .empty,
    cmd_groups: std.ArrayList(u8) = .empty,

    fn deinit(self: *CmdGroupScratch, allocator: std.mem.Allocator) void {
        self.tag_ids.deinit(allocator);
        self.tag_groups.deinit(allocator);
        self.parents.deinit(allocator);
        self.elem_groups.deinit(allocator);
        self.map_keys.deinit(allocator);
        self.map_vals.deinit(allocator);
        self.cmd_groups.deinit(allocator);
    }
};

pub const Renderer = struct {
    allocator: std.mem.Allocator,
    caps: gl_mod.GlCaps,
    program_cache: shaders.ProgramCache,
    gl_generation: u32 = 1,

    fb_w: i32 = 1920,
    fb_h: i32 = 1080,
    logical_w: f32 = 1920.0,
    logical_h: f32 = 1080.0,
    inv_occ_w: f32 = 32.0 / 1920.0,
    inv_occ_h: f32 = 16.0 / 1080.0,
    /// Device px per logical px (>= 1), the `uPxScale` edge anti-aliasing uniform.
    px_scale: f32 = 1.0,
    uploaded_logical_w: f32 = 0.0,
    uploaded_logical_h: f32 = 0.0,
    uploaded_px_scale: f32 = 0.0,

    // Built-in shader programs
    prog_sdf_rect: gl.GLuint = 0,
    prog_text: gl.GLuint = 0,
    prog_hole: gl.GLuint = 0,
    prog_blit: gl.GLuint = 0,
    prog_image: gl.GLuint = 0,

    loc_hole: HoleLocs = .{},
    loc_blit: BlitLocs = .{},

    // Geometry buffers
    quad_vao: gl.GLuint = 0,
    quad_vbo: gl.GLuint = 0,
    frame_vbos: [FRAME_RING_SLOTS]gl.GLuint = @splat(0),
    vbo_slots: [FRAME_RING_SLOTS]VboSlot = @splat(.{}),
    retained_vbo_version: u64 = 0,
    frame_ring_idx: usize = 0,
    text_vao: gl.GLuint = 0,
    rect_vao: gl.GLuint = 0,
    image_vao: gl.GLuint = 0,
    clip_ubos: UboRing = .{},
    group_ubos: UboRing = .{},

    // Frame tables addressed by every instance's `meta`
    owners: frame_tables.FrameOwnerTable = .{},
    clips: frame_tables.FrameClipTable = .{},
    groups: frame_tables.FrameGroupTable = .{},
    cmd_group_scratch: CmdGroupScratch = .{},
    /// Element id -> corner radii for the clip that element opens.
    clip_radii: std.AutoHashMapUnmanaged(u32, [4]f32) = .empty,
    /// Clips below this index are applied by the shaders; the rest use the hardware scissor. Lower it
    /// (to 1) only to compare the two paths: both paint the same pixels for rectangular clips.
    gpu_clip_limit: u32 = frame_tables.MAX_GPU_CLIPS,
    border_decls: std.ArrayList(BorderDecl) = .empty,

    // Per-frame batch storage, one lane per primitive kind (drawn rects -> images -> pass -> text).
    text_instances: std.ArrayList(text_mod.GlyphInstance) = .empty,
    text_layer: SpatialLayer = .{},
    text_batch_start: usize = 0,
    text_runs: std.ArrayList(TextRun) = .empty,
    text_run_batch_start: usize = 0,
    rect_instances: std.ArrayList(SdfInstance) = .empty,
    rect_elem_ids: std.ArrayList(u32) = .empty,
    /// Retained instances changed since the frame VBO was written.
    vbo_dirty: bool = false,
    rect_batch_start: usize = 0,
    image_instances: std.ArrayList(ImageInstance) = .empty,
    image_groups: std.ArrayList(ImageGroup) = .empty,
    image_group_batch_start: usize = 0,
    image_layer: SpatialLayer = .{},
    /// `textures.revision_counter` when the retained frame was built; any later upload, removal,
    /// or eviction may have deleted or recycled a GL texture name recorded in the retained frame.
    image_revision_snapshot: u32 = 0,
    pass_bytes: std.ArrayList(u8) = .empty,
    pass_batch_pass: ?*const pass_mod.CustomPass = null,
    pass_batch_start: usize = 0,
    pass_batch_count: u32 = 0,
    pass_batch_textures: PassTextures = .{},
    /// Hardware scissor of the open pass run.
    pass_batch_clip: u32 = 0,
    pass_marks: std.ArrayList(PassMark) = .empty,
    pass_mark_batch_start: usize = 0,
    pass_layer: SpatialLayer = .{},
    draw_list: std.ArrayList(DrawOp) = .empty,
    /// Batch each `draw_list` op was recorded for, an index into `batch_reasons`.
    draw_batches: std.ArrayList(u16) = .empty,
    /// Why each batch was closed.
    batch_reasons: std.ArrayList(FlushCause) = .empty,
    prepared_viewports: std.ArrayList(PreparedViewport) = .empty,
    cached_viewports: std.ArrayList(CachedViewport) = .empty,
    active_teardowns: std.ArrayList(viewport_mod.ViewportHooks) = .empty,

    /// Clay command being walked; owns primitives queued without an element id.
    cmd_clay_id: u32 = 0,
    /// Owner of the current command when it was recorded ahead of its primitives, else 0.
    cmd_owner: u16 = 0,
    active_clip: u32 = 0,
    /// The active clip could not be recorded (out of memory): cull everything under it.
    clip_lost: bool = false,
    /// The active clip moves with a group, so nothing can be culled or ordered against it.
    clip_moves: bool = false,
    /// Hardware scissor the open batch's built-in lanes need, see `builtinScissor()`.
    batch_scissor: u32 = 0,
    /// Scissor left active by the last recorded `.clip` op.
    list_scissor: u32 = 0,
    active_group: u8 = 0,
    group_stack: [GROUP_STACK_MAX]u8 = undefined,
    group_depth: u8 = 0,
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
    /// Why `has_retained_frame` is false (the first cause wins); meaningless while it is true.
    lost_frame_cause: InvalidationCause = .never_rendered,
    diagnostics: ?*Diagnostics = null,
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
    /// Color under the retained frame, for the paint contract's contrast check.
    last_clear_color: [4]f32 = .{ 0, 0, 0, 1 },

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

        self.initFrameTables();

        // Triple-buffered frame VBO ring + instanced text, SDF rect & image VAOs
        gl.glGenBuffers(FRAME_RING_SLOTS, &self.frame_vbos);
        pass_mod.initVao(text_mod.GlyphInstance, &self.text_vao, self.caps.separate_vertex_bindings);
        pass_mod.initVao(SdfInstance, &self.rect_vao, self.caps.separate_vertex_bindings);
        pass_mod.initVao(ImageInstance, &self.image_vao, self.caps.separate_vertex_bindings);
        gl.glBindVertexArray(0);

        var saved_fbo: gl.GLint = 0;
        gl.glGetIntegerv(gl.GL_DRAW_FRAMEBUFFER_BINDING, &saved_fbo);
        self.main_fbo = @bitCast(saved_fbo);
        self.restoreBaselineGlState();
        return self;
    }

    /// Creates the two uniform buffer rings and points the built-in programs' blocks at them.
    fn initFrameTables(self: *Renderer) void {
        const clips: [frame_tables.MAX_GPU_CLIPS]frame_tables.ClipEntry = @splat(.{});
        self.clip_ubos.init(&clips);
        self.group_ubos.init(&self.groups.entries);
        for ([_]gl.GLuint{ self.prog_sdf_rect, self.prog_text, self.prog_image }) |prog| {
            shaders.bindFrameBlocks(prog);
        }
    }

    pub fn glContextValid(self: *const Renderer) bool {
        if (self.prog_sdf_rect == 0) return false;
        return gl.glIsProgram(self.prog_sdf_rect) == gl.GL_TRUE;
    }

    pub fn setMainFbo(self: *Renderer, fbo: gl.GLuint) void {
        if (self.main_fbo == fbo) return;
        self.main_fbo = fbo;
        self.dropRetained(.main_fbo);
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
            for ([_]gl.GLuint{ self.prog_sdf_rect, self.prog_text, self.prog_hole, self.prog_blit, self.prog_image }) |p| {
                if (p != 0) gl.glDeleteProgram(p);
            }
            if (self.quad_vbo != 0) gl.glDeleteBuffers(1, &self.quad_vbo);
            if (self.frame_vbos[0] != 0) gl.glDeleteBuffers(FRAME_RING_SLOTS, &self.frame_vbos);
            self.clip_ubos.deinit();
            self.group_ubos.deinit();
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
            "owners",             "clips",
            "groups",             "cmd_group_scratch",
            "clip_radii",         "border_decls",
            "text_runs",          "pass_marks",
            "batch_reasons",      "draw_batches",
        }) |name| @field(self, name).deinit(self.allocator);
        for (&self.vbo_slots) |*slot| slot.deinit(self.allocator);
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
        gl.glBindBufferBase(gl.GL_UNIFORM_BUFFER, shaders.CLIP_BLOCK_BINDING, self.clip_ubos.current());
        gl.glBindBufferBase(gl.GL_UNIFORM_BUFFER, shaders.GROUP_BLOCK_BINDING, self.group_ubos.current());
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
            if (!sem.canRouteToViewportElementWithEffectiveClip(layout, vp.elem_id, logical_x, logical_y)) continue;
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
        self.inv_occ_w = 32.0 / self.logical_w;
        self.inv_occ_h = 16.0 / self.logical_h;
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
        const retained_dims = .{ self.fb_w, self.fb_h, self.logical_w, self.logical_h };
        const cause = self.replayInvalidationCause();
        self.resetFrameState(params);
        const resized = !std.meta.eql(retained_dims, .{ self.fb_w, self.fb_h, self.logical_w, self.logical_h });
        self.beginDiagnostics(if (cause == .none and resized) .resize else cause);
        // `emit` and viewport hooks may replace or evict textures that earlier draws of this frame use.
        self.textures.beginFrameDeferDeletes();
        defer self.textures.flushDeferredDeletes(true);

        const len: usize = @intCast(@max(0, @min(cmds.length, cmds.capacity)));
        const list: []const clay.Clay_RenderCommand = if (cmds.internalArray != null) cmds.internalArray[0..len] else &.{};
        self.resolveCommandGroups(list);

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
        self.flushFor(.end_of_frame);
        self.frame_open = false;
        // `emit` may have uploaded textures or otherwise touched GL state behind the binding cache.
        if (self.emit_ran) self.restoreBaselineGlState();
        self.submitFrame(.{ .vbo = .all, .clips = .all, .groups = true }, false, false);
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
            "draw_list",       "prepared_viewports", "batch_reasons",
            "draw_batches",    "text_runs",          "pass_marks",
            "border_decls",
        }) |name| @field(self, name).clearRetainingCapacity();
        self.resetFrameTables();
        inline for (.{ "text_layer", "image_layer", "pass_layer" }) |name| @field(self, name).clear();
        self.vbo_dirty = false;
        self.retained_vbo_version += 1;
        self.image_group_batch_start = 0;
        self.pass_batch_pass = null;
        self.pass_batch_start = 0;
        self.pass_batch_count = 0;
        self.pass_batch_textures = .{};
        self.text_batch_start = 0;
        self.rect_batch_start = 0;
        self.has_retained_frame = true;
        self.frame_truncated = false;
        self.has_dynamic_viewport = false;
        self.has_dynamic_pass = false;
        self.has_texture_deps = false;
        self.last_transparent_clear = params.transparent_clear;
        self.last_clear_color = params.clear_color;
        self.emit_ran = false;
        self.frame_time_secs = params.time_secs;
        self.frame_dt_secs = params.dt_secs;
        self.frame_index = params.frame_index;
        self.frame_dpr = params.dpr;
        self.textures.nextFrame();
    }

    /// Group poses and tags are left alone: they belong to the app, not to the frame.
    fn resetFrameTables(self: *Renderer) void {
        self.owners.reset();
        self.clips.reset(self.canvas());
        self.gpu_clip_limit = @min(self.gpu_clip_limit, frame_tables.MAX_GPU_CLIPS);
        self.text_run_batch_start = 0;
        self.pass_mark_batch_start = 0;
        self.pass_batch_clip = 0;
        self.cmd_clay_id = 0;
        self.batch_scissor = 0;
        self.list_scissor = 0;
        self.active_group = 0;
        self.group_depth = 0;
        self.setActiveClip(0);
    }

    fn canvas(self: *const Renderer) frame_tables.Canvas {
        return .{ .fb_w = self.fb_w, .fb_h = self.fb_h, .logical_w = self.logical_w, .logical_h = self.logical_h };
    }

    /// Populates `cmd_group_scratch.cmd_groups` with each command's inherited group id when `list`
    /// comes from the live Clay context and at least one group tag is registered.
    fn resolveCommandGroups(self: *Renderer, list: []const clay.Clay_RenderCommand) void {
        const scratch = &self.cmd_group_scratch;
        scratch.cmd_groups.clearRetainingCapacity();
        if (self.groups.tags.count() == 0 or list.len == 0) return;
        const elem_count = clay_mod.currentElementCount();
        if (elem_count == 0) return;

        scratch.tag_ids.clearRetainingCapacity();
        scratch.tag_groups.clearRetainingCapacity();
        var it = self.groups.tags.iterator();
        while (it.next()) |kv| {
            scratch.tag_ids.append(self.allocator, kv.key_ptr.*) catch return;
            scratch.tag_groups.append(self.allocator, kv.value_ptr.*) catch return;
        }
        var map_cap = std.math.ceilPowerOfTwo(usize, @max(@as(usize, 64), list.len * 2)) catch return;
        scratch.parents.resize(self.allocator, elem_count) catch return;
        scratch.elem_groups.resize(self.allocator, elem_count) catch return;
        scratch.cmd_groups.resize(self.allocator, list.len) catch return;
        while (map_cap <= (1 << 20)) : (map_cap *= 2) {
            scratch.map_keys.resize(self.allocator, map_cap) catch break;
            scratch.map_vals.resize(self.allocator, map_cap) catch break;
            const res = clay_mod.fillCommandGroups(
                list,
                scratch.tag_ids.items,
                scratch.tag_groups.items,
                scratch.parents.items,
                scratch.elem_groups.items,
                scratch.map_keys.items,
                scratch.map_vals.items,
                scratch.cmd_groups.items,
            );
            if (res > 0) return;
            if (res == 0) break;
        }
        scratch.cmd_groups.clearRetainingCapacity();
    }

    inline fn cmdGroupAt(self: *const Renderer, index: usize, clay_id: u32) ?u8 {
        const resolved = self.cmd_group_scratch.cmd_groups.items;
        if (self.group_depth == 0 and index < resolved.len) {
            return if (resolved[index] != 0) resolved[index] else null;
        }
        return self.groups.groupOf(clay_id);
    }

    inline fn walkClayCommands(self: *Renderer, list: []const clay.Clay_RenderCommand) void {
        var scopes = ClipScopes{};
        var next_vp_idx: usize = 0;
        for (list, 0..) |*cmd, ci| {
            const bb = cmd.boundingBox;
            const outer_group = self.active_group;
            const saved_depth = self.group_depth;
            const tagged = self.cmdGroupAt(ci, cmd.id);
            if (tagged) |g| self.active_group = g;
            self.cmd_clay_id = cmd.id;
            self.cmd_owner = 0;
            switch (cmd.commandType) {
                clay.CLAY_RENDER_COMMAND_TYPE_RECTANGLE => {
                    const rd = cmd.renderData.rectangle;
                    const col = clayColorU8(rd.backgroundColor);
                    if (col[3] > 0) {
                        self.drawClayRect(bb, cmd.id, col, .{ rd.cornerRadius.topLeft, rd.cornerRadius.topRight, rd.cornerRadius.bottomRight, rd.cornerRadius.bottomLeft });
                    }
                },
                clay.CLAY_RENDER_COMMAND_TYPE_BORDER => self.drawClayBorder(bb, &cmd.renderData.border),
                clay.CLAY_RENDER_COMMAND_TYPE_TEXT => self.drawClayText(bb, cmd.renderData.text),
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START => {
                    self.openClip(&scopes, cmd, outer_group);
                    continue;
                },
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END => {
                    self.closeClip(&scopes);
                    continue;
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
            if (tagged != null and self.group_depth == saved_depth) self.active_group = outer_group;
        }
    }

    inline fn drawClayText(self: *Renderer, bb: clay.Clay_BoundingBox, td: clay.Clay_TextRenderData) void {
        const slen: usize = if (td.stringContents.length > 0) @intCast(td.stringContents.length) else 0;
        if (slen == 0 or td.stringContents.chars == null) return;
        const effective_box_h: f32 = if (td.lineHeight > 0)
            (if (self.text_atlas) |a| a.naturalLineHeight(td.fontId, td.fontSize) else bb.height)
        else
            bb.height;
        self.ownCommand();
        self.drawText(td.stringContents.chars[0..slen], bb.x, bb.y, effective_box_h, td.fontId, td.fontSize, td.letterSpacing, clayColorU8(td.textColor));
    }

    /// Opens the clip of a Clay scissor. An unclipped axis inherits the enclosing clip (the whole canvas
    /// at the root); no flags at all means both axes, as in raw commands and Clay's clipped floating
    /// roots. The element's group stays active until the matching end, so it covers the whole subtree.
    fn openClip(self: *Renderer, scopes: *ClipScopes, cmd: *const clay.Clay_RenderCommand, outer_group: u8) void {
        if (scopes.depth < scopes.outer.len) {
            scopes.outer[scopes.depth] = .{ .clip = self.active_clip, .lost = self.clip_lost, .group = outer_group, .group_depth = self.group_depth };
            scopes.depth += 1;
        } else {
            scopes.excess += 1;
            self.markTruncated();
        }
        const bb = cmd.boundingBox;
        const clip = cmd.renderData.clip;
        var local = frame_tables.UNBOUNDED;
        if (clip.horizontal or !clip.vertical) {
            local[0] = bb.x;
            local[2] = bb.x + bb.width;
        }
        if (clip.vertical or !clip.horizontal) {
            local[1] = bb.y;
            local[3] = bb.y + bb.height;
        }
        const radii = if (self.clip_radii.count() == 0) null else self.clip_radii.get(cmd.id);
        self.pushClip(.{ .local = local, .radii = radii orelse @splat(0.0) });
        if (!self.clip_lost) self.clips.opened.append(self.allocator, .{ .clay_id = cmd.id, .clip = self.active_clip }) catch self.markTruncated();
    }

    fn closeClip(self: *Renderer, scopes: *ClipScopes) void {
        if (scopes.excess > 0) {
            scopes.excess -= 1;
            return self.setActiveClip(self.clips.source(self.active_clip).parent);
        }
        if (scopes.depth == 0) return;
        scopes.depth -= 1;
        const outer = scopes.outer[scopes.depth];
        self.active_group = outer.group;
        self.group_depth = outer.group_depth;
        self.setActiveClip(outer.clip);
        self.clip_lost = outer.lost;
    }

    /// Nests `src` in the active clip and group and makes it the active clip.
    fn pushClip(self: *Renderer, src: frame_tables.ClipSource) void {
        var nested = src;
        nested.parent = self.active_clip;
        nested.group_id = self.active_group;
        const index = self.clips.push(self.allocator, &self.groups, nested) catch {
            self.markTruncated();
            self.clip_lost = true;
            return;
        };
        const lost = self.clip_lost;
        self.setActiveClip(index);
        self.clip_lost = lost;
    }

    fn setActiveClip(self: *Renderer, index: u32) void {
        self.active_clip = index;
        self.clip_lost = false;
        self.clip_moves = self.clips.source(index).movable;
        self.visible_bounds = .fromBox(if (index == 0) self.canvas().box() else self.clips.entry(index).rect);
    }

    /// Replays retained GPU geometry and paint list with zero layout or VBO re-upload, preserving
    /// `transparent_clear` from the last `render()` (so `clear_color` is ignored when the last
    /// `render()` used `transparent_clear = true`). `CustomPass.emit` does not rerun;
    /// `CustomPass.draw` reruns with the same `PassRun` and `frame.replay == true`. Check
    /// `retainedFrameValid()` first: calls before the first `render()` or after
    /// `invalidateRetained()` / `resize()` / `setMainFbo()` are ignored, and if textures changed
    /// since the frame was built, draws that recorded texture names (built-in images and pass runs
    /// from `queuePassInstanceTextured`) are skipped rather than sampling a stale GL texture name.
    /// Other `CustomPass.draw` callbacks still run if the gate is bypassed.
    pub fn replayStable(self: *Renderer, clear_color: [4]f32) void {
        self.replay("replayStable", .{ .clear_color = clear_color, .rerun_viewports = false }, false);
    }

    /// `replayStable()` with a live clock, for frames whose layout did not change but whose
    /// viewports or passes animate. Re-runs `GpuViewport.prepare()` with the retained layout box
    /// before `main_fbo` is cleared, and hands the new clock to `GpuViewport` hooks and
    /// `CustomPass.draw`. `CustomPass.emit` and `GpuViewport.describe` do not rerun.
    /// Gate it on `retainedGeometryValid()` instead of `retainedFrameValid()`.
    pub fn replayStableEx(self: *Renderer, params: ReplayParams) void {
        self.replay("replayStableEx", params, false);
    }

    /// Drops the cached result of the `.keyed` `GpuViewport` with this id, so the next `render()` or
    /// `replay*Ex()` runs its `prepare()` again even though its key did not change.
    pub fn invalidateViewport(self: *Renderer, id: u32) void {
        if (self.findCachedViewport(id)) |idx| _ = self.cached_viewports.swapRemove(idx);
    }

    /// Marks the retained frame invalid so `retainedFrameValid()` returns `false` until the next
    /// `render()`. Safe to call without a current GL context (zero allocations, zero GL calls) and
    /// safe to call from inside `render()` callbacks (e.g. `CustomPass.emit` / `draw`) to mark the
    /// current frame non-replayable.
    pub fn invalidateRetained(self: *Renderer) void {
        self.dropRetained(.explicit);
    }

    fn dropRetained(self: *Renderer, cause: InvalidationCause) void {
        if (self.has_retained_frame) self.lost_frame_cause = cause;
        self.has_retained_frame = false;
        self.vbo_dirty = false;
    }

    /// Why `retainedFrameValid()` is false between frames, or `.none` when it is true.
    /// `.none` and `.dynamic_content` are exactly the cases where `retainedGeometryValid()` holds.
    pub fn replayInvalidationCause(self: *const Renderer) InvalidationCause {
        if (!self.has_retained_frame) return self.lost_frame_cause;
        if (self.texturesStale()) return .textures_mutated;
        return if (self.hasDynamicContent()) .dynamic_content else .none;
    }

    /// Installs (or with null removes) per-frame counters. `diag` must outlive its installation.
    /// While null, the renderer does no diagnostic work beyond one branch per draw call or flush.
    pub fn setDiagnostics(self: *Renderer, diag: ?*Diagnostics) void {
        self.diagnostics = diag;
    }

    fn beginDiagnostics(self: *Renderer, cause: InvalidationCause) void {
        if (self.diagnostics) |d| d.* = .{ .invalidation_cause = cause };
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
        if (self.has_retained_frame) self.lost_frame_cause = .frame_truncated;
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
        self.dropRetained(.resize);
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
        return !self.hasDynamicContent() and self.retainedGeometryValid();
    }

    /// Looser than `retainedFrameValid()`: true while the retained layout geometry and the textures
    /// it references are still valid, even when the frame has `.dynamic` viewports or passes. Gate
    /// `replayStableEx()` / `replayPatchedEx()` on it. A `.dynamic` `CustomPass` replays the
    /// instances it last emitted, so call `render()` if its `emit` itself is what changes.
    pub fn retainedGeometryValid(self: *const Renderer) bool {
        return self.has_retained_frame and !self.in_frame and !self.texturesStale();
    }

    fn texturesStale(self: *const Renderer) bool {
        return self.has_texture_deps and self.texturesMutated();
    }

    /// True once GL texture names recorded in the draw list may be dead: a replay then skips the
    /// draws that name them (`.images` and textured `.pass` runs).
    fn texturesMutated(self: *const Renderer) bool {
        return self.textures.revision_counter != self.image_revision_snapshot;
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

    /// Active GPU `ClipBlock` index (`0..255`; `0` = unclipped or hardware-scissored past the GPU
    /// clip limit) while `CustomPass.emit` is running; `0` outside `render()`.
    pub fn activeClipId(self: *const Renderer) u8 {
        if (!self.frame_open) return 0;
        const mask = self.clips.source(self.active_clip).mask;
        return if (mask < self.gpu_clip_limit) @intCast(mask) else 0;
    }

    /// Active `GroupBlock` index (`0..255`; `0` = ungrouped) while `CustomPass.emit` is running;
    /// reflects `pushGroup()` / `beginGroup()` calls immediately; `0` outside `render()`.
    pub fn activeGroupId(self: *const Renderer) u8 {
        return if (self.frame_open) self.active_group else 0;
    }

    /// Packed `[4]u8` normalized attribute matching `shaders.FRAME_VERT_GLSL`'s `placeCorner(..., meta, canvas)`:
    /// `meta[2]` is `activeClipId()` and `meta[3]` is `activeGroupId()`.
    pub fn activeFrameMeta(self: *const Renderer) [4]u8 {
        return .{ 0, 0, self.activeClipId(), self.activeGroupId() };
    }

    fn passFrame(self: *Renderer, clip: ?[4]i32, is_replay: bool, in_emit: bool) pass_mod.PassFrame {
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
            .clip_id = if (in_emit) self.activeClipId() else 0,
            .group_id = if (in_emit) self.active_group else 0,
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

    /// Queues a named KLA2 SDF vector icon in the shared text/shape instanced lane so icons,
    /// bitmap text, and SDF display type share one draw call and honor Addressable Frame clips/groups.
    pub fn queueIcon(self: *Renderer, name: []const u8, box: viewport_mod.LogicalRect, color: [4]u8) void {
        if (!self.frameOpen("queueIcon") or box.w <= 0.0 or box.h <= 0.0 or color[3] == 0) return;
        const atlas = self.text_atlas orelse return;
        if (self.culls(Bounds.fromLogical(box))) return;
        self.joinScissor();
        self.text_instances.ensureUnusedCapacity(self.allocator, 1) catch self.markTruncated();
        const first = self.text_instances.items.len;
        const raw_ink = atlas.appendShapeInstance(self.allocator, &self.text_instances, name, box.x, box.y, box.w, box.h, color, self.px_scale) orelse return;
        self.finishTextRun(first, raw_ink);
    }

    /// Queues an externally shaped glyph run (e.g. from HarfBuzz/RTL/custom shaping) through the
    /// shared instanced text lane with active Addressable Frame owner/clip/group tagging.
    pub fn queueShapedText(self: *Renderer, glyphs: []const text_mod.ShapedGlyph, x: f32, y: f32, box_h: f32, style: TextStyle) void {
        if (!self.frameOpen("queueShapedText") or glyphs.len == 0) return;
        const atlas = self.text_atlas orelse return;
        // No early cull: offsets and signed advances can put the ink anywhere. `finishTextRun()` culls it.
        self.joinScissor();
        self.text_instances.ensureUnusedCapacity(self.allocator, glyphs.len) catch self.markTruncated();
        const first = self.text_instances.items.len;
        const raw_ink = atlas.appendShapedGlyphs(self.allocator, &self.text_instances, glyphs, x, y, box_h, style.font_id, style.font_size, style.color, self.px_scale) orelse return;
        self.finishTextRun(first, raw_ink);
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

    /// True when any part of `box` lies inside the active Clay clip and the canvas. Lets
    /// `CustomPass.emit` skip the work for offscreen elements; the `queue*` calls cull by themselves.
    /// Inside a group everything counts as visible, because the group may still move into view.
    pub fn isVisible(self: *const Renderer, box: viewport_mod.LogicalRect) bool {
        return box.w > 0.0 and box.h > 0.0 and !self.culls(Bounds.fromLogical(box));
    }

    /// Queues `instance` (one or more whole `pass.instance_stride`-byte instances) for `pass`.
    /// `bounds` is the logical area the instances can touch: it drives clip culling and
    /// overlap-aware batching, so it must cover everything `pass.draw` will paint for them.
    /// Instances of the same `pass` merge into one `PassRun` until paint order forces a split.
    pub fn queuePassInstance(self: *Renderer, pass: *const pass_mod.CustomPass, bounds: viewport_mod.LogicalRect, instance: []const u8) void {
        _ = self.queuePassInstanceChecked(pass, bounds, instance);
    }

    /// `queuePassInstance()` that reports whether the instances were accepted. False when they were
    /// culled by the clip, dropped out of memory, or rejected as a caller error.
    pub fn queuePassInstanceChecked(self: *Renderer, pass: *const pass_mod.CustomPass, box: viewport_mod.LogicalRect, instance_bytes: []const u8) bool {
        const b = self.passBounds("queuePassInstance", pass, box, instance_bytes) orelse return false;
        return self.appendPassInstance(pass, b, instance_bytes, &.{}, &.{});
    }

    /// Queues instances that sample up to 8 textures from `self.textures`. Each `tex_keys[i]` is
    /// resolved to a slot `0..7` of the current `PassRun`, written to `out_slots[i]`; a run that
    /// would need more than 8 distinct textures is split automatically. Kiln binds slot `n` to
    /// texture unit `1 + n` before calling `pass.draw`.
    ///
    /// `out_slots` is written before `instance_bytes` is copied, so point it at the slot field of
    /// the instance itself:
    ///
    ///     var inst = Instance{ .rect = ..., .slots = undefined };
    ///     _ = r.queuePassInstanceTextured(pass, box, std.mem.asBytes(&inst), &.{ "a", "b" }, inst.slots[0..2]);
    ///
    /// Returns false, queueing nothing, when the box is culled, a key is unknown, memory ran out, or
    /// the arguments are invalid (more than 8 keys, or `out_slots` shorter than `tex_keys`).
    pub fn queuePassInstanceTextured(
        self: *Renderer,
        pass: *const pass_mod.CustomPass,
        box: viewport_mod.LogicalRect,
        instance_bytes: []const u8,
        tex_keys: []const []const u8,
        out_slots: []u8,
    ) bool {
        const b = self.passBounds("queuePassInstanceTextured", pass, box, instance_bytes) orelse return false;
        if (tex_keys.len > IMAGE_SLOTS or out_slots.len < tex_keys.len) {
            misuse("queuePassInstanceTextured() ignored: needs at most 8 tex_keys and one out_slots byte per key");
            return false;
        }
        // Even an unresolved key is a dependency: uploading it later must invalidate the replay.
        self.has_texture_deps = true;
        var ids: [IMAGE_SLOTS]u32 = undefined;
        for (tex_keys, ids[0..tex_keys.len]) |key, *id| {
            id.* = (self.textures.lookup(key) orelse return false).tex_id;
        }
        return self.appendPassInstance(pass, b, instance_bytes, ids[0..tex_keys.len], out_slots);
    }

    /// Validates a pass submission. Null when it must not be queued (misuse or culled).
    fn passBounds(self: *const Renderer, comptime what: []const u8, pass: *const pass_mod.CustomPass, box: viewport_mod.LogicalRect, bytes: []const u8) ?Bounds {
        if (!self.frameOpen(what)) return null;
        const stride: usize = pass.instance_stride;
        if (stride == 0 or stride % 4 != 0 or pass.draw == null) {
            misuse(what ++ "() ignored: pass needs a draw callback and an instance_stride that is a non-zero multiple of 4");
            return null;
        }
        if (bytes.len == 0 or bytes.len % stride != 0) {
            misuse(what ++ "() ignored: instance length is not a whole number of instance_stride bytes");
            return null;
        }
        const b = Bounds.fromLogical(box);
        const culled = if (pass.use_gpu_clip) self.culls(b) else self.isClipped(b);
        return if (box.w > 0.0 and box.h > 0.0 and !culled) b else null;
    }

    fn flushIfPassRunChanged(self: *Renderer, pass: *const pass_mod.CustomPass, clip_for_run: u32) void {
        const active = self.pass_batch_pass orelse return;
        if (active != pass) return self.flushFor(.pass_switch);
        const clip_differs = if (pass.use_gpu_clip) self.pass_batch_clip != clip_for_run else self.passClipDiffers();
        if (clip_differs) self.flushFor(.clip);
    }

    fn makePassMark(self: *Renderer, b: Bounds, gpu: bool) PassMark {
        if (!gpu) return .{ .box = b, .owner = self.ownerFor(0, 0) };
        const meta = self.instanceMeta(0);
        return .{ .box = b, .owner = frame_tables.metaOwner(meta), .clip_id = meta[2], .group_id = meta[3], .gpu_clip = true };
    }

    fn appendPassInstance(self: *Renderer, pass: *const pass_mod.CustomPass, b: Bounds, bytes: []const u8, tex: []const u32, out_slots: []u8) bool {
        if (pass.retention == .dynamic) self.has_dynamic_pass = true;
        self.has_texture_deps = true;
        const gpu = pass.use_gpu_clip;
        const group: u8 = if (gpu) self.active_group else 0;
        const clip_for_run: u32 = if (gpu) self.builtinScissor() else self.active_clip;

        // One pass pointer and one hardware scissor per run; text already pending under this instance
        // must draw first.
        self.flushIfPassRunChanged(pass, clip_for_run);
        const ink = if (gpu) self.inkBounds(b) else if (self.clip_moves) b else b.intersect(self.visible_bounds);
        const key = self.boundsTileKey(ink);
        if (self.text_layer.hasOtherGroup(group)) self.flushFor(.group) else if (self.text_layer.overlaps(ink, key)) self.flushFor(.overlap);
        self.pass_bytes.ensureUnusedCapacity(self.allocator, bytes.len) catch {
            self.markTruncated();
            return false;
        };
        self.pass_marks.ensureUnusedCapacity(self.allocator, 1) catch {
            self.markTruncated();
            return false;
        };
        if (!self.pass_batch_textures.assign(tex, out_slots)) {
            self.flushFor(.texture_slots);
            _ = self.pass_batch_textures.assign(tex, out_slots); // at most 8 always fit an empty run
        }
        self.pass_bytes.appendSliceAssumeCapacity(bytes);
        self.pass_marks.appendAssumeCapacity(self.makePassMark(b, gpu));
        self.pass_batch_pass = pass;
        self.pass_batch_clip = clip_for_run;
        self.pass_batch_count += @intCast(bytes.len / pass.instance_stride);
        self.pass_layer.join(group);
        if (!self.pass_layer.insert(self.allocator, ink, key)) self.flushFor(.layer_oom);
        return true;
    }

    /// Whether the active clip needs another scissor than the open pass run, in this pose or a later one.
    fn passClipDiffers(self: *const Renderer) bool {
        if (self.pass_batch_clip == self.active_clip) return false;
        if (self.clip_moves or self.clips.source(self.pass_batch_clip).movable) return true;
        return !std.meta.eql(self.clips.pixels(self.pass_batch_clip), self.clips.pixels(self.active_clip));
    }

    // -------------------------------------------------------------------------
    // Transform / opacity groups: motion without layout
    // -------------------------------------------------------------------------

    /// Tags a Clay element with a group (`0` removes the tag) from the next `render()` on. When
    /// rendering a live Clay layout, the tag automatically propagates through the entire element
    /// subtree (whether or not the container has `.clip`), including borders, `betweenChildren`
    /// dividers, wrapped text lines, images, nested clips, and attached floating roots. For synthetic
    /// render-command arrays built outside Clay, the tag covers the element itself and any `.clip`
    /// subtree it opens. A group splits the batch around it wherever text or images painted before it
    /// could end up underneath.
    ///
    /// Groups move the rect, scrim, image, text lanes, and opt-in `CustomPass`es (`use_gpu_clip = true`).
    /// Default consumer drawing (`use_gpu_clip = false` `CustomPass`es, viewports, `app_custom`, alpha
    /// holes) stays where the layout put it, though a clip that moves still cuts it. Groups do not nest:
    /// the innermost tag wins. Semantic bounds and hit-testing keep describing the layout;
    /// `collectPrivateMaskRects()` follows `.secret` and `.hidden` content to where it is painted.
    pub fn setElementGroup(self: *Renderer, elem_id: u32, group_id: u8) !void {
        const rested = try self.groups.tag(self.allocator, elem_id, group_id) orelse return;
        self.clips.moveGroup(rested, &self.groups);
    }

    /// Group set by `setElementGroup()` or handed out by `beginGroup()` for `elem_id`, or null.
    pub fn findGroupForElement(self: *const Renderer, elem_id: u32) ?u8 {
        return self.groups.find(elem_id);
    }

    /// Puts everything queued until the matching `popGroup()` into `group_id` (`0` = no group). Only
    /// valid inside `CustomPass.emit`. A group may stay open across elements and ends at the latest
    /// with the Clay clip it was opened in, or with the frame.
    pub fn pushGroup(self: *Renderer, group_id: u8) void {
        if (!self.frameOpen("pushGroup")) return;
        if (self.group_depth == GROUP_STACK_MAX) return self.markTruncated();
        self.group_stack[self.group_depth] = self.active_group;
        self.group_depth += 1;
        self.active_group = group_id;
        self.cmd_owner = 0;
    }

    pub fn popGroup(self: *Renderer) void {
        if (!self.frameOpen("popGroup") or self.group_depth == 0) return;
        self.group_depth -= 1;
        self.active_group = self.group_stack[self.group_depth];
        self.cmd_owner = 0;
    }

    /// `pushGroup()` with a group Kiln picks for `clay_id` and keeps across frames. Returns the id to patch
    /// later, also available from `findGroupForElement()`; `0` (content stays ungrouped) when all 255 are
    /// taken. Pair it with `endGroup()`, and release the group with `setElementGroup(clay_id, 0)`.
    pub fn beginGroup(self: *Renderer, clay_id: u32) u8 {
        const g = (self.groups.scope(self.allocator, clay_id) catch null) orelse 0;
        self.pushGroup(g);
        return g;
    }

    pub fn endGroup(self: *Renderer) void {
        self.popGroup();
    }

    /// Moves a group: canvas position `p` maps to `pivot + (p - pivot) * s + t`. Draw it with
    /// `replayPatched()`, which then uploads 32 bytes per moved group or clip and no instances. The pose
    /// also survives a full `render()`. Returns whether a retained frame exists to replay (the pose is
    /// stored either way); false without storing for group 0 and non-finite values.
    pub fn patchGroupTransform(self: *Renderer, group_id: u8, tx: f32, ty: f32, sx: f32, sy: f32, pivot_x: f32, pivot_y: f32) bool {
        for ([_]f32{ tx, ty, sx, sy, pivot_x, pivot_y }) |v| if (!std.math.isFinite(v)) return false;
        const pose = frame_tables.GroupEntry{
            .xform = .{ tx, ty, sx, sy },
            .style = .{ self.groups.entries[group_id].alpha(), pivot_x, pivot_y, 0 },
        };
        return self.patchGroup("patchGroupTransform", group_id, pose, true);
    }

    /// Multiplies the alpha of every instance in the group by `alpha` (clamped to `0..1`), with the same
    /// replay and return rules as `patchGroupTransform()`. There is no offscreen layer: overlapping
    /// children of a translucent group show through each other.
    pub fn patchGroupOpacity(self: *Renderer, group_id: u8, alpha: f32) bool {
        if (!std.math.isFinite(alpha)) return false;
        var pose = self.groups.entries[group_id];
        pose.style[0] = std.math.clamp(alpha, 0.0, 1.0);
        return self.patchGroup("patchGroupOpacity", group_id, pose, false);
    }

    fn patchGroup(self: *Renderer, comptime what: []const u8, group_id: u8, pose: frame_tables.GroupEntry, moves: bool) bool {
        if (group_id == 0 or (!self.frame_open and self.busy(what))) return false;
        if (self.groups.set(group_id, pose) and moves) self.clips.moveGroup(group_id, &self.groups);
        return self.has_retained_frame;
    }

    /// Rounds the corners (`tl, tr, br, bl` in logical px) of the clip a Clay `.clip` element opens, from
    /// the next `render()` on; null restores the plain rect. Applies to the rect, scrim, image, text
    /// lanes, and opt-in `CustomPass`es (`use_gpu_clip = true`). Default consumer drawing and clips past
    /// the 255 the GPU table holds keep the rectangular scissor.
    /// Clips nested inside stay within the rounding. One that cuts through a rounded corner, or moves apart
    /// from it, takes a batch of its own and has its own corners square.
    pub fn setElementClipRadii(self: *Renderer, elem_id: u32, radii: ?[4]f32) !void {
        if (elem_id == 0) return;
        if (radii) |r| try self.clip_radii.put(self.allocator, elem_id, r) else _ = self.clip_radii.remove(elem_id);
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
        self.markPatched(1, slot);
    }

    /// Updates a retained SDF rect's progress/meter fill fraction and accent color in-place.
    /// Ignored when no retained frame is active or while a frame is being built/replayed.
    pub fn patchRectFillFraction(self: *Renderer, slot: usize, fill_frac: f32, accent: [4]u8) void {
        const inst = self.editableRect("patchRectFillFraction", slot) orelse return;
        inst.params[1] = fill_frac;
        inst.fill_accent = accent;
        self.markPatched(1, slot);
    }

    /// Recolors every retained rect, image, and glyph painted by `owner_id` (see `findOwner()` and
    /// `ExplainHit.owner_id`) for `replayPatched()`: the fill of a rect, or its border when it has no fill,
    /// the tint of an image, and the color of text. Returns how many instances it matched.
    pub fn patchInstanceColor(self: *Renderer, owner_id: u16, color: [4]u8) usize {
        if (owner_id == 0 or self.busy("patchInstanceColor")) return 0;
        if (!self.has_retained_frame) {
            misuse("patchInstanceColor() ignored: no valid retained frame; call render() first");
            return 0;
        }
        var matched: usize = 0;
        for (self.rect_instances.items, 0..) |*inst, i| {
            if (frame_tables.metaOwner(inst.meta) != owner_id) continue;
            matched += 1;
            if (inst.color_top[3] == 0 and inst.color_bottom[3] == 0 and inst.geometry[3] > 0.0) {
                self.recolor(1, i, &inst.border_color, color);
            } else {
                self.recolor(1, i, &inst.color_top, color);
                self.recolor(1, i, &inst.color_bottom, color);
            }
        }
        for (self.image_instances.items, 0..) |*inst, i| {
            if (frame_tables.metaOwner(inst.meta) != owner_id) continue;
            matched += 1;
            self.recolor(2, i, &inst.tint, color);
        }
        for (self.text_instances.items, 0..) |*inst, i| {
            if (inst.ownerId() != owner_id) continue;
            matched += 1;
            self.recolor(0, i, &inst.color, color);
        }
        return matched;
    }

    fn recolor(self: *Renderer, lane: usize, index: usize, field: *[4]u8, color: [4]u8) void {
        if (std.mem.eql(u8, field, &color)) return;
        field.* = color;
        self.markPatched(lane, index);
    }

    /// Records an edited instance of lane `0..2` (glyphs, rects, images) for `replayPatched()`.
    fn markPatched(self: *Renderer, lane: usize, index: usize) void {
        for (&self.vbo_slots) |*slot| {
            if (slot.frame_version == self.retained_vbo_version) slot.patched[lane].mark(@intCast(index));
        }
        self.vbo_dirty = true;
    }

    /// Owner id of the instances painted by a Clay element in the retained frame, or null.
    pub fn findOwner(self: *const Renderer, clay_id: u32) ?u16 {
        return if (self.has_retained_frame and !self.in_frame) self.owners.find(clay_id) else null;
    }

    /// Replays the retained GPU draw list after patches, skipping Clay layout and batch construction and
    /// uploading only what changed: dirty UBO ranges on group patches, and on VBO patches either dirty
    /// instance ranges (Linux/Android/Windows) or an orphaned unsynchronized map (macOS), rotating the
    /// VBO ring whenever no `CustomPass` holds a `PassRun.vbo` reference. Preserves `transparent_clear`
    /// from the last `render()`.
    pub fn replayPatched(self: *Renderer, clear_color: [4]f32) void {
        self.replay("replayPatched", .{ .clear_color = clear_color, .rerun_viewports = false }, true);
    }

    /// `replayPatched()` with a live clock and viewport reruns, see `replayStableEx()`.
    pub fn replayPatchedEx(self: *Renderer, params: ReplayParams) void {
        self.replay("replayPatchedEx", params, true);
    }

    /// Moves the retained viewports to the current frame clock and, when asked, runs the `prepare()`
    /// of those without a reusable result. Their layout boxes cannot have changed since `render()`, but
    /// their clips may have moved with a group.
    fn refreshViewports(self: *Renderer, rerun: bool) void {
        for (self.prepared_viewports.items) |*vp| {
            vp.ctx.time_secs = self.frame_time_secs;
            vp.ctx.dt_secs = self.frame_dt_secs;
            vp.ctx.frame_index = self.frame_index;
            self.syncViewportClip(vp, vp.clip_id);
            if (rerun) vp.result = self.resolveViewportComposite(.{ .id = vp.id, .hooks = vp.hooks, .retention = vp.retention }, vp.ctx);
        }
    }

    fn replay(self: *Renderer, comptime what: []const u8, params: ReplayParams, comptime patch: bool) void {
        if (self.busy(what)) return;
        if (!self.has_retained_frame) {
            misuse(what ++ "() ignored: no valid retained frame; call render() first");
            return;
        }
        self.in_frame = true;
        defer self.in_frame = false;
        self.beginDiagnostics(self.replayInvalidationCause());
        if (params.time_secs) |t| self.frame_time_secs = t;
        if (params.dt_secs) |dt| self.frame_dt_secs = dt;
        if (params.frame_index) |i| self.frame_index = i;
        // Viewport hooks and `CustomPass.draw` may replace textures that retained draws still name:
        // those stay alive until this replay ends, so only earlier changes make the names stale.
        self.textures.beginFrameDeferDeletes();
        defer self.textures.flushDeferredDeletes(true);
        const skip_textured = self.texturesMutated();
        // The host may have run any GL between frames (texture uploads, its own scissor, ...).
        self.restoreBaselineGlState();
        self.refreshViewports(params.rerun_viewports);
        const uploads: FrameUploads = if (patch) .{
            .vbo = if (self.vbo_dirty) .patched else .none,
            .clips = .moved,
            .groups = true,
        } else .{};
        if (uploads.vbo != .none) {
            if (self.pass_bytes.items.len == 0) {
                self.frame_ring_idx = (self.frame_ring_idx + 1) % FRAME_RING_SLOTS;
            }
            self.vbo_dirty = false;
        }
        self.clear(params.clear_color, self.last_transparent_clear);
        self.setBlend(true);
        self.submitFrame(uploads, true, skip_textured);
        self.setScissor(false);
    }

    fn findCachedViewport(self: *const Renderer, id: u32) ?usize {
        for (self.cached_viewports.items, 0..) |entry, idx| {
            if (entry.id == id) return idx;
        }
        return null;
    }

    /// Runs the `prepare()` of every viewport under the clip the paint walk will give it. Clips are
    /// resolved with the same table and groups as that walk, which then records them again.
    fn prepareViewports(self: *Renderer, list: []const clay.Clay_RenderCommand, params: RenderFrameParams) void {
        const found = for (list) |*cmd| {
            if (viewportOf(cmd) != null) break true;
        } else false;
        if (!found) return;
        var scopes = ClipScopes{};
        for (list, 0..) |*cmd, ci| {
            switch (cmd.commandType) {
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START => {
                    const outer_group = self.active_group;
                    if (self.cmdGroupAt(ci, cmd.id)) |g| self.active_group = g;
                    self.openClip(&scopes, cmd, outer_group);
                },
                clay.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END => self.closeClip(&scopes),
                else => if (viewportOf(cmd)) |gv| self.prepareOneViewport(cmd.id, cmd.boundingBox, gv, params),
            }
        }
        self.clips.reset(self.canvas());
        self.active_group = 0;
        self.setActiveClip(0);
    }

    fn viewportOf(cmd: *const clay.Clay_RenderCommand) ?viewport_mod.GpuViewport {
        if (cmd.commandType != clay.CLAY_RENDER_COMMAND_TYPE_CUSTOM) return null;
        const raw_ptr = cmd.renderData.custom.customData orelse return null;
        const elem: *const custom.CustomElement = @ptrCast(@alignCast(raw_ptr));
        return if (elem.kind == .gpu_viewport) elem.payload.gpu_viewport else null;
    }

    /// Points `vp` at clip `index` as it is resolved now.
    fn syncViewportClip(self: *const Renderer, vp: *PreparedViewport, index: u32) void {
        vp.clip_id = index;
        vp.ctx.clip = clipToPixelRect(self.clips.pixels(index));
        vp.logical_clip = self.logicalClip(index);
    }

    fn logicalClip(self: *const Renderer, index: u32) ?viewport_mod.LogicalRect {
        if (index == 0) return null;
        const b = self.clips.source(index).resolved;
        return .{ .x = b[0], .y = b[1], .w = @max(0.0, b[2] - b[0]), .h = @max(0.0, b[3] - b[1]) };
    }

    fn prepareOneViewport(
        self: *Renderer,
        elem_id: u32,
        bb: clay.Clay_BoundingBox,
        gv: viewport_mod.GpuViewport,
        params: RenderFrameParams,
    ) void {
        if (gv.retention == .dynamic) self.has_dynamic_viewport = true;
        self.registerTeardown(gv.hooks);

        const box = boxRect(bb);
        const logical_clip = self.logicalClip(self.active_clip);
        const vp_ctx = viewport_mod.ViewportContext{
            .logical = box,
            .physical = self.logicalToPixelRect(box),
            .clip = clipToPixelRect(self.clips.pixels(self.active_clip)),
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
            .retention = gv.retention,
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
        const px = self.canvas().toPixels(.{ r.x, r.y, r.x + r.w, r.y + r.h });
        return .{ .x = px[0], .y = px[1], .w = px[2], .h = px[3] };
    }

    fn queueCustom(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, elem: *const custom.CustomElement, next_vp_idx: *usize) void {
        switch (elem.kind) {
            .sdf_rect => self.drawSdfRect(bb, elem_id, sdfStyleFromCustom(elem.payload.sdf_rect)),
            .scrim => self.drawScrim(bb, elem_id, elem.payload.scrim),
            .alpha_hole => if (elem.payload.alpha_hole.active) self.queueDraw(.{ .hole = .{ .box = boxRect(bb), .owner = self.ownerFor(elem_id, 0) } }),
            .gpu_viewport => {
                // Same paint order as `prepareViewports()`, minus any entry it had to drop.
                const idx = next_vp_idx.*;
                if (idx < self.prepared_viewports.items.len and self.prepared_viewports.items[idx].elem_id == elem_id) {
                    next_vp_idx.* += 1;
                    self.syncViewportClip(&self.prepared_viewports.items[idx], self.active_clip);
                    self.queueDraw(.{ .viewport_idx = idx });
                }
            },
            .app_custom => self.queueDraw(.{ .app_custom = .{
                .box = boxRect(bb),
                .cb = elem.payload.app_custom,
                .owner = self.ownerFor(elem_id, 0),
            } }),
            .pass => self.emitPass(bb, elem_id, elem.payload.pass),
        }
    }

    noinline fn emitPass(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, ref: custom.CustomPassRef) void {
        if (ref.pass.retention == .dynamic) self.has_dynamic_pass = true;
        if (ref.pass.draw != null) self.has_texture_deps = true;
        const frame = self.passFrame(self.clips.pixels(self.active_clip), false, true);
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

    /// Queues an op that cannot share a batch, under the exact hardware scissor of the active clip.
    fn queueDraw(self: *Renderer, op: DrawOp) void {
        self.flushFor(.non_batched);
        self.setListScissor(self.active_clip);
        self.appendDrawOp(op);
        self.closeBatch(.non_batched);
    }

    fn appendDrawOp(self: *Renderer, op: DrawOp) void {
        const batch: u16 = @intCast(@min(self.batch_reasons.items.len, std.math.maxInt(u16)));
        self.draw_batches.append(self.allocator, batch) catch return self.markTruncated();
        self.draw_list.append(self.allocator, op) catch {
            self.draw_batches.items.len -= 1;
            self.markTruncated();
        };
    }

    /// Records the hardware scissor the next op needs, if it is not already active.
    fn setListScissor(self: *Renderer, clip: u32) void {
        if (self.list_scissor == clip) return;
        self.appendDrawOp(.{ .clip = clip });
        self.list_scissor = clip;
    }

    /// Clay derives a fresh id for every text line and border, so their owners need no lookup.
    inline fn ownCommand(self: *Renderer) void {
        if (self.cmd_clay_id != 0) self.cmd_owner = self.owners.add(self.allocator, self.cmd_clay_id, self.cmd_clay_id, self.active_group);
    }

    /// Owner id for a primitive queued under `elem_id`, or under the current Clay command when 0.
    inline fn ownerFor(self: *Renderer, elem_id: u32, group: u8) u16 {
        if (elem_id == 0 and group == self.active_group) {
            if (self.cmd_owner != 0) return self.cmd_owner;
            const id = self.owners.assign(self.allocator, self.cmd_clay_id, self.cmd_clay_id, group);
            self.cmd_owner = id;
            return id;
        }
        return self.owners.assign(self.allocator, if (elem_id != 0) elem_id else self.cmd_clay_id, self.cmd_clay_id, group);
    }

    inline fn instanceMeta(self: *Renderer, elem_id: u32) [4]u8 {
        const mask = self.clips.source(self.active_clip).mask;
        const clip: u8 = if (mask < self.gpu_clip_limit) @intCast(mask) else 0;
        return frame_tables.packMeta(self.ownerFor(elem_id, self.active_group), clip, self.active_group);
    }

    /// Area a built-in primitive can reach while this frame is retained: what its clip leaves of it, or
    /// all of it when the primitive or the clip moves with a group.
    inline fn inkBounds(self: *const Renderer, b: Bounds) Bounds {
        return if (self.active_clip == 0 or self.active_group != 0 or self.clip_moves) b else b.intersect(self.visible_bounds);
    }

    /// Hardware scissor the built-in lanes need under the active clip: 0 when a shader entry covers it.
    inline fn builtinScissor(self: *const Renderer) u32 {
        const clip = self.active_clip;
        return if (clip < self.gpu_clip_limit and !self.clips.needsScissor(clip)) 0 else clip;
    }

    /// Closes the open batch if its built-in lanes need another hardware scissor than the active clip.
    inline fn joinScissor(self: *Renderer) void {
        const scissor = self.builtinScissor();
        if (scissor == self.batch_scissor) return;
        if (self.builtinPending()) self.flushFor(.clip);
        self.batch_scissor = scissor;
    }

    inline fn pushSdfInstance(self: *Renderer, rect: [4]f32, quad: Bounds, bb: clay.Clay_BoundingBox, elem_id: u32, margin: f32, s: SdfStyle) void {
        self.joinScissor();
        // All later lanes test the same outer bounds. Only text can sit inside a hollow border.
        if (self.text_layer.extent != null or self.image_layer.extent != null or self.pass_layer.extent != null) {
            const group = self.active_group;
            if (self.text_layer.hasOtherGroup(group) or self.image_layer.hasOtherGroup(group) or self.pass_layer.hasOtherGroup(group)) {
                self.flushFor(.group);
            } else if (self.rectHitsLaterLane(quad, bb, margin, s)) self.flushFor(.overlap);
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
            .radii_q = frame_tables.packRadii(s.radii),
            .color_top = s.col_top,
            .color_bottom = s.col_bot,
            .border_color = s.border_col,
            .glow = s.glow,
            .glow_offset = s.glow_offset,
            .params = .{ s.glow_spread, s.fill_frac },
            .fill_accent = s.fill_accent,
            .flags = .{ @backingInt(s.mode), s.glow_scale[0], s.glow_scale[1], 0 },
            .meta = self.instanceMeta(elem_id),
        });
        self.rect_elem_ids.appendAssumeCapacity(elem_id);
    }

    inline fn rectHitsLaterLane(self: *const Renderer, quad: Bounds, bb: clay.Clay_BoundingBox, margin: f32, s: SdfStyle) bool {
        const bounds = self.inkBounds(quad);
        const key = self.boundsTileKey(bounds);
        const hollow = self.text_layer.extent != null and s.col_top[3] == 0 and
            s.col_bot[3] == 0 and
            s.glow[3] == 0 and
            s.fill_frac <= 0.001 and
            s.border_w > 0.0;
        const hits_text = if (hollow)
            self.borderOverlapsText(bb, margin, s.border_w, s.radii, bounds, key)
        else
            self.text_layer.overlaps(bounds, key);
        return hits_text or self.image_layer.overlaps(bounds, key) or self.pass_layer.overlaps(bounds, key);
    }

    fn drawClayRect(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, col: [4]u8, radii: [4]f32) void {
        const margin: f32 = 1.5;
        const rect = [4]f32{ bb.x - margin, bb.y - margin, bb.width + margin * 2.0, bb.height + margin * 2.0 };
        const bounds = Bounds.fromRect(rect);
        if (self.culls(bounds)) return;
        self.pushSdfInstance(rect, bounds, bb, elem_id, margin, .{ .col_top = col, .col_bot = col, .radii = radii });
    }

    /// Equal widths draw as one rounded SDF ring. Otherwise each pixel belongs to exactly one owner:
    /// square corners use 4 non-overlapping strips; rounded corners draw one scissored SDF corner arc
    /// per active corner with straight strips tiled cleanly between the corner extents.
    fn drawClayBorder(self: *Renderer, bb: clay.Clay_BoundingBox, bd: *const clay.Clay_BorderRenderData) void {
        const col = clayColorU8(bd.color);
        const w = bd.width;
        if (col[3] == 0 or @max(w.left, w.right, w.top, w.bottom) == 0) return;
        const radii = [4]f32{ bd.cornerRadius.topLeft, bd.cornerRadius.topRight, bd.cornerRadius.bottomRight, bd.cornerRadius.bottomLeft };
        const first = self.rect_instances.items.len;
        self.ownCommand();
        self.drawBorderShapes(bb, w, radii, col);
        if (self.border_decls.items.len == self.border_decls.capacity) {
            self.border_decls.ensureUnusedCapacity(self.allocator, 1) catch return self.markTruncated();
        }
        self.border_decls.appendAssumeCapacity(.{
            .clay_id = self.cmd_clay_id,
            .box = .{ bb.x, bb.y, bb.x + bb.width, bb.y + bb.height },
            .widths = .{ w.left, w.top, w.right, w.bottom },
            .radii_q = frame_tables.packRadii(radii),
            .clip_id = self.active_clip,
            .group_id = self.active_group,
            .first = @intCast(first),
            .end = @intCast(self.rect_instances.items.len),
        });
    }

    fn drawBorderShapes(self: *Renderer, bb: clay.Clay_BoundingBox, w: clay.Clay_BorderWidth, radii: [4]f32, col: [4]u8) void {
        if (w.left == w.right and w.top == w.bottom and w.left == w.top) {
            return self.drawSdfRect(bb, 0, .{ .border_col = col, .border_w = @floatFromInt(w.left), .radii = radii });
        }
        const extents = self.drawAsymmetricCorners(bb, w, radii, col);
        for (borderStripsTiled(bb, w, extents)) |strip| {
            if (strip.width > 0.0 and strip.height > 0.0) self.drawClayRect(strip, 0, col, @splat(0.0));
        }
    }

    /// Draws each active rounded corner once at `min(adj_x, adj_y)` clipped to a device-pixel-aligned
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
        const saved = self.active_clip;
        for (specs, 0..) |c, idx| {
            if (c.r <= 0.0) continue;
            const bw = @min(c.wx, c.wy);
            if (bw == 0) {
                ext[idx] = .{ c.r, c.r };
                continue;
            }
            const sx = @min(@max(c.r, @as(f32, @floatFromInt(c.wx))), bb.width * 0.5);
            const sy = @min(@max(c.r, @as(f32, @floatFromInt(c.wy))), bb.height * 0.5);
            // Snap the inner split boundary to a device pixel so the corner clip and adjacent strip meet cleanly.
            const raw_split_x = if (idx == 1 or idx == 2) c.rx - sx else c.rx + sx;
            const raw_split_y = if (idx == 2 or idx == 3) c.ry - sy else c.ry + sy;
            const split_x = @round(raw_split_x * scale) / scale;
            const split_y = @round(raw_split_y * scale) / scale;
            ext[idx] = .{ @abs(split_x - c.rx), @abs(split_y - c.ry) };
            const x0 = @min(c.rx, split_x);
            const x1 = @max(c.rx, split_x);
            const y0 = @min(c.ry, split_y);
            const y1 = @max(c.ry, split_y);
            self.pushClip(.{ .local = .{ x0, y0, x1, y1 }, .internal = true });
            self.drawSdfRect(bb, 0, .{ .border_col = col, .border_w = @floatFromInt(bw), .radii = radii });
            self.setActiveClip(saved);
        }
        return ext;
    }

    fn drawSdfRect(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, s: SdfStyle) void {
        var margin: f32 = 1.5;
        if (s.glow[3] != 0) {
            margin = @max(s.glow_spread, 4.0);
            // The falloff reaches zero at 1.15x the spread. A centred glow keeps its tighter quad.
            if (s.glow_offset[0] != 0.0 or s.glow_offset[1] != 0.0) margin *= 1.15;
        }
        const rect = sdfQuad(bb, margin, s.glow_offset);
        const bounds = Bounds.fromRect(rect);
        if (self.culls(bounds)) return;
        self.pushSdfInstance(rect, bounds, bb, elem_id, margin, s);
    }

    /// Scrims share the rect lane: one more `SdfInstance` with hard edges and no margin.
    fn drawScrim(self: *Renderer, bb: clay.Clay_BoundingBox, elem_id: u32, sg: custom.ScrimGradient) void {
        if (!self.isVisible(boxRect(bb))) return;
        const rect = [4]f32{ bb.x, bb.y, bb.width, bb.height };
        self.pushSdfInstance(rect, Bounds.fromRect(rect), bb, elem_id, 0.0, .{
            .col_top = floatColorU8(sg.color_top),
            .col_bot = floatColorU8(sg.color_bottom),
            .mode = if (sg.horizontal) .scrim_horizontal else .scrim_vertical,
        });
    }

    fn drawText(self: *Renderer, str: []const u8, x: f32, y: f32, box_h: f32, font_id: u16, font_size: u16, letter_spacing: u16, color: [4]u8) void {
        const atlas = self.text_atlas orelse return;
        // Fast conservative vertical cull before shaping glyphs
        if (self.culls(.{ .x0 = x - 16.0, .y0 = y - 16.0, .x1 = std.math.inf(f32), .y1 = y + box_h + 16.0 })) return;

        self.joinScissor();

        // The atlas never emits more glyphs than bytes, so a failed reserve is the only way to lose any.
        self.text_instances.ensureUnusedCapacity(self.allocator, str.len) catch self.markTruncated();
        const first = self.text_instances.items.len;
        const raw_ink = atlas.appendGlyphInstancesBoundedDpr(self.allocator, &self.text_instances, str, x, y, box_h, font_id, font_size, letter_spacing, color, self.px_scale) orelse return;
        self.finishTextRun(first, raw_ink);
    }

    fn finishTextRun(self: *Renderer, first: usize, raw_ink: text_mod.TextAtlas.InkBounds) void {
        const ink = Bounds{ .x0 = raw_ink.x0, .y0 = raw_ink.y0, .x1 = raw_ink.x1, .y1 = raw_ink.y1 };
        if (self.culls(ink)) {
            self.text_instances.shrinkRetainingCapacity(first);
            return;
        }
        const meta = self.instanceMeta(0);
        for (self.text_instances.items[first..]) |*inst| inst.meta = meta;
        if (self.text_runs.items.len == self.text_runs.capacity) {
            self.text_runs.ensureUnusedCapacity(self.allocator, 1) catch self.markTruncated();
        }
        if (self.text_runs.items.len < self.text_runs.capacity) {
            self.text_runs.appendAssumeCapacity(.{ .first = @intCast(first), .end = @intCast(self.text_instances.items.len), .ink = ink });
        }
        const painted = self.inkBounds(ink);
        self.text_layer.join(self.active_group);
        if (!self.text_layer.insert(self.allocator, painted, self.boundsTileKey(painted))) self.flushFor(.layer_oom);
    }

    fn drawImage(self: *Renderer, box: viewport_mod.LogicalRect, image: custom.Image, tint: [4]u8, radii: [4]f32) void {
        if (box.w <= 0.0 or box.h <= 0.0 or tint[3] == 0) return;
        const bounds = Bounds.fromLogical(box);
        if (self.culls(bounds)) return;
        self.has_texture_deps = true;
        // Resolving by key every frame keeps the entry's LRU stamp fresh and never trusts a raw
        // GL name across frames.
        const tex = self.textures.lookup(image.key) orelse return;

        // Images are the second lane: pending pass instances or text under this image draw first.
        self.joinScissor();
        const ink = self.inkBounds(bounds);
        const key = self.boundsTileKey(ink);
        const group = self.active_group;
        if (self.pass_layer.hasOtherGroup(group) or self.text_layer.hasOtherGroup(group)) {
            self.flushFor(.group);
        } else if (self.pass_layer.overlaps(ink, key) or self.text_layer.overlaps(ink, key)) {
            self.flushFor(.overlap);
        }

        const inst_idx: u32 = @intCast(self.image_instances.items.len);
        const slot = self.imageSlot(tex.tex_id, inst_idx) orelse return self.markTruncated();
        self.image_instances.append(self.allocator, .{
            .rect = .{ box.x, box.y, box.w, box.h },
            .uv = image.uv,
            .radii_q = frame_tables.packRadii(radii),
            .tint = tint,
            .aux = .{ slot, if (image.premultiplied) 255 else 0, 0, 0 },
            .meta = self.instanceMeta(0),
        }) catch return self.markTruncated();
        self.image_groups.items[self.image_groups.items.len - 1].end = inst_idx + 1;
        self.image_layer.join(group);
        if (!self.image_layer.insert(self.allocator, ink, key)) self.flushFor(.layer_oom);
    }

    /// Texture slot for the next image instance in the open image draw, starting another draw in the same
    /// lane for the first image of the batch or a 9th distinct texture (image draws inside a batch keep
    /// their queue order, so no flush is needed). Null when out of memory.
    fn imageSlot(self: *Renderer, tex_id: gl.GLuint, inst_idx: u32) ?u8 {
        if (self.image_groups.items.len > self.image_group_batch_start) {
            const open = &self.image_groups.items[self.image_groups.items.len - 1];
            if (std.mem.findScalar(gl.GLuint, open.tex[0..open.tex_count], tex_id)) |i| return @intCast(i);
            if (open.tex_count < IMAGE_SLOTS) {
                open.tex[open.tex_count] = tex_id;
                open.tex_count += 1;
                return open.tex_count - 1;
            }
        }
        var group = ImageGroup{ .first = inst_idx, .end = inst_idx, .tex_count = 1 };
        group.tex[0] = tex_id;
        self.image_groups.append(self.allocator, group) catch return null;
        return 0;
    }

    inline fn boundsTileKey(self: *const Renderer, bounds: Bounds) TileKey {
        const Vec = @Vector(4, f32);
        const scaled = Vec{ bounds.x0, bounds.y0, bounds.x1, bounds.y1 } *
            Vec{ self.inv_occ_w, self.inv_occ_h, self.inv_occ_w, self.inv_occ_h };
        // Truncation after clamping to nonnegative coordinates is floor.
        const o: @Vector(4, i32) = @intFromFloat(std.math.clamp(scaled, @as(Vec, @splat(0)), Vec{ 31, 15, 31, 15 }));
        const ox0: u5 = @intCast(o[0]);
        const oy0: u4 = @intCast(o[1]);
        const ox1: u5 = @intCast(o[2]);
        const oy1: u4 = @intCast(o[3]);
        const x0: u3 = @intCast(ox0 >> 2);
        const y0: u3 = @intCast(oy0 >> 1);
        const x1: u3 = @intCast(ox1 >> 2);
        const y1: u3 = @intCast(oy1 >> 1);
        // Intersect the endpoint masks on each axis. Inverted tile ranges yield zero.
        const row = (@as(u8, 0xff) << x0) & (@as(u8, 0xff) >> (7 - x1));
        const column: u64 = 0x0101_0101_0101_0101;
        const rows = (column << (@as(u6, y0) * 8)) & (column >> (@as(u6, 7 - y1) * 8));
        const occ_row = if (ox0 <= ox1 and oy0 <= oy1)
            (@as(u32, 0xFFFF_FFFF) << ox0) & (@as(u32, 0xFFFF_FFFF) >> (31 - ox1))
        else
            0;
        return .{ .tile_mask = rows * row, .row_mask = occ_row, .y0 = oy0, .y1 = oy1 };
    }

    inline fn boundsTileMask(self: *const Renderer, bounds: Bounds) u64 {
        return self.boundsTileKey(bounds).tile_mask;
    }

    fn isClipped(self: *const Renderer, bounds: Bounds) bool {
        if (self.clip_moves) return self.clip_lost;
        const vis = self.visible_bounds;
        return self.clip_lost or vis.x0 >= vis.x1 or vis.y0 >= vis.y1 or !vis.intersects(bounds);
    }

    /// `isClipped()` for the built-in lanes: content of a group is kept, it may still move into view.
    inline fn culls(self: *const Renderer, bounds: Bounds) bool {
        return if (self.active_group != 0) self.clip_lost else self.isClipped(bounds);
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

    noinline fn borderOverlapsText(self: *const Renderer, bb: clay.Clay_BoundingBox, margin: f32, border_w: f32, radii: [4]f32, outer: Bounds, key: TileKey) bool {
        const q = BorderQuery{ .bb = bb, .margin = margin, .border_w = border_w, .radii = radii, .outer = outer };
        return self.text_layer.layerAnyMatch(outer, key, &q, BorderQuery.touchesInk);
    }

    /// Closes the open batch, if anything is pending, and attributes the flush to `cause`.
    fn flushFor(self: *Renderer, cause: FlushCause) void {
        if (!self.batchPending()) return;
        if (self.diagnostics) |d| {
            d.batch_flushes += 1;
            switch (cause) {
                .end_of_frame => {},
                .overlap => d.flush_overlap += 1,
                .clip => d.flush_clip += 1,
                .group => d.flush_group += 1,
                .pass_switch => d.flush_pass_switch += 1,
                .texture_slots => d.flush_texture_slots += 1,
                .non_batched => d.flush_non_batched += 1,
                .layer_oom => d.flush_layer_oom += 1,
            }
        }
        self.flushBatches();
        self.closeBatch(cause);
    }

    fn closeBatch(self: *Renderer, cause: FlushCause) void {
        self.batch_reasons.append(self.allocator, cause) catch self.markTruncated();
    }

    fn batchPending(self: *const Renderer) bool {
        return self.pass_batch_pass != null or self.builtinPending();
    }

    fn builtinPending(self: *const Renderer) bool {
        return self.rect_batch_start != self.rect_instances.items.len or
            self.image_group_batch_start != self.image_groups.items.len or
            self.text_batch_start != self.text_instances.items.len;
    }

    /// Emits the lanes of the open batch in draw order: rects, images, custom pass, text.
    fn flushBatches(self: *Renderer) void {
        const rect_end = self.rect_instances.items.len;
        if (self.rect_batch_start != rect_end) {
            self.setListScissor(self.batch_scissor);
            self.appendDrawOp(.{ .rects = .{ .first = self.rect_batch_start, .end = rect_end } });
            self.rect_batch_start = rect_end;
        }
        const group_end = self.image_groups.items.len;
        if (self.image_group_batch_start != group_end) {
            self.setListScissor(self.batch_scissor);
            for (self.image_group_batch_start..group_end) |gi| {
                self.appendDrawOp(.{ .images = @intCast(gi) });
            }
            self.image_group_batch_start = group_end;
            self.image_layer.clear();
        }
        if (self.pass_batch_pass) |pass| self.flushPassRun(pass);
        const text_end = self.text_instances.items.len;
        if (self.text_batch_start != text_end) {
            self.setListScissor(self.batch_scissor);
            const run_end = self.text_runs.items.len;
            self.appendDrawOp(.{ .text = .{
                .first = self.text_batch_start,
                .end = text_end,
                .runs = .{ .first = self.text_run_batch_start, .end = run_end },
            } });
            self.text_batch_start = text_end;
            self.text_run_batch_start = run_end;
        }
        self.text_layer.clear();
    }

    fn flushPassRun(self: *Renderer, pass: *const pass_mod.CustomPass) void {
        const mark_end = self.pass_marks.items.len;
        self.setListScissor(self.pass_batch_clip);
        self.appendDrawOp(.{ .pass = .{
            .pass = pass,
            .byte_first = self.pass_batch_start,
            .count = self.pass_batch_count,
            .textures = self.pass_batch_textures,
            .marks = .{ .first = self.pass_mark_batch_start, .end = mark_end },
        } });
        self.pass_batch_pass = null;
        self.pass_batch_textures = .{};
        self.pass_batch_start = self.pass_bytes.items.len;
        self.pass_mark_batch_start = mark_end;
        self.pass_batch_count = 0;
        self.pass_layer.clear();
    }

    // -------------------------------------------------------------------------
    // Pixel to paint stack
    // -------------------------------------------------------------------------

    /// Everything the retained frame painted at logical `(x, y)`, bottom to top, including primitives
    /// whose clip removed them there. Reads the retained CPU tables only: no GL calls, no readback.
    ///
    /// `sem` names the hits and applies privacy. Content of a `.hidden` node is left out, also where it
    /// overflows the node or a group moved it; of a `.secret` node only its own outer box is listed, without
    /// color (`CustomPass` instances and text are withheld). Without `sem` nothing is withheld, so pass the
    /// tree whenever the result leaves the process. Free with `ExplainResult.deinit()`.
    pub fn explain(self: *const Renderer, allocator: std.mem.Allocator, x: f32, y: f32, sem: ?*const semantics_mod.SemanticTree) !frame_tables.ExplainResult {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return error.InvalidPoint;
        var hits: std.ArrayList(frame_tables.ExplainHit) = .empty;
        errdefer hits.deinit(allocator);
        var it = try self.paintIterator();
        var map: ?frame_tables.PrivacyMap = if (sem) |tree| try .init(allocator, tree) else null;
        defer if (map) |*m| m.deinit(allocator);
        var redacted = if (sem) |tree| frame_tables.pointIsPrivate(tree, x, y) else false;
        while (it.next()) |item| {
            const sample = self.paintSampleAt(item, x, y) orelse continue;
            const b = item.box;
            var hit = frame_tables.ExplainHit{
                .paint_order = item.paint_order,
                .lane = item.lane,
                .owner_id = item.owner_id,
                .clay_id = item.clay_id,
                .bounds = .{ b[0], b[1], b[2] - b[0], b[3] - b[1] },
                .color_rgba = sample.color,
                .clip_id = item.clip_id,
                .clipped_out = !self.clipKeeps(item, x, y),
                .group_id = item.group_id,
                .batch_index = item.batch_index,
                .flush_reason = self.batch_reasons.items[item.batch_index],
            };
            if (map) |*m| {
                const privacy = m.privacy(.of(item));
                if (privacy != .public and !hit.clipped_out) redacted = true;
                if (!nameHit(m, item, &hit, privacy)) continue;
            }
            try hits.append(allocator, hit);
        }
        return .{
            .x = x,
            .y = y,
            .hits = try hits.toOwnedSlice(allocator),
            .redacted = redacted,
        };
    }

    /// Fills `semantic_id`. Returns false when the hit must be withheld.
    fn nameHit(map: *const frame_tables.PrivacyMap, item: frame_tables.PaintItem, hit: *frame_tables.ExplainHit, privacy: semantics_mod.Privacy) bool {
        const sem = map.sem;
        const nodes = sem.nodes.items;
        const is_text = item.lane == .text;
        switch (privacy) {
            .public => if (frame_tables.nodeForPaint(sem, item.clay_id, item.layout_box, is_text)) |i| {
                // A viewport without an annotation finds the nodes projected into it.
                if (nodes[i].privacy != .hidden) hit.semantic_id = nodes[i].id;
            },
            .secret => {
                const i = frame_tables.nodeForClayId(sem, item.clay_id) orelse return false;
                if (is_text or item.lane == .custom_pass or nodes[i].privacy != .secret) return false;
                hit.semantic_id = nodes[i].id;
                hit.color_rgba = @splat(0);
            },
            .hidden => return false,
        }
        return true;
    }

    /// Checks the paint the retained frame made against what `sem` declares: readable text, no unexpected
    /// clipping, intact borders, and redaction that covers private content. See `paint_contract.zig`.
    pub fn verifyPaintContracts(self: *Renderer, allocator: std.mem.Allocator, sem: *const semantics_mod.SemanticTree, opts: paint_contract.Options) !paint_contract.PaintContractReport {
        return paint_contract.verify(allocator, self, sem, opts);
    }

    /// Walks the retained frame in GPU paint order, one item per rect, image, string, pass submission,
    /// viewport, and callback.
    pub fn paintIterator(self: *const Renderer) !PaintIterator {
        if (self.in_frame) return error.FrameInProgress;
        if (!self.has_retained_frame) return error.NoRetainedFrame;
        return .{ .r = self };
    }

    pub const PaintIterator = struct {
        r: *const Renderer,
        entry: usize = 0,
        sub: usize = 0,
        scissor: u32 = 0,
        order: u32 = 0,

        pub fn next(self: *PaintIterator) ?frame_tables.PaintItem {
            const list = self.r.draw_list.items;
            while (self.entry < list.len) {
                const op = list[self.entry];
                if (op == .clip) self.scissor = op.clip;
                if (self.r.paintItem(op, self.sub)) |found| {
                    var item = found;
                    item.paint_order = self.order;
                    item.batch_index = self.r.draw_batches.items[self.entry];
                    if (self.scissor != 0) item.clip_id = self.scissor; // instances may name an ancestor
                    self.order += 1;
                    self.sub += 1;
                    return item;
                }
                self.entry += 1;
                self.sub = 0;
            }
            return null;
        }
    };

    /// The `sub`-th primitive of a draw op, or null past its end.
    fn paintItem(self: *const Renderer, op: DrawOp, sub: usize) ?frame_tables.PaintItem {
        switch (op) {
            .clip => return null,
            .rects => |s| {
                if (s.first + sub >= s.end) return null;
                const inst = &self.rect_instances.items[s.first + sub];
                const o = sdfOrigin(inst);
                const lane: frame_tables.Lane = if (inst.flags[0] == @backingInt(SdfMode.rect)) .sdf_rect else .scrim;
                return self.instanceItem(lane, s.first + sub, inst.meta, .{ o[0], o[1], o[0] + inst.geometry[0], o[1] + inst.geometry[1] });
            },
            .images => |gi| {
                const g = self.image_groups.items[gi];
                if (g.first + sub >= g.end) return null;
                const inst = &self.image_instances.items[g.first + sub];
                return self.instanceItem(.image, g.first + sub, inst.meta, Bounds.fromRect(inst.rect).toBox());
            },
            .text => |t| {
                if (t.runs.first + sub >= t.runs.end) return null;
                const run = self.text_runs.items[t.runs.first + sub];
                return self.instanceItem(.text, t.runs.first + sub, self.text_instances.items[run.first].meta, run.ink.toBox());
            },
            .pass => |p| {
                if (p.marks.first + sub >= p.marks.end) return null;
                const mark = self.pass_marks.items[p.marks.first + sub];
                return self.instanceItem(.custom_pass, p.marks.first + sub, frame_tables.packMeta(mark.owner, mark.clip_id, mark.group_id), mark.box.toBox());
            },
            else => return if (sub == 0) self.consumerItem(op) else null,
        }
    }

    fn consumerItem(self: *const Renderer, op: DrawOp) ?frame_tables.PaintItem {
        const lane: frame_tables.Lane, const index: usize, const owner: u16, const box: viewport_mod.LogicalRect = switch (op) {
            .hole => |h| .{ .alpha_hole, 0, h.owner, h.box },
            .app_custom => |ac| .{ .app_custom, 0, ac.owner, ac.box },
            .viewport_idx => |i| .{ .gpu_viewport, i, 0, self.prepared_viewports.items[i].ctx.logical },
            else => return null,
        };
        var item = self.instanceItem(lane, index, frame_tables.packMeta(owner, 0, 0), Bounds.fromLogical(box).toBox());
        if (lane == .gpu_viewport) {
            item.clay_id = self.prepared_viewports.items[index].elem_id;
            item.command_id = item.clay_id;
            item.owner_id = self.owners.find(item.clay_id) orelse 0;
        }
        return item;
    }

    fn instanceItem(self: *const Renderer, lane: frame_tables.Lane, index: usize, meta: [4]u8, layout_box: frame_tables.Box) frame_tables.PaintItem {
        const owner_id = frame_tables.metaOwner(meta);
        const owner: frame_tables.OwnerEntry = if (self.owners.get(owner_id)) |o| o.* else .{ .clay_id = 0 };
        return .{
            .paint_order = 0,
            .lane = lane,
            .owner_id = owner_id,
            .clay_id = owner.clay_id,
            .command_id = owner.command_id,
            .group_id = meta[3],
            .clip_id = meta[2],
            .batch_index = 0,
            .index = @intCast(index),
            .layout_box = layout_box,
            .box = if (meta[3] == 0) layout_box else self.groups.entries[meta[3]].apply(layout_box),
        };
    }

    /// True when the clip of `item` leaves the canvas point `(x, y)`.
    pub fn clipKeeps(self: *const Renderer, item: frame_tables.PaintItem, x: f32, y: f32) bool {
        // The hardware scissor has no corners.
        if (!frame_tables.boxContains(self.clips.entry(item.clip_id).rect, x, y)) return false;
        return if (self.roundedClipForItem(item, item.clip_id)) |shape| shape.contains(x, y) else true;
    }

    /// Rounded shape the shaders cut `item` with under `clip_id`, on top of its clip rect, or null.
    /// Includes opt-in `CustomPass` (`use_gpu_clip = true`) items as well as built-in lanes.
    pub fn roundedClipForItem(self: *const Renderer, item: frame_tables.PaintItem, clip_id: u32) ?frame_tables.ClipEntry {
        const supports_rounded = switch (item.lane) {
            .sdf_rect, .scrim, .image, .text => true,
            .custom_pass => item.index < self.pass_marks.items.len and self.pass_marks.items[item.index].gpu_clip,
            else => false,
        };
        if (!supports_rounded) return null;
        return self.roundedClipMask(clip_id);
    }

    /// Rounded shape the shaders cut `lane` with under clip `clip_id`, on top of its rect, or null.
    pub fn roundedClip(self: *const Renderer, lane: frame_tables.Lane, clip_id: u32) ?frame_tables.ClipEntry {
        switch (lane) {
            .sdf_rect, .scrim, .image, .text => {},
            else => return null,
        }
        return self.roundedClipMask(clip_id);
    }

    fn roundedClipMask(self: *const Renderer, clip_id: u32) ?frame_tables.ClipEntry {
        const mask = self.clips.source(clip_id).mask;
        if (mask >= self.gpu_clip_limit) return null;
        const clip = self.clips.entry(mask);
        return if (clip.rounded()) clip else null;
    }

    // -------------------------------------------------------------------------
    // Privacy masks
    // -------------------------------------------------------------------------

    /// Every canvas rect that shows, or belongs to, a `.secret` or `.hidden` node in the last frame. A
    /// capture that blanks all of them keeps private content private wherever groups moved it. Where rects
    /// overlap the later one wins. Caller frees.
    ///
    /// Covers per node its visible layout rect, its full layout rect moved by its group, and the box of each
    /// primitive painted for it or nested in it. `sem` must be the tree resolved for the same layout, and a
    /// group patched since has to be replayed first. On any error blank the whole capture: a truncated tree
    /// or frame, or a call while a frame is being built, cannot tell what is private.
    pub fn collectPrivateMaskRects(self: *const Renderer, allocator: std.mem.Allocator, sem: *const semantics_mod.SemanticTree) ![]PrivateMaskRect {
        if (sem.truncated) return error.SemanticTreeTruncated;
        if (self.in_frame) return error.FrameInProgress;
        if (self.frame_truncated) return error.FrameTruncated;
        if (self.owners.overflowed) return error.OwnersOverflowed;
        if (self.groups.dirty.any() or self.clips.dirty.any()) return error.StaleGroupPose;
        var map = try frame_tables.PrivacyMap.init(allocator, sem);
        defer map.deinit(allocator);
        if (!map.any_private) return &.{};
        var out: std.ArrayList(PrivateMaskRect) = .empty;
        errdefer out.deinit(allocator);
        for (sem.nodes.items, 0..) |*n, i| {
            if (n.privacy == .public) continue;
            if (n.visible) try self.addMask(allocator, &out, frame_tables.nodeBox(n.visible_bounds), sem, @intCast(i));
            if (self.transformedPrivateBounds(sem, n)) |moved| try self.addMask(allocator, &out, frame_tables.nodeBox(moved), sem, @intCast(i));
        }
        // Not `paintIterator()`: a frame that may not be replayed is still the one on screen.
        var it = PaintIterator{ .r = self };
        while (it.next()) |item| {
            const raw_box = if (item.lane == .sdf_rect and self.rect_instances.items[item.index].glow[3] != 0)
                self.groups.entries[item.group_id].apply(Bounds.fromRect(self.rect_instances.items[item.index].rect).toBox())
            else
                item.box;
            const shown = frame_tables.intersectBox(raw_box, self.clips.entry(item.clip_id).rect);
            if (map.nodeFor(.of(item))) |node| try self.addMask(allocator, &out, shown, sem, node);
            if (item.lane != .gpu_viewport) continue;
            // The clip may have moved over other projected nodes since the viewport described them.
            for (sem.nodes.items, 0..) |*n, i| {
                if (n.privacy == .public or sem.clayIdForNode(n) != item.clay_id) continue;
                try self.addMask(allocator, &out, frame_tables.intersectBox(shown, frame_tables.nodeBox(n.bounds)), sem, @intCast(i));
            }
        }
        std.mem.sort(PrivateMaskRect, out.items, {}, maskBefore);
        return out.toOwnedSlice(allocator);
    }

    /// `.hidden` last: where the two overlap, a hatch would tell that something is there.
    fn maskBefore(_: void, a: PrivateMaskRect, b: PrivateMaskRect) bool {
        if (a.privacy != b.privacy) return a.privacy == .secret;
        return a.node < b.node;
    }

    fn addMask(self: *const Renderer, allocator: std.mem.Allocator, out: *std.ArrayList(PrivateMaskRect), box: frame_tables.Box, sem: *const semantics_mod.SemanticTree, node: u32) !void {
        const b = frame_tables.intersectBox(box, self.canvas().box());
        if (b[2] <= b[0] or b[3] <= b[1]) return;
        try out.append(allocator, .{ .bounds = boundsOf(b), .privacy = sem.nodes.items[node].privacy, .node = node });
    }

    /// Full layout box of `n` where its group puts it, cut by the clip it lies in. Null when the node does
    /// not move, or nothing of it is left. One of the rects of `collectPrivateMaskRects()`, which also
    /// covers what the node paints outside its box.
    pub fn transformedPrivateBounds(self: *const Renderer, sem: *const semantics_mod.SemanticTree, n: *const semantics_mod.ResolvedNode) ?semantics_mod.Bounds {
        const clay_id = sem.clayIdForNode(n);
        if (clay_id == 0) return null;
        const clip = self.clipAround(sem, clay_id);
        const group_id = blk: {
            const g = self.groupAround(sem, clay_id);
            if (g != 0) break :blk g;
            if (self.clips.source(clip).group_id != 0) break :blk self.clips.source(clip).group_id;
            break :blk self.paintedGroup(clay_id);
        };
        const group = self.groups.entries[group_id];
        if (std.meta.eql(group.xform, (frame_tables.GroupEntry{}).xform)) return null;
        const left = frame_tables.intersectBox(group.apply(frame_tables.nodeBox(n.bounds)), self.clips.entry(clip).rect);
        const b = frame_tables.intersectBox(left, self.canvas().box());
        return if (b[2] > b[0] and b[3] > b[1]) boundsOf(b) else null;
    }

    /// Group tagged on `clay_id` or its nearest Clay ancestor, or 0.
    fn groupAround(self: *const Renderer, sem: *const semantics_mod.SemanticTree, clay_id: u32) u8 {
        if (self.groups.tags.count() == 0) return 0;
        const parents = sem.clay_element_parents;
        var at = std.mem.findScalar(u32, sem.clay_element_ids, clay_id) orelse return self.groups.groupOf(clay_id) orelse 0;
        while (true) {
            if (self.groups.groupOf(sem.clay_element_ids[at])) |g| return g;
            if (at >= parents.len or parents[at] >= at) return 0;
            at = parents[at];
        }
    }

    /// Clip opened by the element itself or its nearest ancestor that has one, or 0.
    fn clipAround(self: *const Renderer, sem: *const semantics_mod.SemanticTree, clay_id: u32) u32 {
        const parents = sem.clay_element_parents;
        var at = std.mem.findScalar(u32, sem.clay_element_ids, clay_id) orelse return self.clips.openedBy(clay_id) orelse 0;
        while (true) {
            if (self.clips.openedBy(sem.clay_element_ids[at])) |clip| return clip;
            if (at >= parents.len or parents[at] >= at) return 0; // parents come before their children
            at = parents[at];
        }
    }

    /// Group `clay_id` painted in, for content put there with `pushGroup()`, or 0.
    fn paintedGroup(self: *const Renderer, clay_id: u32) u8 {
        for (self.owners.entries.items) |o| if (o.clay_id == clay_id and o.group_id != 0) return o.group_id;
        return 0;
    }

    pub const PaintSample = struct {
        /// Straight alpha, group opacity included.
        color: [4]u8 = @splat(0),
        /// `color` is the exact paint. False for textures, glyph coverage, and consumer drawing.
        known: bool = false,
    };

    /// What `item` paints at the canvas point `(x, y)` before clipping, or null when it paints nothing.
    pub fn paintSampleAt(self: *const Renderer, item: frame_tables.PaintItem, x: f32, y: f32) ?PaintSample {
        const group = self.groups.entries[item.group_id];
        const p = group.invert(x, y) orelse return null;
        var sample: PaintSample = switch (item.lane) {
            .sdf_rect, .scrim => .{ .color = sdfColorAt(&self.rect_instances.items[item.index], p) orelse return null, .known = true },
            .image => blk: {
                const inst = &self.image_instances.items[item.index];
                if (!inRoundedRect(inst.rect, frame_tables.unpackRadii(inst.radii_q), p)) return null;
                break :blk .{ .color = inst.tint };
            },
            .text => blk: {
                const run = self.text_runs.items[item.index];
                const glyphs = self.text_instances.items[run.first..run.end];
                for (glyphs) |*g| if (frame_tables.boxContains(g.pos, p[0], p[1])) break :blk .{ .color = g.color };
                return null;
            },
            else => blk: {
                if (!frame_tables.boxContains(item.layout_box, p[0], p[1])) return null;
                break :blk .{};
            },
        };
        sample.color[3] = @intFromFloat(@round(@as(f32, @floatFromInt(sample.color[3])) * group.alpha()));
        return sample;
    }

    fn restoreAfterCallback(self: *Renderer, active_clip: ?[4]i32, vbo: gl.GLuint) void {
        self.restoreBaselineGlState();
        self.setClip(active_clip);
        if (vbo != 0) gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo);
        self.draws += 1;
        if (self.diagnostics) |d| d.consumer_draws += 1;
    }

    fn countEngineDraw(self: *Renderer) void {
        self.draws += 1;
        if (self.diagnostics) |d| d.engine_draws += 1;
    }

    const FrameVboLayout = struct {
        vbo: gl.GLuint,
        text_base: usize,
        rect_base: usize,
        image_base: usize,
        pass_base: usize,
        byte_count: usize,
    };

    fn vboLanes(self: *const Renderer) [VBO_LANES][]const u8 {
        return .{
            std.mem.sliceAsBytes(self.text_instances.items),
            std.mem.sliceAsBytes(self.rect_instances.items),
            std.mem.sliceAsBytes(self.image_instances.items),
            self.pass_bytes.items,
        };
    }

    /// Brings the ring slot of this frame up to date: every lane for a new frame, the patched instances
    /// for a replay. On macOS, GL-on-Metal stalls `glBufferSubData` on in-flight VBOs, so macOS orphans
    /// and unsync-maps directly with zero shadow copy; other platforms shadow-diff and subdata only deltas.
    fn uploadFrameVbo(self: *Renderer, upload: @FieldType(FrameUploads, "vbo")) FrameVboLayout {
        const slot = &self.vbo_slots[self.frame_ring_idx];
        const vbo = self.frame_vbos[self.frame_ring_idx];
        const lanes = self.vboLanes();
        var byte_count: usize = 0;
        for (lanes) |bytes| byte_count += bytes.len;
        if (byte_count != 0) {
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo);
            const sent: usize = if (upload == .none) 0 else if (builtin.os.tag == .macos)
                uploadMacosOrphan(slot, lanes)
            else if (upload == .patched and slot.frame_version == self.retained_vbo_version)
                uploadPatched(slot, lanes)
            else
                self.uploadLanes(slot, lanes);
            if (upload != .none) {
                slot.frame_version = self.retained_vbo_version;
                slot.patched = @splat(.{});
                if (self.diagnostics) |d| d.uploaded_vbo_bytes += sent;
            }
        } else if (upload != .none) {
            slot.frame_version = self.retained_vbo_version;
            slot.patched = @splat(.{});
        }
        return .{ .vbo = vbo, .text_base = slot.base[0], .rect_base = slot.base[1], .image_base = slot.base[2], .pass_base = slot.base[3], .byte_count = byte_count };
    }

    fn uploadMacosOrphan(slot: *VboSlot, lanes: [VBO_LANES][]const u8) usize {
        var total: usize = 0;
        for (lanes, 0..) |bytes, i| {
            slot.base[i] = std.mem.alignForward(usize, total, VBO_LANE_ALIGN[i]);
            slot.len[i] = bytes.len;
            total = slot.base[i] + bytes.len;
        }
        if (total > slot.ends[0]) slot.ends[0] = std.math.ceilPowerOfTwo(usize, total) catch total;
        return orphanUploadLanes(slot.ends[0], lanes, slot.base);
    }

    fn uploadLanes(self: *Renderer, slot: *VboSlot, lanes: [VBO_LANES][]const u8) usize {
        var bases: [VBO_LANES]usize = undefined;
        for (lanes, &bases, 0..) |bytes, *base, i| {
            base.* = slot.place(i, bytes) orelse return self.relayoutSlot(slot, lanes);
        }
        var spans = VboSpans{};
        for (lanes, bases, 0..) |bytes, base, i| {
            slot.base[i] = base;
            slot.len[i] = bytes.len;
            spans.diff(slot.shadow, base, bytes);
        }
        return spans.upload(slot.shadow);
    }

    /// Lays the lanes out afresh, reallocating the buffer (and uploading all of it) only when it grows.
    noinline fn relayoutSlot(self: *Renderer, slot: *VboSlot, lanes: [VBO_LANES][]const u8) usize {
        const size = slot.layout(lanes);
        if (size <= slot.shadow.len) {
            var spans = VboSpans{};
            for (lanes, slot.base) |bytes, base| spans.diff(slot.shadow, base, bytes);
            return spans.upload(slot.shadow);
        }
        const grown = self.allocator.alloc(u8, size) catch {
            // Without a shadow every frame lays the lanes out again and uploads them whole.
            slot.deinit(self.allocator);
            var start: usize = 0;
            for (lanes, 0..) |bytes, i| {
                slot.base[i] = std.mem.alignForward(usize, start, VBO_LANE_ALIGN[i]);
                start = slot.base[i] + bytes.len;
            }
            return orphanUploadLanes(start, lanes, slot.base);
        };
        self.allocator.free(slot.shadow);
        slot.shadow = grown;
        @memset(grown, 0);
        for (lanes, slot.base) |bytes, base| @memcpy(grown[base..][0..bytes.len], bytes);
        gl.glBufferData(gl.GL_ARRAY_BUFFER, @intCast(size), grown.ptr, gl.GL_DYNAMIC_DRAW);
        return size;
    }

    /// Rewrites the instances `patch*()` edited since this slot was written; lane lengths cannot change.
    fn uploadPatched(slot: *VboSlot, lanes: [VBO_LANES][]const u8) usize {
        var sent: usize = 0;
        for (slot.patched, VBO_PATCH_STRIDES, 0..) |range, stride, lane| {
            if (!range.any()) continue;
            const src = lanes[lane][range.lo * stride .. range.hi * stride];
            const at = slot.base[lane] + range.lo * stride;
            if (slot.shadow.len != 0) @memcpy(slot.shadow[at..][0..src.len], src);
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, @intCast(at), @intCast(src.len), src.ptr);
            sent += src.len;
        }
        return sent;
    }

    fn orphanUploadLanes(cap: usize, lanes: [VBO_LANES][]const u8, bases: [VBO_LANES]usize) usize {
        if (cap == 0) return 0;
        gl.glBufferData(gl.GL_ARRAY_BUFFER, @intCast(cap), null, gl.GL_STREAM_DRAW);
        const mapped = gl.glMapBufferRange(gl.GL_ARRAY_BUFFER, 0, @intCast(cap), gl.GL_MAP_WRITE_BIT | gl.GL_MAP_UNSYNCHRONIZED_BIT);
        var uploaded = false;
        var sent: usize = 0;
        for (lanes) |bytes| sent += bytes.len;
        if (mapped) |ptr| {
            const dst: [*]u8 = @ptrCast(ptr);
            for (lanes, bases) |bytes, base| if (bytes.len != 0) @memcpy(dst[base..][0..bytes.len], bytes);
            uploaded = gl.glUnmapBuffer(gl.GL_ARRAY_BUFFER) == gl.GL_TRUE;
        }
        if (!uploaded) {
            if (mapped != null) gl.glBufferData(gl.GL_ARRAY_BUFFER, @intCast(cap), null, gl.GL_STREAM_DRAW);
            for (lanes, bases) |bytes, base| {
                if (bytes.len != 0) gl.glBufferSubData(gl.GL_ARRAY_BUFFER, @intCast(base), @intCast(bytes.len), bytes.ptr);
            }
        }
        return sent;
    }

    /// Brings the clip and group uniform buffer rings up to date, touching only changed ranges.
    fn uploadFrameTables(self: *Renderer, uploads: FrameUploads) void {
        const clip_end = @min(self.clips.len(), self.gpu_clip_limit);
        const clips: frame_tables.DirtyRange = switch (uploads.clips) {
            .none => .{},
            .moved => .{ .lo = self.clips.dirty.lo, .hi = @min(self.clips.dirty.hi, clip_end) },
            .all => .{ .lo = 1, .hi = clip_end },
        };
        // The list leaves out the constant entry 0, which is written once at init.
        const clip_bytes = self.clip_ubos.sync(shaders.CLIP_BLOCK_BINDING, clips, self.clips.entries.items, 1);
        if (uploads.clips != .none) self.clips.dirty = .{};
        var group_bytes: usize = 0;
        if (uploads.groups and self.groups.dirty.any()) {
            group_bytes = self.group_ubos.sync(shaders.GROUP_BLOCK_BINDING, self.groups.dirty, &self.groups.entries, 0);
            self.groups.dirty = .{};
        }
        if (self.diagnostics) |d| d.uploaded_ubo_bytes += clip_bytes + group_bytes;
    }

    /// `skip_textured` drops the draws that name cached textures, for a replay after those changed.
    fn submitFrame(self: *Renderer, uploads: FrameUploads, is_replay: bool, skip_textured: bool) void {
        self.uploadFrameTables(uploads);
        const lay = self.uploadFrameVbo(uploads.vbo);
        var active_clip: ?[4]i32 = null;
        for (self.draw_list.items) |op| {
            self.execDrawOp(op, lay, is_replay, skip_textured, &active_clip);
        }
        self.setPremulBlend(false); // hosts see Kiln's straight-alpha baseline between frames
    }

    inline fn execDrawOp(self: *Renderer, op: DrawOp, lay: FrameVboLayout, is_replay: bool, skip_textured: bool, active_clip: *?[4]i32) void {
        const rebind_vbo: gl.GLuint = if (lay.byte_count != 0) lay.vbo else 0;
        // The rect and image shaders write premultiplied RGBA; everything else, consumer callbacks
        // included, starts from straight alpha.
        switch (op) {
            .rects, .images => self.setPremulBlend(true),
            .clip, .hole => {}, // no blended draw
            else => self.setPremulBlend(false),
        }
        switch (op) {
            .text => |s| self.submitText(lay.text_base, s.first, s.end),
            .rects => |s| self.drawInstanced(SdfInstance, self.prog_sdf_rect, self.rect_vao, lay.rect_base + s.first * @sizeOf(SdfInstance), s.end - s.first),
            .images => |gi| if (!skip_textured) self.submitImages(lay.image_base, self.image_groups.items[gi]),
            .pass => |p| {
                const draw_fn = p.pass.draw orelse return;
                if (skip_textured and p.textures.count != 0) return;
                self.bindImageUnits(p.textures.ids[0..p.textures.count], false);
                gl.glBindVertexArray(0);
                const frame = self.passFrame(active_clip.*, is_replay, false);
                draw_fn(p.pass.ctx, .{
                    .vbo = lay.vbo,
                    .byte_offset = lay.pass_base + p.byte_first,
                    .instance_count = p.count,
                    .textures = p.textures.ids,
                    .texture_count = p.textures.count,
                }, &frame);
                self.restoreAfterCallback(active_clip.*, lay.vbo);
                self.pass_draws += 1;
            },
            .clip => |index| {
                active_clip.* = self.clips.pixels(index);
                self.setClip(active_clip.*);
            },
            .hole => |hole| {
                self.setBlend(false);
                self.useProgram(self.prog_hole);
                setLoc(self.loc_hole.uRect, [4]f32{ hole.box.x, hole.box.y, hole.box.w, hole.box.h });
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
        self.countEngineDraw();
    }

    fn drawInstanced(self: *Renderer, comptime Instance: type, prog: gl.GLuint, vao: gl.GLuint, offset: usize, count: usize) void {
        self.useProgram(prog);
        self.bindVao(vao);
        pass_mod.bindInstanceBuffer(Instance, self.frame_vbos[self.frame_ring_idx], offset, self.caps.separate_vertex_bindings);
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(count));
        self.countEngineDraw();
    }

    fn submitImages(self: *Renderer, byte_base: usize, group: ImageGroup) void {
        if (group.end == group.first) return;
        self.bindImageUnits(group.tex[0..group.tex_count], true);
        self.drawInstanced(ImageInstance, self.prog_image, self.image_vao, byte_base + @as(usize, group.first) * @sizeOf(ImageInstance), group.end - group.first);
        self.image_draws += 1;
    }

    /// Binds `tex[i]` to unit `1 + i` and leaves unit 0 active so texture uploads and the atlas
    /// never land on an image slot. When `pad_unused` is true (the built-in `uTex[8]` image lane),
    /// remaining units are padded with `tex[0]` so OpenGL 4.1 Core never validates unbound samplers
    /// as unloadable; `CustomPass.draw` passes `false` to preserve `PassRun.textures`'s contract.
    fn bindImageUnits(self: *Renderer, tex: []const gl.GLuint, pad_unused: bool) void {
        for (tex, 1..) |id, unit| self.bindTextureUnit(unit, id);
        if (pad_unused and tex.len > 0) {
            for (tex.len..IMAGE_SLOTS) |i| self.bindTextureUnit(1 + i, tex[0]);
        }
        self.setActiveUnit(0);
    }

    fn submitText(self: *Renderer, base: usize, first: usize, end: usize) void {
        const atlas = self.text_atlas orelse return;
        self.bindTextureUnit(0, atlas.tex_id);
        self.drawInstanced(text_mod.GlyphInstance, self.prog_text, self.text_vao, base + first * @sizeOf(text_mod.GlyphInstance), end - first);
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
        self.loc_hole = resolveLocs(HoleLocs, self.prog_hole);
        self.loc_blit = resolveLocs(BlitLocs, self.prog_blit);
        gl.glUseProgram(self.prog_text);
        setLoc(gl.glGetUniformLocation(self.prog_text, "uAtlas"), 0);
        if (self.text_atlas) |atlas| {
            const iw = if (atlas.width > 0) 1.0 / @as(f32, @floatFromInt(atlas.width)) else 0.0;
            const ih = if (atlas.height > 0) 1.0 / @as(f32, @floatFromInt(atlas.height)) else 0.0;
            setLoc(gl.glGetUniformLocation(self.prog_text, "uInvAtlasSize"), [2]f32{ iw, ih });
        }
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
        for ([_]gl.GLuint{ self.prog_sdf_rect, self.prog_text, self.prog_hole, self.prog_blit, self.prog_image }) |p| {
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

/// Quad `{ x, y, w, h }` covering `bb` grown by the 1.5 px AA fringe plus its glow: `bb` shifted by
/// `offset` and grown by `margin`. The vertex shader rederives the same left and top extents.
fn sdfQuad(bb: clay.Clay_BoundingBox, margin: f32, offset: [2]f32) [4]f32 {
    const left = @max(margin - offset[0], 1.5);
    const top = @max(margin - offset[1], 1.5);
    const right = @max(margin + offset[0], 1.5);
    const bottom = @max(margin + offset[1], 1.5);
    return .{ bb.x - left, bb.y - top, bb.width + left + right, bb.height + top + bottom };
}

/// Runtime caller errors are reported in Debug builds and otherwise ignored safely; they never
/// assert, because a misbehaving consumer callback must not take the renderer down.
fn misuse(comptime msg: []const u8) void {
    if (builtin.optimize == .debug) std.log.warn("kiln.gfx.renderer: " ++ msg, .{});
}

fn boxRect(bb: clay.Clay_BoundingBox) viewport_mod.LogicalRect {
    return .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height };
}

fn boundsOf(b: frame_tables.Box) semantics_mod.Bounds {
    return .{ .x = b[0], .y = b[1], .w = b[2] - b[0], .h = b[3] - b[1] };
}

fn clipToPixelRect(clip: ?[4]i32) ?viewport_mod.PixelRect {
    const r = clip orelse return null;
    return .{ .x = r[0], .y = r[1], .w = r[2], .h = r[3] };
}

/// Shared by the Clay `sdf_rect` custom element and `Renderer.queueSdfRect`.
fn sdfStyleFromCustom(p: custom.SdfRect) SdfStyle {
    const has_glow = p.glow_strength >= 0.002; // weaker glows round to zero in 8 bits
    const color_scale = unormScale(@max(p.glow_color[0], p.glow_color[1], p.glow_color[2]));
    const strength_scale = unormScale(p.glow_strength);
    return .{
        .col_top = floatColorU8(p.fill_top),
        .col_bot = floatColorU8(p.fill_bottom),
        .border_col = floatColorU8(p.border_color),
        .border_w = p.border_width,
        .glow = if (has_glow) floatColorU8(.{
            p.glow_color[0] / color_scale,
            p.glow_color[1] / color_scale,
            p.glow_color[2] / color_scale,
            p.glow_strength / strength_scale,
        }) else @splat(0),
        .glow_scale = .{ @intFromFloat(strength_scale), @intFromFloat(color_scale) },
        .glow_spread = p.glow_spread,
        .glow_offset = if (has_glow) p.glow_offset else .{ 0, 0 },
        .radii = p.corner_radii,
        .fill_frac = p.fill_fraction,
        .fill_accent = floatColorU8(p.fill_accent),
    };
}

/// Top-left of the element box behind an SDF quad: the inverse of `sdfQuad()`.
fn sdfOrigin(inst: *const SdfInstance) [2]f32 {
    const margin = inst.geometry[2];
    const edge = @min(margin, 1.5);
    return .{ inst.rect[0] + @max(margin - inst.glow_offset[0], edge), inst.rect[1] + @max(margin - inst.glow_offset[1], edge) };
}

/// `rect` is `x, y, w, h`.
fn inRoundedRect(rect: [4]f32, radii: [4]f32, p: [2]f32) bool {
    const half = [2]f32{ rect[2] * 0.5, rect[3] * 0.5 };
    return frame_tables.sdRoundedBox(.{ p[0] - rect[0] - half[0], p[1] - rect[1] - half[1] }, half, radii) <= 0.0;
}

fn smoothstep(e0: f32, e1: f32, x: f32) f32 {
    const t = std.math.clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn mixColor(a: [4]f32, b: [4]f32, t: f32) [4]f32 {
    var out: [4]f32 = undefined;
    for (&out, a, b) |*o, ca, cb| o.* = ca + (cb - ca) * t;
    return out;
}

fn unitColor(c: [4]u8) [4]f32 {
    var out: [4]f32 = undefined;
    for (&out, c) |*o, v| o.* = @as(f32, @floatFromInt(v)) / 255.0;
    return out;
}

/// CPU evaluation of `SDF_RECT_FRAG_SRC` at a layout point, with hard edges instead of the anti-aliasing
/// band. Straight alpha; null where the instance paints nothing.
fn sdfColorAt(inst: *const SdfInstance, p: [2]f32) ?[4]u8 {
    const o = sdfOrigin(inst);
    const size = [2]f32{ inst.geometry[0], inst.geometry[1] };
    const local = [2]f32{ p[0] - o[0], p[1] - o[1] };
    const inside = local[0] >= 0.0 and local[1] >= 0.0 and local[0] < size[0] and local[1] < size[1];
    const top = unitColor(inst.color_top);
    const bottom = unitColor(inst.color_bottom);
    if (inst.flags[0] != @backingInt(SdfMode.rect)) {
        const t = if (inst.flags[0] == @backingInt(SdfMode.scrim_horizontal)) local[0] / size[0] else local[1] / size[1];
        return if (inside) visibleColor(mixColor(top, bottom, smoothstep(0.0, 1.0, t))) else null;
    }
    const radii = frame_tables.unpackRadii(inst.radii_q);
    const half = [2]f32{ size[0] * 0.5, size[1] * 0.5 };
    const centred = [2]f32{ local[0] - half[0], local[1] - half[1] };
    const d = frame_tables.sdRoundedBox(centred, half, radii);
    if (d > 0.0) return sdfGlowAt(inst, centred, half, radii);

    var fill = mixColor(top, bottom, std.math.clamp(local[1] / @max(size[1], 1.0), 0.0, 1.0));
    if (inst.params[1] > 0.001 and local[0] / @max(size[0], 1.0) < inst.params[1]) {
        const accent = unitColor(inst.fill_accent);
        const alpha = fill[3];
        fill = mixColor(fill, accent, accent[3]);
        fill[3] = alpha;
    }
    const border_w = inst.geometry[3];
    if (border_w <= 0.05 or inst.border_color[3] == 0 or d <= -border_w) return visibleColor(fill);
    // The border replaces its own share of the fill, as in the shader: premultiplied sum, then unpremultiply.
    const border = unitColor(inst.border_color);
    const fill_a = fill[3] * (1.0 - border[3]);
    const a = border[3] + fill_a;
    var out = [4]f32{ 0, 0, 0, a };
    for (0..3) |i| out[i] = (border[i] * border[3] + fill[i] * fill_a) / a;
    return visibleColor(out);
}

fn sdfGlowAt(inst: *const SdfInstance, centred: [2]f32, half: [2]f32, radii: [4]f32) ?[4]u8 {
    const quad = inst.rect;
    const o = sdfOrigin(inst);
    const p = [2]f32{ centred[0] + half[0] + o[0], centred[1] + half[1] + o[1] };
    if (inst.glow[3] == 0 or !frame_tables.boxContains(Bounds.fromRect(quad).toBox(), p[0], p[1])) return null;
    const gd = frame_tables.sdRoundedBox(.{ centred[0] - inst.glow_offset[0], centred[1] - inst.glow_offset[1] }, half, radii);
    const spread = @max(inst.params[0], 4.0);
    var glow = unitColor(inst.glow);
    const falloff = @exp(-@max(gd, 0.0) / (spread * 0.42)) * (1.0 - smoothstep(spread * 0.55, spread * 1.15, gd));
    const color_scale: f32 = @floatFromInt(@max(inst.flags[2], 1));
    for (glow[0..3]) |*c| c.* *= color_scale;
    glow[3] *= falloff * @as(f32, @floatFromInt(@max(inst.flags[1], 1)));
    return visibleColor(glow);
}

fn visibleColor(c: [4]f32) ?[4]u8 {
    const out = floatColorU8(c);
    return if (out[3] == 0) null else out;
}

inline fn quantizeColor(c: [4]f32, comptime max_in: f32, comptime scale: f32) [4]u8 {
    var out: [4]u8 = undefined;
    inline for (0..4) |i| out[i] = @intFromFloat(@round(std.math.clamp(c[i], 0.0, max_in) * scale));
    return out;
}

/// Smallest whole factor (1..255) that brings `v` into `0..1` for an 8-bit normalized attribute.
fn unormScale(v: f32) f32 {
    return @ceil(std.math.clamp(v, 1.0, 255.0));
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
    r.resetFrameTables();
    return r;
}

fn deinitCpuTestRenderer(r: *Renderer) void {
    inline for (.{
        "text_instances", "text_layer",   "rect_instances", "rect_elem_ids", "image_instances",    "image_groups",
        "image_layer",    "pass_bytes",   "pass_layer",     "draw_list",     "prepared_viewports", "batch_reasons",
        "owners",         "clips",        "groups",         "clip_radii",    "border_decls",       "text_runs",
        "pass_marks",     "draw_batches",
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

test {
    _ = paint_contract;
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

test "Clay scissors clip only the flagged axes, restore their parent, and nest 64 deep" {
    var r = cpuTestRenderer(std.testing.allocator);
    defer deinitCpuTestRenderer(&r);
    const Nest = struct {
        r: *Renderer,
        scopes: ClipScopes = .{},

        fn open(self: *@This(), bb: clay.Clay_BoundingBox, clip: clay.Clay_ClipRenderData) frame_tables.Box {
            var cmd = std.mem.zeroes(clay.Clay_RenderCommand);
            cmd.boundingBox = bb;
            cmd.renderData = .{ .clip = clip };
            self.r.openClip(&self.scopes, &cmd, 0);
            return self.r.visible_bounds.toBox();
        }
        fn close(self: *@This()) frame_tables.Box {
            self.r.closeClip(&self.scopes);
            return self.r.visible_bounds.toBox();
        }
    };
    const bb = clay.Clay_BoundingBox{ .x = 100, .y = 50, .width = 200, .height = 100 };
    const canvas = frame_tables.Box{ 0, 0, 800, 600 };
    var s = Nest{ .r = &r };
    try std.testing.expectEqual(frame_tables.Box{ 0, 50, 800, 150 }, s.open(bb, .{ .vertical = true }));
    // Nested: the free axis inherits the parent, the clipped one intersects it.
    try std.testing.expectEqual(frame_tables.Box{ 100, 50, 300, 150 }, s.open(.{ .x = 100, .y = 0, .width = 200, .height = 10 }, .{ .horizontal = true }));
    try std.testing.expectEqual(frame_tables.Box{ 250, 60, 300, 150 }, s.open(.{ .x = 250, .y = 60, .width = 900, .height = 900 }, .{}));
    try std.testing.expectEqual(frame_tables.Box{ 100, 50, 300, 150 }, s.close());
    _ = s.close();
    try std.testing.expectEqual(canvas, s.close());
    try std.testing.expectEqual(canvas, s.close()); // unbalanced

    try std.testing.expectEqual(frame_tables.Box{ 100, 0, 300, 600 }, s.open(bb, .{ .horizontal = true }));
    _ = s.close();
    for ([_]clay.Clay_ClipRenderData{ .{}, .{ .horizontal = true, .vertical = true } }) |both| {
        try std.testing.expectEqual(frame_tables.Box{ 100, 50, 300, 150 }, s.open(bb, both));
        _ = s.close();
    }

    for (0..65) |depth| {
        try std.testing.expect(!r.frameTruncated());
        _ = s.open(bb, .{});
        try std.testing.expectEqual(@min(depth + 1, 64), s.scopes.depth);
    }
    try std.testing.expectEqual(@as(usize, 1), s.scopes.excess);
    try std.testing.expect(r.frameTruncated());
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

test "an icon lost to a failed allocation truncates the frame" {
    const name = "gear";
    const shape = text_mod.BakedShape{ .name_hash = std.hash.Wyhash.hash(0, name), .name_offset = 0, .name_len = name.len, .u0 = 0, .v0 = 0, .u1 = 8, .v1 = 8, .w = 8, .h = 8, .viewbox_w = 8, .viewbox_h = 8, .sdf_spread_px = 2 };
    var atlas: text_mod.TextAtlas = undefined;
    atlas.shapes = &.{shape};
    atlas.shape_names = name;
    atlas.width = 64;
    atlas.height = 64;
    const box = viewport_mod.LogicalRect{ .x = 10, .y = 10, .w = 40, .h = 40 };
    for ([_]usize{ 0, std.math.maxInt(usize) }) |fail_index| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var r = cpuTestRenderer(failing.allocator());
        defer deinitCpuTestRenderer(&r);
        r.text_atlas = &atlas;
        r.frame_open = true;
        r.queueIcon(name, box, @splat(255));
        try std.testing.expectEqual(@as(usize, if (fail_index == 0) 0 else 1), r.text_instances.items.len);
        try std.testing.expectEqual(fail_index == 0, r.frameTruncated());
    }
}
