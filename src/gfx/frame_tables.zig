//! GL-agnostic per-frame tables that make a built frame addressable: who painted an instance
//! (`FrameOwnerTable`), what clipped it (`FrameClipTable`), and which transform / opacity group it
//! belongs to (`FrameGroupTable`), plus the `explain(x, y)` result types.
//!
//! Every packed instance carries `meta = [owner_lo, owner_hi, clip_id, group_id]` (`packMeta`), an index
//! into these tables. `Renderer` mirrors the first `MAX_GPU_CLIPS` / `MAX_GPU_GROUPS` entries into two
//! `std140` uniform blocks. Nothing here imports GL, allocates on a steady frame, or uses thread locals.
const std = @import("std");
const semantics_mod = @import("../layout/semantics.zig");

/// Entries per uniform block: `256 * 32 B = 8 KiB`, half of GLES 3.0's guaranteed
/// 16 KiB `GL_MAX_UNIFORM_BLOCK_SIZE`, and exactly what the `u8` ids in `meta` can address.
pub const MAX_GPU_CLIPS: u32 = 256;
pub const MAX_GPU_GROUPS: u32 = 256;

/// `x0, y0, x1, y1` in logical canvas coordinates.
pub const Box = [4]f32;

const FAR: f32 = 1e6;
pub const UNBOUNDED: Box = .{ -FAR, -FAR, FAR, FAR };

pub fn intersectBox(a: Box, b: Box) Box {
    return .{ @max(a[0], b[0]), @max(a[1], b[1]), @min(a[2], b[2]), @min(a[3], b[3]) };
}

pub fn boxArea(b: Box) f32 {
    return @max(b[2] - b[0], 0.0) * @max(b[3] - b[1], 0.0);
}

pub fn boxContains(b: Box, x: f32, y: f32) bool {
    return x >= b[0] and x < b[2] and y >= b[1] and y < b[3];
}

/// Instance `meta` bytes: `[owner_lo, owner_hi, clip_id, group_id]`.
pub fn packMeta(owner_id: u16, clip_id: u8, group_id: u8) [4]u8 {
    return .{ @truncate(owner_id), @truncate(owner_id >> 8), clip_id, group_id };
}

pub fn metaOwner(meta: [4]u8) u16 {
    return @as(u16, meta[0]) | (@as(u16, meta[1]) << 8);
}

/// Corner radii as quarter-px fixed point (`0..16383.75` px), the instance encoding of `radii_q`.
pub inline fn packRadii(radii: [4]f32) [4]u16 {
    const V = @Vector(4, f32);
    // `@max` drops NaN. Truncating after adding a half rounds, as nothing is negative here.
    const q = @min(@max(@as(V, radii) * @as(V, @splat(4.0)), @as(V, @splat(0.0))), @as(V, @splat(65535.0)));
    const i: @Vector(4, u32) = @intFromFloat(@min(q + @as(V, @splat(0.5)), @as(V, @splat(65535.0))));
    return @as(@Vector(4, u16), @intCast(i));
}

pub fn unpackRadii(q: [4]u16) [4]f32 {
    var out: [4]f32 = undefined;
    for (&out, q) |*r, v| r.* = @as(f32, @floatFromInt(v)) * 0.25;
    return out;
}

/// CPU port of `SD_ROUNDED_BOX_GLSL`: signed distance to a rounded box centred on the origin.
pub fn sdRoundedBox(p: [2]f32, half: [2]f32, radii: [4]f32) f32 {
    const corner = if (p[0] > 0.0) (if (p[1] > 0.0) radii[2] else radii[1]) else (if (p[1] > 0.0) radii[3] else radii[0]);
    const rad = @min(corner, half[0], half[1]);
    const qx = @abs(p[0]) - half[0] + rad;
    const qy = @abs(p[1]) - half[1] + rad;
    const ox = @max(qx, 0.0);
    const oy = @max(qy, 0.0);
    return @min(@max(qx, qy), 0.0) + @sqrt(ox * ox + oy * oy) - rad;
}

// =============================================================================
// Owners
// =============================================================================

pub const NO_SEMANTIC: u32 = std.math.maxInt(u32);

pub const OwnerEntry = struct {
    /// Id of the Clay render command that painted the instances. Rect, image, custom, and clip
    /// commands use the element's own id; Clay derives a hashed id for text lines and borders.
    clay_id: u32,
    /// Index into `SemanticTree.nodes`, or `NO_SEMANTIC` until `bindSemantics()` finds a node.
    semantic_index: u32 = NO_SEMANTIC,
    group_id: u8 = 0,
    flags: u8 = 0,
};

/// Maps the 16-bit owner id packed into every instance to the element that painted it.
/// Ids are per frame: `0` is unowned, `1..65535` are handed out in paint order.
pub const FrameOwnerTable = struct {
    entries: std.ArrayList(OwnerEntry) = .empty,
    /// Open-addressing index, `generation << 16 | owner_id`. Clay ids are already hashes, and the
    /// generation makes `reset()` O(1) no matter how large an earlier frame was.
    slots: []u32 = &.{},
    generation: u16 = 1,
    /// An owner could not be recorded (more than 65535, or out of memory) and fell back to `0`.
    overflowed: bool = false,

    pub fn deinit(self: *FrameOwnerTable, allocator: std.mem.Allocator) void {
        self.entries.deinit(allocator);
        allocator.free(self.slots);
        self.* = .{};
    }

    pub fn reset(self: *FrameOwnerTable) void {
        self.entries.clearRetainingCapacity();
        self.overflowed = false;
        self.generation +%= 1;
        if (self.generation == 0) {
            @memset(self.slots, 0);
            self.generation = 1;
        }
    }

    /// Returns the owner id of `(clay_id, group_id)`, adding it on first use this frame.
    pub fn assign(self: *FrameOwnerTable, allocator: std.mem.Allocator, clay_id: u32, group_id: u8) u16 {
        if (clay_id == 0) return 0;
        if ((self.entries.items.len + 1) * 2 > self.slots.len and !self.grow(allocator)) return self.overflow();
        const slot = self.probe(clay_id, group_id);
        if (slot.* >> 16 == self.generation) return @truncate(slot.*);
        const owner_id = self.add(allocator, clay_id, group_id);
        if (owner_id != 0) slot.* = (@as(u32, self.generation) << 16) | owner_id;
        return owner_id;
    }

    /// `assign()` without the lookup, for an id that can occur only once in a frame.
    pub inline fn add(self: *FrameOwnerTable, allocator: std.mem.Allocator, clay_id: u32, group_id: u8) u16 {
        const count = self.entries.items.len;
        if (count >= std.math.maxInt(u16)) return self.overflow();
        if (count == self.entries.capacity) self.entries.ensureUnusedCapacity(allocator, 1) catch return self.overflow();
        self.entries.appendAssumeCapacity(.{ .clay_id = clay_id, .group_id = group_id });
        return @intCast(count + 1);
    }

    /// First owner recorded for `clay_id` this frame, in any group, or null.
    pub fn find(self: *const FrameOwnerTable, clay_id: u32) ?u16 {
        if (clay_id == 0) return null;
        for (self.entries.items, 1..) |entry, owner_id| {
            if (entry.clay_id == clay_id) return @intCast(owner_id);
        }
        return null;
    }

    pub fn get(self: *const FrameOwnerTable, owner_id: u16) ?*const OwnerEntry {
        if (owner_id == 0 or owner_id > self.entries.items.len) return null;
        return &self.entries.items[owner_id - 1];
    }

    /// Fills `semantic_index` for owners whose Clay id was annotated in `sem`.
    pub fn bindSemantics(self: *FrameOwnerTable, sem: *const semantics_mod.SemanticTree) void {
        for (self.entries.items) |*entry| entry.semantic_index = if (nodeForClayId(sem, entry.clay_id)) |i| @intCast(i) else NO_SEMANTIC;
    }

    fn overflow(self: *FrameOwnerTable) u16 {
        @branchHint(.cold);
        self.overflowed = true;
        return 0;
    }

    /// Slot holding `(clay_id, group_id)`, or the free slot where it belongs.
    inline fn probe(self: *FrameOwnerTable, clay_id: u32, group_id: u8) *u32 {
        const mask = self.slots.len - 1;
        var i: usize = (clay_id ^ (@as(u32, group_id) *% 0x9E37_79B1)) & mask;
        while (true) : (i = (i + 1) & mask) {
            const slot = &self.slots[i];
            if (slot.* >> 16 != self.generation) return slot;
            const entry = self.entries.items[@as(u16, @truncate(slot.*)) - 1];
            if (entry.clay_id == clay_id and entry.group_id == group_id) return slot;
        }
    }

    fn grow(self: *FrameOwnerTable, allocator: std.mem.Allocator) bool {
        const next = allocator.alloc(u32, @max(256, self.slots.len * 2)) catch return false;
        @memset(next, 0);
        allocator.free(self.slots);
        self.slots = next;
        for (self.entries.items, 1..) |entry, owner_id| {
            self.probe(entry.clay_id, entry.group_id).* = (@as(u32, self.generation) << 16) | @as(u32, @intCast(owner_id));
        }
        return true;
    }
};

// =============================================================================
// Groups
// =============================================================================

/// `std140` group entry (2 `vec4`s). A canvas position maps to `p * s + pivot * (1 - s) + t`, which is
/// exact when the scale is 1, so a group at rest renders the same pixels as an ungrouped element.
///
/// `alpha` multiplies each instance separately. Kiln allocates no offscreen layer for a group, so
/// overlapping children of a half-transparent group show through each other.
pub const GroupEntry = extern struct {
    xform: [4]f32 = .{ 0, 0, 1, 1 }, // tx, ty, sx, sy
    style: [4]f32 = .{ 1, 0, 0, 0 }, // alpha, pivot_x, pivot_y, flags (reserved, 0)

    pub fn alpha(self: GroupEntry) f32 {
        return self.style[0];
    }

    fn shift(self: GroupEntry, axis: usize) f32 {
        return self.style[1 + axis] * (1.0 - self.xform[2 + axis]) + self.xform[axis];
    }

    pub fn apply(self: GroupEntry, b: Box) Box {
        const sx = self.shift(0);
        const sy = self.shift(1);
        const ax = b[0] * self.xform[2] + sx;
        const bx = b[2] * self.xform[2] + sx;
        const ay = b[1] * self.xform[3] + sy;
        const by = b[3] * self.xform[3] + sy;
        return .{ @min(ax, bx), @min(ay, by), @max(ax, bx), @max(ay, by) };
    }

    /// Canvas point back to layout space; null when the group is scaled to nothing.
    pub fn invert(self: GroupEntry, x: f32, y: f32) ?[2]f32 {
        if (self.xform[2] == 0.0 or self.xform[3] == 0.0) return null;
        return .{ (x - self.shift(0)) / self.xform[2], (y - self.shift(1)) / self.xform[3] };
    }

    /// Smallest axis scale, used for radii and anti-aliasing width.
    pub fn minScale(self: GroupEntry) f32 {
        return @min(@abs(self.xform[2]), @abs(self.xform[3]));
    }
};

comptime {
    if (@sizeOf(GroupEntry) != 32) @compileError("GroupEntry must match 2 std140 vec4s");
    if (@sizeOf(ClipEntry) != 32) @compileError("ClipEntry must match 2 std140 vec4s");
}

/// Half-open range of table entries whose GPU copy is out of date.
pub const DirtyRange = struct {
    lo: u32 = 0,
    hi: u32 = 0,

    pub fn any(self: DirtyRange) bool {
        return self.hi > self.lo;
    }

    pub fn mark(self: *DirtyRange, index: u32) void {
        self.* = if (self.any()) .{ .lo = @min(self.lo, index), .hi = @max(self.hi, index + 1) } else .{ .lo = index, .hi = index + 1 };
    }
};

/// Transform / opacity groups and the elements tagged with them. Unlike the other tables this state
/// persists across frames, so a full `render()` in the middle of an animation keeps its pose.
/// Group ids are `u8`, so the GPU block always holds every group; id `0` is the fixed identity.
pub const FrameGroupTable = struct {
    entries: [MAX_GPU_GROUPS]GroupEntry = @splat(.{}),
    dirty: DirtyRange = .{},
    /// Clay element id -> group id, set by `tag()`.
    tags: std.AutoHashMapUnmanaged(u32, u8) = .empty,
    /// Clay element id -> group id of the scope it opens by itself, set by `scope()`. Kept apart from
    /// `tags`, which apply to everything the element paints.
    scopes: std.AutoHashMapUnmanaged(u32, u8) = .empty,

    pub fn deinit(self: *FrameGroupTable, allocator: std.mem.Allocator) void {
        self.tags.deinit(allocator);
        self.scopes.deinit(allocator);
        self.* = .{};
    }

    /// Removes every tag and returns every group to identity.
    pub fn reset(self: *FrameGroupTable) void {
        self.tags.clearRetainingCapacity();
        self.scopes.clearRetainingCapacity();
        for (1..MAX_GPU_GROUPS) |g| _ = self.set(@intCast(g), .{});
    }

    /// Stores a new pose. Returns false when nothing changed.
    pub fn set(self: *FrameGroupTable, group_id: u8, entry: GroupEntry) bool {
        if (group_id == 0 or std.meta.eql(self.entries[group_id], entry)) return false;
        self.entries[group_id] = entry;
        self.dirty.mark(group_id);
        return true;
    }

    pub fn groupOf(self: *const FrameGroupTable, clay_id: u32) ?u8 {
        return if (self.tags.count() == 0) null else self.tags.get(clay_id);
    }

    /// Group `clay_id` uses in either way.
    pub fn find(self: *const FrameGroupTable, clay_id: u32) ?u8 {
        return self.groupOf(clay_id) orelse self.scopes.get(clay_id);
    }

    /// Group for the scope `clay_id` opens: the one it already uses, or a free one. Null when all are taken.
    pub fn scope(self: *FrameGroupTable, allocator: std.mem.Allocator, clay_id: u32) !?u8 {
        if (clay_id == 0) return null;
        if (self.find(clay_id)) |g| return g;
        const g = self.firstFree() orelse return null;
        try self.scopes.put(allocator, clay_id, g);
        return g;
    }

    /// Tags `clay_id` with `group_id`; `0` forgets the element. A group that loses its last element returns
    /// to identity, so a later owner never inherits an old pose, and is reported back to the caller.
    pub fn tag(self: *FrameGroupTable, allocator: std.mem.Allocator, clay_id: u32, group_id: u8) !?u8 {
        if (clay_id == 0) return null;
        const previous = self.find(clay_id) orelse 0;
        if (group_id != 0) try self.tags.put(allocator, clay_id, group_id) else _ = self.tags.remove(clay_id);
        _ = self.scopes.remove(clay_id);
        if (previous == group_id) return null;
        if (previous == 0 or self.inUse(previous)) return null;
        return if (self.set(previous, .{})) previous else null;
    }

    /// Lowest group id that no element uses and that rests at identity, or null when all 255 are taken.
    pub fn firstFree(self: *const FrameGroupTable) ?u8 {
        var used: std.StaticBitSet(MAX_GPU_GROUPS) = .empty;
        for ([_]*const std.AutoHashMapUnmanaged(u32, u8){ &self.tags, &self.scopes }) |map| {
            var it = map.valueIterator();
            while (it.next()) |g| used.set(g.*);
        }
        for (1..MAX_GPU_GROUPS) |g| {
            if (!used.isSet(g) and std.meta.eql(self.entries[g], GroupEntry{})) return @intCast(g);
        }
        return null;
    }

    fn inUse(self: *const FrameGroupTable, group_id: u8) bool {
        for ([_]*const std.AutoHashMapUnmanaged(u32, u8){ &self.tags, &self.scopes }) |map| {
            var it = map.valueIterator();
            while (it.next()) |g| if (g.* == group_id) return true;
        }
        return false;
    }
};

// =============================================================================
// Clips
// =============================================================================

/// `std140` clip entry (2 `vec4`s). Index 0 is the unclipped entry.
pub const ClipEntry = extern struct {
    /// Intersection with every ancestor clip, grown to whole device pixels exactly like `glScissor`, so
    /// clipping quads in the vertex shader keeps the same pixels as the scissor test.
    rect: Box = UNBOUNDED,
    radii: [4]f32 = @splat(0.0), // tl, tr, br, bl in logical px; all 0 = rectangular

    pub fn rounded(self: ClipEntry) bool {
        return !std.meta.eql(self.radii, @as([4]f32, @splat(0.0)));
    }

    pub fn contains(self: ClipEntry, x: f32, y: f32) bool {
        if (!boxContains(self.rect, x, y)) return false;
        if (!self.rounded()) return true;
        const half = [2]f32{ (self.rect[2] - self.rect[0]) * 0.5, (self.rect[3] - self.rect[1]) * 0.5 };
        return sdRoundedBox(.{ x - self.rect[0] - half[0], y - self.rect[1] - half[1] }, half, self.radii) <= 0.0;
    }
};

/// What a clip was declared as, kept so it can be resolved again when its group moves.
pub const ClipSource = struct {
    /// The clip's own box in layout space; an unclipped axis spans `UNBOUNDED`.
    local: Box = UNBOUNDED,
    radii: [4]f32 = @splat(0.0),
    parent: u32 = 0,
    /// A clip opened inside a group moves with it.
    group_id: u8 = 0,
    /// Added by the renderer to split one shape (a rounded border corner), not by the layout.
    internal: bool = false,
    /// This clip or an ancestor belongs to a group. Set by `push()`.
    movable: bool = false,
    moved: bool = false,
    /// Ancestor intersection before pixel snapping.
    resolved: Box = UNBOUNDED,
    /// `glScissor` rectangle (bottom-left origin).
    px: [4]i32 = @splat(0),
};

/// Logical canvas and the framebuffer it is drawn into.
pub const Canvas = struct {
    fb_w: i32 = 1,
    fb_h: i32 = 1,
    logical_w: f32 = 1.0,
    logical_h: f32 = 1.0,

    pub fn box(self: Canvas) Box {
        return .{ 0, 0, self.logical_w, self.logical_h };
    }

    /// Smallest `glScissor` rect (bottom-left origin) covering `b`, clamped to the framebuffer.
    pub fn toPixels(self: Canvas, b: Box) [4]i32 {
        const vw: f32 = @floatFromInt(self.fb_w);
        const vh: f32 = @floatFromInt(self.fb_h);
        const sx = vw / self.logical_w;
        const sy = vh / self.logical_h;
        const x0 = std.math.clamp(@floor(b[0] * sx), 0.0, vw);
        const x1 = std.math.clamp(@ceil(@max(b[2], b[0]) * sx), 0.0, vw);
        const top = std.math.clamp(@floor(b[1] * sy), 0.0, vh);
        const bottom = std.math.clamp(@ceil(@max(b[3], b[1]) * sy), 0.0, vh);
        return .{
            @intFromFloat(x0),
            @intFromFloat(vh - bottom),
            @intFromFloat(@max(x1 - x0, 0.0)),
            @intFromFloat(@max(bottom - top, 0.0)),
        };
    }

    pub fn fromPixels(self: Canvas, px: [4]i32) Box {
        const sx = self.logical_w / @as(f32, @floatFromInt(self.fb_w));
        const sy = self.logical_h / @as(f32, @floatFromInt(self.fb_h));
        return .{
            @as(f32, @floatFromInt(px[0])) * sx,
            @as(f32, @floatFromInt(self.fb_h - px[1] - px[3])) * sy,
            @as(f32, @floatFromInt(px[0] + px[2])) * sx,
            @as(f32, @floatFromInt(self.fb_h - px[1])) * sy,
        };
    }
};

/// Every clip of the frame, parents before children. The list is unbounded; entries past the GPU block
/// are drawn with the hardware scissor instead and stay visible to `explain()` and the paint contract.
pub const FrameClipTable = struct {
    entries: std.ArrayList(ClipEntry) = .empty,
    sources: std.ArrayList(ClipSource) = .empty,
    canvas: Canvas = .{},
    dirty: DirtyRange = .{},

    /// Sibling clips repeat close together (a row of cells in one scroller), so a short look-back is
    /// enough to share entries without a per-frame hash.
    const DEDUP_WINDOW = 16;

    pub fn deinit(self: *FrameClipTable, allocator: std.mem.Allocator) void {
        self.entries.deinit(allocator);
        self.sources.deinit(allocator);
        self.* = .{};
    }

    pub fn reset(self: *FrameClipTable, canvas: Canvas) void {
        self.entries.clearRetainingCapacity();
        self.sources.clearRetainingCapacity();
        self.canvas = canvas;
        self.dirty = .{};
    }

    /// Entries including the implicit unclipped index 0.
    pub fn len(self: *const FrameClipTable) u32 {
        return @intCast(self.entries.items.len + 1);
    }

    pub fn entry(self: *const FrameClipTable, index: u32) ClipEntry {
        return if (index == 0 or index >= self.len()) .{} else self.entries.items[index - 1];
    }

    pub fn source(self: *const FrameClipTable, index: u32) ClipSource {
        return if (index == 0 or index >= self.len()) .{} else self.sources.items[index - 1];
    }

    /// Hardware scissor for a clip, or null when unclipped.
    pub fn pixels(self: *const FrameClipTable, index: u32) ?[4]i32 {
        return if (index == 0) null else self.source(index).px;
    }

    /// The innermost clip the layout declared: skips clips the renderer added for itself.
    pub fn declared(self: *const FrameClipTable, index: u32) u32 {
        var i = index;
        while (self.source(i).internal) i = self.source(i).parent;
        return i;
    }

    pub fn push(self: *FrameClipTable, allocator: std.mem.Allocator, groups: *const FrameGroupTable, src: ClipSource) !u32 {
        const count = self.sources.items.len;
        for (0..@min(count, DEDUP_WINDOW)) |back| {
            const i = count - 1 - back;
            const have = self.sources.items[i];
            if (have.parent == src.parent and have.group_id == src.group_id and have.internal == src.internal and
                std.meta.eql(have.local, src.local) and std.meta.eql(have.radii, src.radii)) return @intCast(i + 1);
        }
        try self.entries.ensureUnusedCapacity(allocator, 1);
        try self.sources.append(allocator, src);
        self.sources.items[count].movable = src.group_id != 0 or self.source(src.parent).movable;
        self.entries.appendAssumeCapacity(.{});
        const index = self.len() - 1;
        self.resolve(index, groups);
        return index;
    }

    /// Resolves the clips opened inside `group_id`, and everything nested in them, after it moved.
    pub fn moveGroup(self: *FrameClipTable, group_id: u8, groups: *const FrameGroupTable) void {
        for (self.sources.items, 1..) |*src, i| {
            src.moved = src.group_id == group_id or self.source(src.parent).moved;
            if (!src.moved) continue;
            self.resolve(@intCast(i), groups);
            self.dirty.mark(@intCast(i));
        }
    }

    fn resolve(self: *FrameClipTable, index: u32, groups: *const FrameGroupTable) void {
        const src = &self.sources.items[index - 1];
        const group = groups.entries[src.group_id];
        const own = if (src.group_id == 0) src.local else group.apply(src.local);
        const up = self.source(src.parent);
        src.resolved = intersectBox(up.resolved, own);
        src.px = self.canvas.toPixels(src.resolved);
        var radii = self.entry(src.parent).radii;
        for (&radii, 0..) |*r, corner| {
            // A rounded corner survives only where that corner is still the corner of the intersection.
            const inherited = if (sharesCorner(src.resolved, up.resolved, corner)) r.* else 0.0;
            const declared_r = if (sharesCorner(src.resolved, own, corner)) src.radii[corner] * group.minScale() else 0.0;
            r.* = @max(inherited, declared_r);
        }
        self.entries.items[index - 1] = .{ .rect = self.canvas.fromPixels(src.px), .radii = radii };
    }

    /// `corner` is `0..3` for tl, tr, br, bl.
    fn sharesCorner(a: Box, b: Box, corner: usize) bool {
        const x: usize = if (corner == 1 or corner == 2) 2 else 0;
        const y: usize = if (corner >= 2) 3 else 1;
        return a[x] == b[x] and a[y] == b[y];
    }
};

// =============================================================================
// Semantic lookup
// =============================================================================

pub fn nodeBox(b: semantics_mod.Bounds) Box {
    return .{ b.x, b.y, b.x + b.w, b.y + b.h };
}

/// First node annotated on `clay_id`.
pub fn nodeForClayId(sem: *const semantics_mod.SemanticTree, clay_id: u32) ?usize {
    if (clay_id == 0) return null;
    for (sem.nodes.items, 0..) |*n, i| if (sem.clayIdForNode(n) == clay_id) return i;
    return null;
}

/// Painted content lies within a node's layout box.
fn liesIn(node: Box, b: Box) bool {
    const slack = 2.0; // SDF quads and glyph ink reach slightly past their element
    if (node[2] <= node[0] or node[3] <= node[1]) return false;
    return b[0] >= node[0] - slack and b[1] >= node[1] - slack and b[2] <= node[2] + slack and b[3] <= node[3] + slack;
}

/// A string too long for its node still starts or is centred inside it.
fn overflowsFrom(node: Box, b: Box) bool {
    const cy = (b[1] + b[3]) * 0.5;
    return boxContains(node, b[0] + 0.5, cy) or boxContains(node, (b[0] + b[2]) * 0.5, cy);
}

/// Node an item painted for: the node annotated on its Clay id, else `nodeByGeometry()`.
pub fn nodeForPaint(sem: *const semantics_mod.SemanticTree, clay_id: u32, layout_box: Box, is_text: bool) ?usize {
    return nodeForClayId(sem, clay_id) orelse nodeByGeometry(sem, layout_box, is_text);
}

/// Smallest node whose layout box holds the item (Clay gives text lines and borders ids of their own),
/// else, for text, the smallest node it overflows. Later nodes win ties.
pub fn nodeByGeometry(sem: *const semantics_mod.SemanticTree, layout_box: Box, is_text: bool) ?usize {
    return smallestNode(sem, layout_box, liesIn) orelse if (is_text) smallestNode(sem, layout_box, overflowsFrom) else null;
}

fn smallestNode(sem: *const semantics_mod.SemanticTree, layout_box: Box, comptime matches: fn (Box, Box) bool) ?usize {
    var best: ?usize = null;
    var best_area: f32 = std.math.inf(f32);
    for (sem.nodes.items, 0..) |n, i| {
        const nb = nodeBox(n.bounds);
        if (boxArea(nb) > best_area or !matches(nb, layout_box)) continue;
        best = i;
        best_area = boxArea(nb);
    }
    return best;
}

/// Whether paint may show content of node `index`. Broader than `nodeForPaint()` on purpose: anything
/// nested in a private node is private, whatever else it is annotated with.
pub fn paintBelongsTo(sem: *const semantics_mod.SemanticTree, index: usize, clay_id: u32, layout_box: Box, is_text: bool) bool {
    const n = &sem.nodes.items[index];
    if (clay_id != 0 and sem.clayIdForNode(n) == clay_id) return true;
    const nb = nodeBox(n.bounds);
    return liesIn(nb, layout_box) or (is_text and overflowsFrom(nb, layout_box));
}

/// Strictest privacy of any node the paint belongs to. Fails closed on a truncated tree.
pub fn privacyForPaint(sem: *const semantics_mod.SemanticTree, clay_id: u32, layout_box: Box, is_text: bool) semantics_mod.Privacy {
    if (sem.truncated) return .hidden;
    var worst: semantics_mod.Privacy = .public;
    for (sem.nodes.items, 0..) |n, i| {
        if (@backingInt(n.privacy) <= @backingInt(worst)) continue;
        if (paintBelongsTo(sem, i, clay_id, layout_box, is_text)) worst = n.privacy;
    }
    return worst;
}

/// True when readback would mask the point.
pub fn pointIsPrivate(sem: *const semantics_mod.SemanticTree, x: f32, y: f32) bool {
    if (sem.truncated) return true;
    for (sem.nodes.items) |n| if (n.privacy != .public and n.visible_bounds.containsPoint(x, y)) return true;
    return false;
}

// =============================================================================
// explain(x, y)
// =============================================================================

pub const Lane = enum { sdf_rect, scrim, image, text, custom_pass, gpu_viewport, app_custom, alpha_hole };

/// Why a batch was closed, see `renderer.Diagnostics`.
pub const FlushReason = enum { end_of_frame, overlap, clip, group, pass_switch, texture_slots, non_batched, layer_oom };

/// One painted primitive of the retained frame, in GPU paint order.
pub const PaintItem = struct {
    paint_order: u32,
    lane: Lane,
    owner_id: u16,
    clay_id: u32,
    group_id: u8,
    /// Index into `FrameClipTable`, including clips past the GPU block.
    clip_id: u32,
    batch_index: u16,
    /// Index into the lane's instance (or viewport) storage.
    index: u32,
    /// Box as laid out, before its group transform.
    layout_box: Box,
    /// Box as painted, before clipping.
    box: Box,
};

pub const ExplainHit = struct {
    /// Position in the frame's GPU paint order; higher paints later (on top).
    paint_order: u32,
    lane: Lane,
    owner_id: u16,
    clay_id: u32,
    /// Borrowed from the `SemanticTree` given to `explain()`; valid until it is reset.
    semantic_id: ?[]const u8 = null,
    /// `x, y, w, h` as painted (after the group transform, before clipping).
    bounds: [4]f32,
    /// Straight-alpha color painted at the point, group opacity included. `0,0,0,0` when Kiln cannot know
    /// it (consumer drawing, alpha holes) or the node is `.secret`; an image reports its tint and a glyph
    /// its text color.
    color_rgba: [4]u8,
    clip_id: u32,
    /// The primitive covers the point but its clip removed it there.
    clipped_out: bool,
    group_id: u8,
    batch_index: u16,
    /// Why the batch holding this primitive was closed.
    flush_reason: FlushReason,
};

pub const ExplainResult = struct {
    x: f32,
    y: f32,
    /// Bottom to top.
    hits: []ExplainHit,
    /// The point lies in a `.secret` or `.hidden` node: content painted inside it is left out.
    redacted: bool = false,

    pub fn deinit(self: *ExplainResult, allocator: std.mem.Allocator) void {
        allocator.free(self.hits);
        self.hits = &.{};
    }

    /// Topmost hit that was not clipped away, or null.
    pub fn top(self: *const ExplainResult) ?*const ExplainHit {
        var i = self.hits.len;
        while (i > 0) {
            i -= 1;
            if (!self.hits[i].clipped_out) return &self.hits[i];
        }
        return null;
    }

    pub fn writeJson(self: *const ExplainResult, writer: *std.Io.Writer) !void {
        try writer.print("{{\"x\":{d},\"y\":{d},\"redacted\":{},\"hits\":[", .{ self.x, self.y, self.redacted });
        for (self.hits, 0..) |*hit, i| {
            if (i != 0) try writer.writeByte(',');
            try writeHitJson(hit, writer);
        }
        try writer.writeAll("]}");
    }
};

fn writeHitJson(hit: *const ExplainHit, writer: *std.Io.Writer) !void {
    try writer.print("{{\"paint_order\":{d},\"lane\":\"{s}\",\"owner_id\":{d},\"clay_id\":{d},\"semantic_id\":", .{ hit.paint_order, @tagName(hit.lane), hit.owner_id, hit.clay_id });
    try writeOptString(hit.semantic_id, writer);
    try writer.print(",\"bounds\":[{d:.2},{d:.2},{d:.2},{d:.2}],\"color\":[{d},{d},{d},{d}]", .{
        hit.bounds[0],     hit.bounds[1],     hit.bounds[2],     hit.bounds[3],
        hit.color_rgba[0], hit.color_rgba[1], hit.color_rgba[2], hit.color_rgba[3],
    });
    try writer.print(",\"clip_id\":{d},\"clipped_out\":{},\"group_id\":{d},\"batch_index\":{d},\"flush_reason\":\"{s}\"}}", .{
        hit.clip_id, hit.clipped_out, hit.group_id, hit.batch_index, @tagName(hit.flush_reason),
    });
}

pub fn writeOptString(s: ?[]const u8, writer: *std.Io.Writer) !void {
    if (s) |v| try std.json.Stringify.encodeJsonString(v, .{}, writer) else try writer.writeAll("null");
}

test "owner table deduplicates per frame, survives growth, and falls back to unowned" {
    const a = std.testing.allocator;
    var t = FrameOwnerTable{};
    defer t.deinit(a);
    try std.testing.expectEqual(@as(u16, 0), t.assign(a, 0, 0));
    for (0..3) |_| {
        t.reset();
        for (1..2000) |i| {
            // Adversarial ids: all of them start probing at the same few slots.
            const id: u32 = @as(u32, @intCast(i)) << 12;
            try std.testing.expectEqual(@as(u16, @intCast(i)), t.assign(a, id, 0));
        }
        for (1..2000) |i| try std.testing.expectEqual(@as(u16, @intCast(i)), t.assign(a, @as(u32, @intCast(i)) << 12, 0));
        try std.testing.expectEqual(@as(u16, 2000), t.assign(a, 1 << 12, 7)); // same element, other group
        try std.testing.expectEqual(@as(u8, 7), t.get(2000).?.group_id);
        try std.testing.expectEqual(@as(?u16, 5), t.find(5 << 12));
        try std.testing.expect(t.get(0) == null and t.get(2001) == null and !t.overflowed);
    }
    t.generation = std.math.maxInt(u16);
    t.reset(); // the wrap must not revive old slots
    try std.testing.expectEqual(@as(?u16, null), t.find(1 << 12));
    for (1..65536) |i| try std.testing.expectEqual(@as(u16, @intCast(i)), t.assign(a, @intCast(i), 0));
    try std.testing.expectEqual(@as(u16, 0), t.assign(a, 70000, 0));
    try std.testing.expect(t.overflowed);
    try std.testing.expectEqual(@as(u16, 9), t.assign(a, 9, 0));
}

test "meta and quarter-px radii round-trip" {
    try std.testing.expectEqual([4]u8{ 0x34, 0x12, 9, 7 }, packMeta(0x1234, 9, 7));
    try std.testing.expectEqual(@as(u16, 0x1234), metaOwner(packMeta(0x1234, 9, 7)));
    try std.testing.expectEqual([4]f32{ 8, 0.25, 16383.75, 0 }, unpackRadii(packRadii(.{ 8, 0.3, 1e9, -4 })));
    try std.testing.expectEqual([4]u16{ 0, 65535, 0, 0 }, packRadii(.{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 0 }));
}

test "clips intersect ancestors, snap like glScissor, keep surviving corners, and follow their group" {
    const a = std.testing.allocator;
    var groups = FrameGroupTable{};
    defer groups.deinit(a);
    var t = FrameClipTable{};
    defer t.deinit(a);
    t.reset(.{ .fb_w = 300, .fb_h = 150, .logical_w = 200, .logical_h = 100 }); // 1.5x
    try std.testing.expectEqual(UNBOUNDED, t.entry(0).rect);
    try std.testing.expectEqual(@as(?[4]i32, null), t.pixels(0));

    const card = try t.push(a, &groups, .{ .local = .{ 10.2, 10, 50, 50 }, .radii = @splat(8), .group_id = 3 });
    // 10.2 * 1.5 = 15.3 -> 15, 50 * 1.5 = 75; GL y counts from the bottom.
    try std.testing.expectEqual(@as(?[4]i32, .{ 15, 75, 60, 60 }), t.pixels(card));
    try std.testing.expectEqual(Box{ 10, 10, 50, 50 }, t.entry(card).rect);
    try std.testing.expectEqual(card, try t.push(a, &groups, .{ .local = .{ 10.2, 10, 50, 50 }, .radii = @splat(8), .group_id = 3 }));

    const lower = try t.push(a, &groups, .{ .local = .{ -FAR, 30, FAR, 90 }, .parent = card });
    try std.testing.expectEqual([4]f32{ 0, 0, 8, 8 }, t.entry(lower).radii); // top corners were cut away
    try std.testing.expect(t.entry(lower).contains(30, 40) and !t.entry(lower).contains(30, 20));
    try std.testing.expect(!t.entry(lower).contains(49.5, 49.5)); // inside the rect, outside the corner

    const other = try t.push(a, &groups, .{ .local = .{ 0, 0, 20, 20 } });
    try std.testing.expect(groups.set(3, .{ .xform = .{ 20, 0, 0.5, 1 }, .style = .{ 1, 50, 0, 0 } }));
    t.moveGroup(3, &groups);
    // x' = x / 2 + 25 + 20.
    try std.testing.expectApproxEqAbs(@as(f32, 50), t.entry(card).rect[0], 0.7);
    try std.testing.expectApproxEqAbs(@as(f32, 70), t.entry(card).rect[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 70), t.entry(lower).rect[2], 0.01);
    try std.testing.expectEqual(@as(f32, 4), t.entry(card).radii[0]);
    try std.testing.expectEqual(Box{ 0, 0, 20, 20 }, t.entry(other).rect);
    try std.testing.expectEqual(DirtyRange{ .lo = card, .hi = lower + 1 }, t.dirty);

    const gone = try t.push(a, &groups, .{ .local = .{ 150, 0, 160, 20 }, .parent = other });
    try std.testing.expectEqual(@as(f32, 0), boxArea(t.entry(gone).rect));
    try std.testing.expect(!t.entry(gone).contains(155, 5));
}

test "group poses invert, persist until untagged, and free their id" {
    const a = std.testing.allocator;
    var g = FrameGroupTable{};
    defer g.deinit(a);
    try std.testing.expectEqual(@as(?u8, 1), g.firstFree());
    try std.testing.expectEqual(@as(?u8, null), try g.tag(a, 77, 1));
    try std.testing.expectEqual(@as(?u8, 2), g.firstFree());
    try std.testing.expect(!g.set(0, .{ .xform = .{ 1, 1, 1, 1 } }));
    const pose = GroupEntry{ .xform = .{ 5, -3, 2, 0.5 }, .style = .{ 0.5, 10, 20, 0 } };
    try std.testing.expect(g.set(1, pose) and !g.set(1, pose));
    const b = pose.apply(.{ 10, 20, 30, 40 });
    try std.testing.expectEqual(Box{ 15, 17, 55, 27 }, b);
    const back = pose.invert(55, 27).?;
    try std.testing.expectApproxEqAbs(@as(f32, 30), back[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 40), back[1], 1e-4);
    try std.testing.expect((GroupEntry{ .xform = .{ 0, 0, 0, 1 } }).invert(1, 1) == null);
    try std.testing.expectEqual(@as(?u8, 1), try g.tag(a, 77, 0));
    try std.testing.expectEqual(GroupEntry{}, g.entries[1]);
    try std.testing.expectEqual(@as(?u8, null), g.groupOf(77));
    try std.testing.expectEqual(@as(?u8, 1), g.firstFree());
}

test "ExplainResult writes valid JSON with escaped ids" {
    var hits = [_]ExplainHit{.{
        .paint_order = 3,
        .lane = .text,
        .owner_id = 9,
        .clay_id = 4_000_000_000,
        .semantic_id = "a\"b",
        .bounds = .{ 1, 2, 3.5, 4 },
        .color_rgba = .{ 1, 2, 3, 255 },
        .clip_id = 300,
        .clipped_out = true,
        .group_id = 2,
        .batch_index = 1,
        .flush_reason = .overlap,
    }};
    const res = ExplainResult{ .x = 1.5, .y = 2, .hits = &hits };
    try std.testing.expect(res.top() == null);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try res.writeJson(&out.writer);
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
    defer parsed.deinit();
    const hit = parsed.value.object.get("hits").?.array.items[0].object;
    try std.testing.expectEqualStrings("a\"b", hit.get("semantic_id").?.string);
    try std.testing.expectEqual(@as(i64, 300), hit.get("clip_id").?.integer);
    try std.testing.expectEqualStrings("overlap", hit.get("flush_reason").?.string);
}
