//! VRAM-byte-capped and slot-capped LRU GPU texture cache.
//! Uses immutable `glTexStorage2D` mip chains, overflow-safe byte math, and zero `glGetError()`
//! calls inside steady-state upload loops (avoiding synchronous GPU flushes on tiled GPUs).
const std = @import("std");
const gl_mod = @import("gl.zig");
const gl = gl_mod.c;

pub const DEFAULT_MAX_TEXTURES: usize = 160;
pub const DEFAULT_MAX_VRAM_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_TEXTURE_EDGE: i32 = 8192;

pub const Config = struct {
    max_textures: usize = DEFAULT_MAX_TEXTURES,
    max_vram_bytes: usize = DEFAULT_MAX_VRAM_BYTES,
};

pub const UploadOptions = struct {
    mipmaps: bool = true,
    heavy_evict_first: bool = false,
    anisotropy: f32 = 1.0,
    nearest: bool = false,
};

pub const CachedTexture = struct {
    key: []u8,
    tex_id: gl.GLuint,
    width: i32,
    height: i32,
    vram_bytes: usize = 0,
    last_used_frame: u64 = 0,
    heavy: bool = false,
    revision: u32 = 0,
};

pub const TexRef = struct {
    tex_id: gl.GLuint,
    width: i32,
    height: i32,
    revision: u32,
};

pub fn rgbaByteCount(width: i32, height: i32) ?usize {
    if (width <= 0 or height <= 0 or width > MAX_TEXTURE_EDGE or height > MAX_TEXTURE_EDGE) return null;
    const px = std.math.mul(usize, @intCast(width), @intCast(height)) catch return null;
    return std.math.mul(usize, px, 4) catch return null;
}

pub const SubRect = struct { x: i32, y: i32, w: i32, h: i32 };

pub fn checkSubRect(src_w: i32, src_h: i32, rect: SubRect) error{ InvalidTextureSize, InvalidSubRect }!void {
    if (rgbaByteCount(src_w, src_h) == null) return error.InvalidTextureSize;
    if (rgbaByteCount(rect.w, rect.h) == null or rect.x < 0 or rect.y < 0 or
        rect.x > src_w - rect.w or rect.y > src_h - rect.h) return error.InvalidSubRect;
}

pub fn maxMipLevels(width: usize, height: usize) usize {
    if (width == 0 or height == 0) return 0;
    const max_dim: u32 = @intCast(@max(width, height));
    return 32 - @clz(max_dim);
}

pub fn etc2LevelBytes(width: usize, height: usize) ?usize {
    if (width == 0 or height == 0 or width > MAX_TEXTURE_EDGE or height > MAX_TEXTURE_EDGE) return null;
    const bx = (width + 3) / 4;
    const by = (height + 3) / 4;
    const blocks = std.math.mul(usize, bx, by) catch return null;
    return std.math.mul(usize, blocks, 8) catch return null;
}

pub fn etc2ByteCount(width: i32, height: i32, levels: i32) ?usize {
    if (width <= 0 or height <= 0 or width > MAX_TEXTURE_EDGE or height > MAX_TEXTURE_EDGE) return null;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const max_l = maxMipLevels(uw, uh);
    if (levels <= 0 or @as(usize, @intCast(levels)) > max_l) return null;
    var total: usize = 0;
    var w = uw;
    var h = uh;
    for (0..@intCast(levels)) |_| {
        const lvl = etc2LevelBytes(w, h) orelse return null;
        total = std.math.add(usize, total, lvl) catch return null;
        w = @max(1, w / 2);
        h = @max(1, h / 2);
    }
    return total;
}

pub const TextureCache = struct {
    allocator: std.mem.Allocator,
    config: Config,
    caps: gl_mod.GlCaps,
    entries: std.StringHashMap(CachedTexture),
    frame_counter: u64 = 1,
    revision_counter: u32 = 1,
    total_vram_bytes: usize = 0,
    texture_count: usize = 0,
    compressed_gl_verified: bool = false,

    pub fn init(allocator: std.mem.Allocator, config: Config, caps: gl_mod.GlCaps) TextureCache {
        return .{
            .allocator = allocator,
            .config = config,
            .caps = caps,
            .entries = std.StringHashMap(CachedTexture).init(allocator),
        };
    }

    pub fn deinitEx(self: *TextureCache, gl_valid: bool) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            if (gl_valid and kv.value_ptr.tex_id != 0) gl.glDeleteTextures(1, &kv.value_ptr.tex_id);
            self.allocator.free(kv.value_ptr.key);
        }
        self.entries.deinit();
    }

    pub fn deinit(self: *TextureCache) void {
        self.deinitEx(true);
    }

    pub fn nextFrame(self: *TextureCache) void {
        self.frame_counter += 1;
    }

    fn nextRevision(self: *TextureCache) u32 {
        self.revision_counter +%= 1;
        if (self.revision_counter == 0) self.revision_counter = 1;
        return self.revision_counter;
    }

    pub fn lookup(self: *TextureCache, key: []const u8) ?TexRef {
        if (key.len == 0) return null;
        if (self.entries.getPtr(key)) |entry| {
            entry.last_used_frame = self.frame_counter;
            if (entry.tex_id != 0) {
                return .{
                    .tex_id = entry.tex_id,
                    .width = entry.width,
                    .height = entry.height,
                    .revision = entry.revision,
                };
            }
        }
        return null;
    }

    pub fn remove(self: *TextureCache, key: []const u8, gl_valid: bool) void {
        if (self.entries.fetchRemove(key)) |removed| {
            self.total_vram_bytes -|= removed.value.vram_bytes;
            if (gl_valid and removed.value.tex_id != 0) {
                var tid = removed.value.tex_id;
                gl.glDeleteTextures(1, &tid);
            }
            if (removed.value.tex_id != 0) self.texture_count -|= 1;
            _ = self.nextRevision();
            self.allocator.free(removed.value.key);
        }
    }

    /// Uploads top-row-first straight-alpha RGBA8 pixels using immutable `glTexStorage2D`.
    pub fn uploadRgba(
        self: *TextureCache,
        key: []const u8,
        width: i32,
        height: i32,
        rgba: []const u8,
        opts: UploadOptions,
    ) !TexRef {
        return self.uploadRgbaSubRect(key, width, height, .{ .x = 0, .y = 0, .w = width, .h = height }, rgba, opts);
    }

    /// Uploads a crop of a tightly packed RGBA8 source image without a CPU staging copy.
    pub fn uploadRgbaSubRect(
        self: *TextureCache,
        key: []const u8,
        src_w: i32,
        src_h: i32,
        rect: SubRect,
        rgba: []const u8,
        opts: UploadOptions,
    ) !TexRef {
        try checkSubRect(src_w, src_h, rect);
        const width = rect.w;
        const height = rect.h;
        if (rgba.len < rgbaByteCount(src_w, src_h).?) return error.TextureDataTooShort;
        if (key.len == 0) return error.EmptyTextureKey;

        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const levels: usize = if (opts.mipmaps) maxMipLevels(uw, uh) else 1;
        var incoming_vram = uw * uh * 4;
        if (opts.mipmaps) {
            var w = uw;
            var h = uh;
            while (w > 1 or h > 1) {
                w = @max(1, w / 2);
                h = @max(1, h / 2);
                incoming_vram += w * h * 4;
            }
        }
        if (incoming_vram > self.config.max_vram_bytes) return error.TextureBudgetExceeded;

        const existing = self.entries.getPtr(key);
        const extra_vram = incoming_vram -| if (existing) |e| e.vram_bytes else 0;
        const extra_slot: usize = if (existing != null and existing.?.tex_id != 0) 0 else 1;
        if (!self.evictForBudget(key, extra_slot, extra_vram)) return error.TextureBudgetExceeded;

        var owned_key: ?[]u8 = null;
        if (existing == null) {
            owned_key = try self.allocator.dupe(u8, key);
            errdefer self.allocator.free(owned_key.?);
            try self.entries.ensureUnusedCapacity(1);
        }
        errdefer if (owned_key) |k| self.allocator.free(k);

        // Immutable storage: allocate a fresh texture ID when replacing an existing key.
        var tid: gl.GLuint = 0;
        gl.glGenTextures(1, &tid);
        if (tid == 0) return error.GlTextureCreateFailed;

        gl.glBindTexture(gl.GL_TEXTURE_2D, tid);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_BASE_LEVEL, 0);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAX_LEVEL, @intCast(levels - 1));
        gl.glTexParameteri(
            gl.GL_TEXTURE_2D,
            gl.GL_TEXTURE_MIN_FILTER,
            if (opts.nearest) gl.GL_NEAREST else if (levels > 1) gl.GL_LINEAR_MIPMAP_LINEAR else gl.GL_LINEAR,
        );
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, if (opts.nearest) gl.GL_NEAREST else gl.GL_LINEAR);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE);
        if (opts.anisotropy > 1.0 and self.caps.ext_texture_filter_anisotropic) {
            const aniso = @min(opts.anisotropy, self.caps.max_anisotropy);
            gl.glTexParameterf(gl.GL_TEXTURE_2D, gl_mod.GL_TEXTURE_MAX_ANISOTROPY_EXT, aniso);
        }
        {
            const cropped = width != src_w or height != src_h;
            if (cropped) {
                gl.glPixelStorei(gl_mod.GL_UNPACK_ROW_LENGTH, src_w);
                gl.glPixelStorei(gl_mod.GL_UNPACK_SKIP_PIXELS, rect.x);
                gl.glPixelStorei(gl_mod.GL_UNPACK_SKIP_ROWS, rect.y);
            }
            defer if (cropped) {
                gl.glPixelStorei(gl_mod.GL_UNPACK_ROW_LENGTH, 0);
                gl.glPixelStorei(gl_mod.GL_UNPACK_SKIP_PIXELS, 0);
                gl.glPixelStorei(gl_mod.GL_UNPACK_SKIP_ROWS, 0);
            };
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1);
            defer gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 4);
            if (comptime @hasDecl(gl, "glTexStorage2D")) {
                gl.glTexStorage2D(gl.GL_TEXTURE_2D, @intCast(levels), gl.GL_RGBA8, width, height);
                gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, rgba.ptr);
            } else {
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, rgba.ptr);
            }
        }
        if (levels > 1) gl.glGenerateMipmap(gl.GL_TEXTURE_2D);

        if (existing) |e| {
            if (e.tex_id != 0) gl.glDeleteTextures(1, &e.tex_id);
        }

        const rev = self.nextRevision();
        const entry: *CachedTexture = if (existing) |e| e else blk: {
            self.entries.putAssumeCapacity(owned_key.?, .{ .key = owned_key.?, .tex_id = tid, .width = width, .height = height });
            break :blk self.entries.getPtr(owned_key.?).?;
        };
        self.total_vram_bytes = self.total_vram_bytes -| entry.vram_bytes + incoming_vram;
        self.texture_count += extra_slot;
        entry.tex_id = tid;
        entry.width = width;
        entry.height = height;
        entry.vram_bytes = incoming_vram;
        entry.last_used_frame = self.frame_counter;
        entry.heavy = opts.heavy_evict_first;
        entry.revision = rev;
        return .{ .tex_id = tid, .width = width, .height = height, .revision = rev };
    }

    /// Uploads a pre-compressed ETC2 RGB8 mip chain (`glTexStorage2D` + `glCompressedTexSubImage2D`).
    pub fn uploadCompressedEtc2(
        self: *TextureCache,
        key: []const u8,
        width: i32,
        height: i32,
        levels: i32,
        data: []const u8,
        heavy_evict_first: bool,
    ) !TexRef {
        if (comptime !@hasDecl(gl, "glTexStorage2D")) return error.UnsupportedCompressedFormat;
        if (key.len == 0) return error.EmptyTextureKey;
        if (!self.caps.has_etc2_rgb8) return error.UnsupportedCompressedFormat;
        const expected = etc2ByteCount(width, height, levels) orelse return error.InvalidTextureSize;
        if (data.len != expected) return error.TextureDataSizeMismatch;
        if (expected > self.config.max_vram_bytes) return error.TextureBudgetExceeded;

        const existing = self.entries.getPtr(key);
        const extra_vram = expected -| if (existing) |e| e.vram_bytes else 0;
        const extra_slot: usize = if (existing != null and existing.?.tex_id != 0) 0 else 1;
        if (!self.evictForBudget(key, extra_slot, extra_vram)) return error.TextureBudgetExceeded;

        var owned_key: ?[]u8 = null;
        if (existing == null) {
            owned_key = try self.allocator.dupe(u8, key);
            errdefer self.allocator.free(owned_key.?);
            try self.entries.ensureUnusedCapacity(1);
        }
        errdefer if (owned_key) |k| self.allocator.free(k);

        var tid: gl.GLuint = 0;
        gl.glGenTextures(1, &tid);
        if (tid == 0) return error.GlTextureCreateFailed;

        if (!self.compressed_gl_verified) {
            while (gl.glGetError() != gl.GL_NO_ERROR) {}
        }
        gl.glBindTexture(gl.GL_TEXTURE_2D, tid);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_BASE_LEVEL, 0);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAX_LEVEL, levels - 1);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, if (levels > 1) gl.GL_LINEAR_MIPMAP_LINEAR else gl.GL_LINEAR);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE);
        gl.glTexStorage2D(gl.GL_TEXTURE_2D, levels, gl_mod.GL_COMPRESSED_RGB8_ETC2, width, height);

        var w: usize = @intCast(width);
        var h: usize = @intCast(height);
        var offset: usize = 0;
        for (0..@intCast(levels)) |level| {
            const level_bytes = etc2LevelBytes(w, h) orelse unreachable;
            gl.glCompressedTexSubImage2D(
                gl.GL_TEXTURE_2D,
                @intCast(level),
                0,
                0,
                @intCast(w),
                @intCast(h),
                gl_mod.GL_COMPRESSED_RGB8_ETC2,
                @intCast(level_bytes),
                data.ptr + offset,
            );
            offset += level_bytes;
            w = @max(1, w / 2);
            h = @max(1, h / 2);
        }

        if (!self.compressed_gl_verified) {
            if (gl.glGetError() != gl.GL_NO_ERROR) {
                gl.glDeleteTextures(1, &tid);
                return error.GlCompressedUploadFailed;
            }
            self.compressed_gl_verified = true;
        }
        if (existing) |e| {
            if (e.tex_id != 0) gl.glDeleteTextures(1, &e.tex_id);
        }

        const rev = self.nextRevision();
        const entry: *CachedTexture = if (existing) |e| e else blk: {
            self.entries.putAssumeCapacity(owned_key.?, .{ .key = owned_key.?, .tex_id = tid, .width = width, .height = height });
            break :blk self.entries.getPtr(owned_key.?).?;
        };
        self.total_vram_bytes = self.total_vram_bytes -| entry.vram_bytes + expected;
        self.texture_count += extra_slot;
        entry.tex_id = tid;
        entry.width = width;
        entry.height = height;
        entry.vram_bytes = expected;
        entry.last_used_frame = self.frame_counter;
        entry.heavy = heavy_evict_first;
        entry.revision = rev;
        return .{ .tex_id = tid, .width = width, .height = height, .revision = rev };
    }

    fn evictForBudget(self: *TextureCache, keep: []const u8, add_slots: usize, add_bytes: usize) bool {
        if (add_bytes > self.config.max_vram_bytes) return false;
        while (self.texture_count + add_slots > self.config.max_textures or
            self.total_vram_bytes + add_bytes > self.config.max_vram_bytes)
        {
            const vram_pressure = self.total_vram_bytes + add_bytes > self.config.max_vram_bytes;
            var best_key: ?[]const u8 = null;
            var best_is_heavy = false;
            var oldest_frame: u64 = std.math.maxInt(u64);
            var it = self.entries.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.tex_id == 0 or kv.value_ptr.last_used_frame >= self.frame_counter or
                    std.mem.eql(u8, kv.key_ptr.*, keep)) continue;
                const heavy = vram_pressure and (kv.value_ptr.heavy or kv.value_ptr.vram_bytes >= 2 * 1024 * 1024);
                const better = if (best_key == null)
                    true
                else if (heavy != best_is_heavy)
                    heavy
                else
                    kv.value_ptr.last_used_frame < oldest_frame;
                if (better) {
                    best_key = kv.key_ptr.*;
                    best_is_heavy = heavy;
                    oldest_frame = kv.value_ptr.last_used_frame;
                }
            }
            const victim = best_key orelse return false;
            if (self.entries.fetchRemove(victim)) |removed| {
                self.total_vram_bytes -|= removed.value.vram_bytes;
                var tid = removed.value.tex_id;
                gl.glDeleteTextures(1, &tid);
                self.texture_count -|= 1;
                _ = self.nextRevision();
                self.allocator.free(removed.value.key);
            } else unreachable;
        }
        return true;
    }
};

test "etc2ByteCount and rgbaByteCount validate dimensions and overflow bounds" {
    try std.testing.expectEqual(@as(?usize, 90_912), etc2ByteCount(300, 450, 9));
    try std.testing.expectEqual(@as(?usize, 153_960), etc2ByteCount(640, 360, 10));
    try std.testing.expectEqual(@as(?usize, 460_800), etc2ByteCount(1280, 720, 1));
    try std.testing.expectEqual(@as(?usize, null), etc2ByteCount(0, 450, 1));
    try std.testing.expectEqual(@as(?usize, null), etc2ByteCount(MAX_TEXTURE_EDGE + 1, 64, 1));
    try std.testing.expectEqual(@as(?usize, 3840 * 2160 * 4), rgbaByteCount(3840, 2160));
}

test "subrect validation checks both source dimensions and overflow-safe tight edges" {
    const full = SubRect{ .x = 0, .y = 0, .w = 4, .h = 3 };
    try checkSubRect(4, 3, full);
    try checkSubRect(4, 3, .{ .x = 3, .y = 2, .w = 1, .h = 1 });
    for ([_]i32{ -1, 0, MAX_TEXTURE_EDGE + 1, std.math.maxInt(i32) }) |dim| {
        try std.testing.expectError(error.InvalidTextureSize, checkSubRect(dim, 3, full));
        try std.testing.expectError(error.InvalidTextureSize, checkSubRect(4, dim, full));
        try std.testing.expectError(error.InvalidSubRect, checkSubRect(4, 3, .{ .x = 0, .y = 0, .w = dim, .h = 1 }));
        try std.testing.expectError(error.InvalidSubRect, checkSubRect(4, 3, .{ .x = 0, .y = 0, .w = 1, .h = dim }));
    }
    for ([_]i32{ -1, 1, std.math.maxInt(i32) }) |offset| {
        try std.testing.expectError(error.InvalidSubRect, checkSubRect(4, 3, .{ .x = offset, .y = 0, .w = 4, .h = 3 }));
        try std.testing.expectError(error.InvalidSubRect, checkSubRect(4, 3, .{ .x = 0, .y = offset, .w = 4, .h = 3 }));
    }
    try std.testing.expectError(error.InvalidSubRect, checkSubRect(4, 3, .{ .x = 0, .y = 0, .w = 5, .h = 3 }));
}
