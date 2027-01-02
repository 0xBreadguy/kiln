const std = @import("std");
const kiln = @import("kiln");
const text = kiln.text;

const DEMO_ATLAS = @embedFile("demo_atlas");
const HIDPI_ATLAS = @embedFile("hidpi_atlas");
const EXTRA_ATLAS = @embedFile("extra_atlas");

test "baker adds sorted extra codepoints to each face and aliases unsupported glyphs" {
    const allocator = std.testing.allocator;
    const header = (try text.atlas.parseAtlasBlob(EXTRA_ATLAS)).header;
    try std.testing.expectEqual(text.atlas.ATLAS_FLAG_EXTRA_CODEPOINTS, header.flags);
    try std.testing.expectEqual(@as(u32, 5), header.extra_codepoint_count);
    try std.testing.expectEqual(@as(u32, 0), (try text.atlas.parseAtlasBlob(DEMO_ATLAS)).header.flags);

    const atlas = try text.atlas.TextAtlas.init(allocator, EXTRA_ATLAS, .{ .upload = false });
    defer atlas.deinit();
    try std.testing.expectEqualSlices(u32, &.{ '→', '−', '⌘', '✓', '🍞' }, atlas.extra_codepoints);
    try std.testing.expectEqual(@as(usize, 329), text.atlas.GLYPHS_PER_FACE);
    try std.testing.expectEqual(@as(usize, 3), atlas.faces.len);
    for (atlas.faces) |face| try std.testing.expectEqual(@as(usize, 5), face.extra_glyphs.len);

    var glyphs: std.ArrayList(text.atlas.GlyphInstance) = .empty;
    defer glyphs.deinit(allocator);
    for ([_]f32{ 1, 2 }) |dpr| {
        const face = atlas.pickFaceForDpr(0, 16, dpr).face;
        try std.testing.expectEqual(16 * dpr, face.px);
        const sample = "?→−⌘✓🍞☃";
        glyphs.clearRetainingCapacity();
        _ = atlas.appendGlyphInstancesBoundedDpr(allocator, &glyphs, sample, 0, 0, 16, 0, 16, 0, @splat(255), dpr);
        try std.testing.expectEqual(@as(usize, 7), glyphs.items.len);
        const aw: f32 = @floatFromInt(atlas.width);
        const ah: f32 = @floatFromInt(atlas.height);
        for (glyphs.items[1..4], face.extra_glyphs[0..3]) |instance, metric| {
            try std.testing.expectEqual([4]f32{ metric.u0, metric.v0, metric.u1, metric.v1 }, instance.uvNormalized(aw, ah));
            try std.testing.expect(!std.meta.eql(instance.uv_q, glyphs.items[0].uv_q));
        }
        // None of the bundled fonts have a checkmark or bread glyph.
        for (glyphs.items[4..]) |instance| try std.testing.expectEqual(glyphs.items[0].uv_q, instance.uv_q);
    }
    try std.testing.expectEqual(atlas.measureText("????", 0, 16, 0).width, atlas.measureText("?✓🍞☃", 0, 16, 0).width);
    const context: ?*anyopaque = atlas;
    const rawMeasure = text.atlas.TextAtlas.measureCallback;
    const sum = rawMeasure("A", 1, 16, 0, context).width + rawMeasure("→", 1, 16, 0, context).width + rawMeasure("V", 1, 16, 0, context).width;
    try std.testing.expectApproxEqAbs(sum, rawMeasure("A→V", 1, 16, 0, context).width, 0.001);
}

test "clampLines wraps and ellipsizes baked glyphs at fractional widths" {
    const allocator = std.testing.allocator;
    const atlas = try text.atlas.TextAtlas.init(allocator, EXTRA_ATLAS, .{ .upload = false });
    defer atlas.deinit();
    const str = "→−⌘ →−⌘, →−⌘ →−⌘";
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var lines: [2][]const u8 = undefined;
    const width = atlas.measureText("→−⌘…", 0, 16, 0).width;
    const clamped = text.wrap.clampLines(arena.allocator(), atlas, str, 0, 16, width + 0.25, &lines);
    try std.testing.expectEqual(@as(usize, 2), clamped.count);
    try std.testing.expect(clamped.truncated);
    try std.testing.expectEqualStrings("→−⌘", lines[0]);
    try std.testing.expectEqual(str.ptr, lines[0].ptr);
    try std.testing.expectEqualStrings("→−⌘…", lines[1]);
    try std.testing.expectEqual(width, clamped.widest);
    try std.testing.expectEqual(width, atlas.measureText(lines[1], 0, 16, 0).width);
}

test "FontBakeEntry.scales bakes 1x and 2x faces picked by dpr without shifting layout" {
    const atlas = try text.atlas.TextAtlas.init(std.testing.allocator, HIDPI_ATLAS, .{ .upload = false });
    defer atlas.deinit();
    try std.testing.expectEqual(@as(usize, 4), atlas.faces.len); // 14, 16, 28, 32
    try std.testing.expectEqual(@as(f32, 14.0), atlas.pickFaceForDpr(0, 14, 1.0).face.px);
    try std.testing.expectEqual(@as(f32, 28.0), atlas.pickFaceForDpr(0, 14, 2.0).face.px);
    try std.testing.expectEqual(@as(f32, 32.0), atlas.pickFaceForDpr(0, 16, 2.0).face.px);
    try std.testing.expectEqual(@as(f32, 14.0 / 28.0), atlas.pickFaceForDpr(0, 14, 2.0).scale);

    // At fractional DPR 1.5, both X and Y glyph origins must land on the device-pixel grid.
    var insts: std.ArrayList(text.atlas.GlyphInstance) = .empty;
    defer insts.deinit(std.testing.allocator);
    _ = atlas.appendGlyphInstancesBoundedDpr(std.testing.allocator, &insts, "Hi!g", 10.3, 12.1, 24.0, 0, 16, 0, .{ 255, 255, 255, 255 }, 1.5);
    try std.testing.expect(insts.items.len == 4);
    for (insts.items) |g| {
        const dx = g.pos[0] * 1.5;
        const dy = g.pos[1] * 1.5;
        try std.testing.expectApproxEqAbs(@round(dx), dx, 1e-4);
        try std.testing.expectApproxEqAbs(@round(dy), dy, 1e-4);
    }
}

test "KLA1 baked demo atlas loads, measures, kerns, wraps linearly, and decodes cleanly" {
    const atlas = try text.atlas.TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = false });
    defer atlas.deinit();

    try std.testing.expectEqual(@as(usize, 3), atlas.font_count);
    try std.testing.expect(atlas.faces.len >= 13);
    try std.testing.expectEqual(@as(usize, 0), atlas.overflow_glyphs);

    // Measure ASCII + accented Latin + punctuation
    const m1 = atlas.measureText("Kiln — Café 4K", 0, 18, 0);
    try std.testing.expect(m1.width > 50.0);
    try std.testing.expect(m1.height >= 18.0);

    // Tracked font id widens or tightens measurement cleanly
    const tracked_wide = text.atlas.trackedEm(1, 20, 0.15);
    const m_plain = atlas.measureText("RENDER 4K", 1, 20, 0);
    const m_wide = atlas.measureText("RENDER 4K", tracked_wide, 20, 0);
    try std.testing.expect(m_wide.width > m_plain.width + 10.0);

    // Linear-time wrapWords
    var lines: [4][]const u8 = undefined;
    const wres = text.wrap.wrapWords(atlas, "Kiln is a compact GPU UI micro-engine built for native speed", 0, 18, 160.0, &lines);
    try std.testing.expect(wres.count >= 2);
    try std.testing.expect(wres.widest <= 161.0);

    // fitText shrinks & ellipsizes cleanly
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const fitted = text.wrap.fitText(arena.allocator(), atlas, "Extremely Long Title That Must Truncate Cleanly", 1, 28, 16, 120.0);
    try std.testing.expectEqual(@as(u16, 16), fitted.size);
    try std.testing.expect(std.mem.endsWith(u8, fitted.text, "\u{2026}"));

    // EAC R11 -> R8 fallback decode succeeds and contains non-zero glyph coverage
    const parsed = try text.atlas.parseAtlasBlob(DEMO_ATLAS);
    const r8 = try text.atlas.inflateAtlasBitmap(std.testing.allocator, parsed);
    defer std.testing.allocator.free(r8);
    var non_zero: usize = 0;
    for (r8) |px| {
        if (px > 0) non_zero += 1;
    }
    try std.testing.expect(non_zero > 1000);
}

/// Reference oracle for `fitText`: tries every 2 px shrink step in order, then every prefix in order.
fn fitTextReference(allocator: std.mem.Allocator, atlas: *const text.atlas.TextAtlas, s: []const u8, font_id: u16, size: u16, min_size: u16, max_w: f32) !text.wrap.FittedText {
    var sz = size;
    while (sz > min_size and atlas.measureText(s, font_id, sz, 0).width > max_w) sz -= @min(2, sz - min_size);
    if (atlas.measureText(s, font_id, sz, 0).width <= max_w) return .{ .text = s, .size = sz };

    // Measure every candidate as the whole string it would return.
    var best: []const u8 = "\u{2026}";
    var end: usize = 0;
    while (end < s.len) {
        const start = end;
        _ = text.atlas.TextAtlas.nextCodepointSafe(s, &end);
        if ((std.unicode.utf8ByteSequenceLength(s[start]) catch 1) > s.len - start) break;
        const candidate = try std.mem.concat(allocator, u8, &.{ s[0..end], "\u{2026}" });
        if (atlas.measureText(candidate, font_id, sz, 0).width <= max_w) {
            const dangling = std.mem.endsWith(u8, s[0..end], "\u{00B7}") or std.mem.findScalar(u8, " ,:-", s[end - 1]) != null;
            if (!dangling) best = candidate;
        }
    }
    return .{ .text = best, .size = sz };
}

fn expectFitMatchesReference(arena: *std.heap.ArenaAllocator, atlas: *const text.atlas.TextAtlas, s: []const u8, font_id: u16, size: u16, min_size: u16, max_w: f32) !void {
    _ = arena.reset(.retain_capacity);
    const want = try fitTextReference(arena.allocator(), atlas, s, font_id, size, min_size, max_w);
    const got = text.wrap.fitText(arena.allocator(), atlas, s, font_id, size, min_size, max_w);
    // kiln-lint: allow(no-debug-print)
    errdefer std.debug.print("fitText(\"{s}\", font={d}, size={d}, min={d}, max_w={d})\n", .{ s, font_id, size, min_size, max_w });
    try std.testing.expectEqual(want.size, got.size);
    try std.testing.expectEqualStrings(want.text, got.text);
    if (atlas.measureText("\u{2026}", font_id, got.size, 0).width <= max_w)
        try std.testing.expect(atlas.measureText(got.text, font_id, got.size, 0).width <= max_w);
}

/// Sweeps every width where a shrink candidate starts or stops fitting, plus a coarse grid below that.
fn expectFitSweepMatchesReference(atlas: *const text.atlas.TextAtlas, strings: []const []const u8, font_ids: []const u16) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // Even and odd spans, spans of 0 and 1, sizes past the largest face, below 8 px, and `size < min_size`.
    const ranges = [_][2]u16{ .{ 28, 16 }, .{ 29, 16 }, .{ 17, 16 }, .{ 16, 16 }, .{ 12, 20 }, .{ 13, 0 }, .{ 97, 9 }, .{ 200, 70 } };
    for (strings) |s| for (font_ids) |font_id| for (ranges) |range| {
        const size, const min_size = range;
        for ([_]f32{ -1.0, 0.0, 0.5, std.math.inf(f32), std.math.nan(f32) }) |max_w| {
            try expectFitMatchesReference(&arena, atlas, s, font_id, size, min_size, max_w);
        }
        var sz = size;
        while (true) {
            const edge = atlas.measureText(s, font_id, sz, 0).width;
            for ([_]f32{ -1.0, -0.25, 0.0, 0.25, 1.0 }) |delta| {
                try expectFitMatchesReference(&arena, atlas, s, font_id, size, min_size, edge + delta);
            }
            if (sz <= min_size) break;
            sz -= @min(2, sz - min_size);
        }
        const narrowest = atlas.measureText(s, font_id, sz, 0).width;
        for (0..24) |i| {
            try expectFitMatchesReference(&arena, atlas, s, font_id, size, min_size, narrowest * @as(f32, @floatFromInt(i)) / 24.0);
        }
    };
}

const FIT_STRINGS = [_][]const u8{
    "",
    "W",
    "Extremely Long Title That Must Truncate Cleanly",
    "AVAVA To. Ty, WAVE \u{2014} kerned",
    "Caf\u{00E9} \u{00B7} \u{0141}\u{00F3}d\u{017A} \u{2014} 100% \u{00F7} \u{1F35E} na\u{00EF}ve",
    "one, two: - \u{00B7} three -- \u{00B7}\u{00B7} four",
    ", : - \u{00B7} ",
    "bad \xff\xe2\x80 utf8 \xe2\x80",
};

test "fitText matches the step-by-step reference at every size and width boundary" {
    const atlas = try text.atlas.TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = false });
    defer atlas.deinit();
    try expectFitSweepMatchesReference(atlas, &FIT_STRINGS, &.{ 0, 1, 2, text.atlas.trackedPx(1, -1.5), text.atlas.trackedPx(0, 3.0), text.atlas.trackedPx(2, -32.0) });
}

test "fitText matches the reference when width is not monotonic in size" {
    // Size-dependent tracking: 24 px is far tighter than its neighbors, so smaller sizes are wider.
    const Tracking = struct {
        fn at(_: u16, size: u16) f32 {
            return if (size % 8 == 0) -4.0 else @as(f32, @floatFromInt(size % 5)) * 0.5;
        }
    };
    const tracked = try text.atlas.TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = false, .auto_tracking = Tracking.at });
    defer tracked.deinit();
    const title = "Extremely Long Title";
    const w24 = tracked.measureText(title, 0, 24, 0).width;
    try std.testing.expect(tracked.measureText(title, 0, 22, 0).width > w24);
    try std.testing.expectEqual(@as(u16, 24), text.wrap.fitText(std.testing.allocator, tracked, title, 0, 28, 18, w24).size);
    try expectFitSweepMatchesReference(tracked, &FIT_STRINGS, &.{ 0, 1, 2 });

    // Subset faces of one font alias excluded glyphs to '?', so each face has its own advances.
    const subset = try text.atlas.TextAtlas.init(std.testing.allocator, @embedFile("subset_atlas"), .{ .upload = false, .min_space_em = 1 });
    defer subset.deinit();
    try expectFitSweepMatchesReference(subset, &FIT_STRINGS, &.{ 0, 1 });
}

test "fitText pins sizes, UTF-8 boundaries, and trailing punctuation trimming" {
    const atlas = try text.atlas.TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = false });
    defer atlas.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // An exact fit keeps the size and returns the caller's slice; one pixel less takes one 2 px step.
    const title = "Exact Boundary";
    const w20 = atlas.measureText(title, 1, 20, 0).width;
    const exact = text.wrap.fitText(a, atlas, title, 1, 20, 12, w20);
    try std.testing.expectEqual(@as(u16, 20), exact.size);
    try std.testing.expectEqual(title.ptr, exact.text.ptr);
    try std.testing.expectEqual(@as(u16, 18), text.wrap.fitText(a, atlas, title, 1, 20, 12, w20 - 1.0).size);

    // An odd span lands on min_size itself (19, 17, 16) instead of stepping past it.
    const odd = text.wrap.fitText(a, atlas, title, 1, 19, 16, atlas.measureText(title, 1, 16, 0).width);
    try std.testing.expectEqual(@as(u16, 16), odd.size);
    try std.testing.expectEqualStrings(title, odd.text);

    const cases = [_]struct { s: []const u8, keep: []const u8, want: []const u8 }{
        .{ .s = "Caf\u{00E9}\u{00E9} long tail", .keep = "Caf\u{00E9}", .want = "Caf\u{00E9}\u{2026}" },
        .{ .s = "Reel A, - \u{00B7} remainder", .keep = "Reel A, - \u{00B7} ", .want = "Reel A\u{2026}" },
        .{ .s = "6 \u{00F7} remainder", .keep = "6 \u{00F7} ", .want = "6 \u{00F7}\u{2026}" },
    };
    for (cases) |case| {
        var line = atlas.lineMeasure(2, 14, 0);
        line.extend(case.keep);
        line.extend("\u{2026}");
        const got = text.wrap.fitText(a, atlas, case.s, 2, 14, 14, line.width());
        try std.testing.expectEqualStrings(case.want, got.text);
    }

    // Allocation failure still yields a drawable ellipsis.
    const oom = text.wrap.fitText(std.testing.failing_allocator, atlas, title, 1, 14, 14, 30.0);
    try std.testing.expectEqualStrings("\u{2026}", oom.text);
}

test "wrapWords lines never measure wider than a fractional max_w" {
    const atlas = try text.atlas.TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = false });
    defer atlas.deinit();
    const prose = "AVAVA To. Ty, WAVE \u{2014} Caf\u{00E9} \u{0141}\u{00F3}d\u{017A} is a compact GPU UI micro-engine, built for native speed.";
    var widest_word: [3]f32 = @splat(0);
    for (&widest_word, 0..) |*w, font_id| {
        var it = std.mem.tokenizeScalar(u8, prose, ' ');
        while (it.next()) |word| w.* = @max(w.*, atlas.measureText(word, @intCast(font_id), 15, 0).width);
    }
    var lines: [32][]const u8 = undefined;
    for (widest_word, 0..) |min_w, font_id| for (0..400) |i| {
        const max_w = min_w + @as(f32, @floatFromInt(i)) * 0.37;
        for ([_]u16{ 14, 15 }) |size| {
            const res = text.wrap.wrapWords(atlas, prose, @intCast(font_id), size, max_w, &lines);
            try std.testing.expect(!res.overflow);
            for (lines[0..res.count]) |l| try std.testing.expect(atlas.measureText(l, @intCast(font_id), size, 0).width <= max_w);
        }
    };
}

test "pickFaceForDpr draws from denser faces without moving layout or losing glyphs" {
    const full = try text.atlas.TextAtlas.init(std.testing.allocator, @embedFile("full_atlas"), .{ .upload = false });
    defer full.deinit();
    const subset = try text.atlas.TextAtlas.init(std.testing.allocator, @embedFile("subset_atlas"), .{ .upload = false });
    defer subset.deinit();

    // 16 px at 2x and 4x lands on the 32 and 64 px faces; 1.5x prefers shrinking 32 over stretching 16.
    for ([_]struct { dpr: f32, px: f32 }{
        .{ .dpr = 1, .px = 16 },  .{ .dpr = 1.5, .px = 32 }, .{ .dpr = 2, .px = 32 },                 .{ .dpr = 4, .px = 64 },
        .{ .dpr = 16, .px = 64 }, .{ .dpr = 0, .px = 16 },   .{ .dpr = std.math.nan(f32), .px = 16 }, .{ .dpr = std.math.inf(f32), .px = 16 },
    }) |case| {
        const picked = full.pickFaceForDpr(1, 16, case.dpr);
        try std.testing.expectEqual(case.px, picked.face.px);
        try std.testing.expectEqual(16.0 / case.px, picked.scale);
        // The subset atlas only has digits at 32 and 64 px, so full-coverage 16 px text stays put.
        try std.testing.expectEqual(@as(f32, 16), subset.pickFaceForDpr(1, 16, case.dpr).face.px);
    }
    // A digits-only size may still use the denser digits-only face.
    try std.testing.expectEqual(@as(f32, 64), subset.pickFaceForDpr(1, 32, 2).face.px);
    const tracked = full.pickFaceForDpr(text.atlas.trackedPx(1, 1.5), 16, 2);
    try std.testing.expectEqual(@as(f32, 1.5), tracked.tracking);

    var one: std.ArrayList(text.atlas.GlyphInstance) = .empty;
    defer one.deinit(std.testing.allocator);
    var two: std.ArrayList(text.atlas.GlyphInstance) = .empty;
    defer two.deinit(std.testing.allocator);
    const rgba = [4]u8{ 255, 255, 255, 255 };
    const sample = "Kiln 2x HiDPI";
    _ = full.appendGlyphInstancesBounded(std.testing.allocator, &one, sample, 10.3, 20.7, 24, 1, 16, 0, rgba).?;
    _ = full.appendGlyphInstancesBoundedDpr(std.testing.allocator, &two, sample, 10.3, 20.7, 24, 1, 16, 0, rgba, 1).?;
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(one.items), std.mem.sliceAsBytes(two.items));

    two.clearRetainingCapacity();
    _ = full.appendGlyphInstancesBoundedDpr(std.testing.allocator, &two, sample, 10.3, 20.7, 24, 1, 16, 0, rgba, 2).?;
    try std.testing.expectEqual(one.items.len, two.items.len);
    for (one.items, two.items) |a, b| {
        // Same place to within a logical pixel, on whole device pixels, one texel per device pixel.
        for (a.pos, b.pos) |pa, pb| {
            try std.testing.expect(@abs(pa - pb) <= 1.5);
            try std.testing.expectEqual(@round(pb * 2), pb * 2);
        }
        const atlas_w: f32 = @floatFromInt(full.width);
        const atlas_h: f32 = @floatFromInt(full.height);
        const buv = b.uvNormalized(atlas_w, atlas_h);
        try std.testing.expectApproxEqAbs((buv[2] - buv[0]) * atlas_w, (b.pos[2] - b.pos[0]) * 2, 1e-3);
    }
}

test "issue #1: proportional word spaces never collapse at 12-14px and monospace stays fixed-pitch" {
    const atlas = try text.atlas.TextAtlas.init(std.testing.allocator, DEMO_ATLAS, .{ .upload = false });
    defer atlas.deinit();

    // Font 2 (JetBrainsMono) must remain strictly monospaced after min_space_em bake clamping.
    for (atlas.faces) |face| {
        if (face.font_id == 2) {
            try std.testing.expect(face.mono_advance > 0.0);
        } else {
            try std.testing.expect(face.mono_advance < 0.0);
            try std.testing.expect(face.glyphs[0].xadvance >= face.px * 0.269);
            try std.testing.expect(face.glyphs[text.atlas.ASCII_COUNT].xadvance >= face.px * 0.269);
        }
    }

    const repro_strings = [_][]const u8{
        "Focal Length",
        "Focus Dist",
        "RGB LCD",
        "OLED PenTile",
        "Scroll to zoom",
        "Click UI plane to focus | Keys 1-3 switch mode",
        "HDR Bloom: NORMAL",
    };

    var insts: std.ArrayList(text.atlas.GlyphInstance) = .empty;
    defer insts.deinit(std.testing.allocator);

    for ([_]u16{ 0, 1 }) |font_id| {
        for ([_]u16{ 12, 13, 14 }) |sz| {
            for (repro_strings) |s| {
                insts.clearRetainingCapacity();
                _ = atlas.appendGlyphInstancesBounded(std.testing.allocator, &insts, s, 0.0, 0.0, 20.0, font_id, sz, 0, .{ 255, 255, 255, 255 });

                // Map visible glyph index across each space boundary in `s`.
                var gi_out: usize = 0;
                var prev_was_space = false;
                var prev_right: f32 = 0.0;
                var have_prev = false;
                for (s) |ch| {
                    if (ch == ' ') {
                        prev_was_space = true;
                        continue;
                    }
                    const g = insts.items[gi_out];
                    gi_out += 1;
                    if (prev_was_space and have_prev) {
                        const quad_gap = g.pos[0] - prev_right;
                        // Even with stb_truetype AA bitmap-box overhang, every word gap must stay clearly open (> 1.5 px).
                        try std.testing.expect(quad_gap >= 1.5);
                    }
                    prev_right = g.pos[2];
                    have_prev = true;
                    prev_was_space = false;
                }
                try std.testing.expectEqual(gi_out, insts.items.len);
            }
        }
    }

    // Clay measureCallback returns exact unrounded width so summing words + spaces
    // does not accumulate per-word `@ceil` inflation.
    const sample = "Click UI plane to focus | Keys 1-3 switch mode";
    var sum_w: f32 = 0.0;
    const space_w = text.atlas.TextAtlas.measureCallback(" ", 0, 13, 0, atlas).width;
    var it = std.mem.splitScalar(u8, sample, ' ');
    var first = true;
    while (it.next()) |word| {
        if (!first) sum_w += space_w;
        first = false;
        sum_w += text.atlas.TextAtlas.measureCallback(word, 0, 13, 0, atlas).width;
    }
    var full = atlas.lineMeasure(0, 13, 0);
    full.extend(sample);
    try std.testing.expectApproxEqAbs(full.advance, sum_w, 0.05);

    // Non-baked scaled size (13px from 14px) has no ~0.9px vertical baseline jump across flat-bottom letters.
    insts.clearRetainingCapacity();
    _ = atlas.appendGlyphInstancesBounded(std.testing.allocator, &insts, "FHILMNRT", 0.0, 0.0, 20.0, 0, 13, 0, .{ 255, 255, 255, 255 });
    var min_bot: f32 = std.math.inf(f32);
    var max_bot: f32 = -std.math.inf(f32);
    for (insts.items) |g| {
        min_bot = @min(min_bot, g.pos[3]);
        max_bot = @max(max_bot, g.pos[3]);
    }
    try std.testing.expect(max_bot - min_bot <= 0.15);
}

test "KLA1 subsets save rows, preserve font IDs, and alias excluded slots to fallback" {
    const blob = @embedFile("subset_atlas");
    const atlas = try text.atlas.TextAtlas.init(std.testing.allocator, blob, .{ .upload = false, .min_space_em = 1 });
    defer atlas.deinit();
    const full = try text.atlas.TextAtlas.init(std.testing.allocator, @embedFile("full_atlas"), .{ .upload = false });
    defer full.deinit();
    // KLA1 has one aggregate counter. The only full-coverage face accounts for all genuine misses.
    const mono16 = try text.atlas.parseAtlasBlob(@embedFile("mono16_atlas"));
    try std.testing.expectEqual(@as(usize, mono16.header.missing_glyphs), atlas.missing_glyphs);
    try std.testing.expectEqual(@as(usize, 0), atlas.overflow_glyphs);
    try std.testing.expectEqual(full.faces.len, atlas.faces.len);
    try std.testing.expect(atlas.used_rows < full.used_rows);

    const brand = atlas.pickFace(0, 36).face;
    const mono = atlas.pickFace(1, 64).face;
    const small = atlas.pickFace(1, 16).face;
    const added = atlas.pickFace(1, 32).face;
    try std.testing.expectEqual(@as(f32, 64), mono.px);
    try std.testing.expectEqual(@as(f32, 16), small.px);
    try std.testing.expectEqual(@as(f32, 32), added.px);
    try std.testing.expectEqual(small.font_id, mono.font_id);
    try std.testing.expectEqual(mono.font_id, added.font_id);
    try std.testing.expect(mono.mono_advance > 0);

    const excluded = text.atlas.glyphIndexForCodepoint('X').?;
    for ([_]*const text.atlas.BakedFace{ brand, mono, added }) |face| {
        try std.testing.expectEqualDeep(face.glyphs[text.atlas.FALLBACK_INDEX], face.glyphs[excluded]);
        try std.testing.expectEqualDeep(text.atlas.GlyphMetric{}, face.glyphs[text.atlas.glyphIndexForCodepoint(0xAD).?]);
    }
    try std.testing.expectEqualDeep(brand.glyphs[text.atlas.FALLBACK_INDEX], brand.glyphs[0]);
    try std.testing.expect(!std.meta.eql(small.glyphs[excluded], small.glyphs[text.atlas.FALLBACK_INDEX]));
    try std.testing.expectEqual(full.measureText("kiln", 0, 36, 0).width, atlas.measureText("kiln", 0, 36, 0).width);
    try std.testing.expectEqual(full.measureText("012 -9", 1, 64, 0).width, atlas.measureText("012 -9", 1, 64, 0).width);

    const bitmap = try text.atlas.inflateAtlasBitmap(std.testing.allocator, try text.atlas.parseAtlasBlob(blob));
    defer std.testing.allocator.free(bitmap);
    for ([_]*const text.atlas.BakedFace{ brand, mono }, [_]u8{ 'k', '0' }) |face, cp| {
        const g = face.glyphs[text.atlas.glyphIndexForCodepoint(cp).?];
        try std.testing.expect(!std.meta.eql(g, face.glyphs[text.atlas.FALLBACK_INDEX]));
        const x: usize = @intFromFloat(@round(g.u0 * @as(f32, @floatFromInt(atlas.width))));
        const y: usize = @intFromFloat(@round(g.v0 * @as(f32, @floatFromInt(atlas.height))));
        var ink: usize = 0;
        for (0..@intFromFloat(g.h)) |row| {
            const start = (y + row) * atlas.width + x;
            for (bitmap[start..][0..@intFromFloat(g.w)]) |coverage| ink += @intFromBool(coverage > 0);
        }
        try std.testing.expect(ink > 0);
    }
}

test "CpuDriver runs Clay layout with real KLA1 baked font metrics and zero EGL" {
    const clay = kiln.layout.clay;
    const semantics = kiln.layout.semantics;
    const CpuDriver = kiln.headless.cpu_driver.CpuDriver;

    const App = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
            const card_id = clay.id("card.text");
            clay.openElement(.{
                .id = clay.id("root"),
                .layout = .{
                    .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() },
                    .padding = clay.paddingAll(16),
                },
            });
            clay.openElement(.{
                .id = card_id,
                .layout = .{
                    .sizing = .{ .width = clay.sizingFit(), .height = clay.sizingFit() },
                    .padding = clay.paddingAll(8),
                },
            });
            clay.text("Kiln pure-CPU metrics", .{ .fontId = 0, .fontSize = 18, .textColor = .{ .r = 255, .g = 255, .b = 255, .a = 255 } });
            sem.annotate(card_id, .{ .id = "card.text", .role = .text, .label = "Kiln pure-CPU metrics" });
            clay.closeElement();
            clay.closeElement();
        }
    };

    var app = App{};
    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 640, .height = 480 }, DEMO_ATLAS, .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
    });
    defer drv.deinit();

    drv.stepOne();
    const node = drv.find("card.text").?;
    const measured = drv.atlas.?.measureText("Kiln pure-CPU metrics", 0, 18, 0);
    // Card width = measured text width + 16px horizontal padding (within rounding tolerance)
    try std.testing.expectApproxEqAbs(measured.width + 16.0, node.bounds.w, 2.0);
    try std.testing.expect(node.bounds.h >= 30.0);

    const snap = try drv.snapshotAlloc(std.testing.allocator, false);
    defer std.testing.allocator.free(snap);
    try std.testing.expect(std.mem.find(u8, snap, "\"id\":\"card.text\"") != null);
}

const KLA2_ATLAS = @embedFile("kla2_atlas");

test "KLA2 loads bitmap, wide SDF metrics, extra scalars and named shapes in one atlas" {
    const atlas_mod = text.atlas;
    const allocator = std.testing.allocator;
    const parsed = try atlas_mod.parseAtlasBlob(KLA2_ATLAS);
    try std.testing.expectEqual(atlas_mod.AtlasFormat.kla2, parsed.header.format);
    try std.testing.expectEqual(atlas_mod.AtlasFormat.kla1, (try atlas_mod.parseAtlasBlob(DEMO_ATLAS)).header.format);
    const atlas = try atlas_mod.TextAtlas.init(allocator, KLA2_ATLAS, .{ .upload = false });
    defer atlas.deinit();

    try std.testing.expectEqualSlices(u32, &.{'⌘'}, atlas.extra_codepoints);
    try std.testing.expectEqual(@as(usize, 2), atlas.faces.len);
    const body = atlas.pickFaceForDpr(0, 16, 16).face;
    const display = atlas.pickFaceForDpr(0, 384, 1).face;
    try std.testing.expectEqual(@as(f32, 16), body.px);
    try std.testing.expectEqual(@as(f32, 0), body.sdf_spread_px);
    try std.testing.expectEqual(@as(f32, 384), display.px);
    try std.testing.expectEqual(@as(f32, 6), display.sdf_spread_px);
    const large_a = display.glyphs[atlas_mod.glyphIndexForCodepoint('A').?];
    try std.testing.expect(@max(large_a.w, large_a.h) > 255 and large_a.yoff < -128);

    const icon_names: []const []const u8 = &.{ "arrow", "check", "cross", "curves", "evenodd", "nonzero", "play", "ring" };
    try std.testing.expectEqual(icon_names.len, atlas.shapes.len);
    for (icon_names) |name| {
        const shape = atlas.findShape(name) orelse return error.TestExpectedEqual;
        try std.testing.expectEqualStrings(name, atlas.shapeName(shape));
        try std.testing.expectEqual(std.hash.Wyhash.hash(0, name), shape.name_hash);
        try std.testing.expectEqual(@as(f32, 24), shape.viewbox_w);
        try std.testing.expectEqual(@as(f32, 24), shape.viewbox_h);
    }
    try std.testing.expectEqual(@as(f32, 8), atlas.findShape("nonzero").?.sdf_spread_px);
    try std.testing.expect(atlas.findShape("Ring") == null);
    try std.testing.expect(atlas.findShape("") == null);

    const blocks = try allocator.alloc(i32, atlas.width * atlas.height / 16);
    defer allocator.free(blocks);
    @memset(blocks, 0);
    for (atlas.faces) |*face| {
        for (&face.glyphs) |*g| try checkEacFootprint(atlas, blocks, g.u0, g.v0, g.w, g.h, face.sdf_spread_px > 0);
        for (face.extra_glyphs) |*g| try checkEacFootprint(atlas, blocks, g.u0, g.v0, g.w, g.h, face.sdf_spread_px > 0);
    }
    for (atlas.shapes) |shape| try checkEacFootprint(atlas, blocks, shape.u0, shape.v0, shape.w, shape.h, true);
}

fn checkEacFootprint(atlas: *const text.atlas.TextAtlas, blocks: []i32, u: f32, v: f32, w: f32, h: f32, sdf: bool) !void {
    if (w == 0 or h == 0) return;
    const x: usize = @intFromFloat(@round(u * @as(f32, @floatFromInt(atlas.width))));
    const y: usize = @intFromFloat(@round(v * @as(f32, @floatFromInt(atlas.height))));
    if (sdf) try std.testing.expect(x % 4 == 0 and y % 4 == 0);
    const id: i32 = if (sdf) @intCast(y * atlas.width + x + 1) else -1;
    const right = x + @as(usize, @intFromFloat(w));
    const bottom = y + @as(usize, @intFromFloat(h));
    for (y / 4..(bottom + 3) / 4) |by| {
        for (x / 4..(right + 3) / 4) |bx| {
            const owner = &blocks[by * (atlas.width / 4) + bx];
            try std.testing.expect(owner.* == 0 or owner.* == id);
            owner.* = id;
        }
    }
}

test "KLA2 covers SVG fill rules, exact distance samples, curves and round strokes after EAC decode" {
    const allocator = std.testing.allocator;
    const parsed = try text.atlas.parseAtlasBlob(KLA2_ATLAS);
    const bitmap = try text.atlas.inflateAtlasBitmap(allocator, parsed);
    defer allocator.free(bitmap);
    const atlas = try text.atlas.TextAtlas.init(allocator, KLA2_ATLAS, .{ .upload = false });
    defer atlas.deinit();

    const even = atlas.findShape("evenodd").?;
    const nonzero = atlas.findShape("nonzero").?;
    const play = atlas.findShape("play").?;
    const curves = atlas.findShape("curves").?;
    const ring = atlas.findShape("ring").?;
    const cross_shape = atlas.findShape("cross").?;
    try std.testing.expectEqual(@as(u8, 0), shapePixel(atlas, bitmap, even, 32, 32));
    try std.testing.expectEqual(@as(u8, 255), shapePixel(atlas, bitmap, nonzero, 34, 34));
    // At x=26 the even-odd hole begins; samples at x=25.5 and x=26.5 are ±0.5px.
    try std.testing.expectApproxEqAbs(@as(f32, 149), @as(f32, @floatFromInt(shapePixel(atlas, bitmap, even, 25, 32))), 9);
    try std.testing.expectApproxEqAbs(@as(f32, 106), @as(f32, @floatFromInt(shapePixel(atlas, bitmap, even, 26, 32))), 9);
    // For nonzero fill the interior contour must not introduce a distance-field edge.
    try std.testing.expectEqual(@as(u8, 255), shapePixel(atlas, bitmap, nonzero, 28, 34));
    try std.testing.expect(shapePixel(atlas, bitmap, play, 30, 32) > 220);
    try std.testing.expect(shapePixel(atlas, bitmap, curves, 31, 32) > 220);
    try std.testing.expect(shapePixel(atlas, bitmap, ring, 34, 16) > 170);
    try std.testing.expectEqual(@as(u8, 0), shapePixel(atlas, bitmap, ring, 34, 34));

    // The cross has a round cap beyond (22,22). Near the central intersection the
    // exact boundary is farther from the sample than the radius of a single capsule.
    try std.testing.expect(shapePixel(atlas, bitmap, cross_shape, 21, 21) > 160);
    try std.testing.expect(shapePixel(atlas, bitmap, cross_shape, 19, 19) < 95);
    try std.testing.expect(shapePixel(atlas, bitmap, cross_shape, 33, 33) >= 220);
    for (atlas.shapes) |*shape| try std.testing.expectEqual(@as(u8, 0), shapePixel(atlas, bitmap, shape, 0, 0));
}

fn shapePixel(atlas: *const text.atlas.TextAtlas, bitmap: []const u8, shape: *const text.atlas.BakedShape, dx: usize, dy: usize) u8 {
    const x: usize = @intFromFloat(@round(shape.u0 * @as(f32, @floatFromInt(atlas.width))));
    const y: usize = @intFromFloat(@round(shape.v0 * @as(f32, @floatFromInt(atlas.height))));
    return bitmap[(y + dy) * atlas.width + x + dx];
}

test "hybrid instance lane carries coverage, display SDF, named shapes and positioned runs" {
    const a = std.testing.allocator;
    const atlas = try text.atlas.TextAtlas.init(a, KLA2_ATLAS, .{ .upload = false });
    defer atlas.deinit();
    var list: std.ArrayList(text.atlas.GlyphInstance) = .empty;
    defer list.deinit(a);

    const rgba = [4]u8{ 11, 23, 45, 255 };
    _ = atlas.appendGlyphInstancesBoundedDpr(a, &list, "A", 0, 0, 20, 0, 16, 0, rgba, 2).?;
    _ = atlas.appendGlyphInstancesBounded(a, &list, "A", 0, 0, 384, 0, 384, 0, rgba).?;
    const display_bounds = atlas.appendGlyphInstancesBoundedDpr(a, &list, "g", 0, 0, 384, 0, 320, 0, rgba, 1.5).?;
    const expected_range: f32 = 6 * (320.0 / 384.0) * 1.5;
    try std.testing.expectEqual(@as(f32, 0), list.items[0].sdf_px_range);
    try std.testing.expectEqual(@as(f32, 6), list.items[1].sdf_px_range);
    try std.testing.expectApproxEqAbs(expected_range, list.items[2].sdf_px_range, 1e-5);
    try std.testing.expect(display_bounds.x1 > display_bounds.x0);

    const shape = atlas.findShape("play").?;
    const bounds = atlas.appendShapeInstance(a, &list, "play", 8, 9, shape.w / 2, shape.h, rgba, 2).?;
    try std.testing.expectEqual(text.atlas.TextAtlas.InkBounds{ .x0 = 8, .y0 = 9, .x1 = 40, .y1 = 73 }, bounds);
    const uv = list.items[3].uvNormalized(@floatFromInt(atlas.width), @floatFromInt(atlas.height));
    try std.testing.expectEqual([4]f32{ shape.u0, shape.v0, shape.u1, shape.v1 }, uv);
    try std.testing.expectEqual(shape.sdf_spread_px, list.items[3].sdf_px_range);
    try std.testing.expect(atlas.appendShapeInstance(a, &list, "missing", 0, 0, 64, 64, rgba, 1) == null);

    const glyphs: []const text.atlas.ShapedGlyph = &.{
        .{ .codepoint = 'A', .x_offset = 0.25, .y_offset = -1.25, .x_advance = -12 },
        .{ .codepoint = ' ', .x_advance = -4 },
        .{ .codepoint = 'A', .x_offset = 0.5, .y_offset = 3.5, .x_advance = -20 },
        .{ .codepoint = 0xFFFF_FFFF, .x_advance = 0 },
    };
    const run = atlas.appendShapedGlyphs(a, &list, glyphs, 70, 0, 384, 0, 384, rgba, 2).?;
    try std.testing.expectEqual(@as(usize, 7), list.items.len);
    try std.testing.expectEqual(list.items[1].uv_q, list.items[4].uv_q);
    try std.testing.expectEqual(list.items[4].uv_q, list.items[5].uv_q);
    try std.testing.expectEqual(@as(f32, 15.75), list.items[4].pos[0] - list.items[5].pos[0]);
    try std.testing.expectEqual(@as(f32, 4.75), list.items[5].pos[1] - list.items[4].pos[1]);
    try std.testing.expectEqual(@as(f32, 12), list.items[5].sdf_px_range);
    try std.testing.expectEqual(rgba, list.items[5].color);
    try std.testing.expect(run.x0 <= list.items[6].pos[0] and run.x1 >= list.items[4].pos[2]);
    var fallback: std.ArrayList(text.atlas.GlyphInstance) = .empty;
    defer fallback.deinit(a);
    _ = atlas.appendGlyphInstancesBounded(a, &fallback, "?", 0, 0, 384, 0, 384, 0, rgba).?;
    try std.testing.expectEqual(fallback.items[0].uv_q, list.items[6].uv_q);
}

test "KLA2 rejects bounded header and LZ4 mutations before allocating decoded data" {
    const a = std.testing.allocator;
    const blob = try a.dupe(u8, KLA2_ATLAS);
    defer a.free(blob);
    // Header version, geometry, counts, compressed lengths, and trailing data.
    const header_offsets: []const usize = &.{ 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52 };
    for (header_offsets) |offset| {
        std.mem.writeInt(u32, blob[offset..][0..4], std.math.maxInt(u32), .little);
        try std.testing.expectError(error.BadTextAtlas, text.atlas.parseAtlasBlob(blob));
        @memcpy(blob[offset..][0..4], KLA2_ATLAS[offset..][0..4]);
    }
    for (0..56) |n| try std.testing.expectError(error.BadTextAtlas, text.atlas.parseAtlasBlob(blob[0..n]));
    try std.testing.expectError(error.BadTextAtlas, text.atlas.parseAtlasBlob(blob[0 .. blob.len - 1]));
    const parsed = try text.atlas.parseAtlasBlob(blob);
    const eac_base = 56 + parsed.metadata.len;
    // Rehash after corrupting the first chunk's compressed or inflated size.
    for ([_]usize{ eac_base, eac_base + 4 }) |offset| {
        std.mem.writeInt(u32, blob[offset..][0..4], std.math.maxInt(u32), .little);
        std.mem.writeInt(u64, blob[blob.len - 8 ..][0..8], std.hash.Wyhash.hash(0, blob[eac_base .. blob.len - 8]), .little);
        try std.testing.expectError(error.BadTextAtlas, text.atlas.parseAtlasBlob(blob));
        @memcpy(blob[offset..][0..4], KLA2_ATLAS[offset..][0..4]);
    }

    @memcpy(blob, KLA2_ATLAS);
    var random = std.Random.DefaultPrng.init(0x4B4C4132);
    for (0..64) |_| {
        const offset = random.random().intRangeLessThan(usize, eac_base, blob.len);
        blob[offset] ^= @as(u8, 1) << random.random().int(u3);
        try std.testing.expectError(error.BadTextAtlas, text.atlas.parseAtlasBlob(blob));
        blob[offset] = KLA2_ATLAS[offset];
    }
}

test "KLA2 rejects invalid glyph geometry, nonfinite metadata, names and ordering" {
    const a = std.testing.allocator;
    const parsed = try text.atlas.parseAtlasBlob(KLA2_ATLAS);
    const hdr = parsed.header;
    const glyph_stride = 14;
    const face_stride = 26 + (text.atlas.GLYPHS_PER_FACE + hdr.extra_codepoint_count) * glyph_stride;
    const shape_base = hdr.extra_codepoint_count * 4 + hdr.face_count * face_stride +
        hdr.font_count * text.atlas.KERN_N * text.atlas.KERN_N * 2;
    const string_base = shape_base + hdr.shape_count * 36;
    const metadata = try a.alloc(u8, string_base + hdr.string_len);
    defer a.free(metadata);
    try text.lz4.decompress(parsed.metadata, metadata);

    const first_face = hdr.extra_codepoint_count * 4;
    const large_a = first_face + face_stride + 26 + text.atlas.glyphIndexForCodepoint('A').? * glyph_stride;
    const nan: u32 = @bitCast(std.math.nan(f32));
    const inf: u32 = @bitCast(std.math.inf(f32));
    const mutations = [_]struct { at: usize, len: usize, value: u32 }{
        .{ .at = first_face + 2, .len = 4, .value = nan }, // face px
        .{ .at = first_face + 22, .len = 4, .value = inf }, // face spread
        .{ .at = large_a, .len = 2, .value = 1 }, // SDF glyph x alignment
        .{ .at = large_a + 4, .len = 2, .value = 65535 }, // glyph exceeds the texture
        .{ .at = shape_base, .len = 4, .value = 0 }, // name hash
        .{ .at = shape_base + 8, .len = 4, .value = 0xFFFF_FFFF }, // name offset
        .{ .at = shape_base + 12, .len = 4, .value = 0xFFFF_FFFF }, // name length
        .{ .at = shape_base + 16, .len = 2, .value = 1 }, // SDF icon x alignment
        .{ .at = shape_base + 20, .len = 2, .value = 0 }, // zero shape width
        .{ .at = shape_base + 24, .len = 4, .value = nan }, // viewbox width
        .{ .at = shape_base + 28, .len = 4, .value = 0 }, // viewbox height
        .{ .at = shape_base + 32, .len = 4, .value = inf }, // shape spread
        .{ .at = string_base, .len = 1, .value = 0xFF }, // invalid UTF-8
    };
    for (mutations) |mutation| {
        const field = metadata[mutation.at..][0..mutation.len];
        var original: [4]u8 = undefined;
        @memcpy(original[0..field.len], field);
        var wire: [4]u8 = undefined;
        std.mem.writeInt(u32, &wire, mutation.value, .little);
        @memcpy(field, wire[0..field.len]);
        try expectBadKla2Metadata(a, parsed, metadata);
        @memcpy(field, original[0..field.len]);
    }

    // Give two consecutive records the same valid name/hash while retaining
    // tight offsets. A duplicate must be rejected even when hash checks pass.
    const first_name_len = std.mem.readInt(u32, metadata[shape_base + 12 ..][0..4], .little);
    const second_name_len = std.mem.readInt(u32, metadata[shape_base + 36 + 12 ..][0..4], .little);
    try std.testing.expect(first_name_len + second_name_len <= hdr.string_len);
    @memcpy(metadata[shape_base + 36 ..][0..8], metadata[shape_base..][0..8]);
    std.mem.writeInt(u32, metadata[shape_base + 36 + 12 ..][0..4], first_name_len, .little);
    @memcpy(metadata[string_base + first_name_len ..][0..first_name_len], metadata[string_base..][0..first_name_len]);
    try expectBadKla2Metadata(a, parsed, metadata);
}

fn expectBadKla2Metadata(a: std.mem.Allocator, parsed: text.atlas.ParsedAtlas, metadata: []const u8) !void {
    var compressed = try text.lz4.compress(a, metadata);
    defer compressed.deinit(a);
    const blob = try a.alloc(u8, 56 + compressed.items.len + parsed.compressed.len);
    defer a.free(blob);
    @memcpy(blob[0..56], KLA2_ATLAS[0..56]);
    std.mem.writeInt(u32, blob[32..36], @intCast(compressed.items.len), .little);
    @memcpy(blob[56..][0..compressed.items.len], compressed.items);
    @memcpy(blob[56 + compressed.items.len ..], parsed.compressed);
    _ = try text.atlas.parseAtlasBlob(blob);
    try std.testing.expectError(error.BadTextAtlas, text.atlas.TextAtlas.init(a, blob, .{ .upload = false }));
}

comptime {
    if (@import("atlas_test_options").gpu) _ = HybridGpuTests;
}

const HybridGpuTests = struct {
    const width = 320;
    const height = 192;
    const gl = kiln.gfx.gl.c;
    const pass = kiln.gfx.pass;
    const a = std.testing.allocator;

    test "KLA2 GPU draws coverage, display SDF and a named icon in one instanced draw" {
        var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = width, .height = height });
        defer egl.deinit();
        egl.bind();
        const caps = kiln.gfx.gl.GlCaps.probe();
        try drawHybridAtlas(caps, false);
        if (caps.has_r11_eac) try drawHybridAtlas(caps, true);
    }

    fn drawHybridAtlas(caps: kiln.gfx.gl.GlCaps, compressed: bool) !void {
        const atlas = try text.atlas.TextAtlas.init(a, KLA2_ATLAS, .{ .use_r11_eac = compressed });
        defer atlas.deinit();
        try std.testing.expectEqual(compressed, atlas.uploaded_compressed);
        var programs = kiln.gfx.shaders.ProgramCache.init(a, caps);
        defer programs.deinit(true);
        const program = try programs.link(kiln.gfx.shaders.TEXT_VERT_SRC, kiln.gfx.shaders.TEXT_FRAG_SRC);
        defer gl.glDeleteProgram(program);

        var instances: std.ArrayList(text.atlas.GlyphInstance) = .empty;
        defer instances.deinit(a);
        const rgba: [4]u8 = @splat(255);
        const body = atlas.appendGlyphInstancesBounded(a, &instances, "A", 8, 8, 20, 0, 16, 0, rgba).?;
        const display = atlas.appendGlyphInstancesBounded(a, &instances, "A", 60, 0, 180, 0, 192, 0, rgba).?;
        _ = atlas.appendShapeInstance(a, &instances, "evenodd", 236, 32, 64, 64, rgba, 1).?;
        try std.testing.expectEqual(@as(usize, 3), instances.items.len);
        try std.testing.expect(instances.items[0].sdf_px_range == 0 and instances.items[1].sdf_px_range > 0);

        var vao: gl.GLuint = 0;
        var vbo: gl.GLuint = 0;
        pass.initVao(text.atlas.GlyphInstance, &vao, caps.separate_vertex_bindings);
        defer gl.glDeleteVertexArrays(1, &vao);
        gl.glGenBuffers(1, &vbo);
        defer gl.glDeleteBuffers(1, &vbo);
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo);
        gl.glBufferData(gl.GL_ARRAY_BUFFER, @intCast(instances.items.len * @sizeOf(text.atlas.GlyphInstance)), instances.items.ptr, gl.GL_STATIC_DRAW);
        pass.bindInstanceBuffer(text.atlas.GlyphInstance, vbo, 0, caps.separate_vertex_bindings);
        gl.glViewport(0, 0, width, height);
        gl.glClearColor(0, 0, 0, 0);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
        const ubo = bindZeroFrameUbos(program);
        defer gl.glDeleteBuffers(1, &ubo);
        gl.glUseProgram(program);
        gl.glUniform2f(gl.glGetUniformLocation(program, "uVirtualRes"), width, height);
        gl.glUniform2f(gl.glGetUniformLocation(program, "uInvAtlasSize"), 1 / @as(f32, @floatFromInt(atlas.width)), 1 / @as(f32, @floatFromInt(atlas.height)));
        gl.glUniform1i(gl.glGetUniformLocation(program, "uAtlas"), 0);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, atlas.tex_id);
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(instances.items.len));

        const pixels = try a.alloc([4]u8, width * height);
        defer a.free(pixels);
        gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, pixels.ptr);
        try std.testing.expectEqual(@as(gl.GLenum, gl.GL_NO_ERROR), gl.glGetError());
        try std.testing.expect(litPixels(pixels, body) > 10);
        try std.testing.expect(litPixels(pixels, display) > 1000);
        try std.testing.expect(pixelAlpha(pixels, 253, 48) > 230);
        try std.testing.expectEqual(@as(u8, 0), pixelAlpha(pixels, 268, 64));
    }

    fn bindZeroFrameUbos(program: gl.GLuint) gl.GLuint {
        // TEXT_VERT_SRC declares ClipBlock and GroupBlock; Apple Software Renderer dereferences null if unbound.
        var ubo: gl.GLuint = 0;
        const zeros: [kiln.gfx.renderer.frame_tables.MAX_GPU_CLIPS * @sizeOf(kiln.gfx.renderer.frame_tables.ClipEntry)]u8 = @splat(0);
        gl.glGenBuffers(1, &ubo);
        gl.glBindBuffer(gl.GL_UNIFORM_BUFFER, ubo);
        gl.glBufferData(gl.GL_UNIFORM_BUFFER, zeros.len, &zeros, gl.GL_STATIC_DRAW);
        const clip_idx = gl.glGetUniformBlockIndex(program, kiln.gfx.shaders.CLIP_BLOCK_NAME);
        if (clip_idx != gl.GL_INVALID_INDEX) gl.glUniformBlockBinding(program, clip_idx, kiln.gfx.shaders.CLIP_BLOCK_BINDING);
        const group_idx = gl.glGetUniformBlockIndex(program, kiln.gfx.shaders.GROUP_BLOCK_NAME);
        if (group_idx != gl.GL_INVALID_INDEX) gl.glUniformBlockBinding(program, group_idx, kiln.gfx.shaders.GROUP_BLOCK_BINDING);
        gl.glBindBufferBase(gl.GL_UNIFORM_BUFFER, kiln.gfx.shaders.CLIP_BLOCK_BINDING, ubo);
        gl.glBindBufferBase(gl.GL_UNIFORM_BUFFER, kiln.gfx.shaders.GROUP_BLOCK_BINDING, ubo);
        return ubo;
    }

    fn pixelAlpha(pixels: []const [4]u8, x: usize, y: usize) u8 {
        return pixels[(height - 1 - y) * width + x][3];
    }

    fn litPixels(pixels: []const [4]u8, bounds: text.atlas.TextAtlas.InkBounds) usize {
        var count: usize = 0;
        const x0: usize = @intFromFloat(@max(0, @floor(bounds.x0)));
        const y0: usize = @intFromFloat(@max(0, @floor(bounds.y0)));
        const x1: usize = @min(width, @as(usize, @intFromFloat(@ceil(bounds.x1))));
        const y1: usize = @min(height, @as(usize, @intFromFloat(@ceil(bounds.y1))));
        for (y0..y1) |y| {
            for (x0..x1) |x| {
                if (pixelAlpha(pixels, x, y) > 128) count += 1;
            }
        }
        return count;
    }
};
