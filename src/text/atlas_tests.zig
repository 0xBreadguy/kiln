const std = @import("std");
const kiln = @import("kiln");
const text = kiln.text;

const DEMO_ATLAS = @embedFile("demo_atlas");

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
