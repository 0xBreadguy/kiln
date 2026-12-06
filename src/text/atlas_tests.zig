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

    var insts = std.ArrayList(text.atlas.GlyphInstance).init(std.testing.allocator);
    defer insts.deinit();

    for ([_]u16{ 0, 1 }) |font_id| {
        for ([_]u16{ 12, 13, 14 }) |sz| {
            for (repro_strings) |s| {
                insts.clearRetainingCapacity();
                _ = atlas.appendGlyphInstancesBounded(&insts, s, 0.0, 0.0, 20.0, font_id, sz, 0, .{ 255, 255, 255, 255 });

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
    _ = atlas.appendGlyphInstancesBounded(&insts, "FHILMNRT", 0.0, 0.0, 20.0, 0, 13, 0, .{ 255, 255, 255, 255 });
    var min_bot: f32 = std.math.inf(f32);
    var max_bot: f32 = -std.math.inf(f32);
    for (insts.items) |g| {
        min_bot = @min(min_bot, g.pos[3]);
        max_bot = @max(max_bot, g.pos[3]);
    }
    try std.testing.expect(max_bot - min_bot <= 0.15);
}
