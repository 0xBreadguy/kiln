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
