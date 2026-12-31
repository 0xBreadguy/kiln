//! Deterministic, bounded property tests for the normal CPU test step.
const std = @import("std");
const kiln = @import("kiln");
const behaviors = @import("kiln-behaviors");
const lz4 = kiln.text.lz4;
const eac = kiln.text.eac_r11;
const atlas = kiln.text.atlas;
const testing = std.testing;
const allocator = testing.allocator;
const Random = std.Random;
const Prng = Random.DefaultPrng;

fn pick(r: Random, choices: []const []const u8) []const u8 {
    return choices[r.uintLessThan(usize, choices.len)];
}

fn flipBit(r: Random, bytes: []u8) void {
    bytes[r.uintLessThan(usize, bytes.len)] ^= @as(u8, 1) << r.int(u3);
}

fn whitespace(r: Random, w: *std.Io.Writer) !void {
    try w.writeAll(pick(r, &.{ "", " ", "\t", "\n", " \r\n\t" }));
}

fn jsonString(r: Random, w: *std.Io.Writer, prefix: []const u8) !void {
    try w.writeByte('"');
    try w.writeAll(prefix);
    for (0..r.uintLessThan(usize, 4)) |_| {
        try w.writeAll(pick(r, &.{
            "ab",             "0123456789abcdef0123456789abcdef!",
            "é字🍞",
            "\\\"",           "\\\\",
            "\\/",            "\\b",
            "\\f",            "\\n",
            "\\r",            "\\t",
            "\\u0000",        "\\u20ac",
            "\\uD83C\\uDF5E",
        }));
    }
    try w.writeByte('"');
}

// Only one child recurses, so the document size is linear even at depth 24.
fn jsonValue(r: Random, w: *std.Io.Writer, depth: usize) std.Io.Writer.Error!void {
    try whitespace(r, w);
    if (depth == 0) {
        switch (r.int(u2)) {
            0 => try jsonString(r, w, ""),
            1 => try w.print("{d}", .{r.int(i64)}),
            else => try w.writeAll(pick(r, &.{
                "null",   "true",   "false",    "0", "-0", "18446744073709551616123",
                "-0.125", "2E+309", "1.234e-5",
            })),
        }
    } else {
        const object = r.boolean();
        try w.writeByte(if (object) '{' else '[');
        const count = r.intRangeAtMost(usize, 1, 3);
        const nested = r.uintLessThan(usize, count);
        for (0..count) |i| {
            if (i != 0) try w.writeByte(',');
            if (object) {
                try whitespace(r, w);
                // Distinct even after a single bit flip. Cursor rejects duplicate keys.
                try jsonString(r, w, "aabbcc"[2 * i ..][0..2]);
                try whitespace(r, w);
                try w.writeByte(':');
            }
            try jsonValue(r, w, if (i == nested) depth - 1 else 0);
        }
        try w.writeByte(if (object) '}' else ']');
    }
    try whitespace(r, w);
}

fn freeToken(token: std.json.Token) void {
    switch (token) {
        .allocated_number, .allocated_string => |bytes| allocator.free(bytes),
        else => {},
    }
}

fn checkTokens(input: []const u8, valid: bool, when: std.json.AllocWhen) !void {
    var oracle = std.json.Scanner.initCompleteInput(allocator, input);
    defer oracle.deinit();
    var scanner: kiln.json.scan.Scanner = .{ .bytes = input };
    defer scanner.deinit(allocator);
    for (0..input.len + 1) |_| {
        const before = scanner.pos;
        const token = scanner.nextAllocMax(allocator, when, input.len) catch |err| switch (err) {
            error.SyntaxError, error.UnexpectedEndOfInput => return testing.expect(!valid),
            else => return err,
        };
        defer freeToken(token);
        if (valid) {
            const expected = try oracle.nextAllocMax(allocator, when, input.len);
            defer freeToken(expected);
            try testing.expectEqualDeep(expected, token);
        }
        if (token == .end_of_document) return testing.expect(valid);
        try testing.expect(scanner.pos > before and scanner.pos <= input.len);
    }
    return error.ScannerDidNotTerminate;
}

fn readCursor(input: []const u8) !void {
    var cursor: kiln.json.cursor.Cursor = .{ .a = allocator, .rest = input };
    cursor.space();
    try cursor.skip();
    try cursor.finish();
}

fn checkJson(input: []const u8, expected: ?bool) !void {
    errdefer std.debug.print("JSON bytes {x}\n", .{input});
    const valid = try std.json.validate(allocator, input);
    if (expected) |want| try testing.expectEqual(want, valid);
    try checkTokens(input, valid, .alloc_if_needed);
    try checkTokens(input, valid, .alloc_always);
    readCursor(input) catch |err| switch (err) {
        error.SyntaxError, error.UnexpectedEndOfInput, error.DuplicateField => return testing.expect(!valid),
        else => return err,
    };
    try testing.expect(valid);
}

test "JSON scanners agree on tokens, allocation tags and syntax through depth 24" {
    var prng = Prng.init(0x4a534f4e);
    const r = prng.random();
    try checkJson("[{},[],\"\",0,-0]", true);
    var buf: [16384]u8 = undefined;
    for (0..320) |i| {
        var w: std.Io.Writer = .fixed(&buf);
        try jsonValue(r, &w, if (i % 16 == 0) 24 else r.uintLessThan(usize, 7));
        const input = w.buffered();
        try checkJson(input, true);
        try checkJson(input[0..r.uintLessThan(usize, input.len)], null);
        const pos = r.uintLessThan(usize, input.len);
        const original = input[pos];
        input[pos] = r.int(u3); // Forbidden even outside strings.
        try checkJson(input, false);
        input[pos] = original;
        flipBit(r, input);
        try checkJson(input, null);
    }
    for ([_][]const u8{
        "\"\\uD800\"", "\"\\uDC00\"", "\"\\uD800\\u0041\"", "\"\xed\xa0\x80\"",
        "00",          "-01",         "[1,]",               "{\"x\":0,}",
        "[}",          "{]",          "[]]",                "[",
        "1e+",         "null true",
    }) |bad| try checkJson(bad, false);
}

const seeds = 200;
const operations = 64;

test "TextEdit preserves UTF-8, caret boundaries and single-line byte limits" {
    for (0..seeds) |seed| {
        var prng = Prng.init(0x1000 + seed);
        const r = prng.random();
        var ed: behaviors.TextEdit = .{ .max_bytes = 32 };
        defer ed.deinit(allocator);
        for (0..operations) |i| {
            errdefer std.debug.print("TextEdit seed {d}, operation {d}\n", .{ seed, i });
            const before = ed.len();
            const extend = r.boolean();
            var bytes: [12]u8 = undefined;
            r.bytes(&bytes);
            const text = pick(r, &.{
                &bytes,             "two words",      "a_b!",
                "é字🍞",
                "\x00\t\n\r\x7fok", "\xff\x80ab\xc3", "\xed\xa0\x80",
                "",
            });
            switch (r.uintLessThan(u8, 24)) {
                0...5 => _ = try ed.insertText(allocator, text),
                6, 7 => try ed.setText(allocator, text),
                8 => _ = ed.backspace(),
                9 => _ = ed.deleteForward(),
                10 => _ = ed.deleteWordBackward(),
                11 => _ = ed.deleteWordForward(),
                12 => _ = ed.killToLineStart(),
                13 => _ = ed.killToLineEnd(),
                14 => ed.moveLeft(extend),
                15 => ed.moveRight(extend),
                16 => ed.moveWordLeft(extend),
                17 => ed.moveWordRight(extend),
                18 => ed.moveHome(extend),
                19 => ed.moveEnd(extend),
                20 => ed.setCursorByte(r.uintAtMost(usize, before + 2), extend),
                21 => ed.selectAll(),
                22 => ed.collapseSelection(extend),
                else => ed.max_bytes = r.uintAtMost(usize, 32),
            }
            try testing.expect(std.unicode.utf8ValidateSlice(ed.text()));
            for ([_]usize{ ed.cursor, ed.anchor }) |pos| {
                try testing.expect(pos <= ed.len());
                try testing.expect(pos == ed.len() or ed.text()[pos] & 0xc0 != 0x80);
            }
            for (ed.text()) |b| try testing.expect(b >= 0x20 and b != 0x7f);
            // Lowering max_bytes doesn't truncate existing text, but it can't grow.
            try testing.expect(ed.len() <= @max(before, ed.max_bytes));
        }
    }
}

fn sampleFloat(r: Random) f32 {
    return switch (r.int(u4)) {
        0 => std.math.nan(f32),
        1 => std.math.inf(f32),
        2 => -std.math.inf(f32),
        3 => std.math.floatMax(f32),
        4 => -std.math.floatMax(f32),
        5 => 0,
        6 => 1,
        7 => -1,
        8, 9 => r.float(f32),
        else => r.float(f32) * 2000 - 500,
    };
}

test "SliderState keeps finite bounds and restores the original drag value exactly" {
    for (0..seeds) |seed| {
        var prng = Prng.init(0x2000 + seed);
        const r = prng.random();
        var slider = behaviors.SliderState.init(-10, 10, 0, 1);
        var origin: ?f32 = null;
        for (0..operations) |i| {
            errdefer std.debug.print("SliderState seed {d}, operation {d}\n", .{ seed, i });
            const x = sampleFloat(r);
            switch (r.int(u3)) {
                0 => {
                    slider = behaviors.SliderState.init(x, sampleFloat(r), sampleFloat(r), sampleFloat(r));
                    origin = null;
                },
                1 => _ = slider.setValue(x),
                2 => _ = slider.setNormalized(x),
                3 => _ = slider.nudge(x, r.boolean()),
                4 => {
                    if (origin == null) origin = slider.value;
                    _ = slider.beginDrag(x, sampleFloat(r), sampleFloat(r));
                },
                5 => _ = slider.updateDrag(x, sampleFloat(r), sampleFloat(r)),
                6 => {
                    slider.endDrag();
                    origin = null;
                },
                7 => {
                    if (origin != null and r.boolean()) slider.max = slider.value;
                    const expected = std.math.clamp(origin orelse slider.value, slider.min, slider.max);
                    const changed = expected != slider.value;
                    try testing.expectEqual(changed, slider.cancelDrag());
                    try testing.expectEqual(expected, slider.value);
                    origin = null;
                },
            }
            try testing.expectEqual(origin != null, slider.dragging);
            try testing.expect(std.math.isFinite(slider.value));
            try testing.expect(slider.min <= slider.value and slider.value <= slider.max);
            const t = slider.normalized();
            try testing.expect(std.math.isFinite(t) and t >= 0 and t <= 1);
        }
    }
}

fn checkScroll(sc: behaviors.ScrollState) !void {
    for (sc.offset, sc.velocity, sc.maxScroll()) |offset, velocity, max| {
        try testing.expect(std.math.isFinite(offset) and std.math.isFinite(velocity));
        try testing.expect(0 <= offset and offset <= max);
    }
}

test "ScrollState stays clamped, ensures visibility idempotently and settles" {
    for (0..seeds) |seed| {
        var prng = Prng.init(0x3000 + seed);
        const r = prng.random();
        var sc: behaviors.ScrollState = .{};
        sc.setExtents(100, 200, 700, 900);
        for (0..operations) |i| {
            errdefer std.debug.print("ScrollState seed {d}, operation {d}\n", .{ seed, i });
            const x = sampleFloat(r);
            const y = sampleFloat(r);
            const margin = sampleFloat(r);
            switch (r.uintLessThan(u8, 7)) {
                0 => sc.setExtents(x, y, sampleFloat(r), sampleFloat(r)),
                1 => _ = sc.scrollTo(x, y),
                2 => _ = sc.scrollBy(x, y),
                3 => sc.addImpulse(x, y),
                4 => _ = sc.step(x),
                5 => {
                    _ = sc.ensureVisibleX(x, y, margin);
                    try testing.expect(!sc.ensureVisibleX(x, y, margin));
                },
                else => {
                    _ = sc.ensureVisibleY(x, y, margin);
                    try testing.expect(!sc.ensureVisibleY(x, y, margin));
                },
            }
            try checkScroll(sc);
            // Advance a copy so momentum survives into the next random operation.
            var probe = sc;
            for (0..80) |_| {
                if (!probe.isMoving()) break;
                _ = probe.step(0.125);
                try checkScroll(probe);
            }
            try testing.expect(!probe.isMoving());
        }
    }
}

test "ListNav keeps active and selected indices in bounds as the list changes" {
    const labels = [_][]const u8{ "Apple", "apricot", "BANANA", "blueberry", "Pear" };
    for (0..seeds) |seed| {
        var prng = Prng.init(0x4000 + seed);
        const r = prng.random();
        var nav: behaviors.ListNav = .{};
        for (0..operations) |i| {
            errdefer std.debug.print("ListNav seed {d}, operation {d}\n", .{ seed, i });
            switch (r.uintLessThan(u8, 9)) {
                0 => nav.setCount(switch (r.int(u2)) {
                    0 => 0,
                    1 => std.math.maxInt(usize),
                    else => r.uintAtMost(usize, 32),
                }),
                1 => _ = nav.first(),
                2 => _ = nav.last(),
                3 => _ = nav.activate(r.uintAtMost(usize, 32)),
                4 => _ = nav.move(switch (r.int(u2)) {
                    0 => std.math.minInt(i32),
                    1 => std.math.maxInt(i32),
                    else => r.intRangeAtMost(i32, -16, 16),
                }),
                5 => _ = nav.page(if (r.boolean()) r.int(usize) else r.uintAtMost(usize, 10), r.boolean()),
                6 => _ = nav.commitActive(),
                7 => _ = nav.typeahead(labels[0..r.uintAtMost(usize, labels.len)], pick(r, &.{ "", "a", "Ap", "b", "P", "z" })),
                else => nav.wrap = !nav.wrap,
            }
            if (nav.active) |idx| try testing.expect(idx < nav.count);
            if (nav.selected) |idx| try testing.expect(idx < nav.count);
        }
    }
}

test "TabFocusOrder matches stable positive-index buckets then document order in both directions" {
    const order = behaviors.TabFocusOrder;
    const ids = "abcdefghijklmnopqrstuvwx";
    for (0..seeds) |seed| {
        var prng = Prng.init(0x5000 + seed);
        const r = prng.random();
        for (0..operations) |i| {
            errdefer std.debug.print("TabFocusOrder seed {d}, operation {d}\n", .{ seed, i });
            var buf: [ids.len]behaviors.FocusItem = undefined;
            const items = buf[0..r.uintAtMost(usize, buf.len)];
            var floor: usize = 0;
            for (items, 0..) |*item, j| {
                item.* = .{
                    .id = if (r.int(u4) == 0) "" else ids[j..][0..1],
                    .focusable = r.int(u2) != 0,
                    .disabled = r.int(u2) == 0,
                    .modal = r.int(u3) == 0,
                    .tab_index = r.intRangeAtMost(i16, -2, 5),
                };
                if (item.modal) floor = j;
            }
            try testing.expectEqual(floor, order.modalFloor(items));
            var ring: [ids.len][]const u8 = undefined;
            var n: usize = 0;
            for ([_]i16{ 1, 2, 3, 4, 5, 0 }) |rank| {
                for (items[floor..]) |item| {
                    if (item.tab_index != rank or !item.focusable or item.disabled or item.id.len == 0) continue;
                    ring[n] = item.id;
                    n += 1;
                }
            }
            const first: ?[]const u8 = if (n == 0) null else ring[0];
            const last: ?[]const u8 = if (n == 0) null else ring[n - 1];
            try testing.expectEqualDeep(first, order.first(items));
            try testing.expectEqualDeep(last, order.last(items));
            try testing.expectEqualDeep(first, order.step(items, null, false));
            try testing.expectEqualDeep(last, order.step(items, null, true));
            for (ring[0..n], 0..) |id, j| {
                const next = ring[(j + 1) % n];
                try testing.expectEqualDeep(@as(?[]const u8, next), order.step(items, id, false));
                try testing.expectEqualDeep(@as(?[]const u8, id), order.step(items, next, true));
            }
        }
    }
}

test "LZ4 round-trips all encoders and bounds writes on truncated and mutated blocks" {
    var prng = Prng.init(0x4c5a34);
    const r = prng.random();
    var buf: [1024]u8 = undefined;
    const guard: [16]u8 = @splat(0xa5);
    var scratch: [buf.len + 2 * guard.len]u8 = undefined;
    for (0..112) |i| {
        errdefer std.debug.print("LZ4 case {d}\n", .{i});
        const input = buf[0..if (i < 17) i else r.uintAtMost(usize, buf.len)];
        r.bytes(input);
        switch (i % 4) {
            0 => {},
            1 => @memset(input, r.int(u8)),
            2 => {
                const period = r.intRangeAtMost(usize, 2, 24);
                for (input, 0..) |*b, j| b.* = input[j % period];
            },
            else => for (input, 0..) |*b, j| {
                if (j % 32 < 16) b.* = @truncate(j % 8);
            },
        }
        inline for (.{ lz4.compress, lz4.compressDense, lz4.compressFast }) |compress| {
            var compressed = try compress(allocator, input);
            defer compressed.deinit(allocator);
            const block = compressed.items;
            const output = scratch[guard.len..][0..input.len];
            @memset(&scratch, 0xa5);
            try lz4.decompress(block, output);
            try testing.expectEqualSlices(u8, input, output);
            try testing.expectError(error.BadTextAtlas, lz4.decompress(block[0..r.uintLessThan(usize, block.len)], output));
            // Raw LZ4 has no checksum. A flipped literal may still decode successfully.
            flipBit(r, block);
            lz4.decompress(block, output) catch |err| try testing.expectEqual(error.BadTextAtlas, err);
            // No initial literals means the first match cannot have a valid offset.
            if (block.len >= 3) {
                block[0] &= 0x0f;
                try testing.expectError(error.BadTextAtlas, lz4.decompress(block, output));
            }
            try testing.expectEqualSlices(u8, &guard, scratch[0..guard.len]);
            try testing.expectEqualSlices(u8, &guard, scratch[guard.len + input.len ..][0..guard.len]);
        }
    }
}

fn checkPixels(pixels: []const u8, decoded: []const u8) !void {
    for (pixels, decoded) |a, b| {
        if (a == 0) try testing.expectEqual(@as(u8, 0), b);
    }
    // The codec is lossy. Also catch a blank image passing the transparency check.
    const quality = eac.measureQuality(pixels, decoded);
    try testing.expectEqual(@as(usize, 0), quality.zero_leaks);
    try testing.expect(quality.rmse < 32);
}

test "EAC R11 preserves transparent pixels in random blocks and images" {
    var prng = Prng.init(0x454143);
    const r = prng.random();
    for (0..128) |i| {
        var block: [16]u8 = undefined;
        r.bytes(&block);
        if (i < 96) block[i % 16] = 0;
        try checkPixels(&block, &eac.decodeBlock(&eac.encodeBlock(&block)));
    }
    for (0..24) |_| {
        const width = 4 * r.intRangeAtMost(usize, 1, 4);
        const height = 4 * r.intRangeAtMost(usize, 1, 4);
        var buf: [16 * 16]u8 = undefined;
        const pixels = buf[0 .. width * height];
        r.bytes(pixels);
        for (pixels) |*px| {
            if (r.int(u2) == 0) px.* = 0;
        }
        const encoded = try eac.encodeImage(allocator, pixels, width, height);
        defer allocator.free(encoded);
        var decoded: [buf.len]u8 = undefined;
        try eac.decodeImage(encoded, decoded[0..pixels.len], width, height);
        try checkPixels(pixels, decoded[0..pixels.len]);
    }
}

test "EAC stream rejects tampering and checks chunk lengths even with a valid Wyhash" {
    var prng = Prng.init(0x45414311);
    const r = prng.random();
    var raw: [512]u8 = undefined;
    var back: [raw.len]u8 = undefined;
    for (0..64) |i| {
        const input = raw[0 .. 8 * (i + 1)];
        r.bytes(input);
        const output = back[0..input.len];
        const stream = try eac.compressStream(allocator, input);
        defer allocator.free(stream);
        try eac.decompressStream(stream, output);
        try testing.expectEqualSlices(u8, input, output);
        try testing.expectError(error.BadTextAtlas, eac.decompressStream(stream[0..r.uintLessThan(usize, stream.len)], output));
        const payload = stream[0 .. stream.len - 8];
        const hash = stream[payload.len..][0..8];
        const pos = r.uintLessThan(usize, stream.len);
        const saved = stream[pos];
        stream[pos] ^= @as(u8, 1) << r.int(u3);
        try testing.expectError(error.BadTextAtlas, eac.decompressStream(stream, output));
        stream[pos] = saved;
        // Each small stream holds a single chunk with packed and raw u32 lengths.
        const field = if (i % 2 == 0) payload[0..4] else payload[4..8];
        std.mem.writeInt(u32, field, r.int(u32) | 0x80000000, .little);
        std.mem.writeInt(u64, hash, std.hash.Wyhash.hash(0, payload), .little);
        try testing.expectError(error.BadTextAtlas, eac.decompressStream(stream, output));
    }
}

fn decodeMetadata(parsed: atlas.ParsedAtlas) !void {
    const h = parsed.header;
    const faces = try allocator.alloc(atlas.BakedFace, h.face_count);
    defer allocator.free(faces);
    const kern = try allocator.alloc([atlas.KERN_N * atlas.KERN_N]i16, h.font_count);
    defer allocator.free(kern);
    try atlas.decodeAtlasMetadata(allocator, parsed, faces, kern);
}

fn inflateBitmap(parsed: atlas.ParsedAtlas) !void {
    const h = parsed.header;
    const bitmap = try atlas.inflateAtlasEac(allocator, parsed);
    defer allocator.free(bitmap);
    try testing.expectEqual(eac.byteSize(h.atlas_w, h.atlas_h), bitmap.len);
}

test "KLA1 rejects truncation, invalid header fields and corrupt payloads" {
    const fixture = @embedFile("compat_atlas");
    const parsed = try atlas.parseAtlasBlob(fixture);
    try decodeMetadata(parsed);
    try inflateBitmap(parsed);
    const bitmap_start = fixture.len - parsed.compressed.len;
    const metadata_start = bitmap_start - parsed.metadata.len;
    var prng = Prng.init(0x4b4c4131);
    const r = prng.random();
    var rejected_metadata: usize = 0;
    for (0..112) |i| {
        errdefer std.debug.print("KLA1 case {d}\n", .{i});
        try testing.expectError(error.BadTextAtlas, atlas.parseAtlasBlob(fixture[0..r.uintLessThan(usize, fixture.len)]));
        var blob: [fixture.len]u8 = fixture.*;
        // Magic, dimensions, used rows, counts and compressed lengths (skip diagnostic counters).
        const offsets = [_]usize{ 0, 4, 8, 12, 16, 20, 32, 36 };
        const offset = offsets[i % offsets.len];
        std.mem.writeInt(u32, blob[offset..][0..4], r.int(u32) | 0x80000000, .little);
        try testing.expectError(error.BadTextAtlas, atlas.parseAtlasBlob(&blob));

        blob = fixture.*;
        flipBit(r, blob[bitmap_start..]);
        try testing.expectError(error.BadTextAtlas, inflateBitmap(try atlas.parseAtlasBlob(&blob)));

        // Metadata isn't checksummed. Some mutations change a legal glyph or kerning value.
        blob = fixture.*;
        flipBit(r, blob[metadata_start..bitmap_start]);
        decodeMetadata(try atlas.parseAtlasBlob(&blob)) catch |err| switch (err) {
            error.BadTextAtlas => rejected_metadata += 1,
            else => return err,
        };
    }
    try testing.expect(rejected_metadata > 0);
}
