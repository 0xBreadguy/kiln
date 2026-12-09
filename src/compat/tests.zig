//! Reads artifacts recorded from the Kiln v1.1.0 release. Every other atlas and wire test consumes
//! what the current tree just produced, so none can see a change that shifts both sides together.
//!
//! A failure means released atlases or agents would break: fix the code, never the fixture.
const std = @import("std");
const kiln = @import("kiln");
const atlas_mod = kiln.text.atlas;
const clay = kiln.layout.clay;
const semantics = kiln.layout.semantics;
const host = kiln.host.types;
const session_mod = kiln.headless.session;
const CpuDriver = kiln.headless.cpu_driver.CpuDriver;
const testing = std.testing;

// -----------------------------------------------------------------------------
// KLA1: `kiln-bake-atlas --width 64 --max-height 256` with
// Plus Jakarta Sans 16 px subset `AVKilné—`, then JetBrains Mono 14 px subset `019.`
// -----------------------------------------------------------------------------
const ATLAS = @embedFile("atlas_v1.1.0.kla1");

const Glyph = struct { face: usize, char: u21, x: f32, y: f32, w: f32, h: f32, xoff: f32, yoff: f32, units: f32 };

const GLYPHS = [_]Glyph{
    .{ .face = 0, .char = 'A', .x = 23, .y = 1, .w = 11, .h = 12, .xoff = 0, .yoff = -12, .units = 652 },
    .{ .face = 0, .char = 'l', .x = 20, .y = 1, .w = 2, .h = 13, .xoff = 1, .yoff = -13, .units = 229 },
    .{ .face = 0, .char = 'é', .x = 1, .y = 1, .w = 9, .h = 14, .xoff = 0, .yoff = -13, .units = 615 },
    .{ .face = 0, .char = '—', .x = 1, .y = 20, .w = 13, .h = 2, .xoff = 1, .yoff = -5, .units = 898 },
    // Outside the subset, so it carries the `?` glyph.
    .{ .face = 0, .char = 'Z', .x = 11, .y = 1, .w = 8, .h = 13, .xoff = 0, .yoff = -13, .units = 499 },
    .{ .face = 1, .char = '.', .x = 11, .y = 15, .w = 4, .h = 4, .xoff = 2, .yoff = -3, .units = 600 },
    .{ .face = 1, .char = '0', .x = 23, .y = 14, .w = 7, .h = 12, .xoff = 1, .yoff = -11, .units = 600 },
    .{ .face = 1, .char = '9', .x = 38, .y = 14, .w = 8, .h = 11, .xoff = 0, .yoff = -11, .units = 600 },
};

test "v1.1.0 KLA1 atlas decodes to its recorded header, metrics, kerning, and pixels" {
    const parsed = try atlas_mod.parseAtlasBlob(ATLAS);
    try testing.expectEqual(atlas_mod.AtlasHeader{
        .atlas_w = 64,
        .atlas_h = 32,
        .used_rows = 26,
        .font_count = 2,
        .face_count = 2,
        .overflow_glyphs = 0,
        .missing_glyphs = 0,
        .compressed_metadata_len = 1212,
        .compressed_bitmap_len = 800,
    }, parsed.header);

    const atlas = try atlas_mod.TextAtlas.init(testing.allocator, ATLAS, .{ .upload = false });
    defer atlas.deinit();
    const faces = [_][6]f32{
        .{ 0, 16, 16.0 / 1000.0, 16.608002, -3.5520003, 0 },
        .{ 1, 14, 14.0 / 1000.0, 14.280001, -4.2000003, 0 },
    };
    for (faces, atlas.faces) |want, f| {
        try testing.expectEqual(want, [_]f32{ @floatFromInt(f.font_id), f.px, f.unit_scale, f.ascent, f.descent, f.line_gap });
    }

    for (GLYPHS) |want| {
        const face = &atlas.faces[want.face];
        const g = face.glyphs[atlas_mod.glyphIndexForCodepoint(want.char).?];
        errdefer std.debug.print("face {d} glyph '{u}'\n", .{ want.face, want.char });
        try testing.expectEqual(
            [_]f32{ want.x / 64, want.y / 32, (want.x + want.w) / 64, (want.y + want.h) / 32, want.w, want.h, want.xoff, want.yoff, want.units * face.unit_scale },
            [_]f32{ g.u0, g.v0, g.u1, g.v1, g.w, g.h, g.xoff, g.yoff, g.xadvance },
        );
    }

    const pair = ('A' - atlas_mod.ASCII_FIRST) * atlas_mod.KERN_N + ('V' - atlas_mod.ASCII_FIRST);
    try testing.expectEqual(@as(i16, -60), atlas.kern[0][pair]);
    var kern_crc = std.hash.Crc32.init();
    for (atlas.kern[0]) |k| kern_crc.update(&std.mem.toBytes(std.mem.nativeToLittle(i16, k)));
    try testing.expectEqual(@as(u32, 0xf13f7434), kern_crc.final());
    try testing.expectEqual([_]bool{ true, false }, atlas.has_kerning[0..2].*);
    try testing.expectEqual(@as(f32, 72), atlas.measureText("AVKiln—é", 0, 16, 0).width);
    try testing.expectEqual(@as(f32, 34), atlas.measureText("10.9", 1, 14, 0).width);

    const eac = try atlas_mod.inflateAtlasEac(testing.allocator, parsed);
    defer testing.allocator.free(eac);
    try testing.expectEqual(@as(u32, 0x3ab4efb2), std.hash.Crc32.hash(eac));
    const pixels = try atlas_mod.inflateAtlasBitmap(testing.allocator, parsed);
    defer testing.allocator.free(pixels);
    try testing.expectEqual(@as(u32, 0x833c5c04), std.hash.Crc32.hash(pixels));
}

// -----------------------------------------------------------------------------
// Wire: alternating request and v1.1.0 response lines (less `render_ms`, which is wall-clock time)
// -----------------------------------------------------------------------------
const WIRE = @embedFile("wire_v1.1.0.ndjson");

const WireApp = struct {
    clicks: u32 = 0,
    level: f32 = 10,
    name: [16]u8 = undefined,
    name_len: usize = 0,
    focused: enum { none, level, name } = .none,

    fn callbacks(self: *WireApp) session_mod.AppCallbacks {
        return .{ .ctx = self, .update = update, .layout = layout, .on_event = onEvent, .on_action = onAction };
    }

    fn update(_: *anyopaque, _: f32, _: f64, frame: u64) bool {
        return frame < 4;
    }

    fn layout(raw: *anyopaque, l: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
        const self: *WireApp = @ptrCast(@alignCast(raw));
        clay.openElement(.{
            .id = clay.id("root"),
            .layout = .{
                .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() },
                .layoutDirection = clay.c.CLAY_TOP_TO_BOTTOM,
            },
        });
        box(sem, .{ .id = "save", .role = .button, .label = "Save", .value = l.fmt("{d}", .{self.clicks}), .actions = .{ .click = true } });
        box(sem, .{ .id = "level", .role = .slider, .label = "Level", .value = l.fmt("{d:.1}", .{self.level}), .focused = self.focused == .level, .actions = .{ .focus = true, .adjust = true, .drag = true } });
        box(sem, .{ .id = "name", .role = .input, .label = "Name", .value = l.dupeStr(self.name[0..self.name_len]), .focused = self.focused == .name, .actions = .{ .focus = true, .text = true } });
        box(sem, .{ .id = "token", .role = .input, .label = "Token", .value = "hunter2", .privacy = .secret, .actions = .{ .text = true } });
        box(sem, .{ .id = "locked", .role = .toggle, .label = "Locked", .disabled = true, .actions = .{ .click = true } });

        const clip_id = clay.id("clip");
        clay.openElement(.{
            .id = clip_id,
            .layout = .{ .sizing = .{ .width = clay.sizingFixed(120), .height = clay.sizingFixed(40) }, .layoutDirection = clay.c.CLAY_TOP_TO_BOTTOM },
            .clip = .{ .vertical = true },
        });
        box(sem, .{ .id = "row.0", .role = .list_item, .label = "Row 0", .actions = .{ .click = true } });
        box(sem, .{ .id = "row.1", .role = .list_item, .label = "Row 1", .actions = .{ .click = true } });
        clay.closeElement();
        clay.closeElement();
    }

    fn box(sem: *semantics.SemanticTree, ann: semantics.Annotation) void {
        const id = clay.id(ann.id);
        clay.openElement(.{ .id = id, .layout = .{ .sizing = .{ .width = clay.sizingFixed(120), .height = clay.sizingFixed(40) } } });
        sem.annotate(id, ann);
        clay.closeElement();
    }

    fn onEvent(raw: *anyopaque, ev: host.Event) void {
        const self: *WireApp = @ptrCast(@alignCast(raw));
        switch (ev) {
            .pointer_up => |p| if (p.y < 40) {
                self.clicks += 1;
            } else {
                self.level = p.x;
            },
            .wheel => |w| self.level += w.dy,
            .key_down => |k| if (k.mods.ctrl) {
                self.clicks += 10;
            },
            else => {},
        }
    }

    fn onAction(raw: *anyopaque, act: session_mod.SemanticAction) session_mod.ActionResult {
        const self: *WireApp = @ptrCast(@alignCast(raw));
        if (std.mem.eql(u8, act.action, "focus")) {
            self.focused = if (std.mem.eql(u8, act.target, "name")) .name else .level;
        } else if (std.mem.eql(u8, act.action, "adjust")) {
            self.level += act.delta orelse 0;
        } else if (std.mem.eql(u8, act.action, "text")) {
            const value = act.value.?;
            self.name_len = @min(value.len, self.name.len);
            @memcpy(self.name[0..self.name_len], value[0..self.name_len]);
        } else if (std.mem.eql(u8, act.action, "reset") and act.args.len == 1) {
            self.level = std.fmt.parseFloat(f32, act.args[0]) catch return .{ .err = "bad_reset" };
        } else return .{ .err = "unhandled" };
        return .ok;
    }
};

/// `CpuDriver` hooks plus a capture that succeeds, so `png` and `export_frame` replies are covered.
fn wireBackend(drv: *CpuDriver) session_mod.BackendHooks {
    const hooks = struct {
        fn renderFrame(_: *anyopaque, _: clay.c.Clay_RenderCommandArray, _: *semantics.SemanticTree) void {}
        fn viewportInfo(raw: *anyopaque) session_mod.ViewportInfo {
            const d: *CpuDriver = @ptrCast(@alignCast(raw));
            return .{ .width = d.width, .height = d.height, .dpr = d.dpr };
        }
        fn resize(raw: *anyopaque, width: i32, height: i32, dpr: f32) anyerror!void {
            const d: *CpuDriver = @ptrCast(@alignCast(raw));
            try d.resize(width, height, dpr);
        }
        fn capturePng(_: *anyopaque, _: []const u8, _: *const semantics.SemanticTree) anyerror!void {}
    };
    return .{ .ctx = drv, .render_frame = hooks.renderFrame, .viewport_info = hooks.viewportInfo, .resize = hooks.resize, .capture_png = hooks.capturePng };
}

test "v1.1.0 NDJSON requests still produce every recorded response field" {
    var app = WireApp{};
    var drv = try CpuDriver.init(testing.allocator, .{ .width = 640, .height = 480 }, null, app.callbacks());
    defer drv.deinit();

    var lines = std.mem.tokenizeScalar(u8, WIRE, '\n');
    while (lines.next()) |request| {
        const recorded = lines.next().?;
        var out: std.Io.Writer.Allocating = .init(testing.allocator);
        defer out.deinit();
        try drv.session.handleCommandJson(wireBackend(&drv), request, &out.writer);
        const response = out.written();

        // One line per reply, and `truncated` only when the semantic tree is (never here).
        try testing.expect(std.mem.endsWith(u8, response, "}\n") and std.mem.count(u8, response, "\n") == 1);
        try testing.expect(std.mem.find(u8, response, "\"truncated\"") == null);

        const want = try std.json.parseFromSlice(std.json.Value, testing.allocator, recorded, .{});
        defer want.deinit();
        const got = try std.json.parseFromSlice(std.json.Value, testing.allocator, response, .{});
        defer got.deinit();
        expectContains(want.value, got.value) catch |err| {
            std.debug.print("request:  {s}\nrecorded: {s}\ncurrent:  {s}", .{ request, recorded, response });
            return err;
        };
    }
}

/// Minor releases may add response fields; they may not drop, retype, or change recorded ones.
/// Lists are positional, except that a node's `actions` are an unordered set.
fn expectContains(want: std.json.Value, got: std.json.Value) !void {
    switch (want) {
        .object => |fields| {
            if (got != .object) return error.WireTypeChanged;
            var it = fields.iterator();
            while (it.next()) |field| {
                const current = got.object.get(field.key_ptr.*) orelse return error.WireFieldRemoved;
                if (std.mem.eql(u8, field.key_ptr.*, "actions")) {
                    try expectSameActions(field.value_ptr.*, current);
                } else try expectContains(field.value_ptr.*, current);
            }
        },
        .array => |items| {
            if (got != .array) return error.WireTypeChanged;
            try testing.expectEqual(items.items.len, got.array.items.len);
            for (items.items, got.array.items) |w, g| try expectContains(w, g);
        },
        .string => |s| try testing.expectEqualStrings(s, if (got == .string) got.string else return error.WireTypeChanged),
        .float => |f| try testing.expectEqual(f, switch (got) {
            .float => |g| g,
            .integer => |i| @as(f64, @floatFromInt(i)),
            else => return error.WireTypeChanged,
        }),
        else => try testing.expectEqualDeep(want, got),
    }
}

fn expectSameActions(want: std.json.Value, got: std.json.Value) !void {
    if (got != .array) return error.WireTypeChanged;
    try testing.expectEqual(want.array.items.len, got.array.items.len);
    for (want.array.items) |w| {
        for (got.array.items) |g| {
            if (g == .string and std.mem.eql(u8, w.string, g.string)) break;
        } else return error.WireActionRemoved;
    }
}
