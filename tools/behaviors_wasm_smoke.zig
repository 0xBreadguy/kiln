//! `zig build smoke-behaviors`: proves `kiln-behaviors` compiles, links, and runs on
//! `wasm32-freestanding` with `.link_libc = false` and zero host imports.
const std = @import("std");
const behaviors = @import("kiln-behaviors");

pub const ALL_OK: u32 = 0x1F;

var heap_buf: [16 * 1024]u8 = undefined;

export fn probe(seed: u32) u32 {
    var fba = std.heap.FixedBufferAllocator.init(&heap_buf);
    const a = fba.allocator();
    var mask: u32 = 0;

    if (checkTextEdit(a, seed) catch false) mask |= 1 << 0;
    fba.reset();
    if (checkSlider(seed)) mask |= 1 << 1;
    if (checkScroll(seed)) mask |= 1 << 2;
    if (checkListNav(seed)) mask |= 1 << 3;
    if (checkTabFocus(seed)) mask |= 1 << 4;
    return mask;
}

fn checkTextEdit(a: std.mem.Allocator, seed: u32) !bool {
    var ed = behaviors.TextEdit{};
    defer ed.deinit(a);
    var tmp: [32]u8 = undefined;
    const s = try std.fmt.bufPrint(&tmp, "kiln-{d}", .{seed % 100});
    _ = try ed.insertText(a, s);
    ed.moveWordLeft(false);
    _ = ed.deleteWordForward();
    return ed.text().len < s.len;
}

fn checkSlider(seed: u32) bool {
    var s = behaviors.SliderState.init(0.0, 100.0, @floatFromInt(seed % 80), 5.0);
    _ = s.nudge(2.0, false);
    return s.value >= 10.0 and s.value <= 100.0;
}

fn checkScroll(seed: u32) bool {
    var sc = behaviors.ScrollState{};
    sc.setExtents(200, 100, 200, 500);
    sc.addImpulse(0, @floatFromInt(100 + seed % 200));
    return sc.step(1.0 / 60.0) and sc.offset[1] > 0.0;
}

fn checkListNav(seed: u32) bool {
    var nav = behaviors.ListNav{ .wrap = true };
    nav.setCount(4);
    _ = nav.move(@intCast(1 + seed % 3));
    return nav.commitActive() != null;
}

fn checkTabFocus(seed: u32) bool {
    const items = [_]behaviors.FocusItem{
        .{ .id = "a" },
        .{ .id = "b" },
        .{ .id = "c" },
    };
    const start = items[seed % items.len].id;
    const next = behaviors.TabFocusOrder.step(&items, start, false) orelse return false;
    return !std.mem.eql(u8, start, next);
}
