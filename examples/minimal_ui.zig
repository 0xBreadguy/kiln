//! Minimal Kiln UI example (~105 lines):
//! A greeting header + interactive counter button laid out with Clay, annotated with
//! `SemanticTree`, and verified deterministically on pure CPU via `CpuDriver` (no GL context, window, or SDL3).
//! As an executable it still links GL symbols: call `kiln_build.linkHeadless(exe, target)`.
const std = @import("std");
const kiln = @import("kiln");
const clay = kiln.layout.clay;
const semantics = kiln.layout.semantics;
const host = kiln.host.types;
const CpuDriver = kiln.headless.cpu_driver.CpuDriver;

const CounterApp = struct {
    clicks: u32 = 0,
    btn_pressed: bool = false,

    fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
        return false;
    }

    fn layout(raw: *anyopaque, l: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        const btn_id = clay.id("counter.inc");
        const readout_id = clay.id("counter.value");

        clay.openElement(.{
            .id = clay.id("root"),
            .layout = .{
                .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() },
                .padding = clay.paddingAll(24),
                .childGap = 16,
                .layoutDirection = clay.c.CLAY_TOP_TO_BOTTOM,
            },
            .backgroundColor = clay.rgba(16, 17, 20, 255),
        });

        clay.openElement(.{ .id = readout_id, .layout = .{ .sizing = .{ .width = clay.sizingFit(), .height = clay.sizingFixed(28) } } });
        const summary = l.fmt("Clicks: {d}", .{self.clicks});
        clay.text(summary, .{ .fontId = 0, .fontSize = 20, .textColor = clay.rgba(240, 242, 245, 255) });
        sem.annotate(readout_id, .{ .id = "counter.value", .role = .text, .label = "Counter", .value = summary });
        clay.closeElement();

        clay.openElement(.{
            .id = btn_id,
            .layout = .{
                .sizing = .{ .width = clay.sizingFixed(160), .height = clay.sizingFixed(40) },
                .padding = .{ .left = 16, .right = 16, .top = 10, .bottom = 10 },
                .childAlignment = .{ .x = clay.c.CLAY_ALIGN_X_CENTER, .y = clay.c.CLAY_ALIGN_Y_CENTER },
            },
            .backgroundColor = if (self.btn_pressed) clay.rgba(60, 120, 240, 255) else clay.rgba(44, 96, 220, 255),
            .cornerRadius = clay.cornerRadius(8),
        });
        clay.text("Increment", .{ .fontId = 0, .fontSize = 16, .textColor = clay.rgba(255, 255, 255, 255) });
        sem.annotate(btn_id, .{
            .id = "counter.inc",
            .role = .button,
            .label = "Increment",
            .value = l.fmt("{d}", .{self.clicks}),
            .actions = .{ .click = true },
        });
        clay.closeElement();

        clay.closeElement();
    }

    fn onEvent(raw: *anyopaque, ev: host.Event) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        switch (ev) {
            .pointer_down => self.btn_pressed = true,
            .pointer_up => {
                if (self.btn_pressed) self.clicks += 1;
                self.btn_pressed = false;
            },
            else => {},
        }
    }
};

pub fn main() !void {
    var gpa: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    const result = runMinimalDemo(gpa.allocator());
    if (gpa.deinit() != 0) return error.MemoryLeak;
    return result;
}

fn runMinimalDemo(allocator: std.mem.Allocator) !void {
    var app = CounterApp{};
    var drv = try CpuDriver.init(allocator, .{ .width = 640, .height = 480 }, null, .{
        .ctx = &app,
        .update = CounterApp.update,
        .layout = CounterApp.layout,
        .on_event = CounterApp.onEvent,
    });
    defer drv.deinit();

    // Act by human label; CpuDriver resolves post-layout bounds and dispatches pointer_down/up.
    const r1 = try drv.click("Increment");
    defer allocator.free(r1);
    const r2 = try drv.click("counter.inc");
    defer allocator.free(r2);

    if (app.clicks != 2) return error.UnexpectedCount;
    const hit = drv.hitTest(60, 80) orelse return error.HitMiss;
    if (!std.mem.eql(u8, hit.id, "counter.inc")) return error.WrongHitTarget;
}

test "minimal_ui example clicks button and verifies hitTest" {
    try runMinimalDemo(std.testing.allocator);
}
