const std = @import("std");
const kiln = @import("kiln");
const core = @import("kiln-core");
const behaviors = @import("kiln-behaviors");
const agent = @import("kiln-agent");

const ATLAS = @embedFile("demo_atlas");

pub fn main() !void {
    comptime if (kiln.motion.Spring != core.motion.Spring) @compileError("kiln must re-export the package's kiln-core");

    var ring: kiln.motion.Spring = .init(0);
    ring.setTarget(1, true);
    if (!ring.isSettled()) return error.SpringDidNotSnap;

    var slider = behaviors.SliderState.init(0, 100, 50, 5);
    _ = slider.nudge(1, false);
    if (slider.value != 55) return error.SliderDidNotStep;

    // Three faces: the two base sizes plus the size-specific subset.
    const atlas = try kiln.text.atlas.TextAtlas.init(std.heap.page_allocator, ATLAS, .{ .upload = false });
    defer atlas.deinitEx(false);
    if (atlas.font_count != 2 or atlas.faces.len != 3) return error.UnexpectedAtlas;

    _ = agent.socket.LiveSocketServer;
    _ = agent.mcp.McpServer;
}
