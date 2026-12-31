const std = @import("std");
const kiln = @import("kiln");
const mcp = @import("kiln-agent").mcp;
const CpuDriver = kiln.headless.cpu_driver.CpuDriver;

fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
    return false;
}

fn layout(_: *anyopaque, _: *kiln.layout.clay.LayoutContext, _: *kiln.layout.semantics.SemanticTree) void {}

pub fn initDriver(allocator: std.mem.Allocator, ctx: *anyopaque) !CpuDriver {
    return CpuDriver.init(allocator, .{}, null, .{ .ctx = ctx, .update = update, .layout = layout });
}

fn handle(ctx: *anyopaque, line: []const u8, writer: *std.Io.Writer) !void {
    const driver: *CpuDriver = @ptrCast(@alignCast(ctx));
    try driver.handleCommandJson(line, writer);
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const allocator = std.heap.c_allocator;
    var ctx: u8 = 0;
    var driver: ?CpuDriver = null;
    defer if (driver) |*d| d.deinit();

    var i: usize = 1;
    var limit = mcp.DEFAULT_MAX_LINE_BYTES;
    var transport: ?mcp.Transport = null;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--max-line") and i + 1 < args.len) {
            i += 1;
            limit = try std.fmt.parseInt(usize, args[i], 10);
        } else if (transport == null and std.mem.eql(u8, args[i], "--in-process")) {
            driver = try initDriver(allocator, &ctx);
            transport = .{ .in_process = .{ .ctx = &driver.?, .handle = handle } };
        } else if (transport == null and std.mem.eql(u8, args[i], "--socket") and i + 1 < args.len) {
            i += 1;
            transport = .{ .unix_socket = .{ .socket_path = args[i] } };
        } else return error.InvalidArguments;
    }
    var server = mcp.McpServer.init(allocator, .{
        .transport = transport orelse return error.InvalidArguments,
        .max_line_bytes = limit,
    });
    try server.runStdio();
}
