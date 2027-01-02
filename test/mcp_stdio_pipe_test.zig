const std = @import("std");
const testing = std.testing;
const io = testing.io;
const alloc = testing.allocator;
const Child = std.process.Child;
const LiveSocketServer = @import("kiln-agent").socket.LiveSocketServer;
const CpuDriver = @import("kiln").headless.cpu_driver.CpuDriver;
const helper = @import("mcp_stdio_child.zig");
const child_path = @import("pipe_options").child_path;

fn deadline() i64 {
    return std.Io.Clock.awake.now(io).toMilliseconds() + 5000;
}

fn remaining(end: i64) !i32 {
    const ms = end - std.Io.Clock.awake.now(io).toMilliseconds();
    if (ms <= 0) return error.Timeout;
    return @intCast(ms);
}

fn waitReadable(fd: std.c.fd_t, end: i64) !void {
    var fds = [_]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
    while (true) {
        const rc = std.c.poll(&fds, 1, try remaining(end));
        if (rc > 0) return;
        if (rc == 0) return error.Timeout;
        if (std.c.errno(rc) != .INTR) return error.PollFailed;
    }
}

// Only one reply is outstanding. Reject extra records or bytes in the same read.
fn readLine(fd: std.c.fd_t, buf: []u8) ![]const u8 {
    const end = deadline();
    var len: usize = 0;
    while (len < buf.len) {
        try waitReadable(fd, end);
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n == 0) return error.UnexpectedEof;
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        const start = len;
        len += @intCast(n);
        if (std.mem.findScalar(u8, buf[start..len], '\n')) |nl| {
            try testing.expectEqual(len - 1, start + nl);
            return buf[0 .. len - 1];
        }
    }
    return error.LineTooLong;
}

fn finish(child: *Child) !void {
    child.stdin.?.close(io);
    child.stdin = null;
    try waitReadable(child.stdout.?.handle, deadline());
    var byte: [1]u8 = undefined;
    try testing.expectEqual(0, std.c.read(child.stdout.?.handle, &byte, 1));
    try testing.expect((try child.wait(io)).success());
}

fn reply(child: *Child, id: ?i64) !std.json.Parsed(std.json.Value) {
    var buf: [4096]u8 = undefined;
    const line = try readLine(child.stdout.?.handle, &buf);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, line, .{ .allocate = .alloc_always });
    errdefer parsed.deinit();
    const obj = parsed.value.object;
    try testing.expectEqualStrings("2.0", obj.get("jsonrpc").?.string);
    if (id) |expected| {
        try testing.expectEqual(expected, obj.get("id").?.integer);
    } else try testing.expect(obj.get("id").? == .null);
    return parsed;
}

fn ping(child: *Child) !void {
    try child.stdin.?.writeStreamingAll(io, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\r\n");
    var buf: [256]u8 = undefined;
    // Exact bytes catch even whitespace emitted by a prior notification or blank line.
    try testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{}}", try readLine(child.stdout.?.handle, &buf));
}

fn expectParseError(child: *Child, request: []const u8, message: []const u8) !void {
    try child.stdin.?.writeStreamingAll(io, request);
    const response = try reply(child, null);
    defer response.deinit();
    const err = response.value.object.get("error").?.object;
    try testing.expectEqual(-32700, err.get("code").?.integer);
    try testing.expectEqualStrings(message, err.get("message").?.string);
    try ping(child);
}

const snapshot = "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\"}}\n";

fn toolPayload(child: *Child, is_error: bool) !std.json.Parsed(std.json.Value) {
    const response = try reply(child, 3);
    defer response.deinit();
    const result = response.value.object.get("result").?.object;
    try testing.expectEqual(is_error, result.get("isError").?.bool);
    const content = result.get("content").?.array.items;
    try testing.expectEqual(1, content.len);
    const payload = content[0].object.get("text").?.string;
    return std.json.parseFromSlice(std.json.Value, alloc, payload, .{ .allocate = .alloc_always });
}

fn expectSnapshot(child: *Child) !void {
    const payload = try toolPayload(child, false);
    defer payload.deinit();
    try testing.expect(payload.value.object.get("ok").?.bool);
    try testing.expect(payload.value.object.get("nodes").? == .array);
}

test "stdio flushes before EOF, keeps notifications silent and recovers after invalid lines" {
    var child = try std.process.spawn(io, .{
        .argv = &.{ child_path, "--in-process", "--max-line", "512" },
        .stdin = .pipe,
        .stdout = .pipe,
    });
    defer child.kill(io);
    const input = child.stdin.?;
    try input.writeStreamingAll(io, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n");
    const init = try reply(&child, 1);
    defer init.deinit();
    const info = init.value.object.get("result").?.object.get("serverInfo").?.object;
    try testing.expectEqualStrings(@import("build_options").version, info.get("version").?.string);

    try input.writeStreamingAll(io, "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\r\n\n \t\r\n");
    try ping(&child);
    try expectParseError(&child, "{bad json}\n", "Parse error");
    var oversized: [1025]u8 = @splat('x');
    oversized[oversized.len - 1] = '\n';
    try expectParseError(&child, &oversized, "Line too long");
    try input.writeStreamingAll(io, snapshot);
    try expectSnapshot(&child);

    try input.writeStreamingAll(io, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_query\",\"arguments\":{}}}\n");
    try expectToolOk(&child, 4);
    try input.writeStreamingAll(io, "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_wait\",\"arguments\":{\"until\":\"settled\",\"max_frames\":2}}}\n");
    try expectToolOk(&child, 5);
    try input.writeStreamingAll(io, "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_assert\",\"arguments\":{\"target\":\"missing\",\"exists\":false}}}\n");
    try expectToolOk(&child, 6);
    try input.writeStreamingAll(io, "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{\"png\":\"shot.png\",\"inline_image\":true}}}\n");
    const inline_payload = try toolPayloadId(&child, 7, true);
    defer inline_payload.deinit();
    try testing.expectEqualStrings("capture_unsupported", inline_payload.value.object.get("error").?.string);
    try finish(&child);
}

fn toolPayloadId(child: *Child, id: i64, is_error: bool) !std.json.Parsed(std.json.Value) {
    const response = try reply(child, id);
    defer response.deinit();
    const result = response.value.object.get("result").?.object;
    try testing.expectEqual(is_error, result.get("isError").?.bool);
    const content = result.get("content").?.array.items;
    try testing.expect(content.len >= 1);
    const payload = content[0].object.get("text").?.string;
    return std.json.parseFromSlice(std.json.Value, alloc, payload, .{ .allocate = .alloc_always });
}

fn expectToolOk(child: *Child, id: i64) !void {
    const payload = try toolPayloadId(child, id, false);
    defer payload.deinit();
    try testing.expect(payload.value.object.get("ok").?.bool);
}

fn truncateReply(server: *LiveSocketServer, partial: []const u8) !void {
    try waitReadable(server.listen_fd, deadline());
    const fd = std.c.accept(server.listen_fd, null, null);
    if (fd < 0) return error.AcceptFailed;
    defer _ = std.c.close(fd);
    // Drain the complete command so close delivers EOF instead of a reset.
    var buf: [256]u8 = undefined;
    _ = try readLine(fd, &buf);
    if (partial.len != 0) try testing.expect(std.c.write(fd, partial.ptr, partial.len) == partial.len);
}

test "stdio forwards a live socket snapshot and reports unterminated replies as host_unresponsive" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir);
    var server = try LiveSocketServer.init(alloc, .{ .app_name = "stdio", .dir_override = dir });
    defer server.deinit();
    var ctx: u8 = 0;
    var driver = try helper.initDriver(alloc, &ctx);
    defer driver.deinit();
    var child = try std.process.spawn(io, .{
        .argv = &.{ child_path, "--socket", server.path() },
        .stdin = .pipe,
        .stdout = .pipe,
    });
    defer child.kill(io);

    try child.stdin.?.writeStreamingAll(io, snapshot);
    const end = deadline();
    var handled: usize = 0;
    while (handled == 0 or server.hasPendingWrites()) {
        if (!server.waitForWork(try remaining(end))) return error.Timeout;
        handled += server.pollOnceWithHandler(&driver, CpuDriver.handleCommandJson);
    }
    try expectSnapshot(&child);

    for ([_][]const u8{ "{\"ok\":tr", "" }) |partial| {
        try child.stdin.?.writeStreamingAll(io, snapshot);
        try truncateReply(&server, partial);
        const payload = try toolPayload(&child, true);
        defer payload.deinit();
        const obj = payload.value.object;
        try testing.expect(!obj.get("ok").?.bool);
        try testing.expectEqualStrings("host_unresponsive", obj.get("error").?.string);
        try testing.expectEqualStrings("UnexpectedEof", obj.get("cause").?.string);
        try testing.expectEqualStrings(server.path(), obj.get("socket_path").?.string);
    }
    try finish(&child);
}
