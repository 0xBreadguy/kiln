//! Embeddable stdio JSON-RPC 2.0 MCP server exposing Kiln's built-in semantic tools
//! (`kiln_snapshot`, `kiln_act`, `kiln_seek`, `kiln_resize`, `kiln_export_frame`) plus
//! optional consumer-registered custom tools.
//!
//! Can drive either an in-process NDJSON handler (`AgentSession`, `CpuDriver`, `HeadlessDriver`)
//! or a live Unix-domain socket app (`kiln_agent.socket.sendLine`).
const std = @import("std");
const kiln = @import("kiln");
const cursor_mod = kiln.json.cursor;
const socket_mod = @import("socket.zig");

pub const MAX_LINE_BYTES: usize = 256 * 1024;
pub const PROTOCOL_VERSION: []const u8 = "2024-11-05";

pub const CustomToolHandler = *const fn (
    ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
    args_json: []const u8,
    out: *std.Io.Writer,
) anyerror!void;

pub const CustomTool = struct {
    name: []const u8,
    description: []const u8,
    /// Raw JSON Schema object string for MCP `inputSchema` (e.g. `{"type":"object","properties":{}}`).
    input_schema: []const u8 = "{\"type\":\"object\",\"properties\":{}}",
    ctx: ?*anyopaque = null,
    handler: CustomToolHandler,
};

pub const Transport = union(enum) {
    /// Drives an in-process Kiln NDJSON command handler (e.g. `CpuDriver`, `HeadlessDriver`, `AgentSession`).
    in_process: struct {
        ctx: *anyopaque,
        handle: *const fn (ctx: *anyopaque, line: []const u8, writer: *std.Io.Writer) anyerror!void,
    },
    /// Forwards built-in Kiln tool calls to a live interactive app over its Unix-domain socket.
    unix_socket: struct {
        socket_path: []const u8,
        timeout_ms: i32 = socket_mod.DEFAULT_TIMEOUT_MS,
    },
};

pub const ServerConfig = struct {
    server_name: []const u8 = "kiln-mcp",
    server_version: []const u8 = "1.0.0",
    transport: Transport,
    custom_tools: []const CustomTool = &.{},
};

const BuiltinTool = struct {
    name: []const u8,
    op: []const u8,
    description: []const u8,
    schema: []const u8,
};

const BUILTIN_TOOLS = [_]BuiltinTool{
    .{
        .name = "kiln_snapshot",
        .op = "snapshot",
        .description = "Inspect the current semantic tree, focus state, layout bounds, optional pixel probes, and optional jailed PNG capture.",
        .schema = "{\"type\":\"object\",\"properties\":{\"include_hidden\":{\"type\":\"boolean\"},\"png\":{\"type\":\"string\"},\"probes\":{\"type\":\"array\",\"items\":{\"type\":\"object\"}}}}",
    },
    .{
        .name = "kiln_act",
        .op = "act",
        .description = "Perform one semantic or input action (click, key, text, adjust, focus, hover, scroll, drag, or custom) or a batched `steps` array, returning semantic changes.",
        .schema = "{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\"},\"target\":{\"type\":\"string\"},\"key\":{\"type\":\"string\"},\"text\":{\"type\":\"string\"},\"value\":{\"type\":\"string\"},\"delta\":{\"type\":\"number\"},\"dx\":{\"type\":\"number\"},\"dy\":{\"type\":\"number\"},\"steps\":{\"type\":\"array\",\"items\":{\"type\":\"object\"}},\"include_snapshot\":{\"type\":\"boolean\"}}}",
    },
    .{
        .name = "kiln_seek",
        .op = "seek",
        .description = "Advance virtual time by frames, milliseconds, or settle until animations stop.",
        .schema = "{\"type\":\"object\",\"properties\":{\"frames\":{\"type\":\"integer\"},\"time_ms\":{\"type\":\"number\"},\"settle\":{\"type\":\"boolean\"},\"max_frames\":{\"type\":\"integer\"}}}",
    },
    .{
        .name = "kiln_resize",
        .op = "resize",
        .description = "Resize the Kiln viewport dimensions and device pixel ratio.",
        .schema = "{\"type\":\"object\",\"properties\":{\"width\":{\"type\":\"integer\"},\"height\":{\"type\":\"integer\"},\"dpr\":{\"type\":\"number\"}},\"required\":[\"width\",\"height\"]}",
    },
    .{
        .name = "kiln_export_frame",
        .op = "export_frame",
        .description = "Export the current rendered framebuffer as a PNG relative to the trusted capture directory.",
        .schema = "{\"type\":\"object\",\"properties\":{\"png\":{\"type\":\"string\"}},\"required\":[\"png\"]}",
    },
};

pub const McpServer = struct {
    allocator: std.mem.Allocator,
    cfg: ServerConfig,

    pub fn init(allocator: std.mem.Allocator, cfg: ServerConfig) McpServer {
        return .{ .allocator = allocator, .cfg = cfg };
    }

    /// Processes a single JSON-RPC 2.0 request line, writing the response line to `writer`.
    /// Notifications (requests without `id`) produce zero output per JSON-RPC 2.0.
    pub fn processLine(self: *McpServer, line: []const u8, writer: *std.Io.Writer) !void {
        var cur = cursor_mod.Cursor{ .a = self.allocator, .rest = line };
        cur.space();
        if (!(cur.begin('{') catch {
            try writeJsonRpcError(writer, null, -32700, "Parse error");
            return;
        })) {
            try writeJsonRpcError(writer, null, -32600, "Invalid Request");
            return;
        }

        const RpcField = enum { id, method, params };
        var obj = cursor_mod.Object{};
        defer obj.deinit(self.allocator);

        var has_id = false;
        var id_raw: []const u8 = "null";
        var method_owned: ?[]u8 = null;
        defer if (method_owned) |m| self.allocator.free(m);
        var params_raw: ?[]const u8 = null;

        while (cur.field(RpcField, &obj) catch {
            try writeJsonRpcError(writer, null, -32700, "Parse error");
            return;
        }) |f| switch (f) {
            .id => {
                has_id = true;
                id_raw = captureRawValue(&cur) catch {
                    try writeJsonRpcError(writer, null, -32700, "Parse error");
                    return;
                };
            },
            .method => {
                method_owned = cur.string() catch {
                    try writeJsonRpcError(writer, if (has_id) id_raw else null, -32600, "Invalid Request");
                    return;
                };
            },
            .params => {
                params_raw = captureRawValue(&cur) catch {
                    try writeJsonRpcError(writer, if (has_id) id_raw else null, -32700, "Parse error");
                    return;
                };
            },
        };

        const method = method_owned orelse "";
        if (method.len == 0) {
            try writeJsonRpcError(writer, if (has_id) id_raw else null, -32600, "Missing method");
            return;
        }
        // JSON-RPC 2.0 notifications omit `id` and must not elicit a response.
        if (!has_id) return;

        if (std.mem.eql(u8, method, "initialize")) {
            try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"protocolVersion\":\"{s}\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":", .{ id_raw, PROTOCOL_VERSION });
            try std.json.Stringify.encodeJsonString(self.cfg.server_name, .{}, writer);
            try writer.writeAll(",\"version\":");
            try std.json.Stringify.encodeJsonString(self.cfg.server_version, .{}, writer);
            try writer.writeAll("}}}\n");
            return;
        }
        if (std.mem.eql(u8, method, "ping")) {
            try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{}}}}\n", .{id_raw});
            return;
        }
        if (std.mem.eql(u8, method, "tools/list")) {
            try self.writeToolsList(id_raw, writer);
            return;
        }
        if (std.mem.eql(u8, method, "tools/call")) {
            try self.handleToolCall(id_raw, params_raw, writer);
            return;
        }
        try writeJsonRpcError(writer, id_raw, -32601, "Method not found");
    }

    fn writeToolsList(self: *const McpServer, id_raw: []const u8, writer: *std.Io.Writer) !void {
        try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"tools\":[", .{id_raw});
        var first = true;
        for (BUILTIN_TOOLS) |t| {
            if (!first) try writer.writeByte(',');
            first = false;
            try writer.writeAll("{\"name\":");
            try std.json.Stringify.encodeJsonString(t.name, .{}, writer);
            try writer.writeAll(",\"description\":");
            try std.json.Stringify.encodeJsonString(t.description, .{}, writer);
            try writer.print(",\"inputSchema\":{s}}}", .{t.schema});
        }
        for (self.cfg.custom_tools) |t| {
            if (!first) try writer.writeByte(',');
            first = false;
            try writer.writeAll("{\"name\":");
            try std.json.Stringify.encodeJsonString(t.name, .{}, writer);
            try writer.writeAll(",\"description\":");
            try std.json.Stringify.encodeJsonString(t.description, .{}, writer);
            try writer.print(",\"inputSchema\":{s}}}", .{t.input_schema});
        }
        try writer.writeAll("]}}\n");
    }

    fn handleToolCall(self: *McpServer, id_raw: []const u8, params_raw: ?[]const u8, writer: *std.Io.Writer) !void {
        const raw = params_raw orelse {
            try writeJsonRpcError(writer, id_raw, -32602, "Missing params");
            return;
        };
        var cur = cursor_mod.Cursor{ .a = self.allocator, .rest = raw };
        cur.space();
        if (!(cur.begin('{') catch {
            try writeJsonRpcError(writer, id_raw, -32602, "Params must be an object");
            return;
        })) {
            try writeJsonRpcError(writer, id_raw, -32602, "Params must be an object");
            return;
        }

        const CallField = enum { name, arguments };
        var obj = cursor_mod.Object{};
        defer obj.deinit(self.allocator);

        var tool_name_owned: ?[]u8 = null;
        defer if (tool_name_owned) |n| self.allocator.free(n);
        var args_raw: []const u8 = "{}";

        while (cur.field(CallField, &obj) catch {
            try writeJsonRpcError(writer, id_raw, -32602, "Invalid params");
            return;
        }) |f| switch (f) {
            .name => {
                tool_name_owned = cur.string() catch {
                    try writeJsonRpcError(writer, id_raw, -32602, "Tool name must be string");
                    return;
                };
            },
            .arguments => {
                args_raw = captureRawValue(&cur) catch {
                    try writeJsonRpcError(writer, id_raw, -32602, "Invalid arguments");
                    return;
                };
            },
        };
        const tool_name = tool_name_owned orelse "";
        if (tool_name.len == 0) {
            try writeJsonRpcError(writer, id_raw, -32602, "Missing tool name");
            return;
        }

        // 1. Check built-in Kiln tools
        for (BUILTIN_TOOLS) |bt| {
            if (std.mem.eql(u8, tool_name, bt.name)) {
                const ndjson_cmd = try buildKilnOpCommand(self.allocator, bt.op, args_raw);
                defer self.allocator.free(ndjson_cmd);

                const resp_text = self.dispatchKilnCommand(ndjson_cmd) catch |err| {
                    try writeToolResult(writer, id_raw, @errorName(err), true);
                    return;
                };
                defer self.allocator.free(resp_text);
                const is_err = std.mem.find(u8, resp_text, "\"ok\":false") != null;
                try writeToolResult(writer, id_raw, std.mem.trimEnd(u8, resp_text, "\r\n"), is_err);
                return;
            }
        }

        // 2. Check consumer-registered custom tools
        for (self.cfg.custom_tools) |ct| {
            if (std.mem.eql(u8, tool_name, ct.name)) {
                var out: std.Io.Writer.Allocating = .init(self.allocator);
                defer out.deinit();
                ct.handler(ct.ctx, self.allocator, args_raw, &out.writer) catch |err| {
                    try writeToolResult(writer, id_raw, @errorName(err), true);
                    return;
                };
                try writeToolResult(writer, id_raw, std.mem.trimEnd(u8, out.written(), "\r\n"), false);
                return;
            }
        }

        try writeJsonRpcError(writer, id_raw, -32602, "Unknown tool");
    }

    fn dispatchKilnCommand(self: *McpServer, ndjson_cmd: []const u8) ![]u8 {
        switch (self.cfg.transport) {
            .in_process => |ip| {
                var out: std.Io.Writer.Allocating = .init(self.allocator);
                errdefer out.deinit();
                try ip.handle(ip.ctx, ndjson_cmd, &out.writer);
                return try out.toOwnedSlice();
            },
            .unix_socket => |us| {
                return try socket_mod.sendLine(self.allocator, us.socket_path, ndjson_cmd, us.timeout_ms);
            },
        }
    }

    /// Runs the blocking newline-delimited JSON-RPC 2.0 loop over stdin/stdout until EOF.
    pub fn runStdio(self: *McpServer) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var in_buf: [16 * 1024]u8 = undefined;
        var out_buf: [16 * 1024]u8 = undefined;
        var in_r = std.Io.File.stdin().readerStreaming(io, &in_buf);
        var out_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
        try self.runStream(&in_r.interface, &out_w.interface);
    }

    pub fn runStream(self: *McpServer, stdin: *std.Io.Reader, stdout: *std.Io.Writer) !void {
        var line_w: std.Io.Writer.Allocating = .init(self.allocator);
        defer line_w.deinit();
        while (true) {
            line_w.clearRetainingCapacity();
            var eof = false;
            if (stdin.streamDelimiterLimit(&line_w.writer, '\n', .limited(MAX_LINE_BYTES + 1))) |_| {
                _ = stdin.takeByte() catch |err| switch (err) {
                    error.EndOfStream => eof = true,
                    error.ReadFailed => return error.ReadFailed,
                };
                if (eof and line_w.written().len == 0) break;
                const trimmed = std.mem.trim(u8, line_w.written(), " \t\r\n");
                if (trimmed.len > 0) {
                    try self.processLine(trimmed, stdout);
                    try stdout.flush();
                }
            } else |err| switch (err) {
                error.StreamTooLong => {
                    _ = stdin.discardDelimiterInclusive('\n') catch |de| switch (de) {
                        error.EndOfStream => eof = true,
                        error.ReadFailed => return error.ReadFailed,
                    };
                    try writeJsonRpcError(stdout, null, -32700, "Line too long");
                    try stdout.flush();
                },
                error.ReadFailed => return error.ReadFailed,
                error.WriteFailed => return error.OutOfMemory,
            }
            if (eof) break;
        }
    }
};

fn buildKilnOpCommand(allocator: std.mem.Allocator, op: []const u8, args_raw: []const u8) ![]u8 {
    const trimmed = std.mem.trim(u8, args_raw, " \t\r\n");
    if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
        const inner = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t\r\n");
        if (inner.len == 0) {
            return try std.fmt.allocPrint(allocator, "{{\"op\":\"{s}\"}}", .{op});
        }
        return try std.fmt.allocPrint(allocator, "{{\"op\":\"{s}\",{s}}}", .{ op, inner });
    }
    return try std.fmt.allocPrint(allocator, "{{\"op\":\"{s}\"}}", .{op});
}

fn captureRawValue(cur: *cursor_mod.Cursor) ![]const u8 {
    cur.space();
    const start = cur.rest;
    try cur.skip();
    return start[0 .. start.len - cur.rest.len];
}

fn writeToolResult(writer: *std.Io.Writer, id_raw: []const u8, text: []const u8, is_error: bool) !void {
    try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":", .{id_raw});
    try std.json.Stringify.encodeJsonString(text, .{}, writer);
    try writer.print("}}],\"isError\":{}}}}}\n", .{is_error});
}

fn writeJsonRpcError(writer: *std.Io.Writer, id_raw: ?[]const u8, code: i32, message: []const u8) !void {
    try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"error\":{{\"code\":{d},\"message\":", .{ id_raw orelse "null", code });
    try std.json.Stringify.encodeJsonString(message, .{}, writer);
    try writer.writeAll("}}}\n");
}

test "McpServer handles initialize, notifications, tools/list, built-in kiln tools, and custom tools" {
    const clay = kiln.layout.clay;
    const semantics = kiln.layout.semantics;
    const CpuDriver = kiln.headless.cpu_driver.CpuDriver;

    const App = struct {
        toggled: bool = false,
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, _: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const btn = clay.id("btn.mode");
            clay.openElement(.{ .id = clay.id("root"), .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() } } });
            clay.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay.sizingFixed(100), .height = clay.sizingFixed(32) } } });
            sem.annotate(btn, .{ .id = "btn.mode", .role = .button, .label = "Toggle", .value = if (self.toggled) "on" else "off", .actions = .{ .click = true } });
            clay.closeElement();
            clay.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: kiln.host.types.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev == .pointer_down) self.toggled = !self.toggled;
        }
        fn handleCpu(raw: *anyopaque, line: []const u8, w: *std.Io.Writer) anyerror!void {
            const d: *CpuDriver = @ptrCast(@alignCast(raw));
            try d.handleCommandJson(line, w);
        }
        fn customEcho(_: ?*anyopaque, _: std.mem.Allocator, args_json: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.print("echo:{s}", .{args_json});
        }
    };

    var app = App{};
    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 400, .height = 300 }, null, .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
    });
    defer drv.deinit();

    const custom_tools = [_]CustomTool{.{
        .name = "app_echo",
        .description = "Echo consumer arguments",
        .handler = App.customEcho,
    }};
    var mcp = McpServer.init(std.testing.allocator, .{
        .server_name = "test-kiln",
        .transport = .{ .in_process = .{ .ctx = &drv, .handle = App.handleCpu } },
        .custom_tools = &custom_tools,
    });

    const input =
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n" ++
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_act\",\"arguments\":{\"action\":\"click\",\"target\":\"Toggle\",\"include_snapshot\":true}}}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":\"c4\",\"method\":\"tools/call\",\"params\":{\"name\":\"app_echo\",\"arguments\":{\"x\":7}}}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"unknown/method\"}\n";

    var reader: std.Io.Reader = .fixed(input);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try mcp.runStream(&reader, &out.writer);

    const written = out.written();
    // Notification produced no extra line -> exactly 5 JSON-RPC response lines
    var lines: usize = 0;
    var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, written, "\n"), '\n');
    while (it.next()) |_| lines += 1;
    try std.testing.expectEqual(@as(usize, 5), lines);

    try std.testing.expect(std.mem.find(u8, written, "\"protocolVersion\":\"2024-11-05\"") != null);
    try std.testing.expect(std.mem.find(u8, written, "\"name\":\"kiln_snapshot\"") != null);
    try std.testing.expect(std.mem.find(u8, written, "\"name\":\"app_echo\"") != null);
    try std.testing.expect(std.mem.find(u8, written, "\"isError\":false") != null);
    try std.testing.expect(std.mem.find(u8, written, "echo:{\\\"x\\\":7}") != null);
    try std.testing.expect(std.mem.find(u8, written, "\"code\":-32601") != null);
    try std.testing.expect(app.toggled);
}
