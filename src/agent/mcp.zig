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

// Shared step properties for top-level `kiln_act` and batched `steps[]` items.
// Note: `session.zig` also accepts `ref` as an alias for `target`; only canonical `target`
// is advertised here so MCP clients emit unambiguous requests.
const ACT_STEP_COMMON_PROPERTIES: []const u8 =
    "\"action\":{\"type\":\"string\",\"description\":\"Action name: click, drag, wheel, key, text, focus, adjust, or a custom consumer semantic action.\"}," ++
    "\"target\":{\"type\":\"string\",\"description\":\"Target semantic node id or label.\"}," ++
    "\"key\":{\"type\":\"string\",\"description\":\"Key name or chord (e.g. ctrl+shift+k) for the key action.\"}," ++
    "\"text\":{\"type\":\"string\",\"description\":\"UTF-8 text payload for the text action (also fallback value for custom actions).\"}," ++
    "\"value\":{\"type\":\"string\",\"description\":\"String value payload for adjust, focus, text fallback, or custom actions.\"}," ++
    "\"delta\":{\"type\":\"number\",\"minimum\":-16384,\"maximum\":16384,\"description\":\"Numeric delta for adjust or custom actions (clamped to [-16384, 16384]).\"}," ++
    "\"mods\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"enum\":[\"ctrl\",\"control\",\"shift\",\"alt\",\"option\",\"super\",\"cmd\",\"meta\"]},\"description\":\"Modifier keys applied to pointer, wheel, or key actions.\"}," ++
    "\"dx\":{\"type\":\"number\",\"minimum\":-16384,\"maximum\":16384,\"description\":\"Horizontal delta for drag or wheel actions (clamped to [-16384, 16384]).\"}," ++
    "\"dy\":{\"type\":\"number\",\"minimum\":-16384,\"maximum\":16384,\"description\":\"Vertical delta for drag or wheel actions (clamped to [-16384, 16384]).\"}," ++
    "\"from\":{\"type\":\"array\",\"items\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1},\"minItems\":2,\"maxItems\":2,\"description\":\"Normalized [u, v] start point within target visible_bounds (default [0.5, 0.5]).\"}," ++
    "\"args\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"maxItems\":16,\"description\":\"Optional string arguments passed to semantic actions (max 16).\"}";

const ACT_STEP_ITEM_SCHEMA: []const u8 =
    "{\"type\":\"object\",\"properties\":{" ++
    ACT_STEP_COMMON_PROPERTIES ++
    ",\"steps\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":120,\"description\":\"Number of interpolation frames for a drag action (1..120; clamped at runtime).\"}" ++
    "},\"required\":[\"action\"]}";

const BUILTIN_TOOLS = [_]BuiltinTool{
    .{
        .name = "kiln_snapshot",
        .op = "snapshot",
        .description = "Inspect the current semantic tree, focus state, layout bounds, optional pixel probes, and optional jailed PNG capture.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"include_hidden\":{\"type\":\"boolean\",\"description\":\"Include hidden semantic nodes in the snapshot.\"}," ++
            "\"png\":{\"type\":\"string\",\"description\":\"Relative PNG path inside the trusted capture directory.\"}," ++
            "\"probe\":{\"type\":\"array\",\"maxItems\":256,\"items\":{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":0},\"minItems\":2,\"maxItems\":2},\"description\":\"Physical [x, y] pixel coordinates to sample as RGBA8 (returned in response probes when the backend supports pixel probing).\"}" ++
            "}}",
    },
    .{
        .name = "kiln_act",
        .op = "act",
        .description = "Perform one semantic or input action (click, drag, wheel, key, text, focus, adjust, or custom) or a batched `steps` array, returning semantic changes.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            ACT_STEP_COMMON_PROPERTIES ++
            ",\"steps\":{\"description\":\"Integer drag interpolation steps (1..120) for a single drag, or an ordered batch array of step objects (1..64; ignores top-level action/target fields).\"," ++
            "\"anyOf\":[" ++
            "{\"type\":\"integer\",\"minimum\":1,\"maximum\":120,\"description\":\"Number of interpolation frames for a single drag action (1..120).\"}," ++
            "{\"type\":\"array\",\"minItems\":1,\"maxItems\":64,\"items\":" ++ ACT_STEP_ITEM_SCHEMA ++ ",\"description\":\"Ordered batch of action step objects (1..64); stops on first failure.\"}" ++
            "]}," ++
            "\"include_snapshot\":{\"type\":\"boolean\",\"description\":\"Include an inline semantic snapshot in the response.\"}," ++
            "\"include_hidden\":{\"type\":\"boolean\",\"description\":\"Include hidden semantic nodes when include_snapshot is true.\"}" ++
            "}}",
    },
    .{
        .name = "kiln_seek",
        .op = "seek",
        .description = "Advance virtual time by frames or milliseconds (time_ms takes precedence over frames), and/or settle until animations stop.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"frames\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":3600,\"description\":\"Number of frames to step (ignored if time_ms is set; clamped to 3600).\"}," ++
            "\"time_ms\":{\"type\":\"number\",\"minimum\":0,\"description\":\"Target virtual clock time in milliseconds; steps one frame at that timestamp.\"}," ++
            "\"settle\":{\"type\":\"boolean\",\"description\":\"Continue stepping until animations settle (up to max_frames).\"}," ++
            "\"max_frames\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":600,\"description\":\"Maximum frames to run when settle is true (default 180; clamped to 600).\"}" ++
            "}}",
    },
    .{
        .name = "kiln_resize",
        .op = "resize",
        .description = "Resize the Kiln viewport dimensions (each side 1..8192; width*height <= 35,389,440, i.e. 8192x4320) and optional device pixel ratio.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"width\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8192,\"description\":\"Framebuffer width in physical pixels (1..8192; width*height <= 35,389,440).\"}," ++
            "\"height\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8192,\"description\":\"Framebuffer height in physical pixels (1..8192; width*height <= 35,389,440).\"}," ++
            "\"dpr\":{\"type\":\"number\",\"minimum\":0.25,\"maximum\":8.0,\"description\":\"Device pixel ratio (0.25..8.0; defaults to current viewport DPR).\"}" ++
            "},\"required\":[\"width\",\"height\"]}",
    },
    .{
        .name = "kiln_export_frame",
        .op = "export_frame",
        .description = "Export a rendered frame as a PNG relative to the trusted capture directory, with optional temporary width/height (each side 1..8192; width*height <= 35,389,440), dpr, and time_ms overrides restored after capture.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"png\":{\"type\":\"string\",\"description\":\"Relative PNG path inside the trusted capture directory.\"}," ++
            "\"width\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8192,\"description\":\"Optional temporary framebuffer width in physical pixels (1..8192; width*height <= 35,389,440; requires height).\"}," ++
            "\"height\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8192,\"description\":\"Optional temporary framebuffer height in physical pixels (1..8192; width*height <= 35,389,440; requires width).\"}," ++
            "\"dpr\":{\"type\":\"number\",\"minimum\":0.25,\"maximum\":8.0,\"description\":\"Optional temporary device pixel ratio (0.25..8.0).\"}," ++
            "\"time_ms\":{\"type\":\"number\",\"minimum\":0,\"description\":\"Optional temporary virtual clock timestamp in milliseconds.\"}" ++
            "},\"required\":[\"png\"]}",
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

test "McpServer tools/list schemas are valid JSON and match AgentSession wire contract" {
    const session = kiln.headless.session;
    const Dummy = struct {
        fn handle(_: *anyopaque, _: []const u8, _: *std.Io.Writer) anyerror!void {}
    };
    var dummy: u8 = 0;
    var mcp = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Dummy.handle } },
    });

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}", &out.writer);

    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, std.mem.trimEnd(u8, out.written(), "\r\n"), .{});
    defer parsed.deinit();

    const tools = parsed.value.object.get("result").?.object.get("tools").?.array.items;
    try std.testing.expectEqual(@as(usize, 5), tools.len);

    const findTool = struct {
        fn get(items: []const std.json.Value, name: []const u8) std.json.ObjectMap {
            for (items) |item| {
                const obj = item.object;
                if (std.mem.eql(u8, obj.get("name").?.string, name)) return obj;
            }
            @panic("missing expected built-in tool");
        }
    }.get;

    // 1. kiln_snapshot: uses singular `probe` as [[x, y], ...], NOT `probes` objects
    {
        const tool = findTool(tools, "kiln_snapshot");
        const schema = tool.get("inputSchema").?.object;
        try std.testing.expectEqualStrings("object", schema.get("type").?.string);
        const props = schema.get("properties").?.object;
        try std.testing.expect(props.get("probes") == null);
        try std.testing.expectEqualStrings("boolean", props.get("include_hidden").?.object.get("type").?.string);
        try std.testing.expectEqualStrings("string", props.get("png").?.object.get("type").?.string);

        const probe = props.get("probe").?.object;
        try std.testing.expectEqualStrings("array", probe.get("type").?.string);
        try std.testing.expectEqual(@as(i64, @intCast(session.MAX_PROBES_PER_SNAPSHOT)), probe.get("maxItems").?.integer);
        const tuple = probe.get("items").?.object;
        try std.testing.expectEqualStrings("array", tuple.get("type").?.string);
        try std.testing.expectEqual(@as(i64, 2), tuple.get("minItems").?.integer);
        try std.testing.expectEqual(@as(i64, 2), tuple.get("maxItems").?.integer);
        try std.testing.expectEqualStrings("integer", tuple.get("items").?.object.get("type").?.string);
        try std.testing.expectEqual(@as(i64, 0), tuple.get("items").?.object.get("minimum").?.integer);
    }

    // 2. kiln_act: describes `wheel` (not `scroll`/`hover`), exposes all step fields & overloaded `steps`
    {
        const tool = findTool(tools, "kiln_act");
        const desc = tool.get("description").?.string;
        try std.testing.expect(std.mem.find(u8, desc, "wheel") != null);
        try std.testing.expect(std.mem.find(u8, desc, "scroll") == null);
        try std.testing.expect(std.mem.find(u8, desc, "hover") == null);

        const props = tool.get("inputSchema").?.object.get("properties").?.object;
        inline for (.{ "action", "target", "key", "text", "value" }) |f| {
            try std.testing.expectEqualStrings("string", props.get(f).?.object.get("type").?.string);
        }
        inline for (.{ "delta", "dx", "dy" }) |f| {
            const p = props.get(f).?.object;
            try std.testing.expectEqualStrings("number", p.get("type").?.string);
            try std.testing.expectEqual(@as(i64, -@as(i64, @intFromFloat(session.MAX_ACTION_DELTA))), p.get("minimum").?.integer);
            try std.testing.expectEqual(@as(i64, @intFromFloat(session.MAX_ACTION_DELTA)), p.get("maximum").?.integer);
        }
        const mods = props.get("mods").?.object;
        try std.testing.expectEqualStrings("array", mods.get("type").?.string);
        const mod_enum = mods.get("items").?.object.get("enum").?.array.items;
        try std.testing.expectEqual(@as(usize, 8), mod_enum.len);
        try std.testing.expectEqualStrings("array", props.get("from").?.object.get("type").?.string);
        try std.testing.expectEqual(@as(i64, 2), props.get("from").?.object.get("minItems").?.integer);
        try std.testing.expectEqual(@as(i64, 2), props.get("from").?.object.get("maxItems").?.integer);
        try std.testing.expectEqual(@as(i64, @intCast(session.MAX_ACTION_ARGS)), props.get("args").?.object.get("maxItems").?.integer);
        try std.testing.expectEqualStrings("boolean", props.get("include_snapshot").?.object.get("type").?.string);
        try std.testing.expectEqualStrings("boolean", props.get("include_hidden").?.object.get("type").?.string);

        const steps_prop = props.get("steps").?.object;
        try std.testing.expect(steps_prop.get("description") != null);
        const steps_any = steps_prop.get("anyOf").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), steps_any.len);
        try std.testing.expectEqualStrings("integer", steps_any[0].object.get("type").?.string);
        try std.testing.expectEqual(@as(i64, 1), steps_any[0].object.get("minimum").?.integer);
        try std.testing.expectEqual(@as(i64, @intCast(session.MAX_DRAG_STEPS)), steps_any[0].object.get("maximum").?.integer);

        const batch_schema = steps_any[1].object;
        try std.testing.expectEqualStrings("array", batch_schema.get("type").?.string);
        try std.testing.expectEqual(@as(i64, 1), batch_schema.get("minItems").?.integer);
        try std.testing.expectEqual(@as(i64, @intCast(session.MAX_BATCH_STEPS)), batch_schema.get("maxItems").?.integer);
        const step_item = batch_schema.get("items").?.object;
        try std.testing.expectEqualStrings("object", step_item.get("type").?.string);
        const req = step_item.get("required").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), req.len);
        try std.testing.expectEqualStrings("action", req[0].string);
        try std.testing.expectEqualStrings("integer", step_item.get("properties").?.object.get("steps").?.object.get("type").?.string);
    }

    // 3. kiln_seek: frames, time_ms, settle, max_frames
    {
        const props = findTool(tools, "kiln_seek").get("inputSchema").?.object.get("properties").?.object;
        try std.testing.expectEqual(@as(i64, 0), props.get("frames").?.object.get("minimum").?.integer);
        try std.testing.expectEqual(@as(i64, @intCast(session.MAX_SEEK_FRAMES)), props.get("frames").?.object.get("maximum").?.integer);
        try std.testing.expectEqualStrings("number", props.get("time_ms").?.object.get("type").?.string);
        try std.testing.expectEqualStrings("boolean", props.get("settle").?.object.get("type").?.string);
        try std.testing.expectEqual(@as(i64, 0), props.get("max_frames").?.object.get("minimum").?.integer);
        try std.testing.expectEqual(@as(i64, @intCast(session.MAX_SETTLE_FRAMES)), props.get("max_frames").?.object.get("maximum").?.integer);
    }

    // 4. kiln_resize: width, height (required), dpr
    {
        const schema = findTool(tools, "kiln_resize").get("inputSchema").?.object;
        const props = schema.get("properties").?.object;
        try std.testing.expectEqual(@as(i64, 1), props.get("width").?.object.get("minimum").?.integer);
        try std.testing.expectEqual(@as(i64, session.MAX_VIEWPORT_DIM), props.get("width").?.object.get("maximum").?.integer);
        try std.testing.expectEqual(@as(i64, 1), props.get("height").?.object.get("minimum").?.integer);
        try std.testing.expectEqual(@as(i64, session.MAX_VIEWPORT_DIM), props.get("height").?.object.get("maximum").?.integer);
        const dpr = props.get("dpr").?.object;
        try std.testing.expectEqualStrings("number", dpr.get("type").?.string);
        try std.testing.expectApproxEqAbs(@as(f64, session.MIN_VIEWPORT_DPR), dpr.get("minimum").?.float, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, session.MAX_VIEWPORT_DPR), dpr.get("maximum").?.float, 1e-6);
        const req = schema.get("required").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), req.len);
    }

    // 5. kiln_export_frame: png (required) + optional width, height, dpr, time_ms
    {
        const schema = findTool(tools, "kiln_export_frame").get("inputSchema").?.object;
        const props = schema.get("properties").?.object;
        try std.testing.expectEqualStrings("string", props.get("png").?.object.get("type").?.string);
        try std.testing.expectEqualStrings("integer", props.get("width").?.object.get("type").?.string);
        try std.testing.expectEqual(@as(i64, 1), props.get("width").?.object.get("minimum").?.integer);
        try std.testing.expectEqual(@as(i64, session.MAX_VIEWPORT_DIM), props.get("width").?.object.get("maximum").?.integer);
        try std.testing.expectEqualStrings("integer", props.get("height").?.object.get("type").?.string);
        try std.testing.expectEqual(@as(i64, 1), props.get("height").?.object.get("minimum").?.integer);
        try std.testing.expectEqual(@as(i64, session.MAX_VIEWPORT_DIM), props.get("height").?.object.get("maximum").?.integer);
        const dpr = props.get("dpr").?.object;
        try std.testing.expectEqualStrings("number", dpr.get("type").?.string);
        try std.testing.expectApproxEqAbs(@as(f64, session.MIN_VIEWPORT_DPR), dpr.get("minimum").?.float, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, session.MAX_VIEWPORT_DPR), dpr.get("maximum").?.float, 1e-6);
        try std.testing.expectEqualStrings("number", props.get("time_ms").?.object.get("type").?.string);
        const req = schema.get("required").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), req.len);
        try std.testing.expectEqualStrings("png", req[0].string);
    }
}

test "McpServer forwards kiln_snapshot probes, kiln_export_frame overrides, and kiln_act fields into AgentSession" {
    const clay = kiln.layout.clay;
    const semantics = kiln.layout.semantics;
    const session_mod = kiln.headless.session;
    const clock_mod = kiln.headless.clock;
    const host_mod = kiln.host.types;

    const App = struct {
        wheel_dy: f32 = 0,
        wheel_mods: host_mod.Modifiers = .{},
        drag_moves: u32 = 0,
        last_arg: [32]u8 = undefined,
        last_arg_len: usize = 0,

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
            const box = clay.id("box.canvas");
            clay.openElement(.{ .id = clay.id("root"), .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() } } });
            clay.openElement(.{ .id = box, .layout = .{ .sizing = .{ .width = clay.sizingFixed(200), .height = clay.sizingFixed(100) } } });
            sem.annotate(box, .{ .id = "box.canvas", .role = .viewport, .label = "Canvas", .actions = .{ .click = true, .drag = true } });
            clay.closeElement();
            clay.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev) {
                .wheel => |w| {
                    self.wheel_dy += w.dy;
                    self.wheel_mods = w.mods;
                },
                .pointer_move => |m| {
                    if (m.dx != 0 or m.dy != 0) self.drag_moves += 1;
                },
                else => {},
            }
        }
        fn onAction(raw: *anyopaque, act: session_mod.SemanticAction) session_mod.ActionResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (std.mem.eql(u8, act.action, "tag") and act.args.len > 0) {
                const n = @min(act.args[0].len, self.last_arg.len);
                @memcpy(self.last_arg[0..n], act.args[0][0..n]);
                self.last_arg_len = n;
                return .ok;
            }
            return .{ .err = "unhandled" };
        }
    };

    const MockBackend = struct {
        w: i32 = 400,
        h: i32 = 300,
        dpr: f32 = 1.0,
        session: *session_mod.AgentSession = undefined,
        probe_calls: usize = 0,
        probed_coords: [4][2]i32 = undefined,
        captured_path_buf: [64]u8 = undefined,
        captured_path_len: usize = 0,
        captured_w: i32 = 0,
        captured_h: i32 = 0,
        captured_dpr: f32 = 0,
        captured_frame: u64 = 0,
        last_ndjson_buf: [512]u8 = undefined,
        last_ndjson_len: usize = 0,

        fn render(_: *anyopaque, _: clay.c.Clay_RenderCommandArray, _: *semantics.SemanticTree) void {}
        fn vp(raw: *anyopaque) session_mod.ViewportInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return .{ .width = self.w, .height = self.h, .dpr = self.dpr };
        }
        fn resize(raw: *anyopaque, nw: i32, nh: i32, ndpr: f32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = try session_mod.validateViewport(nw, nh, ndpr);
            self.w = nw;
            self.h = nh;
            self.dpr = ndpr;
        }
        fn probePixel(raw: *anyopaque, x: i32, y: i32, _: *const semantics.SemanticTree) [4]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.probe_calls < self.probed_coords.len) {
                self.probed_coords[self.probe_calls] = .{ x, y };
            }
            self.probe_calls += 1;
            return .{ @intCast(@mod(x, 256)), @intCast(@mod(y, 256)), 128, 255 };
        }
        fn capturePng(raw: *anyopaque, rel_path: []const u8, _: *const semantics.SemanticTree) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const n = @min(rel_path.len, self.captured_path_buf.len);
            @memcpy(self.captured_path_buf[0..n], rel_path[0..n]);
            self.captured_path_len = n;
            self.captured_w = self.w;
            self.captured_h = self.h;
            self.captured_dpr = self.dpr;
            self.captured_frame = self.session.clock.frame_index;
        }
        fn hooks(self: *@This()) session_mod.BackendHooks {
            return .{
                .ctx = self,
                .render_frame = render,
                .viewport_info = vp,
                .resize = resize,
                .probe_pixel = probePixel,
                .capture_png = capturePng,
            };
        }
        fn handleLine(raw: *anyopaque, line: []const u8, w: *std.Io.Writer) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const n = @min(line.len, self.last_ndjson_buf.len);
            @memcpy(self.last_ndjson_buf[0..n], line[0..n]);
            self.last_ndjson_len = n;
            try self.session.handleCommandJson(self.hooks(), line, w);
        }
    };

    const measure = struct {
        fn call(s: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay.c.Clay_Dimensions {
            return .{ .width = @as(f32, @floatFromInt(s.len * sz)) * 0.5, .height = @floatFromInt(sz) };
        }
    }.call;

    const layout_ctx = try clay.LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, measure, null);
    defer layout_ctx.deinit();

    var app = App{};
    var sess = session_mod.AgentSession.init(std.testing.allocator, layout_ctx, clock_mod.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
        .on_action = App.onAction,
    });
    defer sess.deinit();

    var backend = MockBackend{ .session = &sess };
    var mcp = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &backend, .handle = MockBackend.handleLine } },
    });

    // 1. kiln_snapshot with pixel probes `probe: [[10, 20], [30, 40]]`
    {
        var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer out.deinit();
        try mcp.processLine(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{\"include_hidden\":true,\"probe\":[[10,20],[30,40]]}}}",
            &out.writer,
        );
        try std.testing.expectEqualStrings(
            "{\"op\":\"snapshot\",\"include_hidden\":true,\"probe\":[[10,20],[30,40]]}",
            backend.last_ndjson_buf[0..backend.last_ndjson_len],
        );
        try std.testing.expectEqual(@as(usize, 2), backend.probe_calls);
        try std.testing.expectEqual([2]i32{ 10, 20 }, backend.probed_coords[0]);
        try std.testing.expectEqual([2]i32{ 30, 40 }, backend.probed_coords[1]);

        var rpc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, std.mem.trimEnd(u8, out.written(), "\r\n"), .{});
        defer rpc.deinit();
        const res = rpc.value.object.get("result").?.object;
        try std.testing.expect(!res.get("isError").?.bool);
        const payload_str = res.get("content").?.array.items[0].object.get("text").?.string;

        var payload = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, payload_str, .{});
        defer payload.deinit();
        try std.testing.expect(payload.value.object.get("ok").?.bool);
        const probes = payload.value.object.get("probes").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), probes.len);
        try std.testing.expectEqual(@as(i64, 10), probes[0].array.items[0].integer);
        try std.testing.expectEqual(@as(i64, 20), probes[0].array.items[1].integer);
        try std.testing.expectEqual(@as(i64, 128), probes[0].array.items[2].integer);
        try std.testing.expectEqual(@as(i64, 255), probes[0].array.items[3].integer);
        try std.testing.expectEqual(@as(i64, 30), probes[1].array.items[0].integer);
        try std.testing.expectEqual(@as(i64, 40), probes[1].array.items[1].integer);
    }

    // 2. kiln_export_frame with png, width, height, dpr, and time_ms
    {
        const frame_before = sess.clock.frame_index;
        var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer out.deinit();
        try mcp.processLine(
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_export_frame\",\"arguments\":{\"png\":\"captures/4k.png\",\"width\":1920,\"height\":1080,\"dpr\":2.0,\"time_ms\":1000.0}}}",
            &out.writer,
        );
        try std.testing.expectEqualStrings(
            "{\"op\":\"export_frame\",\"png\":\"captures/4k.png\",\"width\":1920,\"height\":1080,\"dpr\":2.0,\"time_ms\":1000.0}",
            backend.last_ndjson_buf[0..backend.last_ndjson_len],
        );
        try std.testing.expectEqualStrings("captures/4k.png", backend.captured_path_buf[0..backend.captured_path_len]);
        try std.testing.expectEqual(@as(i32, 1920), backend.captured_w);
        try std.testing.expectEqual(@as(i32, 1080), backend.captured_h);
        try std.testing.expectApproxEqAbs(@as(f32, 2.0), backend.captured_dpr, 1e-4);
        // 1000 ms @ 60 fps renders frame 60, then stepOne advances clock.frame_index to 61 before capture.
        try std.testing.expectEqual(@as(u64, 61), backend.captured_frame);
        // Prior viewport and frame index must be restored after export_frame
        try std.testing.expectEqual(@as(i32, 400), backend.w);
        try std.testing.expectEqual(@as(i32, 300), backend.h);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), backend.dpr, 1e-4);
        try std.testing.expectEqual(frame_before, sess.clock.frame_index);

        var rpc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, std.mem.trimEnd(u8, out.written(), "\r\n"), .{});
        defer rpc.deinit();
        const res = rpc.value.object.get("result").?.object;
        try std.testing.expect(!res.get("isError").?.bool);
        const payload_str = res.get("content").?.array.items[0].object.get("text").?.string;

        var payload = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, payload_str, .{});
        defer payload.deinit();
        try std.testing.expect(payload.value.object.get("ok").?.bool);
        try std.testing.expectEqual(@as(i64, 61), payload.value.object.get("frame").?.integer);
        try std.testing.expectEqualStrings("captures/4k.png", payload.value.object.get("png").?.string);
    }

    // 3. kiln_act with wheel + mods + from, single drag with integer steps, and custom action with args
    {
        var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer out.deinit();
        try mcp.processLine(
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_act\",\"arguments\":{\"action\":\"drag\",\"target\":\"box.canvas\",\"from\":[0.25,0.5],\"dx\":40,\"dy\":0,\"steps\":4}}}",
            &out.writer,
        );
        try std.testing.expect(std.mem.find(u8, out.written(), "\"isError\":false") != null);
        try std.testing.expectEqual(@as(u32, 4), app.drag_moves);

        out.clearRetainingCapacity();
        try mcp.processLine(
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_act\",\"arguments\":{\"include_snapshot\":true,\"include_hidden\":true,\"steps\":[{\"action\":\"wheel\",\"target\":\"Canvas\",\"dy\":-24,\"mods\":[\"ctrl\",\"shift\"]},{\"action\":\"tag\",\"args\":[\"alpha\"]}]}}}",
            &out.writer,
        );
        try std.testing.expect(std.mem.find(u8, out.written(), "\"isError\":false") != null);
        try std.testing.expectApproxEqAbs(@as(f32, -24.0), app.wheel_dy, 1e-4);
        try std.testing.expect(app.wheel_mods.ctrl and app.wheel_mods.shift);
        try std.testing.expectEqualStrings("alpha", app.last_arg[0..app.last_arg_len]);
    }
}
