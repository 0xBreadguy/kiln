//! Embeddable stdio JSON-RPC 2.0 MCP server exposing Kiln's built-in semantic tools
//! (`kiln_snapshot`, `kiln_act`, `kiln_seek`, `kiln_resize`, `kiln_export_frame`,
//! `kiln_query`, `kiln_wait`, `kiln_assert`, `kiln_explain`, `kiln_verify_paint`) plus optional consumer-registered custom tools.
//!
//! Can drive either an in-process NDJSON handler (`AgentSession`, `CpuDriver`, `HeadlessDriver`)
//! or a live Unix-domain socket app (`kiln_agent.socket.sendLine`).
const std = @import("std");
const kiln = @import("kiln");
const build_options = @import("build_options");
const cursor_mod = kiln.json.cursor;
const socket_mod = @import("socket.zig");
const limits = kiln.headless.session;

pub const DEFAULT_MAX_LINE_BYTES: usize = socket_mod.DEFAULT_MAX_LINE_BYTES;
pub const HARD_MAX_LINE_BYTES: usize = socket_mod.HARD_MAX_LINE_BYTES;
/// Backwards-compatible alias for `DEFAULT_MAX_LINE_BYTES`.
pub const MAX_LINE_BYTES: usize = DEFAULT_MAX_LINE_BYTES;
pub const PROTOCOL_VERSION: []const u8 = "2024-11-05";

/// Handler callback for consumer-registered MCP tools.
///
/// Write the tool's response text (typically UTF-8 JSON) to `out`.
/// `McpServer` sets MCP `isError: true` when either:
/// - the handler returns normally with a JSON object whose top-level `"ok"` field is `false`, or
/// - the handler returns a Zig error (preserving `out` if it contains a complete JSON object and
///   the error is not `error.OutOfMemory` / `error.WriteFailed`, otherwise falling back to
///   `@errorName(err)` so partial/aborted writes are never leaked).
pub const CustomToolHandler = *const fn (
    ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
    args_json: []const u8,
    out: *std.Io.Writer,
) anyerror!void;

/// Optional structured output passed to `CustomTool.rich_handler` so domain tools can attach an
/// inline `image/png` MCP block alongside their text payload without parsing arbitrary JSON paths.
pub const CustomToolOutput = struct {
    text: *std.Io.Writer,
    allocator: std.mem.Allocator,
    inline_png_bytes: ?[]u8 = null,
    inline_capture_rel: ?[]u8 = null,
    /// Serialized JSON-RPC request `id` and active `ServerConfig.max_line_bytes`, populated by
    /// `McpServer` so handlers can check exact inline PNG line budgets without hardcoding envelopes.
    id_raw: []const u8 = "null",
    max_line_bytes: usize = DEFAULT_MAX_LINE_BYTES,

    pub fn deinit(self: *CustomToolOutput) void {
        if (self.inline_png_bytes) |b| self.allocator.free(b);
        if (self.inline_capture_rel) |p| self.allocator.free(p);
        self.inline_png_bytes = null;
        self.inline_capture_rel = null;
    }

    /// Returns true when a PNG of `png_len` bytes fits within both `MAX_INLINE_PNG_BYTES` (8 MiB)
    /// and the active JSON-RPC `max_line_bytes` envelope alongside `text_payload`.
    pub fn canFitInlinePng(self: *const CustomToolOutput, text_payload: []const u8, png_len: usize) bool {
        if (png_len > MAX_INLINE_PNG_BYTES) return false;
        const trimmed = std.mem.trimEnd(u8, text_payload, "\r\n");
        return inlineImageResponseLineLen(self.id_raw, trimmed, png_len) <= self.max_line_bytes;
    }

    /// Attaches trusted PNG bytes to be base64-encoded as an MCP `image/png` block.
    /// Replaces any previously attached image.
    pub fn attachPngBytes(self: *CustomToolOutput, png_bytes: []const u8) error{OutOfMemory}!void {
        const copy = try self.allocator.dupe(u8, png_bytes);
        self.deinit();
        self.inline_png_bytes = copy;
    }

    /// Attaches `png_bytes` only when `canFitInlinePng(text_payload, png_bytes.len)` holds.
    /// Returns `false` without mutating any attachment when the inline image would exceed the line
    /// or byte budget so callers can preserve their `ok: true` text response and degrade gracefully.
    pub fn tryAttachPngBytes(self: *CustomToolOutput, text_payload: []const u8, png_bytes: []const u8) error{OutOfMemory}!bool {
        if (!self.canFitInlinePng(text_payload, png_bytes.len)) return false;
        try self.attachPngBytes(png_bytes);
        return true;
    }

    /// Attaches a PNG relative to `ServerConfig.capture_dir`, read through the same strict
    /// symlink-jailed reader used by `kiln_snapshot` / `kiln_export_frame`.
    pub fn attachCapturePng(self: *CustomToolOutput, rel_path: []const u8) error{OutOfMemory}!void {
        const copy = try self.allocator.dupe(u8, rel_path);
        self.deinit();
        self.inline_capture_rel = copy;
    }
};

pub const CustomToolHandlerWithOutput = *const fn (
    ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
    args_json: []const u8,
    out: *CustomToolOutput,
) anyerror!void;

fn unusedCustomToolHandler(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, _: *std.Io.Writer) anyerror!void {
    return error.InvalidConfig;
}

pub const CustomTool = struct {
    name: []const u8,
    description: []const u8,
    /// Raw JSON Schema object string for MCP `inputSchema` (e.g. `{"type":"object","properties":{}}`).
    input_schema: []const u8 = "{\"type\":\"object\",\"properties\":{}}",
    ctx: ?*anyopaque = null,
    handler: CustomToolHandler = unusedCustomToolHandler,
    /// Optional structured handler that can attach an inline `image/png` block via
    /// `CustomToolOutput.attachPngBytes`, `tryAttachPngBytes` / `canFitInlinePng`, or
    /// `attachCapturePng`. Preferred over `handler` when non-null.
    rich_handler: ?CustomToolHandlerWithOutput = null,
};

/// Controls which optional GPU-backed built-in tools are advertised in `tools/list` and accepted
/// by `tools/call`. Defaults to all enabled for backward compatibility; CPU-only hosts can set
/// unsupported flags to `false` so agents never see tools that always return `*_unsupported`.
pub const BuiltinCapabilities = struct {
    export_frame: bool = true,
    explain: bool = true,
    verify_paint: bool = true,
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
        /// Optional per-transport response line limit in bytes (`1..=HARD_MAX_LINE_BYTES`).
        /// When `null`, inherits `ServerConfig.max_line_bytes`.
        max_line_bytes: ?usize = null,
    },
};

pub const ServerConfig = struct {
    server_name: []const u8 = "kiln-mcp",
    server_version: []const u8 = build_options.version,
    /// Optional top-level MCP `initialize` `result.instructions` guidance string.
    /// Omitted from the `initialize` response when `null`.
    instructions: ?[]const u8 = null,
    /// Maximum request line and raw tool result size before JSON-RPC escaping, excluding
    /// a final LF or CRLF. Unix-socket transports may override their result limit.
    max_line_bytes: usize = DEFAULT_MAX_LINE_BYTES,
    transport: Transport,
    /// Names must be nonempty, unique, and distinct from built-in tool names.
    custom_tools: []const CustomTool = &.{},
    /// Trusted capture directory used to read jailed PNG files when `inline_image` is true.
    capture_dir: ?[]const u8 = null,
    /// Optional capability gates hiding unsupported GPU built-in tools from `tools/list`.
    capabilities: BuiltinCapabilities = .{},
};

const BuiltinOp = enum { snapshot, act, seek, resize, export_frame, query, wait, assert, explain, verify_paint };
const MAX_INLINE_PNG_BYTES: usize = 8 * 1024 * 1024;

const BuiltinTool = struct {
    name: []const u8,
    op: BuiltinOp,
    description: []const u8,
    schema: []const u8,
};

// Shared step properties for top-level `kiln_act` and batched `steps[]` items.
// Note: `session.zig` also accepts `ref` as an alias for `target`; only canonical `target`
// is advertised here so MCP clients emit unambiguous requests.
const ACT_STEP_COMMON_PROPERTIES: []const u8 =
    "\"action\":{\"type\":\"string\",\"description\":\"Action name: click, drag, wheel, key, text, focus, adjust, or a custom consumer semantic action.\"}," ++
    "\"move_to\":{\"type\":\"array\",\"items\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1},\"minItems\":2,\"maxItems\":2,\"description\":\"Hover at [u,v] inside target visible bounds. Omit action.\"}," ++
    "\"target\":{\"type\":\"string\",\"description\":\"Target semantic node id or label. Omit for key actions, which go to current focus.\"}," ++
    "\"key\":{\"type\":\"string\",\"description\":\"Key name or chord (e.g. ctrl+shift+k) for the key action.\"}," ++
    "\"text\":{\"type\":\"string\",\"description\":\"UTF-8 text payload for the text action (also fallback value for custom actions).\"}," ++
    "\"value\":{\"type\":\"string\",\"description\":\"String value payload for adjust, focus, text fallback, or custom actions.\"}," ++
    "\"delta\":{\"type\":\"number\",\"minimum\":-16384,\"maximum\":16384,\"description\":\"Numeric delta for adjust or custom actions.\"}," ++
    "\"mods\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"enum\":[\"ctrl\",\"control\",\"shift\",\"alt\",\"option\",\"super\",\"cmd\",\"meta\"]},\"description\":\"Modifier keys applied to pointer, wheel, or key actions.\"}," ++
    "\"dx\":{\"type\":\"number\",\"minimum\":-16384,\"maximum\":16384,\"description\":\"Horizontal delta for drag or wheel actions.\"}," ++
    "\"dy\":{\"type\":\"number\",\"minimum\":-16384,\"maximum\":16384,\"description\":\"Vertical delta for drag or wheel actions.\"}," ++
    "\"from\":{\"type\":\"array\",\"items\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1},\"minItems\":2,\"maxItems\":2,\"description\":\"Normalized [u, v] start point within target visible_bounds (default [0.5, 0.5]).\"}," ++
    "\"args\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"maxItems\":16,\"description\":\"Optional string arguments passed to semantic actions (max 16).\"}";

const ACT_STEP_FORMS =
    "{\"required\":[\"action\"],\"if\":{\"properties\":{\"action\":{\"const\":\"key\"}}}," ++
    "\"then\":{\"required\":[\"key\"],\"not\":{\"required\":[\"target\"]}}}," ++
    "{\"required\":[\"move_to\",\"target\"],\"not\":{\"required\":[\"action\"]}}";

const ACT_STEP_ITEM_SCHEMA: []const u8 =
    "{\"type\":\"object\",\"properties\":{" ++
    ACT_STEP_COMMON_PROPERTIES ++
    ",\"steps\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":120,\"description\":\"Number of interpolation frames for a drag action (1..120).\"}" ++
    "},\"anyOf\":[" ++ ACT_STEP_FORMS ++ "]}";

const BUILTIN_TOOLS = [_]BuiltinTool{
    .{
        .name = "kiln_snapshot",
        .op = .snapshot,
        .description = "Inspect the current semantic tree, focus state, layout bounds, optional pixel probes, and optional jailed PNG capture (capture_unsupported when the host has no GPU capture backend).",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"include_hidden\":{\"type\":\"boolean\",\"description\":\"Include fully clipped nodes in the snapshot. Privacy-hidden nodes stay omitted.\"}," ++
            "\"png\":{\"type\":\"string\",\"description\":\"Relative PNG path inside the trusted capture directory.\"}," ++
            "\"probe\":{\"type\":\"array\",\"maxItems\":256,\"items\":{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":0},\"minItems\":2,\"maxItems\":2},\"description\":\"Physical [x, y] pixel coordinates to sample as RGBA8 (returned in response probes when the backend supports pixel probing).\"}," ++
            "\"probes\":{\"type\":\"array\",\"maxItems\":256,\"items\":{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":0},\"minItems\":2,\"maxItems\":2},\"description\":\"Alias for probe. Supply either probe or probes, not both.\"}," ++
            "\"inline_image\":{\"type\":\"boolean\",\"description\":\"When true, append an MCP image/png content block for the captured PNG.\"}" ++
            "}}",
    },
    .{
        .name = "kiln_act",
        .op = .act,
        .description = "Perform one semantic or input action (click, drag, wheel, key, text, focus, adjust, or custom) or a batched `steps` array, returning semantic changes. To hover, supply target and move_to [u,v] with no action. The host can reveal clipped controls. A target still outside the visible area fails with target_clipped. Batches stop at the first failure without undoing earlier steps.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            ACT_STEP_COMMON_PROPERTIES ++
            ",\"steps\":{\"description\":\"Integer drag interpolation steps (1..120) for a single drag, or an ordered batch array of step objects (1..64; ignores top-level action/target fields).\"," ++
            "\"anyOf\":[" ++
            "{\"type\":\"integer\",\"minimum\":1,\"maximum\":120,\"description\":\"Number of interpolation frames for a single drag action (1..120).\"}," ++
            "{\"type\":\"array\",\"minItems\":1,\"maxItems\":64,\"items\":" ++ ACT_STEP_ITEM_SCHEMA ++ ",\"description\":\"Ordered batch of action step objects (1..64); stops on first failure.\"}" ++
            "]}," ++
            "\"include_snapshot\":{\"type\":\"boolean\",\"description\":\"Include an inline semantic snapshot in the response.\"}," ++
            "\"include_hidden\":{\"type\":\"boolean\",\"description\":\"Include fully clipped nodes in the inline snapshot. Privacy-hidden nodes stay omitted.\"}" ++
            "},\"anyOf\":[" ++ ACT_STEP_FORMS ++ ",{\"required\":[\"steps\"],\"properties\":{\"steps\":{\"type\":\"array\"}}}]}",
    },
    .{
        .name = "kiln_seek",
        .op = .seek,
        .description = "Advance virtual time by frames or milliseconds (time_ms takes precedence over frames), and/or settle until animations stop.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"frames\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":3600,\"description\":\"Number of frames to step (ignored if time_ms is set).\"}," ++
            "\"time_ms\":{\"type\":\"number\",\"minimum\":0,\"description\":\"Target virtual clock time in milliseconds; steps one frame at that timestamp.\"}," ++
            "\"settle\":{\"type\":\"boolean\",\"description\":\"Continue stepping until animations settle (up to max_frames).\"}," ++
            "\"max_frames\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":600,\"description\":\"Maximum frames to run when settle is true (default 180).\"}" ++
            "}}",
    },
    .{
        .name = "kiln_resize",
        .op = .resize,
        .description = "Resize the Kiln viewport dimensions (each side 1..8192; width*height <= 35,389,440, i.e. 8192x4320) and optional device pixel ratio.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"width\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8192,\"description\":\"Framebuffer width in physical pixels (1..8192; width*height <= 35,389,440).\"}," ++
            "\"height\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8192,\"description\":\"Framebuffer height in physical pixels (1..8192; width*height <= 35,389,440).\"}," ++
            "\"dpr\":{\"type\":\"number\",\"minimum\":0.25,\"maximum\":8.0,\"description\":\"Device pixel ratio (0.25..8.0; defaults to current viewport DPR).\"}" ++
            "},\"required\":[\"width\",\"height\"]}",
    },
    .{
        .name = "kiln_export_frame",
        .op = .export_frame,
        .description = "Export a rendered frame as a PNG relative to the trusted capture directory, with optional temporary width/height (each side 1..8192; width*height <= 35,389,440), dpr, and time_ms overrides restored after capture. Returns capture_unsupported when the host has no GPU capture backend.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"png\":{\"type\":\"string\",\"description\":\"Relative PNG path inside the trusted capture directory.\"}," ++
            "\"width\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8192,\"description\":\"Optional temporary framebuffer width in physical pixels (1..8192; width*height <= 35,389,440; requires height).\"}," ++
            "\"height\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8192,\"description\":\"Optional temporary framebuffer height in physical pixels (1..8192; width*height <= 35,389,440; requires width).\"}," ++
            "\"dpr\":{\"type\":\"number\",\"minimum\":0.25,\"maximum\":8.0,\"description\":\"Optional temporary device pixel ratio (0.25..8.0).\"}," ++
            "\"time_ms\":{\"type\":\"number\",\"minimum\":0,\"description\":\"Optional temporary virtual clock timestamp in milliseconds.\"}," ++
            "\"inline_image\":{\"type\":\"boolean\",\"description\":\"When true, append an MCP image/png content block for the exported PNG.\"}" ++
            "},\"required\":[\"png\"]}",
    },
    .{
        .name = "kiln_query",
        .op = .query,
        .description = "Query semantic nodes by role, text, id prefix, and visibility flags without advancing frames.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"role\":{\"type\":\"string\",\"description\":\"Exact semantic role name.\"}," ++
            "\"text\":{\"type\":\"string\",\"description\":\"Substring match against id, label, or public value.\"}," ++
            "\"id_prefix\":{\"type\":\"string\",\"description\":\"Require node ids to start with this prefix.\"}," ++
            "\"visible\":{\"type\":\"boolean\"},\"occluded\":{\"type\":\"boolean\"},\"disabled\":{\"type\":\"boolean\"},\"focused\":{\"type\":\"boolean\"}," ++
            "\"include_hidden\":{\"type\":\"boolean\",\"description\":\"Include fully clipped nodes. Privacy-hidden nodes stay omitted and secret values stay redacted.\"}," ++
            "\"limit\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":256,\"description\":\"Maximum nodes to return (default 20).\"}" ++
            "}}",
    },
    .{
        .name = "kiln_wait",
        .op = .wait,
        .description = "Step frames until a semantic condition holds or max_frames / the tick budget is exhausted.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"until\":{\"type\":\"string\",\"enum\":[\"settled\",\"exists\",\"gone\",\"value\",\"visible\"],\"description\":\"Wait condition.\"}," ++
            "\"target\":{\"type\":\"string\",\"description\":\"Target node id or label for exists/gone/value/visible.\"}," ++
            "\"value\":{\"type\":\"string\",\"description\":\"Expected public value when until is value.\"}," ++
            "\"max_frames\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":600,\"description\":\"Maximum frames to step (default 180).\"}" ++
            "},\"required\":[\"until\"]}",
    },
    .{
        .name = "kiln_assert",
        .op = .assert,
        .description = "Check the current semantic tree without advancing frames.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"target\":{\"type\":\"string\",\"description\":\"Target node id or label.\"}," ++
            "\"exists\":{\"type\":\"boolean\"},\"visible\":{\"type\":\"boolean\"},\"occluded\":{\"type\":\"boolean\"},\"disabled\":{\"type\":\"boolean\"},\"focused\":{\"type\":\"boolean\"}," ++
            "\"role\":{\"type\":\"string\"},\"label\":{\"type\":\"string\"},\"value\":{\"type\":\"string\"}" ++
            "},\"required\":[\"target\"]}",
    },
    .{
        .name = "kiln_explain",
        .op = .explain,
        .description = "Explain which paint owner produced the pixel at physical coordinates (x, y). Returns explain_unsupported when the backend has no GPU explain hook.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"x\":{\"type\":\"integer\",\"description\":\"Physical framebuffer X coordinate.\"}," ++
            "\"y\":{\"type\":\"integer\",\"description\":\"Physical framebuffer Y coordinate.\"}" ++
            "},\"required\":[\"x\",\"y\"]}",
    },
    .{
        .name = "kiln_verify_paint",
        .op = .verify_paint,
        .description = "Run the backend paint-contract check for the current frame with optional contrast/clip thresholds. Returns verify_paint_unsupported when the backend has no GPU paint hook.",
        .schema = "{\"type\":\"object\",\"properties\":{" ++
            "\"min_contrast\":{\"type\":\"number\",\"minimum\":1,\"maximum\":21,\"description\":\"Minimum WCAG contrast ratio for text (default 3.0).\"}," ++
            "\"min_body_contrast\":{\"type\":\"number\",\"minimum\":1,\"maximum\":21,\"description\":\"Optional stricter WCAG contrast ratio for role=text body copy (e.g. 4.5).\"}," ++
            "\"max_clipped\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1,\"description\":\"Maximum clipped area share before flagging unexpected_clip (default 0.1).\"}" ++
            "}}",
    },
};

const RpcErr = struct { code: i32, msg: []const u8 };

const ParsedRpc = struct {
    id_raw: ?[]const u8 = null,
    method: []const u8,
    params_raw: ?[]const u8 = null,

    fn deinit(self: ParsedRpc, a: std.mem.Allocator) void {
        a.free(self.method);
    }
};

const RpcParseOutcome = union(enum) {
    ok: ParsedRpc,
    err: struct { id: ?[]const u8 = null, code: i32, msg: []const u8 },
};

const ParsedCall = struct {
    name: []u8,
    args_raw: []const u8,

    fn deinit(self: ParsedCall, a: std.mem.Allocator) void {
        a.free(self.name);
    }
};

const CallParseOutcome = union(enum) {
    ok: ParsedCall,
    err: RpcErr,
};

const McpMethod = enum {
    initialize,
    ping,
    @"tools/list",
    @"tools/call",
};

fn matchesVersion(cur: *cursor_mod.Cursor) cursor_mod.Error!bool {
    var buf: [3]u8 = undefined;
    const version = try cur.text();
    return std.mem.eql(u8, version.view(&buf) catch "", "2.0");
}

fn parseRpcRequest(allocator: std.mem.Allocator, line: []const u8) error{OutOfMemory}!RpcParseOutcome {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = line };
    cur.space();
    const is_obj = cur.begin('{') catch |err| return mapCursorErr(RpcParseOutcome, err, -32700, "Parse error");
    if (!is_obj) {
        cur.finish() catch |err| return mapCursorErr(RpcParseOutcome, err, -32700, "Parse error");
        return .{ .err = .{ .code = -32600, .msg = "Invalid Request" } };
    }

    const RpcField = enum { id, jsonrpc, method, params };
    var version_ok = false;
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);

    var id_raw: ?[]const u8 = null;
    var invalid_id = false;
    var method_owned: ?[]u8 = null;
    defer if (method_owned) |m| allocator.free(m);
    var params_raw: ?[]const u8 = null;

    while (cur.field(RpcField, &obj) catch |err| return mapCursorErr(RpcParseOutcome, err, -32700, "Parse error")) |f| switch (f) {
        .id => {
            const raw = captureRawValue(&cur) catch |err| return mapCursorErr(RpcParseOutcome, err, -32700, "Parse error");
            if (isValidJsonRpcId(raw)) id_raw = raw else invalid_id = true;
        },
        .jsonrpc => version_ok = matchesVersion(&cur) catch |err| return mapCursorErr(RpcParseOutcome, err, -32700, "Parse error"),
        .method => {
            method_owned = cur.string() catch |err| return mapCursorErr(RpcParseOutcome, err, -32700, "Parse error");
        },
        .params => {
            params_raw = captureRawValue(&cur) catch |err| return mapCursorErr(RpcParseOutcome, err, -32700, "Parse error");
        },
    };
    cur.finish() catch |err| return mapCursorErr(RpcParseOutcome, err, -32700, "Parse error");

    if (invalid_id or !version_ok) return .{ .err = .{ .id = id_raw, .code = -32600, .msg = "Invalid Request" } };
    const method = method_owned orelse &.{};
    if (method.len == 0) return .{ .err = .{ .id = id_raw, .code = -32600, .msg = "Missing method" } };
    method_owned = null;
    return .{ .ok = .{ .id_raw = id_raw, .method = method, .params_raw = params_raw } };
}

fn parseToolCallParams(allocator: std.mem.Allocator, raw: []const u8) error{OutOfMemory}!CallParseOutcome {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = raw };
    cur.space();
    const is_obj = cur.begin('{') catch |err| return mapCursorErr(CallParseOutcome, err, -32602, "Params must be an object");
    if (!is_obj) return .{ .err = .{ .code = -32602, .msg = "Params must be an object" } };

    const CallField = enum { name, arguments };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);

    var name_owned: ?[]u8 = null;
    defer if (name_owned) |n| allocator.free(n);
    var args_raw: []const u8 = "{}";

    while (cur.field(CallField, &obj) catch |err| return mapCursorErr(CallParseOutcome, err, -32602, "Invalid params")) |f| switch (f) {
        .name => name_owned = cur.string() catch |err| return mapCursorErr(CallParseOutcome, err, -32602, "Tool name must be string"),
        .arguments => args_raw = captureRawValue(&cur) catch |err| return mapCursorErr(CallParseOutcome, err, -32602, "Invalid arguments"),
    };
    if (args_raw[0] != '{') return .{ .err = .{ .code = -32602, .msg = "Arguments must be an object" } };
    const name = name_owned orelse return .{ .err = .{ .code = -32602, .msg = "Missing tool name" } };
    if (name.len == 0) return .{ .err = .{ .code = -32602, .msg = "Missing tool name" } };
    name_owned = null;
    return .{ .ok = .{ .name = name, .args_raw = args_raw } };
}

fn mapCursorErr(comptime Outcome: type, err: anyerror, code: i32, msg: []const u8) error{OutOfMemory}!Outcome {
    if (err == error.OutOfMemory) return error.OutOfMemory;
    return .{ .err = .{ .code = code, .msg = msg } };
}

pub const McpServer = struct {
    allocator: std.mem.Allocator,
    cfg: ServerConfig,

    pub fn init(allocator: std.mem.Allocator, cfg: ServerConfig) McpServer {
        return .{ .allocator = allocator, .cfg = cfg };
    }

    fn validateConfig(self: *const McpServer) error{InvalidConfig}!usize {
        const max_line_bytes = try socket_mod.validateMaxLineBytes(self.cfg.max_line_bytes);
        if (self.cfg.transport == .unix_socket) {
            if (self.cfg.transport.unix_socket.max_line_bytes) |us_max| {
                _ = try socket_mod.validateMaxLineBytes(us_max);
            }
        }
        for (self.cfg.custom_tools, 0..) |tool, i| {
            if (tool.name.len == 0 or findBuiltinTool(tool.name) != null) return error.InvalidConfig;
            if (tool.rich_handler == null and tool.handler == &unusedCustomToolHandler) return error.InvalidConfig;
            for (self.cfg.custom_tools[0..i]) |previous| {
                if (std.mem.eql(u8, previous.name, tool.name)) return error.InvalidConfig;
            }
        }
        return max_line_bytes;
    }

    fn builtinEnabled(self: *const McpServer, op: BuiltinOp) bool {
        return switch (op) {
            .export_frame => self.cfg.capabilities.export_frame,
            .explain => self.cfg.capabilities.explain,
            .verify_paint => self.cfg.capabilities.verify_paint,
            else => true,
        };
    }

    /// Processes a single JSON-RPC 2.0 request line, writing the response line to `writer`.
    /// Notifications (requests without `id`) produce zero output per JSON-RPC 2.0.
    pub fn processLine(self: *McpServer, line: []const u8, writer: *std.Io.Writer) !void {
        const max_line_bytes = try self.validateConfig();
        if (line.len > max_line_bytes) return writeJsonRpcError(writer, null, -32700, "Line too long");

        try self.processValidatedLine(line, writer);
    }

    // runStream already validated the tool registry and checked the untrimmed line length.
    fn processValidatedLine(self: *McpServer, line: []const u8, writer: *std.Io.Writer) !void {
        const req = switch (try parseRpcRequest(self.allocator, line)) {
            .ok => |r| r,
            .err => |e| return writeJsonRpcError(writer, e.id, e.code, e.msg),
        };
        defer req.deinit(self.allocator);

        // JSON-RPC 2.0 notifications omit `id` and must not elicit a response.
        const id_raw = req.id_raw orelse return;
        const method = std.meta.stringToEnum(McpMethod, req.method) orelse {
            return writeJsonRpcError(writer, id_raw, -32601, "Method not found");
        };
        if (req.params_raw) |params| {
            if (params[0] != '{') return writeJsonRpcError(writer, id_raw, -32602, "Params must be an object");
        }
        switch (method) {
            .initialize => try self.writeInitialize(id_raw, writer),
            .ping => try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{}}}}\n", .{id_raw}),
            .@"tools/list" => try self.writeToolsList(id_raw, writer),
            .@"tools/call" => try self.handleToolCall(id_raw, req.params_raw, writer),
        }
    }

    fn writeInitialize(self: *const McpServer, id_raw: []const u8, writer: *std.Io.Writer) !void {
        try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"protocolVersion\":\"{s}\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":", .{ id_raw, PROTOCOL_VERSION });
        try writeJsonStringUtf8Safe(writer, self.cfg.server_name);
        try writer.writeAll(",\"version\":");
        try writeJsonStringUtf8Safe(writer, self.cfg.server_version);
        try writer.writeByte('}');
        if (self.cfg.instructions) |instructions| {
            try writer.writeAll(",\"instructions\":");
            try writeJsonStringUtf8Safe(writer, instructions);
        }
        try writer.writeAll("}}\n");
    }

    fn writeToolsList(self: *const McpServer, id_raw: []const u8, writer: *std.Io.Writer) !void {
        for (self.cfg.custom_tools) |tool| {
            if (!try isCompleteJsonObject(self.allocator, tool.input_schema)) {
                const message = try std.fmt.allocPrint(self.allocator, "Invalid inputSchema for custom tool {s}", .{tool.name});
                defer self.allocator.free(message);
                return writeJsonRpcError(writer, id_raw, -32603, message);
            }
        }
        try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"tools\":[", .{id_raw});
        var first = true;
        for (BUILTIN_TOOLS) |t| {
            if (self.builtinEnabled(t.op)) try writeToolEntry(writer, &first, t.name, t.description, t.schema, false);
        }
        for (self.cfg.custom_tools) |t| try writeToolEntry(writer, &first, t.name, t.description, t.input_schema, true);
        try writer.writeAll("]}}\n");
    }

    fn handleToolCall(self: *McpServer, id_raw: []const u8, params_raw: ?[]const u8, writer: *std.Io.Writer) !void {
        const raw = params_raw orelse return writeJsonRpcError(writer, id_raw, -32602, "Missing params");
        const call = switch (try parseToolCallParams(self.allocator, raw)) {
            .ok => |c| c,
            .err => |e| return writeJsonRpcError(writer, id_raw, e.code, e.msg),
        };
        defer call.deinit(self.allocator);

        if (findBuiltinTool(call.name)) |bt| {
            if (!self.builtinEnabled(bt.op)) return writeJsonRpcError(writer, id_raw, -32602, "Unknown tool");
            const built = buildKilnOpCommand(self.allocator, bt.op, call.args_raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return writeJsonRpcError(writer, id_raw, -32602, "Invalid tool arguments"),
            };
            defer self.allocator.free(built.cmd);
            if (self.cfg.transport == .in_process) return self.runLocalTool(null, built.cmd, id_raw, writer, built.inline_image);
            const resp = self.dispatchSocketCommand(built.cmd) catch |err| {
                return writeToolResult(writer, id_raw, @errorName(err), true);
            };
            defer self.allocator.free(resp);
            return self.writeTrimmedToolResult(writer, id_raw, resp, built.inline_image);
        }
        if (self.findCustomTool(call.name)) |ct| return self.runLocalTool(ct, call.args_raw, id_raw, writer, false);
        return writeJsonRpcError(writer, id_raw, -32602, "Unknown tool");
    }

    fn runLocalTool(self: *McpServer, custom: ?CustomTool, input: []const u8, id_raw: []const u8, writer: *std.Io.Writer, inline_image: bool) !void {
        var out: ToolOutput = .{ .allocator = self.allocator, .limit = self.cfg.max_line_bytes };
        defer self.allocator.free(out.writer.buffer);
        var rich_out: CustomToolOutput = .{
            .text = &out.writer,
            .allocator = self.allocator,
            .id_raw = id_raw,
            .max_line_bytes = self.cfg.max_line_bytes,
        };
        defer rich_out.deinit();
        const result = if (custom) |ct|
            if (ct.rich_handler) |rh|
                rh(ct.ctx, self.allocator, input, &rich_out)
            else
                ct.handler(ct.ctx, self.allocator, input, &out.writer)
        else blk: {
            const ip = self.cfg.transport.in_process;
            break :blk ip.handle(ip.ctx, input, &out.writer);
        };
        const raw = out.result() catch |err| return writeToolResult(writer, id_raw, @errorName(err), true);
        result catch |err| {
            if (custom != null and err != error.OutOfMemory and err != error.WriteFailed and try isCompleteJsonObject(self.allocator, raw))
                return writeToolResult(writer, id_raw, raw, true);
            return writeToolResult(writer, id_raw, @errorName(err), true);
        };
        if (rich_out.inline_png_bytes != null or rich_out.inline_capture_rel != null) {
            return self.writeRichToolResult(writer, id_raw, raw, &rich_out);
        }
        return self.writeTrimmedToolResult(writer, id_raw, raw, inline_image);
    }

    fn writeRichToolResult(self: *const McpServer, writer: *std.Io.Writer, id_raw: []const u8, raw: []const u8, rich: *const CustomToolOutput) !void {
        const trimmed = std.mem.trimEnd(u8, raw, "\r\n");
        const is_err = try jsonPayloadHasOkFalse(self.allocator, trimmed);
        if (is_err) return writeToolResult(writer, id_raw, trimmed, true);
        if (rich.inline_png_bytes) |png_bytes| {
            if (png_bytes.len > MAX_INLINE_PNG_BYTES) return writeToolResult(writer, id_raw, "inline_image_too_large", true);
            if (!hasValidPngSignature(png_bytes)) return writeToolResult(writer, id_raw, "InvalidPngSignature", true);
            return writeToolResultWithImage(self.allocator, writer, id_raw, trimmed, png_bytes, self.cfg.max_line_bytes);
        }
        const rel = rich.inline_capture_rel.?;
        const png_bytes = self.readInlinePng(rel) catch |err| return writeToolResult(writer, id_raw, @errorName(err), true);
        defer self.allocator.free(png_bytes);
        return writeToolResultWithImage(self.allocator, writer, id_raw, trimmed, png_bytes, self.cfg.max_line_bytes);
    }

    fn writeTrimmedToolResult(self: *const McpServer, writer: *std.Io.Writer, id_raw: []const u8, raw: []const u8, inline_image: bool) !void {
        const trimmed = std.mem.trimEnd(u8, raw, "\r\n");
        const is_err = try jsonPayloadHasOkFalse(self.allocator, trimmed);
        if (!inline_image or is_err) return writeToolResult(writer, id_raw, trimmed, is_err);
        const png_rel = (try extractPngPathAlloc(self.allocator, trimmed)) orelse return writeToolResult(writer, id_raw, trimmed, is_err);
        defer self.allocator.free(png_rel);
        const png_bytes = self.readInlinePng(png_rel) catch |err| {
            return writeToolResult(writer, id_raw, @errorName(err), true);
        };
        defer self.allocator.free(png_bytes);
        try writeToolResultWithImage(self.allocator, writer, id_raw, trimmed, png_bytes, self.cfg.max_line_bytes);
    }

    fn readInlinePng(self: *const McpServer, rel_path: []const u8) ![]u8 {
        const dir_path = self.cfg.capture_dir orelse return error.CaptureDirRequired;
        try kiln.headless.png.validateSafeRelativePath(rel_path);
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .follow_symlinks = false });
        defer dir.close(io);
        const bytes = try kiln.headless.png.readBytesStrictInDir(self.allocator, dir, rel_path, MAX_INLINE_PNG_BYTES);
        errdefer self.allocator.free(bytes);
        if (!hasValidPngSignature(bytes)) return error.InvalidPngSignature;
        return bytes;
    }

    fn findCustomTool(self: *const McpServer, name: []const u8) ?CustomTool {
        for (self.cfg.custom_tools) |ct| {
            if (std.mem.eql(u8, name, ct.name)) return ct;
        }
        return null;
    }

    fn dispatchSocketCommand(self: *McpServer, ndjson_cmd: []const u8) ![]u8 {
        const us = self.cfg.transport.unix_socket;
        const max_line_bytes = try socket_mod.validateMaxLineBytes(us.max_line_bytes orelse self.cfg.max_line_bytes);
        return socket_mod.sendLineWithOptions(self.allocator, us.socket_path, ndjson_cmd, .{
            .timeout_ms = us.timeout_ms,
            .max_line_bytes = max_line_bytes,
        }) catch |err| {
            const code = switch (err) {
                error.SocketNotFound => "socket_not_found",
                error.ConnectionRefused, error.ConnectTimeout, error.ReadTimeout, error.WriteTimeout, error.UnexpectedEof => "host_unresponsive",
                else => return err,
            };
            return std.json.Stringify.valueAlloc(self.allocator, .{
                .ok = false,
                .@"error" = code,
                .cause = @errorName(err),
                .socket_path = us.socket_path,
            }, .{});
        };
    }

    /// Runs the blocking newline-delimited JSON-RPC 2.0 loop over stdin/stdout until EOF.
    pub fn runStdio(self: *McpServer) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var in_buf: [16 * 1024]u8 = undefined;
        var out_buf: [16 * 1024]u8 = undefined;
        var in_r = std.Io.File.stdin().readerStreaming(io, &in_buf);
        var out_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
        self.runStream(&in_r.interface, &out_w.interface) catch |err| return switch (err) {
            error.ReadFailed => in_r.err orelse error.ReadFailed,
            error.WriteFailed => out_w.err orelse error.WriteFailed,
            else => err,
        };
    }

    pub fn runStream(self: *McpServer, stdin: *std.Io.Reader, stdout: *std.Io.Writer) !void {
        const max_line_bytes = try self.validateConfig();
        var line_w: std.Io.Writer.Allocating = .init(self.allocator);
        defer line_w.deinit();
        while (true) {
            line_w.clearRetainingCapacity();
            var eof = false;
            // Allow one extra byte before '\n' so a `max_line_bytes` CRLF line (`...\r\n`) is accepted.
            if (stdin.streamDelimiterLimit(&line_w.writer, '\n', .limited(max_line_bytes + 2))) |_| {
                _ = stdin.takeByte() catch |err| switch (err) {
                    error.EndOfStream => eof = true,
                    error.ReadFailed => return error.ReadFailed,
                };
                if (eof and line_w.written().len == 0) break;
                const raw = line_w.written();
                const logical_len = if (!eof and raw.len > 0 and raw[raw.len - 1] == '\r') raw.len - 1 else raw.len;
                if (logical_len > max_line_bytes) {
                    try writeJsonRpcError(stdout, null, -32700, "Line too long");
                    try stdout.flush();
                } else {
                    const trimmed = std.mem.trim(u8, raw[0..logical_len], " \t\r\n");
                    if (trimmed.len > 0) {
                        try self.processValidatedLine(trimmed, stdout);
                        try stdout.flush();
                    }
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

/// Grow on demand up to the configured result limit plus room for a CRLF terminator.
const ToolOutput = struct {
    writer: std.Io.Writer = .{ .buffer = &.{}, .vtable = &.{ .drain = drain, .rebase = grow, .flush = std.Io.Writer.noopFlush } },
    allocator: std.mem.Allocator,
    limit: usize,
    failure: ?error{ OutOfMemory, ResponseTooLong } = null,

    fn grow(w: *std.Io.Writer, _: usize, extra: usize) std.Io.Writer.Error!void {
        const self: *ToolOutput = @fieldParentPtr("writer", w);
        const max = self.limit + 2;
        if (extra > max - w.end) {
            self.failure = error.ResponseTooLong;
            return error.WriteFailed;
        }
        const capacity = @min(max, @max(w.end + extra, w.buffer.len * 2, 128));
        w.buffer = self.allocator.realloc(w.buffer, capacity) catch {
            self.failure = error.OutOfMemory;
            return error.WriteFailed;
        };
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        try grow(w, w.end, std.Io.Writer.countSplat(data, splat));
        return w.writeSplat(data, splat);
    }

    fn result(self: *ToolOutput) ![]const u8 {
        if (self.failure) |err| return err;
        var bytes = self.writer.buffered();
        if (std.mem.endsWith(u8, bytes, "\n")) {
            bytes.len -= 1;
            if (std.mem.endsWith(u8, bytes, "\r")) bytes.len -= 1;
        }
        if (bytes.len > self.limit) return error.ResponseTooLong;
        return bytes;
    }
};

fn findBuiltinTool(name: []const u8) ?BuiltinTool {
    for (BUILTIN_TOOLS) |bt| {
        if (std.mem.eql(u8, name, bt.name)) return bt;
    }
    return null;
}

fn writeToolEntry(writer: *std.Io.Writer, first: *bool, name: []const u8, description: []const u8, schema: []const u8, compact: bool) !void {
    if (!first.*) try writer.writeByte(',');
    first.* = false;
    try writer.writeAll("{\"name\":");
    try writeJsonStringUtf8Safe(writer, name);
    try writer.writeAll(",\"description\":");
    try writeJsonStringUtf8Safe(writer, description);
    try writer.writeAll(",\"inputSchema\":");
    if (compact) try writeCompactJson(writer, schema) else try writer.writeAll(schema);
    try writer.writeByte('}');
}

/// Input has already passed the cursor. Preserve string and number spellings exactly.
fn writeCompactJson(writer: *std.Io.Writer, raw: []const u8) !void {
    var start: usize = 0;
    var i: usize = 0;
    var quoted = false;
    while (i < raw.len) : (i += 1) switch (raw[i]) {
        '"' => quoted = !quoted,
        '\\' => if (quoted) {
            i += 1;
        },
        ' ', '\r', '\n', '\t' => if (!quoted) {
            try writer.writeAll(raw[start..i]);
            start = i + 1;
        },
        else => {},
    };
    try writer.writeAll(raw[start..]);
}

const BuiltOpCommand = struct { cmd: []u8, inline_image: bool };

fn buildKilnOpCommand(allocator: std.mem.Allocator, op: BuiltinOp, args_raw: []const u8) !BuiltOpCommand {
    var val_cur: cursor_mod.Cursor = .{ .a = allocator, .rest = args_raw };
    try validateBuiltinArgs(&val_cur, op, false);
    try val_cur.finish();

    var cur: cursor_mod.Cursor = .{ .a = allocator, .rest = args_raw };
    _ = try cur.begin('{');
    var obj: cursor_mod.Object = .{};
    defer obj.deinit(allocator);
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try out.writer.print("{{\"op\":\"{s}\"", .{@tagName(op)});
    var inline_image = false;
    while (try cur.field(ArgField, &obj)) |field| {
        if (field == .inline_image) {
            inline_image = (try cur.boolean()) orelse false;
            continue;
        }
        const raw_val = try captureRawValue(&cur);
        try out.writer.print(",\"{s}\":{s}", .{ @tagName(field), raw_val });
    }
    try out.writer.writeByte('}');
    const cmd = try out.toOwnedSlice();
    // Raw line breaks in validated JSON can occur only between tokens.
    std.mem.replaceScalar(u8, cmd, '\n', ' ');
    std.mem.replaceScalar(u8, cmd, '\r', ' ');
    return .{ .cmd = cmd, .inline_image = inline_image };
}

const ArgField = enum { op, action, target, ref, key, text, value, png, include_hidden, include_snapshot, settle, frames, max_frames, width, height, time_ms, dpr, delta, dx, dy, steps, args, mods, from, move_to, probe, probes, inline_image, role, id_prefix, visible, occluded, disabled, focused, limit, until, exists, label, x, y, min_contrast, min_body_contrast, max_clipped };
const ArgError = cursor_mod.Error || error{InvalidArguments};

fn allowedField(op: BuiltinOp, nested: bool, field: ArgField) bool {
    return switch (field) {
        .op => false,
        .include_hidden => op == .snapshot or op == .query or (op == .act and !nested),
        .include_snapshot => op == .act and !nested,
        .probe, .probes => op == .snapshot,
        .png => op == .snapshot or op == .export_frame,
        .width, .height, .dpr => op == .resize or op == .export_frame,
        .time_ms => op == .seek or op == .export_frame,
        .frames, .settle => op == .seek,
        .max_frames => op == .seek or op == .wait,
        .inline_image => op == .snapshot or op == .export_frame,
        .role => op == .query or op == .assert,
        .id_prefix, .limit => op == .query,
        .visible, .occluded, .disabled, .focused => op == .query or op == .assert,
        .until => op == .wait,
        .exists, .label => op == .assert,
        .target, .ref => op == .act or op == .wait or op == .assert,
        .value => op == .act or op == .wait or op == .assert,
        .text => op == .act or op == .query,
        .x, .y => op == .explain,
        .min_contrast, .min_body_contrast, .max_clipped => op == .verify_paint,
        else => op == .act,
    };
}

const Args = struct {
    seen: std.EnumSet(ArgField) = .empty,
    width: i32 = 0,
    height: i32 = 0,
    batch: bool = false,
    action: enum { key, text, click, drag, wheel, focus, adjust, custom } = .custom,

    fn check(self: Args, op: BuiltinOp) ArgError!void {
        if (self.seen.contains(.target) and self.seen.contains(.ref)) return error.InvalidArguments;
        if (self.seen.contains(.probe) and self.seen.contains(.probes)) return error.InvalidArguments;
        if (op == .resize or self.seen.contains(.height) or self.seen.contains(.width))
            _ = limits.validateViewport(self.width, self.height, 1) catch return error.InvalidArguments;
        if (op == .export_frame and !self.seen.contains(.png)) return error.InvalidArguments;
        if (op == .wait and !self.seen.contains(.until)) return error.InvalidArguments;
        if (op == .assert and !self.seen.contains(.target) and !self.seen.contains(.ref)) return error.InvalidArguments;
        if (op == .explain and (!self.seen.contains(.x) or !self.seen.contains(.y))) return error.InvalidArguments;
        if (op != .act or self.batch) return;
        const target = self.seen.contains(.target) or self.seen.contains(.ref);
        if (!self.seen.contains(.action) and !(self.seen.contains(.move_to) and target)) return error.InvalidArguments;
        switch (self.action) {
            .key => if (!self.seen.contains(.key) or target) return error.InvalidArguments,
            .text => if (!self.seen.contains(.text) and !self.seen.contains(.value)) return error.InvalidArguments,
            .click, .drag, .wheel, .focus, .adjust => if (!target) return error.InvalidArguments,
            .custom => {},
        }
    }
};

fn validateBuiltinArgs(cur: *cursor_mod.Cursor, op: BuiltinOp, nested: bool) ArgError!void {
    if (!try cur.begin('{')) return error.InvalidArguments;
    var obj: cursor_mod.Object = .{};
    defer obj.deinit(cur.a);
    var args: Args = .{};
    while (try cur.field(ArgField, &obj)) |field| {
        if (!allowedField(op, nested, field)) return error.InvalidArguments;
        args.seen.insert(field);
        try readArgument(cur, field, nested, &args);
    }
    if (obj.extra.len != 0 or obj.extra.map.count() != 0) return error.InvalidArguments;
    try args.check(op);
}

fn readArgument(cur: *cursor_mod.Cursor, field: ArgField, nested: bool, args: *Args) ArgError!void {
    switch (field) {
        .op => unreachable,
        .action => {
            const name = try readString(cur);
            var buf: [8]u8 = undefined;
            if (name.len == 0) return error.InvalidArguments;
            args.action = std.meta.stringToEnum(@TypeOf(args.action), name.view(&buf) catch "") orelse .custom;
        },
        .target, .ref, .key, .png => if ((try readString(cur)).len == 0) return error.InvalidArguments,
        .text, .value => _ = try readString(cur),
        .include_hidden, .include_snapshot, .settle, .inline_image, .visible, .occluded, .disabled, .focused, .exists => _ = (try cur.boolean()) orelse return error.InvalidArguments,
        .frames => _ = try readNumber(cur, true, 0, limits.MAX_SEEK_FRAMES),
        .max_frames => _ = try readNumber(cur, true, 0, limits.MAX_SETTLE_FRAMES),
        .limit => _ = try readNumber(cur, true, 0, 256),
        .role, .id_prefix, .until, .label => _ = try readString(cur),
        .width => args.width = @intFromFloat(try readNumber(cur, true, 1, limits.MAX_VIEWPORT_DIM)),
        .height => args.height = @intFromFloat(try readNumber(cur, true, 1, limits.MAX_VIEWPORT_DIM)),
        .x, .y => _ = try readNumber(cur, true, 0, limits.MAX_VIEWPORT_DIM),
        .min_contrast, .min_body_contrast => _ = try readNumber(cur, false, 1.0, 21.0),
        .max_clipped => _ = try readNumber(cur, false, 0.0, 1.0),
        .time_ms => _ = try readNumber(cur, false, 0, std.math.floatMax(f64)),
        .dpr => _ = try readNumber(cur, false, limits.MIN_VIEWPORT_DPR, limits.MAX_VIEWPORT_DPR),
        .delta, .dx, .dy => _ = try readNumber(cur, false, -limits.MAX_ACTION_DELTA, limits.MAX_ACTION_DELTA),
        .steps => if (!nested and cur.rest[0] == '[') {
            args.batch = true;
            try validateArray(cur, field, limits.MAX_BATCH_STEPS);
        } else {
            _ = try readNumber(cur, true, 1, limits.MAX_DRAG_STEPS);
        },
        .args => try validateArray(cur, field, limits.MAX_ACTION_ARGS),
        .mods => try validateArray(cur, field, std.math.maxInt(usize)),
        .probe, .probes => try validateArray(cur, field, limits.MAX_PROBES_PER_SNAPSHOT),
        .from, .move_to => try validatePair(cur, false),
    }
}

fn validateArray(cur: *cursor_mod.Cursor, field: ArgField, max_count: usize) ArgError!void {
    if (!try cur.begin('[')) return error.InvalidArguments;
    var arr: cursor_mod.Array = .{};
    var count: usize = 0;
    while (try cur.nextElement(&arr)) {
        if (count == max_count) return error.InvalidArguments;
        count += 1;
        switch (field) {
            .steps => try validateBuiltinArgs(cur, .act, true),
            .probe, .probes => try validatePair(cur, true),
            .mods => {
                const Modifier = enum { ctrl, control, shift, alt, option, super, cmd, meta };
                var buf: [8]u8 = undefined;
                const name = try readString(cur);
                _ = std.meta.stringToEnum(Modifier, name.view(&buf) catch "") orelse return error.InvalidArguments;
            },
            .args => _ = try readString(cur),
            else => unreachable,
        }
    }
    if (field == .steps and count == 0) return error.InvalidArguments;
}

fn validatePair(cur: *cursor_mod.Cursor, integer: bool) ArgError!void {
    if (!try cur.begin('[')) return error.InvalidArguments;
    var arr: cursor_mod.Array = .{};
    for (0..2) |_| {
        if (!try cur.nextElement(&arr)) return error.InvalidArguments;
        _ = try readNumber(cur, integer, 0, if (integer) std.math.maxInt(i32) else 1);
    }
    if (try cur.nextElement(&arr)) return error.InvalidArguments;
}

fn readString(cur: *cursor_mod.Cursor) ArgError!cursor_mod.String {
    if (cur.rest[0] != '"') return error.InvalidArguments;
    return cur.text();
}

fn readNumber(cur: *cursor_mod.Cursor, integer: bool, min: f64, max: f64) ArgError!f64 {
    const n = (try cur.real()) orelse return error.InvalidArguments;
    if (n < min or n > max or (integer and @trunc(n) != n)) return error.InvalidArguments;
    return n;
}

fn isValidJsonRpcId(raw: []const u8) bool {
    if (raw.len == 0) return false;
    return switch (raw[0]) {
        '"', '-', '0'...'9' => true,
        'n' => std.mem.eql(u8, raw, "null"),
        else => false,
    };
}

fn captureRawValue(cur: *cursor_mod.Cursor) ![]const u8 {
    cur.space();
    const start = cur.rest;
    try cur.skip();
    return start[0 .. start.len - cur.rest.len];
}

/// Returns `true` iff `text` starts with a JSON object whose top-level `"ok"` field
/// is boolean `false`. Ignores nested `"ok":false` fields and string literals containing
/// `"ok":false`, and short-circuits as soon as top-level `"ok"` is parsed so both
/// `"ok":true` snapshots stay O(1) and `"ok":false` errors fail closed even if a later
/// field contains ill-formed UTF-8 or duplicate keys.
fn jsonPayloadHasOkFalse(allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}!bool {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = text };
    cur.space();
    if (cur.rest.len == 0 or cur.rest[0] != '{') return false;
    const opened = cur.begin('{') catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
    if (!opened) return false;

    const OkField = enum { ok };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);

    while (cur.field(OkField, &obj) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false) |f| switch (f) {
        .ok => {
            const val = cur.boolean() catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
            return val == false;
        },
    };
    return false;
}

/// Returns `true` iff `text` is a single complete, valid JSON object.
fn isCompleteJsonObject(allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}!bool {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = text };
    cur.space();
    if (cur.rest.len == 0 or cur.rest[0] != '{') return false;
    cur.skip() catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
    cur.finish() catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
    return true;
}

/// Encodes `s` as a strictly valid UTF-8 JSON string literal.
/// Uses `std.json.Stringify.encodeJsonString` directly on valid UTF-8 and replaces
/// any ill-formed byte sequences with U+FFFD so strict JSON parsers never reject output.
fn writeJsonStringUtf8Safe(writer: *std.Io.Writer, s: []const u8) !void {
    if (std.unicode.utf8ValidateSlice(s)) return std.json.Stringify.encodeJsonString(s, .{}, writer);
    try writer.writeByte('"');
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            try writeEscapedAsciiByte(writer, b);
            i += 1;
        } else if (std.unicode.utf8ByteSequenceLength(b)) |seq_len| {
            if (i + seq_len <= s.len and std.unicode.utf8ValidateSlice(s[i .. i + seq_len])) {
                try writer.writeAll(s[i .. i + seq_len]);
                i += seq_len;
            } else {
                try writer.writeAll("\u{FFFD}");
                i += 1;
            }
        } else |_| {
            try writer.writeAll("\u{FFFD}");
            i += 1;
        }
    }
    try writer.writeByte('"');
}

fn writeEscapedAsciiByte(writer: *std.Io.Writer, b: u8) !void {
    switch (b) {
        '"' => try writer.writeAll("\\\""),
        '\\' => try writer.writeAll("\\\\"),
        '\x08' => try writer.writeAll("\\b"),
        '\x0c' => try writer.writeAll("\\f"),
        '\n' => try writer.writeAll("\\n"),
        '\r' => try writer.writeAll("\\r"),
        '\t' => try writer.writeAll("\\t"),
        0x00...0x07, 0x0b, 0x0e...0x1f => try writer.print("\\u{x:0>4}", .{b}),
        else => try writer.writeByte(b),
    }
}

fn extractPngPathAlloc(allocator: std.mem.Allocator, payload: []const u8) error{OutOfMemory}!?[]u8 {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = payload };
    cur.space();
    if (cur.rest.len == 0 or cur.rest[0] != '{') return null;
    const opened = cur.begin('{') catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else null;
    if (!opened) return null;
    const PngField = enum { png };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);
    while (cur.field(PngField, &obj) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else null) |f| switch (f) {
        .png => return cur.optString() catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else null,
    };
    return null;
}

fn writeToolResult(writer: *std.Io.Writer, id_raw: []const u8, text: []const u8, is_error: bool) !void {
    try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":", .{id_raw});
    try writeJsonStringUtf8Safe(writer, text);
    try writer.print("}}],\"isError\":{}}}}}\n", .{is_error});
}

fn hasValidPngSignature(bytes: []const u8) bool {
    return bytes.len >= 8 and std.mem.eql(u8, bytes[0..8], "\x89PNG\r\n\x1a\n");
}

/// Exact byte length written by `writeJsonStringUtf8Safe(writer, s)` (including quotes).
fn jsonStringEncodedLenUtf8Safe(s: []const u8) usize {
    var scratch: [64]u8 = undefined;
    var disc: std.Io.Writer.Discarding = .init(&scratch);
    writeJsonStringUtf8Safe(&disc.writer, s) catch unreachable;
    return @intCast(disc.fullCount());
}

const IMAGE_RESULT_PREFIX_1 = "{\"jsonrpc\":\"2.0\",\"id\":";
const IMAGE_RESULT_PREFIX_2 = ",\"result\":{\"content\":[{\"type\":\"text\",\"text\":";
const IMAGE_RESULT_MID = "},{\"type\":\"image\",\"data\":\"";
const IMAGE_RESULT_SUFFIX = "\",\"mimeType\":\"image/png\"}],\"isError\":false}}";

fn inlineImageResponseLineLen(id_raw: []const u8, text: []const u8, png_len: usize) usize {
    const fixed = IMAGE_RESULT_PREFIX_1.len + IMAGE_RESULT_PREFIX_2.len + IMAGE_RESULT_MID.len + IMAGE_RESULT_SUFFIX.len;
    const enc_len = std.base64.standard.Encoder.calcSize(png_len);
    return fixed +| id_raw.len +| jsonStringEncodedLenUtf8Safe(text) +| enc_len;
}

fn writeToolResultWithImage(allocator: std.mem.Allocator, writer: *std.Io.Writer, id_raw: []const u8, text: []const u8, png_bytes: []const u8, max_line_bytes: usize) !void {
    if (inlineImageResponseLineLen(id_raw, text, png_bytes.len) > max_line_bytes) {
        return writeToolResult(writer, id_raw, "inline_image_too_large", true);
    }
    const enc_len = std.base64.standard.Encoder.calcSize(png_bytes.len);
    const encoded = try allocator.alloc(u8, enc_len);
    defer allocator.free(encoded);
    _ = std.base64.standard.Encoder.encode(encoded, png_bytes);
    try writer.writeAll(IMAGE_RESULT_PREFIX_1);
    try writer.writeAll(id_raw);
    try writer.writeAll(IMAGE_RESULT_PREFIX_2);
    try writeJsonStringUtf8Safe(writer, text);
    try writer.writeAll(IMAGE_RESULT_MID);
    try writer.writeAll(encoded);
    try writer.writeAll(IMAGE_RESULT_SUFFIX);
    try writer.writeByte('\n');
}

fn writeJsonRpcError(writer: *std.Io.Writer, id_raw: ?[]const u8, code: i32, message: []const u8) !void {
    try writer.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"error\":{{\"code\":{d},\"message\":", .{ id_raw orelse "null", code });
    try writeJsonStringUtf8Safe(writer, message);
    try writer.writeAll("}}\n");
}

fn parseTestJsonRpcLine(raw: []const u8) !std.json.Parsed(std.json.Value) {
    try std.testing.expect(raw.len > 0);
    try std.testing.expectEqual(@as(u8, '\n'), raw[raw.len - 1]);
    const body = raw[0 .. raw.len - 1];
    try std.testing.expect(std.mem.findAny(u8, body, "\r\n") == null);
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{});
    errdefer parsed.deinit();
    try std.testing.expect(parsed.value == .object);
    try std.testing.expectEqualStrings("2.0", parsed.value.object.get("jsonrpc").?.string);
    return parsed;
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
    try std.testing.expect(written.len > 0 and written[written.len - 1] == '\n');
    // Notification produced no extra line -> exactly 5 JSON-RPC response lines,
    // and every single line must be strictly valid JSON.
    var line_idx: usize = 0;
    var it = std.mem.splitScalar(u8, written[0 .. written.len - 1], '\n');
    while (it.next()) |line| : (line_idx += 1) {
        try std.testing.expect(std.mem.findScalar(u8, line, '\r') == null);
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings("2.0", obj.get("jsonrpc").?.string);
        switch (line_idx) {
            0 => {
                try std.testing.expectEqual(@as(i64, 1), obj.get("id").?.integer);
                const res = obj.get("result").?.object;
                try std.testing.expectEqualStrings(PROTOCOL_VERSION, res.get("protocolVersion").?.string);
                try std.testing.expectEqualStrings("test-kiln", res.get("serverInfo").?.object.get("name").?.string);
            },
            1 => {
                try std.testing.expectEqual(@as(i64, 2), obj.get("id").?.integer);
                const tools = obj.get("result").?.object.get("tools").?.array.items;
                try std.testing.expectEqual(@as(usize, BUILTIN_TOOLS.len + 1), tools.len);
                try std.testing.expectEqualStrings("kiln_snapshot", tools[0].object.get("name").?.string);
                try std.testing.expectEqualStrings("app_echo", tools[BUILTIN_TOOLS.len].object.get("name").?.string);
            },
            2 => {
                try std.testing.expectEqual(@as(i64, 3), obj.get("id").?.integer);
                const res = obj.get("result").?.object;
                try std.testing.expect(!res.get("isError").?.bool);
                const payload_str = res.get("content").?.array.items[0].object.get("text").?.string;
                var payload = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, payload_str, .{});
                defer payload.deinit();
                try std.testing.expect(payload.value.object.get("ok").?.bool);
            },
            3 => {
                try std.testing.expectEqualStrings("c4", obj.get("id").?.string);
                const res = obj.get("result").?.object;
                try std.testing.expect(!res.get("isError").?.bool);
                try std.testing.expectEqualStrings("echo:{\"x\":7}", res.get("content").?.array.items[0].object.get("text").?.string);
            },
            4 => {
                try std.testing.expectEqual(@as(i64, 5), obj.get("id").?.integer);
                try std.testing.expect(obj.get("result") == null);
                const err_obj = obj.get("error").?.object;
                try std.testing.expectEqual(@as(i64, -32601), err_obj.get("code").?.integer);
                try std.testing.expectEqualStrings("Method not found", err_obj.get("message").?.string);
            },
            else => return error.TestUnexpectedResult,
        }
    }
    try std.testing.expectEqual(@as(usize, 5), line_idx);
    try std.testing.expect(app.toggled);
}

test "MCP rejects empty, built-in and duplicate custom tool names before processing input" {
    const Noop = struct {
        fn custom(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, _: *std.Io.Writer) !void {}
    };
    var tools = [_]CustomTool{
        .{ .name = "first", .description = "", .handler = Noop.custom },
        .{ .name = "second", .description = "", .handler = Noop.custom },
        .{ .name = "third", .description = "", .handler = Noop.custom },
    };
    var server = McpServer.init(std.testing.allocator, .{
        .transport = .{ .unix_socket = .{ .socket_path = "unused" } },
        .custom_tools = &tools,
    });
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    for ([_][]const u8{ "", "kiln_snapshot", "first" }) |name| {
        tools[2].name = name;
        try std.testing.expectError(error.InvalidConfig, server.processLine("{}", &out.writer));
        var reader = std.Io.Reader.fixed("");
        try std.testing.expectError(error.InvalidConfig, server.runStream(&reader, &out.writer));
        try std.testing.expectEqual(0, out.written().len);
    }
}

test "MCP validates custom schemas before writing a single listing record" {
    const Noop = struct {
        fn handle(_: *anyopaque, _: []const u8, _: *std.Io.Writer) !void {}
        fn custom(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, _: *std.Io.Writer) !void {}
    };
    var dummy: u8 = 0;
    var custom = [_]CustomTool{.{ .name = "custom", .description = "", .handler = Noop.custom }};
    var mcp = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Noop.handle } },
        .custom_tools = &custom,
    });
    const list = "{\"jsonrpc\":\"2.0\",\"id\":17,\"method\":\"tools/list\"}";
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    custom[0].input_schema = "{\r\n  \"type\" : \"object\",\n \"description\": \"a b\\n\\\"c\\\"\"\n}";
    try mcp.processLine(list, &out.writer);
    var parsed = try parseTestJsonRpcLine(out.written());
    defer parsed.deinit();
    const tools = parsed.value.object.get("result").?.object.get("tools").?.array.items;
    const schema = tools[BUILTIN_TOOLS.len].object.get("inputSchema").?.object;
    try std.testing.expectEqualStrings("a b\n\"c\"", schema.get("description").?.string);
    for ([_][]const u8{ "{", "[]", "{}\n{}", "{\"q\":\"\xff\"}" }) |raw| {
        custom[0].input_schema = raw;
        out.clearRetainingCapacity();
        try mcp.processLine(list, &out.writer);
        var bad = try parseTestJsonRpcLine(out.written());
        defer bad.deinit();
        try std.testing.expectEqual(@as(i64, 17), bad.value.object.get("id").?.integer);
        try std.testing.expectEqual(@as(i64, -32603), bad.value.object.get("error").?.object.get("code").?.integer);
    }
}

test "MCP rejects malformed arguments before invoking either transport or custom tool" {
    const NeverCalled = struct {
        fn handle(_: *anyopaque, _: []const u8, _: *std.Io.Writer) !void {
            unreachable;
        }
        fn custom(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, _: *std.Io.Writer) !void {
            unreachable;
        }
    };
    var dummy: u8 = 0;
    var mcp = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &dummy, .handle = NeverCalled.handle } },
        .custom_tools = &.{.{ .name = "custom", .description = "", .handler = NeverCalled.custom }},
    });
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    for ([_][2][]const u8{
        .{ "kiln_resize", "{\"width\":640}" },
        .{ "kiln_resize", "{\"width\":8192,\"height\":8192}" },
        .{ "kiln_export_frame", "{}" },
        .{ "kiln_export_frame", "{\"png\":\"a.png\",\"height\":32}" },
        .{ "kiln_seek", "{\"frames\":3601}" },
        .{ "kiln_snapshot", "{\"frames\":1}" },
        .{ "kiln_act", "{\"action\":\"key\",\"key\":\"K\",\"target\":\"search\"}" },
        .{ "kiln_act", "{\"steps\":[{}]}" },
        .{ "kiln_act", "{\"steps\":[]}" },
        .{ "kiln_act", "{\"action\":\"x\",\"args\":[\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\",\"\"]}" },
        .{ "kiln_act", "{\"action\":\"x\",\"mods\":[\"other\"]}" },
        .{ "kiln_act", "{\"action\":\"drag\",\"target\":\"btn\",\"from\":[1,2]}" },
        .{ "custom", "null" },
        .{ "custom", "[]" },
        .{ "kiln_seek", "\"one\"" },
        .{ "kiln_seek", "{\"frames\":1.5}" },
        .{ "kiln_snapshot", "{\"include_hidden\":\"true\"}" },
        .{ "kiln_snapshot", "{\"probe\":[[1]]}" },
        .{ "kiln_snapshot", "{\"unknown\":true}" },
        .{ "kiln_snapshot", "{\"probe\":[[1,2]],\"probes\":[[3,4]]}" },
        .{ "kiln_act", "{\"action\":\"click\",\"target\":\"Go\",\"extra\":1}" },
        .{ "kiln_act", "{\"steps\":[{\"mods\":[1]}]}" },
        .{ "kiln_act", "{\"steps\":[false]}" },
        .{ "kiln_snapshot", "{\"o\\u0070\":\"seek\"}" },
    }) |case| {
        const cmd = try std.fmt.allocPrint(std.testing.allocator, "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{{\"name\":\"{s}\",\"arguments\":{s}}}}}", .{ case[0], case[1] });
        defer std.testing.allocator.free(cmd);
        out.clearRetainingCapacity();
        try mcp.processLine(cmd, &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, -32602), parsed.value.object.get("error").?.object.get("code").?.integer);
    }
}

test "custom and in-process responses share the raw payload limit" {
    const Handler = struct {
        size: usize = 128,
        newline: []const u8 = "",
        fn builtin(ctx: *anyopaque, _: []const u8, w: *std.Io.Writer) !void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try w.splatByteAll('x', self.size);
            try w.writeAll(self.newline);
        }
        fn custom(ctx: ?*anyopaque, _: std.mem.Allocator, raw: []const u8, w: *std.Io.Writer) !void {
            // Even a callback that swallows the write error cannot return a truncated success.
            builtin(ctx.?, raw, w) catch {};
        }
    };
    var handler: Handler = .{};
    var mcp = McpServer.init(std.testing.allocator, .{
        .max_line_bytes = 128,
        .transport = .{ .in_process = .{ .ctx = &handler, .handle = Handler.builtin } },
        .custom_tools = &.{.{ .name = "custom", .description = "", .handler = Handler.custom, .ctx = &handler }},
    });
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    inline for (.{ "custom", "kiln_snapshot" }) |name| {
        const command = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"" ++ name ++ "\"}}";
        for ([_]usize{ 128, 129, 8192 }) |size| {
            for ([_][]const u8{ "", "\n", "\r\n" }) |newline| {
                handler.size = size;
                handler.newline = newline;
                out.clearRetainingCapacity();
                try mcp.processLine(command, &out.writer);
                var parsed = try parseTestJsonRpcLine(out.written());
                defer parsed.deinit();
                const res = parsed.value.object.get("result").?.object;
                try std.testing.expectEqual(size > 128, res.get("isError").?.bool);
                const payload = res.get("content").?.array.items[0].object.get("text").?.string;
                if (size > 128) try std.testing.expectEqualStrings("ResponseTooLong", payload) else try std.testing.expectEqual(size, payload.len);
            }
        }
    }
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

    var parsed = try parseTestJsonRpcLine(out.written());
    defer parsed.deinit();

    const tools = parsed.value.object.get("result").?.object.get("tools").?.array.items;
    try std.testing.expectEqual(@as(usize, 10), tools.len);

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
        try std.testing.expect(props.get("probes") != null);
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

    // 2. kiln_act: describes wheel and targeted hover, exposes all step fields & overloaded `steps`
    {
        const tool = findTool(tools, "kiln_act");
        const desc = tool.get("description").?.string;
        try std.testing.expect(std.mem.find(u8, desc, "wheel") != null);
        try std.testing.expect(std.mem.find(u8, desc, "scroll") == null);
        try std.testing.expect(std.mem.find(u8, desc, "hover") != null);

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
        const choices = step_item.get("anyOf").?.array.items;
        try std.testing.expectEqualStrings("action", choices[0].object.get("required").?.array.items[0].string);
        try std.testing.expectEqualStrings("move_to", choices[1].object.get("required").?.array.items[0].string);
        try std.testing.expect(props.get("move_to") != null);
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

        var rpc = try parseTestJsonRpcLine(out.written());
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

    // 1b. kiln_snapshot accepts the `probes` alias
    {
        var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer out.deinit();
        backend.probe_calls = 0;
        try mcp.processLine(
            "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{\"probes\":[[10,20]]}}}",
            &out.writer,
        );
        try std.testing.expectEqualStrings(
            "{\"op\":\"snapshot\",\"probes\":[[10,20]]}",
            backend.last_ndjson_buf[0..backend.last_ndjson_len],
        );
        try std.testing.expectEqual(@as(usize, 1), backend.probe_calls);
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

        var rpc = try parseTestJsonRpcLine(out.written());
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
        {
            var rpc = try parseTestJsonRpcLine(out.written());
            defer rpc.deinit();
            try std.testing.expectEqual(@as(i64, 3), rpc.value.object.get("id").?.integer);
            const res = rpc.value.object.get("result").?.object;
            try std.testing.expect(!res.get("isError").?.bool);
            const payload_str = res.get("content").?.array.items[0].object.get("text").?.string;
            var payload = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, payload_str, .{});
            defer payload.deinit();
            try std.testing.expect(payload.value.object.get("ok").?.bool);
        }
        try std.testing.expectEqual(@as(u32, 4), app.drag_moves);

        out.clearRetainingCapacity();
        try mcp.processLine(
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_act\",\"arguments\":{\"include_snapshot\":true,\"include_hidden\":true,\"steps\":[{\"action\":\"wheel\",\"target\":\"Canvas\",\"dy\":-24,\"mods\":[\"ctrl\",\"shift\"]},{\"action\":\"tag\",\"args\":[\"alpha\"]}]}}}",
            &out.writer,
        );
        {
            var rpc = try parseTestJsonRpcLine(out.written());
            defer rpc.deinit();
            try std.testing.expectEqual(@as(i64, 4), rpc.value.object.get("id").?.integer);
            const res = rpc.value.object.get("result").?.object;
            try std.testing.expect(!res.get("isError").?.bool);
            const payload_str = res.get("content").?.array.items[0].object.get("text").?.string;
            var payload = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, payload_str, .{});
            defer payload.deinit();
            try std.testing.expect(payload.value.object.get("ok").?.bool);
        }
        try std.testing.expectApproxEqAbs(@as(f32, -24.0), app.wheel_dy, 1e-4);
        try std.testing.expect(app.wheel_mods.ctrl and app.wheel_mods.shift);
        try std.testing.expectEqualStrings("alpha", app.last_arg[0..app.last_arg_len]);
    }
}

test "McpServer emits strictly valid JSON-RPC for all error codes, id forms, and special characters" {
    const Backend = struct {
        mode: enum { ok, json_err, transport_err } = .ok,
        fn handle(raw: *anyopaque, _: []const u8, w: *std.Io.Writer) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (self.mode) {
                .ok => try w.writeAll("{\"ok\":true,\"note\":\"line1\\n\\\"quoted\\\"\"}\n"),
                .json_err => try w.writeAll("{\"ok\":false,\"error\":\"bad \\\"arg\\\"\\t\\\\path\"}\n"),
                .transport_err => return error.BrokenPipe,
            }
        }
        fn customRich(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("quote:\" slash:\\ nl:\n cr:\r tab:\t ctl:\x00\x1f utf8:🍞\r\n");
        }
        fn customFail(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, _: *std.Io.Writer) anyerror!void {
            return error.CustomBoom;
        }
        fn customBadUtf8(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("bad:\xff\xfe\xc3\xed\xa0\x80\"ok\n");
        }
    };

    // 1. Direct writeJsonRpcError check with null/int/string ids and special characters in message.
    {
        var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer out.deinit();

        const tricky_msg = "Unknown \"tool\" \\ path\nline2\r\t\x00\x1f 🍞";
        try writeJsonRpcError(&out.writer, "9", -32602, tricky_msg);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, 9), parsed.value.object.get("id").?.integer);
        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqual(@as(i64, -32602), err_obj.get("code").?.integer);
        try std.testing.expectEqualStrings(tricky_msg, err_obj.get("message").?.string);

        out.clearRetainingCapacity();
        try writeJsonRpcError(&out.writer, null, -32700, "Parse error");
        var parsed_null = try parseTestJsonRpcLine(out.written());
        defer parsed_null.deinit();
        try std.testing.expect(parsed_null.value.object.get("id").? == .null);
        try std.testing.expectEqual(@as(i64, -32700), parsed_null.value.object.get("error").?.object.get("code").?.integer);

        out.clearRetainingCapacity();
        try writeJsonRpcError(&out.writer, "\"u8\"", -32603, "raw:\xff\xc3\xed\xa0\x80\x00\"\\");
        var parsed_u8 = try parseTestJsonRpcLine(out.written());
        defer parsed_u8.deinit();
        try std.testing.expectEqualStrings("u8", parsed_u8.value.object.get("id").?.string);
        try std.testing.expect(std.mem.find(u8, parsed_u8.value.object.get("error").?.object.get("message").?.string, "\u{FFFD}") != null);
    }

    var backend = Backend{};
    const custom_tools = [_]CustomTool{
        .{
            .name = "rich\"tool\\name",
            .description = "Line 1\nLine 2 \"quoted\" \\ 🍞",
            .input_schema = "{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}",
            .handler = Backend.customRich,
        },
        .{
            .name = "failing_tool",
            .description = "Always returns a Zig error",
            .handler = Backend.customFail,
        },
        .{
            .name = "bad_utf8_tool",
            .description = "Emits ill-formed UTF-8 bytes",
            .handler = Backend.customBadUtf8,
        },
    };
    var mcp = McpServer.init(std.testing.allocator, .{
        .server_name = "kiln-\"mcp\"\\v1\n🍞",
        .server_version = "1.0.0-\"rc\"\t\\1",
        .transport = .{ .in_process = .{ .ctx = &backend, .handle = Backend.handle } },
        .custom_tools = &custom_tools,
    });

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    // 2. All JSON-RPC error codes (-32700, -32600, -32601, -32602) must parse strictly.
    const ErrorCase = struct {
        input: []const u8,
        expected_code: i64,
        expected_id: enum { null_id, int_id, str_id },
        int_val: i64 = 0,
        str_val: []const u8 = "",
    };
    const error_cases = [_]ErrorCase{
        // -32700 Parse error
        .{ .input = "", .expected_code = -32700, .expected_id = .null_id },
        .{ .input = "{bad", .expected_code = -32700, .expected_id = .null_id },
        .{ .input = "not json", .expected_code = -32700, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":bad,\"method\":\"ping\"}", .expected_code = -32700, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"unterminated", .expected_code = -32700, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{bad}", .expected_code = -32700, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":1,\"id\":2,\"method\":\"ping\"}", .expected_code = -32700, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"} trailing", .expected_code = -32700, .expected_id = .null_id },
        .{ .input = "123 trailing", .expected_code = -32700, .expected_id = .null_id },
        // -32600 Invalid Request
        .{ .input = "[1,2,3]", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "42", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "\"hello\"", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "true", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "null", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\"}", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":7}", .expected_code = -32600, .expected_id = .int_id, .int_val = 7 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":\"m1\",\"method\":\"\"}", .expected_code = -32600, .expected_id = .str_id, .str_val = "m1" },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":123}", .expected_code = -32600, .expected_id = .int_id, .int_val = 8 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"method\":5}", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":true,\"method\":\"ping\"}", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":false,\"method\":\"ping\"}", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":[1,2],\"method\":\"ping\"}", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":{\"a\":1},\"method\":\"ping\"}", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":[\n1\n],\"method\":\"ping\"}", .expected_code = -32600, .expected_id = .null_id },
        .{ .input = "{\"id\":7,\"method\":\"ping\"}", .expected_code = -32600, .expected_id = .int_id, .int_val = 7 },
        .{ .input = "{\"id\":7,\"jsonrpc\":2,\"method\":\"ping\"}", .expected_code = -32600, .expected_id = .int_id, .int_val = 7 },
        .{ .input = "{\"id\":7,\"jsonrpc\":\"1.0\",\"method\":\"ping\"}", .expected_code = -32600, .expected_id = .int_id, .int_val = 7 },
        .{ .input = "{\"id\":7,\"jsonrpc\":\"2.0\",\"method\":\"ping\",\"params\":1}", .expected_code = -32602, .expected_id = .int_id, .int_val = 7 },
        // -32601 Method not found
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":-5,\"method\":\"nope\"}", .expected_code = -32601, .expected_id = .int_id, .int_val = -5 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"nope\"}", .expected_code = -32601, .expected_id = .null_id },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":\"q\\\"s\\\\n\\n\",\"method\":\"nope\"}", .expected_code = -32601, .expected_id = .str_id, .str_val = "q\"s\\n\n" },
        // -32602 Invalid params
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\"}", .expected_code = -32602, .expected_id = .int_id, .int_val = 10 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":null}", .expected_code = -32602, .expected_id = .int_id, .int_val = 11 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/call\",\"params\":[]}", .expected_code = -32602, .expected_id = .int_id, .int_val = 12 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\",\"params\":{\"arguments\":{}}}", .expected_code = -32602, .expected_id = .int_id, .int_val = 13 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":14,\"method\":\"tools/call\",\"params\":{\"name\":\"\"}}", .expected_code = -32602, .expected_id = .int_id, .int_val = 14 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":15,\"method\":\"tools/call\",\"params\":{\"name\":42}}", .expected_code = -32602, .expected_id = .int_id, .int_val = 15 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"unknown_tool\"}}", .expected_code = -32602, .expected_id = .int_id, .int_val = 9 },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":\"err-str\",\"method\":\"tools/call\",\"params\":{\"name\":\"unknown_tool\"}}", .expected_code = -32602, .expected_id = .str_id, .str_val = "err-str" },
        .{ .input = "{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"tools/call\",\"params\":{\"name\":\"unknown_tool\"}}", .expected_code = -32602, .expected_id = .null_id },
    };

    for (error_cases) |tc| {
        out.clearRetainingCapacity();
        try mcp.processLine(tc.input, &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expect(obj.get("result") == null);
        const err_obj = obj.get("error").?.object;
        try std.testing.expectEqual(tc.expected_code, err_obj.get("code").?.integer);
        try std.testing.expect(err_obj.get("message").?.string.len > 0);
        const id_val = obj.get("id").?;
        switch (tc.expected_id) {
            .null_id => try std.testing.expect(id_val == .null),
            .int_id => try std.testing.expectEqual(tc.int_val, id_val.integer),
            .str_id => try std.testing.expectEqualStrings(tc.str_val, id_val.string),
        }
    }

    // 3. Notifications (omitted id) must emit zero bytes.
    inline for (.{
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}",
        "{\"jsonrpc\":\"2.0\",\"method\":\"ping\"}",
        "{\"jsonrpc\":\"2.0\",\"method\":\"unknown/notification\"}",
    }) |notif| {
        out.clearRetainingCapacity();
        try mcp.processLine(notif, &out.writer);
        try std.testing.expectEqual(@as(usize, 0), out.written().len);
    }

    // 4. Special characters in initialize, ping (all valid id forms), tools/list, and tools/call.
    {
        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":0,\"method\":\"initialize\",\"params\":{}}", &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, 0), parsed.value.object.get("id").?.integer);
        const info = parsed.value.object.get("result").?.object.get("serverInfo").?.object;
        try std.testing.expectEqualStrings("kiln-\"mcp\"\\v1\n🍞", info.get("name").?.string);
        try std.testing.expectEqualStrings("1.0.0-\"rc\"\t\\1", info.get("version").?.string);
    }
    inline for (.{ "0", "-42", "1.5", "\"\"", "\"a\\\"b\\\\c\\n\\t\\u0000\"", "null" }) |id_lit| {
        out.clearRetainingCapacity();
        const req = "{\"jsonrpc\":\"2.0\",\"id\":" ++ id_lit ++ ",\"method\":\"ping\"}";
        try mcp.processLine(req, &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        try std.testing.expect(parsed.value.object.get("result").? == .object);
    }
    {
        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":\"list-1\",\"method\":\"tools/list\"}", &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        try std.testing.expectEqualStrings("list-1", parsed.value.object.get("id").?.string);
        const tools = parsed.value.object.get("result").?.object.get("tools").?.array.items;
        try std.testing.expectEqual(@as(usize, BUILTIN_TOOLS.len + 3), tools.len);
        try std.testing.expectEqualStrings("rich\"tool\\name", tools[BUILTIN_TOOLS.len].object.get("name").?.string);
        try std.testing.expectEqualStrings("Line 1\nLine 2 \"quoted\" \\ 🍞", tools[BUILTIN_TOOLS.len].object.get("description").?.string);
    }

    // Built-in tool: ok, {"ok":false}, and transport error
    inline for (.{
        .{ .mode = .ok, .is_err = false },
        .{ .mode = .json_err, .is_err = true },
        .{ .mode = .transport_err, .is_err = true },
    }) |tc| {
        backend.mode = tc.mode;
        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{}}}", &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expectEqual(tc.is_err, res.get("isError").?.bool);
        try std.testing.expect(res.get("content").?.array.items[0].object.get("text").?.string.len > 0);
    }

    // Custom tool: rich special characters + error return
    {
        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":22,\"method\":\"tools/call\",\"params\":{\"name\":\"rich\\\"tool\\\\name\",\"arguments\":{}}}", &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expect(!res.get("isError").?.bool);
        try std.testing.expectEqualStrings("quote:\" slash:\\ nl:\n cr:\r tab:\t ctl:\x00\x1f utf8:🍞", res.get("content").?.array.items[0].object.get("text").?.string);

        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":23,\"method\":\"tools/call\",\"params\":{\"name\":\"failing_tool\"}}", &out.writer);
        var parsed_err = try parseTestJsonRpcLine(out.written());
        defer parsed_err.deinit();
        const res_err = parsed_err.value.object.get("result").?.object;
        try std.testing.expect(res_err.get("isError").?.bool);
        try std.testing.expectEqualStrings("CustomBoom", res_err.get("content").?.array.items[0].object.get("text").?.string);

        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":24,\"method\":\"tools/call\",\"params\":{\"name\":\"bad_utf8_tool\"}}", &out.writer);
        var parsed_bad_u8 = try parseTestJsonRpcLine(out.written());
        defer parsed_bad_u8.deinit();
        const res_u8 = parsed_bad_u8.value.object.get("result").?.object;
        try std.testing.expect(!res_u8.get("isError").?.bool);
        const u8_text = res_u8.get("content").?.array.items[0].object.get("text").?.string;
        try std.testing.expect(std.unicode.utf8ValidateSlice(u8_text));
        try std.testing.expectEqualStrings("bad:\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\"ok", u8_text);
    }

    // 5. runStream oversized line, CRLF/blank lines, mid-stream error, and EOF without trailing newline.
    {
        const overlong = try std.testing.allocator.alloc(u8, MAX_LINE_BYTES + 64);
        defer std.testing.allocator.free(overlong);
        @memset(overlong, 'a');
        const tail = "\n{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"ping\"}\n";
        @memcpy(overlong[overlong.len - tail.len ..], tail);

        var reader: std.Io.Reader = .fixed(overlong);
        out.clearRetainingCapacity();
        try mcp.runStream(&reader, &out.writer);

        const written = out.written();
        try std.testing.expect(written.len > 0 and written[written.len - 1] == '\n');
        var it = std.mem.splitScalar(u8, written[0 .. written.len - 1], '\n');

        const line0 = it.next().?;
        try std.testing.expect(std.mem.findScalar(u8, line0, '\r') == null);
        var p0 = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, line0, .{});
        defer p0.deinit();
        try std.testing.expect(p0.value.object.get("id").? == .null);
        try std.testing.expectEqual(@as(i64, -32700), p0.value.object.get("error").?.object.get("code").?.integer);
        try std.testing.expectEqualStrings("Line too long", p0.value.object.get("error").?.object.get("message").?.string);

        const line1 = it.next().?;
        try std.testing.expect(std.mem.findScalar(u8, line1, '\r') == null);
        var p1 = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, line1, .{});
        defer p1.deinit();
        try std.testing.expectEqual(@as(i64, 99), p1.value.object.get("id").?.integer);
        try std.testing.expect(p1.value.object.get("result").? == .object);
        try std.testing.expect(it.next() == null);
    }
    {
        const stream_input =
            "\r\n   \t  \r\n" ++
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\r\n" ++
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"missing\"}}\r\n" ++
            "{not valid json}\n" ++
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"ping\"}"; // no trailing newline
        var reader: std.Io.Reader = .fixed(stream_input);
        out.clearRetainingCapacity();
        try mcp.runStream(&reader, &out.writer);

        const written = out.written();
        try std.testing.expect(written.len > 0 and written[written.len - 1] == '\n');
        var idx: usize = 0;
        var it = std.mem.splitScalar(u8, written[0 .. written.len - 1], '\n');
        while (it.next()) |line| : (idx += 1) {
            try std.testing.expect(std.mem.findScalar(u8, line, '\r') == null);
            var p = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, line, .{});
            defer p.deinit();
            const obj = p.value.object;
            try std.testing.expectEqualStrings("2.0", obj.get("jsonrpc").?.string);
            switch (idx) {
                0 => {
                    try std.testing.expectEqual(@as(i64, 1), obj.get("id").?.integer);
                    try std.testing.expect(obj.get("result").? == .object);
                },
                1 => {
                    try std.testing.expectEqual(@as(i64, 2), obj.get("id").?.integer);
                    try std.testing.expectEqual(@as(i64, -32602), obj.get("error").?.object.get("code").?.integer);
                },
                2 => {
                    try std.testing.expect(obj.get("id").? == .null);
                    try std.testing.expectEqual(@as(i64, -32700), obj.get("error").?.object.get("code").?.integer);
                },
                3 => {
                    try std.testing.expectEqual(@as(i64, 4), obj.get("id").?.integer);
                    try std.testing.expect(obj.get("result").? == .object);
                },
                else => return error.TestUnexpectedResult,
            }
        }
        try std.testing.expectEqual(@as(usize, 4), idx);
    }
}

test "McpServer initialize instructions omission, escaping, and UTF-8 sanitization" {
    const Dummy = struct {
        fn handle(_: *anyopaque, _: []const u8, _: *std.Io.Writer) anyerror!void {}
    };
    var dummy: u8 = 0;
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    // 1. Default null instructions -> key omitted from initialize result.
    {
        var mcp = McpServer.init(std.testing.allocator, .{
            .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Dummy.handle } },
        });
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}", &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expect(res.get("instructions") == null);
    }

    // 2. Non-null instructions with quotes, backslashes, newlines, tabs, control chars, and UTF-8.
    {
        const instr = "Call \"kiln_snapshot\" before acting.\nUse \\\\ paths\r\tctl:\x00\x1f 🍞";
        var mcp = McpServer.init(std.testing.allocator, .{
            .instructions = instr,
            .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Dummy.handle } },
        });
        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"initialize\",\"params\":{}}", &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expectEqualStrings(instr, res.get("instructions").?.string);
    }

    // 3. Explicit empty string instructions is preserved (non-null).
    {
        var mcp = McpServer.init(std.testing.allocator, .{
            .instructions = "",
            .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Dummy.handle } },
        });
        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"initialize\",\"params\":{}}", &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expectEqualStrings("", res.get("instructions").?.string);
    }

    // 4. Ill-formed UTF-8 bytes in instructions are sanitized so output stays strictly valid JSON.
    {
        var mcp = McpServer.init(std.testing.allocator, .{
            .instructions = "bad:\xff\xfe\"ok\n",
            .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Dummy.handle } },
        });
        out.clearRetainingCapacity();
        try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"initialize\",\"params\":{}}", &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        const got = res.get("instructions").?.string;
        try std.testing.expect(std.unicode.utf8ValidateSlice(got));
        try std.testing.expectEqualStrings("bad:\u{FFFD}\u{FFFD}\"ok\n", got);
    }
}

test "McpServer detects top-level ok:false without false positives and preserves structured CustomTool errors" {
    const Backend = struct {
        response: []const u8 = "{\"ok\":true}",
        fn handle(raw: *anyopaque, _: []const u8, w: *std.Io.Writer) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            try w.writeAll(self.response);
            try w.writeByte('\n');
        }
        fn customRefusal(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":false,\"error\":\"action_refused\",\"detail\":\"locked\"}\n");
        }
        fn customReorderedEscaped(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("  { \"error\": \"policy_gate\", \"\\u006fk\" : false } \r\n");
        }
        fn customFalsePositiveString(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":true,\"note\":\"contains \\\"ok\\\":false inside string\"}\n");
        }
        fn customNestedOkFalse(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"note\":\"contains \\\"ok\\\":false\",\"nested\":{\"ok\":false}}\n");
        }
        fn customNonBoolOk(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":\"false\"}\n");
        }
        fn customTrailingGarbage(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":false} trailing\n");
        }
        fn customOkFalseBadUtf8(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":false,\"raw\":\"bad:\xff\"}\n");
        }
        fn customOkFalseNestedDup(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":false,\"snapshot\":{\"k\":1,\"k\":2}}\n");
        }
        fn customStructuredZigError(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"error\":\"policy_blocked\",\"code\":403}\n");
            return error.ActionRefused;
        }
        fn customPartialDomainError(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"partial\":");
            return error.ActionRefused;
        }
        fn customOomPartial(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"partial\":");
            return error.OutOfMemory;
        }
    };

    var backend = Backend{};
    const custom_tools = [_]CustomTool{
        .{ .name = "t_refusal", .description = "refusal", .handler = Backend.customRefusal },
        .{ .name = "t_reordered", .description = "reordered", .handler = Backend.customReorderedEscaped },
        .{ .name = "t_fp_str", .description = "fp str", .handler = Backend.customFalsePositiveString },
        .{ .name = "t_nested", .description = "nested", .handler = Backend.customNestedOkFalse },
        .{ .name = "t_nonbool", .description = "nonbool", .handler = Backend.customNonBoolOk },
        .{ .name = "t_trailing", .description = "trailing", .handler = Backend.customTrailingGarbage },
        .{ .name = "t_bad_utf8_err", .description = "bad utf8 err", .handler = Backend.customOkFalseBadUtf8 },
        .{ .name = "t_nested_dup_err", .description = "nested dup err", .handler = Backend.customOkFalseNestedDup },
        .{ .name = "t_zig_struct", .description = "zig struct", .handler = Backend.customStructuredZigError },
        .{ .name = "t_partial_domain", .description = "partial domain", .handler = Backend.customPartialDomainError },
        .{ .name = "t_oom_partial", .description = "oom partial", .handler = Backend.customOomPartial },
    };
    var mcp = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &backend, .handle = Backend.handle } },
        .custom_tools = &custom_tools,
    });

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    const CustomCase = struct {
        tool: []const u8,
        expected_is_error: bool,
        expected_text: []const u8,
    };
    const cases = [_]CustomCase{
        .{
            .tool = "t_refusal",
            .expected_is_error = true,
            .expected_text = "{\"ok\":false,\"error\":\"action_refused\",\"detail\":\"locked\"}",
        },
        .{
            .tool = "t_reordered",
            .expected_is_error = true,
            .expected_text = "  { \"error\": \"policy_gate\", \"\\u006fk\" : false } ",
        },
        .{
            .tool = "t_fp_str",
            .expected_is_error = false,
            .expected_text = "{\"ok\":true,\"note\":\"contains \\\"ok\\\":false inside string\"}",
        },
        .{
            .tool = "t_nested",
            .expected_is_error = false,
            .expected_text = "{\"note\":\"contains \\\"ok\\\":false\",\"nested\":{\"ok\":false}}",
        },
        .{
            .tool = "t_nonbool",
            .expected_is_error = false,
            .expected_text = "{\"ok\":\"false\"}",
        },
        .{
            .tool = "t_trailing",
            .expected_is_error = true,
            .expected_text = "{\"ok\":false} trailing",
        },
        .{
            .tool = "t_bad_utf8_err",
            .expected_is_error = true,
            .expected_text = "{\"ok\":false,\"raw\":\"bad:\u{FFFD}\"}",
        },
        .{
            .tool = "t_nested_dup_err",
            .expected_is_error = true,
            .expected_text = "{\"ok\":false,\"snapshot\":{\"k\":1,\"k\":2}}",
        },
        .{
            .tool = "t_zig_struct",
            .expected_is_error = true,
            .expected_text = "{\"error\":\"policy_blocked\",\"code\":403}",
        },
        .{
            .tool = "t_partial_domain",
            .expected_is_error = true,
            .expected_text = "ActionRefused",
        },
        .{
            .tool = "t_oom_partial",
            .expected_is_error = true,
            .expected_text = "OutOfMemory",
        },
    };

    for (cases, 0..) |tc, idx| {
        out.clearRetainingCapacity();
        var req_buf: [256]u8 = undefined;
        const req = try std.fmt.bufPrint(
            &req_buf,
            "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"tools/call\",\"params\":{{\"name\":\"{s}\",\"arguments\":{{}}}}}}",
            .{ idx + 1, tc.tool },
        );
        try mcp.processLine(req, &out.writer);
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expectEqual(tc.expected_is_error, res.get("isError").?.bool);
        try std.testing.expectEqualStrings(tc.expected_text, res.get("content").?.array.items[0].object.get("text").?.string);
    }

    // Built-in kiln_snapshot must also avoid false positives when a node label contains `"ok":false`.
    backend.response = "{\"ok\":true,\"nodes\":[{\"label\":\"contains \\\"ok\\\":false\"}]}";
    out.clearRetainingCapacity();
    try mcp.processLine(
        "{\"jsonrpc\":\"2.0\",\"id\":100,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{}}}",
        &out.writer,
    );
    {
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expect(!res.get("isError").?.bool);
    }

    // Built-in kiln_snapshot with whitespace around `"ok" : false` must set isError: true.
    backend.response = "{ \"error\": \"denied\", \"ok\" : false }";
    out.clearRetainingCapacity();
    try mcp.processLine(
        "{\"jsonrpc\":\"2.0\",\"id\":101,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{}}}",
        &out.writer,
    );
    {
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expect(res.get("isError").?.bool);
    }

    // Built-in kiln_act failure with ill-formed UTF-8 in a later snapshot field must still fail closed (isError: true).
    backend.response = "{\"ok\":false,\"error\":\"action_refused\",\"snapshot\":{\"label\":\"bad:\xff\"}}";
    out.clearRetainingCapacity();
    try mcp.processLine(
        "{\"jsonrpc\":\"2.0\",\"id\":102,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_act\",\"arguments\":{\"action\":\"test\"}}}",
        &out.writer,
    );
    {
        var parsed = try parseTestJsonRpcLine(out.written());
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        try std.testing.expect(res.get("isError").?.bool);
    }

    // In-process backend returning consumer-defined `error.InvalidConfig` must yield isError:true, not abort runStream.
    {
        const ErrBackend = struct {
            fn handle(_: *anyopaque, _: []const u8, _: *std.Io.Writer) anyerror!void {
                return error.InvalidConfig;
            }
        };
        var eb: u8 = 0;
        var err_mcp = McpServer.init(std.testing.allocator, .{
            .transport = .{ .in_process = .{ .ctx = &eb, .handle = ErrBackend.handle } },
        });
        out.clearRetainingCapacity();
        var reader: std.Io.Reader = .fixed(
            "{\"jsonrpc\":\"2.0\",\"id\":201,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{}}}\n" ++
                "{\"jsonrpc\":\"2.0\",\"id\":202,\"method\":\"ping\"}\n",
        );
        try err_mcp.runStream(&reader, &out.writer);
        var it = std.mem.splitScalar(u8, out.written()[0 .. out.written().len - 1], '\n');
        var p0 = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, it.next().?, .{});
        defer p0.deinit();
        const r0 = p0.value.object.get("result").?.object;
        try std.testing.expect(r0.get("isError").?.bool);
        try std.testing.expectEqualStrings("InvalidConfig", r0.get("content").?.array.items[0].object.get("text").?.string);
        var p1 = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, it.next().?, .{});
        defer p1.deinit();
        try std.testing.expectEqual(@as(i64, 202), p1.value.object.get("id").?.integer);
        try std.testing.expect(it.next() == null);
    }
}

test "McpServer configurable max_line_bytes validation, enforcement, and >256 KiB unix_socket round-trip" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const Dummy = struct {
        fn handle(_: *anyopaque, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":true}\n");
        }
    };
    var dummy: u8 = 0;

    // 1. Invalid max_line_bytes configs fail fast with error.InvalidConfig.
    inline for (.{ 0, HARD_MAX_LINE_BYTES + 1, std.math.maxInt(usize) }) |bad_lim| {
        var bad = McpServer.init(alloc, .{
            .max_line_bytes = bad_lim,
            .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Dummy.handle } },
        });
        var out: std.Io.Writer.Allocating = .init(alloc);
        defer out.deinit();
        try std.testing.expectError(error.InvalidConfig, bad.processLine("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}", &out.writer));
        var reader: std.Io.Reader = .fixed("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n");
        try std.testing.expectError(error.InvalidConfig, bad.runStream(&reader, &out.writer));
    }
    {
        var bad_us = McpServer.init(alloc, .{
            .transport = .{ .unix_socket = .{ .socket_path = "/tmp/unused.sock", .max_line_bytes = 0 } },
        });
        var out: std.Io.Writer.Allocating = .init(alloc);
        defer out.deinit();
        try std.testing.expectError(error.InvalidConfig, bad_us.processLine("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}", &out.writer));
    }

    // 2. Custom small max_line_bytes enforces LF and CRLF boundaries in both processLine and runStream.
    {
        const exact_ping = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}";
        var mcp = McpServer.init(alloc, .{
            .max_line_bytes = exact_ping.len,
            .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Dummy.handle } },
        });
        var out: std.Io.Writer.Allocating = .init(alloc);
        defer out.deinit();

        // Exact max_line_bytes passes with LF, CRLF, and EOF without newline; max_line_bytes + 1 fails with LF and CRLF.
        const over_one = exact_ping ++ " ";
        try mcp.processLine(over_one, &out.writer);
        var p = try parseTestJsonRpcLine(out.written());
        defer p.deinit();
        try std.testing.expectEqual(@as(i64, -32700), p.value.object.get("error").?.object.get("code").?.integer);
        try std.testing.expectEqualStrings("Line too long", p.value.object.get("error").?.object.get("message").?.string);

        out.clearRetainingCapacity();
        var reader: std.Io.Reader = .fixed(
            exact_ping ++ "\n" ++
                exact_ping ++ "\r\n" ++
                over_one ++ "\n" ++
                over_one ++ "\r\n" ++
                exact_ping,
        );
        try mcp.runStream(&reader, &out.writer);
        var it = std.mem.splitScalar(u8, out.written()[0 .. out.written().len - 1], '\n');
        inline for (.{ true, true, false, false, true }) |expect_ok| {
            var pi = try std.json.parseFromSlice(std.json.Value, alloc, it.next().?, .{});
            defer pi.deinit();
            if (expect_ok) {
                try std.testing.expect(pi.value.object.get("result") != null);
            } else {
                try std.testing.expectEqual(@as(i64, -32700), pi.value.object.get("error").?.object.get("code").?.integer);
            }
        }
        try std.testing.expect(it.next() == null);
    }

    // 3. End-to-end >256 KiB (350 KiB) request & response across LiveSocketServer + McpServer.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_abs);

    var srv = try socket_mod.LiveSocketServer.init(alloc, .{
        .app_name = "mcpbig",
        .dir_override = dir_abs,
        .max_line_bytes = 512 * 1024,
    });
    defer srv.deinit();

    var idle = McpServer.init(alloc, .{ .transport = .{ .unix_socket = .{ .socket_path = srv.path(), .timeout_ms = 10 } } });
    const idle_response = try idle.dispatchSocketCommand("{\"op\":\"snapshot\"}");
    defer alloc.free(idle_response);
    const idle_payload = try std.json.parseFromSlice(std.json.Value, alloc, idle_response, .{});
    defer idle_payload.deinit();
    try std.testing.expectEqualStrings("host_unresponsive", idle_payload.value.object.get("error").?.string);
    try std.testing.expectEqualStrings(srv.path(), idle_payload.value.object.get("socket_path").?.string);

    const BigBackend = struct {
        blob: [350 * 1024]u8 = @splat('S'),
        fn handle(self: *@This(), _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":true,\"blob\":\"");
            try w.writeAll(&self.blob);
            try w.writeAll("\"}\n");
        }
    };
    var big_backend = BigBackend{};

    // Build a >256 KiB JSON-RPC tools/call request (with a 300 KiB extra argument field).
    const pad_arg = try alloc.alloc(u8, 300 * 1024);
    defer alloc.free(pad_arg);
    @memset(pad_arg, 'A');
    const big_rpc_req = try std.fmt.allocPrint(
        alloc,
        "{{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{{\"name\":\"kiln_snapshot\",\"arguments\":{{\"png\":\"{s}\"}}}}}}\n",
        .{pad_arg},
    );
    defer alloc.free(big_rpc_req);
    try std.testing.expect(big_rpc_req.len > 256 * 1024);

    const McpJob = struct {
        sock_path: []const u8,
        input: []const u8,
        server_max_line: usize,
        socket_max_line: ?usize = null,
        output: ?[]u8 = null,
        err: ?anyerror = null,
        done: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            defer self.done.store(true, .release);
            var mcp = McpServer.init(std.testing.allocator, .{
                .max_line_bytes = self.server_max_line,
                .transport = .{ .unix_socket = .{
                    .socket_path = self.sock_path,
                    .timeout_ms = 5_000,
                    .max_line_bytes = self.socket_max_line,
                } },
            });
            var reader: std.Io.Reader = .fixed(self.input);
            var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
            defer out.deinit();
            mcp.runStream(&reader, &out.writer) catch |e| {
                self.err = e;
                return;
            };
            self.output = out.toOwnedSlice() catch |e| {
                self.err = e;
                return;
            };
        }
    };

    // 3a. Succeeds end-to-end when McpServer max_line_bytes = 512 KiB (inherited by unix_socket transport).
    {
        var job = McpJob{
            .sock_path = srv.path(),
            .input = big_rpc_req,
            .server_max_line = 512 * 1024,
        };
        var thr = try std.Thread.spawn(.{}, McpJob.run, .{&job});
        var spins: usize = 0;
        while (!job.done.load(.acquire) and spins < 1000) : (spins += 1) {
            _ = srv.pollOnceWithHandler(&big_backend, BigBackend.handle);
            if (!job.done.load(.acquire)) {
                var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
                _ = std.c.poll(&pfd, 1, 2);
            }
        }
        thr.join();
        try std.testing.expect(job.err == null);
        const resp_line = job.output.?;
        defer alloc.free(resp_line);

        var rpc = try parseTestJsonRpcLine(resp_line);
        defer rpc.deinit();
        try std.testing.expectEqual(@as(i64, 7), rpc.value.object.get("id").?.integer);
        const res = rpc.value.object.get("result").?.object;
        try std.testing.expect(!res.get("isError").?.bool);
        const payload_str = res.get("content").?.array.items[0].object.get("text").?.string;
        try std.testing.expect(payload_str.len > 350 * 1024);
        var payload = try std.json.parseFromSlice(std.json.Value, alloc, payload_str, .{});
        defer payload.deinit();
        try std.testing.expect(payload.value.object.get("ok").?.bool);
        try std.testing.expectEqual(@as(usize, 350 * 1024), payload.value.object.get("blob").?.string.len);
    }

    // 3b. Transport-level max_line_bytes override rejects oversized socket response with isError:true ("ResponseTooLong").
    {
        var job = McpJob{
            .sock_path = srv.path(),
            .input = "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{}}}\n",
            .server_max_line = 512 * 1024,
            .socket_max_line = 128 * 1024,
        };
        var thr = try std.Thread.spawn(.{}, McpJob.run, .{&job});
        var spins: usize = 0;
        while (!job.done.load(.acquire) and spins < 1000) : (spins += 1) {
            _ = srv.pollOnceWithHandler(&big_backend, BigBackend.handle);
            if (!job.done.load(.acquire)) {
                var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
                _ = std.c.poll(&pfd, 1, 2);
            }
        }
        thr.join();
        try std.testing.expect(job.err == null);
        const resp_line = job.output.?;
        defer alloc.free(resp_line);

        var rpc = try parseTestJsonRpcLine(resp_line);
        defer rpc.deinit();
        try std.testing.expectEqual(@as(i64, 8), rpc.value.object.get("id").?.integer);
        const res = rpc.value.object.get("result").?.object;
        try std.testing.expect(res.get("isError").?.bool);
        try std.testing.expectEqualStrings("ResponseTooLong", res.get("content").?.array.items[0].object.get("text").?.string);
    }
}

test "McpServer exposes kiln_query/wait/assert and optional inline image/png content" {
    const clay = kiln.layout.clay;
    const semantics = kiln.layout.semantics;
    const CpuDriver = kiln.headless.cpu_driver.CpuDriver;
    const App = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
            const btn = clay.id("nav.save");
            clay.openElement(.{ .id = clay.id("root"), .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() } } });
            clay.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay.sizingFixed(80), .height = clay.sizingFixed(24) } } });
            sem.annotate(btn, .{ .id = "nav.save", .role = .button, .label = "Save", .actions = .{ .click = true } });
            clay.closeElement();
            clay.closeElement();
        }
        fn handle(raw: *anyopaque, line: []const u8, w: *std.Io.Writer) anyerror!void {
            const d: *CpuDriver = @ptrCast(@alignCast(raw));
            try d.handleCommandJson(line, w);
        }
    };
    var dummy: u8 = 0;
    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 160, .height = 80 }, null, .{
        .ctx = &dummy,
        .update = App.update,
        .layout = App.layout,
    });
    defer drv.deinit();
    var mcp = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &drv, .handle = App.handle } },
        .max_line_bytes = 64 * 1024,
    });
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_query\",\"arguments\":{\"role\":\"button\",\"text\":\"Save\"}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "nav.save") != null);

    out.clearRetainingCapacity();
    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_wait\",\"arguments\":{\"until\":\"exists\",\"target\":\"Save\"}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\\\"ok\\\":true") != null);

    out.clearRetainingCapacity();
    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_assert\",\"arguments\":{\"target\":\"Save\",\"role\":\"button\"}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "\\\"ok\\\":true") != null);

    out.clearRetainingCapacity();
    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_query\",\"arguments\":{\"unknown\":true}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "Invalid tool arguments") != null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_abs);
    const rgba = [_]u8{ 9, 8, 7, 255 };
    const png = try kiln.headless.png.encodePng(std.testing.allocator, 1, 1, &rgba);
    defer std.testing.allocator.free(png);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "shot.png", .data = png });

    const Snap = struct {
        fn handle(_: *anyopaque, line: []const u8, w: *std.Io.Writer) anyerror!void {
            const path = if (std.mem.find(u8, line, "../escape.png") != null) "../escape.png" else "shot.png";
            try w.print("{{\"ok\":true,\"png\":\"{s}\"}}\n", .{path});
        }
    };
    var mcp_img = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Snap.handle } },
        .capture_dir = dir_abs,
        .max_line_bytes = 64 * 1024,
    });
    out.clearRetainingCapacity();
    try mcp_img.processLine("{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{\"png\":\"shot.png\", \"inline_image\" : true}}}", &out.writer);
    var parsed_img = try parseTestJsonRpcLine(out.written());
    defer parsed_img.deinit();
    const img_res = parsed_img.value.object.get("result").?.object;
    try std.testing.expect(!img_res.get("isError").?.bool);
    const img_content = img_res.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), img_content.len);
    try std.testing.expectEqualStrings("image", img_content[1].object.get("type").?.string);
    try std.testing.expectEqualStrings("image/png", img_content[1].object.get("mimeType").?.string);
    const b64 = img_content[1].object.get("data").?.string;
    const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(b64);
    const dec_buf = try std.testing.allocator.alloc(u8, dec_len);
    defer std.testing.allocator.free(dec_buf);
    try std.base64.standard.Decoder.decode(dec_buf, b64);
    try std.testing.expectEqualSlices(u8, png, dec_buf);

    // Leaf symlink inside capture_dir must be rejected without leaking target bytes.
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "secret.txt", .data = "TOP-SECRET-DATA" });
    try tmp.dir.symLink(std.testing.io, "secret.txt", "link.png", .{});
    const LinkSnap = struct {
        fn handle(_: *anyopaque, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":true,\"png\":\"link.png\"}\n");
        }
    };
    var mcp_link = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &dummy, .handle = LinkSnap.handle } },
        .capture_dir = dir_abs,
        .max_line_bytes = 64 * 1024,
    });
    out.clearRetainingCapacity();
    try mcp_link.processLine("{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{\"png\":\"link.png\",\"inline_image\":true}}}", &out.writer);
    var parsed_link = try parseTestJsonRpcLine(out.written());
    defer parsed_link.deinit();
    try std.testing.expect(parsed_link.value.object.get("result").?.object.get("isError").?.bool);
    try std.testing.expect(std.mem.find(u8, out.written(), "TOP-SECRET-DATA") == null);

    // Literal "inline_image" inside non-snapshot tool values must never be stripped or corrupted.
    const act_cmd = try buildKilnOpCommand(std.testing.allocator, .act, "{\"action\":\"text\",\"target\":\"f\",\"text\":\"inline_image\",\"args\":[\"mode\",\"inline_image\"]}");
    defer std.testing.allocator.free(act_cmd.cmd);
    try std.testing.expect(!act_cmd.inline_image);
    try std.testing.expect(std.mem.find(u8, act_cmd.cmd, "\"text\":\"inline_image\"") != null);
    try std.testing.expect(std.mem.find(u8, act_cmd.cmd, "[\"mode\",\"inline_image\"]") != null);

    // kiln_query accepts include_hidden:true.
    out.clearRetainingCapacity();
    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_query\",\"arguments\":{\"include_hidden\":true}}}", &out.writer);
    var parsed_q = try parseTestJsonRpcLine(out.written());
    defer parsed_q.deinit();
    try std.testing.expect(!parsed_q.value.object.get("result").?.object.get("isError").?.bool);

    out.clearRetainingCapacity();
    try mcp_img.processLine("{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_snapshot\",\"arguments\":{\"png\":\"../escape.png\",\"inline_image\":true}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "UnsafeOutputPath") != null or std.mem.find(u8, out.written(), "\"isError\":true") != null);
}

test "McpServer exposes kiln_explain and kiln_verify_paint" {
    const clay = kiln.layout.clay;
    const semantics = kiln.layout.semantics;
    const CpuDriver = kiln.headless.cpu_driver.CpuDriver;
    const App = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
            const btn = clay.id("nav.save");
            clay.openElement(.{ .id = clay.id("root"), .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() } } });
            clay.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay.sizingFixed(80), .height = clay.sizingFixed(24) } } });
            sem.annotate(btn, .{ .id = "nav.save", .role = .button, .label = "Save", .actions = .{ .click = true } });
            clay.closeElement();
            clay.closeElement();
        }
        fn handle(raw: *anyopaque, line: []const u8, w: *std.Io.Writer) anyerror!void {
            const d: *CpuDriver = @ptrCast(@alignCast(raw));
            try d.handleCommandJson(line, w);
        }
    };
    var dummy: u8 = 0;
    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 160, .height = 80 }, null, .{
        .ctx = &dummy,
        .update = App.update,
        .layout = App.layout,
    });
    defer drv.deinit();
    var mcp = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &drv, .handle = App.handle } },
        .max_line_bytes = 64 * 1024,
    });
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();

    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "kiln_explain") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "kiln_verify_paint") != null);

    out.clearRetainingCapacity();
    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_explain\",\"arguments\":{\"x\":10,\"y\":4}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "explain_unsupported") != null);

    out.clearRetainingCapacity();
    try mcp.processLine("{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_verify_paint\",\"arguments\":{}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "verify_paint_unsupported") != null);

    // Capability gates hide unsupported GPU built-ins from tools/list and reject calls.
    var mcp_cpu = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &drv, .handle = App.handle } },
        .max_line_bytes = 64 * 1024,
        .capabilities = .{ .export_frame = false, .explain = false, .verify_paint = false },
    });
    out.clearRetainingCapacity();
    try mcp_cpu.processLine("{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/list\"}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "kiln_export_frame") == null);
    try std.testing.expect(std.mem.find(u8, out.written(), "kiln_explain") == null);
    try std.testing.expect(std.mem.find(u8, out.written(), "kiln_verify_paint") == null);
    out.clearRetainingCapacity();
    try mcp_cpu.processLine("{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"kiln_explain\",\"arguments\":{\"x\":1,\"y\":1}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "Unknown tool") != null);

    // kiln_verify_paint forwards valid threshold args and rejects out-of-range thresholds.
    const vp_cmd = try buildKilnOpCommand(std.testing.allocator, .verify_paint, "{\"min_contrast\":3.5,\"min_body_contrast\":4.5,\"max_clipped\":0.2}");
    defer std.testing.allocator.free(vp_cmd.cmd);
    try std.testing.expect(std.mem.find(u8, vp_cmd.cmd, "\"min_body_contrast\":4.5") != null);
    try std.testing.expectError(error.InvalidArguments, buildKilnOpCommand(std.testing.allocator, .verify_paint, "{\"min_contrast\":0.5}"));
    try std.testing.expectError(error.InvalidArguments, buildKilnOpCommand(std.testing.allocator, .verify_paint, "{\"max_clipped\":1.5}"));
}

test "McpServer rich CustomTool inline PNG and exact preflight line-size check" {
    const rgba = [_]u8{ 0x11, 0x22, 0x33, 0xff };
    const png = try kiln.headless.png.encodePng(std.testing.allocator, 1, 1, &rgba);
    defer std.testing.allocator.free(png);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sheet.png", .data = png });
    const dir_abs = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_abs);

    const Handlers = struct {
        fn nop(_: *anyopaque, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":true}\n");
        }
        fn bytesTool(raw: ?*anyopaque, _: std.mem.Allocator, _: []const u8, out: *CustomToolOutput) anyerror!void {
            const img: *const []const u8 = @ptrCast(@alignCast(raw.?));
            try out.text.writeAll("{\"ok\":true,\"note\":\"a\\\"b\\nc\\x01\"}");
            try out.attachPngBytes(img.*);
        }
        fn badBytesTool(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, out: *CustomToolOutput) anyerror!void {
            try out.text.writeAll("{\"ok\":true}");
            try out.attachPngBytes("not-a-png-file");
        }
        fn pathTool(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, out: *CustomToolOutput) anyerror!void {
            try out.text.writeAll("{\"ok\":true,\"out_path\":\"sheet.png\"}");
            try out.attachCapturePng("sheet.png");
        }
        fn gracefulTool(raw: ?*anyopaque, _: std.mem.Allocator, _: []const u8, out: *CustomToolOutput) anyerror!void {
            const img: *const []const u8 = @ptrCast(@alignCast(raw.?));
            const base_text = "{\"ok\":true,\"note\":\"a\\\"b\\nc\\x01\"}";
            if (try out.tryAttachPngBytes(base_text, img.*)) {
                try out.text.writeAll(base_text);
            } else {
                try out.text.writeAll("{\"ok\":true,\"inline_image_error\":\"inline_image_too_large\"}");
            }
        }
    };
    var dummy: u8 = 0;
    const png_slice: []const u8 = png;
    const custom_tools = [_]CustomTool{
        .{ .name = "render_bytes", .description = "Return PNG bytes", .ctx = @ptrCast(@constCast(&png_slice)), .rich_handler = Handlers.bytesTool },
        .{ .name = "render_bad", .description = "Return bad PNG", .rich_handler = Handlers.badBytesTool },
        .{ .name = "render_path", .description = "Return jailed PNG", .rich_handler = Handlers.pathTool },
        .{ .name = "render_graceful", .description = "Degrade when PNG exceeds line budget", .ctx = @ptrCast(@constCast(&png_slice)), .rich_handler = Handlers.gracefulTool },
    };

    const long_id = "\"request-id-with-extra-length-0123456789abcdef0123456789abcdef\"";
    const payload = "{\"ok\":true,\"note\":\"a\\\"b\\nc\\x01\"}";
    const exact_len = inlineImageResponseLineLen(long_id, payload, png.len);

    // Exact-fit limit succeeds and actual serialized line (minus '\n') equals exact_len.
    var mcp_fit = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Handlers.nop } },
        .custom_tools = &custom_tools,
        .capture_dir = dir_abs,
        .max_line_bytes = exact_len,
    });
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const req = try std.fmt.allocPrint(std.testing.allocator, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"method\":\"tools/call\",\"params\":{{\"name\":\"render_bytes\",\"arguments\":{{}}}}}}", .{long_id});
    defer std.testing.allocator.free(req);
    try mcp_fit.processLine(req, &out.writer);
    try std.testing.expectEqual(exact_len + 1, out.written().len);
    var parsed = try parseTestJsonRpcLine(out.written());
    defer parsed.deinit();
    const content = parsed.value.object.get("result").?.object.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), content.len);
    try std.testing.expectEqualStrings("image/png", content[1].object.get("mimeType").?.string);

    // One byte tighter must fail closed with inline_image_too_large instead of overflowing.
    var mcp_tight = McpServer.init(std.testing.allocator, .{
        .transport = .{ .in_process = .{ .ctx = &dummy, .handle = Handlers.nop } },
        .custom_tools = &custom_tools,
        .capture_dir = dir_abs,
        .max_line_bytes = exact_len - 1,
    });
    out.clearRetainingCapacity();
    try mcp_tight.processLine(req, &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "inline_image_too_large") != null);

    // Invalid PNG bytes fail closed; jailed capture_rel_path succeeds.
    out.clearRetainingCapacity();
    try mcp_fit.processLine("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"render_bad\",\"arguments\":{}}}", &out.writer);
    try std.testing.expect(std.mem.find(u8, out.written(), "InvalidPngSignature") != null);

    out.clearRetainingCapacity();
    try mcp_fit.processLine("{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"render_path\",\"arguments\":{}}}", &out.writer);
    var parsed_path = try parseTestJsonRpcLine(out.written());
    defer parsed_path.deinit();
    try std.testing.expect(!parsed_path.value.object.get("result").?.object.get("isError").?.bool);
    try std.testing.expectEqual(@as(usize, 2), parsed_path.value.object.get("result").?.object.get("content").?.array.items.len);

    // tryAttachPngBytes succeeds at exact_len and degrades gracefully (ok:true text only) at exact_len - 1.
    const graceful_req = try std.fmt.allocPrint(std.testing.allocator, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"method\":\"tools/call\",\"params\":{{\"name\":\"render_graceful\",\"arguments\":{{}}}}}}", .{long_id});
    defer std.testing.allocator.free(graceful_req);
    out.clearRetainingCapacity();
    try mcp_fit.processLine(graceful_req, &out.writer);
    var parsed_g_fit = try parseTestJsonRpcLine(out.written());
    defer parsed_g_fit.deinit();
    try std.testing.expect(!parsed_g_fit.value.object.get("result").?.object.get("isError").?.bool);
    try std.testing.expectEqual(@as(usize, 2), parsed_g_fit.value.object.get("result").?.object.get("content").?.array.items.len);

    out.clearRetainingCapacity();
    try mcp_tight.processLine(graceful_req, &out.writer);
    var parsed_g_tight = try parseTestJsonRpcLine(out.written());
    defer parsed_g_tight.deinit();
    const tight_res = parsed_g_tight.value.object.get("result").?.object;
    try std.testing.expect(!tight_res.get("isError").?.bool);
    const tight_content = tight_res.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), tight_content.len);
    try std.testing.expect(std.mem.find(u8, tight_content[0].object.get("text").?.string, "\"inline_image_error\":\"inline_image_too_large\"") != null);
}
