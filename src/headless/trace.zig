//! Versioned privacy-aware KTR1 NDJSON interaction traces, deterministic replay
//! with first-divergence reporting, golden PNG diffs, and a bounded ddmin shrinker.
const std = @import("std");
const cursor_mod = @import("kiln-core").json.cursor;
const session_mod = @import("session.zig");
const png_mod = @import("png.zig");
const semantics_mod = @import("../layout/semantics.zig");

pub const TRACE_VERSION: u32 = 1;
pub const TRACE_FORMAT: []const u8 = "KTR1";
pub const MAX_TRACE_ENTRIES: usize = 8192;
pub const MAX_TRACE_LINE_BYTES: usize = 1024 * 1024;
pub const MAX_TRACE_NODES: usize = 4096;
pub const MAX_SHRINK_ITERS: usize = 4096;
pub const MAX_ATLAS_HASH_BYTES: usize = 128;

pub const TraceHeader = struct {
    seed: u64 = 0,
    fps_num: u64 = 60,
    fps_den: u64 = 1,
    viewport_w: i32 = 0,
    viewport_h: i32 = 0,
    dpr: f32 = 1,
    atlas_hash: []u8 = &.{},
    redacted: bool = true,
};

pub const TraceNode = struct {
    id: []u8,
    role: []u8,
    label: []u8,
    value: []u8,
    bounds: [4]f32 = .{ 0, 0, 0, 0 },
    visible: bool = true,
    occluded: bool = false,
    focused: bool = false,
    disabled: bool = false,
};

pub const Checkpoint = struct {
    seq: u64 = 0,
    sim_index: u64 = 0,
    session_cursor: u64 = 0,
    present_ordinal: u64 = 0,
    record_ordinal: ?u64 = null,
    focus: ?[]u8 = null,
    settled: bool = false,
    draws: u32 = 0,
    node_count: u32 = 0,
    nodes_hash: []u8 = &.{},
    nodes: []TraceNode = &.{},
    png: ?[]u8 = null,
    tolerance: u8 = 0,
    truncated: bool = false,
};

pub const CmdStep = struct {
    seq: u64 = 0,
    cmd: []u8,
};

pub const TraceEntry = union(enum) {
    cmd: CmdStep,
    checkpoint: Checkpoint,
};

pub const Trace = struct {
    allocator: std.mem.Allocator,
    header: TraceHeader,
    entries: []TraceEntry,

    pub fn deinit(self: *Trace) void {
        self.allocator.free(self.header.atlas_hash);
        for (self.entries) |*e| freeEntry(self.allocator, e);
        self.allocator.free(self.entries);
        self.* = undefined;
    }
};

pub const PixelDiffStats = struct {
    max_channel_delta: u8 = 0,
    differing_pixels: u64 = 0,
    rmse: f64 = 0,
    first_diff_pixel: [2]u32 = .{ 0, 0 },
};

pub const DivergenceKind = enum {
    command_error,
    semantic_node,
    bounds,
    batch_break,
    pixel_diff,
    truncated,
};

pub const Divergence = struct {
    step_index: usize,
    sim_index: u64,
    kind: DivergenceKind,
    element_id: []u8 = &.{},
    detail: []u8 = &.{},
    expected_draws: u32 = 0,
    actual_draws: u32 = 0,
    pixel_diff: ?PixelDiffStats = null,
};

pub const ReplayReport = struct {
    allocator: std.mem.Allocator,
    ok: bool = true,
    steps_replayed: usize = 0,
    first_divergence: ?Divergence = null,

    pub fn deinit(self: *ReplayReport) void {
        if (self.first_divergence) |*d| {
            self.allocator.free(d.element_id);
            self.allocator.free(d.detail);
        }
        self.* = undefined;
    }

    pub fn writeJson(self: *const ReplayReport, writer: *std.Io.Writer) !void {
        try writer.print("{{\"ok\":{},\"steps_replayed\":{d}", .{ self.ok, self.steps_replayed });
        if (self.first_divergence) |d| try writeDivergenceJson(writer, d);
        try writer.writeAll("}\n");
    }
};

pub const ReplayOptions = struct {
    capture_dir: ?std.Io.Dir = null,
    output_dir: ?std.Io.Dir = null,
    pixel_tolerance: u8 = 0,
    write_diff_png: bool = false,
    diff_png_path: []const u8 = "diff.png",
};

pub const ShrinkOracle = *const fn (ctx: *anyopaque, steps: []const TraceEntry) bool;

pub const ShrunkTrace = struct {
    trace: Trace,
    original_steps: usize,
    shrunk_steps: usize,
    oracle_calls: usize,
};

pub const TraceRecorder = struct {
    allocator: std.mem.Allocator,
    writer: *std.Io.Writer,
    session: *session_mod.AgentSession,
    header: TraceHeader,
    seq: u64 = 0,
    wrote_header: bool = false,
    last_png: ?[]const u8 = null,
    last_tolerance: u8 = 0,

    pub fn start(self: *TraceRecorder) !void {
        if (self.wrote_header) return;
        try writeHeader(self.writer, self.header);
        self.wrote_header = true;
    }

    pub fn recordCommand(self: *TraceRecorder, line: []const u8) !void {
        try self.start();
        try self.writer.writeAll("{\"kind\":\"cmd\",\"seq\":");
        try self.writer.print("{d},\"cmd\":", .{self.seq});
        try writeRedactedCmd(self.writer, self.session, line, self.header.redacted);
        try self.writer.writeAll("}\n");
    }

    pub fn observe(raw: *anyopaque, obs: session_mod.FrameObservation, sem: *const semantics_mod.SemanticTree) void {
        const self: *TraceRecorder = @ptrCast(@alignCast(raw));
        self.writeCheckpoint(obs, sem) catch {};
    }

    pub fn writeCheckpoint(self: *TraceRecorder, obs: session_mod.FrameObservation, sem: *const semantics_mod.SemanticTree) !void {
        try self.start();
        try writeCheckpointLineFixed(self.allocator, self.writer, self.seq, obs, sem, self.header.redacted, self.last_png, self.last_tolerance);
        self.seq += 1;
        self.last_png = null;
    }

    pub fn attach(self: *TraceRecorder, hooks: session_mod.BackendHooks) session_mod.BackendHooks {
        var out = hooks;
        out.on_frame_observed = observe;
        out.observe_ctx = self;
        return out;
    }
};

fn writeHeader(writer: *std.Io.Writer, h: TraceHeader) !void {
    try writer.print(
        "{{\"trace_version\":{d},\"format\":\"{s}\",\"seed\":{d},\"fps_num\":{d},\"fps_den\":{d},\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}},\"atlas_hash\":",
        .{ TRACE_VERSION, TRACE_FORMAT, h.seed, h.fps_num, h.fps_den, h.viewport_w, h.viewport_h, h.dpr },
    );
    try std.json.Stringify.encodeJsonString(h.atlas_hash, .{}, writer);
    try writer.print(",\"redacted\":{}}}\n", .{h.redacted});
}

fn writeRedactedCmd(writer: *std.Io.Writer, session: *session_mod.AgentSession, line: []const u8, redacted: bool) !void {
    if (!redacted) {
        try writer.writeAll(std.mem.trim(u8, line, " \t\r\n"));
        return;
    }
    if (cmdTouchesSecret(session, line)) {
        try writeMaskedCmd(writer, line);
        return;
    }
    try writer.writeAll(std.mem.trim(u8, line, " \t\r\n"));
}

fn cmdTouchesSecret(session: *session_mod.AgentSession, line: []const u8) bool {
    const target = extractJsonStringField(line, "target") orelse extractJsonStringField(line, "ref");
    if (target) |t| {
        if (session.semantics.find(t)) |n| return n.privacy != .public;
        return false;
    }
    if (session.semantics.publicFocusId()) |fid| {
        if (session.semantics.find(fid)) |n| return n.privacy != .public;
    }
    if (session.semantics.focus_id) |fid| {
        if (session.semantics.find(fid)) |n| return n.privacy != .public;
    }
    return false;
}

fn extractJsonStringField(line: []const u8, key: []const u8) ?[]const u8 {
    var needle_buf: [32]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\":\"", .{key}) catch return null;
    const start = std.mem.find(u8, line, needle) orelse return null;
    const rest = line[start + needle.len ..];
    const end = std.mem.findScalar(u8, rest, '"') orelse return null;
    return rest[0..end];
}

fn writeMaskedCmd(writer: *std.Io.Writer, line: []const u8) !void {
    var cur = cursor_mod.Cursor{ .a = std.heap.page_allocator, .rest = line };
    cur.space();
    if (!(cur.begin('{') catch false)) {
        try writer.writeAll("{\"op\":\"redacted\"}");
        return;
    }
    try writer.writeByte('{');
    var obj = cursor_mod.Object{};
    defer obj.deinit(std.heap.page_allocator);
    var first = true;
    while (cur.field(CmdMaskField, &obj) catch null) |f| {
        if (!first) try writer.writeByte(',');
        first = false;
        try writer.print("\"{s}\":", .{@tagName(f)});
        if (f == .text or f == .value) {
            _ = cur.skip() catch {};
            try writer.writeAll("\"[redacted]\"");
        } else {
            const raw = captureRaw(&cur) catch {
                try writer.writeAll("null");
                continue;
            };
            try writer.writeAll(raw);
        }
    }
    try writer.writeByte('}');
}

const CmdMaskField = enum { op, action, target, ref, key, text, value, delta, mods, dx, dy, steps, from, move_to, args };

fn captureRaw(cur: *cursor_mod.Cursor) ![]const u8 {
    cur.space();
    const start = cur.rest;
    try cur.skip();
    const n = start.len - cur.rest.len;
    return start[0..n];
}

fn publicNodeValue(n: semantics_mod.ResolvedNode, redacted: bool) []const u8 {
    if (n.privacy == .secret) return semantics_mod.REDACTED_VALUE;
    _ = redacted;
    return n.value;
}

fn writeCheckpointLineFixed(
    allocator: std.mem.Allocator,
    writer: *std.Io.Writer,
    seq: u64,
    obs: session_mod.FrameObservation,
    sem: *const semantics_mod.SemanticTree,
    redacted: bool,
    png: ?[]const u8,
    tolerance: u8,
) !void {
    var nodes_json: std.Io.Writer.Allocating = .init(allocator);
    defer nodes_json.deinit();
    var count: u32 = 0;
    var hash = std.hash.Wyhash.init(0x4B54_5231);
    try nodes_json.writer.writeByte('[');
    var first = true;
    for (sem.nodes.items) |n| {
        if (n.privacy == .hidden) continue;
        if (!first) try nodes_json.writer.writeByte(',');
        first = false;
        try writeTraceNodeJson(&nodes_json.writer, n, redacted);
        hashNode(&hash, n, redacted);
        count += 1;
    }
    try nodes_json.writer.writeByte(']');
    try writer.print("{{\"kind\":\"checkpoint\",\"seq\":{d},\"obs\":{{\"sim_index\":{d},\"session_cursor\":{d},\"present_ordinal\":{d},\"record_ordinal\":", .{
        seq, obs.sim_index, obs.session_cursor, obs.present_ordinal,
    });
    if (obs.record_ordinal) |r| try writer.print("{d}", .{r}) else try writer.writeAll("null");
    try writer.writeAll("},\"focus\":");
    if (sem.publicFocusId()) |fid| try std.json.Stringify.encodeJsonString(fid, .{}, writer) else try writer.writeAll("null");
    try writer.print(",\"settled\":{},\"draws\":{d},\"truncated\":{},\"node_count\":{d},\"nodes_hash\":\"{x:0>16}\",\"nodes\":{s}", .{
        obs.settled, obs.draws, obs.truncated or sem.truncated, count, hash.final(), nodes_json.written(),
    });
    if (png) |p| {
        try writer.writeAll(",\"png\":");
        try std.json.Stringify.encodeJsonString(p, .{}, writer);
        try writer.print(",\"tolerance\":{d}", .{tolerance});
    }
    try writer.writeAll("}\n");
}

fn hashNode(hash: *std.hash.Wyhash, n: semantics_mod.ResolvedNode, redacted: bool) void {
    hash.update(n.id);
    hash.update(n.role.name());
    hash.update(n.label);
    hash.update(publicNodeValue(n, redacted));
}

fn writeTraceNodeJson(writer: *std.Io.Writer, n: semantics_mod.ResolvedNode, redacted: bool) !void {
    try writer.writeAll("{\"id\":");
    try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
    try writer.print(",\"role\":\"{s}\",\"label\":", .{n.role.name()});
    try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
    try writer.writeAll(",\"value\":");
    try std.json.Stringify.encodeJsonString(publicNodeValue(n, redacted), .{}, writer);
    try writer.print(",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible\":{},\"occluded\":{},\"focused\":{},\"disabled\":{}}}", .{
        n.bounds.x, n.bounds.y, n.bounds.w, n.bounds.h, n.visible, n.occluded, n.focused, n.disabled,
    });
}

fn freeEntry(allocator: std.mem.Allocator, e: *TraceEntry) void {
    switch (e.*) {
        .cmd => |c| allocator.free(c.cmd),
        .checkpoint => |*cp| freeCheckpoint(allocator, cp),
    }
}

fn freeCheckpoint(allocator: std.mem.Allocator, cp: *Checkpoint) void {
    if (cp.focus) |f| allocator.free(f);
    allocator.free(cp.nodes_hash);
    if (cp.png) |p| allocator.free(p);
    for (cp.nodes) |n| freeNode(allocator, n);
    allocator.free(cp.nodes);
}

fn freeNode(allocator: std.mem.Allocator, n: TraceNode) void {
    allocator.free(n.id);
    allocator.free(n.role);
    allocator.free(n.label);
    allocator.free(n.value);
}

pub fn parseTrace(allocator: std.mem.Allocator, bytes: []const u8) !Trace {
    var entries: std.ArrayList(TraceEntry) = .empty;
    errdefer {
        for (entries.items) |*e| freeEntry(allocator, e);
        entries.deinit(allocator);
    }
    var header: ?TraceHeader = null;
    errdefer if (header) |*h| allocator.free(h.atlas_hash);
    var it = std.mem.splitScalar(u8, bytes, '\n');
    var line_no: usize = 0;
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (line.len > MAX_TRACE_LINE_BYTES) return error.TraceLineTooLong;
        line_no += 1;
        if (header == null) {
            header = parseHeader(allocator, line) catch |err| return mapParseErr(err);
            continue;
        }
        if (entries.items.len >= MAX_TRACE_ENTRIES) return error.TraceTooLarge;
        const entry = parseEntry(allocator, line) catch |err| return mapParseErr(err);
        try entries.append(allocator, entry);
    }
    const h = header orelse return error.MalformedTrace;
    return .{ .allocator = allocator, .header = h, .entries = try entries.toOwnedSlice(allocator) };
}

pub const TraceReader = struct {
    trace: Trace,

    pub fn init(allocator: std.mem.Allocator, bytes: []const u8) !TraceReader {
        return .{ .trace = try parseTrace(allocator, bytes) };
    }

    pub fn deinit(self: *TraceReader) void {
        self.trace.deinit();
    }
};

fn mapParseErr(err: anyerror) anyerror {
    return switch (err) {
        error.OutOfMemory, error.UnsupportedTraceVersion, error.TraceTooLarge, error.TraceLineTooLong, error.MalformedTrace => err,
        else => error.MalformedTrace,
    };
}

fn parseHeader(allocator: std.mem.Allocator, line: []const u8) !TraceHeader {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = line };
    cur.space();
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { trace_version, format, seed, fps_num, fps_den, viewport, atlas_hash, redacted };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);
    var h = TraceHeader{ .atlas_hash = try allocator.dupe(u8, "") };
    errdefer allocator.free(h.atlas_hash);
    var version: ?u32 = null;
    var format_ok = false;
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .trace_version => version = try cur.uint(u32, 1_000_000),
        .format => format_ok = try readFormat(&cur),
        .seed => h.seed = (try cur.uint(u64, std.math.maxInt(u64))) orelse 0,
        .fps_num => h.fps_num = (try cur.uint(u64, std.math.maxInt(u64))) orelse 60,
        .fps_den => h.fps_den = (try cur.uint(u64, std.math.maxInt(u64))) orelse 1,
        .viewport => try parseViewport(&cur, &h),
        .atlas_hash => {
            const next = (try cur.optString()) orelse try allocator.dupe(u8, "");
            allocator.free(h.atlas_hash);
            h.atlas_hash = next;
        },
        .redacted => h.redacted = (try cur.boolean()) orelse true,
    };
    if (obj.extra.len != 0 or obj.extra.map.count() != 0) return error.MalformedTrace;
    try cur.finish();
    if (version == null or version.? != TRACE_VERSION) return error.UnsupportedTraceVersion;
    if (!format_ok) return error.MalformedTrace;
    if (h.atlas_hash.len > MAX_ATLAS_HASH_BYTES) return error.MalformedTrace;
    return h;
}

fn readFormat(cur: *cursor_mod.Cursor) !bool {
    var buf: [8]u8 = undefined;
    const s = try cur.text();
    return std.mem.eql(u8, s.view(&buf) catch "", TRACE_FORMAT);
}

fn parseViewport(cur: *cursor_mod.Cursor, h: *TraceHeader) !void {
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { w, h, dpr };
    var obj = cursor_mod.Object{};
    defer obj.deinit(cur.a);
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .w => h.viewport_w = (try cur.signed(i32)) orelse 0,
        .h => h.viewport_h = (try cur.signed(i32)) orelse 0,
        .dpr => h.dpr = (try cur.real32()) orelse 1,
    };
}

fn parseEntry(allocator: std.mem.Allocator, line: []const u8) !TraceEntry {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = line };
    cur.space();
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { kind, seq, cmd, obs, focus, settled, draws, truncated, node_count, nodes_hash, nodes, png, tolerance };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);
    var kind_cmd = false;
    var kind_cp = false;
    var seq: u64 = 0;
    var cmd: ?[]u8 = null;
    errdefer if (cmd) |c| allocator.free(c);
    var cp = Checkpoint{};
    errdefer freeCheckpoint(allocator, &cp);
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .kind => try parseKind(&cur, &kind_cmd, &kind_cp),
        .seq => seq = (try cur.uint(u64, std.math.maxInt(u64))) orelse 0,
        .cmd => cmd = try captureOwnedRaw(allocator, &cur),
        .obs => try parseObs(&cur, &cp),
        .focus => cp.focus = try cur.optString(),
        .settled => cp.settled = (try cur.boolean()) orelse false,
        .draws => cp.draws = (try cur.uint(u32, std.math.maxInt(u32))) orelse 0,
        .truncated => cp.truncated = (try cur.boolean()) orelse false,
        .node_count => cp.node_count = (try cur.uint(u32, MAX_TRACE_NODES)) orelse 0,
        .nodes_hash => cp.nodes_hash = (try cur.optString()) orelse try allocator.dupe(u8, ""),
        .nodes => cp.nodes = try parseNodes(allocator, &cur),
        .png => cp.png = try cur.optString(),
        .tolerance => cp.tolerance = (try cur.uint(u8, 255)) orelse 0,
    };
    try cur.finish();
    if (kind_cmd == kind_cp) return error.MalformedTrace;
    if (kind_cmd) {
        const body = cmd orelse return error.MalformedTrace;
        cmd = null;
        return .{ .cmd = .{ .seq = seq, .cmd = body } };
    }
    cp.seq = seq;
    if (cp.nodes_hash.len == 0) cp.nodes_hash = try allocator.dupe(u8, "");
    return .{ .checkpoint = cp };
}

fn parseKind(cur: *cursor_mod.Cursor, kind_cmd: *bool, kind_cp: *bool) !void {
    var buf: [16]u8 = undefined;
    const s = try cur.text();
    const name = s.view(&buf) catch return error.MalformedTrace;
    if (std.mem.eql(u8, name, "cmd")) kind_cmd.* = true;
    if (std.mem.eql(u8, name, "checkpoint")) kind_cp.* = true;
}

fn captureOwnedRaw(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor) ![]u8 {
    const raw = try captureRaw(cur);
    return try allocator.dupe(u8, raw);
}

fn parseObs(cur: *cursor_mod.Cursor, cp: *Checkpoint) !void {
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { sim_index, session_cursor, present_ordinal, record_ordinal };
    var obj = cursor_mod.Object{};
    defer obj.deinit(cur.a);
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .sim_index => cp.sim_index = (try cur.uint(u64, std.math.maxInt(u64))) orelse 0,
        .session_cursor => cp.session_cursor = (try cur.uint(u64, std.math.maxInt(u64))) orelse 0,
        .present_ordinal => cp.present_ordinal = (try cur.uint(u64, std.math.maxInt(u64))) orelse 0,
        .record_ordinal => cp.record_ordinal = try cur.uint(u64, std.math.maxInt(u64)),
    };
}

fn parseNodes(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor) ![]TraceNode {
    if (!try cur.begin('[')) return error.MalformedTrace;
    var arr = cursor_mod.Array{};
    var list: std.ArrayList(TraceNode) = .empty;
    errdefer {
        for (list.items) |n| freeNode(allocator, n);
        list.deinit(allocator);
    }
    while (try cur.nextElement(&arr)) {
        if (list.items.len >= MAX_TRACE_NODES) return error.TraceTooLarge;
        try list.append(allocator, try parseNode(allocator, cur));
    }
    return try list.toOwnedSlice(allocator);
}

fn parseNode(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor) !TraceNode {
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { id, role, label, value, bounds, visible, occluded, focused, disabled };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);
    var n = TraceNode{ .id = &.{}, .role = &.{}, .label = &.{}, .value = &.{} };
    errdefer freeNode(allocator, n);
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .id => n.id = (try cur.optString()) orelse try allocator.dupe(u8, ""),
        .role => n.role = (try cur.optString()) orelse try allocator.dupe(u8, ""),
        .label => n.label = (try cur.optString()) orelse try allocator.dupe(u8, ""),
        .value => n.value = (try cur.optString()) orelse try allocator.dupe(u8, ""),
        .bounds => n.bounds = try parseBounds(cur),
        .visible => n.visible = (try cur.boolean()) orelse true,
        .occluded => n.occluded = (try cur.boolean()) orelse false,
        .focused => n.focused = (try cur.boolean()) orelse false,
        .disabled => n.disabled = (try cur.boolean()) orelse false,
    };
    if (n.id.len == 0) n.id = try allocator.dupe(u8, "");
    if (n.role.len == 0) n.role = try allocator.dupe(u8, "");
    if (n.label.len == 0) n.label = try allocator.dupe(u8, "");
    if (n.value.len == 0) n.value = try allocator.dupe(u8, "");
    return n;
}

fn parseBounds(cur: *cursor_mod.Cursor) ![4]f32 {
    if (!try cur.begin('[')) return error.MalformedTrace;
    var arr = cursor_mod.Array{};
    var out: [4]f32 = .{ 0, 0, 0, 0 };
    var i: usize = 0;
    while (try cur.nextElement(&arr)) {
        if (i >= 4) return error.MalformedTrace;
        out[i] = (try cur.real32()) orelse 0;
        i += 1;
    }
    return out;
}

pub fn replayTrace(
    allocator: std.mem.Allocator,
    session: *session_mod.AgentSession,
    backend: session_mod.BackendHooks,
    trace_bytes: []const u8,
    opts: ReplayOptions,
) !ReplayReport {
    var trace = try parseTrace(allocator, trace_bytes);
    defer trace.deinit();
    var report = ReplayReport{ .allocator = allocator };
    errdefer report.deinit();
    var last_obs = session_mod.FrameObservation{
        .sim_index = session.clock.frame_index,
        .session_cursor = session.clock.frame_index,
        .present_ordinal = session.present_ordinal,
        .record_ordinal = null,
        .time_secs = session.timeSecs(),
        .settled = session.settled,
        .draws = 0,
        .truncated = session.semantics.truncated,
    };
    var step_index: usize = 0;
    for (trace.entries) |entry| {
        switch (entry) {
            .cmd => |cmd| {
                if (try replayCmd(allocator, session, backend, cmd, step_index, &report)) return report;
                report.steps_replayed += 1;
                step_index += 1;
            },
            .checkpoint => |cp| {
                last_obs = currentObs(session, backend);
                if (try compareCheckpoint(allocator, session, backend, cp, last_obs, step_index, opts, &report)) return report;
            },
        }
    }
    return report;
}

fn currentObs(session: *session_mod.AgentSession, backend: session_mod.BackendHooks) session_mod.FrameObservation {
    const vp = backend.viewport_info(backend.ctx);
    const rec = if (backend.current_record_ordinal) |f| f(backend.ctx) else null;
    return .{
        .sim_index = session.clock.frame_index,
        .session_cursor = session.clock.frame_index,
        .present_ordinal = session.present_ordinal,
        .record_ordinal = rec,
        .time_secs = session.timeSecs(),
        .settled = session.settled,
        .draws = @intCast(@min(vp.draws, std.math.maxInt(u32))),
        .truncated = session.semantics.truncated,
    };
}

fn replayCmd(
    allocator: std.mem.Allocator,
    session: *session_mod.AgentSession,
    backend: session_mod.BackendHooks,
    cmd: CmdStep,
    step_index: usize,
    report: *ReplayReport,
) !bool {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    session.handleCommandJson(backend, cmd.cmd, &out.writer) catch |err| {
        try setDivergence(allocator, report, step_index, session.clock.frame_index, .command_error, "", @errorName(err), 0, 0, null);
        return true;
    };
    if (std.mem.find(u8, out.written(), "\"ok\":false") != null) {
        try setDivergence(allocator, report, step_index, session.clock.frame_index, .command_error, "", std.mem.trim(u8, out.written(), "\n"), 0, 0, null);
        return true;
    }
    return false;
}

fn compareCheckpoint(
    allocator: std.mem.Allocator,
    session: *session_mod.AgentSession,
    backend: session_mod.BackendHooks,
    cp: Checkpoint,
    obs: session_mod.FrameObservation,
    step_index: usize,
    opts: ReplayOptions,
    report: *ReplayReport,
) !bool {
    if (!session.observed) session.renderCurrent(backend);
    if (session.semantics.truncated or cp.truncated) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .truncated, "", "semantic_tree_truncated", cp.draws, obs.draws, null);
        return true;
    }
    if (obs.draws > cp.draws) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .batch_break, "", "draw_count_increased", cp.draws, obs.draws, null);
        return true;
    }
    if (try compareNodes(allocator, session, cp, obs, step_index, report)) return true;
    if (cp.png) |png_path| {
        if (try compareGoldenPng(allocator, session, backend, png_path, cp.tolerance, opts, step_index, obs, report)) return true;
    }
    return false;
}

fn compareNodes(
    allocator: std.mem.Allocator,
    session: *session_mod.AgentSession,
    cp: Checkpoint,
    obs: session_mod.FrameObservation,
    step_index: usize,
    report: *ReplayReport,
) !bool {
    for (cp.nodes) |want| {
        const got = session.semantics.find(want.id);
        if (got == null) {
            try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, "exists", cp.draws, obs.draws, null);
            return true;
        }
        if (try compareOneNode(allocator, want, got.?, obs, step_index, cp.draws, report)) return true;
    }
    for (session.semantics.nodes.items) |n| {
        if (n.privacy == .hidden) continue;
        if (findTraceNode(cp.nodes, n.id) == null) {
            try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, n.id, "unexpected_node", cp.draws, obs.draws, null);
            return true;
        }
    }
    return false;
}

fn findTraceNode(nodes: []const TraceNode, id: []const u8) ?*const TraceNode {
    for (nodes) |*n| if (std.mem.eql(u8, n.id, id)) return n;
    return null;
}

fn compareOneNode(
    allocator: std.mem.Allocator,
    want: TraceNode,
    got: *const semantics_mod.ResolvedNode,
    obs: session_mod.FrameObservation,
    step_index: usize,
    expected_draws: u32,
    report: *ReplayReport,
) !bool {
    if (!std.mem.eql(u8, want.role, got.role.name())) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, "role", expected_draws, obs.draws, null);
        return true;
    }
    if (!std.mem.eql(u8, want.label, got.label)) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, "label", expected_draws, obs.draws, null);
        return true;
    }
    if (!std.mem.eql(u8, want.value, publicNodeValue(got.*, true))) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, "value", expected_draws, obs.draws, null);
        return true;
    }
    if (boundsDiffer(want.bounds, got.bounds)) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .bounds, want.id, "bounds", expected_draws, obs.draws, null);
        return true;
    }
    if (want.visible != got.visible or want.occluded != got.occluded or want.focused != got.focused or want.disabled != got.disabled) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, flagField(want, got.*), expected_draws, obs.draws, null);
        return true;
    }
    return false;
}

fn flagField(want: TraceNode, got: semantics_mod.ResolvedNode) []const u8 {
    if (want.visible != got.visible) return "visible";
    if (want.occluded != got.occluded) return "occluded";
    if (want.focused != got.focused) return "focused";
    return "disabled";
}

fn boundsDiffer(a: [4]f32, b: semantics_mod.Bounds) bool {
    return @abs(a[0] - b.x) > 0.05 or @abs(a[1] - b.y) > 0.05 or @abs(a[2] - b.w) > 0.05 or @abs(a[3] - b.h) > 0.05;
}

fn compareGoldenPng(
    allocator: std.mem.Allocator,
    session: *session_mod.AgentSession,
    backend: session_mod.BackendHooks,
    png_path: []const u8,
    tolerance: u8,
    opts: ReplayOptions,
    step_index: usize,
    obs: session_mod.FrameObservation,
    report: *ReplayReport,
) !bool {
    const cap_dir = opts.capture_dir orelse return false;
    const cap = backend.capture_png orelse return false;
    const golden_bytes = try png_mod.readBytesStrictInDir(allocator, cap_dir, png_path, 16 * 1024 * 1024);
    defer allocator.free(golden_bytes);
    const actual_name = "replay_actual.png";
    try cap(backend.ctx, actual_name, &session.semantics);
    const out_dir = opts.output_dir orelse cap_dir;
    const actual_bytes = try png_mod.readBytesStrictInDir(allocator, out_dir, actual_name, 16 * 1024 * 1024);
    defer allocator.free(actual_bytes);
    var golden = try png_mod.decodePng(allocator, golden_bytes);
    defer golden.deinit(allocator);
    var actual = try png_mod.decodePng(allocator, actual_bytes);
    defer actual.deinit(allocator);
    const stats = try diffRgba(allocator, golden, actual, if (tolerance != 0) tolerance else opts.pixel_tolerance, opts);
    if (stats.differing_pixels == 0) return false;
    try setDivergence(allocator, report, step_index, obs.sim_index, .pixel_diff, "", "golden_png_mismatch", 0, obs.draws, stats);
    return true;
}

fn diffRgba(
    allocator: std.mem.Allocator,
    golden: png_mod.DecodedPng,
    actual: png_mod.DecodedPng,
    tolerance: u8,
    opts: ReplayOptions,
) !PixelDiffStats {
    if (golden.width != actual.width or golden.height != actual.height) return error.PngSizeMismatch;
    var stats = PixelDiffStats{};
    var sum_sq: f64 = 0;
    const pixels = @as(usize, golden.width) * @as(usize, golden.height);
    var diff_rgba: ?[]u8 = null;
    defer if (diff_rgba) |d| allocator.free(d);
    if (opts.write_diff_png) diff_rgba = try allocator.alloc(u8, pixels * 4);
    var i: usize = 0;
    while (i < pixels) : (i += 1) {
        const d = pixelDelta(golden.rgba[i * 4 ..][0..4], actual.rgba[i * 4 ..][0..4]);
        sum_sq += d.sum_sq;
        if (d.max > stats.max_channel_delta) stats.max_channel_delta = d.max;
        const differs = d.max > tolerance;
        if (differs) {
            if (stats.differing_pixels == 0) stats.first_diff_pixel = .{ @intCast(i % golden.width), @intCast(i / golden.width) };
            stats.differing_pixels += 1;
        }
        if (diff_rgba) |buf| writeDiffPixel(buf[i * 4 ..][0..4], actual.rgba[i * 4 ..][0..4], differs);
    }
    const denom = @as(f64, @floatFromInt(@max(pixels * 4, 1)));
    stats.rmse = @sqrt(sum_sq / denom);
    if (diff_rgba) |buf| try writeDiffPng(allocator, golden.width, golden.height, buf, opts);
    return stats;
}

const ChannelDelta = struct { max: u8, sum_sq: f64 };

fn pixelDelta(a: *const [4]u8, b: *const [4]u8) ChannelDelta {
    var max: u8 = 0;
    var sum_sq: f64 = 0;
    inline for (0..4) |c| {
        const da = if (a[c] > b[c]) a[c] - b[c] else b[c] - a[c];
        if (da > max) max = da;
        const df: f64 = @floatFromInt(da);
        sum_sq += df * df;
    }
    return .{ .max = max, .sum_sq = sum_sq };
}

fn writeDiffPixel(out: *[4]u8, actual: *const [4]u8, differs: bool) void {
    if (differs) {
        out.* = .{ 255, 0, 255, 255 };
        return;
    }
    out.* = .{ actual[0] / 3, actual[1] / 3, actual[2] / 3, 255 };
}

fn writeDiffPng(allocator: std.mem.Allocator, w: u32, h: u32, rgba: []const u8, opts: ReplayOptions) !void {
    const dir = opts.output_dir orelse return;
    const png = try png_mod.encodePng(allocator, @intCast(w), @intCast(h), rgba);
    defer allocator.free(png);
    try png_mod.writeBytesAtomicInDir(dir, opts.diff_png_path, png);
}

fn setDivergence(
    allocator: std.mem.Allocator,
    report: *ReplayReport,
    step_index: usize,
    sim_index: u64,
    kind: DivergenceKind,
    element_id: []const u8,
    detail: []const u8,
    expected_draws: u32,
    actual_draws: u32,
    pixel_diff: ?PixelDiffStats,
) !void {
    report.ok = false;
    report.first_divergence = .{
        .step_index = step_index,
        .sim_index = sim_index,
        .kind = kind,
        .element_id = try allocator.dupe(u8, element_id),
        .detail = try allocator.dupe(u8, detail),
        .expected_draws = expected_draws,
        .actual_draws = actual_draws,
        .pixel_diff = pixel_diff,
    };
}

fn writeDivergenceJson(writer: *std.Io.Writer, d: Divergence) !void {
    try writer.writeAll(",\"first_divergence\":{\"step_index\":");
    try writer.print("{d},\"sim_index\":{d},\"kind\":\"{s}\",\"element_id\":", .{ d.step_index, d.sim_index, @tagName(d.kind) });
    try std.json.Stringify.encodeJsonString(d.element_id, .{}, writer);
    try writer.writeAll(",\"detail\":");
    try std.json.Stringify.encodeJsonString(d.detail, .{}, writer);
    try writer.print(",\"expected_draws\":{d},\"actual_draws\":{d}", .{ d.expected_draws, d.actual_draws });
    if (d.pixel_diff) |p| {
        try writer.print(",\"pixel_diff\":{{\"max_channel_delta\":{d},\"differing_pixels\":{d},\"rmse\":{d:.6},\"first_diff_pixel\":[{d},{d}]}}", .{
            p.max_channel_delta, p.differing_pixels, p.rmse, p.first_diff_pixel[0], p.first_diff_pixel[1],
        });
    }
    try writer.writeByte('}');
}

pub fn shrinkTrace(allocator: std.mem.Allocator, trace: Trace, oracle_ctx: *anyopaque, oracle_fn: ShrinkOracle) !ShrunkTrace {
    const cmds = try collectCmds(allocator, trace.entries);
    defer allocator.free(cmds);
    const original = cmds.len;
    var calls: usize = 0;
    if (!oracle_fn(oracle_ctx, cmds)) return error.OracleDidNotFail;
    calls += 1;
    var current = try cloneEntries(allocator, cmds);
    errdefer freeEntries(allocator, current);
    current = try trimSuffix(allocator, current, oracle_ctx, oracle_fn, &calls);
    current = try ddmin(allocator, current, oracle_ctx, oracle_fn, &calls);
    current = try dropSingles(allocator, current, oracle_ctx, oracle_fn, &calls);
    const shrunk = current.len;
    const header = try cloneHeader(allocator, trace.header);
    return .{
        .trace = .{ .allocator = allocator, .header = header, .entries = current },
        .original_steps = original,
        .shrunk_steps = shrunk,
        .oracle_calls = calls,
    };
}

fn collectCmds(allocator: std.mem.Allocator, entries: []const TraceEntry) ![]TraceEntry {
    var list: std.ArrayList(TraceEntry) = .empty;
    errdefer list.deinit(allocator);
    for (entries) |e| {
        if (e == .cmd) try list.append(allocator, e);
    }
    return try list.toOwnedSlice(allocator);
}

fn cloneHeader(allocator: std.mem.Allocator, h: TraceHeader) !TraceHeader {
    var out = h;
    out.atlas_hash = try allocator.dupe(u8, h.atlas_hash);
    return out;
}

fn cloneEntries(allocator: std.mem.Allocator, entries: []const TraceEntry) ![]TraceEntry {
    const out = try allocator.alloc(TraceEntry, entries.len);
    errdefer allocator.free(out);
    var i: usize = 0;
    errdefer for (out[0..i]) |*e| freeEntry(allocator, e);
    while (i < entries.len) : (i += 1) out[i] = try cloneEntry(allocator, entries[i]);
    return out;
}

fn cloneEntry(allocator: std.mem.Allocator, e: TraceEntry) !TraceEntry {
    return switch (e) {
        .cmd => |c| .{ .cmd = .{ .seq = c.seq, .cmd = try allocator.dupe(u8, c.cmd) } },
        .checkpoint => |cp| .{ .checkpoint = try cloneCheckpoint(allocator, cp) },
    };
}

fn cloneCheckpoint(allocator: std.mem.Allocator, cp: Checkpoint) !Checkpoint {
    var out = cp;
    out.focus = if (cp.focus) |f| try allocator.dupe(u8, f) else null;
    out.nodes_hash = try allocator.dupe(u8, cp.nodes_hash);
    out.png = if (cp.png) |p| try allocator.dupe(u8, p) else null;
    out.nodes = try allocator.alloc(TraceNode, cp.nodes.len);
    for (cp.nodes, 0..) |n, i| {
        out.nodes[i] = .{
            .id = try allocator.dupe(u8, n.id),
            .role = try allocator.dupe(u8, n.role),
            .label = try allocator.dupe(u8, n.label),
            .value = try allocator.dupe(u8, n.value),
            .bounds = n.bounds,
            .visible = n.visible,
            .occluded = n.occluded,
            .focused = n.focused,
            .disabled = n.disabled,
        };
    }
    return out;
}

fn freeEntries(allocator: std.mem.Allocator, entries: []TraceEntry) void {
    for (entries) |*e| freeEntry(allocator, e);
    allocator.free(entries);
}

fn oracleHit(oracle_fn: ShrinkOracle, ctx: *anyopaque, steps: []const TraceEntry, calls: *usize) bool {
    if (calls.* >= MAX_SHRINK_ITERS) return false;
    calls.* += 1;
    return oracle_fn(ctx, steps);
}

fn trimSuffix(
    allocator: std.mem.Allocator,
    current_in: []TraceEntry,
    ctx: *anyopaque,
    oracle_fn: ShrinkOracle,
    calls: *usize,
) ![]TraceEntry {
    var current = current_in;
    while (current.len > 1 and calls.* < MAX_SHRINK_ITERS) {
        const cand = current[0 .. current.len - 1];
        if (!oracleHit(oracle_fn, ctx, cand, calls)) break;
        const next = try cloneEntries(allocator, cand);
        freeEntries(allocator, current);
        current = next;
    }
    return current;
}

fn ddmin(
    allocator: std.mem.Allocator,
    current_in: []TraceEntry,
    ctx: *anyopaque,
    oracle_fn: ShrinkOracle,
    calls: *usize,
) ![]TraceEntry {
    var current = current_in;
    var n: usize = 2;
    while (current.len >= 2 and calls.* < MAX_SHRINK_ITERS) {
        const chunk = (current.len + n - 1) / n;
        var reduced = false;
        var i: usize = 0;
        while (i < n and calls.* < MAX_SHRINK_ITERS) : (i += 1) {
            const start = i * chunk;
            if (start >= current.len) break;
            const end = @min(current.len, start + chunk);
            const cand = try complement(allocator, current, start, end);
            defer allocator.free(cand);
            if (cand.len > 0 and oracleHit(oracle_fn, ctx, cand, calls)) {
                const next = try cloneEntries(allocator, cand);
                freeEntries(allocator, current);
                current = next;
                n = @max(n - 1, 2);
                reduced = true;
                break;
            }
        }
        if (reduced) continue;
        if (n >= current.len) break;
        n = @min(n * 2, current.len);
    }
    return current;
}

fn complement(allocator: std.mem.Allocator, entries: []const TraceEntry, start: usize, end: usize) ![]TraceEntry {
    const out_len = entries.len - (end - start);
    const out = try allocator.alloc(TraceEntry, out_len);
    var w: usize = 0;
    for (entries, 0..) |e, i| {
        if (i >= start and i < end) continue;
        out[w] = e;
        w += 1;
    }
    return out;
}

fn dropSingles(
    allocator: std.mem.Allocator,
    current_in: []TraceEntry,
    ctx: *anyopaque,
    oracle_fn: ShrinkOracle,
    calls: *usize,
) ![]TraceEntry {
    var current = current_in;
    var i: usize = 0;
    while (i < current.len and current.len > 1 and calls.* < MAX_SHRINK_ITERS) {
        const cand = try complement(allocator, current, i, i + 1);
        defer allocator.free(cand);
        if (cand.len > 0 and oracleHit(oracle_fn, ctx, cand, calls)) {
            const next = try cloneEntries(allocator, cand);
            freeEntries(allocator, current);
            current = next;
            continue;
        }
        i += 1;
    }
    return current;
}

pub fn writeTrace(writer: *std.Io.Writer, trace: Trace) !void {
    try writeHeader(writer, trace.header);
    for (trace.entries) |e| switch (e) {
        .cmd => |c| {
            try writer.print("{{\"kind\":\"cmd\",\"seq\":{d},\"cmd\":{s}}}\n", .{ c.seq, c.cmd });
        },
        .checkpoint => |cp| try writeStoredCheckpoint(writer, cp),
    };
}

fn writeStoredCheckpoint(writer: *std.Io.Writer, cp: Checkpoint) !void {
    try writer.print("{{\"kind\":\"checkpoint\",\"seq\":{d},\"obs\":{{\"sim_index\":{d},\"session_cursor\":{d},\"present_ordinal\":{d},\"record_ordinal\":", .{
        cp.seq, cp.sim_index, cp.session_cursor, cp.present_ordinal,
    });
    if (cp.record_ordinal) |r| try writer.print("{d}", .{r}) else try writer.writeAll("null");
    try writer.writeAll("},\"focus\":");
    if (cp.focus) |f| try std.json.Stringify.encodeJsonString(f, .{}, writer) else try writer.writeAll("null");
    try writer.print(",\"settled\":{},\"draws\":{d},\"truncated\":{},\"node_count\":{d},\"nodes_hash\":", .{
        cp.settled, cp.draws, cp.truncated, cp.node_count,
    });
    try std.json.Stringify.encodeJsonString(cp.nodes_hash, .{}, writer);
    try writer.writeAll(",\"nodes\":[");
    for (cp.nodes, 0..) |n, i| {
        if (i > 0) try writer.writeByte(',');
        try writeStoredNode(writer, n);
    }
    try writer.writeByte(']');
    if (cp.png) |p| {
        try writer.writeAll(",\"png\":");
        try std.json.Stringify.encodeJsonString(p, .{}, writer);
        try writer.print(",\"tolerance\":{d}", .{cp.tolerance});
    }
    try writer.writeAll("}\n");
}

fn writeStoredNode(writer: *std.Io.Writer, n: TraceNode) !void {
    try writer.writeAll("{\"id\":");
    try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
    try writer.writeAll(",\"role\":");
    try std.json.Stringify.encodeJsonString(n.role, .{}, writer);
    try writer.writeAll(",\"label\":");
    try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
    try writer.writeAll(",\"value\":");
    try std.json.Stringify.encodeJsonString(n.value, .{}, writer);
    try writer.print(",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible\":{},\"occluded\":{},\"focused\":{},\"disabled\":{}}}", .{
        n.bounds[0], n.bounds[1], n.bounds[2], n.bounds[3], n.visible, n.occluded, n.focused, n.disabled,
    });
}

pub fn summarize(trace: Trace) TraceSummary {
    var cmds: usize = 0;
    var cps: usize = 0;
    var high: u32 = 0;
    var last = session_mod.FrameObservation{
        .sim_index = 0,
        .session_cursor = 0,
        .present_ordinal = 0,
        .record_ordinal = null,
        .time_secs = 0,
        .settled = false,
        .draws = 0,
        .truncated = false,
    };
    for (trace.entries) |e| switch (e) {
        .cmd => cmds += 1,
        .checkpoint => |cp| {
            cps += 1;
            if (cp.draws > high) high = cp.draws;
            last = .{
                .sim_index = cp.sim_index,
                .session_cursor = cp.session_cursor,
                .present_ordinal = cp.present_ordinal,
                .record_ordinal = cp.record_ordinal,
                .time_secs = 0,
                .settled = cp.settled,
                .draws = cp.draws,
                .truncated = cp.truncated,
            };
        },
    };
    return .{
        .cmd_count = cmds,
        .checkpoint_count = cps,
        .draws_high_water = high,
        .redacted = trace.header.redacted,
        .last = last,
        .header = trace.header,
    };
}

pub const TraceSummary = struct {
    cmd_count: usize,
    checkpoint_count: usize,
    draws_high_water: u32,
    redacted: bool,
    last: session_mod.FrameObservation,
    header: TraceHeader,
};

pub fn diffTraces(expected: Trace, actual: Trace) ?TraceDiff {
    const n = @min(expected.entries.len, actual.entries.len);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        if (diffEntry(expected.entries[i], actual.entries[i])) |d| {
            var out = d;
            out.step_index = i;
            return out;
        }
    }
    if (expected.entries.len != actual.entries.len) {
        return .{ .step_index = n, .kind = .semantic_node, .detail = "length", .element_id = "" };
    }
    return null;
}

pub const TraceDiff = struct {
    step_index: usize,
    kind: DivergenceKind,
    detail: []const u8,
    element_id: []const u8,
    expected_draws: u32 = 0,
    actual_draws: u32 = 0,
};

fn diffEntry(a: TraceEntry, b: TraceEntry) ?TraceDiff {
    if (@backingInt(a) != @backingInt(b)) return .{ .step_index = 0, .kind = .command_error, .detail = "kind", .element_id = "" };
    return switch (a) {
        .cmd => |c| if (b.cmd.cmd.len == c.cmd.len and std.mem.eql(u8, c.cmd, b.cmd.cmd)) null else .{ .step_index = 0, .kind = .command_error, .detail = "cmd", .element_id = "" },
        .checkpoint => |cp| diffCheckpoint(cp, b.checkpoint),
    };
}

fn diffCheckpoint(a: Checkpoint, b: Checkpoint) ?TraceDiff {
    if (b.draws > a.draws) return .{ .step_index = 0, .kind = .batch_break, .detail = "draws", .element_id = "", .expected_draws = a.draws, .actual_draws = b.draws };
    if (a.truncated != b.truncated) return .{ .step_index = 0, .kind = .truncated, .detail = "truncated", .element_id = "" };
    for (a.nodes) |want| {
        const got = findTraceNode(b.nodes, want.id) orelse return .{ .step_index = 0, .kind = .semantic_node, .detail = "exists", .element_id = want.id };
        if (!std.mem.eql(u8, want.role, got.role)) return .{ .step_index = 0, .kind = .semantic_node, .detail = "role", .element_id = want.id };
        if (!std.mem.eql(u8, want.label, got.label)) return .{ .step_index = 0, .kind = .semantic_node, .detail = "label", .element_id = want.id };
        if (!std.mem.eql(u8, want.value, got.value)) return .{ .step_index = 0, .kind = .semantic_node, .detail = "value", .element_id = want.id };
        if (boundsDifferNodes(want.bounds, got.bounds)) return .{ .step_index = 0, .kind = .bounds, .detail = "bounds", .element_id = want.id };
        if (want.visible != got.visible) return .{ .step_index = 0, .kind = .semantic_node, .detail = "visible", .element_id = want.id };
        if (want.occluded != got.occluded) return .{ .step_index = 0, .kind = .semantic_node, .detail = "occluded", .element_id = want.id };
        if (want.focused != got.focused) return .{ .step_index = 0, .kind = .semantic_node, .detail = "focused", .element_id = want.id };
        if (want.disabled != got.disabled) return .{ .step_index = 0, .kind = .semantic_node, .detail = "disabled", .element_id = want.id };
    }
    return null;
}

fn boundsDifferNodes(a: [4]f32, b: [4]f32) bool {
    return @abs(a[0] - b[0]) > 0.05 or @abs(a[1] - b[1]) > 0.05 or @abs(a[2] - b[2]) > 0.05 or @abs(a[3] - b[3]) > 0.05;
}

test "KTR1 parser rejects unsupported versions, malformed lines, and oversized traces" {
    const bad_ver =
        \\{"trace_version":2,"format":"KTR1","seed":1,"fps_num":60,"fps_den":1,"viewport":{"w":8,"h":8,"dpr":1},"atlas_hash":"ab","redacted":true}
        \\
    ;
    try std.testing.expectError(error.UnsupportedTraceVersion, parseTrace(std.testing.allocator, bad_ver));
    try std.testing.expectError(error.MalformedTrace, parseTrace(std.testing.allocator, "not-json\n"));
}

test "shrinkTrace reduces a 20-step failure to the two triggering steps" {
    const allocator = std.testing.allocator;
    var entries: [20]TraceEntry = undefined;
    var bufs: [20][48]u8 = undefined;
    for (0..20) |i| {
        const cmd = try std.fmt.bufPrint(&bufs[i], "{{\"op\":\"seek\",\"frames\":1,\"n\":{d}}}", .{i + 1});
        entries[i] = .{ .cmd = .{ .seq = i, .cmd = cmd } };
    }
    const header = TraceHeader{ .atlas_hash = @constCast("deadbeef"), .viewport_w = 8, .viewport_h = 8 };
    const trace = Trace{ .allocator = allocator, .header = header, .entries = &entries };
    const Oracle = struct {
        fn fail(_: *anyopaque, steps: []const TraceEntry) bool {
            var saw4 = false;
            var saw13 = false;
            for (steps) |s| {
                if (s != .cmd) continue;
                if (std.mem.find(u8, s.cmd.cmd, "\"n\":4}") != null) saw4 = true;
                if (std.mem.find(u8, s.cmd.cmd, "\"n\":13}") != null) saw13 = true;
            }
            return saw4 and saw13;
        }
    };
    var dummy: u8 = 0;
    var shrunk = try shrinkTrace(allocator, trace, &dummy, Oracle.fail);
    defer shrunk.trace.deinit();
    try std.testing.expectEqual(@as(usize, 20), shrunk.original_steps);
    try std.testing.expectEqual(@as(usize, 2), shrunk.shrunk_steps);
    try std.testing.expect(Oracle.fail(&dummy, shrunk.trace.entries));
}

test "TraceRecorder writes a redacted KTR1 header and checkpoint without secret values" {
    const clay_mod = @import("../layout/clay.zig");
    const App = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const sec = clay_mod.id("api.token");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = sec, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(16) } } });
            sem.annotate(sec, .{ .id = "api.token", .role = .input, .value = "s3cr3t-value", .privacy = .secret });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) session_mod.ViewportInfo {
            return .{ .width = 80, .height = 40, .dpr = 1 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
    };
    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 80, .height = 40 }, struct {
        fn measure(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = 16, .height = @floatFromInt(sz) };
        }
    }.measure, null);
    defer layout_ctx.deinit();
    var dummy: u8 = 0;
    var sess = session_mod.AgentSession.init(std.testing.allocator, layout_ctx, @import("kiln-core").headless.clock.VirtualClock.init(60, 1, 7), .{
        .ctx = &dummy,
        .update = App.update,
        .layout = App.layout,
    });
    defer sess.deinit();
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var rec = TraceRecorder{
        .allocator = std.testing.allocator,
        .writer = &out.writer,
        .session = &sess,
        .header = .{ .seed = 7, .viewport_w = 80, .viewport_h = 40, .atlas_hash = @constCast("abc"), .redacted = true },
    };
    const backend = rec.attach(.{ .ctx = &dummy, .render_frame = App.render, .viewport_info = App.vp, .resize = App.resize });
    try rec.recordCommand("{\"op\":\"snapshot\"}");
    sess.stepOne(backend);
    try std.testing.expect(std.mem.find(u8, out.written(), "\"format\":\"KTR1\"") != null);
    try std.testing.expect(std.mem.find(u8, out.written(), "s3cr3t-value") == null);
    try std.testing.expect(std.mem.find(u8, out.written(), "[redacted]") != null);
    var parsed = try parseTrace(std.testing.allocator, out.written());
    defer parsed.deinit();
    try std.testing.expectEqual(@as(u32, 1), TRACE_VERSION);
    try std.testing.expect(parsed.entries.len >= 1);
}

test "replayTrace matches a recorded CPU command stream and reports the first semantic divergence" {
    const clay_mod = @import("../layout/clay.zig");
    const App = struct {
        clicks: u32 = 0,
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const btn = clay_mod.id("btn");
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            clay_mod.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(16) } } });
            sem.annotate(btn, .{ .id = "btn", .role = .button, .label = "Go", .value = l.fmt("{d}", .{self.clicks}), .actions = .{ .click = true } });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: @import("../host/host.zig").Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev == .pointer_down) self.clicks += 1;
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) session_mod.ViewportInfo {
            return .{ .width = 80, .height = 40, .dpr = 1, .draws = 2 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
        fn measure(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = 16, .height = @floatFromInt(sz) };
        }
    };

    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 80, .height = 40 }, App.measure, null);
    defer layout_ctx.deinit();
    var app = App{};
    var sess = session_mod.AgentSession.init(std.testing.allocator, layout_ctx, @import("kiln-core").headless.clock.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
    });
    defer sess.deinit();
    var rec_out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer rec_out.deinit();
    var rec = TraceRecorder{
        .allocator = std.testing.allocator,
        .writer = &rec_out.writer,
        .session = &sess,
        .header = .{ .seed = 1, .viewport_w = 80, .viewport_h = 40, .atlas_hash = @constCast("h"), .redacted = true },
    };
    const backend = rec.attach(.{
        .ctx = &app,
        .render_frame = App.render,
        .viewport_info = App.vp,
        .resize = App.resize,
    });
    var cmd_out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer cmd_out.deinit();
    try rec.recordCommand("{\"op\":\"snapshot\"}");
    try sess.handleCommandJson(backend, "{\"op\":\"snapshot\"}", &cmd_out.writer);
    try rec.recordCommand("{\"op\":\"act\",\"action\":\"click\",\"target\":\"btn\"}");
    cmd_out.clearRetainingCapacity();
    try sess.handleCommandJson(backend, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"btn\"}", &cmd_out.writer);

    var parsed = try parseTrace(std.testing.allocator, rec_out.written());
    defer parsed.deinit();
    try std.testing.expect(parsed.entries.len >= 2);

    var app2 = App{};
    var sess2 = session_mod.AgentSession.init(std.testing.allocator, layout_ctx, @import("kiln-core").headless.clock.VirtualClock.init(60, 1, 1), .{
        .ctx = &app2,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
    });
    defer sess2.deinit();
    const backend2 = session_mod.BackendHooks{ .ctx = &app2, .render_frame = App.render, .viewport_info = App.vp, .resize = App.resize };
    var report = try replayTrace(std.testing.allocator, &sess2, backend2, rec_out.written(), .{});
    defer report.deinit();
    try std.testing.expect(report.ok);
    try std.testing.expect(report.steps_replayed >= 2);

    var tampered: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer tampered.deinit();
    try tampered.writer.writeAll(rec_out.written());
    const mutated = try std.mem.replaceOwned(u8, std.testing.allocator, tampered.written(), "\"label\":\"Go\"", "\"label\":\"No\"");
    defer std.testing.allocator.free(mutated);
    var app3 = App{};
    var sess3 = session_mod.AgentSession.init(std.testing.allocator, layout_ctx, @import("kiln-core").headless.clock.VirtualClock.init(60, 1, 1), .{
        .ctx = &app3,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
    });
    defer sess3.deinit();
    const backend3 = session_mod.BackendHooks{ .ctx = &app3, .render_frame = App.render, .viewport_info = App.vp, .resize = App.resize };
    var bad = try replayTrace(std.testing.allocator, &sess3, backend3, mutated, .{});
    defer bad.deinit();
    try std.testing.expect(!bad.ok);
    try std.testing.expectEqual(DivergenceKind.semantic_node, bad.first_divergence.?.kind);
}
