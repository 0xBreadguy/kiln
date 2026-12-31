//! Zero-dependency Zig AST static analyzer enforcing Kiln's AI/TigerStyle coding rules:
//!   - `no-bare-union`: non-extern/non-packed unions must be discriminated (`union(enum)` / `union(Tag)`)
//!   - `no-debug-print`: forbids `std.debug.print` in production `src/` code
//!   - `no-threadlocal`: forbids Zig `threadlocal` in `src/` (Android API < 29 TLS guardrail)
//!   - `no-android-tls-std`: forbids `std.Io.Threaded` / `Io.Threaded` and `getCurrentId` in Android-reachable `src/` paths
//!   - `no-gl-get-error-hot`: forbids `glGetError` in hot renderer/texture/pass/viewport paths
//!   - `max-fn-lines`: caps production function length (default 75 lines)
//!   - `max-fn-branches`: caps production function branch count (`if`/`switch`/`catch`/`orelse`, default 15)
//!   - `max-fn-nesting`: caps control-flow nesting depth inside a function (default 4)
//!
//! Explicit escape hatch on the preceding (or same) line: `// kiln-lint: allow(<rule>)`
const std = @import("std");
const Ast = std.zig.Ast;

const MAX_FN_LINES: usize = 75;
const MAX_FN_BRANCHES: usize = 15;
const MAX_FN_NESTING: usize = 4;
const MAX_FILE_BYTES: usize = 4 * 1024 * 1024;

const Rule = enum {
    @"no-bare-union",
    @"no-debug-print",
    @"no-threadlocal",
    @"no-android-tls-std",
    @"no-gl-get-error-hot",
    @"max-fn-lines",
    @"max-fn-branches",
    @"max-fn-nesting",

    fn name(self: Rule) []const u8 {
        return @tagName(self);
    }
};

const Span = struct { first: Ast.TokenIndex, last: Ast.TokenIndex };

const Stats = struct {
    files: usize = 0,
    prod_lines: usize = 0,
    prod_fns: usize = 0,
    total_branches: usize = 0,
    max_fn_lines: usize = 0,
    max_fn_branches: usize = 0,
    max_fn_nesting: usize = 0,
    violations: usize = 0,
};

const Options = struct {
    stats: bool = false,
    no_fail: bool = false,
    root_dir: []const u8 = "src",
};

pub fn main(init: std.process.Init.Minimal) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var opts = Options{};
    const args = try init.args.toSlice(allocator);
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--stats")) {
            opts.stats = true;
        } else if (std.mem.eql(u8, arg, "--no-fail")) {
            opts.no_fail = true;
        } else if (!std.mem.startsWith(u8, arg, "-")) {
            opts.root_dir = arg;
        }
    }

    var paths: std.ArrayList([]const u8) = .empty;
    try collectZigFiles(allocator, io, opts.root_dir, &paths);
    std.mem.sort([]const u8, paths.items, {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);

    var out_buf: [16 * 1024]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writerStreaming(io, &out_buf);
    var stats = Stats{};

    for (paths.items) |rel_path| {
        try lintFile(allocator, io, rel_path, &stats, &stderr_w.interface);
    }

    if (opts.stats or stats.violations > 0) {
        try stderr_w.interface.print(
            "kiln-lint: {d} files, {d} prod lines, {d} fns, {d} branches (max fn: {d} lines, {d} branches, nesting {d}) — {d} violation(s)\n",
            .{ stats.files, stats.prod_lines, stats.prod_fns, stats.total_branches, stats.max_fn_lines, stats.max_fn_branches, stats.max_fn_nesting, stats.violations },
        );
    }
    try stderr_w.interface.flush();

    if (stats.violations > 0 and !opts.no_fail) {
        std.process.exit(1);
    }
}

fn collectZigFiles(allocator: std.mem.Allocator, io: std.Io, root: []const u8, out: *std.ArrayList([]const u8)) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(allocator);
    defer walker.deinit();
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, entry.path });
        try out.append(allocator, full);
    }
}

fn lintFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, stats: *Stats, out: *std.Io.Writer) !void {
    const source = try std.Io.Dir.cwd().readFileAllocOptions(
        io,
        path,
        allocator,
        .limited(MAX_FILE_BYTES),
        .of(u8),
        0,
    );
    var tree = try Ast.parse(allocator, source, .{ .mode = .zig });
    defer tree.deinit(allocator);

    stats.files += 1;
    var test_spans: std.ArrayList(Span) = .empty;
    var fn_spans: std.ArrayList(Span) = .empty;
    try collectSpans(allocator, &tree, &test_spans, &fn_spans);

    const line_offsets = try buildLineOffsets(allocator, source);
    stats.prod_lines += countProdLines(source, &tree, line_offsets, test_spans.items);

    try checkBareUnions(path, source, &tree, line_offsets, test_spans.items, stats, out);
    try checkForbiddenTokens(path, source, &tree, line_offsets, test_spans.items, stats, out);
    try checkFunctions(path, source, &tree, line_offsets, test_spans.items, fn_spans.items, stats, out);
}

fn collectSpans(allocator: std.mem.Allocator, tree: *const Ast, test_spans: *std.ArrayList(Span), fn_spans: *std.ArrayList(Span)) !void {
    const tags = tree.nodes.items(.tag);
    for (tags, 0..) |tag, idx| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(idx));
        switch (tag) {
            .test_decl => try test_spans.append(allocator, .{ .first = tree.firstToken(node), .last = tree.lastToken(node) }),
            .fn_decl => try fn_spans.append(allocator, .{ .first = tree.firstToken(node), .last = tree.lastToken(node) }),
            else => {},
        }
    }
}

fn inAnySpan(tok: Ast.TokenIndex, spans: []const Span) bool {
    for (spans) |s| {
        if (tok >= s.first and tok <= s.last) return true;
    }
    return false;
}

fn buildLineOffsets(allocator: std.mem.Allocator, source: []const u8) ![]usize {
    var offsets: std.ArrayList(usize) = .empty;
    try offsets.append(allocator, 0);
    for (source, 0..) |ch, i| {
        if (ch == '\n') try offsets.append(allocator, i + 1);
    }
    return offsets.items;
}

fn offsetToLine(offsets: []const usize, byte_offset: usize) usize {
    var lo: usize = 0;
    var hi: usize = offsets.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (offsets[mid] <= byte_offset) lo = mid else hi = mid;
    }
    return lo + 1; // 1-based line number
}

fn tokenLine(tree: *const Ast, offsets: []const usize, tok: Ast.TokenIndex) usize {
    return offsetToLine(offsets, tree.tokenStart(tok));
}

fn countProdLines(source: []const u8, tree: *const Ast, offsets: []const usize, test_spans: []const Span) usize {
    const total = offsets.len;
    if (source.len == 0) return 0;
    var test_lines: usize = 0;
    for (test_spans) |s| {
        const l0 = tokenLine(tree, offsets, s.first);
        const l1 = tokenLine(tree, offsets, s.last);
        test_lines += l1 - l0 + 1;
    }
    return total -| test_lines;
}

fn lineText(source: []const u8, offsets: []const usize, line_1: usize) []const u8 {
    if (line_1 == 0 or line_1 > offsets.len) return "";
    const start = offsets[line_1 - 1];
    const end = if (line_1 < offsets.len) offsets[line_1] else source.len;
    return std.mem.trimEnd(u8, source[start..end], "\r\n");
}

fn isAllowed(source: []const u8, offsets: []const usize, line_1: usize, rule: Rule) bool {
    var needle_buf: [64]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "kiln-lint: allow({s})", .{rule.name()}) catch return false;
    if (std.mem.find(u8, lineText(source, offsets, line_1), needle) != null) return true;
    var cur = line_1;
    var looked: usize = 0;
    while (cur > 1 and looked < 3) : (looked += 1) {
        cur -= 1;
        const txt = std.mem.trim(u8, lineText(source, offsets, cur), " \t");
        if (std.mem.find(u8, txt, needle) != null) return true;
        if (!std.mem.startsWith(u8, txt, "//")) break;
    }
    return false;
}

fn report(
    out: *std.Io.Writer,
    stats: *Stats,
    source: []const u8,
    offsets: []const usize,
    path: []const u8,
    line_1: usize,
    rule: Rule,
    comptime fmt: []const u8,
    args: anytype,
) !void {
    if (isAllowed(source, offsets, line_1, rule)) return;
    stats.violations += 1;
    try out.print("{s}:{d}: [{s}] ", .{ path, line_1, rule.name() });
    try out.print(fmt, args);
    try out.writeByte('\n');
}

fn checkBareUnions(
    path: []const u8,
    source: []const u8,
    tree: *const Ast,
    offsets: []const usize,
    test_spans: []const Span,
    stats: *Stats,
    out: *std.Io.Writer,
) !void {
    const tags = tree.nodes.items(.tag);
    for (tags, 0..) |tag, idx| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(idx));
        switch (tag) {
            .container_decl, .container_decl_trailing, .container_decl_two, .container_decl_two_trailing => {},
            else => continue,
        }
        var buf: [2]Ast.Node.Index = undefined;
        const decl = tree.fullContainerDecl(&buf, node) orelse continue;
        if (tree.tokenTag(decl.ast.main_token) != .keyword_union) continue;
        if (inAnySpan(decl.ast.main_token, test_spans)) continue;
        if (decl.layout_token) |lt| {
            const ltag = tree.tokenTag(lt);
            if (ltag == .keyword_extern or ltag == .keyword_packed) continue;
        }
        const line = tokenLine(tree, offsets, decl.ast.main_token);
        try report(out, stats, source, offsets, path, line, .@"no-bare-union", "use a discriminated union (`union(enum)` / `union(Tag)`) instead of bare `union`", .{});
    }
}

fn isHotGfx(path: []const u8) bool {
    return std.mem.eql(u8, path, "src/gfx/renderer.zig") or
        std.mem.eql(u8, path, "src/gfx/textures.zig") or
        std.mem.eql(u8, path, "src/gfx/pass.zig") or
        std.mem.eql(u8, path, "src/gfx/viewport.zig");
}

fn isAndroidReachable(path: []const u8) bool {
    return std.mem.startsWith(u8, path, "src/layout/") or
        std.mem.startsWith(u8, path, "src/gfx/") or
        std.mem.startsWith(u8, path, "src/text/") or
        std.mem.startsWith(u8, path, "src/behaviors/") or
        std.mem.startsWith(u8, path, "src/json/") or
        std.mem.eql(u8, path, "src/host/host.zig") or
        std.mem.eql(u8, path, "src/motion.zig") or
        std.mem.eql(u8, path, "src/loop.zig") or
        std.mem.eql(u8, path, "src/tmp_name.zig") or
        std.mem.eql(u8, path, "src/core.zig") or
        std.mem.eql(u8, path, "src/root.zig");
}

fn checkForbiddenTokens(
    path: []const u8,
    source: []const u8,
    tree: *const Ast,
    offsets: []const usize,
    test_spans: []const Span,
    stats: *Stats,
    out: *std.Io.Writer,
) !void {
    const is_hot_gfx = isHotGfx(path);
    const is_android = isAndroidReachable(path);
    const tok_tags = tree.tokens.items(.tag);
    for (tok_tags, 0..) |tt, raw_i| {
        const tok: Ast.TokenIndex = @intCast(raw_i);
        if (inAnySpan(tok, test_spans)) continue;
        if (tt == .keyword_threadlocal) {
            try report(out, stats, source, offsets, path, tokenLine(tree, offsets, tok), .@"no-threadlocal", "Zig `threadlocal` breaks Android API < 29 shared libraries", .{});
        } else if (tt == .identifier) {
            const slice = tree.tokenSlice(tok);
            if (is_hot_gfx and std.mem.eql(u8, slice, "glGetError")) {
                try report(out, stats, source, offsets, path, tokenLine(tree, offsets, tok), .@"no-gl-get-error-hot", "`glGetError` stalls mobile/tiled GPUs in hot renderer/texture/pass/viewport paths", .{});
            }
            if (is_android and std.mem.eql(u8, slice, "getCurrentId")) {
                try report(out, stats, source, offsets, path, tokenLine(tree, offsets, tok), .@"no-android-tls-std", "`getCurrentId` pulls native ELF TLS on Android API < 29; use `src/tmp_name.zig` instead", .{});
            }
            if (is_android and std.mem.eql(u8, slice, "Threaded") and raw_i >= 2 and
                tok_tags[raw_i - 1] == .period and
                tok_tags[raw_i - 2] == .identifier and std.mem.eql(u8, tree.tokenSlice(tok - 2), "Io"))
            {
                try report(out, stats, source, offsets, path, tokenLine(tree, offsets, tok), .@"no-android-tls-std", "`std.Io.Threaded` pulls native ELF TLS on Android API < 29", .{});
            }
            if (std.mem.eql(u8, slice, "print") and raw_i >= 4 and
                tok_tags[raw_i - 1] == .period and
                tok_tags[raw_i - 2] == .identifier and std.mem.eql(u8, tree.tokenSlice(tok - 2), "debug") and
                tok_tags[raw_i - 3] == .period and
                tok_tags[raw_i - 4] == .identifier and std.mem.eql(u8, tree.tokenSlice(tok - 4), "std"))
            {
                try report(out, stats, source, offsets, path, tokenLine(tree, offsets, tok), .@"no-debug-print", "avoid `std.debug.print` in `src/` production code", .{});
            }
        }
    }
}

const FnMetrics = struct {
    lines: usize,
    branches: usize,
    max_nesting: usize,
};

fn measureFunction(tree: *const Ast, offsets: []const usize, fn_node: Ast.Node.Index, body_node: Ast.Node.Index, fn_spans: []const Span) FnMetrics {
    const fn_first = tree.firstToken(fn_node);
    const body_first = tree.firstToken(body_node);
    const body_last = tree.lastToken(body_node);
    const l0 = tokenLine(tree, offsets, fn_first);
    const l1 = tokenLine(tree, offsets, body_last);

    const tok_tags = tree.tokens.items(.tag);
    var branches: usize = 0;
    var depth: usize = 0;
    var max_depth: usize = 0;
    var ctrl_stack: [64]bool = @splat(false);
    var brace_level: usize = 0;
    var pending_ctrl = false;

    var tok = body_first + 1;
    while (tok < body_last) : (tok += 1) {
        if (nestedFnEnd(tok, fn_first, body_last, fn_spans)) |skip_to| {
            tok = skip_to;
            continue;
        }
        switch (tok_tags[tok]) {
            .keyword_if, .keyword_switch, .keyword_catch, .keyword_orelse => {
                branches += 1;
                pending_ctrl = true;
            },
            .keyword_for, .keyword_while, .keyword_else => {
                pending_ctrl = true;
            },
            .semicolon => pending_ctrl = false,
            .l_brace => {
                if (brace_level < ctrl_stack.len) ctrl_stack[brace_level] = pending_ctrl;
                if (pending_ctrl) {
                    depth += 1;
                    max_depth = @max(max_depth, depth);
                }
                brace_level += 1;
                pending_ctrl = false;
            },
            .r_brace => {
                if (brace_level > 0) {
                    brace_level -= 1;
                    if (brace_level < ctrl_stack.len and ctrl_stack[brace_level]) {
                        depth -|= 1;
                        ctrl_stack[brace_level] = false;
                    }
                }
                pending_ctrl = false;
            },
            else => {},
        }
    }
    return .{ .lines = l1 - l0 + 1, .branches = branches, .max_nesting = max_depth };
}

fn nestedFnEnd(tok: Ast.TokenIndex, outer_first: Ast.TokenIndex, outer_last: Ast.TokenIndex, fn_spans: []const Span) ?Ast.TokenIndex {
    for (fn_spans) |s| {
        if (s.first > outer_first and s.last < outer_last and tok == s.first) return s.last;
    }
    return null;
}

fn checkFunctions(
    path: []const u8,
    source: []const u8,
    tree: *const Ast,
    offsets: []const usize,
    test_spans: []const Span,
    fn_spans: []const Span,
    stats: *Stats,
    out: *std.Io.Writer,
) !void {
    const tags = tree.nodes.items(.tag);
    for (tags, 0..) |tag, idx| {
        if (tag != .fn_decl) continue;
        const node: Ast.Node.Index = @fromBackingInt(@intCast(idx));
        const fn_first = tree.firstToken(node);
        if (inAnySpan(fn_first, test_spans)) continue;

        const pair = tree.nodeData(node).node_and_node;
        var proto_buf: [1]Ast.Node.Index = undefined;
        const proto = tree.fullFnProto(&proto_buf, pair[0]) orelse continue;
        const fn_name = if (proto.name_token) |nt| tree.tokenSlice(nt) else "<anon>";
        const line = tokenLine(tree, offsets, fn_first);

        const m = measureFunction(tree, offsets, node, pair[1], fn_spans);
        stats.prod_fns += 1;
        stats.total_branches += m.branches;
        stats.max_fn_lines = @max(stats.max_fn_lines, m.lines);
        stats.max_fn_branches = @max(stats.max_fn_branches, m.branches);
        stats.max_fn_nesting = @max(stats.max_fn_nesting, m.max_nesting);

        if (m.lines > MAX_FN_LINES) {
            try report(out, stats, source, offsets, path, line, .@"max-fn-lines", "`{s}` is {d} lines (limit {d})", .{ fn_name, m.lines, MAX_FN_LINES });
        }
        if (m.branches > MAX_FN_BRANCHES) {
            try report(out, stats, source, offsets, path, line, .@"max-fn-branches", "`{s}` has {d} branches (limit {d})", .{ fn_name, m.branches, MAX_FN_BRANCHES });
        }
        if (m.max_nesting > MAX_FN_NESTING) {
            try report(out, stats, source, offsets, path, line, .@"max-fn-nesting", "`{s}` reaches control-flow nesting {d} (limit {d})", .{ fn_name, m.max_nesting, MAX_FN_NESTING });
        }
    }
}
