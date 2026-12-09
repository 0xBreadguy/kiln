//! Complete-input JSON tokenizer. With alloc_if_needed, unescaped strings and numbers borrow
//! their source bytes. With alloc_always, the caller owns the copies.
//! The standard scanner handles UTF-8, escapes and surrogate pairs.
const std = @import("std");
const Token = std.json.Token;
const Allocator = std.mem.Allocator;
const State = enum(u8) { root, end, key_or_end, key, colon, object_tail, value_or_end, value, array_tail };

pub const Scanner = struct {
    bytes: []const u8,
    pos: usize = 0,
    state: State = .root,
    depth: usize = 0,
    parents: [16]State = undefined,
    deep_parents: std.ArrayList(State) = .empty,

    pub const NextError = std.json.Scanner.NextError;
    pub const PeekError = std.json.Scanner.PeekError;
    pub const AllocError = std.json.Scanner.AllocError;

    pub fn deinit(self: *Scanner, a: Allocator) void {
        self.deep_parents.deinit(a);
    }

    fn enter(self: *Scanner, a: Allocator, state: State) AllocError!void {
        if (self.depth < self.parents.len) {
            self.parents[self.depth] = self.state;
        } else try self.deep_parents.append(a, self.state);
        self.depth += 1;
        self.state = state;
    }

    fn leave(self: *Scanner) void {
        self.depth -= 1;
        self.state = if (self.depth < self.parents.len) self.parents[self.depth] else self.deep_parents.pop().?;
    }

    inline fn peek(self: *const Scanner) u8 {
        return if (self.pos < self.bytes.len) self.bytes[self.pos] else 0;
    }

    fn skipWhitespace(self: *Scanner) void {
        while (self.pos < self.bytes.len) : (self.pos += 1) {
            switch (self.bytes[self.pos]) {
                ' ', '\t', '\r', '\n' => {},
                else => break,
            }
        }
    }

    fn string(self: *Scanner, arena: Allocator, when: std.json.AllocWhen, max_len: usize) AllocError!Token {
        const start = self.pos + 1;
        var i = start;
        const Vec = @Vector(16, u8);
        while (self.bytes.len - i >= 16) : (i += 16) {
            const v: Vec = @as(*align(1) const Vec, @ptrCast(self.bytes.ptr + i)).*;
            const stop = @as(u16, @bitCast(v == @as(Vec, @splat('"')))) |
                @as(u16, @bitCast(v == @as(Vec, @splat('\\')))) |
                @as(u16, @bitCast(@as(@Vector(16, i8), @bitCast(v)) < @as(@Vector(16, i8), @splat(32))));
            if (stop != 0) {
                i += if (comptime @import("builtin").target.cpu.arch.endian() == .little) @ctz(stop) else @clz(stop);
                break;
            }
        }
        while (i < self.bytes.len) : (i += 1) {
            const b = self.bytes[i];
            if (b == '"') {
                if (i - start > max_len) return error.ValueTooLong;
                self.pos = i + 1;
                const bytes = self.bytes[start..i];
                return if (when == .alloc_always) .{ .allocated_string = try arena.dupe(u8, bytes) } else .{ .string = bytes };
            }
            if (b < 32) return error.SyntaxError;
            if (b == '\\' or b >= 128) {
                var fallback = std.json.Scanner.initCompleteInput(arena, self.bytes[self.pos..]);
                defer fallback.deinit();
                const token = try fallback.nextAllocMax(arena, when, max_len);
                self.pos += fallback.cursor;
                return switch (token) {
                    .string => |s| if (s.len <= max_len) token else error.ValueTooLong,
                    .allocated_string => token,
                    else => error.SyntaxError,
                };
            }
        }
        return error.UnexpectedEndOfInput;
    }

    inline fn isDigit(b: u8) bool {
        return b -% '0' <= 9;
    }

    fn digits(self: *Scanner) AllocError!void {
        if (!isDigit(self.peek())) return if (self.pos == self.bytes.len) error.UnexpectedEndOfInput else error.SyntaxError;
        while (isDigit(self.peek())) self.pos += 1;
    }

    fn number(self: *Scanner, arena: Allocator, when: std.json.AllocWhen, max_len: usize) AllocError!Token {
        const start = self.pos;
        if (self.peek() == '-') self.pos += 1;
        if (self.peek() == '0') {
            self.pos += 1;
            if (isDigit(self.peek())) return error.SyntaxError;
        } else try self.digits();
        if (self.peek() == '.') {
            self.pos += 1;
            try self.digits();
        }
        if (self.peek() == 'e' or self.peek() == 'E') {
            self.pos += 1;
            if (self.peek() == '+' or self.peek() == '-') self.pos += 1;
            try self.digits();
        }
        if (self.pos - start > max_len) return error.ValueTooLong;
        const bytes = self.bytes[start..self.pos];
        return if (when == .alloc_always) .{ .allocated_number = try arena.dupe(u8, bytes) } else .{ .number = bytes };
    }

    fn literal(self: *Scanner, comptime spelling: []const u8, comptime token: Token) AllocError!Token {
        const remaining = self.bytes[self.pos..];
        if (!std.mem.startsWith(u8, remaining, spelling)) {
            if (std.mem.startsWith(u8, spelling, remaining)) return error.UnexpectedEndOfInput;
            return error.SyntaxError;
        }
        self.pos += spelling.len;
        return token;
    }

    fn advanceDelimiter(self: *Scanner, b: u8) AllocError!?Token {
        switch (self.state) {
            .object_tail, .array_tail => {
                const object = self.state == .object_tail;
                if (b == (if (object) @as(u8, '}') else ']')) {
                    self.pos += 1;
                    self.leave();
                    return if (object) .object_end else .array_end;
                }
                if (b != ',') return error.SyntaxError;
                self.state = if (object) .key else .value;
                self.pos += 1;
                self.skipWhitespace();
            },
            .colon => {
                if (b != ':') return error.SyntaxError;
                self.pos += 1;
                self.skipWhitespace();
            },
            else => {},
        }
        return null;
    }

    pub fn nextAllocMax(self: *Scanner, arena: Allocator, when: std.json.AllocWhen, max_len: usize) AllocError!Token {
        self.skipWhitespace();
        if (self.state == .end) return if (self.pos == self.bytes.len) .end_of_document else error.SyntaxError;
        if (self.pos == self.bytes.len) return error.UnexpectedEndOfInput;
        if (try self.advanceDelimiter(self.peek())) |tok| return tok;
        if (self.pos == self.bytes.len) return error.UnexpectedEndOfInput;

        const b = self.peek();
        switch (self.state) {
            .key_or_end, .key => {
                if (b == '}' and self.state == .key_or_end) {
                    self.pos += 1;
                    self.leave();
                    return .object_end;
                }
                if (b != '"') return error.SyntaxError;
                self.state = .colon;
                return self.string(arena, when, max_len);
            },
            .value_or_end => if (b == ']') {
                self.pos += 1;
                self.leave();
                return .array_end;
            },
            else => {},
        }
        self.state = switch (self.state) {
            .root => .end,
            .colon => .object_tail,
            .value, .value_or_end => .array_tail,
            else => unreachable,
        };
        return self.scanValue(arena, b, when, max_len);
    }

    fn scanValue(self: *Scanner, arena: Allocator, b: u8, when: std.json.AllocWhen, max_len: usize) AllocError!Token {
        return switch (b) {
            '"' => self.string(arena, when, max_len),
            '-', '0'...'9' => self.number(arena, when, max_len),
            't' => self.literal("true", .true),
            'f' => self.literal("false", .false),
            'n' => self.literal("null", .null),
            '{' => blk: {
                try self.enter(arena, .key_or_end);
                self.pos += 1;
                break :blk .object_begin;
            },
            '[' => blk: {
                try self.enter(arena, .value_or_end);
                self.pos += 1;
                break :blk .array_begin;
            },
            else => error.SyntaxError,
        };
    }
};

test "json_scan tokenizes nested objects, SIMD ASCII strings, escapes, and numbers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const src = "{\"long_ascii_key_0123456789\":[\"hello world 0123456789abcdef\",\"a\\nb\",42,-3.5,true,false,null]}";
    var s = Scanner{ .bytes = src };
    defer s.deinit(a);
    try std.testing.expectEqual(Token.object_begin, try s.nextAllocMax(a, .alloc_if_needed, 1024));
    const k = try s.nextAllocMax(a, .alloc_if_needed, 1024);
    try std.testing.expectEqualStrings("long_ascii_key_0123456789", k.string);
    try std.testing.expectEqual(Token.array_begin, try s.nextAllocMax(a, .alloc_if_needed, 1024));
    try std.testing.expectEqualStrings("hello world 0123456789abcdef", (try s.nextAllocMax(a, .alloc_if_needed, 1024)).string);
    try std.testing.expectEqualStrings("a\nb", (try s.nextAllocMax(a, .alloc_if_needed, 1024)).allocated_string);
    try std.testing.expectEqualStrings("42", (try s.nextAllocMax(a, .alloc_if_needed, 1024)).number);
    try std.testing.expectEqualStrings("-3.5", (try s.nextAllocMax(a, .alloc_if_needed, 1024)).number);
    try std.testing.expectEqual(Token.true, try s.nextAllocMax(a, .alloc_if_needed, 1024));
    try std.testing.expectEqual(Token.false, try s.nextAllocMax(a, .alloc_if_needed, 1024));
    try std.testing.expectEqual(Token.null, try s.nextAllocMax(a, .alloc_if_needed, 1024));
    try std.testing.expectEqual(Token.array_end, try s.nextAllocMax(a, .alloc_if_needed, 1024));
    try std.testing.expectEqual(Token.object_end, try s.nextAllocMax(a, .alloc_if_needed, 1024));
    try std.testing.expectEqual(Token.end_of_document, try s.nextAllocMax(a, .alloc_if_needed, 1024));

    const scanAll = struct {
        fn run(src_in: []const u8, al: Allocator) !void {
            var sc = Scanner{ .bytes = src_in };
            defer sc.deinit(al);
            while ((try sc.nextAllocMax(al, .alloc_if_needed, 64)) != .end_of_document) {}
        }
    }.run;
    try scanAll("[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]", a);
    inline for (.{ "[1,]", "{\"a\":1,}", "01" }) |bad| try std.testing.expectError(error.SyntaxError, scanAll(bad, a));
    inline for (.{ "-", "1.", "1e+", "\"abc" }) |bad| try std.testing.expectError(error.UnexpectedEndOfInput, scanAll(bad, a));
}

test "scanner tags identify borrowed input and independently freeable decoded values" {
    const a = std.testing.allocator;
    const input = "[\"ascii\",123,\"café\",\"a\\nb\"]";
    for ([_]std.json.AllocWhen{ .alloc_if_needed, .alloc_always }) |when| {
        var s: Scanner = .{ .bytes = input };
        defer s.deinit(a);
        _ = try s.nextAllocMax(a, when, 16);
        for ([_][]const u8{ "ascii", "123", "café", "a\nb" }, [_]usize{ 2, 9, 14, 22 }, 0..) |expected, offset, i| {
            const token = try s.nextAllocMax(a, when, 16);
            if (when == .alloc_always or i == 3) {
                const bytes = if (i == 1) token.allocated_number else token.allocated_string;
                defer a.free(bytes);
                try std.testing.expect(bytes.ptr != input[offset..].ptr);
                try std.testing.expectEqualStrings(expected, bytes);
            } else {
                const bytes = if (i == 1) token.number else token.string;
                try std.testing.expect(bytes.ptr == input[offset..].ptr);
                try std.testing.expectEqualStrings(expected, bytes);
            }
        }
    }
    var unicode_string: Scanner = .{ .bytes = "\"café\"" };
    try std.testing.expectError(error.ValueTooLong, unicode_string.nextAllocMax(a, .alloc_if_needed, 4));
}
