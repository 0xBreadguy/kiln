//! Complete-input JSON cursor for schema-directed readers. Borrow unescaped
//! strings; decode escaped strings into their final destination on demand.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const Error = Allocator.Error || error{ SyntaxError, UnexpectedEndOfInput, DuplicateField, StringTooLong };

pub fn floatToIntClamped(comptime T: type, f: f64) ?T {
    if (!std.math.isFinite(f)) return null;
    const min_f: f64 = @floatFromInt(std.math.minInt(T));
    const max_f: f64 = @floatFromInt(std.math.maxInt(T));
    if (f <= min_f) return std.math.minInt(T);
    if (f >= max_f) return std.math.maxInt(T);
    return @intFromFloat(f);
}

pub const String = struct {
    raw: []const u8 = "",
    len: usize = 0,

    pub fn copy(self: String, out: []u8) void {
        if (self.raw.len == self.len) {
            @memcpy(out, self.raw);
        } else self.decode(out);
    }

    noinline fn decode(self: String, out: []u8) void {
        var src = self.raw;
        var dst = out;
        while (std.mem.findScalar(u8, src, '\\')) |i| {
            @memcpy(dst[0..i], src[0..i]);
            const e = escape(src[i + 1 ..]) catch unreachable;
            const n = std.unicode.utf8Encode(e.code, dst[i..]) catch unreachable;
            src = src[i + 1 + e.used ..];
            dst = dst[i + n ..];
        }
        @memcpy(dst, src);
    }

    /// Decodes escaped strings into `buf`, returning `error.StringTooLong` if `self.len > buf.len`.
    pub fn view(self: String, buf: []u8) error{StringTooLong}![]const u8 {
        if (self.raw.len == self.len) return self.raw;
        if (self.len > buf.len) return error.StringTooLong;
        const out = buf[0..self.len];
        self.decode(out);
        return out;
    }

    pub fn dupe(self: String, a: Allocator) Error![]u8 {
        const out = try a.alloc(u8, self.len);
        self.copy(out);
        return out;
    }
};

const Escape = struct { code: u21, used: usize };

fn hex4(s: []const u8) Error!u16 {
    if (s.len < 4) return error.UnexpectedEndOfInput;
    var n: u16 = 0;
    for (s[0..4]) |c| {
        const digit: u16 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return error.SyntaxError,
        };
        n = n * 16 + digit;
    }
    return n;
}

fn escape(s: []const u8) Error!Escape {
    if (s.len == 0) return error.UnexpectedEndOfInput;
    return .{ .used = 1, .code = switch (s[0]) {
        '"', '\\', '/' => s[0],
        'b' => 8,
        'f' => 12,
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'u' => {
            const hi = try hex4(s[1..]);
            if (hi < 0xd800 or hi > 0xdfff) return .{ .code = hi, .used = 5 };
            if (hi >= 0xdc00) return error.SyntaxError;
            if (s.len < 7) return if (s.len > 5 and s[5] != '\\') error.SyntaxError else error.UnexpectedEndOfInput;
            if (s[5] != '\\' or s[6] != 'u') return error.SyntaxError;
            const lo = try hex4(s[7..]);
            if (lo < 0xdc00 or lo > 0xdfff) return error.SyntaxError;
            return .{ .code = 0x10000 + ((@as(u21, hi) - 0xd800) << 10) + lo - 0xdc00, .used = 11 };
        },
        else => return error.SyntaxError,
    } };
}

const ExtraKeys = struct {
    const Key = struct { text: []const u8, owned: bool };
    small: [8]Key = undefined,
    len: usize = 0,
    map: std.StringHashMapUnmanaged(bool) = .empty,

    fn add(self: *ExtraKeys, a: Allocator, s: String) Error!void {
        const owned = s.raw.len != s.len;
        const text = if (owned) try s.dupe(a) else s.raw;
        errdefer if (owned) a.free(text);
        if (self.len == self.small.len and self.map.capacity() == 0) {
            try self.map.ensureTotalCapacity(a, 16);
            for (self.small) |k| self.map.putAssumeCapacityNoClobber(k.text, k.owned);
            self.len = 0;
        }
        if (self.map.capacity() != 0) {
            const entry = try self.map.getOrPut(a, text);
            if (entry.found_existing) return error.DuplicateField;
            entry.value_ptr.* = owned;
        } else {
            for (self.small[0..self.len]) |k| {
                if (std.mem.eql(u8, text, k.text)) return error.DuplicateField;
            }
            self.small[self.len] = .{ .text = text, .owned = owned };
            self.len += 1;
        }
    }

    fn deinit(self: *ExtraKeys, a: Allocator) void {
        if (self.map.capacity() != 0) {
            var it = self.map.iterator();
            while (it.next()) |kv| if (kv.value_ptr.*) a.free(kv.key_ptr.*);
            self.map.deinit(a);
        } else {
            for (self.small[0..self.len]) |k| if (k.owned) a.free(k.text);
        }
    }
};

pub const Object = struct {
    first: bool = true,
    seen: u64 = 0,
    extra: ExtraKeys = .{},

    pub fn deinit(self: *Object, a: Allocator) void {
        self.extra.deinit(a);
    }
};

pub const Array = struct { first: bool = true };

const Number = struct {
    const decimal_powers = [16]f64{ 1, 10, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15 };
    raw: []const u8,
    magnitude: u64,
    negative: bool,
    float: bool,
    fractional_digits: usize,

    fn int(self: Number) ?i64 {
        if (self.float or self.raw.len - @intFromBool(self.negative) > 19) return null;
        if (self.negative and self.magnitude == 1 << 63) return std.math.minInt(i64);
        const m = std.math.cast(i64, self.magnitude) orelse return null;
        return if (self.negative) -m else m;
    }

    fn unsigned(self: Number) ?u64 {
        if (self.negative) return null;
        if (self.raw.len < 20) return self.magnitude;
        return std.fmt.parseInt(u64, self.raw, 10) catch null;
    }

    fn real(self: Number) ?f64 {
        if (!self.float) if (self.int()) |n| return @floatFromInt(n);
        const separators: usize = 1 + @as(usize, @intFromBool(self.negative));
        if (self.float and self.fractional_digits < decimal_powers.len and self.raw.len <= 15 + separators) {
            const f = @as(f64, @floatFromInt(self.magnitude)) / decimal_powers[self.fractional_digits];
            return if (self.negative) -f else f;
        }
        const f = std.fmt.parseFloat(f64, self.raw) catch unreachable;
        return if (std.math.isFinite(f)) f else null;
    }
};

fn FieldMap(comptime E: type) type {
    return struct {
        const info = @typeInfo(E).@"enum";
        const keys = std.StaticStringMap(E).initEnum();
        const max_len = keys.max_len;

        const Match = struct { which: E, len: usize };

        fn match(bytes: []const u8) ?Match {
            if (bytes.len == 0) return null;
            comptime var seen: u256 = 0;
            inline for (info.field_names) |name| {
                const first = name[0];
                const bit = @as(u256, 1) << first;
                if (comptime seen & bit == 0) {
                    seen |= bit;
                    if (bytes[0] == first) {
                        inline for (info.field_names, info.field_values) |cname, cval| {
                            if (comptime cname[0] == first) {
                                const spelling = cname ++ "\"";
                                if (bytes.len >= spelling.len and std.mem.eql(u8, bytes[0..spelling.len], spelling)) {
                                    return .{ .which = @fromBackingInt(@as(info.tag_type, cval)), .len = spelling.len };
                                }
                            }
                        }
                        return null;
                    }
                }
            }
            return null;
        }
    };
}

pub const Cursor = struct {
    a: Allocator,
    rest: []const u8,

    inline fn peek(self: *const Cursor) u8 {
        return if (self.rest.len != 0) self.rest[0] else 0;
    }

    inline fn take(self: *Cursor, n: usize) void {
        self.rest = self.rest[n..];
    }

    pub inline fn space(self: *Cursor) void {
        const b = self.peek();
        if (b == ' ' or b == '\t' or b == '\r' or b == '\n') self.whitespace();
    }

    noinline fn whitespace(self: *Cursor) void {
        var i: usize = 1;
        while (i < self.rest.len) : (i += 1) {
            switch (self.rest[i]) {
                ' ', '\t', '\r', '\n' => {},
                else => break,
            }
        }
        self.take(i);
    }

    inline fn eat(self: *Cursor, b: u8) bool {
        if (self.peek() != b) return false;
        self.take(1);
        return true;
    }

    fn unexpected(self: *const Cursor) Error {
        return if (self.rest.len == 0) error.UnexpectedEndOfInput else error.SyntaxError;
    }

    pub fn finish(self: *Cursor) Error!void {
        self.space();
        if (self.rest.len != 0) return error.SyntaxError;
    }

    /// At a value boundary (whitespace already consumed).
    pub fn begin(self: *Cursor, b: u8) Error!bool {
        if (self.eat(b)) return true;
        try self.skip();
        return false;
    }

    fn next(self: *Cursor, first: *bool, end: u8) Error!bool {
        self.space();
        if (self.eat(end)) return false;
        if (first.*) {
            first.* = false;
        } else {
            if (!self.eat(',')) return self.unexpected();
            self.space();
        }
        return true;
    }

    fn nextKey(self: *Cursor, obj: *Object) Error!bool {
        const bytes = self.rest;
        if (!obj.first and bytes.len >= 2 and bytes[0] == ',' and bytes[1] == '"') {
            self.take(2);
            return true;
        }
        if (!try self.next(&obj.first, '}')) return false;
        if (!self.eat('"')) return self.unexpected();
        return true;
    }

    pub fn nextElement(self: *Cursor, arr: *Array) Error!bool {
        return self.next(&arr.first, ']');
    }

    fn colon(self: *Cursor) Error!void {
        if (!self.eat(':')) {
            self.space();
            if (!self.eat(':')) return self.unexpected();
        }
        self.space();
    }

    fn key(self: *Cursor, obj: *Object) Error!?String {
        if (!try self.nextKey(obj)) return null;
        const s = try self.stringBody();
        try self.colon();
        return s;
    }

    fn mark(obj: *Object, which: anytype) Error!void {
        comptime std.debug.assert(@typeInfo(@TypeOf(which)).@"enum".field_names.len <= 64);
        const bit = @as(u64, 1) << @as(u6, @intCast(@backingInt(which)));
        if ((obj.seen & bit) != 0) return error.DuplicateField;
        obj.seen |= bit;
    }

    pub fn field(self: *Cursor, comptime E: type, obj: *Object) Error!?E {
        const map = FieldMap(E);
        while (try self.nextKey(obj)) {
            if (map.match(self.rest)) |m| {
                self.take(m.len);
                try self.colon();
                try mark(obj, m.which);
                return m.which;
            }
            const s = try self.stringBody();
            try self.colon();
            if (s.raw.len != s.len and s.len <= map.max_len) {
                var buf: [map.max_len]u8 = undefined;
                if (map.keys.get(try s.view(&buf))) |which| {
                    try mark(obj, which);
                    return which;
                }
            }
            try obj.extra.add(self.a, s);
            try self.skip();
        }
        return null;
    }

    inline fn asciiStop(comptime n: usize, ptr: [*]const u8) usize {
        const V = @Vector(n, u8);
        const Mask = @Int(.unsigned, n);
        const v = @as(*align(1) const V, @ptrCast(ptr)).*;
        const bits: Mask = @as(Mask, @bitCast(v == @as(V, @splat('"')))) |
            @as(Mask, @bitCast(v == @as(V, @splat('\\')))) |
            @as(Mask, @bitCast(@as(@Vector(n, i8), @bitCast(v)) < @as(@Vector(n, i8), @splat(32))));
        return if (comptime @import("builtin").target.cpu.arch.endian() == .little) @ctz(bits) else @clz(bits);
    }

    inline fn asciiRun(bytes: []const u8) usize {
        var i: usize = 0;
        if (comptime (std.simd.suggestVectorLength(u8) orelse 0) >= 32) {
            while (bytes.len - i >= 32) : (i += 32) {
                const n = asciiStop(32, bytes.ptr + i);
                if (n != 32) return i + n;
            }
        }
        while (bytes.len - i >= 16) : (i += 16) {
            const n = asciiStop(16, bytes.ptr + i);
            if (n != 16) return i + n;
        }
        while (i < bytes.len) : (i += 1) {
            const b = bytes[i];
            if (@as(i8, @bitCast(b)) < 32 or b == '"' or b == '\\') break;
        }
        return i;
    }

    fn stringBody(self: *Cursor) Error!String {
        const bytes = self.rest;
        const i = asciiRun(bytes);
        if (i == bytes.len) return error.UnexpectedEndOfInput;
        if (bytes[i] == '"') {
            self.take(i + 1);
            return .{ .raw = bytes[0..i], .len = i };
        }
        return self.stringSlow(i);
    }

    noinline fn stringSlow(self: *Cursor, start: usize) Error!String {
        const bytes = self.rest;
        var i = start;
        var removed: usize = 0;
        while (i < bytes.len) {
            const b = bytes[i];
            switch (b) {
                '"' => {
                    self.take(i + 1);
                    return .{ .raw = bytes[0..i], .len = i - removed };
                },
                '\\' => {
                    const e = try escape(bytes[i + 1 ..]);
                    i += 1 + e.used;
                    removed += 1 + e.used - (std.unicode.utf8CodepointSequenceLength(e.code) catch unreachable);
                },
                0...31 => return error.SyntaxError,
                128...255 => {
                    const n = std.unicode.utf8ByteSequenceLength(b) catch return error.SyntaxError;
                    if (bytes.len - i < n) return error.UnexpectedEndOfInput;
                    _ = std.unicode.utf8Decode(bytes[i..][0..n]) catch return error.SyntaxError;
                    i += n;
                },
                else => unreachable,
            }
            i += asciiRun(bytes[i..]);
        }
        return error.UnexpectedEndOfInput;
    }

    pub fn text(self: *Cursor) Error!String {
        if (self.eat('"')) return self.stringBody();
        try self.skip();
        return .{};
    }

    pub fn optString(self: *Cursor) Error!?[]u8 {
        const s = try self.text();
        if (s.len == 0) return null;
        return try s.dupe(self.a);
    }

    pub fn string(self: *Cursor) Error![]u8 {
        return (try self.optString()) orelse &.{};
    }

    fn literal(self: *Cursor, comptime value: []const u8) Error!void {
        if (!std.mem.startsWith(u8, self.rest, value)) {
            if (std.mem.startsWith(u8, value, self.rest)) return error.UnexpectedEndOfInput;
            return error.SyntaxError;
        }
        self.take(value.len);
    }

    pub fn boolean(self: *Cursor) Error!?bool {
        switch (self.peek()) {
            't' => {
                try self.literal("true");
                return true;
            },
            'f' => {
                try self.literal("false");
                return false;
            },
            else => {
                try self.skip();
                return null;
            },
        }
    }

    inline fn isDigit(b: u8) bool {
        return b -% '0' <= 9;
    }

    inline fn byte(bytes: []const u8, i: usize) u8 {
        return if (i < bytes.len) bytes[i] else 0;
    }

    inline fn scanDigits(bytes: []const u8, i: *usize, value: *u64) void {
        while (i.* < bytes.len) : (i.* += 1) {
            const d = bytes[i.*] -% '0';
            if (d > 9) break;
            value.* = value.* *% 10 +% d;
        }
    }

    fn eofOrSyntax(bytes: []const u8, i: usize) Error {
        return if (i == bytes.len) error.UnexpectedEndOfInput else error.SyntaxError;
    }

    fn number(self: *Cursor) Error!Number {
        const bytes = self.rest;
        const neg = bytes[0] == '-';
        var i: usize = @intFromBool(neg);
        var magnitude: u64 = 0;
        var float = false;
        var frac: usize = 0;
        if (byte(bytes, i) == '0') {
            i += 1;
            if (isDigit(byte(bytes, i))) return error.SyntaxError;
            float = neg;
        } else {
            const start = i;
            scanDigits(bytes, &i, &magnitude);
            if (i == start) return eofOrSyntax(bytes, i);
        }
        if (byte(bytes, i) == '.') {
            i += 1;
            const start = i;
            scanDigits(bytes, &i, &magnitude);
            if (i == start) return eofOrSyntax(bytes, i);
            frac = i - start;
            float = true;
        }
        if (byte(bytes, i) | 0x20 == 'e') {
            i += 1;
            const sign = byte(bytes, i);
            if (sign == '-' or sign == '+') i += 1;
            const start = i;
            while (isDigit(byte(bytes, i))) : (i += 1) {}
            if (i == start) return eofOrSyntax(bytes, i);
            frac = std.math.maxInt(usize);
            float = true;
        }
        self.take(i);
        return .{ .raw = bytes[0..i], .magnitude = magnitude, .negative = neg, .float = float, .fractional_digits = frac };
    }

    fn optNumber(self: *Cursor) Error!?Number {
        switch (self.peek()) {
            '-', '0'...'9' => return try self.number(),
            else => {
                try self.skip();
                return null;
            },
        }
    }

    inline fn isDelim(b: u8) bool {
        return b == ',' or b == ']' or b == '}';
    }

    inline fn smallUnsigned(self: *Cursor) ?u16 {
        const s = self.rest;
        if (s.len < 4) return null;
        const d0 = s[0] -% '0';
        if (d0 > 9) return null;
        var v: u16 = d0;
        inline for (1..4) |n| {
            if (isDelim(s[n])) {
                self.take(n);
                return v;
            }
            if (n == 1 and d0 == 0 or n == 3) return null;
            const d = s[n] -% '0';
            if (d > 9) return null;
            v = v * 10 + d;
        }
        return null;
    }

    pub fn uint(self: *Cursor, comptime T: type, comptime limit: T) Error!?T {
        if (self.smallUnsigned()) |v| return @intCast(@min(v, limit));
        const n = (try self.optNumber()) orelse return null;
        const value: u64 = if (n.float) blk: {
            const f = n.real() orelse return null;
            if (f < 0) return null;
            break :blk floatToIntClamped(u64, f) orelse return null;
        } else n.unsigned() orelse return null;
        return @intCast(@min(value, limit));
    }

    pub fn strictU16(self: *Cursor) Error!?u16 {
        const n = (try self.optNumber()) orelse return null;
        return std.math.cast(u16, n.int() orelse return null);
    }

    pub fn signed(self: *Cursor, comptime T: type) Error!?T {
        const n = (try self.optNumber()) orelse return null;
        if (n.float) return floatToIntClamped(T, n.real() orelse return null);
        const value = n.int() orelse return null;
        return @intCast(std.math.clamp(value, std.math.minInt(T), std.math.maxInt(T)));
    }

    pub fn real(self: *Cursor) Error!?f64 {
        const n = (try self.optNumber()) orelse return null;
        return n.real();
    }

    pub fn real32(self: *Cursor) Error!?f32 {
        const f = (try self.real()) orelse return null;
        const v: f32 = @floatCast(f);
        return if (std.math.isFinite(v)) v else null;
    }

    pub fn rgbByte(self: *Cursor) Error!?u8 {
        if (self.smallUnsigned()) |v| return @intCast(@min(v, 255));
        const n = (try self.optNumber()) orelse return null;
        if (n.float) return floatToIntClamped(u8, n.real() orelse return null);
        return @intCast(std.math.clamp(n.int() orelse return null, 0, 255));
    }

    pub fn skip(self: *Cursor) Error!void {
        switch (self.peek()) {
            '{', '[' => try self.skipContainers(),
            else => try self.skipScalar(),
        }
    }

    fn skipScalar(self: *Cursor) Error!void {
        switch (self.peek()) {
            '"' => {
                self.take(1);
                _ = try self.stringBody();
            },
            'n' => try self.literal("null"),
            'f' => try self.literal("false"),
            't' => try self.literal("true"),
            '-', '0'...'9' => _ = try self.number(),
            else => return self.unexpected(),
        }
    }

    noinline fn skipContainers(self: *Cursor) Error!void {
        const Frame = union(enum) { object: Object, array: Array };
        var stack_buf: [16 * @sizeOf(Frame) * 2]u8 align(@alignOf(Frame)) = undefined;
        var local: std.heap.BufferFirstAllocator = .init(&stack_buf, self.a);
        const a = local.allocator();
        var stack: std.ArrayList(Frame) = .empty;
        defer {
            for (stack.items) |*f| if (f.* == .object) f.object.deinit(self.a);
            stack.deinit(a);
        }
        while (true) {
            switch (self.peek()) {
                '{' => {
                    try stack.append(a, .{ .object = .{} });
                    self.take(1);
                },
                '[' => {
                    try stack.append(a, .{ .array = .{} });
                    self.take(1);
                },
                else => try self.skipScalar(),
            }
            while (stack.items.len != 0) {
                switch (stack.items[stack.items.len - 1]) {
                    .object => |*obj| {
                        if (try self.key(obj)) |s| {
                            try obj.extra.add(self.a, s);
                            break;
                        }
                        obj.deinit(self.a);
                    },
                    .array => |*arr| if (try self.nextElement(arr)) break,
                }
                _ = stack.pop();
            } else return;
        }
    }
};

test "json_cursor parses schema fields, skips unknown nested objects, decodes surrogate pairs, rejects duplicates" {
    const Field = enum { op, label, value, count, flag };
    const input =
        \\{"op":"act","unknown":{"nested":[1,2,{"deep":true}]},"label":"Hi \uD83C\uDF5E","value":85.5,"count":12,"flag":true}
    ;
    var cur = Cursor{ .a = std.testing.allocator, .rest = input };
    cur.space();
    try std.testing.expect(try cur.begin('{'));
    var obj = Object{};
    defer obj.deinit(std.testing.allocator);

    var op_buf: [16]u8 = undefined;
    var op_str: []const u8 = "";
    var label_owned: ?[]u8 = null;
    defer if (label_owned) |l| std.testing.allocator.free(l);
    var val: f32 = 0;
    var count: u32 = 0;
    var flag = false;

    while (try cur.field(Field, &obj)) |f| switch (f) {
        .op => op_str = try (try cur.text()).view(&op_buf),
        .label => label_owned = try cur.optString(),
        .value => val = (try cur.real32()) orelse 0,
        .count => count = (try cur.uint(u32, 1000)) orelse 0,
        .flag => flag = (try cur.boolean()) orelse false,
    };
    try cur.finish();

    try std.testing.expectEqualStrings("act", op_str);
    try std.testing.expectEqualStrings("Hi \u{1F35E}", label_owned.?);
    try std.testing.expectApproxEqAbs(@as(f32, 85.5), val, 1e-4);
    try std.testing.expectEqual(@as(u32, 12), count);
    try std.testing.expect(flag);

    const initTestObj = struct {
        fn open(rest: []const u8, expected: Field) !struct { cur: Cursor, obj: Object } {
            var c = Cursor{ .a = std.testing.allocator, .rest = rest };
            var o = Object{};
            errdefer o.deinit(std.testing.allocator);
            try std.testing.expect(try c.begin('{'));
            try std.testing.expectEqual(@as(?Field, expected), try c.field(Field, &o));
            return .{ .cur = c, .obj = o };
        }
    }.open;

    // Duplicate field rejected
    var dup = try initTestObj("{\"op\":\"a\",\"op\":\"b\"}", .op);
    defer dup.obj.deinit(std.testing.allocator);
    _ = try dup.cur.text();
    try std.testing.expectError(error.DuplicateField, dup.cur.field(Field, &dup.obj));

    // Oversized escaped string returns StringTooLong instead of overflowing stack buffer
    var long = try initTestObj("{\"op\":\"\\u0041ABCDEFGHIJKLMNOPQRSTUVWXYZ\"}", .op);
    defer long.obj.deinit(std.testing.allocator);
    var tiny_buf: [8]u8 = undefined;
    try std.testing.expectError(error.StringTooLong, (try long.cur.text()).view(&tiny_buf));

    // Finite f64 values that overflow f32 must return null instead of +/-inf; 20-digit ints parse as f64.
    var inf = try initTestObj("{\"value\":1e100}", .value);
    defer inf.obj.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(?f32, null), try inf.cur.real32());
    var big_int = try initTestObj("{\"value\":10000000000000000000}", .value);
    defer big_int.obj.deinit(std.testing.allocator);
    try std.testing.expectApproxEqAbs(@as(f64, 1e19), (try big_int.cur.real()).?, 1e5);
    inline for (.{ .{ "{\"op\":\"\\uD83C\"}", error.SyntaxError }, .{ "{\"op\":\"\\uD83C", error.UnexpectedEndOfInput } }) |case| {
        var s = try initTestObj(case[0], .op);
        defer s.obj.deinit(std.testing.allocator);
        try std.testing.expectError(case[1], s.cur.text());
    }
    try std.testing.expectEqual(@as(?i64, 0), floatToIntClamped(i64, -0.0));
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), floatToIntClamped(u64, 1e30));
    try std.testing.expectEqual(@as(?i64, null), floatToIntClamped(i64, std.math.nan(f64)));
    var extra = Cursor{ .a = std.testing.allocator, .rest = "{\"k0\":0,\"k1\":1,\"k2\":2,\"k3\":3,\"k4\":4,\"k5\":5,\"k6\":6,\"k7\":7,\"k8\":8,\"k8\":9}" };
    var extra_obj = Object{};
    defer extra_obj.deinit(std.testing.allocator);
    try std.testing.expect(try extra.begin('{'));
    try std.testing.expectError(error.DuplicateField, extra.field(Field, &extra_obj));
}
