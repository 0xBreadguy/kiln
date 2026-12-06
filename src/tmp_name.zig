//! TLS-free unique suffixes for atomic temp-file-then-rename writes.
//!
//! `std.Thread.getCurrentId()` caches the thread id in a Zig `threadlocal`, which Zig 0.14.1
//! lowers to native ELF TLS on Android. Bionic only supports ELF TLS from API 29, so any code
//! reachable from an Android runtime path must not call it. Process id + a process-wide atomic
//! sequence number + a nanosecond timestamp keeps temp names unique across threads and processes
//! without touching thread-local storage.
const std = @import("std");
const builtin = @import("builtin");

// `u32`: 32-bit Android (ARMv7) has no 64-bit atomic RMW in Zig 0.14.1; pid + ns disambiguate wrap.
var g_seq = std.atomic.Value(u32).init(0);

pub const Suffix = struct {
    pid: u64,
    seq: u32,
    ns: u64,
};

pub fn next() Suffix {
    return .{
        .pid = processId(),
        .seq = g_seq.fetchAdd(1, .monotonic),
        .ns = @truncate(@as(u128, @bitCast(std.time.nanoTimestamp()))),
    };
}

fn processId() u64 {
    if (builtin.link_libc) return @intCast(std.c.getpid());
    if (builtin.os.tag == .linux) return @intCast(std.os.linux.getpid());
    return 0;
}

test "tmp_name.next yields distinct suffixes on one thread" {
    const a = next();
    const b = next();
    try std.testing.expectEqual(a.pid, b.pid);
    try std.testing.expect(a.seq != b.seq);
}

test "tmp_name.next stays unique across threads" {
    const N = 4;
    const PER = 256;
    var out: [N * PER]u32 = undefined;
    const Worker = struct {
        fn run(dst: []u32) void {
            for (dst) |*d| d.* = next().seq;
        }
    };
    var threads: [N]std.Thread = undefined;
    for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Worker.run, .{out[i * PER .. (i + 1) * PER]});
    for (threads) |t| t.join();
    std.mem.sortUnstable(u32, &out, {}, std.sort.asc(u32));
    for (out[1..], out[0 .. out.len - 1]) |b, a| try std.testing.expect(a != b);
}
