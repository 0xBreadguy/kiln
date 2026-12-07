//! Shared persistent worker pool for CPU-bound Kiln subsystems (PNG, Readback, EAC, LZ4).
//! Eliminates per-call `std.Thread.spawn`/`join` overhead while remaining safe on 1-core hosts.
const std = @import("std");
const builtin = @import("builtin");

const MAX_WORKERS = 15;

var g_init_state: std.atomic.Value(u32) = .init(0); // 0=uninit, 1=initializing, 2=ready
var g_n_workers: usize = 0;
var g_dispatch_mu: std.Io.Mutex = .init;
var g_gen: std.atomic.Value(u32) = .init(0); // incremented once per dispatch; never mutated by workers
var g_slots: std.atomic.Value(u32) = .init(0);
var g_done: std.atomic.Value(u32) = .init(0);
var g_fn: *const fn (*anyopaque) void = undefined;
var g_ctx: *anyopaque = undefined;
var g_helpers_wanted: u32 = 0;
// Host/worker-pool-only TLS (not linked into Android API < 29 shared libraries; see README).
// kiln-lint: allow(no-threadlocal)
threadlocal var tl_in_worker: bool = false;

inline fn poolIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

fn ensureInit() usize {
    if (comptime builtin.single_threaded) return 0;
    if (g_init_state.load(.acquire) == 2) return g_n_workers;
    const io = poolIo();
    if (g_init_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        const cpus = std.Thread.getCpuCount() catch 1;
        var spawned: usize = 0;
        for (0..@min(cpus -| 1, MAX_WORKERS)) |_| {
            (std.Thread.spawn(.{}, workerLoop, .{}) catch break).detach();
            spawned += 1;
        }
        g_n_workers = spawned;
        g_init_state.store(2, .release);
        io.futexWake(u32, &g_init_state.raw, std.math.maxInt(u32));
        return spawned;
    }
    while (g_init_state.load(.acquire) != 2) io.futexWaitUncancelable(u32, &g_init_state.raw, 1);
    return g_n_workers;
}

fn workerLoop() void {
    const io = poolIo();
    while (true) {
        // Snapshot `g_gen` (.acquire) BEFORE reading `g_slots` so sleep never misses a dispatch wakeup.
        const gen = g_gen.load(.acquire);
        const s = g_slots.load(.monotonic);
        if (s > 0) {
            if (g_slots.cmpxchgWeak(s, s - 1, .acquire, .monotonic) == null) {
                const func = g_fn;
                const raw_ctx = g_ctx;
                const wanted = g_helpers_wanted;
                {
                    tl_in_worker = true;
                    defer tl_in_worker = false;
                    func(raw_ctx);
                }
                if (g_done.fetchAdd(1, .acq_rel) + 1 == wanted) io.futexWake(u32, &g_done.raw, 1);
            }
        } else io.futexWaitUncancelable(u32, &g_gen.raw, gen);
    }
}

pub fn workerCount() usize {
    return ensureInit();
}

/// Runs `worker_fn(ctx)` concurrently on the calling thread plus up to `max_helpers` pool threads,
/// blocking until all helpers have finished. Nested calls from inside a pool worker execute inline
/// to prevent pool-starvation deadlocks.
pub fn dispatch(max_helpers: usize, ctx: anytype, comptime worker_fn: fn (@TypeOf(ctx)) void) void {
    const helpers: u32 = if (tl_in_worker or max_helpers == 0) 0 else @intCast(@min(ensureInit(), max_helpers));
    if (helpers == 0) {
        worker_fn(ctx);
        return;
    }
    const Ctx = @TypeOf(ctx);
    var ctx_copy = ctx;
    var dummy: u8 = 0;
    const raw_ctx: *anyopaque = if (@sizeOf(Ctx) == 0) @ptrCast(&dummy) else @ptrCast(&ctx_copy);
    const Adapter = struct {
        fn call(raw: *anyopaque) void {
            worker_fn(if (@sizeOf(Ctx) == 0) undefined else @as(*const Ctx, @ptrCast(@alignCast(raw))).*);
        }
    };

    const io = poolIo();
    g_dispatch_mu.lockUncancelable(io);
    defer g_dispatch_mu.unlock(io);

    g_fn = Adapter.call;
    g_ctx = raw_ctx;
    g_helpers_wanted = helpers;
    g_done.store(0, .monotonic);
    g_slots.store(helpers, .release);
    g_gen.store(g_gen.load(.monotonic) +% 1, .release);
    io.futexWake(u32, &g_gen.raw, helpers);

    tl_in_worker = true;
    defer tl_in_worker = false;
    worker_fn(ctx);

    var spins: u32 = 0;
    while (true) {
        const done = g_done.load(.acquire);
        if (done >= helpers) break;
        if (spins < 64) std.atomic.spinLoopHint() else io.futexWaitUncancelable(u32, &g_done.raw, done);
        spins +|= 1;
    }
}

test "re-entrant pool.dispatch completes without deadlock" {
    const Ctx = struct {
        outer: std.atomic.Value(usize) = .init(0),
        inner: std.atomic.Value(usize) = .init(0),
        fn innerFn(self: *@This()) void {
            _ = self.inner.fetchAdd(1, .monotonic);
        }
        fn outerFn(self: *@This()) void {
            if (self.outer.fetchAdd(1, .monotonic) < 4) dispatch(4, self, innerFn);
        }
    };
    var ctx = Ctx{};
    dispatch(4, &ctx, Ctx.outerFn);
    try std.testing.expect(ctx.outer.load(.monotonic) >= 1);
    try std.testing.expect(ctx.inner.load(.monotonic) >= 1);

    // Zero-sized ctx, max_helpers == 0, and concurrent external dispatch callers.
    const noop = struct {
        fn run(_: void) void {}
    }.run;
    dispatch(0, {}, noop);
    dispatch(2, {}, noop);
    ctx.outer.store(0, .monotonic);
    const t = try std.Thread.spawn(.{}, dispatch, .{ 2, &ctx, Ctx.outerFn });
    dispatch(2, &ctx, Ctx.outerFn);
    t.join();
    try std.testing.expect(ctx.outer.load(.monotonic) >= 2);
}
