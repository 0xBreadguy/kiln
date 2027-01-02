//! Opt-in per-user Unix-domain socket transport for attaching agents to a live Kiln app.
//!
//! Security & hygiene invariants:
//! - Socket directory is per-user (`$XDG_RUNTIME_DIR/kiln-agent` or `/tmp/kiln-agent-<uid>`),
//!   opened with `O_NOFOLLOW | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC` (rejecting a symlink at the
//!   final path component, non-directories, and FIFOs), verified owned by current UID, locked to
//!   `0o700` via `fchmod`, and re-`fstat`-verified (`(st_mode & 0o077) == 0`) on `LiveSocketServer.init`,
//!   `discoverSocket`, `cleanupStaleSockets`, and `sendLine` / `sendLineWithOptions`.
//! - Each live instance binds `<canon_dir>/<app>-<pid>.sock` (or `/tmp/ka-<uid>/<hash64>-<pid>.sock` when
//!   the canonical path would exceed `sockaddr.un.path`), verified via `fstatat(AT_SYMLINK_NOFOLLOW)` inside
//!   the verified directory fd, locked to `0o600` (`fchmodat` + post-chmod `stat` verification), unlinked
//!   via verified `dir_fd` + inode match on `deinit`, and checked for matching peer UID (`SO_PEERCRED` on
//!   Linux, `getpeereid` on Darwin/BSD, fail-closed elsewhere) on both client connect and server accept.
//! - Stale sockets left behind by crashed PIDs (`kill(pid, 0) == ESRCH`) are pruned automatically
//!   via `unlinkat` relative to the verified directory fd.
//! - `pollOnce` is strictly non-blocking (`poll(..., 0)`, non-blocking reads & `POLL.OUT`-driven
//!   per-client outbound buffering with backpressure and monotonic stall/total deadlines) so a 60/120 Hz
//!   interactive loop never stalls.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const session_mod = kiln.headless.session;

pub const MAX_CLIENTS: usize = 8;
pub const DEFAULT_MAX_LINE_BYTES: usize = 1024 * 1024;
pub const HARD_MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
/// Backwards-compatible alias for `DEFAULT_MAX_LINE_BYTES`.
pub const MAX_LINE_BYTES: usize = DEFAULT_MAX_LINE_BYTES;
pub const DEFAULT_MAX_OUTBUF_BYTES: usize = 2 * 1024 * 1024;
/// Backwards-compatible alias for `DEFAULT_MAX_OUTBUF_BYTES`.
pub const MAX_OUTBUF_BYTES: usize = DEFAULT_MAX_OUTBUF_BYTES;
pub const HARD_MAX_OUTBUF_BYTES: usize = 32 * 1024 * 1024;
pub const DEFAULT_TIMEOUT_MS: i32 = 5_000;

const MAX_READ_BYTES_PER_POLL: usize = 64 * 1024;
const MAX_COMMANDS_PER_POLL: usize = 16;
const MAX_TOTAL_COMMANDS_PER_POLL: usize = 32;
const OUTBUF_SHRINK_THRESHOLD: usize = 64 * 1024;
const MAX_PID_DIGITS: usize = 10; // i32 max is 2147483647 (10 digits)
const MAX_SUN_PATH: usize = @typeInfo(@FieldType(std.c.sockaddr.un, "path")).array.len - 1;

pub const ServerConfig = struct {
    /// Short app identifier used in `<app>-<pid>.sock` (sanitized to `[A-Za-z0-9._-]`).
    app_name: []const u8 = "kiln",
    /// Optional explicit directory override (primarily for tests or isolated harnesses).
    dir_override: ?[]const u8 = null,
    /// Maximum time (ms) unsent outbound response bytes may stall without forward write progress
    /// before disconnecting the client. Enforced non-blockingly across `pollOnce` ticks (a hard
    /// total-flush cap of `10 * write_timeout_ms`, capped at 30s, also bounds trickle readers).
    /// Values `<= 0` disable queuing. The response must fit both the pump's budget and the socket buffer.
    write_timeout_ms: i32 = 500,
    /// Maximum response bytes sent per client per pump. Each pump also caps non-blocking send attempts.
    write_budget_bytes: usize = 512 * 1024,
    /// Maximum inbound NDJSON line length in bytes (`1..=HARD_MAX_LINE_BYTES`).
    /// Longer lines are discarded and answered with `{"ok":false,"error":"line_too_long"}`.
    max_line_bytes: usize = DEFAULT_MAX_LINE_BYTES,
    /// Maximum queued unsent outbound bytes buffered per client before disconnecting it.
    /// When `null`, scales automatically to `@min(@max(DEFAULT_MAX_OUTBUF_BYTES, max_line_bytes *| 2), HARD_MAX_OUTBUF_BYTES)`.
    /// Explicit values must be in `1..=HARD_MAX_OUTBUF_BYTES` (use `write_timeout_ms = 0` to disable buffering).
    max_outbuf_bytes: ?usize = null,
    /// Aggregate `stepOne` budget applied to `AgentSession` on each `pollOnce` (`0` = leave the session value unchanged).
    /// Live hosts should set a finite budget so one `act`/`seek` cannot burn thousands of synchronous ticks.
    max_ticks_per_command: u32 = 0,
};

pub const SendOptions = struct {
    /// Total connect/write/read deadline in milliseconds (`< 0` waits indefinitely; `0` times out immediately).
    timeout_ms: i32 = DEFAULT_TIMEOUT_MS,
    /// Maximum accepted response line length in bytes (`1..=HARD_MAX_LINE_BYTES`).
    max_line_bytes: usize = DEFAULT_MAX_LINE_BYTES,
};

pub fn validateMaxLineBytes(limit: usize) error{InvalidConfig}!usize {
    if (limit == 0 or limit > HARD_MAX_LINE_BYTES) return error.InvalidConfig;
    return limit;
}

fn resolveMaxOutbufBytes(max_line_bytes: usize, override: ?usize) error{InvalidConfig}!usize {
    if (override) |explicit| {
        if (explicit == 0 or explicit > HARD_MAX_OUTBUF_BYTES) return error.InvalidConfig;
        return explicit;
    }
    return @min(@max(DEFAULT_MAX_OUTBUF_BYTES, max_line_bytes *| 2), HARD_MAX_OUTBUF_BYTES);
}

/// Returns `true` when an unterminated line buffer of `prefix_len + chunk.len` bytes
/// already exceeds `max_line_bytes` even if its final byte is a `\r` preceding `\n`.
fn unterminatedExceedsLimit(prefix_len: usize, chunk: []const u8, max_line_bytes: usize) bool {
    const trailing_cr: usize = @intFromBool(chunk.len > 0 and chunk[chunk.len - 1] == '\r');
    const allowed = max_line_bytes + trailing_cr;
    return prefix_len > allowed or chunk.len > allowed - prefix_len;
}

fn clearBufBounded(buf: *std.ArrayList(u8), allocator: std.mem.Allocator) void {
    if (buf.capacity > OUTBUF_SHRINK_THRESHOLD) buf.clearAndFree(allocator) else buf.clearRetainingCapacity();
}

const OutState = union(enum) {
    idle,
    pending: struct {
        offset: usize,
        stall_deadline_ns: u64,
        total_deadline_ns: u64,
    },
};

const SendStep = union(enum) { sent: usize, would_block, closed };

fn trySendOnce(fd: std.c.fd_t, data: []const u8) SendStep {
    while (true) {
        const rc = sendNoSigpipe(fd, data);
        if (rc > 0) return .{ .sent = @intCast(rc) };
        if (rc == 0) return .closed;
        const e = std.c.errno(rc);
        if (e == .INTR) continue;
        return if (e == .AGAIN) .would_block else .closed;
    }
}

const ClientSlot = struct {
    fd: std.c.fd_t,
    write_left: usize = 0,
    attempts_left: u8 = 0,
    in_buf: std.ArrayList(u8) = .empty,
    /// `in_buf[0..in_scanned]` holds no LF. Searches resume there, so a long line costs linear
    /// rather than quadratic time across its reads.
    in_scanned: usize = 0,
    out_buf: std.ArrayList(u8) = .empty,
    out_state: OutState = .idle,
    oversized: bool = false,
    peer_eof: bool = false,

    fn pendingOutLen(self: *const ClientSlot) usize {
        return switch (self.out_state) {
            .idle => 0,
            .pending => |p| self.out_buf.items.len - p.offset,
        };
    }

    fn hasPendingOut(self: *const ClientSlot) bool {
        return self.out_state == .pending;
    }

    fn hasCompleteLine(self: *const ClientSlot) bool {
        return std.mem.findScalarPos(u8, self.in_buf.items, self.in_scanned, '\n') != null;
    }

    fn findLineEnd(self: *ClientSlot) ?usize {
        const nl = std.mem.findScalarPos(u8, self.in_buf.items, self.in_scanned, '\n');
        self.in_scanned = nl orelse self.in_buf.items.len;
        return nl;
    }

    fn consumeIn(self: *ClientSlot, allocator: std.mem.Allocator, count: usize) void {
        consumePrefix(&self.in_buf, count);
        self.in_scanned = 0;
        if (self.in_buf.items.len == 0) clearBufBounded(&self.in_buf, allocator);
    }

    fn discardOversized(self: *ClientSlot, allocator: std.mem.Allocator) void {
        self.oversized = true;
        self.consumeIn(allocator, self.in_buf.items.len);
    }

    fn pollFd(self: *const ClientSlot) std.c.pollfd {
        const ev: i16 = if (self.hasPendingOut()) std.posix.POLL.OUT else if (!self.peer_eof) std.posix.POLL.IN else 0;
        return .{ .fd = self.fd, .events = ev, .revents = 0 };
    }

    /// Earliest stalled-writer deadline, or `maxInt` when nothing is queued.
    fn deadline(self: *const ClientSlot) u64 {
        return switch (self.out_state) {
            .idle => std.math.maxInt(u64),
            .pending => |p| @min(p.stall_deadline_ns, p.total_deadline_ns),
        };
    }

    fn clearOut(self: *ClientSlot, allocator: std.mem.Allocator) void {
        clearBufBounded(&self.out_buf, allocator);
        self.out_state = .idle;
    }

    fn compactOut(self: *ClientSlot) void {
        const p = switch (self.out_state) {
            .idle => return,
            .pending => |*ptr| ptr,
        };
        if (p.offset == 0) return;
        consumePrefix(&self.out_buf, p.offset);
        p.offset = 0;
    }

    fn deinit(self: *ClientSlot, allocator: std.mem.Allocator) void {
        _ = std.c.close(self.fd);
        self.in_buf.deinit(allocator);
        self.out_buf.deinit(allocator);
    }
};

const ResolvedDirs = struct {
    safe_name_buf: [32]u8 = undefined,
    safe_name_len: usize = 0,
    canon_dir: []u8,
    canon_vdir: VerifiedDir,
    fb_dir: []u8,
    fb_prefix_buf: [16]u8 = undefined,
    fb_prefix_len: usize = 0,

    fn safeName(self: *const ResolvedDirs) []const u8 {
        return self.safe_name_buf[0..self.safe_name_len];
    }

    fn fbPrefix(self: *const ResolvedDirs) []const u8 {
        return self.fb_prefix_buf[0..self.fb_prefix_len];
    }

    fn open(allocator: std.mem.Allocator, requested_dir: []const u8, app_name: []const u8, create: bool) !ResolvedDirs {
        var out: ResolvedDirs = .{
            .canon_dir = &.{},
            .canon_vdir = undefined,
            .fb_dir = &.{},
        };
        const safe = sanitizeAppName(app_name, &out.safe_name_buf);
        out.safe_name_len = safe.len;

        var req_vdir = if (create)
            try ensureSecureDir(allocator, requested_dir)
        else
            openVerifiedDir(allocator, requested_dir) orelse return error.NoLiveSocket;
        defer req_vdir.close();

        const canon_dir = try canonicalizeDirAlloc(allocator, requested_dir);
        errdefer allocator.free(canon_dir);
        var canon_vdir = openVerifiedDir(allocator, canon_dir) orelse return if (create) error.InsecureSocketDir else error.NoLiveSocket;
        errdefer canon_vdir.close();
        if (!canon_vdir.sameInode(req_vdir)) return if (create) error.InsecureSocketDir else error.NoLiveSocket;

        cleanupStaleSocketsInFd(canon_vdir.fd, safe);

        const fb_dir = try fallbackDirAlloc(allocator);
        errdefer allocator.free(fb_dir);
        const fbp = fallbackPrefix(canon_dir, safe, &out.fb_prefix_buf);

        out.canon_dir = canon_dir;
        out.canon_vdir = canon_vdir;
        out.fb_dir = fb_dir;
        out.fb_prefix_len = fbp.len;
        return out;
    }

    fn deinit(self: *ResolvedDirs, allocator: std.mem.Allocator) void {
        self.canon_vdir.close();
        allocator.free(self.canon_dir);
        allocator.free(self.fb_dir);
    }
};

fn bindAndLockSocket(bind_dir_fd: std.c.fd_t, sock_name_z: [*:0]const u8, sock_path: []const u8, my_uid: std.c.uid_t) !struct { fd: std.c.fd_t, st: StatInfo } {
    if (sock_path.len > MAX_SUN_PATH) return error.SocketPathTooLong;
    _ = std.c.unlinkat(bind_dir_fd, sock_name_z, 0);

    const fd = try createNonBlockUnixSocket();
    errdefer _ = std.c.close(fd);

    var addr = makeUnixAddr(sock_path);
    const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
    if (std.c.bind(fd, @ptrCast(&addr), addr_len) != 0) return error.SocketBindFailed;
    errdefer _ = std.c.unlinkat(bind_dir_fd, sock_name_z, 0);

    const pre_st = statAtNoFollow(bind_dir_fd, sock_name_z) catch return error.InsecureSocketDir;
    if (!pre_st.isOwnedType(std.c.S.IFSOCK, my_uid)) return error.InsecureSocketDir;

    const fchmod_flags: c_uint = if (builtin.os.tag != .linux and @hasDecl(std.c.AT, "SYMLINK_NOFOLLOW"))
        std.c.AT.SYMLINK_NOFOLLOW
    else
        0;
    if (std.c.fchmodat(bind_dir_fd, sock_name_z, 0o600, fchmod_flags) != 0) return error.SocketChmodFailed;
    const post_st = statAtNoFollow(bind_dir_fd, sock_name_z) catch return error.SocketChmodFailed;
    if (!post_st.sameInode(pre_st) or !post_st.isSecure(std.c.S.IFSOCK, my_uid)) return error.SocketChmodFailed;
    if (std.c.listen(fd, 8) != 0) return error.SocketListenFailed;
    return .{ .fd = fd, .st = post_st };
}

fn makeUnixAddr(sock_path: []const u8) std.c.sockaddr.un {
    var addr: std.c.sockaddr.un = std.mem.zeroes(std.c.sockaddr.un);
    addr.family = std.posix.AF.UNIX;
    @memcpy(addr.path[0..sock_path.len], sock_path);
    addr.path[sock_path.len] = 0;
    return addr;
}

pub const LiveSocketServer = struct {
    allocator: std.mem.Allocator,
    listen_fd: std.c.fd_t,
    owner_uid: std.c.uid_t,
    socket_dev: u64,
    socket_ino: u64,
    dir_path: []u8,
    socket_path: []u8,
    write_timeout_ms: i32,
    write_budget_bytes: usize,
    max_line_bytes: usize,
    max_outbuf_bytes: usize,
    max_ticks_per_command: u32,
    clients: std.ArrayList(ClientSlot) = .empty,

    pub fn init(allocator: std.mem.Allocator, cfg: ServerConfig) !LiveSocketServer {
        if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) return error.UnsupportedPlatform;
        if (cfg.write_budget_bytes == 0) return error.InvalidConfig;
        const max_line_bytes = try validateMaxLineBytes(cfg.max_line_bytes);
        const max_outbuf_bytes = try resolveMaxOutbufBytes(max_line_bytes, cfg.max_outbuf_bytes);

        const requested_dir = try resolveSocketDir(allocator, cfg.dir_override);
        defer allocator.free(requested_dir);
        var dirs = try ResolvedDirs.open(allocator, requested_dir, cfg.app_name, true);
        defer dirs.deinit(allocator);

        const use_fallback = needsLongPathFallback(dirs.canon_dir, dirs.safeName());
        const dir_path = try allocator.dupe(u8, if (use_fallback) dirs.fb_dir else dirs.canon_dir);
        errdefer allocator.free(dir_path);

        var fb_vdir: ?VerifiedDir = null;
        defer if (fb_vdir) |*d| d.close();
        const bind_prefix = if (use_fallback) blk: {
            fb_vdir = try ensureSecureDir(allocator, dir_path);
            cleanupStaleSocketsInFd(fb_vdir.?.fd, dirs.fbPrefix());
            break :blk dirs.fbPrefix();
        } else dirs.safeName();

        const bind_dir_fd = if (fb_vdir) |d| d.fd else dirs.canon_vdir.fd;
        const sock_name_z = try std.fmt.allocPrintSentinel(allocator, "{s}-{d}.sock", .{ bind_prefix, std.c.getpid() }, 0);
        defer allocator.free(sock_name_z);
        const sock_path = try joinPathAlloc(allocator, dir_path, sock_name_z);
        errdefer allocator.free(sock_path);

        const my_uid = std.c.getuid();
        const bound = try bindAndLockSocket(bind_dir_fd, sock_name_z, sock_path, my_uid);
        return .{
            .allocator = allocator,
            .listen_fd = bound.fd,
            .owner_uid = my_uid,
            .socket_dev = bound.st.dev,
            .socket_ino = bound.st.ino,
            .dir_path = dir_path,
            .socket_path = sock_path,
            .write_timeout_ms = cfg.write_timeout_ms,
            .write_budget_bytes = cfg.write_budget_bytes,
            .max_line_bytes = max_line_bytes,
            .max_outbuf_bytes = max_outbuf_bytes,
            .max_ticks_per_command = cfg.max_ticks_per_command,
        };
    }

    pub fn deinit(self: *LiveSocketServer) void {
        for (self.clients.items) |*slot| slot.deinit(self.allocator);
        self.clients.deinit(self.allocator);
        _ = std.c.close(self.listen_fd);
        self.unlinkOwnSocket();
        self.allocator.free(self.socket_path);
        self.allocator.free(self.dir_path);
    }

    fn unlinkOwnSocket(self: *const LiveSocketServer) void {
        var vdir = openVerifiedDir(self.allocator, self.dir_path) orelse return;
        defer vdir.close();
        const base_z = self.allocator.dupeSentinel(u8, std.fs.path.basename(self.socket_path), 0) catch return;
        defer self.allocator.free(base_z);
        const st = statAtNoFollow(vdir.fd, base_z) catch return;
        if ((st.mode & std.c.S.IFMT) == std.c.S.IFSOCK and st.dev == self.socket_dev and st.ino == self.socket_ino) {
            _ = std.c.unlinkat(vdir.fd, base_z, 0);
        }
    }

    pub fn path(self: *const LiveSocketServer) []const u8 {
        return self.socket_path;
    }

    pub fn clientCount(self: *const LiveSocketServer) usize {
        return self.clients.items.len;
    }

    /// True while any response still has bytes queued in user space.
    pub fn hasPendingWrites(self: *const LiveSocketServer) bool {
        for (self.clients.items) |slot| if (slot.hasPendingOut()) return true;
        return false;
    }

    /// Descriptors a host blocks on before the next `pollOnce`: the listener, then each client's
    /// read or pending-write interest. `ready` means a `pollOnce` already has work (a buffered
    /// request or peer EOF); `timeout_ms` is the time until the earliest stalled-writer deadline.
    const PollSet = struct { len: u32, timeout_ms: i32, fds: [MAX_CLIENTS + 1]std.c.pollfd, ready: bool };

    fn pollSet(self: *const LiveSocketServer, timeout_ms: i32) PollSet {
        var set: PollSet = .{ .len = @intCast(self.clients.items.len + 1), .timeout_ms = timeout_ms, .fds = undefined, .ready = false };
        set.fds[0] = .{ .fd = self.listen_fd, .events = std.posix.POLL.IN, .revents = 0 };
        for (self.clients.items, set.fds[1..][0..self.clients.items.len]) |*slot, *pfd| {
            if (!slot.hasPendingOut() and (slot.peer_eof or slot.hasCompleteLine())) set.ready = true;
            const deadline = slot.deadline();
            if (deadline != std.math.maxInt(u64)) {
                const until_expiry = remainingMs(deadline);
                if (set.timeout_ms < 0 or until_expiry < set.timeout_ms) set.timeout_ms = until_expiry;
            }
            pfd.* = slot.pollFd();
        }
        return set;
    }

    /// Wait for accept, read, writable output, buffered requests or a stalled writer's deadline.
    /// No session handlers run here. A negative timeout waits indefinitely.
    pub fn waitForWork(self: *const LiveSocketServer, timeout_ms: i32) bool {
        var set = self.pollSet(timeout_ms);
        if (set.ready) return true;
        // A wait cut short by a stall deadline reports work: `pollOnce` must expire that writer.
        return std.c.poll(&set.fds, set.len, set.timeout_ms) != 0 or set.timeout_ms != timeout_ms;
    }

    /// Non-blocking pump: processes incoming commands once, then flushes pending outbound writes
    /// for up to `max_rounds - 1` additional write-only rounds (default 16 when `max_rounds == 0`)
    /// while `hasPendingWrites()` is true and writes make forward progress.
    pub fn pollDrain(self: *LiveSocketServer, session: *session_mod.AgentSession, backend: session_mod.BackendHooks, max_rounds: usize) usize {
        const handled = self.pollOnce(session, backend);
        self.drainPendingWrites(max_rounds);
        return handled;
    }

    /// Non-blocking pump for custom NDJSON handlers: processes incoming commands once, then flushes
    /// pending outbound writes for up to `max_rounds - 1` additional write-only rounds.
    pub fn pollDrainWithHandler(
        self: *LiveSocketServer,
        ctx: anytype,
        comptime handle: fn (@TypeOf(ctx), []const u8, *std.Io.Writer) anyerror!void,
        max_rounds: usize,
    ) usize {
        const handled = self.pollOnceWithHandler(ctx, handle);
        self.drainPendingWrites(max_rounds);
        return handled;
    }

    /// Applies `self.max_ticks_per_command` (when non-zero) to `session`.
    /// Useful when a custom socket handler delegates built-in ops to an `AgentSession`.
    pub fn applyTickBudget(self: *const LiveSocketServer, session: *session_mod.AgentSession) void {
        if (self.max_ticks_per_command != 0) session.setMaxTicksPerCommand(self.max_ticks_per_command);
    }

    fn drainPendingWrites(self: *LiveSocketServer, max_rounds: usize) void {
        const rounds = if (max_rounds == 0) 16 else max_rounds;
        var i: usize = 1;
        while (self.hasPendingWrites() and i < rounds) : (i += 1) {
            if (!self.flushPendingWritesOnce()) break;
        }
    }

    fn flushPendingWritesOnce(self: *LiveSocketServer) bool {
        const n = @min(self.clients.items.len, MAX_CLIENTS);
        if (n == 0) return false;
        var pfds: [MAX_CLIENTS]std.c.pollfd = undefined;
        var before_bytes: usize = 0;
        for (self.clients.items[0..n], pfds[0..n]) |*slot, *pfd| {
            const pending = slot.pendingOutLen();
            before_bytes += pending;
            pfd.* = .{ .fd = slot.fd, .events = if (pending > 0) std.posix.POLL.OUT else 0, .revents = 0 };
        }
        if (before_bytes == 0 or !pollOnceNonBlock(pfds[0..n])) return false;

        var i: usize = n;
        while (i > 0) {
            i -= 1;
            const slot = &self.clients.items[i];
            if (!slot.hasPendingOut()) continue;
            slot.write_left = self.write_budget_bytes;
            slot.attempts_left = 32;
            const rev = pfds[i].revents;
            const alive = (rev & (std.posix.POLL.ERR | std.posix.POLL.NVAL)) == 0 and self.pumpPendingOut(slot, rev);
            if (!alive) {
                var removed = self.clients.orderedRemove(i);
                removed.deinit(self.allocator);
            }
        }
        var after_bytes: usize = 0;
        for (self.clients.items) |*slot| after_bytes += slot.pendingOutLen();
        return after_bytes < before_bytes;
    }

    /// Non-blocking single-frame pump hooked directly into an `AgentSession`.
    /// Returns the number of NDJSON commands processed during this poll.
    pub fn pollOnce(self: *LiveSocketServer, session: *session_mod.AgentSession, backend: session_mod.BackendHooks) usize {
        self.applyTickBudget(session);
        const Ctx = struct {
            session: *session_mod.AgentSession,
            backend: session_mod.BackendHooks,

            fn handle(ctx: *@This(), line: []const u8, writer: *std.Io.Writer) anyerror!void {
                try ctx.session.handleCommandJson(ctx.backend, line, writer);
            }
        };
        var ctx = Ctx{ .session = session, .backend = backend };
        return self.pollOnceWithHandler(&ctx, Ctx.handle);
    }

    /// Non-blocking single-frame pump for any custom NDJSON handler (e.g. `CpuDriver`, `HeadlessDriver`, tests).
    pub fn pollOnceWithHandler(
        self: *LiveSocketServer,
        ctx: anytype,
        comptime handle: fn (@TypeOf(ctx), []const u8, *std.Io.Writer) anyerror!void,
    ) usize {
        self.acceptPending();
        const n = @min(self.clients.items.len, MAX_CLIENTS);
        if (n == 0) return 0;

        var pfds: [MAX_CLIENTS]std.c.pollfd = undefined;
        for (self.clients.items[0..n], pfds[0..n]) |*slot, *pfd| pfd.* = slot.pollFd();
        if (!pollOnceNonBlock(pfds[0..n])) return 0;

        var handled: usize = 0;
        var out_scratch: std.Io.Writer.Allocating = .init(self.allocator);
        defer out_scratch.deinit();

        var i: usize = n;
        while (i > 0) {
            i -= 1;
            const slot = &self.clients.items[i];
            if (!self.pumpClient(slot, pfds[i].revents, ctx, handle, &out_scratch, &handled)) {
                var removed = self.clients.orderedRemove(i);
                removed.deinit(self.allocator);
            }
        }
        return handled;
    }

    fn pumpClient(
        self: *LiveSocketServer,
        slot: *ClientSlot,
        rev: i16,
        ctx: anytype,
        comptime handle: fn (@TypeOf(ctx), []const u8, *std.Io.Writer) anyerror!void,
        out_scratch: *std.Io.Writer.Allocating,
        handled: *usize,
    ) bool {
        if ((rev & (std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0) return false;
        slot.write_left = self.write_budget_bytes;
        slot.attempts_left = 32;
        if (slot.hasPendingOut()) return self.pumpPendingOut(slot, rev);

        var client_cmds: usize = 0;
        if (!self.drainBufferedLines(slot, ctx, handle, out_scratch, handled, &client_cmds)) return false;

        const can_read = !slot.hasPendingOut() and !slot.peer_eof and
            client_cmds < MAX_COMMANDS_PER_POLL and handled.* < MAX_TOTAL_COMMANDS_PER_POLL and
            !slot.hasCompleteLine() and (rev & (std.posix.POLL.IN | std.posix.POLL.HUP)) != 0;
        if (can_read and !self.readClientLoop(slot, ctx, handle, out_scratch, handled, &client_cmds)) return false;

        return !(slot.peer_eof and !slot.hasPendingOut() and !slot.hasCompleteLine());
    }

    fn pumpPendingOut(self: *LiveSocketServer, slot: *ClientSlot, rev: i16) bool {
        if ((rev & (std.posix.POLL.OUT | std.posix.POLL.HUP)) != 0) {
            if (!self.flushClient(slot)) return false;
        }
        return monotonicNs() < slot.deadline();
    }

    fn readClientLoop(
        self: *LiveSocketServer,
        slot: *ClientSlot,
        ctx: anytype,
        comptime handle: fn (@TypeOf(ctx), []const u8, *std.Io.Writer) anyerror!void,
        out_scratch: *std.Io.Writer.Allocating,
        handled: *usize,
        client_cmds: *usize,
    ) bool {
        var bytes_read: usize = 0;
        var tmp: [4096]u8 = undefined;
        while (bytes_read < MAX_READ_BYTES_PER_POLL and
            client_cmds.* < MAX_COMMANDS_PER_POLL and
            handled.* < MAX_TOTAL_COMMANDS_PER_POLL and
            !slot.hasPendingOut())
        {
            const rc = std.c.read(slot.fd, &tmp, tmp.len);
            if (rc == 0) {
                slot.peer_eof = true;
                return true;
            }
            if (rc < 0) {
                const err = std.c.errno(rc);
                if (err == .INTR) continue;
                return err == .AGAIN;
            }
            const chunk = tmp[0..@intCast(rc)];
            bytes_read += chunk.len;
            if (!self.ingestChunk(slot, chunk, ctx, handle, out_scratch, handled, client_cmds)) return false;
            if (slot.hasCompleteLine()) break;
        }
        return true;
    }

    fn ingestChunk(
        self: *LiveSocketServer,
        slot: *ClientSlot,
        chunk: []const u8,
        ctx: anytype,
        comptime handle: fn (@TypeOf(ctx), []const u8, *std.Io.Writer) anyerror!void,
        out_scratch: *std.Io.Writer.Allocating,
        handled: *usize,
        client_cmds: *usize,
    ) bool {
        var rest = chunk;
        if (slot.oversized) {
            const nl = std.mem.findScalar(u8, rest, '\n') orelse return true;
            slot.oversized = false;
            if (!self.queueLineTooLong(slot, handled, client_cmds)) return false;
            rest = rest[nl + 1 ..];
            if (rest.len == 0) return true;
        }
        if (std.mem.findScalar(u8, rest, '\n') == null and unterminatedExceedsLimit(slot.in_buf.items.len, rest, self.max_line_bytes)) {
            slot.discardOversized(self.allocator);
            return true;
        }
        slot.in_buf.appendSlice(self.allocator, rest) catch return false;
        return self.drainBufferedLines(slot, ctx, handle, out_scratch, handled, client_cmds);
    }

    fn queueLineTooLong(self: *LiveSocketServer, slot: *ClientSlot, handled: *usize, client_cmds: *usize) bool {
        if (!self.queueResponse(slot, "{\"ok\":false,\"error\":\"line_too_long\"}\n")) return false;
        handled.* += 1;
        client_cmds.* += 1;
        return true;
    }

    fn drainBufferedLines(
        self: *LiveSocketServer,
        slot: *ClientSlot,
        ctx: anytype,
        comptime handle: fn (@TypeOf(ctx), []const u8, *std.Io.Writer) anyerror!void,
        out_scratch: *std.Io.Writer.Allocating,
        handled: *usize,
        client_cmds: *usize,
    ) bool {
        while (!slot.hasPendingOut() and client_cmds.* < MAX_COMMANDS_PER_POLL and handled.* < MAX_TOTAL_COMMANDS_PER_POLL) {
            const nl = slot.findLineEnd() orelse {
                if (unterminatedExceedsLimit(0, slot.in_buf.items, self.max_line_bytes)) slot.discardOversized(self.allocator);
                break;
            };
            const logical_len = if (nl > 0 and slot.in_buf.items[nl - 1] == '\r') nl - 1 else nl;
            if (logical_len > self.max_line_bytes) {
                slot.consumeIn(self.allocator, nl + 1);
                if (!self.queueLineTooLong(slot, handled, client_cmds)) return false;
                continue;
            }
            const trimmed = std.mem.trim(u8, slot.in_buf.items[0..nl], " \t\r\n");
            if (trimmed.len == 0) {
                slot.consumeIn(self.allocator, nl + 1);
                continue;
            }
            out_scratch.clearRetainingCapacity();
            handle(ctx, trimmed, &out_scratch.writer) catch |err| {
                out_scratch.clearRetainingCapacity();
                session_mod.writeErr(&out_scratch.writer, @errorName(err)) catch return false;
            };
            if (out_scratch.written().len == 0 or out_scratch.written()[out_scratch.written().len - 1] != '\n') {
                out_scratch.writer.writeByte('\n') catch return false;
            }
            slot.consumeIn(self.allocator, nl + 1);
            if (!self.queueResponse(slot, out_scratch.written())) return false;
            handled.* += 1;
            client_cmds.* += 1;
        }
        return true;
    }

    fn queueResponse(self: *LiveSocketServer, slot: *ClientSlot, data: []const u8) bool {
        const sent = if (slot.hasPendingOut()) 0 else writeAvailable(slot, data) orelse return false;
        const rem = data[sent..];
        if (rem.len == 0) return true;
        if (self.write_timeout_ms <= 0) return false;
        const pending = slot.pendingOutLen();
        if (rem.len > self.max_outbuf_bytes or pending > self.max_outbuf_bytes - rem.len) return false;
        if (slot.out_state == .pending and slot.out_buf.items.len + rem.len > self.max_outbuf_bytes) slot.compactOut();
        slot.out_buf.appendSlice(self.allocator, rem) catch return false;

        if (slot.out_state == .idle) {
            const now_ns = monotonicNs();
            const total_ms: i32 = @intCast(@min(@as(u64, @intCast(self.write_timeout_ms)) *| 10, 30_000));
            slot.out_state = .{ .pending = .{
                .offset = 0,
                .stall_deadline_ns = deadlineFromTimeoutMs(now_ns, self.write_timeout_ms),
                .total_deadline_ns = deadlineFromTimeoutMs(now_ns, total_ms),
            } };
        }
        return true;
    }

    // Retry EAGAIN within a fixed syscall budget: a concurrent reader may already have
    // freed space. Never sleep or wait for writability on the UI thread.
    fn writeAvailable(slot: *ClientSlot, data: []const u8) ?usize {
        const limit = @min(slot.write_left, data.len);
        var sent: usize = 0;
        while (sent < limit and slot.attempts_left > 0) {
            slot.attempts_left -= 1;
            switch (trySendOnce(slot.fd, data[sent..limit])) {
                .sent => |n| sent += n,
                .would_block => {},
                .closed => return null,
            }
        }
        slot.write_left -= sent;
        return sent;
    }

    fn flushClient(self: *LiveSocketServer, slot: *ClientSlot) bool {
        const p = switch (slot.out_state) {
            .idle => return true,
            .pending => |*ptr| ptr,
        };
        const sent = writeAvailable(slot, slot.out_buf.items[p.offset..]) orelse return false;
        p.offset += sent;
        if (p.offset >= slot.out_buf.items.len) {
            slot.clearOut(self.allocator);
        } else if (sent > 0) {
            if (p.offset >= 4096 and p.offset * 2 >= slot.out_buf.items.len) slot.compactOut();
            slot.out_state.pending.stall_deadline_ns = deadlineFromTimeoutMs(monotonicNs(), self.write_timeout_ms);
        }
        return true;
    }

    fn acceptPending(self: *LiveSocketServer) void {
        var accepted: usize = 0;
        while (accepted < 4) : (accepted += 1) {
            const cfd = acceptNonBlockClient(self.listen_fd) orelse break;
            if (self.clients.items.len >= MAX_CLIENTS or !peerUidMatches(cfd, self.owner_uid)) {
                _ = std.c.close(cfd);
                continue;
            }
            configureAcceptedSocket(cfd, @min(self.write_budget_bytes, self.max_outbuf_bytes)) catch {
                _ = std.c.close(cfd);
                continue;
            };
            self.clients.append(self.allocator, .{ .fd = cfd }) catch {
                _ = std.c.close(cfd);
            };
        }
    }
};

/// Wakes an idle host loop when agent work arrives, without the host polling. A background thread
/// blocks in `poll` on the descriptors the host thread hands it via `arm()` just before the host
/// sleeps, then calls `wake` once (e.g. `kiln.host.sdl3.pushWakeEvent`) and sleeps until re-armed.
/// The thread shares no memory with the server: snapshots travel over a pipe and it never reads,
/// writes or closes the server's sockets. A descriptor closed after `arm()` only causes one
/// spurious wake.
pub const Waker = struct {
    wake: *const fn () void,
    ctl: [2]std.c.fd_t,
    thread: std.Thread,

    /// One `arm()` snapshot, written whole (atomic below POSIX `PIPE_BUF`).
    const Snapshot = extern struct { len: u32, timeout_ms: i32, fds: [MAX_CLIENTS + 1]std.c.pollfd };
    comptime {
        std.debug.assert(@sizeOf(Snapshot) <= 512);
    }

    pub fn start(self: *Waker, wake: *const fn () void) !void {
        var ctl: [2]std.c.fd_t = undefined;
        if (std.c.pipe(&ctl) != 0) return error.PipeFailed;
        errdefer for (ctl) |fd| {
            _ = std.c.close(fd);
        };
        for (ctl) |fd| try setNonBlockAndCloexec(fd); // `arm` must never block the host thread
        self.* = .{ .wake = wake, .ctl = ctl, .thread = try std.Thread.spawn(.{}, run, .{ ctl[0], wake }) };
    }

    /// Call on the host thread right before it blocks. Wakes at once when `pollOnce` already has
    /// work; otherwise wakes on new work or when a stalled writer's deadline expires.
    pub fn arm(self: *Waker, server: *const LiveSocketServer) void {
        const set = server.pollSet(-1);
        if (set.ready) return self.wake();
        var snap: Snapshot = .{ .len = set.len, .timeout_ms = set.timeout_ms, .fds = set.fds };
        // A full pipe (stalled worker) would leave it polling a stale snapshot: wake instead of sleeping.
        if (std.c.write(self.ctl[1], std.mem.asBytes(&snap), @sizeOf(Snapshot)) != @sizeOf(Snapshot)) self.wake();
    }

    /// Closing the pipe's write end ends the thread at its next read.
    pub fn deinit(self: *Waker) void {
        _ = std.c.close(self.ctl[1]);
        self.thread.join();
        _ = std.c.close(self.ctl[0]);
    }

    fn run(ctl: std.c.fd_t, wake: *const fn () void) void {
        var fds: [MAX_CLIENTS + 2]std.c.pollfd = undefined;
        fds[0] = .{ .fd = ctl, .events = std.posix.POLL.IN, .revents = 0 };
        var n: usize = 1;
        var timeout_ms: i32 = -1;
        while (true) {
            const rc = std.c.poll(&fds, @intCast(n), timeout_ms);
            if (rc < 0) continue; // EINTR
            if (rc == 0 or fds[0].revents == 0) {
                wake();
                n = 1; // sleep until the host re-arms
                timeout_ms = -1;
                continue;
            }
            var snaps: [16]Snapshot = undefined; // whole snapshots only; a backlog collapses to the latest
            const got = std.c.read(ctl, std.mem.asBytes(&snaps), @sizeOf(@TypeOf(snaps)));
            if (got == 0) return;
            if (got < @sizeOf(Snapshot)) continue;
            const snap = snaps[@as(usize, @intCast(got)) / @sizeOf(Snapshot) - 1];
            n = 1 + snap.len;
            timeout_ms = snap.timeout_ms;
            @memcpy(fds[1..n], snap.fds[0..snap.len]);
        }
    }
};

fn pollOnceNonBlock(pfds: []std.c.pollfd) bool {
    while (true) {
        const rc = std.c.poll(pfds.ptr, @intCast(pfds.len), 0);
        if (rc >= 0) return true;
        if (std.c.errno(rc) != .INTR) return false;
    }
}

/// Sends one NDJSON command line to a live Kiln Unix socket and returns the single response line
/// (trimmed of trailing `\r\n`). EOF before LF returns `error.UnexpectedEof`.
/// Caller frees the returned slice.
/// `timeout_ms < 0` waits indefinitely (matching `poll(2)` semantics); `0` times out immediately.
pub fn sendLine(
    allocator: std.mem.Allocator,
    socket_path: []const u8,
    line: []const u8,
    timeout_ms: i32,
) ![]u8 {
    return sendLineWithOptions(allocator, socket_path, line, .{ .timeout_ms = timeout_ms });
}

/// Same as `sendLine`, with configurable `timeout_ms` and `max_line_bytes`.
pub fn sendLineWithOptions(
    allocator: std.mem.Allocator,
    socket_path: []const u8,
    line: []const u8,
    opts: SendOptions,
) ![]u8 {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) return error.UnsupportedPlatform;
    const max_line_bytes = try validateMaxLineBytes(opts.max_line_bytes);
    if (socket_path.len == 0 or socket_path.len > MAX_SUN_PATH) return error.SocketPathTooLong;
    try verifySocketPath(allocator, socket_path);

    const fd = try createNonBlockUnixSocket();
    defer _ = std.c.close(fd);
    configureNoSigpipe(fd);

    const deadline_ns: ?u64 = if (opts.timeout_ms < 0) null else deadlineFromTimeoutMs(monotonicNs(), opts.timeout_ms);
    try connectWithDeadline(fd, socket_path, deadline_ns);
    if (!peerUidMatches(fd, std.c.getuid())) return error.InsecureSocket;

    const trimmed = std.mem.trimEnd(u8, line, "\r\n");
    try writeDeadline(fd, trimmed, deadline_ns);
    try writeDeadline(fd, "\n", deadline_ns);
    return readLineDeadline(allocator, fd, max_line_bytes, deadline_ns);
}

fn pollSingleFd(fd: std.c.fd_t, events: i16, deadline_ns: ?u64) enum { ready, timeout, failed } {
    while (true) {
        var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        const rc = std.c.poll(&pfd, 1, remainingMs(deadline_ns));
        if (rc > 0) return .ready;
        if (rc == 0) return .timeout;
        if (std.c.errno(rc) != .INTR) return .failed;
    }
}

fn connectError(err: std.c.E) error{ SocketNotFound, ConnectionRefused, ConnectTimeout, ConnectFailed } {
    return switch (err) {
        .NOENT => error.SocketNotFound,
        .CONNREFUSED => error.ConnectionRefused,
        .TIMEDOUT => error.ConnectTimeout,
        else => error.ConnectFailed,
    };
}

fn connectWithDeadline(fd: std.c.fd_t, socket_path: []const u8, deadline_ns: ?u64) !void {
    var addr = makeUnixAddr(socket_path);
    const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
    while (true) {
        if (std.c.connect(fd, @ptrCast(&addr), addr_len) == 0) return;
        switch (std.c.errno(-1)) {
            .INTR => continue,
            .AGAIN => {
                // On Linux AF_UNIX, EAGAIN indicates a transiently full listen backlog; retry until deadline.
                const rem_ms = remainingMs(deadline_ns);
                if (rem_ms == 0) return error.ConnectTimeout;
                var dummy: [0]std.c.pollfd = .{};
                _ = std.c.poll(&dummy, 0, if (rem_ms < 0) 5 else @min(rem_ms, 5));
            },
            .INPROGRESS => {
                switch (pollSingleFd(fd, std.posix.POLL.OUT, deadline_ns)) {
                    .timeout => return error.ConnectTimeout,
                    .failed => return error.ConnectFailed,
                    .ready => {},
                }
                var so_err: c_int = 0;
                var so_len: std.c.socklen_t = @sizeOf(c_int);
                if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.ERROR, &so_err, &so_len) != 0) return error.ConnectFailed;
                if (so_err != 0) return connectError(@fromBackingInt(@intCast(so_err)));
                return;
            },
            else => |e| return connectError(e),
        }
    }
}

fn readLineDeadline(allocator: std.mem.Allocator, fd: std.c.fd_t, max_line_bytes: usize, deadline_ns: ?u64) ![]u8 {
    var resp: std.ArrayList(u8) = .empty;
    errdefer resp.deinit(allocator);
    var buf: [4096]u8 = undefined;
    while (true) {
        switch (pollSingleFd(fd, std.posix.POLL.IN, deadline_ns)) {
            .timeout => return error.ReadTimeout,
            .failed => return error.ReadFailed,
            .ready => {},
        }
        const n = std.c.read(fd, &buf, buf.len);
        if (n > 0) {
            const chunk = buf[0..@intCast(n)];
            if (std.mem.findScalar(u8, chunk, '\n')) |nl| {
                const has_cr: usize = @intFromBool((nl > 0 and chunk[nl - 1] == '\r') or
                    (nl == 0 and resp.items.len > 0 and resp.items[resp.items.len - 1] == '\r'));
                const allowed = max_line_bytes + has_cr;
                if (resp.items.len > allowed or nl > allowed - resp.items.len) return error.ResponseTooLong;
                try resp.appendSlice(allocator, chunk[0..nl]);
                break;
            }
            if (unterminatedExceedsLimit(resp.items.len, chunk, max_line_bytes)) return error.ResponseTooLong;
            try resp.appendSlice(allocator, chunk);
        } else if (n == 0) {
            return error.UnexpectedEof;
        } else {
            const e = std.c.errno(n);
            if (e != .AGAIN and e != .INTR) return error.ReadFailed;
        }
    }
    while (resp.items.len > 0 and resp.items[resp.items.len - 1] == '\r') resp.items.len -= 1;
    return try resp.toOwnedSlice(allocator);
}

pub const SocketEntry = struct {
    path: []u8,
    pid: i32,
    app: []u8,
};

pub fn freeSocketList(allocator: std.mem.Allocator, list: []SocketEntry) void {
    for (list) |entry| {
        allocator.free(entry.path);
        allocator.free(entry.app);
    }
    allocator.free(list);
}

fn socketIsListening(socket_path: []const u8) bool {
    if (socket_path.len > MAX_SUN_PATH) return false;
    const fd = createNonBlockUnixSocket() catch return false;
    defer _ = std.c.close(fd);
    configureNoSigpipe(fd);
    var addr = makeUnixAddr(socket_path);
    const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
    if (std.c.connect(fd, @ptrCast(&addr), addr_len) == 0) return true;
    return switch (std.c.errno(-1)) {
        .INPROGRESS, .AGAIN => blk: {
            var pfd = [_]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
            if (std.c.poll(&pfd, 1, 50) <= 0) break :blk false;
            var so_err: c_int = 0;
            var so_len: std.c.socklen_t = @sizeOf(c_int);
            if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.ERROR, &so_err, &so_len) != 0) break :blk false;
            break :blk so_err == 0;
        },
        else => false,
    };
}

/// Lists live listening sockets in the secure per-user directory (or `dir_override`), optionally
/// filtered by app name/prefix. Canonicalizes the target directory before probing so overlong
/// aliases match `discoverSocket`. Long-path fallback sockets under `/tmp/ka-<uid>` use one-way
/// hashed prefixes, so they match by exact `app_prefix` (and are included unlabeled only when
/// `dir_override == null and app_prefix == null`).
pub fn listSockets(allocator: std.mem.Allocator, app_prefix: ?[]const u8, dir_override: ?[]const u8) ![]SocketEntry {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) return error.UnsupportedPlatform;
    const requested_dir = try resolveSocketDir(allocator, dir_override);
    defer allocator.free(requested_dir);
    const scan_dir = canonicalizeDirAlloc(allocator, requested_dir) catch try allocator.dupe(u8, requested_dir);
    defer allocator.free(scan_dir);

    var out: std.ArrayList(SocketEntry) = .empty;
    errdefer {
        for (out.items) |entry| {
            allocator.free(entry.path);
            allocator.free(entry.app);
        }
        out.deinit(allocator);
    }
    var safe_buf: [32]u8 = undefined;
    const safe_prefix: ?[]const u8 = if (app_prefix) |p| sanitizeAppName(p, &safe_buf) else null;
    try appendListedSockets(allocator, &out, scan_dir, safe_prefix, false, null);

    const fb = try fallbackDirAlloc(allocator);
    defer allocator.free(fb);
    if (!std.mem.eql(u8, fb, scan_dir)) {
        if (safe_prefix) |sp| {
            var fb_buf: [16]u8 = undefined;
            const fb_match = fallbackPrefix(scan_dir, sp, &fb_buf);
            try appendListedSockets(allocator, &out, fb, fb_match, true, sp);
        } else if (dir_override == null) {
            try appendListedSockets(allocator, &out, fb, null, true, null);
        }
    }
    return try out.toOwnedSlice(allocator);
}

fn appendListedSockets(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(SocketEntry),
    dir_path: []const u8,
    match_prefix: ?[]const u8,
    is_fallback: bool,
    display_app: ?[]const u8,
) !void {
    var vdir = openVerifiedDir(allocator, dir_path) orelse return;
    defer vdir.close();
    const iter_fd = openIterDirFd(vdir.fd) orelse return;
    var iter = DirIter.init(iter_fd) orelse return;
    defer iter.deinit();
    const my_uid = std.c.getuid();
    while (iter.next()) |name_z| {
        const name = std.mem.span(name_z);
        const parsed = parseSocketName(name) orelse continue;
        if (match_prefix) |prefix| {
            const matched = if (is_fallback) std.mem.eql(u8, parsed.app, prefix) else std.mem.startsWith(u8, parsed.app, prefix);
            if (!matched) continue;
        }
        if (!pidIsAlive(parsed.pid)) continue;
        const est = statAtNoFollow(iter.fd, name_z) catch continue;
        if (!est.isSecure(std.c.S.IFSOCK, my_uid)) continue;
        const path = try joinPathAlloc(allocator, dir_path, name);
        errdefer allocator.free(path);
        if (!socketIsListening(path)) {
            allocator.free(path);
            continue;
        }
        const app_label = if (is_fallback) (display_app orelse "") else parsed.app;
        const app = try allocator.dupe(u8, app_label);
        errdefer allocator.free(app);
        try out.append(allocator, .{ .path = path, .pid = parsed.pid, .app = app });
    }
}

fn parseSocketName(entry_name: []const u8) ?struct { app: []const u8, pid: i32 } {
    if (!std.mem.endsWith(u8, entry_name, ".sock")) return null;
    const stem = entry_name[0 .. entry_name.len - ".sock".len];
    const dash = std.mem.lastIndexOfScalar(u8, stem, '-') orelse return null;
    if (dash == 0 or dash + 1 >= stem.len) return null;
    const pid_str = stem[dash + 1 ..];
    if (pid_str[0] < '1' or pid_str[0] > '9') return null;
    for (pid_str) |ch| if (ch < '0' or ch > '9') return null;
    const pid = std.fmt.parseInt(i32, pid_str, 10) catch return null;
    if (pid <= 0) return null;
    return .{ .app = stem[0..dash], .pid = pid };
}

/// Discovers a live `<app_name>-<pid>.sock` inside the per-user socket directory (or its
/// deterministic `/tmp/ka-<uid>` long-path fallback), cleaning stale entries along the way.
pub fn discoverSocket(allocator: std.mem.Allocator, app_name: []const u8, dir_override: ?[]const u8) ![]u8 {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) return error.UnsupportedPlatform;
    const requested_dir = try resolveSocketDir(allocator, dir_override);
    defer allocator.free(requested_dir);
    var dirs = try ResolvedDirs.open(allocator, requested_dir, app_name, false);
    defer dirs.deinit(allocator);

    if (!needsLongPathFallback(dirs.canon_dir, dirs.safeName())) {
        if (try scanDirFdForLiveSocket(allocator, dirs.canon_vdir.fd, dirs.canon_dir, dirs.safeName())) |found| return found;
    }
    if (openVerifiedDir(allocator, dirs.fb_dir)) |fb_val| {
        var fb_vdir = fb_val;
        defer fb_vdir.close();
        cleanupStaleSocketsInFd(fb_vdir.fd, dirs.fbPrefix());
        if (try scanDirFdForLiveSocket(allocator, fb_vdir.fd, dirs.fb_dir, dirs.fbPrefix())) |found| return found;
    }
    return error.NoLiveSocket;
}

/// Removes `<app>-<pid>.sock` entries in `dir_path` (and its deterministic `/tmp/ka-<uid>`
/// long-path fallback if present) whose owning process no longer exists.
pub fn cleanupStaleSockets(allocator: std.mem.Allocator, dir_path: []const u8, app_name: []const u8) void {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) return;
    var dirs = ResolvedDirs.open(allocator, trimTrailingSlashes(dir_path), app_name, false) catch return;
    defer dirs.deinit(allocator);
    if (openVerifiedDir(allocator, dirs.fb_dir)) |fb_val| {
        var fb_vdir = fb_val;
        defer fb_vdir.close();
        cleanupStaleSocketsInFd(fb_vdir.fd, dirs.fbPrefix());
    }
}

pub fn resolveSocketDir(allocator: std.mem.Allocator, dir_override: ?[]const u8) ![]u8 {
    if (dir_override) |d| return try allocator.dupe(u8, trimTrailingSlashes(d));
    if (std.c.getenv("XDG_RUNTIME_DIR")) |raw| {
        const xdg = trimTrailingSlashes(std.mem.span(raw));
        if (xdg.len > 0 and xdg[0] == '/') return joinPathAlloc(allocator, xdg, "kiln-agent");
    }
    return try std.fmt.allocPrint(allocator, "/tmp/kiln-agent-{d}", .{std.c.getuid()});
}

fn trimTrailingSlashes(p: []const u8) []const u8 {
    var end = p.len;
    while (end > 1 and p[end - 1] == '/') : (end -= 1) {}
    return p[0..end];
}

fn joinPathAlloc(allocator: std.mem.Allocator, dir_path: []const u8, name: []const u8) ![]u8 {
    if (std.mem.eql(u8, dir_path, "/")) return try std.fmt.allocPrint(allocator, "/{s}", .{name});
    return try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
}

fn formatSocketPathAlloc(allocator: std.mem.Allocator, dir_path: []const u8, prefix: []const u8, pid: i32) ![]u8 {
    const name = try std.fmt.allocPrint(allocator, "{s}-{d}.sock", .{ prefix, pid });
    defer allocator.free(name);
    return joinPathAlloc(allocator, dir_path, name);
}

fn needsLongPathFallback(dir_path: []const u8, safe_name: []const u8) bool {
    const sep_len: usize = @intFromBool(!std.mem.eql(u8, dir_path, "/"));
    return dir_path.len + sep_len + safe_name.len + 1 + MAX_PID_DIGITS + ".sock".len > MAX_SUN_PATH;
}

fn fallbackDirAlloc(allocator: std.mem.Allocator) ![]u8 {
    return try std.fmt.allocPrint(allocator, "/tmp/ka-{d}", .{std.c.getuid()});
}

fn fallbackPrefix(canon_dir: []const u8, safe_name: []const u8, out: *[16]u8) []const u8 {
    var hasher = std.hash.Wyhash.init(0);
    hasher.update(canon_dir);
    hasher.update("\x00");
    hasher.update(safe_name);
    return std.fmt.bufPrint(out, "{x:0>16}", .{hasher.final()}) catch unreachable;
}

fn canonicalizeDirAlloc(allocator: std.mem.Allocator, dir_path: []const u8) ![]u8 {
    const norm = trimTrailingSlashes(dir_path);
    const dir_z = try allocator.dupeSentinel(u8, norm, 0);
    defer allocator.free(dir_z);
    var resolved_buf: [4096]u8 = undefined;
    if (std.c.realpath(dir_z, &resolved_buf)) |res| {
        return try allocator.dupe(u8, trimTrailingSlashes(std.mem.span(res)));
    }
    return try allocator.dupe(u8, norm);
}

const StatInfo = struct {
    dev: u64,
    ino: u64,
    uid: std.c.uid_t,
    mode: u32,

    fn sameInode(self: StatInfo, other: StatInfo) bool {
        return self.dev == other.dev and self.ino == other.ino;
    }

    fn isOwnedType(self: StatInfo, ftype: u32, expected_uid: std.c.uid_t) bool {
        return (self.mode & std.c.S.IFMT) == ftype and self.uid == expected_uid;
    }

    fn isSecure(self: StatInfo, ftype: u32, expected_uid: std.c.uid_t) bool {
        return self.isOwnedType(ftype, expected_uid) and (self.mode & 0o077) == 0;
    }
};

const VerifiedDir = struct {
    fd: std.c.fd_t,
    st: StatInfo,

    fn close(self: *VerifiedDir) void {
        _ = std.c.close(self.fd);
    }

    fn sameInode(self: VerifiedDir, other: VerifiedDir) bool {
        return self.st.sameInode(other.st);
    }
};

fn statInfoFromCStat(st: std.c.Stat) StatInfo {
    const dev_u64: u64 = if (@typeInfo(@TypeOf(st.dev)).int.signedness == .signed)
        @bitCast(@as(i64, st.dev))
    else
        @intCast(st.dev);
    return .{ .dev = dev_u64, .ino = @intCast(st.ino), .uid = st.uid, .mode = st.mode };
}

fn statTarget(dir_fd: std.c.fd_t, name_z: ?[*:0]const u8) error{ FileNotFound, StatFailed }!StatInfo {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const mask = std.os.linux.STATX{ .TYPE = true, .MODE = true, .UID = true, .INO = true };
        const flags: u32 = if (name_z == null) std.os.linux.AT.EMPTY_PATH else std.os.linux.AT.SYMLINK_NOFOLLOW;
        const rc = std.os.linux.statx(dir_fd, name_z orelse "", flags, mask, &stx);
        const e = std.os.linux.errno(rc);
        if (e == .NOENT) return error.FileNotFound;
        if (e != .SUCCESS or !stx.mask.TYPE or !stx.mask.MODE or !stx.mask.UID or !stx.mask.INO) return error.StatFailed;
        return .{ .dev = (@as(u64, stx.dev_major) << 32) | stx.dev_minor, .ino = stx.ino, .uid = stx.uid, .mode = stx.mode };
    }
    var st: std.c.Stat = undefined;
    const rc = if (name_z) |nz| std.c.fstatat(dir_fd, nz, &st, std.c.AT.SYMLINK_NOFOLLOW) else std.c.fstat(dir_fd, &st);
    if (rc != 0) return if (std.c.errno(-1) == .NOENT) error.FileNotFound else error.StatFailed;
    return statInfoFromCStat(st);
}

fn statFd(fd: std.c.fd_t) error{StatFailed}!StatInfo {
    return statTarget(fd, null) catch return error.StatFailed;
}

fn statAtNoFollow(dir_fd: std.c.fd_t, name_z: [*:0]const u8) error{StatFailed}!StatInfo {
    return statTarget(dir_fd, name_z) catch return error.StatFailed;
}

const DirIter = if (builtin.os.tag == .linux) struct {
    fd: std.c.fd_t,
    buf: [4096]u8 align(@alignOf(std.os.linux.dirent64)) = undefined,
    pos: usize = 0,
    end: usize = 0,

    fn init(dir_fd: std.c.fd_t) ?@This() {
        return .{ .fd = dir_fd };
    }

    fn deinit(self: *@This()) void {
        _ = std.c.close(self.fd);
    }

    fn next(self: *@This()) ?[*:0]const u8 {
        while (true) {
            if (self.pos < self.end) {
                const entry: *const std.os.linux.dirent64 = @ptrCast(@alignCast(self.buf[self.pos..].ptr));
                if (entry.reclen == 0 or self.pos + entry.reclen > self.end) {
                    self.pos = self.end;
                    continue;
                }
                self.pos += entry.reclen;
                return @ptrCast(&entry.name);
            }
            const rc = std.os.linux.getdents64(self.fd, &self.buf, self.buf.len);
            if (std.os.linux.errno(rc) != .SUCCESS or rc == 0) return null;
            self.pos = 0;
            self.end = rc;
        }
    }
} else struct {
    fd: std.c.fd_t,
    dp: *std.c.DIR,

    fn init(dir_fd: std.c.fd_t) ?@This() {
        const dp = std.c.fdopendir(dir_fd) orelse {
            _ = std.c.close(dir_fd);
            return null;
        };
        return .{ .fd = dir_fd, .dp = dp };
    }

    fn deinit(self: *@This()) void {
        _ = std.c.closedir(self.dp);
    }

    fn next(self: *@This()) ?[*:0]const u8 {
        const entry = std.c.readdir(self.dp) orelse return null;
        return @ptrCast(&entry.name);
    }
};

const OpenVerifiedDirError = error{ OutOfMemory, NotFound, Insecure };

fn openDirNoFollow(dir_z: [*:0]const u8) std.c.fd_t {
    return std.c.open(dir_z, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true });
}

fn openVerifiedDirDetailed(allocator: std.mem.Allocator, dir_path: []const u8) OpenVerifiedDirError!VerifiedDir {
    const norm = trimTrailingSlashes(dir_path);
    if (norm.len == 0 or std.mem.findScalar(u8, norm, 0) != null) return error.Insecure;
    const dir_z = try allocator.dupeSentinel(u8, norm, 0);
    defer allocator.free(dir_z);

    const fd = openDirNoFollow(dir_z);
    if (fd < 0) return if (std.c.errno(-1) == .NOENT) error.NotFound else error.Insecure;
    errdefer _ = std.c.close(fd);

    const st = statFd(fd) catch return error.Insecure;
    if (!st.isSecure(std.c.S.IFDIR, std.c.getuid())) return error.Insecure;
    return .{ .fd = fd, .st = st };
}

fn openVerifiedDir(allocator: std.mem.Allocator, dir_path: []const u8) ?VerifiedDir {
    return openVerifiedDirDetailed(allocator, dir_path) catch null;
}

fn openIterDirFd(dir_fd: std.c.fd_t) ?std.c.fd_t {
    const fd = std.c.openat(dir_fd, ".", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NONBLOCK = true, .CLOEXEC = true });
    return if (fd < 0) null else fd;
}

fn ensureSecureDir(allocator: std.mem.Allocator, dir_path: []const u8) !VerifiedDir {
    const norm = trimTrailingSlashes(dir_path);
    if (norm.len == 0 or std.mem.findScalar(u8, norm, 0) != null) return error.InsecureSocketDir;
    const dir_z = try allocator.dupeSentinel(u8, norm, 0);
    defer allocator.free(dir_z);

    if (std.c.mkdir(dir_z, 0o700) != 0 and std.c.errno(-1) != .EXIST) return error.DirCreateFailed;
    const fd = openDirNoFollow(dir_z);
    if (fd < 0) return error.InsecureSocketDir;
    errdefer _ = std.c.close(fd);

    const my_uid = std.c.getuid();
    const st = statFd(fd) catch return error.DirStatFailed;
    if (!st.isOwnedType(std.c.S.IFDIR, my_uid)) return error.InsecureSocketDir;
    if (std.c.fchmod(fd, 0o700) != 0) return error.InsecureSocketDir;

    // Re-stat the opened fd after fchmod to reject filesystems where fchmod succeeds as a no-op.
    const st_after = statFd(fd) catch return error.DirStatFailed;
    if (!st_after.isSecure(std.c.S.IFDIR, my_uid)) return error.InsecureSocketDir;
    return .{ .fd = fd, .st = st_after };
}

fn verifySocketPath(allocator: std.mem.Allocator, socket_path: []const u8) !void {
    if (std.mem.findScalar(u8, socket_path, 0) != null or socket_path[socket_path.len - 1] == '/') return error.InsecureSocket;
    const parent_dir = std.fs.path.dirname(socket_path) orelse ".";
    const base_name = std.fs.path.basename(socket_path);
    if (base_name.len == 0 or std.mem.eql(u8, base_name, ".") or std.mem.eql(u8, base_name, "..")) return error.InsecureSocket;

    var parent_vdir = openVerifiedDirDetailed(allocator, parent_dir) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.NotFound => error.SocketNotFound,
        error.Insecure => error.InsecureSocket,
    };
    defer parent_vdir.close();

    const base_z = try allocator.dupeSentinel(u8, base_name, 0);
    defer allocator.free(base_z);
    const est = statTarget(parent_vdir.fd, base_z) catch |err| return switch (err) {
        error.FileNotFound => error.SocketNotFound,
        error.StatFailed => error.InsecureSocket,
    };
    if (!est.isSecure(std.c.S.IFSOCK, std.c.getuid())) return error.InsecureSocket;
}

fn peerUidMatches(fd: std.c.fd_t, expected_uid: std.c.uid_t) bool {
    if (builtin.os.tag == .linux) {
        const Ucred = extern struct { pid: std.c.pid_t, uid: std.c.uid_t, gid: std.c.gid_t };
        var cred: Ucred = undefined;
        var len: std.c.socklen_t = @sizeOf(Ucred);
        if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.PEERCRED, &cred, &len) != 0) return false;
        return len == @sizeOf(Ucred) and cred.uid == expected_uid;
    } else if (builtin.os.tag.isDarwin() or
        builtin.os.tag == .freebsd or builtin.os.tag == .openbsd or
        builtin.os.tag == .netbsd or builtin.os.tag == .dragonfly)
    {
        const bsd = struct {
            extern "c" fn getpeereid(s: std.c.fd_t, euid: *std.c.uid_t, egid: *std.c.gid_t) c_int;
        };
        var euid: std.c.uid_t = 0;
        var egid: std.c.gid_t = 0;
        return bsd.getpeereid(fd, &euid, &egid) == 0 and euid == expected_uid;
    }
    return false; // Fail closed on platforms without verified peer-credential queries.
}

fn parseSocketPid(entry_name: []const u8, prefix: []const u8) ?i32 {
    if (entry_name.len <= prefix.len + 1 + ".sock".len) return null;
    if (!std.mem.startsWith(u8, entry_name, prefix) or entry_name[prefix.len] != '-' or !std.mem.endsWith(u8, entry_name, ".sock")) return null;
    const pid_str = entry_name[prefix.len + 1 .. entry_name.len - ".sock".len];
    if (pid_str.len == 0 or pid_str[0] < '1' or pid_str[0] > '9') return null;
    for (pid_str) |ch| if (ch < '0' or ch > '9') return null;
    const pid = std.fmt.parseInt(i32, pid_str, 10) catch return null;
    return if (pid > 0) pid else null;
}

fn cleanupStaleSocketsInFd(dir_fd: std.c.fd_t, prefix: []const u8) void {
    const iter_fd = openIterDirFd(dir_fd) orelse return;
    var iter = DirIter.init(iter_fd) orelse return;
    defer iter.deinit();

    const self_pid = std.c.getpid();
    const my_uid = std.c.getuid();
    while (iter.next()) |name_z| {
        const pid = parseSocketPid(std.mem.span(name_z), prefix) orelse continue;
        if (pid == self_pid or pidIsAlive(pid)) continue;
        const est = statAtNoFollow(iter.fd, name_z) catch continue;
        const ftype = est.mode & std.c.S.IFMT;
        if ((ftype == std.c.S.IFSOCK or ftype == std.c.S.IFREG) and est.uid == my_uid) {
            _ = std.c.unlinkat(iter.fd, name_z, 0);
        }
    }
}

fn scanDirFdForLiveSocket(allocator: std.mem.Allocator, dir_fd: std.c.fd_t, dir_path: []const u8, prefix: []const u8) !?[]u8 {
    const iter_fd = openIterDirFd(dir_fd) orelse return null;
    var iter = DirIter.init(iter_fd) orelse return null;
    defer iter.deinit();

    const my_uid = std.c.getuid();
    var best_pid: i32 = -1;
    var best_name: ?[]u8 = null;
    errdefer if (best_name) |b| allocator.free(b);

    while (iter.next()) |name_z| {
        const name = std.mem.span(name_z);
        const pid = parseSocketPid(name, prefix) orelse continue;
        if (pid < best_pid or !pidIsAlive(pid)) continue;
        const est = statAtNoFollow(iter.fd, name_z) catch continue;
        if (!est.isSecure(std.c.S.IFSOCK, my_uid)) continue;
        const candidate = try joinPathAlloc(allocator, dir_path, name);
        if (!socketIsListening(candidate)) {
            allocator.free(candidate);
            continue;
        }
        if (best_name) |old| allocator.free(old);
        best_name = candidate;
        best_pid = pid;
    }
    return best_name;
}

fn sanitizeAppName(raw: []const u8, out: *[32]u8) []const u8 {
    var n: usize = 0;
    for (raw) |ch| {
        if (n >= out.len) break;
        if (std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.') {
            out[n] = ch;
            n += 1;
        }
    }
    if (n == 0) {
        @memcpy(out[0..4], "kiln");
        return out[0..4];
    }
    return out[0..n];
}

fn pidIsAlive(pid: i32) bool {
    if (pid <= 0) return false;
    const rc = std.c.kill(pid, @fromBackingInt(0));
    return rc == 0 or std.c.errno(rc) != .SRCH;
}

fn consumePrefix(list: *std.ArrayList(u8), count: usize) void {
    const rem_len = list.items.len - count;
    if (rem_len > 0) std.mem.copyForwards(u8, list.items[0..rem_len], list.items[count..]);
    list.items.len = rem_len;
}

fn createNonBlockUnixSocket() !std.c.fd_t {
    if (builtin.os.tag == .linux) {
        const fd = std.c.socket(std.posix.AF.UNIX, std.posix.SOCK.STREAM | std.posix.SOCK.NONBLOCK | std.posix.SOCK.CLOEXEC, 0);
        return if (fd < 0) error.SocketCreateFailed else fd;
    }
    const fd = std.c.socket(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketCreateFailed;
    errdefer _ = std.c.close(fd);
    try setNonBlockAndCloexec(fd);
    return fd;
}

fn acceptNonBlockClient(listen_fd: std.c.fd_t) ?std.c.fd_t {
    while (true) {
        if (builtin.os.tag == .linux) {
            const rc = std.os.linux.accept4(listen_fd, null, null, std.posix.SOCK.NONBLOCK | std.posix.SOCK.CLOEXEC);
            const e = std.os.linux.errno(rc);
            if (e == .SUCCESS) return @intCast(rc);
            if (e != .INTR) return null;
        } else {
            const cfd = std.c.accept(listen_fd, null, null);
            if (cfd >= 0) return cfd;
            if (std.c.errno(cfd) != .INTR) return null;
        }
    }
}

fn setNonBlockAndCloexec(fd: std.c.fd_t) !void {
    const fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (fl < 0) return error.FcntlFailed;
    const nonblock_bit: c_int = @intCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
    if (std.c.fcntl(fd, std.c.F.SETFL, fl | nonblock_bit) < 0) return error.FcntlFailed;
    _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
}

fn configureNoSigpipe(fd: std.c.fd_t) void {
    if (@hasDecl(std.c.SO, "NOSIGPIPE")) {
        const one: c_int = 1;
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
    }
}

fn configureAcceptedSocket(fd: std.c.fd_t, write_capacity: usize) !void {
    if (builtin.os.tag != .linux) try setNonBlockAndCloexec(fd);
    // Let a responsive reader take a full budget without a frame boundary on small-buffer
    // AF_UNIX implementations. The request is best effort. The queue handles backpressure.
    const desired: c_int = @intCast(@min(write_capacity, 512 * 1024));
    var current: c_int = 0;
    var len: std.c.socklen_t = @sizeOf(c_int);
    if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &current, &len) == 0 and current < desired) {
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &desired, @sizeOf(c_int));
    }
    configureNoSigpipe(fd);
}

fn sendNoSigpipe(fd: std.c.fd_t, data: []const u8) isize {
    const flags: u32 = if (@hasDecl(std.c.MSG, "NOSIGNAL")) std.c.MSG.NOSIGNAL else 0;
    return std.c.send(fd, data.ptr, data.len, flags);
}

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.MONOTONIC, &ts) == 0) {
        return @as(u64, @intCast(@max(ts.sec, 0))) * std.time.ns_per_s + @as(u64, @intCast(@max(ts.nsec, 0)));
    }
    return 0;
}

fn deadlineFromTimeoutMs(start_ns: u64, timeout_ms: i32) u64 {
    if (timeout_ms <= 0) return start_ns;
    return start_ns +| (@as(u64, @intCast(timeout_ms)) * std.time.ns_per_ms);
}

fn remainingMs(deadline_ns: ?u64) i32 {
    const dl = deadline_ns orelse return -1;
    const now = monotonicNs();
    if (now >= dl) return 0;
    const ms = (dl - now + std.time.ns_per_ms - 1) / std.time.ns_per_ms;
    return @intCast(@min(ms, @as(u64, std.math.maxInt(i32))));
}

fn writeAllDeadline(fd: std.c.fd_t, data: []const u8, deadline_ns: ?u64) bool {
    writeDeadline(fd, data, deadline_ns) catch return false;
    return true;
}

fn writeDeadline(fd: std.c.fd_t, data: []const u8, deadline_ns: ?u64) error{ WriteFailed, WriteTimeout }!void {
    var off: usize = 0;
    while (off < data.len) switch (trySendOnce(fd, data[off..])) {
        .sent => |n| off += n,
        .closed => return error.WriteFailed,
        .would_block => switch (pollSingleFd(fd, std.posix.POLL.OUT, deadline_ns)) {
            .timeout => return error.WriteTimeout,
            .failed => return error.WriteFailed,
            .ready => {},
        },
    };
}

test "LiveSocketServer round-trips CpuDriver snapshot/act, discovers live socket, and cleans stale sockets" {
    const clay = kiln.layout.clay;
    const semantics = kiln.layout.semantics;
    const CpuDriver = kiln.headless.cpu_driver.CpuDriver;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const dir_abs = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_abs);

    // Seed a stale socket owned by a non-existent PID (9999999)
    const stale_name = "testapp-9999999.sock";
    {
        var f = try tmp.dir.createFile(io, stale_name, .{});
        f.close(io);
    }

    const App = struct {
        count: u32 = 0,
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const btn = clay.id("btn.inc");
            clay.openElement(.{ .id = clay.id("root"), .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() } } });
            clay.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay.sizingFixed(120), .height = clay.sizingFixed(36) } } });
            sem.annotate(btn, .{ .id = "btn.inc", .role = .button, .label = "Increment", .value = l.fmt("{d}", .{self.count}), .actions = .{ .click = true } });
            clay.closeElement();
            clay.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: kiln.host.types.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev == .pointer_down) self.count += 1;
        }
    };

    var app = App{};
    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 320, .height = 240 }, null, .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
    });
    defer drv.deinit();

    var srv = try LiveSocketServer.init(std.testing.allocator, .{
        .app_name = "testapp",
        .dir_override = dir_abs,
    });
    defer srv.deinit();

    // Stale socket was pruned on init
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, stale_name, .{}));

    // Discover finds the live socket
    const discovered = try discoverSocket(std.testing.allocator, "testapp", dir_abs);
    defer std.testing.allocator.free(discovered);
    try std.testing.expectEqualStrings(srv.path(), discovered);

    // Run client on a worker thread while main thread pumps pollOnceWithHandler
    const ClientJob = struct {
        sock_path: []const u8,
        resp: ?[]u8 = null,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            self.resp = sendLine(std.testing.allocator, self.sock_path, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"Increment\"}", 2_000) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var job = ClientJob{ .sock_path = srv.path() };
    var thr = try std.Thread.spawn(.{}, ClientJob.run, .{&job});

    var pumped: usize = 0;
    var spins: usize = 0;
    while (pumped == 0 and spins < 400) : (spins += 1) {
        pumped += srv.pollOnceWithHandler(&drv, CpuDriver.handleCommandJson);
        if (pumped == 0) {
            _ = srv.waitForWork(5);
        }
    }
    thr.join();

    try std.testing.expect(job.err == null);
    const resp = job.resp.?;
    defer std.testing.allocator.free(resp);
    try std.testing.expect(std.mem.find(u8, resp, "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 1), app.count);
}

fn connectTestUnixSocket(socket_path: []const u8) !std.c.fd_t {
    const fd = try createNonBlockUnixSocket();
    errdefer _ = std.c.close(fd);
    configureNoSigpipe(fd);

    const addr = makeUnixAddr(socket_path);

    const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
    if (std.c.connect(fd, @ptrCast(&addr), addr_len) != 0) {
        const e = std.c.errno(-1);
        if (e != .INPROGRESS and e != .AGAIN) return error.ConnectFailed;
        var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
        if (std.c.poll(&pfd, 1, 2_000) <= 0) return error.ConnectTimeout;
    }
    return fd;
}

fn bindAndCloseStaleSocket(sock_path: []const u8) !void {
    const fd = try createNonBlockUnixSocket();
    defer _ = std.c.close(fd);

    const addr = makeUnixAddr(sock_path);

    const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
    if (std.c.bind(fd, @ptrCast(&addr), addr_len) != 0) return error.SocketBindFailed;
}

test "deep-path fallback preserves discoverSocket symmetry, isolates directories, and prunes real stale fallback sockets" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const long_sub_a = "deep_dir_alpha_0123456789/nested_segment_0123456789/extra_padding_0123456789/final_leaf_dir_a";
    const long_sub_b = "deep_dir_bravo_0123456789/nested_segment_0123456789/extra_padding_0123456789/final_leaf_dir_b";
    try tmp.dir.createDirPath(io, long_sub_a);
    try tmp.dir.createDirPath(io, long_sub_b);

    const dir_a = try tmp.dir.realPathFileAlloc(io, long_sub_a, alloc);
    defer alloc.free(dir_a);
    const dir_b = try tmp.dir.realPathFileAlloc(io, long_sub_b, alloc);
    defer alloc.free(dir_b);

    try std.testing.expect(dir_a.len > MAX_SUN_PATH);
    try std.testing.expect(dir_b.len > MAX_SUN_PATH);

    const fb_dir = try fallbackDirAlloc(alloc);
    defer alloc.free(fb_dir);
    var fb_init_dir = try ensureSecureDir(alloc, fb_dir);
    fb_init_dir.close();

    var pref_a_buf: [16]u8 = undefined;
    var pref_b_buf: [16]u8 = undefined;
    const pref_a = fallbackPrefix(dir_a, "sameapp", &pref_a_buf);
    const pref_b = fallbackPrefix(dir_b, "sameapp", &pref_b_buf);
    try std.testing.expect(!std.mem.eql(u8, pref_a, pref_b));

    // Seed real Unix domain sockets (S_IFSOCK) owned by dead PIDs in fallback dir.
    const stale_fb_a = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}-9999999.sock", .{ fb_dir, pref_a }, 0);
    defer alloc.free(stale_fb_a);
    const stale_fb_b = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}-9999998.sock", .{ fb_dir, pref_b }, 0);
    defer alloc.free(stale_fb_b);
    _ = std.c.unlink(stale_fb_a);
    _ = std.c.unlink(stale_fb_b);
    defer _ = std.c.unlink(stale_fb_a);
    defer _ = std.c.unlink(stale_fb_b);

    try bindAndCloseStaleSocket(stale_fb_a);
    try bindAndCloseStaleSocket(stale_fb_b);

    // Public cleanupStaleSockets must prune dir_a's fallback socket while leaving dir_b's intact.
    var dir_a_init = try ensureSecureDir(alloc, dir_a);
    dir_a_init.close();
    cleanupStaleSockets(alloc, dir_a, "sameapp");
    var fb_vdir = openVerifiedDir(alloc, fb_dir).?;
    defer fb_vdir.close();
    const fb_fd = fb_vdir.fd;
    const base_a_z = try alloc.dupeSentinel(u8, std.fs.path.basename(stale_fb_a), 0);
    defer alloc.free(base_a_z);
    const base_b_z = try alloc.dupeSentinel(u8, std.fs.path.basename(stale_fb_b), 0);
    defer alloc.free(base_b_z);
    try std.testing.expectError(error.StatFailed, statAtNoFollow(fb_fd, base_a_z));
    _ = try statAtNoFollow(fb_fd, base_b_z);

    // Re-seed stale_fb_a + direct stale file in dir_a and verify LiveSocketServer.init prunes both.
    try bindAndCloseStaleSocket(stale_fb_a);
    const stale_direct_a = try std.fmt.allocPrintSentinel(alloc, "{s}/sameapp-9999997.sock", .{dir_a}, 0);
    defer alloc.free(stale_direct_a);
    const fda = std.c.open(stale_direct_a, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    try std.testing.expect(fda >= 0);
    _ = std.c.close(fda);

    var srv_a = try LiveSocketServer.init(alloc, .{ .app_name = "sameapp", .dir_override = dir_a });
    defer srv_a.deinit();

    try std.testing.expect(std.mem.startsWith(u8, srv_a.path(), fb_dir));
    try std.testing.expectError(error.StatFailed, statAtNoFollow(fb_fd, base_a_z));
    _ = try statAtNoFollow(fb_fd, base_b_z);
    try std.testing.expect(std.c.open(stale_direct_a, .{ .ACCMODE = .RDONLY }) < 0);

    // Start srv_b with the same app_name in a different deep directory: no collision.
    var srv_b = try LiveSocketServer.init(alloc, .{ .app_name = "sameapp", .dir_override = dir_b });
    defer srv_b.deinit();

    try std.testing.expect(!std.mem.eql(u8, srv_a.path(), srv_b.path()));
    try std.testing.expectError(error.StatFailed, statAtNoFollow(fb_fd, base_b_z));

    // Symmetric discovery (including trailing slash normalization).
    const disc_a = try discoverSocket(alloc, "sameapp", dir_a);
    defer alloc.free(disc_a);
    try std.testing.expectEqualStrings(srv_a.path(), disc_a);

    const dir_a_slash = try std.fmt.allocPrint(alloc, "{s}/", .{dir_a});
    defer alloc.free(dir_a_slash);
    const disc_a_slash = try discoverSocket(alloc, "sameapp", dir_a_slash);
    defer alloc.free(disc_a_slash);
    try std.testing.expectEqualStrings(srv_a.path(), disc_a_slash);

    const disc_b = try discoverSocket(alloc, "sameapp", dir_b);
    defer alloc.free(disc_b);
    try std.testing.expectEqualStrings(srv_b.path(), disc_b);
}

test "aliased and non-canonical directory paths resolve symmetrically and stay connectable" {
    const alloc = std.testing.allocator;
    const pid = std.c.getpid();
    const base_short = try std.fmt.allocPrint(alloc, "/tmp/kiln-alias-{d}", .{pid});
    defer alloc.free(base_short);
    const base_z = try alloc.dupeSentinel(u8, base_short, 0);
    defer alloc.free(base_z);
    defer _ = std.c.rmdir(base_z);

    // Build a >120-byte non-canonical alias of the short directory using "/." segments.
    var long_alias: std.ArrayList(u8) = .empty;
    defer long_alias.deinit(alloc);
    try long_alias.appendSlice(alloc, base_short);
    while (long_alias.items.len <= MAX_SUN_PATH + 20) {
        try long_alias.appendSlice(alloc, "/.");
    }

    var base_vdir = try ensureSecureDir(alloc, base_short);
    base_vdir.close();
    var srv = try LiveSocketServer.init(alloc, .{
        .app_name = "aliastest",
        .dir_override = long_alias.items,
    });
    defer srv.deinit();

    // Returned path is canonical, fits sun_path, and matches discovery from both forms.
    try std.testing.expect(srv.path().len <= MAX_SUN_PATH);
    const d_short = try discoverSocket(alloc, "aliastest", base_short);
    defer alloc.free(d_short);
    const d_alias = try discoverSocket(alloc, "aliastest", long_alias.items);
    defer alloc.free(d_alias);
    try std.testing.expectEqualStrings(srv.path(), d_short);
    try std.testing.expectEqualStrings(srv.path(), d_alias);

    // On macOS, /tmp and /private/tmp must also agree symmetrically.
    if (builtin.os.tag == .macos) {
        const priv = try std.fmt.allocPrint(alloc, "/private{s}", .{base_short});
        defer alloc.free(priv);
        const d_priv = try discoverSocket(alloc, "aliastest", priv);
        defer alloc.free(d_priv);
        try std.testing.expectEqualStrings(srv.path(), d_priv);
    }
}

test "symlinked socket directory and init error paths reject cleanly without leaking" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "real_dir");
    try tmp.dir.symLink(io, "real_dir", "link_dir", .{ .is_directory = true });

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root_abs);
    const link_path = try std.fmt.allocPrint(alloc, "{s}/link_dir", .{root_abs});
    defer alloc.free(link_path);
    const link_slash = try std.fmt.allocPrint(alloc, "{s}/link_dir/", .{root_abs});
    defer alloc.free(link_slash);

    try std.testing.expectError(error.InsecureSocketDir, LiveSocketServer.init(alloc, .{
        .app_name = "symtest",
        .dir_override = link_path,
    }));
    try std.testing.expectError(error.InsecureSocketDir, LiveSocketServer.init(alloc, .{
        .app_name = "symtest",
        .dir_override = link_slash,
    }));
    try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "symtest", link_path));

    // Force SocketBindFailed by making the target socket path a directory, verifying zero leaks.
    const fail_dir = try std.fmt.allocPrint(alloc, "/tmp/kiln-bindfail-{d}", .{std.c.getpid()});
    defer alloc.free(fail_dir);
    const fail_dir_z = try alloc.dupeSentinel(u8, fail_dir, 0);
    defer alloc.free(fail_dir_z);
    var fail_vdir = try ensureSecureDir(alloc, fail_dir);
    fail_vdir.close();
    defer _ = std.c.rmdir(fail_dir_z);

    const canon_fail = try canonicalizeDirAlloc(alloc, fail_dir);
    defer alloc.free(canon_fail);
    const blocker = try formatSocketPathAlloc(alloc, canon_fail, "bf", std.c.getpid());
    defer alloc.free(blocker);
    const blocker_z = try alloc.dupeSentinel(u8, blocker, 0);
    defer alloc.free(blocker_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.mkdir(blocker_z, 0o700));
    defer _ = std.c.rmdir(blocker_z);

    try std.testing.expectError(error.SocketBindFailed, LiveSocketServer.init(alloc, .{
        .app_name = "bf",
        .dir_override = fail_dir,
    }));
}

test "pollOnce is strictly non-blocking on stalled client, drains via POLL.OUT in order, and serves healthy peers" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_abs);

    var srv = try LiveSocketServer.init(alloc, .{
        .app_name = "nonblock",
        .dir_override = dir_abs,
        .write_timeout_ms = 500,
        .max_outbuf_bytes = 2 * 1024 * 1024,
    });
    defer srv.deinit();

    const EchoBig = struct {
        payload: [64 * 1024]u8 = @splat('X'),
        fn handle(self: *@This(), line: []const u8, w: *std.Io.Writer) anyerror!void {
            if (std.mem.eql(u8, line, "ping")) {
                try w.writeAll("{\"ok\":true,\"pong\":true}\n");
            } else {
                try w.writeAll("{\"ok\":true,\"tag\":\"");
                try w.writeAll(line);
                try w.writeAll("\",\"pad\":\"");
                try w.writeAll(&self.payload);
                try w.writeAll("\"}\n");
            }
        }
    };
    var handler = EchoBig{};

    // Four bytes per pump, even when the kernel has room for the whole response.
    {
        try std.testing.expect(!srv.waitForWork(0));
        const client = try connectTestUnixSocket(srv.path());
        try std.testing.expect(srv.waitForWork(0));
        _ = srv.pollOnceWithHandler(&handler, EchoBig.handle);
        try std.testing.expect(!srv.waitForWork(0));
        defer _ = std.c.close(client);
        try writeDeadline(client, "ping\n", null);
        try std.testing.expect(srv.waitForWork(0));
        srv.write_budget_bytes = 4;
        try std.testing.expectEqual(@as(usize, 1), srv.pollOnceWithHandler(&handler, EchoBig.handle));
        const response = "{\"ok\":true,\"pong\":true}\n";
        try std.testing.expectEqual(response.len - 4, srv.clients.items[0].pendingOutLen());
        try std.testing.expect(srv.hasPendingWrites());
        try std.testing.expect(srv.waitForWork(0));
        srv.write_budget_bytes = response.len;
        _ = srv.pollOnceWithHandler(&handler, EchoBig.handle);
        try std.testing.expect(!srv.hasPendingWrites());
    }
    _ = srv.pollOnceWithHandler(&handler, EchoBig.handle);
    srv.write_budget_bytes = 512 * 1024;
    const stalled_fd = try connectTestUnixSocket(srv.path());
    defer _ = std.c.close(stalled_fd);

    const small_buf: c_int = 4096;
    _ = std.c.setsockopt(stalled_fd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &small_buf, @sizeOf(c_int));

    var accept_spins: usize = 0;
    while (srv.clientCount() == 0 and accept_spins < 100) : (accept_spins += 1) {
        _ = srv.pollOnceWithHandler(&handler, EchoBig.handle);
        _ = srv.waitForWork(2);
    }
    try std.testing.expectEqual(@as(usize, 1), srv.clientCount());
    _ = std.c.setsockopt(srv.clients.items[0].fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &small_buf, @sizeOf(c_int));

    // Send requests without reading until server queues unsent outbound data.
    var sent_cmds: usize = 0;
    var max_poll_ms: u64 = 0;
    while (sent_cmds < 32 and srv.clientCount() == 1 and !srv.clients.items[0].hasPendingOut()) : (sent_cmds += 1) {
        var cmd_buf: [32]u8 = undefined;
        const cmd = try std.fmt.bufPrint(&cmd_buf, "m{d}\n", .{sent_cmds});
        const dl = deadlineFromTimeoutMs(monotonicNs(), 2_000);
        try std.testing.expect(writeAllDeadline(stalled_fd, cmd, dl));

        var sub_spins: usize = 0;
        while (sub_spins < 20 and srv.clientCount() == 1) : (sub_spins += 1) {
            const t0 = monotonicNs();
            const n = srv.pollOnceWithHandler(&handler, EchoBig.handle);
            const dt_ms = (monotonicNs() - t0) / std.time.ns_per_ms;
            if (dt_ms > max_poll_ms) max_poll_ms = dt_ms;
            if (n > 0 or (srv.clientCount() == 1 and srv.clients.items[0].hasPendingOut())) break;
            var pfd = [1]std.c.pollfd{.{ .fd = srv.clients.items[0].fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 2);
        }
    }

    try std.testing.expectEqual(@as(usize, 1), srv.clientCount());
    try std.testing.expect(srv.clients.items[0].hasPendingOut());
    try std.testing.expect(max_poll_ms < 100);

    // Queue one more pipelined command while stalled to verify FIFO resumption after drain.
    {
        var cmd_buf: [32]u8 = undefined;
        const cmd = try std.fmt.bufPrint(&cmd_buf, "m{d}\n", .{sent_cmds});
        const dl = deadlineFromTimeoutMs(monotonicNs(), 2_000);
        try std.testing.expect(writeAllDeadline(stalled_fd, cmd, dl));
        sent_cmds += 1;
    }

    // While client 1 is stalled, a second healthy client must be served immediately.
    const HealthyJob = struct {
        sock_path: []const u8,
        resp: ?[]u8 = null,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            self.resp = sendLine(std.testing.allocator, self.sock_path, "ping", 2_000) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var job = HealthyJob{ .sock_path = srv.path() };
    var thr = try std.Thread.spawn(.{}, HealthyJob.run, .{&job});

    var spins: usize = 0;
    while (spins < 200) : (spins += 1) {
        const t0 = monotonicNs();
        const handled = srv.pollOnceWithHandler(&handler, EchoBig.handle);
        const dt_ms = (monotonicNs() - t0) / std.time.ns_per_ms;
        try std.testing.expect(dt_ms < 100);
        if (handled > 0) break;
        _ = srv.waitForWork(2);
    }
    thr.join();
    try std.testing.expect(job.err == null);
    const pong = job.resp.?;
    defer alloc.free(pong);
    try std.testing.expectEqualStrings("{\"ok\":true,\"pong\":true}", pong);

    // Now drain all queued responses on client 1 and verify exact FIFO tag order.
    var received_lines: usize = 0;
    var line_acc: std.ArrayList(u8) = .empty;
    defer line_acc.deinit(alloc);
    var read_buf: [16 * 1024]u8 = undefined;
    const drain_deadline = deadlineFromTimeoutMs(monotonicNs(), 5_000);
    while (received_lines < sent_cmds and monotonicNs() < drain_deadline) {
        const t0 = monotonicNs();
        _ = srv.pollOnceWithHandler(&handler, EchoBig.handle);
        const dt_ms = (monotonicNs() - t0) / std.time.ns_per_ms;
        try std.testing.expect(dt_ms < 100);

        const rc = std.c.read(stalled_fd, &read_buf, read_buf.len);
        if (rc > 0) {
            try line_acc.appendSlice(alloc, read_buf[0..@intCast(rc)]);
            while (std.mem.findScalar(u8, line_acc.items, '\n')) |nl| {
                var exp_buf: [48]u8 = undefined;
                const exp_prefix = try std.fmt.bufPrint(&exp_buf, "{{\"ok\":true,\"tag\":\"m{d}\",\"pad\":\"", .{received_lines});
                try std.testing.expect(std.mem.startsWith(u8, line_acc.items[0..nl], exp_prefix));
                consumePrefix(&line_acc, nl + 1);
                received_lines += 1;
            }
        } else {
            var pfd = [1]std.c.pollfd{.{ .fd = stalled_fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 2);
        }
    }
    try std.testing.expectEqual(sent_cmds, received_lines);
    try std.testing.expectEqual(@as(usize, 1), srv.clientCount());
    try std.testing.expect(!srv.clients.items[0].hasPendingOut());
}

test "permanently stalled client is dropped after write_timeout_ms without stalling pollOnce" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_abs);

    var srv = try LiveSocketServer.init(alloc, .{
        .app_name = "stalldrop",
        .dir_override = dir_abs,
        .write_timeout_ms = 60,
        .max_outbuf_bytes = 2 * 1024 * 1024,
    });
    defer srv.deinit();

    const BigResp = struct {
        payload: [64 * 1024]u8 = @splat('Z'),
        fn handle(self: *@This(), _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll(&self.payload);
            try w.writeByte('\n');
        }
    };
    var handler = BigResp{};

    const cfd = try connectTestUnixSocket(srv.path());
    defer _ = std.c.close(cfd);

    const small_buf: c_int = 4096;
    _ = std.c.setsockopt(cfd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &small_buf, @sizeOf(c_int));

    var spins: usize = 0;
    while (srv.clientCount() == 0 and spins < 100) : (spins += 1) {
        _ = srv.pollOnceWithHandler(&handler, BigResp.handle);
        _ = srv.waitForWork(2);
    }
    try std.testing.expectEqual(@as(usize, 1), srv.clientCount());
    _ = std.c.setsockopt(srv.clients.items[0].fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &small_buf, @sizeOf(c_int));

    var k: usize = 0;
    while (k < 32 and srv.clientCount() == 1 and !srv.clients.items[0].hasPendingOut()) : (k += 1) {
        const dl = deadlineFromTimeoutMs(monotonicNs(), 2_000);
        try std.testing.expect(writeAllDeadline(cfd, "go\n", dl));
        var s: usize = 0;
        while (s < 20 and srv.clientCount() == 1) : (s += 1) {
            const t0 = monotonicNs();
            const n = srv.pollOnceWithHandler(&handler, BigResp.handle);
            const dt_ms = (monotonicNs() - t0) / std.time.ns_per_ms;
            try std.testing.expect(dt_ms < 50);
            if (n > 0 or (srv.clientCount() == 1 and srv.clients.items[0].hasPendingOut())) break;
            var pfd = [1]std.c.pollfd{.{ .fd = srv.clients.items[0].fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 2);
        }
    }
    try std.testing.expectEqual(@as(usize, 1), srv.clientCount());
    try std.testing.expect(srv.clients.items[0].hasPendingOut());

    // Keep polling non-blockingly; stalled client must be evicted once write_timeout_ms (60ms) passes.
    const drop_deadline = deadlineFromTimeoutMs(monotonicNs(), 1_500);
    while (srv.clientCount() > 0 and monotonicNs() < drop_deadline) {
        const t0 = monotonicNs();
        _ = srv.pollOnceWithHandler(&handler, BigResp.handle);
        const dt_ms = (monotonicNs() - t0) / std.time.ns_per_ms;
        try std.testing.expect(dt_ms < 50);
        _ = srv.waitForWork(5);
    }
    try std.testing.expectEqual(@as(usize, 0), srv.clientCount());
}

test "max_outbuf_bytes cap, abrupt peer close (SIGPIPE safety), and early EOF handling" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_abs);

    var srv = try LiveSocketServer.init(alloc, .{
        .app_name = "captest",
        .dir_override = dir_abs,
        .write_timeout_ms = 5_000,
        .max_outbuf_bytes = 4096,
    });
    defer srv.deinit();

    const HugeResp = struct {
        payload: [256 * 1024]u8 = @splat('Q'),
        fn handle(self: *@This(), _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll(&self.payload);
            try w.writeByte('\n');
        }
    };
    var handler = HugeResp{};

    // 1. Outbound cap exceeded -> client evicted cleanly (not OOM, not waiting 5s).
    {
        const cfd = try connectTestUnixSocket(srv.path());
        defer _ = std.c.close(cfd);
        const small_buf: c_int = 4096;
        _ = std.c.setsockopt(cfd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &small_buf, @sizeOf(c_int));

        var spins: usize = 0;
        while (srv.clientCount() == 0 and spins < 100) : (spins += 1) {
            _ = srv.pollOnceWithHandler(&handler, HugeResp.handle);
            _ = srv.waitForWork(2);
        }
        try std.testing.expectEqual(@as(usize, 1), srv.clientCount());
        _ = std.c.setsockopt(srv.clients.items[0].fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &small_buf, @sizeOf(c_int));

        const dl = deadlineFromTimeoutMs(monotonicNs(), 2_000);
        try std.testing.expect(writeAllDeadline(cfd, "huge\n", dl));

        var pump_spins: usize = 0;
        while (srv.clientCount() > 0 and pump_spins < 100) : (pump_spins += 1) {
            _ = srv.pollOnceWithHandler(&handler, HugeResp.handle);
            if (srv.clientCount() > 0) {
                var pfd = [1]std.c.pollfd{.{ .fd = srv.clients.items[0].fd, .events = std.posix.POLL.IN, .revents = 0 }};
                _ = std.c.poll(&pfd, 1, 2);
            }
        }
        try std.testing.expectEqual(@as(usize, 0), srv.clientCount());
    }

    // 2. Peer writes command and immediately closes socket -> server writes into closed pipe without SIGPIPE.
    {
        const cfd = try connectTestUnixSocket(srv.path());
        const dl = deadlineFromTimeoutMs(monotonicNs(), 2_000);
        try std.testing.expect(writeAllDeadline(cfd, "bye\n", dl));
        _ = std.c.close(cfd);

        var spins: usize = 0;
        while (spins < 50) : (spins += 1) {
            _ = srv.pollOnceWithHandler(&handler, HugeResp.handle);
            if (srv.clientCount() == 0 and spins > 5) break;
            _ = srv.waitForWork(2);
        }
        try std.testing.expectEqual(@as(usize, 0), srv.clientCount());
    }

    // 3. sendLine receives UnexpectedEof when server rejects a connection at MAX_CLIENTS.
    {
        var fillers: [MAX_CLIENTS]std.c.fd_t = undefined;
        var filled: usize = 0;
        defer for (fillers[0..filled]) |fd| {
            _ = std.c.close(fd);
        };
        for (&fillers) |*slot_fd| {
            slot_fd.* = try connectTestUnixSocket(srv.path());
            filled += 1;
            var s: usize = 0;
            while (srv.clientCount() < filled and s < 50) : (s += 1) {
                _ = srv.pollOnceWithHandler(&handler, HugeResp.handle);
                _ = srv.waitForWork(2);
            }
        }
        try std.testing.expectEqual(MAX_CLIENTS, srv.clientCount());

        const RejectJob = struct {
            sock_path: []const u8,
            err: ?anyerror = null,
            done: std.atomic.Value(bool) = .init(false),
            fn run(self: *@This()) void {
                defer self.done.store(true, .release);
                if (sendLine(std.testing.allocator, self.sock_path, "overflow", 2_000)) |r| {
                    std.testing.allocator.free(r);
                } else |e| {
                    self.err = e;
                }
            }
        };
        var rj = RejectJob{ .sock_path = srv.path() };
        var thr = try std.Thread.spawn(.{}, RejectJob.run, .{&rj});

        var s: usize = 0;
        while (s < 100 and !rj.done.load(.acquire)) : (s += 1) {
            _ = srv.pollOnceWithHandler(&handler, HugeResp.handle);
            _ = srv.waitForWork(2);
        }
        thr.join();
        try std.testing.expect(rj.err != null);
        try std.testing.expect(rj.err.? != error.InsecureSocket);
    }
}

test "oversized input line returns line_too_long and preserves subsequent commands" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_abs);

    var srv = try LiveSocketServer.init(alloc, .{
        .app_name = "oversize",
        .dir_override = dir_abs,
    });
    defer srv.deinit();

    const Echo = struct {
        fn handle(_: *@This(), line: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.print("{{\"ok\":true,\"echo\":\"{s}\"}}\n", .{line});
        }
    };
    var handler = Echo{};

    const ClientJob = struct {
        sock_path: []const u8,
        first_resp: ?[]u8 = null,
        second_resp: ?[]u8 = null,
        err: ?anyerror = null,
        done: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            defer self.done.store(true, .release);
            const fd = connectTestUnixSocket(self.sock_path) catch |e| {
                self.err = e;
                return;
            };
            defer _ = std.c.close(fd);
            const dl = deadlineFromTimeoutMs(monotonicNs(), 30_000);
            const big = std.testing.allocator.alloc(u8, MAX_LINE_BYTES + 128) catch |e| {
                self.err = e;
                return;
            };
            defer std.testing.allocator.free(big);
            @memset(big, 'a');
            big[big.len - 1] = '\n';

            if (!writeAllDeadline(fd, big, dl) or !writeAllDeadline(fd, "after\n", dl)) {
                self.err = error.WriteFailed;
                return;
            }
            var lines: std.ArrayList(u8) = .empty;
            defer lines.deinit(std.testing.allocator);
            var buf: [1024]u8 = undefined;
            var nl_count: usize = 0;
            while (nl_count < 2 and monotonicNs() < dl) {
                var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
                if (std.c.poll(&pfd, 1, 50) <= 0) continue;
                const n = std.c.read(fd, &buf, buf.len);
                if (n <= 0) break;
                for (buf[0..@intCast(n)]) |b| {
                    if (b == '\n') nl_count += 1;
                }
                lines.appendSlice(std.testing.allocator, buf[0..@intCast(n)]) catch |e| {
                    self.err = e;
                    return;
                };
            }
            var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, lines.items, "\n"), '\n');
            if (it.next()) |l1| self.first_resp = std.testing.allocator.dupe(u8, l1) catch null;
            if (it.next()) |l2| self.second_resp = std.testing.allocator.dupe(u8, l2) catch null;
        }
    };
    var job = ClientJob{ .sock_path = srv.path() };
    var thr = try std.Thread.spawn(.{}, ClientJob.run, .{&job});

    // Pump until the client exits. Its deadline bounds a hang, so a pump count would only add a
    // second limit that depends on how the threads are scheduled.
    while (!job.done.load(.acquire)) {
        _ = srv.pollOnceWithHandler(&handler, Echo.handle);
        _ = srv.waitForWork(5);
    }
    thr.join();
    defer for ([_]?[]u8{ job.first_resp, job.second_resp }) |resp| if (resp) |r| alloc.free(r);

    try std.testing.expectEqual(@as(?anyerror, null), job.err);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"line_too_long\"}", job.first_resp orelse "");
    try std.testing.expectEqualStrings("{\"ok\":true,\"echo\":\"after\"}", job.second_resp orelse "");
}

test "a line split across reads is searched for LF once and leaves no stale scan offset" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(dir_abs);

    var srv = try LiveSocketServer.init(alloc, .{ .app_name = "scan", .dir_override = dir_abs, .max_line_bytes = 64 });
    defer srv.deinit();
    const Echo = struct {
        fn handle(_: *@This(), line: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll(line);
        }
    };
    var handler = Echo{};
    const fd = try connectTestUnixSocket(srv.path());
    defer _ = std.c.close(fd);

    // Each write is delivered whole before the pump: AF_UNIX sends complete synchronously.
    const long: [65]u8 = @splat('x');
    const steps = [_]struct { send: []const u8, reply: []const u8 = "", buffered: usize = 0 }{
        .{ .send = "abc", .buffered = 3 },
        .{ .send = "def", .buffered = 6 },
        // The next LF sits before the previous scan offset once the first line is consumed.
        .{ .send = "g\n1\n\n2\ntail", .reply = "abcdefg\n1\n2\n", .buffered = 4 },
        .{ .send = "\n", .reply = "tail\n" },
        .{ .send = "partial", .buffered = 7 },
        .{ .send = &long },
        .{ .send = "x\n3\nab", .reply = "{\"ok\":false,\"error\":\"line_too_long\"}\n3\n", .buffered = 2 },
        .{ .send = "\n", .reply = "ab\n" },
    };
    var buf: [256]u8 = undefined;
    for (steps) |step| {
        try std.testing.expect(writeAllDeadline(fd, step.send, 0));
        _ = srv.pollOnceWithHandler(&handler, Echo.handle);
        const slot = &srv.clients.items[0];
        try std.testing.expectEqual(step.buffered, slot.in_buf.items.len);
        try std.testing.expectEqual(step.buffered, slot.in_scanned);
        const n = std.c.recv(fd, &buf, buf.len, std.c.MSG.DONTWAIT);
        try std.testing.expectEqualStrings(step.reply, buf[0..@intCast(@max(n, 0))]);
    }
}

test "LiveSocketServer and sendLineWithOptions validate config bounds, scale max_outbuf_bytes, and round-trip >256 KiB payloads" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_abs);

    // 1. Fail-fast config validation (zero leaks, zero invalid allocations).
    try std.testing.expectError(error.InvalidConfig, LiveSocketServer.init(alloc, .{
        .app_name = "badcfg",
        .dir_override = dir_abs,
        .max_line_bytes = 0,
    }));
    try std.testing.expectError(error.InvalidConfig, LiveSocketServer.init(alloc, .{
        .app_name = "badcfg",
        .dir_override = dir_abs,
        .max_line_bytes = HARD_MAX_LINE_BYTES + 1,
    }));
    try std.testing.expectError(error.InvalidConfig, LiveSocketServer.init(alloc, .{
        .app_name = "badcfg",
        .dir_override = dir_abs,
        .max_line_bytes = std.math.maxInt(usize),
    }));
    try std.testing.expectError(error.InvalidConfig, LiveSocketServer.init(alloc, .{
        .app_name = "badcfg",
        .dir_override = dir_abs,
        .max_outbuf_bytes = 0,
    }));
    try std.testing.expectError(error.InvalidConfig, LiveSocketServer.init(alloc, .{
        .app_name = "badcfg",
        .dir_override = dir_abs,
        .max_outbuf_bytes = HARD_MAX_OUTBUF_BYTES + 1,
    }));
    try std.testing.expectError(error.InvalidConfig, sendLineWithOptions(alloc, "/tmp/unused.sock", "ping", .{
        .max_line_bytes = 0,
    }));
    try std.testing.expectError(error.InvalidConfig, sendLineWithOptions(alloc, "/tmp/unused.sock", "ping", .{
        .max_line_bytes = HARD_MAX_LINE_BYTES + 1,
    }));

    // 2. Outbound buffer cap scales with max_line_bytes and stays capped at HARD_MAX_OUTBUF_BYTES.
    {
        var srv_4m = try LiveSocketServer.init(alloc, .{
            .app_name = "scale4m",
            .dir_override = dir_abs,
            .max_line_bytes = 4 * 1024 * 1024,
        });
        defer srv_4m.deinit();
        try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), srv_4m.max_line_bytes);
        try std.testing.expectEqual(@as(usize, 8 * 1024 * 1024), srv_4m.max_outbuf_bytes);

        var srv_max = try LiveSocketServer.init(alloc, .{
            .app_name = "scalemax",
            .dir_override = dir_abs,
            .max_line_bytes = HARD_MAX_LINE_BYTES,
        });
        defer srv_max.deinit();
        try std.testing.expectEqual(HARD_MAX_LINE_BYTES, srv_max.max_line_bytes);
        try std.testing.expectEqual(HARD_MAX_OUTBUF_BYTES, srv_max.max_outbuf_bytes);
    }

    // 3. Round-trip a 350 KiB (> 256 KiB) request and response, and enforce client max_line_bytes.
    {
        var srv = try LiveSocketServer.init(alloc, .{
            .app_name = "bigline",
            .dir_override = dir_abs,
            .max_line_bytes = 512 * 1024,
        });
        defer srv.deinit();

        const Echo = struct {
            fn handle(_: *@This(), line: []const u8, w: *std.Io.Writer) anyerror!void {
                try w.writeAll(line);
                try w.writeByte('\n');
            }
        };
        var handler = Echo{};

        const payload_len: usize = 350 * 1024;
        const req = try alloc.alloc(u8, payload_len);
        defer alloc.free(req);
        @memset(req, 'K');
        const prefix = "{\"ok\":true,\"blob\":\"";
        const suffix = "\"}";
        @memcpy(req[0..prefix.len], prefix);
        @memcpy(req[req.len - suffix.len ..], suffix);

        const Job = struct {
            sock_path: []const u8,
            req: []const u8,
            opts: SendOptions,
            resp: ?[]u8 = null,
            err: ?anyerror = null,
            done: std.atomic.Value(bool) = .init(false),
            fn run(self: *@This()) void {
                defer self.done.store(true, .release);
                self.resp = sendLineWithOptions(std.testing.allocator, self.sock_path, self.req, self.opts) catch |e| {
                    self.err = e;
                    return;
                };
            }
        };

        // The identical 350 KiB round-trip must respect each client's response limit.
        for ([_]usize{ 512 * 1024, 64 * 1024 }) |limit| {
            var job = Job{ .sock_path = srv.path(), .req = req, .opts = .{ .timeout_ms = 5_000, .max_line_bytes = limit } };
            var thr = try std.Thread.spawn(.{}, Job.run, .{&job});
            var spins: usize = 0;
            while (!job.done.load(.acquire) and spins < 1000) : (spins += 1) {
                _ = srv.pollOnceWithHandler(&handler, Echo.handle);
                if (!job.done.load(.acquire)) {
                    _ = srv.waitForWork(2);
                }
            }
            thr.join();
            if (limit >= req.len) {
                try std.testing.expect(job.err == null);
                defer alloc.free(job.resp.?);
                try std.testing.expectEqualStrings(req, job.resp.?);
            } else {
                try std.testing.expectEqual(@as(?anyerror, error.ResponseTooLong), job.err);
                try std.testing.expect(job.resp == null);
            }
        }
    }

    // 4. Server enforces custom small max_line_bytes for both LF and CRLF boundaries (exact passes, +1 rejected).
    {
        var srv = try LiveSocketServer.init(alloc, .{
            .app_name = "smalllim",
            .dir_override = dir_abs,
            .max_line_bytes = 64,
        });
        defer srv.deinit();

        const Echo = struct {
            fn handle(_: *@This(), line: []const u8, w: *std.Io.Writer) anyerror!void {
                try w.print("{{\"ok\":true,\"len\":{d}}}\n", .{line.len});
            }
        };
        var handler = Echo{};

        const Job = struct {
            sock_path: []const u8,
            resps: [5]?[]u8 = .{ null, null, null, null, null },
            err: ?anyerror = null,
            done: std.atomic.Value(bool) = .init(false),
            fn run(self: *@This()) void {
                defer self.done.store(true, .release);
                const fd = connectTestUnixSocket(self.sock_path) catch |e| {
                    self.err = e;
                    return;
                };
                defer _ = std.c.close(fd);
                const dl = deadlineFromTimeoutMs(monotonicNs(), 3_000);
                // Exact 64 bytes with LF and CRLF pass; 65 bytes with LF and CRLF fail; trailing "ok" passes.
                const exact_body: [64]u8 = @splat('a');
                const over_body: [65]u8 = @splat('b');
                const exact_lf = exact_body ++ "\n";
                const exact_crlf = exact_body ++ "\r\n";
                const over_lf = over_body ++ "\n";
                const over_crlf = over_body ++ "\r\n";
                const tail = "ok\n";
                if (!writeAllDeadline(fd, exact_lf ++ exact_crlf ++ over_lf ++ over_crlf ++ tail, dl)) {
                    self.err = error.WriteFailed;
                    return;
                }
                var lines: std.ArrayList(u8) = .empty;
                defer lines.deinit(std.testing.allocator);
                var buf: [1024]u8 = undefined;
                var nl_count: usize = 0;
                while (nl_count < 5 and monotonicNs() < dl) {
                    var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
                    if (std.c.poll(&pfd, 1, 20) <= 0) continue;
                    const n = std.c.read(fd, &buf, buf.len);
                    if (n <= 0) break;
                    for (buf[0..@intCast(n)]) |b| {
                        if (b == '\n') nl_count += 1;
                    }
                    lines.appendSlice(std.testing.allocator, buf[0..@intCast(n)]) catch |e| {
                        self.err = e;
                        return;
                    };
                }
                var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, lines.items, "\n"), '\n');
                for (&self.resps) |*dst| {
                    if (it.next()) |l| dst.* = std.testing.allocator.dupe(u8, l) catch null;
                }
            }
        };
        var job = Job{ .sock_path = srv.path() };
        var thr = try std.Thread.spawn(.{}, Job.run, .{&job});
        var spins: usize = 0;
        while (!job.done.load(.acquire) and spins < 400) : (spins += 1) {
            _ = srv.pollOnceWithHandler(&handler, Echo.handle);
            if (!job.done.load(.acquire)) {
                _ = srv.waitForWork(5);
            }
        }
        thr.join();
        try std.testing.expect(job.err == null);
        defer for (job.resps) |r| if (r) |s| alloc.free(s);
        try std.testing.expectEqualStrings("{\"ok\":true,\"len\":64}", job.resps[0].?);
        try std.testing.expectEqualStrings("{\"ok\":true,\"len\":64}", job.resps[1].?);
        try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"line_too_long\"}", job.resps[2].?);
        try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"line_too_long\"}", job.resps[3].?);
        try std.testing.expectEqualStrings("{\"ok\":true,\"len\":2}", job.resps[4].?);
    }
}

test "ensureSecureDir tightens permissive owned dirs and rejects symlinks, non-dirs, and invalid paths" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root_abs);

    // 1. Owned 0o755 and 0o777 directories are tightened to 0o700 and re-verified.
    inline for (.{
        .{ "perm755", @as(std.c.mode_t, 0o755) },
        .{ "perm777", @as(std.c.mode_t, 0o777) },
    }) |case| {
        const dir_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ root_abs, case[0] });
        defer alloc.free(dir_path);
        const dir_z = try alloc.dupeSentinel(u8, dir_path, 0);
        defer alloc.free(dir_z);

        try std.testing.expectEqual(@as(c_int, 0), std.c.mkdir(dir_z, 0o700));
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(dir_z, case[1]));

        var vdir = try ensureSecureDir(alloc, dir_path);
        defer vdir.close();
        try std.testing.expectEqual(@as(u32, 0), vdir.st.mode & 0o077);
        try std.testing.expectEqual(@as(u32, 0o700), vdir.st.mode & 0o777);
        try std.testing.expectEqual(std.c.getuid(), vdir.st.uid);

        const st = try statFd(vdir.fd);
        try std.testing.expectEqual(@as(u32, 0), st.mode & 0o077);
        try std.testing.expectEqual(@as(u32, 0o700), st.mode & 0o777);
    }

    // 2. Non-directory (regular file) is rejected.
    {
        var f = try tmp.dir.createFile(io, "not_a_dir", .{});
        f.close(io);
        const file_path = try std.fmt.allocPrint(alloc, "{s}/not_a_dir", .{root_abs});
        defer alloc.free(file_path);
        try std.testing.expectError(error.InsecureSocketDir, ensureSecureDir(alloc, file_path));
    }

    // 3. Symlink to a real directory (with or without trailing slash) is rejected.
    {
        try tmp.dir.createDirPath(io, "target_dir");
        try tmp.dir.symLink(io, "target_dir", "sym_dir", .{ .is_directory = true });
        const sym_path = try std.fmt.allocPrint(alloc, "{s}/sym_dir", .{root_abs});
        defer alloc.free(sym_path);
        const sym_slash = try std.fmt.allocPrint(alloc, "{s}/sym_dir/", .{root_abs});
        defer alloc.free(sym_slash);
        try std.testing.expectError(error.InsecureSocketDir, ensureSecureDir(alloc, sym_path));
        try std.testing.expectError(error.InsecureSocketDir, ensureSecureDir(alloc, sym_slash));
    }

    // 4. FIFO at the socket-dir path is rejected immediately without blocking (O_NONBLOCK | O_DIRECTORY).
    {
        const posix = struct {
            extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        };
        const fifo_path = try std.fmt.allocPrintSentinel(alloc, "{s}/dir_fifo", .{root_abs}, 0);
        defer alloc.free(fifo_path);
        try std.testing.expectEqual(@as(c_int, 0), posix.mkfifo(fifo_path, 0o600));
        try std.testing.expectError(error.InsecureSocketDir, ensureSecureDir(alloc, fifo_path));
        try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "fifotest", fifo_path));
    }

    // 5. Empty path and embedded NUL are rejected.
    // Note: cross-UID ownership rejection and no-op fchmod filesystems require root/special mounts
    // and are enforced by the st.uid != my_uid and post-fchmod (st_after.mode & 0o077) != 0 checks.
    try std.testing.expectError(error.InsecureSocketDir, ensureSecureDir(alloc, ""));
    try std.testing.expectError(error.InsecureSocketDir, ensureSecureDir(alloc, "/tmp/kiln\x00bad"));
}

test "discoverSocket, cleanupStaleSockets, and sendLine reject permissive dirs, permissive sockets, and symlinks" {
    const alloc = std.testing.allocator;

    // Use a short /tmp path so the server binds directly in sockdir (exercising the direct non-fallback path).
    const base_root = try std.fmt.allocPrint(alloc, "/tmp/kiln-sec-{d}", .{std.c.getpid()});
    defer alloc.free(base_root);
    const base_root_z = try alloc.dupeSentinel(u8, base_root, 0);
    defer alloc.free(base_root_z);
    var root_vdir = try ensureSecureDir(alloc, base_root);
    root_vdir.close();
    defer _ = std.c.rmdir(base_root_z);

    const dir_raw = try std.fmt.allocPrint(alloc, "{s}/d", .{base_root});
    defer alloc.free(dir_raw);
    const dir_raw_z = try alloc.dupeSentinel(u8, dir_raw, 0);
    defer alloc.free(dir_raw_z);
    var raw_vdir = try ensureSecureDir(alloc, dir_raw);
    raw_vdir.close();
    defer _ = std.c.rmdir(dir_raw_z);

    const dir_abs = try canonicalizeDirAlloc(alloc, dir_raw);
    defer alloc.free(dir_abs);
    const dir_z = try alloc.dupeSentinel(u8, dir_abs, 0);
    defer alloc.free(dir_z);

    var srv = try LiveSocketServer.init(alloc, .{
        .app_name = "secapp",
        .dir_override = dir_abs,
    });
    defer srv.deinit();

    // Ensure this test genuinely exercises the direct (non-fallback) directory path.
    try std.testing.expect(std.mem.startsWith(u8, srv.path(), dir_abs));

    const sock_z = try alloc.dupeSentinel(u8, srv.path(), 0);
    defer alloc.free(sock_z);
    defer {
        _ = std.c.chmod(dir_z, 0o700);
        _ = std.c.chmod(sock_z, 0o600);
    }

    // Verify server locked both directory (0o700) and socket node (0o600).
    {
        var vdir = openVerifiedDir(alloc, dir_abs).?;
        defer vdir.close();
        try std.testing.expectEqual(@as(u32, 0), vdir.st.mode & 0o077);
        const base_z = try alloc.dupeSentinel(u8, std.fs.path.basename(srv.path()), 0);
        defer alloc.free(base_z);
        const sst = try statAtNoFollow(vdir.fd, base_z);
        try std.testing.expectEqual(@as(u32, std.c.S.IFSOCK), sst.mode & std.c.S.IFMT);
        try std.testing.expectEqual(@as(u32, 0), sst.mode & 0o077);
        try std.testing.expectEqual(@as(u32, 0o600), sst.mode & 0o777);
    }

    // Baseline: discoverSocket finds the live socket cleanly.
    {
        const found = try discoverSocket(alloc, "secapp", dir_abs);
        defer alloc.free(found);
        try std.testing.expectEqualStrings(srv.path(), found);
    }

    // 1. Permissive directory modes (0o755, 0o777, 0o770, 0o701) are rejected by discoverSocket,
    //    sendLine, and cleanupStaleSockets.
    const stale_name = "secapp-9999999.sock";
    const stale_path = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}", .{ dir_abs, stale_name }, 0);
    defer alloc.free(stale_path);
    defer _ = std.c.unlink(stale_path);
    {
        const sfd = std.c.open(stale_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try std.testing.expect(sfd >= 0);
        _ = std.c.close(sfd);
    }

    for ([_]std.c.mode_t{ 0o755, 0o777, 0o770, 0o701 }) |bad_dir_mode| {
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(dir_z, bad_dir_mode));
        try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "secapp", dir_abs));
        try std.testing.expectError(error.InsecureSocket, sendLine(alloc, srv.path(), "ping", 200));

        // cleanupStaleSockets must not unlink entries in a permissive directory.
        cleanupStaleSockets(alloc, dir_abs, "secapp");
        const check_fd = std.c.open(stale_path, .{ .ACCMODE = .RDONLY });
        try std.testing.expect(check_fd >= 0);
        _ = std.c.close(check_fd);
    }
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(dir_z, 0o700));
    cleanupStaleSockets(alloc, dir_abs, "secapp");
    try std.testing.expect(std.c.open(stale_path, .{ .ACCMODE = .RDONLY }) < 0);

    // 2. Symlinked socket directory is rejected by discoverSocket, cleanupStaleSockets, and sendLine.
    const sym_dir = try std.fmt.allocPrint(alloc, "{s}/s", .{base_root});
    defer alloc.free(sym_dir);
    const sym_dir_z = try alloc.dupeSentinel(u8, sym_dir, 0);
    defer alloc.free(sym_dir_z);
    _ = std.c.unlink(sym_dir_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(dir_z, sym_dir_z));
    defer _ = std.c.unlink(sym_dir_z);
    try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "secapp", sym_dir));
    const sym_dir_sock = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ sym_dir, std.fs.path.basename(srv.path()) });
    defer alloc.free(sym_dir_sock);
    try std.testing.expectError(error.InsecureSocket, sendLine(alloc, sym_dir_sock, "ping", 200));
    {
        const sym_stale = try std.fmt.allocPrintSentinel(alloc, "{s}/secapp-9999998.sock", .{dir_abs}, 0);
        defer alloc.free(sym_stale);
        defer _ = std.c.unlink(sym_stale);
        const sfd = std.c.open(sym_stale, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try std.testing.expect(sfd >= 0);
        _ = std.c.close(sfd);
        cleanupStaleSockets(alloc, sym_dir, "secapp");
        const check_fd = std.c.open(sym_stale, .{ .ACCMODE = .RDONLY });
        try std.testing.expect(check_fd >= 0);
        _ = std.c.close(check_fd);
    }

    // 3. Permissive socket node (0o666, 0o644, 0o660) inside a 0o700 dir is rejected by discoverSocket and sendLine.
    for ([_]std.c.mode_t{ 0o666, 0o644, 0o660 }) |bad_sock_mode| {
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(sock_z, bad_sock_mode));
        try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "secapp", dir_abs));
        try std.testing.expectError(error.InsecureSocket, sendLine(alloc, srv.path(), "ping", 200));
    }
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(sock_z, 0o600));
    {
        const found = try discoverSocket(alloc, "secapp", dir_abs);
        defer alloc.free(found);
        try std.testing.expectEqualStrings(srv.path(), found);
    }

    // 4. Symlinked socket entry inside a 0o700 dir is rejected by discoverSocket and sendLine.
    const symlink_sock_name = try std.fmt.allocPrint(alloc, "symapp-{d}.sock", .{std.c.getpid()});
    defer alloc.free(symlink_sock_name);
    const symlink_sock_abs = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}", .{ dir_abs, symlink_sock_name }, 0);
    defer alloc.free(symlink_sock_abs);
    _ = std.c.unlink(symlink_sock_abs);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(sock_z, symlink_sock_abs));
    defer _ = std.c.unlink(symlink_sock_abs);
    try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "symapp", dir_abs));
    try std.testing.expectError(error.InsecureSocket, sendLine(alloc, symlink_sock_abs, "ping", 200));

    // 5. Regular file masquerading as a live socket is rejected by discoverSocket and sendLine.
    const reg_sock_name = try std.fmt.allocPrint(alloc, "regapp-{d}.sock", .{std.c.getpid()});
    defer alloc.free(reg_sock_name);
    const reg_sock_abs = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}", .{ dir_abs, reg_sock_name }, 0);
    defer alloc.free(reg_sock_abs);
    defer _ = std.c.unlink(reg_sock_abs);
    {
        const rfd = std.c.open(reg_sock_abs, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try std.testing.expect(rfd >= 0);
        _ = std.c.close(rfd);
    }
    try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "regapp", dir_abs));
    try std.testing.expectError(error.InsecureSocket, sendLine(alloc, reg_sock_abs, "ping", 200));

    // 6. FIFO masquerading as a live socket is rejected immediately without hanging.
    {
        const posix = struct {
            extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        };
        const fifo_sock_name = try std.fmt.allocPrint(alloc, "fifoapp-{d}.sock", .{std.c.getpid()});
        defer alloc.free(fifo_sock_name);
        const fifo_sock_abs = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}", .{ dir_abs, fifo_sock_name }, 0);
        defer alloc.free(fifo_sock_abs);
        defer _ = std.c.unlink(fifo_sock_abs);
        try std.testing.expectEqual(@as(c_int, 0), posix.mkfifo(fifo_sock_abs, 0o600));
        try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "fifoapp", dir_abs));
        try std.testing.expectError(error.InsecureSocket, sendLine(alloc, fifo_sock_abs, "ping", 200));
    }

    // A missing node and a securely owned socket with no listener have different remedies.
    const missing_sock = try std.fmt.allocPrintSentinel(alloc, "{s}/does-not-exist.sock", .{dir_abs}, 0);
    defer alloc.free(missing_sock);
    try std.testing.expectError(error.SocketNotFound, sendLine(alloc, missing_sock, "ping", 200));
    try bindAndCloseStaleSocket(missing_sock);
    defer _ = std.c.unlink(missing_sock);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(missing_sock, 0o600));
    try std.testing.expectError(error.ConnectionRefused, sendLine(alloc, missing_sock, "ping", 200));
    try std.testing.expectError(error.InsecureSocket, sendLine(alloc, "/tmp/bad\x00.sock", "ping", 200));
}

test "long-path fallback discovery rejects permissive requested dir and permissive socket node" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const long_sub = "deep_sec_0123456789/nested_sec_0123456789/extra_sec_0123456789/leaf_sec_dir";
    try tmp.dir.createDirPath(io, long_sub);
    const long_dir = try tmp.dir.realPathFileAlloc(io, long_sub, alloc);
    defer alloc.free(long_dir);
    try std.testing.expect(long_dir.len > MAX_SUN_PATH);

    const long_dir_z = try alloc.dupeSentinel(u8, long_dir, 0);
    defer alloc.free(long_dir_z);

    var srv = try LiveSocketServer.init(alloc, .{
        .app_name = "longsec",
        .dir_override = long_dir,
    });
    defer srv.deinit();

    const sock_z = try alloc.dupeSentinel(u8, srv.path(), 0);
    defer alloc.free(sock_z);
    defer {
        _ = std.c.chmod(long_dir_z, 0o700);
        _ = std.c.chmod(sock_z, 0o600);
    }

    // Baseline discovery works cleanly.
    {
        const found = try discoverSocket(alloc, "longsec", long_dir);
        defer alloc.free(found);
        try std.testing.expectEqualStrings(srv.path(), found);
    }

    // Widening the requested long dir causes discoverSocket to fail closed.
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(long_dir_z, 0o755));
    try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "longsec", long_dir));
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(long_dir_z, 0o700));

    // Widening the fallback socket node causes discoverSocket and sendLine to fail closed.
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(sock_z, 0o666));
    try std.testing.expectError(error.NoLiveSocket, discoverSocket(alloc, "longsec", long_dir));
    try std.testing.expectError(error.InsecureSocket, sendLine(alloc, srv.path(), "ping", 200));
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(sock_z, 0o600));

    // Tightening restores discovery.
    {
        const found = try discoverSocket(alloc, "longsec", long_dir);
        defer alloc.free(found);
        try std.testing.expectEqualStrings(srv.path(), found);
    }
}

test "Waker wakes once per arm on connect and on client input" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(dir_abs);
    var srv = try LiveSocketServer.init(alloc, .{ .app_name = "waker", .dir_override = dir_abs });
    defer srv.deinit();

    const Wakes = struct {
        var count = std.atomic.Value(u32).init(0);
        fn wake() void {
            _ = count.fetchAdd(1, .acq_rel);
        }
        fn nap(ms: c_int) void {
            var none: [0]std.c.pollfd = .{};
            _ = std.c.poll(&none, 0, ms);
        }
        /// Waits up to ~1 s for `count` to reach `n`.
        fn reach(n: u32) !void {
            var spins: usize = 0;
            while (count.load(.acquire) < n and spins < 1000) : (spins += 1) nap(1);
            try std.testing.expectEqual(n, count.load(.acquire));
        }
    };
    var waker: Waker = undefined;
    try waker.start(Wakes.wake);
    defer waker.deinit();

    // Idle server: an armed waker stays asleep and waitForWork() times out.
    waker.arm(&srv);
    try std.testing.expect(!srv.waitForWork(20));
    try Wakes.reach(0);

    // A connecting client wakes the host once; the wake does not repeat until re-armed.
    const fd = try connectTestUnixSocket(srv.path());
    defer _ = std.c.close(fd);
    try Wakes.reach(1);
    try std.testing.expect(srv.waitForWork(0));
    Wakes.nap(20);
    try Wakes.reach(1);

    // After the host pumps (accepting the client) and re-arms, client input wakes it again.
    const Noop = struct {
        fn handle(_: *const u8, _: []const u8, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"ok\":true}\n");
        }
    };
    const ctx: u8 = 0;
    _ = srv.pollOnceWithHandler(&ctx, Noop.handle);
    try std.testing.expectEqual(@as(usize, 1), srv.clientCount());
    waker.arm(&srv);
    Wakes.nap(20);
    try Wakes.reach(1);
    try std.testing.expectEqual(@as(isize, 6), std.c.write(fd, "{\"a\"}\n", 6));
    try Wakes.reach(2);
    try std.testing.expectEqual(@as(usize, 1), srv.pollOnceWithHandler(&ctx, Noop.handle));

    // With the worker stalled (here: absent), arm() wakes the host once the control pipe fills.
    var stalled: Waker = .{ .wake = Wakes.wake, .ctl = undefined, .thread = undefined };
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&stalled.ctl));
    defer for (stalled.ctl) |p| {
        _ = std.c.close(p);
    };
    for (stalled.ctl) |p| try setNonBlockAndCloexec(p);
    stalled.arm(&srv);
    try Wakes.reach(2); // idle server: the first arm only queues a snapshot
    var arms: usize = 1;
    while (Wakes.count.load(.acquire) == 2 and arms < 100_000) : (arms += 1) stalled.arm(&srv);
    try Wakes.reach(3);
}

test "discoverSocket listen-probes and skips bound sockets that are not listening" {
    const alloc = std.testing.allocator;
    const dir_abs = try std.fmt.allocPrint(alloc, "/tmp/kiln-probe-{d}", .{std.c.getpid()});
    defer alloc.free(dir_abs);
    var vdir = try ensureSecureDir(alloc, dir_abs);
    vdir.close();
    const dir_z = try alloc.dupeSentinel(u8, dir_abs, 0);
    defer alloc.free(dir_z);
    defer _ = std.c.rmdir(dir_z);

    var srv = try LiveSocketServer.init(alloc, .{ .app_name = "probeapp", .dir_override = dir_abs });
    defer srv.deinit();

    var child = try std.process.spawn(std.testing.io, .{ .argv = &.{ "sleep", "30" } });
    defer child.kill(std.testing.io);
    const hung_pid = child.id orelse return error.MissingChildPid;
    const hung_name = try std.fmt.allocPrint(alloc, "probeapp-{d}.sock", .{hung_pid});
    defer alloc.free(hung_name);
    const hung_path = try joinPathAlloc(alloc, dir_abs, hung_name);
    defer alloc.free(hung_path);
    try bindAndCloseStaleSocket(hung_path);
    const hung_z = try alloc.dupeSentinel(u8, hung_path, 0);
    defer alloc.free(hung_z);
    defer _ = std.c.unlink(hung_z);
    _ = std.c.chmod(hung_z, 0o600);

    const discovered = try discoverSocket(alloc, "probeapp", dir_abs);
    defer alloc.free(discovered);
    try std.testing.expectEqualStrings(srv.path(), discovered);
    try std.testing.expect(!socketIsListening(hung_path));

    const listed = try listSockets(alloc, "probeapp", dir_abs);
    defer freeSocketList(alloc, listed);
    try std.testing.expectEqual(@as(usize, 1), listed.len);
    try std.testing.expectEqualStrings(srv.path(), listed[0].path);
    try std.testing.expectEqualStrings("probeapp", listed[0].app);

    const overlong: [MAX_SUN_PATH + 8]u8 = @splat('a');
    try std.testing.expect(!socketIsListening(&overlong));
}
