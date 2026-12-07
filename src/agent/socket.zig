//! Opt-in per-user Unix-domain socket transport for attaching agents to a live Kiln app.
//!
//! Security & hygiene invariants:
//! - Socket directory is per-user (`$XDG_RUNTIME_DIR/kiln-agent` or `/tmp/kiln-agent-<uid>`),
//!   opened with `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC`, verified owned by current UID, and locked to `0o700` via `fchmod`.
//! - Each live instance binds `<canon_dir>/<app>-<pid>.sock` (or `/tmp/ka-<uid>/<hash64>-<pid>.sock` when
//!   the canonical path would exceed `sockaddr.un.path`), locked to `0o600` (`FD_CLOEXEC` + `O_NONBLOCK` + SIGPIPE-safe).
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
    /// Values `<= 0` drop a client immediately if a write cannot complete without blocking.
    write_timeout_ms: i32 = 500,
    /// Maximum inbound NDJSON line length in bytes (`1..=HARD_MAX_LINE_BYTES`).
    /// Longer lines are discarded and answered with `{"ok":false,"error":"line_too_long"}`.
    max_line_bytes: usize = DEFAULT_MAX_LINE_BYTES,
    /// Maximum queued unsent outbound bytes buffered per client before disconnecting it.
    /// When `null`, scales automatically to `@min(@max(DEFAULT_MAX_OUTBUF_BYTES, max_line_bytes *| 2), HARD_MAX_OUTBUF_BYTES)`.
    /// Explicit values must be in `1..=HARD_MAX_OUTBUF_BYTES` (use `write_timeout_ms = 0` to disable buffering).
    max_outbuf_bytes: ?usize = null,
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

const ClientSlot = struct {
    fd: std.c.fd_t,
    in_buf: std.ArrayList(u8) = .empty,
    out_buf: std.ArrayList(u8) = .empty,
    out_offset: usize = 0,
    write_deadline_ns: ?u64 = null,
    write_total_deadline_ns: ?u64 = null,
    oversized: bool = false,
    peer_eof: bool = false,

    fn pendingOutLen(self: *const ClientSlot) usize {
        return self.out_buf.items.len - self.out_offset;
    }

    fn hasPendingOut(self: *const ClientSlot) bool {
        return self.out_offset < self.out_buf.items.len;
    }

    fn clearOut(self: *ClientSlot, allocator: std.mem.Allocator) void {
        if (self.out_buf.capacity > OUTBUF_SHRINK_THRESHOLD) {
            self.out_buf.clearAndFree(allocator);
        } else {
            self.out_buf.clearRetainingCapacity();
        }
        self.out_offset = 0;
        self.write_deadline_ns = null;
        self.write_total_deadline_ns = null;
    }

    fn compactOut(self: *ClientSlot) void {
        if (self.out_offset == 0) return;
        const rem = self.out_buf.items.len - self.out_offset;
        if (rem > 0) {
            std.mem.copyForwards(u8, self.out_buf.items[0..rem], self.out_buf.items[self.out_offset..]);
        }
        self.out_buf.items.len = rem;
        self.out_offset = 0;
    }

    fn deinit(self: *ClientSlot, allocator: std.mem.Allocator) void {
        _ = std.c.close(self.fd);
        self.in_buf.deinit(allocator);
        self.out_buf.deinit(allocator);
    }
};

pub const LiveSocketServer = struct {
    allocator: std.mem.Allocator,
    listen_fd: std.c.fd_t,
    dir_path: []u8,
    socket_path: []u8,
    write_timeout_ms: i32,
    max_line_bytes: usize,
    max_outbuf_bytes: usize,
    clients: std.ArrayList(ClientSlot) = .empty,

    pub fn init(allocator: std.mem.Allocator, cfg: ServerConfig) !LiveSocketServer {
        if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) {
            return error.UnsupportedPlatform;
        }
        const max_line_bytes = try validateMaxLineBytes(cfg.max_line_bytes);
        const max_outbuf_bytes = try resolveMaxOutbufBytes(max_line_bytes, cfg.max_outbuf_bytes);

        var safe_name_buf: [32]u8 = undefined;
        const safe_name = sanitizeAppName(cfg.app_name, &safe_name_buf);

        const requested_dir = try resolveSocketDir(allocator, cfg.dir_override);
        defer allocator.free(requested_dir);
        try ensureSecureDir(allocator, requested_dir);

        const canon_dir = try canonicalizeDirAlloc(allocator, requested_dir);
        defer allocator.free(canon_dir);

        // Always prune any stale direct sockets in the canonical requested directory.
        cleanupStaleSocketsInDir(allocator, canon_dir, safe_name, false);

        const use_fallback = needsLongPathFallback(canon_dir, safe_name);
        const dir_path = if (use_fallback)
            try fallbackDirAlloc(allocator)
        else
            try allocator.dupe(u8, canon_dir);
        errdefer allocator.free(dir_path);

        const pid: i32 = std.c.getpid();
        var fb_prefix_buf: [16]u8 = undefined;
        const bind_prefix = if (use_fallback) blk: {
            try ensureSecureDir(allocator, dir_path);
            const p = fallbackPrefix(canon_dir, safe_name, &fb_prefix_buf);
            cleanupStaleSocketsInDir(allocator, dir_path, p, true);
            break :blk p;
        } else safe_name;

        const sock_path = try formatSocketPathAlloc(allocator, dir_path, bind_prefix, pid);
        errdefer allocator.free(sock_path);
        if (sock_path.len > MAX_SUN_PATH) return error.SocketPathTooLong;

        const sock_z = try allocator.dupeSentinel(u8, sock_path, 0);
        defer allocator.free(sock_z);
        _ = std.c.unlink(sock_z);

        const fd = try createNonBlockUnixSocket();
        errdefer _ = std.c.close(fd);

        var addr: std.c.sockaddr.un = std.mem.zeroes(std.c.sockaddr.un);
        addr.family = std.posix.AF.UNIX;
        @memcpy(addr.path[0..sock_path.len], sock_path);
        addr.path[sock_path.len] = 0;

        const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
        if (std.c.bind(fd, @ptrCast(&addr), addr_len) != 0) return error.SocketBindFailed;
        errdefer _ = std.c.unlink(sock_z);

        // Lock the socket node to owner-only read/write before listening.
        if (std.c.chmod(sock_z, 0o600) != 0) return error.SocketChmodFailed;
        if (std.c.listen(fd, 8) != 0) return error.SocketListenFailed;

        return .{
            .allocator = allocator,
            .listen_fd = fd,
            .dir_path = dir_path,
            .socket_path = sock_path,
            .write_timeout_ms = cfg.write_timeout_ms,
            .max_line_bytes = max_line_bytes,
            .max_outbuf_bytes = max_outbuf_bytes,
        };
    }

    pub fn deinit(self: *LiveSocketServer) void {
        for (self.clients.items) |*slot| slot.deinit(self.allocator);
        self.clients.deinit(self.allocator);
        _ = std.c.close(self.listen_fd);
        if (self.allocator.dupeSentinel(u8, self.socket_path, 0)) |sock_z| {
            _ = std.c.unlink(sock_z);
            self.allocator.free(sock_z);
        } else |_| {}
        self.allocator.free(self.socket_path);
        self.allocator.free(self.dir_path);
    }

    pub fn path(self: *const LiveSocketServer) []const u8 {
        return self.socket_path;
    }

    pub fn clientCount(self: *const LiveSocketServer) usize {
        return self.clients.items.len;
    }

    /// Non-blocking single-frame pump hooked directly into an `AgentSession`.
    /// Returns the number of NDJSON commands processed during this poll.
    pub fn pollOnce(self: *LiveSocketServer, session: *session_mod.AgentSession, backend: session_mod.BackendHooks) usize {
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
        if (self.clients.items.len == 0) return 0;

        var pfds: [MAX_CLIENTS]std.c.pollfd = undefined;
        const n = @min(self.clients.items.len, MAX_CLIENTS);
        for (0..n) |idx| {
            const slot = &self.clients.items[idx];
            const events: i16 = if (slot.hasPendingOut())
                std.posix.POLL.OUT
            else if (!slot.peer_eof)
                std.posix.POLL.IN
            else
                0;
            pfds[idx] = .{ .fd = slot.fd, .events = events, .revents = 0 };
        }

        while (true) {
            const rc = std.c.poll(&pfds, @intCast(n), 0);
            if (rc >= 0) break;
            if (std.c.errno(rc) == .INTR) continue;
            return 0;
        }

        var handled: usize = 0;
        var out_scratch: std.Io.Writer.Allocating = .init(self.allocator);
        defer out_scratch.deinit();

        var i: usize = n;
        while (i > 0) {
            i -= 1;
            const rev = pfds[i].revents;
            const slot = &self.clients.items[i];

            var close_client = (rev & (std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0;

            // 1. Flush any pending outbound response bytes (non-blocking).
            if (!close_client and slot.hasPendingOut()) {
                if ((rev & (std.posix.POLL.OUT | std.posix.POLL.HUP)) != 0) {
                    if (!self.flushClient(slot)) {
                        close_client = true;
                    }
                }
                if (!close_client and slot.hasPendingOut()) {
                    const now_ns = monotonicNs();
                    if (slot.write_deadline_ns) |deadline| {
                        if (now_ns >= deadline) close_client = true;
                    }
                    if (!close_client) {
                        if (slot.write_total_deadline_ns) |total_deadline| {
                            if (now_ns >= total_deadline) close_client = true;
                        }
                    }
                }
            }

            // 2. When outbound queue is drained and global frame budget remains, process buffered lines and read more input.
            if (!close_client and !slot.hasPendingOut()) {
                var client_cmds: usize = 0;
                if (!self.drainBufferedLines(slot, ctx, handle, &out_scratch, &handled, &client_cmds)) {
                    close_client = true;
                }

                // Only read from the kernel when outbound is empty, budgets remain,
                // and no complete newline-delimited command is still waiting in `in_buf`.
                if (!close_client and !slot.hasPendingOut() and !slot.peer_eof and
                    client_cmds < MAX_COMMANDS_PER_POLL and
                    handled < MAX_TOTAL_COMMANDS_PER_POLL and
                    std.mem.findScalar(u8, slot.in_buf.items, '\n') == null and
                    (rev & (std.posix.POLL.IN | std.posix.POLL.HUP)) != 0)
                {
                    var bytes_read: usize = 0;
                    var tmp: [4096]u8 = undefined;
                    while (bytes_read < MAX_READ_BYTES_PER_POLL and
                        client_cmds < MAX_COMMANDS_PER_POLL and
                        handled < MAX_TOTAL_COMMANDS_PER_POLL and
                        !slot.hasPendingOut() and !close_client)
                    {
                        const rc = std.c.read(slot.fd, &tmp, tmp.len);
                        if (rc > 0) {
                            const chunk = tmp[0..@intCast(rc)];
                            bytes_read += chunk.len;

                            if (slot.oversized) {
                                if (std.mem.findScalar(u8, chunk, '\n')) |nl| {
                                    slot.oversized = false;
                                    if (!self.queueResponse(slot, "{\"ok\":false,\"error\":\"line_too_long\"}\n")) {
                                        close_client = true;
                                        break;
                                    }
                                    handled += 1;
                                    client_cmds += 1;
                                    const rem = chunk[nl + 1 ..];
                                    if (rem.len > 0) {
                                        if (std.mem.findScalar(u8, rem, '\n') == null and unterminatedExceedsLimit(0, rem, self.max_line_bytes)) {
                                            slot.oversized = true;
                                        } else {
                                            slot.in_buf.appendSlice(self.allocator, rem) catch {
                                                close_client = true;
                                                break;
                                            };
                                        }
                                    }
                                    if (!slot.hasPendingOut()) {
                                        if (!self.drainBufferedLines(slot, ctx, handle, &out_scratch, &handled, &client_cmds)) {
                                            close_client = true;
                                            break;
                                        }
                                    }
                                }
                            } else {
                                if (std.mem.findScalar(u8, chunk, '\n') == null and
                                    unterminatedExceedsLimit(slot.in_buf.items.len, chunk, self.max_line_bytes))
                                {
                                    slot.oversized = true;
                                    if (slot.in_buf.capacity > OUTBUF_SHRINK_THRESHOLD) {
                                        slot.in_buf.clearAndFree(self.allocator);
                                    } else {
                                        slot.in_buf.clearRetainingCapacity();
                                    }
                                } else {
                                    slot.in_buf.appendSlice(self.allocator, chunk) catch {
                                        close_client = true;
                                        break;
                                    };
                                    if (!self.drainBufferedLines(slot, ctx, handle, &out_scratch, &handled, &client_cmds)) {
                                        close_client = true;
                                        break;
                                    }
                                }
                            }
                            if (std.mem.findScalar(u8, slot.in_buf.items, '\n') != null) break;
                        } else if (rc == 0) {
                            slot.peer_eof = true;
                            break;
                        } else {
                            const err = std.c.errno(rc);
                            if (err == .INTR) continue;
                            if (err == .AGAIN) break;
                            close_client = true;
                            break;
                        }
                    }
                }

                // If the peer closed its write side and all queued output & complete lines are done, close.
                if (!close_client and slot.peer_eof and !slot.hasPendingOut() and
                    std.mem.findScalar(u8, slot.in_buf.items, '\n') == null)
                {
                    close_client = true;
                }
            }

            if (close_client) {
                var removed = self.clients.orderedRemove(i);
                removed.deinit(self.allocator);
            }
        }
        return handled;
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
            const nl = std.mem.findScalar(u8, slot.in_buf.items, '\n') orelse {
                if (unterminatedExceedsLimit(0, slot.in_buf.items, self.max_line_bytes)) {
                    slot.oversized = true;
                    if (slot.in_buf.capacity > OUTBUF_SHRINK_THRESHOLD) {
                        slot.in_buf.clearAndFree(self.allocator);
                    } else {
                        slot.in_buf.clearRetainingCapacity();
                    }
                }
                break;
            };
            const logical_len = if (nl > 0 and slot.in_buf.items[nl - 1] == '\r') nl - 1 else nl;
            if (logical_len > self.max_line_bytes) {
                consumePrefix(&slot.in_buf, nl + 1);
                if (slot.in_buf.items.len == 0 and slot.in_buf.capacity > OUTBUF_SHRINK_THRESHOLD) {
                    slot.in_buf.clearAndFree(self.allocator);
                }
                if (!self.queueResponse(slot, "{\"ok\":false,\"error\":\"line_too_long\"}\n")) {
                    return false;
                }
                handled.* += 1;
                client_cmds.* += 1;
                continue;
            }

            const raw_line = slot.in_buf.items[0..nl];
            const trimmed = std.mem.trim(u8, raw_line, " \t\r\n");
            if (trimmed.len > 0) {
                out_scratch.clearRetainingCapacity();
                handle(ctx, trimmed, &out_scratch.writer) catch |err| {
                    out_scratch.clearRetainingCapacity();
                    session_mod.writeErr(&out_scratch.writer, @errorName(err)) catch {};
                };
                if (out_scratch.written().len == 0 or out_scratch.written()[out_scratch.written().len - 1] != '\n') {
                    out_scratch.writer.writeByte('\n') catch return false;
                }
                consumePrefix(&slot.in_buf, nl + 1);
                if (slot.in_buf.items.len == 0 and slot.in_buf.capacity > OUTBUF_SHRINK_THRESHOLD) {
                    slot.in_buf.clearAndFree(self.allocator);
                }
                if (!self.queueResponse(slot, out_scratch.written())) {
                    return false;
                }
                handled.* += 1;
                client_cmds.* += 1;
            } else {
                consumePrefix(&slot.in_buf, nl + 1);
            }
        }
        return true;
    }

    fn queueResponse(self: *LiveSocketServer, slot: *ClientSlot, data: []const u8) bool {
        if (data.len == 0) return true;

        var rem = data;
        // Fast path: write straight to the socket without allocating/copying when queue is empty.
        if (!slot.hasPendingOut()) {
            while (rem.len > 0) {
                const rc = sendNoSigpipe(slot.fd, rem);
                if (rc > 0) {
                    rem = rem[@intCast(rc)..];
                    continue;
                }
                if (rc == 0) return false;
                const e = std.c.errno(rc);
                if (e == .INTR) continue;
                if (e == .AGAIN) break;
                return false;
            }
            if (rem.len == 0) return true;
        }

        // Slow path: peer socket buffer is full (`EAGAIN`). Queue unsent bytes without blocking.
        if (self.write_timeout_ms <= 0) return false;
        const pending = slot.pendingOutLen();
        if (rem.len > self.max_outbuf_bytes or pending > self.max_outbuf_bytes - rem.len) {
            return false;
        }
        if (slot.out_offset > 0 and slot.out_buf.items.len + rem.len > self.max_outbuf_bytes) {
            slot.compactOut();
        }
        slot.out_buf.appendSlice(self.allocator, rem) catch return false;

        const now_ns = monotonicNs();
        if (slot.write_deadline_ns == null) {
            slot.write_deadline_ns = self.writeDeadlineFromNow(now_ns);
        }
        if (slot.write_total_deadline_ns == null) {
            slot.write_total_deadline_ns = self.writeTotalDeadlineFromNow(now_ns);
        }
        return true;
    }

    fn flushClient(self: *LiveSocketServer, slot: *ClientSlot) bool {
        var made_progress = false;
        while (slot.hasPendingOut()) {
            const rem = slot.out_buf.items[slot.out_offset..];
            const rc = sendNoSigpipe(slot.fd, rem);
            if (rc > 0) {
                slot.out_offset += @intCast(rc);
                made_progress = true;
                continue;
            }
            if (rc == 0) return false;
            const e = std.c.errno(rc);
            if (e == .INTR) continue;
            if (e == .AGAIN) break;
            return false;
        }
        if (!slot.hasPendingOut()) {
            slot.clearOut(self.allocator);
        } else if (made_progress) {
            if (slot.out_offset >= 4096 and slot.out_offset * 2 >= slot.out_buf.items.len) {
                slot.compactOut();
            }
            slot.write_deadline_ns = self.writeDeadlineFromNow(monotonicNs());
        }
        return true;
    }

    fn writeDeadlineFromNow(self: *const LiveSocketServer, now_ns: u64) u64 {
        if (self.write_timeout_ms <= 0) return now_ns;
        const delta_ns: u64 = @as(u64, @intCast(self.write_timeout_ms)) * std.time.ns_per_ms;
        return now_ns +| delta_ns;
    }

    fn writeTotalDeadlineFromNow(self: *const LiveSocketServer, now_ns: u64) u64 {
        if (self.write_timeout_ms <= 0) return now_ns;
        const base_ms: u64 = @intCast(self.write_timeout_ms);
        const total_ms: u64 = @min(base_ms *| 10, 30_000);
        return now_ns +| (total_ms *| std.time.ns_per_ms);
    }

    fn acceptPending(self: *LiveSocketServer) void {
        var accepted: usize = 0;
        while (accepted < 4) {
            const cfd = acceptNonBlockClient(self.listen_fd) orelse break;
            accepted += 1;
            if (self.clients.items.len >= MAX_CLIENTS) {
                _ = std.c.close(cfd);
                continue;
            }
            configureAcceptedSocket(cfd) catch {
                _ = std.c.close(cfd);
                continue;
            };
            self.clients.append(self.allocator, .{ .fd = cfd }) catch {
                _ = std.c.close(cfd);
                continue;
            };
        }
    }
};

/// Sends one NDJSON command line to a live Kiln Unix socket and returns the single response line
/// (trimmed of trailing `\r\n`). Caller frees the returned slice.
/// `timeout_ms < 0` waits indefinitely (matching `poll(2)` semantics); `0` times out immediately.
pub fn sendLine(
    allocator: std.mem.Allocator,
    socket_path: []const u8,
    line: []const u8,
    timeout_ms: i32,
) ![]u8 {
    return sendLineWithOptions(allocator, socket_path, line, .{
        .timeout_ms = timeout_ms,
    });
}

/// Same as `sendLine`, with configurable `timeout_ms` and `max_line_bytes`.
pub fn sendLineWithOptions(
    allocator: std.mem.Allocator,
    socket_path: []const u8,
    line: []const u8,
    opts: SendOptions,
) ![]u8 {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) {
        return error.UnsupportedPlatform;
    }
    const max_line_bytes = try validateMaxLineBytes(opts.max_line_bytes);
    if (socket_path.len == 0 or socket_path.len > MAX_SUN_PATH) return error.SocketPathTooLong;

    const fd = try createNonBlockUnixSocket();
    defer _ = std.c.close(fd);
    configureNoSigpipe(fd);

    var addr: std.c.sockaddr.un = std.mem.zeroes(std.c.sockaddr.un);
    addr.family = std.posix.AF.UNIX;
    @memcpy(addr.path[0..socket_path.len], socket_path);
    addr.path[socket_path.len] = 0;

    const deadline_ns: ?u64 = if (opts.timeout_ms < 0)
        null
    else
        deadlineFromTimeoutMs(monotonicNs(), opts.timeout_ms);

    const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
    while (true) {
        if (std.c.connect(fd, @ptrCast(&addr), addr_len) == 0) break;
        const e = std.c.errno(-1);
        if (e == .INTR) continue;
        if (e == .AGAIN) {
            // On Linux AF_UNIX, EAGAIN indicates a transiently full listen backlog; retry until deadline.
            const rem_ms = remainingMs(deadline_ns);
            if (rem_ms == 0) return error.ConnectTimeout;
            const wait_ms: i32 = if (rem_ms < 0) 5 else @min(rem_ms, 5);
            var dummy: [0]std.c.pollfd = .{};
            _ = std.c.poll(&dummy, 0, wait_ms);
            continue;
        }
        if (e != .INPROGRESS) return error.ConnectFailed;
        while (true) {
            const rem_ms = remainingMs(deadline_ns);
            var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
            const prc = std.c.poll(&pfd, 1, rem_ms);
            if (prc == 0) return error.ConnectTimeout;
            if (prc < 0) {
                if (std.c.errno(prc) == .INTR) continue;
                return error.ConnectFailed;
            }
            var so_err: c_int = 0;
            var so_len: std.c.socklen_t = @sizeOf(c_int);
            if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.ERROR, &so_err, &so_len) != 0 or so_err != 0) {
                return error.ConnectFailed;
            }
            break;
        }
        break;
    }

    const trimmed = std.mem.trimEnd(u8, line, "\r\n");
    if (!writeAllDeadline(fd, trimmed, deadline_ns) or !writeAllDeadline(fd, "\n", deadline_ns)) {
        return error.WriteFailed;
    }

    var resp: std.ArrayList(u8) = .empty;
    errdefer resp.deinit(allocator);
    var buf: [4096]u8 = undefined;
    var got_newline = false;
    while (true) {
        const rem_ms = remainingMs(deadline_ns);
        var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        const rc = std.c.poll(&pfd, 1, rem_ms);
        if (rc == 0) return error.ReadTimeout;
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.ReadFailed;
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
                got_newline = true;
                break;
            }
            if (unterminatedExceedsLimit(resp.items.len, chunk, max_line_bytes)) return error.ResponseTooLong;
            try resp.appendSlice(allocator, chunk);
        } else if (n == 0) {
            if (resp.items.len == 0 and !got_newline) return error.UnexpectedEof;
            break;
        } else {
            const e = std.c.errno(n);
            if (e == .AGAIN or e == .INTR) continue;
            return error.ReadFailed;
        }
    }
    while (resp.items.len > 0 and resp.items[resp.items.len - 1] == '\r') {
        resp.items.len -= 1;
    }
    return try resp.toOwnedSlice(allocator);
}

/// Discovers a live `<app_name>-<pid>.sock` inside the per-user socket directory (or its
/// deterministic `/tmp/ka-<uid>` long-path fallback), cleaning stale entries along the way.
pub fn discoverSocket(allocator: std.mem.Allocator, app_name: []const u8, dir_override: ?[]const u8) ![]u8 {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) {
        return error.UnsupportedPlatform;
    }
    var safe_buf: [32]u8 = undefined;
    const safe_name = sanitizeAppName(app_name, &safe_buf);
    const requested_dir = try resolveSocketDir(allocator, dir_override);
    defer allocator.free(requested_dir);

    // Reject missing, non-directory, symlinked, or other-UID target directories before resolving realpath.
    const req_fd = openVerifiedDir(allocator, requested_dir, false) orelse return error.NoLiveSocket;
    _ = std.c.close(req_fd);

    const canon_dir = try canonicalizeDirAlloc(allocator, requested_dir);
    defer allocator.free(canon_dir);

    cleanupStaleSocketsInDir(allocator, canon_dir, safe_name, false);

    const fb_dir = try fallbackDirAlloc(allocator);
    defer allocator.free(fb_dir);
    var fb_prefix_buf: [16]u8 = undefined;
    const fb_prefix = fallbackPrefix(canon_dir, safe_name, &fb_prefix_buf);

    if (needsLongPathFallback(canon_dir, safe_name)) {
        cleanupStaleSocketsInDir(allocator, fb_dir, fb_prefix, true);
        if (try scanDirForLiveSocket(allocator, fb_dir, fb_prefix, true)) |found| {
            return found;
        }
        return error.NoLiveSocket;
    }

    if (try scanDirForLiveSocket(allocator, canon_dir, safe_name, false)) |found| {
        return found;
    }
    // Also check fallback dir for the unique hashed prefix in case an older or aliased instance used it.
    cleanupStaleSocketsInDir(allocator, fb_dir, fb_prefix, true);
    if (try scanDirForLiveSocket(allocator, fb_dir, fb_prefix, true)) |found| {
        return found;
    }
    return error.NoLiveSocket;
}

/// Removes `<app>-<pid>.sock` entries in `dir_path` (and its deterministic `/tmp/ka-<uid>`
/// long-path fallback if present) whose owning process no longer exists.
pub fn cleanupStaleSockets(allocator: std.mem.Allocator, dir_path: []const u8, app_name: []const u8) void {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) return;
    var safe_buf: [32]u8 = undefined;
    const safe_name = sanitizeAppName(app_name, &safe_buf);
    const norm_dir = trimTrailingSlashes(dir_path);

    const req_fd = openVerifiedDir(allocator, norm_dir, false) orelse return;
    _ = std.c.close(req_fd);

    const canon_dir = canonicalizeDirAlloc(allocator, norm_dir) catch return;
    defer allocator.free(canon_dir);

    cleanupStaleSocketsInDir(allocator, canon_dir, safe_name, false);

    const fb_dir = fallbackDirAlloc(allocator) catch return;
    defer allocator.free(fb_dir);
    var fb_prefix_buf: [16]u8 = undefined;
    const fb_prefix = fallbackPrefix(canon_dir, safe_name, &fb_prefix_buf);
    cleanupStaleSocketsInDir(allocator, fb_dir, fb_prefix, true);
}

pub fn resolveSocketDir(allocator: std.mem.Allocator, dir_override: ?[]const u8) ![]u8 {
    if (dir_override) |d| return try allocator.dupe(u8, trimTrailingSlashes(d));
    if (std.c.getenv("XDG_RUNTIME_DIR")) |raw| {
        const xdg = trimTrailingSlashes(std.mem.span(raw));
        if (xdg.len > 0 and xdg[0] == '/') {
            if (std.mem.eql(u8, xdg, "/")) {
                return try allocator.dupe(u8, "/kiln-agent");
            }
            return try std.fmt.allocPrint(allocator, "{s}/kiln-agent", .{xdg});
        }
    }
    const uid = std.c.getuid();
    return try std.fmt.allocPrint(allocator, "/tmp/kiln-agent-{d}", .{uid});
}

fn trimTrailingSlashes(p: []const u8) []const u8 {
    var end = p.len;
    while (end > 1 and p[end - 1] == '/') : (end -= 1) {}
    return p[0..end];
}

fn joinPathAlloc(allocator: std.mem.Allocator, dir_path: []const u8, name: []const u8) ![]u8 {
    if (std.mem.eql(u8, dir_path, "/")) {
        return try std.fmt.allocPrint(allocator, "/{s}", .{name});
    }
    return try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
}

fn formatSocketPathAlloc(allocator: std.mem.Allocator, dir_path: []const u8, prefix: []const u8, pid: i32) ![]u8 {
    if (std.mem.eql(u8, dir_path, "/")) {
        return try std.fmt.allocPrint(allocator, "/{s}-{d}.sock", .{ prefix, pid });
    }
    return try std.fmt.allocPrint(allocator, "{s}/{s}-{d}.sock", .{ dir_path, prefix, pid });
}

fn needsLongPathFallback(dir_path: []const u8, safe_name: []const u8) bool {
    const sep_len: usize = if (std.mem.eql(u8, dir_path, "/")) 0 else 1;
    const max_len = dir_path.len + sep_len + safe_name.len + 1 + MAX_PID_DIGITS + ".sock".len;
    return max_len > MAX_SUN_PATH;
}

fn fallbackDirAlloc(allocator: std.mem.Allocator) ![]u8 {
    const uid = std.c.getuid();
    return try std.fmt.allocPrint(allocator, "/tmp/ka-{d}", .{uid});
}

fn fallbackPrefix(canon_dir: []const u8, safe_name: []const u8, out: *[16]u8) []const u8 {
    var hasher = std.hash.Wyhash.init(0);
    hasher.update(canon_dir);
    hasher.update("\x00");
    hasher.update(safe_name);
    const h: u64 = hasher.final();
    return std.fmt.bufPrint(out, "{x:0>16}", .{h}) catch unreachable;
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
    uid: std.c.uid_t,
    mode: u32,
};

fn statFd(fd: std.c.fd_t) !StatInfo {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const mask = std.os.linux.STATX{ .TYPE = true, .MODE = true, .UID = true };
        const rc = std.os.linux.statx(fd, "", std.os.linux.AT.EMPTY_PATH, mask, &stx);
        if (std.os.linux.errno(rc) != .SUCCESS) return error.StatFailed;
        if (!stx.mask.TYPE or !stx.mask.MODE or !stx.mask.UID) return error.StatFailed;
        return .{ .uid = stx.uid, .mode = stx.mode };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
        return .{ .uid = st.uid, .mode = st.mode };
    }
}

fn statAtNoFollow(dir_fd: std.c.fd_t, name_z: [*:0]const u8) !StatInfo {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const mask = std.os.linux.STATX{ .TYPE = true, .MODE = true, .UID = true };
        const rc = std.os.linux.statx(dir_fd, name_z, std.os.linux.AT.SYMLINK_NOFOLLOW, mask, &stx);
        if (std.os.linux.errno(rc) != .SUCCESS) return error.StatFailed;
        if (!stx.mask.TYPE or !stx.mask.MODE or !stx.mask.UID) return error.StatFailed;
        return .{ .uid = stx.uid, .mode = stx.mode };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstatat(dir_fd, name_z, &st, std.c.AT.SYMLINK_NOFOLLOW) != 0) return error.StatFailed;
        return .{ .uid = st.uid, .mode = st.mode };
    }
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

fn openVerifiedDir(allocator: std.mem.Allocator, dir_path: []const u8, require_strict_mode: bool) ?std.c.fd_t {
    const norm = trimTrailingSlashes(dir_path);
    const dir_z = allocator.dupeSentinel(u8, norm, 0) catch return null;
    defer allocator.free(dir_z);

    const fd = std.c.open(dir_z, .{
        .ACCMODE = .RDONLY,
        .DIRECTORY = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    });
    if (fd < 0) return null;

    const st = statFd(fd) catch {
        _ = std.c.close(fd);
        return null;
    };
    const is_dir = (st.mode & std.c.S.IFMT) == std.c.S.IFDIR;
    if (!is_dir or st.uid != std.c.getuid()) {
        _ = std.c.close(fd);
        return null;
    }
    if (require_strict_mode and (st.mode & 0o077) != 0) {
        _ = std.c.close(fd);
        return null;
    }
    return fd;
}

fn ensureSecureDir(allocator: std.mem.Allocator, dir_path: []const u8) !void {
    const norm = trimTrailingSlashes(dir_path);
    const dir_z = try allocator.dupeSentinel(u8, norm, 0);
    defer allocator.free(dir_z);

    if (std.c.mkdir(dir_z, 0o700) != 0) {
        const e = std.c.errno(-1);
        if (e != .EXIST) return error.DirCreateFailed;
    }
    // Opening with O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC rejects symlinks and non-directories atomically.
    const fd = std.c.open(dir_z, .{
        .ACCMODE = .RDONLY,
        .DIRECTORY = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    });
    if (fd < 0) return error.InsecureSocketDir;
    defer _ = std.c.close(fd);

    const st = statFd(fd) catch return error.DirStatFailed;
    if ((st.mode & std.c.S.IFMT) != std.c.S.IFDIR) return error.InsecureSocketDir;
    if (st.uid != std.c.getuid()) return error.InsecureSocketDir;
    if (std.c.fchmod(fd, 0o700) != 0) return error.InsecureSocketDir;
}

fn parseSocketPid(entry_name: []const u8, prefix: []const u8) ?i32 {
    if (entry_name.len <= prefix.len + 1 + ".sock".len) return null;
    if (!std.mem.startsWith(u8, entry_name, prefix)) return null;
    if (entry_name[prefix.len] != '-') return null;
    if (!std.mem.endsWith(u8, entry_name, ".sock")) return null;
    const pid_str = entry_name[prefix.len + 1 .. entry_name.len - ".sock".len];
    if (pid_str.len == 0 or pid_str[0] < '1' or pid_str[0] > '9') return null;
    for (pid_str) |ch| {
        if (ch < '0' or ch > '9') return null;
    }
    const pid = std.fmt.parseInt(i32, pid_str, 10) catch return null;
    if (pid <= 0) return null;
    return pid;
}

fn cleanupStaleSocketsInDir(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    prefix: []const u8,
    require_strict_mode: bool,
) void {
    const dir_fd = openVerifiedDir(allocator, dir_path, require_strict_mode) orelse return;
    var iter = DirIter.init(dir_fd) orelse return;
    defer iter.deinit();

    const self_pid = std.c.getpid();
    const my_uid = std.c.getuid();
    while (iter.next()) |name_z| {
        const name = std.mem.span(name_z);
        const pid = parseSocketPid(name, prefix) orelse continue;
        if (pid == self_pid or pidIsAlive(pid)) continue;
        const est = statAtNoFollow(iter.fd, name_z) catch continue;
        const ftype = est.mode & std.c.S.IFMT;
        if (ftype != std.c.S.IFSOCK and ftype != std.c.S.IFREG) continue;
        if (est.uid != my_uid) continue;
        _ = std.c.unlinkat(iter.fd, name_z, 0);
    }
}

fn scanDirForLiveSocket(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    prefix: []const u8,
    require_strict_mode: bool,
) !?[]u8 {
    const dir_fd = openVerifiedDir(allocator, dir_path, require_strict_mode) orelse return null;
    var iter = DirIter.init(dir_fd) orelse return null;
    defer iter.deinit();

    const my_uid = std.c.getuid();
    var best_pid: i32 = -1;
    var best_name: ?[]u8 = null;
    errdefer if (best_name) |b| allocator.free(b);

    while (iter.next()) |name_z| {
        const name = std.mem.span(name_z);
        const pid = parseSocketPid(name, prefix) orelse continue;
        if (!pidIsAlive(pid)) continue;
        const est = statAtNoFollow(iter.fd, name_z) catch continue;
        if ((est.mode & std.c.S.IFMT) != std.c.S.IFSOCK) continue;
        if (est.uid != my_uid) continue;
        if (pid >= best_pid) {
            const candidate = try joinPathAlloc(allocator, dir_path, name);
            if (best_name) |old| allocator.free(old);
            best_name = candidate;
            best_pid = pid;
        }
    }
    return best_name;
}

fn sanitizeAppName(raw: []const u8, out: *[32]u8) []const u8 {
    var n: usize = 0;
    for (raw) |ch| {
        if (n >= out.len) break;
        const ok = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or
            (ch >= '0' and ch <= '9') or ch == '-' or ch == '_' or ch == '.';
        if (ok) {
            out[n] = ch;
            n += 1;
        }
    }
    if (n == 0) {
        const fallback = "kiln";
        @memcpy(out[0..fallback.len], fallback);
        return out[0..fallback.len];
    }
    return out[0..n];
}

fn pidIsAlive(pid: i32) bool {
    if (pid <= 0) return false;
    const rc = std.c.kill(pid, @fromBackingInt(0));
    if (rc == 0) return true;
    return std.c.errno(rc) != .SRCH;
}

fn consumePrefix(list: *std.ArrayList(u8), count: usize) void {
    const rem_len = list.items.len - count;
    if (rem_len > 0) {
        std.mem.copyForwards(u8, list.items[0..rem_len], list.items[count..]);
    }
    list.items.len = rem_len;
}

fn createNonBlockUnixSocket() !std.c.fd_t {
    if (builtin.os.tag == .linux) {
        const flags: u32 = std.posix.SOCK.STREAM | std.posix.SOCK.NONBLOCK | std.posix.SOCK.CLOEXEC;
        const fd = std.c.socket(std.posix.AF.UNIX, flags, 0);
        if (fd < 0) return error.SocketCreateFailed;
        return fd;
    } else {
        const fd = std.c.socket(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0);
        if (fd < 0) return error.SocketCreateFailed;
        errdefer _ = std.c.close(fd);
        try setNonBlockAndCloexec(fd);
        return fd;
    }
}

fn acceptNonBlockClient(listen_fd: std.c.fd_t) ?std.c.fd_t {
    if (builtin.os.tag == .linux) {
        while (true) {
            const rc = std.os.linux.accept4(listen_fd, null, null, std.posix.SOCK.NONBLOCK | std.posix.SOCK.CLOEXEC);
            const e = std.os.linux.errno(rc);
            if (e == .SUCCESS) return @intCast(rc);
            if (e == .INTR) continue;
            return null;
        }
    } else {
        while (true) {
            const cfd = std.c.accept(listen_fd, null, null);
            if (cfd >= 0) return cfd;
            if (std.c.errno(cfd) == .INTR) continue;
            return null;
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

fn configureAcceptedSocket(fd: std.c.fd_t) !void {
    if (builtin.os.tag != .linux) {
        try setNonBlockAndCloexec(fd);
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
    const delta_ns: u64 = @as(u64, @intCast(timeout_ms)) * std.time.ns_per_ms;
    return start_ns +| delta_ns;
}

fn remainingMs(deadline_ns: ?u64) i32 {
    const dl = deadline_ns orelse return -1;
    const now = monotonicNs();
    if (now >= dl) return 0;
    const diff_ns = dl - now;
    const ms = (diff_ns + std.time.ns_per_ms - 1) / std.time.ns_per_ms;
    return @intCast(@min(ms, @as(u64, std.math.maxInt(i32))));
}

fn writeAllDeadline(fd: std.c.fd_t, data: []const u8, deadline_ns: ?u64) bool {
    var off: usize = 0;
    while (off < data.len) {
        const rc = sendNoSigpipe(fd, data[off..]);
        if (rc > 0) {
            off += @intCast(rc);
            continue;
        }
        if (rc == 0) return false;
        const e = std.c.errno(rc);
        if (e == .INTR) continue;
        if (e == .AGAIN) {
            const rem_ms = remainingMs(deadline_ns);
            if (rem_ms == 0) return false;
            var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
            const prc = std.c.poll(&pfd, 1, rem_ms);
            if (prc == 0) return false;
            if (prc < 0) {
                if (std.c.errno(prc) == .INTR) continue;
                return false;
            }
            if ((pfd[0].revents & (std.posix.POLL.ERR | std.posix.POLL.HUP | std.posix.POLL.NVAL)) != 0) {
                return false;
            }
            continue;
        }
        return false;
    }
    return true;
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
            var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 5);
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

    var addr: std.c.sockaddr.un = std.mem.zeroes(std.c.sockaddr.un);
    addr.family = std.posix.AF.UNIX;
    @memcpy(addr.path[0..socket_path.len], socket_path);
    addr.path[socket_path.len] = 0;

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

    var addr: std.c.sockaddr.un = std.mem.zeroes(std.c.sockaddr.un);
    addr.family = std.posix.AF.UNIX;
    @memcpy(addr.path[0..sock_path.len], sock_path);
    addr.path[sock_path.len] = 0;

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
    try ensureSecureDir(alloc, fb_dir);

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
    try ensureSecureDir(alloc, dir_a);
    cleanupStaleSockets(alloc, dir_a, "sameapp");
    const fb_fd = openVerifiedDir(alloc, fb_dir, true).?;
    defer _ = std.c.close(fb_fd);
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

    try ensureSecureDir(alloc, base_short);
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
    try ensureSecureDir(alloc, fail_dir);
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

    const stalled_fd = try connectTestUnixSocket(srv.path());
    defer _ = std.c.close(stalled_fd);

    const small_buf: c_int = 4096;
    _ = std.c.setsockopt(stalled_fd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &small_buf, @sizeOf(c_int));

    var accept_spins: usize = 0;
    while (srv.clientCount() == 0 and accept_spins < 100) : (accept_spins += 1) {
        _ = srv.pollOnceWithHandler(&handler, EchoBig.handle);
        var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
        _ = std.c.poll(&pfd, 1, 2);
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
        var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
        _ = std.c.poll(&pfd, 1, 2);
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
        var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
        _ = std.c.poll(&pfd, 1, 2);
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
        var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
        _ = std.c.poll(&pfd, 1, 5);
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
            var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 2);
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
            var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 2);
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
                var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
                _ = std.c.poll(&pfd, 1, 2);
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
            var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 2);
        }
        thr.join();
        try std.testing.expect(rj.err != null);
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

        fn run(self: *@This()) void {
            const fd = connectTestUnixSocket(self.sock_path) catch |e| {
                self.err = e;
                return;
            };
            defer _ = std.c.close(fd);
            const dl = deadlineFromTimeoutMs(monotonicNs(), 3_000);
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

    var handled: usize = 0;
    var spins: usize = 0;
    while (handled < 2 and spins < 400) : (spins += 1) {
        handled += srv.pollOnceWithHandler(&handler, Echo.handle);
        if (handled < 2) {
            var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 5);
        }
    }
    thr.join();

    try std.testing.expect(job.err == null);
    const r1 = job.first_resp.?;
    defer alloc.free(r1);
    const r2 = job.second_resp.?;
    defer alloc.free(r2);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"line_too_long\"}", r1);
    try std.testing.expectEqualStrings("{\"ok\":true,\"echo\":\"after\"}", r2);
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

        // 3a. Succeeds with 512 KiB limit (and default 1 MiB limit).
        {
            var job = Job{
                .sock_path = srv.path(),
                .req = req,
                .opts = .{ .timeout_ms = 5_000, .max_line_bytes = 512 * 1024 },
            };
            var thr = try std.Thread.spawn(.{}, Job.run, .{&job});
            var spins: usize = 0;
            while (!job.done.load(.acquire) and spins < 1000) : (spins += 1) {
                _ = srv.pollOnceWithHandler(&handler, Echo.handle);
                if (!job.done.load(.acquire)) {
                    var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
                    _ = std.c.poll(&pfd, 1, 2);
                }
            }
            thr.join();
            try std.testing.expect(job.err == null);
            const resp = job.resp.?;
            defer alloc.free(resp);
            try std.testing.expectEqualStrings(req, resp);
        }

        // 3b. Client rejects response exceeding its configured max_line_bytes with ResponseTooLong.
        {
            var job = Job{
                .sock_path = srv.path(),
                .req = req,
                .opts = .{ .timeout_ms = 5_000, .max_line_bytes = 64 * 1024 },
            };
            var thr = try std.Thread.spawn(.{}, Job.run, .{&job});
            var spins: usize = 0;
            while (!job.done.load(.acquire) and spins < 1000) : (spins += 1) {
                _ = srv.pollOnceWithHandler(&handler, Echo.handle);
                if (!job.done.load(.acquire)) {
                    var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
                    _ = std.c.poll(&pfd, 1, 2);
                }
            }
            thr.join();
            try std.testing.expectEqual(@as(?anyerror, error.ResponseTooLong), job.err);
            try std.testing.expect(job.resp == null);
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
                var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
                _ = std.c.poll(&pfd, 1, 5);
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
