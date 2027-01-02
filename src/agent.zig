//! Opt-in `kiln-agent` module: live per-user Unix-domain socket attachment and
//! embeddable stdio JSON-RPC 2.0 MCP server.
//!
//! Importing `kiln` or `kiln-core` alone adds zero bytes and zero syscalls from this module.
pub const socket = @import("agent/socket.zig");
pub const mcp = @import("agent/mcp.zig");
pub const live_host = @import("agent/live_host.zig");

test {
    _ = socket;
    _ = mcp;
    _ = live_host;
}
