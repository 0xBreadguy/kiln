# Security Policy

## Supported versions

Security fixes are applied to the latest minor release on `master`:

| Version | Supported |
| --- | --- |
| `1.0.x` | Yes |
| `< 1.0.0` | No |

## Reporting a vulnerability

Please **do not** open a public GitHub issue for an undisclosed security vulnerability.

Report vulnerabilities privately through GitHub Security Advisories:

- https://github.com/0xBreadguy/kiln/security/advisories/new

Include enough detail to reproduce the issue:

- Affected Kiln version or commit SHA and Zig version
- Target platform / OS / GPU driver (if graphics-related)
- Minimal reproduction steps or input payload
- Expected vs. actual behavior and estimated impact

## Security boundaries

Kiln is a local native/embedded UI engine and headless test harness. Areas explicitly treated as security-sensitive include:

- **Headless capture path confinement (`src/headless/driver.zig`, `src/headless/png.zig`):** NDJSON `snapshot` and `export_frame` `png` paths must stay confined inside `SessionConfig.output_dir` (pinned at init via `O_NOFOLLOW`) and reject absolute paths, traversal segments, backslashes, NUL bytes, and symlinks.
- **Live agent socket (`src/agent/socket.zig`):** `kiln-agent` sockets must stay in a current-UID-owned `0o700` directory with `0o600` socket nodes. Symlinks are refused, and peers must pass a matching UID check (`SO_PEERCRED` / `getpeereid`) on both connect and accept.
- **Host font baking (`tools/bake_atlas.zig`):** SFNT table validation runs before `stb_truetype` rasterization to guard against malformed font files.
- **Binary & streaming parsers (`src/text/{atlas,eac_r11_codec,lz4}.zig`, `src/json/{cursor,scan}.zig`, `src/gfx/shaders.zig`):** Malformed `KLA1` atlases, `KSH1` shader caches, LZ4 blocks, or NDJSON commands should fail cleanly without out-of-bounds reads/writes or integer overflow.
- **Memory & thread safety (`deps/clay.h`, `src/headless/readback.zig`, `src/gfx/textures.zig`):** Overflow-safe buffer sizing and thread-isolated Clay contexts.
