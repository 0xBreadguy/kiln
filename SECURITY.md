# Security Policy

## Supported versions

Security fixes are applied to the latest minor release on `master`:

| Version | Supported |
| --- | --- |
| `0.4.x` | Yes |
| `< 0.4.0` | No |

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
- **Host font baking (`tools/bake_atlas.zig`):** SFNT table validation runs before `stb_truetype` rasterization to guard against malformed font files.
- **Binary & streaming parsers (`src/text/{atlas,eac_r11_codec,lz4}.zig`, `src/json/{cursor,scan}.zig`, `src/gfx/shaders.zig`):** Malformed `KLA1` atlases, `KSH1` shader caches, LZ4 blocks, or NDJSON commands should fail cleanly without out-of-bounds reads/writes or integer overflow.
- **Memory & thread safety (`deps/clay.h`, `src/headless/readback.zig`, `src/gfx/textures.zig`):** Overflow-safe buffer sizing and thread-isolated Clay contexts.
