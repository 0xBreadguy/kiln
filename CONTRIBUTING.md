# Contributing to Kiln

Thanks for looking at contributing to Kiln. Keep changes focused, verified, and grounded in general-purpose UI/GPU primitives that hold up across Linux, macOS, Android, and freestanding WebAssembly.

## Prerequisites

- **Zig `0.17.1`** (exact version pinned in [build.zig.zon](build.zig.zon) and CI).
- **Linux headless builds:** system Mesa EGL / GLESv2 (`libegl1-mesa-dev`, `libgles2-mesa-dev`, `libgl1-mesa-dri`).
- **macOS builds:** built-in `OpenGL.framework` (no extra deps for headless).
- **Interactive desktop demo (`zig build demo` / `build-demo`):** `SDL3`.
- **Android smoke builds (`zig build smoke-android`):** an Android NDK (`-Dandroid_ndk=/path/to/ndk`).

## Running checks locally

Run the checks that cover your change before opening a pull request:

```bash
# Formatting check
zig fmt --check build.zig build.zig.zon src tools examples test

# AST lint gate (function size, branches, nesting, discriminated unions, TLS and GL hot-loop guards)
zig build lint -- --stats

# Pure-CPU unit tests (native + libc-free kiln-core) and KLA1 baked-atlas tests
zig build test
zig build -Doptimize=ReleaseFast test

# Headless EGL/CGL GPU verification suite (add LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless without a GPU)
zig build test-headless
zig build -Doptimize=ReleaseFast test-headless

# Freestanding wasm32 zero-import smoke checks for kiln-core and kiln-behaviors
zig build smoke-core
zig build smoke-behaviors

# Packaged-tarball consumer check (required when build.zig, build.zig.zon, packaged docs, or examples change)
test/consumer/check.sh

# ReleaseFast benchmark & correctness gates (required for hot-path renderer/text/PNG/readback changes)
zig build bench
```

## Guidelines

- **Keep `kiln-core` freestanding:** Any file imported by [src/core.zig](src/core.zig) must stay libc-free, thread-free, and OS-free so `zig build smoke-core` continues to emit zero-import WebAssembly.
- **Stay general-purpose:** Kiln provides core layout, instanced rendering, font baking, and headless verification primitives. App-specific shaders and widgets belong in consumers (using `CustomPass` or `GpuViewport`).
- **Test behavior and regressions:** Add unit tests (for CPU/`kiln-core` logic) or headless GPU checks (for renderer/texture/viewport changes) rather than manual-only checks.
- **Keep docs current-state only:** Update [README.md](README.md) or [ARCHITECTURE.md](ARCHITECTURE.md) when public commands, modules, or wire contracts change. Do not commit planning docs, roadmaps, or milestone scratchpads.
- **Respect third-party licenses:** Do not strip copyright or license notices from `deps/clay.h`, `deps/stb_truetype.h`, or `assets/fonts/OFL.txt`.

## AI agents & security reports

- Automated coding agents should follow [AGENTS.md](AGENTS.md) (also referenced by [CLAUDE.md](CLAUDE.md) and [GEMINI.md](GEMINI.md)).
- For security vulnerabilities, see [SECURITY.md](SECURITY.md) instead of opening a public issue.
