# AGENTS.md

Repository instructions for AI coding agents working on **Kiln**. `CLAUDE.md` and `GEMINI.md` point here so every agent reads the same rules.

## Project overview

Kiln is a standalone **Zig `0.17.1` + patched Clay v0.14 + instanced GLES3 / OpenGL 4.1 Core UI micro-engine** with deterministic headless EGL/CGL verification and a freestanding, libc-free `kiln-core` sub-module.

- Read [README.md](README.md) for quick start and consumer integration.
- Read [ARCHITECTURE.md](ARCHITECTURE.md) for the package layout, renderer/`CustomPass`/`GpuViewport` contracts, `KLA1` font pipeline, headless NDJSON wire schema, and [Section 7 performance guidelines & trade-offs](ARCHITECTURE.md#7-performance-guidelines--design-trade-offs).

## Verification commands

Run the checks relevant to your change before finishing (all require Zig `0.17.1`):

```bash
# Formatting check
zig fmt --check build.zig build.zig.zon src tools examples test

# Zero-dependency Zig AST static analyzer (TigerStyle / AI guardrails on src/)
zig build lint -- --stats

# Pure-CPU native + libc-free kiln-core + KLA1 baked-atlas tests
zig build test
zig build -Doptimize=ReleaseFast test

# Build and run the pure-CPU starter examples (minimal_ui, controls_inspector)
zig build examples

# Model test of the AgentSession NDJSON protocol on a CPU-only host (requires the `tear` CLI)
zig build tear-host && tear test test/tear/session.tear.ts

# Headless EGL (Linux) / CGL (macOS) GPU verification suite (no SDL3 needed)
zig build test-headless
zig build -Doptimize=ReleaseFast test-headless

# Zero-import wasm32-freestanding smoke checks for kiln-core and kiln-behaviors (mvp + generic+simd128)
zig build smoke-core
zig build smoke-behaviors

# ReleaseFast benchmark & correctness gates (pass optional filter: readback|eac|png|ui|ext)
zig build bench

# Install kiln-bench without running it, then run each suite once under strobe (requires the `strobe` CLI)
zig build bench-bin
strobe bench perf/kiln.bench.ts --head . --check

# Packaged-tarball consumer check: exported modules, baker, wasm32, both starters, notices, and README version
test/consumer/check.sh

# Default install (`kiln-bake-atlas` + `kiln-headless-verify`)
zig build

# KTR1 interaction trace inspector CLI
zig build trace-inspect

# Interactive desktop SDL3 demos (require SDL3)
zig build build-demo
zig build build-live-demo

# Android NDK PIC static library smoke build (requires Android NDK)
zig build smoke-android -Dtarget=aarch64-linux-android.28 -Dandroid_ndk=/path/to/android-ndk
```

On headless Linux hosts without a GPU, run GPU checks with `LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless`.

## Engineering invariants

Do not break these without an explicit requirement and updated tests:

1. **Clay C compilation (`build.zig`, `deps/clay.h`, `deps/clay_impl.c`):**
   - Always compile `deps/clay_impl.c` with `-std=c11 -fno-sanitize=undefined -DCLAY_DISABLE_SIMD` (`-DCLAY_DISABLE_SIMD` prevents ARM64 NEON hash collisions).
   - Keep `Clay__currentContext` thread-local (`__thread` on Clang/GCC so macOS `__STDC_NO_THREADS__` and Android `-femulated-tls` both isolate contexts).
   - On Android targets (`target.result.abi.isAndroid()`), keep `-femulated-tls`, `-U__ANDROID_API__ -D__ANDROID_API__=<api>`, and `-mfloat-abi=softfp` on `arm`/`thumb`.
   - Keep the layout, text atlas, and renderer path free of Zig `threadlocal`s, including `std.Thread.getCurrentId()`, `std.Io.Threaded`, and Debug-only mutex owner tracking. Zig `0.17.1` lowers them to native ELF TLS on Android, which bionic below API 29 cannot load. Use `src/tmp_name.zig` for temp-file suffixes and timing. The CI Android job's TLS gate covers this through `kiln_android_smoke_render` in `tools/android_smoke.zig`.
2. **Tagged-union `CustomElement` (`src/layout/custom.zig`):**
   - Keep `CustomElement.payload` a tagged union (`union(CustomKind)`) rather than a bare union.
3. **`kiln-core` freestanding boundary (`src/core.zig`):**
   - `kiln-core` must remain 100% libc-free, thread-free, and OS-free, and compile with zero WebAssembly imports on `wasm32-freestanding` (`mvp` and `generic+simd128`).
   - Keep `kiln` re-exports type-identical to `kiln.core` (`src/root.zig` tests enforce this).
   - Never link `deps/stb_truetype.h` into target runtimes; it is host-baker-only (`tools/bake_atlas.zig`).
4. **Renderer & GPU invariants (`src/gfx/`):**
   - Preserve packed instance sizes (`GlyphInstance` 36 B, `SdfInstance` 88 B, `ImageInstance` 56 B) and zero `glGetError()` calls in steady-state hot loops.
   - Maintain hard GL state isolation around `GpuViewport` (`prepare`/`composite`), `CustomPass.draw`, and `AppCustomDraw.draw`.
   - `Renderer.invalidateGlState()` requires a current GL context; retained replays (`replayStable` / `replayPatched`) must be gated on `renderer.retainedFrameValid()`.
   - Keep shader code compatible with both GLES 3.0/3.2 (`#version 300 es`) and macOS desktop OpenGL 4.1 Core (`#version 410 core` translation in `src/gfx/shaders.zig`).
5. **Security invariants:**
   - All headless NDJSON PNG capture paths (`src/headless/driver.zig`, `src/headless/png.zig`) must stay confined to `output_dir_fd` (opened at init with `follow_symlinks = false`, relative-path-only via `validateSafeRelativePath`, atomic exclusive temp rename).
   - Keep SFNT bounds/table validation ahead of `stb_truetype` in `tools/bake_atlas.zig`.
   - Keep overflow and bounds guards intact in `src/text/{lz4,eac_r11_codec,atlas}.zig`, `src/headless/{png,readback,driver}.zig`, and `src/json/cursor.zig`.
6. **Engine scope & non-goals (`ARCHITECTURE.md` Section 7):**
   - Keep core Kiln a deterministic GPU UI micro-engine, never a styled widget kit, CSS/DOM engine, retained OOP/reactive widget framework, or runtime complex-script text shaper.
   - Apps own domain state and focus ownership; core Kiln provides geometry-backed semantic observation and hit-testing (`src/layout/semantics.zig`).
   - Keep desktop-OS/socket/IPC code out of `kiln-core` and Android-reachable paths so unused layers cost zero bytes and zero syscalls.
7. **Enforced AST static analysis (`tools/lint.zig`, `zig build lint`):**
   - Every production function in `src/` must stay within `<= 75` lines, `<= 15` branches (`if`/`switch`/`catch`/`orelse`), and `<= 4` control-flow nesting levels.
   - Non-`extern`, non-`packed` unions must be discriminated unions (`union(enum)` / `union(Tag)`), never bare `union`.
   - These are rejected unless explicitly annotated with `// kiln-lint: allow(<rule>)`:
     - `no-debug-print`: `std.debug.print` in `src/`.
     - `no-threadlocal`: Zig `threadlocal` (only the host-only pool and PNG scratch are annotated).
     - `no-android-tls-std`: `std.Io.Threaded` and `getCurrentId` in Android-reachable `src/` files (layout, gfx, text, behaviors, json, and the shared root modules).
     - `no-gl-get-error-hot`: `glGetError()` in `src/gfx/{renderer,textures,pass,viewport}.zig`.

## Documentation & repository hygiene

- **No planning documents in the repository:** Do not commit roadmaps, milestone plans, extraction plans, RFC scratchpads, or `Proposed` design notes. Keep `README.md` and `ARCHITECTURE.md` strictly current-state.
- **Keep repo public-clean:** Never commit secrets, personal emails/paths, local environment references, dead files, or unexplained references to private downstream projects.
- **Preserve third-party licensing:** Keep root [LICENSE](LICENSE) (MIT), [assets/fonts/OFL.txt](assets/fonts/OFL.txt) (SIL OFL 1.1), the altered-source header + zlib/libpng license in `deps/clay.h`, and the MIT/public-domain notice in `deps/stb_truetype.h` intact. Update [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) in the same change whenever a bundled component, its version, or its Kiln patches change.
- **Update docs when contracts change:** If you add/remove files, build steps, public types, or NDJSON fields, update `README.md` and `ARCHITECTURE.md` in the same change.
