```text
 _    _ _
| | _(_) |_ __
| |/ / | | '_ \
|   <| | | | | |
|_|\_\_|_|_| |_|
```

# Kiln

[![CI](https://github.com/0xBreadguy/kiln/actions/workflows/ci.yml/badge.svg)](https://github.com/0xBreadguy/kiln/actions/workflows/ci.yml)
![Zig 0.14.1](https://img.shields.io/badge/zig-0.14.1-f7a41d?style=flat-square)
![GLES 3.x / OpenGL 4.1](https://img.shields.io/badge/gpu-GLES3%20%2F%20GL4.1-3b82f6?style=flat-square)
![License: MIT](https://img.shields.io/badge/license-MIT-22c55e?style=flat-square)

Kiln is a standalone **Zig + Clay v0.14 + instanced GLES3/OpenGL micro-engine** extracted from the native GPU UI stack we built for Velvet and co-designed alongside Dolly.

It's built for apps that want native 60 fps UI, tiny binaries, and deterministic headless verification without hauling in Chromium, Flutter, or an editor runtime.

## What's inside

- **Clay v0.14 layout (`kiln.layout`):** Patched Clay with `-DCLAY_DISABLE_SIMD`, 64 scroll containers, blank-line OOB guard, balanced scissor stacks, ABI-safe flat `MeasureText` trampoline, EGL-safe global context detach, per-frame scratch arena, comptime `format.zig`, and tagged-union `CustomElement` payloads. On Android targets (`target.result.abi.isAndroid()`), `build.zig` automatically emits `-femulated-tls`, `-U__ANDROID_API__ -D__ANDROID_API__=<api>` (default 28, overridable via `-Dandroid_api_level`), and `-mfloat-abi=softfp` on `arm-linux-androideabi`.
- **Unified instanced GPU renderer (`kiln.gfx`):** Triple-buffered frame VBO ring with `glBindVertexBuffer` rebasing (and GLES 3.0 / macOS GL 4.1 fallback), 4-lane overlap-aware batching (`rects → images → custom pass → text`), built-in `CLAY_RENDER_COMMAND_TYPE_IMAGE` + 8-texture-unit instanced image batching, batchable `CustomPass` (`emit` + `draw`) with public paint-ordered `queueText`/`queueSdfRect`/`queueImage`/`queuePassInstance`, `glProgramBinary` disk cache (`KSH1`) with shared quad vertex shader and exported `SD_ROUNDED_BOX_GLSL` / `DITHER_GLSL` helpers, VRAM-byte + slot-capped LRU `TextureCache` with `glTexStorage2D` mip chains and zero-copy `uploadRgbaSubRect` cropping, and zero `glGetError()` calls in steady-state upload loops. Gate retained replays (`replayStable` / `replayPatched`) on `renderer.retainedFrameValid()`; `invalidateGlState()` requires a current GL context.
- **Two-phase custom multi-pass GPU viewports (`kiln.gfx.viewport`):** Run offscreen `GL_RGBA16F` HDR, DoF, bloom, or 3D passes in `prepare()` before Kiln clears `main_fbo`, then composite via rounded-corner texture handoff or paint-order `direct_draw` with guaranteed GL state isolation, shared `ProgramCache`, `GlCaps`, normalized UV `ViewportInput`, `describe()` semantic projection, and explicit `teardown()`.
- **Manifest-driven `KLA1` font pipeline (`kiln.text`, `tools/bake_atlas.zig`):** Build-time host baker outputting LZ4-compressed metrics/kerning + `GL_COMPRESSED_R11_EAC` 4x4 glyph blocks (zero-leak constrained, per-font `--subset` and per-size `--subset-sizes` glyph subsetting via `FontBakeEntry`, immediate post-upload CPU buffer free with on-demand re-inflate, automatic `GL_R8` decode fallback on desktop GL 4.1), linear-time `wrapWords`, `fitText`, and signed quarter-pixel tracking encoded in Clay's `fontId`.
- **Libc-free pure-Zig core (`kiln-core` / `kiln.core`):** Freestanding-safe module exporting `json.{cursor,scan}`, `motion`, `loop`, `layout.format`, `headless.clock`, `text.lz4`, and the pure `text.eac_r11` codec (verified zero-import on `wasm32-freestanding` for both `mvp` and `generic+simd128`).
- **Headless EGL/CGL + semantic agent harness (`kiln.headless`):** Surfaceless Mesa/pbuffer EGL on Linux and headless `OpenGL.framework` CGL on macOS up to 4K (`3840x2160`, zero window server or SDL3 required), exact rational virtual clock (`fps_num / fps_den`), async PBO `ReadbackRing` (RGBA8 / RGBA16 from half-float), pixel-exact PNG capture, and an NDJSON `snapshot / act / seek / resize / export_frame` contract that closes the `<canvas>`/GL observability gap.
- **Desktop window host (`kiln.host.sdl3`):** Thin SDL3 shim giving native Wayland/X11 + GLES 3.2 on Linux and Cocoa + Retina HiDPI + GL 4.1 Core on macOS behind a swappable host interface.

## Quick start

Requires Zig `0.14.1`. Headless builds use system `EGL` / `GLESv2` on Linux or built-in `OpenGL.framework` on macOS; interactive desktop builds additionally require `SDL3`.

```bash
# Run pure-CPU unit tests + KLA1 baked font atlas round-trip tests
zig build test

# Run the headless EGL/CGL GPU verification suite (multi-pass RGBA16F viewport,
# semantic snapshot/act/seek, 4K export_frame, and 3-frame PBO readback; no SDL3 needed)
zig build test-headless

# Run the ReleaseFast benchmark & correctness gate suite (readback, EAC-R11/LZ4, PNG, dense UI)
zig build bench

# Build or launch the interactive SDL3 multi-pass HDR viewport demo
zig build build-demo
zig build demo

# Or drive the headless verifier over stdio NDJSON (snapshot / act / seek / export_frame)
./zig-out/bin/kiln-headless-verify --ndjson
```

## Using Kiln as a Zig dependency

Fetch Kiln directly from GitHub:

```bash
zig fetch --save git+https://github.com/0xBreadguy/kiln
```

Or point to a local checkout in `build.zig.zon`:

```zig
.dependencies = .{
    .kiln = .{ .path = "../kiln" },
},
```

Then import the module (and optionally use `addBakeAtlasStep`, `linkDesktop`, or `linkHeadless`) in `build.zig`:

```zig
const kiln_dep = b.dependency("kiln", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("kiln", kiln_dep.module("kiln"));

// For libc-free / wasm32-freestanding targets, import only the pure-Zig core:
wasm.root_module.addImport("kiln-core", kiln_dep.module("kiln-core"));
```

**Android NDK note (API < 29):** `build.zig` automatically appends `-femulated-tls`, `-U__ANDROID_API__ -D__ANDROID_API__=<api>` (default `28`, overridable via `-Dandroid_api_level`), and `-mfloat-abi=softfp` (on `arm-linux-androideabi`) to `deps/clay_impl.c`. Attach your NDK sysroot via `setLibCFile(...)` on your root artifact. Note that Zig 0.14.1 compiles Zig-side `threadlocal` globals (including `std` Debug `Mutex`/panic/log and `kiln.pool`) as native TLS rather than emulated TLS, which bionic refuses to load into a `-shared` library below API 29 — Android consumers targeting API 28 should build in release modes with custom panic/log handlers and avoid `kiln.pool` / `kiln.headless.png`.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full module map, viewport contract, and headless wire schema.

## License

[MIT](LICENSE)
