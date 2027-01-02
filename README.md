<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/0xBreadguy/kiln/master/.github/assets/kiln-banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/0xBreadguy/kiln/master/.github/assets/kiln-banner-light.svg" />
  <img alt="Kiln" src="https://raw.githubusercontent.com/0xBreadguy/kiln/master/.github/assets/kiln-banner-dark.svg" width="332" />
</picture>

# Kiln

[![CI](https://github.com/0xBreadguy/kiln/actions/workflows/ci.yml/badge.svg)](https://github.com/0xBreadguy/kiln/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/0xBreadguy/kiln?style=flat-square)](https://github.com/0xBreadguy/kiln/releases)
![Zig 0.17.1](https://img.shields.io/badge/zig-0.17.1-f7a41d?style=flat-square)
![GLES 3.x / OpenGL 4.1](https://img.shields.io/badge/gpu-GLES3%20%2F%20GL4.1-3b82f6?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e?style=flat-square)](LICENSE)

Kiln is a standalone **Zig 0.17.1 + Clay v0.14 + instanced GLES3/OpenGL UI micro-engine** engineered for both tiny binaries and bare-metal speed.

It's built for apps that want sub-millisecond UI frames, single-digit draw calls, small binaries (~0.95 MB stripped with embedded fonts; 78 KiB for freestanding `kiln-core` wasm), and deterministic headless verification — without pulling in Chromium, Flutter, or a heavy runtime.

## Performance

In CI, `zig build -Doptimize=ReleaseFast bench` fails on wrong output, lost quality, or extra draw calls. It reports elapsed time but never fails on it, because shared runners vary too much. The times below are `ReleaseFast` 5-run medians on macOS `arm64` (Apple M4 Pro, OpenGL 4.1 Core via CGL):

| Workload | Result | Gate |
| --- | --- | --- |
| Dense UI — 400-clip timeline (1,200+ commands) | **112.7 µs/frame** (layout 71.5 µs, render 40.2 µs, **5 draws**) | Sampled pixel, semantics, ≤ 5 draws |
| Retained dirty-patch replay (`replayPatched`) | **432.0 µs/frame** (**0.3×** vs rebuild on CGL flush-bound readback, **5 draws**) | Sampled pixel |
| Batchable `CustomPass` — 400 cards (rect + pass + text) | **62.6 µs/frame** (**3 draws**, 1 pass draw, **3.3 µs** replay) | Sampled pixel, 3 draws |
| Instanced image lane — 256 images / 16 textures | **32.4 µs/frame** (render 10.9 µs, **3 draws**, **5.3 µs** replay) | Sampled pixels, ≤ 3 draws |
| 4K HDR PBO readback (`NV12` / `P010` GPU pack) | **0.61 ms** (`NV12`, −81.3% BW) / **0.76 ms** (`P010`, −62.5% BW) | `GPU_EXACT_65536+BT709` |
| 4K `RGBA16F → RGBA16LE` CPU conversion (SIMD + pool) | **0.53–0.61 ms** (**217–249 GB/s**) | `EXACT_65536` |
| 4K PNG encode (pure-Zig SIMD + parallel / 10% damage stream) | **2.36 ms** (3.52 GPix/s) / **0.51 ms** (**16.16 GPix/s**, 806 KiB) | `BIT_EXACT` |
| `KLA1` font atlas bake (`2048×432`, 3 fonts / 13 faces) | **4.21 ms** EAC-R11 + **0.22 ms** LZ4 (291 KiB), `rmse=0.503` | `rmse ≤ 2.65`, `zero_leaks=0` |

**Footprint:** the full `kiln-headless-verify` binary (Clay, instanced GL renderer, headless CGL/EGL + NDJSON driver, PNG/readback stack, plus an embedded 293 KiB 13-face font atlas) strips to **954 KB** (**932 KiB**) in `ReleaseFast` on macOS `arm64`; the zero-import `wasm32-freestanding` `kiln-core` probe builds to **78 KiB** (`simd128`) / **103 KiB** (`mvp`).

See [ARCHITECTURE.md — Performance Guidelines & Trade-offs](ARCHITECTURE.md#7-performance-guidelines--design-trade-offs) for practical tips on staying on Kiln's fast paths (`replayPatched`, `.keyed` viewports, `CustomPass`, font subsetting) and its intentional design trade-offs.

## What's inside

| Module | What it does |
| --- | --- |
| `kiln.layout` | Patched Clay v0.14 wrapper (`-DCLAY_DISABLE_SIMD`, 64 scroll containers, balanced scissors, ABI-safe flat text-measure trampoline), per-frame scratch arena, tagged-union `CustomElement` payloads, and a post-layout `SemanticTree` with parent hierarchy (`parent_id`), range (`value_min`/`value_max`/`value_now`), and toggle/selection (`checked`/`selected`) state. |
| `kiln.gfx` | Unified instanced GLES3 / OpenGL 4.1 renderer with a triple-buffered frame VBO ring, 4-lane overlap-aware batching (`rects → images → custom pass → text`), Addressable Frame `std140` UBOs (zero-draw-call GPU clipping, transform/opacity groups for layout-free spring motion, `explain(x, y)` pixel-to-paint-stack inspector, and automated Paint-Contract Gate), 8-texture-unit image batching, `glProgramBinary` disk cache (`KSH1`), and LRU `TextureCache`. |
| `kiln.gfx.viewport` | Two-phase custom multi-pass GPU viewports: run offscreen `GL_RGBA16F` / HDR / 3D passes in `prepare()`, then composite in Clay paint order via rounded-corner texture handoff or `direct_draw` with hard GL state isolation and normalized UV input carrying `InputSource` provenance. |
| `kiln.gfx.pass` | Batchable consumer `CustomPass` (`emit` + `draw`, `initVao` / `bindRun`) with paint-ordered `queueSdfRect`, `queueImage`, `queueText`, `queueIcon`, `queueShapedText`, `queuePassInstance`, 8-slot auto-bound `queuePassInstanceTextured`, and opt-in `use_gpu_clip` Addressable Frame clipping/group transforms (`PassFrame.{clip_id,group_id}`, exported `FRAME_VERT_GLSL`/`FRAME_FRAG_GLSL`, `shaders.bindFrameBlocks`; default passes keep rectangular `glScissor`). |
| `kiln.text` | Manifest-driven `KLA1` & `KLA2` hybrid pre-baked atlas (LZ4 metrics/kerning + `GL_COMPRESSED_R11_EAC` blocks with automatic `GL_R8` fallback, HiDPI multi-scale `scales`, `extra_codepoints`, KLA2 wide `u16`/`i16` metrics, opt-in display SDF faces, host-baked SVG fill/stroke SDF vector icons, and externally shaped glyph runs), linear-time `wrapWords` / `fitText` / `clampLines`, and quarter-pixel tracking in Clay's `fontId`. |
| `kiln-core` | Freestanding, libc-free pure-Zig subset (`json.{cursor,scan}`, `motion`, `loop`, `layout.format`, `headless.clock`, `text.lz4`, `text.eac_r11`) that builds with zero imports on `wasm32-freestanding`. |
| `kiln-behaviors` | Opt-in freestanding, zero-rendering interaction state machines (`TextEdit`, `SliderState`, `ScrollState`, `ListNav`, `TabFocusOrder`), zero imports on `wasm32-freestanding`. |
| `kiln.headless` | Renderer-agnostic `AgentSession` (`snapshot / act / seek / resize / export_frame / query / wait / assert / explain / verify_paint`, `FrameObservation` counters, batch hooks, `is_quiescent`, tick budgets, live-clock sync), `KTR1` executable interaction traces + CPU/GPU replay with golden PNG diff, first-divergence reporting, and deterministic ddmin trace shrinker (`kiln-trace-inspect`), Paint-Contract verification, pure-CPU `CpuDriver` (`TestHarness` with `GpuViewport.describe()` parity), surfaceless EGL/CGL offscreen host up to 4K+, exact rational `VirtualClock`, async PBO `ReadbackRing`, and pure-Zig parallel PNG encoder/decoder. |
| `kiln-agent` | Opt-in live per-user `0o700`/`0o600` Unix-domain socket attachment (`LiveSocketServer`, `pollDrain` / `pollDrainWithHandler` / `applyTickBudget`, listen-probing `discoverSocket` / `listSockets`, `sendLine`), drop-in `live_host` kit (`LiveHost`, `LiveCaptureFbo` with `captureMaskedPngWithRenderer` / `verifyPaintWithOptions`, `maskCapturePixels`, `AppNapGuard`), opt-in OS accessibility projection (`kiln_agent.a11y`: `A11yTree` + AT-SPI2 / NSAccessibility / UIA bridges), and an embeddable stdio JSON-RPC 2.0 `McpServer` exposing capability-gated built-in `kiln_*` tools (including `kiln_explain`, thresholded `kiln_verify_paint`, and optional inline `image/png` blocks) and consumer-defined `CustomTool`s (`handler` / `rich_handler` with `canFitInlinePng` / `tryAttachPngBytes`). |
| `kiln.host.sdl3` | Thin SDL3 desktop host for Wayland/X11 + GLES 3.2 on Linux and Cocoa + Retina HiDPI + OpenGL 4.1 Core on macOS, with side mouse buttons (`.x1`/`.x2`), IME preedit (`text_editing` / `setTextInputArea`), `text_input`, clipboard/paste, cursor hints, UTF-8-safe file drop, and 4 Hz idle event pacing. |

When migrating a `kiln-core` scanner caller, use the token tag to determine ownership. With `.alloc_if_needed`, `nextAllocMax` returns borrowed `.string` and `.number` tokens when possible. Free only `.allocated_string` and `.allocated_number` payloads. Use `.alloc_always` for owned strings and numbers.

A few highlights worth calling out:

- **Planar GPU readback (`P010` / `NV12`):** `ReadbackRing` packs 10-bit `p010` and 8-bit `nv12` BT.709 frames directly on the GPU (alongside `rgba8` and `rgba16_from_half_float`) for zero-copy PBO streaming into encoders like `ffmpeg`.
- **Incremental `PngStreamEncoder`:** Stateful parallel PNG encoder that compares 16-row bands against the previous frame and reuses cached deflate chunks and CRCs for unchanged rows.
- **Zero-copy texture sub-rect uploads:** `TextureCache.uploadRgbaSubRect` crops directly from a packed RGBA buffer via `GL_UNPACK_ROW_LENGTH` / `SKIP_PIXELS` / `SKIP_ROWS` with no CPU staging copy.
- **Glyph subsetting at bake time:** `FontBakeEntry` supports per-font `subset` and per-size `subset_sizes` so display sizes only bake the glyphs you actually render.
- **Batchable `CustomPass`:** Custom shaders plug into the same 4-lane overlap-aware batcher and frame VBO as built-in rects, images, and text.

### Recording, input, and live agents

To record an offscreen app, create a `FrameRecorder` over any `std.Io.Writer` (for example ffmpeg's stdin), set `driver.recorder = &rec`, step the session as usual, then call `rec.finish()`. Every frame the session steps is captured, including each tick of agent commands, as tightly packed top-down `rgba8` (or GPU-packed `nv12` / `p010`) with private regions masked. Agent replies report the session clock cursor: at 60 Hz, a first step renders index 0 and reports frame 1 at 16.67 ms, and recorded frames are in capture order. They match clock indices only while you step frame by frame from index 0, because a `time_ms` seek jumps the clock and records one frame.

Use `AgentSession.injectEvent(.{ .renderer = renderer }, event)` to route trusted host input with its original source and release pointer capture on focus loss. Agents can hover with `{"op":"act","target":"Canvas","move_to":[0.25,0.5]}`.

For clipped semantic targets, supply `AppCallbacks.scroll_into_view` to adjust app-owned scroll state. Kiln re-resolves the target after layout.

An SDL host can start a `kiln_agent.socket.Waker` with `kiln.host.sdl3.pushWakeEvent`, call `waker.arm(&server)` before each blocking `win.nextEvent(timeout_ms)`, then pump the server, so agent traffic wakes an idle loop at once. `swapBuffers` skips the vsync swap while the window is hidden, minimized or occluded and waits up to 16 ms instead, so a locked screen neither stalls agents nor spins the CPU. Use `ServerConfig.write_budget_bytes` to bound per-client writes in one pump and the requested kernel send buffer. `server.hasPendingWrites()` reports queued replies. For built-in MCP tools over a live socket, inspect `socket_path` and `cause` on connection errors. A missing endpoint reports `socket_not_found`; a refusal, expired transport deadline, or reply cut off before its newline reports `host_unresponsive`.

## Quick start

Requires **Zig `0.17.1`**. Headless builds use system `EGL` / `GLESv2` on Linux or built-in `OpenGL.framework` on macOS. Interactive desktop builds also require `SDL3`.

```bash
# Pure-CPU unit tests (native + libc-free kiln-core) and KLA1 baked-atlas round-trip tests
zig build test

# Zero-dependency Zig AST linter (max fn lines/branches/nesting, discriminated unions, Android TLS & GL hot-loop guards)
zig build lint -- --stats

# Headless EGL/CGL GPU verification suite (multi-pass RGBA16F viewport, semantic
# snapshot/act/seek, 4K export_frame, PBO readback, image/CustomPass checks; no SDL3 needed)
zig build test-headless

# ReleaseFast benchmark and correctness gate suite (readback, EAC-R11/LZ4, PNG, dense UI);
# add `-- --strobe-metrics` to print exact draw-call and size counters on stdout
zig build bench

# Build freestanding kiln-core and kiln-behaviors for wasm32-freestanding (mvp + generic+simd128, zero imports)
zig build smoke-core
zig build smoke-behaviors

# Build and run the pure-CPU starter examples (minimal_ui, controls_inspector)
zig build examples

# Build or run the interactive SDL3 multi-pass HDR viewport demo
zig build build-demo
zig build demo

# Install kiln-headless-verify and kiln-bake-atlas, then drive the headless NDJSON loop
zig build
./zig-out/bin/kiln-headless-verify --ndjson
```

For Android NDK static-library verification (`libkiln_android_smoke.a`), pass an Android target and your NDK root:

```bash
zig build smoke-android -Dtarget=aarch64-linux-android.28 -Dandroid_ndk=/path/to/android-ndk
```

## Using Kiln as a Zig dependency

Fetch a tagged release into `build.zig.zon`:

```bash
zig fetch --save git+https://github.com/0xBreadguy/kiln#v1.4.0
```

Or point to a local checkout in `build.zig.zon`:

```zig
.dependencies = .{
    .kiln = .{ .path = "../kiln" },
},
```

Wire up the `kiln` (or freestanding `kiln-core`) module and optional build helpers in your `build.zig`:

```zig
const kiln_build = @import("kiln");

const kiln_dep = b.dependency("kiln", .{
    .target = target,
    .optimize = optimize,
});

// Full native engine module
exe.root_module.addImport("kiln", kiln_dep.module("kiln"));
kiln_build.linkDesktop(exe, target); // or kiln_build.linkHeadless(exe, target)

// Bake a KLA1 font atlas on the host and embed it
const atlas = kiln_build.addBakeAtlasStep(b, kiln_dep.artifact("kiln-bake-atlas"), .{
    .output_name = "app_atlas.bin",
    .fonts = &.{
        .{ .path = b.path("assets/Inter-Regular.ttf"), .sizes = "14,16,20,28" },
        .{
            .path = b.path("assets/JetBrainsMono-Medium.ttf"),
            .sizes = "14,16",
            .subset_sizes = &.{.{ .sizes = "48", .chars = "0123456789:.-" }},
        },
    },
});
exe.root_module.addAnonymousImport("app_atlas", .{ .root_source_file = atlas });

// Freestanding / wasm32-freestanding targets can import only the libc-free modules:
wasm.root_module.addImport("kiln-core", kiln_dep.module("kiln-core"));
wasm.root_module.addImport("kiln-behaviors", kiln_dep.module("kiln-behaviors"));

// Desktop / tooling binaries can opt into live Unix-socket + stdio MCP attachment:
exe.root_module.addImport("kiln-agent", kiln_dep.module("kiln-agent"));
```

Starter examples and consumer agent guidance:

- [examples/minimal_ui.zig](examples/minimal_ui.zig) — minimal button + counter verified on pure CPU with `CpuDriver`.
- [examples/controls_inspector.zig](examples/controls_inspector.zig) — `kiln-behaviors` (`SliderState`, `TextEdit`, `ScrollState`, `TabFocusOrder`), scroll clipping with `scroll_into_view` reveal, privacy redaction, and batched semantic `act`.
- [examples/live_mcp_demo.zig](examples/live_mcp_demo.zig) — interactive SDL3 window + `kiln-agent` `LiveHost` + `--mcp` stdio attachment (`zig build build-live-demo`).
- [skills/kiln/SKILL.md](skills/kiln/SKILL.md) — concise consumer skill for AI coding agents building with Kiln.

**Android NDK (API < 29):** For Android targets, `build.zig` automatically compiles `deps/clay_impl.c` with `-femulated-tls`, `-U__ANDROID_API__ -D__ANDROID_API__=<api>` (default `28`, overridable via `-Dandroid_api_level` or the target triple), and `-mfloat-abi=softfp` on `arm-linux-androideabi`. Attach your NDK sysroot via `setLibCFile(...)` on your root artifact. Note that Zig `0.17.1` emits Zig-side `threadlocal` globals (including `std.Thread.getCurrentId()`, `std.Io.Threaded`, default panic/log handlers, and `kiln.pool`) as native ELF TLS rather than emulated TLS, which bionic refuses to load into a `-shared` library below API 29 — build in release modes with TLS-free panic/log handlers and avoid `kiln.pool` / `kiln.headless.png`. The layout, text atlas, and renderer path (including the `glProgramBinary` disk cache) is TLS-free; CI links it into an API 28 `-shared -z defs` object on aarch64 and armv7a and fails on any TLS section, TLS relocation, `PT_TLS` segment, or `__tls_get_addr` import.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the package layout, renderer and viewport contracts, `KLA1`/`KLA2` font & shape atlas pipeline, `KTR1` trace format, and headless NDJSON wire schema.

## Stability & versioning

From `v1.0.0`, Kiln follows [Semantic Versioning](https://semver.org) for its stable surface: breaking changes require a new major version, and additive changes ship in minor releases.

- **Stable:** the `kiln`, `kiln-core`, and `kiln-behaviors` modules and their public declarations from `v1.0.0`, and `kiln-agent` (including its live socket protocol and built-in `kiln_*` MCP tool names and schemas) from `v1.2.0` (except the escape hatches below); the `build.zig` consumer helpers (`addBakeAtlasStep`, `linkDesktop`, `linkHeadless`) and the published module and artifact names; and the headless NDJSON wire contract, `KLA1`/`KLA2` atlas formats, and `KTR1` trace format described in [ARCHITECTURE.md](ARCHITECTURE.md).
- **Additive tagged unions & enums:** minor `v1.x` releases may append new variants to `kiln.host.types.Event` (e.g. `text_editing` in `v1.3.0`) and `kiln.layout.semantics.Role` (a non-exhaustive `enum(u8)`). Include an `else => {}` fallback prong when switching on `Event` or `Role`.
- **Escape hatches:** `kiln.layout.clay`, `kiln.gfx.gl`, and `kiln.host.sdl3` are thin bindings that track upstream Clay, OpenGL, and SDL3. Use them freely, but they are not semver-covered and may change when those dependencies do.
- **Internal:** the `KSH1` program-binary cache format, Kiln's packed GPU instance layouts, and source file paths under `src/` are implementation details.
- **Zig toolchain:** raising `minimum_zig_version` ships as a minor release and is called out in the release notes.

## Contributing & security

See [CONTRIBUTING.md](https://github.com/0xBreadguy/kiln/blob/master/CONTRIBUTING.md) for local checks and guidelines. Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

Only bake fonts you trust: `kiln-bake-atlas` parses them on your build host with `stb_truetype`, which does not bounds-check font data. [SECURITY.md](SECURITY.md#untrusted-fonts) covers third-party fonts.

## License

Kiln is licensed under the [MIT License](LICENSE).

Third-party components bundled in this repository (full notices and license texts in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)):

- **Clay v0.14** (`deps/clay.h`, patched): zlib/libpng license.
- **stb_truetype** (`deps/stb_truetype.h`, host font baker only — never linked into target runtimes): public domain / MIT.
- **Demo fonts** (`assets/fonts/` — `Plus Jakarta Sans` and `JetBrains Mono`): SIL Open Font License 1.1 ([assets/fonts/OFL.txt](assets/fonts/OFL.txt)).
