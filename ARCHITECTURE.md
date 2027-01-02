# Kiln Architecture

Reference for Kiln's package structure, module split, layout and renderer contracts, `KLA1` font pipeline, and headless verification protocol.

---

## 1. Package Layout

```text
kiln/
├── build.zig                        # Exports `kiln`, `kiln-core`, `kiln-behaviors`, `kiln-agent`, `kiln-bake-atlas`, `addBakeAtlasStep`, `linkHeadless`, `linkDesktop`
├── build.zig.zon                    # Zero external Zig dependencies (Zig 0.17.1)
├── LICENSE
├── THIRD_PARTY_NOTICES.md           # Provenance, Kiln alterations, and license texts for bundled components
├── README.md
├── ARCHITECTURE.md
├── SECURITY.md                      # Vulnerability reporting and security boundaries
├── AGENTS.md                        # Repository rules for AI coding agents (CLAUDE.md / GEMINI.md point here; not packaged)
├── CONTRIBUTING.md                  # Local checks and guidelines (not packaged)
├── .github/                         # Not packaged: CI and release workflows (`workflows/ci.yml`, `workflows/release.yml`), PR template, brand assets (README banner, square mark, small-size icon, social preview)
├── strobe.json                      # strobe build settings for `perf/` (`bench-bin` step, `kiln-bench` binary; not packaged)
├── deps/
│   ├── clay.h                       # Patched Clay v0.14
│   ├── clay_impl.c                  # C11 implementation, ABI-safe MeasureText trampoline, context detach
│   ├── stb_truetype.h               # Host font baker only (never linked into target runtimes)
│   └── stb_truetype_impl.c
├── assets/
│   └── fonts/
│       ├── PlusJakartaSans-Regular.ttf
│       ├── PlusJakartaSans-Bold.ttf
│       ├── JetBrainsMono-Medium.ttf
│       └── OFL.txt                  # SIL OFL 1.1 license for bundled demo fonts
├── src/
│   ├── root.zig                     # Native `kiln` module entrypoint (re-exports `kiln-core`)
│   ├── core.zig                     # Freestanding `kiln-core` module entrypoint (libc/thread/OS-free)
│   ├── behaviors.zig                # Opt-in freestanding `kiln-behaviors` module entrypoint (zero rendering/libc)
│   ├── agent.zig                    # Opt-in `kiln-agent` module entrypoint (Unix-socket attachment + stdio MCP)
│   ├── motion.zig                   # Spring, SmoothFloat, SmoothRgb, Fade, Tween, Rgb
│   ├── loop.zig                     # FramePacer, FrameStatus, FrameTelemetry (4 Hz idle pacing)
│   ├── pool.zig                     # Shared persistent futex worker pool (PNG, readback, EAC-R11, LZ4)
│   ├── tmp_name.zig                 # TLS-free pid/sequence/timestamp helpers (Android API < 29 safe)
│   ├── layout/
│   │   ├── clay.zig                 # LayoutContext, frame scratch arena, Clay builders
│   │   ├── custom.zig               # Tagged-union CustomElement payloads + Image descriptor
│   │   ├── format.zig               # Comptime-parsed zero-bloat frame-arena string formatter
│   │   └── semantics.zig            # SemanticTree, SemanticWriter, post-layout bounds resolution
│   ├── gfx/
│   │   ├── gl.zig                   # Unified GLES 3.x / Desktop OpenGL 4.1 Core bindings (`clearDepth`, `GlCaps`, platform-gated `gl.c`)
│   │   ├── shaders.zig              # Built-in GLSL, GLSL 410 adapter, ProgramCache (`KSH1`)
│   │   ├── frame_tables.zig         # GL-agnostic Addressable Frame tables (`FrameOwnerTable`, `FrameClipTable`, `FrameGroupTable`, `ExplainResult`)
│   │   ├── renderer.zig             # Unified instanced 4-lane renderer, UBO GPU clipping/groups, `explain()`, retained replay
│   │   ├── textures.zig             # VRAM- and slot-capped LRU TextureCache
│   │   ├── viewport.zig             # Two-phase custom multi-pass GpuViewport contract
│   │   └── pass.zig                 # Batchable CustomPass contract (`emit` + `draw`)
│   ├── text/
│   │   ├── atlas.zig                # KLA1 parser, TextAtlas runtime, tracking, LineMeasure
│   │   ├── atlas_tests.zig          # Baked-atlas round-trip and subsetting tests
│   │   ├── eac_r11_codec.zig        # Freestanding EAC-R11 codec + LZ4 chunk-stream decoder
│   │   ├── eac_r11.zig              # Native superset adding parallel encodeImage / compressStream
│   │   ├── lz4.zig                  # Raw LZ4 block codec
│   │   └── wrap.zig                 # Linear-time wrapWords and fitText
│   ├── json/
│   │   ├── cursor.zig               # Schema-directed zero-DOM JSON cursor
│   │   └── scan.zig                 # Streaming JSON tokenizer with fast ASCII unescaped path
│   ├── host/
│   │   ├── host.zig                 # Backend-agnostic WindowConfig, Key, KeyShortcut, Modifiers, InputSource, CursorShape, Event
│   │   └── sdl3.zig                 # Thin SDL3 desktop host (Wayland/X11 GLES, macOS Cocoa GL 4.1, text input, clipboard, cursors, file drop)
│   ├── headless/
│   │   ├── clock.zig                # Exact rational VirtualClock + deterministic per-frame RNG
│   │   ├── egl.zig                  # Surfaceless Mesa/pbuffer EGL (Linux) + headless CGL (macOS)
│   │   ├── readback.zig             # Async PBO ReadbackRing (rgba8, rgba16_from_half_float, p010, nv12)
│   │   ├── png.zig                  # Pure-Zig parallel PNG encoder, decoder (`decodePng`), PngStreamEncoder, safe path I/O
│   │   ├── session.zig              # Renderer-agnostic AgentSession, `FrameObservation`, multi-step act, query/wait/assert/explain/verify_paint, policy gate, privacy masking
│   │   ├── paint_contract.zig       # Automated Paint-Contract Gate (contrast, clip, border, privacy verification)
│   │   ├── trace.zig                # Versioned `KTR1` privacy-aware NDJSON traces, CPU/GPU replay, golden PNG diff, first-divergence, ddmin shrinker
│   │   ├── cpu_driver.zig           # Pure-CPU CpuDriver / TestHarness (layout + KLA1/KLA2 metrics + AgentSession, zero EGL)
│   │   ├── driver.zig               # HeadlessDriver (EGL/CGL + jailed PNG + NDJSON stdio over AgentSession)
│   │   └── gpu_tests.zig            # Headless EGL/CGL GPU `zig test` regressions (`zig build test-headless`)
│   ├── compat/                      # Recorded v1.1.0 KLA1 atlas + NDJSON wire fixtures and their reader tests (`zig build test`)
│   ├── behaviors/
│   │   ├── text_edit.zig            # Single-line UTF-8 text editing state machine
│   │   ├── slider.zig               # Clamped/stepped scalar slider state machine
│   │   ├── scroll.zig               # 2D scroll clamping, inertial decay, ensure-visible math
│   │   ├── list_nav.zig             # List highlight/selection, wrap/clamp, page, typeahead
│   │   └── tab_focus.zig            # Opt-in linear Tab / Shift+Tab focus ring with modal barriers
│   └── agent/
│       ├── socket.zig               # Per-user 0o700/0o600 Unix-domain socket server (`pollOnce`/`pollDrain`) & listen-probing client/discovery
│       ├── live_host.zig            # Drop-in `LiveHost`, offscreen `LiveCaptureFbo`, and macOS `AppNapGuard`
│       ├── a11y.zig                 # Opt-in host-only OS accessibility projection (`A11yTree`, AT-SPI2 / NSAccessibility / UIA bridges)
│       └── mcp.zig                  # Embeddable stdio JSON-RPC 2.0 MCP server (built-in Kiln tools + inline PNG + CustomTool registry)
├── tools/
│   ├── bake_atlas.zig               # Host build-time KLA1/KLA2 font & SVG SDF icon atlas baker (`kiln-bake-atlas`)
│   ├── trace_inspect.zig            # Standalone `KTR1` interaction trace summary & diff inspector (`kiln-trace-inspect`)
│   ├── bench.zig                    # ReleaseFast benchmarks; gates correctness, quality, and draw counts, not elapsed time (`zig build bench`, `bench-bin`; `--strobe-metrics`)
│   ├── lint.zig                     # Zero-dependency Zig AST static analyzer: function size, unions, Android TLS, GL hot paths (`zig build lint`)
│   ├── core_wasm_smoke.zig          # Zero-import wasm32-freestanding smoke probe (`zig build smoke-core`)
│   ├── behaviors_wasm_smoke.zig     # Zero-import wasm32-freestanding smoke probe (`zig build smoke-behaviors`)
│   └── android_smoke.zig            # Android NDK PIC static-lib smoke + GPU-path TLS probe (`zig build smoke-android`)
├── skills/
│   └── kiln/
│       └── SKILL.md                 # Consumer-facing AI coding agent skill for building Kiln apps
├── examples/
│   ├── minimal_ui.zig               # Minimal pure-CPU counter example (`CpuDriver`, zero EGL; `zig build examples`)
│   ├── controls_inspector.zig       # Multi-control inspector (`kiln-behaviors`, clipping, privacy, batched `act`)
│   ├── live_mcp_demo.zig            # Interactive SDL3 + `kiln-agent` `LiveHost` + `--mcp` attach starter (`zig build build-live-demo`)
│   ├── demo_viewport.zig            # Interactive SDL3 + headless multi-pass HDR viewport demo & verifier
│   ├── gpu_checks_renderer.zig      # Headless GPU checks for images, CustomPass, batching, and replay
│   └── gpu_checks_tex_banding.zig   # Headless GPU checks for TextureCache uploads/mipmaps/ETC2 gate and dark-gradient dithering
├── perf/                            # Not packaged
│   └── kiln.bench.ts                # strobe cases for the `readback`, `eac`, `png`, `ui`, and `ext` suites of `kiln-bench`
└── test/                            # Not packaged
    ├── property_tests.zig           # Seeded property tests: JSON scanner differential, behaviors, LZ4 / EAC-R11 / KLA1 (`zig build test`)
    ├── mcp_stdio_pipe_test.zig      # `McpServer.runStdio` over real pipes with a subprocess and a live socket (`zig build test`)
    ├── mcp_stdio_child.zig          # MCP server subprocess spawned by `mcp_stdio_pipe_test.zig`
    ├── tear/
    │   ├── host.zig                 # CPU-only `AgentSession` host for tear (`zig build tear-host`)
    │   └── session.tear.ts          # Model test over seeded NDJSON command sequences
    └── consumer/                    # External project built against the packaged tarball (`test/consumer/check.sh`)
```

---

## 2. Core vs. Native Split (`kiln-core` / `kiln`)

Kiln exports separate Zig modules from `build.zig` so consumers pay zero bytes and zero syscalls for layers they do not import:

- **`kiln-core` (`src/core.zig`):** Pure Zig with zero libc, OS, or thread dependencies. Leaves `.target`, `.optimize`, and `.link_libc` unset so it inherits its importer's configuration. Verified with zero host imports on `wasm32-freestanding` (both `mvp` and `generic+simd128`) by `zig build smoke-core`.
  - Exports: `json.cursor`, `json.scan`, `motion`, `loop`, `layout.format`, `headless.clock`, `text.lz4`, and `text.eac_r11` (`src/text/eac_r11_codec.zig`).
- **`kiln` (`src/root.zig`):** Full native engine linking libc and Clay's C implementation. Re-exports `kiln-core` as `kiln.core` and mirrors every freestanding namespace with identical types (`kiln.motion == kiln.core.motion`, `kiln.json == kiln.core.json`, `kiln.loop == kiln.core.loop`, `kiln.layout.format == kiln.core.layout.format`, `kiln.headless.clock == kiln.core.headless.clock`, `kiln.text.lz4 == kiln.core.text.lz4`).
  - `kiln.text.eac_r11` is a comptime-verified strict superset of `kiln.core.text.eac_r11` that adds thread-pool parallel `encodeImage` and `compressStream`.
  - Native-only namespaces: `kiln.layout.{clay,custom,semantics}`, `kiln.gfx.*`, `kiln.text.{atlas,wrap}`, `kiln.host.*`, `kiln.headless.{egl,readback,png,session,cpu_driver,driver}`, and `kiln.pool`.
- **`kiln-behaviors` (`src/behaviors.zig`, opt-in):** Pure, zero-rendering, libc-free interaction state machines (`TextEdit`, `SliderState`, `ScrollState`, `ListNav`, `TabFocusOrder`) that leave target/libc unset like `kiln-core` and verify with zero host imports on `wasm32-freestanding` via `zig build smoke-behaviors`.
- **`kiln-agent` (`src/agent.zig`, opt-in):** Live desktop/host agent attachment over per-user `0o700`/`0o600` Unix-domain sockets (`LiveSocketServer.pollOnce` with strictly non-blocking `POLL.OUT`-buffered writes, configurable `max_line_bytes` defaulting to 1 MiB and hard-capped at 16 MiB, bounded per-client outbound queues via `max_outbuf_bytes` auto-scaling up to 32 MiB, monotonic stall deadlines via `write_timeout_ms`, symmetric `/tmp/ka-<uid>` long-path fallback, post-`fchmod` / `fstatat(AT_SYMLINK_NOFOLLOW)` directory and socket-node mode/UID verification across server init, `discoverSocket`, `cleanupStaleSockets`, and `sendLine` / `sendLineWithOptions` returning `error.InsecureSocket` on policy violations, plus `SO_PEERCRED` / `getpeereid` peer-UID verification on connect and accept) plus an embeddable stdio JSON-RPC 2.0 MCP server (`McpServer`) with optional `initialize` `instructions`, configurable `max_line_bytes`, built-in `kiln_*` tools, and consumer-registered `CustomTool` handlers with top-level `"ok":false` and structured-error `isError` propagation. MCP checks the JSON-RPC version, object parameters, and each built-in tool's arguments before dispatch. Its line limit also bounds raw tool results before JSON escaping, excluding a final LF or CRLF. Oversized results return `ResponseTooLong`. Socket transports may override their result limit. Never imported by `kiln` or `kiln-core`.
  - **Reply framing:** a socket reply ends with LF. If the host closes the connection first, `sendLine` / `sendLineWithOptions` return `error.UnexpectedEof` and discard the partial reply. The server resumes its LF search where the previous read ended, so the total pump cost of a long request is linear in its length.
  - **MCP configuration:** `CustomTool` names must be non-empty, unique, and different from the built-in `kiln_*` tools. `processLine`, `runStream`, and `runStdio` return `error.InvalidConfig` otherwise, before processing any input. `ServerConfig.server_version` defaults to the `.version` in `build.zig.zon`.
  - **Socket location:** each live instance binds `<dir>/<app>-<pid>.sock`, where `<dir>` is `$XDG_RUNTIME_DIR/kiln-agent` when set and `/tmp/kiln-agent-<uid>` otherwise. macOS does not set `XDG_RUNTIME_DIR`, so sockets land in `/tmp/kiln-agent-<uid>/` rather than `$TMPDIR`. The server accepts up to `MAX_CLIENTS` (8) concurrent clients.
  - **Desktop wake and presentation:** `socket.Waker` runs one background thread that blocks in `poll` on a snapshot of the listener and client descriptors handed over a pipe by `waker.arm(&server)`, which the host calls right before it sleeps. On new work or an expiring stalled-writer deadline it calls the supplied `wake` function once (e.g. `kiln.host.sdl3.pushWakeEvent`, which pushes an event type registered at window init so `DesktopWindow.nextEvent` returns `null`; app event filters must pass it) and sleeps until re-armed. It shares no memory with the server and never touches its sockets. Hosts without SDL can block on `server.waitForWork(timeout_ms)` directly. Always pump the server after a wake. `DesktopWindow.swapBuffers` skips the vsync swap while `isOccluded()` (hidden, minimized or occluded) and waits up to 16 ms for events instead, so an occluded loop stays paced.
  - **Host pumping:** `pollOnce` serves agents only when the host calls it. If the host calls it once per frame and the frame loop blocks (for example in a vsync `swapBuffers` on an occluded or locked macOS window), connections pile up in the listen backlog. Clients distinguish missing endpoints (`SocketNotFound`), refused connections (`ConnectionRefused`), connect/write/read deadlines, and replies cut off before LF (`UnexpectedEof`). For these cases built-in MCP tools return `isError: true` with the socket path, a cause, and `socket_not_found` for a missing endpoint or `host_unresponsive` for the rest. On accept the server requests a larger kernel send buffer when needed, capped by the per-client queue limit, write budget and 512 KiB. Kernel limits can reduce the available buffer. Each pump tries up to 32 non-blocking sends and `write_budget_bytes` (default 512 KiB) per client, including fresh responses. Call `hasPendingWrites()` to schedule a follow-up pump when a reader or budget limits progress.

---

## 3. Layout & Custom Elements (`kiln.layout`)

### Patched Clay v0.14 (`deps/clay.h`, `deps/clay_impl.c`, `src/layout/clay.zig`)

`deps/clay_impl.c` is always compiled with `-std=c11 -fno-sanitize=undefined -DCLAY_DISABLE_SIMD`:

- `-DCLAY_DISABLE_SIMD` avoids ARM64 NEON hash collisions in `clay.h`.
- `Clay__currentContext` uses thread-local storage (`__thread` on Clang/GCC, `_Thread_local` under C11, `__declspec(thread)` on MSVC) so independent `LayoutContext` instances can run concurrently across threads (with `clay_init_mutex` serializing initialization).
- On Android targets (`target.result.abi.isAndroid()`), `build.zig` automatically appends `-femulated-tls`, `-U__ANDROID_API__ -D__ANDROID_API__=<api>` (default 28), and `-mfloat-abi=softfp` on `arm`/`thumb`.

Patched Clay behaviors and C shims:

- Scroll container cap raised to 64, blank-line OOB guard, balanced `SCISSOR_START`/`SCISSOR_END` emission, and explicit `childOffset`.
- Two layout fixes backported from upstream Clay `main` (post-v0.14): clip containers no longer count `childGap` toward their minimum size on the clipped axis, so long gapped scroll lists shrink to their parent instead of overflowing it; and floating elements with `sizingPercent` size from their attach parent instead of collapsing to 0×0.
- `kiln_clay_set_measure_text_flat`: flat C trampoline avoiding small-struct (`Clay_Dimensions`) return ABI mismatches between Clang and Zig on 32-bit `arm-linux-androideabi`.
- `kiln_clay_release_context`: detaches the thread-local context before freeing the Clay memory arena (context recreation safety).
- `LayoutContext` pairs the Clay arena with a per-frame `frame_arena` (`fmt`, `dupeStr`, `allocCustom`, reset via `.retain_capacity` on every `beginLayout()`).

### Tagged-Union `CustomElement` and `Image` (`src/layout/custom.zig`)

Custom render payloads use a tagged union (`union(CustomKind)`) rather than a bare union for unambiguous discriminant layout and optimizer safety.

| `CustomKind` variant | Payload type | Purpose |
| --- | --- | --- |
| `.sdf_rect` | `SdfRect` | Rounded SDF box with vertical gradient, border, outer glow (with optional `glow_offset`), and optional progress `fill_fraction` / `fill_accent`. |
| `.scrim` | `ScrimGradient` | Smoothstep horizontal or vertical dithered scrim gradient, batched in the instanced `SdfInstance` rect lane. |
| `.alpha_hole` | `AlphaHole` | Writes `rgba(0,0,0,0)` with blending disabled to punch through to an underlying native surface. |
| `.gpu_viewport` | `viewport.GpuViewport` | Two-phase offscreen multi-pass GPU viewport region. |
| `.app_custom` | `AppCustomDraw` | Single-element paint-order callback escape hatch (one draw call + GL state reset per element). |
| `.pass` | `CustomPassRef` | Batchable `CustomPass` element (`pass: *const CustomPass`, optional per-element `data: ?*const anyopaque`). |

Clay image elements pass a frame-arena-allocated `custom.Image` (`key`, `uv`, `premultiplied`) via `.image = .{ .imageData = layout.allocCustom(Image{...}) }`. `key` resolves against `Renderer.textures` each frame so LRU timestamps stay fresh and deleted GL texture names are never reused.

---

## 4. Instanced Renderer, `CustomPass`, and Two-Phase `GpuViewport` (`kiln.gfx`)

### 4-Lane Overlap-Aware Batching & Frame VBO (`src/gfx/renderer.zig`)

`Renderer` uploads all instanced geometry for a frame into a triple-buffered `frame_vbos` ring holding four lanes (`glyphs (36 B)`, `sdf rects (88 B)`, `images (56 B)`, `custom pass bytes (8-byte aligned)`):

- **Linux / Android / Windows:** each ring slot maintains floating per-lane regions backed by a CPU shadow copy (`VboSlot`). Unchanged frames upload zero bytes, changed frames diff-upload only dirty 256 B spans via `glBufferSubData`, and `replayPatched()` uploads only the edited instance ranges while rotating the VBO ring whenever no `CustomPass` holds a `PassRun.vbo` reference.
- **macOS (OpenGL 4.1 Core over Metal):** changed frames pack lanes contiguously and orphan + unsynchronized-map (`glBufferData(NULL)` + `glMapBufferRange(GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT)`) to avoid GL-on-Metal stalls against in-flight VBOs.
- `CustomPass.draw` callbacks must always bind from `PassRun.byte_offset` rather than assuming contiguous packing across lanes.

Instance buffers bind via `glBindVertexBuffer` when `caps.separate_vertex_bindings` is present (GLES 3.1+), falling back to `glVertexAttribPointer` on GLES 3.0 and macOS OpenGL 4.1 Core.

Within each open batch, primitives accumulate in four lanes submitted in fixed order:

```text
rects (including scrims) → images → custom pass → text
```

Per-lane `SpatialLayer` indices combine a 64-byte 32×16 fine occupancy bitgrid (L1 rejection in ~2 cycles) with 8×8 tile lists to track pending bounds. A primitive joins the open batch unless it overlaps a pending primitive in a later lane, switches to a different `CustomPass` pointer, exceeds the 8-texture slot cap, changes the scissor clip, or encounters a non-batched draw (`alpha_hole`, `gpu_viewport`, `app_custom`). Unused lanes cost a single null-extent branch. Built-in SDF rects, images, and viewport blits output premultiplied RGBA (`GL_ONE, GL_ONE_MINUS_SRC_ALPHA`) with device-pixel AA (`uPxScale`); Clay per-side borders use a single-owner tile layout when widths differ. `Renderer.frameTruncated()` reports any truncated frame, and `Renderer.setDiagnostics()` / `renderer.diagnostics` / `replayInvalidationCause()` expose opt-in batch flush reasons, actual bytes copied to VBO/UBO buffers, engine vs. consumer draw counts, and invalidation causes.

The instanced image lane (`IMAGE_VERT_SRC` / `IMAGE_FRAG_SRC`) packs up to `IMAGE_TEXTURE_SLOTS` (8) distinct textures per draw call onto GL texture units `1..8`, keeping unit `0` reserved for the text atlas and viewport blit. The image shader outputs premultiplied RGBA so straight-alpha and premultiplied textures share one draw call.

### Addressable Frame, UBO GPU Clipping & Groups (`src/gfx/frame_tables.zig`, `src/gfx/renderer.zig`)

Every packed built-in instance (`GlyphInstance` 36 B, `SdfInstance` 88 B, `ImageInstance` 56 B) carries `meta: [4]u8 = [owner_lo, owner_hi, clip_id, group_id]` without growing any instance stride (radii pack as quarter-px `[4]u16`, glyph UVs pack as quarter-texel `[4]u16` + `uInvAtlasSize` + `sdf_px_range`).

- **Uniform buffer binding points `0` and `1` belong to Kiln:** `ClipBlock` (binding `0`, 256 `ClipEntry`s = 8 KiB) and `GroupBlock` (binding `1`, 256 `GroupEntry`s = 8 KiB) are backed by 8-slot `UboRing`s with per-slot dirty tracking (avoiding GL-on-Metal stalls on back-to-back updates while uploading only changed ranges) and bound via `glGetUniformBlockIndex` + `glUniformBlockBinding` (OpenGL 4.1 Core & GLES 3.0 safe). Consumer `CustomPass.draw` callbacks that bind UBOs on points `0` or `1` must rebind their own buffers in each `draw`.
- **Zero-draw-call GPU clipping:** Built-in lanes (`rects/scrims`, `images`, `text/icons`)—and opt-in `CustomPass`es (`use_gpu_clip = true`)—evaluate Clay clips in the vertex shader (`clip.rect` clamping + degenerate culling) and optional rounded clips (`Renderer.setElementClipRadii(elem_id, radii)`) in the fragment shader instead of splitting batches with `glScissor` (collapsing 80 clipped cards from 81 draws to 2 draws). Clips past 255 fall back to hardware `glScissor`, a clip that cuts through a rounded ancestor's corner keeps the ancestor's rounded shader clip while applying its own rect via `glScissor`, and default consumer callbacks (`use_gpu_clip = false` `CustomPass.draw`, `AppCustomDraw`, `GpuViewport`) always keep exact hardware `glScissor`.
- **Transform/opacity groups & layout-free motion:** Tag elements/containers via `setElementGroup` (propagates automatically through live Clay element subtrees—both `.clip` and non-clip containers, including borders, `betweenChildren` dividers, wrapped text lines, nested clips, and attached floating roots; innermost tag wins) or scope emitted passes with `pushGroup` / `beginGroup`, then mutate in place with `patchGroupTransform` / `patchGroupOpacity` / `patchInstanceColor`. `replayPatched()` uploads only dirty UBO ranges or VBO bytes. `Renderer.collectPrivateMaskRects()` derives paint-based, group-transformed privacy masks shared across headless PNG capture, pixel probes, `FrameRecorder`, `LiveCaptureFbo.captureMaskedPngWithRenderer()`, and `verifyPaintContracts()`. Note that per-instance `group.alpha` is non-isolated for overlapping children.
- **Glass-box inspection (`explain` & Paint-Contract Gate):** `Renderer.explain(allocator, x, y, sem)` returns the ordered paint stack at `(x, y)` (withholding `.hidden`/`.secret` details when `sem` is passed). `Renderer.verifyPaintContracts(allocator, sem, opts)` (`kiln.headless.paint_contract`) audits declared vs. painted contrast (WCAG 2.1), unintended clipping, border integrity, and privacy redaction.

### Batchable `CustomPass` (`src/gfx/pass.zig`)

Attach a long-lived `CustomPass` to any Clay element via `CustomElement.customPass(&pass, data)`:

```zig
pub const PassFrame = struct {
    time_secs: f64,
    dt_secs: f32,
    frame_index: u64,
    logical_w: f32,
    logical_h: f32,
    fb_w: i32,
    fb_h: i32,
    dpr: f32,
    gl_generation: u32,
    clip: ?viewport.PixelRect,
    replay: bool,
    program_cache: *shaders.ProgramCache,
    caps: gl_mod.GlCaps,
    clip_id: u8 = 0,
    group_id: u8 = 0,
};

pub const PassRun = struct {
    vbo: u32,
    byte_offset: usize,
    instance_count: u32,
    textures: [shaders.IMAGE_TEXTURE_SLOTS]u32 = @splat(0),
    texture_count: u8 = 0,
};

pub const Retention = enum(u8) { retained, dynamic };

pub const CustomPass = struct {
    ctx: *anyopaque,
    instance_stride: u16 = 0, // multiple of 4; 0 = emit-only widget
    emit: *const fn (
        ctx: *anyopaque,
        r: *renderer_mod.Renderer,
        box: viewport.LogicalRect,
        elem_id: u32,
        data: ?*const anyopaque,
        frame: *const PassFrame,
    ) void,
    draw: ?*const fn (ctx: *anyopaque, run: PassRun, frame: *const PassFrame) void = null,
    retention: Retention = .retained,
    use_gpu_clip: bool = false,
};
```

- During `Renderer.render()`, Kiln calls `emit` in paint order. Inside `emit`, the consumer calls paint-ordered `Renderer.queueSdfRect`, `queueImage`, `queueText`, `queuePassInstance`, `queuePassInstanceChecked`, `queuePassInstanceTextured` (8-slot auto-binding on units `1..8`, automatic run splitting, stale-safe replay), and `isVisible()` (valid only while `frame_open` is true; re-entrant `render()` / `replay*()` calls are rejected). Texture deletions during `emit` or replay are deferred until after the frame finishes submitting.
- Adjacent instances for the same `CustomPass` pointer merge into a single `PassRun`. Kiln binds VAO `0` before calling `draw`, applies the active GL scissor clip, binds any `run.textures[0..run.texture_count]` onto `GL_TEXTURE1..8`, and restores baseline GL state afterward. Consumers can use `pass.initVao(Instance, &vao, frame.caps.separate_vertex_bindings)` and `pass.bindRun(Instance, vao, run, frame.caps.separate_vertex_bindings)` instead of hand-writing GLES 3.0 / 3.1 attribute setup.
- **Opt-in Addressable Frame (`use_gpu_clip = true`):** By default (`use_gpu_clip = false`), pass runs split on every clip change and stay at layout coordinates under rectangular `glScissor`. Passes that set `use_gpu_clip = true`, include `shaders.FRAME_VERT_GLSL` / `shaders.FRAME_FRAG_GLSL` (evaluating both clip and group), call `shaders.bindFrameBlocks(prog)` after linking, and pack `frame.clip_id`/`frame.group_id` (or `Renderer.activeFrameMeta()` after any `pushGroup()`) into their per-instance attributes batch across GPU-evaluated rounded clips without hardware scissor splits, follow `patchGroupTransform`/`patchGroupOpacity` on `replayPatched()`, and are tracked at their transformed pose by `explain()`, `verifyPaintContracts()`, and `collectPrivateMaskRects()`.

### Two-Phase `GpuViewport` (`src/gfx/viewport.zig`)

For offscreen multi-pass rendering (HDR `GL_RGBA16F`, depth, post-processing, 3D) inside a Clay region:

```zig
pub const LogicalRect = struct { x: f32, y: f32, w: f32, h: f32 };
pub const PixelRect = struct { x: i32, y: i32, w: i32, h: i32 }; // GL bottom-left origin

pub const ViewportContext = struct {
    logical: LogicalRect,
    physical: PixelRect,
    clip: ?PixelRect,
    fb_width: i32,
    fb_height: i32,
    dpr: f32,
    main_fbo: u32,
    time_secs: f64,
    dt_secs: f32,
    frame_index: u64,
    gl_generation: u32,
    headless: bool,
    caps: gl_mod.GlCaps,
    program_cache: *shaders_mod.ProgramCache,
};

pub const ViewportInput = struct {
    kind: enum(u8) { pointer_move, pointer_down, pointer_up, wheel },
    uv: [2]f32, // normalized [0..1, 0..1] top-left UV inside the viewport box
    delta: [2]f32 = .{ 0, 0 },
    button: u8 = 0,
    modifiers: u8 = 0,
    source: host_mod.InputSource = .user,
};

pub const CompositeResult = union(enum) {
    texture: struct {
        tex_id: u32,
        uv_flip_y: bool = true,
        premultiplied: bool = false,
        corner_radius: [4]f32 = .{ 0, 0, 0, 0 },
        opacity: f32 = 1.0,
    },
    direct_draw,
    skip,
};

pub const ViewportHooks = struct {
    ctx: *anyopaque,
    prepare: *const fn (ctx: *anyopaque, vp: ViewportContext) CompositeResult,
    composite: ?*const fn (ctx: *anyopaque, vp: ViewportContext) void = null,
    describe: ?*const fn (ctx: *anyopaque, vp: ViewportContext, out: *semantics_mod.SemanticWriter) void = null,
    on_input: ?*const fn (ctx: *anyopaque, input: ViewportInput) bool = null,
    teardown: ?*const fn (ctx: *anyopaque, gl_valid: bool) void = null,
};

pub const GpuViewport = struct {
    id: u32,
    hooks: ViewportHooks,
    retention: union(enum) { dynamic, keyed: u64 } = .dynamic,
};
```

1. **Phase 1 — `prepare()`:** Runs after Clay layout resolves physical pixel bounds and *before* Kiln clears `main_fbo`, preventing mid-frame tile store/reload on tiled GPUs. `.keyed` viewports returning `.texture` are cached and skipped until `key`, `hooks.ctx`, `gl_generation`, `physical`, or `clip` changes.
2. **Phase 2 — Paint-order composite:** `.texture` composites with `VIEWPORT_BLIT_FRAG_SRC` (rounded-corner SDF mask, optional Y-flip, opacity, straight or premultiplied alpha). `.direct_draw` invokes `composite()` at the exact Clay command index with the enclosing scissor active.
3. **Input, semantics, teardown:** `Renderer.routeViewportInput()` dispatches topmost unclipped pointer/wheel events in normalized `[0..1, 0..1]` UVs to `on_input` with default `.user` provenance; `Renderer.routeViewportInputChecked()` adds Clay z-order floating capture + `SemanticTree` modal/overlay occlusion gating and holds drag capture with clamped UVs (`mapPointerToViewportClamped`) even after the pointer leaves the viewport box; `routeViewportInputWithSource()` and `routeViewportInputCheckedWithSource()` propagate explicit `InputSource` provenance (`.user` / `.agent` / `.programmatic`, wired from `AgentSession` via `BackendHooks.route_viewport_input`); `describe()` emits projected 2D semantic nodes via `SemanticWriter`; `teardown(ctx, gl_valid)` runs once per registered hook during `Renderer.deinitEx()`.

### GL State Isolation & Retained Replay Invariants

- Kiln binds VAO `0` before every `prepare()`, `composite()`, `CustomPass.draw()`, and `AppCustomDraw.draw()`. After each one, and before every retained replay, it calls `restoreBaselineGlState()` (rebinds `main_fbo` and selects its color attachment 0, or the back buffer, for drawing and reading, restores `glViewport(0, 0, fb_w, fb_h)`, re-enables all `glColorMask` channels, disables `GL_DEPTH_TEST`/`GL_STENCIL_TEST`/`GL_CULL_FACE`/`GL_SCISSOR_TEST`/`GL_RASTERIZER_DISCARD`/`GL_SAMPLE_COVERAGE`/`GL_SAMPLE_ALPHA_TO_COVERAGE`, resets desktop `glPolygonMode`, enables straight-alpha `GL_FUNC_ADD` `GL_BLEND`, calls `invalidateGlState()`) and restores the active scissor clip. Sampler objects are unbound lazily when Kiln next binds a texture to an invalidated unit. Pixel-store state is reset at the calls that depend on it instead: every Kiln `glReadPixels` (`gl.resetPixelPack()`) and texture upload (`gl.resetPixelUnpack()`).
- **`invalidateGlState()` requires a current GL context:** in addition to clearing cached program, VAO, texture, blend, and scissor bindings, it calls `glActiveTexture(GL_TEXTURE0)` so unit `0` stays active for texture uploads and the text atlas.
- **Gate retained replays on `renderer.retainedFrameValid()` (or `retainedGeometryValid()` for live-clock replays):** call `replayStable()` or `replayPatched()` only when `retainedFrameValid()` returns `true` (never true on a truncated frame). For frames whose layout geometry is unchanged but whose `.dynamic` `GpuViewport` / `CustomPass` shaders advance with time (or whose `.keyed` viewport was invalidated via `invalidateViewport(id)`), gate on `retainedGeometryValid()` and call `replayStableEx(ReplayParams)` / `replayPatchedEx(ReplayParams)` to update `clear_color`/`time_secs`/`dt_secs`/`frame_index` and re-run `GpuViewport.prepare()` for unchanged boxes without re-running Clay layout.
- **`replayStable()` / `replayPatched()` preserve `transparent_clear`:** both replay paths retain `params.transparent_clear` from the last `render()`, ignoring their `clear_color` argument and clearing to `(0, 0, 0, 0)` whenever the last `render()` used `transparent_clear = true`.
- **`replayPatched()`:** `findRectSlot(elem_id)` plus `patchRectColor()` / `patchRectFillFraction()` / `patchInstanceColor()` updates retained instance slots (including batched scrims) in place and rotates the VBO ring whenever no `CustomPass` holds a `PassRun.vbo` reference—uploading only dirty instance ranges on Linux/Android/Windows (shadow-diffing once if a ring slot is behind the retained frame) or an orphaned unsynchronized map on macOS, while group/clip edits upload only dirty ranges into the 8-slot `UboRing`. Layout, batch construction, and in-flight GPU stalls are all skipped.

### `ProgramCache` (`KSH1`) & `TextureCache`

- **`ProgramCache` (`src/gfx/shaders.zig`):** Disk cache for `glProgramBinary` using `KSH1` files keyed by Wyhash over `VENDOR|RENDERER|VERSION|SHADING_LANGUAGE_VERSION` plus vertex and fragment sources, written via atomic `.tmp` rename. `setCacheDir()` takes an absolute path (anything else disables the cache) and applies to caches created afterwards; each cache opens its directory once at `init` and does all I/O relative to that descriptor without following symlinks, so pick a directory only this user or app can write. Shares a compiled `QUAD_VERT_SRC`, auto-translates `#version 300 es` shaders to `#version 410 core` on desktop OpenGL, and exports `SD_ROUNDED_BOX_GLSL` and `DITHER_GLSL` so custom passes match Kiln's 1.1 px AA edges and dithering.
- **`TextureCache` (`src/gfx/textures.zig`):** Slot-capped (default `160`) and VRAM-byte-capped (default `64 MiB`) LRU cache (evicting `heavy_evict_first` or `>= 2 MiB` entries first under VRAM pressure). Uses immutable `glTexStorage2D` mip chains on GLES 3.0+ (falling back to mutable `glTexImage2D` + `glGenerateMipmap` on macOS OpenGL 4.1 Core), overflow-safe byte math, one-shot GL verification for `uploadCompressedEtc2`, zero `glGetError()` calls in steady-state uploads, and zero-copy `uploadRgbaSubRect()` cropping via `GL_UNPACK_ROW_LENGTH`, `GL_UNPACK_SKIP_PIXELS`, and `GL_UNPACK_SKIP_ROWS`.

---

## 5. `KLA1` Font Pipeline (`kiln.text`, `tools/bake_atlas.zig`)

Fonts are rasterized at build time on the host by `kiln-bake-atlas` (`tools/bake_atlas.zig`). Target runtimes never link `stb_truetype` or ship `.ttf` files. Before calling `stbtt_InitFont`, the baker validates SFNT headers, table directory bounds, `cmap` formats `0/4/6/12/13`, `hmtx`, `loca`/`glyf` bounds, and `kern`. Glyph outlines, CFF, and GPOS data reach `stb_truetype` unchecked, so bake only trusted fonts (see [SECURITY.md](SECURITY.md#untrusted-fonts)).

### Build-Time Options (`build.zig`)

`addBakeAtlasStep(b, baker, opts)` accepts `BakeAtlasOptions`:

- `output_name` (default `"kiln_atlas.bin"`), `width` (default `2048`), `max_height` (default `2048`).
- `min_space_em` (default `0.27`): minimum word-space (`U+0020`/`U+00A0`) advance in ems for proportional fonts to prevent small-px space collapse (`0` disables).
- `fonts: []const FontBakeEntry`: each entry takes `path`, comma-separated `sizes`, optional `scales` (default `"1"`, e.g. `"1,2"` for HiDPI Retina faces selected via `TextAtlas.pickFaceForDpr` with device-pixel snapping and unchanged logical layout advances), optional `extra_codepoints` (`--extra-codepoints`, merged atlas-wide up to 4,096 extra BMP/supplementary scalars such as `→ ✓ ⌘ −`), optional per-font UTF-8 `subset` (`--subset`), and optional per-size `subset_sizes: []const FontSubset` (`--subset-sizes <sizes> <chars>`). Subsets automatically include the `'?'` fallback glyph.

### `KLA1` & `KLA2` Format & Runtime (`src/text/atlas.zig`, `src/text/eac_r11_codec.zig`)

- **Coverage & Hybrid `KLA2`:** `KLA1` packs 329 base glyphs per face (plus up to 4,096 `extra_codepoints`) and 95×95 ASCII kerning tables. `KLA2` (selected automatically when `icons`, `sdf_sizes`, or wide metrics > `u8`/`i8` are requested, or via `--format kla2`, while preserving 100% `KLA1` reader compatibility) lifts glyph metrics to `u16`/`i16`, supports per-face opt-in display SDF (`sdf_sizes`, keeping bitmap coverage for body text), and bakes named SVG fill/stroke SDF vector icons (`BakeAtlasOptions.icons`) into the same EAC-R11 texture with 4×4 block alignment. At runtime, `GlyphInstance.sdf_px_range` mixes body bitmap text, display SDF glyphs, SVG icons (`TextAtlas.appendShapeInstance` / `Renderer.queueIcon`), and externally shaped runs (`ShapedGlyph` / `TextAtlas.appendShapedGlyphs` / `Renderer.queueShapedText`) in one instanced draw call.
- **Container:** `KLA1` magic + `AtlasHeader` + LZ4-compressed face metrics and kerning + chunked LZ4 (64 KiB chunks, Wyhash-checked) `GL_COMPRESSED_R11_EAC` 4×4 blocks (4 bpp — half the size of `GL_R8`). Any block containing a transparent pixel constrains `base_codeword` so transparent texels decode to exact `0`, preventing `GL_LINEAR` gutter bleed.
- **Upload is explicit:** `InitOptions.upload` alone decides whether `TextAtlas.init()` creates a GL texture, in `zig test` binaries too: `true` (default) uploads and returns `error.NoGlContext` when no context is current or `error.GlAtlasUploadFailed` when GL rejects the texture; `false` loads metrics only. Passing comptime-known options with `.upload = false` also keeps GL symbols out of the link, so pure-CPU tests and `CpuDriver` never need libGL.
- **Memory & Fallback:** `preloadAtlas()` can inflate the EAC stream on a background thread before any GL context exists. `TextAtlas.uploadGl()` uploads via `glTexStorage2D` + `glCompressedTexSubImage2D`, or decodes via `eac_r11.decodeImage()` into `GL_R8` when desktop OpenGL lacks `GL_COMPRESSED_R11_EAC`. Transient CPU buffers are freed immediately after upload and re-inflated from `source_blob` on demand across context recreations.
- **Measurement, Wrapping, Tracking:** `TextAtlas.LineMeasure` drives linear-time `wrapWords` (zero-alloc), `fitText`, and `clampLines` (`src/text/wrap.zig`). `trackedPx` / `trackedEm` encode signed quarter-pixel tracking inside Clay's 16-bit `fontId` (bits `0..5` base font index, bit `6` tracking flag, bits `8..15` signed `i8` quarter-pixels).

---

## 6. Headless Harness & NDJSON Wire Contract (`kiln.headless`)

### Offscreen GPU, Virtual Clock, Readback, and PNG

`driver.FrameRecorder` streams frames through a pipelined `ReadbackRing` (one frame of latency) into any `std.Io.Writer` as top-down `rgba8` or GPU-packed `nv12` / `p010`. Setting `HeadlessDriver.recorder` captures every frame the session steps via `BackendHooks.frame_stepped` (`stepOne`, `seek`, `settle` and every tick of agent `act` commands), never `export_frame` renders. Frames are written in capture order, so recorded frame N has `VirtualClock` index N only for frame-by-frame stepping from index 0. A `time_ms` seek or live-clock sync jumps the clock and records one frame; hosts that need the index can read it from `frame_stepped`. Before readback it scissor-clears `.secret` regions to a solid redaction color and `.hidden` regions to the clear color (the whole frame when the semantic tree is truncated), so recordings are masked like agent PNGs. Frames whose size differs from the recorder's are skipped; `finish()` drains the last frame and returns the count or the first error. Keep framebuffer dimensions fixed and leave `now_secs` unset for deterministic timing. The host can attach a live socket to `&driver.session` using `driver.backendHooksWithOptions()` (or `driver.backendHooks()` for the `v1.3.0`-compatible set without thresholded `verify_paint`). Kiln has no encoder or transport dependency.

- **`EglHeadless` (`src/headless/egl.zig`):** Surfaceless Mesa / pbuffer EGL + GLES 3.x on Linux and headless `OpenGL.framework` CGL (OpenGL 4.1 Core) on macOS, with resizable `rgba8` or `rgba16f` offscreen FBOs (no window server or SDL3 required). One instance at a time, on one thread: `init()` makes its context current, `bind()` only rebinds the FBO and viewport, and on Linux `deinit()` terminates the shared default EGL display. `HeadlessDriver` enforces `width, height <= 8192`, `width * height <= 8192 * 4320`, `0.25 <= dpr <= 8.0`, and `SessionConfig.max_elements` (default `2048`, valid `16..=262_144`, matching `CpuDriver.Config.max_elements` and `LayoutConfig.max_elements`).
- **`VirtualClock` (`src/headless/clock.zig`):** Exact rational `fps_num / fps_den` frame stepping (`u128` nanosecond math, zero drift across e.g. `60/1` or `24000/1001`) plus deterministic per-frame `frameRng()`.
- **`ReadbackRing` (`src/headless/readback.zig`):** 2-slot async PBO ring supporting four `PixelFormat` modes:
  - `rgba8` (4 B/px) via `pushAndPop()`.
  - `rgba16_from_half_float` (8 B/px `rgba64le` from `GL_RGBA16F`), using either the self-tested (`EXACT_65536`) GPU quantization + Y-flip shader (`pushTextureAndPop()` / zero-copy `pushTextureAndMap()`) or multi-threaded CPU conversion (`convertHalfFloatToRgba16Le()`).
  - `p010` (3 B/px 10-bit 4:2:0 semi-planar BT.709 studio-range; requires even width & height) via self-tested GPU packing (`pushTextureAndPop()` / `pushTextureAndMap()`).
  - `nv12` (1.5 B/px 8-bit 4:2:0 semi-planar BT.709 studio-range; requires `width % 4 == 0` and even height) via self-tested GPU packing (`pushTextureAndPop()` / `pushTextureAndMap()`).
- **`kiln.headless.png` (`src/headless/png.zig`):** Pure-Zig parallel PNG encoder (sampled Up/Sub row filter, sparse edge-triggered LZ77 over a 32 KiB window with distance-1/4 runs and dense-window guard, per-band length-limited RLE Huffman + 3-way dynamic/fixed/stored RFC 1950/1951 deflate, single-IDAT GF(2) CRC-32 coalescing, SIMD Adler-32 + combine, slicing-by-8 CRC-32 on `kiln.pool`), host-only pure-Zig RGBA PNG decoder (`decodePng` / `DecodedPng`: standard 8-bit non-interlaced color types 0/2/3/4/6 + `tRNS`, max `8192` per side and `8192 * 4320` pixels, rejecting 1/2/4/16-bit and interlaced inputs with `error.UnsupportedPng` and ignoring `gAMA`/`cHRM`/`sRGB`/`iCCP`), and stateful `PngStreamEncoder`, which caches 16-row deflate bands across frames (including boundary-row checks for the Up filter) so unchanged regions skip filtering, LZ77, Huffman coding, and CRC-32. All RGBA8 encoders emit a 13-byte `sRGB` chunk (perceptual intent `0`) immediately after `IHDR` by default so color-managed viewers interpret output as IEC 61966-2-1 sRGB; callers can select another `SrgbIntent` or omit the chunk (`srgb = null`) via `EncodeOptions` (`encodePngWithOptions`, `encodePngBottomUpWithOptions`, `PngStreamEncoder.initWithOptions`).
- **`SemanticTree` (`src/layout/semantics.zig`):** Layout code calls `semantics.annotate(clay_id, Annotation)` into a reusable frame arena. After `Clay_EndLayout()`, `resolve()` attaches exact Clay bounding boxes intersected across all nested Clay scissor/scroll clip ancestors (`bounds` + `visible_bounds`, accurate `visible`/`clipped`), sorts resolved nodes into exact Clay `zIndex` + tree pre-order paint order, tracks `modal` occlusion barriers, applies `privacy` (`public` / `secret` / `hidden`), surfaces `truncated: bool` (set on any arena OOM in `annotate`, `dupe`, `resolve`, `appendResolved`, or `SemanticWriter.emit` and cleared on `reset()` so readback capture/probe fails closed), supports ambiguity-safe `resolveTarget()` (`id` or `label`), post-layout `hitTest(x, y)`, and viewport occlusion gating via `canRouteToViewport(x, y)`, `canRouteToViewportElement(layout, vp_elem_id, x, y)`, and strict targeted `canRouteToViewportTarget(layout, vp_elem_id, x, y)` (non-interactive, non-disabled, non-modal HUD nodes pass through unless inside a capturing floating Clay root or container). `ViewportHooks.describe` uses `SemanticTree.viewportWriter()` + `finish()` so projected viewport children are placed at the owning viewport's Clay paint rank in O(N + K) and inherit modal occlusion (`SemanticWriter.occluded`, defaulting to `false` for direct struct construction) relative to later floating or post-resolve modals; occluded nodes never establish a new modal barrier or steal focus from active controls. `AgentSession.dispatchPointer()` (and `HeadlessDriver.dispatchPointer()`) gate `route_viewport_input` on semantic role/occlusion (returning `target_occluded` when a targeted viewport's `from` point is covered by an overlay) and latch active press/drag capture consistently from `pointer_down` through `pointer_up` without leaking captured events to `app.on_event`. `Role` is a non-exhaustive `enum(u8)` (`button`, `slider`, `toggle`, `input`, `tab`, `list_item`, `viewport`, `viewport_object`, `text`, `dialog`, `panel`, `custom`, `image`, `progress`, `list`, `grid`, `link`, `_`) with `Role.name()` returning stable snake_case wire strings (`"custom"` for unnamed values) and `Role.isViewport()` matching `.viewport` / `.viewport_object`, so future `v1.x` minor releases can add roles without breaking consumer `switch` statements that include an `else` prong.

- **`AgentSession` live-host hooks (`src/headless/session.zig`):**
  - **Agent pointer button:** agent `click` and `drag` press the primary button (`ViewportInput.button = 0`, `MouseButton.left` in `app.on_event`), exactly like a real SDL left click.
  - **`AppCallbacks` contract:** `update` and `layout` are required. `on_event`, `on_action`, `on_batch_begin`, `on_batch_end`, `scroll_into_view`, and `now_secs` are optional (`null` by default). Wire `frame` is the session clock cursor. A step updates and renders index N, then advances the cursor to N+1. For example, a fresh 60 Hz session renders index 0 on its first snapshot and replies with `frame: 1` and `time_ms: 16.67`. A second snapshot reads the same cursor. `time_ms` includes the live-time offset if present, while `syncClock` leaves the cursor unchanged. A timed export reports its temporary post-step cursor before restoring the live session. Hosts that correlate display presentations or recorded output with agent commands log their presentation index or output ordinal alongside this cursor.
  - **Pointer input:** `AgentSession.injectEvent(route, event)` applies Clay pointer state, viewport occlusion/capture and app event delivery using the supplied source. Losing window focus first notifies the app, then releases held buttons with the initiating source. Use `InputRoute.renderer` for a live renderer or `.backend` for session hooks. For semantic hover, omit `action` and supply `target` and exactly two numbers in `move_to:[u,v]` in a single or batch step (steps with an `action` ignore `move_to`). Policy sees an empty `action`, which no custom action can use; hover steps once, emits no down/up and returns `pointer_busy` during a press. Existing custom action names stay available.
  - **Clipped targets:** An optional `AppCallbacks.scroll_into_view(ctx, node) bool` may change app-owned scroll state for a fully clipped target. On true, the session re-layouts once without advancing the clock, re-resolves the original query, checks the same ID and repeats capability, occlusion, disabled and policy checks. A still-clipped node returns `target_clipped`.
  - **Batch boundaries (`AppCallbacks.on_batch_begin` / `on_batch_end`):** Optional callbacks receiving `BatchBegin` (`step_count`, `source`) before step 0 and `BatchEnd` (`step_count`, `steps_executed`, `ok`, `failed_step`, `error_code`, `source`) after any non-empty batched `{"op":"act","steps":[...]}` request, strictly before response / `include_snapshot` serialization (`error_code` may borrow a consumer `ActionResult.err` slice and is valid only during the callback). Always 1:1 paired via `defer` even on mid-batch errors, policy refusals, writer failures, or truncated semantic trees; omitted for single-step `act` and empty `steps: []`. Batches are not transactional: Kiln stops at the first failing step and does not undo earlier steps. Hosts that want all-or-nothing batches roll back in `on_batch_end` when `ok == false`.
  - **Live-clock sync (`AgentSession.syncClock` / `AppCallbacks.now_secs` / `timeSecs` / `timeMs` / `seekTimeMs`):** Live interactive hosts can either supply `AppCallbacks.now_secs` (auto-queried before stepping frames) or push elapsed monotonic seconds via `session.syncClock(time_secs)` so normal agent stepping (`stepOne`, `act`, `seek(frames/settle)`, `resize`, `export_frame` without `time_ms`) does not rewind `app.update`'s `time_secs` to `0.0`. Because multi-tick agent commands advance `VirtualClock` by `dt` per tick, live hosts should pass `@max(elapsed_secs, session.timeSecs())` (or `session.timeSecs()`) to their own `update()` loop after `pollOnce()`. Non-finite, negative, or backward timestamps are ignored, huge values clamp to `MAX_LIVE_TIME_SECS` (`1e12`), explicit `seek(time_ms)` / `AgentSession.seekTimeMs()` clears the live offset for the target timestamp (persisting across an immediate `snapshot` until the next live step or `syncClock`), `export_frame(time_ms)` temporarily renders at the requested timestamp and restores both `clock.frame_index` and `time_offset_secs` via `restoreExportState()`, and leaving both unused preserves bit-identical headless `VirtualClock` timing.
  - **Viewport input provenance (`BackendHooks.route_viewport_input`):** Includes a trailing `source: host.types.InputSource` parameter so `AgentSession` propagates `.agent` through `Renderer.routeViewportInputCheckedWithSource()` into `ViewportInput.source`.

### NDJSON Wire Contract (`src/headless/driver.zig`)

- **`kiln.headless` (`src/headless/driver.zig`):** `HeadlessDriver` exposes both direct Zig methods and a line-delimited JSON stdio loop (`runStdioLoop()` / `handleCommandJson()`, default max line length 1 MiB, configurable up to 16 MiB via `processNdjsonStreamLimited()`). Unknown NDJSON fields fail closed with `"unknown_field"`; `"probes"` is accepted as an alias for `"probe"` (supplying both returns `"duplicate_field"`). `AgentSession.setMaxTicksPerCommand()` enforces an aggregate tick budget per command (`"tick_budget_exceeded"`), and `setStrictDelivery(true)` fails closed on unhandled key/text events (`"events_unsupported"`) or unknown key names (`"unknown_key"`). `snapshot` exposes a `"capabilities"` object (`events`, `actions`, `capture`, `probe`, `scroll_into_view`, `explain`, `verify_paint`) and reuses a single masked RGBA readback when both `png` and `probe`/`probes` are requested. `FrameRecorder` surfaces frame-size mismatches via `skipped_size_mismatch` and optional `fail_on_size_mismatch`.

| Command | Request JSON | Response JSON |
| --- | --- | --- |
| `snapshot` | `{"op":"snapshot","png":"captures/f0.png","include_hidden":false,"probe":[[960,540]]}` | `{"ok":true,"frame":42,"time_ms":700.00,"viewport":{"w":1920,"h":1080,"dpr":1.00},"settled":true,"draws":6,"vram_bytes":1245184,"focus":"lens.aperture","png":"captures/f0.png","probes":[[12,11,10,255]],"nodes":[{"id":"lens.aperture","role":"slider","label":"Aperture","value":"f/1.4","bounds":[48.0,320.0,240.0,36.0],"visible_bounds":[48.0,320.0,240.0,36.0],"visible":true,"clipped":false,"occluded":false,"focused":true,"disabled":false,"actions":["click","adjust","drag"]}]}` (omits `"truncated"` unless `SemanticTree.truncated == true`, in which case semantic-only snapshots include `"truncated":true` while `png` or `probe` requests fail closed with `"semantic_tree_truncated"`). |
| `act` | Single-step `{"op":"act","action":"click","target":"export.render_4k"}` (`click`, `drag`, `wheel`, `key` with `"ctrl+shift+k"`/`mods`, `text`, `focus`, `adjust`, or custom `on_action`), hover `{"op":"act","target":"Canvas","move_to":[0.25,0.5]}`, OR batched `{"op":"act","steps":[...],"include_snapshot":true}` | `{"ok":true,"frame":43,"hit_pos":[1760.0,980.0],"steps_executed":2,"settled":false,"changes":[{"id":"...","value":"..."}],"snapshot":{...}}` (stops on first failing step with `failed_step` + partial `changes`; omits `"truncated"` unless `SemanticTree.truncated == true`). Targets resolve by `id` or `label` inside `visible_bounds` and enforce `node.actions` + optional `allow` policy gate. A step accepts one non-null `target` or `ref`. Keys are focus-routed and reject a named target. Targeted text requires `on_action`. Policy gates see the delivery mode, semantic payload and arguments, parsed key/modifiers, and pointer origin and deltas. Before a pointer gesture starts, its named target and the interactive nodes hit by its planned positions are checked against the current layout. Global semantic actions check both the focused node (if any) and the empty callback target. Structured errors: `targeted_key_unsupported`, `missing_target`, `target_not_found`, `target_ambiguous`, `target_clipped`, `target_occluded`, `target_disabled`, `pointer_busy`, `action_not_supported`, `action_not_handled`, `action_refused`, `semantic_tree_truncated`, `missing_key`, `missing_text`, `unknown_action`. |
| `seek` | `{"op":"seek","frames":30}` or `{"op":"seek","time_ms":2500.0}` or `{"op":"seek","settle":true,"max_frames":180}` | `{"ok":true,"frame":73,"time_ms":1216.67,"settled":true,"steps_taken":14}` (`frames` capped at `3600`, `max_frames` capped at `600`; includes `"truncated":true` only when `SemanticTree.truncated == true`). |
| `resize` | `{"op":"resize","width":3840,"height":2160,"dpr":2.0}` | `{"ok":true,"viewport":{"w":3840,"h":2160,"dpr":2.00}}` (includes `"truncated":true` only when `SemanticTree.truncated == true`). |
| `export_frame` | `{"op":"export_frame","width":3840,"height":2160,"time_ms":1000.0,"png":"captures/4k.png"}` | `{"ok":true,"frame":61,"png":"captures/4k.png","render_ms":18.40}` (at 60 Hz, calls the app update and renders frame 60, then reports the post-step clock index 61. Restores the prior viewport and clock after capture. App-owned update effects persist. Fails closed with `"semantic_tree_truncated"` after restoring viewport/clock if `SemanticTree.truncated == true`). |
| `query` | `{"op":"query","role":"button","text":"Save","id_prefix":"nav.","visible":true,"limit":20}` | `{"ok":true,"frame":61,"count":1,"nodes":[...]}` (read-only: observes via `renderCurrent` without stepping; `include_hidden` or explicit `"visible":false` includes clipped public nodes while keeping `.privacy == .hidden` nodes omitted and `.secret` values redacted; includes `"truncated":true` when `SemanticTree.truncated == true`). |
| `wait` | `{"op":"wait","until":"settled","max_frames":180}` (or `exists` / `gone` / `visible` / `value` with `target`) | `{"ok":true,"frame":65,"time_ms":1083.33,"settled":true,"steps_taken":4}` (honors `AppCallbacks.is_quiescent` and tick budgets; omitted `max_frames` clamps to the active live tick budget; fails closed with `"semantic_tree_truncated"` for `until:"gone"` when truncated, or `"wait_timeout"` when the condition remains false; includes `"truncated":true` when truncated). |
| `assert` | `{"op":"assert","target":"Save","exists":true,"role":"button","visible":true}` | `{"ok":true,"frame":65}` or `{"ok":false,"error":"assertion_failed","mismatches":["focused"]}` (read-only without stepping; fails closed with `"semantic_tree_truncated"` when truncated and the target is not found, and includes `"truncated":true` on found results when truncated). |
| `explain` | `{"op":"explain","x":120,"y":64}` | `{"ok":true,"x":120,"y":64,"explain":{"x":120.0,"y":64.0,"redacted":false,"hits":[...]}}` (pixel-to-paint-stack inspection via `BackendHooks.explain_pixel`; returns `"explain_unsupported"` on CPU-only backends and fails closed with `"semantic_tree_truncated"` when truncated). |
| `verify_paint` | `{"op":"verify_paint","min_contrast":3.0,"min_body_contrast":4.5,"max_clipped":0.1}` | `{"ok":true,"paint":{"ok":true,"checked_nodes":12,"unknown_backgrounds":0,"violations":[]}}` (Paint-Contract Gate via `BackendHooks.verify_paint_with_options` or legacy `BackendHooks.verify_paint`; optional `min_contrast`/`min_body_contrast` in `1..21` and `max_clipped` in `0..1`; returns `"verify_paint_unsupported"` on CPU-only backends, `"verify_paint_options_unsupported"` if thresholds are passed to a legacy hook, and `"invalid_paint_param"` for out-of-range values). |

**Executable traces (`kiln.headless.trace`, `tools/trace_inspect.zig`) & Accessibility (`kiln_agent.a11y`):**
- `FrameObservation` on `BackendHooks.on_frame_observed` distinguishes `sim_index`, `session_cursor`, `present_ordinal`, and `record_ordinal`.
- `TraceRecorder` / `replayTrace` / `shrinkTrace` record versioned `KTR1` privacy-aware NDJSON traces (`TraceRecorder.attach()` composes with any existing `on_frame_observed` hook and `TraceRecorder.handleCommandJson()` records + dispatches in one call), replay them deterministically on CPU or GPU with golden PNG tolerance diffs (`ReplayOptions.max_channel_delta` / `pixel_tolerance`, default `0` bit-exact; `1` for cross-GPU 1-LSB rounding) and first-divergence/batch-break reporting, and ddmin-shrink failing traces. `zig build trace-inspect` builds the standalone `kiln-trace-inspect` CLI (`--summary`, `--diff`, `--max-channel-delta`, `--json`).
- `SemanticTree` adds optional `parent_id` (derived from Clay hierarchy + floating attach targets + owning viewports), `value_min`/`value_max`/`value_now`, `checked`, and `selected` (omitted when null or `.privacy == .secret`). `kiln_agent.a11y` projects `SemanticTree` into stable-ID accessibility trees with diff events and link-free AT-SPI2 / NSAccessibility / UIA bridges without Kiln owning focus.

`snapshot` with `png` and `export_frame` need a GPU-backed session: `HeadlessDriver`, or a live host that supplies `BackendHooks.capture_png`. Semantics-only backends such as `CpuDriver` answer `{"ok":false,"error":"capture_unsupported"}`. Pixel `probe` values come back only when the backend supplies `BackendHooks.probe_pixel`. Live hosts using `LiveCaptureFbo` can wire `BackendHooks.verify_paint_with_options` directly via `LiveCaptureFbo.verifyPaintWithOptions()` (or call `kiln_agent.live_host.maskCapturePixels()` for custom readbacks), sharing the same group-aware fail-closed privacy masking as `HeadlessDriver`. MCP `kiln_snapshot` and `kiln_export_frame` also support `"inline_image":true` when `ServerConfig.capture_dir` is configured, appending a base64 `image/png` content block read through the same safe relative-path jail (and custom tools can attach trusted PNG bytes or jailed capture paths via `CustomTool.rich_handler` / `CustomToolOutput`, checking exact line budgets with `canFitInlinePng` / `tryAttachPngBytes`, while `ServerConfig.capabilities` can hide unsupported GPU built-ins from `tools/list`). `CpuDriver` runs `GpuViewport.describe()` with matching scissor/modal semantics and exposes `drag`, `wheel`, `focus`, `hover`, and `lastCommands()`.

### Output Path Confinement

All `png` paths accepted by `snapshot` and `export_frame` are confined to `SessionConfig.output_dir` (default `null` = current working directory, opened and pinned as an OS directory descriptor at `HeadlessDriver.init()` via `pinOutputDir()` with `follow_symlinks = false` so subsequent `chdir` calls cannot relocate the jail).

`validateSafeRelativePath()` and `writeBytesAtomicInDir()` reject empty or >512-byte paths, absolute paths, `.` / `..` / empty segments, backslashes, `:` drive prefixes, NUL bytes, and intermediate directory symlinks with `error.UnsafeOutputPath` (`{"ok":false,"error":"UnsafeOutputPath"}`). Valid writes create an exclusive sibling temp file and atomically rename it into place, replacing any existing file at that relative path — point `SessionConfig.output_dir` at a dedicated capture directory (such as `"captures"` or a temporary folder) rather than a project root containing source assets.

### Static Analysis, Model Tests, and Benchmarks

- **`kiln-lint` (`tools/lint.zig`, `zig build lint`):** Checks production code in `src/`, skipping `test` blocks. A `// kiln-lint: allow(<rule>)` comment on the same or preceding line exempts one use.

  | Rule | Rejects |
  | --- | --- |
  | `max-fn-lines`, `max-fn-branches`, `max-fn-nesting` | Functions over 75 lines, 15 branches, or 4 control-flow nesting levels |
  | `no-bare-union` | Unions that are neither `extern`, `packed`, nor discriminated |
  | `no-debug-print` | `std.debug.print` |
  | `no-threadlocal` | Zig `threadlocal` |
  | `no-android-tls-std` | `std.Io.Threaded` and `getCurrentId`, which use native ELF TLS, in Android-reachable files: `src/{layout,gfx,text,behaviors,json}/`, `src/host/host.zig`, and `src/{root,core,motion,loop,tmp_name}.zig` |
  | `no-gl-get-error-hot` | `glGetError` in `src/gfx/{renderer,textures,pass,viewport}.zig` |

- **Protocol model test (`test/tear/`):** `zig build tear-host` installs `kiln-tear-host`, a CPU-only `AgentSession` host with a synthetic clock and PNG sink. `tear test test/tear/session.tear.ts` drives it with seeded command sequences and checks privacy redaction, policy refusals, modal occlusion, batch-hook pairing, clock monotonicity, and state restoration after `export_frame`.
- **Benchmarks (`tools/bench.zig`):** `zig build bench` runs every suite, or one of `readback`, `eac`, `png`, `ui`, and `ext`. `--strobe-metrics` also writes exact draw-call, PNG-size, and EAC counters to stdout as `strobe:metric <name>=<value>` lines. `zig build bench-bin` installs `kiln-bench` without running it. `strobe.json` and `perf/kiln.bench.ts` use that binary to compare builds with [strobe](https://github.com/anomalyco/strobe).

---

## 7. Performance Guidelines & Design Trade-offs

Practical rules for keeping Kiln consumers on the fast path, plus the intentional trade-offs baked into the engine.

### Staying on the Fast Path

1. **Use retained replay whenever layout hasn't changed (`replayStable` / `replayPatched`):**
   - Full Clay layout + VBO rebuild on a 1,200-command screen costs ~`120–175 µs` across Apple M4 Pro and x86 laptops. When geometry is unchanged, gate on `renderer.retainedFrameValid()` and call `replayStable()` (~`3–6 µs` CPU, zero VBO writes), or update active selection/hover/progress bars in place with `findRectSlot(elem_id)` + `patchRectColor()` / `patchRectFillFraction()` / `patchInstanceColor()` + `replayPatched()` (zero layout, ring-rotated dirty-range / orphan VBO upload).
   - Avoid mutating `Renderer.textures` (uploading, removing, or evicting) during frames you expect to replay: any `TextureCache` mutation increments `revision_counter` and invalidates retained replay for frames with built-in images or `draw`-bearing `CustomPass` elements. Call `renderer.invalidateRetained()` (or `renderer.resize(...)`) whenever external state or framebuffer dimensions invalidate the retained draw list.
2. **Use `.keyed` retention on `GpuViewport` when offscreen scenes aren't animating every frame:**
   - `.dynamic` re-runs `prepare()` every frame and disables retained replay (`hasDynamicContent() == true`). Use `.retention = .{ .keyed = state_hash }` returning `.texture` so Kiln caches the resolved texture and skips offscreen passes during idle/UI-only edits.
3. **Prefer `CustomPass` over `AppCustomDraw` for repeated custom widgets:**
   - `AppCustomDraw` costs one draw call and one full GL state restore per element. `CustomPass` merges every non-overlapping element sharing the same `*const CustomPass` into a single instanced `PassRun` on Kiln's frame VBO.
   - Keep `CustomPass.retention = .retained` unless the shader depends on per-frame uniforms outside the queued instance data.
4. **Work with the 4-lane batch order (`rects → images → custom pass → text`):**
   - Non-overlapping elements across those four lanes merge into a single batch. Only overlapping primitives that invert lane order (e.g., an SDF rect drawn *over* earlier text or an earlier `CustomPass` instance), scissor changes, or non-batched elements (`alpha_hole`, `gpu_viewport`, `app_custom`) split a batch.
   - Prefer `TextureCache.uploadRgbaSubRect()` over CPU-side cropping buffers, and keep distinct textures per image batch within `IMAGE_TEXTURE_SLOTS` (8) when minimizing draw calls matters.
5. **Subset large display fonts at bake time (`FontBakeEntry.subset` / `subset_sizes`):**
   - Full 329-glyph faces at 48–64 px eat atlas height quickly. Bake full coverage at UI body sizes and restrict large display/counter sizes to the glyphs actually rendered (e.g., digits and punctuation).
6. **Pick the right headless capture path:**
   - For video/encoder pipelines, use `ReadbackRing` with `PixelFormat.nv12` or `p010` + `pushTextureAndMap()` (GPU-packed planar layout cuts PBO readback bandwidth by 62.5–81.3% with zero CPU conversion).
   - For sequential PNG frame dumps, reuse `PngStreamEncoder` across frames rather than calling one-shot `writePng()` so unchanged 16-row bands skip filtering, Huffman coding, and CRC-32.
7. **Build release binaries with `-Doptimize=ReleaseFast` (and `strip` for distribution):**
   - `build.zig` automatically switches Clay C to `-O3` under `ReleaseFast`. On freestanding `wasm32`, import only `kiln-core` so libc and Clay stay out of the module.

### Intentional Architectural Trade-offs

- **Analytic SDF rects vs. CPU triangle tessellation:** Kiln evaluates rounded corners, borders, glow, and IGN dithering per fragment instead of tessellating tens of thousands of triangles on the CPU every frame. This keeps CPU rebuilds tiny, eliminates per-frame index/vertex churn, enables `~3–6 µs` dirty-patch replay, and produces crisp resolution-independent corners with zero dark-gradient banding — at the cost of slightly higher fragment ALU on full-screen overdraw layers. On fill-rate-constrained 4K or mobile/TV GPUs, avoid stacking redundant full-screen translucent rects.
- **Pre-baked `KLA1` Latin atlases vs. runtime text shaping:** `kiln-bake-atlas` pre-rasterizes 329 ASCII + Latin-1/Extended-A glyphs + ASCII kerning tables into EAC-R11 + LZ4 at build time, removing FreeType/HarfBuzz/`stb_truetype` from target binaries and runtime hot paths. That keeps full stripped binaries around `~0.95 MB` (including embedded fonts), with the explicit trade-off that Kiln does not perform runtime HarfBuzz shaping for complex scripts (CJK, Arabic/RTL, Indic ligatures).
- **Explicit consumer-owned shaders for app-specific materials:** Kiln keeps its core `SdfInstance` compact (88 B) and general-purpose rather than adding domain-specific ubershader branches. Consumer materials should compose `SD_ROUNDED_BOX_GLSL` and `DITHER_GLSL` inside a consumer-owned `CustomPass`.

### Scope, Boundary & Explicit Non-Goals

Kiln is a **deterministic, bare-metal, agent-verifiable GPU UI micro-engine** for high-craft native apps and embedded interfaces.

- **Apps own domain state, focus ownership, and visual styling:** Kiln provides Clay layout, `KLA1` text, instanced GPU compositing (`CustomPass` / `GpuViewport`), deterministic capture, geometry-backed semantic observation (`SemanticTree`), and thin input plumbing. Consumers own their state machines, domain focus models (spatial D-pad graphs, Tab rings, studio selection), and widget appearance.
- **Target purity & opt-in layering:** `kiln-core` stays 100% libc-free, OS-free, and thread-free (`wasm32-freestanding` with zero imports). Core native `kiln` (layout, text atlas, renderer, semantics) stays free of Zig `threadlocal`s (Android API 28 `-shared -z defs` clean). Host/IPC/desktop-specific capabilities live behind opt-in boundaries so unused layers cost zero bytes and zero syscalls.
- **Explicit non-goals:** Kiln does **not** ship a styled/themed widget library (`Button`/`DatePicker`/`DataGrid` + design tokens), a CSS/DOM cascade, a retained OOP or reactive VDOM/Signals widget tree, a runtime complex-script text shaper (HarfBuzz/ICU), or a CLI project scaffolder.
