# Kiln Architecture & v0.1 Extraction Plan

**Kiln** is a standalone **Zig (0.14.1) + Clay (v0.14) + Instanced GLES3/OpenGL micro-engine** extracted from the native GPU UI stack battle-tested in Velvet (`media-engine/client-tv/engine`, read-only reference) and co-designed with **Dolly** (`/home/elden/.t3/projects/dolly`) under the Rule of Two.

> **Rule of Two boundary:** Velvet is reference-only until Kiln v0.1 proves itself on Dolly via a local `build.zig.zon` path dependency. Do not modify Velvet during v0.1.

---

## 1. Extraction Inventory (Velvet `client-tv/engine` → Kiln)

Audited `/home/elden/.t3/projects/media-engine/client-tv/engine` (45.7k LOC total). Pure engine infrastructure is ~6.3k LOC (~14%); the remaining ~39.4k LOC is Velvet domain state, TV screens, webOS Wasm ABI, and media fixtures.

### 1.1 Extract to Kiln Core

| Velvet source (read-only ref) | LOC | Kiln target module | Extraction & generalization notes |
| --- | ---: | --- | --- |
| `deps/clay.h` | C hdr | `deps/clay.h` | Preserve all 5 Velvet patches: (1) `scrollContainerDatas` cap `10 -> 64`, (2) blank-line OOB guard (`lineLengthChars > 0`), (3) `rootScissorOpened` balanced `SCISSOR_START/END`, (4) explicit `childOffset` independent of scroll-record lookup, (5) always emit `SCISSOR_START` even offscreen. |
| `deps/c_impl.c` | 73 | `deps/clay_impl.c` | Rename `velvet_clay_*` → `kiln_clay_*`. Keep flat C `MeasureText` trampoline (32-bit ARM softfp ABI safety), `kiln_clay_release_context` (detach global before arena free), and `kiln_clay_element_count`. Always compile with `-DCLAY_DISABLE_SIMD`. |
| `src/ui/clay_c.zig` | 59 | `src/layout/clay.zig` | Wrap Clay init/deinit, per-frame scratch arena, error logging, and ergonomic element builders. Remove hardcoded `1920x1080` virtual dimensions in favor of dynamic `(logical_w, logical_h, dpr)`. |
| `src/ui/custom.zig` (pattern only) | 226 | `src/layout/custom.zig` | Extract the tagged-union `CustomElement` arena pattern (mandatory Zig 0.14.1 `ReleaseFast` guardrail against bare-union miscompilation). Kiln ships only core variants (`sdf_rect`, `scrim`, `alpha_hole`, `gpu_viewport`, `app_custom`); Velvet's 13 TV widgets stay in Velvet. |
| `src/ui/frame_format.zig` | 92 | `src/layout/format.zig` | Verbatim extraction. Comptime-parsed zero-bloat label formatter into frame arena. |
| `src/ui/ui.zig` (`fitText`, `clampLines`) + `src/render/render.zig` (`wrapWords`) | ~160 | `src/text/wrap.zig` | Extract linear-time `wrapWords` (using `LineMeasure.extend`), `fitText`, and `clampLines` out of Velvet UI/renderer into reusable CPU-only text layout utilities. |
| `src/render/gl.zig` | 3 | `src/gfx/gl.zig` | Expand to support GLES 3.0/3.2 (Linux EGL, Android) and desktop OpenGL 4.1 Core (macOS fallback if not using ANGLE) behind one symbol surface. |
| `src/render/shaders.zig` (core subset) | ~380 of 1,242 | `src/gfx/shaders.zig` | Extract `QUAD_VERT_SRC`, `DITHER_GLSL` (IGN + grain), `SDF_RECT_*`, `TEXT_*`, `SCRIM_FRAG_SRC`, `ProgramCache` (`glProgramBinary` disk cache keyed by `VENDOR\|RENDERER\|VERSION\|GLSL` + Wyhash + atomic `.tmp` rename + shared compiled quad VS). Add thin GLSL preamble helper (`#version 300 es` vs `#version 410 core` for macOS GL 4.1). |
| `src/render/render.zig` (core subset) | ~750 of 1,780 | `src/gfx/renderer.zig` | Extract unified instanced renderer: triple-buffered `frame_vbos` ring (orphan + `glMapBufferRange` unsynchronized + fallback), `glBindVertexBuffer` rebasing with GLES 3.0 / GL 4.1 fallback, overlap-aware SDF rect & text batching, balanced scissor stack, retained `replayStable()`, `glContextValid()` / `deinitEx(gl_valid)`, zero `glGetError()` in hot loops. Add `invalidateGlState()` and two-phase `gpu_viewport` hook execution. |
| `src/render/textures.zig` (core subset) | ~450 of 725 | `src/gfx/textures.zig` | Extract VRAM-byte-capped + slot-capped LRU `TextureCache`, `glTexStorage2D` immutable mip chains, overflow-safe `rgbaByteCount`/`etc2ByteCount`, one-shot compressed-format GL verification, zero per-upload `glGetError()`. Strip Velvet-specific `isClearlogoKey`, `isBackdropKey`, `analyzeLogo`, `generateFastCinemaGradient` → replace with per-upload `UploadOptions` (mipmaps, eviction class). |
| `src/eac_r11.zig`, `src/atlas_lz4.zig`, `src/bake_atlas.zig`, `src/render/text.zig`, `deps/stb_truetype*` | ~1,880 | `src/text/*` + `tools/bake_atlas.zig` | Upgrade `VLA5` → `KLA1` with a consumer-configurable font manifest (variable font count, bake sizes, optional codepoint subsetting, optical tracking rules) exposed as a `build.zig` helper `kiln.addBakeAtlasStep(...)`, plus optional `fonttools varLib.instancer` workflow. Keep post-upload CPU buffer free + on-demand re-inflate, background `preloadAtlas()`, quarter-pixel tracking encoding in `fontId`, and add automatic `eac_r11.decodeImage` → `GL_R8` fallback when a desktop GL context lacks `GL_COMPRESSED_R11_EAC`. |
| `src/core/motion.zig` (core subset) | ~240 of 393 | `src/motion.zig` | Extract `Spring` (120 Hz sub-stepped semi-implicit Euler), `SmoothFloat`, `SmoothRgb`, `Fade`, `Tween`, cubic easings. Drop Velvet's `AnimatedPalette` and `AnimatedDye`. |
| `src/platform/engine.zig` (pacing subset) | ~180 of 516 | `src/loop.zig` | Extract `FramePacer` / retained-frame cache invalidation (`moving` 60 Hz vs `low_rate` 4 Hz idle pulse, `1/60s` first-step motion cap on wakeup, `FrameTelemetry` p50/p95). |
| `src/core/json_cursor.zig` + `src/core/json_scan.zig` | 840 | `src/json/cursor.zig`, `src/json/scan.zig` | Inline `floatToIntClamped` from Velvet `types.zig` to make `kiln.json` 100% standalone zero-DOM, zero-steady-alloc with SIMD 16/32-byte ASCII string scanning. |
| `src/platform/sim.zig` (EGL + PNG subset) + `deps/stb_image_write*` | ~180 of 1,871 | `src/headless/*` | Extract `EglHeadless` (surfaceless Mesa + pbuffer fallback, arbitrary `W×H` offscreen FBO including `3840x2160` 4K, `stb_image_write` PNG readback) and generalize with deterministic Virtual Clock + Semantic `snapshot / act / seek` driver. |

### 1.2 Stay in Velvet (Do Not Extract)

- **Domain state & protocol:** `src/core/state.zig`, `src/core/types.zig`, `src/core/dye.zig`, `src/core/json_parse.zig`, `src/core/json_payloads.zig`, `src/core/pointer.zig`, `src/core/clock.zig` (TV airing/runtime formatters), `src/core/qr.zig`, all Velvet unit tests.
- **TV UI & custom shaders:** `src/ui/ui.zig`, `src/ui/theme.zig`, Velvet's 13 domain widgets (`AmbientBackdrop`, `MediaCard`, `ClearlogoImage`, `GlassPanel`, `RadialProgress`, `ScrubBar`, `NavIcon`, `BrandSwatch`, `CaptionSample`, blur FBO cache) and their GLSL shaders.
- **TV-specific hosts:** `src/platform/jni.zig`, `src/platform/sim_real_art.zig`, `src/android_main.zig`, `src/web/*`, `src/wasm_main.zig`, `src/gen_layout_main.zig`, `src/webos_bench.zig`.
- **Superseded:** `src/atlas_bitmap.zig` (replaced by `eac_r11.zig` chunked LZ4 stream).

### 1.3 Proposed Package Layout

```text
kiln/
├── build.zig                # Exports `kiln` module + `addBakeAtlasStep()` build helper
├── build.zig.zon            # Zero external Zig deps; local path dep ready for Dolly
├── ARCHITECTURE.md
├── deps/
│   ├── clay.h               # Patched Clay v0.14
│   ├── clay_impl.c          # Flat measure trampoline + context detach
│   ├── stb_truetype.h       # Host baker only (never linked into target runtime)
│   ├── stb_truetype_impl.c
│   ├── stb_image_write.h    # Headless capture only
│   └── stb_write_impl.c
├── tools/
│   └── bake_atlas.zig       # Manifest-driven KLA1 (EAC R11 + LZ4) host baker
├── src/
│   ├── root.zig             # Public package entrypoint
│   ├── layout/              # clay.zig, custom.zig, format.zig, semantics.zig
│   ├── gfx/                 # gl.zig, shaders.zig, renderer.zig, textures.zig, viewport.zig
│   ├── text/                # atlas.zig, eac_r11.zig, lz4.zig, wrap.zig
│   ├── json/                # cursor.zig, scan.zig
│   ├── host/                # host.zig (window/input interface), desktop backend, android adapter
│   ├── headless/            # egl.zig, clock.zig, driver.zig, png.zig
│   ├── motion.zig           # Spring, SmoothFloat, SmoothRgb, Fade, Tween
│   └── loop.zig             # Retained settled frames + 4 Hz idle pacing + telemetry
└── examples/
    └── demo_viewport.zig    # Minimal interactive + headless multi-pass viewport smoke test
```

---

## 2. Custom Multi-Pass GPU Viewport Hook API (`kiln.gfx.viewport`)

Designed specifically so **Dolly** can run its HDR `GL_RGBA16F` scene + depth-in-alpha + golden-angle spiral DoF + separable bloom + RGB subpixel passes cleanly inside any Clay layout region—both at 60 fps interactively and at 4K (`3840x2160`) headlessly—without breaking Kiln's batching, clipping, or tiled-GPU performance.

### Two-Phase Execution Model

1. **Phase 1 — `prepare()` (pre-pass, offscreen FBOs):**
   Runs *after* Clay layout resolves bounding boxes and *before* Kiln binds/clears `main_fbo`. Mirrors Velvet's Mali-proven rule: all offscreen multi-pass FBO work completes up front so the main framebuffer never incurs a mid-frame tile store/reload.
2. **Phase 2 — `composite()` or Texture Handoff (in paint order):**
   Runs at the exact Clay command index with Kiln's enclosing scissor clip active.
   - **Default (`resolved_texture`):** `prepare()` returns a resolved `GLuint` color texture; Kiln composites it into the Clay box with rounded-corner SDF clipping, optional Y-flip, and alpha blending so UI overlays/popovers layer cleanly on top.
   - **Escape hatch (`direct_draw`):** `composite()` draws directly into `main_fbo` inside the resolved physical `PixelRect` (useful if Dolly's final RGB subpixel shader wants exact 1:1 physical framebuffer coordinates with zero intermediate copy).

### Proposed Zig Interface

```zig
pub const LogicalRect = struct { x: f32, y: f32, w: f32, h: f32 };
pub const PixelRect = struct { x: i32, y: i32, w: i32, h: i32 }; // GL bottom-left origin

pub const ViewportContext = struct {
    /// Clay layout box in logical coordinates (top-left origin).
    logical: LogicalRect,
    /// Exact integer physical framebuffer rect (bottom-left GL origin, scaled by DPR).
    physical: PixelRect,
    /// Active Clay scissor intersection in physical GL pixels (null = unclipped).
    clip: ?PixelRect,
    /// Full framebuffer dimensions (e.g. 3840x2160 in 4K headless export).
    fb_width: i32,
    fb_height: i32,
    dpr: f32,
    /// Target FBO that Kiln is compositing into (0 for default window, offscreen FBO in headless).
    main_fbo: u32,
    /// Deterministic time & frame counters (virtual clock in headless, monotonic in desktop).
    time_secs: f64,
    dt_secs: f32,
    frame_index: u64,
    /// Increments on every EGL/GL context recreation so the consumer knows to rebuild FBOs/shaders.
    gl_generation: u32,
    headless: bool,
    /// Probed GPU capabilities (`ext_color_buffer_float`, `max_texture_size`, anisotropy, EAC/ETC2).
    caps: GlCaps,
    /// Shared `glProgramBinary` disk cache so custom viewport shaders share Kiln's cache.
    program_cache: *ProgramCache,
};

pub const ViewportInput = struct {
    kind: enum(u8) { pointer_move, pointer_down, pointer_up, wheel },
    /// Normalized [0..1, 0..1] top-left UV inside the viewport box.
    uv: [2]f32,
    /// Pixel delta for drag / wheel scroll.
    delta: [2]f32 = .{ 0, 0 },
    button: u8 = 0,
    modifiers: u8 = 0,
};

pub const CompositeResult = union(enum) {
    /// Kiln composites this resolved 2D texture into the Clay box (respects corner_radius & scissor).
    texture: struct {
        tex_id: u32,
        uv_flip_y: bool = true,
        premultiplied: bool = false,
        corner_radius: [4]f32 = .{ 0, 0, 0, 0 },
        opacity: f32 = 1.0,
    },
    /// Consumer will draw directly into `main_fbo` during the paint-order `composite` callback.
    direct_draw,
    /// Nothing to composite this frame (e.g. hidden/skipped).
    skip,
};

pub const ViewportHooks = struct {
    ctx: *anyopaque,
    /// Runs BEFORE Kiln clears main_fbo. Safe to bind arbitrary FBOs, depth buffers, RGBA16F targets.
    prepare: *const fn (ctx: *anyopaque, vp: ViewportContext) CompositeResult,
    /// Optional: called in exact Clay paint order only when `prepare` returned `.direct_draw`.
    composite: ?*const fn (ctx: *anyopaque, vp: ViewportContext) void = null,
    /// Optional: emit semantic child nodes (e.g. projected 2D bounds of 3D camera/rig targets)
    /// into the headless agent snapshot.
    describe: ?*const fn (ctx: *anyopaque, vp: ViewportContext, out: *SemanticWriter) void = null,
    /// Optional: viewport-local pointer/scroll/drag input with normalized [0..1, 0..1] UVs.
    on_input: ?*const fn (ctx: *anyopaque, input: ViewportInput) bool = null,
    /// Optional: called before EGL teardown or context loss so consumer frees FBOs/VAOs cleanly.
    teardown: ?*const fn (ctx: *anyopaque, gl_valid: bool) void = null,
};

pub const GpuViewport = struct {
    id: u32,
    hooks: ViewportHooks,
    /// `.dynamic` bypasses retained-frame skip; `.keyed` allows Kiln to replay retained frames
    /// until `content_key` changes (ideal for static preview edits at 4 Hz idle).
    retention: union(enum) { dynamic, keyed: u64 } = .dynamic,
};
```

### Hard GL State Isolation Guarantee
After every `prepare()` and `composite()` invocation, Kiln unconditionally:
1. Rebinds `main_fbo` and restores `glViewport(0, 0, fb_w, fb_h)`.
2. Restores Kiln's baseline 2D state (`GL_DEPTH_TEST` off, `GL_CULL_FACE` off, `GL_BLEND` + `glBlendFuncSeparate`, active scissor).
3. Calls `renderer.invalidateGlState()`, clearing cached `bound_program`, `bound_vao`, `bound_tex`, `active_unit`, and `scissor_rect` so consumer FBO/shader passes can never corrupt subsequent Clay UI draws.

---

## 3. Headless Virtual-Clock & Semantic `snapshot / act / seek` Contract (`kiln.headless`)

Addresses the `<canvas>`/GL agent observability gap identified in `crumb-coding/projects/agent-headless-loop-catalog.md`, combining `velvet-sim`'s pixel-exact EGL capture with `anomalyco/rune` + `vercel-labs/tui`-style semantic inspection and deterministic time.

### 3.1 Deterministic Virtual Clock
- **Exact rational frame stepping:** `fps_num / fps_den` (e.g. `60/1`, `24000/1001`) tracks `frame_index: u64` and `time_ns: u64` without floating-point accumulation drift—critical for Dolly's frame-by-frame 4K video export.
- **Seeded determinism:** Fixed RNG seed and deterministic wall clock passed to the app; identical input scripts produce byte-identical frames and PNGs.
- **Settling:** `seek({ settle: true, max_frames: 180 })` steps frames until `FramePacer` reports `moving == false`, returning exact frames elapsed and whether it converged.

### 3.2 Semantic Element Tree (Closing the GL Blind Spot)
During Clay layout, apps attach zero-heap-alloc metadata in Kiln's frame arena:

```zig
kiln.semantics.annotate(frame, clay_id, .{
    .id = "lens.aperture",       // stable hierarchical agent locator
    .role = .slider,             // button | slider | toggle | input | tab | list_item | viewport | text | dialog
    .label = "Aperture",
    .value = "f/1.4",
    .focused = is_focused,
    .disabled = false,
    .actions = .{ .click = true, .adjust = true, .drag = true },
});
```

After `Clay_EndLayout()`, Kiln walks annotations, resolves each element's **actual post-layout `Clay_BoundingBox`** via `Clay_GetElementData`, intersects with active clip rects to compute `visible` / `clipped`, and invokes `ViewportHooks.describe` so 3D viewports (like Dolly's stage) can expose projected 2D screen rects of 3D subjects/handles alongside UI controls.

### 3.3 Agent Wire Contract (NDJSON over stdio + Zig Library API)

One compact request/response protocol usable both from a Zig test harness and from any AI agent / thin MCP relay:

| Command | Request JSON | Response JSON |
| --- | --- | --- |
| `snapshot` | `{"op":"snapshot","png":"/tmp/f0.png","include_hidden":false,"probe":[[960,540]]}` | `{"ok":true,"frame":42,"time_ms":700.0,"viewport":{"w":1920,"h":1080,"dpr":1.0},"settled":true,"draws":6,"vram_bytes":1245184,"focus":"lens.aperture","png":"/tmp/f0.png","probes":[[12,11,10,255]],"nodes":[{"id":"lens.aperture","role":"slider","label":"Aperture","value":"f/1.4","bounds":[48,320,240,36],"visible":true,"clipped":false,"focused":true,"actions":["click","adjust","drag"]}]}` |
| `act` | `{"op":"act","action":"click","target":"export.render_4k"}` or `{"op":"act","action":"drag","target":"stage.viewport","from":[0.5,0.5],"dx":120,"dy":-40,"steps":10}` or `{"op":"act","action":"key","key":"Space","mods":[]}` | `{"ok":true,"frame":43,"hit_pos":[1760,980],"settled":false}` (returns structured error `target_not_found`, `target_clipped`, or `target_disabled` instead of silent misclicks) |
| `seek` | `{"op":"seek","frames":30}` or `{"op":"seek","time_ms":2500.0}` or `{"op":"seek","settle":true,"max_frames":180}` | `{"ok":true,"frame":73,"time_ms":1216.67,"settled":true,"steps_taken":14}` |
| `resize` | `{"op":"resize","width":3840,"height":2160,"dpr":2.0}` | `{"ok":true,"viewport":{"w":3840,"h":2160,"dpr":2.0}}` |
| `export_frame` | `{"op":"export_frame","width":3840,"height":2160,"time_ms":1000.0,"png":"/tmp/4k.png"}` | `{"ok":true,"frame":60,"png":"/tmp/4k.png","render_ms":18.4}` (renders at target resolution without disturbing interactive window size) |

---

## 4. v0.1 Milestone Plan

| Milestone | Scope | Verification gate |
| --- | --- | --- |
| **M0 — Repo & Package Skeleton** | `build.zig`, `build.zig.zon`, patched `deps/clay.h` + `clay_impl.c` (`-DCLAY_DISABLE_SIMD`), `kiln.json`, `kiln.motion`, `kiln.layout` (`format`, `custom`, `semantics`). | `zig build test` passes on host (JSON cursor/scanner, springs, label format, Clay lifecycle/detach). |
| **M1 — Manifest Font Baker & `KLA1` Atlas** | Parameterized `tools/bake_atlas.zig` (`GL_COMPRESSED_R11_EAC` + LZ4 + Wyhash + `addBakeAtlasStep()`), `src/text/*` (metrics, kerning, `wrapWords`, `GL_R8` fallback). | Host bake round-trip (zero leaks, RMSE ≤ 3.5), CPU text metric/wrap tests pass. |
| **M2 — Instanced Renderer + GPU Viewport Hook** | `src/gfx/*` (`ProgramCache`, instanced SDF rects, batched text, VRAM-capped `TextureCache`, two-phase `GpuViewport` with GL state isolation) + `src/loop.zig` (retained settled frames + 4 Hz idle pacing). | Headless EGL smoke test renders Clay UI + custom multi-pass `GL_RGBA16F` FBO viewport + rounded-corner composite + overlay text. |
| **M3 — Headless Virtual Clock & Semantic Driver** | `src/headless/*`: `EglHeadless` (1080p & 4K), rational virtual clock, NDJSON `snapshot / act / seek / export_frame` runner, PNG capture & pixel probes. | Automated script drives demo app via `act` + `seek`, asserts semantic bounds/values & pixel probes at both 1080p and 4K. |
| **M4 — Desktop Window Host & Dolly Co-Integration** | Interactive desktop window host (backend per BREAD's decision), input routing, HiDPI scaling, live resize; Dolly consumes Kiln via local `build.zig.zon` path dependency. | Interactive 60 fps demo + Dolly builds against local Kiln and renders its first multi-pass viewport interactively and headlessly. |
