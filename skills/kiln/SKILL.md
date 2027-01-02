---
name: kiln
description: Build native GPU UIs, embedded/wasm cores, and agent-verifiable interfaces with the Kiln Zig micro-engine (`kiln`, `kiln-core`, `kiln-behaviors`, `kiln-agent`). Use when integrating Kiln into a Zig app, authoring Clay layouts, baking KLA1/KLA2 font and SVG SDF icon atlases, using Addressable Frame clips/groups/explain/paint contracts, retained replay, CustomPass or GpuViewport shaders, SemanticTree annotations, CpuDriver or HeadlessDriver tests, KTR1 executable traces, LiveHost/MCP attachment, or opt-in OS accessibility projection.
---

# Kiln Consumer Guide

Kiln is a bare-metal **Zig `0.17.1` + patched Clay v0.14 + instanced GLES 3.x / OpenGL 4.1 Core** UI micro-engine with deterministic pure-CPU and headless GPU verification.

## 1. Choose Only the Modules You Need

Kiln splits into four modules in `build.zig` so unused layers cost **zero bytes and zero syscalls**:

| Module | Link / Target | What it provides |
| --- | --- | --- |
| `kiln-core` | Freestanding (`wasm32`, no libc, no OS, no threads) | `json.{cursor,scan}`, `motion` (`Spring`, `SmoothFloat`, `SmoothRgb`, `Tween`), `loop` (`FramePacer`), `layout.format`, `headless.clock` (`VirtualClock`), `text.{lz4,eac_r11}` |
| `kiln-behaviors` | Freestanding (`wasm32`, no libc, no rendering) | Pure interaction state machines: `TextEdit`, `SliderState`, `ScrollState`, `ListNav`, `TabFocusOrder` |
| `kiln` | Native (`link_libc = true`) | Re-exports `kiln-core`, plus `layout.{clay,custom,semantics}`, `gfx.{gl,shaders,textures,viewport,frame_tables,renderer,pass}`, `text.{atlas,wrap}`, `host.{types,sdl3}`, `headless.{egl,readback,png,session,cpu_driver,driver,paint_contract,trace}`, `pool` |
| `kiln-agent` | Host / Desktop (`link_libc = true`) | `socket` (`LiveSocketServer`, `Waker`, `discoverSocket`, `listSockets`, `sendLine`), `mcp` (`McpServer`), `live_host` (`LiveHost`, `LiveCaptureFbo`, `AppNapGuard`), `a11y` (`A11yTree` + AT-SPI2 / NSAccessibility / UIA bridges) |

**Stability:** `kiln`, `kiln-core`, and `kiln-behaviors` are semver-stable from `v1.0.0`; `kiln-agent` is semver-stable from `v1.2.0`. `layout.clay`, `gfx.gl`, and `host.sdl3` are thin upstream bindings outside the semver promise. Minor `v1.x` releases may append variants to `kiln.host.types.Event` and `kiln.layout.semantics.Role` — always include an `else => {}` prong when switching on either. See the README's "Stability & versioning" section.

Apps own **domain state, focus ownership, and visual styling**. Never expect Kiln to own a global focus manager or themed widget kit.

## 2. Build Wiring (`build.zig`)

```zig
const kiln_build = @import("kiln");
const kiln_dep = b.dependency("kiln", .{ .target = target, .optimize = optimize });

exe.root_module.addImport("kiln", kiln_dep.module("kiln"));
exe.root_module.addImport("kiln-behaviors", kiln_dep.module("kiln-behaviors")); // optional
exe.root_module.addImport("kiln-agent", kiln_dep.module("kiln-agent"));         // optional
kiln_build.linkDesktop(exe, target); // or linkHeadless(exe, target)

const atlas = kiln_build.addBakeAtlasStep(b, kiln_dep.artifact("kiln-bake-atlas"), .{
    .output_name = "app_atlas.bin",
    .fonts = &.{
        .{ .path = b.path("assets/Regular.ttf"), .sizes = "14,16,20,28", .scales = "1,2" },
        .{ .path = b.path("assets/Mono.ttf"), .sizes = "14,16" },
        .{
            .path = b.path("assets/Mono.ttf"),
            .sizes = "48",
            .subset = "0123456789:.-",
        },
    },
    // Optional KLA2 features (.format = .auto promotes automatically; forcing .kla1 with icons/SDF fails):
    // .icons = &.{ .{ .name = "play", .path_d = "M6 3 21 12 6 21Z", .viewbox_w = 24, .viewbox_h = 24 } },
});
exe.root_module.addAnonymousImport("app_atlas", .{ .root_source_file = atlas });
```

- **Font baking & direct atlas init:** Bake trusted fonts only (`stb_truetype` runs at build time on the host). `FontBakeEntry.scales` and `extra_codepoints` work in KLA1; `sdf_sizes`, `BakeAtlasOptions.icons`, or wide glyph metrics promote to KLA2 automatically. When calling `TextAtlas.init` directly (outside `CpuDriver`), keep the source blob alive for the atlas's lifetime and pass comptime-known `.{ .upload = false }` for CPU metrics-only use (default uploads to GL).

## 3. Clay Layout, Lifetimes & Semantics

- **Per-frame arena vs. retained lifetimes:** Allocate dynamic `clay.text` strings and per-frame `CustomElement` / `Image` payloads from `LayoutContext`'s arena (`l.fmt(...)` — `{s}`, `{d}` ints only, `{d:.1}`/`{d:.2}` typed `f32`/`f64`, max 6 args; `l.dupeStr(...)`; `l.allocCustom(...)`; `l.frameAllocator()`). It resets on `beginLayout()`. Keep `CustomPass` structs and their callback `ctx` alive across retained replay, `ViewportHooks.teardown` contexts alive through `Renderer.deinitEx()`, and per-element `CustomPassRef.data` alive through `render()`. Use `CustomElement`'s constructors (`sdfRect`, `scrim`, `alphaHole`, `gpuViewport`, `appCustom`, `customPass`).
- Pair every `clay.openElement(...)` with `clay.closeElement()`, and pass `clay.id("stable.name")` (or `clay.idIndexed("row", index)`) to interactive, grouped, or annotated elements.
- Annotate interactive/inspectable elements inside the open element with `sem.annotate(elem_id, .{ ... })` (`sem.annotate` copies its strings into `SemanticTree`'s own arena):
  - Set `actions` (`.click`, `.adjust`, `.drag`, `.focus`, `.text`) so `AgentSession` enforces capability checks (`wheel` works on any visible, unoccluded, non-disabled target without a flag).
  - Set `.modal = true` on modal overlays/dialogs so covered background nodes get `occluded = true`.
  - **Privacy:** `.secret` redacts `value` and omits `value_min`/`value_max`/`value_now`/`checked`/`selected`/`meta_json`, **but keeps `id` and `label` verbatim**—never put sensitive text in `id` or `label`. `.hidden` is always omitted from snapshots (even with `include_hidden: true`, which only reveals clipped nodes). Masked PNGs and probes hatch `.secret` regions and fill `.hidden` regions with the clear color.
  - Pick a `semantics.Role` (e.g. `.button`, `.slider`, `.toggle`, `.input`, `.tab`, `.list`, `.list_item`, `.viewport`, `.viewport_object`, `.text`, `.dialog`, `.panel`, `.custom`). `Role` is a non-exhaustive `enum(u8)` (`_`): always include an `else` prong in `switch` and call `role.name()` instead of `@tagName(role)`.
  - `SemanticTree` auto-populates `parent_id` from Clay's element/floating/viewport hierarchy (skipping hidden ancestors) and supports `value_min`/`value_max`/`value_now`, `checked`, and `selected`.
- **Text wrapping:** `kiln.text.wrap.wrapWords` is zero-alloc; `fitText` and `clampLines` allocate ellipsized strings—pass `l.frameAllocator()`. Use `kiln.text.atlas.trackedEm(font_id, px, em)` for tracked headers.

## 4. Staying on Kiln's GPU Fast Paths

- **Addressable Frame (clips, groups & glass-box inspection):**
  - **GPU clips:** Built-in lanes—and opt-in `CustomPass`es (`use_gpu_clip = true` using `shaders.FRAME_VERT_GLSL`/`FRAME_FRAG_GLSL`, `shaders.bindFrameBlocks(prog)`, and per-instance `clip_id`/`group_id`)—evaluate up to **255** Clay clips (and optional rounded clips via `setElementClipRadii(elem_id.id, radii)`) in shaders via UBO bindings `0` (`ClipBlock`) and `1` (`GroupBlock`) without splitting batches. Clips past 255, nested clips crossing a rounded ancestor's corner, and default consumer draws (`use_gpu_clip = false` `CustomPass`, `GpuViewport`, `AppCustomDraw`) fall back to rectangular `glScissor`. Consumer `CustomPass.draw` shaders that use UBO bindings `0` or `1` for their own buffers must rebind them in each `draw`.
  - **Groups (layout-free transitions):** Call `setElementGroup(elem_id.id, group_id)` (`elem_id.id: u32` Clay hash, `group_id: u8` in `1..255`; `0` clears; takes effect on the next `render()`). On a live Clay layout the tag propagates through the entire element subtree—clip or non-clip—including borders, `betweenChildren` dividers, wrapped text, nested clips, and attached floating roots (innermost tag wins; synthetic command arrays only cover the element plus any `.clip` subtree). Inside `CustomPass.emit`, use `pushGroup`/`popGroup` or `beginGroup`/`endGroup` (release `beginGroup` with `setElementGroup(id, 0)`). Animate via `patchGroupTransform` / `patchGroupOpacity` + `replayPatched(clear_color)`.
    - **Limits:** Groups move built-in rect/scrim/image/text lanes plus opt-in `CustomPass`es with `use_gpu_clip = true`; default `CustomPass` (`use_gpu_clip = false`), `GpuViewport`, `app_custom`, alpha holes, and semantic/hit-test bounds stay at layout (a moving clip still cuts them). Groups split batches where earlier text/images could land underneath, and `group.alpha` is per-instance (non-isolated). Use groups for transitions, then commit the final pose to layout.
  - **Glass-box inspection:** `renderer.explain(alloc, x, y, &sem)` takes **logical** `f32` coordinates (pass `&sem` whenever results leave the process—`null` withholds nothing); NDJSON/MCP `explain` takes **physical** framebuffer integer pixels. `renderer.verifyPaintContracts(alloc, &sem, opts)` with `.{}` checks contrast (default `min_contrast = 3.0`), clipping, and borders only—pass a masked top-down RGBA8 capture in `opts.framebuffer` to audit `privacy_leak` (as `HeadlessDriver`'s `verify_paint` op does), and inspect `report.ok` / NDJSON `paint.ok` (outer `ok` only indicates command execution). Call `deinit(alloc)` on both results.
- **Retained replay & in-place patching:**
  - When layout geometry is unchanged, gate on `renderer.retainedFrameValid()` and call `renderer.replayStable(clear_color)` or patch before `renderer.replayPatched(clear_color)`:
    - `renderer.findRectSlot(elem_id.id)` (`usize` rect/scrim slot) → `patchRectColor` / `patchRectFillFraction`.
    - `renderer.findOwner(elem_id.id)` (`u16` owner ID) → `patchInstanceColor` (recolors rects, images, and text owned by that element).
    - Re-look up both slots and owners after every `render()`.
  - For clock-driven `CustomPass`es or viewports with unchanged boxes, gate on `renderer.retainedGeometryValid()` and call `replayStableEx(ReplayParams)` / `replayPatchedEx(ReplayParams)` (reruns `draw`/`prepare`, not `emit` or `ViewportHooks.describe`; call `invalidateViewport(id)` to refresh a `.keyed` viewport). Call `renderer.resize(...)` on resizes or `renderer.invalidateRetained()` when external state invalidates the retained draw list. Avoid mutating `Renderer.textures` during replayable frames.
- **Custom GPU rendering — pick the right escape hatch:**
  - **Repeated widgets / emit-only primitives (`CustomPass`):** Keep one long-lived app-owned `CustomPass` per material (batching compares pass pointers and requires compatible scissor, texture slots, and paint order). For custom instanced draws, set `draw != null` and a nonzero `instance_stride` divisible by 4 (`pass.initVao` / `pass.bindRun`, `queuePassInstanceTextured` for up to 8 auto-bound textures; `retention = .retained`, or `.dynamic` if clock-driven). Set `use_gpu_clip = true` to opt into Addressable Frame rounded clips and group transforms/opacity (`shaders.FRAME_VERT_GLSL` / `shaders.FRAME_FRAG_GLSL`, `shaders.bindFrameBlocks(prog)`, and `frame.clip_id`/`frame.group_id`—use `r.activeFrameMeta()` after any `pushGroup()`). Use an emit-only pass (`instance_stride = 0`) to call `queueText`, `queueSdfRect`, `queueImage`, `queueIcon(baked_name, ...)` (KLA2), or `queueShapedText(shaped_glyphs, ...)` (externally shaped `ShapedGlyph` codepoints in visual order with logical-px advances/offsets). **All `queue*` calls silently no-op outside `CustomPass.emit` during `render()`.**
  - **Offscreen 3D / HDR / shader scenes (`GpuViewport`):** Supply `ViewportHooks` via `GpuViewport.hooks` (`prepare`, optional `composite` for `.direct_draw`, `describe`, `on_input`, `teardown`). Use a stable viewport ID and `.retention = .{ .keyed = state_hash }` for `.texture` results when not animating every frame (`.keyed` caches `.texture` results only).
  - **Direct paint-order GL (`AppCustomDraw`):** Use sparingly (one draw + full GL state restore per element).
- **Shader portability:** Target `#version 300 es`; `kiln.gfx.shaders` translates to `#version 410 core` on macOS automatically.

## 5. Deterministic Testing & Agent Automation

1. **Pure-CPU tests (`CpuDriver` / `TestHarness`, zero EGL):**
   - Configure via `kiln.headless.cpu_driver.Config` (`max_elements` default `2048`, valid `16..=262_144`). Loads real KLA1/KLA2 baked metrics (`upload = false`) and runs `ViewportHooks.describe` with matching scissor/modal semantics.
   - Action helpers (`click`, `drag`, `wheel`, `focus`, `hover`, `adjust`, `text`, `key`) return **caller-owned `![]u8` JSON**—refused actions return `{"ok":false,...}` rather than a Zig error, so always free and check `"ok":true`:
     ```zig
     const reply = try drv.click("Save");
     defer alloc.free(reply);
     try std.testing.expect(std.mem.indexOf(u8, reply, "\"ok\":true") != null);
     ```
   - `drv.lastCommands()`, `drv.hitTest(x, y)`, and `drv.find(id)` return borrows valid only until the next layout. Batched `act` (`steps: [...]`) returns selected semantic `changes` (omitting range/checked/selected/parent metadata).
   - Provide `AppCallbacks.on_action` for `adjust`, `focus`, and targeted `text`; `on_event` for keys and untargeted text; `is_quiescent` if `settle`/`wait until:"settled"` must wait on async work; and call `session.setStrictDelivery(true)` in tests so missing handlers fail instead of returning no-op `ok:true`. Guard destructive ops with `drv.setPolicyGate(allow_fn, ctx)`.
2. **Pixel-accurate headless GPU tests (`HeadlessDriver`):**
   - Surfaceless Mesa EGL (Linux) or headless CGL (macOS), zero SDL3 dependency; configure via `kiln.headless.driver.SessionConfig`.
   - Point `output_dir` at a dedicated capture folder (paths are relative-only and symlink-jailed; captures atomically overwrite existing files). Decode standard 8-bit non-interlaced PNGs (color types 0/2/3/4/6 + `tRNS`, max `8192` per side / `8192 * 4320` px; rejects 1/2/4/16-bit & interlaced with `error.UnsupportedPng`; ignores `gAMA`/`cHRM`/`sRGB`/`iCCP`) in pure Zig with `kiln.headless.png.decodePng`.
   - High-throughput export: `ReadbackRing` (`.rgba8`, `.rgba16_from_half_float`, `.p010` requiring even dimensions, `.nv12` requiring width % 4 == 0 and even height) or `PngStreamEncoder`.
   - Local offscreen recording: attach `driver.recorder = &rec` (`FrameRecorder`, raw `.rgba8` top-down, no vertical flip, masked `.secret`/`.hidden`, call `rec.finish()`). Recording excludes `export_frame` and skips size-mismatched frames by default—keep size fixed or set `fail_on_size_mismatch = true` and check `skipped_size_mismatch`. Custom recorders must pass `collectPrivateMaskRects` into `captureWithMasks` so group-moved secrets cannot leak.
3. **Live interactive apps (`kiln-agent`):**
   - **Recommended loop (`LiveHost`):** `kiln_agent.live_host.LiveHost.init(alloc, .{ .server = .{ .app_name = "my-app" }, .wake = kiln.host.sdl3.pushWakeEvent })` bundles `LiveSocketServer`, `Waker`, `DEFAULT_LIVE_TICK_BUDGET` (`120` ticks/command), `DEFAULT_POLL_DRAIN_ROUNDS` (`16`), clock helpers, and macOS `AppNapGuard` (`disable_app_nap = true` by default; customize via `app_nap_options: .{ .reason = ..., .latency_critical = false }`, masks out logout-blocking bits 14 & 15). Each frame: `host.armWake()` → `win.nextEvent(timeout_ms)` + drain remaining `win.pollEvent()`s → `session.injectEvent(.{ .renderer = renderer }, ev)` (forward focus loss so held buttons release) → `LiveHost.syncClock(&session, elapsed)` → `host.pollDrain(&session, backend)` (or `host.applyTickBudget(&session)` + `host.pollDrainWithHandler(&router, handle)` for custom domain socket routers) → `session.stepOne(backend)` → `win.swapBuffers()` (apps that also read wall time outside `stepOne` use `LiveHost.effectiveTimeSecs(&session, elapsed)`).
   - **Manual socket wiring:** Always set `ServerConfig.max_ticks_per_command` (default `0` is unlimited, letting one `seek` block the UI thread for thousands of frames), tune `write_budget_bytes` and keep pumping while `server.hasPendingWrites()`, and call `waker.deinit()` **before** `server.deinit()`. Sockets live under `$XDG_RUNTIME_DIR/kiln-agent/<app>-<pid>.sock` (or `/tmp/kiln-agent-<uid>/` when unset, e.g. macOS). Kiln's `DesktopWindow.swapBuffers` paces itself when occluded; custom swap loops or blocking UI work can cause MCP `host_unresponsive`.
   - **Live capture & backend hooks:** Instantiate `kiln_agent.live_host.LiveCaptureFbo(kiln.gfx.gl.c){}` and **always call `captureMaskedPngWithRenderer(..., renderer, ...)`** (never `captureMaskedPng` when groups can move private content; replay after patching a group before capturing), and wire `BackendHooks.verify_paint_with_options` via `fbo.verifyPaintWithOptions(...)` (or `kiln_agent.live_host.maskCapturePixels` for custom readbacks). In your `render_frame` hook, pass `.semantics = sem`, `.time_secs`, `.dt_secs`, and `.frame_index` in `RenderFrameParams` (without `.semantics = sem`, `ViewportHooks.describe` never runs). Wire `BackendHooks` for every feature you advertise: `capture_png` (`png`/`export_frame`), `probe_pixel` (probes), `explain_pixel` (`kiln_explain`), `verify_paint_with_options` (or legacy `verify_paint`, which rejects threshold overrides with `verify_paint_options_unsupported`), and `route_viewport_input` (forwarding `source` via `routeViewportInputCheckedWithSource` with `viewport_input_gated = true`). See `HeadlessDriver.backendHooksWithOptions()` for the complete hook set (`backendHooks()` is the `v1.3.0`-compatible set without thresholded `verify_paint`, and `examples/live_mcp_demo.zig` wires capture + `verify_paint_with_options` without viewports/explain).
   - **Clocks, batches, scroll & hover:** Response `frame` is the post-command session clock cursor (`export_frame` temporarily steps and restores clock/viewport, though app `update` side effects persist; use `FrameObservation` for distinct sim/session/present/record counters). Pair `on_batch_begin`/`on_batch_end` for single-undo batched `act` (roll back on `BatchEnd.ok == false` if atomic). Supply `AppCallbacks.scroll_into_view` so clipped targets can be revealed instead of returning `target_clipped`. Omit `target` for key actions; use `kiln_act` with `target` + `move_to: [u, v]` (no `action`) for agent hover.
   - **MCP (`kiln_agent.mcp.McpServer`):** Serve over stdio with `Transport.unix_socket` (using listen-probing `discoverSocket`/`listSockets`) or `Transport.in_process`, optional `instructions`, `max_line_bytes` (`1..=16 MiB`, default `1 MiB`), `capabilities` (set `.export_frame`/`.explain`/`.verify_paint` to `false` on CPU-only hosts to omit unsupported GPU built-ins from `tools/list`), built-in `kiln_query`/`kiln_wait`/`kiln_assert`/`kiln_explain`/`kiln_verify_paint`, and domain `CustomTool`s (use `CustomTool.rich_handler` + `CustomToolOutput.attachPngBytes`/`tryAttachPngBytes`/`canFitInlinePng`/`attachCapturePng` to return inline `image/png` blocks safely or degrade gracefully when a PNG exceeds `max_line_bytes`). For `"inline_image": true` or `attachCapturePng`, set `ServerConfig.capture_dir` to the **exact same directory** the host's `capture_png` writes into (unset fails with `CaptureDirRequired`).
   - **Executable traces (`KTR1`):** Use `kiln.headless.trace.TraceRecorder`: `start()`, dispatch commands via `rec.handleCommandJson(hooks, line, w)` (or call `recordCommand(line)` + `session.handleCommandJson(rec.attach(hooks), line, w)`; `attach` composes with any pre-existing `on_frame_observed` hook; `CpuDriver` convenience helpers bypass wrapped hooks), then `finish()`. Replay and minimize in Zig with `replayTrace` (golden PNG checkpoints require `capture_dir` + a capture-capable backend unless `skip_pixel_diff = true`) and `shrinkTrace`. The `kiln-trace-inspect` CLI (`--summary`, `--diff`) is built via `zig build trace-inspect` in a Kiln checkout (not in Kiln's default install artifacts).
   - **Accessibility (`kiln_agent.a11y`):** `A11yTree` + AT-SPI2 / NSAccessibility / UIA bridges map roles, state, diffs, and `A11yActionRequest`s without linking platform libs; your host still registers OS accessibility objects, polls actions, and owns focus on the semantic-tree thread.

## 6. Target Purity Guardrails

- **Wasm (`wasm32-freestanding`):** Import only `kiln-core` and/or `kiln-behaviors`, with `link_libc = false` on your module. Kiln's `smoke-*` steps exist only in Kiln's own `build.zig`.
- **Android NDK (API < 29):** Keep layout, text atlas, renderer, and shared runtime paths free of Zig `threadlocal` globals (`std.Io.Threaded`, `std.Thread.getCurrentId()`, Debug mutex owner tracking, `kiln.pool`, `kiln.headless.png`). Build in release mode with TLS-free panic/log handlers and check your `-shared` library for `PT_TLS` / `__tls_get_addr`.

## 7. Common Mistakes to Avoid

- **Passing stack-allocated strings to `clay.text(...)` or frame-allocating `CustomPass`:** Clay renders *after* your layout function returns, and retained replay reuses `CustomPass` pointers. Use string literals or `l.fmt`/`l.dupeStr` for `clay.text`, keep `CustomPass` app-owned, and copy any borrowed `SemanticAction` / `ResolvedNode` slices if retained past their callback.
- **Mixing up `findRectSlot` and `findOwner`:** `findRectSlot` (`usize`) is for `patchRectColor` / `patchRectFillFraction`; `findOwner` (`u16`) is for `patchInstanceColor`.
- **Skipping privacy gates on captures or `verifyPaintContracts`:** Calling `LiveCaptureFbo.captureMaskedPng` instead of `captureMaskedPngWithRenderer` leaks group-moved secrets; calling `verifyPaintContracts(..., .{})` without `.framebuffer` skips `privacy_leak` checks; calling `renderer.explain(..., null)` withholds nothing.
- **Calling `queue*`, `pushGroup`, or `beginGroup` outside `CustomPass.emit`:** All `Renderer.queue*` methods (including `queueIcon` and `queueShapedText`) silently no-op outside `emit` during `render()`.
- **Calling `replay*` without checking the right validity gate:** Gate `replayStable` / `replayPatched` on `renderer.retainedFrameValid()` and `replayStableEx` / `replayPatchedEx` on `renderer.retainedGeometryValid()`.
- **Baking a numeric/display subset beside full text on one `font_id`:** `TextAtlas.pickFace()` picks a 1x face by pixel size alone without checking subset coverage (only `pickFaceForDpr()` checks glyph parity against the 1x face), so register numeric/display `subset_sizes` on a separate `font_id`.
- **Calling `glGetError()` in steady-state frame loops:** Keep `glGetError()` restricted to init/debug paths.
