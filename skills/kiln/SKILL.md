---
name: kiln
description: Build native GPU UIs, embedded/wasm cores, and agent-verifiable interfaces with the Kiln Zig micro-engine (`kiln`, `kiln-core`, `kiln-behaviors`, `kiln-agent`). Use when integrating Kiln into a Zig app, authoring Clay layouts, baking KLA1 font atlases, writing CustomPass or GpuViewport shaders, adding SemanticTree annotations, testing with CpuDriver or HeadlessDriver, or attaching live agents via Unix sockets / MCP.
---

# Kiln Consumer Guide

Kiln is a bare-metal **Zig `0.17.1` + patched Clay v0.14 + instanced GLES 3.x / OpenGL 4.1 Core** UI micro-engine with deterministic pure-CPU and headless GPU verification.

## 1. Choose Only the Modules You Need

Kiln splits into four modules in `build.zig` so unused layers cost **zero bytes and zero syscalls**:

| Module | Link / Target | What it provides |
| --- | --- | --- |
| `kiln-core` | Freestanding (`wasm32`, no libc, no OS, no threads) | `json.{cursor,scan}`, `motion` (`Spring`, `SmoothFloat`, `SmoothRgb`, `Tween`), `loop` (`FramePacer`), `layout.format`, `headless.clock` (`VirtualClock`), `text.{lz4,eac_r11}` |
| `kiln-behaviors` | Freestanding (`wasm32`, no libc, no rendering) | Pure interaction state machines: `TextEdit`, `SliderState`, `ScrollState`, `ListNav`, `TabFocusOrder` |
| `kiln` | Native (`link_libc = true`) | Re-exports `kiln-core`, plus `layout.{clay,custom,semantics}`, `gfx.*`, `text.{atlas,wrap}`, `host.{types,sdl3}`, `headless.{egl,readback,png,session,cpu_driver,driver}`, `pool` |
| `kiln-agent` | Host / Desktop (`link_libc = true`) | Live per-user `0o700`/`0o600` Unix-domain socket (`LiveSocketServer`, `sendLine`, `discoverSocket`) + embeddable stdio JSON-RPC 2.0 `McpServer` |

**Stability:** `kiln`, `kiln-core`, and `kiln-behaviors` are semver-stable from `v1.0.0`; `kiln-agent` is semver-stable from `v1.2.0`. `layout.clay`, `gfx.gl`, and `host.sdl3` are thin upstream bindings outside the semver promise. See the README's "Stability & versioning" section.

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
        .{ .path = b.path("assets/Regular.ttf"), .sizes = "14,16,20,28" },
        .{
            .path = b.path("assets/Mono.ttf"),
            .sizes = "14,16",
            .subset_sizes = &.{.{ .sizes = "48", .chars = "0123456789:.-" }},
        },
    },
});
exe.root_module.addAnonymousImport("app_atlas", .{ .root_source_file = atlas });
```

## 3. Clay Layout & Frame Arena Idioms

- Always allocate dynamic strings and `CustomElement` payloads from `LayoutContext`'s per-frame arena (`l.fmt(...)` supporting `{s}`, `{d}`, `{d:.1}`, `{d:.2}`; `l.dupeStr(...)`; `l.allocCustom(...)`). The arena resets on every `beginLayout()` with retained capacity.
- Every `clay.openElement(...)` must pair with `clay.closeElement()`.
- Pass `clay.id("stable.name")` (or `clay.idIndexed("row", index)`) to every interactive or annotated element.
- Annotate interactive/inspectable elements right inside the open element with `sem.annotate(elem_id, .{ ... })`:
  - Set `actions` accurately (`.click`, `.adjust`, `.drag`, `.focus`, `.text`) so `AgentSession` enforces capability checks (`wheel` scrolls any visible, unoccluded, non-disabled target without a separate `ActionFlags` bit).
  - Set `.modal = true` on modal overlays/dialogs so `SemanticTree` automatically marks covered background nodes `occluded = true`.
  - Set `.privacy = .secret` (masks value + blacks out pixels in PNG/probes) or `.privacy = .hidden` (omits from non-hidden snapshots + blacks out pixels) on sensitive fields.
  - Pick a standard `semantics.Role` (`.button`, `.slider`, `.toggle`, `.input`, `.tab`, `.list`, `.list_item`, `.grid`, `.link`, `.image`, `.progress`, `.viewport`, `.viewport_object`, `.text`, `.dialog`, `.panel`, `.custom`). `Role` is a non-exhaustive `enum(u8)` (`_`) so future `v1.x` minor releases can add roles without breaking `switch` statements — always include an `else` prong and call `role.name()` instead of `@tagName(role)`.
- Use `kiln.text.wrap.wrapWords`, `fitText`, and `clampLines` for zero-alloc linear-time text layout, `FontBakeEntry.scales` / `extra_codepoints` / `sdf_sizes` and `BakeAtlasOptions.icons` (`KLA2`) for HiDPI faces, display SDF text, and SVG SDF icons (`Renderer.queueIcon`, `Renderer.queueShapedText`), and `kiln.text.atlas.trackedEm(font_id, px, em)` for tracked headers.
- `SemanticTree` automatically populates `parent_id` from Clay's element/floating/viewport hierarchy and supports additive `value_min`/`value_max`/`value_now`, `checked`, and `selected` metadata (redacted on `.secret` nodes; hidden ancestors never named).

## 4. Staying on Kiln's GPU Fast Paths

- **Addressable Frame (zero-draw-call clips, groups & glass-box inspection):** Built-in lanes evaluate Clay clips (and optional rounded clips via `setElementClipRadii`) in shaders using UBO binding points `0` (`ClipBlock`) and `1` (`GroupBlock`) without splitting batches. Tag groups with `setElementGroup` / `pushGroup` / `beginGroup` and animate them layout-free via `patchGroupTransform` / `patchGroupOpacity` + `replayPatched()` (re-uploads only dirty UBO entries). Inspect any pixel with `renderer.explain(alloc, x, y, &sem)` (`kiln_explain`) and audit contrast/clip/border/privacy invariants with `renderer.verifyPaintContracts(alloc, &sem, .{})` (`kiln_verify_paint`). Consumer `CustomPass.draw` shaders that use UBO bindings `0` or `1` must rebind their own buffers in each `draw`.
- **Retained replay:** When layout geometry has not changed, check `renderer.retainedFrameValid()` and call `renderer.replayStable()`, or mutate hover/selection/progress/scrim slots via `findRectSlot(elem_id)` + `patchRectColor()` / `patchRectFillFraction()` / `patchInstanceColor()` + `replayPatched()`. For dynamic time-driven passes or viewports with unchanged boxes, gate on `renderer.retainedGeometryValid()` and call `replayStableEx()` / `replayPatchedEx()` (use `invalidateViewport(id)` to refresh a `.keyed` viewport). Call `renderer.resize(fb_w, fb_h, logical_w, logical_h)` on viewport resizes or `renderer.invalidateRetained()` whenever external state invalidates the retained draw list.
  - Avoid mutating `Renderer.textures` during replayable frames — texture uploads/evictions bump the cache revision and invalidate retained replay for frames with built-in images or `draw`-bearing `CustomPass`es.
- **Custom GPU rendering — pick the right escape hatch:**
  - Repeated custom widgets (meters, curves, waveforms, custom cards): use `CustomPass` (`emit` + `draw`, `pass.initVao` / `pass.bindRun`, `queuePassInstanceTextured` for 8-slot auto-bound textures, `retention = .retained`) so non-overlapping instances batch into one draw call on Kiln's frame VBO.
  - Offscreen multi-pass / 3D / HDR / shader scenes: use `GpuViewport` (`prepare` + `composite`) with `.retention = .{ .keyed = state_hash }` whenever the scene isn't animating every frame.
  - One-off direct GL draw in paint order: use `AppCustomDraw` sparingly (costs one draw call + full GL state restore per element).
- **Shader portability:** Write GLSL targeting `#version 300 es`; `kiln.gfx.shaders` translates it to desktop `#version 410 core` on macOS automatically.

## 5. Deterministic Testing & Agent Automation

1. **Fast pure-CPU tests (`CpuDriver` / `TestHarness`, zero EGL):**
   - Run inside `zig build test` in microseconds with real `KLA1` baked font metrics (`@embedFile("app_atlas")`).
   - Drive actions ergonomically with `drv.click("Label")`, `drv.drag(...)`, `drv.wheel(...)`, `drv.focus(...)`, `drv.hover(...)`, `drv.adjust("Gain", 0.1)`, `drv.text("Search", "foo")`, `drv.key("ctrl+k")`, `drv.settle(180)`, `drv.hitTest(x, y)`, `drv.lastCommands()`, and `drv.snapshotAlloc(...)`. `CpuDriver` also invokes `GpuViewport.describe()` with matching scissor/modal semantics.
   - Use batched `act` (`{"op":"act","steps":[...],"include_snapshot":true}`) to execute multi-step workflows and inspect exact semantic `changes`.
   - Attach `drv.setPolicyGate(allow_fn, ctx)` to guard destructive actions.
2. **Pixel-accurate headless GPU tests (`HeadlessDriver`):**
   - Uses surfaceless Mesa EGL (Linux) or headless CGL (macOS) with zero SDL3 dependency.
   - Configure `SessionConfig.max_elements` (default `2048`, valid `16..=262_144`, matching `CpuDriver.Config.max_elements`) when verifying high-element-count layouts.
   - Always point `SessionConfig.output_dir` at a dedicated capture folder (such as `"captures"` or a temp dir) rather than a project root; paths are relative-only and symlink-jailed, and captures atomically overwrite existing files at the same relative path.
   - For high-throughput frame export, use `ReadbackRing` (`nv12` / `p010` / `rgba16_from_half_float`) or stateful `PngStreamEncoder`.
   - For a local offscreen movie, set `driver.recorder = &rec` (a `driver.FrameRecorder` over a caller-owned writer) and step normally; every session-stepped frame, including agent `act`/`seek` ticks pumped via `server.pollOnce(&driver.session, driver.backendHooks())`, is captured top-down with `.secret`/`.hidden` regions masked. Use raw `rgba` at the configured FPS, omit a vertical flip, and call `rec.finish()` to drain the last frame.
3. **Live interactive apps (`kiln-agent`):**
   - For a drop-in live desktop setup, use `kiln_agent.live_host.LiveHost` (bundles `LiveSocketServer` + `Waker` + `pollDrain` + monotonic clock helpers + opt-in macOS `AppNapGuard`) and optional `LiveCaptureFbo` (see `examples/live_mcp_demo.zig`). For manual wiring, start a `kiln_agent.socket.Waker` with `kiln.host.sdl3.pushWakeEvent` and call `waker.arm(&server)` before each blocking `win.nextEvent(timeout_ms)` so agent traffic wakes an idle loop. `swapBuffers` paces itself (16 ms waits, no vsync swap) while the window is occluded. Call `server.pollDrain(&session, backend, 16)` (or `pollOnce`) after the wait, including when it returns null, in your SDL3 event loop — strictly non-blocking (`0o700` per-user dir, `0o600` per-PID `.sock`, automatic stale-PID cleanup, listen-probing `discoverSocket` / `listSockets`). Sockets live at `$XDG_RUNTIME_DIR/kiln-agent/<app>-<pid>.sock`, or `/tmp/kiln-agent-<uid>/` when that variable is unset (always the case on macOS). Agents are served only while your loop keeps calling `pollOnce`. A loop blocked in vsync `swapBuffers` (an occluded or locked macOS window) can cause MCP `host_unresponsive` (inspect `cause` and `socket_path`); `socket_not_found` identifies a missing endpoint. Tune `write_budget_bytes` for your frame budget (it also bounds the requested socket send buffer) and pump again promptly while `server.hasPendingWrites()` is true.
   - Treat response `frame` as the session clock cursor after a command. At 60 Hz the first render uses index 0 and advances the cursor to 1. Log the display or recording index separately.
   - Prevent `AgentSession.stepOne()` from rewinding your live app's monotonic clock by setting `AppCallbacks.now_secs` (auto-synced before stepping frames) or calling `session.syncClock(elapsed_secs)` before `pollOnce()` (preserves deterministic `VirtualClock` timing when unused; explicit `seek`/`export_frame` `time_ms` still targets the requested timestamp). After `pollOnce()`, pass `@max(elapsed_secs, session.timeSecs())` to your live `update()` loop so host frames never step behind multi-tick agent commands.
   - Coalesce multi-step `{"op":"act","steps":[...]}` commands into one undo entry using optional `AppCallbacks.on_batch_begin` / `on_batch_end` (`BatchBegin` / `BatchEnd`, always paired for non-empty `steps` arrays even on mid-batch errors or policy refusals; skipped for empty `steps: []` and single-step `act`). Batches stop at the first failure without undoing earlier steps, so roll back yourself when `BatchEnd.ok == false` if you need all-or-nothing edits.
   - Omit `target` for key actions. Keys go to current focus. Targeted text requires the host's `on_action` callback.
   - Route trusted host events with `session.injectEvent(.{ .renderer = renderer }, event)`. Forward focus loss so the session releases any held buttons. For agent hover use `kiln_act` with `target` and `move_to:[u,v]`, omitting `action`.
   - Kiln never owns scroll state. To let agents reach fully clipped targets, supply `AppCallbacks.scroll_into_view`: change your scroll state synchronously and return true, and Kiln re-layouts and re-resolves the target (the borrowed node expires after the callback; see `examples/controls_inspector.zig` with `ScrollState.ensureVisibleY`). Without the callback, or when the node is still clipped, the action fails with `target_clipped`.
   - `png` snapshots and `export_frame` need a `BackendHooks.capture_png` hook. Semantics-only sessions (`CpuDriver`, or a live host without capture) return `capture_unsupported`.
   - Distinguish human vs. agent viewport interactions in `GpuViewport.on_input` via `ViewportInput.source` (`.user` default on `Renderer.routeViewportInput` / `routeViewportInputChecked`; forward `source` from `BackendHooks.route_viewport_input` via `routeViewportInputCheckedWithSource` so agent clicks/drags arrive as `.agent`).
   - Expose your app to MCP clients by embedding `kiln_agent.mcp.McpServer` over stdio with `Transport.unix_socket` or `Transport.in_process`, optional `ServerConfig.instructions`, `capture_dir` (for `"inline_image":true` PNG content blocks on `kiln_snapshot` / `kiln_export_frame`), configurable `max_line_bytes` (`1..=16 MiB`, default `1 MiB`), built-in `kiln_query` / `kiln_wait` / `kiln_assert` / `kiln_explain` / `kiln_verify_paint` tools, and optional domain `CustomTool` handlers.
   - For reproducible CI/agent regression proofs, record versioned `KTR1` interaction traces with `kiln.headless.trace.TraceRecorder`, replay with golden PNG tolerance diffs and first-divergence/batch-break reporting via `replayTrace` (`kiln-trace-inspect`), and minimize failing traces with `shrinkTrace`.
   - For desktop assistive-technology integration without giving up focus ownership, project `SemanticTree` through `kiln_agent.a11y.A11yTree` and its link-free AT-SPI2 / NSAccessibility / UIA bridges.

## 6. Target Purity Guardrails

- **Wasm (`wasm32-freestanding`):** Import only `kiln-core` and/or `kiln-behaviors`, with `link_libc = false` on your module. The `smoke-*` steps belong to Kiln's own `build.zig` and are not available in your project.
- **Android NDK (API < 29):** Keep layout, text atlas, renderer, and shared runtime paths free of Zig `threadlocal` globals (`std.Io.Threaded`, `std.Thread.getCurrentId()`, Debug mutex owner tracking, `kiln.pool`, `kiln.headless.png`). Build in release mode with TLS-free panic/log handlers and check your own `-shared` library for native TLS.

## 7. Common Mistakes to Avoid

- **Passing stack-allocated strings to `clay.text(...)` or `sem.annotate(...)`:** Clay renders *after* your layout function returns; stack buffers become dangling pointers. Always use string literals or `l.fmt(...)` / `l.dupeStr(...)`.
- **Keeping borrowed callback slices:** `SemanticAction` and `ResolvedNode` strings are valid only until the callback returns. Store your own static id, enum, or copy instead.
- **Using a bare `union` in `CustomElement`:** Keep `CustomElement.payload` a tagged union (`union(CustomKind)`).
- **Forgetting `actions` on annotated nodes:** `AgentSession` rejects `click` / `adjust` / `drag` / `focus` / `text` with `action_not_supported` unless the node's `ActionFlags` advertises that capability (`wheel` does not require a flag).
- **Ignoring `visible_bounds` inside scroll containers:** Use `node.visible_bounds` (not raw `node.bounds`) for hit-testing and clipped-target checks; `SemanticTree.hitTest()` already clips against all scroll/scissor ancestors and respects `modal` barriers.
- **Calling `replayStable()` / `replayPatched()` unconditionally:** Always gate on `renderer.retainedFrameValid()`, especially before the first `render()`, after `resize()` / `invalidateRetained()` / `setMainFbo()`, or after texture uploads/evictions.
- **Baking a numeric/display subset beside full text:** `TextAtlas.nearestFace()` picks a face by pixel size alone and ignores subset coverage, so register numeric/display `subset_sizes` on a separate `font_id` whenever full ASCII text may also render at nearby sizes.
- **Closing the live server before its waker:** Call `waker.deinit()` *before* `server.deinit()` when shutting down a `LiveSocketServer` + `Waker`, so the background waker thread stops polling before the sockets close.
- **Calling `glGetError()` inside steady-state frame loops:** Keep `glGetError()` restricted to init/debug paths.
