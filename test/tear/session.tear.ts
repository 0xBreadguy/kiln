// From the checkout root: zig build tear-host && tear test test/tear/session.tear.ts --runs 200
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { decodeSystemReply, encodeSystemRequest, TEAR_EPOCH_NS, type SystemRequest } from "@anomaly/tear/host/system";

type Step = {
  target: string;
  action?: "click" | "adjust" | "drag" | "text" | "focus";
  delta?: number;
  dx?: number;
  text?: string;
  move_to?: number[];
};
type Size = { width: number; height: number; dpr: number };
type Command =
  | { op: "snapshot"; include_hidden: boolean }
  | ({ op: "act" } & (Step | { steps: Step[]; include_snapshot: boolean }))
  | { op: "seek"; frames?: number; settle?: boolean }
  | ({ op: "resize" } & Size)
  | ({ op: "export_frame"; png: string; time_ms: number } & Size)
  | { op: "query"; role?: string; text?: string }
  | { op: "wait"; until: "settled" | "exists"; target?: string }
  | { op: "assert"; target: string; exists?: boolean; role?: string }
  | { op: "explain"; x: number; y: number }
  | { op: "verify_paint" }
  | { op: "sync_clock" | "toggle_modal" };

type Observation = {
  frame: number;
  time_secs: number;
  viewport: { w: number; h: number; dpr: number };
  captured: Size | null;
  modal: boolean;
  clicks: number;
  gain: number;
  title: string;
  row_visible: boolean;
  batch_begins: number;
  batch_ends: number;
  last_ok: boolean | null;
  last_failed_step: number | null;
  present_ordinal: number;
  session_cursor: number;
};
type Snapshot = { nodes: { id: string; value: string }[]; focus: string | null };
type Reply = {
  ok: boolean;
  error?: string;
  frame?: number;
  live_secs?: number;
  steps_executed?: number;
  failed_step?: number;
  snapshot?: Snapshot;
  nodes?: Snapshot["nodes"];
  capabilities?: { events: boolean; actions: boolean; capture: boolean; probe: boolean; scroll_into_view: boolean; explain: boolean; verify_paint: boolean };
};

// The .tear.ts runner owns choices/check. Send the native host tear's v4 frames,
// including "settle" for the read-only observe hook, using tear's own codecs.
function start() {
  const path = fileURLToPath(new URL("../../zig-out/bin/kiln-tear-host", import.meta.url));
  const child = spawn(path, [], { stdio: ["pipe", "pipe", "inherit"] });
  const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
  const exited = new Promise<number | null>((resolve, reject) => {
    child.once("error", reject);
    child.once("close", resolve);
  });
  let id = 0;
  async function call<T>(request: SystemRequest): Promise<T> {
    child.stdin.write(encodeSystemRequest(++id, request));
    const line = await lines.next();
    if (line.done) throw new Error("kiln-tear-host stopped during " + request.op);
    const frame = decodeSystemReply(line.value);
    if (frame.id !== id) throw new Error("Out-of-order host reply");
    if (!frame.ok) throw new Error(frame.error.message);
    return ("result" in frame ? frame.result : undefined) as T;
  }
  async function stop() {
    child.stdin.end();
    if (await exited !== 0) throw new Error("kiln-tear-host exited unsuccessfully");
  }
  return { call, stop };
}

const node = "kiln";
const nowNs = TEAR_EPOCH_NS; // Kiln owns its virtual clock and advances it through commands.
const kiln = host<ReturnType<typeof start>, Command, Reply, Observation>({
  async open(ctx) {
    const app = start();
    try {
      await app.call({
        op: "open", nodes: [node], seed: ctx.seed, dataDir: ctx.dataDir,
        nowNs, urls: {}, bug: ctx.bug ?? null, restart: false,
      });
      return app;
    } catch (error) {
      await app.stop();
      throw error;
    }
  },
  act: (app, action) => app.call<Reply>({ op: "act", node, nowNs, schedules: {}, action }),
  observe: (app) => app.call<Observation>({ op: "settle", node, nowNs }),
  async close(app) {
    try {
      await app.call({ op: "close" });
    } finally {
      await app.stop();
    }
  },
});

const save: Step = { action: "click", target: "save" };
const adjust: Step = { action: "adjust", target: "gain", delta: 5 };
const text: Step = { action: "text", target: "title", text: "Hi" };
const wipe: Step = { action: "click", target: "danger.wipe" };
const single = (step: Step, weight = 1) => choice<Command>({ op: "act", ...step }, weight);
const batch = (include_snapshot: boolean, ...steps: Step[]) => choice<Command>({ op: "act", steps, include_snapshot });

function privacy(value: unknown) {
  const json = JSON.stringify(value);
  for (const forbidden of ["internal.flag", "s3cr3t-value", "hidden-secret"]) {
    assert(!json.includes(forbidden), "privacy-no-leak", "Private data escaped into a response");
  }
}

function clockAndViewport({ frame, time_secs, viewport }: Observation) {
  return { frame, time_secs, viewport };
}

type State = { before: Observation | null };
export default test<Command, State, { kiln: typeof kiln }>({
  id: "kiln-session",
  maxSteps: 16,
  hosts: { kiln },
  state: () => ({ before: null }),
  choices({ snapshots }): Choice<Command>[] {
    const choices: Choice<Command>[] = [
      choice({ op: "snapshot", include_hidden: true }),
      choice({ op: "query", role: "button", text: "save" }),
      choice({ op: "wait", until: "settled" }),
      choice({ op: "assert", target: "save", exists: true, role: "button" }),
      choice({ op: "explain", x: 10, y: 10 }),
      choice({ op: "verify_paint" }),
      choice({ op: "toggle_modal" }, 2),
      choice({ op: "sync_clock" }),
      choice({ op: "seek", frames: 4 }),
      choice({ op: "seek", settle: true }),
      choice({ op: "resize", width: 800, height: 600, dpr: 2 }),
      choice({ op: "resize", width: 480, height: 320, dpr: 1 }),
      choice({ op: "export_frame", width: 1200, height: 900, dpr: 1.5, time_ms: 500, png: "trial.png" }),
      single(save, snapshots.kiln.modal ? 3 : 1),
    ];
    // Kiln rejects occluded targets before consulting policy. Exercise the gate
    // only while danger.wipe is actionable, and probe save under the modal.
    if (snapshots.kiln.modal) return choices;
    return [
      ...choices, single(wipe), single(adjust), single(text),
      single({ action: "drag", target: "gain", dx: 50 }),
      single({ action: "click", target: "row.hidden_below" }),
      single({ target: "save", move_to: [0.25, 0.5] }),
      batch(true, { action: "focus", target: "title" }, text, adjust, save),
      batch(false, adjust, wipe, save),
      batch(true, text, { action: "click", target: "missing" }, save),
    ];
  },
  act(w, command) {
    w.state.before = w.snapshots.kiln;
    w.hosts.kiln.send(command);
  },
  reply(w, { action: cmd }, raw) {
    const before = w.state.before!;
    const after = w.snapshots.kiln;
    const reply = raw as Reply;
    privacy(reply);
    const nodes = cmd.op === "snapshot" ? reply.nodes : reply.snapshot?.nodes;
    if (cmd.op === "snapshot" || (cmd.op === "act" && "steps" in cmd && cmd.include_snapshot)) {
      expect(nodes?.find(n => n.id === "api.token")?.value, "privacy-no-leak").toEqual("[redacted]");
    }
    if (cmd.op === "snapshot") {
      expect(reply.capabilities, "capabilities-present").toEqual({
        events: true, actions: true, capture: false, probe: false, scroll_into_view: true, explain: false, verify_paint: false,
      });
    }
    if (cmd.op === "act" || cmd.op === "seek" || cmd.op === "sync_clock" || cmd.op === "wait") {
      assert(after.time_secs >= before.time_secs, "clock-monotonic");
    }
    assert(after.present_ordinal >= before.present_ordinal, "present-ordinal-monotonic");
    assert(after.session_cursor >= before.session_cursor, "session-cursor-monotonic");
    assert(after.session_cursor === after.frame, "session-cursor-matches-frame");
    if (cmd.op === "sync_clock") {
      assert(reply.live_secs !== undefined && after.time_secs >= reply.live_secs, "clock-monotonic");
    }
    if (cmd.op === "act" && "steps" in cmd) {
      const target = cmd.steps[1].target;
      const error = target === "danger.wipe" ? "action_refused" : target === "missing" ? "target_not_found" : undefined;
      const name = target === "danger.wipe" ? "policy-enforced" : "batch-result";
      expect([reply.ok, reply.error, reply.failed_step, reply.steps_executed], name)
        .toEqual([!error, error, error ? 1 : undefined, error ? 1 : cmd.steps.length]);
      expect([after.batch_begins, after.last_ok, after.last_failed_step], "batch-hooks-paired")
        .toEqual([before.batch_begins + 1, !error, error ? 1 : null]);
      expect(after.clicks, "batch-stops-at-failure").toEqual(before.clicks + (error ? 0 : 1));
      if (!error) expect(reply.snapshot?.focus, "title-focused").toEqual("title");
      return;
    }
    expect(after.batch_begins, "batch-hooks-paired").toEqual(before.batch_begins);
    if (cmd.op === "act" && cmd.target === "danger.wipe") {
      expect([reply.ok, reply.error], "policy-enforced").toEqual([false, "action_refused"]);
      return;
    }
    if (cmd.op === "act" && before.modal) {
      expect([reply.ok, reply.error, after.clicks], "modal-blocks-bg").toEqual([false, "target_occluded", before.clicks]);
      return;
    }
    if (cmd.op === "explain") {
      expect([reply.ok, reply.error], "explain-cpu-unsupported").toEqual([false, "explain_unsupported"]);
      return;
    }
    if (cmd.op === "verify_paint") {
      expect([reply.ok, reply.error], "verify-paint-cpu-unsupported").toEqual([false, "verify_paint_unsupported"]);
      return;
    }
    expect(reply.ok, "command-succeeded").toEqual(true);
    if (cmd.op === "query") {
      expect(reply.ok, "query-ok").toEqual(true);
    }
    if (cmd.op === "export_frame") {
      expect(clockAndViewport(after), "export-restores-state").toEqual(clockAndViewport(before));
      const captured = after.captured;
      expect([captured?.width, captured?.height, captured?.dpr, reply.frame], "export-overrides")
        .toEqual([cmd.width, cmd.height, cmd.dpr, 31]); // 500 ms at 60 Hz plus one tick
    } else if (cmd.op === "resize") {
      expect(after.viewport, "viewport-resized").toEqual({ w: cmd.width, h: cmd.height, dpr: cmd.dpr });
    } else if (cmd.op === "seek") {
      // The fixture has no active animations, so settling takes a single tick.
      expect(after.frame, "seek-advances").toEqual(before.frame + (cmd.frames ?? 1));
    } else if (cmd.op === "toggle_modal") {
      expect(after.modal, "modal-toggled").toEqual(!before.modal);
    } else if (cmd.op === "act") {
      if (cmd.target === "save") expect(after.clicks, "save-clicks").toEqual(before.clicks + (cmd.move_to ? 0 : 1));
      if (cmd.target === "row.hidden_below") assert(after.row_visible, "row-revealed");
      if (cmd.action === "text") expect(after.title, "text-inserted").toEqual(before.title + cmd.text);
      if (cmd.action === "drag") expect(after.gain, "slider-dragged").toEqual(75);
      if (cmd.action === "adjust") expect(after.gain, "slider-adjusted").toEqual(Math.min(100, before.gain + 5));
    }
  },
  check({ snapshots }) {
    const s = snapshots.kiln;
    privacy(s);
    expect(s.batch_begins, "batch-hooks-paired").toEqual(s.batch_ends);
    assert(s.present_ordinal >= s.frame, "present-covers-cursor");
  },
});
