// `strobe bench perf/kiln.bench.ts --head . --check` runs each `kiln-bench` suite once.
// `--base <ref> --head .` compares two builds; both refs need the `bench-bin` build step.
import { bench, cli } from "@hona/strobe"
import config from "../strobe.json"

const suite = (name: string, counters: string[] = []) => ({
  primary: "cpu.work",
  metrics: ["run.duration", "memory.peak", ...counters.map((counter) => `metric.${counter}`)],
  run: (ctx) => ctx.exec(`./zig-out/bin/kiln-bench --strobe-metrics ${name}`),
})

export default bench({
  // strobe runs a `cli()` target's own `build`, not the one in strobe.json, so pass it through.
  targets: { kiln: cli(undefined, { build: config.build.command }) },
  cases: {
    readback: suite("readback"),
    eac: suite("eac", ["eac_lz4_bytes", "eac_rmse_milli"]),
    png: suite("png", ["png_1080p_bytes", "png_4k_bytes", "png_4k_stream_bytes"]),
    ui: suite("ui", ["draws_dense_ui", "draws_dense_ui_retained"]),
    ext: suite("ext", ["draws_image_lane", "draws_custom_pass", "draws_clipped_cards", "draws_group_motion"]),
  },
})
