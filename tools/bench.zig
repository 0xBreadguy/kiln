//! Kiln Benchmark & Correctness Harness (`zig build bench`).
//! Runs deterministic ReleaseFast micro- and end-to-end benchmarks with strict
//! pixel/bit-exactness and RMSE/zero-leak gates across all 5 Kiln hot paths:
//!   1. 4K RGBA16F -> RGBA16LE readback conversion + Y-flip (`kiln.headless.readback`)
//!   2. KLA1 EAC-R11 + LZ4 atlas encoding (`kiln.text.eac_r11`)
//!   3. 1080p & 4K headless PNG encoding (`kiln.headless.png`)
//!   4. Dense 1,200-node Clay UI batching + `.keyed` GpuViewport caching (`kiln.gfx`)
//!   5. Renderer extensions: 8-texture-unit instanced image lane + batched `CustomPass` cards
const std = @import("std");
const kiln = @import("kiln");
const clay = kiln.layout.clay.c;
const gl = kiln.gfx.gl.c;
const demo_atlas_bytes = @embedFile("demo_atlas");

const UI_PARAMS = kiln.gfx.renderer.RenderFrameParams{ .logical_w = 1920, .logical_h = 1080, .fb_w = 1920, .fb_h = 1080, .headless = true };
const CLEAR_COL = [4]f32{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1.0 };

fn medianNs(samples: []u64) u64 {
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return samples[samples.len / 2];
}

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
}

fn nsToUs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000.0;
}

const BenchTimer = struct {
    io: std.Io,
    start_ts: std.Io.Timestamp,

    fn start(io: std.Io) BenchTimer {
        return .{ .io = io, .start_ts = std.Io.Clock.awake.now(io) };
    }

    fn read(self: BenchTimer) u64 {
        const ns = self.start_ts.durationTo(std.Io.Clock.awake.now(self.io)).toNanoseconds();
        return @intCast(@max(0, ns));
    }
};

/// Exact counters for strobe `cli()` targets (`perf/kiln.bench.ts`), written only with `--strobe-metrics`.
const StrobeMetrics = struct {
    io: std.Io,
    enabled: bool,

    fn emit(self: StrobeMetrics, name: []const u8, value: u64) !void {
        if (!self.enabled) return;
        var buf: [128]u8 = undefined;
        var w = std.Io.File.stdout().writerStreaming(self.io, &buf);
        try w.interface.print("strobe:metric {s}={d}\n", .{ name, value });
        try w.interface.flush();
    }
};

fn isAppleSoftwareRenderer() bool {
    return @import("builtin").os.tag == .macos and std.mem.startsWith(u8, kiln.gfx.gl.getString(gl.GL_RENDERER), "Apple Software Renderer");
}

fn isSoftwareRenderer() bool {
    const renderer_str = kiln.gfx.gl.getString(gl.GL_RENDERER);
    return std.mem.find(u8, renderer_str, "llvmpipe") != null or
        std.mem.find(u8, renderer_str, "Software") != null or
        std.mem.find(u8, renderer_str, "Apple Software") != null;
}

// -----------------------------------------------------------------------------
// 1. 4K RGBA16F -> RGBA16LE Readback Conversion Benchmark
// -----------------------------------------------------------------------------
fn refHalfToU16Le(h: f16) u16 {
    if (std.math.isNan(h)) return 0;
    const f: f32 = std.math.clamp(@as(f32, @floatCast(h)), 0.0, 1.0);
    return std.mem.nativeToLittle(u16, @round(f * 65535.0));
}

fn samplePboRing(io: std.Io, ring: *kiln.headless.readback.ReadbackRing, handle: gl.GLuint, comptime mapped: bool) !u64 {
    var samples: [12]u64 = undefined;
    _ = if (mapped) try ring.pushTextureAndMap(handle) else try ring.pushAndPop(handle);
    for (&samples) |*s| {
        const t = BenchTimer.start(io);
        if (mapped) {
            const f = (try ring.pushTextureAndMap(handle)).?;
            std.mem.doNotOptimizeAway(f.bytes[0]);
            f.release();
        } else {
            const f = (try ring.pushAndPop(handle)).?;
            std.mem.doNotOptimizeAway(f[0]);
        }
        s.* = t.read();
    }
    _ = try ring.flushLast();
    return medianNs(&samples);
}

fn benchHalfConvert(io: std.Io, src: []const f16, dst: []u16, w: usize, h: usize, flip: bool) u64 {
    var samples: [9]u64 = undefined;
    for (&samples) |*s| {
        const timer = BenchTimer.start(io);
        kiln.headless.readback.convertHalfFloatToRgba16Le(src.ptr, dst.ptr, w, h, flip);
        std.mem.doNotOptimizeAway(dst[0]);
        s.* = timer.read();
    }
    return medianNs(&samples);
}

fn benchMappedRing(allocator: std.mem.Allocator, io: std.Io, tex: gl.GLuint, gw: i32, gh: i32, fmt: kiln.headless.readback.PixelFormat, fail_err: anyerror) !u64 {
    var ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, fmt);
    defer ring.deinit();
    if (!ring.enableGpuQuantPack()) return fail_err;
    return samplePboRing(io, &ring, tex, true);
}

fn verifyMappedRing(allocator: std.mem.Allocator, tex: gl.GLuint, gw: i32, gh: i32, fmt: kiln.headless.readback.PixelFormat, expected_len: usize, size_err: anyerror) !bool {
    var ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, fmt);
    defer ring.deinit();
    if (!ring.enableGpuQuantPack()) return false;
    _ = try ring.pushTextureAndMap(tex);
    const mapped = (try ring.pushTextureAndMap(tex)).?;
    const got_len = mapped.bytes.len;
    mapped.release();
    _ = try ring.flushLast();
    if (got_len != expected_len) return size_err;
    return true;
}

fn benchReadback4k(allocator: std.mem.Allocator, io: std.Io) !void {
    // Exhaustive correctness check across all 65,536 raw f16 bit patterns (including NaN, +/-Inf, negative, subnormal).
    {
        var all_in: [65536]f16 = undefined;
        var all_out: [65536]u16 = undefined;
        for (0..65536) |bits| all_in[bits] = @bitCast(@as(u16, @intCast(bits)));
        kiln.headless.readback.convertHalfFloatToRgba16Le(&all_in, &all_out, 16384, 1, false);
        for (0..65536) |bits| if (all_out[bits] != refHalfToU16Le(all_in[bits])) {
            std.debug.print("[bench:readback] FAIL at f16 bits 0x{x:0>4}\n", .{bits});
            return error.ReadbackMismatch;
        };
    }

    const w: usize = 3840;
    const h: usize = 2160;
    const elems = w * h * 4;
    const src = try allocator.alloc(f16, elems);
    defer allocator.free(src);
    const dst = try allocator.alloc(u16, elems);
    defer allocator.free(dst);

    // Realistic HDR frame with negative values, [0..1] gradients, and HDR > 1.0 highlights
    const wf: f32 = @floatFromInt(w);
    const hf: f32 = @floatFromInt(h);
    for (0..h) |y| {
        const fy: f32 = @as(f32, @floatFromInt(y)) / hf;
        const g_val: f16 = @floatCast(fy * 1.2);
        const row = src[y * w * 4 ..][0 .. w * 4];
        for (0..w) |x| {
            const fx: f32 = @as(f32, @floatFromInt(x)) / wf;
            row[x * 4 + 0] = @floatCast(fx * 1.4 - 0.1);
            row[x * 4 + 1] = g_val;
            row[x * 4 + 2] = @floatCast(0.5 * (fx + fy));
            row[x * 4 + 3] = 1.0;
        }
    }

    // Warmup + Y-flip correctness verification on sampled pixels
    kiln.headless.readback.convertHalfFloatToRgba16Le(src.ptr, dst.ptr, w, h, true);
    for ([_]usize{ 0, 1, 7, 1080, 2159 }) |y| {
        for ([_]usize{ 0, 13, 1920, 3839 }) |x| for (0..4) |c| {
            if (dst[(y * w + x) * 4 + c] != refHalfToU16Le(src[((h - 1 - y) * w + x) * 4 + c])) return error.ReadbackFlipMismatch;
        };
    }

    const med_flip = benchHalfConvert(io, src, dst, w, h, true);
    const med_noflip = benchHalfConvert(io, src, dst, w, h, false);
    const total_bytes: f64 = @floatFromInt(elems * @sizeOf(f16) + elems * @sizeOf(u16));
    const gbps_flip = total_bytes / @as(f64, @floatFromInt(med_flip));
    const gbps_noflip = total_bytes / @as(f64, @floatFromInt(med_noflip));

    std.debug.print(
        "[bench:readback_4k] flip={d:.2} ms ({d:.2} GB/s) | noflip={d:.2} ms ({d:.2} GB/s) | gate=EXACT_65536\n",
        .{ nsToMs(med_flip), gbps_flip, nsToMs(med_noflip), gbps_noflip },
    );

    // GPU ReadbackRing self-test & real 4K PBO benchmark (CPU convert vs GPU 2WxH RGBA8 quantize)
    var hdr_fbo = try kiln.headless.egl.EglHeadless.init(.{ .width = 64, .height = 64, .format = .rgba16f });
    defer hdr_fbo.deinit();
    const is_software = isSoftwareRenderer();

    const gw: i32 = if (is_software) 256 else 3840;
    const gh: i32 = if (is_software) 256 else 2160;
    const guw: usize = @intCast(gw);
    const guh: usize = @intCast(gh);
    try hdr_fbo.resize(gw, gh);
    gl.glBindTexture(gl.GL_TEXTURE_2D, hdr_fbo.color_tex);
    gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1);
    gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, gw, gh, gl.GL_RGBA, kiln.gfx.gl.GL_HALF_FLOAT, src.ptr);

    var ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, .rgba16_from_half_float);
    defer ring.deinit();
    const gpu_ok = ring.enableGpuQuantPack();

    // Verify GPU-packed PBO output is 100% byte-identical to CPU LUT conversion
    const expected_bytes = try allocator.alloc(u16, guw * guh * 4);
    defer allocator.free(expected_bytes);
    kiln.headless.readback.convertHalfFloatToRgba16Le(src.ptr, expected_bytes.ptr, guw, guh, true);

    if (gpu_ok) {
        _ = try ring.pushTextureAndPop(hdr_fbo.color_tex, hdr_fbo.fbo);
        const gpu_frame = (try ring.flushLast()).?;
        if (!std.mem.eql(u8, gpu_frame, std.mem.sliceAsBytes(expected_bytes))) {
            std.debug.print("[bench:readback_gpu] FAIL: GPU-packed PBO bytes differ from CPU EXACT_65536 oracle\n", .{});
            return error.GpuQuantMismatch;
        }
    }

    if (!is_software and gpu_ok) {
        const cpu_pbo_med = try samplePboRing(io, &ring, hdr_fbo.fbo, false);
        const gpu_pbo_med = try samplePboRing(io, &ring, hdr_fbo.color_tex, true);
        // GPU encoder-native P010 (10-bit 4:2:0, -62.5% BW) and NV12 (8-bit 4:2:0, -81.25% BW)
        const p010_med = try benchMappedRing(allocator, io, hdr_fbo.color_tex, gw, gh, .p010, error.GpuP010SelfTestFailed);
        const nv12_med = try benchMappedRing(allocator, io, hdr_fbo.color_tex, gw, gh, .nv12, error.GpuNv12SelfTestFailed);

        std.debug.print(
            "[bench:readback_4k_pbo] cpu_pbo={d:.2} ms | rgba16_gpu={d:.2} ms | p010_gpu={d:.2} ms (-62.5% BW) | nv12_gpu={d:.2} ms (-81.3% BW) | gate=GPU_EXACT_65536+BT709\n",
            .{ nsToMs(cpu_pbo_med), nsToMs(gpu_pbo_med), nsToMs(p010_med), nsToMs(nv12_med) },
        );
    } else {
        // Exercise CPU fallback `pushAndPop` + zero-copy `pushTextureAndMap`/`MappedFrame.release`
        // across rgba16, p010, and nv12 on software CI renderers too (~2 ms at 256x256).
        _ = try ring.pushAndPop(hdr_fbo.fbo);
        const cpu_frame = (try ring.flushLast()).?;
        if (!std.mem.eql(u8, cpu_frame, std.mem.sliceAsBytes(expected_bytes))) return error.CpuFallbackReadbackMismatch;
        if (gpu_ok) {
            _ = try ring.pushTextureAndMap(hdr_fbo.color_tex);
            const mapped = (try ring.pushTextureAndMap(hdr_fbo.color_tex)).?;
            const map_ok = std.mem.eql(u8, mapped.bytes, std.mem.sliceAsBytes(expected_bytes));
            mapped.release();
            _ = try ring.flushLast();
            if (!map_ok) return error.GpuQuantMismatch;
        }
        const p010_ok = try verifyMappedRing(allocator, hdr_fbo.color_tex, gw, gh, .p010, guw * guh * 3, error.GpuP010SizeMismatch);
        const nv12_ok = try verifyMappedRing(allocator, hdr_fbo.color_tex, gw, gh, .nv12, (guw * guh * 3) / 2, error.GpuNv12SizeMismatch);
        if (!p010_ok or !nv12_ok) return error.GpuYuvSelfTestFailed;
        std.debug.print("[bench:readback_gpu] {d}x{d} rgba16={} p010={} nv12={} (mapped+cpu_fallback) | gate=OK\n", .{ gw, gh, gpu_ok, p010_ok, nv12_ok });
    }
}

// -----------------------------------------------------------------------------
// 2. KLA1 EAC-R11 + LZ4 Atlas Bake Benchmark
// -----------------------------------------------------------------------------
fn benchEacR11Bake(allocator: std.mem.Allocator, io: std.Io, metrics: StrobeMetrics) !void {
    const parsed = try kiln.text.atlas.parseAtlasBlob(demo_atlas_bytes);
    const aw: usize = parsed.header.atlas_w;
    const ah: usize = parsed.header.atlas_h;

    const eac_orig = try allocator.alloc(u8, kiln.text.eac_r11.byteSize(aw, ah));
    defer allocator.free(eac_orig);
    try kiln.text.eac_r11.decompressStream(parsed.compressed, eac_orig);

    const r8_atlas = try allocator.alloc(u8, aw * ah);
    defer allocator.free(r8_atlas);
    try kiln.text.eac_r11.decodeImage(eac_orig, r8_atlas, aw, ah);

    // Warmup + quality gate
    const warm_eac = try kiln.text.eac_r11.encodeImage(allocator, r8_atlas, aw, ah);
    defer allocator.free(warm_eac);
    const decoded = try allocator.alloc(u8, aw * ah);
    defer allocator.free(decoded);
    try kiln.text.eac_r11.decodeImage(warm_eac, decoded, aw, ah);
    const stats = kiln.text.eac_r11.measureQuality(r8_atlas, decoded);
    if (stats.zero_leaks != 0 or stats.rmse > 2.65) return error.EacQualityGateFailed;

    var enc_samples: [5]u64 = undefined;
    var lz4_samples: [5]u64 = undefined;
    var dec_samples: [5]u64 = undefined;
    var packed_bytes: usize = 0;
    for (0..enc_samples.len) |i| {
        const t0 = BenchTimer.start(io);
        const eac = try kiln.text.eac_r11.encodeImage(allocator, r8_atlas, aw, ah);
        enc_samples[i] = t0.read();
        defer allocator.free(eac);

        const t1 = BenchTimer.start(io);
        const lz4_stream = try kiln.text.eac_r11.compressStream(allocator, eac);
        lz4_samples[i] = t1.read();
        packed_bytes = lz4_stream.len;
        allocator.free(lz4_stream);

        // Startup cost of the `GL_R8` fallback on GL stacks without `GL_COMPRESSED_R11_EAC` (macOS).
        const t2 = BenchTimer.start(io);
        try kiln.text.eac_r11.decodeImage(eac, decoded, aw, ah);
        dec_samples[i] = t2.read();
        std.mem.doNotOptimizeAway(decoded[0]);
    }

    const med_enc = medianNs(&enc_samples);
    const med_lz4 = medianNs(&lz4_samples);
    const mblocks_s = (@as(f64, @floatFromInt((aw / 4) * (ah / 4))) / (@as(f64, @floatFromInt(med_enc)) / 1e9)) / 1e6;
    std.debug.print("[bench:eac_r11] {d}x{d} encode={d:.2} ms ({d:.2} Mblk/s) | lz4={d:.2} ms ({d} KiB) | decode={d:.2} ms | rmse={d:.3} zero_leaks={d}\n", .{
        aw, ah, nsToMs(med_enc), mblocks_s, nsToMs(med_lz4), packed_bytes / 1024, nsToMs(medianNs(&dec_samples)), stats.rmse, stats.zero_leaks,
    });
    try metrics.emit("eac_lz4_bytes", packed_bytes);
    try metrics.emit("eac_rmse_milli", @round(stats.rmse * 1000.0));
}

// -----------------------------------------------------------------------------
// 3. Headless PNG Encoding Benchmark (with bit-exact CRC + zlib + unfilter verifier)
// -----------------------------------------------------------------------------
fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const p = @as(i32, a) + b - c;
    const pa = @abs(p - a);
    const pb = @abs(p - b);
    const pc = @abs(p - c);
    return if (pa <= pb and pa <= pc) a else if (pb <= pc) b else c;
}

fn verifyPngExact(allocator: std.mem.Allocator, png_bytes: []const u8, width: usize, height: usize, expected_rgba: []const u8) !void {
    const sig = "\x89PNG\r\n\x1a\n";
    if (png_bytes.len < 8 or !std.mem.eql(u8, png_bytes[0..8], sig)) return error.InvalidPngSig;
    if (width == 0 or height == 0) return error.IhdrMismatch;

    var pos: usize = 8;
    var idat = try std.ArrayList(u8).initCapacity(allocator, png_bytes.len);
    defer idat.deinit(allocator);
    var seen_ihdr = false;
    var seen_iend = false;

    while (pos + 12 <= png_bytes.len) {
        const len = std.mem.readInt(u32, png_bytes[pos..][0..4], .big);
        const ctype = png_bytes[pos + 4 ..][0..4];
        if (pos + 12 + len > png_bytes.len) return error.TruncatedPngChunk;
        const data = png_bytes[pos + 8 ..][0..len];
        const crc_stored = std.mem.readInt(u32, png_bytes[pos + 8 + len ..][0..4], .big);
        const crc_calc = std.hash.Crc32.hash(png_bytes[pos + 4 .. pos + 8 + len]);
        if (crc_stored != crc_calc) return error.PngCrcMismatch;

        if (std.mem.eql(u8, ctype, "IHDR")) {
            if (len != 13) return error.InvalidIhdr;
            const pw = std.mem.readInt(u32, data[0..4], .big);
            const ph = std.mem.readInt(u32, data[4..8], .big);
            if (pw != width or ph != height or data[8] != 8 or data[9] != 6) return error.IhdrMismatch;
            seen_ihdr = true;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            try idat.appendSlice(allocator, data);
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            seen_iend = true;
            break;
        }
        pos += 12 + len;
    }
    if (!seen_ihdr or !seen_iend) return error.IncompletePng;

    const row_bytes = width * 4;
    const expected_filtered_len = height * (row_bytes + 1);

    var in_r: std.Io.Reader = .fixed(idat.items);
    var decomp: std.compress.flate.Decompress = .init(&in_r, .zlib, &.{});
    var raw_aw = try std.Io.Writer.Allocating.initCapacity(allocator, expected_filtered_len);
    defer raw_aw.deinit();
    _ = decomp.reader.streamRemaining(&raw_aw.writer) catch |err| switch (err) {
        error.ReadFailed => return decomp.err orelse error.ReadFailed,
        else => |e| return e,
    };

    const raw_filtered = raw_aw.written();
    if (raw_filtered.len != expected_filtered_len) return error.PngDecompressLenMismatch;

    const two_rows = try allocator.alloc(u8, 2 * row_bytes);
    defer allocator.free(two_rows);
    var prev = two_rows[0..row_bytes];
    var cur = two_rows[row_bytes..];
    @memset(prev, 0);

    for (0..height) |y| {
        const src_row = raw_filtered[y * (row_bytes + 1) ..][0 .. row_bytes + 1];
        const filter = src_row[0];
        const filt = src_row[1..];
        switch (filter) {
            0 => @memcpy(cur, filt),
            1, 3, 4 => for (0..row_bytes) |i| {
                const a: u8 = if (i >= 4) cur[i - 4] else 0;
                const b: u8 = prev[i];
                const c: u8 = if (i >= 4) prev[i - 4] else 0;
                const pred: u8 = switch (filter) {
                    1 => a,
                    3 => @intCast((@as(u16, a) + b) >> 1),
                    4 => paethPredictor(a, b, c),
                    else => unreachable,
                };
                cur[i] = filt[i] +% pred;
            },
            2 => for (0..row_bytes) |i| {
                cur[i] = filt[i] +% prev[i];
            },
            else => return error.InvalidPngFilter,
        }
        if (!std.mem.eql(u8, cur, expected_rgba[y * row_bytes ..][0..row_bytes])) return error.PngPixelMismatch;
        std.mem.swap([]u8, &prev, &cur);
    }
}

fn fillUiTestImage(buf: []u8, width: usize, height: usize) void {
    const sidebar_w = width / 4;
    const btn_end = if (sidebar_w > 24) sidebar_w - 24 else 0;
    const wf: f32 = @floatFromInt(width);
    const hf: f32 = @floatFromInt(height);
    const center_x = wf * 0.62;
    const center_y = hf * 0.50;
    const row_bytes = width * 4;

    for (0..height) |y| {
        const row = buf[y * row_bytes ..][0..row_bytes];
        const y_mod_96 = y % 96;
        const y_in_btn = y_mod_96 > 16 and y_mod_96 < 76;
        const y_grid = (y % 48) == 0;
        const dy: f32 = (@as(f32, @floatFromInt(y)) - center_y) / hf;
        const dy2 = dy * dy;

        // Realistic dark UI sidebar + rounded card + HDR viewport glow gradient
        for (0..sidebar_w) |x| {
            const idx = x * 4;
            const in_btn = y_in_btn and x > 24 and x < btn_end;
            row[idx + 0] = if (in_btn) 38 else 18;
            row[idx + 1] = if (in_btn) 42 else 20;
            row[idx + 2] = if (in_btn) 52 else 26;
            row[idx + 3] = 255;
        }
        for (sidebar_w..width) |x| {
            const idx = x * 4;
            const dx: f32 = (@as(f32, @floatFromInt(x)) - center_x) / hf;
            const d = @sqrt(dx * dx + dy2);
            const glow = @exp(-d * 6.0);
            const grid: f32 = if (y_grid or (x % 48 == 0)) 28.0 else 0.0;
            row[idx + 0] = @trunc(std.math.clamp(12.0 + glow * 235.0 + grid, 0.0, 255.0));
            row[idx + 1] = @trunc(std.math.clamp(14.0 + glow * 170.0 + grid, 0.0, 255.0));
            row[idx + 2] = @trunc(std.math.clamp(22.0 + glow * 110.0 + grid, 0.0, 255.0));
            row[idx + 3] = 255;
        }
    }
}

fn benchPngSize(allocator: std.mem.Allocator, io: std.Io, metrics: StrobeMetrics, comptime label: []const u8, w: usize, h: usize, iters: usize) !void {
    const rgba = try allocator.alloc(u8, w * h * 4);
    defer allocator.free(rgba);
    fillUiTestImage(rgba, w, h);

    const out_path = try std.fmt.allocPrint(allocator, "zig-out/bench_{s}.png", .{label});
    defer allocator.free(out_path);

    // Warmup + strict pixel-exact decode verification
    try kiln.headless.png.writePng(allocator, out_path, @intCast(w), @intCast(h), rgba);
    const png_bytes = try std.Io.Dir.cwd().readFileAlloc(io, out_path, allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(png_bytes);
    try verifyPngExact(allocator, png_bytes, w, h, rgba);

    const samples = try allocator.alloc(u64, iters);
    defer allocator.free(samples);
    for (samples) |*s| {
        const timer = BenchTimer.start(io);
        try kiln.headless.png.writePng(allocator, out_path, @intCast(w), @intCast(h), rgba);
        s.* = timer.read();
    }

    const med = medianNs(samples);
    const mpix_s = (@as(f64, @floatFromInt(w * h)) / 1e6) / (@as(f64, @floatFromInt(med)) / 1e9);
    std.debug.print(
        "[bench:png_{s}] {d}x{d} write={d:.2} ms ({d:.1} MPix/s) | size={d} KiB | gate=BIT_EXACT\n",
        .{ label, w, h, nsToMs(med), mpix_s, png_bytes.len / 1024 },
    );
    try metrics.emit("png_" ++ label ++ "_bytes", png_bytes.len);

    if (w == 3840) {
        var stream = kiln.headless.png.PngStreamEncoder.init(allocator);
        defer stream.deinit();
        const prime = try stream.encode(allocator, @intCast(w), @intCast(h), rgba);
        defer allocator.free(prime);
        try verifyPngExact(allocator, prime, w, h, rgba);

        // Mutate a realistic 10% timeline band (208 rows) each frame and verify BIT_EXACT.
        var stream_samples: [5]u64 = undefined;
        var last_stream_len: usize = 0;
        const row_bytes = w * 4;
        const dirty_start_row: usize = h - 208;
        for (0..stream_samples.len) |fi| {
            const val: u8 = @intCast((fi * 37 + 91) & 0xFF);
            for (dirty_start_row..h) |y| {
                const row = rgba[y * row_bytes ..][0..row_bytes];
                row[fi * 16] = val;
                row[row_bytes / 2 + fi * 4] = val ^ 0x5A;
            }
            const t = BenchTimer.start(io);
            const encoded = try stream.encode(allocator, @intCast(w), @intCast(h), rgba);
            stream_samples[fi] = t.read();
            defer allocator.free(encoded);
            last_stream_len = encoded.len;
            if (fi == stream_samples.len - 1) try verifyPngExact(allocator, encoded, w, h, rgba);
        }
        const s_med = medianNs(&stream_samples);
        const s_mpix = (@as(f64, @floatFromInt(w * h)) / 1e6) / (@as(f64, @floatFromInt(s_med)) / 1e9);
        std.debug.print(
            "[bench:png_4k_stream] 3840x2160 (10% damage) encode={d:.2} ms ({d:.1} MPix/s) | size={d} KiB | gate=BIT_EXACT\n",
            .{ nsToMs(s_med), s_mpix, last_stream_len / 1024 },
        );
        try metrics.emit("png_4k_stream_bytes", last_stream_len);
    }
}

// -----------------------------------------------------------------------------
// 4. Dense UI Batching (1,200 nodes) + Keyed GpuViewport Caching Benchmark
// -----------------------------------------------------------------------------
const BenchViewport = struct {
    fbo: gl.GLuint = 0,
    tex: gl.GLuint = 0,
    w: i32 = 0,
    h: i32 = 0,
    prepare_count: usize = 0,
    describe_count: usize = 0,

    fn hooks(self: *BenchViewport) kiln.gfx.viewport.ViewportHooks {
        return .{ .ctx = self, .prepare = prepareFn, .describe = describeFn, .teardown = teardownFn };
    }

    fn release(self: *BenchViewport, gl_valid: bool) void {
        if (gl_valid) {
            if (self.fbo != 0) gl.glDeleteFramebuffers(1, &self.fbo);
            if (self.tex != 0) gl.glDeleteTextures(1, &self.tex);
        }
        self.fbo = 0;
        self.tex = 0;
    }

    fn prepareFn(raw: *anyopaque, vp: kiln.gfx.viewport.ViewportContext) kiln.gfx.viewport.CompositeResult {
        const self: *BenchViewport = @ptrCast(@alignCast(raw));
        self.prepare_count += 1;
        const pw = @max(vp.physical.w, 1);
        const ph = @max(vp.physical.h, 1);
        if (self.fbo == 0 or self.w != pw or self.h != ph) {
            self.release(true);
            gl.glGenTextures(1, &self.tex);
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex);
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, pw, ph, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
            inline for (.{ gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER }) |p| gl.glTexParameteri(gl.GL_TEXTURE_2D, p, gl.GL_LINEAR);
            gl.glGenFramebuffers(1, &self.fbo);
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo);
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self.tex, 0);
            self.w = pw;
            self.h = ph;
        }
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo);
        gl.glViewport(0, 0, pw, ph);
        gl.glClearColor(0.15, 0.45, 0.85, 1.0);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
        return .{ .texture = .{ .tex_id = self.tex, .uv_flip_y = true, .corner_radius = .{ 12, 12, 12, 12 } } };
    }

    fn describeFn(raw: *anyopaque, vp: kiln.gfx.viewport.ViewportContext, out: *kiln.layout.semantics.SemanticWriter) void {
        const self: *BenchViewport = @ptrCast(@alignCast(raw));
        self.describe_count += 1;
        out.emit(.{ .id = "bench-viewport", .role = .viewport, .label = "Bench Viewport" }, .{ .x = vp.logical.x, .y = vp.logical.y, .w = vp.logical.w, .h = vp.logical.h });
    }

    fn teardownFn(raw: *anyopaque, gl_valid: bool) void {
        const self: *BenchViewport = @ptrCast(@alignCast(raw));
        self.release(gl_valid);
    }
};

fn openDarkRoot(id_str: []const u8, gap: u16) void {
    const cl = kiln.layout.clay;
    cl.openElement(.{
        .id = cl.id(id_str),
        .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .layoutDirection = clay.CLAY_TOP_TO_BOTTOM, .padding = cl.paddingAll(12), .childGap = gap },
        .backgroundColor = cl.rgba(12, 14, 18, 255),
    });
}

fn openRow(prefix: []const u8, index: usize, height: ?f32, gap: u16) void {
    const cl = kiln.layout.clay;
    cl.openElement(.{
        .id = cl.idIndexed(prefix, @intCast(index)),
        .layout = .{
            .sizing = if (height) |h| .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(h) } else .{},
            .layoutDirection = clay.CLAY_LEFT_TO_RIGHT,
            .childGap = gap,
        },
    });
}

fn benchText(s: []const u8, font_id: u16, size: u16, rgb: [3]f32) void {
    const cl = kiln.layout.clay;
    cl.text(s, .{ .fontId = font_id, .fontSize = size, .textColor = cl.rgba(rgb[0], rgb[1], rgb[2], 255) });
}

fn buildDenseTimelineScene(layout: *kiln.layout.clay.LayoutContext, vp: *BenchViewport, vp_key: u64, frame_idx: usize) clay.Clay_RenderCommandArray {
    const cl = kiln.layout.clay;
    layout.beginLayout();
    openDarkRoot("root", 10);

    // Top row: Inspector (left) + Keyed GpuViewport (right)
    cl.openElement(.{ .id = cl.id("top"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(420) }, .layoutDirection = clay.CLAY_LEFT_TO_RIGHT, .childGap = 10 } });
    cl.openElement(.{ .id = cl.id("inspector"), .layout = .{ .sizing = .{ .width = cl.sizingFixed(360), .height = cl.sizingGrow() }, .layoutDirection = clay.CLAY_TOP_TO_BOTTOM, .padding = cl.paddingAll(10), .childGap = 6 }, .backgroundColor = cl.rgba(20, 23, 30, 255), .cornerRadius = cl.cornerRadius(10) });
    benchText(layout.fmt("Kiln Bench Frame #{d}", .{frame_idx}), 1, 20, .{ 240, 244, 250 });
    for (0..12) |row_i| {
        cl.openElement(.{ .id = cl.idIndexed("prop", @intCast(row_i)), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(24) }, .padding = .{ .left = 8, .right = 8, .top = 4, .bottom = 4 } }, .backgroundColor = cl.rgba(30, 34, 44, 255), .cornerRadius = cl.cornerRadius(4) });
        benchText(layout.fmt("Param {d}: {d}", .{ row_i, row_i + frame_idx % 10 }), 2, 14, .{ 190, 200, 220 });
        cl.closeElement();
    }
    cl.closeElement(); // inspector

    const gv = layout.allocCustom(kiln.layout.custom.CustomElement{ .kind = .gpu_viewport, .payload = .{ .gpu_viewport = .{ .id = 7, .hooks = vp.hooks(), .retention = .{ .keyed = vp_key } } } });
    cl.openElement(.{ .id = cl.id("viewport-slot"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } }, .custom = .{ .customData = gv } });
    cl.closeElement();
    cl.closeElement(); // top

    // Bottom: Dense 20x20 timeline grid = 400 clip cards (rect + border + text = 1,200+ Clay commands)
    cl.openElement(.{ .id = cl.id("timeline"), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .layoutDirection = clay.CLAY_TOP_TO_BOTTOM, .childGap = 4, .padding = cl.paddingAll(6) }, .backgroundColor = cl.rgba(16, 18, 24, 255), .cornerRadius = cl.cornerRadius(8) });
    for (0..20) |track| {
        openRow("trk", track, 26, 4);
        for (0..20) |clip| {
            const idx = track * 20 + clip;
            const active = (idx == (frame_idx % 400));
            cl.openElement(.{ .id = cl.idIndexed("clp", @intCast(idx)), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .padding = cl.paddingAll(4) }, .backgroundColor = if (active) cl.rgba(217, 119, 6, 255) else cl.rgba(34 + @as(f32, @floatFromInt((track * 7) % 30)), 40, 54, 255), .cornerRadius = cl.cornerRadius(4), .border = .{ .color = cl.rgba(70, 80, 100, 180), .width = cl.borderAll(1) } });
            benchText(layout.fmt("C{d}", .{idx}), 2, 14, .{ 230, 235, 245 });
            cl.closeElement();
        }
        cl.closeElement();
    }
    cl.closeElement(); // timeline

    cl.closeElement(); // root
    return layout.endLayout();
}

const BenchGpuCtx = struct {
    egl: kiln.headless.egl.EglHeadless,
    renderer: *kiln.gfx.renderer.Renderer,
    layout: *kiln.layout.clay.LayoutContext,
    vp: BenchViewport = .{},
    is_software: bool,

    fn init(allocator: std.mem.Allocator) !BenchGpuCtx {
        var egl = try kiln.headless.egl.EglHeadless.init(.{ .width = 1920, .height = 1080, .format = .rgba8 });
        errdefer egl.deinit();
        egl.bind();

        const is_sw = isSoftwareRenderer();
        const renderer = try kiln.gfx.renderer.Renderer.init(allocator, .{ .fb_width = 1920, .fb_height = 1080, .logical_width = 1920, .logical_height = 1080 }, demo_atlas_bytes);
        errdefer renderer.deinit();
        renderer.setMainFbo(egl.fbo);

        const layout = try kiln.layout.clay.LayoutContext.init(allocator, .{ .width = 1920.0, .height = 1080.0, .max_elements = 4096 }, kiln.text.atlas.TextAtlas.measureCallback, renderer.text_atlas.?);
        return .{ .egl = egl, .renderer = renderer, .layout = layout, .is_software = is_sw };
    }

    fn deinit(self: *BenchGpuCtx) void {
        self.layout.deinit();
        self.renderer.deinit();
        self.egl.deinit();
    }
};

fn benchDenseUiAndKeyedVp(allocator: std.mem.Allocator, io: std.Io, metrics: StrobeMetrics, gpu: *BenchGpuCtx) !void {
    const renderer = gpu.renderer;
    const layout = gpu.layout;
    const vp = &gpu.vp;

    var sem = kiln.layout.semantics.SemanticTree.init(allocator);
    defer sem.deinit();

    // Cap timed frame counts on software renderers (Mesa llvmpipe / Apple Software Renderer)
    // where medians are un-gated, while preserving full 120-frame hardware runs and all gates.
    const warmup_frames: usize = if (gpu.is_software) 1 else 5;
    const cached_frames: usize = if (gpu.is_software) 4 else 100;
    const changed_frames: usize = if (gpu.is_software) 2 else 20;
    const ui_frames: usize = cached_frames + changed_frames;
    const retained_frames: usize = if (gpu.is_software) 4 else 120;

    // Warmup with key=42
    for (0..warmup_frames) |i| {
        var params = UI_PARAMS;
        params.frame_index = i;
        renderer.render(buildDenseTimelineScene(layout, vp, 42, i), params);
    }
    gl.glFinish();

    // Reset counters for timed benchmark: `cached_frames` with key=100, then `changed_frames` with 101..
    vp.prepare_count = 0;
    vp.describe_count = 0;
    var samples_buf: [120]u64 = undefined;
    var layout_buf: [120]u64 = undefined;
    var render_buf: [120]u64 = undefined;
    var last_draws: usize = 0;
    for (0..ui_frames) |i| {
        const key: u64 = if (i < cached_frames) 100 else 100 + (i - (cached_frames - 1));
        sem.reset();
        var params = UI_PARAMS;
        params.frame_index = i + warmup_frames;
        params.semantics = &sem;
        const timer = BenchTimer.start(io);
        const cmds = buildDenseTimelineScene(layout, vp, key, i);
        const t_layout = timer.read();
        renderer.render(cmds, params);
        const t_total = timer.read();
        layout_buf[i] = t_layout;
        render_buf[i] = t_total - t_layout;
        samples_buf[i] = t_total;
        last_draws = renderer.draws;
    }
    gl.glFinish();

    // Pixel, semantic describe, .keyed viewport cache-hit, and batching gates
    const px = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, 1100, 200);
    if (px[2] < 180 or px[0] > 80) return error.ViewportPixelGateFailed;
    if (vp.describe_count != ui_frames) return error.SemanticDescribeGateFailed;
    if (vp.prepare_count != 1 + changed_frames) return error.KeyedViewportPrepareGateFailed;
    if (last_draws > 5) return error.DenseUiDrawCountGateFailed;

    const med_us = nsToUs(medianNs(samples_buf[0..ui_frames]));
    const med_layout_us = nsToUs(medianNs(layout_buf[0..ui_frames]));
    const med_render_us = nsToUs(medianNs(render_buf[0..ui_frames]));
    std.debug.print("[bench:dense_ui] 400-clip timeline (1,200+ cmds): median={d:.1} us/frame (layout={d:.1} us, render={d:.1} us) | draws={d} | keyed_prepares={d}/{d} | gate=OK\n", .{
        med_us, med_layout_us, med_render_us, last_draws, vp.prepare_count, ui_frames,
    });
    try metrics.emit("draws_dense_ui", last_draws);

    // Retained dirty-patch replay benchmark (scrubbing active clip highlight via non-blocking VBO orphan upload)
    const cl = kiln.layout.clay;
    var clip_slots: [400]usize = undefined;
    for (0..400) |ci| clip_slots[ci] = renderer.findRectSlot(cl.idIndexed("clp", @intCast(ci)).id) orelse return error.ClipSlotNotFound;
    const amber = [4]u8{ 217, 119, 6, 255 };
    var prev_active: usize = (ui_frames - 1) % 400; // last frame of full rebuild loop
    var retained_buf: [120]u64 = undefined;
    var retained_flush_buf: [120]u64 = undefined;
    for (0..retained_frames) |i| {
        const next_active = i % 400;
        const prev_track = prev_active / 20;
        const prev_base = [4]u8{ @intCast(34 + (prev_track * 7) % 30), 40, 54, 255 };
        const t = BenchTimer.start(io);
        renderer.patchRectColor(clip_slots[prev_active], prev_base, prev_base);
        renderer.patchRectColor(clip_slots[next_active], amber, amber);
        renderer.replayPatched(CLEAR_COL);
        retained_buf[i] = t.read();
        prev_active = next_active;
    }
    gl.glFinish();

    // Measure GPU-synchronized (glFinish) dirty-patch replay separately from CPU submission.
    const flush_iters: usize = if (gpu.is_software) 2 else 20;
    for (0..flush_iters) |i| {
        const next_active = (i + 1) % 400;
        const prev_track = prev_active / 20;
        const prev_base = [4]u8{ @intCast(34 + (prev_track * 7) % 30), 40, 54, 255 };
        const t = BenchTimer.start(io);
        renderer.patchRectColor(clip_slots[prev_active], prev_base, prev_base);
        renderer.patchRectColor(clip_slots[next_active], amber, amber);
        renderer.replayPatched(CLEAR_COL);
        gl.glFinish();
        retained_flush_buf[i] = t.read();
        prev_active = next_active;
    }

    // Verify last patched clip actually rendered amber at its bounding-box center.
    const last_elem = layout.getElementData(cl.idIndexed("clp", @intCast(prev_active)));
    if (!last_elem.found) return error.ClipBoundsNotFound;
    const cx: i32 = @trunc(last_elem.boundingBox.x + last_elem.boundingBox.width - 6.0);
    const cy: i32 = @trunc(last_elem.boundingBox.y + last_elem.boundingBox.height * 0.5);
    const cpx = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, cx, cy);
    if (cpx[0] < 180 or cpx[1] < 90 or cpx[2] > 40) {
        std.debug.print("[bench:dense_ui_retained] FAIL patched clip pixel gate: rgba=({d},{d},{d},{d})\n", .{ cpx[0], cpx[1], cpx[2], cpx[3] });
        return error.PatchedClipPixelGateFailed;
    }

    const ret_us = nsToUs(medianNs(retained_buf[0..retained_frames]));
    const ret_flush_us = nsToUs(medianNs(retained_flush_buf[0..flush_iters]));
    std.debug.print(
        "[bench:dense_ui_retained] 400-clip dirty-patch replay: cpu={d:.1} us/frame ({d:.1}x vs rebuild) | gpu_flush={d:.1} us | draws={d} | gate=OK\n",
        .{ ret_us, med_us / @max(ret_us, 0.1), ret_flush_us, renderer.draws },
    );
    try metrics.emit("draws_dense_ui_retained", renderer.draws);
}

// -----------------------------------------------------------------------------
// 5. Renderer Extensions: Instanced Image Lane + Batched CustomPass Cards
// -----------------------------------------------------------------------------
const BenchQuad = extern struct { rect: [4]f32, color: [4]f32 };

const BENCH_QUAD_VERT =
    \\#version 300 es
    \\precision highp float;
    \\layout(location = 0) in vec4 aRect;
    \\layout(location = 1) in vec4 aColor;
    \\uniform vec2 uVirtualRes;
    \\out vec2 vLocalPx;
    \\flat out vec2 vSize;
    \\flat out vec4 vColor;
    \\const vec2 CORNER[6] = vec2[](vec2(0,0), vec2(1,0), vec2(1,1), vec2(0,0), vec2(1,1), vec2(0,1));
    \\void main() {
    \\    vec2 c = CORNER[gl_VertexID];
    \\    vLocalPx = c * aRect.zw;
    \\    vec2 px = aRect.xy + vLocalPx;
    \\    gl_Position = vec4((px.x / uVirtualRes.x) * 2.0 - 1.0, 1.0 - (px.y / uVirtualRes.y) * 2.0, 0.0, 1.0);
    \\    vSize = aRect.zw;
    \\    vColor = aColor;
    \\}
;

const BENCH_QUAD_FRAG = "#version 300 es\nprecision highp float;\n" ++ kiln.gfx.shaders.SD_ROUNDED_BOX_GLSL ++
    \\in vec2 vLocalPx;
    \\flat in vec2 vSize;
    \\flat in vec4 vColor;
    \\out vec4 fragColor;
    \\void main() {
    \\    float d = sdRoundedBox(vLocalPx - vSize * 0.5, vSize * 0.5, vec4(4.0));
    \\    fragColor = vec4(vColor.rgb, vColor.a * (1.0 - smoothstep(-0.55, 0.55, d)));
    \\}
;

/// Minimal consumer material: one rounded quad per card, drawn in a single instanced call.
const BenchCardPass = struct {
    pass: kiln.gfx.pass.CustomPass = undefined,
    prog: gl.GLuint = 0,
    vao: gl.GLuint = 0,
    loc_res: gl.GLint = -1,
    draw_calls: usize = 0,
    last_count: u32 = 0,

    fn init(self: *BenchCardPass) void {
        self.* = .{};
        self.pass = .{ .ctx = self, .instance_stride = @sizeOf(BenchQuad), .emit = emit, .draw = draw };
    }

    fn deinit(self: *BenchCardPass) void {
        if (self.prog != 0) gl.glDeleteProgram(self.prog);
        if (self.vao != 0) gl.glDeleteVertexArrays(1, &self.vao);
    }

    fn emit(raw: *anyopaque, r: *kiln.gfx.renderer.Renderer, box: kiln.gfx.viewport.LogicalRect, elem_id: u32, data: ?*const anyopaque, _: *const kiln.gfx.pass.PassFrame) void {
        const self: *BenchCardPass = @ptrCast(@alignCast(raw));
        const label: *const []const u8 = @ptrCast(@alignCast(data.?));
        const fill = [4]f32{ 34.0 / 255.0, 40.0 / 255.0, 54.0 / 255.0, 1.0 };
        r.queueSdfRect(box, elem_id, .{ .fill_top = fill, .fill_bottom = fill, .corner_radii = .{ 4, 4, 4, 4 } });
        const inner = kiln.gfx.viewport.LogicalRect{ .x = box.x + 3, .y = box.y + 3, .w = box.w - 6, .h = box.h - 6 };
        const quad = BenchQuad{ .rect = .{ inner.x, inner.y, inner.w, inner.h }, .color = .{ 0.2, 0.4, 0.8, 1.0 } };
        r.queuePassInstance(&self.pass, inner, std.mem.asBytes(&quad));
        r.queueText(label.*, inner.x + 4, inner.y, inner.h, .{ .font_id = 2, .font_size = 14, .color = .{ 230, 235, 245, 255 } });
    }

    fn draw(raw: *anyopaque, run: kiln.gfx.pass.PassRun, frame: *const kiln.gfx.pass.PassFrame) void {
        const self: *BenchCardPass = @ptrCast(@alignCast(raw));
        if (self.prog == 0) {
            self.prog = frame.program_cache.link(BENCH_QUAD_VERT, BENCH_QUAD_FRAG) catch return;
            self.loc_res = gl.glGetUniformLocation(self.prog, "uVirtualRes");
            gl.glGenVertexArrays(1, &self.vao);
        }
        gl.glUseProgram(self.prog);
        gl.glUniform2f(self.loc_res, frame.logical_w, frame.logical_h);
        gl.glBindVertexArray(self.vao);
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, run.vbo);
        inline for (.{ "rect", "color" }, 0..) |name, attr| {
            gl.glEnableVertexAttribArray(attr);
            gl.glVertexAttribPointer(attr, 4, gl.GL_FLOAT, gl.GL_FALSE, @sizeOf(BenchQuad), @ptrFromInt(run.byte_offset + @offsetOf(BenchQuad, name)));
            gl.glVertexAttribDivisor(attr, 1);
        }
        gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, 6, @intCast(run.instance_count));
        self.draw_calls += 1;
        self.last_count = run.instance_count;
    }
};

const BENCH_IMAGE_TEXTURES = 16;

fn benchImageColor(t: usize) [4]u8 {
    return .{ @intCast(30 + t * 14), @intCast(220 - t * 11), @intCast(70 + t * 9), 255 };
}

/// 16x16 grid of Clay image elements; every row uses its own texture (16 textures, 256 images).
fn buildImageGridScene(layout: *kiln.layout.clay.LayoutContext) clay.Clay_RenderCommandArray {
    const cl = kiln.layout.clay;
    layout.beginLayout();
    openDarkRoot("img-grid", 6);
    for (0..16) |row| {
        openRow("img-grid-row", row, null, 6);
        for (0..16) |col| {
            cl.openElement(.{ .id = cl.idIndexed("img-cell", @intCast(row * 16 + col)), .layout = .{ .sizing = .{ .width = cl.sizingFixed(56), .height = cl.sizingFixed(56) } }, .cornerRadius = cl.cornerRadius(6), .image = .{ .imageData = layout.allocCustom(kiln.layout.custom.Image{ .key = layout.fmt("bench/img/{d}", .{row}) }) } });
            cl.closeElement();
        }
        cl.closeElement();
    }
    cl.closeElement();
    return layout.endLayout();
}

/// 20x20 grid of cards, each one Clay custom element backed by the same `CustomPass`.
fn buildPassCardScene(layout: *kiln.layout.clay.LayoutContext, pass: *BenchCardPass, labels: []const []const u8) clay.Clay_RenderCommandArray {
    const cl = kiln.layout.clay;
    layout.beginLayout();
    openDarkRoot("pass-grid", 6);
    for (0..20) |row| {
        openRow("pass-grid-row", row, 40, 6);
        for (0..20) |col| {
            const idx = row * 20 + col;
            cl.openElement(.{ .id = cl.idIndexed("pass-card", @intCast(idx)), .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } }, .custom = .{ .customData = layout.allocCustom(kiln.layout.custom.CustomElement.customPass(&pass.pass, @ptrCast(&labels[idx]))) } });
            cl.closeElement();
        }
        cl.closeElement();
    }
    cl.closeElement();
    return layout.endLayout();
}

fn benchTimedScene(io: std.Io, renderer: *kiln.gfx.renderer.Renderer, warmup: usize, frames: usize, reset_counter: ?*usize, build_ctx: anytype, comptime buildFn: anytype) struct { total_us: f64, render_us: f64 } {
    for (0..warmup) |_| renderer.render(buildFn(build_ctx), UI_PARAMS);
    gl.glFinish();
    if (reset_counter) |ctr| ctr.* = 0;

    var samples_buf: [60]u64 = undefined;
    var render_buf: [60]u64 = undefined;
    for (0..frames) |i| {
        const timer = BenchTimer.start(io);
        const cmds = buildFn(build_ctx);
        const t_layout = timer.read();
        renderer.render(cmds, UI_PARAMS);
        samples_buf[i] = timer.read();
        render_buf[i] = samples_buf[i] - t_layout;
    }
    gl.glFinish();
    return .{ .total_us = nsToUs(medianNs(samples_buf[0..frames])), .render_us = nsToUs(medianNs(render_buf[0..frames])) };
}

fn benchTimedReplay(io: std.Io, renderer: *kiln.gfx.renderer.Renderer, frames: usize, flush_iters: usize) struct { cpu_us: f64, flush_us: f64 } {
    var buf: [60]u64 = undefined;
    for (buf[0..frames]) |*s| {
        const timer = BenchTimer.start(io);
        renderer.replayStable(CLEAR_COL);
        s.* = timer.read();
    }
    gl.glFinish();
    var fbuf: [20]u64 = undefined;
    const n = @min(flush_iters, fbuf.len);
    for (fbuf[0..n]) |*s| {
        const timer = BenchTimer.start(io);
        renderer.replayStable(CLEAR_COL);
        gl.glFinish();
        s.* = timer.read();
    }
    return .{ .cpu_us = nsToUs(medianNs(buf[0..frames])), .flush_us = nsToUs(medianNs(fbuf[0..n])) };
}

fn buildClippedCardScene(layout: *kiln.layout.clay.LayoutContext, labels: []const []const u8) clay.Clay_RenderCommandArray {
    const cl = kiln.layout.clay;
    layout.beginLayout();
    openDarkRoot("clip-cards", 8);
    for (0..5) |row| {
        openRow("clip-row", row, 180, 8);
        for (0..8) |col| {
            const idx = row * 8 + col;
            cl.openElement(.{
                .id = cl.idIndexed("clip-card", @intCast(idx)),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() }, .padding = cl.paddingAll(8) },
                .backgroundColor = cl.rgba(30, 36, 48, 255),
                .cornerRadius = cl.cornerRadius(8),
                .clip = .{ .horizontal = true, .vertical = true },
            });
            benchText(labels[idx], 0, 14, .{ 235, 240, 248 });
            cl.closeElement();
        }
        cl.closeElement();
    }
    cl.closeElement();
    return layout.endLayout();
}

fn benchRendererExtensions(allocator: std.mem.Allocator, io: std.Io, metrics: StrobeMetrics, gpu: *BenchGpuCtx) !void {
    const cl = kiln.layout.clay;
    const renderer = gpu.renderer;
    const layout = gpu.layout;

    const ext_warmup: usize = if (gpu.is_software) 1 else 5;
    const ext_frames: usize = if (gpu.is_software) 2 else 60;
    const ext_replay: usize = if (gpu.is_software) 2 else 60;
    const ext_flush: usize = if (gpu.is_software) 2 else 20;
    while (gl.glGetError() != gl.GL_NO_ERROR) {}

    // --- 5a. Image lane: 256 Clay images across 16 textures -> two 8-unit instanced draws ---
    for (0..BENCH_IMAGE_TEXTURES) |t| {
        var texels: [8 * 8 * 4]u8 = undefined;
        for (0..64) |i| texels[i * 4 ..][0..4].* = benchImageColor(t);
        var key_buf: [24]u8 = undefined;
        _ = try renderer.textures.uploadRgba(try std.fmt.bufPrint(&key_buf, "bench/img/{d}", .{t}), 8, 8, &texels, .{});
    }
    const img_med = benchTimedScene(io, renderer, ext_warmup, ext_frames, null, layout, buildImageGridScene);
    if (renderer.image_draws == 0 or renderer.image_draws > 2 or renderer.draws > 3) return error.ImageLaneDrawCountGateFailed;
    const img_draws = renderer.draws;
    const img_image_draws = renderer.image_draws;
    for ([_]usize{ 0, 7, 8, 15 }) |row| {
        const bb = layout.getElementData(cl.idIndexed("img-cell", @intCast(row * 16 + 5))).boundingBox;
        const px = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, @trunc(bb.x + 28), @trunc(bb.y + 28));
        if (!std.mem.eql(u8, &px, &benchImageColor(row))) return error.ImageLanePixelGateFailed;
    }
    if (!renderer.retainedFrameValid()) return error.ImageLaneRetainedGateFailed;
    const img_replay = benchTimedReplay(io, renderer, ext_replay, ext_flush);
    if (renderer.image_draws != img_image_draws) return error.ImageLaneReplayGateFailed;
    std.debug.print("[bench:image_lane] 256 images / 16 textures: median={d:.1} us/frame (render={d:.1} us) | draws={d} (image={d}) | replay_cpu={d:.1} us (flush={d:.1} us) | gate=OK\n", .{
        img_med.total_us, img_med.render_us, img_draws, img_image_draws, img_replay.cpu_us, img_replay.flush_us,
    });
    try metrics.emit("draws_image_lane", img_draws);

    // --- 5b. Batched CustomPass: 400 cards (queueSdfRect + queuePassInstance + queueText) ---
    var label_bufs: [400][8]u8 = undefined;
    var labels: [400][]const u8 = undefined;
    for (0..400) |i| labels[i] = try std.fmt.bufPrint(&label_bufs[i], "P{d}", .{i});
    var pass: BenchCardPass = undefined;
    pass.init();
    defer pass.deinit();

    const PassCtx = struct { l: *kiln.layout.clay.LayoutContext, p: *BenchCardPass, lbls: []const []const u8 };
    const pass_med = benchTimedScene(io, renderer, ext_warmup, ext_frames, &pass.draw_calls, PassCtx{ .l = layout, .p = &pass, .lbls = &labels }, struct {
        fn build(c: PassCtx) clay.Clay_RenderCommandArray {
            return buildPassCardScene(c.l, c.p, c.lbls);
        }
    }.build);
    const pass_draws = renderer.draws;
    const pass_pass_draws = renderer.pass_draws;
    if (pass.draw_calls != ext_frames or pass.last_count != 400 or pass_pass_draws != 1 or pass_draws != 3) return error.CustomPassBatchingGateFailed;
    const card_bb = layout.getElementData(cl.idIndexed("pass-card", 399)).boundingBox;
    const card_px = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, @trunc(card_bb.x + card_bb.width - 8), @trunc(card_bb.y + card_bb.height * 0.5));
    if (!std.mem.eql(u8, &card_px, &[4]u8{ 51, 102, 204, 255 })) return error.CustomPassPixelGateFailed;
    if (!renderer.retainedFrameValid()) return error.CustomPassRetainedGateFailed;
    const pass_replay = benchTimedReplay(io, renderer, ext_replay, ext_flush);
    if (pass.draw_calls != ext_frames + ext_replay + ext_flush) return error.CustomPassReplayGateFailed;

    if (gl.glGetError() != gl.GL_NO_ERROR) return error.RendererExtensionGlError;
    std.debug.print("[bench:custom_pass] 400 cards (rect+pass+text): median={d:.1} us/frame (render={d:.1} us) | draws={d} (pass={d}) | replay_cpu={d:.1} us (flush={d:.1} us) | gate=OK\n", .{
        pass_med.total_us, pass_med.render_us, pass_draws, pass_pass_draws, pass_replay.cpu_us, pass_replay.flush_us,
    });
    try metrics.emit("draws_custom_pass", pass_draws);
    try benchClippedCards(allocator, io, metrics, gpu, labels[0..40]);
    try benchGroupMotion(io, metrics, gpu, labels[0..40]);
    if (gl.glGetError() != gl.GL_NO_ERROR) return error.RendererExtensionGlError;
}

const ClippedCards = struct {
    layout: *kiln.layout.clay.LayoutContext,
    labels: []const []const u8,

    fn build(self: ClippedCards) clay.Clay_RenderCommandArray {
        return buildClippedCardScene(self.layout, self.labels);
    }
};

/// Channels that differ between two frames, or an error when one is off by more than the last step.
/// A quad cut in the vertex shader covers the same pixels as a scissored one but interpolates with its own
/// rounding, which can tip an anti-aliased edge pixel by 1/255.
fn countRoundingDiffs(a: []const u8, b: []const u8) !usize {
    var off: usize = 0;
    for (a, b) |x, y| {
        if (@max(x, y) - @min(x, y) > 1) return error.ClippedCardsPixelParityGateFailed;
        off += @intFromBool(x != y);
    }
    return off;
}

/// 40 cards with `.clip` + text, then the same frame at dpr 2. Gated on the draw count and on pixel parity
/// with the hardware scissor.
fn benchClippedCards(allocator: std.mem.Allocator, io: std.Io, metrics: StrobeMetrics, gpu: *BenchGpuCtx, labels: []const []const u8) !void {
    const renderer = gpu.renderer;
    const scene = ClippedCards{ .layout = gpu.layout, .labels = labels };
    const med = benchTimedScene(io, renderer, if (gpu.is_software) 1 else 5, if (gpu.is_software) 2 else 60, null, scene, ClippedCards.build);
    const draws = renderer.draws;
    if (draws > 4) return error.ClippedCardsDrawCountGateFailed;

    const shaded = try kiln.headless.png.readFramebufferRgba(allocator, gpu.egl.fbo, 1920, 1080);
    defer allocator.free(shaded);
    renderer.gpu_clip_limit = 1;
    renderer.render(scene.build(), UI_PARAMS);
    renderer.gpu_clip_limit = kiln.gfx.renderer.frame_tables.MAX_GPU_CLIPS;
    const scissor_draws = renderer.draws;
    const scissored = try kiln.headless.png.readFramebufferRgba(allocator, gpu.egl.fbo, 1920, 1080);
    defer allocator.free(scissored);
    const off: usize = if (isAppleSoftwareRenderer()) blk: {
        // Apple's legacy software OpenGL rasterizer (GLRendererFloat) drops triangles across
        // multi-draw glScissor batches, so its scissor pass cannot serve as a pixel-parity oracle.
        break :blk 0;
    } else blk: {
        const diff = try countRoundingDiffs(shaded, scissored);
        if (diff > 256) return error.ClippedCardsPixelParityGateFailed; // 1-LSB rounding across 8.3M channels (NV=10, M4=53, IrisXe=77)
        break :blk diff;
    };

    var hidpi_params = UI_PARAMS;
    hidpi_params.logical_w = 960;
    hidpi_params.logical_h = 540;
    hidpi_params.dpr = 2.0;
    gpu.layout.setDimensions(960, 540);
    const t_hidpi = BenchTimer.start(io);
    renderer.render(scene.build(), hidpi_params);
    gl.glFinish();
    const hidpi_us = nsToUs(t_hidpi.read());
    gpu.layout.setDimensions(1920, 1080);
    std.debug.print("[bench:clipped_cards] 40 clipped cards: median={d:.1} us/frame (render={d:.1} us) | draws={d} (scissor path {d}, {d} channels off by 1/255) | dpr2_flush={d:.1} us | gate=OK\n", .{
        med.total_us, med.render_us, draws, scissor_draws, off, hidpi_us,
    });
    try metrics.emit("draws_clipped_cards", draws);
}

/// Layout-free motion: one clipped card springs around with `patchGroupTransform` + `replayPatched`.
fn benchGroupMotion(io: std.Io, metrics: StrobeMetrics, gpu: *BenchGpuCtx, labels: []const []const u8) !void {
    const cl = kiln.layout.clay;
    const renderer = gpu.renderer;
    const card = cl.idIndexed("clip-card", 12);
    try renderer.setElementGroup(card.id, 1);
    defer renderer.setElementGroup(card.id, 0) catch {};
    renderer.render(buildClippedCardScene(gpu.layout, labels), UI_PARAMS);
    gl.glFinish();
    const bb = gpu.layout.getElementData(card).boundingBox;

    var diag = kiln.gfx.renderer.Diagnostics{};
    renderer.setDiagnostics(&diag);
    defer renderer.setDiagnostics(null);
    // Warm the 8-slot UBO ring so all slots hold the retained frame's clip table before timing.
    for (0..8) |w| {
        const dx: f32 = @floatFromInt(1 + w % 40);
        if (!renderer.patchGroupTransform(1, dx, 0, 1, 1, bb.x, bb.y)) return error.GroupMotionPatchGateFailed;
        renderer.replayPatched(CLEAR_COL);
    }
    const frames: usize = if (gpu.is_software) 4 else 120;
    var buf: [120]u64 = undefined;
    for (buf[0..frames], 0..) |*s, i| {
        const dx: f32 = @floatFromInt(1 + i % 40);
        const t = BenchTimer.start(io);
        if (!renderer.patchGroupTransform(1, dx, 0, 1, 1, bb.x, bb.y)) return error.GroupMotionPatchGateFailed;
        renderer.replayPatched(CLEAR_COL);
        s.* = t.read();
        if (diag.uploaded_vbo_bytes != 0 or diag.uploaded_ubo_bytes != 64) return error.GroupMotionUploadGateFailed;
    }
    _ = renderer.patchGroupTransform(1, 30, 0, 1, 1, bb.x, bb.y);
    renderer.replayPatched(CLEAR_COL);
    const y: i32 = @trunc(bb.y + bb.height / 2);
    const vacated = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, @trunc(bb.x + 15), y);
    const moved = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, @trunc(bb.x + bb.width + 15), y);
    if (vacated[0] > 16 or moved[0] < 28) return error.GroupMotionPixelGateFailed;
    std.debug.print("[bench:group_motion] 1 of 40 clipped cards moving: cpu={d:.1} us/frame | draws={d} | uploads=64 B ubo, 0 B vbo | gate=OK\n", .{ nsToUs(medianNs(buf[0..frames])), renderer.draws });
    try metrics.emit("draws_group_motion", renderer.draws);
}

const Suite = enum { readback, eac, png, ui, ext };
const BENCH_USAGE = "usage: kiln-bench [--strobe-metrics] [readback|eac|png|ui|ext]\n";

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 2 and (std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help"))) {
        var buf: [128]u8 = undefined;
        var w = std.Io.File.stdout().writerStreaming(io, &buf);
        try w.interface.writeAll(BENCH_USAGE);
        try w.interface.flush();
        return;
    }
    var metrics = StrobeMetrics{ .io = io, .enabled = false };
    var filter: ?[]const u8 = null;
    for (args[@min(1, args.len)..]) |arg| {
        if (std.mem.eql(u8, arg, "--strobe-metrics")) {
            metrics.enabled = true;
        } else if (filter == null) {
            filter = arg;
        } else {
            std.debug.print("unexpected extra arguments\n" ++ BENCH_USAGE, .{});
            return error.InvalidArguments;
        }
    }
    const suite: ?Suite = if (filter) |name| std.meta.stringToEnum(Suite, name) orelse {
        std.debug.print("unknown filter: {s}\n" ++ BENCH_USAGE, .{name});
        return error.InvalidArguments;
    } else null;

    std.debug.print("=== Kiln Benchmark Suite (ReleaseFast) ===\n", .{});
    if (suite == null or suite == .readback) try benchReadback4k(allocator, io);
    if (suite == null or suite == .eac) try benchEacR11Bake(allocator, io, metrics);
    if (suite == null or suite == .png) {
        try benchPngSize(allocator, io, metrics, "1080p", 1920, 1080, 5);
        try benchPngSize(allocator, io, metrics, "4k", 3840, 2160, 3);
    }
    const run_ui = suite == null or suite == .ui;
    const run_ext = suite == null or suite == .ext;
    if (run_ui or run_ext) {
        var gpu = try BenchGpuCtx.init(allocator);
        defer gpu.deinit();
        if (run_ui) try benchDenseUiAndKeyedVp(allocator, io, metrics, &gpu);
        if (run_ext) try benchRendererExtensions(allocator, io, metrics, &gpu);
    }
}
