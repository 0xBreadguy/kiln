//! Kiln Auto-Research Benchmark & Correctness Harness (`zig build bench`).
//! Runs deterministic ReleaseFast micro- and end-to-end benchmarks with strict
//! pixel/bit-exactness and RMSE/zero-leak gates across all 4 Kiln hot paths:
//!   1. 4K RGBA16F -> RGBA16LE readback conversion + Y-flip (`kiln.headless.readback`)
//!   2. KLA1 EAC-R11 + LZ4 atlas encoding (`kiln.text.eac_r11`)
//!   3. 1080p & 4K headless PNG encoding (`kiln.headless.png`)
//!   4. Dense 1,200-node Clay UI batching + `.keyed` GpuViewport caching (`kiln.gfx`)
const std = @import("std");
const kiln = @import("kiln");
const clay = kiln.layout.clay.c;
const gl = kiln.gfx.gl.c;
const demo_atlas_bytes = @embedFile("demo_atlas");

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

// -----------------------------------------------------------------------------
// 1. 4K RGBA16F -> RGBA16LE Readback Conversion Benchmark
// -----------------------------------------------------------------------------
fn refHalfToU16Le(h: f16) u16 {
    const f: f32 = std.math.clamp(@as(f32, @floatCast(h)), 0.0, 1.0);
    return std.mem.nativeToLittle(u16, @intFromFloat(@round(f * 65535.0)));
}

fn benchReadback4k(allocator: std.mem.Allocator) !void {
    // Exhaustive correctness check across all 65,536 possible f16 bit patterns (skipping NaN/Inf? Wait: check finite + Inf + negative + subnormal!)
    {
        var all_in: [65536]f16 = undefined;
        var all_out: [65536]u16 = undefined;
        for (0..65536) |bits| {
            const h: f16 = @bitCast(@as(u16, @intCast(bits)));
            all_in[bits] = if (std.math.isNan(h)) 0.0 else h;
        }
        kiln.headless.readback.convertHalfFloatToRgba16Le(&all_in, &all_out, 16384, 1, false);
        for (0..65536) |bits| {
            const expected = refHalfToU16Le(all_in[bits]);
            if (all_out[bits] != expected) {
                std.debug.print("[bench:readback] FAIL at f16 bits 0x{x:0>4}: got {d}, expected {d}\n", .{ bits, all_out[bits], expected });
                return error.ReadbackMismatch;
            }
        }
    }

    const w: usize = 3840;
    const h: usize = 2160;
    const elems = w * h * 4;
    const src = try allocator.alloc(f16, elems);
    defer allocator.free(src);
    const dst = try allocator.alloc(u16, elems);
    defer allocator.free(dst);

    // Realistic HDR frame with negative values, [0..1] gradients, and HDR > 1.0 highlights
    for (0..h) |y| {
        const fy: f32 = @as(f32, @floatFromInt(y)) / @as(f32, @floatFromInt(h));
        const row = src[y * w * 4 ..][0 .. w * 4];
        for (0..w) |x| {
            const fx: f32 = @as(f32, @floatFromInt(x)) / @as(f32, @floatFromInt(w));
            row[x * 4 + 0] = @floatCast(fx * 1.4 - 0.1);
            row[x * 4 + 1] = @floatCast(fy * 1.2);
            row[x * 4 + 2] = @floatCast(0.5 * (fx + fy));
            row[x * 4 + 3] = 1.0;
        }
    }

    // Warmup + Y-flip correctness verification on sampled pixels
    kiln.headless.readback.convertHalfFloatToRgba16Le(src.ptr, dst.ptr, w, h, true);
    for ([_]usize{ 0, 1, 7, 1080, 2159 }) |y| {
        const sy = h - 1 - y;
        for ([_]usize{ 0, 13, 1920, 3839 }) |x| {
            for (0..4) |c| {
                const got = dst[(y * w + x) * 4 + c];
                const exp = refHalfToU16Le(src[(sy * w + x) * 4 + c]);
                if (got != exp) return error.ReadbackFlipMismatch;
            }
        }
    }

    var flip_samples: [9]u64 = undefined;
    for (&flip_samples) |*s| {
        var timer = try std.time.Timer.start();
        kiln.headless.readback.convertHalfFloatToRgba16Le(src.ptr, dst.ptr, w, h, true);
        std.mem.doNotOptimizeAway(dst[0]);
        s.* = timer.read();
    }

    var noflip_samples: [9]u64 = undefined;
    for (&noflip_samples) |*s| {
        var timer = try std.time.Timer.start();
        kiln.headless.readback.convertHalfFloatToRgba16Le(src.ptr, dst.ptr, w, h, false);
        std.mem.doNotOptimizeAway(dst[0]);
        s.* = timer.read();
    }

    const total_bytes: f64 = @floatFromInt(elems * @sizeOf(f16) + elems * @sizeOf(u16));
    const med_flip = medianNs(&flip_samples);
    const med_noflip = medianNs(&noflip_samples);
    const gbps_flip = total_bytes / @as(f64, @floatFromInt(med_flip));
    const gbps_noflip = total_bytes / @as(f64, @floatFromInt(med_noflip));

    std.debug.print(
        "[bench:readback_4k] flip={d:.2} ms ({d:.2} GB/s) | noflip={d:.2} ms ({d:.2} GB/s) | gate=EXACT_65536\n",
        .{ nsToMs(med_flip), gbps_flip, nsToMs(med_noflip), gbps_noflip },
    );

    // GPU ReadbackRing self-test & real 4K PBO benchmark (CPU convert vs GPU 2WxH RGBA8 quantize)
    var hdr_fbo = kiln.headless.egl.EglHeadless.init(.{ .width = 64, .height = 64, .format = .rgba16f }) catch return;
    defer hdr_fbo.deinit();
    const renderer_str = kiln.gfx.gl.getString(gl.GL_RENDERER);
    const is_software = std.mem.indexOf(u8, renderer_str, "llvmpipe") != null or
        std.mem.indexOf(u8, renderer_str, "Software") != null or
        std.mem.indexOf(u8, renderer_str, "Apple Software") != null;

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
        var cpu_pbo_samples: [12]u64 = undefined;
        _ = try ring.pushAndPop(hdr_fbo.fbo);
        for (&cpu_pbo_samples) |*s| {
            var t = try std.time.Timer.start();
            const f = (try ring.pushAndPop(hdr_fbo.fbo)).?;
            std.mem.doNotOptimizeAway(f[0]);
            s.* = t.read();
        }
        _ = try ring.flushLast();

        var gpu_pbo_samples: [12]u64 = undefined;
        _ = try ring.pushTextureAndMap(hdr_fbo.color_tex);
        for (&gpu_pbo_samples) |*s| {
            var t = try std.time.Timer.start();
            const f = (try ring.pushTextureAndMap(hdr_fbo.color_tex)).?;
            std.mem.doNotOptimizeAway(f.bytes[0]);
            f.release();
            s.* = t.read();
        }
        _ = try ring.flushLast();

        // GPU encoder-native P010 (10-bit 4:2:0, -62.5% BW) and NV12 (8-bit 4:2:0, -81.25% BW)
        var p010_ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, .p010);
        defer p010_ring.deinit();
        if (!p010_ring.enableGpuQuantPack()) return error.GpuP010SelfTestFailed;
        var p010_samples: [12]u64 = undefined;
        _ = try p010_ring.pushTextureAndMap(hdr_fbo.color_tex);
        for (&p010_samples) |*s| {
            var t = try std.time.Timer.start();
            const f = (try p010_ring.pushTextureAndMap(hdr_fbo.color_tex)).?;
            std.mem.doNotOptimizeAway(f.bytes[0]);
            f.release();
            s.* = t.read();
        }
        _ = try p010_ring.flushLast();

        var nv12_ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, .nv12);
        defer nv12_ring.deinit();
        if (!nv12_ring.enableGpuQuantPack()) return error.GpuNv12SelfTestFailed;
        var nv12_samples: [12]u64 = undefined;
        _ = try nv12_ring.pushTextureAndMap(hdr_fbo.color_tex);
        for (&nv12_samples) |*s| {
            var t = try std.time.Timer.start();
            const f = (try nv12_ring.pushTextureAndMap(hdr_fbo.color_tex)).?;
            std.mem.doNotOptimizeAway(f.bytes[0]);
            f.release();
            s.* = t.read();
        }
        _ = try nv12_ring.flushLast();

        std.debug.print(
            "[bench:readback_4k_pbo] cpu_pbo={d:.2} ms | rgba16_gpu={d:.2} ms | p010_gpu={d:.2} ms (-62.5% BW) | nv12_gpu={d:.2} ms (-81.3% BW) | gate=GPU_EXACT_65536+BT709\n",
            .{
                nsToMs(medianNs(&cpu_pbo_samples)),
                nsToMs(medianNs(&gpu_pbo_samples)),
                nsToMs(medianNs(&p010_samples)),
                nsToMs(medianNs(&nv12_samples)),
            },
        );
    } else {
        var p010_ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, .p010);
        defer p010_ring.deinit();
        const p010_ok = p010_ring.enableGpuQuantPack();
        var nv12_ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, .nv12);
        defer nv12_ring.deinit();
        const nv12_ok = nv12_ring.enableGpuQuantPack();
        if (!p010_ok or !nv12_ok) return error.GpuYuvSelfTestFailed;
        std.debug.print("[bench:readback_gpu] {d}x{d} rgba16={} p010={} nv12={} | gate=OK\n", .{ gw, gh, gpu_ok, p010_ok, nv12_ok });
    }
}

// -----------------------------------------------------------------------------
// 2. KLA1 EAC-R11 + LZ4 Atlas Bake Benchmark
// -----------------------------------------------------------------------------
fn benchEacR11Bake(allocator: std.mem.Allocator) !void {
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
    if (stats.zero_leaks != 0 or stats.rmse > 2.65) {
        std.debug.print("[bench:eac_r11] FAIL quality gate: rmse={d:.3}, zero_leaks={d}\n", .{ stats.rmse, stats.zero_leaks });
        return error.EacQualityGateFailed;
    }

    var enc_samples: [5]u64 = undefined;
    var lz4_samples: [5]u64 = undefined;
    var packed_bytes: usize = 0;
    for (0..enc_samples.len) |i| {
        var t0 = try std.time.Timer.start();
        const eac = try kiln.text.eac_r11.encodeImage(allocator, r8_atlas, aw, ah);
        enc_samples[i] = t0.read();
        defer allocator.free(eac);

        var t1 = try std.time.Timer.start();
        const lz4_stream = try kiln.text.eac_r11.compressStream(allocator, eac);
        lz4_samples[i] = t1.read();
        packed_bytes = lz4_stream.len;
        allocator.free(lz4_stream);
    }

    const med_enc = medianNs(&enc_samples);
    const med_lz4 = medianNs(&lz4_samples);
    const blocks: f64 = @floatFromInt((aw / 4) * (ah / 4));
    const mblocks_s = (blocks / (@as(f64, @floatFromInt(med_enc)) / 1e9)) / 1e6;

    std.debug.print(
        "[bench:eac_r11] {d}x{d} encode={d:.2} ms ({d:.2} Mblk/s) | lz4={d:.2} ms ({d} KiB) | rmse={d:.3} zero_leaks={d}\n",
        .{ aw, ah, nsToMs(med_enc), mblocks_s, nsToMs(med_lz4), packed_bytes / 1024, stats.rmse, stats.zero_leaks },
    );
}

// -----------------------------------------------------------------------------
// 3. Headless PNG Encoding Benchmark (with bit-exact CRC + zlib + unfilter verifier)
// -----------------------------------------------------------------------------
fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const ia: i32 = a;
    const ib: i32 = b;
    const ic: i32 = c;
    const p = ia + ib - ic;
    const pa = @abs(p - ia);
    const pb = @abs(p - ib);
    const pc = @abs(p - ic);
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

fn verifyPngExact(allocator: std.mem.Allocator, png_bytes: []const u8, width: usize, height: usize, expected_rgba: []const u8) !void {
    const sig = "\x89PNG\r\n\x1a\n";
    if (png_bytes.len < 8 or !std.mem.eql(u8, png_bytes[0..8], sig)) return error.InvalidPngSig;

    var pos: usize = 8;
    var idat = std.ArrayList(u8).init(allocator);
    defer idat.deinit();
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
            try idat.appendSlice(data);
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            seen_iend = true;
            break;
        }
        pos += 12 + len;
    }
    if (!seen_ihdr or !seen_iend) return error.IncompletePng;

    var fbs = std.io.fixedBufferStream(idat.items);
    var raw_filtered = std.ArrayList(u8).init(allocator);
    defer raw_filtered.deinit();
    try std.compress.zlib.decompress(fbs.reader(), raw_filtered.writer());

    const row_bytes = width * 4;
    const expected_filtered_len = height * (row_bytes + 1);
    if (raw_filtered.items.len != expected_filtered_len) return error.PngDecompressLenMismatch;

    const decoded = try allocator.alloc(u8, height * row_bytes);
    defer allocator.free(decoded);

    for (0..height) |y| {
        const src_row = raw_filtered.items[y * (row_bytes + 1) ..][0 .. row_bytes + 1];
        const filter = src_row[0];
        const filt = src_row[1..];
        const dst = decoded[y * row_bytes ..][0..row_bytes];
        const prev: ?[]const u8 = if (y > 0) decoded[(y - 1) * row_bytes ..][0..row_bytes] else null;

        for (0..row_bytes) |i| {
            const a: u8 = if (i >= 4) dst[i - 4] else 0;
            const b: u8 = if (prev) |p| p[i] else 0;
            const c: u8 = if (prev) |p| (if (i >= 4) p[i - 4] else 0) else 0;
            dst[i] = switch (filter) {
                0 => filt[i],
                1 => filt[i] +% a,
                2 => filt[i] +% b,
                3 => filt[i] +% @as(u8, @intCast((@as(u16, a) + @as(u16, b)) >> 1)),
                4 => filt[i] +% paethPredictor(a, b, c),
                else => return error.InvalidPngFilter,
            };
        }
    }

    if (!std.mem.eql(u8, decoded, expected_rgba)) return error.PngPixelMismatch;
}

fn fillUiTestImage(buf: []u8, width: usize, height: usize) void {
    for (0..height) |y| {
        for (0..width) |x| {
            const idx = (y * width + x) * 4;
            // Realistic dark UI sidebar + rounded card + HDR viewport glow gradient
            if (x < width / 4) {
                const in_btn = (x > 24 and x < width / 4 - 24 and ((y % 96) > 16 and (y % 96) < 76));
                buf[idx + 0] = if (in_btn) 38 else 18;
                buf[idx + 1] = if (in_btn) 42 else 20;
                buf[idx + 2] = if (in_btn) 52 else 26;
                buf[idx + 3] = 255;
            } else {
                const dx: f32 = (@as(f32, @floatFromInt(x)) - @as(f32, @floatFromInt(width)) * 0.62) / @as(f32, @floatFromInt(height));
                const dy: f32 = (@as(f32, @floatFromInt(y)) - @as(f32, @floatFromInt(height)) * 0.50) / @as(f32, @floatFromInt(height));
                const d = @sqrt(dx * dx + dy * dy);
                const glow = @exp(-d * 6.0);
                const grid: u8 = if ((x % 48 == 0) or (y % 48 == 0)) 28 else 0;
                buf[idx + 0] = @intFromFloat(std.math.clamp(12.0 + glow * 235.0 + @as(f32, @floatFromInt(grid)), 0.0, 255.0));
                buf[idx + 1] = @intFromFloat(std.math.clamp(14.0 + glow * 170.0 + @as(f32, @floatFromInt(grid)), 0.0, 255.0));
                buf[idx + 2] = @intFromFloat(std.math.clamp(22.0 + glow * 110.0 + @as(f32, @floatFromInt(grid)), 0.0, 255.0));
                buf[idx + 3] = 255;
            }
        }
    }
}

fn benchPngSize(allocator: std.mem.Allocator, label: []const u8, w: usize, h: usize, iters: usize) !void {
    const rgba = try allocator.alloc(u8, w * h * 4);
    defer allocator.free(rgba);
    fillUiTestImage(rgba, w, h);

    const out_path = try std.fmt.allocPrint(allocator, "zig-out/bench_{s}.png", .{label});
    defer allocator.free(out_path);

    // Warmup + strict pixel-exact decode verification
    try kiln.headless.png.writePng(allocator, out_path, @intCast(w), @intCast(h), rgba);
    const png_bytes = try std.fs.cwd().readFileAlloc(allocator, out_path, 64 * 1024 * 1024);
    defer allocator.free(png_bytes);
    try verifyPngExact(allocator, png_bytes, w, h, rgba);

    const samples = try allocator.alloc(u64, iters);
    defer allocator.free(samples);
    for (samples) |*s| {
        var timer = try std.time.Timer.start();
        try kiln.headless.png.writePng(allocator, out_path, @intCast(w), @intCast(h), rgba);
        s.* = timer.read();
    }

    const med = medianNs(samples);
    const mpix_s = (@as(f64, @floatFromInt(w * h)) / 1e6) / (@as(f64, @floatFromInt(med)) / 1e9);
    std.debug.print(
        "[bench:png_{s}] {d}x{d} write={d:.2} ms ({d:.1} MPix/s) | size={d} KiB | gate=BIT_EXACT\n",
        .{ label, w, h, nsToMs(med), mpix_s, png_bytes.len / 1024 },
    );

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
            var t = try std.time.Timer.start();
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
        return .{
            .ctx = self,
            .prepare = prepareFn,
            .describe = describeFn,
            .teardown = teardownFn,
        };
    }

    fn prepareFn(raw: *anyopaque, vp: kiln.gfx.viewport.ViewportContext) kiln.gfx.viewport.CompositeResult {
        const self: *BenchViewport = @ptrCast(@alignCast(raw));
        self.prepare_count += 1;
        const pw = @max(vp.physical.w, 1);
        const ph = @max(vp.physical.h, 1);
        if (self.fbo == 0 or self.w != pw or self.h != ph) {
            if (self.fbo != 0) gl.glDeleteFramebuffers(1, &self.fbo);
            if (self.tex != 0) gl.glDeleteTextures(1, &self.tex);
            gl.glGenTextures(1, &self.tex);
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex);
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, pw, ph, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR);
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR);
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
        return .{ .texture = .{
            .tex_id = self.tex,
            .uv_flip_y = true,
            .corner_radius = .{ 12, 12, 12, 12 },
        } };
    }

    fn describeFn(raw: *anyopaque, vp: kiln.gfx.viewport.ViewportContext, out: *kiln.layout.semantics.SemanticWriter) void {
        const self: *BenchViewport = @ptrCast(@alignCast(raw));
        self.describe_count += 1;
        out.emit(.{
            .id = "bench-viewport",
            .role = .viewport,
            .label = "Bench Viewport",
        }, .{ .x = vp.logical.x, .y = vp.logical.y, .w = vp.logical.w, .h = vp.logical.h });
    }

    fn teardownFn(raw: *anyopaque, gl_valid: bool) void {
        const self: *BenchViewport = @ptrCast(@alignCast(raw));
        if (gl_valid) {
            if (self.fbo != 0) gl.glDeleteFramebuffers(1, &self.fbo);
            if (self.tex != 0) gl.glDeleteTextures(1, &self.tex);
        }
        self.fbo = 0;
        self.tex = 0;
    }
};

fn buildDenseTimelineScene(
    layout: *kiln.layout.clay.LayoutContext,
    vp: *BenchViewport,
    vp_key: u64,
    frame_idx: usize,
) clay.Clay_RenderCommandArray {
    const cl = kiln.layout.clay;
    layout.beginLayout();

    cl.openElement(.{
        .id = cl.id("root"),
        .layout = .{
            .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() },
            .layoutDirection = clay.CLAY_TOP_TO_BOTTOM,
            .padding = cl.paddingAll(12),
            .childGap = 10,
        },
        .backgroundColor = cl.rgba(12, 14, 18, 255),
    });

    // Top row: Inspector (left) + Keyed GpuViewport (right)
    cl.openElement(.{
        .id = cl.id("top"),
        .layout = .{
            .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(420) },
            .layoutDirection = clay.CLAY_LEFT_TO_RIGHT,
            .childGap = 10,
        },
    });
    cl.openElement(.{
        .id = cl.id("inspector"),
        .layout = .{
            .sizing = .{ .width = cl.sizingFixed(360), .height = cl.sizingGrow() },
            .layoutDirection = clay.CLAY_TOP_TO_BOTTOM,
            .padding = cl.paddingAll(10),
            .childGap = 6,
        },
        .backgroundColor = cl.rgba(20, 23, 30, 255),
        .cornerRadius = cl.cornerRadius(10),
    });
    cl.text(layout.fmt("Dolly Bench Frame #{d}", .{frame_idx}), .{
        .fontId = 1,
        .fontSize = 20,
        .textColor = cl.rgba(240, 244, 250, 255),
    });
    for (0..12) |row_i| {
        cl.openElement(.{
            .id = cl.idIndexed("prop", @intCast(row_i)),
            .layout = .{
                .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(24) },
                .padding = .{ .left = 8, .right = 8, .top = 4, .bottom = 4 },
            },
            .backgroundColor = cl.rgba(30, 34, 44, 255),
            .cornerRadius = cl.cornerRadius(4),
        });
        cl.text(layout.fmt("Param {d}: {d}", .{ row_i, row_i + frame_idx % 10 }), .{
            .fontId = 2,
            .fontSize = 14,
            .textColor = cl.rgba(190, 200, 220, 255),
        });
        cl.closeElement();
    }
    cl.closeElement(); // inspector

    const gv = layout.allocCustom(kiln.layout.custom.CustomElement{
        .kind = .gpu_viewport,
        .payload = .{ .gpu_viewport = .{
            .id = 7,
            .hooks = vp.hooks(),
            .retention = .{ .keyed = vp_key },
        } },
    });
    cl.openElement(.{
        .id = cl.id("viewport-slot"),
        .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
        .custom = .{ .customData = gv },
    });
    cl.closeElement();
    cl.closeElement(); // top

    // Bottom: Dense 20x20 timeline grid = 400 clip cards (rect + border + text = 1,200+ Clay commands)
    cl.openElement(.{
        .id = cl.id("timeline"),
        .layout = .{
            .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() },
            .layoutDirection = clay.CLAY_TOP_TO_BOTTOM,
            .childGap = 4,
            .padding = cl.paddingAll(6),
        },
        .backgroundColor = cl.rgba(16, 18, 24, 255),
        .cornerRadius = cl.cornerRadius(8),
    });
    for (0..20) |track| {
        cl.openElement(.{
            .id = cl.idIndexed("trk", @intCast(track)),
            .layout = .{
                .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(26) },
                .layoutDirection = clay.CLAY_LEFT_TO_RIGHT,
                .childGap = 4,
            },
        });
        for (0..20) |clip| {
            const idx = track * 20 + clip;
            const active = (idx == (frame_idx % 400));
            cl.openElement(.{
                .id = cl.idIndexed("clp", @intCast(idx)),
                .layout = .{
                    .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() },
                    .padding = cl.paddingAll(4),
                },
                .backgroundColor = if (active)
                    cl.rgba(217, 119, 6, 255)
                else
                    cl.rgba(34 + @as(f32, @floatFromInt((track * 7) % 30)), 40, 54, 255),
                .cornerRadius = cl.cornerRadius(4),
                .border = .{
                    .color = cl.rgba(70, 80, 100, 180),
                    .width = cl.borderAll(1),
                },
            });
            cl.text(layout.fmt("C{d}", .{idx}), .{
                .fontId = 2,
                .fontSize = 14,
                .textColor = cl.rgba(230, 235, 245, 255),
            });
            cl.closeElement();
        }
        cl.closeElement();
    }
    cl.closeElement(); // timeline

    cl.closeElement(); // root
    return layout.endLayout();
}

fn benchDenseUiAndKeyedVp(allocator: std.mem.Allocator) !void {
    var egl = try kiln.headless.egl.EglHeadless.init(.{
        .width = 1920,
        .height = 1080,
        .format = .rgba8,
    });
    defer egl.deinit();
    egl.bind();

    const renderer = try kiln.gfx.renderer.Renderer.init(allocator, .{
        .fb_width = 1920,
        .fb_height = 1080,
        .logical_width = 1920,
        .logical_height = 1080,
    }, demo_atlas_bytes);
    defer renderer.deinit();
    renderer.setMainFbo(egl.fbo);

    const layout = try kiln.layout.clay.LayoutContext.init(allocator, .{
        .width = 1920.0,
        .height = 1080.0,
        .max_elements = 4096,
    }, kiln.text.atlas.TextAtlas.measureCallback, renderer.text_atlas.?);
    defer layout.deinit();

    var vp = BenchViewport{};
    var sem = kiln.layout.semantics.SemanticTree.init(allocator);
    defer sem.deinit();

    // Warmup 5 frames with key=42
    for (0..5) |i| {
        const cmds = buildDenseTimelineScene(layout, &vp, 42, i);
        renderer.render(cmds, .{
            .logical_w = 1920,
            .logical_h = 1080,
            .fb_w = 1920,
            .fb_h = 1080,
            .frame_index = i,
            .headless = true,
        });
    }
    gl.glFinish();

    // Reset counters for 120-frame timed benchmark:
    // 100 frames with unchanged key=100, then 20 frames with changing keys 101..120
    vp.prepare_count = 0;
    vp.describe_count = 0;
    var samples: [120]u64 = undefined;
    var layout_samples: [120]u64 = undefined;
    var render_samples: [120]u64 = undefined;
    var last_draws: usize = 0;
    for (0..120) |i| {
        const key: u64 = if (i < 100) 100 else 100 + (i - 99);
        sem.reset();
        var timer = try std.time.Timer.start();
        const cmds = buildDenseTimelineScene(layout, &vp, key, i);
        const t_layout = timer.read();
        renderer.render(cmds, .{
            .logical_w = 1920,
            .logical_h = 1080,
            .fb_w = 1920,
            .fb_h = 1080,
            .frame_index = i + 5,
            .headless = true,
            .semantics = &sem,
        });
        const t_total = timer.read();
        layout_samples[i] = t_layout;
        render_samples[i] = t_total - t_layout;
        samples[i] = t_total;
        last_draws = renderer.draws;
    }
    gl.glFinish();

    // Pixel + semantic correctness gate: viewport blue pixel + 120 describe calls
    const px = kiln.headless.png.probePixel(egl.fbo, 1920, 1080, 1100, 200);
    if (px[2] < 180 or px[0] > 80) {
        std.debug.print("[bench:dense_ui] FAIL viewport pixel gate: rgba=({d},{d},{d},{d})\n", .{ px[0], px[1], px[2], px[3] });
        return error.ViewportPixelGateFailed;
    }
    if (vp.describe_count != 120) {
        std.debug.print("[bench:dense_ui] FAIL semantic describe count: got {d}, expected 120\n", .{vp.describe_count});
        return error.SemanticDescribeGateFailed;
    }

    const med_us = nsToUs(medianNs(&samples));
    const med_layout_us = nsToUs(medianNs(&layout_samples));
    const med_render_us = nsToUs(medianNs(&render_samples));
    std.debug.print(
        "[bench:dense_ui] 400-clip timeline (1,200+ cmds): median={d:.1} us/frame (layout={d:.1} us, render={d:.1} us) | draws={d} | keyed_prepares={d}/120 | gate=OK\n",
        .{ med_us, med_layout_us, med_render_us, last_draws, vp.prepare_count },
    );

    // Retained dirty-patch replay benchmark (scrubbing active clip highlight across 120 frames
    // via O(dirty) glBufferSubData without rebuilding Clay layout or orphaning the frame VBO).
    const cl = kiln.layout.clay;
    var clip_slots: [400]usize = undefined;
    for (0..400) |ci| {
        clip_slots[ci] = renderer.findRectSlot(cl.idIndexed("clp", @intCast(ci)).id) orelse return error.ClipSlotNotFound;
    }
    const amber = [4]u8{ 217, 119, 6, 255 };
    const clear_col = [4]f32{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1.0 };
    var prev_active: usize = 119; // last frame of full rebuild loop was i=119
    var retained_samples: [120]u64 = undefined;
    for (0..120) |i| {
        const next_active = i % 400;
        const prev_track = prev_active / 20;
        const prev_base = [4]u8{ @intCast(34 + (prev_track * 7) % 30), 40, 54, 255 };
        var t = try std.time.Timer.start();
        renderer.patchRectColor(clip_slots[prev_active], prev_base, prev_base);
        renderer.patchRectColor(clip_slots[next_active], amber, amber);
        renderer.replayPatched(clear_col);
        retained_samples[i] = t.read();
        prev_active = next_active;
    }
    gl.glFinish();

    // Verify patched clip #119 (last iteration) actually rendered amber at its bounding-box center.
    const last_elem = layout.getElementData(cl.idIndexed("clp", @intCast(prev_active)));
    if (!last_elem.found) return error.ClipBoundsNotFound;
    const cx: i32 = @intFromFloat(last_elem.boundingBox.x + last_elem.boundingBox.width - 6.0);
    const cy: i32 = @intFromFloat(last_elem.boundingBox.y + last_elem.boundingBox.height * 0.5);
    const cpx = kiln.headless.png.probePixel(egl.fbo, 1920, 1080, cx, cy);
    if (cpx[0] < 180 or cpx[1] < 90 or cpx[2] > 40) {
        std.debug.print("[bench:dense_ui_retained] FAIL patched clip pixel gate: rgba=({d},{d},{d},{d})\n", .{ cpx[0], cpx[1], cpx[2], cpx[3] });
        return error.PatchedClipPixelGateFailed;
    }

    const ret_us = nsToUs(medianNs(&retained_samples));
    std.debug.print(
        "[bench:dense_ui_retained] 400-clip dirty-patch replay: median={d:.1} us/frame ({d:.1}x vs rebuild) | draws={d} | gate=OK\n",
        .{ ret_us, med_us / @max(ret_us, 0.1), renderer.draws },
    );
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);
    const filter: ?[]const u8 = if (args.len > 1) args[1] else null;

    std.debug.print("=== Kiln Auto-Research Benchmark Suite (ReleaseFast) ===\n", .{});
    if (filter == null or std.mem.eql(u8, filter.?, "readback")) try benchReadback4k(allocator);
    if (filter == null or std.mem.eql(u8, filter.?, "eac")) try benchEacR11Bake(allocator);
    if (filter == null or std.mem.eql(u8, filter.?, "png")) {
        try benchPngSize(allocator, "1080p", 1920, 1080, 5);
        try benchPngSize(allocator, "4k", 3840, 2160, 3);
    }
    if (filter == null or std.mem.eql(u8, filter.?, "ui")) try benchDenseUiAndKeyedVp(allocator);
}
