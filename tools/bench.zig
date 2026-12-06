//! Kiln Auto-Research Benchmark & Correctness Harness (`zig build bench`).
//! Runs deterministic ReleaseFast micro- and end-to-end benchmarks with strict
//! pixel/bit-exactness and RMSE/zero-leak gates across all 4 Kiln hot paths:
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

fn isSoftwareRenderer() bool {
    const renderer_str = kiln.gfx.gl.getString(gl.GL_RENDERER);
    return std.mem.indexOf(u8, renderer_str, "llvmpipe") != null or
        std.mem.indexOf(u8, renderer_str, "Software") != null or
        std.mem.indexOf(u8, renderer_str, "Apple Software") != null;
}

// -----------------------------------------------------------------------------
// 1. 4K RGBA16F -> RGBA16LE Readback Conversion Benchmark
// -----------------------------------------------------------------------------
fn refHalfToU16Le(h: f16) u16 {
    if (std.math.isNan(h)) return 0;
    const f: f32 = std.math.clamp(@as(f32, @floatCast(h)), 0.0, 1.0);
    return std.mem.nativeToLittle(u16, @intFromFloat(@round(f * 65535.0)));
}

fn benchReadback4k(allocator: std.mem.Allocator) !void {
    // Exhaustive correctness check across all 65,536 raw f16 bit patterns (including NaN, +/-Inf, negative, subnormal).
    {
        var all_in: [65536]f16 = undefined;
        var all_out: [65536]u16 = undefined;
        for (0..65536) |bits| {
            all_in[bits] = @bitCast(@as(u16, @intCast(bits)));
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
        // Exercise CPU fallback `pushAndPop` + zero-copy `pushTextureAndMap`/`MappedFrame.release`
        // across rgba16, p010, and nv12 on software CI renderers too (~2 ms at 256x256).
        _ = try ring.pushAndPop(hdr_fbo.fbo);
        const cpu_frame = (try ring.flushLast()).?;
        if (!std.mem.eql(u8, cpu_frame, std.mem.sliceAsBytes(expected_bytes))) {
            return error.CpuFallbackReadbackMismatch;
        }
        if (gpu_ok) {
            _ = try ring.pushTextureAndMap(hdr_fbo.color_tex);
            const mapped = (try ring.pushTextureAndMap(hdr_fbo.color_tex)).?;
            const map_ok = std.mem.eql(u8, mapped.bytes, std.mem.sliceAsBytes(expected_bytes));
            mapped.release();
            _ = try ring.flushLast();
            if (!map_ok) return error.GpuQuantMismatch;
        }

        var p010_ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, .p010);
        defer p010_ring.deinit();
        const p010_ok = p010_ring.enableGpuQuantPack();
        var nv12_ring = try kiln.headless.readback.ReadbackRing.init(allocator, gw, gh, .nv12);
        defer nv12_ring.deinit();
        const nv12_ok = nv12_ring.enableGpuQuantPack();
        if (!p010_ok or !nv12_ok) return error.GpuYuvSelfTestFailed;

        _ = try p010_ring.pushTextureAndMap(hdr_fbo.color_tex);
        const p010_map = (try p010_ring.pushTextureAndMap(hdr_fbo.color_tex)).?;
        const p010_len = p010_map.bytes.len;
        p010_map.release();
        _ = try p010_ring.flushLast();
        if (p010_len != guw * guh * 3) return error.GpuP010SizeMismatch;

        _ = try nv12_ring.pushTextureAndMap(hdr_fbo.color_tex);
        const nv12_map = (try nv12_ring.pushTextureAndMap(hdr_fbo.color_tex)).?;
        const nv12_len = nv12_map.bytes.len;
        nv12_map.release();
        _ = try nv12_ring.flushLast();
        if (nv12_len != (guw * guh * 3) / 2) return error.GpuNv12SizeMismatch;

        std.debug.print("[bench:readback_gpu] {d}x{d} rgba16={} p010={} nv12={} (mapped+cpu_fallback) | gate=OK\n", .{ gw, gh, gpu_ok, p010_ok, nv12_ok });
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

const BenchGpuCtx = struct {
    egl: kiln.headless.egl.EglHeadless,
    renderer: *kiln.gfx.renderer.Renderer,
    layout: *kiln.layout.clay.LayoutContext,
    vp: BenchViewport = .{},
    is_software: bool,

    fn init(allocator: std.mem.Allocator) !BenchGpuCtx {
        var egl = try kiln.headless.egl.EglHeadless.init(.{
            .width = 1920,
            .height = 1080,
            .format = .rgba8,
        });
        errdefer egl.deinit();
        egl.bind();

        const is_sw = isSoftwareRenderer();
        const renderer = try kiln.gfx.renderer.Renderer.init(allocator, .{
            .fb_width = 1920,
            .fb_height = 1080,
            .logical_width = 1920,
            .logical_height = 1080,
        }, demo_atlas_bytes);
        errdefer renderer.deinit();
        renderer.setMainFbo(egl.fbo);

        const layout = try kiln.layout.clay.LayoutContext.init(allocator, .{
            .width = 1920.0,
            .height = 1080.0,
            .max_elements = 4096,
        }, kiln.text.atlas.TextAtlas.measureCallback, renderer.text_atlas.?);

        return .{
            .egl = egl,
            .renderer = renderer,
            .layout = layout,
            .is_software = is_sw,
        };
    }

    fn deinit(self: *BenchGpuCtx) void {
        self.layout.deinit();
        self.renderer.deinit();
        self.egl.deinit();
    }
};

fn benchDenseUiAndKeyedVp(allocator: std.mem.Allocator, gpu: *BenchGpuCtx) !void {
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
        const cmds = buildDenseTimelineScene(layout, vp, 42, i);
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

    // Reset counters for timed benchmark: `cached_frames` with key=100, then `changed_frames` with 101..
    vp.prepare_count = 0;
    vp.describe_count = 0;
    var samples_buf: [120]u64 = undefined;
    var layout_buf: [120]u64 = undefined;
    var render_buf: [120]u64 = undefined;
    const samples = samples_buf[0..ui_frames];
    const layout_samples = layout_buf[0..ui_frames];
    const render_samples = render_buf[0..ui_frames];
    var last_draws: usize = 0;
    for (0..ui_frames) |i| {
        const key: u64 = if (i < cached_frames) 100 else 100 + (i - (cached_frames - 1));
        sem.reset();
        var timer = try std.time.Timer.start();
        const cmds = buildDenseTimelineScene(layout, vp, key, i);
        const t_layout = timer.read();
        renderer.render(cmds, .{
            .logical_w = 1920,
            .logical_h = 1080,
            .fb_w = 1920,
            .fb_h = 1080,
            .frame_index = i + warmup_frames,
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

    // Pixel, semantic describe, and .keyed viewport cache-hit gates
    const px = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, 1100, 200);
    if (px[2] < 180 or px[0] > 80) {
        std.debug.print("[bench:dense_ui] FAIL viewport pixel gate: rgba=({d},{d},{d},{d})\n", .{ px[0], px[1], px[2], px[3] });
        return error.ViewportPixelGateFailed;
    }
    if (vp.describe_count != ui_frames) {
        std.debug.print("[bench:dense_ui] FAIL semantic describe count: got {d}, expected {d}\n", .{ vp.describe_count, ui_frames });
        return error.SemanticDescribeGateFailed;
    }
    const expected_prepares = 1 + changed_frames;
    if (vp.prepare_count != expected_prepares) {
        std.debug.print("[bench:dense_ui] FAIL keyed viewport prepare count: got {d}, expected {d}\n", .{ vp.prepare_count, expected_prepares });
        return error.KeyedViewportPrepareGateFailed;
    }

    // Batching gate: the 4-lane batcher must not cost the rect/text-only path a single draw.
    if (last_draws > 5) {
        std.debug.print("[bench:dense_ui] FAIL draw-count gate: draws={d}, want <= 5\n", .{last_draws});
        return error.DenseUiDrawCountGateFailed;
    }

    const med_us = nsToUs(medianNs(samples));
    const med_layout_us = nsToUs(medianNs(layout_samples));
    const med_render_us = nsToUs(medianNs(render_samples));
    std.debug.print(
        "[bench:dense_ui] 400-clip timeline (1,200+ cmds): median={d:.1} us/frame (layout={d:.1} us, render={d:.1} us) | draws={d} | keyed_prepares={d}/{d} | gate=OK\n",
        .{ med_us, med_layout_us, med_render_us, last_draws, vp.prepare_count, ui_frames },
    );

    // Retained dirty-patch replay benchmark (scrubbing active clip highlight via O(dirty) glBufferSubData)
    const cl = kiln.layout.clay;
    var clip_slots: [400]usize = undefined;
    for (0..400) |ci| {
        clip_slots[ci] = renderer.findRectSlot(cl.idIndexed("clp", @intCast(ci)).id) orelse return error.ClipSlotNotFound;
    }
    const amber = [4]u8{ 217, 119, 6, 255 };
    const clear_col = [4]f32{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1.0 };
    var prev_active: usize = (ui_frames - 1) % 400; // last frame of full rebuild loop
    var retained_buf: [120]u64 = undefined;
    const retained_samples = retained_buf[0..retained_frames];
    for (0..retained_frames) |i| {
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

    // Verify last patched clip actually rendered amber at its bounding-box center.
    const last_elem = layout.getElementData(cl.idIndexed("clp", @intCast(prev_active)));
    if (!last_elem.found) return error.ClipBoundsNotFound;
    const cx: i32 = @intFromFloat(last_elem.boundingBox.x + last_elem.boundingBox.width - 6.0);
    const cy: i32 = @intFromFloat(last_elem.boundingBox.y + last_elem.boundingBox.height * 0.5);
    const cpx = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, cx, cy);
    if (cpx[0] < 180 or cpx[1] < 90 or cpx[2] > 40) {
        std.debug.print("[bench:dense_ui_retained] FAIL patched clip pixel gate: rgba=({d},{d},{d},{d})\n", .{ cpx[0], cpx[1], cpx[2], cpx[3] });
        return error.PatchedClipPixelGateFailed;
    }

    const ret_us = nsToUs(medianNs(retained_samples));
    std.debug.print(
        "[bench:dense_ui_retained] 400-clip dirty-patch replay: median={d:.1} us/frame ({d:.1}x vs rebuild) | draws={d} | gate=OK\n",
        .{ ret_us, med_us / @max(ret_us, 0.1), renderer.draws },
    );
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

    fn emit(
        raw: *anyopaque,
        r: *kiln.gfx.renderer.Renderer,
        box: kiln.gfx.viewport.LogicalRect,
        elem_id: u32,
        data: ?*const anyopaque,
        _: *const kiln.gfx.pass.PassFrame,
    ) void {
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
    cl.openElement(.{
        .id = cl.id("img-grid"),
        .layout = .{
            .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() },
            .layoutDirection = clay.CLAY_TOP_TO_BOTTOM,
            .padding = cl.paddingAll(12),
            .childGap = 6,
        },
        .backgroundColor = cl.rgba(12, 14, 18, 255),
    });
    for (0..16) |row| {
        cl.openElement(.{
            .id = cl.idIndexed("img-grid-row", @intCast(row)),
            .layout = .{ .layoutDirection = clay.CLAY_LEFT_TO_RIGHT, .childGap = 6 },
        });
        for (0..16) |col| {
            cl.openElement(.{
                .id = cl.idIndexed("img-cell", @intCast(row * 16 + col)),
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(56), .height = cl.sizingFixed(56) } },
                .cornerRadius = cl.cornerRadius(6),
                .image = .{ .imageData = layout.allocCustom(kiln.layout.custom.Image{ .key = layout.fmt("bench/img/{d}", .{row}) }) },
            });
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
    cl.openElement(.{
        .id = cl.id("pass-grid"),
        .layout = .{
            .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() },
            .layoutDirection = clay.CLAY_TOP_TO_BOTTOM,
            .padding = cl.paddingAll(12),
            .childGap = 6,
        },
        .backgroundColor = cl.rgba(12, 14, 18, 255),
    });
    for (0..20) |row| {
        cl.openElement(.{
            .id = cl.idIndexed("pass-grid-row", @intCast(row)),
            .layout = .{
                .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingFixed(40) },
                .layoutDirection = clay.CLAY_LEFT_TO_RIGHT,
                .childGap = 6,
            },
        });
        for (0..20) |col| {
            const idx = row * 20 + col;
            cl.openElement(.{
                .id = cl.idIndexed("pass-card", @intCast(idx)),
                .layout = .{ .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
                .custom = .{ .customData = layout.allocCustom(kiln.layout.custom.CustomElement.customPass(&pass.pass, @ptrCast(&labels[idx]))) },
            });
            cl.closeElement();
        }
        cl.closeElement();
    }
    cl.closeElement();
    return layout.endLayout();
}

fn benchRendererExtensions(gpu: *BenchGpuCtx) !void {
    const cl = kiln.layout.clay;
    const renderer = gpu.renderer;
    const layout = gpu.layout;

    const ext_warmup: usize = if (gpu.is_software) 1 else 5;
    const ext_frames: usize = if (gpu.is_software) 2 else 60;
    const ext_replay: usize = if (gpu.is_software) 2 else 60;

    const params = kiln.gfx.renderer.RenderFrameParams{ .logical_w = 1920, .logical_h = 1080, .fb_w = 1920, .fb_h = 1080, .headless = true };
    const clear_col = [4]f32{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1.0 };
    while (gl.glGetError() != gl.GL_NO_ERROR) {}

    // --- 5a. Image lane: 256 Clay images across 16 textures -> two 8-unit instanced draws ---
    for (0..BENCH_IMAGE_TEXTURES) |t| {
        var texels: [8 * 8 * 4]u8 = undefined;
        for (0..64) |i| texels[i * 4 ..][0..4].* = benchImageColor(t);
        var key_buf: [24]u8 = undefined;
        const key = try std.fmt.bufPrint(&key_buf, "bench/img/{d}", .{t});
        _ = try renderer.textures.uploadRgba(key, 8, 8, &texels, .{});
    }
    for (0..ext_warmup) |_| renderer.render(buildImageGridScene(layout), params);
    gl.glFinish();

    var img_samples_buf: [60]u64 = undefined;
    var img_render_buf: [60]u64 = undefined;
    const img_samples = img_samples_buf[0..ext_frames];
    const img_render_samples = img_render_buf[0..ext_frames];
    for (0..ext_frames) |i| {
        var timer = try std.time.Timer.start();
        const cmds = buildImageGridScene(layout);
        const t_layout = timer.read();
        renderer.render(cmds, params);
        img_samples[i] = timer.read();
        img_render_samples[i] = img_samples[i] - t_layout;
    }
    gl.glFinish();
    const img_draws = renderer.draws;
    const img_image_draws = renderer.image_draws;
    if (img_image_draws == 0 or img_image_draws > 2 or img_draws > 3) {
        std.debug.print("[bench:image_lane] FAIL draw-count gate: draws={d} image_draws={d}, want <= 3 / <= 2\n", .{ img_draws, img_image_draws });
        return error.ImageLaneDrawCountGateFailed;
    }
    for ([_]usize{ 0, 7, 8, 15 }) |row| {
        const bb = layout.getElementData(cl.idIndexed("img-cell", @intCast(row * 16 + 5))).boundingBox;
        const px = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, @intFromFloat(bb.x + 28), @intFromFloat(bb.y + 28));
        if (!std.mem.eql(u8, &px, &benchImageColor(row))) {
            std.debug.print("[bench:image_lane] FAIL pixel gate row {d}: rgba=({d},{d},{d},{d})\n", .{ row, px[0], px[1], px[2], px[3] });
            return error.ImageLanePixelGateFailed;
        }
    }
    if (!renderer.retainedFrameValid()) return error.ImageLaneRetainedGateFailed;
    var img_replay_buf: [60]u64 = undefined;
    const img_replay_samples = img_replay_buf[0..ext_replay];
    for (img_replay_samples) |*s| {
        var timer = try std.time.Timer.start();
        renderer.replayStable(clear_col);
        s.* = timer.read();
    }
    gl.glFinish();
    if (renderer.image_draws != img_image_draws) return error.ImageLaneReplayGateFailed;
    std.debug.print(
        "[bench:image_lane] 256 images / 16 textures: median={d:.1} us/frame (render={d:.1} us) | draws={d} (image={d}) | replay={d:.1} us | gate=OK\n",
        .{ nsToUs(medianNs(img_samples)), nsToUs(medianNs(img_render_samples)), img_draws, img_image_draws, nsToUs(medianNs(img_replay_samples)) },
    );

    // --- 5b. Batched CustomPass: 400 cards (queueSdfRect + queuePassInstance + queueText) ---
    var label_bufs: [400][8]u8 = undefined;
    var labels: [400][]const u8 = undefined;
    for (0..400) |i| labels[i] = try std.fmt.bufPrint(&label_bufs[i], "P{d}", .{i});
    var pass: BenchCardPass = undefined;
    pass.init();
    defer pass.deinit();

    for (0..ext_warmup) |_| renderer.render(buildPassCardScene(layout, &pass, &labels), params);
    gl.glFinish();
    pass.draw_calls = 0;
    var pass_samples_buf: [60]u64 = undefined;
    var pass_render_buf: [60]u64 = undefined;
    const pass_samples = pass_samples_buf[0..ext_frames];
    const pass_render_samples = pass_render_buf[0..ext_frames];
    for (0..ext_frames) |i| {
        var timer = try std.time.Timer.start();
        const cmds = buildPassCardScene(layout, &pass, &labels);
        const t_layout = timer.read();
        renderer.render(cmds, params);
        pass_samples[i] = timer.read();
        pass_render_samples[i] = pass_samples[i] - t_layout;
    }
    gl.glFinish();
    const pass_draws = renderer.draws;
    // One batch per frame: [401 rects][400 pass instances][400 labels] -> 3 draws, 1 pass.draw.
    if (pass.draw_calls != ext_frames or pass.last_count != 400 or renderer.pass_draws != 1 or pass_draws != 3) {
        std.debug.print(
            "[bench:custom_pass] FAIL batching gate: pass.draw={d}/{d} frames, instances={d}, draws={d} (pass={d}), want {d} / 400 / 3 (1)\n",
            .{ pass.draw_calls, ext_frames, pass.last_count, pass_draws, renderer.pass_draws, ext_frames },
        );
        return error.CustomPassBatchingGateFailed;
    }
    const card_bb = layout.getElementData(cl.idIndexed("pass-card", 399)).boundingBox;
    const card_px = kiln.headless.png.probePixel(gpu.egl.fbo, 1920, 1080, @intFromFloat(card_bb.x + card_bb.width - 8), @intFromFloat(card_bb.y + card_bb.height * 0.5));
    if (!std.mem.eql(u8, &card_px, &[4]u8{ 51, 102, 204, 255 })) {
        std.debug.print("[bench:custom_pass] FAIL pixel gate: rgba=({d},{d},{d},{d})\n", .{ card_px[0], card_px[1], card_px[2], card_px[3] });
        return error.CustomPassPixelGateFailed;
    }
    if (!renderer.retainedFrameValid()) return error.CustomPassRetainedGateFailed;
    var pass_replay_buf: [60]u64 = undefined;
    const pass_replay_samples = pass_replay_buf[0..ext_replay];
    for (pass_replay_samples) |*s| {
        var timer = try std.time.Timer.start();
        renderer.replayStable(clear_col);
        s.* = timer.read();
    }
    gl.glFinish();
    if (pass.draw_calls != ext_frames + ext_replay) return error.CustomPassReplayGateFailed;
    if (gl.glGetError() != gl.GL_NO_ERROR) return error.RendererExtensionGlError;
    std.debug.print(
        "[bench:custom_pass] 400 cards (rect+pass+text): median={d:.1} us/frame (render={d:.1} us) | draws={d} (pass={d}) | replay={d:.1} us | gate=OK\n",
        .{ nsToUs(medianNs(pass_samples)), nsToUs(medianNs(pass_render_samples)), pass_draws, renderer.pass_draws, nsToUs(medianNs(pass_replay_samples)) },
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
    const run_ui = filter == null or std.mem.eql(u8, filter.?, "ui");
    const run_ext = filter == null or std.mem.eql(u8, filter.?, "ext");
    if (run_ui or run_ext) {
        var gpu = try BenchGpuCtx.init(allocator);
        defer gpu.deinit();
        if (run_ui) try benchDenseUiAndKeyedVp(allocator, &gpu);
        if (run_ext) try benchRendererExtensions(&gpu);
    }
}
