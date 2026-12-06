//! Readback checks on the headless driver's RGBA8 framebuffer.
const std = @import("std");
const kiln = @import("kiln");
const gl_mod = kiln.gfx.gl;
const gl = gl_mod.c;
const Renderer = kiln.gfx.renderer.Renderer;
const textures = kiln.gfx.textures;
const clay = kiln.layout.clay.c;
const CustomElement = kiln.layout.custom.CustomElement;

pub fn verifyTextureSubRectAndBanding(allocator: std.mem.Allocator, io: std.Io, renderer: *Renderer) !void {
    defer renderer.invalidateGlState();
    try verifySubRect(allocator, renderer);
    try verifyDarkGradientQuantization(allocator, io, renderer);
}

fn readTexture(tex: textures.TexRef, pixels: []u8) !void {
    std.debug.assert(pixels.len == textures.rgbaByteCount(tex.width, tex.height).?);
    gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, tex.tex_id, 0);
    if (gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE) return error.IncompleteFramebuffer;
    gl.glReadPixels(0, 0, tex.width, tex.height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, pixels.ptr);
}

fn verifySubRect(allocator: std.mem.Allocator, renderer: *Renderer) !void {
    var cache = textures.TextureCache.init(allocator, .{ .max_vram_bytes = 48 }, renderer.caps);
    defer cache.deinit();
    var fbo: gl.GLuint = 0;
    gl.glGenFramebuffers(1, &fbo);
    defer gl.glDeleteFramebuffers(1, &fbo);
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo);
    defer gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, renderer.main_fbo);

    var source: [3][4][4]u8 = undefined;
    for (&source, 0..) |*row, y| for (row, 0..) |*pixel, x| {
        pixel.* = .{ @intCast(40 * x), @intCast(60 * y), 128, 255 };
    };
    const opts = textures.UploadOptions{ .nearest = true, .mipmaps = false };
    const crop = try cache.uploadRgbaSubRect("check", 4, 3, .{ .x = 1, .y = 1, .w = 2, .h = 2 }, std.mem.asBytes(&source), opts);
    if (crop.width != 2 or crop.height != 2 or cache.total_vram_bytes != 16) return error.WrongCropSize;
    var cropped: [2][2][4]u8 = undefined;
    try readTexture(crop, std.mem.asBytes(&cropped));
    for (cropped, 1..) |row, y| if (!std.mem.eql([4]u8, &row, source[y][1..3])) return error.WrongCropPixels;
    for ([_]gl.GLenum{ gl_mod.GL_UNPACK_ROW_LENGTH, gl_mod.GL_UNPACK_SKIP_PIXELS, gl_mod.GL_UNPACK_SKIP_ROWS, gl.GL_UNPACK_ALIGNMENT }, [_]gl.GLint{ 0, 0, 0, 4 }) |param, expected| {
        var value: gl.GLint = -1;
        gl.glGetIntegerv(param, &value);
        if (value != expected) return error.UnpackStateLeaked;
    }
    const full = try cache.uploadRgba("check", 4, 3, std.mem.asBytes(&source), opts);
    if (full.width != 4 or full.height != 3 or cache.total_vram_bytes != 48) return error.WrongFullSize;
    var intact: @TypeOf(source) = undefined;
    try readTexture(full, std.mem.asBytes(&intact));
    if (!std.mem.eql(u8, std.mem.asBytes(&source), std.mem.asBytes(&intact))) return error.WrongFullPixels;

    // 2x2 + 1x1 fits this 48-byte cache. A 4x3 source-sized mip chain would exceed its budget.
    _ = try cache.uploadRgbaSubRect("check", 4, 3, .{ .x = 1, .y = 1, .w = 2, .h = 2 }, std.mem.asBytes(&source), .{ .mipmaps = true });
    if (cache.total_vram_bytes != 20) return error.WrongCropMipBudget;
    var max_level: gl.GLint = -1;
    gl.glGetTexParameteriv(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAX_LEVEL, &max_level);
    if (max_level != 1) return error.WrongCropMipLevels;
}

const strip_width = 256;
const height = 512;
const inset = 2;
const Ramp = struct { name: []const u8, top: [3]u8, bottom: [3]u8 };
const ramps = [_]Ramp{
    .{ .name = "obsidian", .top = .{ 0x12, 0x10, 0x14 }, .bottom = .{ 0x1e, 0x1a, 0x21 } },
    .{ .name = "oxblood", .top = .{ 0x2b, 0x0b, 0x10 }, .bottom = .{ 0x4a, 0x14, 0x1b } },
    .{ .name = "felt-deep", .top = .{ 0x0a, 0x08, 0x09 }, .bottom = .{ 0x14, 0x10, 0x12 } },
};
const width = strip_width * ramps.len;

fn color(rgb: [3]u8) [4]f32 {
    var rgba = [4]f32{ 0, 0, 0, 1 };
    for (rgb, 0..) |v, i| rgba[i] = @as(f32, @floatFromInt(v)) / 255.0;
    return rgba;
}

fn drawProduction(renderer: *Renderer) void {
    var elements: [ramps.len]CustomElement = undefined;
    var commands = std.mem.zeroes([ramps.len]clay.Clay_RenderCommand);
    for (ramps, &elements, &commands, 0..) |ramp, *elem, *cmd, i| {
        elem.* = CustomElement.sdfRect(.{ .fill_top = color(ramp.top), .fill_bottom = color(ramp.bottom) });
        cmd.commandType = clay.CLAY_RENDER_COMMAND_TYPE_CUSTOM;
        cmd.boundingBox = .{ .x = @floatFromInt(i * strip_width), .width = strip_width, .height = height };
        cmd.renderData.custom.customData = elem;
    }
    renderer.render(.{ .capacity = commands.len, .length = commands.len, .internalArray = &commands }, .{
        .fb_w = width,
        .fb_h = height,
        .logical_w = width,
        .logical_h = height,
        .headless = true,
    });
}

const reference_vert =
    \\#version 300 es
    \\precision highp float;
    \\const vec2 pos[3] = vec2[](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
    \\void main() { gl_Position = vec4(pos[gl_VertexID], 0, 1); }
;
const reference_frag = "#version 300 es\nprecision highp float;\n" ++ kiln.gfx.shaders.DITHER_GLSL ++
    \\uniform vec4 uTop, uBottom;
    \\uniform float uHeight;
    \\uniform bool uDither;
    \\out vec4 fragColor;
    \\void main() {
    \\    vec4 col = mix(uTop, uBottom, 1.0 - gl_FragCoord.y / uHeight);
    \\    if (uDither) col.rgb += (ign(gl_FragCoord.xy) - 0.5) * (2.0 / 255.0) / max(col.a, 0.25);
    \\    fragColor = col;
    \\}
;

const Pixel = [4]u8;

fn verifyDarkGradientQuantization(allocator: std.mem.Allocator, io: std.Io, renderer: *Renderer) !void {
    // The driver supplies a 1280x720 RGBA8 FBO. Draw all paths at identical physical pixels.
    if (renderer.fb_w < width or renderer.fb_h < height) return error.FramebufferTooSmall;
    const hw_dither = gl.glIsEnabled(gl.GL_DITHER) == gl.GL_TRUE;
    gl.glDisable(gl.GL_DITHER);
    defer if (hw_dither) gl.glEnable(gl.GL_DITHER);

    const frames = try allocator.alloc(Pixel, 3 * width * height);
    defer allocator.free(frames);
    const a = frames[0 .. width * height];
    const b = frames[a.len..][0..a.len];
    const c = frames[a.len * 2 ..];

    drawProduction(renderer);
    gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, a.ptr);
    const prog = try renderer.program_cache.link(reference_vert, reference_frag);
    defer gl.glDeleteProgram(prog);
    var vao: gl.GLuint = 0;
    gl.glGenVertexArrays(1, &vao);
    defer gl.glDeleteVertexArrays(1, &vao);
    gl.glBindVertexArray(vao);
    gl.glUseProgram(prog);
    gl.glUniform1f(gl.glGetUniformLocation(prog, "uHeight"), height);
    const top = gl.glGetUniformLocation(prog, "uTop");
    const bottom = gl.glGetUniformLocation(prog, "uBottom");
    const dither = gl.glGetUniformLocation(prog, "uDither");
    for ([_][]Pixel{ b, c }, [_]bool{ true, false }) |frame, enabled| {
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
        gl.glUniform1i(dither, @intFromBool(enabled));
        for (ramps, 0..) |ramp, strip| {
            gl.glViewport(@intCast(strip * strip_width), 0, strip_width, height);
            gl.glUniform4fv(top, 1, &color(ramp.top));
            gl.glUniform4fv(bottom, 1, &color(ramp.bottom));
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);
        }
        gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, frame.ptr);
    }
    var out_buf: [4096]u8 = undefined;
    var out_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &out_w.interface;
    try out.print("[kiln-banding] {s} | {s}\n", .{ gl_mod.getString(gl.GL_RENDERER), gl_mod.getString(gl.GL_VERSION) });
    try out.writeAll("ramp channel | max/mean abs(A-B) LSB | staircase RMS A/B/C (LSB) | longest plateau A/B/C (rows) | steps A/B/C\n");
    var passed = true;
    for (ramps, 0..) |ramp, strip| {
        var max_delta = [_]u8{ 0, 0, 0 };
        var delta_sum = [_]u32{ 0, 0, 0 };
        var rows: [3][3][height - 2 * inset]f64 = undefined;
        for (inset..height - inset) |y| {
            const row_base = y * width + strip * strip_width;
            var sums: [3][3]u32 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
            for (inset..strip_width - inset) |x| {
                const i = row_base + x;
                inline for (.{ a[i], b[i], c[i] }, 0..) |px, f| inline for (0..3) |ch| {
                    sums[f][ch] += px[ch];
                };
                inline for (0..3) |ch| {
                    const delta = @max(a[i][ch], b[i][ch]) - @min(a[i][ch], b[i][ch]);
                    max_delta[ch] = @max(delta, max_delta[ch]);
                    delta_sum[ch] += delta;
                }
            }
            for (0..3) |f| inline for (0..3) |ch| {
                rows[ch][f][y - inset] = @as(f64, @floatFromInt(sums[f][ch])) / (strip_width - 2 * inset);
            };
        }
        for (0..3) |ch| {
            const sa = staircase(&rows[ch][0]);
            const sb = staircase(&rows[ch][1]);
            const sc = staircase(&rows[ch][2]);
            const mean = @as(f64, @floatFromInt(delta_sum[ch])) / ((height - 2 * inset) * (strip_width - 2 * inset));
            try out.print("{s} {c} | {d}/{d:.4} | {d:.4}/{d:.4}/{d:.4} | {d}/{d}/{d} | {d}/{d}/{d}\n", .{
                ramp.name, "RGB"[ch], max_delta[ch], mean, sa.rms, sb.rms, sc.rms, sa.longest, sb.longest, sc.longest, sa.steps, sb.steps, sc.steps,
            });
            // Readback rows increase from the bottom. Check endpoints too, so an empty or wrong ramp fails.
            for (&rows[ch]) |*row| {
                if (@abs(row[0] - @as(f64, @floatFromInt(ramp.bottom[ch]))) > 1 or
                    @abs(row[row.len - 1] - @as(f64, @floatFromInt(ramp.top[ch]))) > 1) passed = false;
            }
            if (max_delta[ch] > 1 or sa.rms > sb.rms + 0.05 or sc.rms < 0.15) passed = false;
        }
    }
    try out.flush();
    if (!passed) return error.DarkGradientQuantizationMismatch;
}

const Staircase = struct { rms: f64, longest: usize, steps: usize };

// Least-squares fit to the unrounded row means. A step is any change between adjacent means.
fn staircase(rows: []const f64) Staircase {
    const n: f64 = @floatFromInt(rows.len);
    const center = (n - 1) * 0.5;
    var sum: f64 = 0;
    var xy: f64 = 0;
    var xx: f64 = 0;
    var longest: usize = 1;
    var run: usize = 1;
    var steps: usize = 0;
    for (rows, 0..) |v, y| {
        const x = @as(f64, @floatFromInt(y)) - center;
        sum += v;
        xy += x * v;
        xx += x * x;
        if (y == 0) continue;
        if (v == rows[y - 1]) {
            run += 1;
            longest = @max(longest, run);
        } else {
            run = 1;
            steps += 1;
        }
    }
    const slope = xy / xx;
    const mean = sum / n;
    var squared: f64 = 0;
    for (rows, 0..) |v, y| {
        const residual = v - (mean + slope * (@as(f64, @floatFromInt(y)) - center));
        squared += residual * residual;
    }
    return .{ .rms = @sqrt(squared / n), .longest = longest, .steps = steps };
}
