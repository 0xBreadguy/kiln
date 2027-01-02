//! GLES 3.0 / Desktop OpenGL 4.1 Core shader infrastructure and `glProgramBinary` disk cache.
//! Shared by Kiln's built-in 2D/SDF/text passes and consumer custom GPU viewports.
const std = @import("std");
const gl_mod = @import("gl.zig");
const gl = gl_mod.c;
const tmp_name = @import("../tmp_name.zig");

pub const QUAD_VERT_SRC =
    \\#version 300 es
    \\precision highp float;
    \\
    \\layout(location = 0) in vec2 aPos; // 0..1 unit quad
    \\
    \\uniform vec4 uRect;       // x, y, w, h in logical canvas space
    \\uniform vec2 uVirtualRes; // (logical_w, logical_h)
    \\
    \\out vec2 vUv;
    \\out vec2 vLocalPx;
    \\
    \\void main() {
    \\    vUv = aPos;
    \\    vLocalPx = aPos * uRect.zw;
    \\    vec2 px = uRect.xy + vLocalPx;
    \\    vec2 ndc = vec2(
    \\        (px.x / uVirtualRes.x) * 2.0 - 1.0,
    \\        1.0 - (px.y / uVirtualRes.y) * 2.0
    \\    );
    \\    gl_Position = vec4(ndc, 0.0, 1.0);
    \\}
;

/// Interleaved gradient noise dither (+-1 LSB) — kills 8-bit banding on dark ramps.
pub const DITHER_GLSL =
    \\mediump float ign(highp vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
    \\mediump float grainHash(highp vec2 p) { highp vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
    \\mediump vec3 dither8(mediump vec3 c) { return c + (ign(gl_FragCoord.xy) - 0.5) * (2.0 / 255.0); }
    \\
;

fn withDither(comptime body: []const u8) []const u8 {
    const head = "#version 300 es\nprecision mediump float;\n";
    return head ++ DITHER_GLSL ++ body;
}

/// Signed distance to an axis-aligned rounded box centred on the origin, shared by Kiln's SDF
/// rect, viewport blit, and image shaders and exported so consumer `CustomPass` / `GpuViewport`
/// shaders can match Kiln's edges exactly.
///
/// - `p`: fragment position relative to the box centre, in logical px.
/// - `b`: box half-size in logical px.
/// - `r`: per-corner radii `(tl, tr, br, bl)`, each clamped to `min(b.x, b.y)`.
///
/// Returns `d < 0` inside and `d > 0` outside, in logical px. Kiln's edge convention is a 1.1
/// device-px anti-aliasing band centred on the edge: `coverage = 1.0 - smoothstep(-hw, hw, d)` with
/// `hw = 0.55 / max(px_scale, 1.0)` and `px_scale` = device px per logical px (`PassFrame.fb_w /
/// PassFrame.logical_w`), so `hw` is `0.55` at 1x. Use the same band in consumer shaders so
/// custom-pass shapes butt up against built-in rects without a seam.
///
/// The text is a complete GLSL ES 3.00 function ending in a newline: splice it into a fragment
/// shader after the `precision` statement (`"...precision highp float;\n" ++ SD_ROUNDED_BOX_GLSL ++ ...`).
pub const SD_ROUNDED_BOX_GLSL =
    \\highp float sdRoundedBox(highp vec2 p, highp vec2 b, highp vec4 r) {
    \\    highp float rad = 0.0;
    \\    if (any(notEqual(r, vec4(0.0)))) {
    \\        highp float corner = p.x > 0.0 ? (p.y > 0.0 ? r.z : r.y) : (p.y > 0.0 ? r.w : r.x);
    \\        rad = min(corner, min(b.x, b.y));
    \\    }
    \\    highp vec2 q = abs(p) - b + vec2(rad);
    \\    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - rad;
    \\}
    \\
;

/// Uniform block names and the binding points `Renderer` assigns after linking. GLSL 4.10 and ES 3.00 have
/// no `layout(binding = N)`, and a program binary does not restore the assignment either.
pub const CLIP_BLOCK_NAME = "ClipBlock";
pub const GROUP_BLOCK_NAME = "GroupBlock";
pub const CLIP_BLOCK_BINDING = 0;
pub const GROUP_BLOCK_BINDING = 1;

/// Points `program`'s `ClipBlock` and `GroupBlock` uniform blocks (when declared) at Kiln's fixed
/// bindings `0` and `1`. Call once after linking or reloading a program binary for any `CustomPass`
/// shader that opts into Addressable Frame (`CustomPass.use_gpu_clip = true`).
pub fn bindFrameBlocks(program: gl.GLuint) void {
    inline for (.{
        .{ CLIP_BLOCK_NAME, CLIP_BLOCK_BINDING },
        .{ GROUP_BLOCK_NAME, GROUP_BLOCK_BINDING },
    }) |block| {
        const index = gl.glGetUniformBlockIndex(program, block[0]);
        if (index != gl.GL_INVALID_INDEX) gl.glUniformBlockBinding(program, index, block[1]);
    }
}

/// 256 `frame_tables.ClipEntry`: rect (x0, y0, x1, y1), then corner radii (tl, tr, br, bl).
pub const CLIP_BLOCK_GLSL =
    \\layout(std140) uniform ClipBlock { highp vec4 uClipData[512]; };
    \\
;

/// Vertex half of the per-instance group transform and clip, shared by the built-in lanes and
/// opt-in `CustomPass` (`use_gpu_clip = true`) shaders.
pub const FRAME_VERT_GLSL = CLIP_BLOCK_GLSL ++
    \\// 256 `frame_tables.GroupEntry`: (tx, ty, sx, sy), then (alpha, pivot_x, pivot_y, flags).
    \\layout(std140) uniform GroupBlock { highp vec4 uGroupData[512]; };
    \\out highp vec2 vCanvasPx;
    \\flat out highp vec3 vFrame; // group alpha, group scale, ClipBlock index of a rounded clip (0 = none)
    \\
    \\// Places corner `c` of the quad `origin` + `size`, moved by its group and cut to its clip rect.
    \\// Returns the offset of the cut corner from `origin` in untransformed px: derive every varying from
    \\// it and nothing stretches. Without a clip or group the result is exactly `c * size`.
    \\highp vec2 placeCorner(highp vec2 origin, highp vec2 size, highp vec2 c, highp vec4 meta, highp vec2 canvas) {
    \\    int clip = int(meta.z * 255.0 + 0.5) * 2;
    \\    int group = int(meta.w * 255.0 + 0.5) * 2;
    \\    highp vec4 rect = clip > 0 ? uClipData[clip] : vec4(-1e6, -1e6, 1e6, 1e6);
    \\    highp vec4 xform = group > 0 ? uGroupData[group] : vec4(0.0, 0.0, 1.0, 1.0);
    \\    highp vec4 style = group > 0 ? uGroupData[group + 1] : vec4(1.0, 0.0, 0.0, 0.0);
    \\    highp vec2 shift = style.yz * (1.0 - xform.zw) + xform.xy;
    \\    highp vec2 a = origin * xform.zw + shift;
    \\    highp vec2 b = (origin + size) * xform.zw + shift;
    \\    bvec2 cut = greaterThanEqual(max(min(a, b), rect.xy), min(max(a, b), rect.zw));
    \\    highp vec2 offset = c * size;
    \\    highp vec2 p = (origin + offset) * xform.zw + shift;
    \\    vCanvasPx = clamp(p, rect.xy, max(rect.xy, rect.zw));
    \\    offset += (vCanvasPx - p) / (xform.zw + vec2(equal(xform.zw, vec2(0.0))));
    \\    bool rounded = clip > 0 && any(notEqual(uClipData[clip + 1], vec4(0.0)));
    \\    vFrame = vec3(style.x, max(min(abs(xform.z), abs(xform.w)), 0.001), rounded ? float(clip) : 0.0);
    \\    // Nothing left: collapse the quad so it is never rasterized.
    \\    gl_Position = any(cut) ? vec4(0.0) : vec4((vCanvasPx.x / canvas.x) * 2.0 - 1.0, 1.0 - (vCanvasPx.y / canvas.y) * 2.0, 0.0, 1.0);
    \\    return offset;
    \\}
    \\
;

/// Fragment half: group opacity times the coverage of a rounded clip. Needs `SD_ROUNDED_BOX_GLSL` and
/// `uPxScale` in scope. Rectangular clips are already exact after the vertex stage and cost one branch.
pub const FRAME_FRAG_GLSL = CLIP_BLOCK_GLSL ++
    \\in highp vec2 vCanvasPx;
    \\flat in highp vec3 vFrame;
    \\float frameMask() {
    \\    float mask = vFrame.x;
    \\    int clip = int(vFrame.z + 0.5);
    \\    if (clip != 0) {
    \\        highp vec4 rect = uClipData[clip];
    \\        highp vec2 halfSize = (rect.zw - rect.xy) * 0.5;
    \\        highp float d = sdRoundedBox(vCanvasPx - rect.xy - halfSize, halfSize, uClipData[clip + 1]);
    \\        highp float w = 0.55 / max(uPxScale, 1.0);
    \\        mask *= 1.0 - smoothstep(-w, w, d);
    \\    }
    \\    return mask;
    \\}
    \\
;

const SDF_VARYINGS =
    \\VARYING highp vec2 vLocalPx;
    \\flat VARYING highp vec4 vGeometry;
    \\flat VARYING highp vec4 vRadii;
    \\flat VARYING mediump vec4 vColorTop;
    \\flat VARYING mediump vec4 vColorBottom;
    \\flat VARYING mediump vec4 vBorderColor;
    \\flat VARYING mediump vec4 vGlow;
    \\flat VARYING highp vec4 vParams;
    \\flat VARYING mediump vec4 vFillAccent;
    \\
;

pub const SDF_RECT_VERT_SRC = "#version 300 es\nprecision highp float;\n#define VARYING out\n" ++ SDF_VARYINGS ++ FRAME_VERT_GLSL ++
    \\layout(location=0) in vec4 aRect;
    \\layout(location=1) in vec4 aGeometry;  // box size, quad margin, border width
    \\layout(location=2) in vec4 aRadiiQ;    // tl, tr, br, bl in quarter px
    \\layout(location=3) in vec4 aColorTop;
    \\layout(location=4) in vec4 aColorBottom;
    \\layout(location=5) in vec4 aBorderColor;
    \\layout(location=6) in vec4 aGlow;      // rgb, strength
    \\layout(location=7) in vec2 aGlowOffset;
    \\layout(location=8) in vec2 aParams;    // glow spread, fill fraction
    \\layout(location=9) in vec4 aFillAccent;
    \\layout(location=10) in vec4 aFlags;    // mode, glow strength scale, glow color scale (bytes)
    \\layout(location=11) in vec4 aMeta;     // owner_lo, owner_hi, clip_id, group_id (bytes)
    \\uniform vec2 uVirtualRes;
    \\const vec2 CORNER[6] = vec2[](vec2(0,0), vec2(1,0), vec2(1,1), vec2(0,0), vec2(1,1), vec2(0,1));
    \\void main() {
    \\    vec2 quadPx = placeCorner(aRect.xy, aRect.zw, CORNER[gl_VertexID], aMeta, uVirtualRes);
    \\    vec3 flags = aFlags.xyz * 255.0;
    \\    // Box origin inside the quad: the same left/top extents as `sdfQuad()` in renderer.zig.
    \\    vLocalPx = quadPx - max(vec2(aGeometry.z) - aGlowOffset, vec2(min(aGeometry.z, 1.5)));
    \\    vGeometry = vec4(aGeometry.xy, flags.x, aGeometry.w);
    \\    vRadii = aRadiiQ * 0.25;
    \\    vColorTop = aColorTop;
    \\    vColorBottom = aColorBottom;
    \\    vBorderColor = aBorderColor;
    \\    vGlow = vec4(aGlow.rgb * max(flags.z, 1.0), aGlow.a * max(flags.y, 1.0));
    \\    vParams = vec4(aParams, aGlowOffset);
    \\    vFillAccent = aFillAccent;
    \\}
;

/// Instanced SDF rect fragment shader. Outputs premultiplied RGBA (blend with `GL_ONE,
/// GL_ONE_MINUS_SRC_ALPHA`): fill, border, and glow are weighted by their own coverage once, so a
/// translucent border keeps its exact alpha whether or not there is a fill underneath.
/// Mode 1 / 2 instances are vertical / horizontal smoothstep scrims instead (see `SCRIM_FRAG_SRC`).
pub const SDF_RECT_FRAG_SRC = withDither("#define VARYING in\n" ++ SDF_VARYINGS ++
    \\#define uBoxSize vGeometry.xy
    \\#define uMode vGeometry.z
    \\#define uBorderWidth vGeometry.w
    \\#define uColorTop vColorTop
    \\#define uColorBottom vColorBottom
    \\#define uBorderColor vBorderColor
    \\#define uGlowColor vGlow.rgb
    \\#define uGlowStrength vGlow.a
    \\#define uGlowSpread vParams.x
    \\#define uRadii vRadii
    \\#define uFillFrac vParams.y
    \\#define uGlowOffset vParams.zw
    \\#define uFillAccent vFillAccent
    \\
    \\uniform highp float uPxScale; // device px per logical px
    \\
    \\out vec4 fragColor;
    \\
    \\
++ SD_ROUNDED_BOX_GLSL ++ FRAME_FRAG_GLSL ++
    \\
    \\vec4 scrimColor() {
    \\    highp vec2 uv = vLocalPx / uBoxSize;
    \\    vec4 c = mix(uColorTop, uColorBottom, smoothstep(0.0, 1.0, uMode > 1.5 ? uv.x : uv.y));
    \\    return vec4(c.rgb * c.a, c.a);
    \\}
    \\
    \\vec4 rectColor() {
    \\    highp vec2 halfSize = uBoxSize * 0.5;
    \\    highp vec2 p = vLocalPx - halfSize;
    \\    highp float d = sdRoundedBox(p, halfSize, uRadii);
    \\
    \\    float hw = 0.55 / (max(uPxScale, 1.0) * vFrame.y);
    \\    float fillMask = 1.0 - smoothstep(-hw, hw, d);
    \\
    \\    float tY = clamp(vLocalPx.y / max(uBoxSize.y, 1.0), 0.0, 1.0);
    \\    vec4 fillCol = all(equal(uColorTop, uColorBottom)) ? uColorTop : mix(uColorTop, uColorBottom, tY);
    \\
    \\    if (uFillFrac > 0.001) {
    \\        float tX = clamp(vLocalPx.x / max(uBoxSize.x, 1.0), 0.0, 1.0);
    \\        float barMask = 1.0 - smoothstep(uFillFrac - 0.01, uFillFrac + 0.01, tX);
    \\        fillCol.rgb = mix(fillCol.rgb, uFillAccent.rgb, barMask * uFillAccent.a);
    \\    }
    \\
    \\    float fillCover = fillMask;
    \\    vec4 col = vec4(0.0);
    \\    if (uBorderWidth > 0.05 && uBorderColor.a > 0.001) {
    \\        float innerEdge = 1.0 - smoothstep(-uBorderWidth - hw, -uBorderWidth + hw, d);
    \\        float ba = clamp(fillMask - innerEdge, 0.0, 1.0) * uBorderColor.a;
    \\        col = vec4(uBorderColor.rgb * ba, ba);
    \\        fillCover = max(fillMask - ba, 0.0);
    \\    }
    \\    float fa = fillCol.a * fillCover;
    \\    col += vec4(fillCol.rgb * fa, fa);
    \\
    \\    if (uGlowStrength > 0.001 && d > -1.0) {
    \\        highp float gd = any(notEqual(uGlowOffset, vec2(0.0))) ? sdRoundedBox(p - uGlowOffset, halfSize, uRadii) : d;
    \\        float spread = max(uGlowSpread, 4.0);
    \\        float glow = exp(-max(gd, 0.0) / (spread * 0.42)) * (1.0 - smoothstep(spread * 0.55, spread * 1.15, gd));
    \\        float outerOnly = 1.0 - fillMask;
    \\        float ga = glow * uGlowStrength * outerOnly;
    \\        col += vec4(uGlowColor * ga, ga);
    \\        col /= max(col.a, 1.0);
    \\    }
    \\    return col;
    \\}
    \\
    \\void main() {
    \\    vec4 col = (uMode > 0.5 ? scrimColor() : rectColor()) * frameMask();
    \\    if (col.a < 0.002) {
    \\        fragColor = vec4(0.0);
    \\        return;
    \\    }
    \\    // +-1 LSB of dither, faded out below 25% alpha and never brighter than full coverage.
    \\    vec3 dithered = col.rgb + (ign(gl_FragCoord.xy) - 0.5) * (2.0 / 255.0) * min(col.a * 4.0, 1.0);
    \\    fragColor = vec4(clamp(dithered, vec3(0.0), max(col.rgb, vec3(col.a))), col.a);
    \\}
);

pub const TEXT_VERT_SRC = "#version 300 es\nprecision highp float;\n" ++ FRAME_VERT_GLSL ++
    \\
    \\layout(location = 0) in vec4 aPosRect; // x0, y0, x1, y1
    \\layout(location = 1) in vec4 aUvQ;     // quarter-texel u0, v0, u1, v1
    \\layout(location = 2) in vec4 aColor;
    \\layout(location = 3) in vec4 aMeta;    // owner_lo, owner_hi, clip_id, group_id
    \\layout(location = 4) in float aSdfRange;
    \\
    \\uniform vec2 uVirtualRes;
    \\uniform vec2 uInvAtlasSize;
    \\
    \\out vec2 vUv;
    \\flat out vec4 vColor;
    \\flat out float vSdfRange;
    \\
    \\const vec2 CORNER[6] = vec2[](vec2(0,0), vec2(1,0), vec2(1,1), vec2(0,0), vec2(1,1), vec2(0,1));
    \\
    \\void main() {
    \\    vec2 size = aPosRect.zw - aPosRect.xy;
    \\    vec2 c = CORNER[gl_VertexID];
    \\    vec2 offset = placeCorner(aPosRect.xy, size, c, aMeta, uVirtualRes);
    \\    vUv = mix(aUvQ.xy, aUvQ.zw, c + (offset - c * size) / max(size, vec2(1e-6))) * (0.25 * uInvAtlasSize);
    \\    vColor = aColor;
    \\    vSdfRange = aSdfRange * vFrame.y;
    \\}
;

pub const TEXT_FRAG_SRC = "#version 300 es\nprecision mediump float;\nuniform highp float uPxScale;\n" ++ SD_ROUNDED_BOX_GLSL ++ FRAME_FRAG_GLSL ++
    \\in highp vec2 vUv;
    \\
    \\uniform sampler2D uAtlas;
    \\flat in vec4 vColor;
    \\flat in float vSdfRange;
    \\
    \\out vec4 fragColor;
    \\
    \\void main() {
    \\    float s = texture(uAtlas, vUv).r;
    \\    float a = vSdfRange > 0.0 ? smoothstep(-0.55, 0.55, (s - 0.5) * vSdfRange) : s;
    \\    fragColor = a < 0.004 ? vec4(0.0) : vec4(vColor.rgb, vColor.a * a * frameMask());
    \\}
;

/// Standalone quad version of the scrim that `SDF_RECT_FRAG_SRC` draws instanced. `Renderer` no longer
/// links it; it stays exported for consumers that do (`ProgramCache.linkQuad`).
pub const SCRIM_FRAG_SRC = withDither(
    \\in highp vec2 vUv;
    \\
    \\uniform vec4 uColorA;
    \\uniform vec4 uColorB;
    \\uniform float uHorizontal;
    \\
    \\out vec4 fragColor;
    \\
    \\void main() {
    \\    float t = (uHorizontal > 0.5) ? vUv.x : vUv.y;
    \\    vec4 c = mix(uColorA, uColorB, smoothstep(0.0, 1.0, t));
    \\    if (c.a < 0.002) {
    \\        fragColor = vec4(0.0);
    \\        return;
    \\    }
    \\    c.rgb += (ign(gl_FragCoord.xy) - 0.5) * (2.0 / 255.0) / max(c.a, 0.25);
    \\    fragColor = c;
    \\}
);

pub const ALPHA_HOLE_FRAG_SRC =
    \\#version 300 es
    \\precision mediump float;
    \\out vec4 fragColor;
    \\void main() {
    \\    fragColor = vec4(0.0, 0.0, 0.0, 0.0);
    \\}
;

/// Rounded-corner texture composite for `GpuViewport` `.texture` handoff. Premultiplied textures
/// (`uPremultiplied`) scale RGB and alpha by the mask and opacity; straight textures scale alpha only.
pub const VIEWPORT_BLIT_FRAG_SRC =
    \\#version 300 es
    \\precision highp float;
    \\
    \\in vec2 vUv;
    \\in vec2 vLocalPx;
    \\
    \\uniform sampler2D uTex;
    \\uniform vec2 uBoxSize;
    \\uniform vec4 uRadii; // tl, tr, br, bl
    \\uniform float uFlipY;
    \\uniform float uOpacity;
    \\uniform float uPremultiplied; // 1.0 when uTex holds premultiplied RGBA
    \\uniform float uPxScale;       // device px per logical px
    \\
    \\out vec4 fragColor;
    \\
    \\
++ SD_ROUNDED_BOX_GLSL ++
    \\
    \\void main() {
    \\    vec2 uv = vec2(vUv.x, uFlipY > 0.5 ? (1.0 - vUv.y) : vUv.y);
    \\    vec4 tex = texture(uTex, uv);
    \\    float mask = 1.0;
    \\    if (any(notEqual(uRadii, vec4(0.0)))) {
    \\        float d = sdRoundedBox(vLocalPx - uBoxSize * 0.5, uBoxSize * 0.5, uRadii);
    \\        float hw = 0.55 / max(uPxScale, 1.0);
    \\        mask = 1.0 - smoothstep(-hw, hw, d);
    \\    }
    \\    if (uPremultiplied > 0.5) {
    \\        fragColor = vec4(tex.rgb * mask * uOpacity, tex.a * mask * uOpacity);
    \\        return;
    \\    }
    \\    float a = tex.a * mask * uOpacity;
    \\    if (a < 0.002) {
    \\        fragColor = vec4(0.0);
    \\        return;
    \\    }
    \\    fragColor = vec4(tex.rgb, a);
    \\}
;

/// Number of texture units one instanced image draw can address (`uTex[0..8]` on GL units `1..8`;
/// unit `0` stays reserved for the text atlas).
pub const IMAGE_TEXTURE_SLOTS: usize = 8;

/// Instanced image lane vertex shader (`ImageInstance`: rect, uv, radii_q, tint, aux, meta).
pub const IMAGE_VERT_SRC = "#version 300 es\nprecision highp float;\n" ++ FRAME_VERT_GLSL ++
    \\
    \\layout(location = 0) in vec4 aRect;  // x, y, w, h in logical canvas space
    \\layout(location = 1) in vec4 aUv;    // u0, v0, u1, v1
    \\layout(location = 2) in vec4 aRadiiQ; // tl, tr, br, bl in quarter px
    \\layout(location = 3) in vec4 aTint;  // straight-alpha RGBA8 tint
    \\layout(location = 4) in vec4 aAux;   // x = texture slot / 255, y = premultiplied flag
    \\layout(location = 5) in vec4 aMeta;  // owner_lo, owner_hi, clip_id, group_id (bytes)
    \\
    \\uniform vec2 uVirtualRes;
    \\
    \\out vec2 vUv;
    \\out vec2 vLocalPx;
    \\flat out vec2 vBoxSize;
    \\flat out vec4 vRadii;
    \\flat out vec4 vTint;
    \\flat out vec2 vAux;
    \\
    \\const vec2 CORNER[6] = vec2[](vec2(0,0), vec2(1,0), vec2(1,1), vec2(0,0), vec2(1,1), vec2(0,1));
    \\
    \\void main() {
    \\    vec2 c = CORNER[gl_VertexID];
    \\    vLocalPx = placeCorner(aRect.xy, aRect.zw, c, aMeta, uVirtualRes);
    \\    vUv = mix(aUv.xy, aUv.zw, c + (vLocalPx - c * aRect.zw) / aRect.zw);
    \\    vBoxSize = aRect.zw;
    \\    vRadii = aRadiiQ * 0.25;
    \\    vTint = aTint;
    \\    vAux = vec2(aAux.x * 255.0, aAux.y);
    \\}
;

/// Instanced image lane fragment shader: up to `IMAGE_TEXTURE_SLOTS` textures per draw call.
///
/// GLSL ES 3.00 only allows constant sampler-array indices and leaves implicit derivatives
/// undefined inside non-uniform control flow, so the slot is selected with a constant-index
/// `switch` and every fetch uses `textureGrad` with derivatives taken before the branch.
/// Output is premultiplied RGBA so straight-alpha and premultiplied textures share one draw
/// (`glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)`).
/// Rounded corners use the same 1.1 device-px `smoothstep(-hw, hw, d)` band as the viewport blit.
pub const IMAGE_FRAG_SRC =
    \\#version 300 es
    \\precision highp float;
    \\
    \\in vec2 vUv;
    \\in vec2 vLocalPx;
    \\flat in vec2 vBoxSize;
    \\flat in vec4 vRadii;
    \\flat in vec4 vTint;
    \\flat in vec2 vAux;
    \\
    \\uniform sampler2D uTex[8];
    \\uniform float uPxScale; // device px per logical px
    \\
    \\out vec4 fragColor;
    \\
    \\
++ SD_ROUNDED_BOX_GLSL ++ FRAME_FRAG_GLSL ++
    \\
    \\void main() {
    \\    vec2 dx = dFdx(vUv);
    \\    vec2 dy = dFdy(vUv);
    \\    int slot = int(vAux.x + 0.5);
    \\    vec4 tex;
    \\    switch (slot) {
    \\        case 0: tex = textureGrad(uTex[0], vUv, dx, dy); break;
    \\        case 1: tex = textureGrad(uTex[1], vUv, dx, dy); break;
    \\        case 2: tex = textureGrad(uTex[2], vUv, dx, dy); break;
    \\        case 3: tex = textureGrad(uTex[3], vUv, dx, dy); break;
    \\        case 4: tex = textureGrad(uTex[4], vUv, dx, dy); break;
    \\        case 5: tex = textureGrad(uTex[5], vUv, dx, dy); break;
    \\        case 6: tex = textureGrad(uTex[6], vUv, dx, dy); break;
    \\        default: tex = textureGrad(uTex[7], vUv, dx, dy); break;
    \\    }
    \\    if (vAux.y < 0.5) tex.rgb *= tex.a;
    \\    float mask = frameMask();
    \\    if (any(notEqual(vRadii, vec4(0.0)))) {
    \\        float d = sdRoundedBox(vLocalPx - vBoxSize * 0.5, vBoxSize * 0.5, vRadii);
    \\        float hw = 0.55 / (max(uPxScale, 1.0) * vFrame.y);
    \\        mask *= 1.0 - smoothstep(-hw, hw, d);
    \\    }
    \\    fragColor = tex * vec4(vTint.rgb * vTint.a, vTint.a) * mask;
    \\}
;

fn isPrecisionDecl(line: []const u8) bool {
    const trimmed = std.mem.trimStart(u8, line, " \t\r");
    if (!std.mem.startsWith(u8, trimmed, "precision")) return false;
    return trimmed.len > "precision".len and (trimmed["precision".len] == ' ' or trimmed["precision".len] == '\t');
}

/// Translates `#version 300 es` shaders to `#version 410 core` when running on macOS Desktop GL 4.1.
/// Emits `#line 2` and replaces stripped `precision` lines with blank lines so GLSL compiler
/// diagnostics keep the exact 1-based line numbers of the original ES 3.00 source.
fn adaptGlsl(allocator: std.mem.Allocator, src: []const u8, is_gles: bool) !struct { text: []const u8, owned: bool } {
    if (is_gles) return .{ .text = src, .owned = false };
    const prefix = "#version 300 es";
    if (!std.mem.startsWith(u8, src, prefix)) return .{ .text = src, .owned = false };
    const after_ver = src[prefix.len..];
    const body = if (std.mem.findScalar(u8, after_ver, '\n')) |nl| after_ver[nl + 1 ..] else "";
    const header = "#version 410 core\n#define highp\n#define mediump\n#define lowp\n#line 2\n";
    var out = try std.ArrayList(u8).initCapacity(allocator, header.len + body.len);
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, header);
    var lines = std.mem.splitScalar(u8, body, '\n');
    var first = true;
    while (lines.next()) |line| {
        if (!first) try out.append(allocator, '\n');
        first = false;
        if (isPrecisionDecl(line)) continue;
        try out.appendSlice(allocator, line);
    }
    return .{ .text = try out.toOwnedSlice(allocator), .owned = true };
}

fn logGlError(obj: gl.GLuint, comptime label: []const u8, infoFn: anytype) void {
    var log_buf: [1024]u8 = undefined;
    var log_len: gl.GLsizei = 0;
    infoFn(obj, log_buf.len, &log_len, &log_buf);
    std.log.err("Kiln " ++ label ++ " failed: {s}", .{log_buf[0..@intCast(@max(log_len, 0))]});
}

pub fn compileShader(allocator: std.mem.Allocator, shader_type: gl.GLenum, src: []const u8, is_gles: bool) !gl.GLuint {
    const adapted = try adaptGlsl(allocator, src, is_gles);
    defer if (adapted.owned) allocator.free(adapted.text);

    const sh = gl.glCreateShader(shader_type);
    if (sh == 0) return error.ShaderCreateFailed;

    var ptrs = [_][*c]const gl.GLchar{adapted.text.ptr};
    var lens = [_]gl.GLint{@intCast(adapted.text.len)};
    gl.glShaderSource(sh, 1, &ptrs, &lens);
    gl.glCompileShader(sh);

    var ok: gl.GLint = 0;
    gl.glGetShaderiv(sh, gl.GL_COMPILE_STATUS, &ok);
    if (ok == 0) {
        logGlError(sh, "shader compile", gl.glGetShaderInfoLog);
        gl.glDeleteShader(sh);
        return error.ShaderCompileFailed;
    }
    return sh;
}

fn linkWithVertexShader(allocator: std.mem.Allocator, vs: gl.GLuint, frag_src: []const u8, retrievable: bool, is_gles: bool) !gl.GLuint {
    const fs = try compileShader(allocator, gl.GL_FRAGMENT_SHADER, frag_src, is_gles);
    defer gl.glDeleteShader(fs);

    const prog = gl.glCreateProgram();
    if (prog == 0) return error.ProgramCreateFailed;
    if (comptime !gl_mod.is_macos) if (retrievable and @hasDecl(gl, "GL_PROGRAM_BINARY_RETRIEVABLE_HINT")) {
        gl.glProgramParameteri(prog, gl.GL_PROGRAM_BINARY_RETRIEVABLE_HINT, gl.GL_TRUE);
    };
    gl.glAttachShader(prog, vs);
    gl.glAttachShader(prog, fs);
    gl.glLinkProgram(prog);

    var ok: gl.GLint = 0;
    gl.glGetProgramiv(prog, gl.GL_LINK_STATUS, &ok);
    if (ok == 0) {
        logGlError(prog, "program link", gl.glGetProgramInfoLog);
        gl.glDeleteProgram(prog);
        return error.ProgramLinkFailed;
    }
    return prog;
}

// =============================================================================
// GLES 3.0 / GL Program Binary Disk Cache (`glProgramBinary` / `glGetProgramBinary`)
// =============================================================================
const CACHE_MAGIC = "KSH1";
const CACHE_HEADER_LEN: usize = 12;
const MAX_CACHED_BINARY_BYTES: usize = 4 * 1024 * 1024;

var cache_dir_buf: [512]u8 = undefined; // NUL-terminated at `cache_dir_len`
var cache_dir_len: usize = 0;

/// Sets the program-binary cache directory for every `ProgramCache` (and so `Renderer`) created
/// afterwards; caches that already exist keep the directory they opened. `dir` must be an absolute
/// path that fits 511 bytes: anything else, like `""`, turns the cache off (`cacheDir()` then returns
/// `""`). Not synchronized with concurrent `ProgramCache.init()` calls.
///
/// Cached files are handed to the GL driver as program binaries, so pick a directory only this
/// user or app can write. Kiln creates it (mode 0700) if missing and never follows a symlink at
/// `dir` itself or at a cache file inside it.
pub fn setCacheDir(dir: []const u8) void {
    const trimmed = std.mem.trimEnd(u8, dir, "/");
    cache_dir_len = 0;
    if (trimmed.len == 0) return;
    if (trimmed[0] != '/' or trimmed.len >= cache_dir_buf.len or std.mem.findScalar(u8, trimmed, 0) != null) return;
    @memmove(cache_dir_buf[0..trimmed.len], trimmed); // `dir` may be a `cacheDir()` slice
    cache_dir_buf[trimmed.len] = 0;
    cache_dir_len = trimmed.len;
}

/// Creates (if missing) and opens the configured cache directory.
fn openCacheDir() ?std.c.fd_t {
    if (cache_dir_len == 0) return null;
    const dir_z = cache_dir_buf[0..cache_dir_len :0];
    _ = std.c.mkdir(dir_z, 0o700); // usually exists already; `open` reports any real failure
    const fd = std.c.open(dir_z, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true });
    return if (fd < 0) null else fd;
}

/// Directory the next `ProgramCache` will use (`""` = disabled). Valid until the next `setCacheDir()`.
pub fn cacheDir() []const u8 {
    return cache_dir_buf[0..cache_dir_len];
}

pub fn programCacheKey(driver_sig: []const u8, vert_src: []const u8, frag_src: []const u8) u64 {
    var h = std.hash.Wyhash.init(0x4B49_4C4E_5348_3031); // "KILNSH01"
    h.update(driver_sig);
    h.update(&.{0});
    h.update(vert_src);
    h.update(&.{0});
    h.update(frag_src);
    return h.final();
}

pub const DecodedBinary = struct { format: u32, bytes: []const u8 };

pub fn encodeCachedBinary(allocator: std.mem.Allocator, format: u32, binary: []const u8) ![]u8 {
    if (binary.len == 0 or binary.len > MAX_CACHED_BINARY_BYTES) return error.InvalidBinarySize;
    const out = try allocator.alloc(u8, CACHE_HEADER_LEN + binary.len);
    @memcpy(out[0..4], CACHE_MAGIC);
    std.mem.writeInt(u32, out[4..8], format, .little);
    std.mem.writeInt(u32, out[8..12], @intCast(binary.len), .little);
    @memcpy(out[CACHE_HEADER_LEN..], binary);
    return out;
}

pub fn decodeCachedBinary(raw: []const u8) ?DecodedBinary {
    if (raw.len <= CACHE_HEADER_LEN) return null;
    if (!std.mem.eql(u8, raw[0..4], CACHE_MAGIC)) return null;
    const format = std.mem.readInt(u32, raw[4..8], .little);
    const bin_len = std.mem.readInt(u32, raw[8..12], .little);
    if (bin_len == 0 or bin_len > MAX_CACHED_BINARY_BYTES) return null;
    if (raw.len != CACHE_HEADER_LEN + bin_len) return null;
    return .{ .format = format, .bytes = raw[CACHE_HEADER_LEN..] };
}

/// Owns GL objects and a file descriptor: move or point to it, never `deinit` two copies.
pub const ProgramCache = struct {
    allocator: std.mem.Allocator,
    is_gles: bool = true,
    enabled: bool = false,
    /// Open cache directory while `enabled`: later `setCacheDir()` calls or path swaps cannot redirect it.
    dir_fd: std.c.fd_t = -1,
    driver_sig_buf: [384]u8 = undefined,
    driver_sig_len: usize = 0,
    shared_quad_vs: gl.GLuint = 0,
    hits: usize = 0,
    misses: usize = 0,

    pub fn init(allocator: std.mem.Allocator, caps: gl_mod.GlCaps) ProgramCache {
        var self = ProgramCache{ .allocator = allocator, .is_gles = caps.is_gles };
        if (!caps.has_program_binary) return self;

        const sig = std.fmt.bufPrint(&self.driver_sig_buf, "{s}|{s}|{s}|{s}", .{
            gl_mod.getString(gl.GL_VENDOR),
            gl_mod.getString(gl.GL_RENDERER),
            gl_mod.getString(gl.GL_VERSION),
            gl_mod.getString(gl.GL_SHADING_LANGUAGE_VERSION),
        }) catch return self;
        self.driver_sig_len = sig.len;
        self.dir_fd = openCacheDir() orelse return self;
        self.enabled = true;
        return self;
    }

    pub fn deinit(self: *ProgramCache, gl_valid: bool) void {
        if (self.shared_quad_vs != 0 and gl_valid) gl.glDeleteShader(self.shared_quad_vs);
        self.shared_quad_vs = 0;
        if (self.enabled) _ = std.c.close(self.dir_fd);
        self.enabled = false;
        self.dir_fd = -1;
    }

    fn driverSig(self: *const ProgramCache) []const u8 {
        return self.driver_sig_buf[0..self.driver_sig_len];
    }

    pub fn linkQuad(self: *ProgramCache, frag_src: []const u8) !gl.GLuint {
        return self.linkInternal(QUAD_VERT_SRC, frag_src, true);
    }

    pub fn link(self: *ProgramCache, vert_src: []const u8, frag_src: []const u8) !gl.GLuint {
        return self.linkInternal(vert_src, frag_src, false);
    }

    fn linkInternal(self: *ProgramCache, vert_src: []const u8, frag_src: []const u8, is_quad: bool) !gl.GLuint {
        var name_buf: [32]u8 = undefined;
        var cache_name: ?[:0]const u8 = null;

        if (self.enabled) {
            const key = programCacheKey(self.driverSig(), vert_src, frag_src);
            if (std.mem.printSentinel(&name_buf, "ksh1_{x:0>16}.bin", .{key}, 0)) |name| {
                cache_name = name;
                if (self.tryLoadBinary(name)) |prog| {
                    self.hits += 1;
                    return prog;
                }
            } else |_| {}
        }

        self.misses += 1;
        const prog = if (is_quad) blk: {
            if (self.shared_quad_vs == 0) {
                self.shared_quad_vs = try compileShader(self.allocator, gl.GL_VERTEX_SHADER, QUAD_VERT_SRC, self.is_gles);
            }
            break :blk try linkWithVertexShader(self.allocator, self.shared_quad_vs, frag_src, self.enabled, self.is_gles);
        } else blk: {
            const vs = try compileShader(self.allocator, gl.GL_VERTEX_SHADER, vert_src, self.is_gles);
            defer gl.glDeleteShader(vs);
            break :blk try linkWithVertexShader(self.allocator, vs, frag_src, self.enabled, self.is_gles);
        };

        if (cache_name) |name| self.trySaveBinary(prog, name);
        return prog;
    }

    fn tryLoadBinary(self: *ProgramCache, name: [:0]const u8) ?gl.GLuint {
        if (comptime gl_mod.is_macos) return null;
        if (comptime !@hasDecl(gl, "glProgramBinary")) return null;

        // NONBLOCK: opening a planted FIFO must not hang startup.
        const fd = std.c.openat(self.dir_fd, name, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true });
        if (fd < 0) return null;
        defer _ = std.c.close(fd);

        const max_bytes = CACHE_HEADER_LEN + MAX_CACHED_BINARY_BYTES;
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(self.allocator);
        var chunk: [16384]u8 = undefined;
        while (true) {
            const n = std.c.read(fd, &chunk, chunk.len);
            if (n == 0) break;
            if (n < 0) {
                if (std.c.errno(n) == .INTR) continue;
                return null;
            }
            const got: usize = @intCast(n);
            if (raw.items.len + got > max_bytes) return null;
            raw.appendSlice(self.allocator, chunk[0..got]) catch return null;
        }

        const decoded = decodeCachedBinary(raw.items) orelse return null;
        const prog = gl.glCreateProgram();
        if (prog == 0) return null;
        gl.glProgramBinary(prog, decoded.format, decoded.bytes.ptr, @intCast(decoded.bytes.len));
        var ok: gl.GLint = 0;
        gl.glGetProgramiv(prog, gl.GL_LINK_STATUS, &ok);
        if (ok == 0) {
            gl.glDeleteProgram(prog);
            return null;
        }
        return prog;
    }

    fn trySaveBinary(self: *ProgramCache, prog: gl.GLuint, name: [:0]const u8) void {
        if (comptime gl_mod.is_macos) return;
        if (comptime !@hasDecl(gl, "glGetProgramBinary")) return;
        var bin_len: gl.GLint = 0;
        gl.glGetProgramiv(prog, gl.GL_PROGRAM_BINARY_LENGTH, &bin_len);
        if (bin_len <= 0 or @as(usize, @intCast(bin_len)) > MAX_CACHED_BINARY_BYTES) return;

        const bin_buf = self.allocator.alloc(u8, @intCast(bin_len)) catch return;
        defer self.allocator.free(bin_buf);

        var actual_len: gl.GLsizei = 0;
        var bin_fmt: gl.GLenum = 0;
        gl.glGetProgramBinary(prog, bin_len, &actual_len, &bin_fmt, bin_buf.ptr);
        if (actual_len <= 0 or actual_len > bin_len) return;

        const encoded = encodeCachedBinary(self.allocator, bin_fmt, bin_buf[0..@intCast(actual_len)]) catch return;
        defer self.allocator.free(encoded);

        // TLS-free: `std.Io.Threaded` and `std.Thread.getCurrentId()` pull native ELF TLS on Android < 29.
        var tmp_buf: [128]u8 = undefined;
        const sfx = tmp_name.next();
        const tmp = std.mem.printSentinel(&tmp_buf, "{s}.{d}.{d}.{d}.tmp", .{ name, sfx.pid, sfx.seq, sfx.ns }, 0) catch return;
        const fd = std.c.openat(self.dir_fd, tmp, .{
            .ACCMODE = .WRONLY,
            .CREAT = true,
            .EXCL = true,
            .CLOEXEC = true,
        }, @as(c_uint, 0o600));
        if (fd < 0) return;

        var off: usize = 0;
        while (off < encoded.len) {
            const n = std.c.write(fd, encoded[off..].ptr, encoded.len - off);
            if (n < 0) {
                if (std.c.errno(n) == .INTR) continue;
                break;
            }
            if (n == 0) break;
            off += @intCast(n);
        }
        const close_rc = std.c.close(fd);
        if (off == encoded.len and close_rc == 0) {
            if (std.c.renameat(self.dir_fd, tmp, self.dir_fd, name) != 0) _ = std.c.unlinkat(self.dir_fd, tmp, 0);
        } else {
            _ = std.c.unlinkat(self.dir_fd, tmp, 0);
        }
    }
};

test "program binary cache container round-trips and GLSL 410 adapter strips ES precision" {
    const encoded = try encodeCachedBinary(std.testing.allocator, 0x8E21, "binary-payload");
    defer std.testing.allocator.free(encoded);
    const decoded = decodeCachedBinary(encoded).?;
    try std.testing.expectEqual(@as(u32, 0x8E21), decoded.format);
    try std.testing.expectEqualStrings("binary-payload", decoded.bytes);

    const adapted = try adaptGlsl(std.testing.allocator, TEXT_FRAG_SRC, false);
    defer if (adapted.owned) std.testing.allocator.free(adapted.text);
    try std.testing.expect(std.mem.startsWith(u8, adapted.text, "#version 410 core\n"));
    try std.testing.expect(std.mem.find(u8, adapted.text, "precision mediump") == null);
}

test "setCacheDir accepts only absolute paths and tolerates its own cacheDir() slice" {
    defer setCacheDir("");
    const longest = "/" ++ @as([cache_dir_buf.len - 2]u8, @splat('d'));
    for ([_][]const u8{ "/var/cache/app", longest }) |good| {
        setCacheDir(good);
        try std.testing.expectEqualStrings(good, cacheDir());
        setCacheDir(cacheDir());
        try std.testing.expectEqualStrings(good, cacheDir());
    }
    setCacheDir("/var/cache/app//");
    try std.testing.expectEqualStrings("/var/cache/app", cacheDir());

    for ([_][]const u8{ "", "/", "cache", "./cache", "../cache", "~/cache", longest ++ "d", "/var/\x00/cache" }) |bad| {
        setCacheDir("/var/cache/app");
        setCacheDir(bad);
        try std.testing.expectEqualStrings("", cacheDir());
    }
}

test "adaptGlsl strips tab-separated precision qualifiers and preserves 1-based line numbers" {
    const src =
        "#version 300 es\n" ++
        "precision\thighp float;\n" ++
        "out vec4 fragColor;\n" ++
        "\tprecision\tmediump int;\n" ++
        "float precision_bias = 1.0;\n" ++
        "// precision lowp float;\n" ++
        "void main() { fragColor = vec4(precision_bias); }";
    const passthrough = try adaptGlsl(std.testing.allocator, src, true);
    try std.testing.expect(!passthrough.owned);
    try std.testing.expectEqualStrings(src, passthrough.text);

    const adapted = try adaptGlsl(std.testing.allocator, src, false);
    defer if (adapted.owned) std.testing.allocator.free(adapted.text);
    const expected_header = "#version 410 core\n#define highp\n#define mediump\n#define lowp\n#line 2\n";
    try std.testing.expect(std.mem.startsWith(u8, adapted.text, expected_header));
    try std.testing.expect(std.mem.find(u8, adapted.text, "precision\thighp") == null);
    try std.testing.expect(std.mem.find(u8, adapted.text, "precision\tmediump") == null);

    const orig_body = src[std.mem.findScalar(u8, src, '\n').? + 1 ..];
    const adapted_body = adapted.text[expected_header.len..];
    try std.testing.expectEqual(
        std.mem.count(u8, orig_body, "\n"),
        std.mem.count(u8, adapted_body, "\n"),
    );

    var line_num: usize = 2;
    var orig_it = std.mem.splitScalar(u8, orig_body, '\n');
    var adapted_it = std.mem.splitScalar(u8, adapted_body, '\n');
    while (orig_it.next()) |orig_line| : (line_num += 1) {
        const got_line = adapted_it.next().?;
        if (line_num == 2 or line_num == 4) {
            try std.testing.expectEqualStrings("", got_line);
        } else {
            try std.testing.expectEqualStrings(orig_line, got_line);
        }
    }
    try std.testing.expectEqual(@as(?[]const u8, null), adapted_it.next());
    try std.testing.expectEqual(@as(usize, 8), line_num);

    // Built-in shaders keep exact post-header line counts as well.
    for ([_][]const u8{ TEXT_FRAG_SRC, SDF_RECT_FRAG_SRC }) |builtin_src| {
        const out = try adaptGlsl(std.testing.allocator, builtin_src, false);
        defer if (out.owned) std.testing.allocator.free(out.text);
        try std.testing.expect(std.mem.startsWith(u8, out.text, expected_header));
        const b_orig = builtin_src[std.mem.findScalar(u8, builtin_src, '\n').? + 1 ..];
        const b_out = out.text[expected_header.len..];
        try std.testing.expectEqual(std.mem.count(u8, b_orig, "\n"), std.mem.count(u8, b_out, "\n"));
    }
}

test "SDF_RECT_FRAG_SRC is pinned so only deliberate shader changes invalidate the program-binary cache" {
    // These bytes feed `programCacheKey`: refactoring the shared `SD_ROUNDED_BOX_GLSL` helper must not
    // silently discard every consumer's on-disk `glProgramBinary` cache. Update the pin with the shader.
    try std.testing.expectEqual(@as(usize, 4434), SDF_RECT_FRAG_SRC.len);
    try std.testing.expectEqual(@as(u64, 0xbca170a1110cf0c6), std.hash.Wyhash.hash(0, SDF_RECT_FRAG_SRC));
    for ([_][]const u8{ SDF_RECT_FRAG_SRC, VIEWPORT_BLIT_FRAG_SRC, IMAGE_FRAG_SRC }) |src| {
        try std.testing.expect(std.mem.find(u8, src, SD_ROUNDED_BOX_GLSL) != null);
        // One edge convention everywhere; the instanced lanes also divide by their group's scale.
        try std.testing.expect(std.mem.find(u8, src, "float hw = 0.55 / max(uPxScale, 1.0);") != null or
            std.mem.find(u8, src, "float hw = 0.55 / (max(uPxScale, 1.0) * vFrame.y);") != null);
    }
}
