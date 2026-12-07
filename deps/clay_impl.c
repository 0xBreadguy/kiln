// Compiled once into the Kiln library (and host tools/tests).
// Provides the C implementation of patched Clay v0.14 plus ABI-safe trampolines.
// Always compile with -DCLAY_DISABLE_SIMD (avoids ARM64 NEON tail-hash collisions in clay.h).

#define CLAY_IMPLEMENTATION
#include "clay.h"

// ABI-safe flat trampoline for Clay's MeasureText callback across 32-bit ARM EABI (softfp),
// ARM64, and x86_64: avoids small-struct-return (`Clay_Dimensions`) calling-convention
// differences between Clang and Zig on 32-bit `arm-linux-androideabi`.
typedef void (*KilnMeasureTextFlatFn)(
    const char *chars,
    int32_t len,
    uint16_t font_id,
    uint16_t font_size,
    uint16_t letter_spacing,
    void *user_data,
    float *out_w,
    float *out_h
);

// Function pointer is static code (never freed) and installed exactly once while holding
// `clay_init_mutex` in Zig before any layout runs, avoiding C11 data races on callback globals.
// Per-instance bridge travels in Clay's per-context `measureTextUserData`.
static KilnMeasureTextFlatFn g_kiln_measure_fn = NULL;
static bool g_kiln_measure_installed = false;

static Clay_Dimensions kiln_clay_measure_trampoline(
    Clay_StringSlice text,
    Clay_TextElementConfig *config,
    void *userData
) {
    Clay_Dimensions dims = { 0.0f, 20.0f };
    if (g_kiln_measure_fn != NULL && userData != NULL) {
        uint16_t fid = config ? config->fontId : 0;
        uint16_t fsz = config ? config->fontSize : 20;
        uint16_t lsp = config ? config->letterSpacing : 0;
        g_kiln_measure_fn(
            text.chars,
            text.length,
            fid,
            fsz,
            lsp,
            userData,
            &dims.width,
            &dims.height
        );
    }
    return dims;
}

// Must be called with the target Clay context current and `clay_init_mutex` held.
void kiln_clay_set_measure_text_flat(KilnMeasureTextFlatFn fn, void *user_data) {
    if (!g_kiln_measure_installed) {
        g_kiln_measure_fn = fn;
        Clay_SetMeasureTextFunction(kiln_clay_measure_trampoline, user_data);
        g_kiln_measure_installed = true;
    } else {
        Clay_Context *ctx = Clay_GetCurrentContext();
        if (ctx != NULL) {
            ctx->measureTextUserData = user_data;
        }
    }
}

// Detaches the current Clay context (if it is `ctx`) before its arena is freed.
void kiln_clay_release_context(void *ctx) {
    if (ctx != NULL && Clay_GetCurrentContext() == (Clay_Context *)ctx) {
        Clay_SetCurrentContext(NULL);
    }
}

// Read the layout high-water mark without exposing Clay internal struct layout to Zig.
int32_t kiln_clay_element_count(void) {
    Clay_Context *ctx = Clay_GetCurrentContext();
    return ctx ? ctx->layoutElements.length : 0;
}

typedef struct KilnClayAbiSizes {
    size_t element_declaration;
    size_t render_command;
    size_t render_command_array;
    size_t element_data;
    size_t text_element_config;
    size_t layout_config;
    size_t render_data;
    size_t error_data;
    size_t arena;
    size_t string;
    size_t off_decl_user_data;
    size_t off_cmd_type;
    size_t off_string_chars;
    size_t off_err_text;
} KilnClayAbiSizes;

// Read-only ABI layout export so Zig tests verify pure-Zig extern structs match clay.h.
void kiln_clay_abi_sizes(KilnClayAbiSizes *out) {
    out->element_declaration = sizeof(Clay_ElementDeclaration);
    out->render_command = sizeof(Clay_RenderCommand);
    out->render_command_array = sizeof(Clay_RenderCommandArray);
    out->element_data = sizeof(Clay_ElementData);
    out->text_element_config = sizeof(Clay_TextElementConfig);
    out->layout_config = sizeof(Clay_LayoutConfig);
    out->render_data = sizeof(Clay_RenderData);
    out->error_data = sizeof(Clay_ErrorData);
    out->arena = sizeof(Clay_Arena);
    out->string = sizeof(Clay_String);
    out->off_decl_user_data = offsetof(Clay_ElementDeclaration, userData);
    out->off_cmd_type = offsetof(Clay_RenderCommand, commandType);
    out->off_string_chars = offsetof(Clay_String, chars);
    out->off_err_text = offsetof(Clay_ErrorData, errorText);
}

// Resolves an element's post-layout bounding box and its enclosing Clay clip box
// (intersected across all nested clip/scroll ancestors and the logical viewport).
// Returns true iff `elem_id` was declared in the most recent layout pass.
bool kiln_clay_resolve_element_box(
    uint32_t elem_id,
    float *out_x,
    float *out_y,
    float *out_w,
    float *out_h,
    float *out_clip_x,
    float *out_clip_y,
    float *out_clip_w,
    float *out_clip_h
) {
    Clay_Context *ctx = Clay_GetCurrentContext();
    if (ctx == NULL || elem_id == 0) return false;

    Clay_LayoutElementHashMapItem *item = Clay__GetHashMapItem(elem_id);
    if (item == NULL ||
        item == &Clay_LayoutElementHashMapItem_DEFAULT ||
        item->generation != ctx->generation + 1 ||
        item->layoutElement == NULL) {
        return false;
    }

    *out_x = item->boundingBox.x;
    *out_y = item->boundingBox.y;
    *out_w = item->boundingBox.width;
    *out_h = item->boundingBox.height;

    float cx0 = 0.0f;
    float cy0 = 0.0f;
    float cx1 = ctx->layoutDimensions.width;
    float cy1 = ctx->layoutDimensions.height;

    Clay_LayoutElement *base = ctx->layoutElements.internalArray;
    int32_t count = ctx->layoutElements.length;
    Clay_LayoutElementHashMapItem *cur = item;
    for (int depth = 0; depth < 32; depth++) {
        if (cur->layoutElement < base || cur->layoutElement >= base + count) break;
        int32_t idx = (int32_t)(cur->layoutElement - base);
        if (idx < 0 || idx >= ctx->layoutElementClipElementIds.length) break;
        uint32_t clip_id = (uint32_t)Clay__int32_tArray_GetValue(&ctx->layoutElementClipElementIds, idx);
        if (clip_id == 0 || clip_id == cur->elementId.id) break;
        Clay_LayoutElementHashMapItem *clip_item = Clay__GetHashMapItem(clip_id);
        if (clip_item == NULL ||
            clip_item == &Clay_LayoutElementHashMapItem_DEFAULT ||
            clip_item->generation != ctx->generation + 1 ||
            clip_item->layoutElement == NULL) {
            break;
        }
        float ax0 = clip_item->boundingBox.x;
        float ay0 = clip_item->boundingBox.y;
        float ax1 = ax0 + clip_item->boundingBox.width;
        float ay1 = ay0 + clip_item->boundingBox.height;
        if (ax0 > cx0) cx0 = ax0;
        if (ay0 > cy0) cy0 = ay0;
        if (ax1 < cx1) cx1 = ax1;
        if (ay1 < cy1) cy1 = ay1;
        cur = clip_item;
    }

    *out_clip_x = cx0;
    *out_clip_y = cy0;
    *out_clip_w = (cx1 > cx0) ? (cx1 - cx0) : 0.0f;
    *out_clip_h = (cy1 > cy0) ? (cy1 - cy0) : 0.0f;
    return true;
}
