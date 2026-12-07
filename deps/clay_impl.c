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

// Returns the 0-based `layoutElements` index of `elem_id` in the most recent completed
// layout pass, or -1 if `elem_id` was not declared this frame.
int32_t kiln_clay_element_index(uint32_t elem_id) {
    Clay_Context *ctx = Clay_GetCurrentContext();
    if (ctx == NULL || elem_id == 0) return -1;

    Clay_LayoutElementHashMapItem *item = Clay__GetHashMapItem(elem_id);
    if (item == NULL ||
        item == &Clay_LayoutElementHashMapItem_DEFAULT ||
        item->generation != ctx->generation + 1 ||
        item->layoutElement == NULL) {
        return -1;
    }

    Clay_LayoutElement *base = ctx->layoutElements.internalArray;
    int32_t count = ctx->layoutElements.length;
    if (item->layoutElement < base || item->layoutElement >= base + count) return -1;
    return (int32_t)(item->layoutElement - base);
}

typedef struct {
    int32_t elem_idx;
    int32_t next_child;
} KilnDfsFrame;

// High bit of packed paint rank marks elements belonging to a floating Clay tree root.
static const uint32_t KILN_PAINT_FLOATING_BIT = 0x80000000u;

// Assigns 1-based pre-order Clay paint ranks across all zIndex-sorted tree roots
// (`layoutElementTreeRoots[0..N)`), setting `KILN_PAINT_FLOATING_BIT` on elements inside
// floating roots. Uses a local O(depth) DFS stack (never mutating Clay's scratch buffers)
// and zero heap allocations.
int32_t kiln_clay_fill_paint_ranks(uint32_t *out_ids, uint32_t *out_ranks, int32_t capacity) {
    Clay_Context *ctx = Clay_GetCurrentContext();
    if (ctx == NULL || out_ids == NULL || out_ranks == NULL || capacity <= 0) return 0;

    int32_t count = ctx->layoutElements.length;
    if (count <= 0) return 0;
    if (count > capacity) count = capacity;

    Clay_LayoutElement *elems = ctx->layoutElements.internalArray;
    for (int32_t i = 0; i < count; ++i) {
        out_ids[i] = elems[i].id;
        out_ranks[i] = 0;
    }

    KilnDfsFrame stack[256];
    uint32_t next_rank = 1;
    for (int32_t r = 0; r < ctx->layoutElementTreeRoots.length; ++r) {
        Clay__LayoutElementTreeRoot *root = Clay__LayoutElementTreeRootArray_Get(&ctx->layoutElementTreeRoots, r);
        int32_t root_idx = root->layoutElementIndex;
        if (root_idx < 0 || root_idx >= count) continue;
        if (out_ranks[root_idx] != 0) continue;

        uint32_t flags = Clay__ElementHasConfig(&elems[root_idx], CLAY__ELEMENT_CONFIG_TYPE_FLOATING)
            ? KILN_PAINT_FLOATING_BIT
            : 0u;
        out_ranks[root_idx] = (next_rank++) | flags;

        int32_t sp = 0;
        stack[sp++] = (KilnDfsFrame){ .elem_idx = root_idx, .next_child = 0 };
        while (sp > 0) {
            KilnDfsFrame *top = &stack[sp - 1];
            Clay_LayoutElement *elem = &elems[top->elem_idx];
            if (Clay__ElementHasConfig(elem, CLAY__ELEMENT_CONFIG_TYPE_TEXT) ||
                top->next_child >= (int32_t)elem->childrenOrTextContent.children.length) {
                sp--;
                continue;
            }
            int32_t child_idx = elem->childrenOrTextContent.children.elements[top->next_child++];
            if (child_idx < 0 || child_idx >= count) continue;
            if (out_ranks[child_idx] != 0) continue;
            out_ranks[child_idx] = (next_rank++) | flags;
            if (sp < (int32_t)(sizeof(stack) / sizeof(stack[0]))) {
                stack[sp++] = (KilnDfsFrame){ .elem_idx = child_idx, .next_child = 0 };
            }
        }
    }
    return count;
}

static bool kiln_clay_element_contains_point(
    Clay_Context *ctx,
    Clay_LayoutElement *base,
    int32_t elem_count,
    const Clay__LayoutElementTreeRoot *root,
    int32_t idx,
    Clay_Vector2 pos,
    Clay_LayoutElementHashMapItem **out_map_item
) {
    Clay_LayoutElement *elem = &base[idx];
    Clay_LayoutElementHashMapItem *map_item = Clay__GetHashMapItem(elem->id);
    *out_map_item = map_item;
    if (map_item == NULL ||
        map_item == &Clay_LayoutElementHashMapItem_DEFAULT ||
        map_item->generation != ctx->generation + 1) {
        return false;
    }

    Clay_BoundingBox box = map_item->boundingBox;
    box.x -= root->pointerOffset.x;
    box.y -= root->pointerOffset.y;
    if (!Clay__PointIsInsideRect(pos, box)) return false;

    int32_t cur_idx = idx;
    for (int depth = 0; depth < 32; ++depth) {
        if (cur_idx < 0 || cur_idx >= ctx->layoutElementClipElementIds.length) break;
        uint32_t clip_id = (uint32_t)Clay__int32_tArray_GetValue(&ctx->layoutElementClipElementIds, cur_idx);
        if (clip_id == 0) break;
        Clay_LayoutElementHashMapItem *clip_item = Clay__GetHashMapItem(clip_id);
        if (clip_item == NULL ||
            clip_item == &Clay_LayoutElementHashMapItem_DEFAULT ||
            clip_item->generation != ctx->generation + 1 ||
            clip_item->layoutElement == NULL) {
            break;
        }
        if (!Clay__PointIsInsideRect(pos, clip_item->boundingBox)) return false;
        // Floating roots scissor only to `root->clipElementId` (`clay.h:2711`, `3965`),
        // never intersecting clips outside the floating root.
        if (root->clipElementId != 0 && clip_id == root->clipElementId) break;
        if (clip_item->layoutElement < base || clip_item->layoutElement >= base + elem_count) break;
        int32_t next_idx = (int32_t)(clip_item->layoutElement - base);
        if (next_idx == cur_idx) break;
        cur_idx = next_idx;
    }
    return true;
}

// Pure read-only z-ordered Clay hit test without mutating `pointerInfo`, `pointerOverIds`,
// `layoutElementChildrenBuffer`, or invoking `onHoverFunction` (safe to call even from inside
// `Clay_OnHover`). Returns true iff `(x, y)` hits `elem_id` without being intercepted by any
// higher `CLAY_POINTER_CAPTURE_MODE_CAPTURE` floating root.
bool kiln_clay_point_hits_element(uint32_t elem_id, float x, float y) {
    Clay_Context *ctx = Clay_GetCurrentContext();
    if (ctx == NULL || elem_id == 0 || ctx->booleanWarnings.maxElementsExceeded) return false;

    Clay_Vector2 pos = { x, y };
    Clay_LayoutElement *base = ctx->layoutElements.internalArray;
    int32_t elem_count = ctx->layoutElements.length;
    KilnDfsFrame stack[256];

    for (int32_t root_i = ctx->layoutElementTreeRoots.length - 1; root_i >= 0; --root_i) {
        Clay__LayoutElementTreeRoot *root = Clay__LayoutElementTreeRootArray_Get(&ctx->layoutElementTreeRoots, root_i);
        int32_t root_idx = root->layoutElementIndex;
        if (root_idx < 0 || root_idx >= elem_count) continue;

        bool found_in_root = false;
        Clay_LayoutElementHashMapItem *root_item = NULL;
        if (kiln_clay_element_contains_point(ctx, base, elem_count, root, root_idx, pos, &root_item)) {
            found_in_root = true;
            if (root_item->elementId.id == elem_id || root_item->idAlias == elem_id) return true;
        }

        int32_t sp = 0;
        stack[sp++] = (KilnDfsFrame){ .elem_idx = root_idx, .next_child = 0 };
        while (sp > 0) {
            KilnDfsFrame *top = &stack[sp - 1];
            Clay_LayoutElement *elem = &base[top->elem_idx];
            if (Clay__ElementHasConfig(elem, CLAY__ELEMENT_CONFIG_TYPE_TEXT) ||
                top->next_child >= (int32_t)elem->childrenOrTextContent.children.length) {
                sp--;
                continue;
            }
            int32_t child_idx = elem->childrenOrTextContent.children.elements[top->next_child++];
            if (child_idx < 0 || child_idx >= elem_count) continue;

            Clay_LayoutElementHashMapItem *child_item = NULL;
            if (kiln_clay_element_contains_point(ctx, base, elem_count, root, child_idx, pos, &child_item)) {
                found_in_root = true;
                if (child_item->elementId.id == elem_id || child_item->idAlias == elem_id) return true;
            }
            if (sp < (int32_t)(sizeof(stack) / sizeof(stack[0]))) {
                stack[sp++] = (KilnDfsFrame){ .elem_idx = child_idx, .next_child = 0 };
            }
        }

        Clay_LayoutElement *root_elem = &base[root_idx];
        if (found_in_root &&
            Clay__ElementHasConfig(root_elem, CLAY__ELEMENT_CONFIG_TYPE_FLOATING) &&
            Clay__FindElementConfigWithType(root_elem, CLAY__ELEMENT_CONFIG_TYPE_FLOATING)
                .floatingElementConfig->pointerCaptureMode == CLAY_POINTER_CAPTURE_MODE_CAPTURE) {
            return false;
        }
    }
    return false;
}
