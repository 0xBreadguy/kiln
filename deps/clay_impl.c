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

bool kiln_clay_layout_overflowed(void) {
    Clay_Context *ctx = Clay_GetCurrentContext();
    return ctx && (ctx->booleanWarnings.maxElementsExceeded ||
                   ctx->booleanWarnings.maxRenderCommandsExceeded ||
                   ctx->booleanWarnings.maxTextMeasureCacheExceeded);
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

typedef struct {
    float x0, y0, x1, y1;
} KilnClipBounds;

// Clay pushes 0 for CLAY_CLIP_TO_NONE, or one inherited scissor for an attached
// floating root. Walk local clips first, then stop at that inherited scissor.
static KilnClipBounds kiln_clay_clip_bounds(Clay_Context *ctx, Clay_LayoutElement *elem) {
    KilnClipBounds clip = { 0, 0, ctx->layoutDimensions.width, ctx->layoutDimensions.height };
    Clay_LayoutElement *base = ctx->layoutElements.internalArray;
    uint32_t root_clip_id = elem->rootClipElementId;
    const Clay__LayoutElementTreeRoot *tree_root = NULL;
    if (elem->treeRootIndex >= 0 && elem->treeRootIndex < ctx->layoutElementTreeRoots.length) {
        tree_root = Clay__LayoutElementTreeRootArray_Get(&ctx->layoutElementTreeRoots, elem->treeRootIndex);
    }
    for (int depth = 0; depth < 64; ++depth) {
        if (elem < base || elem >= base + ctx->layoutElements.length) break;
        int32_t idx = (int32_t)(elem - base);
        if (idx >= ctx->layoutElementClipElementIds.length) break;
        uint32_t clip_id = (uint32_t)Clay__int32_tArray_GetValue(&ctx->layoutElementClipElementIds, idx);
        if (clip_id == 0 || clip_id == elem->id) break;
        if (clip_id == root_clip_id && tree_root && tree_root->hasEmittedClip) {
            Clay_BoundingBox box = tree_root->emittedClipBox;
            if (tree_root->emittedClip.horizontal) {
                if (box.x > clip.x0) clip.x0 = box.x;
                if (box.x + box.width < clip.x1) clip.x1 = box.x + box.width;
            }
            if (tree_root->emittedClip.vertical) {
                if (box.y > clip.y0) clip.y0 = box.y;
                if (box.y + box.height < clip.y1) clip.y1 = box.y + box.height;
            }
            break;
        }
        Clay_LayoutElementHashMapItem *item = Clay__GetHashMapItem(clip_id);
        if (!item || item == &Clay_LayoutElementHashMapItem_DEFAULT ||
            item->generation != ctx->generation + 1 || !item->layoutElement) break;

        elem = item->layoutElement;
        Clay_ClipElementConfig *config = Clay__FindElementConfigWithType(elem, CLAY__ELEMENT_CONFIG_TYPE_CLIP).clipElementConfig;
        Clay_BoundingBox box = item->boundingBox;
        if (!config || config->horizontal) {
            if (box.x > clip.x0) clip.x0 = box.x;
            if (box.x + box.width < clip.x1) clip.x1 = box.x + box.width;
        }
        if (!config || config->vertical) {
            if (box.y > clip.y0) clip.y0 = box.y;
            if (box.y + box.height < clip.y1) clip.y1 = box.y + box.height;
        }
        if (clip_id == root_clip_id) break;
    }
    return clip;
}

// Resolve a declared element and the scissors applied to it in the completed layout.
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
    if (ctx == NULL || elem_id == 0 || ctx->booleanWarnings.maxElementsExceeded) return false;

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

    KilnClipBounds clip = kiln_clay_clip_bounds(ctx, item->layoutElement);
    *out_clip_x = clip.x0;
    *out_clip_y = clip.y0;
    *out_clip_w = clip.x1 > clip.x0 ? clip.x1 - clip.x0 : 0.0f;
    *out_clip_h = clip.y1 > clip.y0 ? clip.y1 - clip.y0 : 0.0f;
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
    // Clay skips closing open parents on overflow, so their child arrays may be unset.
    if (ctx->booleanWarnings.maxElementsExceeded) return 0;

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

// Inverts Clay's element child lists and floating attach targets into `out_parents[0..count)`
// (`0xFFFFFFFFu` = top level). Returns the number of elements written (0 on overflow/no context).
int32_t kiln_clay_fill_parents(uint32_t *out_parents, int32_t capacity) {
    Clay_Context *ctx = Clay_GetCurrentContext();
    if (ctx == NULL || out_parents == NULL || capacity <= 0) return 0;
    if (ctx->booleanWarnings.maxElementsExceeded) return 0;

    int32_t count = ctx->layoutElements.length;
    if (count <= 0) return 0;
    if (count > capacity) count = capacity;

    for (int32_t i = 0; i < count; ++i) out_parents[i] = 0xFFFFFFFFu;

    Clay_LayoutElement *elems = ctx->layoutElements.internalArray;
    for (int32_t i = 0; i < count; ++i) {
        Clay_LayoutElement *el = &elems[i];
        if (!Clay__ElementHasConfig(el, CLAY__ELEMENT_CONFIG_TYPE_TEXT)) {
            int32_t child_count = (int32_t)el->childrenOrTextContent.children.length;
            for (int32_t c = 0; c < child_count; ++c) {
                int32_t child = el->childrenOrTextContent.children.elements[c];
                if (child > i && child < count) out_parents[child] = (uint32_t)i;
            }
        }
        if (Clay__ElementHasConfig(el, CLAY__ELEMENT_CONFIG_TYPE_FLOATING)) {
            Clay_FloatingElementConfig *floating =
                Clay__FindElementConfigWithType(el, CLAY__ELEMENT_CONFIG_TYPE_FLOATING).floatingElementConfig;
            if (floating != NULL && floating->parentId != 0) {
                int32_t target = kiln_clay_element_index(floating->parentId);
                if (target >= 0 && target < i) out_parents[i] = (uint32_t)target;
            }
        }
    }
    return count;
}

static bool kiln_clay_check_node_hit(
    Clay_Context *ctx,
    const Clay__LayoutElementTreeRoot *root,
    int32_t idx,
    Clay_Vector2 pos,
    uint32_t elem_id,
    bool check_target_clip,
    bool *found_in_root
) {
    Clay_LayoutElement *elem = &ctx->layoutElements.internalArray[idx];
    Clay_LayoutElementHashMapItem *map_item = Clay__GetHashMapItem(elem->id);
    if (map_item == NULL ||
        map_item == &Clay_LayoutElementHashMapItem_DEFAULT ||
        map_item->generation != ctx->generation + 1) {
        return false;
    }

    Clay_BoundingBox box = map_item->boundingBox;
    box.x -= root->pointerOffset.x;
    box.y -= root->pointerOffset.y;
    if (!Clay__PointIsInsideRect(pos, box)) return false;

    bool is_target = (map_item->elementId.id == elem_id || map_item->idAlias == elem_id);
    if (is_target && !check_target_clip) return true;

    KilnClipBounds clip = kiln_clay_clip_bounds(ctx, elem);
    if (pos.x < clip.x0 || pos.x > clip.x1 || pos.y < clip.y0 || pos.y > clip.y1) return false;
    *found_in_root = true;
    return is_target;
}

// Pure read-only z-ordered Clay hit test without mutating `pointerInfo`, `pointerOverIds`,
// `layoutElementChildrenBuffer`, or invoking `onHoverFunction` (safe to call even from inside
// `Clay_OnHover`). Returns true iff `(x, y)` hits `elem_id` without being intercepted by any
// higher `CLAY_POINTER_CAPTURE_MODE_CAPTURE` floating root. When `check_target_clip` is false,
// higher capturing roots still enforce their own clips while `elem_id` itself relies on the
// caller's effective (e.g. group-moved) clip check.
bool kiln_clay_point_hits_element_ex(uint32_t elem_id, float x, float y, bool check_target_clip) {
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
        if (kiln_clay_check_node_hit(ctx, root, root_idx, pos, elem_id, check_target_clip, &found_in_root)) {
            return true;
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

            if (kiln_clay_check_node_hit(ctx, root, child_idx, pos, elem_id, check_target_clip, &found_in_root)) {
                return true;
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

bool kiln_clay_point_hits_element(uint32_t elem_id, float x, float y) {
    return kiln_clay_point_hits_element_ex(elem_id, x, y, true);
}

static bool kiln_derived_map_put(
    uint32_t *keys,
    uint8_t *vals,
    int32_t cap,
    int32_t *count,
    uint32_t key,
    uint8_t val
) {
    if (val == 0) return true;
    uint32_t mask = (uint32_t)(cap - 1);
    uint32_t slot = key & mask;
    while (vals[slot] != 0) {
        if (keys[slot] == key) {
            vals[slot] = val;
            return true;
        }
        slot = (slot + 1) & mask;
    }
    if ((*count + 1) * 2 >= cap) return false;
    keys[slot] = key;
    vals[slot] = val;
    (*count)++;
    return true;
}

static uint8_t kiln_derived_map_get(const uint32_t *keys, const uint8_t *vals, int32_t cap, uint32_t key) {
    uint32_t mask = (uint32_t)(cap - 1);
    uint32_t slot = key & mask;
    while (vals[slot] != 0) {
        if (keys[slot] == key) return vals[slot];
        slot = (slot + 1) & mask;
    }
    return 0;
}

// Propagates element group tags through Clay's full element hierarchy (including non-clip
// containers, borders, betweenChildren dividers, text lines, and floating roots) into
// `out_cmd_groups[0..cmd_count)` for the live Clay context's render command array.
// Returns `cmd_count` on success, `0` when `cmds` is not the live Clay command array or
// no tagged element is present, or `-1` when a caller scratch buffer must grow.
int32_t kiln_clay_fill_command_groups(
    const Clay_RenderCommand *cmds,
    int32_t cmd_count,
    const uint32_t *tag_ids,
    const uint8_t *tag_groups,
    int32_t tag_count,
    uint32_t *scratch_parents,
    uint8_t *scratch_elem_groups,
    int32_t elem_cap,
    uint32_t *scratch_map_keys,
    uint8_t *scratch_map_vals,
    int32_t map_cap,
    uint8_t *out_cmd_groups
) {
    Clay_Context *ctx = Clay_GetCurrentContext();
    if (!ctx || !cmds || cmd_count <= 0 || tag_count <= 0 || !out_cmd_groups) return 0;
    if (cmds != ctx->renderCommands.internalArray || cmd_count > ctx->renderCommands.length) return 0;
    if (ctx->booleanWarnings.maxElementsExceeded) return 0;
    if (map_cap < 16 || (map_cap & (map_cap - 1)) != 0) return -1;

    int32_t elem_count = ctx->layoutElements.length;
    if (elem_count <= 0) return 0;
    if (elem_count > elem_cap) return -1;

    for (int32_t i = 0; i < elem_count; ++i) scratch_elem_groups[i] = 0;
    bool any_tagged = false;
    for (int32_t t = 0; t < tag_count; ++t) {
        if (tag_groups[t] == 0) continue;
        int32_t idx = kiln_clay_element_index(tag_ids[t]);
        if (idx >= 0 && idx < elem_count) {
            scratch_elem_groups[idx] = tag_groups[t];
            any_tagged = true;
        }
    }
    if (!any_tagged) return 0;

    if (kiln_clay_fill_parents(scratch_parents, elem_count) != elem_count) return 0;
    for (int32_t i = 0; i < elem_count; ++i) {
        uint32_t p = scratch_parents[i];
        if (scratch_elem_groups[i] == 0 && p < (uint32_t)i) {
            scratch_elem_groups[i] = scratch_elem_groups[p];
        }
    }

    for (int32_t i = 0; i < map_cap; ++i) scratch_map_vals[i] = 0;
    int32_t map_count = 0;
    Clay_LayoutElement *elems = ctx->layoutElements.internalArray;
    for (int32_t i = 0; i < elem_count; ++i) {
        uint8_t g = scratch_elem_groups[i];
        if (g == 0) continue;
        Clay_LayoutElement *el = &elems[i];
        if (Clay__ElementHasConfig(el, CLAY__ELEMENT_CONFIG_TYPE_TEXT)) {
            Clay__TextElementData *td = el->childrenOrTextContent.textElementData;
            if (td) {
                for (int32_t l = 0; l < td->wrappedLines.length; ++l) {
                    uint32_t tid = Clay__HashNumber((uint32_t)l, el->id).id;
                    if (!kiln_derived_map_put(scratch_map_keys, scratch_map_vals, map_cap, &map_count, tid, g)) return -1;
                }
            }
            continue;
        }
        if (Clay__ElementHasConfig(el, CLAY__ELEMENT_CONFIG_TYPE_BORDER)) {
            uint32_t child_len = (uint32_t)el->childrenOrTextContent.children.length;
            uint32_t bid = Clay__HashNumber(el->id, child_len).id;
            if (!kiln_derived_map_put(scratch_map_keys, scratch_map_vals, map_cap, &map_count, bid, g)) return -1;
            Clay_BorderElementConfig *bc = Clay__FindElementConfigWithType(el, CLAY__ELEMENT_CONFIG_TYPE_BORDER).borderElementConfig;
            if (bc && bc->width.betweenChildren > 0 && bc->color.a > 0) {
                for (uint32_t c = 1; c < child_len; ++c) {
                    uint32_t did = Clay__HashNumber(el->id, child_len + 1 + c).id;
                    if (!kiln_derived_map_put(scratch_map_keys, scratch_map_vals, map_cap, &map_count, did, g)) return -1;
                }
            }
        }
    }

    for (int32_t r = 0; r < ctx->layoutElementTreeRoots.length; ++r) {
        const Clay__LayoutElementTreeRoot *root = Clay__LayoutElementTreeRootArray_Get(&ctx->layoutElementTreeRoots, r);
        if (!root->hasEmittedClip || root->clipElementId == 0) continue;
        int32_t clip_idx = kiln_clay_element_index(root->clipElementId);
        if (clip_idx < 0 || clip_idx >= elem_count) continue;
        uint8_t cg = scratch_elem_groups[clip_idx];
        if (cg == 0 || root->layoutElementIndex < 0 || root->layoutElementIndex >= elem_count) continue;
        Clay_LayoutElement *root_el = &elems[root->layoutElementIndex];
        uint32_t sid = Clay__HashNumber(root_el->id, (uint32_t)root_el->childrenOrTextContent.children.length + 10).id;
        if (!kiln_derived_map_put(scratch_map_keys, scratch_map_vals, map_cap, &map_count, sid, cg)) return -1;
    }

    for (int32_t c = 0; c < cmd_count; ++c) {
        const Clay_RenderCommand *cmd = &cmds[c];
        if (cmd->commandType == CLAY_RENDER_COMMAND_TYPE_SCISSOR_END || cmd->id == 0) {
            out_cmd_groups[c] = 0;
            continue;
        }
        int32_t idx = kiln_clay_element_index(cmd->id);
        if (idx >= 0 && idx < elem_count) {
            out_cmd_groups[c] = scratch_elem_groups[idx];
        } else {
            out_cmd_groups[c] = kiln_derived_map_get(scratch_map_keys, scratch_map_vals, map_cap, cmd->id);
        }
    }
    return cmd_count;
}
