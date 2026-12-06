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
