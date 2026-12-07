//! Opt-in `kiln-behaviors` module: pure, zero-rendering, libc-free interaction state machines.
//!
//! Leaves target/libc unset just like `kiln-core`, so consumers can import `kiln-behaviors`
//! on native desktops, Android, or freestanding `wasm32` with zero host imports.
pub const text_edit = @import("behaviors/text_edit.zig");
pub const slider = @import("behaviors/slider.zig");
pub const scroll = @import("behaviors/scroll.zig");
pub const list_nav = @import("behaviors/list_nav.zig");
pub const tab_focus = @import("behaviors/tab_focus.zig");

pub const TextEdit = text_edit.TextEdit;
pub const SliderState = slider.SliderState;
pub const ScrollState = scroll.ScrollState;
pub const ListNav = list_nav.ListNav;
pub const FocusItem = tab_focus.FocusItem;
pub const TabFocusOrder = tab_focus.TabFocusOrder;

test {
    _ = text_edit;
    _ = slider;
    _ = scroll;
    _ = list_nav;
    _ = tab_focus;
}
