use super::{Window, WindowGlyphCache};
use crate::App;

impl Window {
    /// Frees what the window keeps only to draw its next frames faster.
    pub(crate) fn compact(&mut self) {
        if let Some(layout_engine) = self.layout_engine.as_mut() {
            layout_engine.compact();
        }
        self.rendered_frame.records.compact();
        self.rendered_frame.dispatch_tree.compact();
        self.glyph_cache = WindowGlyphCache::new();
    }
}

impl App {
    /// Frees what every window keeps only to draw its next frames faster, such as the layout of
    /// elements that left and the space the largest frame built its elements in. Nothing looks
    /// different, but the next frame takes longer, so call it when much was just let go of and
    /// nobody is scrolling, such as some seconds after a page was left. A window that is being
    /// updated is left out.
    pub fn compact_windows(&mut self) {
        for window in self.windows.values_mut().flatten() {
            window.compact();
        }
        self.element_arena.borrow_mut().compact();
    }
}
