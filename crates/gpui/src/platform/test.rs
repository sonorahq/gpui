#[cfg(any(test, feature = "test-support"))]
pub(super) mod dispatcher;
mod display;
mod platform;
mod window;

use display::TestDisplay;
pub use platform::TestPlatform;
pub use window::TestWindow;

use std::{cell::Cell, rc::Rc};

#[derive(Default)]
pub(super) struct QuitCallback(Rc<Cell<Option<Box<dyn FnMut() -> bool>>>>);

impl QuitCallback {
    pub(super) fn set(&self, callback: Box<dyn FnMut() -> bool>) {
        self.0.set(Some(callback));
    }

    pub(super) fn request(&self, executor: &crate::ForegroundExecutor) {
        let callback = self.0.clone();
        executor
            .spawn(async move {
                if let Some(mut quit) = callback.take()
                    && !quit()
                {
                    callback.set(Some(quit));
                }
            })
            .detach();
    }
}
