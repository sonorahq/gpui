#[cfg(any(test, feature = "test-support"))]
pub(super) mod dispatcher;
mod display;
mod platform;
mod window;

use display::TestDisplay;
pub use platform::TestPlatform;
pub use window::TestWindow;
