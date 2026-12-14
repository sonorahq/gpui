mod dispatcher;
mod display;
mod platform;
mod window;

cfg_select! {
    any(test, feature = "test-support") => {
        pub use dispatcher::TestDispatcher;
    }
    _ => {
        pub(crate) use dispatcher::TestDispatcher;
    }
}
pub(crate) use display::*;
pub(crate) use platform::*;
pub(crate) use window::*;
