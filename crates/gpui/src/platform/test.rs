#[cfg(any(test, feature = "test-support"))]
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

pub use window::TestWindow;
