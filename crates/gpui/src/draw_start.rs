//! A notification for when a window is about to be drawn.
//!
//! GPUI has no interest in what an embedder does with this. The motivating
//! consumer asks the operating system for the memory a draw is about to use,
//! which it may have reclaimed while the windows had nothing to draw.

use std::sync::OnceLock;

/// Called on the main thread before a window's elements are built.
pub type DrawStartHook = fn();

static HOOK: OnceLock<DrawStartHook> = OnceLock::new();

/// Installs the draw start hook, one for the process.
///
/// It runs before every draw of every window, so it must be cheap, and must
/// not block, panic or re-enter GPUI.
///
/// Returns `false` if a hook was already installed, in which case it is kept.
pub fn set_draw_start_hook(hook: DrawStartHook) -> bool {
    HOOK.set(hook).is_ok()
}

pub(crate) fn draw_starts() {
    if let Some(hook) = HOOK.get() {
        hook();
    }
}

#[cfg(test)]
mod tests {
    use crate::TestAppContext;
    use std::cell::Cell;
    use std::sync::Once;

    static INSTALL: Once = Once::new();

    thread_local! {
        static CALLS: Cell<usize> = const { Cell::new(0) };
    }

    #[gpui::test]
    fn the_hook_runs_once_for_each_draw(cx: &mut TestAppContext) {
        // The test runs several times in one process with `ITERATIONS` set.
        INSTALL.call_once(|| {
            assert!(
                super::set_draw_start_hook(|| CALLS.set(CALLS.get() + 1)),
                "no other test installs a hook"
            );
        });
        assert!(!super::set_draw_start_hook(|| {}), "the first hook is kept");
        let cx = cx.add_empty_window();
        let before = CALLS.get();
        cx.run_until_parked();
        assert_eq!(
            CALLS.get(),
            before,
            "a window with nothing to draw is silent"
        );
        for draws in 1..=2 {
            cx.update(|window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            });
            assert_eq!(CALLS.get(), before + draws);
        }
    }
}
