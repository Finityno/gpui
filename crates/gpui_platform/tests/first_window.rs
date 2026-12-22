//! An app that runs from a bundle has its first window drawn and on screen before AppKit
//! finishes launching it.
//!
//! AppKit needs the main thread for this, so the test has a harness of its own. It starts itself
//! again as a plain executable and from a bundle, and neither run activates itself.

#[cfg(target_os = "macos")]
fn main() {
    macos::main();
}

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
mod macos {
    use std::{cell::Cell, fs, path::Path, process::Command, ptr::NonNull, rc::Rc, time::Duration};

    use anyhow::{Context as _, Result, ensure};
    use block2::RcBlock;
    use gpui::{
        App, Bounds, Context, Render, Window, WindowBounds, WindowOptions, div, prelude::*, px,
        size,
    };
    use libtest_mimic::{Arguments, Trial};
    use objc2_foundation::{NSNotification, NSNotificationCenter, ns_string};

    const LAUNCHED: &str = "GPUI_FIRST_WINDOW_LAUNCHED";

    const INFO_PLIST: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>first_window</string>
    <key>CFBundleIdentifier</key><string>dev.gpui.tests.first-window</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
"#;

    pub(crate) fn main() {
        if std::env::var_os(LAUNCHED).is_some() {
            launch();
            return;
        }
        let test = Trial::test("the_first_window_is_drawn_before_a_bundled_app_finishes_launching", || {
            compare_launches().map_err(|error| format!("{error:#}").into())
        });
        libtest_mimic::run(&Arguments::from_args(), vec![test]).exit();
    }

    fn compare_launches() -> Result<()> {
        let executable = std::env::current_exe()?;
        // What an unbundled app shows waits for its Dock icon and menu bar.
        let output = launched(&executable)?;
        ensure!(output == "launched frame frame", "unbundled: {output:?}");

        let directory = std::env::temp_dir().join(format!("gpui-first-window-{}", std::process::id()));
        let contents = directory.join("First Window.app/Contents");
        let bundled = contents.join("MacOS/first_window");
        fs::create_dir_all(contents.join("MacOS"))?;
        fs::write(contents.join("Info.plist"), INFO_PLIST)?;
        fs::copy(&executable, &bundled)?;
        let output = launched(&bundled);
        fs::remove_dir_all(&directory)?;
        let output = output?;
        ensure!(output == "frame frame launched", "bundled: {output:?}");
        Ok(())
    }

    #[expect(clippy::disallowed_methods, reason = "no executor runs here")]
    fn launched(executable: &Path) -> Result<String> {
        let output = Command::new(executable)
            .env(LAUNCHED, "1")
            .output()
            .with_context(|| format!("starting {}", executable.display()))?;
        ensure!(
            output.status.success(),
            "{} failed: {}",
            executable.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(String::from_utf8(output.stdout)?.lines().collect::<Vec<_>>().join(" "))
    }

    struct Empty;

    impl Render for Empty {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().bg(gpui::red())
        }
    }

    /// Opens one window that is shown by opening it and one that is shown by activating it, and
    /// prints the order in which AppKit finished launching and each was asked for its first frame,
    /// which it draws and presents in the same call. Rendering alone would not tell: opening a
    /// window renders it without presenting it.
    fn launch() {
        // The launch and a frame from each window.
        let left = Rc::new(Cell::new(3));
        let happened = {
            let left = left.clone();
            move |what| {
                println!("{what}");
                left.set(left.get() - 1);
            }
        };
        let launched = RcBlock::new({
            let happened = happened.clone();
            move |_: NonNull<NSNotification>| happened("launched")
        });
        // SAFETY: the block takes the one argument AppKit passes it, on the thread that posts the
        // notification, which is this one.
        let _observer = unsafe {
            NSNotificationCenter::defaultCenter().addObserverForName_object_queue_usingBlock(
                Some(ns_string!("NSApplicationDidFinishLaunchingNotification")),
                None,
                None,
                &launched,
            )
        };
        gpui_platform::application().run(move |cx: &mut App| {
            cx.spawn(async move |cx| {
                // What has not happened by then is missing from the output.
                for _ in 0..2000 {
                    if left.get() <= 0 {
                        break;
                    }
                    cx.background_executor().timer(Duration::from_millis(5)).await;
                }
                cx.update(|cx| cx.quit());
            })
            .detach();
            for show in [true, false] {
                let bounds = Bounds::centered(None, size(px(120.), px(80.)), cx);
                let window = cx
                    .open_window_sync(
                        WindowOptions {
                            window_bounds: Some(WindowBounds::Windowed(bounds)),
                            show,
                            focus: false,
                            ..Default::default()
                        },
                        |_, cx| cx.new(|_| Empty),
                    )
                    .expect("a window");
                let happened = happened.clone();
                window
                    .update(cx, |_, window, _| {
                        window.on_next_frame(move |_, _| happened("frame"));
                        if !show {
                            window.activate_window();
                        }
                    })
                    .expect("the window is open");
            }
        });
    }
}
