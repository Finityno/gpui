# Release Notes

Read [upcoming and published changes](https://gpui.rs/docs/reference/release-notes/)
and the [Migration Guide](https://gpui.rs/docs/reference/migrations/) on gpui.rs.
The website inserts pending entries from [release_notes/](./release_notes/)
under **Unreleased**. [Add a fragment](./release_notes/README.md) instead of
editing this file or the guide.

## Unreleased

### Changes in the Finityno fork

Pending upstream entries are in [release_notes/](./release_notes/).

- gpui_platform_macos: An app that runs from a bundle has its launch callback run in `applicationWillFinishLaunching:`, and the windows it shows are drawn and on screen before AppKit finishes launching. An unbundled app launches as before.
- gpui_platform_apple: Emoji that Apple's font stores as the mirror image of another one, such as a person running to the right, are drawn in color. They were drawn as silhouettes.
- gpui_platform_apple: The first emoji an app lays out no longer reads the emoji font's 80 MB of largest images. Whether a glyph has a color image is looked up for the glyphs that are used, when they are. `FontFaceInfo` can keep a table for this (`from_kept_tables`) and takes the table's type as a parameter that defaults to `Vec<u8>`.
- `gpui`: `aria_position_in_set` takes the 1-based position ARIA uses and converts it to AccessKit's 0-based index. Pass 1 for the first item; 0 is ignored.
- gpui: Platform windows and headless renderers now return `Rc<dyn PlatformAtlas>` from `sprite_atlas`. Keep atlas access on the renderer thread.
- gpui: The fork extends scene records and platform traits. Build core, platform and renderer crates from the same revision.
- gpui: The fork stays on `parking_lot` 0.12.5. Version 0.13 dropped automatic fairness, and a thread that competes with others for a lock can wait seconds for it.
- gpui: Update `usvg` and `resvg` from 0.49 to 0.51. `usvg::Error` is part of GPUI's public API (`SvgRenderer` results and `ImageCacheError::Usvg`), so an application that names `usvg` types it gets from GPUI should depend on `usvg` 0.51.
- gpui: Remove `BackgroundExecutor::scoped`, `BackgroundExecutor::scoped_priority` and `Scope`. Forgetting the scope future could let tasks outlive borrowed data. Move owned inputs into `spawn` or `spawn_with_priority` and await the task handles with `futures::future::join_all`. Dropping those handles requests cancellation but does not wait for the tasks to stop. ([#482](https://github.com/zed-industries/gpui/pull/482))
- gpui: `BackgroundExecutor::timer` returns `gpui::Timer` instead of `Task<()>` and no longer queues a background task. `.await` is unchanged. Use `Timer` for stored delays or `executor.spawn(executor.timer(duration))` if you need a task handle. ([#475](https://github.com/zed-industries/gpui/pull/475))
- gpui: `TouchEvent` has a new `timestamp: Option<Instant>` field, the time the platform sampled the touch, and `gpui` re-exports `Instant`. Fling velocity is estimated from it when set. Code that builds a `TouchEvent` should set `timestamp`, or `None` to keep using dispatch time. ([#366](https://github.com/zed-industries/gpui/pull/366))
- gpui: `Underline` replaces its `pad` field with `wave_thickness`, the underline's thickness in device pixels before rounding, which sets the period and amplitude of a wavy underline. Code that builds `Underline` primitives directly should set it to the logical thickness times the scale factor. ([#435](https://github.com/zed-industries/gpui/pull/435))
- gpui: `FontFeatures` holds parsed `FontFeatureTag`s instead of strings, and its field is private. Build it with `FontFeatures::new([(tag, value)])`, parsing each tag with `"calt".parse::<FontFeatureTag>()` or `FontFeatureTag::expect_valid(*b"calt")`. `tag_value_list` returns `&[(FontFeatureTag, u32)]`; `FontFeatureTag` implements `AsRef<str>` and `Display`. A tag other than four ASCII letters or digits used to fail font loading on Linux and the web and pass unchecked on macOS and Windows. ([#430](https://github.com/zed-industries/gpui/pull/430))
- gpui: Font families `.ZedSans`, `.ZedMono`, `Zed Plex Sans` and `Zed Plex Mono` no longer stand for IBM Plex Sans and Lilex; `font_name_with_fallbacks` now maps only `.SystemUIFont`. Request `IBM Plex Sans` or `Lilex` by name instead, after adding them with `add_fonts` if they aren't installed. GPUI's fallback fonts still try Lilex and IBM Plex Sans first. ([#386](https://github.com/zed-industries/gpui/pull/386))
- gpui: Remove screen capture. The `screen-capture` feature of `gpui`, `gpui_platform`, `gpui_platform_macos`, `gpui_platform_windows` and `gpui_platform_linux` is gone, along with `App::screen_capture_sources`, `App::is_screen_capture_supported`, `ScreenCaptureSource`, `ScreenCaptureStream`, `ScreenCaptureFrame`, `SourceMetadata`, `TestScreenCaptureSource`, `TestScreenCaptureStream` and `TestAppContext::set_screen_capture_sources`. Nothing else in GPUI depended on it. Applications that share screens should capture with ScreenCaptureKit on macOS and a capture library such as `scap` or `windows-capture` elsewhere; [zed-industries/zed#68151](https://github.com/zed-industries/zed/pull/68151) moves GPUI's implementation into Zed as an example. `gpui::surface()` still draws a `CVPixelBuffer` on macOS. ([#401](https://github.com/zed-industries/gpui/pull/401))
- gpui_platform: Rename the platform backend and renderer crates: `gpui_macos`, `gpui_windows`, `gpui_linux`, `gpui_ios`, `gpui_web` and `gpui_apple` are now `gpui_platform_macos`, `gpui_platform_windows`, `gpui_platform_linux`, `gpui_platform_ios`, `gpui_platform_web` and `gpui_platform_apple`; `gpui_wgpu` and `gpui_d3d11` are now `gpui_renderer_wgpu` and `gpui_renderer_d3d11`; and `scheduler` is now `gpui_scheduler`. Update dependencies and `use` paths that name these crates directly. ([#284](https://github.com/zed-industries/gpui/pull/284))
- gpui: Update the re-exported `accesskit` crate from 0.24 to 0.25. Applications that build `accesskit` values directly should follow the [accesskit 0.25 changelog](https://github.com/AccessKit/accesskit/blob/main/common/CHANGELOG.md); `accesskit::Tree` is now a deprecated alias for `accesskit::TreeInfo`. ([#336](https://github.com/zed-industries/gpui/pull/336))
- gpui: `#[gpui::test]` and `#[gpui::property_test]` install `env_logger` before running the test, unless the process already has a logger, so a failing test's output includes what it logged. `RUST_LOG` sets the filter; without it only errors are logged. A test body that installs its own logger with a call that panics when one is already set, such as `env_logger::init()`, now panics: use `try_init()` or drop the call and set `RUST_LOG`. ([#340](https://github.com/zed-industries/gpui/pull/340))
- gpui: Remove `guess_compositor` and `GraphicalEnvironment::guess_compositor` on Linux and FreeBSD. Use `App::compositor_name` for the compositor the platform connected to, or read the `GraphicalEnvironment` fields to see which display variables are set. ([#345](https://github.com/zed-industries/gpui/pull/345))
- gpui: `WindowParams::bounds` is replaced by `window_bounds: WindowBounds`, so a platform backend knows when it creates a window whether it opens windowed, maximized or fullscreen. Backends now apply that state themselves; `Window::new` no longer calls `zoom` or `toggle_fullscreen` after `Platform::open_window`. A backend outside this repository should read the bounds with `window_bounds.get_bounds()` and call its own `zoom` or `toggle_fullscreen` when opening a maximized or fullscreen window. ([#350](https://github.com/zed-industries/gpui/pull/350))
- gpui: `OpacityCycle::blink` describes a text caret for `Window::with_opacity_cycle`, so an input needs no timer to blink it. A window whose only animations are stepped cycles presents once per step.
- gpui_platform_macos: The window server blinks an opaque, square-cornered, pixel-aligned quad that nothing covers and that only switches between visible and hidden, so a window in which nothing else animates submits no frames for it. Any other cycled quad is drawn as before.
- gpui: `ParsedSvg::intrinsic_size` reports the document size before rasterization.
- gpui: The optional `PlatformAtlas::glyph_generation` lets windows reuse glyph tiles across draws until an eviction.
- gpui: Add retained views and list rows, scene transitions, rounded clips, backdrop blur and presentation tracing.
- gpui_platform: Add desktop PDF printing and platform window integration for overlays and drag operations.
- gpui_platform_macos: On Apple GPUs, windows draw into IOSurfaces that keep their pixels and repaint only what changed, instead of into `CAMetalLayer` drawables. `MetalRenderer::backing_layer_ptr` returns a window's layer; `layer_ptr` is deprecated and null for these windows. Set `GPUI_METAL_LAYER=1` to present drawables.
- gpui_platform_apple: Requesting a drawable no longer hands the acquire thread a lock that the present waiting for the drawable then spins on.
- gpui: Update `taffy` from 0.16.1 to 0.17, whose flexbox fixes can change some layouts: a container gets the same size when it is measured as when it is laid out, an item that does not grow no longer adds a positive contribution to the container's max-content size, wrapped stretch items are measured against the definite cross space, and the gap is no longer subtracted twice when flex factors sum to less than one.
- gpui: With view retention on, draw a cached view again around the views nested in it that changed instead of building all of it.
- gpui_platform_macos: Prefetch a Metal drawable when the display link has another frame pending and return it when demand stops.
- gpui_platform_apple: Generate four vertices per rectangular instance and remove the shared corner buffer.
- gpui_platform_apple: Upload fewer glyphs on repeated partial presents.
- gpui: Reuse stable animation damage and avoid redundant presents during a shimmer pause.
- gpui: Reduce the space used to record glyphs and replay stationary text in runs.
- gpui_platform_apple: Batch disjoint animation updates and reduce the minimum Metal upload buffer size.
- gpui_platform_macos: Keep high-rate input pacing armed while skipping optional presents of unchanged frames.
- gpui_platform_apple: Reuse unchanged pixels during scene animations in the render pass on supported GPUs.
- gpui_platform_windows: Retain the DirectWrite family lookup fallback when font set lookup fails.
- gpui_platform_macos: Each window shows its frames from a thread of its own. The main thread no longer waits for Metal and Core Animation, about 0.2 ms a frame, except for frames that have to appear together with a change to the window, such as a resize or its activation, and in windows that show native views. Set `GPUI_PRESENT_THREAD=0` to show frames from the main thread.
- gpui: Free a long timer soon after it is dropped. The platform kept a dropped timer until it would have fired, so a window that asked on every frame for a wakeup a day ahead kept one for each frame.
- `gpui`: With view retention on, typing or otherwise updating a view that keeps a menu or other deferred element open no longer slows down with every update. The views around it kept adding the hovers and reads of each build of that element to their own lists.
- gpui_platform_apple: A partial present sets a depth state Metal allows before it copies the pixels it keeps. Without one, GPUs could leave them out.
- gpui_platform_apple: The headless renderer reports a size Metal cannot draw as an error instead of aborting.
- gpui: With view retention on, a view drawn again around its nested views no longer keeps one of them hovered after it scrolled away from the pointer.
- `gpui`: Lists apply every scroll event in order between two paints, so a zero-distance event or a reversal no longer drops the movement before it.
- `gpui`: Standalone modifier taps are cancelled by pointer input, caps lock and window activation.
- `gpui`: `active` styles apply to elements with no other mouse interactivity, an explicit image aspect ratio sizes the automatic axis, and an animation with no duration renders once.
- `gpui`: Accessibility bounds round to whole device pixels.
- `gpui_platform_macos`: Menu shortcuts work for Enter and Tab, disabled menu items stay disabled, the traffic lights' hover area follows them, and windows open with the requested bounds as their frame.
- `gpui_platform_windows`: Text stays on one line across mandatory breaks, jump list descriptions no longer need ICU, and a missing refresh rate no longer divides by zero.
- gpui: Replay cached views only after a completed paint. Preserve list scroll targets across intrinsic measurement.
- gpui: Skip clipped and unavailable image tiles. Keep repainted tiles alive until inactive and preserve the far edge of thin, capped SVGs.
- gpui_platform_linux, gpui_platform_windows: Suspend frame requests for minimized windows and resume drawing when restored.
- gpui_renderer_d3d11: Flush references to a closed window's resources even when no other window draws.
- gpui: A view mounted twice in a window under separate cached parents refreshes every copy when it notifies.
- gpui_platform_macos: A text caret inside a bordered box is blinked by the system too. The box's border, painted after the caret, no longer keeps the window presenting twice a second.
- gpui: An element that lays out items of its own can draw them again from the last frame while a scroll only moves them. It keeps a `RecordedItems` in its state, lays each item out with `Window::lay_out_item`, and places and paints it with `Window::prepaint_item` and `Window::paint_item`; `prepaint_item` returns `false` when the item has to be built after all, with `Window::build_item`. Off unless `App::set_item_replay(true)` is called or `GPUI_ITEM_REPLAY=1` is set, and it needs view retention.
