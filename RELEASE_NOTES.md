# Release Notes

Read [upcoming and published changes](https://gpui.rs/docs/reference/release-notes/)
and the [Migration Guide](https://gpui.rs/docs/reference/migrations/) on gpui.rs.
The website inserts pending entries from [release_notes/](./release_notes/)
under **Unreleased**. [Add a fragment](./release_notes/README.md) instead of
editing this file or the guide.

## Unreleased

### Changes in the Finityno fork

Pending upstream entries are in [release_notes/](./release_notes/).

- `gpui`: `aria_position_in_set` takes the 1-based position ARIA uses and converts it to AccessKit's 0-based index. Pass 1 for the first item; 0 is ignored.
- gpui: Platform windows and headless renderers now return `Rc<dyn PlatformAtlas>` from `sprite_atlas`. Keep atlas access on the renderer thread.
- gpui: The fork extends scene records and platform traits. Build core, platform and renderer crates from the same revision.
- gpui: The fork stays on `parking_lot` 0.12.5. Version 0.13 dropped automatic fairness, and a thread that competes with others for a lock can wait seconds for it.
- gpui: Update `usvg` and `resvg` from 0.49 to 0.51. `usvg::Error` is part of GPUI's public API (`SvgRenderer` results and `ImageCacheError::Usvg`), so an application that names `usvg` types it gets from GPUI should depend on `usvg` 0.51.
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
