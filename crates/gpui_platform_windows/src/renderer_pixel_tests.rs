//! Pixel-level verification through the real DirectX pipeline.
//!
//! Every other harness in this crate stops at the scene: they prove the right sprites, with the
//! right tiles, were handed to the renderer. This one renders that scene on the GPU with the
//! real shaders, blend states and atlas bindings, reads the framebuffer back, and asserts the
//! glyphs actually put ink on screen.
//!
//! That closes the last gap in the "characters go missing" investigation — a glyph can be
//! present and correct in the scene and still never appear, if the draw path loses it.

use crate::DirectWriteTextSystem;
use gpui_renderer_d3d11::{DirectXDevices, DirectXHeadlessRenderer};
use gpui::{
    AppContext as _, ContentMask, Context, IntoElement, ParentElement as _, Pixels, Point,
    Render, Styled as _, TestAppContext, TestDispatcher, TextAlign, TextRun, Window, canvas,
    div, font, hsla, linear_color_stop, linear_gradient, point, px, size,
};
use gpui_util::ResultExt as _;
use std::sync::Arc;

const TEXT: &str = "Changes in this project";
const FONT_SIZE: Pixels = px(16.);
const LINE_HEIGHT: Pixels = px(24.);

struct TextView {
    origin: Point<Pixels>,
}

impl Render for TextView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let origin = self.origin;
        div().size_full().child(
            canvas(
                |_, _, _| (),
                move |bounds, _, window, cx| {
                    let runs = [TextRun {
                        len: TEXT.len(),
                        font: font(".SystemUIFont"),
                        // White on the renderer's black clear colour, so ink is unambiguous.
                        color: hsla(0., 0., 1., 1.),
                        background_color: None,
                        underline: None,
                        strikethrough: None,
                    }];
                    let line = window
                        .text_system()
                        .shape_line(TEXT.into(), FONT_SIZE, &runs, None);
                    window.with_content_mask(Some(ContentMask { bounds }), |window| {
                        line.paint(origin, LINE_HEIGHT, TextAlign::Left, None, window, cx)
                            .unwrap();
                    });
                },
            )
            .size_full(),
        )
    }
}

fn rgba_image(image: gpui::BgraImage) -> image::RgbaImage {
    let size = image.size();
    let (width, height) = (size.width.0 as u32, size.height.0 as u32);
    image::RgbaImage::from_fn(width, height, |x, y| {
        let [blue, green, red, alpha] = image.pixels()[(y * width + x) as usize];
        image::Rgba([red, green, blue, alpha])
    })
}

/// Counts runs of columns containing ink. Adjacent glyphs can touch, so this is a lower
/// bound on the number of characters drawn — but a glyph dropping out removes or splits a
/// run, which is what a character missing from a word looks like.
fn lit_column_runs(image: &image::RgbaImage) -> usize {
    let mut runs = 0;
    let mut in_run = false;
    for x in 0..image.width() {
        let lit = (0..image.height()).any(|y| {
            let pixel = image.get_pixel(x, y);
            // Anti-aliased edges are dim; anything clearly above the black clear colour
            // counts as ink.
            pixel[0] as u32 + pixel[1] as u32 + pixel[2] as u32 > 90
        });
        if lit && !in_run {
            runs += 1;
        }
        in_run = lit;
    }
    runs
}

/// Text that reached the scene has to reach the framebuffer. Anything lost between the two —
/// instance buffer, batching, atlas binding, shader — shows up here as missing ink.
///
/// Swept over sub-pixel origins, the axis the reported dropouts were sensitive to.
///
/// `subpixel` picks which glyph pipeline to exercise. It matters more than it looks: the two
/// share only the shaper. Subpixel glyphs go to a separate RGBA8 atlas, become
/// `SubpixelSprite`s, and are drawn by a different shader under a dual-source blend state.
/// Windows always takes that path in production and macOS can never take it.
fn sweep_origins(subpixel: bool) -> Option<Vec<String>> {
    DirectXDevices::new().log_err()?;
    let text_system = DirectWriteTextSystem::new().log_err()?;
    DirectXHeadlessRenderer::new()?;

    gpui::TestWindow::set_subpixel_rendering_supported(subpixel);

    let mut cx = TestAppContext::build_with_platform(
        TestDispatcher::new(0),
        None,
        Arc::new(text_system),
        Some(Box::new(|| {
            Ok(DirectXHeadlessRenderer::new()
                .map(|renderer| Box::new(renderer) as Box<dyn gpui::PlatformHeadlessRenderer>))
        })),
    );

    let mut failures = Vec::new();
    let mut reference_ink: Option<u64> = None;

    for origin_x in [0.0f32, 0.25, 0.5, 0.75, 1.3] {
        for origin_y in [4.0f32, 4.5, 11.25] {
            let origin = point(px(origin_x), px(origin_y));
            let window = cx.add_window(move |_, _| TextView { origin });
            cx.update_window(window.into(), |_, window, cx| {
                window.resize(size(px(600.), px(80.)));
                window.draw(cx).clear(cx);
            })
            .unwrap();

            let ((monochrome, subpixel_sprites), image) = cx
                .update_window(window.into(), |_, window, _| {
                    (
                        window.rendered_glyph_sprite_counts(),
                        window.render_to_image(),
                    )
                })
                .unwrap();
            let image = rgba_image(image.expect("rendering the scene should succeed"));
            let runs = lit_column_runs(&image);
            // Eyeballing the actual output is often faster than reading numbers, so allow
            // dumping it: GPUI_DUMP_RENDERED_TEXT=<dir> writes one PNG per origin.
            if let Ok(directory) = std::env::var("GPUI_DUMP_RENDERED_TEXT") {
                let kind = if subpixel { "subpixel" } else { "grayscale" };
                let path = std::path::Path::new(&directory)
                    .join(format!("text-{kind}-{origin_x}-{origin_y}.png"));
                image.save(&path).log_err();
            }

            // Guard against the test silently covering the wrong pipeline.
            let (expected, wrong) = if subpixel {
                (subpixel_sprites, monochrome)
            } else {
                (monochrome, subpixel_sprites)
            };
            if expected == 0 || wrong != 0 {
                failures.push(format!(
                    "  origin ({origin_x}, {origin_y}): wanted the {} pipeline but got \
                     {monochrome} monochrome and {subpixel_sprites} subpixel sprites",
                    if subpixel { "subpixel" } else { "grayscale" },
                ));
                continue;
            }
            let sprites = expected;
            if runs == 0 {
                failures.push(format!(
                    "  origin ({origin_x}, {origin_y}): {sprites} sprites in the scene but \
                     the framebuffer is blank"
                ));
                continue;
            }
            // Total ink is the load-bearing measurement, not the run count. Run count moves
            // for a benign reason: at some sub-pixel offsets neighbouring glyphs touch and
            // merge into one run, which is why this string reports 19 runs at x=0.0 and 17
            // at x=0.25 on both pipelines while rendering identically. Ink mass does not
            // care about merging — a glyph that actually failed to draw removes its
            // coverage, and one missing character out of twenty is a multi-percent drop,
            // far outside the sub-0.01% wobble that anti-aliasing produces.
            let ink: u64 = image
                .pixels()
                .map(|p| (p[0] as u64 + p[1] as u64 + p[2] as u64) / 3)
                .sum();
            match reference_ink {
                None => reference_ink = Some(ink),
                Some(reference) if ink * 100 < reference * 98 => failures.push(format!(
                    "  origin ({origin_x}, {origin_y}): {ink} ink on screen but {reference} \
                     at the reference origin, with {sprites} sprites in the scene — ink went \
                     missing in the draw path"
                )),
                Some(_) => {}
            }
            eprintln!(
                "  origin ({origin_x}, {origin_y}): {sprites} sprites, {runs} lit runs, \
                 ink {ink}"
            );
        }
    }

    Some(failures)
}

#[test]
fn shaped_text_reaches_the_framebuffer_grayscale() {
    let Some(failures) = sweep_origins(false) else {
        eprintln!("SKIPPED: no D3D11 adapter, DirectWrite or headless renderer");
        return;
    };
    assert!(
        failures.is_empty(),
        "{} origin(s) lost text between the scene and the framebuffer:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The pipeline fincode actually runs on Windows. Every earlier harness in this
/// investigation went through `TestAppContext`, whose window reported subpixel rendering as
/// unsupported, so they all covered the grayscale path — on Windows hardware, but never the
/// Windows code.
#[test]
fn shaped_text_reaches_the_framebuffer_subpixel() {
    let Some(failures) = sweep_origins(true) else {
        eprintln!("SKIPPED: no D3D11 adapter, DirectWrite or headless renderer");
        return;
    };
    assert!(
        failures.is_empty(),
        "{} origin(s) lost text between the scene and the framebuffer:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

struct TranslucentStackView;

impl Render for TranslucentStackView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        // A half-transparent black "shadow" with a half-transparent white
        // surface over it, the way a popup's box shadow sits under its fill.
        div()
            .size_full()
            .bg(hsla(0., 0., 0., 0.5))
            .child(div().size_full().bg(hsla(0., 0., 1., 0.5)))
    }
}

/// The ordinary blend must be premultiplied-over in alpha as well as
/// colour. Over a transparent target (the hole above a composition-hosted
/// WebView2, a Mica window's translucent surfaces) an additive
/// destination alpha saturates the alpha of stacked translucent
/// primitives while their colour still carries only their own share, so
/// the composited pixel reads as the top surface over black.
#[test]
fn translucent_quads_over_a_transparent_target_composite_as_over() {
    if DirectXDevices::new().log_err().is_none() {
        eprintln!("SKIPPED: no D3D11 adapter");
        return;
    }
    let Some(text_system) = DirectWriteTextSystem::new().log_err() else {
        eprintln!("SKIPPED: no DirectWrite");
        return;
    };
    if DirectXHeadlessRenderer::new().is_none() {
        eprintln!("SKIPPED: no headless renderer");
        return;
    }

    let mut cx = TestAppContext::build_with_platform(
        TestDispatcher::new(0),
        None,
        Arc::new(text_system),
        Some(Box::new(|| {
            Ok(DirectXHeadlessRenderer::new()
                .map(|renderer| Box::new(renderer) as Box<dyn gpui::PlatformHeadlessRenderer>))
        })),
    );

    let window = cx.add_window(move |_, _| TranslucentStackView);
    let image = cx
        .update_window(window.into(), |_, window, cx| {
            window.set_background_appearance(gpui::WindowBackgroundAppearance::Transparent);
            window.resize(size(px(64.), px(64.)));
            window.draw(cx).clear(cx);
            window.render_to_image()
        })
        .unwrap()
        .map(rgba_image)
        .expect("rendering the scene should succeed");

    let pixel = image.get_pixel(image.width() / 2, image.height() / 2);
    // Premultiplied over: colour 0.5 (the white surface's own share), alpha
    // 0.5 + 0.5 * (1 - 0.5) = 0.75. The additive blend produced alpha 1.0
    // for the same colour: white at half strength over black, opaque.
    // The readback divides the colour by that alpha.
    let expected_alpha = (0.75 * 255.0f32).round() as i32;
    let expected_color = (0.5 / 0.75 * 255.0f32).round() as i32;
    assert!(
        (pixel[3] as i32 - expected_alpha).abs() <= 2,
        "alpha must be the over-composite of the two quads, got {pixel:?}"
    );
    assert!(
        (0..3).all(|channel| (pixel[channel] as i32 - expected_color).abs() <= 2),
        "colour must be the white surface's share, unpremultiplied, got {pixel:?}"
    );
}

struct GradientPathView;

impl Render for GradientPathView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().child(
            canvas(
                |_, _, _| (),
                move |_, _, window, _cx| {
                    // A left-to-right black-to-white gradient across a
                    // rectangle spanning many path tiles.
                    let mut builder = gpui::PathBuilder::fill();
                    builder.move_to(point(px(100.), px(100.)));
                    builder.line_to(point(px(1100.), px(100.)));
                    builder.line_to(point(px(1100.), px(700.)));
                    builder.line_to(point(px(100.), px(700.)));
                    builder.close();
                    if let Ok(path) = builder.build() {
                        window.paint_path(
                            path,
                            linear_gradient(
                                90.,
                                linear_color_stop(hsla(0., 0., 0., 1.), 0.),
                                linear_color_stop(hsla(0., 0., 1., 1.), 1.),
                            ),
                        );
                    }
                },
            )
            .size_full(),
        )
    }
}

/// A path is drawn as many small tiles, each shaded on its own. A fill
/// authored against the path's bounds (linear gradients, stripe and
/// checkerboard patterns) must be evaluated against those bounds in every
/// tile, or it restarts at each tile seam.
#[test]
fn path_gradient_fills_are_continuous_across_tiles() {
    let Some(mut cx) = path_test_context() else {
        return;
    };

    let window = cx.add_window(move |_, _| GradientPathView);
    let image = cx
        .update_window(window.into(), |_, window, cx| {
            window.resize(size(px(1200.), px(800.)));
            window.draw(cx).clear(cx);
            window.render_to_image()
        })
        .unwrap()
        .map(rgba_image)
        .expect("rendering the scene should succeed");

    if let Ok(directory) = std::env::var("GPUI_DUMP_RENDERED_TEXT") {
        let path = std::path::Path::new(&directory).join("path-gradient.png");
        image.save(&path).log_err();
    }

    let scale = image.width() as f32 / 1200.0;
    let device = |logical: f32| (logical * scale).round() as u32;
    let brightness = |x: u32, y: u32| {
        let pixel = image.get_pixel(x, y);
        (pixel[0] as i32 + pixel[1] as i32 + pixel[2] as i32) / 3
    };

    // Left to right along the rectangle's middle row the gradient must
    // climb monotonically (a few levels of dither aside) and cover most
    // of the range; a fill evaluated against each tile instead restarts
    // from black at every tile seam.
    let y = device(400.0);
    let first = brightness(device(110.0), y);
    let last = brightness(device(1090.0), y);
    assert!(
        last - first > 150,
        "gradient did not span the rectangle: {first} at the left, {last} at the right"
    );
    let mut previous = first;
    let mut x = device(110.0);
    while x <= device(1090.0) {
        let current = brightness(x, y);
        assert!(
            current >= previous - 4,
            "brightness fell from {previous} to {current} at device column {x} (tile seam restart)"
        );
        previous = current;
        x += 8;
    }
}

struct PathView;

impl Render for PathView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().child(
            canvas(
                |_, _, _| (),
                move |_, _, window, _cx| {
                    // A filled rectangle large enough to span many path
                    // tiles in both axes, so tile seams run through its
                    // interior.
                    let mut builder = gpui::PathBuilder::fill();
                    builder.move_to(point(px(100.), px(100.)));
                    builder.line_to(point(px(1100.), px(100.)));
                    builder.line_to(point(px(1100.), px(700.)));
                    builder.line_to(point(px(100.), px(700.)));
                    builder.close();
                    if let Ok(path) = builder.build() {
                        window.paint_path(path, hsla(0., 0., 1., 1.));
                    }
                    // A second path far from the first, in the same batch.
                    let mut builder = gpui::PathBuilder::fill();
                    builder.move_to(point(px(20.), px(730.)));
                    builder.line_to(point(px(80.), px(730.)));
                    builder.line_to(point(px(20.), px(790.)));
                    builder.close();
                    if let Ok(path) = builder.build() {
                        window.paint_path(path, hsla(0., 0., 1., 1.));
                    }
                },
            )
            .size_full(),
        )
    }
}

fn path_test_context() -> Option<TestAppContext> {
    if DirectXDevices::new().log_err().is_none() {
        eprintln!("SKIPPED: no D3D11 adapter");
        return None;
    }
    let Some(text_system) = DirectWriteTextSystem::new().log_err() else {
        eprintln!("SKIPPED: no DirectWrite");
        return None;
    };
    if DirectXHeadlessRenderer::new().is_none() {
        eprintln!("SKIPPED: no headless renderer");
        return None;
    }
    Some(TestAppContext::build_with_platform(
        TestDispatcher::new(0),
        None,
        Arc::new(text_system),
        Some(Box::new(|| {
            Ok(DirectXHeadlessRenderer::new()
                .map(|renderer| Box::new(renderer) as Box<dyn gpui::PlatformHeadlessRenderer>))
        })),
    ))
}

/// A filled path lights every pixel inside it, including along the seams
/// between its tiles, and nothing outside it; a second path elsewhere in
/// the same batch lands too.
#[test]
fn filled_paths_cover_their_interior_and_nothing_else() {
    let Some(mut cx) = path_test_context() else {
        return;
    };

    let window = cx.add_window(move |_, _| PathView);
    let image = cx
        .update_window(window.into(), |_, window, cx| {
            window.resize(size(px(1200.), px(800.)));
            window.draw(cx).clear(cx);
            window.render_to_image()
        })
        .unwrap()
        .map(rgba_image)
        .expect("rendering the scene should succeed");

    if let Ok(directory) = std::env::var("GPUI_DUMP_RENDERED_TEXT") {
        let path = std::path::Path::new(&directory).join("path-fill.png");
        image.save(&path).log_err();
    }

    // The image is device pixels; the paths were painted in logical
    // pixels. The scale factor is whatever the test window used.
    let scale = image.width() as f32 / 1200.0;
    let device = |logical: f32| (logical * scale).round() as u32;
    let lit = |x: u32, y: u32| {
        let pixel = image.get_pixel(x, y);
        pixel[0] as u32 + pixel[1] as u32 + pixel[2] as u32 > 380
    };
    // Every device pixel row and column inside the rectangle, so a
    // dropped tile or a gap between two tiles shows up as a dark pixel.
    let mut dark_interior = 0u32;
    for y in device(102.0)..device(698.0) {
        for x in (device(102.0)..device(1098.0)).step_by(3) {
            if !lit(x, y) {
                dark_interior += 1;
            }
        }
    }
    for x in device(102.0)..device(1098.0) {
        if !lit(x, device(400.0)) {
            dark_interior += 1;
        }
    }
    assert_eq!(
        dark_interior, 0,
        "dark pixels inside the filled rectangle (a missing tile or a seam)"
    );
    assert!(
        lit(device(30.0), device(740.0)),
        "the second path did not render"
    );
    for (x, y) in [
        (device(50.0), device(50.0)),
        (device(1150.0), device(100.0)),
        (device(1150.0), device(750.0)),
        (device(600.0), device(750.0)),
        (device(97.0), device(97.0)),
        (device(70.0), device(780.0)),
    ] {
        assert!(!lit(x, y), "unexpected ink at ({x}, {y})");
    }
}

struct OverlappingPathsView;

impl Render for OverlappingPathsView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().bg(hsla(0., 0., 0., 1.)).child(
            canvas(
                |_, _, _| (),
                move |_, _, window, _cx| {
                    let square = |left: f32, top: f32, side: f32| {
                        let mut builder = gpui::PathBuilder::fill();
                        builder.move_to(point(px(left), px(top)));
                        builder.line_to(point(px(left + side), px(top)));
                        builder.line_to(point(px(left + side), px(top + side)));
                        builder.line_to(point(px(left), px(top + side)));
                        builder.close();
                        builder.build()
                    };
                    for path in [square(20., 20., 60.), square(50., 50., 60.)]
                        .into_iter()
                        .flatten()
                    {
                        window.paint_path(path, hsla(0., 0., 1., 0.5));
                    }
                },
            )
            .size_full(),
        )
    }
}

/// Two translucent paths that overlap: each pixel of a path is blended
/// exactly once, so where one path lies alone it shows at half strength
/// over the black background, and where they overlap it is the second
/// composited over the first.
#[test]
fn overlapping_translucent_paths_composite_once_each() {
    let Some(mut cx) = path_test_context() else {
        return;
    };

    let window = cx.add_window(move |_, _| OverlappingPathsView);
    let image = cx
        .update_window(window.into(), |_, window, cx| {
            window.resize(size(px(128.), px(128.)));
            window.draw(cx).clear(cx);
            window.render_to_image()
        })
        .unwrap()
        .map(rgba_image)
        .expect("rendering the scene should succeed");

    if let Ok(directory) = std::env::var("GPUI_DUMP_RENDERED_TEXT") {
        let path = std::path::Path::new(&directory).join("path-overlap.png");
        image.save(&path).log_err();
    }

    let scale = image.width() as f32 / 128.0;
    let device = |logical: f32| (logical * scale).round() as u32;
    let expect_gray = |x: f32, y: f32, expected: f32, what: &str| {
        let pixel = image.get_pixel(device(x), device(y));
        let expected = (expected * 255.0).round() as i32;
        assert!(
            (0..3).all(|channel| (pixel[channel] as i32 - expected).abs() <= 3),
            "{what}: expected gray {expected}, got {pixel:?} at ({x}, {y})"
        );
    };
    expect_gray(30., 30., 0.5, "the first path alone");
    expect_gray(100., 100., 0.5, "the second path alone");
    expect_gray(65., 65., 0.75, "the overlap");
    expect_gray(10., 10., 0.0, "outside both paths");
    expect_gray(100., 30., 0.0, "outside both paths");
}
