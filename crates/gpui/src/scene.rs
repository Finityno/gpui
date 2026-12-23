// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

mod bounds_tree;

use bounds_tree::BoundsTree;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, Corners, DevicePixels, Edges,
    Hsla, Path, Pixels, Point, Radians, ScaledPixels, Size, TransformationMatrix, path::{PathCurve, PathTile, PathTiles},
    point, util::CapacityShrink,
};
use std::{fmt::Debug, iter::Peekable, ops::Range, rc::Rc, slice, sync::OnceLock};

/// How glyph-drop reporting is configured by `GPUI_DEBUG_GLYPH_DROPS`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GlyphDropReporting {
    Off,
    /// Only glyphs that missed their content mask by a hair.
    NearMisses,
    /// Every dropped glyph, including ones legitimately scrolled offscreen.
    All,
}

/// Whether to report glyph sprites dropped by the content-mask cull in `insert_primitive`.
///
/// Off by default: the cull is a hot path and legitimately discards offscreen glyphs by the
/// thousand while scrolling. `GPUI_DEBUG_GLYPH_DROPS=1` reports only near misses, which is
/// what you want when diagnosing characters going missing from the middle of a word;
/// `GPUI_DEBUG_GLYPH_DROPS=all` reports every drop and will be extremely noisy.
fn glyph_drop_reporting() -> GlyphDropReporting {
    static MODE: OnceLock<GlyphDropReporting> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("GPUI_DEBUG_GLYPH_DROPS").as_deref() {
            Ok("1" | "true") => GlyphDropReporting::NearMisses,
            Ok("all") => GlyphDropReporting::All,
            _ => GlyphDropReporting::Off,
        },
    )
}

/// A glyph that missed its mask by less than this many scaled pixels is very unlikely to have
/// been scrolled away and very likely to have been rounded away.
const GLYPH_NEAR_MISS_PIXELS: f32 = 2.0;

/// Logs a glyph sprite culled by its content mask, when reporting is on.
fn report_dropped_glyph(bounds: &Bounds<ScaledPixels>, mask: &Bounds<ScaledPixels>) {
    let mode = glyph_drop_reporting();
    if mode != GlyphDropReporting::Off {
        let (horizontal, vertical) = mask_miss_distances(bounds, mask);
        // A horizontal miss means a clip edge cut into a line of text, which is
        // the suspicious case at any distance under a pixel. A purely vertical
        // miss is the line above a scroll viewport and is expected.
        let suspicious =
            horizontal > 0.0 && horizontal < GLYPH_NEAR_MISS_PIXELS && vertical == 0.0;
        if mode == GlyphDropReporting::All || suspicious {
            let axis = if suspicious { "HORIZONTAL" } else { "vertical" };
            log::warn!(
                "dropped a glyph sprite ({axis}) {horizontal:.3}px x / \
                 {vertical:.3}px y outside its content mask: \
                 bounds {bounds:?} vs mask {mask:?}",
            );
        }
    }
}

/// Scaled pixels by which `bounds` misses `mask` on each axis; zero where they touch or
/// overlap.
///
/// The magnitude separates the two reasons a glyph is culled, which a log otherwise cannot
/// tell apart: content scrolled out of a viewport misses by tens or thousands of pixels, while
/// a glyph rounded off a clip edge misses by well under one.
///
/// The AXIS then separates the two reasons a glyph can miss by a hair, which matters just as
/// much. A vertical near miss is the ordinary case — the line above a scroll viewport sits a
/// few pixels above its mask and is supposed to be invisible, and a transcript produces
/// hundreds of those per second. A horizontal near miss is not ordinary: text is not scrolled
/// sideways, so a glyph a fraction of a pixel past the left or right edge means a clip edge
/// landed inside a label, which is the reported "character missing from the middle of a word".
/// Reporting only the larger of the two buries the interesting case under the boring one.
fn mask_miss_distances(bounds: &Bounds<ScaledPixels>, mask: &Bounds<ScaledPixels>) -> (f32, f32) {
    let horizontal = (mask.origin.x.0 - (bounds.origin.x.0 + bounds.size.width.0))
        .max(bounds.origin.x.0 - (mask.origin.x.0 + mask.size.width.0))
        .max(0.0);
    let vertical = (mask.origin.y.0 - (bounds.origin.y.0 + bounds.size.height.0))
        .max(bounds.origin.y.0 - (mask.origin.y.0 + mask.size.height.0))
        .max(0.0);
    (horizontal, vertical)
}

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// Indicates which region of the window is visible. Content falling outside of this mask will not be
/// rendered. Currently, only rectangular content masks are supported, but we give the mask its own type
/// to leave room to support more complex shapes in the future.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ContentMask<P: Clone + Debug + Default + PartialEq> {
    /// The bounds
    pub bounds: Bounds<P>,
}

impl ContentMask<Pixels> {
    /// Scale the content mask's pixel units by the given scaling factor.
    pub fn scale(&self, factor: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.bounds.scale(factor),
        }
    }

    /// Intersect the content mask with the given content mask.
    pub fn intersect(&self, other: &Self) -> Self {
        let bounds = self.bounds.intersect(&other.bounds);
        ContentMask { bounds }
    }
}

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

/// What in a scene moves by itself, by kind, as counts of its primitives.
/// Each has the window presented again and again though nothing is drawn.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneAnimations {
    /// Turning icons, such as a spinner.
    pub rotating: usize,
    /// Glyphs under a sweeping highlight.
    pub shimmer: usize,
    /// Quads that pulse or cycle.
    pub cycling: usize,
    /// One-shot moves still under way.
    pub transitions: usize,
    /// Quads that travel, such as bouncing dots.
    pub moving: usize,
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    /// The window request whose presentation the renderer is encoding.
    pub present_trace: Option<crate::PresentTrace>,
    /// What each of the last scenes changed, oldest first, up to this one:
    /// a surface can still hold a frame several presents old.
    rebuilds: smallvec::SmallVec<[Rebuild; MAX_REBUILDS]>,
    /// How many scenes in a row, up to this one, were compared with the one
    /// before for nothing, or not compared because of that.
    fruitless_comparisons: u32,
    /// What [`Self::reached_over_time`] gave when this scene was finished,
    /// or `None`. Kept because the glyphs it asks are gone once the scene is
    /// replaced.
    over_time: Option<Vec<(Bounds<ScaledPixels>, ContentMask<ScaledPixels>)>>,
    /// The monochrome and the subpixel glyphs painted by copying them from
    /// the scene before, in the order they were painted in this one.
    copied_glyphs: [Vec<CopiedGlyphs>; 2],
    /// Which monochrome and subpixel glyphs lines of text painted, each entry
    /// all under one mask. Those in none were painted some other way.
    glyph_lines: [Vec<Range<usize>>; 2],
    // Ranges into this stream survive cached-view replay. Keep one small
    // entry per operation, with the unsorted originals in append-only arrays.
    paint_operations: Vec<PaintOperation>,
    painted_primitives: Vec<Primitive>,
    pub(crate) painted_layers: Vec<Layer>,
    painted_blurs: Vec<BackdropBlur>,
    painted_native_views: Vec<PaintNativeView>,
    primitive_bounds: BoundsTree<ScaledPixels>,
    layer_stack: Vec<DrawOrder>,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<PaintedPath>,
    pub underlines: Vec<Underline>,
    /// Filled by `finish`, in draw order, from the painted sprites below.
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    /// Glyph sprites in the order they were painted, which paint operations
    /// name by index rather than keeping a copy of each as well. Unlike the
    /// draw-order vectors, presenting never changes them, so they are what a
    /// later frame replays.
    painted_monochrome_sprites: Vec<MonochromeSprite>,
    painted_subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub surfaces: Vec<PaintSurface>,
    /// Backdrop blurs, in draw order once `finish` has run. They are kept out
    /// of the primitive batches: a renderer ends its pass at each one's order
    /// to blur what is already in the framebuffer beneath it.
    pub backdrop_blurs: Vec<BackdropBlur>,
    /// Where platform views show through, in draw order once `finish` has
    /// run, each view once. Like backdrop blurs they are kept out of the
    /// primitive batches: a renderer erases each one's rect when it reaches
    /// its order, after everything painted before the view and before
    /// everything painted after it.
    pub native_views: Vec<PaintNativeView>,
    /// Rounded masks referenced by primitives, one-based so zero needs no mask.
    pub rounded_clips: Vec<RoundedClipNode>,
    /// Which of `rounded_clips` this scene paints under; the others only keep
    /// the numbers of those after them as they were in the scene before.
    painted_clips: Vec<bool>,
    /// The clips of the scene painted before this one, and which it had.
    clips_before: (Vec<RoundedClipNode>, Vec<bool>),
    /// The clip after the last one added, where the next one mostly is.
    next_clip: usize,
    pub(crate) current_rounded_clip: u32,
    pub blended_quad_indices: Vec<u32>,
    pub opaque_quad_indices: Vec<u32>,
    /// Sweeps referenced by `SpriteEffect::animation`.
    shimmer_animations: Vec<ShimmerAnimation>,
    /// Earliest restart among the sweeps sampled for the last present.
    shimmer_hold: std::time::Duration,
    /// The fixed footprint of looping animations on one finished scene.
    loop_damage: std::cell::OnceCell<LoopDamage>,
    /// Turns referenced by `SpriteEffect::animation` with
    /// [`ROTATION_ANIMATION`] set.
    rotation_animations: Vec<SpriteMotion>,
    /// The monochrome sprites that turn, by draw-order index, with the
    /// transformation each was painted with and where it was painted,
    /// gathered by `finish`: every present rotates that transformation, so
    /// turning never compounds.
    rotating_monochrome_sprites: Vec<(u32, TransformationMatrix, Point<ScaledPixels>, f32)>,
    /// Indices of the sprites whose effect animates, gathered by `finish`
    /// (sorting moves sprites, so they cannot be recorded on insertion).
    animated_monochrome_sprites: Vec<u32>,
    animated_subpixel_sprites: Vec<u32>,
    /// Opacity cycles referenced by `Background::time_animation`.
    quad_animations: Vec<QuadAnimation>,
    /// The animated quads that move with an [`OffsetCycle`], by draw-order
    /// index, with the origin each was painted at, gathered by `finish`, and
    /// where the latest advance put it at rest, transitions included: every
    /// present offsets from there, so moving never compounds.
    offset_quads: Vec<OffsetQuad>,
    animated_quads: Vec<u32>,
    /// Until the next step of the opacity cycles sampled for the last present,
    /// when nothing else about this scene's quads animates.
    step_hold: Option<std::time::Duration>,
    /// What [`Self::lift_stepped_quads`] took out of the scene.
    lifted_quads: Vec<LiftedQuad>,
    /// Why the last [`Self::lift_stepped_quads`] left a blinking quad in.
    lift_refusal: Option<&'static str>,
    /// Moves referenced by each primitive's transition id (`pad`, or the
    /// background's transition bits for quads).
    pub(crate) transitions: Vec<SceneTransition>,
    /// The transition primitives inserted now are stamped with, set by
    /// [`crate::Window::with_time_transition`].
    current_transition: u32,
    /// Gathered by `finish`, like the animated sprite indices.
    transitioned: Vec<TransitionedPrimitive>,
    /// When the last transition this scene carries lands.
    transitions_end_at: Option<gpui_scheduler::Instant>,
    /// Each transition's composed offset and opacity for the present being
    /// prepared, reused across presents.
    transition_states: Vec<(Point<ScaledPixels>, f32)>,
    /// Which `finish` produced what this scene holds, unique across scenes,
    /// so a renderer can tell a present of the frame it drew last from a
    /// present of a new one. Zero until the first `finish`.
    content_id: u64,
    /// When [`Self::advance_time_animations`] last ran on this content.
    last_advanced_at: Option<gpui_scheduler::Instant>,
    /// One tracker per vector above, in the order `clear` destructures them.
    shrink: [CapacityShrink; 17],
    glyph_shrink: [CapacityShrink; 2],
    /// Room `finish` sorts in, kept across frames.
    draw_order_scratch: DrawOrderScratch,
}

#[expect(missing_docs)]
impl Scene {
    pub fn clear(&mut self) {
        self.present_trace = None;
        let [
            paint_operations,
            painted_native_views,
            painted_blurs,
            painted_layers,
            painted_primitives,
            layer_stack,
            paths,
            shadows,
            quads,
            underlines,
            polychrome_sprites,
            surfaces,
            blended_quad_indices,
            opaque_quad_indices,
            painted_monochrome_sprites,
            painted_subpixel_sprites,
            rounded_clips,
        ] = &mut self.shrink;
        let [monochrome_sprites, subpixel_sprites] = &mut self.glyph_shrink;
        paint_operations.clear_vec(&mut self.paint_operations);
        painted_native_views.clear_vec(&mut self.painted_native_views);
        painted_blurs.clear_vec(&mut self.painted_blurs);
        painted_layers.clear_vec(&mut self.painted_layers);
        painted_primitives.clear_vec(&mut self.painted_primitives);
        self.primitive_bounds.clear();
        rounded_clips.clear_vec(&mut self.rounded_clips);
        self.painted_clips.clear();
        self.next_clip = 0;
        self.current_rounded_clip = 0;
        layer_stack.clear_vec(&mut self.layer_stack);
        paths.clear_vec(&mut self.paths);
        shadows.clear_vec(&mut self.shadows);
        quads.clear_vec(&mut self.quads);
        underlines.clear_vec(&mut self.underlines);
        monochrome_sprites.clear_vec(&mut self.monochrome_sprites);
        subpixel_sprites.clear_vec(&mut self.subpixel_sprites);
        polychrome_sprites.clear_vec(&mut self.polychrome_sprites);
        surfaces.clear_vec(&mut self.surfaces);
        blended_quad_indices.clear_vec(&mut self.blended_quad_indices);
        opaque_quad_indices.clear_vec(&mut self.opaque_quad_indices);
        painted_monochrome_sprites.clear_vec(&mut self.painted_monochrome_sprites);
        painted_subpixel_sprites.clear_vec(&mut self.painted_subpixel_sprites);
        self.backdrop_blurs.clear();
        self.native_views.clear();
        self.shimmer_animations.clear();
        self.rotation_animations.clear();
        self.rotating_monochrome_sprites.clear();
        self.animated_monochrome_sprites.clear();
        self.animated_subpixel_sprites.clear();
        self.quad_animations.clear();
        self.offset_quads.clear();
        self.animated_quads.clear();
        self.transitions.clear();
        self.current_transition = 0;
        self.transitioned.clear();
        self.transitions_end_at = None;
        self.last_advanced_at = None;
        self.shimmer_hold = std::time::Duration::ZERO;
        self.step_hold = None;
        self.lifted_quads.clear();
        self.lift_refusal = None;
        self.fruitless_comparisons = 0;
        self.over_time = None;
        self.copied_glyphs.iter_mut().for_each(Vec::clear);
        self.glyph_lines.iter_mut().for_each(Vec::clear);
        self.loop_damage.take();
    }

    /// Shrinks this scene's vectors to twice the fill of `rendered`, the
    /// scene still on screen, once the window has stopped drawing; see
    /// [`CapacityShrink::idle_target`]. With `None` this is the scene on
    /// screen, and keeps twice its own fill with its contents as they are.
    pub(crate) fn shrink_idle(&mut self, rendered: Option<&Scene>) {
        let fill = |scene: &Scene| {
            [
                scene.paint_operations.len(),
                scene.painted_native_views.len(),
                scene.painted_blurs.len(),
                scene.painted_layers.len(),
                scene.painted_primitives.len(),
                scene.layer_stack.len(),
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.subpixel_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
                scene.blended_quad_indices.len(),
                scene.opaque_quad_indices.len(),
                scene.painted_monochrome_sprites.len(),
                scene.painted_subpixel_sprites.len(),
                scene.rounded_clips.len(),
                scene.largest_primitive_count(),
            ]
        };
        let [
            paint_operations_len,
            painted_native_views_len,
            painted_blurs_len,
            painted_layers_len,
            painted_primitives_len,
            layer_stack_len,
            paths_len,
            shadows_len,
            quads_len,
            underlines_len,
            monochrome_sprites_len,
            subpixel_sprites_len,
            polychrome_sprites_len,
            surfaces_len,
            blended_quad_indices_len,
            opaque_quad_indices_len,
            painted_monochrome_sprites_len,
            painted_subpixel_sprites_len,
            rounded_clips_len,
            largest_primitive_count,
        ] = fill(rendered.unwrap_or(&*self));
        let [
            paint_operations,
            painted_native_views,
            painted_blurs,
            painted_layers,
            painted_primitives,
            layer_stack,
            paths,
            shadows,
            quads,
            underlines,
            polychrome_sprites,
            surfaces,
            blended_quad_indices,
            opaque_quad_indices,
            painted_monochrome_sprites,
            painted_subpixel_sprites,
            rounded_clips,
        ] = &mut self.shrink;
        let [monochrome_sprites, subpixel_sprites] = &mut self.glyph_shrink;
        paint_operations.shrink_vec_idle(&mut self.paint_operations, paint_operations_len);
        painted_native_views.shrink_vec_idle(&mut self.painted_native_views, painted_native_views_len);
        painted_blurs.shrink_vec_idle(&mut self.painted_blurs, painted_blurs_len);
        painted_layers.shrink_vec_idle(&mut self.painted_layers, painted_layers_len);
        painted_primitives.shrink_vec_idle(&mut self.painted_primitives, painted_primitives_len);
        self.primitive_bounds
            .shrink_idle(rendered.map(|rendered| &rendered.primitive_bounds));
        rounded_clips.shrink_vec_idle(&mut self.rounded_clips, rounded_clips_len);
        layer_stack.shrink_vec_idle(&mut self.layer_stack, layer_stack_len);
        paths.shrink_vec_idle(&mut self.paths, paths_len);
        shadows.shrink_vec_idle(&mut self.shadows, shadows_len);
        quads.shrink_vec_idle(&mut self.quads, quads_len);
        underlines.shrink_vec_idle(&mut self.underlines, underlines_len);
        monochrome_sprites.shrink_vec_idle(&mut self.monochrome_sprites, monochrome_sprites_len);
        subpixel_sprites.shrink_vec_idle(&mut self.subpixel_sprites, subpixel_sprites_len);
        polychrome_sprites.shrink_vec_idle(&mut self.polychrome_sprites, polychrome_sprites_len);
        surfaces.shrink_vec_idle(&mut self.surfaces, surfaces_len);
        blended_quad_indices
            .shrink_vec_idle(&mut self.blended_quad_indices, blended_quad_indices_len);
        opaque_quad_indices.shrink_vec_idle(&mut self.opaque_quad_indices, opaque_quad_indices_len);
        painted_monochrome_sprites.shrink_vec_idle(
            &mut self.painted_monochrome_sprites,
            painted_monochrome_sprites_len,
        );
        painted_subpixel_sprites
            .shrink_vec_idle(&mut self.painted_subpixel_sprites, painted_subpixel_sprites_len);
        self.draw_order_scratch.shrink_idle(largest_primitive_count);
    }

    fn largest_primitive_count(&self) -> usize {
        self.shadows
            .len()
            .max(self.quads.len())
            .max(self.paths.len())
            .max(self.underlines.len())
            .max(self.painted_monochrome_sprites.len())
            .max(self.painted_subpixel_sprites.len())
            .max(self.polychrome_sprites.len())
            .max(self.surfaces.len())
    }

    pub fn len(&self) -> usize {
        self.paint_operations.len()
    }

    /// Returns whether the scene contains no drawable primitives.
    ///
    /// A scene may have paint operations that only open and close empty layers,
    /// so `len() == 0` is not equivalent to having no visible/input-relevant
    /// overlay content.
    pub fn is_empty(&self) -> bool {
        self.shadows.is_empty()
            && self.quads.is_empty()
            && self.paths.is_empty()
            && self.underlines.is_empty()
            && self.painted_monochrome_sprites.is_empty()
            && self.painted_subpixel_sprites.is_empty()
            && self.polychrome_sprites.is_empty()
            && self.surfaces.is_empty()
            && self.backdrop_blurs.is_empty()
            && self.native_views.is_empty()
    }

    pub fn push_layer(&mut self, bounds: Bounds<ScaledPixels>) {
        self.push_clipped_layer(bounds, bounds, bounds);
    }

    /// Pushes a layer of `bounds`, what is left of `extent` once `mask`
    /// clipped it, covered to whole device pixels.
    pub(crate) fn push_clipped_layer(
        &mut self,
        bounds: Bounds<ScaledPixels>,
        extent: Bounds<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
    ) {
        let order = self.primitive_bounds.insert(bounds);
        self.layer_stack.push(order);
        let index = self.painted_layers.len() as u32;
        self.painted_layers.push(Layer { bounds, extent, mask });
        self.paint_operations.push(PaintOperation::StartLayer(index));
    }

    pub fn pop_layer(&mut self) {
        self.layer_stack.pop();
        self.paint_operations.push(PaintOperation::EndLayer);
    }

    /// [`Self::insert_primitive`] for a glyph sprite, without first moving the
    /// sprite into a [`Primitive`]: text paints one of these per visible glyph,
    /// and the detour through the enum costs an extra copy of every sprite.
    pub(crate) fn insert_monochrome_sprite(&mut self, mut sprite: MonochromeSprite) {
        let Some(order) =
            self.glyph_sprite_order(&sprite.bounds, &sprite.content_mask.bounds, &mut sprite.pad)
        else {
            return;
        };
        sprite.order = order;
        sprite.rounded_clip = self.current_rounded_clip;
        let index = self.painted_monochrome_sprites.len() as u32;
        self.painted_monochrome_sprites.push(sprite);
        self.paint_operations
            .push(PaintOperation::MonochromeSprite(index));
    }

    /// See [`Self::insert_monochrome_sprite`].
    pub(crate) fn insert_subpixel_sprite(&mut self, mut sprite: SubpixelSprite) {
        let Some(order) =
            self.glyph_sprite_order(&sprite.bounds, &sprite.content_mask.bounds, &mut sprite.pad)
        else {
            return;
        };
        sprite.order = order;
        sprite.rounded_clip = self.current_rounded_clip;
        let index = self.painted_subpixel_sprites.len() as u32;
        self.painted_subpixel_sprites.push(sprite);
        self.paint_operations
            .push(PaintOperation::SubpixelSprite(index));
    }

    /// The number of paint operations and of painted glyph sprites so far,
    /// which tell what a line painted when taken before and after it.
    pub(crate) fn glyph_watermark(&self) -> GlyphWatermark {
        GlyphWatermark {
            operations: self.paint_operations.len(),
            sprites: [self.painted_monochrome_sprites.len(), self.painted_subpixel_sprites.len()],
        }
    }

    /// Notes that all glyphs painted since `start` are of one line of text,
    /// and so under one mask.
    pub(crate) fn end_glyph_line(&mut self, start: GlyphWatermark) {
        let [monochrome, subpixel] = start.sprites;
        let [monochrome_lines, subpixel_lines] = &mut self.glyph_lines;
        extend_glyph_lines(monochrome_lines, &self.painted_monochrome_sprites, monochrome, |sprite| &sprite.content_mask);
        extend_glyph_lines(subpixel_lines, &self.painted_subpixel_sprites, subpixel, |sprite| &sprite.content_mask);
    }

    /// The paint operations since `start`, if every one of them is a glyph
    /// sprite.
    pub(crate) fn glyph_sprites_since(&self, start: GlyphWatermark) -> Option<Range<usize>> {
        let end = self.glyph_watermark();
        let sprites = |at: &GlyphWatermark| at.sprites.iter().sum::<usize>();
        (end.operations - start.operations == sprites(&end) - sprites(&start))
            .then_some(start.operations..end.operations)
    }

    /// Paints again the glyph sprites `operations` names in `prev_scene`, all
    /// of which [`Self::glyph_sprites_since`] found to be glyph sprites, into
    /// the layer being painted. The caller proves a nonzero vertical shift
    /// leaves rasterization and clipping unchanged. Each sprite takes the
    /// layer's draw order and the current transition.
    /// Returns false, having painted nothing, outside a layer, where each
    /// sprite would take a draw order of its own.
    pub(crate) fn replay_glyph_sprites(
        &mut self,
        prev_scene: &Scene,
        operations: Range<usize>,
        shift_y: f32,
    ) -> bool {
        let Some(&order) = self.layer_stack.last() else {
            return false;
        };
        let Some(prev_operations) = prev_scene.paint_operations.get(operations) else {
            return false;
        };
        let pad = self.current_transition;
        self.paint_operations.reserve(prev_operations.len());
        // A line's sprites were pushed one after another, so they are
        // replayed a run of consecutive indices at a time, which names each
        // run's paint operations as a range rather than sprite by sprite.
        let mut position = 0;
        while let Some(operation) = prev_operations.get(position) {
            let (subpixel, first) = match *operation {
                PaintOperation::MonochromeSprite(index) => (false, index),
                PaintOperation::SubpixelSprite(index) => (true, index),
                PaintOperation::Primitive(_)
                | PaintOperation::BackdropBlur(_)
                | PaintOperation::NativeView(_)
                | PaintOperation::StartLayer(_)
                | PaintOperation::EndLayer => {
                    debug_assert!(false, "only glyph sprites are replayed");
                    position += 1;
                    continue;
                }
            };
            let mut run = 1;
            while let Some(next) = prev_operations.get(position + run) {
                let next_index = first + run as u32;
                let continues = match *next {
                    PaintOperation::MonochromeSprite(index) => !subpixel && index == next_index,
                    PaintOperation::SubpixelSprite(index) => subpixel && index == next_index,
                    _ => false,
                };
                if !continues {
                    break;
                }
                run += 1;
            }
            let sources = first as usize..first as usize + run;
            if subpixel {
                let clip = self.current_rounded_clip;
                let mut alike = pad == 0;
                let start = append_replayed_sprites(
                    &mut self.painted_subpixel_sprites,
                    &prev_scene.painted_subpixel_sprites[sources],
                    |sprite| {
                        alike &= (sprite.order == order) & (sprite.pad == 0)
                            & (sprite.rounded_clip == clip) & (sprite.effect.animation == 0);
                        if shift_y != 0. {
                            sprite.bounds.origin.y.0 += shift_y;
                        }
                        sprite.order = order;
                        sprite.pad = pad;
                        sprite.rounded_clip = clip;
                    },
                );
                if alike {
                    CopiedGlyphs::record(&mut self.copied_glyphs[1], CopiedGlyphs {
                        from: first as usize, to: start as usize, count: run, shifted: shift_y != 0., clip,
                    });
                }
                self.paint_operations
                    .extend((start..start + run as u32).map(PaintOperation::SubpixelSprite));
            } else {
                let clip = self.current_rounded_clip;
                let mut alike = pad == 0;
                let start = append_replayed_sprites(
                    &mut self.painted_monochrome_sprites,
                    &prev_scene.painted_monochrome_sprites[sources],
                    |sprite| {
                        alike &= (sprite.order == order) & (sprite.pad == 0)
                            & (sprite.rounded_clip == clip) & (sprite.effect.animation == 0);
                        if shift_y != 0. {
                            sprite.bounds.origin.y.0 += shift_y;
                        }
                        sprite.order = order;
                        sprite.pad = pad;
                        sprite.rounded_clip = clip;
                    },
                );
                if alike {
                    CopiedGlyphs::record(&mut self.copied_glyphs[0], CopiedGlyphs {
                        from: first as usize, to: start as usize, count: run, shifted: shift_y != 0., clip,
                    });
                }
                self.paint_operations
                    .extend((start..start + run as u32).map(PaintOperation::MonochromeSprite));
            }
            position += run;
        }
        true
    }

    /// The cull, transition and draw order steps of [`Self::insert_primitive`]
    /// for a glyph sprite; `None` when the sprite is culled.
    fn glyph_sprite_order(
        &mut self,
        bounds: &Bounds<ScaledPixels>,
        mask: &Bounds<ScaledPixels>,
        pad: &mut u32,
    ) -> Option<DrawOrder> {
        let clipped_bounds = bounds.intersect(mask);
        if clipped_bounds.is_empty() {
            report_dropped_glyph(bounds, mask);
            return None;
        }
        if self.current_transition != 0 && *pad == 0 {
            *pad = self.current_transition;
        }
        Some(
            self.layer_stack
                .last()
                .copied()
                .unwrap_or_else(|| self.primitive_bounds.insert(clipped_bounds)),
        )
    }

    /// Records a backdrop blur at the current layer's draw order, so that
    /// everything the layer draws composites over the blurred backdrop.
    pub fn insert_backdrop_blur(&mut self, mut blur: BackdropBlur) {
        let clipped_bounds = blur.bounds.intersect(&blur.content_mask.bounds);
        if clipped_bounds.is_empty() || blur.opacity <= 0. {
            return;
        }
        blur.order = self
            .layer_stack
            .last()
            .copied()
            .unwrap_or_else(|| self.primitive_bounds.insert(clipped_bounds));
        self.backdrop_blurs.push(blur);
        let index = self.painted_blurs.len() as u32;
        self.painted_blurs.push(blur);
        self.paint_operations.push(PaintOperation::BackdropBlur(index));
    }

    /// Records where a platform view shows through the scene.
    ///
    /// The view takes a draw order of its own, above everything painted so
    /// far that it overlaps, even inside a layer: a layer's primitives share
    /// one order and are drawn by kind, which would leave what the layer
    /// painted before the view drawn over it. What the open layers paint
    /// from here on has to cover the view, so each of them moves to a new
    /// order above it.
    pub fn insert_native_view(&mut self, mut native_view: PaintNativeView) {
        let clipped_bounds = native_view
            .bounds
            .intersect(&native_view.content_mask.bounds);
        if clipped_bounds.is_empty() {
            return;
        }
        native_view.order = self.primitive_bounds.insert(clipped_bounds);
        if !self.layer_stack.is_empty() {
            // The open layers' bounds, innermost first, from the operations
            // that started them: every start not yet matched by an end.
            let mut open_layers = Vec::with_capacity(self.layer_stack.len());
            let mut closed = 0usize;
            for operation in self.paint_operations.iter().rev() {
                match operation {
                    PaintOperation::EndLayer => closed += 1,
                    PaintOperation::StartLayer(_) if closed > 0 => closed -= 1,
                    PaintOperation::StartLayer(index) => {
                        open_layers.push(self.painted_layers[*index as usize].bounds);
                        if open_layers.len() == self.layer_stack.len() {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            debug_assert_eq!(open_layers.len(), self.layer_stack.len());
            for (order, bounds) in self.layer_stack.iter_mut().zip(open_layers.iter().rev()) {
                *order = self.primitive_bounds.insert(bounds.union(&clipped_bounds));
            }
        }
        self.native_views.push(native_view);
        let index = self.painted_native_views.len() as u32;
        self.painted_native_views.push(native_view);
        self.paint_operations.push(PaintOperation::NativeView(index));
    }

    /// The draw order of the first primitive in `batch`.
    pub fn batch_order(&self, batch: &PrimitiveBatch) -> DrawOrder {
        match batch {
            PrimitiveBatch::Shadows(range) => self.shadows[range.start].order,
            PrimitiveBatch::Quads { range, .. } => self.quads[range.start].order,
            PrimitiveBatch::Paths(range) => self.paths[range.start].order,
            PrimitiveBatch::Underlines(range) => self.underlines[range.start].order,
            PrimitiveBatch::MonochromeSprites { range, .. } => {
                self.monochrome_sprites[range.start].order
            }
            PrimitiveBatch::SubpixelSprites { range, .. } => {
                self.subpixel_sprites[range.start].order
            }
            PrimitiveBatch::PolychromeSprites { range, .. } => {
                self.polychrome_sprites[range.start].order
            }
            PrimitiveBatch::Surfaces(range) => self.surfaces[range.start].order,
        }
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        let mut primitive = primitive.into();
        if primitive.rounded_clip() == 0 {
            primitive.set_rounded_clip(self.current_rounded_clip);
        }
        // A turning sprite reaches the square it sweeps, not just its own
        // rectangle, so that is what it is culled and ordered by.
        let reach = match &primitive {
            Primitive::MonochromeSprite(sprite) => monochrome_sprite_extent(sprite),
            Primitive::Quad(quad) => self.quad_extent(quad),
            // An inset shadow's bounds are the hole it leaves, and it is drawn
            // over the element around that: one whose spread closes the hole
            // still shades the whole element.
            Primitive::Shadow(shadow) if shadow.inset != 0 => shadow.element_bounds,
            primitive => *primitive.bounds(),
        };
        let clipped_bounds = reach.intersect(&primitive.content_mask().bounds);

        if clipped_bounds.is_empty() {
            // The second place a single glyph can vanish with nothing logged (the first is the
            // empty-raster-bounds path in `Window::paint_glyph`). Shaping has already run, so
            // the advance survives and the character is simply missing from the middle of a
            // word. `paint_line` pre-culls with the font's MAX bounding box at the pen
            // position, whereas this culls the glyph's actual quad, so a glyph can pass the
            // coarse check and still be dropped here — scattered singles, neighbours intact.
            // Kind first: this branch runs for every offscreen glyph while scrolling, and the
            // discriminant check is cheaper than the flag's atomic load.
            if matches!(
                primitive,
                Primitive::MonochromeSprite(_) | Primitive::SubpixelSprite(_)
            ) {
                report_dropped_glyph(primitive.bounds(), &primitive.content_mask().bounds);
            }
            return;
        }

        if self.current_transition != 0 {
            let transition = self.current_transition;
            match &mut primitive {
                Primitive::MonochromeSprite(MonochromeSprite { pad, .. })
                | Primitive::SubpixelSprite(SubpixelSprite { pad, .. })
                | Primitive::PolychromeSprite(PolychromeSprite { pad, .. })
                | Primitive::Underline(Underline { clip_padding: pad, .. })
                | Primitive::Shadow(Shadow { pad, .. })
                    if *pad == 0 =>
                {
                    *pad = transition;
                }
                Primitive::Quad(quad) if quad.background.time_transition() == 0 => {
                    quad.background = quad.background.with_time_transition(transition);
                }
                _ => {}
            }
        }

        let order = self
            .layer_stack
            .last()
            .copied()
            .unwrap_or_else(|| self.primitive_bounds.insert(clipped_bounds));
        match &mut primitive {
            Primitive::Shadow(shadow) => {
                shadow.order = order;
                self.shadows.push(*shadow);
            }
            Primitive::Quad(quad) => {
                quad.order = order;
                self.quads.push(*quad);
            }
            Primitive::Path(path) => {
                path.order = order;
                self.paths.push(path.clone());
            }
            Primitive::Underline(underline) => {
                underline.order = order;
                self.underlines.push(*underline);
            }
            Primitive::MonochromeSprite(sprite) => {
                sprite.order = order;
                let index = self.painted_monochrome_sprites.len() as u32;
                self.painted_monochrome_sprites.push(*sprite);
                self.paint_operations
                    .push(PaintOperation::MonochromeSprite(index));
                return;
            }
            Primitive::SubpixelSprite(sprite) => {
                sprite.order = order;
                let index = self.painted_subpixel_sprites.len() as u32;
                self.painted_subpixel_sprites.push(*sprite);
                self.paint_operations
                    .push(PaintOperation::SubpixelSprite(index));
                return;
            }
            Primitive::PolychromeSprite(sprite) => {
                sprite.order = order;
                self.polychrome_sprites.push(*sprite);
            }
            Primitive::Surface(surface) => {
                surface.order = order;
                self.surfaces.push(surface.clone());
            }
        }
        let index = self.painted_primitives.len() as u32;
        self.painted_primitives.push(primitive);
        self.paint_operations.push(PaintOperation::Primitive(index));
    }

    /// Registers an opacity cycle or an offset cycle for one quad, returning
    /// the value its background's time animation should carry.
    pub(crate) fn push_quad_animation(&mut self, animation: QuadAnimation) -> u32 {
        self.quad_animations.push(animation);
        self.quad_animations.len() as u32
    }

    /// Inserts `quad` with its opacity driven by `cycle`, as a quad painted
    /// inside [`crate::Window::with_opacity_cycle`] is.
    pub fn insert_opacity_cycled_quad(&mut self, quad: Quad, cycle: OpacityCycle) {
        let animation = self.push_quad_animation(QuadAnimation {
            opacity: Some(cycle),
            offset: None,
            background: quad.background,
            border_color: quad.border_color,
        });
        self.insert_primitive(Quad {
            background: quad.background.with_time_animation(animation),
            ..quad
        });
    }

    /// Inserts `quad` moving and fading with `transition` at `scale_factor`,
    /// as a quad painted inside [`crate::Window::with_time_transition`] is, for a
    /// renderer's tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn insert_transitioned_quad(&mut self, quad: Quad, transition: TimeTransition, scale_factor: f32) {
        let Some(id) = self.push_transition(SceneTransition {
            transition,
            scale_factor,
            parent: 0,
        }) else {
            return;
        };
        let outer = self.set_current_transition(id);
        self.insert_primitive(quad);
        self.set_current_transition(outer);
    }

    /// Inserts `sprite` turning about its centre once every `period`, as an
    /// icon with a repeating rotation is, for a renderer's tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn insert_turning_sprite(&mut self, mut sprite: MonochromeSprite, period: std::time::Duration) {
        sprite.effect.animation = self.push_rotation_animation(RotationAnimation { period });
        self.insert_primitive(sprite);
    }

    /// Registers a continuous turn for one sprite, returning the value its
    /// [`SpriteEffect::animation`] should carry.
    pub(crate) fn push_rotation_animation(&mut self, animation: RotationAnimation) -> u32 {
        self.push_sprite_motion(SpriteMotion::Rotation(animation))
    }

    pub(crate) fn push_sprite_motion(&mut self, animation: SpriteMotion) -> u32 {
        self.rotation_animations.push(animation);
        self.rotation_animations.len() as u32 | ROTATION_ANIMATION
    }

    /// Registers a sweep for sprites painted after this call, returning the
    /// value their [`SpriteEffect::animation`] should carry.
    pub(crate) fn push_shimmer_animation(&mut self, animation: ShimmerAnimation) -> u32 {
        self.shimmer_animations.push(animation);
        self.shimmer_animations.len() as u32
    }

    /// Registers a transition for primitives inserted until the next
    /// [`Self::set_current_transition`], returning its id, or `None` once the
    /// scene holds more than a quad's background can name.
    pub(crate) fn push_transition(&mut self, transition: SceneTransition) -> Option<u32> {
        let id = u32::try_from(self.transitions.len() + 1).ok()?;
        if id > Background::MAX_TIME_TRANSITION {
            return None;
        }
        self.transitions.push(transition);
        Some(id)
    }

    /// Copies `transition` and the transitions it was pushed inside from
    /// `prev_scene`, parents first, so a replayed id always names a later
    /// entry than its parent's. `0` when the scene has run out of ids.
    ///
    /// `remapped` starts out holding the transition the replayed range was
    /// painted inside, mapped to the one it is replayed inside, when those
    /// differ; see [`Self::replay_inside`].
    ///
    /// With `landed_before` given, a transition that has landed by then and
    /// rests where it started (no offset, full opacity) is left out, its
    /// primitives taking its parent's: it no longer moves or fades anything,
    /// and content drawn again frame after frame would otherwise copy it
    /// forever, against the scene's budget of transitions.
    fn remap_transition(
        &mut self,
        prev_scene: &Scene,
        transition: u32,
        remapped: &mut Vec<(u32, u32)>,
        landed_before: Option<gpui_scheduler::Instant>,
    ) -> u32 {
        if let Some(&(_, id)) = remapped.iter().find(|(source, _)| *source == transition) {
            return id;
        }
        let mut entry = prev_scene.transitions[transition as usize - 1];
        if let Some(&(_, id)) = remapped.iter().find(|(source, _)| *source == entry.parent) {
            entry.parent = id;
        } else if entry.parent != 0 {
            entry.parent =
                self.remap_transition(prev_scene, entry.parent, remapped, landed_before);
        }
        if landed_before.is_some_and(|now| entry.transition.rests_at_identity_by(now)) {
            remapped.push((transition, entry.parent));
            return entry.parent;
        }
        let id = self.push_transition(entry).unwrap_or(0);
        remapped.push((transition, id));
        id
    }

    /// The transition primitives are being stamped with, `0` for none.
    pub(crate) fn current_transition(&self) -> u32 {
        self.current_transition
    }

    /// Stamps primitives inserted from now on with `transition` (`0` for
    /// none), returning the one that was current.
    pub(crate) fn set_current_transition(&mut self, transition: u32) -> u32 {
        std::mem::replace(&mut self.current_transition, transition)
    }

    /// Adds `clip` for primitives to be painted under, and returns its number.
    ///
    /// A clip that the scene before had, just as it is, keeps the number it
    /// had there: then what is painted under it is the same, bit for bit,
    /// whichever clips come and go before it, as those of a list that scrolls.
    pub(crate) fn add_rounded_clip(&mut self, clip: RoundedClipNode) -> u32 {
        let (before, had) = &self.clips_before;
        if self.rounded_clips.is_empty() && !before.is_empty() {
            self.rounded_clips.extend_from_slice(before);
            self.painted_clips.resize(before.len(), false);
        }
        self.painted_clips.resize(self.rounded_clips.len(), true);
        let known = (clip.transition == 0)
            .then(|| {
                let (first, last) = self.rounded_clips.split_at(self.next_clip.min(self.rounded_clips.len()));
                last.iter().position(|other| *other == clip).map(|index| first.len() + index)
                    .or_else(|| first.iter().position(|other| *other == clip))
            })
            .flatten();
        let free = || (0..had.len().min(self.rounded_clips.len())).find(|&index| !had[index] && !self.painted_clips[index]);
        let index = match known.or_else(free) {
            Some(index) => {
                self.rounded_clips[index] = clip;
                self.painted_clips[index] = true;
                index
            }
            None => {
                self.rounded_clips.push(clip);
                self.painted_clips.push(true);
                self.rounded_clips.len() - 1
            }
        };
        self.next_clip = index + 1;
        index as u32 + 1
    }

    /// Notes the clips of `rendered` for the scene painted after it, this one.
    fn number_clips_as(&mut self, rendered: &Self) {
        let (clips, had) = &mut self.clips_before;
        clips.clone_from(&rendered.rounded_clips);
        had.clone_from(&rendered.painted_clips);
        had.resize(clips.len(), true);
        // A transition is numbered anew in every scene.
        for (clip, had) in clips.iter_mut().zip(had.iter_mut()).filter(|(clip, had)| !**had || clip.transition != 0) {
            (*clip, *had) = (RoundedClipNode::default(), false);
        }
        let last = had.iter().rposition(|had| *had).map_or(0, |last| last + 1);
        clips.truncate(last);
        had.truncate(last);
    }

    fn remap_rounded_clip(
        &mut self,
        previous: &Scene,
        index: u32,
        remapped: &mut Vec<(u32, u32)>,
        moved: Option<&SceneMove>,
        transitions: &mut Vec<(u32, u32)>,
        landed_before: Option<gpui_scheduler::Instant>,
        inherited_clip: Option<(usize, u32)>,
    ) -> u32 {
        if index == 0 { return 0; }
        if let Some((_, current)) = remapped.iter().find(|(old, _)| *old == index) {
            return *current;
        }
        let inherited_clip = inherited_clip.or_else(|| moved.map(|moved| (moved.inherited_clip_depth, moved.inherited_clip)));
        if let Some((inherited_depth, inherited_index)) = inherited_clip {
            let mut depth = 0;
            let mut ancestor = index;
            while ancestor != 0 {
                depth += 1;
                ancestor = previous.rounded_clips[ancestor as usize - 1].parent;
            }
            if depth <= inherited_depth { return inherited_index; }
        }
        let mut mask = previous.rounded_clips[index as usize - 1];
        mask.parent = self.remap_rounded_clip(previous, mask.parent, remapped, moved, transitions, landed_before, inherited_clip);
        if let Some((_, current)) = transitions.iter().find(|(old, _)| *old == mask.transition) {
            mask.transition = *current;
        } else if mask.transition != 0 {
            mask.transition = self.remap_transition(previous, mask.transition, transitions, landed_before);
        }
        if let Some(moved) = moved { mask.base_origin = mask.base_origin + moved.delta; }
        mask.bounds.origin = mask.base_origin;
        let current = self.add_rounded_clip(mask);
        remapped.push((index, current));
        current
    }

    pub fn replay(&mut self, range: Range<usize>, prev_scene: &Scene) {
        self.replay_inside(range, prev_scene, None, None, None);
    }

    /// Whether every primitive and layer in `range` that reached past its
    /// content mask was clipped by a mask other than `outer`, on each side
    /// it reached past; see [`SceneMove`].
    pub(crate) fn clipped_only_inside(&self, range: Range<usize>, outer: [f32; 4]) -> bool {
        use crate::window::view_retention::moving::{clipped_only_inside, scaled_edges};
        let clipped = |extent: &Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>| {
            clipped_only_inside(scaled_edges(extent), scaled_edges(&mask.bounds), outer)
        };
        self.paint_operations[range].iter().all(|operation| match operation {
            PaintOperation::Primitive(index) => match &self.painted_primitives[*index as usize] {
                Primitive::Quad(quad) => clipped(&self.quad_extent(quad), &quad.content_mask),
                primitive => clipped(&primitive_extent(primitive), primitive.content_mask()),
            },
            PaintOperation::MonochromeSprite(index) => {
                let sprite = &self.painted_monochrome_sprites[*index as usize];
                clipped(&monochrome_sprite_extent(sprite), &sprite.content_mask)
            }
            PaintOperation::SubpixelSprite(index) => {
                let sprite = &self.painted_subpixel_sprites[*index as usize];
                clipped(&sprite.bounds, &sprite.content_mask)
            }
            PaintOperation::BackdropBlur(index) => {
                let blur = &self.painted_blurs[*index as usize];
                clipped(&blur.bounds, &blur.content_mask)
            }
            PaintOperation::NativeView(index) => {
                let native_view = &self.painted_native_views[*index as usize];
                clipped(&native_view.bounds, &native_view.content_mask)
            }
            // A layer is clipped again where it is drawn moved (see
            // `replay_inside`).
            PaintOperation::StartLayer(_) | PaintOperation::EndLayer => true,
        })
    }

    /// Whether everything in `range` was drawn inside `bounds`: nothing it
    /// culled where it reached past them can come into view once what drew
    /// it moves where less of it shows.
    pub(crate) fn drawn_inside(&self, range: Range<usize>, bounds: [f32; 4]) -> bool {
        use crate::window::view_retention::moving::scaled_edges;
        const EPSILON: f32 = 1e-3;
        let inside = |extent: &Bounds<ScaledPixels>| {
            let [left, top, right, bottom] = scaled_edges(extent);
            left >= bounds[0] - EPSILON
                && top >= bounds[1] - EPSILON
                && right <= bounds[2] + EPSILON
                && bottom <= bounds[3] + EPSILON
        };
        self.paint_operations[range].iter().all(|operation| match operation {
            PaintOperation::Primitive(index) => match &self.painted_primitives[*index as usize] {
                Primitive::Quad(quad) => inside(&self.quad_extent(quad)),
                primitive => inside(&primitive_extent(primitive)),
            },
            PaintOperation::MonochromeSprite(index) => {
                inside(&monochrome_sprite_extent(&self.painted_monochrome_sprites[*index as usize]))
            }
            PaintOperation::SubpixelSprite(index) => {
                inside(&self.painted_subpixel_sprites[*index as usize].bounds)
            }
            PaintOperation::BackdropBlur(index) => inside(&self.painted_blurs[*index as usize].bounds),
            PaintOperation::NativeView(index) => inside(&self.painted_native_views[*index as usize].bounds),
            PaintOperation::StartLayer(index) => inside(&self.painted_layers[*index as usize].extent),
            PaintOperation::EndLayer => true,
        })
    }

    /// Replays `range` of `prev_scene`, as [`Self::replay`] does, into a scene
    /// where what it was painted inside differs: `rebase` maps the transition
    /// the range was painted inside (`0` for none) to the one it is replayed
    /// inside. Primitives that carried the old one carry the new one, and
    /// transitions pushed inside the range are parented to it, so content
    /// replayed into a transition that started since moves with it rather
    /// than with a copy of the one it was painted in.
    ///
    /// With `moved`, the range is replayed moved, as a view drawn again
    /// elsewhere is: see [`SceneMove`].
    pub(crate) fn replay_inside(
        &mut self,
        range: Range<usize>,
        prev_scene: &Scene,
        rebase: Option<(u32, u32)>,
        moved: Option<&SceneMove>,
        inherited_clip: Option<(usize, u32)>,
    ) {
        // Every glyph of one shimmering label names the same sweep, so the
        // label's glyphs share one remapped entry rather than one each.
        let mut remapped_clips = Vec::new();
        let mut remapped_animation = (0, 0);
        let mut remapped_transitions: Vec<(u32, u32)> = Vec::new();
        // Only content drawn again from a view's record is compacted; a
        // cached view's replay stays as it was.
        let landed_before = rebase.map(|_| gpui_scheduler::Instant::now());
        let rebase = rebase.filter(|(from, to)| from != to);
        remapped_transitions.extend(rebase);
        // Layers moved out from under the mask around them are left out, as
        // painting them there would have; so is the end of each.
        let mut layers_left_out: Vec<bool> = Vec::new();
        let mut remaining = range;
        self.paint_operations.reserve(remaining.len());
        while let Some(position) = remaining.next() {
            let operation = &prev_scene.paint_operations[position];
            // A stationary run was already clipped when it was recorded.
            // Its layer supplies the new order. Stop before anything that
            // needs an animation, clip chain or transition remapped.
            if moved.is_none() && rebase.is_none() && !self.layer_stack.is_empty()
                && matches!(operation, PaintOperation::MonochromeSprite(_) | PaintOperation::SubpixelSprite(_))
            {
                let count = prev_scene.paint_operations[position..remaining.end].iter()
                    .take_while(|operation| match operation {
                        PaintOperation::MonochromeSprite(index) => {
                            let sprite = &prev_scene.painted_monochrome_sprites[*index as usize];
                            sprite.effect.animation == 0 && sprite.pad == 0 && sprite.rounded_clip == 0
                        }
                        PaintOperation::SubpixelSprite(index) => {
                            let sprite = &prev_scene.painted_subpixel_sprites[*index as usize];
                            sprite.effect.animation == 0 && sprite.pad == 0 && sprite.rounded_clip == 0
                        }
                        _ => false,
                    }).count();
                if count > 0 && self.replay_glyph_sprites(prev_scene, position..position + count, 0.) {
                    remaining.start = position + count;
                    continue;
                }
            }
            match operation {
                PaintOperation::Primitive(_)
                | PaintOperation::MonochromeSprite(_)
                | PaintOperation::SubpixelSprite(_) => {
                    let mut primitive = match operation {
                        PaintOperation::MonochromeSprite(index) => Primitive::MonochromeSprite(
                            prev_scene.painted_monochrome_sprites[*index as usize],
                        ),
                        PaintOperation::SubpixelSprite(index) => Primitive::SubpixelSprite(
                            prev_scene.painted_subpixel_sprites[*index as usize],
                        ),
                        PaintOperation::Primitive(index) => prev_scene.painted_primitives[*index as usize].clone(),
                        PaintOperation::BackdropBlur(_)
                        | PaintOperation::NativeView(_)
                        | PaintOperation::StartLayer(_)
                        | PaintOperation::EndLayer => continue,
                    };
                    let clip = self.remap_rounded_clip(
                        prev_scene, primitive.rounded_clip(), &mut remapped_clips, moved,
                        &mut remapped_transitions, landed_before, inherited_clip,
                    );
                    primitive.set_rounded_clip(clip);
                    if let Some(moved) = moved {
                        moved.move_primitive(&mut primitive);
                    }
                    let transition = primitive_transition(&primitive);
                    if let Some((from, to)) = rebase
                        && transition == from
                    {
                        set_primitive_transition(&mut primitive, to);
                    } else if transition != 0 {
                        let remapped = self.remap_transition(
                            prev_scene,
                            transition,
                            &mut remapped_transitions,
                            landed_before,
                        );
                        set_primitive_transition(&mut primitive, remapped);
                    }
                    if let Primitive::Quad(quad) = &mut primitive
                        && quad.background.time_animation() != 0
                    {
                        let animation = self.push_quad_animation(
                            prev_scene.quad_animations
                                [quad.background.time_animation() as usize - 1],
                        );
                        quad.background = quad.background.with_time_animation(animation);
                    }
                    if let Primitive::MonochromeSprite(MonochromeSprite { effect, .. })
                    | Primitive::SubpixelSprite(SubpixelSprite { effect, .. }) = &mut primitive
                        && effect.animation != 0
                    {
                        if remapped_animation.0 != effect.animation {
                            let remapped = if effect.animation & ROTATION_ANIMATION != 0 {
                                self.push_sprite_motion(
                                    prev_scene.rotation_animations
                                        [(effect.animation & !ROTATION_ANIMATION) as usize - 1],
                                )
                            } else {
                                self.push_shimmer_animation(
                                    prev_scene.shimmer_animations[effect.animation as usize - 1],
                                )
                            };
                            remapped_animation = (effect.animation, remapped);
                        }
                        effect.animation = remapped_animation.1;
                    }
                    self.insert_primitive(primitive)
                }
                PaintOperation::BackdropBlur(index) => {
                    let mut blur = prev_scene.painted_blurs[*index as usize];
                    if let Some(moved) = moved {
                        blur.bounds = moved.bounds(blur.bounds);
                        blur.content_mask = moved.mask(&blur.content_mask);
                    }
                    self.insert_backdrop_blur(blur);
                }
                PaintOperation::NativeView(index) => {
                    let mut native_view = prev_scene.painted_native_views[*index as usize];
                    if let Some(moved) = moved {
                        native_view.bounds = moved.bounds(native_view.bounds);
                        native_view.content_mask = moved.mask(&native_view.content_mask);
                    }
                    self.insert_native_view(native_view);
                }
                PaintOperation::StartLayer(index) => {
                    let layer = &prev_scene.painted_layers[*index as usize];
                    match moved {
                        Some(moved) => {
                            // Clipped again by the mask it is in now, as painting
                            // it there would.
                            let extent = moved.bounds(layer.extent);
                            let mask = moved.mask(&ContentMask { bounds: layer.mask }).bounds;
                            let clipped = extent.intersect(&mask);
                            let left_out = clipped.is_empty();
                            if !left_out {
                                let bounds = Bounds::from_corners(
                                    point(
                                        ScaledPixels(clipped.origin.x.0.floor()),
                                        ScaledPixels(clipped.origin.y.0.floor()),
                                    ),
                                    point(
                                        ScaledPixels(clipped.bottom_right().x.0.ceil()),
                                        ScaledPixels(clipped.bottom_right().y.0.ceil()),
                                    ),
                                );
                                self.push_clipped_layer(bounds, extent, mask);
                            }
                            layers_left_out.push(left_out);
                        }
                        None => {
                            self.push_clipped_layer(layer.bounds, layer.extent, layer.mask);
                            layers_left_out.push(false);
                        }
                    }
                }
                PaintOperation::EndLayer => {
                    if !layers_left_out.pop().unwrap_or(false) {
                        self.pop_layer();
                    }
                }
            }
        }
    }

    /// Only call after replay: the outgoing frame is about to be cleared.
    /// Paint-order storage is needed during replay and to compare frames for
    /// partial presentation. Draw-order glyphs are not read again.
    pub(crate) fn finish_frame(&mut self, previous: &mut Self, compare: bool, viewport: Size<DevicePixels>) {
        std::mem::swap(&mut self.draw_order_scratch, &mut previous.draw_order_scratch);
        let fruitless = previous.fruitless_comparisons;
        let [monochrome, subpixel] = &mut previous.glyph_shrink;
        monochrome.clear_vec(&mut previous.monochrome_sprites);
        subpixel.clear_vec(&mut previous.subpixel_sprites);
        std::mem::swap(&mut self.glyph_shrink, &mut previous.glyph_shrink);
        std::mem::swap(&mut self.monochrome_sprites, &mut previous.monochrome_sprites);
        std::mem::swap(&mut self.subpixel_sprites, &mut previous.subpixel_sprites);
        self.finish();
        if compare && comparison_is_due(fruitless) {
            self.compare_static_quads(previous, viewport);
        } else if compare && self.is_comparable_with(previous) {
            self.fruitless_comparisons = fruitless.wrapping_add(1);
        }
        if compare {
            previous.number_clips_as(self);
        }
    }

    /// Whether windows work out what a rebuilt frame changed, to draw only
    /// that. `GPUI_REBUILT_DAMAGE=0` has them draw every rebuilt frame whole.
    /// Only the macOS renderer draws into surfaces that keep their pixels.
    pub fn compares_rebuilt_frames() -> bool {
        static COMPARES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *COMPARES.get_or_init(|| {
            cfg!(target_os = "macos")
                && std::env::var("GPUI_REBUILT_DAMAGE").as_deref() != Ok("0")
        })
    }

    pub fn finish(&mut self) {
        self.rebuilds.clear();
        let scratch = &mut self.draw_order_scratch;
        scratch.sort(&mut self.shadows, |shadow| shadow.order);
        scratch.sort(&mut self.quads, |quad| quad.order);
        scratch.sort(&mut self.paths, |path| path.order);
        scratch.sort(&mut self.underlines, |underline| underline.order);
        scratch.sort(&mut self.surfaces, |surface| surface.order);
        // A batch draws from one atlas texture, and tile ids restart at zero
        // in every texture, so sprites of one order group by texture first.
        // Sprites of one order were already drawn in tile order rather than
        // the order they were painted in (a layer, such as a line of text,
        // gives everything in it one order), so grouping by texture does not
        // reorder anything that was in paint order before.
        scratch.sort_sprites_into(
            &self.painted_monochrome_sprites,
            &mut self.monochrome_sprites,
            |sprite| (sprite.order, sprite.tile.texture_id.index, sprite.tile.tile_id.0),
        );
        scratch.sort_sprites_into(
            &self.painted_subpixel_sprites,
            &mut self.subpixel_sprites,
            |sprite| (sprite.order, sprite.tile.texture_id.index, sprite.tile.tile_id.0),
        );
        scratch.sort_sprites(&mut self.polychrome_sprites, |sprite| {
            (sprite.order, sprite.tile.texture_id.index, sprite.tile.tile_id.0)
        });
        self.backdrop_blurs.sort_by_key(|blur| blur.order);
        self.native_views
            .sort_by_key(|native_view| native_view.order);
        self.keep_first_painted_native_views();
        self.partition_quads();
        self.animated_monochrome_sprites.clear();
        self.rotating_monochrome_sprites.clear();
        self.animated_subpixel_sprites.clear();
        self.animated_quads.clear();
        self.offset_quads.clear();
        // A nonzero animation id always names an entry in this scene.
        // Static frames need no second walk over freshly sorted instances.
        if !self.shimmer_animations.is_empty() || !self.rotation_animations.is_empty() {
            for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
                if sprite.effect.animation & ROTATION_ANIMATION != 0 {
                    self.rotating_monochrome_sprites
                        .push((index as u32, sprite.transformation, sprite.bounds.origin, sprite.color.a));
                } else if sprite.effect.animation != 0 {
                    self.animated_monochrome_sprites.push(index as u32);
                }
            }
            self.animated_subpixel_sprites.extend(
                (0..self.subpixel_sprites.len() as u32)
                    .filter(|&index| self.subpixel_sprites[index as usize].effect.animation != 0),
            );
        }
        if !self.quad_animations.is_empty() {
            for (index, quad) in self.quads.iter().enumerate() {
                let animation = quad.background.time_animation();
                if animation == 0 {
                    continue;
                }
                self.animated_quads.push(index as u32);
                if self
                    .quad_animations
                    .get(animation as usize - 1)
                    .is_some_and(|animation| animation.offset.is_some())
                {
                    self.offset_quads.push(OffsetQuad {
                        index: index as u32,
                        painted_origin: quad.bounds.origin,
                        rest_origin: quad.bounds.origin,
                    });
                }
            }
        }
        self.gather_transitioned();
        self.content_id = NEXT_SCENE_CONTENT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.last_advanced_at = None;
        self.shimmer_hold = std::time::Duration::ZERO;
        self.step_hold = None;
        self.lifted_quads.clear();
        self.loop_damage.take();
        let mut over_time = self.over_time.take().unwrap_or_default();
        over_time.clear();
        self.over_time = self
            .reached_over_time(|bounds, mask| over_time.push((*bounds, *mask)))
            .map(|()| over_time);
    }

    /// Drops every occurrence of a native view but the one painted first,
    /// because a platform view can only be in one place.
    ///
    /// That is the occurrence whose hitbox takes the view's mouse input. It
    /// isn't always the first in the drawing order, which depends on what each
    /// occurrence overlaps.
    fn keep_first_painted_native_views(&mut self) {
        let native_views = &self.native_views;
        let is_repeated = native_views.iter().enumerate().any(|(index, native_view)| {
            native_views[..index]
                .iter()
                .any(|earlier| earlier.id == native_view.id)
        });
        if !is_repeated {
            return;
        }
        let mut first_painted: Vec<(NativeViewId, HitboxId)> = Vec::new();
        for native_view in &self.painted_native_views {
            if !first_painted.iter().any(|(id, _)| *id == native_view.id) {
                first_painted.push((native_view.id, native_view.hitbox_id));
            }
        }
        self.native_views
            .retain(|native_view| first_painted.contains(&(native_view.id, native_view.hitbox_id)));
    }

    fn gather_transitioned(&mut self) {
        self.transitioned.clear();
        self.transitions_end_at = None;
        if self.transitions.is_empty() {
            return;
        }
        let transitioned = &mut self.transitioned;
        let mut push = |transition: u32, target: TransitionTarget| {
            if transition != 0 {
                transitioned.push(TransitionedPrimitive { transition, target });
            }
        };
        for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
            push(sprite.pad, TransitionTarget::MonochromeSprite {
                index: index as u32,
                origin: sprite.bounds.origin,
                alpha: sprite.color.a,
            });
        }
        for (index, sprite) in self.subpixel_sprites.iter().enumerate() {
            push(sprite.pad, TransitionTarget::SubpixelSprite {
                index: index as u32,
                origin: sprite.bounds.origin,
                alpha: sprite.color.a,
            });
        }
        for (index, sprite) in self.polychrome_sprites.iter().enumerate() {
            push(sprite.pad, TransitionTarget::PolychromeSprite {
                index: index as u32,
                origin: sprite.bounds.origin,
                opacity: sprite.opacity,
            });
        }
        for (index, underline) in self.underlines.iter().enumerate() {
            push(underline.clip_padding, TransitionTarget::Underline {
                index: index as u32,
                origin: underline.bounds.origin,
                alpha: underline.color.a,
            });
        }
        for (index, shadow) in self.shadows.iter().enumerate() {
            push(shadow.pad, TransitionTarget::Shadow {
                index: index as u32,
                origin: shadow.bounds.origin,
                element_origin: shadow.element_bounds.origin,
                alpha: shadow.color.a,
            });
        }
        for (index, quad) in self.quads.iter().enumerate() {
            push(quad.background.time_transition(), TransitionTarget::Quad {
                index: index as u32,
                origin: quad.bounds.origin,
                background: quad.background,
                border_color: quad.border_color,
            });
        }
        self.transitions_end_at = self
            .transitions
            .iter()
            .map(|transition| transition.transition.ends_at())
            .max();
    }

    /// Whether a transition this scene carries has yet to land, so presenting
    /// it again shows something new every frame rather than at the slower
    /// time-animation rate.
    pub fn transitions_in_flight(&self) -> bool {
        !self.transitioned.is_empty()
            && self
                .transitions_end_at
                .is_some_and(|end| gpui_scheduler::Instant::now() < end)
    }

    pub(crate) fn transition_interval(&self) -> Option<std::time::Duration> {
        // Compare with the time actually sampled by the last present. The
        // clock can cross the deadline between sampling and scheduling.
        if self.transitioned.is_empty() {
            return None;
        }
        self.transitions.iter()
            .filter(|entry| self.last_advanced_at.is_none_or(|at| at < entry.transition.ends_at()))
            .map(|entry| entry.transition.min_frame_interval)
            .min()
    }

    /// Whether anything in this finished scene moves with time on its own, so
    /// presenting it again later shows something new.
    pub fn has_time_animations(&self) -> bool {
        self.has_looping_animations() || self.transitions_in_flight()
    }

    pub(crate) fn has_looping_animations(&self) -> bool {
        !self.animated_monochrome_sprites.is_empty()
            || !self.rotating_monochrome_sprites.is_empty()
            || !self.animated_subpixel_sprites.is_empty()
            || !self.animated_quads.is_empty()
    }

    /// Whether a time animation of this finished scene moves something (an
    /// offset cycle), which a window presents at its faster motion rate.
    pub fn has_motion_animations(&self) -> bool {
        !self.offset_quads.is_empty()
    }

    /// Moves every time-driven primitive of this finished scene to where it is
    /// now. Called before each present, so a frame replayed from a cached view
    /// shows the current phase rather than the one it was painted at.
    pub fn advance_time_animations(&mut self) {
        self.advance_time_animations_at(TIME_ANIMATION_EPOCH.elapsed());
    }

    /// Whether every looping animation of this finished scene is a quad's.
    fn only_quads_loop(&self) -> bool {
        self.animated_monochrome_sprites.is_empty()
            && self.rotating_monochrome_sprites.is_empty()
            && self.animated_subpixel_sprites.is_empty()
    }

    /// When the next opacity cycle steps, if stepping is all this scene's
    /// animated quads do. A present asked for then shows the new step.
    fn sample_step_hold(&self) -> Option<std::time::Duration> {
        // Enough to land past the step despite the frame loop's own slack and
        // the rounding of the phase.
        const PAST_THE_STEP: std::time::Duration = std::time::Duration::from_millis(3);
        self.animated_quads.iter()
            .map(|&index| {
                let animation = self.quads[index as usize].background.time_animation();
                let animation = self.quad_animations.get((animation as usize).wrapping_sub(1))?;
                animation.offset.is_none().then_some(animation.opacity)??.until_next_step()
            })
            .try_fold(None, |soonest: Option<std::time::Duration>, hold| {
                let hold = hold? + PAST_THE_STEP;
                Some(Some(soonest.map_or(hold, |soonest| soonest.min(hold))))
            })
            .flatten()
    }

    pub(crate) fn animation_frame_interval(&self) -> Option<std::time::Duration> {
        if !self.animated_quads.is_empty() {
            return self.step_hold.filter(|_| self.only_quads_loop());
        }
        if !self.animated_monochrome_sprites.is_empty() || !self.animated_subpixel_sprites.is_empty() {
            return (self.rotating_monochrome_sprites.is_empty() && !self.shimmer_hold.is_zero())
                .then_some(self.shimmer_hold);
        }
        self.rotating_monochrome_sprites.iter().map(|&(index, ..)| {
            let id = self.monochrome_sprites[index as usize].effect.animation & !ROTATION_ANIMATION;
            match self.rotation_animations[id as usize - 1] {
                SpriteMotion::Rotation(_) => std::time::Duration::ZERO,
                SpriteMotion::Timed { transform, .. } => transform.min_frame_interval().unwrap_or_default(),
            }
        }).min()
    }

    fn advance_shimmers(&mut self, elapsed: std::time::Duration) {
        let mut delay = std::time::Duration::MAX;
        let animations = &self.shimmer_animations;
        let mut current = (0, 0.0);
        let mut band_origin = |animation: u32| {
            if current.0 != animation {
                let sweep = &animations[animation as usize - 1];
                let (progress, remaining) = crate::elements::shimmer_sample(elapsed, sweep.period, sweep.hold);
                delay = delay.min(remaining);
                current = (animation, sweep.band_start + sweep.travel * progress);
            }
            current.1
        };
        for &index in &self.animated_monochrome_sprites {
            let effect = &mut self.monochrome_sprites[index as usize].effect;
            effect.band_origin = band_origin(effect.animation);
        }
        for &index in &self.animated_subpixel_sprites {
            let effect = &mut self.subpixel_sprites[index as usize].effect;
            effect.band_origin = band_origin(effect.animation);
        }
        // Bound the wake deadline even for an application-defined period
        // too long to represent as an Instant.
        self.shimmer_hold = delay.min(std::time::Duration::from_secs(60));
    }

    pub(crate) fn advance_time_animations_at(&mut self, elapsed: std::time::Duration) {
        self.advance_time_animations_from(gpui_scheduler::Instant::now(), elapsed);
    }

    /// [`Self::advance_time_animations`] with transitions and shimmers where
    /// they are at `now`, for tests that step through them.
    #[cfg(any(test, feature = "test-support"))]
    pub fn advance_time_animations_to(&mut self, now: gpui_scheduler::Instant) {
        self.advance_time_animations_from(now, TIME_ANIMATION_EPOCH.elapsed());
    }

    fn advance_time_animations_from(&mut self, now: gpui_scheduler::Instant, elapsed: std::time::Duration) {
        self.last_advanced_at = Some(now);
        if !self.has_time_animations() && self.transitioned.is_empty() {
            return;
        }
        if !self.animated_monochrome_sprites.is_empty() || !self.animated_subpixel_sprites.is_empty() {
            self.advance_shimmers(crate::elements::shimmer_elapsed(now));
        }
        self.step_hold = self.sample_step_hold();
        for &index in &self.animated_quads {
            let quad = &mut self.quads[index as usize];
            let animation_id = quad.background.time_animation();
            let animation = &self.quad_animations[animation_id as usize - 1];
            // An offset-only quad is reset too, at full opacity: a transition
            // fading it starts from the colors reset here, and would compound
            // its fade on every present otherwise.
            let opacity = animation.opacity.map_or(1.0, |cycle| cycle.current_opacity());
            quad.background = animation
                .background
                .opacity(opacity)
                .with_time_animation(animation_id);
            quad.border_color = animation.border_color.opacity(opacity);
        }
        // Back to where they were painted before any transition moves them,
        // so the cycle's offset below lands on top of the transition's.
        for offset_quad in &self.offset_quads {
            self.quads[offset_quad.index as usize].bounds.origin = offset_quad.painted_origin;
        }
        for &(index, _, _, alpha) in &self.rotating_monochrome_sprites {
            self.monochrome_sprites[index as usize].color.a = alpha;
        }
        self.advance_transitions(now);
        for offset_quad in &mut self.offset_quads {
            let quad = &mut self.quads[offset_quad.index as usize];
            offset_quad.rest_origin = quad.bounds.origin;
            let animation_id = quad.background.time_animation() as usize;
            let Some(offset) = self
                .quad_animations
                .get(animation_id.wrapping_sub(1))
                .and_then(|animation| animation.offset)
            else {
                continue;
            };
            quad.bounds.origin = quad.bounds.origin + offset.current_displacement();
        }
        // After the transitions, which move a sprite's bounds and with them
        // the centre it turns about.
        for &(index, painted, painted_origin, _) in &self.rotating_monochrome_sprites {
            let sprite = &mut self.monochrome_sprites[index as usize];
            let animation_id = (sprite.effect.animation & !ROTATION_ANIMATION) as usize;
            let Some(animation) = self.rotation_animations.get(animation_id.wrapping_sub(1)) else {
                continue;
            };
            let center = sprite.bounds.center();
            let (base, rotation) = match *animation {
                SpriteMotion::Rotation(rotation) => (painted, Some(rotation)),
                SpriteMotion::Timed { transform, scale_factor, rotation } => {
                    let pose = transform.at(elapsed);
                    sprite.color.a *= pose.alpha_factor();
                    let pivot = center.map(|value| crate::px(value.0 / scale_factor));
                    (pose.into_matrix(pivot, scale_factor), rotation)
                }
            };
            sprite.transformation = match rotation {
                Some(rotation) => turned(base, sprite.bounds.origin - painted_origin, center, rotation.current_angle()),
                None => base,
            };
        }
    }

    pub(crate) fn trace_animation_owners(&self, trace: &crate::PresentTrace) {
        let animations = self.animations();
        trace.record(format_args!("scene={} rotating={} shimmer={} cycling={} transitions={} moving={}",
            self.content_id, animations.rotating, animations.shimmer, animations.cycling,
            animations.transitions, animations.moving));
    }

    pub(crate) fn animations(&self) -> SceneAnimations {
        SceneAnimations {
            rotating: self.rotating_monochrome_sprites.len(),
            shimmer: self.animated_monochrome_sprites.len() + self.animated_subpixel_sprites.len(),
            cycling: self.animated_quads.len(),
            transitions: self.unfinished_transitions(gpui_scheduler::Instant::now()),
            moving: self.offset_quads.len(),
        }
    }

    /// How many transitions still move something this scene draws at `now`.
    /// One that has landed stays registered until the next draw, and one
    /// pushed around nothing never shows.
    fn unfinished_transitions(&self, now: gpui_scheduler::Instant) -> usize {
        let mut shown = vec![false; self.transitions.len()];
        for primitive in &self.transitioned {
            let mut id = primitive.transition;
            while let Some(index) = (id as usize).checked_sub(1) {
                if std::mem::replace(&mut shown[index], true) {
                    break;
                }
                id = self.transitions[index].parent;
            }
        }
        self.transitions
            .iter()
            .zip(shown)
            .filter(|(transition, shown)| *shown && transition.transition.ends_at() > now)
            .count()
    }

    /// Takes the quads that blink out of this scene, for a platform that shows
    /// them itself above the window and switches them on and off without
    /// another present. Until [`Self::restore_lifted_quads`] the scene draws
    /// what is beneath them, and [`Self::lifted_quads`] says what to show.
    ///
    /// All or nothing, and only when nothing else in the scene still animates:
    /// a window that presents anyway gains nothing. Each quad has to be one
    /// opaque rectangle of whole device pixels with nothing painted over it,
    /// so that showing it above everything gives the pixels drawing it would.
    /// Returns whether the quads were taken out.
    pub fn lift_stepped_quads(&mut self) -> bool {
        self.restore_lifted_quads();
        self.lift_refusal = None;
        let settled = self.transitioned.is_empty()
            || self.transitions_end_at
                .is_none_or(|end| self.last_advanced_at.is_some_and(|at| at >= end));
        if self.step_hold.is_none() {
            return false;
        }
        if !settled || !self.only_quads_loop() {
            self.lift_refusal = Some("something else animates");
            return false;
        }
        for position in 0..self.animated_quads.len() {
            match self.liftable_quad(self.animated_quads[position]) {
                Ok(lifted) => self.lifted_quads.push(lifted),
                Err(refusal) => {
                    self.lifted_quads.clear();
                    self.lift_refusal = Some(refusal);
                    return false;
                }
            }
        }
        for lifted in &self.lifted_quads {
            let background = &mut self.quads[lifted.index as usize].background;
            *background = background.opacity(0.0);
        }
        !self.lifted_quads.is_empty()
    }

    /// The quads [`Self::lift_stepped_quads`] took out of this scene.
    pub fn lifted_quads(&self) -> &[LiftedQuad] {
        &self.lifted_quads
    }

    /// Why the last [`Self::lift_stepped_quads`] left a blinking quad in, for
    /// the present trace: the window presents at every step until it is gone.
    pub(crate) fn lift_refusal(&self) -> Option<&'static str> {
        self.lift_refusal
    }

    /// Puts the lifted quads back as they were.
    pub fn restore_lifted_quads(&mut self) {
        for lifted in self.lifted_quads.drain(..) {
            self.quads[lifted.index as usize].background = lifted.painted;
        }
    }

    fn liftable_quad(&self, index: u32) -> Result<LiftedQuad, &'static str> {
        let quad = &self.quads[index as usize];
        let animation = quad.background.time_animation();
        let animation = self
            .quad_animations
            .get((animation as usize).wrapping_sub(1))
            .ok_or("no animation")?;
        let cycle = animation
            .opacity
            .filter(|_| animation.offset.is_none())
            .ok_or("it moves")?;
        let mut color = animation.background.as_solid().ok_or("not one color")?;
        let transition = quad.background.time_transition();
        if transition != 0 {
            color.a *= self
                .transition_states
                .get(transition as usize - 1)
                .ok_or("no transition")?
                .1;
        }
        let shown = quad.bounds.intersect(&quad.content_mask.bounds);
        let edges = [shown.left(), shown.top(), shown.right(), shown.bottom()];
        let steps_fully = cycle
            .steps()
            .is_some_and(|steps| steps.iter().all(|&(_, opacity)| opacity == 0.0 || opacity == 1.0));
        let refusal = if color.a < 1.0 {
            Some("translucent")
        } else if quad.background.is_glass_content() {
            Some("glass content")
        } else if quad.border_widths != Edges::default() || quad.has_rounded_corners() {
            Some("bordered or rounded")
        } else if !steps_fully {
            Some("it fades")
        } else if !core_is_fully_covered(quad, &self.rounded_clips) {
            Some("cut by a rounded clip")
        } else if shown.is_empty() {
            Some("clipped away")
        } else if edges.iter().any(|edge| edge.0.fract() != 0.0) {
            Some("between pixels")
        } else {
            self.painted_over_by(index, &shown)
        };
        if let Some(refusal) = refusal {
            return Err(refusal);
        }
        let [left, top, right, bottom] = edges.map(|edge| DevicePixels(edge.0 as i32));
        Ok(LiftedQuad {
            index,
            painted: quad.background,
            bounds: Bounds::from_corners(crate::point(left, top), crate::point(right, bottom)),
            color,
            cycle,
        })
    }

    /// What may be drawn over `area` after the quad at `index`, if anything.
    /// Primitives of its own order count too: outside a layer they never
    /// overlap it, and inside one some are drawn after it.
    fn painted_over_by(&self, index: u32, area: &Bounds<ScaledPixels>) -> Option<&'static str> {
        let order = self.quads[index as usize].order;
        let covers = |at: DrawOrder, reach: Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>| {
            at >= order && reach.intersect(&mask.bounds).intersects(area)
        };
        // A transformed sprite can be drawn anywhere its mask lets it.
        let sprite_reach = |bounds: Bounds<ScaledPixels>, transformation: &TransformationMatrix, mask: &ContentMask<ScaledPixels>| {
            if *transformation == TransformationMatrix::unit() { bounds } else { mask.bounds }
        };
        if self.shadows.iter().any(|shadow| {
            let reach = if shadow.inset != 0 {
                shadow.element_bounds
            } else {
                shadow.bounds.dilate(ScaledPixels(3.0 * shadow.blur_radius.0))
            };
            covers(shadow.order, reach, &shadow.content_mask)
        }) {
            Some("under a shadow")
        } else if self.quads.iter().enumerate().any(|(other, quad)| {
            other != index as usize
                && covers(quad.order, quad.bounds, &quad.content_mask)
                && !leaves_unpainted(quad, area)
        }) {
            Some("under a quad")
        } else if self.paths.iter().any(|path| covers(path.order, path.bounds, path.content_mask())) {
            Some("under a path")
        } else if self.underlines.iter().any(|underline| {
            covers(underline.order, underline.bounds, &underline.content_mask)
        }) {
            Some("under an underline")
        } else if self.monochrome_sprites.iter().any(|sprite| {
            covers(sprite.order, sprite_reach(sprite.bounds, &sprite.transformation, &sprite.content_mask), &sprite.content_mask)
        }) || self.subpixel_sprites.iter().any(|sprite| {
            covers(sprite.order, sprite_reach(sprite.bounds, &sprite.transformation, &sprite.content_mask), &sprite.content_mask)
        }) {
            Some("under a glyph or icon")
        } else if self.polychrome_sprites.iter().any(|sprite| {
            covers(sprite.order, sprite.bounds, &sprite.content_mask)
        }) || self.surfaces.iter().any(|surface| {
            covers(surface.order, surface.bounds, &surface.content_mask)
        }) {
            Some("under an image")
        } else if self.backdrop_blurs.iter().any(|blur| covers(blur.order, blur.bounds, &blur.content_mask)) {
            Some("under a blur")
        } else if self.native_views.iter().any(|view| covers(view.order, view.bounds, &view.content_mask)) {
            Some("under a native view")
        } else {
            None
        }
    }

    /// Which finished frame this scene holds; see [`Self::content_id`]'s
    /// field. Advancing time animations keeps it.
    pub fn content_id(&self) -> u64 {
        self.content_id
    }

    /// When [`Self::advance_time_animations`] last ran on this content, which
    /// a renderer keeps with what it presents to pass back to
    /// [`Self::time_animation_damage`].
    pub fn last_advanced_at(&self) -> Option<gpui_scheduler::Instant> {
        self.last_advanced_at
    }

    /// Where the latest [`Self::advance_time_animations`] can have changed
    /// what this scene draws since this content was presented as advanced
    /// at `presented_at`, as device-pixel rectangles inside `viewport` that
    /// do not overlap. A renderer still showing that present needs to draw
    /// only those and can copy the rest of the frame over, which for a
    /// shimmering label or a pulsing spinner is a sliver of the window
    /// instead of all of it.
    ///
    /// A transition still moving damages what it carries where the present
    /// showed it and where it is now, so a row easing in moves a row's
    /// worth of the window rather than all of it.
    ///
    /// A rectangle that reaches a backdrop blur covers all of it, so the blur
    /// can frost it again from what the rectangle redraws beneath it.
    ///
    /// `false` when the change cannot be bounded that way: no advance has
    /// run on this content yet or the present's is unknown, a moving sprite
    /// is transformed, or the rectangles cover so much of the viewport that
    /// drawing everything costs about the same.
    pub fn time_animation_damage(
        &self,
        viewport: Size<DevicePixels>,
        presented_at: Option<gpui_scheduler::Instant>,
        damage: &mut Vec<Bounds<DevicePixels>>,
    ) -> bool {
        damage.clear();
        if self.last_advanced_at.is_none() {
            return false;
        }
        let Some(presented_at) = presented_at else {
            return false;
        };
        // A spinner and an offset cycle contribute their entire sweep.
        // Only transitions move that footprint. Check both samples, since
        // an older presentation may still need the last transition step.
        let stable = self.transitions.is_empty() || self.transitions_end_at.is_some_and(|end| {
            presented_at >= end && self.last_advanced_at.is_some_and(|current| current >= end)
        });
        if stable
            && let Some(cached) = self.loop_damage.get()
            && cached.viewport == viewport
        {
            damage.extend_from_slice(&cached.rects);
            return true;
        }
        let mut rects = Vec::new();
        if !self.transitions.is_empty()
            && !self.transitions_end_at.is_some_and(|end| presented_at >= end)
            && !self.transition_damage(presented_at, viewport, &mut rects)
        {
            return false;
        }
        let swept = self.swept_by_loops(|bounds, mask| {
            rects.extend(DamageRect::covering(bounds, mask, viewport));
        });
        if swept.is_none() {
            return false;
        }
        let partial = self.finish_damage(rects, viewport, damage);
        if partial && stable && !damage.is_empty() {
            self.loop_damage.get_or_init(|| LoopDamage {
                viewport,
                rects: smallvec::SmallVec::from_slice(damage),
            });
        }
        partial
    }

    /// Everything a looping animation of this scene can reach at any time, as
    /// it was painted or where the latest advance put it at rest: the whole
    /// sweep of a spinner or an offset cycle, whatever its phase. `None` if
    /// that cannot be bounded.
    fn swept_by_loops(
        &self,
        mut reached: impl FnMut(&Bounds<ScaledPixels>, &ContentMask<ScaledPixels>),
    ) -> Option<()> {
        for sprite in self
            .animated_monochrome_sprites
            .iter()
            .map(|&index| &self.monochrome_sprites[index as usize])
        {
            if sprite.transformation != TransformationMatrix::unit() {
                return None;
            }
            reached(&sprite.bounds, &sprite.content_mask);
        }
        for sprite in self
            .animated_subpixel_sprites
            .iter()
            .map(|&index| &self.subpixel_sprites[index as usize])
        {
            if sprite.transformation != TransformationMatrix::unit() {
                return None;
            }
            reached(&sprite.bounds, &sprite.content_mask);
        }
        for &(index, painted, _, _) in &self.rotating_monochrome_sprites {
            // An arbitrary scale or translation can leave the spinner's fixed sweep.
            let id = self.monochrome_sprites[index as usize].effect.animation & !ROTATION_ANIMATION;
            if matches!(self.rotation_animations[id as usize - 1], SpriteMotion::Timed { .. }) {
                return None;
            }
            // Turning about its centre, the sprite stays inside the square
            // its corners sweep.
            // A fixed affine transform has the same sweep on every tick,
            // unless a transition moves its pivot between presents.
            let sprite = &self.monochrome_sprites[index as usize];
            if painted != TransformationMatrix::unit() && self.travels(sprite.pad) {
                return None;
            }
            reached(&swept_by_turning(&sprite.bounds, painted), &sprite.content_mask);
        }
        for &index in &self.animated_quads {
            let quad = &self.quads[index as usize];
            if self.quad_offset(quad).is_none() {
                reached(&quad.bounds, &quad.content_mask);
            }
        }
        // From where the latest advance put each one at rest, so a landed
        // transition's offset moves the span along with the quad.
        for offset_quad in &self.offset_quads {
            let quad = &self.quads[offset_quad.index as usize];
            if let Some(offset) = self.quad_offset(quad) {
                reached(&offset.swept(&quad.bounds, Some(offset_quad.rest_origin)), &quad.content_mask);
            }
        }
        Some(())
    }

    /// Whether `transition`, or one it was pushed inside, moves what it
    /// carries rather than only fading it.
    fn travels(&self, mut transition: u32) -> bool {
        while let Some(index) = (transition as usize).checked_sub(1) {
            let Some(SceneTransition { transition: own, parent, .. }) = self.transitions.get(index) else {
                return true;
            };
            if own.from_offset != Point::default() || own.to_offset != Point::default() {
                return true;
            }
            transition = *parent;
        }
        false
    }

    /// Everything that looks different from one present of this scene to
    /// another: what loops, and what fades, such as arriving words. `None`
    /// if a transition moves something, or if a loop has no bounds.
    fn reached_over_time(
        &self,
        mut reached: impl FnMut(&Bounds<ScaledPixels>, &ContentMask<ScaledPixels>),
    ) -> Option<()> {
        self.swept_by_loops(&mut reached)?;
        if self.rounded_clips.iter().any(|clip| self.travels(clip.transition)) {
            return None;
        }
        for primitive in &self.transitioned {
            if self.travels(primitive.transition) {
                return None;
            }
            // One that turns while it fades has its sweep counted above.
            if let TransitionTarget::MonochromeSprite { index, .. } = primitive.target
                && self.monochrome_sprites[index as usize].effect.animation & ROTATION_ANIMATION != 0
            {
                continue;
            }
            let (extent, mask) = self.transitioned_extent(primitive)?;
            reached(&extent, mask);
        }
        Some(())
    }

    /// Works out where this scene draws something else than `old`, the one
    /// finished before it, for [`Self::rebuilt_damage`]: quads, text, images,
    /// shadows, underlines and paths of scenes in which nothing travels. Compares
    /// the final draw streams before the old frame is recycled: no hashes,
    /// atlas ownership or borrowed scene data survive the comparison.
    ///
    /// What loops, such as a spinner, or fades looks different in every
    /// present and so always counts as changed, wherever it is in both scenes.
    /// That holds for whichever present of `old` a surface shows, and for
    /// every later present of this scene.
    ///
    /// `viewport` tells what is too much of the frame to be worth keeping.
    pub fn compare_static_quads(&mut self, old: &Self, viewport: Size<DevicePixels>) {
        self.rebuilds.clear();
        self.fruitless_comparisons = 0;
        // Zero is the id of a scene that was never finished.
        if old.content_id == 0 || !self.is_comparable_with(old) {
            return;
        }
        let changed = self.changed_since(old).map(DamageRect::merge)
            .filter(|changed| self.finish_damage(changed.clone(), viewport, &mut Vec::new()));
        let Some(changed) = changed else {
            self.fruitless_comparisons = old.fruitless_comparisons.wrapping_add(1);
            return;
        };
        let kept = old.rebuilds.len().saturating_sub(MAX_REBUILDS - 1);
        self.rebuilds.extend(old.rebuilds[kept..].iter().cloned());
        self.rebuilds.push(Rebuild {
            content_id: old.content_id,
            changed: changed.into(),
        });
    }

    /// Whether what this scene changed since `old` can be told by comparing
    /// primitives. Costs next to nothing, unlike the comparison.
    fn is_comparable_with(&self, old: &Self) -> bool {
        let bounded = |scene: &Self| {
            scene.surfaces.is_empty()
                && scene.native_views.is_empty()
                && scene.over_time.is_some()
        };
        bounded(self) && bounded(old)
    }

    /// For each rounded clip a primitive can name, one-based, whether it cuts
    /// out something else than in `old`: then so do the primitives that name
    /// it, equal or not. Empty if none does.
    fn clips_changed_since(&self, old: &Self) -> smallvec::SmallVec<[bool; 32]> {
        let mut changed: smallvec::SmallVec<[bool; 32]> = smallvec::smallvec![false];
        changed.extend((0..self.rounded_clips.len().max(old.rounded_clips.len())).map(|index| {
            match (old.rounded_clips.get(index), self.rounded_clips.get(index)) {
                // Transitions are numbered anew in every scene, and none
                // that is compared moves a clip.
                (Some(old), Some(new)) => {
                    RoundedClipNode { transition: 0, ..*old } != RoundedClipNode { transition: 0, ..*new }
                }
                _ => true,
            }
        }));
        if !changed.contains(&true) {
            changed.clear();
            return changed;
        }
        for index in 1..=self.rounded_clips.len() {
            let mut outer = index;
            while outer != 0 && !changed[outer] {
                outer = self.rounded_clips[outer - 1].parent as usize;
            }
            changed[index] |= outer != 0;
        }
        changed
    }

    /// Where a primitive of this scene differs from `old`'s, both where it
    /// was drawn and where it is. `None` if that cannot be bounded.
    fn changed_since(&self, old: &Self) -> Option<Vec<DamageRect>> {
        let clips = self.clips_changed_since(old);
        let clipped = |clip: u32| clips.get(clip as usize).copied().unwrap_or(false);
        let mut changed = ChangedBounds::default();
        let (loops, looped) = (self.over_time.as_ref()?, old.over_time.as_ref()?);
        for (index, reached) in looped.iter().enumerate() {
            // Where nothing else happened, the same label shimmers in both.
            if loops.get(index) != Some(reached) {
                changed.add(&reached.0, &reached.1);
            }
        }
        for (bounds, mask) in loops {
            changed.add(bounds, mask);
        }
        // A blur that changed, if only in what it is painted over, frosts
        // differently within its bounds and nowhere else.
        for (blurs, others) in [(&self.backdrop_blurs, &old.backdrop_blurs), (&old.backdrop_blurs, &self.backdrop_blurs)] {
            for blur in blurs.iter().filter(|blur| !others.contains(blur)) {
                changed.add(&blur.bounds, &blur.content_mask);
            }
        }
        // First, as text that scrolls gives all that masks it, and what draws
        // inside that needs no comparing.
        changed.compare_glyphs(
            [&old.painted_monochrome_sprites, &self.painted_monochrome_sprites],
            [&old.glyph_lines[0], &self.glyph_lines[0]],
            &self.copied_glyphs[0],
            |sprite| clipped(sprite.rounded_clip),
            |sprite| sprite.effect.animation != 0 || sprite.pad != 0,
            |sprite| &sprite.content_mask,
            |sprite| sprite.transformation.is_unit().then_some((sprite.bounds, &sprite.content_mask)),
        )?;
        changed.compare_glyphs(
            [&old.painted_subpixel_sprites, &self.painted_subpixel_sprites],
            [&old.glyph_lines[1], &self.glyph_lines[1]],
            &self.copied_glyphs[1],
            |sprite| clipped(sprite.rounded_clip),
            |sprite| sprite.effect.animation != 0 || sprite.pad != 0,
            |sprite| &sprite.content_mask,
            |sprite| sprite.transformation.is_unit().then_some((sprite.bounds, &sprite.content_mask)),
        )?;
        let loops = |quad: &Quad| {
            quad.background.time_animation() != 0 || quad.background.time_transition() != 0
        };
        changed.compare(&old.quads, &self.quads, |quad| quad.order, same_item, |quad| clipped(quad.rounded_clip), loops, |quad| {
            Some((quad.bounds, &quad.content_mask))
        })?;
        let fades = |shadow: &Shadow| shadow.pad != 0;
        changed.compare(&old.shadows, &self.shadows, |shadow| shadow.order, PartialEq::eq, |shadow| clipped(shadow.rounded_clip), fades, |shadow| {
            Some((shadow.drawn_extent(), &shadow.content_mask))
        })?;
        changed.compare(
            &old.underlines,
            &self.underlines,
            |underline| underline.order,
            PartialEq::eq,
            |underline| clipped(underline.rounded_clip),
            |underline| underline.clip_padding != 0,
            |underline| Some((underline.drawn_extent(), &underline.content_mask)),
        )?;
        changed.compare(
            &old.paths,
            &self.paths,
            |path| path.order,
            PaintedPath::draws_the_same,
            |path| clipped(path.paint.rounded_clip),
            |_| false,
            |path| Some((path.paint.bounds, &path.paint.content_mask)),
        )?;
        changed.compare(
            &old.polychrome_sprites,
            &self.polychrome_sprites,
            |sprite| (sprite.order, sprite.tile.texture_id.index, sprite.tile.tile_id.0),
            PartialEq::eq,
            |sprite| clipped(sprite.rounded_clip),
            |sprite| sprite.pad != 0,
            |sprite| Some((sprite.bounds, &sprite.content_mask)),
        )?;
        Some(changed.finish())
    }

    /// Where this scene draws something else than the one whose
    /// [`Self::content_id`] is `content`, which may be a few scenes back.
    /// `false`, with nothing in `damage`, when that is not known: `at` is
    /// when that scene was last advanced, and one that never was is not on
    /// any surface.
    pub fn rebuilt_damage(&self, content: u64, at: Option<gpui_scheduler::Instant>,
        viewport: Size<DevicePixels>, damage: &mut Vec<Bounds<DevicePixels>>) -> bool {
        damage.clear();
        let since = self.rebuilds.iter().position(|rebuild| rebuild.content_id == content);
        let (Some(since), Some(_)) = (since, at) else {
            return false;
        };
        let rects = self.rebuilds[since..].iter().flat_map(|rebuild| rebuild.changed.iter())
            .map(|rect| rect.clamped_to(viewport))
            .filter(|rect| rect.left < rect.right && rect.top < rect.bottom)
            .collect();
        self.finish_damage(rects, viewport, damage)
    }

    fn finish_damage(&self, rects: Vec<DamageRect>, viewport: Size<DevicePixels>,
        damage: &mut Vec<Bounds<DevicePixels>>) -> bool {
        let mut merged = DamageRect::merge(rects);
        // A blur frosts what is beneath it within its bounds, so damage that
        // reaches one takes all of it in: the rectangle then holds everything
        // the blur samples, and the blur can run again inside it.
        let frosted: Vec<DamageRect> = self
            .backdrop_blurs
            .iter()
            .map(|blur| DamageRect::from_scaled(&blur.bounds.intersect(&blur.content_mask.bounds)))
            .collect();
        loop {
            let mut grown = false;
            for rect in &mut merged {
                for blur in &frosted {
                    let covering = rect.union(blur);
                    if rect.intersects(blur) && covering != *rect {
                        *rect = covering;
                        grown = true;
                    }
                }
            }
            if !grown {
                break;
            }
            merged = DamageRect::merge(merged);
        }
        for rect in &mut merged {
            *rect = rect.clamped_to(viewport);
        }
        let viewport_area = viewport.width.0.max(0) as i64 * viewport.height.0.max(0) as i64;
        DamageRect::coalesce(&mut merged, viewport_area, &frosted);
        let damaged_area: i64 = merged.iter().map(DamageRect::area).sum();
        if damaged_area * MAX_DAMAGE_SHARE_DENOMINATOR > viewport_area {
            return false;
        }
        damage.extend(merged.iter().map(DamageRect::to_bounds));
        true
    }

    /// Adds to `rects` where each transition that moved or faded since
    /// `presented_at` drew what it carries then and at the latest advance.
    /// `false` if the transitions were not advanced with this content.
    fn transition_damage(
        &self,
        presented_at: gpui_scheduler::Instant,
        viewport: Size<DevicePixels>,
        rects: &mut Vec<DamageRect>,
    ) -> bool {
        // The states of the latest advance, which also put every primitive
        // where it is now.
        let now = &self.transition_states;
        if now.len() != self.transitions.len() {
            return false;
        }
        let then = self.composed_transition_states(presented_at);
        // How far back to where the present showed it, if it changed.
        let back = |transition: u32| -> Option<Point<ScaledPixels>> {
            let index = transition as usize - 1;
            (then[index] != now[index]).then(|| then[index].0 - now[index].0)
        };
        let mut push_both = |extent: Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>, back: Point<ScaledPixels>| {
            rects.extend(DamageRect::covering(&extent, mask, viewport));
            if back != Point::default() {
                let extent = Bounds { origin: extent.origin + back, size: extent.size };
                rects.extend(DamageRect::covering(&extent, mask, viewport));
            }
        };
        let unmasked = ContentMask {
            bounds: Bounds {
                origin: Point::default(),
                size: Size {
                    width: ScaledPixels(viewport.width.0 as f32),
                    height: ScaledPixels(viewport.height.0 as f32),
                },
            },
        };
        // A clip that moves shows and hides what it holds along its edges,
        // whether or not that moves with it.
        for clip in &self.rounded_clips {
            if clip.transition != 0
                && let Some(back) = back(clip.transition)
            {
                push_both(clip.bounds, &unmasked, back);
            }
        }
        for primitive in &self.transitioned {
            let Some(back) = back(primitive.transition) else {
                continue;
            };
            let Some((extent, mask)) = self.transitioned_extent(primitive) else {
                return false;
            };
            push_both(extent, mask, back);
        }
        true
    }

    /// Where the latest advance has `primitive` drawing, or `None` for a
    /// glyph or icon that is transformed.
    fn transitioned_extent(
        &self,
        primitive: &TransitionedPrimitive,
    ) -> Option<(Bounds<ScaledPixels>, &ContentMask<ScaledPixels>)> {
        Some(match primitive.target {
            TransitionTarget::MonochromeSprite { index, .. } => {
                let sprite = &self.monochrome_sprites[index as usize];
                if sprite.transformation != TransformationMatrix::unit() {
                    return None;
                }
                (sprite.bounds, &sprite.content_mask)
            }
            TransitionTarget::SubpixelSprite { index, .. } => {
                let sprite = &self.subpixel_sprites[index as usize];
                if sprite.transformation != TransformationMatrix::unit() {
                    return None;
                }
                (sprite.bounds, &sprite.content_mask)
            }
            TransitionTarget::PolychromeSprite { index, .. } => {
                let sprite = &self.polychrome_sprites[index as usize];
                (sprite.bounds, &sprite.content_mask)
            }
            TransitionTarget::Underline { index, .. } => {
                let underline = &self.underlines[index as usize];
                (underline.drawn_extent(), &underline.content_mask)
            }
            TransitionTarget::Shadow { index, .. } => {
                let shadow = &self.shadows[index as usize];
                (shadow.drawn_extent(), &shadow.content_mask)
            }
            // A bouncing quad sweeps its whole cycle from where the
            // transition rests it, at either time; its bounds hold
            // this present's phase on top.
            TransitionTarget::Quad { index, .. } => {
                let quad = &self.quads[index as usize];
                // `finish` lists the bouncing quads in quad order.
                let swept = self.quad_offset(quad).and_then(|offset| {
                    let position = self
                        .offset_quads
                        .binary_search_by_key(&index, |offset_quad| offset_quad.index)
                        .ok()?;
                    Some(offset.swept(&quad.bounds, Some(self.offset_quads[position].rest_origin)))
                });
                let extent = swept.unwrap_or(quad.bounds);
                (extent, &quad.content_mask)
            }
        })
    }

    /// Each transition's offset and opacity at `at`, composed with the
    /// transitions it is inside, as [`Self::advance_transitions`] composes
    /// them.
    fn composed_transition_states(&self, at: gpui_scheduler::Instant) -> Vec<(Point<ScaledPixels>, f32)> {
        let mut states: Vec<(Point<ScaledPixels>, f32)> = Vec::with_capacity(self.transitions.len());
        for transition in &self.transitions {
            let own = (transition.offset_at(at), transition.transition.opacity_at(at));
            let composed = match transition.parent {
                0 => own,
                parent => {
                    let (offset, opacity) = states[parent as usize - 1];
                    (own.0 + offset, own.1 * opacity)
                }
            };
            states.push(composed);
        }
        states
    }

    /// The offset cycle `quad` moves with, if any.
    fn quad_offset(&self, quad: &Quad) -> Option<ScaledOffsetCycle> {
        let animation = quad.background.time_animation() as usize;
        self.quad_animations
            .get(animation.wrapping_sub(1))
            .and_then(|animation| animation.offset)
    }

    /// Where `quad`, as painted, can draw: its rectangle, or for one that an
    /// offset cycle moves, every rectangle it passes through.
    fn quad_extent(&self, quad: &Quad) -> Bounds<ScaledPixels> {
        match self.quad_offset(quad) {
            Some(offset) => offset.swept(&quad.bounds, Some(quad.bounds.origin)),
            None => quad.bounds,
        }
    }

    fn advance_transitions(&mut self, now: gpui_scheduler::Instant) {
        if self.transitioned.is_empty() && self.rounded_clips.iter().all(|clip| clip.transition == 0) {
            return;
        }
        // Parents are always pushed before the transitions inside them, so
        // one pass in order composes every chain.
        self.transition_states.clear();
        for transition in &self.transitions {
            let own = (transition.offset_at(now), transition.transition.opacity_at(now));
            let composed = match transition.parent {
                0 => own,
                parent => {
                    let (offset, opacity) = self.transition_states[parent as usize - 1];
                    (own.0 + offset, own.1 * opacity)
                }
            };
            self.transition_states.push(composed);
        }
        for clip in &mut self.rounded_clips {
            if clip.transition != 0 {
                clip.bounds.origin = clip.base_origin + self.transition_states[clip.transition as usize - 1].0;
            }
        }
        for primitive in &self.transitioned {
            let (offset, opacity) = self.transition_states[primitive.transition as usize - 1];
            match primitive.target {
                TransitionTarget::MonochromeSprite { index, origin, alpha } => {
                    let sprite = &mut self.monochrome_sprites[index as usize];
                    sprite.bounds.origin = origin + offset;
                    sprite.color.a = alpha * opacity;
                }
                TransitionTarget::SubpixelSprite { index, origin, alpha } => {
                    let sprite = &mut self.subpixel_sprites[index as usize];
                    sprite.bounds.origin = origin + offset;
                    sprite.color.a = alpha * opacity;
                }
                TransitionTarget::PolychromeSprite { index, origin, opacity: painted } => {
                    let sprite = &mut self.polychrome_sprites[index as usize];
                    sprite.bounds.origin = origin + offset;
                    sprite.opacity = painted * opacity;
                }
                TransitionTarget::Underline { index, origin, alpha } => {
                    let underline = &mut self.underlines[index as usize];
                    underline.bounds.origin = origin + offset;
                    underline.color.a = alpha * opacity;
                }
                TransitionTarget::Shadow { index, origin, element_origin, alpha } => {
                    let shadow = &mut self.shadows[index as usize];
                    shadow.bounds.origin = origin + offset;
                    shadow.element_bounds.origin = element_origin + offset;
                    shadow.color.a = alpha * opacity;
                }
                TransitionTarget::Quad { index, origin, background, border_color } => {
                    let quad = &mut self.quads[index as usize];
                    quad.bounds.origin = origin + offset;
                    // An opacity cycle has just reset this quad's colors from
                    // its own rest state; anything else starts from the colors
                    // it was painted with, so neither compounds per present.
                    let (base_background, base_border) = if quad.background.time_animation() != 0 {
                        (quad.background, quad.border_color)
                    } else {
                        (background, border_color)
                    };
                    quad.background = base_background
                        .opacity(opacity)
                        .with_time_transition(primitive.transition);
                    quad.border_color = base_border.opacity(opacity);
                }
            }
        }
    }

    fn partition_quads(&mut self) {
        self.blended_quad_indices.clear();
        self.opaque_quad_indices.clear();
        // The depth prepass draws every opaque quad before anything else. A
        // quad above a backdrop blur would then be in the framebuffer when the
        // blur samples it, so only quads beneath the first blur take the
        // prepass; everything from the first blur up paints back to front.
        // Frosted surfaces sit near the top of the window, so this keeps the
        // prepass for nearly every opaque surface a frosted frame paints:
        // without it, each surface stacked under a frosted composer is shaded
        // in full on every frame.
        let partitioning_enabled = opaque_quad_partitioning_enabled()
            && self.quads.len() <= MAX_DEPTH_PARTITIONED_QUADS;
        let prepass_below = self
            .backdrop_blurs
            .first()
            .map_or(DrawOrder::MAX, |blur| blur.order);
        for (quad_id, quad) in self.quads.iter().enumerate() {
            // A quad whose opacity animates may be solid in this frame and
            // translucent in the next without the scene being rebuilt, so it
            // always takes the blended pass; so does one a transition moves
            // or fades.
            let has_opaque_core = partitioning_enabled
                && quad.order < prepass_below
                && quad.background.time_animation() == 0
                && quad.background.time_transition() == 0
                && quad.has_opaque_core()
                && core_is_fully_covered(quad, &self.rounded_clips);
            if has_opaque_core {
                self.opaque_quad_indices.push(quad_id as u32);
            }
            if !has_opaque_core || quad.has_rounded_corners() {
                self.blended_quad_indices.push(quad_id as u32);
            }
        }
        // Opaque quads are drawn front-to-back in the depth-writing pass.
        self.opaque_quad_indices.reverse();
    }

    /// Iterates the frame's batches in draw order. Only valid after `finish`.
    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            blended_quad_indices: &self.blended_quad_indices,
            blended_quad_indices_start: 0,
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites_iter: self.monochrome_sprites.iter().peekable(),
            subpixel_sprites_start: 0,
            subpixel_sprites_iter: self.subpixel_sprites.iter().peekable(),
            polychrome_sprites_start: 0,
            polychrome_sprites_iter: self.polychrome_sprites.iter().peekable(),
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            backdrop_blurs_iter: self.backdrop_blurs.iter().peekable(),
            native_views_iter: self.native_views.iter().peekable(),
        }
    }
}

/// Room to put a finished scene in draw order, kept from frame to frame.
///
/// Primitives are 100 to 170 bytes, and a comparison sort moves them as often
/// as it compares them, through a scratch buffer a stable sort allocates on
/// every call. Sorting packed integer keys that carry each primitive's index,
/// then permuting the primitives in place along the cycles of that order,
/// costs one swap per primitive and allocates nothing once the keys have
/// room. A kind already in order, as a static frame's often is, costs a scan.
#[derive(Default)]
struct DrawOrderScratch {
    keys: Vec<u64>,
    sprite_keys: Vec<u128>,
    radix_scratch: Vec<u64>,
    permutation: Vec<u32>,
}

impl DrawOrderScratch {
    /// Sorts `items` by `key`, keeping equal keys in the order they came in.
    fn sort<T>(&mut self, items: &mut [T], key: impl Fn(&T) -> u32) {
        if items.is_sorted_by_key(&key) {
            return;
        }
        self.keys.clear();
        self.keys.extend(
            items
                .iter()
                .enumerate()
                .map(|(index, item)| (u64::from(key(item)) << 32) | index as u64),
        );
        self.keys.sort_unstable();
        self.permutation.clear();
        self.permutation.extend(self.keys.iter().map(|&key| key as u32));
        permute_in_place(items, &mut self.permutation);
    }

    /// Sorts sprites by `(order, texture, tile)`, keeping equal keys in the
    /// order they came in.
    fn sort_sprites<T>(&mut self, items: &mut [T], key: impl Fn(&T) -> (u32, u32, u32)) {
        if items.is_sorted_by_key(&key) {
            return;
        }
        self.sort_sprite_indices(items, key);
        permute_in_place(items, &mut self.permutation);
    }

    /// Replaces `sorted` with `items` sorted as [`Self::sort_sprites`] sorts
    /// them, copying each sprite once rather than swapping it into place.
    fn sort_sprites_into<T: Copy>(
        &mut self,
        items: &[T],
        sorted: &mut Vec<T>,
        key: impl Fn(&T) -> (u32, u32, u32),
    ) {
        sorted.clear();
        // A line scrolling into view can push an entire window's worth of
        // glyphs just past capacity. Leave slack for the next few lines
        // without doubling a multi-megabyte buffer. Its old contents are dead.
        if sorted.capacity() >= 1024 && items.len() > sorted.capacity() {
            *sorted = Vec::with_capacity(items.len() + items.len() / 8);
        }
        if items.is_sorted_by_key(&key) {
            sorted.extend_from_slice(items);
            return;
        }
        self.sort_sprite_indices(items, key);
        sorted.extend(self.permutation.iter().map(|&index| items[index as usize]));
    }

    // A page of glyphs often spans only a few orders and a compact run
    // of tile ids. Count those pairs directly if a bounded table suffices.
    #[inline(never)]
    fn sort_dense_page<T>(&mut self, items: &[T], key: &impl Fn(&T) -> (u32, u32, u32)) -> bool {
        let Some(first) = items.first() else {
            return false;
        };
        let (mut first_order, texture, mut first_tile) = key(first);
        let (mut last_order, mut last_tile) = (first_order, first_tile);
        // Reuse the radix buffer with at most 25% more entries than a
        // regular pass and cap the active counters at 64 KiB.
        let limit = items.len().saturating_add(items.len() / 4).min(8192);
        for item in items {
            let (order, page, tile) = key(item);
            if page != texture || tile.abs_diff(first_tile) as usize >= limit {
                return false;
            }
            first_order = first_order.min(order);
            first_tile = first_tile.min(tile);
            last_order = last_order.max(order);
            last_tile = last_tile.max(tile);
        }
        let tile_count = (last_tile - first_tile).saturating_add(1) as usize;
        let order_count = (last_order - first_order).saturating_add(1) as usize;
        let buckets = order_count.saturating_mul(tile_count);
        if buckets > limit {
            return false;
        }
        self.radix_scratch.clear();
        // Leave room for new glyphs as the user types, without doubling
        // a nearly full table whenever the range grows by one tile.
        if self.radix_scratch.capacity() < buckets {
            self.radix_scratch.reserve_exact(buckets.next_multiple_of(1024));
        }
        self.radix_scratch.resize(buckets, 0);
        let offsets = &mut self.radix_scratch;
        self.keys.clear();
        self.keys.extend(items.iter().map(|item| {
            let (order, _, tile) = key(item);
            let bucket =
                (order - first_order) as usize * tile_count + (tile - first_tile) as usize;
            offsets[bucket] += 1;
            bucket as u64
        }));
        let mut offset = 0;
        for slot in offsets.iter_mut() {
            offset += std::mem::replace(slot, offset);
        }
        self.permutation.resize(items.len(), 0);
        for (index, &bucket) in self.keys.iter().enumerate() {
            let slot = &mut offsets[bucket as usize];
            self.permutation[*slot as usize] = index as u32;
            *slot += 1;
        }
        true
    }

    /// Leaves the indices of `items` in `permutation`, sorted as
    /// [`Self::sort_sprites`] sorts them.
    fn sort_sprite_indices<T>(&mut self, items: &[T], key: impl Fn(&T) -> (u32, u32, u32)) {
        if items.len() >= 256 && self.sort_dense_page(items, &key) {
            return;
        }
        let (mut orders, mut textures, mut tiles) = (0, 0, 0);
        for item in items {
            let (order, texture, tile) = key(item);
            orders |= order;
            textures |= texture;
            tiles |= tile;
        }
        let width = |bits: u32| u32::BITS - bits.leading_zeros();
        let tile_shift = usize::BITS - items.len().leading_zeros();
        let texture_shift = tile_shift + width(tiles);
        let order_shift = texture_shift + width(textures);
        let key_width = order_shift + width(orders);
        self.permutation.clear();
        // Each part packed only as wide as this frame needs usually fits all
        // four in 64 bits, which sort in a few linear passes instead of a
        // comparison sort of 128-bit keys.
        if key_width < u64::BITS {
            self.keys.clear();
            self.keys.extend(items.iter().enumerate().map(|(index, item)| {
                let (order, texture, tile) = key(item);
                (u64::from(order) << order_shift)
                    | (u64::from(texture) << texture_shift)
                    | (u64::from(tile) << tile_shift)
                    | index as u64
            }));
            // The keys start in index order and the sort is stable, so the
            // index bits need no pass of their own.
            radix_sort(&mut self.keys, &mut self.radix_scratch, tile_shift..key_width);
            let index_mask = (1 << tile_shift) - 1;
            self.permutation
                .extend(self.keys.iter().map(|&key| (key & index_mask) as u32));
        } else {
            self.sprite_keys.clear();
            self.sprite_keys.extend(items.iter().enumerate().map(|(index, item)| {
                let (order, texture, tile) = key(item);
                (u128::from(order) << 96)
                    | (u128::from(texture) << 64)
                    | (u128::from(tile) << 32)
                    | index as u128
            }));
            self.sprite_keys.sort_unstable();
            self.permutation
                .extend(self.sprite_keys.iter().map(|&key| key as u32));
        }
    }

    fn shrink_idle(&mut self, largest_primitive_count: usize) {
        let capacity = largest_primitive_count
            .saturating_mul(2)
            .max(crate::util::MIN_RETAINED_CAPACITY);
        self.keys.shrink_to(capacity);
        self.sprite_keys.shrink_to(capacity);
        self.radix_scratch.shrink_to(capacity);
        self.permutation.shrink_to(capacity);
    }
}

const RADIX_DIGIT_BITS_MAX: u32 = 11;

/// Sorts `keys` stably by their bits in `bits`, a digit at a time, through
/// `scratch`.
///
/// Each pass costs two sweeps of the keys plus one of the digit's buckets, so
/// digits are as wide as there are keys to share the buckets among, up to
/// [`RADIX_DIGIT_BITS_MAX`], and the bits are split evenly between as few
/// passes as that allows: a frame's few thousand sprites sort in three passes
/// rather than the four a byte at a time takes.
fn radix_sort(keys: &mut Vec<u64>, scratch: &mut Vec<u64>, bits: Range<u32>) {
    let width = bits.end.saturating_sub(bits.start);
    if width == 0 {
        return;
    }
    let widest_digit =
        (usize::BITS - keys.len().leading_zeros()).clamp(u8::BITS, RADIX_DIGIT_BITS_MAX);
    let passes = width.div_ceil(widest_digit);
    let digit_bits = width.div_ceil(passes);
    let mask = (1u64 << digit_bits) - 1;
    scratch.clear();
    scratch.resize(keys.len(), 0);
    let mut buckets = [0usize; 1 << RADIX_DIGIT_BITS_MAX];
    let offsets = &mut buckets[..1 << digit_bits];
    for pass in 0..passes {
        let shift = bits.start + pass * digit_bits;
        offsets.fill(0);
        for &key in keys.iter() {
            offsets[((key >> shift) & mask) as usize] += 1;
        }
        // A digit every key shares, such as the texture of a frame drawn
        // from one atlas page, moves nothing.
        if offsets.contains(&keys.len()) {
            continue;
        }
        let mut offset = 0;
        for slot in offsets.iter_mut() {
            offset += std::mem::replace(slot, offset);
        }
        for &key in keys.iter() {
            let slot = &mut offsets[((key >> shift) & mask) as usize];
            scratch[*slot] = key;
            *slot += 1;
        }
        std::mem::swap(keys, scratch);
    }
}

fn append_replayed_sprites<T: Copy>(
    painted: &mut Vec<T>,
    sources: &[T],
    mut stamp: impl FnMut(&mut T),
) -> u32 {
    let start = painted.len();
    painted.reserve(sources.len());
    for sprite in sources {
        // Stamped where it lands rather than on the way: changing a copy in
        // between keeps the compiler from copying the sprite straight into
        // place, costing a second copy of every glyph.
        painted.push(*sprite);
        if let Some(pushed) = painted.last_mut() {
            stamp(pushed);
        }
    }
    start as u32
}

/// Rearranges `items` so position `i` holds what was at `sources[i]`,
/// following each cycle of the permutation with swaps. `sources` must be a
/// permutation of `0..items.len()`; it is left as the identity.
fn permute_in_place<T>(items: &mut [T], sources: &mut [u32]) {
    debug_assert_eq!(items.len(), sources.len());
    for start in 0..sources.len() {
        let mut position = start;
        loop {
            let source = sources[position] as usize;
            sources[position] = position as u32;
            if source == start {
                break;
            }
            items.swap(position, source);
            position = source;
        }
    }
}

/// The most quads a frame can partition into the depth prepass: the depth
/// mapping gives each of them its own 16-bit depth value, so a 16-bit depth
/// attachment (half the memory of a 32-bit one) loses nothing. A frame with
/// more quads than this skips partitioning and paints everything blended in
/// painter's order, which needs no distinct depths at all.
pub const MAX_DEPTH_PARTITIONED_QUADS: usize = 65534;

/// Maps a quad's index in [`Scene::quads`] to depth, with greater values closer.
///
/// Zero is reserved for the cleared depth buffer. `quad_depth(n)` also
/// represents the cursor after the first `n` quads: with a strict greater-than
/// test, it is above quads before the cursor and ties with the quad after it.
/// Depth-based renderers must use this mapping in both CPU and shader code.
///
/// Whether the opaque prepass may draw `quad`'s core without its rounded
/// clips: every clip it is drawn in covers all of the core fully, so the
/// coverage it would multiply the core by is exactly 1 there.
///
/// The prepass draws the core unclipped, so before this a quad inside any
/// rounded clip never took it, and an opaque card painted in nested rounded
/// containers (each its own clip, all the same rectangle) was shaded in full
/// once per container: five full-window layers in a live window. Within each
/// quadrant of a clip, its distance field only grows away from the centre,
/// so a core whose four corners are at least the antialiasing ramp inside a
/// clip, with a margin for the float steps between this and the shaders'
/// arithmetic, is inside it throughout. Both bands a backend may draw as the
/// core are checked, so it does not matter which one it picks; past 2^18
/// device pixels, where float steps outgrow the margin, and under a clip a
/// transition moves after the scene is partitioned, a clipped quad keeps the
/// blended pass.
fn core_is_fully_covered(quad: &Quad, rounded_clips: &[RoundedClipNode]) -> bool {
    const PRECISE: f32 = 262144.0;
    const REQUIRED_SDF: f32 = -0.75;
    if quad.rounded_clip == 0 {
        return true;
    }
    let precise = |bounds: &Bounds<ScaledPixels>| {
        [bounds.left().0, bounds.top().0, bounds.right().0, bounds.bottom().0]
            .into_iter()
            .all(|edge| edge.abs() < PRECISE)
    };
    if !precise(&quad.bounds) {
        return false;
    }
    let cores = opaque_core_bands(quad);
    let mut clip = quad.rounded_clip;
    while clip != 0 {
        let Some(mask) = rounded_clips.get(clip as usize - 1) else {
            return false;
        };
        if !precise(&mask.bounds) || mask.transition != 0 {
            return false;
        }
        for core in cores.iter().flatten() {
            let corners = [
                (core.left().0, core.top().0),
                (core.right().0, core.top().0),
                (core.left().0, core.bottom().0),
                (core.right().0, core.bottom().0),
            ];
            if corners
                .into_iter()
                .any(|(x, y)| rounded_rect_sdf(x, y, &mask.bounds, &mask.corner_radii) > REQUIRED_SDF)
            {
                return false;
            }
        }
        clip = mask.parent;
    }
    true
}

/// Whether `area` is in the part of `quad` that paints nothing: inside the
/// border of a box without a fill. Every bordered element paints one over its
/// children, and there the shaders blend a background of alpha 0, which leaves
/// each byte as it was.
///
/// Inside the outer edge by the border's width plus the antialiasing ramp and
/// a margin (see [`core_is_fully_covered`]), a pixel is past the inner edge
/// too. That edge is only approximated around corners with sides of different
/// widths, so those count as painted.
fn leaves_unpainted(quad: &Quad, area: &Bounds<ScaledPixels>) -> bool {
    const PRECISE: f32 = 262144.0;
    const CLEAR_OF_THE_BORDER: f32 = 0.75;
    // The shaders dither gradients, which can make alpha 0 a faint fill. An
    // animated background is only invisible for now.
    let empty = quad.background.as_solid().is_some_and(|fill| fill.is_transparent())
        && quad.background.time_animation() == 0;
    if !empty {
        return false;
    }
    let bounds = &quad.bounds;
    if [bounds.left(), bounds.top(), bounds.right(), bounds.bottom()]
        .into_iter()
        .any(|edge| edge.0.abs() >= PRECISE)
    {
        return false;
    }
    let widths = &quad.border_widths;
    let even = widths.top == widths.right && widths.top == widths.bottom && widths.top == widths.left;
    if quad.has_rounded_corners() && !even {
        return false;
    }
    let widest = widths.top.0.max(widths.right.0).max(widths.bottom.0).max(widths.left.0);
    [
        (area.left(), area.top()),
        (area.right(), area.top()),
        (area.left(), area.bottom()),
        (area.right(), area.bottom()),
    ]
    .into_iter()
    .all(|(x, y)| {
        rounded_rect_sdf(x.0, y.0, bounds, &quad.corner_radii) <= -(widest + CLEAR_OF_THE_BORDER)
    })
}

/// The rectangles the backends' `opaque_quad_core` may draw for `quad`: its
/// bounds when unrounded, otherwise the band clear of the top and bottom
/// corner arcs and the band clear of the left and right ones (a backend
/// draws the larger). Empty bands are left out.
fn opaque_core_bands(quad: &Quad) -> [Option<Bounds<ScaledPixels>>; 2] {
    if !quad.has_rounded_corners() {
        return [Some(quad.bounds), None];
    }
    const ANTIALIAS_INSET: f32 = 1.0;
    let radii = &quad.corner_radii;
    let left = radii.top_left.0.max(radii.bottom_left.0) + ANTIALIAS_INSET;
    let right = radii.top_right.0.max(radii.bottom_right.0) + ANTIALIAS_INSET;
    let top = radii.top_left.0.max(radii.top_right.0) + ANTIALIAS_INSET;
    let bottom = radii.bottom_left.0.max(radii.bottom_right.0) + ANTIALIAS_INSET;
    let (width, height) = (quad.bounds.size.width.0, quad.bounds.size.height.0);
    let origin = quad.bounds.origin;
    let band = |x: f32, y: f32, width: f32, height: f32| Bounds {
        origin: point(ScaledPixels(origin.x.0 + x), ScaledPixels(origin.y.0 + y)),
        size: Size {
            width: ScaledPixels(width.max(0.0)),
            height: ScaledPixels(height.max(0.0)),
        },
    };
    [
        band(ANTIALIAS_INSET, top, width - 2.0 * ANTIALIAS_INSET, height - top - bottom),
        band(left, ANTIALIAS_INSET, width - left - right, height - 2.0 * ANTIALIAS_INSET),
    ]
    .map(|band| (band.size.width.0 > 0.0 && band.size.height.0 > 0.0).then_some(band))
}

/// The shaders' `quad_sdf`: the signed distance from a point to a rounded
/// rectangle, negative inside.
fn rounded_rect_sdf(x: f32, y: f32, bounds: &Bounds<ScaledPixels>, radii: &Corners<ScaledPixels>) -> f32 {
    let half_width = bounds.size.width.0 / 2.0;
    let half_height = bounds.size.height.0 / 2.0;
    let to_point_x = x - (bounds.origin.x.0 + half_width);
    let to_point_y = y - (bounds.origin.y.0 + half_height);
    let radius = match (to_point_x < 0.0, to_point_y < 0.0) {
        (true, true) => radii.top_left.0,
        (false, true) => radii.top_right.0,
        (true, false) => radii.bottom_left.0,
        (false, false) => radii.bottom_right.0,
    };
    let corner_x = to_point_x.abs() - half_width + radius;
    let corner_y = to_point_y.abs() - half_height + radius;
    if radius == 0.0 {
        return corner_x.max(corner_y);
    }
    let outside = (corner_x.max(0.0).powi(2) + corner_y.max(0.0).powi(2)).sqrt();
    let inside = corner_x.max(corner_y).min(0.0);
    outside + inside - radius
}

/// Steps are 1/65535 so that every partitioned quad (see
/// [`MAX_DEPTH_PARTITIONED_QUADS`]) lands on its own value of a 16-bit
/// unorm depth attachment as well as a 32-bit float one.
pub fn quad_depth(quad_id: u32) -> f32 {
    ((quad_id + 1) as f32 * (1.0 / 65535.0)).min(1.0)
}

static NEXT_SCENE_CONTENT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// How many scenes back a surface can be and still catch up. A renderer goes
/// between two surfaces and takes a third only when a frame comes early, so
/// that one is often ten scenes old.
const MAX_REBUILDS: usize = 12;
/// Past this many primitives that changed, the rest counts together: all of
/// it that one content mask holds, such as the text that scrolls in a view.
const MAX_LISTED_CHANGES: usize = if cfg!(test) { 16 } else { 256 };
/// How many pairs of one draw order are compared to find those that stayed
/// among ones that came, went or moved.
const MAX_TRIES_TO_MATCH: usize = 2048;
/// Past this many glyphs that have to be looked at one by one, in either
/// scene, telling which changed costs more than it saves: most of them moved,
/// and all of them are redrawn. An edit moves the rest of its line at most.
const MAX_CHANGED_GLYPHS: usize = if cfg!(test) { 48 } else { 1024 };
/// How many are still looked at one by one in a frame with more than that:
/// the smaller edits beside a text that scrolls.
const MAX_GLYPHS_BESIDE: usize = MAX_CHANGED_GLYPHS / 4;
/// More than this many of them in a row under one mask are taken for text
/// that no line noted, as a cached view that is painted again leaves it.
const MAX_STRAYS_IN_A_ROW: usize = if cfg!(test) { 4 } else { 32 };

/// Whether to compare the next scene after `fruitless` comparisons in a row.
///
/// While text scrolls across most of a window, every frame changes too much
/// and is drawn whole anyway, so only one in eight is still compared. It takes a few
/// in a row to get there: a reply that follows its end moves everything at
/// each new line, and the frames between are what comparing is for.
fn comparison_is_due(fruitless: u32) -> bool {
    fruitless < 3 || fruitless.is_multiple_of(8)
}

/// Where a scene drew something else than the one finished before it.
#[derive(Clone)]
struct Rebuild {
    /// The [`Scene::content_id`] of the one before.
    content_id: u64,
    changed: Rc<[DamageRect]>,
}

/// What [`Scene::changed_since`] found to differ, in either scene.
#[derive(Default)]
struct ChangedBounds {
    listed: Vec<DamageRect>,
    /// What came after [`MAX_LISTED_CHANGES`], and lines that moved, by the
    /// mask it is under.
    by_mask: smallvec::SmallVec<[(Bounds<ScaledPixels>, Bounds<ScaledPixels>); 8]>,
    /// The largest rectangle in `by_mask`. Changed or not, what draws inside
    /// it is redrawn, so it needs no comparing: most of a column that scrolls.
    covered: Bounds<ScaledPixels>,
}

impl ChangedBounds {
    fn add(&mut self, bounds: &Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>) {
        if self.covers(bounds) {
            return;
        }
        let drawn = bounds.intersect(&mask.bounds);
        if drawn.is_empty() {
            return;
        }
        if self.listed.len() < MAX_LISTED_CHANGES {
            self.listed.push(DamageRect::from_scaled(&drawn));
            return;
        }
        self.unite(drawn, mask);
    }

    /// Adds all that `mask` lets through.
    fn add_masked(&mut self, mask: &ContentMask<ScaledPixels>) {
        if !self.covers(&mask.bounds) && !mask.bounds.is_empty() {
            self.unite(mask.bounds, mask);
        }
    }

    /// Adds `drawn` to the rectangle of what is under `mask`.
    fn unite(&mut self, drawn: Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>) {
        let area = |bounds: &Bounds<ScaledPixels>| bounds.size.width.0 * bounds.size.height.0;
        let united = match self.by_mask.iter().position(|(under, _)| *under == mask.bounds) {
            None if self.by_mask.len() < self.by_mask.inline_size() => {
                self.by_mask.push((mask.bounds, drawn));
                drawn
            }
            index => {
                // With more masks than are told apart, it goes to the one
                // that grows the least by it.
                let index = index.unwrap_or_else(|| {
                    let grown = |other: &Bounds<ScaledPixels>| area(&other.union(&drawn)) - area(other);
                    let grown = self.by_mask.iter().map(|(_, other)| grown(other));
                    grown.enumerate().min_by(|(_, one), (_, other)| one.total_cmp(other)).map_or(0, |(index, _)| index)
                });
                let united = &mut self.by_mask[index].1;
                *united = united.union(&drawn);
                *united
            }
        };
        if area(&united) > area(&self.covered) {
            self.covered = united;
        }
    }

    /// Adds what masks the `lines` that have some of the glyphs in `range`.
    fn add_lines<T>(
        &mut self,
        glyphs: &[T],
        lines: &[Range<usize>],
        range: &Range<usize>,
        mask: &impl Fn(&T) -> &ContentMask<ScaledPixels>,
    ) {
        let first = lines.partition_point(|line| line.end <= range.start);
        for line in lines[first..].iter().take_while(|line| line.start < range.end) {
            self.add_masked(mask(&glyphs[line.start]));
        }
    }

    /// Adds where each of the glyphs in `range` is that is in none of `lines`,
    /// or what masks them where many in a row are under one mask.
    fn add_strays<T>(
        &mut self,
        glyphs: &[T],
        lines: &[Range<usize>],
        range: Range<usize>,
        mask: &impl Fn(&T) -> &ContentMask<ScaledPixels>,
        extent: &impl Fn(&T) -> Option<(Bounds<ScaledPixels>, &ContentMask<ScaledPixels>)>,
    ) -> Option<()> {
        let mut next = range.start;
        let first = lines.partition_point(|line| line.end <= range.start);
        for line in lines[first..].iter().take_while(|line| line.start < range.end).chain([&(range.end..range.end)]) {
            let mut strays = &glyphs[next..line.start.max(next)];
            while let Some(first) = strays.first() {
                let under_one;
                (under_one, strays) = strays.split_at(under_one_mask(strays, mask));
                if under_one.len() > MAX_STRAYS_IN_A_ROW {
                    self.add_masked(mask(first));
                    continue;
                }
                for glyph in under_one {
                    let (bounds, mask) = extent(glyph)?;
                    self.add(&bounds, mask);
                }
            }
            next = line.end.min(range.end);
        }
        Some(())
    }

    fn covers(&self, bounds: &Bounds<ScaledPixels>) -> bool {
        // All four at once: this runs for every glyph of a window.
        (bounds.left() >= self.covered.left())
            & (bounds.top() >= self.covered.top())
            & (bounds.right() <= self.covered.right())
            & (bounds.bottom() <= self.covered.bottom())
    }

    fn finish(self) -> Vec<DamageRect> {
        // The large ones first: merging then takes the many inside them in
        // one by one instead of trying each against all others.
        let united = self.by_mask.iter().map(|(_, drawn)| DamageRect::from_scaled(drawn));
        united.chain(self.listed).collect()
    }

    /// Adds where `old` and `new`, each sorted by `key`, differ. `extent`
    /// says where one can draw and what masks it, or `None` when that is not
    /// known, which ends the comparison with `None`.
    ///
    /// A primitive that only one of them has shifts all after it, so they are
    /// matched by key rather than by position. Of those with one key, only
    /// ones that come in the same order in both are the same: any that
    /// changed places counts as changed. So two that did not change are drawn
    /// in the order they were, as their keys or their places say.
    ///
    /// What is `clipped` differently is never the same, equal or not. What
    /// `loops` has all it can reach counted as changed already, so any
    /// two of those are the same here, and none adds to what changed.
    ///
    /// What is redrawn anyway is passed over in either. An equal pair has equal
    /// bounds and so is passed over as one, unless something before it in only
    /// one of them is not: then it counts as changed where it adds nothing.
    fn compare<'a, T, K: Ord>(
        &mut self,
        mut old: &'a [T],
        mut new: &'a [T],
        key: impl Fn(&T) -> K,
        same: impl Fn(&T, &T) -> bool,
        clipped: impl Fn(&T) -> bool,
        loops: impl Fn(&T) -> bool,
        extent: impl Fn(&T) -> Option<(Bounds<ScaledPixels>, &ContentMask<ScaledPixels>)>,
    ) -> Option<()> {
        let same = |old: &T, new: &T| same(old, new) && !clipped(new) || loops(old) && loops(new);
        (old, new) = without_common_ends(old, new, &same);
        loop {
            if !self.by_mask.is_empty() {
                let covered = |item: &&T| extent(item).is_some_and(|(bounds, _)| self.covers(&bounds));
                old = &old[old.iter().take_while(covered).count()..];
                new = &new[new.iter().take_while(covered).count()..];
            }
            let least = match (old.first(), new.first()) {
                (Some(old), Some(new)) => key(old).min(key(new)),
                (first, second) => match first.or(second) {
                    Some(only) => key(only),
                    None => break,
                },
            };
            let run = |items: &[T]| items.iter().take_while(|item| key(item) == least).count();
            let (old_run, old_rest) = old.split_at(run(old));
            let (new_run, new_rest) = new.split_at(run(new));
            (old, new) = (old_rest, new_rest);
            let (gone, added) = without_common_ends(old_run, new_run, &same);
            let mut stay: smallvec::SmallVec<[bool; 64]> = smallvec::smallvec![false; added.len()];
            let mut next = 0;
            let mut tries = MAX_TRIES_TO_MATCH;
            for primitive in gone.iter().filter(|primitive| !loops(primitive)) {
                let (bounds, mask) = extent(primitive)?;
                if self.covers(&bounds) {
                    continue;
                }
                let ahead = added[next..].iter().take(tries).position(|other| same(primitive, other));
                tries -= ahead.map_or(tries.min(added.len() - next), |ahead| ahead + 1);
                if let Some(ahead) = ahead {
                    next += ahead + 1;
                    stay[next - 1] = true;
                } else {
                    self.add(&bounds, mask);
                }
            }
            let come = added.iter().zip(&stay).filter(|(primitive, stays)| !**stays && !loops(primitive));
            for (primitive, _) in come {
                let (bounds, mask) = extent(primitive)?;
                self.add(&bounds, mask);
            }
        }
        Some(())
    }

    /// [`Self::compare`] for glyphs, `old` and `new` as they were painted: a
    /// window has thousands, almost all of them where they were, and which
    /// those are is mostly known from `copied`.
    ///
    /// Two that match are drawn in the order they were. Their matches come in
    /// the order they were painted in, and that is what orders two glyphs of
    /// one draw order and tile, all other orders being part of what matches.
    ///
    /// Past [`MAX_CHANGED_GLYPHS`] of which nothing is known, most of them are
    /// added unseen, and those in `lines` by what masks them.
    ///
    /// This holds while every glyph painted is drawn, as `Scene::finish` does.
    /// One of `old` that was left out would count as shown already.
    fn compare_glyphs<T: WithoutPadding + PartialEq>(
        &mut self,
        [old, new]: [&[T]; 2],
        lines: [&[Range<usize>]; 2],
        copied: &[CopiedGlyphs],
        clipped: impl Fn(&T) -> bool,
        loops: impl Fn(&T) -> bool,
        mask: impl Fn(&T) -> &ContentMask<ScaledPixels>,
        extent: impl Fn(&T) -> Option<(Bounds<ScaledPixels>, &ContentMask<ScaledPixels>)>,
    ) -> Option<()> {
        // A line of text that moved, all of it under one mask. What scrolls
        // fills that mask as a rule, and one rectangle is cheaper to tell
        // than each glyph's two. First, as it covers most of what is left.
        for run in copied.iter().filter(|run| run.shifted) {
            self.add_masked(mask(&new[run.to]));
        }
        // What lies between the runs, without the ends it has in common.
        let mut unknown: smallvec::SmallVec<[[Range<usize>; 2]; 16]> = smallvec::SmallVec::new();
        let mut note_between = |old_range: Range<usize>, new_range: Range<usize>| {
            if old_range.is_empty() && new_range.is_empty() {
                return;
            }
            let (start, end) = common_bits(&old[old_range.clone()], &new[new_range.clone()], &clipped, &loops);
            let left = [old_range.start + start..old_range.end - end, new_range.start + start..new_range.end - end];
            if !left.iter().all(Range::is_empty) {
                unknown.push(left);
            }
        };
        let (mut old_done, mut new_done) = (0, 0);
        for run in copied {
            // Painted before one it used to come after: compared below, with
            // whatever is there now.
            if run.from < old_done {
                continue;
            }
            let glyphs = &new[run.to..run.to + run.count];
            note_between(old_done..run.from, new_done..run.to);
            if !run.shifted && glyphs.first().is_some_and(&clipped) {
                for glyph in glyphs {
                    let (bounds, mask) = extent(glyph)?;
                    self.add(&bounds, mask);
                }
            }
            (old_done, new_done) = (run.from + run.count, run.to + run.count);
        }
        note_between(old_done..old.len(), new_done..new.len());

        let glyphs = |[old, new]: &[Range<usize>; 2]| old.len() + new.len();
        let mut left: usize = unknown.iter().map(glyphs).sum();
        let mut unseen = 0;
        if left > MAX_CHANGED_GLYPHS {
            unknown.sort_unstable_by_key(|between| std::cmp::Reverse(glyphs(between)));
            while left > MAX_GLYPHS_BESIDE {
                left -= glyphs(&unknown[unseen]);
                unseen += 1;
            }
        }
        let (unseen, one_by_one) = unknown.split_at(unseen);
        // The lines of all of them first: what masks those covers most of
        // the glyphs that are in none.
        for [old_range, new_range] in unseen {
            self.add_lines(old, lines[0], old_range, &mask);
            self.add_lines(new, lines[1], new_range, &mask);
        }
        for [old_range, new_range] in unseen {
            self.add_strays(old, lines[0], old_range.clone(), &mask, &extent)?;
            self.add_strays(new, lines[1], new_range.clone(), &mask, &extent)?;
        }
        for between in one_by_one {
            self.compare_between([old, new], between.clone(), &clipped, &loops, &extent)?;
        }
        Some(())
    }

    /// Adds where the glyphs `between` differ, of which nothing is known: all
    /// of them, except that of as many in both those that match one by one
    /// stay out.
    fn compare_between<T: WithoutPadding + PartialEq>(
        &mut self,
        [old, new]: [&[T]; 2],
        [old_range, new_range]: [Range<usize>; 2],
        clipped: &impl Fn(&T) -> bool,
        loops: &impl Fn(&T) -> bool,
        extent: &impl Fn(&T) -> Option<(Bounds<ScaledPixels>, &ContentMask<ScaledPixels>)>,
    ) -> Option<()> {
        let (old, new) = (&old[old_range], &new[new_range]);
        let one_by_one = old.len() == new.len();
        for (index, glyph) in old.iter().chain(new).enumerate() {
            if loops(glyph) {
                continue;
            }
            let (bounds, mask) = extent(glyph)?;
            if self.covers(&bounds) {
                continue;
            }
            if one_by_one {
                let index = index % old.len();
                if same_item(&old[index], &new[index]) && !clipped(&new[index]) {
                    continue;
                }
            }
            self.add(&bounds, mask);
        }
        Some(())
    }
}

/// Glyphs one scene painted by copying them from the scene before it, which
/// spares comparing them: they differ at most in their height.
#[derive(Clone, Copy)]
struct CopiedGlyphs {
    /// The first one, among those the scene before painted.
    from: usize,
    /// The first one, among those of this scene.
    to: usize,
    count: usize,
    shifted: bool,
    /// The rounded clip all of them are under, which can have changed.
    clip: u32,
}

impl CopiedGlyphs {
    /// Adds `copied` to `runs`, as part of the last one if it goes on there.
    fn record(runs: &mut Vec<Self>, copied: Self) {
        if let Some(last) = runs.last_mut()
            && last.shifted == copied.shifted
            && last.clip == copied.clip
            && last.from + last.count == copied.from
            && last.to + last.count == copied.to
            // One that moved is redrawn by its mask, which another line of
            // text need not share.
            && !copied.shifted
        {
            last.count += copied.count;
        } else {
            runs.push(copied);
        }
    }
}

/// `old` and `new` without the items both start with, and both end with.
fn without_common_ends<'a, T>(
    old: &'a [T],
    new: &'a [T],
    same: impl Fn(&T, &T) -> bool,
) -> (&'a [T], &'a [T]) {
    let start = old.iter().zip(new).take_while(|(old, new)| same(old, new)).count();
    let (old, new) = (&old[start..], &new[start..]);
    let end = old.iter().rev().zip(new.iter().rev()).take_while(|(old, new)| same(old, new)).count();
    (&old[..old.len() - end], &new[..new.len() - end])
}

/// How many of `glyphs`, from the first on, are under the mask of the first.
fn under_one_mask<T>(glyphs: &[T], mask: &impl Fn(&T) -> &ContentMask<ScaledPixels>) -> usize {
    let bits = |glyph: &T| {
        let bounds = &mask(glyph).bounds;
        [bounds.origin.x, bounds.origin.y, bounds.size.width, bounds.size.height].map(|edge| edge.0.to_bits())
    };
    let Some(first) = glyphs.first().map(bits) else { return 0 };
    let differing = |glyph: &T| {
        let bits = bits(glyph);
        (0..4).fold(0, |differing, edge| differing | (bits[edge] ^ first[edge]))
    };
    // Many at once, without stopping at the first that differs.
    let together = glyphs.chunks(32).take_while(|some| some.iter().fold(0, |all, glyph| all | differing(glyph)) == 0);
    let same = together.map(<[T]>::len).sum::<usize>();
    same + glyphs[same..].iter().take_while(|glyph| differing(glyph) == 0).count()
}

/// Glyph sprites, of which a frame has thousands, and quads, almost all of
/// them where they were: comparing those a field at a time costs more than
/// anything else in telling two scenes apart.
///
/// # Safety
///
/// Every byte of a value is initialized: the type is `repr(C)` and as large as
/// its fields together, which leaves no room for padding.
unsafe trait WithoutPadding: Copy {}

const _: () = {
    // Every field is made of 32-bit integers, floats and `repr(C)` enums.
    assert!(size_of::<AtlasTile>() == 32);
    assert!(size_of::<SpriteEffect>() == 64);
    assert!(size_of::<MonochromeSprite>() == 184 && align_of::<MonochromeSprite>() == 4);
    assert!(size_of::<SubpixelSprite>() == 184 && align_of::<SubpixelSprite>() == 4);
    assert!(size_of::<Background>() == 72);
    assert!(size_of::<Quad>() == 168 && align_of::<Quad>() == 4);
};

// SAFETY: its fields take 8 (order, pad), 32 (tile), 16 (bounds), 16 (mask),
// 16 (color), 64 (effect), 24 (transformation) and 8 (clips) bytes, which are
// the 184 it has.
unsafe impl WithoutPadding for MonochromeSprite {}
// SAFETY: as for `MonochromeSprite`, whose fields it has.
unsafe impl WithoutPadding for SubpixelSprite {}
// SAFETY: its fields take 8 (order, border style), 16 (bounds), 16 (mask), 72
// (background: 8 of tags, 16 and 4 of color and angle, two stops of 20, and a
// `pad` of 4), 16 (border color), 16 (radii), 16 (widths) and 8 (clip and its
// padding) bytes, which are the 168 it has.
unsafe impl WithoutPadding for Quad {}

fn same_item<T: WithoutPadding + PartialEq>(old: &T, new: &T) -> bool {
    same_bits(std::slice::from_ref(old), std::slice::from_ref(new)) || old == new
}

fn words_of<T: WithoutPadding>(items: &[T]) -> &[u32] {
    const { assert!(align_of::<T>() == align_of::<u32>() && size_of::<T>().is_multiple_of(4)) };
    // SAFETY: the slice covers exactly the memory of `items`, borrowed for as
    // long, which is aligned as a `u32` is and whose size is a multiple of
    // one's, as asserted above. All of it is initialized by the contract of
    // `WithoutPadding`, and any 32 bits are a `u32`.
    unsafe { std::slice::from_raw_parts(items.as_ptr().cast(), size_of_val(items) / 4) }
}

/// Whether `old` and `new`, as many of each, are the same bits.
fn same_bits<T: WithoutPadding>(old: &[T], new: &[T]) -> bool {
    // Without stopping at the first difference, which lets the compiler take
    // many words at once.
    let words = words_of(old).iter().zip(words_of(new));
    words.fold(0, |differing, (old, new)| differing | (old ^ new)) == 0
}

/// How many items `old` and `new` both start with, and how many of the rest
/// both end with, bit for bit and not `clipped` differently, or because both
/// of a pair `loops`. Items that are equal and yet not the same bits do not
/// count.
fn common_bits<T: WithoutPadding>(
    old: &[T],
    new: &[T],
    clipped: impl Fn(&T) -> bool,
    loops: impl Fn(&T) -> bool,
) -> (usize, usize) {
    // How many of `count` items are the same before the first that is not,
    // where `at` gives those of both sides from one to another.
    fn common<'a, T: WithoutPadding + 'a>(
        count: usize,
        clipped: impl Fn(&T) -> bool,
        loops: impl Fn(&T) -> bool,
        at: impl Fn(std::ops::Range<usize>) -> (&'a [T], &'a [T]),
    ) -> usize {
        const TOGETHER: usize = 32;
        let mut same = 0;
        while same < count {
            let next = (same + TOGETHER).min(count);
            let (old, new) = at(same..next);
            // One that loops only holds up the items around it.
            if !same_bits(old, new) || new.iter().any(&clipped) {
                let differs = |&index: &usize| {
                    let (old, new) = at(index..index + 1);
                    (!same_bits(old, new) || new.iter().any(&clipped)) && !(old.iter().all(&loops) && new.iter().all(&loops))
                };
                if let Some(index) = (same..next).find(differs) {
                    return index;
                }
            }
            same = next;
        }
        count
    }
    let start = common(old.len().min(new.len()), &clipped, &loops, |range| (&old[range.clone()], &new[range]));
    let (old, new) = (&old[start..], &new[start..]);
    let end = common(old.len().min(new.len()), &clipped, &loops, |range| {
        (&old[old.len() - range.end..old.len() - range.start], &new[new.len() - range.end..new.len() - range.start])
    });
    (start, end)
}

/// Adds what `glyphs` has from `start` on to `lines`, as part of the last one
/// if it goes on there under the same mask.
fn extend_glyph_lines<T>(
    lines: &mut Vec<Range<usize>>,
    glyphs: &[T],
    start: usize,
    mask: impl Fn(&T) -> &ContentMask<ScaledPixels>,
) {
    let Some(first) = glyphs.get(start) else { return };
    debug_assert!(glyphs[start..].iter().all(|glyph| mask(glyph) == mask(first)), "a line is under one mask");
    match lines.last_mut() {
        Some(last) if last.end == start && mask(&glyphs[last.start]) == mask(first) => last.end = glyphs.len(),
        _ => lines.push(start..glyphs.len()),
    }
}

struct LoopDamage {
    viewport: Size<DevicePixels>,
    rects: smallvec::SmallVec<[Bounds<DevicePixels>; 2]>,
}

/// Past this many rectangles, [`Scene::time_animation_damage`] draws the one
/// bounding them all: every rectangle repeats the frame's draw calls.
const MAX_DAMAGE_RECTS: usize = 8;
/// Rectangles nearer than this, in device pixels, are drawn as one, so a line
/// of shimmering glyphs is one rectangle rather than one per glyph.
const DAMAGE_MERGE_GAP: i32 = 16;
/// How many pixels that did not change two rectangles may take in to be drawn
/// as one. A line across the window stays apart from a column it touches.
const MAX_FILLED_BY_UNION: i64 = if cfg!(test) { 2000 } else { 256 * 512 };
/// Damage over more than one part in this many of the viewport draws the
/// whole frame: the copy of the rest is no longer the cheaper half.
const MAX_DAMAGE_SHARE_DENOMINATOR: i64 = 2;

/// A device-pixel rectangle of [`Scene::time_animation_damage`], half-open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DamageRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

impl DamageRect {
    fn from_scaled(bounds: &Bounds<ScaledPixels>) -> Self {
        // A pixel of slack on each side covers antialiasing that a
        // primitive's coverage spreads past its bounds.
        Self {
            left: bounds.left().0.floor() as i32 - 1,
            top: bounds.top().0.floor() as i32 - 1,
            right: bounds.right().0.ceil() as i32 + 1,
            bottom: bounds.bottom().0.ceil() as i32 + 1,
        }
    }

    /// What of `bounds` its content mask lets onto the viewport, if any.
    fn covering(
        bounds: &Bounds<ScaledPixels>,
        mask: &ContentMask<ScaledPixels>,
        viewport: Size<DevicePixels>,
    ) -> Option<Self> {
        let rect = Self::from_scaled(&bounds.intersect(&mask.bounds)).clamped_to(viewport);
        (rect.left < rect.right && rect.top < rect.bottom).then_some(rect)
    }

    fn clamped_to(&self, viewport: Size<DevicePixels>) -> Self {
        Self {
            left: self.left.max(0),
            top: self.top.max(0),
            right: self.right.min(viewport.width.0),
            bottom: self.bottom.min(viewport.height.0),
        }
    }

    fn intersects(&self, other: &Self) -> bool {
        self.left < other.right
            && other.left < self.right
            && self.top < other.bottom
            && other.top < self.bottom
    }

    fn near(&self, other: &Self) -> bool {
        self.left - DAMAGE_MERGE_GAP < other.right
            && other.left - DAMAGE_MERGE_GAP < self.right
            && self.top - DAMAGE_MERGE_GAP < other.bottom
            && other.top - DAMAGE_MERGE_GAP < self.bottom
    }

    fn union(&self, other: &Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    fn overlap(&self, other: &Self) -> Option<Self> {
        self.intersects(other).then(|| Self {
            left: self.left.max(other.left),
            top: self.top.max(other.top),
            right: self.right.min(other.right),
            bottom: self.bottom.min(other.bottom),
        })
    }

    /// This rectangle in three: what of it is beside `shared`, a part of it,
    /// to either side, and the band between those, of its full thickness.
    fn split_beside(&self, shared: &Self) -> [([Self; 2], Self); 2] {
        let columns = Self { left: shared.left, right: shared.right, ..*self };
        let rows = Self { top: shared.top, bottom: shared.bottom, ..*self };
        [
            ([Self { right: shared.left, ..*self }, Self { left: shared.right, ..*self }], columns),
            ([Self { bottom: shared.top, ..*self }, Self { top: shared.bottom, ..*self }], rows),
        ]
    }

    fn area(&self) -> i64 {
        (self.right - self.left) as i64 * (self.bottom - self.top) as i64
    }

    fn to_bounds(&self) -> Bounds<DevicePixels> {
        Bounds {
            origin: point(DevicePixels(self.left), DevicePixels(self.top)),
            size: Size {
                width: DevicePixels(self.right - self.left),
                height: DevicePixels(self.bottom - self.top),
            },
        }
    }

    /// Each scissor repeats every batch. Five lines of changing glyphs
    /// can therefore cost more to encode than a whole frame. Spend at most
    /// another sixteenth of the viewport filling gaps, never more than the
    /// current damage, and never turn a partial frame into a full one.
    fn coalesce(rects: &mut Vec<Self>, viewport_area: i64, blurs: &[Self]) {
        if rects.len() < 3 {
            return;
        }
        let area: i64 = rects.iter().map(Self::area).sum();
        let mut budget = area.min(viewport_area / 16)
            .min(viewport_area / MAX_DAMAGE_SHARE_DENOMINATOR - area);
        while budget > 0 && rects.len() > 1 {
            let mut best: Option<(i64, usize, usize, Self)> = None;
            for (index, first) in rects.iter().enumerate() {
                for (other, second) in rects.iter().enumerate().skip(index + 1) {
                    let union = first.union(second);
                    let cost = union.area() - first.area() - second.area();
                    if cost > budget || best.is_some_and(|(least, ..)| cost >= least) {
                        continue;
                    }
                    // Keep the disjoint-scissor invariant and never expose
                    // a sliver of a blur outside its complete sampling area.
                    if rects.iter().enumerate().any(|(position, rect)| {
                        position != index && position != other && union.intersects(rect)
                    }) || blurs.iter().any(|blur| union.intersects(blur)
                        && !first.intersects(blur) && !second.intersects(blur)) {
                        continue;
                    }
                    best = Some((cost, index, other, union));
                }
            }
            let Some((cost, index, other, union)) = best else { break };
            rects[index] = union;
            rects.swap_remove(other);
            budget -= cost;
        }
    }

    /// Folds `rects` into at most [`MAX_DAMAGE_RECTS`] that do not overlap.
    /// Those near each other become one, unless that would take in more than
    /// [`MAX_FILLED_BY_UNION`]: then what of the smaller is beside the larger
    /// stays apart, as the ends of a line across a column do.
    fn merge(rects: Vec<Self>) -> Vec<Self> {
        let mut merged: Vec<Self> = Vec::with_capacity(rects.len().min(MAX_DAMAGE_RECTS + 1));
        let mut cuts = 0;
        for rect in rects {
            Self::fold(rect, &mut merged, &mut cuts);
        }
        while merged.len() > MAX_DAMAGE_RECTS && merged.len() <= 3 * MAX_DAMAGE_RECTS {
            let pairs = (0..merged.len()).flat_map(|index| (index + 1..merged.len()).map(move |other| (index, other)));
            let filled = |&(index, other): &(usize, usize)| {
                merged[index].union(&merged[other]).area() - merged[index].area() - merged[other].area()
            };
            let Some((index, other)) = pairs.min_by_key(filled) else { break };
            let second = merged.swap_remove(other);
            let first = merged.swap_remove(index);
            Self::fold(first.union(&second), &mut merged, &mut cuts);
        }
        if merged.len() > MAX_DAMAGE_RECTS
            && let Some(bounding) = merged.iter().copied().reduce(|bounding, rect| bounding.union(&rect))
        {
            merged.clear();
            merged.push(bounding);
        }
        merged
    }

    /// Adds `rect` to `merged`, for [`Self::merge`].
    fn fold(rect: Self, merged: &mut Vec<Self>, cuts: &mut usize) {
        // A union can undo a cut, so there is an end to them.
        const MAX_CUTS: usize = 64;
        let mut left: smallvec::SmallVec<[Self; 8]> = smallvec::smallvec![rect];
        while let Some(mut rect) = left.pop() {
            // A union can reach rectangles neither half was near, so keep
            // folding until it stands alone.
            let mut from = 0;
            while let Some(index) = (from..merged.len()).find(|&index| merged[index].near(&rect)) {
                let other = merged[index];
                let overlap = rect.overlap(&other);
                let filled = |one: &Self, other: &Self| {
                    let shared = one.overlap(other).map_or(0, |shared| shared.area());
                    one.union(other).area() - one.area() - other.area() + shared
                };
                if filled(&rect, &other) <= MAX_FILLED_BY_UNION || overlap.is_some() && *cuts == MAX_CUTS {
                    rect = rect.union(&other);
                } else if let Some(overlap) = overlap {
                    *cuts += 1;
                    let (small, large) = if rect.area() <= other.area() { (rect, other) } else { (other, rect) };
                    let [columns, rows] = small.split_beside(&overlap);
                    let split = if filled(&columns.1, &large) <= filled(&rows.1, &large) { columns } else { rows };
                    left.extend(split.0.into_iter().filter(|end| end.left < end.right && end.top < end.bottom));
                    rect = large.union(&split.1);
                } else {
                    from = index + 1;
                    continue;
                }
                merged.swap_remove(index);
                from = 0;
            }
            merged.push(rect);
        }
    }
}

static OPAQUE_QUAD_PARTITIONING_DISABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Routes every quad through the blended back-to-front pass, leaving the
/// opaque front-to-back depth prepass empty. Renderers whose instance
/// transport cannot express the quad index indirection (the WebGL2 texture
/// path) call this at startup; with the depth buffer cleared to zero and a
/// strict greater-than test, the blended-only walk paints in painter's order
/// and renders identically to the partitioned scheme.
pub fn disable_opaque_quad_partitioning() {
    OPAQUE_QUAD_PARTITIONING_DISABLED.store(true, std::sync::atomic::Ordering::Relaxed);
}

fn opaque_quad_partitioning_enabled() -> bool {
    !OPAQUE_QUAD_PARTITIONING_DISABLED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::px;
    use crate::util::{MIN_RETAINED_CAPACITY, SHRINK_AFTER_FRAMES};

    /// `quad_depth` is mirrored in every backend's shader by hand, and upstream
    /// spaces it differently. A sync that takes an upstream shader while
    /// keeping this file compiles clean and gives viewport-collapsed batches
    /// depths hundreds of times larger than the quads: text drawn before an
    /// opaque quad then passes the GREATER test over it.
    #[test]
    fn quad_depth_step_matches_every_shader() {
        let step = format!("1.0 / {}.0", MAX_DEPTH_PARTITIONED_QUADS + 1);
        assert_eq!(step, "1.0 / 65535.0");
        for (name, source) in [
            ("metal", include_str!("../../gpui_renderer_metal/src/shaders.metal")),
            ("hlsl", include_str!("../../gpui_renderer_d3d11/src/shaders.hlsl")),
            ("wgsl", include_str!("../../gpui_renderer_wgpu/src/shaders.wgsl")),
        ] {
            // The definition, not a forward declaration: any occurrence whose
            // next few hundred characters carry the step.
            let defined_with_step = source.match_indices("quad_depth(").any(|(index, _)| {
                source[index..(index + 400).min(source.len())].contains(&step)
            });
            assert!(
                defined_with_step,
                "the {name} shader's quad_depth must step by {step}, as scene.rs does"
            );
        }
    }

    fn paint_frame(scene: &mut Scene, quads: usize) {
        let bounds = Bounds {
            origin: Point::default(),
            size: Size {
                width: ScaledPixels::from(100.),
                height: ScaledPixels::from(100.),
            },
        };
        scene.push_layer(bounds);
        for _ in 0..quads {
            scene.insert_primitive(Quad {
                bounds,
                content_mask: ContentMask { bounds },
                ..Default::default()
            });
        }
        scene.pop_layer();
        scene.finish();
    }

    #[test]
    fn glyph_replay_entries_stay_compact() {
        let mut scene = Scene::default();
        for _ in 0..64 {
            scene.push_layer(unit_bounds());
            for _ in 0..80 {
                scene.insert_monochrome_sprite(shimmering_glyph(0));
            }
            scene.pop_layer();
        }
        let bytes = std::mem::size_of_val(scene.paint_operations.as_slice());
        println!("{} operations use {bytes} bytes", scene.len());
        assert_eq!(scene.len(), 64 * 82);
        assert!(bytes <= scene.len() * 8);
        assert_eq!(scene.painted_layers.len(), 64);
        assert!(scene.painted_primitives.is_empty());
    }

    #[test]
    fn replay_stops_plain_runs_at_the_range_end_and_at_animated_glyphs() {
        let mut scene = Scene::default();
        let mut replayed = Scene::default();
        for base in [0, 20] {
            scene.clear();
            replayed.clear();
            let sweep = ShimmerAnimation {
                band_start: -40., travel: 1000.,
                period: std::time::Duration::from_secs(1), hold: 0.,
            };
            let animation = scene.push_shimmer_animation(sweep);
            scene.push_layer(unit_bounds());
            for index in 0..7 {
                let mut glyph = shimmering_glyph(if index == 3 { animation } else { 0 });
                glyph.tile.tile_id = crate::TileId(base + index);
                scene.insert_monochrome_sprite(glyph);
            }
            scene.pop_layer();
            scene.finish();
            replayed.insert_primitive(opaque_quad());
            replayed.push_shimmer_animation(sweep);
            replayed.push_layer(unit_bounds());
            replayed.replay(2..7, &scene);
            replayed.pop_layer();
            replayed.finish();
            let glyphs: Vec<_> = replayed.monochrome_sprites.iter()
                .map(|glyph| (glyph.tile.tile_id.0 - base, glyph.order, glyph.effect.animation))
                .collect();
            assert_eq!(glyphs, [(1, 2, 0), (2, 2, 0), (3, 2, 2), (4, 2, 0), (5, 2, 0)]);
            assert!(replayed.has_looping_animations());
        }
        replayed.clear();
        replayed.insert_monochrome_sprite(shimmering_glyph(0));
        replayed.finish();
        assert!(!replayed.has_looping_animations());
    }

    #[test]
    fn one_huge_frame_followed_by_small_ones_releases_its_capacity() {
        let mut scene = Scene::default();
        paint_frame(&mut scene, 10_000);
        scene.clear();
        let high_water = scene.quads.capacity();
        let operations_high_water = scene.paint_operations.capacity();
        assert!(high_water >= 10_000);

        for _ in 0..SHRINK_AFTER_FRAMES - 1 {
            paint_frame(&mut scene, 5);
            scene.clear();
            assert_eq!(scene.quads.capacity(), high_water);
            assert_eq!(scene.paint_operations.capacity(), operations_high_water);
        }
        paint_frame(&mut scene, 5);
        scene.clear();
        assert!(scene.quads.capacity() <= MIN_RETAINED_CAPACITY);
        assert!(scene.paint_operations.capacity() <= MIN_RETAINED_CAPACITY);
        assert!(scene.painted_primitives.capacity() <= MIN_RETAINED_CAPACITY);
        assert!(scene.opaque_quad_indices.capacity() <= MIN_RETAINED_CAPACITY);
    }

    #[test]
    fn a_workload_that_alternates_big_and_small_frames_never_shrinks() {
        let mut scene = Scene::default();
        paint_frame(&mut scene, 10_000);
        scene.clear();
        let high_water = scene.quads.capacity();

        for frame in 0..SHRINK_AFTER_FRAMES * 5 {
            // Over half the high-water capacity, so every recurrence resets
            // the low-use count.
            let quads = if frame % 30 == 0 { 10_000 } else { 5 };
            paint_frame(&mut scene, quads);
            scene.clear();
            assert_eq!(scene.quads.capacity(), high_water);
        }
    }

    #[test]
    fn empty_layers_do_not_make_a_scene_drawable() {
        let mut scene = Scene::default();
        let bounds = Bounds {
            origin: Point::default(),
            size: Size {
                width: ScaledPixels::from(100.),
                height: ScaledPixels::from(100.),
            },
        };

        scene.push_layer(bounds);
        scene.pop_layer();

        assert_ne!(scene.len(), 0);
        assert!(scene.is_empty());
    }

    #[test]
    fn drawable_primitives_make_a_scene_non_empty() {
        let mut scene = Scene::default();
        let bounds = Bounds {
            origin: Point::default(),
            size: Size {
                width: ScaledPixels::from(100.),
                height: ScaledPixels::from(100.),
            },
        };

        scene.insert_primitive(Quad {
            bounds,
            content_mask: ContentMask { bounds },
            ..Default::default()
        });

        assert!(!scene.is_empty());
    }

    /// A 16-bit unorm depth attachment stores `round(z * 65535)`; every quad
    /// the prepass can partition must land on its own value there, and the
    /// cleared buffer's zero must stay reserved.
    #[test]
    fn quad_depths_stay_distinct_in_a_16_bit_depth_attachment() {
        let mut previous = 0u32;
        for quad_id in 0..=MAX_DEPTH_PARTITIONED_QUADS as u32 {
            let quantized = (quad_depth(quad_id) * 65535.0).round() as u32;
            assert!(
                quantized > previous,
                "quad {quad_id} quantizes to {quantized}, not above {previous}"
            );
            previous = quantized;
        }
        assert_eq!(quad_depth(u32::MAX - 1), 1.0);
    }

    #[test]
    fn frames_with_too_many_quads_for_the_depth_mapping_skip_partitioning() {
        let bounds = Bounds {
            origin: Point::default(),
            size: Size {
                width: ScaledPixels::from(100.),
                height: ScaledPixels::from(100.),
            },
        };
        let opaque_quad = || Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: Background::from(Hsla::black()),
            ..Default::default()
        };

        let mut scene = Scene::default();
        scene.insert_primitive(opaque_quad());
        scene.finish();
        assert_eq!(scene.opaque_quad_indices.len(), 1);

        let mut scene = Scene::default();
        for _ in 0..=MAX_DEPTH_PARTITIONED_QUADS {
            scene.insert_primitive(opaque_quad());
        }
        scene.finish();
        assert!(scene.opaque_quad_indices.is_empty());
        assert_eq!(scene.blended_quad_indices.len(), MAX_DEPTH_PARTITIONED_QUADS + 1);
    }

    #[test]
    fn replay_preserves_scene_emptiness() {
        let mut source = Scene::default();
        let bounds = Bounds {
            origin: Point::default(),
            size: Size {
                width: ScaledPixels::from(100.),
                height: ScaledPixels::from(100.),
            },
        };
        source.push_layer(bounds);
        source.pop_layer();

        let mut replayed = Scene::default();
        replayed.replay(0..source.len(), &source);

        assert!(replayed.is_empty());
    }

    fn unit_bounds() -> Bounds<ScaledPixels> {
        Bounds {
            origin: Point::default(),
            size: Size {
                width: ScaledPixels::from(10.),
                height: ScaledPixels::from(10.),
            },
        }
    }

    fn opaque_quad() -> Quad {
        Quad {
            bounds: unit_bounds(),
            content_mask: ContentMask {
                bounds: unit_bounds(),
            },
            background: Background::from(Hsla::black()),
            ..Default::default()
        }
    }

    fn unit_backdrop_blur() -> BackdropBlur {
        BackdropBlur {
            order: 0,
            blur_radius: ScaledPixels(8.),
            saturation: 1.,
            opacity: 1.,
            bounds: unit_bounds(),
            content_mask: ContentMask {
                bounds: unit_bounds(),
            },
            corner_radii: Corners::default(),
        }
    }

    /// A frosted card: the quad under it, then a layer holding the blur and
    /// the card's own fill.
    fn frosted_card_scene() -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(opaque_quad());
        scene.push_layer(unit_bounds());
        scene.insert_backdrop_blur(unit_backdrop_blur());
        scene.insert_primitive(opaque_quad());
        scene.pop_layer();
        scene
    }

    fn unit_native_view(hitbox_id: HitboxId, x: f32) -> PaintNativeView {
        let bounds = Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: unit_bounds().size,
        };
        PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds,
            content_mask: ContentMask { bounds },
            background: Hsla::default(),
        }
    }

    #[test]
    fn a_native_view_is_erased_between_what_was_painted_before_and_after_it() {
        let mut scene = Scene::default();
        scene.insert_primitive(opaque_quad());
        scene.insert_native_view(unit_native_view(HitboxId::placeholder(), 0.));
        scene.insert_primitive(opaque_quad());
        scene.finish();

        let view_order = scene.native_views[0].order;
        let orders: Vec<_> = scene
            .batches()
            .map(|batch| scene.batch_order(&batch))
            .collect();
        assert_eq!(orders.len(), 2, "one quad batch either side of the view");
        assert!(orders[0] < view_order);
        assert!(orders[1] > view_order);
        // Neither quad gives up the opaque prepass: the view is erased at the
        // depth of the quads painted before it, so the one painted after it,
        // drawn first by the prepass, keeps its pixels.
        assert_eq!(scene.opaque_quad_indices.len(), 2);
        assert!(!scene.is_empty());
    }

    #[test]
    fn a_native_view_in_a_layer_is_covered_by_what_the_layers_paint_after_it() {
        let mut scene = Scene::default();
        scene.push_layer(unit_bounds());
        scene.insert_primitive(opaque_quad());
        scene.push_layer(unit_bounds());
        scene.insert_native_view(unit_native_view(HitboxId::placeholder(), 0.));
        scene.insert_primitive(opaque_quad());
        scene.pop_layer();
        scene.insert_primitive(opaque_quad());
        scene.pop_layer();
        scene.finish();

        let view_order = scene.native_views[0].order;
        let quad_orders: Vec<_> = scene.quads.iter().map(|quad| quad.order).collect();
        assert!(quad_orders[0] < view_order, "painted before the view");
        assert!(quad_orders[1] > view_order, "painted after it in the outer layer");
        assert!(quad_orders[2] > view_order, "painted after it in the inner layer");
    }

    #[test]
    fn a_native_view_painted_twice_is_kept_where_it_was_painted_first() {
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        // The first occurrence is painted over two quads, so it is drawn
        // after the second, which overlaps nothing.
        scene.insert_primitive(opaque_quad());
        scene.insert_primitive(opaque_quad());
        scene.insert_native_view(unit_native_view(first_hitbox, 0.));
        scene.insert_native_view(unit_native_view(second_hitbox, 20.));
        assert!(scene.native_views[0].order > scene.native_views[1].order);
        scene.finish();

        let shown: Vec<_> = scene
            .native_views
            .iter()
            .map(|native_view| native_view.hitbox_id)
            .collect();
        assert_eq!(shown, [first_hitbox]);
    }

    #[test]
    fn replay_keeps_a_native_view_under_what_was_painted_over_it() {
        let mut source = Scene::default();
        source.insert_primitive(opaque_quad());
        source.insert_native_view(unit_native_view(HitboxId::placeholder(), 0.));
        source.insert_primitive(opaque_quad());

        let mut replayed = Scene::default();
        replayed.replay(0..source.len(), &source);
        replayed.finish();

        assert_eq!(replayed.native_views.len(), 1);
        let view_order = replayed.native_views[0].order;
        assert!(replayed.quads[0].order < view_order);
        assert!(replayed.quads[1].order > view_order);
    }

    #[test]
    fn a_backdrop_blur_ends_the_batch_beneath_it() {
        let mut scene = frosted_card_scene();
        scene.finish();

        let blur_order = scene.backdrop_blurs[0].order;
        let orders: Vec<_> = scene
            .batches()
            .map(|batch| scene.batch_order(&batch))
            .collect();
        assert_eq!(orders.len(), 2, "one quad batch either side of the blur");
        assert!(orders[0] < blur_order);
        assert_eq!(orders[1], blur_order);
    }

    #[test]
    fn only_quads_beneath_the_first_backdrop_blur_take_the_opaque_prepass() {
        let mut scene = frosted_card_scene();
        scene.finish();
        let blur_order = scene.backdrop_blurs[0].order;
        let prepassed: Vec<_> = scene
            .opaque_quad_indices
            .iter()
            .map(|&index| scene.quads[index as usize].order)
            .collect();
        assert_eq!(prepassed.len(), 1, "the quad under the frosted card");
        assert!(prepassed[0] < blur_order);
        let blended: Vec<_> = scene
            .blended_quad_indices
            .iter()
            .map(|&index| scene.quads[index as usize].order)
            .collect();
        assert_eq!(
            blended,
            vec![blur_order],
            "the card's own fill paints over the blur, back to front"
        );
    }

    #[test]
    fn replay_keeps_a_backdrop_blur_under_its_card() {
        let mut painted = frosted_card_scene();
        painted.finish();
        let mut replayed = Scene::default();
        replayed.replay(0..painted.len(), &painted);
        replayed.finish();

        assert_eq!(replayed.backdrop_blurs.len(), 1);
        let blur_order = replayed.backdrop_blurs[0].order;
        assert_eq!(replayed.quads[1].order, blur_order);
        assert!(!replayed.is_empty());
    }

    /// What replaying a glyph sprite keeps (its kind, tile and place) and
    /// what it takes from the scene it is replayed into (draw order and
    /// transition), for each glyph sprite among `operations`.
    fn painted_glyphs(
        scene: &Scene,
        operations: Range<usize>,
    ) -> Vec<(bool, u32, ScaledPixels, DrawOrder, u32)> {
        scene.paint_operations[operations]
            .iter()
            .map(|operation| match *operation {
                PaintOperation::MonochromeSprite(index) => {
                    let sprite = &scene.painted_monochrome_sprites[index as usize];
                    (false, sprite.tile.tile_id.0, sprite.bounds.origin.x, sprite.order, sprite.pad)
                }
                PaintOperation::SubpixelSprite(index) => {
                    let sprite = &scene.painted_subpixel_sprites[index as usize];
                    (true, sprite.tile.tile_id.0, sprite.bounds.origin.x, sprite.order, sprite.pad)
                }
                _ => panic!("only glyph sprites are replayed"),
            })
            .collect()
    }

    #[test]
    fn growing_a_full_glyph_buffer_leaves_room_for_lines_without_doubling() {
        let mut scratch = DrawOrderScratch::default();
        let mut sorted = Vec::with_capacity(4096);
        let items: Vec<u32> = (0..4097).rev().collect();
        scratch.sort_sprites_into(&items, &mut sorted, |&tile| (0, 0, tile));
        assert!(sorted.iter().copied().eq(0..4097));
        assert!((4200..5000).contains(&sorted.capacity()));
        let buffer = sorted.as_ptr();
        scratch.sort_sprites_into(&items, &mut sorted, |&tile| (0, 0, tile));
        assert_eq!(sorted.as_ptr(), buffer);
    }

    #[test]
    fn outgoing_draw_buffers_follow_the_rendered_frame() {
        let mut previous = Scene::default();
        let mut next = Scene::default();
        let mut glyph = shimmering_glyph(0);
        glyph.effect = SpriteEffect::default();
        previous.insert_monochrome_sprite(glyph);
        previous.finish();
        previous.subpixel_sprites.reserve(64);
        previous.draw_order_scratch.keys.reserve(1024);
        let buffer = previous.monochrome_sprites.as_ptr();
        for tile in [4, 2, 3] {
            glyph.tile.tile_id = crate::TileId(tile);
            next.insert_monochrome_sprite(glyph);
            next.finish_frame(&mut previous, false, device_viewport(800, 600));
            assert_eq!(next.monochrome_sprites.as_ptr(), buffer);
            assert_eq!(next.monochrome_sprites.len(), 1);
            assert_eq!(next.monochrome_sprites[0].tile.tile_id.0, tile);
            assert!(next.subpixel_sprites.capacity() >= 64);
            assert!(next.draw_order_scratch.keys.capacity() >= 1024);
            assert_eq!(previous.monochrome_sprites.capacity(), 0);
            assert_eq!(previous.subpixel_sprites.capacity(), 0);
            assert_eq!(previous.painted_monochrome_sprites.len(), 1);
            previous.clear();
            std::mem::swap(&mut previous, &mut next);
        }
        previous.last_advanced_at = Some(gpui_scheduler::Instant::now());
        // Comparing the two needs them no more than drawing the next does.
        next.finish_frame(&mut previous, true, device_viewport(800, 600));
        assert_eq!(previous.monochrome_sprites.capacity(), 0);
        assert!(next.monochrome_sprites.is_empty());
        // One glyph went, and nothing took its place.
        assert_eq!(next.rebuilds.len(), 1);
        assert_eq!(next.rebuilds[0].changed.len(), 1);
    }

    /// Text that scrolls is seldom compared, text that changes in places
    /// always, and no scene knows what changed since one before a gap.
    #[test]
    fn scrolling_text_is_compared_one_frame_in_eight() {
        compares_one_scrolled_frame_in_eight(false);
    }

    /// Also under a spinner and while words fade in, whose glyphs are gone
    /// from a scene that was not compared.
    #[test]
    fn scrolling_text_that_animates_is_compared_one_frame_in_eight() {
        compares_one_scrolled_frame_in_eight(true);
    }

    fn compares_one_scrolled_frame_in_eight(animates: bool) {
        let page = |top: f32, last: u32| {
            let mut scene = Scene::default();
            if animates {
                let spinner = turning_sprite(&mut scene, 700);
                scene.insert_monochrome_sprite(spinner);
                let fade = TimeTransition::new(gpui_scheduler::Instant::now(), std::time::Duration::from_secs(1));
                let fade = SceneTransition { transition: fade.opacity(0., 1.), scale_factor: 1., parent: 0 };
                let fade = scene.push_transition(fade).expect("the first transition");
                scene.set_current_transition(fade);
                scene.insert_monochrome_sprite(shimmering_glyph(0));
                scene.set_current_transition(0);
            }
            for index in 0..2048 {
                let mut glyph = shimmering_glyph(0);
                glyph.effect = SpriteEffect::default();
                glyph.tile.tile_id = crate::TileId(if index == 0 { last } else { 7 });
                glyph.bounds = scaled_bounds((index % 100) as f32 * 8., top + (index / 100) as f32 * 27., 8., 10.);
                glyph.content_mask = ContentMask { bounds: scaled_bounds(0., 0., 800., 600.) };
                scene.insert_monochrome_sprite(glyph);
            }
            scene
        };
        let viewport = device_viewport(800, 600);
        let mut damage = Vec::new();
        let mut previous = page(0., 1);
        previous.finish();
        previous.advance_time_animations();
        let mut show = |mut next: Scene| {
            let compared = comparison_is_due(previous.fruitless_comparisons);
            next.finish_frame(&mut previous, true, device_viewport(800, 600));
            next.advance_time_animations();
            let known = next.rebuilt_damage(previous.content_id, previous.last_advanced_at, viewport, &mut damage);
            let shown = (previous.content_id, previous.last_advanced_at);
            previous = next;
            (compared, known, shown)
        };
        // Moving everything now and then does not stop the comparisons.
        for frame in 1..40u32 {
            let (compared, known, _) = show(page((frame / 4) as f32, frame));
            assert!(compared, "frame {frame}");
            assert_eq!(known, !frame.is_multiple_of(4), "frame {frame}");
        }
        let scrolled: Vec<bool> = (0..64).map(|frame| {
            let (compared, known, _) = show(page(20. + frame as f32, 1));
            assert!(!known, "frame {frame}");
            compared
        }).collect();
        assert_eq!(scrolled[..3], [true; 3]);
        assert_eq!(scrolled[3..].iter().filter(|&&compared| compared).count(), 7, "{scrolled:?}");

        let mut before_the_gap = None;
        let whole = (0..).take_while(|&edit| {
            let (_, known, shown) = show(page(90., 100 + edit));
            before_the_gap.get_or_insert(shown);
            !known
        }).count();
        assert!(whole <= 8, "{whole} edits were drawn whole");
        let (content, at) = before_the_gap.unwrap();
        for edit in 0..5 {
            assert!(show(page(90., 200 + edit)).1, "edit {edit}");
        }
        assert!(!previous.rebuilt_damage(content, at, viewport, &mut Vec::new()), "nothing spans the gap");
    }

    /// A reply that scrolls in part of a window redraws that part, and what
    /// is beside it only where it changed.
    #[test]
    fn a_scrolled_column_redraws_the_column() {
        let viewport = device_viewport(800, 600);
        let column = scaled_bounds(200., 50., 300., 500.);
        let everything = ContentMask { bounds: scaled_bounds(0., 0., 800., 600.) };
        let page = |scrolled: f32, unread: u32| {
            let mut scene = Scene::default();
            let mut insert = |tile: u32, bounds: Bounds<ScaledPixels>, content_mask| {
                let mut glyph = shimmering_glyph(0);
                glyph.effect = SpriteEffect::default();
                glyph.tile.tile_id = crate::TileId(tile);
                (glyph.bounds, glyph.content_mask) = (bounds, content_mask);
                scene.insert_monochrome_sprite(glyph);
            };
            for index in 0..500 {
                let (x, y) = ((index % 30) as f32 * 10., (index / 30) as f32 * 20.);
                insert(index % 7, scaled_bounds(200. + x, y - scrolled, 8., 12.), ContentMask { bounds: column });
            }
            insert(unread, scaled_bounds(700., 20., 8., 12.), everything);
            scene.finish();
            scene
        };
        let mut previous = page(0., 1);
        previous.advance_time_animations();
        let mut damage = Vec::new();
        for frame in 1..20u32 {
            let mut next = page(frame as f32 * 3., 1 + frame);
            next.compare_static_quads(&previous, viewport);
            next.advance_time_animations();
            assert!(next.rebuilt_damage(previous.content_id(), previous.last_advanced_at(), viewport, &mut damage));
            damage.sort_by_key(|rect| rect.origin.x);
            assert_eq!(damage.len(), 2, "{damage:?}");
            assert_eq!(damage[0], DamageRect::from_scaled(&column).to_bounds());
            assert_eq!((damage[1].left(), damage[1].top()), (DevicePixels(699), DevicePixels(19)));
            previous = next;
        }
    }

    /// Changes past those told apart are united per mask, and past as many
    /// masks as are told apart with those nearest: none goes missing.
    #[test]
    fn changes_under_many_masks_are_all_redrawn() {
        let viewport = device_viewport(800, 600);
        let page = |hue: f32| {
            let mut scene = Scene::default();
            for index in 0..60 {
                let side = if index % 2 == 0 { 20. } else { 620. };
                let place = scaled_bounds(side + (index % 5) as f32 * 30., 20. + (index / 10) as f32 * 30., 10., 10.);
                let mut quad = opaque_quad();
                (quad.bounds, quad.content_mask) = (place, ContentMask { bounds: place });
                quad.background = crate::hsla(hue, 1., 0.5, 1.).into();
                scene.insert_primitive(quad);
            }
            scene.finish();
            scene.advance_time_animations();
            scene
        };
        let (old, mut new) = (page(0.1), page(0.6));
        new.compare_static_quads(&old, viewport);
        let mut damage = Vec::new();
        assert!(new.rebuilt_damage(old.content_id(), old.last_advanced_at(), viewport, &mut damage));
        for quad in &new.quads {
            let drawn = DamageRect::from_scaled(&quad.bounds).to_bounds();
            assert!(damage.iter().any(|rect| rect.contains(&drawn.origin)
                && rect.right() >= drawn.right() && rect.bottom() >= drawn.bottom()), "{drawn:?}");
        }
        assert!(damage.iter().all(|rect| rect.size.width < DevicePixels(200)), "one rectangle holds both sides: {damage:?}");
    }

    /// What a moving clip cuts out changes in every present, though nothing
    /// it holds moves by itself.
    #[test]
    fn frames_with_a_moving_clip_are_not_compared() {
        let viewport = device_viewport(800, 600);
        let page = |transition: Option<TimeTransition>| {
            let mut scene = Scene::default();
            let mut quad = opaque_quad();
            quad.bounds = scaled_bounds(10., 10., 100., 100.);
            quad.content_mask = ContentMask { bounds: quad.bounds };
            let transition = transition.map_or(0, |transition| {
                scene.push_transition(SceneTransition { transition, scale_factor: 1., parent: 0 }).unwrap()
            });
            scene.rounded_clips.push(RoundedClipNode {
                bounds: quad.bounds,
                corner_radii: Corners::all(ScaledPixels(8.)),
                parent: 0,
                transition,
                base_origin: quad.bounds.origin,
            });
            quad.rounded_clip = 1;
            scene.insert_primitive(quad);
            scene.finish();
            scene.advance_time_animations();
            scene
        };
        let now = gpui_scheduler::Instant::now();
        let fading = TimeTransition::new(now, std::time::Duration::from_secs(9)).opacity(0., 1.);
        for (transition, compared) in [
            (None, true),
            (Some(fading), true),
            (Some(fading.offset(point(px(0.), px(9.)), Point::default())), false),
        ] {
            let mut scene = page(transition);
            scene.compare_static_quads(&page(None), viewport);
            assert_eq!(!scene.rebuilds.is_empty(), compared);
        }
    }

    /// A line is the same as before only while the clip it is under is, copied
    /// or not, whichever other lines it was copied together with, and where it
    /// comes in another order it is told apart as if it had not been copied.
    #[test]
    fn lines_under_changed_clips_or_in_another_order_are_redrawn() {
        let viewport = device_viewport(800, 600);
        // Each line in paint order: which one, how far down, under which clip.
        type Lines = [(usize, f32, u32); 2];
        let page = |radii: [f32; 2], lines: Lines, before: Option<(&Scene, &[Range<usize>; 2])>| {
            let mut scene = Scene::default();
            for (top, radius) in [(10., radii[0]), (300., radii[1])] {
                let bounds = scaled_bounds(10., top, 80., 250.);
                scene.rounded_clips.push(RoundedClipNode {
                    bounds, corner_radii: Corners::all(ScaledPixels(radius)), base_origin: bounds.origin, ..Default::default()
                });
            }
            let mut operations = [0..0, 0..0];
            for (line, top, clip) in lines {
                let bounds = scaled_bounds(10., top, 80., 20.);
                scene.current_rounded_clip = clip;
                scene.push_layer(bounds);
                let start = scene.glyph_watermark();
                if let Some((before, operations)) = before {
                    let shift = top - [10., 300.][line];
                    assert!(scene.replay_glyph_sprites(before, operations[line].clone(), shift));
                } else {
                    let mut glyph = shimmering_glyph(0);
                    glyph.effect = SpriteEffect::default();
                    glyph.tile.tile_id = crate::TileId(line as u32);
                    glyph.bounds = bounds;
                    glyph.content_mask = ContentMask { bounds: scaled_bounds(0., 0., 100., 600.) };
                    scene.insert_monochrome_sprite(glyph);
                }
                operations[line] = scene.glyph_sprites_since(start).expect("only glyphs");
                scene.pop_layer();
            }
            scene.finish();
            scene.advance_time_animations();
            (scene, operations)
        };
        let still = [(0, 10., 1), (1, 300., 2)];
        let (old, operations) = page([4., 4.], still, None);
        for (radii, lines, places) in [
            ([4., 4.], still, vec![]),
            ([4., 9.], still, vec![300]),
            ([9., 4.], still, vec![10]),
            ([9., 9.], still, vec![10, 300]),
            ([4., 4.], [(0, 10., 1), (1, 300., 0)], vec![300]),
            ([4., 4.], [(1, 300., 2), (0, 200., 1)], vec![10, 200]),
        ] {
            for before in [Some((&old, &operations)), None] {
                let mut new = page(radii, lines, before).0;
                new.compare_static_quads(&old, viewport);
                let mut damage = Vec::new();
                assert!(new.rebuilt_damage(old.content_id(), old.last_advanced_at(), viewport, &mut damage));
                for line in [10, 200, 300] {
                    let redrawn = damage.iter().any(|rect| rect.top().0 <= line && rect.bottom().0 >= line + 20);
                    assert!(redrawn || !places.contains(&line), "{radii:?}, {lines:?}: {line} is not in {damage:?}");
                }
                assert_eq!(damage.is_empty(), places.is_empty(), "{radii:?}, {lines:?}: {damage:?}");
            }
        }
    }

    /// Lines too many to look at glyph by glyph are redrawn by their masks,
    /// where they were and where they are, each under its own.
    #[test]
    fn many_lines_that_came_or_went_are_redrawn_by_their_masks() {
        let viewport = device_viewport(800, 600);
        let columns = [scaled_bounds(10., 10., 200., 100.), scaled_bounds(400., 300., 200., 100.)];
        let page = |shown: bool| {
            let mut scene = Scene::default();
            for column in columns.into_iter().filter(|_| shown) {
                let start = scene.glyph_watermark();
                for index in 0..MAX_CHANGED_GLYPHS {
                    let mut glyph = shimmering_glyph(0);
                    glyph.effect = SpriteEffect::default();
                    glyph.bounds = Bounds { size: crate::size(ScaledPixels(4.), ScaledPixels(8.)), ..column };
                    glyph.bounds.origin.x.0 += index as f32;
                    glyph.content_mask = ContentMask { bounds: column };
                    scene.insert_monochrome_sprite(glyph);
                }
                scene.end_glyph_line(start);
            }
            scene.finish();
            scene.advance_time_animations();
            scene
        };
        for (before, after) in [(true, false), (false, true)] {
            let (old, mut new) = (page(before), page(after));
            new.compare_static_quads(&old, viewport);
            let mut damage = Vec::new();
            assert!(new.rebuilt_damage(old.content_id(), old.last_advanced_at(), viewport, &mut damage));
            damage.sort_by_key(|rect| rect.origin.x);
            let redrawn = columns.map(|column| DamageRect::from_scaled(&column).to_bounds());
            assert_eq!(damage, redrawn, "{before} to {after}");
        }
    }

    #[test]
    fn comparisons_put_off_for_ever_still_come_due() {
        let mut previous = Scene::default();
        previous.insert_primitive(opaque_quad());
        previous.finish();
        previous.fruitless_comparisons = u32::MAX - 2;
        let known = (0..10).filter(|_| {
            let mut next = Scene::default();
            next.insert_primitive(opaque_quad());
            next.finish_frame(&mut previous, true, device_viewport(800, 600));
            previous = std::mem::take(&mut next);
            !previous.rebuilds.is_empty()
        }).count();
        assert!(known > 0);
    }

    /// Frames in which something eases in are never compared, which costs
    /// nothing, so the first after them is.
    #[test]
    fn transitions_do_not_put_comparisons_off() {
        let still = || {
            let mut scene = Scene::default();
            scene.insert_primitive(opaque_quad());
            scene
        };
        let easing = || {
            let mut scene = still();
            scene.insert_transitioned_quad(
                opaque_quad(), rolling_in(gpui_scheduler::Instant::now()).transition, 1.);
            scene
        };
        let mut previous = still();
        previous.finish();
        for _ in 0..20 {
            let mut next = easing();
            next.finish_frame(&mut previous, true, device_viewport(800, 600));
            assert!(next.rebuilds.is_empty());
            previous = next;
        }
        for known in [false, true] {
            let mut next = still();
            next.finish_frame(&mut previous, true, device_viewport(800, 600));
            assert_eq!(!next.rebuilds.is_empty(), known);
            previous = next;
        }

        // Nor does one keep them off that began while text scrolled.
        previous.fruitless_comparisons = 9;
        let mut next = easing();
        next.finish_frame(&mut previous, true, device_viewport(800, 600));
        assert_eq!(next.fruitless_comparisons, 0);
    }

    /// While a spinner turns and a caret blinks, a reply that grows by a
    /// glyph redraws that glyph, the spinner's sweep and the caret: the caret
    /// too when nothing changed but whether the system shows it.
    #[test]
    fn a_frame_that_loops_redraws_what_changed_and_what_loops() {
        let viewport = device_viewport(800, 600);
        let everything = ContentMask { bounds: scaled_bounds(0., 0., 800., 600.) };
        let reply = |glyphs: u32, spins: bool| {
            let mut scene = Scene::default();
            for index in 0..glyphs {
                let mut glyph = shimmering_glyph(0);
                glyph.effect = SpriteEffect::default();
                glyph.tile.tile_id = crate::TileId(index % 5);
                glyph.bounds = scaled_bounds(100. + index as f32 * 10., 100., 8., 10.);
                glyph.content_mask = everything;
                scene.insert_monochrome_sprite(glyph);
            }
            if spins {
                let spinner = turning_sprite(&mut scene, 700);
                scene.insert_monochrome_sprite(MonochromeSprite { content_mask: everything, ..spinner });
            }
            let mut caret = caret_quad();
            caret.bounds = scaled_bounds(400., 500., 3., 18.);
            caret.content_mask = everything;
            scene.insert_opacity_cycled_quad(
                caret, OpacityCycle::blink(std::time::Duration::from_secs(1), gpui_scheduler::Instant::now()));
            scene.finish();
            scene
        };
        // Damage reaches a pixel further on every side.
        let device = |left: i32, top: i32, width: i32, height: i32| Bounds::new(
            point(DevicePixels(left - 1), DevicePixels(top - 1)),
            crate::size(DevicePixels(width + 2), DevicePixels(height + 2)),
        );
        let caret = device(400, 500, 3, 18);
        // The square a turning icon of 20 by 20 at (100, 200) stays inside.
        let sweep = device(95, 195, 30, 30);
        let mut damage = Vec::new();
        let mut redrawn = |old: &Scene, scene: &Scene| {
            assert!(scene.rebuilt_damage(old.content_id(), old.last_advanced_at(), viewport, &mut damage));
            damage.sort_by_key(|rect| rect.origin.y);
            damage.clone()
        };

        let mut old = reply(20, true);
        old.advance_time_animations();
        let mut scene = reply(21, true);
        scene.compare_static_quads(&old, viewport);
        assert_eq!(redrawn(&old, &scene), [device(300, 100, 8, 10), sweep, caret]);
        scene.advance_time_animations();
        let mut settled = reply(21, false);
        settled.compare_static_quads(&scene, viewport);
        assert_eq!(redrawn(&scene, &settled), [sweep, caret], "where the spinner was");

        for (was_lifted, is_lifted) in [(true, false), (false, true), (true, true)] {
            let mut old = reply(21, false);
            old.advance_time_animations();
            assert!(!was_lifted || old.lift_stepped_quads());
            let mut scene = reply(21, false);
            scene.compare_static_quads(&old, viewport);
            scene.advance_time_animations();
            assert!(!is_lifted || scene.lift_stepped_quads());
            assert_eq!(redrawn(&old, &scene), [caret], "lifted: {was_lifted}, then {is_lifted}");
        }
    }

    /// Replaying a line copies its sprites a run of consecutive indices at a
    /// time. A line whose monochrome and subpixel glyphs interleave, replayed
    /// into a scene whose sprite vectors already hold other glyphs, still
    /// comes back glyph for glyph in paint order, each taking the replaying
    /// layer's draw order and transition.
    #[test]
    fn replayed_glyph_sprites_come_back_in_paint_order() {
        let monochrome = |tile: u32, x: f32| {
            let mut sprite = shimmering_glyph(0);
            sprite.effect = SpriteEffect::default();
            sprite.tile.tile_id = crate::TileId(tile);
            sprite.bounds.origin.x = ScaledPixels::from(x);
            sprite.bounds.size.width = ScaledPixels::from(1.);
            sprite
        };
        let subpixel = |tile: u32, x: f32| {
            let sprite = monochrome(tile, x);
            SubpixelSprite {
                rounded_clip: 0,
                clip_padding: 0,
                order: 0,
                pad: 0,
                bounds: sprite.bounds,
                content_mask: sprite.content_mask,
                color: sprite.color,
                effect: sprite.effect,
                tile: sprite.tile,
                transformation: sprite.transformation,
            }
        };

        let mut source = Scene::default();
        source.insert_monochrome_sprite(monochrome(90, 9.));
        let mut lines = Vec::new();
        for line in [
            &[(false, 1), (false, 2), (true, 3), (true, 4), (false, 5)][..],
            &[(true, 6), (false, 7), (false, 8)][..],
        ] {
            source.push_layer(unit_bounds());
            let start = source.glyph_watermark();
            for &(is_subpixel, tile) in line {
                if is_subpixel {
                    source.insert_subpixel_sprite(subpixel(tile, tile as f32));
                } else {
                    source.insert_monochrome_sprite(monochrome(tile, tile as f32));
                }
            }
            let Some(operations) = source.glyph_sprites_since(start) else {
                panic!("a line of glyphs paints only glyph sprites");
            };
            lines.push(operations);
            source.pop_layer();
        }

        let started_at = gpui_scheduler::Instant::now();
        let mut replayed = Scene::default();
        replayed.insert_subpixel_sprite(subpixel(91, 9.));
        replayed.insert_monochrome_sprite(monochrome(92, 9.));
        let Some(transition) = replayed.push_transition(rolling_in(started_at)) else {
            panic!("a first transition always fits");
        };
        replayed.set_current_transition(transition);
        // In reverse, so neither line lands at the indices it came from.
        for operations in lines.iter().rev() {
            replayed.push_layer(unit_bounds());
            let order = *replayed.layer_stack.last().unwrap_or(&0);
            let start = replayed.glyph_watermark();
            assert!(replayed.replay_glyph_sprites(&source, operations.clone(), 0.));
            let Some(replayed_operations) = replayed.glyph_sprites_since(start) else {
                panic!("replaying paints only glyph sprites");
            };
            let expected: Vec<_> = painted_glyphs(&source, operations.clone())
                .into_iter()
                .map(|(is_subpixel, tile, x, _, _)| (is_subpixel, tile, x, order, transition))
                .collect();
            assert_eq!(painted_glyphs(&replayed, replayed_operations), expected);
            replayed.pop_layer();
        }
        assert_eq!(replayed.painted_monochrome_sprites.len(), 1 + 5);
        assert_eq!(replayed.painted_subpixel_sprites.len(), 1 + 3);
    }

    fn shimmering_glyph(animation: u32) -> MonochromeSprite {
        MonochromeSprite {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            pad: 0,
            bounds: unit_bounds(),
            content_mask: ContentMask {
                bounds: unit_bounds(),
            },
            color: crate::white(),
            effect: SpriteEffect {
                kind: SpriteEffect::SHIMMER_KIND,
                animation,
                ..SpriteEffect::default()
            },
            tile: AtlasTile {
                texture_id: crate::AtlasTextureId {
                    index: 0,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: crate::TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            },
            transformation: TransformationMatrix::unit(),
        }
    }

    const REBUILT_WIDTH: usize = 160;
    const REBUILT_HEIGHT: usize = 96;

    fn rebuilt_rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            Size { width: ScaledPixels(width), height: ScaledPixels(height) },
        )
    }

    /// Something a window shows, which a random change edits.
    #[derive(Clone, Debug)]
    enum Shown {
        /// A line of text, one layer, some of its glyphs subpixel ones.
        Line { x: f32, y: f32, glyphs: Vec<u32>, hue: f32, underlined: bool, shimmers: bool, fading: usize },
        Card { bounds: Bounds<ScaledPixels>, hue: f32, shadow: Option<bool>, motion: Option<Motion>, enters: Option<Entry>, clip: Option<f32> },
        Spinner { bounds: Bounds<ScaledPixels>, stretched: bool },
        Image { bounds: Bounds<ScaledPixels>, tile: u32 },
        Shape(PaintedPath),
        Frost(Bounds<ScaledPixels>),
        /// What the damage of a rebuild is not worked out for.
        Unbounded,
    }

    /// How a card comes in, once.
    #[derive(Clone, Copy, Debug)]
    enum Entry {
        Fades,
        /// Nothing bounds what this redraws.
        Slides,
    }

    fn random_entry(rng: &mut impl rand::Rng) -> Option<Entry> {
        match rng.random_range(0..40) {
            0 => Some(Entry::Slides),
            1..=4 => Some(Entry::Fades),
            _ => None,
        }
    }

    /// How a card moves for as long as it is shown.
    #[derive(Clone, Copy, Debug)]
    enum Motion {
        /// As a caret does, which the system can show in its own layer.
        Blinks,
        Bounces { x: f32, y: f32 },
    }

    fn random_motion(rng: &mut impl rand::Rng) -> Option<Motion> {
        match rng.random_range(0..6) {
            0 => Some(Motion::Blinks),
            1 => Some(Motion::Bounces { x: rng.random_range(-9..9) as f32, y: rng.random_range(-9..9) as f32 }),
            _ => None,
        }
    }

    fn random_shown(rng: &mut impl rand::Rng) -> Shown {
        let x = rng.random_range(0..500) as f32 / 4.;
        let y = rng.random_range(0..320) as f32 / 4.;
        let size = |rng: &mut dyn rand::RngCore, most: u32| {
            use rand::Rng;
            rng.random_range(3..most) as f32
        };
        match rng.random_range(0..13) {
            0..=5 => Shown::Line {
                x,
                y,
                glyphs: (0..rng.random_range(1..14)).map(|_| rng.random_range(0..5)).collect(),
                hue: 0.2,
                underlined: rng.random_bool(0.3),
                shimmers: rng.random_bool(0.1),
                fading: if rng.random_bool(0.2) { rng.random_range(1..4) } else { 0 },
            },
            6..=8 => Shown::Card {
                bounds: rebuilt_rect(x, y, size(rng, 60), size(rng, 30)),
                hue: 0.4,
                shadow: rng.random_bool(0.4).then(|| rng.random_bool(0.5)),
                motion: random_motion(rng),
                enters: random_entry(rng),
                clip: rng.random_bool(0.3).then(|| rng.random_range(1..8) as f32),
            },
            9 => Shown::Image {
                bounds: rebuilt_rect(x, y, size(rng, 20), size(rng, 20)),
                tile: rng.random_range(0..3),
            },
            10 => {
                let mut path = crate::PathBuilder::fill();
                path.move_to(point(px(x), px(y)));
                path.line_to(point(px(x + 12.), px(y + 3.)));
                path.line_to(point(px(x + 4.), px(y + 11.)));
                path.close();
                let mask = Bounds::new(point(px(0.), px(0.)), crate::size(px(160.), px(96.)));
                Shown::Shape(PaintedPath::new(
                    path.build().expect("a triangle"),
                    1.,
                    ContentMask { bounds: mask },
                    crate::blue().into(),
                ))
            }
            11 => Shown::Spinner { bounds: rebuilt_rect(x, y, size(rng, 12), size(rng, 12)), stretched: rng.random_bool(0.3) },
            _ => Shown::Frost(rebuilt_rect(x, y, size(rng, 24), size(rng, 16))),
        }
    }

    fn change_shown(shown: &mut Vec<Shown>, rng: &mut impl rand::Rng) {
        let index = rng.random_range(0..shown.len());
        match rng.random_range(0..20) {
            0 => {
                shown.remove(index);
                shown.push(random_shown(rng));
            }
            1 => {
                let one = random_shown(rng);
                shown.insert(index, one);
            }
            2 => {
                let other = rng.random_range(0..shown.len());
                shown.swap(index, other);
            }
            3 if rng.random_bool(0.3) => shown.push(Shown::Unbounded),
            _ => match &mut shown[index] {
                Shown::Line { x, y, glyphs, hue, underlined, shimmers, fading } => match rng.random_range(0..12) {
                    // Typed, erased, or streamed onto the end.
                    0..=3 => {
                        let at = rng.random_range(0..=glyphs.len());
                        glyphs.insert(at, rng.random_range(0..5));
                    }
                    4 if glyphs.len() > 1 => {
                        glyphs.remove(rng.random_range(0..glyphs.len()));
                    }
                    5 => *hue = rng.random_range(0..4) as f32 / 4.,
                    6 => *underlined = !*underlined,
                    7 => *shimmers = !*shimmers,
                    8 => *fading = if rng.random_bool(0.2) { rng.random_range(1..4) } else { 0 },
                    9..=10 => *y = (*y + rng.random_range(-6..6) as f32).clamp(4., 80.),
                    _ => *x += 0.25,
                },
                Shown::Card { bounds, hue, shadow, motion, enters, clip } => match rng.random_range(0..6) {
                    0 => *hue = rng.random_range(0..4) as f32 / 4.,
                    1 => bounds.origin.y.0 += rng.random_range(-6..6) as f32 / 2.,
                    2 => *motion = random_motion(rng),
                    3 => *enters = random_entry(rng),
                    4 => *clip = rng.random_bool(0.5).then(|| rng.random_range(1..8) as f32),
                    _ => *shadow = rng.random_bool(0.5).then(|| rng.random_bool(0.5)),
                },
                Shown::Spinner { bounds, .. } => bounds.origin.x.0 += rng.random_range(-6..6) as f32 / 2.,
                Shown::Image { tile, .. } => *tile = (*tile + 1) % 3,
                Shown::Frost(bounds) => bounds.origin.y.0 += rng.random_range(-6..6) as f32 / 2.,
                Shown::Shape(_) => {}
                Shown::Unbounded => {
                    shown.remove(index);
                }
            },
        }
        if shown.is_empty() {
            shown.push(random_shown(rng));
        }
    }

    /// Leaves nothing that animates but what blinks, which is then lifted.
    fn only_blink(shown: &mut Vec<Shown>) {
        shown.retain(|one| !matches!(one, Shown::Spinner { .. }));
        for one in shown {
            match one {
                Shown::Line { shimmers, fading, .. } => (*shimmers, *fading) = (false, 0),
                Shown::Card { motion, enters, .. } => {
                    *enters = None;
                    *motion = motion.filter(|motion| matches!(motion, Motion::Blinks));
                }
                _ => {}
            }
        }
    }

    /// The paint operations of the lines a scene shows that another can copy
    /// the glyphs of.
    type PaintedLines = Vec<(Shown, Range<usize>)>;

    /// Lines are cut off at the top or the bottom part of the window, as if
    /// each scrolled by itself.
    fn line_mask(y: f32) -> Bounds<ScaledPixels> {
        if y < 40. { rebuilt_rect(4., 4., 150., 36.) } else { rebuilt_rect(4., 40., 150., 48.) }
    }

    fn scene_of(shown: &[Shown]) -> Scene {
        scene_after(shown, None).0
    }

    /// A scene that shows `shown`, with the glyphs of a line copied from the
    /// scene before where that has them, as a window does.
    fn scene_after(shown: &[Shown], before: Option<(&Scene, PaintedLines)>) -> (Scene, PaintedLines) {
        let (before, mut to_copy) = before.unzip();
        let to_copy = to_copy.get_or_insert_default();
        let mut painted = PaintedLines::new();
        let mut scene = Scene::default();
        if let Some(before) = before {
            scene.number_clips_as(before);
        }
        // What is clipped draws nothing past here.
        let mask = ContentMask { bounds: rebuilt_rect(4., 4., 150., 88.) };
        let color = |hue| crate::hsla(hue, 1., 0.5, 0.8);
        let fade = TimeTransition::new(gpui_scheduler::Instant::now(), std::time::Duration::from_secs(1)).opacity(0., 1.);
        for one in shown {
            match one {
                Shown::Line { x, y, glyphs, hue, underlined, shimmers, fading } => {
                    let shimmer = shimmers.then(|| scene.push_shimmer_animation(ShimmerAnimation {
                        period: std::time::Duration::from_secs(1),
                        hold: 0.,
                        band_start: 0.,
                        travel: 100.,
                    }));
                    let width = glyphs.len() as f32 * 5.5;
                    let line = line_mask(*y);
                    scene.push_layer(rebuilt_rect(*x, *y, width, 9.));
                    let plain = !*underlined && !*shimmers && *fading == 0;
                    let whole = |y: f32| y >= line.top().0 && y + 8. <= line.bottom().0;
                    let copied = to_copy.iter().position(|(one, _)| match one {
                        Shown::Line { x: old_x, y: old_y, glyphs: old, hue: old_hue, .. } => {
                            plain && (x, glyphs, hue) == (old_x, old, old_hue)
                                && (y == old_y || line == line_mask(*old_y) && whole(*y) && whole(*old_y))
                        }
                        _ => false,
                    });
                    let start = scene.glyph_watermark();
                    if let (Some(index), Some(before)) = (copied, before) {
                        let (one, operations) = to_copy.swap_remove(index);
                        let Shown::Line { y: old_y, .. } = one else { unreachable!() };
                        assert!(scene.replay_glyph_sprites(before, operations, y - old_y));
                        painted.push((Shown::Line { x: *x, y: *y, glyphs: glyphs.clone(), hue: *hue, underlined: false, shimmers: false, fading: 0 },
                            scene.glyph_sprites_since(start).expect("only glyphs")));
                        scene.end_glyph_line(start);
                        scene.pop_layer();
                        continue;
                    }
                    // The last ones arrived later, each on its own.
                    for (index, &tile) in glyphs.iter().enumerate() {
                        if index + fading >= glyphs.len() {
                            let fade = SceneTransition { transition: fade, scale_factor: 1., parent: 0 };
                            let fade = scene.push_transition(fade).expect("few transitions");
                            scene.set_current_transition(fade);
                        }
                        let mut glyph = shimmering_glyph(0);
                        glyph.effect = SpriteEffect { animation: shimmer.unwrap_or(0), ..SpriteEffect::default() };
                        glyph.tile.tile_id = crate::TileId(tile);
                        glyph.bounds = rebuilt_rect(x + index as f32 * 5.5, *y, 6., 8.);
                        glyph.content_mask = ContentMask { bounds: line };
                        glyph.color = color(*hue);
                        if tile == 4 {
                            scene.insert_subpixel_sprite(SubpixelSprite {
                                order: 0,
                                pad: 0,
                                tile: glyph.tile,
                                bounds: glyph.bounds,
                                content_mask: glyph.content_mask,
                                color: glyph.color,
                                effect: glyph.effect,
                                transformation: glyph.transformation,
                                rounded_clip: 0,
                                clip_padding: 0,
                            });
                        } else {
                            scene.insert_monochrome_sprite(glyph);
                        }
                    }
                    // Not every glyph comes from a line that says so.
                    if glyphs.len() % 4 != 0 {
                        scene.end_glyph_line(start);
                    }
                    if plain {
                        painted.push((one.clone(), scene.glyph_sprites_since(start).expect("only glyphs")));
                    }
                    if *underlined {
                        // Under the last fade, if any.
                        scene.insert_primitive(Underline {
                            order: 0,
                            wave_thickness: ScaledPixels(1.),
                            bounds: rebuilt_rect(*x, y + 8., width, 1.),
                            content_mask: mask,
                            color: color(*hue),
                            thickness: ScaledPixels(1.),
                            wavy: false.into(),
                            rounded_clip: 0,
                            clip_padding: 0,
                        });
                    }
                    scene.set_current_transition(0);
                    scene.pop_layer();
                }
                Shown::Spinner { bounds, stretched } => {
                    let mut spinner = turning_sprite(&mut scene, 1000);
                    spinner.bounds = *bounds;
                    spinner.content_mask = mask;
                    if *stretched {
                        spinner.transformation = TransformationMatrix::unit().scale(crate::size(1.1, 0.8));
                    }
                    scene.insert_monochrome_sprite(spinner);
                }
                Shown::Card { bounds, hue, shadow, motion, enters, clip } => {
                    if let Some(radius) = clip {
                        // One inside another, cutting the card's corners.
                        let node = RoundedClipNode {
                            bounds: *bounds,
                            corner_radii: Corners::all(ScaledPixels(*radius)),
                            parent: 0,
                            transition: 0,
                            base_origin: bounds.origin,
                        };
                        let parent = scene.add_rounded_clip(node);
                        scene.current_rounded_clip =
                            scene.add_rounded_clip(RoundedClipNode { corner_radii: Corners::default(), parent, ..node });
                    }
                    if let Some(entry) = enters {
                        let transition = match entry {
                            Entry::Fades => fade,
                            Entry::Slides => fade.offset(point(px(0.), px(10.)), Point::default()),
                        };
                        let entry = SceneTransition { transition, scale_factor: 1., parent: 0 };
                        let entry = scene.push_transition(entry).expect("few transitions");
                        scene.set_current_transition(entry);
                    }
                    if let Some(inset) = *shadow {
                        scene.insert_primitive(Shadow {
                            order: 0,
                            blur_radius: ScaledPixels(2.),
                            bounds: if inset { bounds.dilate(ScaledPixels(-1.)) } else { *bounds },
                            corner_radii: Corners::default(),
                            content_mask: mask,
                            color: crate::black(),
                            element_bounds: *bounds,
                            element_corner_radii: Corners::default(),
                            inset: inset.into(),
                            pad: 0,
                            rounded_clip: 0,
                            clip_padding: 0,
                        });
                    }
                    let mut quad = Quad {
                        bounds: *bounds,
                        content_mask: mask,
                        background: color(*hue).into(),
                        ..Default::default()
                    };
                    let second = std::time::Duration::from_secs(1);
                    match *motion {
                        None => scene.insert_primitive(quad),
                        Some(Motion::Blinks) => {
                            // Only an opaque one on whole pixels is lifted.
                            quad.bounds.origin = quad.bounds.origin.map(|value| ScaledPixels(value.0.floor()));
                            quad.background = crate::hsla(*hue, 1., 0.5, 1.).into();
                            scene.insert_opacity_cycled_quad(quad, OpacityCycle::blink(second, gpui_scheduler::Instant::now()));
                        }
                        Some(Motion::Bounces { x, y }) => {
                            let animation = scene.push_quad_animation(QuadAnimation {
                                opacity: None,
                                offset: Some(OffsetCycle::bounce(second, 0.5, point(px(x), px(y))).scaled(1.)),
                                background: quad.background,
                                border_color: quad.border_color,
                            });
                            quad.background = quad.background.with_time_animation(animation);
                            scene.insert_primitive(quad);
                        }
                    }
                    scene.set_current_transition(0);
                    scene.current_rounded_clip = 0;
                }
                Shown::Image { bounds, tile } => {
                    let mut tile_of = shimmering_glyph(0).tile;
                    tile_of.tile_id = crate::TileId(*tile);
                    scene.insert_primitive(PolychromeSprite {
                        order: 0,
                        pad: 0,
                        tile: tile_of,
                        grayscale: false.into(),
                        opacity: 1.,
                        bounds: *bounds,
                        content_mask: mask,
                        corner_radii: Corners::default(),
                        rounded_clip: 0,
                        clip_padding: 0,
                    });
                }
                Shown::Shape(path) => scene.insert_primitive(path.clone()),
                Shown::Frost(bounds) => scene.insert_backdrop_blur(BackdropBlur {
                    bounds: *bounds,
                    content_mask: mask,
                    ..unit_backdrop_blur()
                }),
                Shown::Unbounded => {
                    scene.insert_monochrome_sprite(MonochromeSprite {
                        content_mask: ContentMask { bounds: rebuilt_rect(0., 0., 160., 96.) },
                        bounds: rebuilt_rect(1., 1., 3., 3.),
                        transformation: TransformationMatrix::unit()
                            .scale(crate::size(1.5, 1.5)),
                        color: color(shown.len() as f32 / 40.),
                        effect: SpriteEffect::default(),
                        ..shimmering_glyph(0)
                    });
                }
            }
        }
        scene.finish();
        (scene, painted)
    }

    /// Advances what loops in `scene` to a random moment, each on its own,
    /// and now and then has the system show what blinks, as a present does.
    fn advance_at_random(scene: &mut Scene, rng: &mut impl rand::Rng) {
        scene.restore_lifted_quads();
        scene.advance_time_animations();
        for index in &scene.animated_monochrome_sprites {
            scene.monochrome_sprites[*index as usize].effect.band_origin = rng.random();
        }
        for index in &scene.animated_subpixel_sprites {
            scene.subpixel_sprites[*index as usize].effect.band_origin = rng.random();
        }
        for &(index, painted, ..) in &scene.rotating_monochrome_sprites {
            let sprite = &mut scene.monochrome_sprites[index as usize];
            sprite.transformation =
                turned(painted, Point::default(), sprite.bounds.center(), rng.random_range(0.0..std::f32::consts::TAU));
        }
        for &index in &scene.animated_quads {
            let quad = &mut scene.quads[index as usize];
            let animation = &scene.quad_animations[quad.background.time_animation() as usize - 1];
            if let Some(offset) = animation.offset {
                let rise = rng.random_range(0..=10) as f32 / 10.;
                let rest = scene.offset_quads.iter().find(|moving| moving.index == index).unwrap().rest_origin;
                quad.bounds.origin = rest + offset.peak.map(|value| ScaledPixels((value.0 * rise).round()));
            }
        }
        for sprite in scene.monochrome_sprites.iter_mut().filter(|sprite| sprite.pad != 0) {
            sprite.color.a = rng.random();
        }
        for sprite in scene.subpixel_sprites.iter_mut().filter(|sprite| sprite.pad != 0) {
            sprite.color.a = rng.random();
        }
        for quad in scene.quads.iter_mut().filter(|quad| quad.background.time_transition() != 0) {
            quad.border_color.a = rng.random();
        }
        for shadow in scene.shadows.iter_mut().filter(|shadow| shadow.pad != 0) {
            shadow.color.a = rng.random();
        }
        for underline in scene.underlines.iter_mut().filter(|underline| underline.clip_padding != 0) {
            underline.color.a = rng.random();
        }
        if rng.random_bool(0.5) {
            scene.lift_stepped_quads();
        }
    }

    /// What every pixel shows: everything drawn over it, in the order it is
    /// drawn in, as one number. Where a blur is, that includes everything
    /// beneath any part of it.
    fn pixels_shown(scene: &Scene) -> Vec<u64> {
        use std::hash::{Hash, Hasher};
        // By order, then as a renderer goes through the kinds of one order.
        let mut drawn: Vec<(u32, u32, Bounds<ScaledPixels>, u64)> = Vec::new();
        let mut draw = |order: u32, kind: u32, extent: Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>, what: String| {
            let mut hasher = std::hash::DefaultHasher::new();
            (kind, what).hash(&mut hasher);
            drawn.push((order, kind, extent.intersect(&mask.bounds), hasher.finish()));
        };
        for blur in &scene.backdrop_blurs {
            draw(blur.order, 0, blur.bounds, &blur.content_mask, format!("{:?}", BackdropBlur { order: 0, ..*blur }));
        }
        // What a primitive's clips cut out, whatever their numbers.
        let clip = |mut index: u32| {
            let mut chain = Vec::new();
            while let Some(node) = (index as usize).checked_sub(1).map(|index| scene.rounded_clips[index]) {
                chain.push((node.bounds, node.corner_radii));
                index = node.parent;
            }
            format!("{chain:?}")
        };
        for shadow in &scene.shadows {
            // Three radii out, or across the element.
            let extent = if shadow.inset == 0 { shadow.bounds.dilate(ScaledPixels(6.)) } else { shadow.element_bounds };
            draw(shadow.order, 1, extent, &shadow.content_mask, clip(shadow.rounded_clip) + &format!("{:?}", Shadow { order: 0, rounded_clip: 0, ..*shadow }));
        }
        for quad in &scene.quads {
            draw(quad.order, 2, quad.bounds, &quad.content_mask, clip(quad.rounded_clip) + &format!("{:?}", Quad { order: 0, rounded_clip: 0, ..*quad }));
        }
        for path in &scene.paths {
            draw(path.order, 3, path.paint.bounds, &path.paint.content_mask, format!("{:?}", path.paint));
        }
        for underline in &scene.underlines {
            draw(underline.order, 4, underline.bounds, &underline.content_mask, format!("{:?}", Underline { order: 0, ..*underline }));
        }
        for sprite in &scene.monochrome_sprites {
            let extent = if sprite.transformation == TransformationMatrix::unit() {
                sprite.bounds
            } else {
                // Around its corners, wherever they were turned to.
                let corners = [(0., 0.), (1., 0.), (0., 1.), (1., 1.)].map(|(x, y)| {
                    let (x, y) = turned_point(
                        sprite,
                        sprite.bounds.origin.x.0 + sprite.bounds.size.width.0 * x,
                        sprite.bounds.origin.y.0 + sprite.bounds.size.height.0 * y,
                    );
                    Bounds::new(point(ScaledPixels(x), ScaledPixels(y)), Size::default())
                });
                corners.iter().fold(corners[0], |all, corner| all.union(corner))
            };
            draw(sprite.order, 5, extent, &sprite.content_mask, format!("{:?}", MonochromeSprite { order: 0, ..*sprite }));
        }
        for sprite in &scene.subpixel_sprites {
            draw(sprite.order, 6, sprite.bounds, &sprite.content_mask, format!("{:?}", SubpixelSprite { order: 0, ..*sprite }));
        }
        for sprite in &scene.polychrome_sprites {
            draw(sprite.order, 7, sprite.bounds, &sprite.content_mask, format!("{:?}", PolychromeSprite { order: 0, ..*sprite }));
        }
        drawn.sort_by_key(|&(order, kind, ..)| (order, kind));
        let mut pixels = vec![0u64; REBUILT_WIDTH * REBUILT_HEIGHT];
        let covered = |extent: &Bounds<ScaledPixels>| {
            let columns = extent.left().0.floor().max(0.) as usize..(extent.right().0.ceil().max(0.) as usize).min(REBUILT_WIDTH);
            let rows = extent.top().0.floor().max(0.) as usize..(extent.bottom().0.ceil().max(0.) as usize).min(REBUILT_HEIGHT);
            rows.flat_map(move |row| columns.clone().map(move |column| row * REBUILT_WIDTH + column))
        };
        for (_, kind, extent, what) in &drawn {
            if extent.is_empty() {
                continue;
            }
            let beneath = if *kind == 0 {
                covered(extent).fold(0u64, |all, pixel| all.wrapping_mul(31).wrapping_add(pixels[pixel]))
            } else {
                0
            };
            for pixel in covered(extent) {
                let mut hasher = std::hash::DefaultHasher::new();
                (pixels[pixel], what, beneath).hash(&mut hasher);
                pixels[pixel] = hasher.finish();
            }
        }
        pixels
    }

    /// Redrawing only the damage of a rebuilt scene, on a surface that holds
    /// any of the last few, leaves what drawing all of it would: outside
    /// the damage, every pixel shows the same things in the same order.
    #[test]
    fn rebuilt_damage_covers_every_pixel_that_changed_since_any_recent_scene() {
        use rand::{Rng, SeedableRng};
        let viewport = device_viewport(REBUILT_WIDTH as i32, REBUILT_HEIGHT as i32);
        let mut damage = Vec::new();
        // How often each age was answered for, and with less than half.
        let mut answered = [0usize; MAX_REBUILDS + 1];
        let mut refused = 0;
        // Of those answered, with something that loops; and with it lifted.
        let (mut looping, mut lifted, mut fading) = (0, 0, 0);
        // Lines whose glyphs were copied, where they were and elsewhere.
        let (mut copied, mut shifted) = (0, 0);
        for seed in 0..150u64 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let mut shown: Vec<Shown> = (0..rng.random_range(1..14)).map(|_| random_shown(&mut rng)).collect();
            let only_blinks = seed % 4 == 0;
            if only_blinks {
                only_blink(&mut shown);
            }
            let (mut first, mut painted) = scene_after(&shown, None);
            advance_at_random(&mut first, &mut rng);
            let mut held = vec![(first.content_id(), first.last_advanced_at(), pixels_shown(&first))];
            let mut previous = first;
            for step in 0..24 {
                for _ in 0..rng.random_range(0..3) {
                    if shown.is_empty() {
                        shown.push(random_shown(&mut rng));
                    }
                    change_shown(&mut shown, &mut rng);
                }
                if only_blinks {
                    only_blink(&mut shown);
                }
                // Now and then nothing is copied, as after the atlas dropped
                // tiles.
                if rng.random_bool(0.1) {
                    painted.clear();
                }
                let (mut scene, lines) = scene_after(&shown, Some((&previous, painted)));
                painted = lines;
                copied += scene.copied_glyphs.iter().flatten().filter(|run| !run.shifted).count();
                shifted += scene.copied_glyphs.iter().flatten().filter(|run| run.shifted).count();
                scene.compare_static_quads(&previous, viewport);
                // What loops goes on from there without another comparison.
                for present in 0..rng.random_range(1..4) {
                    advance_at_random(&mut scene, &mut rng);
                    lifted += usize::from(!scene.lifted_quads().is_empty());
                    let pixels = pixels_shown(&scene);
                    // The newest, and one of the older ones.
                    let older = rng.random_range(3..=MAX_REBUILDS);
                    for (age, (content, at, old)) in held.iter().rev().enumerate() {
                        if age > 2 && age != older {
                            continue;
                        }
                        if !scene.rebuilt_damage(*content, *at, viewport, &mut damage) {
                            assert!(damage.is_empty());
                            refused += 1;
                            continue;
                        }
                        answered[age + 1] += 1;
                        looping += usize::from(scene.has_looping_animations());
                        fading += usize::from(!scene.transitioned.is_empty());
                        for (pixel, (now, then)) in pixels.iter().zip(old).enumerate() {
                            let at = point(
                                DevicePixels((pixel % REBUILT_WIDTH) as i32),
                                DevicePixels((pixel / REBUILT_WIDTH) as i32),
                            );
                            let redrawn = damage.iter().any(|rect| {
                                (rect.left()..rect.right()).contains(&at.x)
                                    && (rect.top()..rect.bottom()).contains(&at.y)
                            });
                            assert!(
                                redrawn || now == then,
                                "seed {seed}, step {step}, present {present}, {} scenes back: {at:?} changed outside {damage:?}",
                                age + 1,
                            );
                        }
                    }
                }
                held.push((scene.content_id(), scene.last_advanced_at(), pixels_shown(&scene)));
                if held.len() > MAX_REBUILDS + 1 {
                    held.remove(0);
                }
                previous = scene;
            }
        }
        assert!(
            looping > 1000 && fading > 1000 && lifted > 50,
            "{answered:?}, {looping} answers for scenes that loop, {fading} for ones that fade, {lifted} presents lifted",
        );
        assert!(copied > 1000 && shifted > 100, "{copied} lines copied, {shifted} shifted");
        assert!(answered[1..4].iter().all(|&count| count > 1000), "{answered:?}, refused {refused}");
        assert!(answered[4..].iter().all(|&count| count > 20), "{answered:?}, refused {refused}");
        // What cannot be bounded, and what is older than the history.
        assert!(refused > 1000, "{answered:?}, refused {refused}");
        // One that was never advanced was never drawn into a surface.
        let mut old = scene_of(&[]);
        old.advance_time_animations();
        let mut scene = scene_of(&[]);
        scene.compare_static_quads(&old, viewport);
        assert!(scene.rebuilt_damage(old.content_id(), old.last_advanced_at(), viewport, &mut damage));
        assert!(!scene.rebuilt_damage(old.content_id(), None, viewport, &mut damage));
    }

    /// A window that scrolls code blocks between a sidebar and a panel, with a
    /// line over all three.
    fn scrolled_window(offset: f32, before: Option<&Scene>) -> Scene {
        let mut scene = Scene::default();
        if let Some(before) = before {
            scene.number_clips_as(before);
        }
        let column = rebuilt_rect(300., 0., 400., 800.);
        let clip = |bounds: Bounds<ScaledPixels>| RoundedClipNode {
            bounds,
            corner_radii: Corners::all(ScaledPixels(8.)),
            base_origin: bounds.origin,
            ..RoundedClipNode::default()
        };
        let card = |bounds, rounded_clip, mask| Quad {
            bounds,
            rounded_clip,
            content_mask: ContentMask { bounds: mask },
            background: crate::blue().into(),
            ..Quad::default()
        };
        let window = rebuilt_rect(0., 0., 1000., 800.);
        scene.insert_primitive(card(window, 0, window));
        for block in -1..12 {
            let bounds = rebuilt_rect(320., block as f32 * 300. - offset, 360., 200.);
            if bounds.intersect(&column).is_empty() {
                continue;
            }
            let rounded_clip = scene.add_rounded_clip(clip(bounds));
            for line in 0..4 {
                let text = rebuilt_rect(330., bounds.origin.y.0 + 20. + line as f32 * 40., 300., 20.);
                scene.insert_primitive(card(text, rounded_clip, column));
            }
        }
        let panel = rebuilt_rect(740., 40., 220., 700.);
        let rounded_clip = scene.add_rounded_clip(clip(panel));
        for row in 0..20 {
            scene.insert_primitive(card(rebuilt_rect(750., 50. + row as f32 * 30., 200., 20.), rounded_clip, window));
        }
        // Above whatever is scrolled under it, so its order changes with that.
        scene.insert_primitive(card(rebuilt_rect(0., 0., 1000., 2.), 0, window));
        scene.finish();
        scene.advance_time_animations();
        scene
    }

    #[test]
    fn a_code_block_scrolled_in_or_out_damages_only_its_column() {
        let viewport = device_viewport(1000, 800);
        let mut damage = Vec::new();
        let mut before = scrolled_window(0., None);
        let clips = |scene: &Scene| scene.painted_clips.iter().filter(|painted| **painted).count();
        let (mut fewest, mut most, mut numbered) = (usize::MAX, 0, 0);
        for step in 1..200 {
            let mut scene = scrolled_window(step as f32 * 14., Some(&before));
            scene.compare_static_quads(&before, viewport);
            assert!(scene.rebuilt_damage(before.content_id(), before.last_advanced_at(), viewport, &mut damage), "step {step}");
            // Beside the line, no more than is filled to have fewer rectangles.
            let beside: i32 = damage
                .iter()
                .map(|rect| ((300 - rect.left().0).max(0) + (rect.right().0 - 700).max(0)) * rect.size.height.0)
                .sum();
            assert!(beside <= 1000 * 800 / 10, "step {step}: {beside} pixels beside the column in {damage:?}");
            (fewest, most) = (fewest.min(clips(&scene)), most.max(clips(&scene)));
            numbered = numbered.max(scene.rounded_clips.len());
            before = scene;
        }
        assert!(fewest < most, "blocks came and went");
        assert!(numbered <= 2 * most, "{numbered} numbers for {most} clips");
    }

    #[test]
    fn merged_damage_covers_all_of_it_without_overlaps() {
        use super::DamageRect;
        use rand::{Rng, SeedableRng};
        let area = |rects: &[DamageRect]| rects.iter().map(DamageRect::area).sum::<i64>();
        let column = DamageRect { left: 300, top: 0, right: 700, bottom: 800 };
        let line = DamageRect { left: 0, top: 0, right: 1000, bottom: 4 };
        for rects in [vec![column, line], vec![line, column]] {
            assert_eq!(area(&DamageRect::merge(rects)), column.area() + line.area() - 4 * 400);
        }
        for seed in 0..2000 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let rects: Vec<_> = (0..rng.random_range(1..30))
                .map(|_| {
                    let (left, top) = (rng.random_range(0..900), rng.random_range(0..700));
                    let (width, height) = match rng.random_range(0..3) {
                        0 => (rng.random_range(1..900), rng.random_range(1..6)),
                        1 => (rng.random_range(1..6), rng.random_range(1..700)),
                        _ => (rng.random_range(1..300), rng.random_range(1..300)),
                    };
                    DamageRect { left, top, right: left + width, bottom: top + height }
                })
                .collect();
            let merged = DamageRect::merge(rects.clone());
            assert!(merged.len() <= super::MAX_DAMAGE_RECTS, "seed {seed}");
            for (index, one) in merged.iter().enumerate() {
                assert!(merged[index + 1..].iter().all(|other| !one.intersects(other)), "seed {seed}: {merged:?}");
            }
            for rect in rects {
                let covered: i64 = merged.iter().filter_map(|one| one.overlap(&rect)).map(|shared| shared.area()).sum();
                assert_eq!(covered, rect.area(), "seed {seed}: {rect:?} in {merged:?}");
            }
        }
    }

    /// What is left of two lists of glyphs without the bits they share at
    /// both ends is what comparing them one by one leaves.
    #[test]
    fn glyphs_share_their_bits_where_they_are_equal() {
        use rand::{Rng, SeedableRng};
        let glyph = |tile: u32| {
            let mut glyph = shimmering_glyph(0);
            glyph.tile.tile_id = crate::TileId(tile);
            glyph
        };
        for seed in 0..400u64 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let mut old = (0..rng.random_range(0..150)).map(|_| glyph(rng.random_range(0..3))).collect::<Vec<_>>();
            let mut new = old.clone();
            for _ in 0..rng.random_range(0..3) {
                let at = rng.random_range(0..=new.len());
                match rng.random_range(0..4) {
                    0 => new.insert(at, glyph(rng.random_range(0..3))),
                    1 if at < new.len() => _ = new.remove(at),
                    2 if at < new.len() => new[at].clip_padding += 1,
                    3 => new.truncate(at),
                    _ => {}
                }
            }
            for glyph in old.iter_mut().chain(&mut new) {
                if rng.random_bool(0.1) {
                    glyph.effect.animation = 1;
                    glyph.effect.band_origin = rng.random();
                }
            }
            let loops = |glyph: &MonochromeSprite| glyph.effect.animation != 0;
            let same = |old: &MonochromeSprite, new: &MonochromeSprite| old == new || loops(old) && loops(new);
            let (start, end) = common_bits(&old, &new, |_| false, loops);
            let left = (&old[start..old.len() - end], &new[start..new.len() - end]);
            assert_eq!(left, without_common_ends(&old, &new, same), "seed {seed}");
        }
        // Equal, and yet not the same bits: kept, for the comparison to find.
        let mut negative = glyph(0);
        negative.bounds.origin.x = ScaledPixels(-0.);
        let mut positive = negative;
        positive.bounds.origin.x = ScaledPixels(0.);
        assert_eq!(negative, positive);
        assert_eq!(common_bits(slice::from_ref(&negative), slice::from_ref(&positive), |_| false, |_| false), (0, 0));
    }

    /// Sorting keys and permuting in place gives what a stable sort by the
    /// same key gives, for inputs with many equal keys, already sorted runs,
    /// and fixed points.
    #[test]
    fn draw_order_sort_matches_a_stable_sort() {
        use rand::{Rng, SeedableRng};
        let mut scratch = DrawOrderScratch::default();
        for seed in 0..200u64 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let len = rng.random_range(0..300);
            let distinct_orders = rng.random_range(1..20);
            let items: Vec<(u32, usize)> = (0..len)
                .map(|index| (rng.random_range(0..distinct_orders), index))
                .collect();
            let mut expected = items.clone();
            expected.sort_by_key(|item| item.0);
            let mut sorted = items;
            scratch.sort(&mut sorted, |item| item.0);
            assert_eq!(sorted, expected, "seed {seed}");
            assert!(
                scratch
                    .permutation
                    .iter()
                    .enumerate()
                    .all(|(index, &source)| source as usize == index)
            );
        }
    }

    #[test]
    fn dense_page_sort_keeps_equal_keys_stable_across_fallbacks() {
        let mut scratch = DrawOrderScratch::default();
        let key = |item: &(u32, u32, u32, usize)| (item.0, item.1, item.2);
        let mut items = (0..1024)
            .map(|index| (u32::MAX - (index % 3) as u32, 17, u32::MAX - (index % 31) as u32, index))
            .collect::<Vec<_>>();
        let last = items[1023];
        for (tail, dense) in [
            (last, true),
            ((last.0, 18, last.2, last.3), false),
            ((0, 17, last.2, last.3), false),
            ((last.0, 17, 0, last.3), false),
            (last, true),
        ] {
            items[1023] = tail;
            assert_eq!(scratch.sort_dense_page(&items, &key), dense);
            let mut expected = items.clone();
            expected.sort_by_key(key);
            let mut copied = Vec::new();
            scratch.sort_sprites_into(&items, &mut copied, key);
            assert_eq!(copied, expected);
            let mut in_place = items.clone();
            scratch.sort_sprites(&mut in_place, key);
            assert_eq!(in_place, expected);
        }
    }

    /// Sprites sort as a stable sort by `(order, texture, tile)` would, both
    /// when the parts pack into 64 bits and when they are too wide to, and
    /// with enough of them that the radix sort takes digits wider than a byte.
    #[test]
    fn sprite_sort_matches_a_stable_sort() {
        use rand::{Rng, SeedableRng};
        let mut scratch = DrawOrderScratch::default();
        for seed in 0..200u64 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let len = if seed % 5 == 1 {
                rng.random_range(1024..5000)
            } else {
                rng.random_range(0..600)
            };
            let widest = if seed % 4 == 0 { u32::MAX } else { 1 << rng.random_range(0..12) };
            let items: Vec<(u32, u32, u32, usize)> = (0..len)
                .map(|index| {
                    (
                        rng.random_range(0..=widest),
                        rng.random_range(0..3),
                        rng.random_range(0..=widest),
                        index,
                    )
                })
                .collect();
            let mut expected = items.clone();
            expected.sort_by_key(|item| (item.0, item.1, item.2));
            let mut sorted = items.clone();
            scratch.sort_sprites(&mut sorted, |item| (item.0, item.1, item.2));
            assert_eq!(sorted, expected, "seed {seed}");
            let mut copied = Vec::new();
            scratch.sort_sprites_into(&items, &mut copied, |item| (item.0, item.1, item.2));
            assert_eq!(copied, expected, "seed {seed}");
        }
    }

    /// Sprites of one order are grouped by the texture they come from, even
    /// where tile ids of different textures interleave, so each order draws
    /// one batch per texture rather than one per change of texture.
    #[test]
    fn sprites_of_one_order_batch_by_texture() {
        let mut scene = Scene::default();
        let mut sprite = shimmering_glyph(0);
        sprite.effect = SpriteEffect::default();
        // Side by side, so every sprite gets the same order.
        for index in 0..8u32 {
            sprite.bounds.origin.x = ScaledPixels::from(index as f32 * 20.);
            sprite.content_mask.bounds = sprite.bounds;
            sprite.tile.texture_id.index = index % 2;
            sprite.tile.tile_id = crate::TileId(index / 2);
            scene.insert_primitive(sprite);
        }
        scene.finish();
        let textures: Vec<u32> = scene
            .monochrome_sprites
            .iter()
            .map(|sprite| sprite.tile.texture_id.index)
            .collect();
        assert_eq!(textures, [0, 0, 0, 0, 1, 1, 1, 1]);
        let sprite_batches = scene
            .batches()
            .filter(|batch| matches!(batch, PrimitiveBatch::MonochromeSprites { .. }))
            .count();
        assert_eq!(sprite_batches, 2);
    }

    /// A shimmer's band is moved by the scene before each present; a view
    /// cached around it replays its glyphs into the next frame, and they must
    /// still name a sweep there, or the band freezes at the phase it was
    /// painted with.
    #[test]
    fn replayed_shimmer_glyphs_keep_their_sweep() {
        let mut source = Scene::default();
        let animation = source.push_shimmer_animation(ShimmerAnimation {
            band_start: -40.0,
            travel: 1000.0,
            period: std::time::Duration::from_millis(1000),
            hold: 0.0,
        });
        source.insert_primitive(shimmering_glyph(animation));
        source.insert_primitive(shimmering_glyph(animation));
        source.insert_primitive(shimmering_glyph(0));
        source.finish();
        assert!(source.has_time_animations());

        let mut replayed = Scene::default();
        // An unrelated sweep first, so the replayed index has to be remapped.
        replayed.push_shimmer_animation(ShimmerAnimation {
            band_start: 0.0,
            travel: 0.0,
            period: std::time::Duration::from_millis(1),
            hold: 0.0,
        });
        replayed.replay(0..source.len(), &source);
        replayed.finish();
        assert!(replayed.has_time_animations());
        assert_eq!(replayed.shimmer_animations.len(), 2, "one entry per label");

        replayed.advance_time_animations();
        let animated: Vec<_> = replayed
            .monochrome_sprites
            .iter()
            .filter(|sprite| sprite.effect.animation != 0)
            .collect();
        assert_eq!(animated.len(), 2);
        for sprite in animated {
            assert_eq!(sprite.effect.animation, 2);
            assert!((-40.0..=960.0).contains(&sprite.effect.band_origin));
        }
    }

    fn rolling_in(started_at: gpui_scheduler::Instant) -> SceneTransition {
        SceneTransition {
            transition: TimeTransition::new(started_at, std::time::Duration::from_millis(100))
                .offset(point(px(0.), px(10.)), Point::default())
                .opacity(0.0, 1.0),
            scale_factor: 2.0,
            parent: 0,
        }
    }

    /// A slide along x with no fade, pushed inside `parent`.
    fn sliding(started_at: gpui_scheduler::Instant, parent: u32) -> SceneTransition {
        SceneTransition {
            transition: TimeTransition::new(started_at, std::time::Duration::from_millis(100))
                .offset(point(px(-6.), px(0.)), Point::default()),
            scale_factor: 2.0,
            parent,
        }
    }

    #[test]
    fn rounded_clip_move_keeps_ancestor_masks_stationary() {
        let mut source = Scene::default();
        let outer = RoundedClipNode {
            bounds: unit_bounds(),
            corner_radii: Corners::all(ScaledPixels(0.25)),
            ..Default::default()
        };
        source.rounded_clips.push(outer);
        source.rounded_clips.push(RoundedClipNode { parent: 1, ..outer });
        source.current_rounded_clip = 2;
        source.insert_primitive(shimmering_glyph(0));
        let mut replayed = Scene::default();
        replayed.rounded_clips.push(outer);
        replayed.replay_inside(0..source.len(), &source, None, Some(&SceneMove {
            delta: point(ScaledPixels(1.), ScaledPixels(0.)),
            old_outer: [0., 0., 10., 10.],
            new_outer: [0., 0., 10., 10.],
            inherited_clip_depth: 1,
            inherited_clip: 1,
        }), None);
        replayed.finish();
        assert_eq!(replayed.rounded_clips.len(), 2);
        assert_eq!(replayed.rounded_clips[0].bounds.origin.x, ScaledPixels(0.));
        assert_eq!(replayed.rounded_clips[1].bounds.origin.x, ScaledPixels(1.));
        assert_eq!(replayed.rounded_clips[1].parent, 1);
        assert_eq!(replayed.monochrome_sprites[0].rounded_clip, 2);
    }

    #[test]
    fn rounded_clip_cached_subtree_joins_a_new_transition_without_moving_its_ancestor() {
        let started_at = gpui_scheduler::Instant::now();
        let mut source = Scene::default();
        let outer = RoundedClipNode {
            bounds: unit_bounds(),
            corner_radii: Corners::all(ScaledPixels(0.25)),
            ..Default::default()
        };
        source.rounded_clips.push(outer);
        source.rounded_clips.push(RoundedClipNode { parent: 1, ..outer });
        source.current_rounded_clip = 2;
        source.insert_primitive(shimmering_glyph(0));
        let mut replayed = Scene::default();
        replayed.rounded_clips.push(outer);
        let Some(transition) = replayed.push_transition(rolling_in(started_at)) else {
            panic!("a first transition fits");
        };
        replayed.replay_inside(0..source.len(), &source, Some((0, transition)), None, Some((1, 1)));
        replayed.finish();
        assert_eq!(replayed.rounded_clips.len(), 2);
        assert_eq!(replayed.rounded_clips[0].transition, 0);
        assert_eq!(replayed.rounded_clips[1].transition, transition);
        replayed.advance_transitions(started_at + std::time::Duration::from_millis(50));
        assert_eq!(replayed.rounded_clips[0].bounds.origin.y, ScaledPixels(0.));
        assert_eq!(replayed.rounded_clips[1].bounds.origin.y, ScaledPixels(10.));
        assert_eq!(replayed.monochrome_sprites[0].bounds.origin.y, ScaledPixels(10.));
    }

    #[test]
    fn rounded_clip_replay_remaps_parents_and_moves_only_transition_local_masks() {
        let started_at = gpui_scheduler::Instant::now();
        let mut source = Scene::default();
        let Some(transition) = source.push_transition(rolling_in(started_at)) else {
            panic!("a first transition fits");
        };
        let outer = RoundedClipNode {
            bounds: Bounds::new(Point::default(), crate::size(ScaledPixels(100.), ScaledPixels(80.))),
            corner_radii: Corners::all(ScaledPixels(20.)),
            ..Default::default()
        };
        source.rounded_clips.push(outer);
        source.rounded_clips.push(RoundedClipNode { parent: 1, transition, ..outer });
        source.current_rounded_clip = 2;
        source.set_current_transition(transition);
        source.insert_primitive(shimmering_glyph(0));
        source.set_current_transition(0);
        source.finish();
        source.advance_transitions(started_at + std::time::Duration::from_millis(50));
        assert_eq!(source.rounded_clips[0].bounds.origin.y, ScaledPixels(0.));
        assert_eq!(source.rounded_clips[1].bounds.origin.y, ScaledPixels(10.));

        let mut replayed = Scene::default();
        replayed.rounded_clips.push(RoundedClipNode { corner_radii: Corners::all(ScaledPixels(4.)), ..outer });
        replayed.push_transition(sliding(started_at, 0));
        replayed.replay(0..source.len(), &source);
        replayed.finish();
        assert_eq!(replayed.monochrome_sprites[0].rounded_clip, 3);
        assert_eq!(replayed.rounded_clips[2].parent, 2);
        assert_eq!(replayed.rounded_clips[2].transition, 2);
        replayed.advance_transitions(started_at + std::time::Duration::from_millis(50));
        assert_eq!(replayed.rounded_clips[1].bounds.origin.y, ScaledPixels(0.));
        assert_eq!(replayed.rounded_clips[2].bounds.origin.y, ScaledPixels(10.));
        replayed.advance_transitions(started_at + std::time::Duration::from_millis(100));
        assert_eq!(replayed.rounded_clips[2].bounds.origin.y, ScaledPixels(0.));
    }

    #[test]
    fn a_nested_transition_moves_with_the_one_around_it() {
        let started_at = gpui_scheduler::Instant::now();
        let mut scene = Scene::default();
        let Some(outer) = scene.push_transition(rolling_in(started_at)) else {
            panic!("a first transition always fits");
        };
        let Some(inner) = scene.push_transition(sliding(started_at, outer)) else {
            panic!("a second transition always fits");
        };
        scene.set_current_transition(inner);
        scene.insert_primitive(shimmering_glyph(0));
        scene.set_current_transition(0);
        scene.finish();

        scene.advance_transitions(started_at + std::time::Duration::from_millis(50));
        let sprite = &scene.monochrome_sprites[0];
        // Halfway through both: the outer's 5 logical pixels down, the
        // inner's 3 left, at scale factor 2; only the outer fades.
        assert_eq!(sprite.bounds.origin.y, ScaledPixels::from(10.));
        assert_eq!(sprite.bounds.origin.x, ScaledPixels::from(-6.));
        assert!((sprite.color.a - 0.5).abs() < 1e-6);
    }

    #[test]
    fn replaying_a_nested_transition_brings_its_parent_along() {
        let started_at = gpui_scheduler::Instant::now();
        let mut source = Scene::default();
        let Some(outer) = source.push_transition(rolling_in(started_at)) else {
            panic!("a first transition always fits");
        };
        let Some(inner) = source.push_transition(sliding(started_at, outer)) else {
            panic!("a second transition always fits");
        };
        source.set_current_transition(inner);
        source.insert_primitive(shimmering_glyph(0));
        source.set_current_transition(0);
        source.finish();

        let mut replayed = Scene::default();
        replayed.push_transition(rolling_in(started_at - std::time::Duration::from_secs(5)));
        replayed.replay(0..source.len(), &source);
        replayed.finish();
        assert_eq!(replayed.transitions.len(), 3);
        let stamped = replayed.monochrome_sprites[0].pad;
        let parent = replayed.transitions[stamped as usize - 1].parent;
        assert!(parent != 0 && parent < stamped, "the parent is copied first");
        replayed.advance_transitions(started_at + std::time::Duration::from_millis(50));
        assert_eq!(replayed.monochrome_sprites[0].bounds.origin.x, ScaledPixels::from(-6.));
        assert_eq!(replayed.monochrome_sprites[0].bounds.origin.y, ScaledPixels::from(10.));
    }

    #[test]
    fn a_transition_moves_and_fades_what_it_covers_from_rest() {
        let started_at = gpui_scheduler::Instant::now();
        let mut scene = Scene::default();
        let transition = scene.push_transition(rolling_in(started_at));
        let Some(transition) = transition else {
            panic!("a first transition always fits");
        };
        scene.set_current_transition(transition);
        scene.insert_primitive(shimmering_glyph(0));
        scene.insert_primitive(opaque_quad());
        scene.set_current_transition(0);
        scene.insert_primitive(shimmering_glyph(0));
        scene.finish();
        assert!(scene.transitions_in_flight());
        assert!(scene.has_time_animations());
        assert_eq!(scene.transitioned.len(), 2, "only what was painted inside it");
        // Moved content never takes the opaque depth pass.
        assert!(scene.opaque_quad_indices.is_empty());

        scene.advance_transitions(started_at + std::time::Duration::from_millis(50));
        let moved: Vec<_> = scene.monochrome_sprites.iter().filter(|sprite| sprite.pad != 0).collect();
        assert_eq!(moved.len(), 1);
        // Halfway, linear: half of 10 logical pixels at scale factor 2.
        assert_eq!(moved[0].bounds.origin.y, ScaledPixels::from(10.));
        assert!((moved[0].color.a - 0.5).abs() < 1e-6);
        let still = scene.monochrome_sprites.iter().find(|sprite| sprite.pad == 0);
        assert!(still.is_some_and(|sprite| sprite.bounds.origin.y == ScaledPixels::from(0.)
            && sprite.color.a == 1.0));
        assert_eq!(scene.quads[0].bounds.origin.y, ScaledPixels::from(10.));
        assert!(scene.quads[0].background.as_solid().is_some_and(|color| (color.a - 0.5).abs() < 1e-6));
        assert_eq!(scene.quads[0].background.time_transition(), transition);

        // Every present starts from rest, so advancing twice lands the same.
        for _ in 0..2 {
            scene.advance_transitions(started_at + std::time::Duration::from_millis(100));
        }
        assert_eq!(moved_origin(&scene), ScaledPixels::from(0.));
        assert!(scene.quads[0].background.as_solid().is_some_and(|color| color.a == 1.0));
    }

    fn moved_origin(scene: &Scene) -> ScaledPixels {
        scene
            .monochrome_sprites
            .iter()
            .find(|sprite| sprite.pad != 0)
            .map_or(ScaledPixels::from(-1.), |sprite| sprite.bounds.origin.y)
    }

    /// A landed transition rests where its content was painted only when
    /// its easing and its fade span both reach their ends.
    #[test]
    fn a_landed_transition_rests_only_where_it_ends_at_identity() {
        let now = gpui_scheduler::Instant::now();
        let landed = TimeTransition::new(
            now - std::time::Duration::from_secs(1),
            std::time::Duration::from_millis(200),
        )
        .offset(point(px(0.), px(20.)), Point::default())
        .opacity(0., 1.);
        assert!(landed.rests_at_identity_by(now));
        assert!(!landed.easing(|progress| progress * 0.5).rests_at_identity_by(now));
        assert!(!landed.opacity_span(0., 2.).rests_at_identity_by(now));
        assert!(!landed.rests_at_identity_by(now - std::time::Duration::from_secs(1)));
    }

    #[test]
    fn only_transitions_still_moving_something_are_counted() {
        let started_at = gpui_scheduler::Instant::now();
        let halfway = started_at + std::time::Duration::from_millis(50);
        let landed = started_at + std::time::Duration::from_millis(100);
        let mut scene = Scene::default();
        let Some(outer) = scene.push_transition(rolling_in(started_at)) else {
            panic!("a first transition always fits");
        };
        let Some(inner) = scene.push_transition(sliding(started_at, outer)) else {
            panic!("a second transition always fits");
        };
        // Pushed around nothing.
        assert!(scene.push_transition(rolling_in(started_at)).is_some());
        scene.set_current_transition(inner);
        scene.insert_primitive(shimmering_glyph(0));
        scene.set_current_transition(0);
        scene.finish();

        assert_eq!(scene.unfinished_transitions(halfway), 2, "the one shown and the one around it");
        assert_eq!(scene.unfinished_transitions(landed), 0);
    }

    #[test]
    fn a_landed_transition_stops_asking_for_frames() {
        let started_at = gpui_scheduler::Instant::now() - std::time::Duration::from_secs(1);
        let mut scene = Scene::default();
        let Some(transition) = scene.push_transition(rolling_in(started_at)) else {
            panic!("a first transition always fits");
        };
        scene.set_current_transition(transition);
        scene.insert_primitive(shimmering_glyph(0));
        scene.finish();
        assert!(!scene.transitions_in_flight());
        assert!(!scene.has_time_animations());
        scene.advance_time_animations();
        assert_eq!(moved_origin(&scene), ScaledPixels::from(0.), "painted where it landed");
    }

    #[test]
    fn replayed_transitions_are_remapped_into_the_new_scene() {
        let started_at = gpui_scheduler::Instant::now();
        let mut source = Scene::default();
        let Some(transition) = source.push_transition(rolling_in(started_at)) else {
            panic!("a first transition always fits");
        };
        source.set_current_transition(transition);
        source.insert_primitive(shimmering_glyph(0));
        source.insert_primitive(shimmering_glyph(0));
        source.set_current_transition(0);
        source.finish();

        let mut replayed = Scene::default();
        // An unrelated transition first, so the replayed id has to be remapped.
        replayed.push_transition(rolling_in(started_at - std::time::Duration::from_secs(5)));
        replayed.replay(0..source.len(), &source);
        replayed.finish();
        assert_eq!(replayed.transitions.len(), 2, "one entry per transition, not per glyph");
        assert!(replayed.monochrome_sprites.iter().all(|sprite| sprite.pad == 2));
        assert!(replayed.transitions_in_flight());
    }

    #[test]
    fn a_background_keeps_glass_animation_and_transition_apart() {
        let background = Background::from(Hsla::black())
            .glass_content()
            .with_time_animation(0x1234)
            .with_time_transition(0x456);
        assert!(background.is_glass_content());
        assert_eq!(background.time_animation(), 0x1234);
        assert_eq!(background.time_transition(), 0x456);
        let background = background.with_time_animation(7);
        assert_eq!(background.time_transition(), 0x456);
        let background = background.with_time_transition(Background::MAX_TIME_TRANSITION + 1);
        assert_eq!(background.time_transition(), 0x456, "an id that does not fit is not stored");
        assert_eq!(background.with_time_transition(0).time_animation(), 7);
    }

    #[test]
    fn a_fade_can_run_over_part_of_the_transition() {
        let started_at = gpui_scheduler::Instant::now();
        let transition = TimeTransition::new(started_at, std::time::Duration::from_millis(100))
            .opacity(0.0, 1.0)
            .opacity_span(0.5, 1.0);
        let at = |millis| started_at + std::time::Duration::from_millis(millis);
        assert_eq!(transition.opacity_at(at(25)), 0.0);
        assert!((transition.opacity_at(at(75)) - 0.5).abs() < 1e-6);
        assert_eq!(transition.opacity_at(at(100)), 1.0);
    }

    #[test]
    fn a_scene_without_moving_parts_does_not_animate() {
        let mut scene = Scene::default();
        scene.insert_primitive(shimmering_glyph(0));
        scene.insert_primitive(opaque_quad());
        scene.finish();
        assert!(!scene.has_time_animations());
    }

    #[test]
    fn opacity_cycle_interpolates_between_keyframes_and_wraps() {
        let cycle = OpacityCycle::new(
            std::time::Duration::from_millis(750),
            [(0.0, 1.0), (0.5, 0.2), (0.75, 0.2), (1.0, 1.0)],
        );
        assert!((cycle.opacity_at(0.0) - 1.0).abs() < 1e-6);
        assert!((cycle.opacity_at(0.25) - 0.6).abs() < 1e-6);
        assert!((cycle.opacity_at(0.6) - 0.2).abs() < 1e-6);
        assert!((cycle.opacity_at(0.875) - 0.6).abs() < 1e-6);
        assert!((cycle.opacity_at(1.25) - 0.6).abs() < 1e-6);
    }

    fn blinking_caret(cycle: OpacityCycle, change: impl FnOnce(&mut Quad)) -> Scene {
        let mut scene = Scene::default();
        let mut quad = caret_quad();
        change(&mut quad);
        scene.insert_opacity_cycled_quad(quad, cycle);
        scene
    }

    fn caret_quad() -> Quad {
        Quad {
            bounds: scaled_bounds(10., 10., 3., 18.),
            content_mask: ContentMask { bounds: scaled_bounds(0., 0., 100., 100.) },
            background: Background::from(crate::white()),
            ..Default::default()
        }
    }

    fn scaled_bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            crate::size(ScaledPixels(width), ScaledPixels(height)),
        )
    }

    fn lifts(mut scene: Scene) -> bool {
        scene.finish();
        scene.advance_time_animations();
        let painted = scene.quads.clone();
        let lifted = scene.lift_stepped_quads();
        assert_eq!(scene.lift_stepped_quads(), lifted, "lifting again starts over");
        assert_eq!(lifted, !scene.lifted_quads().is_empty());
        for quad in &scene.quads {
            if quad.background.time_animation() != 0 && lifted {
                assert!(quad.background.is_transparent(), "a lifted quad is not drawn as well");
            }
        }
        scene.restore_lifted_quads();
        assert_eq!(scene.quads, painted, "the scene is as it was after the present");
        assert!(scene.lifted_quads().is_empty());
        lifted
    }

    #[test]
    fn a_blink_starts_visible_and_hides_after_its_interval() {
        let interval = std::time::Duration::from_millis(500);
        let epoch = *TIME_ANIMATION_EPOCH;
        let since = epoch + std::time::Duration::from_millis(1_300);
        let blink = OpacityCycle::blink(interval, since);
        let at = |milliseconds: u64| {
            blink.opacity_at(1.3 + milliseconds as f32 / 1000. + blink.phase)
        };
        for (milliseconds, opacity) in [(1, 1.), (499, 1.), (501, 0.), (999, 0.), (1_001, 1.), (1_501, 0.)] {
            assert_eq!(at(milliseconds), opacity, "{milliseconds} ms after it became visible");
        }
        // The first animation of a process can have started before the clock.
        if let Some(earlier) = epoch.checked_sub(std::time::Duration::from_millis(300)) {
            let blink = OpacityCycle::blink(interval, earlier);
            assert_eq!(blink.opacity_at(0.1 + blink.phase), 1.0, "400 ms after it became visible");
            assert_eq!(blink.opacity_at(0.3 + blink.phase), 0.0, "600 ms after it became visible");
        }
        assert_eq!(blink.steps().as_deref(), Some(&[(0.0, 1.0), (0.5, 0.0)][..]));
        assert_eq!(blink, OpacityCycle::blink(interval, since), "drawn again, it is the same blink");
        assert_eq!(
            OpacityCycle::new(interval, [(0.0, 1.0), (0.5, 0.2), (0.75, 0.2), (1.0, 1.0)]).steps(),
            None,
            "a fade has no steps"
        );
        // Not a blink, and no division by its period either.
        assert_eq!(OpacityCycle::blink(std::time::Duration::ZERO, since).current_opacity(), 1.0);
    }

    /// A scene that only blinks asks for its next frame when the blink steps,
    /// and a fade beside it brings back the usual rate.
    #[test]
    fn a_blinking_scene_waits_for_the_next_step() {
        let hour = std::time::Duration::from_secs(3600);
        let blink = OpacityCycle::blink(hour, gpui_scheduler::Instant::now());
        let short = OpacityCycle::blink(hour / 120, gpui_scheduler::Instant::now());
        let interval = |cycles: &[OpacityCycle]| {
            let mut scene = Scene::default();
            for cycle in cycles {
                scene.insert_opacity_cycled_quad(opaque_quad(), *cycle);
            }
            scene.finish();
            assert_eq!(scene.animation_frame_interval(), None, "nothing was sampled yet");
            scene.advance_time_animations();
            scene.animation_frame_interval()
        };
        let longest = std::time::Duration::from_secs(61);
        assert!(interval(&[blink]).is_some_and(|hold| hold < longest), "a wake has to be bounded");
        assert!(interval(&[blink, short]).is_some_and(|hold| hold <= hour / 120 + std::time::Duration::from_millis(3)));
        let fade = OpacityCycle::new(hour, [(0.0, 1.0), (0.5, 0.2), (0.75, 0.2), (1.0, 1.0)]);
        assert_eq!(interval(&[blink, fade]), None);
    }

    #[test]
    fn a_caret_is_lifted_only_when_showing_it_on_top_changes_nothing() {
        let blink = OpacityCycle::blink(std::time::Duration::from_millis(500), gpui_scheduler::Instant::now());
        let caret = || blinking_caret(blink, |_| {});
        let over = scaled_bounds(8., 8., 10., 10.);
        let unclipped = ContentMask { bounds: scaled_bounds(0., 0., 100., 100.) };
        let glyph = |bounds| MonochromeSprite { bounds, content_mask: unclipped, ..shimmering_glyph(0) };

        assert!(lifts(caret()));

        let mut scene = Scene::default();
        scene.insert_primitive(glyph(over));
        scene.insert_opacity_cycled_quad(caret_quad(), blink);
        assert!(lifts(scene), "painted after a glyph it touches");

        let covered: [(&str, fn(&mut Scene, MonochromeSprite, Bounds<ScaledPixels>)); 4] = [
            ("a glyph", |scene, glyph, _| scene.insert_primitive(glyph)),
            ("a quad", |scene, glyph, over| {
                scene.insert_primitive(Quad { bounds: over, content_mask: glyph.content_mask, ..opaque_quad() });
            }),
            ("a blur", |scene, glyph, over| {
                scene.insert_backdrop_blur(BackdropBlur { bounds: over, content_mask: glyph.content_mask, ..unit_backdrop_blur() });
            }),
            ("a shadow's soft edge", |scene, glyph, _| {
                let bounds = scaled_bounds(20., 10., 20., 20.);
                scene.insert_primitive(Shadow {
                    order: 0, blur_radius: ScaledPixels(4.), bounds, corner_radii: Corners::default(),
                    content_mask: glyph.content_mask, color: crate::black(), element_bounds: bounds,
                    element_corner_radii: Corners::default(), inset: 0, pad: 0, rounded_clip: 0, clip_padding: 0,
                });
            }),
        ];
        for (what, cover) in covered {
            let mut scene = caret();
            cover(&mut scene, glyph(over), over);
            assert!(!lifts(scene), "{what} over it");
        }

        let mut scene = caret();
        scene.insert_primitive(glyph(scaled_bounds(40., 8., 10., 10.)));
        assert!(lifts(scene), "a glyph beside it");

        // Inside a layer a glyph is drawn over every quad, whichever came first.
        let mut scene = Scene::default();
        scene.push_layer(scaled_bounds(0., 0., 100., 100.));
        scene.insert_primitive(glyph(over));
        scene.insert_opacity_cycled_quad(caret_quad(), blink);
        scene.pop_layer();
        assert!(!lifts(scene), "a glyph in its layer");
    }

    /// A bordered element paints its border over its children, as a quad with
    /// nothing in the middle.
    #[test]
    fn a_caret_inside_a_border_is_lifted() {
        let blink = OpacityCycle::blink(std::time::Duration::from_millis(500), gpui_scheduler::Instant::now());
        let border = |change: fn(&mut Quad)| {
            let mut scene = blinking_caret(blink, |_| {});
            let mut quad = Quad {
                bounds: scaled_bounds(4., 4., 80., 80.),
                content_mask: ContentMask { bounds: scaled_bounds(0., 0., 100., 100.) },
                border_color: crate::white(),
                border_widths: Edges::all(ScaledPixels(2.)),
                corner_radii: Corners::all(ScaledPixels(12.)),
                ..Default::default()
            };
            change(&mut quad);
            scene.insert_primitive(quad);
            scene
        };
        assert!(lifts(border(|_| {})));
        assert!(lifts(border(|quad| {
            quad.corner_radii = Corners::default();
            quad.border_widths = Edges { bottom: ScaledPixels(2.), ..Default::default() };
        })), "only an underline");
        let covering: [(&str, fn(&mut Quad)); 6] = [
            ("touching it", |quad| quad.border_widths = Edges::all(ScaledPixels(6.))),
            ("a corner reaching it", |quad| quad.corner_radii = Corners::all(ScaledPixels(40.))),
            ("beside it", |quad| quad.bounds.origin.x = ScaledPixels(12.)),
            ("around a faint fill", |quad| quad.background = Background::from(crate::white().opacity(0.01))),
            ("around a gradient, which is dithered", |quad| {
                let clear = |at| crate::linear_color_stop(crate::transparent_black(), at);
                quad.background = crate::linear_gradient(90., clear(0.), clear(1.));
            }),
            ("uneven around corners", |quad| quad.border_widths.top = ScaledPixels(1.)),
        ];
        for (what, change) in covering {
            assert!(!lifts(border(change)), "{what}");
        }

        let off_since = gpui_scheduler::Instant::now() - std::time::Duration::from_secs(90);
        let mut scene = blinking_caret(blink, |_| {});
        scene.insert_opacity_cycled_quad(
            Quad { bounds: scaled_bounds(4., 4., 80., 80.), ..caret_quad() },
            OpacityCycle::blink(std::time::Duration::from_secs(60), off_since),
        );
        assert!(!lifts(scene), "a blinking fill that is only invisible for now");
    }

    #[test]
    fn a_caret_a_layer_cannot_match_is_drawn() {
        let now = gpui_scheduler::Instant::now();
        let blink = OpacityCycle::blink(std::time::Duration::from_millis(500), now);
        let refused: [(&str, fn(&mut Quad)); 6] = [
            ("translucent", |quad| quad.background = Background::from(crate::white().opacity(0.5))),
            ("rounded", |quad| quad.corner_radii = Corners::all(ScaledPixels(1.))),
            ("bordered", |quad| quad.border_widths.left = ScaledPixels(1.)),
            ("between pixels", |quad| quad.bounds.origin.x = ScaledPixels(10.5)),
            ("clipped between pixels", |quad| quad.content_mask.bounds.size.height = ScaledPixels(20.5)),
            ("glass content", |quad| quad.background = quad.background.glass_content()),
        ];
        for (what, change) in refused {
            assert!(!lifts(blinking_caret(blink, change)), "{what}");
        }
        let fade = OpacityCycle::new(std::time::Duration::from_secs(1), [(0.0, 1.0), (0.5, 0.0), (0.5, 1.0), (1.0, 1.0)]);
        assert!(!lifts(blinking_caret(fade, |_| {})), "fading");
        let dim = OpacityCycle::new(std::time::Duration::from_secs(1), [(0.0, 1.0), (0.5, 1.0), (0.5, 0.4), (1.0, 0.4)]);
        assert!(!lifts(blinking_caret(dim, |_| {})), "stepping to translucent");

        let mut scene = blinking_caret(blink, |_| {});
        let animation = scene.push_shimmer_animation(ShimmerAnimation {
            band_start: 0., travel: 10., period: std::time::Duration::from_secs(1), hold: 0.0,
        });
        scene.insert_primitive(MonochromeSprite {
            bounds: scaled_bounds(40., 40., 10., 10.),
            content_mask: ContentMask { bounds: scaled_bounds(0., 0., 100., 100.) },
            ..shimmering_glyph(animation)
        });
        assert!(!lifts(scene), "the window presents for a shimmer anyway");

        let mut scene = blinking_caret(blink, |_| {});
        scene.insert_transitioned_quad(opaque_quad(), rolling_in(now + std::time::Duration::from_secs(3600)).transition, 1.0);
        assert!(!lifts(scene), "a transition is still to land");

        // Rounded clips count only where they cut into it.
        for (left, lifted) in [(0., false), (30., true)] {
            let mut scene = Scene::default();
            scene.rounded_clips.push(RoundedClipNode {
                bounds: scaled_bounds(0., 0., 100., 100.),
                corner_radii: Corners::all(ScaledPixels(20.)),
                ..Default::default()
            });
            scene.current_rounded_clip = 1;
            let bounds = scaled_bounds(left, 2., 3., 18.);
            scene.insert_opacity_cycled_quad(
                Quad { bounds, content_mask: ContentMask { bounds }, ..caret_quad() },
                blink,
            );
            assert_eq!(lifts(scene), lifted, "at {left} under a rounded clip");
        }

        let mut scene = blinking_caret(blink, |quad| quad.content_mask.bounds.size.height = ScaledPixels(20.));
        scene.finish();
        scene.advance_time_animations();
        assert!(scene.lift_stepped_quads());
        assert_eq!(
            scene.lifted_quads()[0].bounds,
            Bounds::new(point(DevicePixels(10), DevicePixels(10)), crate::size(DevicePixels(3), DevicePixels(10))),
            "a clip along whole pixels cuts it"
        );
    }

    /// An animated quad may be solid now and translucent at the next present,
    /// which the opaque depth pass would paint as solid.
    #[test]
    fn opacity_cycled_quads_take_the_blended_pass() {
        let mut scene = Scene::default();
        let quad = opaque_quad();
        let animation = scene.push_quad_animation(QuadAnimation {
            opacity: Some(OpacityCycle::new(
                std::time::Duration::from_millis(750),
                [(0.0, 0.5), (0.5, 0.5), (0.75, 0.5), (1.0, 0.5)],
            )),
            offset: None,
            background: quad.background,
            border_color: quad.border_color,
        });
        scene.insert_primitive(Quad {
            background: quad.background.with_time_animation(animation),
            ..quad
        });
        scene.finish();
        assert!(scene.opaque_quad_indices.is_empty());
        assert_eq!(scene.blended_quad_indices, vec![0]);

        scene.advance_time_animations();
        let background = scene.quads[0].background;
        assert_eq!(background.time_animation(), animation);
        assert!((background.solid.a - quad.background.solid.a * 0.5).abs() < 1e-6);
    }

    fn shimmer_scene_with_glyphs_at(origins: &[(f32, f32)]) -> Scene {
        let mut scene = Scene::default();
        let animation = scene.push_shimmer_animation(ShimmerAnimation {
            band_start: -40.0,
            travel: 1000.0,
            period: std::time::Duration::from_millis(1000),
            hold: 0.0,
        });
        for &(x, y) in origins {
            let bounds = Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: unit_bounds().size,
            };
            scene.insert_primitive(MonochromeSprite {
                bounds,
                content_mask: ContentMask { bounds },
                ..shimmering_glyph(animation)
            });
        }
        scene
    }

    fn device_viewport(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    fn device_rect(left: i32, top: i32, right: i32, bottom: i32) -> Bounds<DevicePixels> {
        Bounds {
            origin: point(DevicePixels(left), DevicePixels(top)),
            size: device_viewport(right - left, bottom - top),
        }
    }

    /// Presenting a shimmer again changes only its glyphs, so only they are
    /// damaged, each with a pixel of slack, while the scene keeps the content
    /// id a renderer recognizes its previous present by.
    #[test]
    fn a_shimmer_present_damages_only_its_glyphs() {
        let mut scene = shimmer_scene_with_glyphs_at(&[(100., 100.), (500., 600.)]);
        scene.insert_primitive(opaque_quad());
        scene.finish();
        let content_id = scene.content_id();
        let viewport = device_viewport(1000, 1000);
        let mut damage = Vec::new();
        assert!(
            !scene.time_animation_damage(viewport, scene.last_advanced_at(), &mut damage),
            "nothing to compare against before the first advance"
        );

        scene.advance_time_animations();
        assert!(scene.time_animation_damage(viewport, scene.last_advanced_at(), &mut damage));
        damage.sort_by_key(|rect| rect.origin.y.0);
        assert_eq!(
            damage,
            vec![device_rect(99, 99, 111, 111), device_rect(499, 599, 511, 611)]
        );
        assert_eq!(scene.content_id(), content_id);

        scene.finish();
        assert_ne!(scene.content_id(), content_id);
    }

    #[test]
    fn loop_damage_respects_the_viewport_and_finished_content() {
        let mut scene = shimmer_scene_with_glyphs_at(&[(100., 100.), (500., 600.)]);
        let large = device_viewport(1000, 1000);
        let small = device_viewport(250, 250);
        let mut damage = Vec::new();
        scene.finish();
        scene.advance_time_animations();
        let first = scene.last_advanced_at();
        for (viewport, expected) in [(large, 2), (small, 1), (large, 2)] {
            scene.advance_time_animations();
            assert!(scene.time_animation_damage(viewport, first, &mut damage));
            assert_eq!(damage.len(), expected);
        }
        assert!(!scene.time_animation_damage(large, None, &mut damage));
        scene.insert_primitive(shimmering_glyph(1));
        scene.finish();
        scene.advance_time_animations();
        assert!(scene.time_animation_damage(large, scene.last_advanced_at(), &mut damage));
        assert_eq!(damage.len(), 3);
    }

    #[test]
    fn shimmer_hold_waits_only_while_every_sweep_is_parked() {
        use std::time::Duration;
        let mut scene = shimmer_scene_with_glyphs_at(&[(10., 10.)]);
        scene.shimmer_animations[0].hold = 0.25;
        let other = scene.push_shimmer_animation(ShimmerAnimation {
            period: Duration::from_millis(900), hold: 0.1,
            ..scene.shimmer_animations[0]
        });
        scene.insert_primitive(shimmering_glyph(other));
        scene.finish();
        scene.advance_shimmers(Duration::from_millis(800));
        assert_eq!(scene.animation_frame_interval(), None);
        scene.advance_shimmers(Duration::from_millis(850));
        assert_eq!(scene.animation_frame_interval(), Some(Duration::from_millis(50)));
        scene.advance_shimmers(Duration::from_millis(900));
        assert_eq!(scene.animation_frame_interval(), None);
    }

    /// A line of shimmering glyphs is damaged as one rectangle, not one per
    /// glyph.
    #[test]
    fn neighbouring_glyphs_share_one_damage_rect() {
        let mut scene = shimmer_scene_with_glyphs_at(&[(0., 0.), (12., 0.), (24., 0.), (36., 20.)]);
        scene.finish();
        scene.advance_time_animations();
        let mut damage = Vec::new();
        assert!(scene.time_animation_damage(device_viewport(1000, 1000), scene.last_advanced_at(), &mut damage));
        assert_eq!(damage, vec![device_rect(0, 0, 47, 31)]);
    }

    #[test]
    fn damage_coalesces_lines_but_respects_distant_regions_and_blur_gaps() {
        use super::DamageRect;
        let lines = || (0..5).map(|row| DamageRect {
            left: 100, right: 1200, top: 50 + row * 64, bottom: 94 + row * 64,
        }).collect::<Vec<_>>();
        let mut rects = lines();
        let area = 3000 * 1900;
        DamageRect::coalesce(&mut rects, area, &[]);
        assert_eq!(rects, [DamageRect { left: 100, top: 50, right: 1200, bottom: 350 }]);

        let blur = DamageRect { left: 500, right: 600, top: 96, bottom: 110 };
        let distant = DamageRect { left: 2600, right: 2620, top: 1500, bottom: 1520 };
        let mut rects = lines();
        rects.push(distant);
        DamageRect::coalesce(&mut rects, area, &[blur]);
        assert!(rects.contains(&distant));
        assert!(rects.iter().all(|rect| !rect.intersects(&blur)));
        assert!(lines().iter().all(|line| rects.iter().any(|rect| rect.union(line) == *rect)));
        for (index, rect) in rects.iter().enumerate() {
            assert!(rects[index + 1..].iter().all(|other| !rect.intersects(other)));
        }
        let mut near_limit = lines();
        DamageRect::coalesce(&mut near_limit, 500_000, &[]);
        assert_eq!(near_limit, lines());
    }

    #[test]
    fn damage_reaching_a_backdrop_blur_takes_all_of_it() {
        let blur_at = |x: f32, y: f32| {
            let bounds = Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: Size {
                    width: ScaledPixels(40.),
                    height: ScaledPixels(20.),
                },
            };
            BackdropBlur {
                bounds,
                content_mask: ContentMask { bounds },
                ..unit_backdrop_blur()
            }
        };
        let mut scene = shimmer_scene_with_glyphs_at(&[(400., 400.)]);
        scene.insert_backdrop_blur(blur_at(405., 405.));
        scene.insert_backdrop_blur(blur_at(700., 700.));
        scene.finish();
        scene.advance_time_animations();
        let mut damage = Vec::new();
        assert!(scene.time_animation_damage(device_viewport(1000, 1000), scene.last_advanced_at(), &mut damage));
        assert_eq!(
            damage,
            vec![device_rect(399, 399, 446, 426)],
            "the blur the glyph reaches is redrawn whole, the other one not at all"
        );
    }

    #[test]
    fn damage_over_half_the_viewport_is_not_worth_bounding() {
        let mut scene = shimmer_scene_with_glyphs_at(&[(0., 0.)]);
        scene.finish();
        scene.advance_time_animations();
        let mut damage = Vec::new();
        assert!(scene.time_animation_damage(device_viewport(100, 100), scene.last_advanced_at(), &mut damage));
        assert!(!scene.time_animation_damage(device_viewport(14, 14), scene.last_advanced_at(), &mut damage));
    }

    /// A transition still moving between a present and the next damages
    /// what it carries where the present showed it and where it is now; one
    /// that landed before the present damages nothing.
    #[test]
    fn a_moving_transition_damages_where_it_was_and_where_it_is() {
        let viewport = device_viewport(1000, 1000);
        let mut damage = Vec::new();
        let whole_window = ContentMask {
            bounds: Bounds {
                origin: Point::default(),
                size: Size {
                    width: ScaledPixels(1000.),
                    height: ScaledPixels(1000.),
                },
            },
        };
        let rolling_glyph = |scene: &mut Scene, started_at| {
            let Some(transition) = scene.push_transition(rolling_in(started_at)) else {
                panic!("a first transition always fits");
            };
            scene.set_current_transition(transition);
            scene.insert_primitive(MonochromeSprite {
                bounds: Bounds {
                    origin: point(ScaledPixels(500.), ScaledPixels(500.)),
                    size: unit_bounds().size,
                },
                content_mask: whole_window,
                ..shimmering_glyph(0)
            });
        };

        let landed_at = gpui_scheduler::Instant::now() - std::time::Duration::from_secs(1);
        let mut scene = shimmer_scene_with_glyphs_at(&[(100., 100.)]);
        rolling_glyph(&mut scene, landed_at);
        scene.finish();
        scene.advance_time_animations();
        assert!(
            !scene.time_animation_damage(viewport, None, &mut damage),
            "nothing to compare against without the present's advance"
        );
        assert!(scene.time_animation_damage(viewport, scene.last_advanced_at(), &mut damage));
        assert_eq!(damage, vec![device_rect(99, 99, 111, 111)], "landed before the present");

        // Presented as the transition began, 10 px (20 device pixels) below
        // where it rests and fully faded.
        assert!(scene.time_animation_damage(viewport, Some(landed_at), &mut damage));
        damage.sort_by_key(|rect| rect.origin.y.0);
        assert_eq!(
            damage,
            vec![device_rect(99, 99, 111, 111), device_rect(499, 499, 511, 531)],
            "the glyph where it rests now and where the present drew it"
        );
    }

    /// A transition inside another moves with it, so what it carries is
    /// damaged where the two together put it.
    #[test]
    fn a_nested_transition_is_damaged_where_its_parents_put_it() {
        let viewport = device_viewport(1000, 1000);
        let mut damage = Vec::new();
        let landed_at = gpui_scheduler::Instant::now() - std::time::Duration::from_secs(1);
        let mut scene = Scene::default();
        let Some(parent) = scene.push_transition(rolling_in(landed_at)) else {
            panic!("a first transition always fits");
        };
        let Some(child) = scene.push_transition(sliding(landed_at, parent)) else {
            panic!("a second transition fits");
        };
        scene.set_current_transition(child);
        let bounds = Bounds {
            origin: point(ScaledPixels(500.), ScaledPixels(500.)),
            size: unit_bounds().size,
        };
        scene.insert_primitive(MonochromeSprite {
            bounds,
            content_mask: ContentMask {
                bounds: bounds.dilate(ScaledPixels(200.)),
            },
            ..shimmering_glyph(0)
        });
        scene.finish();
        scene.advance_time_animations();
        let then = scene.composed_transition_states(landed_at)[child as usize - 1].0;
        assert!(then.x != ScaledPixels(0.) && then.y != ScaledPixels(0.), "{then:?}");
        assert!(scene.time_animation_damage(viewport, Some(landed_at), &mut damage));
        let at = |offset: Point<ScaledPixels>| {
            DamageRect::from_scaled(&Bounds { origin: bounds.origin + offset, size: bounds.size }).to_bounds()
        };
        for expected in [at(Point::default()), at(then)] {
            assert!(
                damage.iter().any(|rect| rect.intersect(&expected) == expected),
                "{expected:?} not inside {damage:?}"
            );
        }
    }

    fn assert_damage_covers(damage: &[Bounds<DevicePixels>], expected: Bounds<ScaledPixels>) {
        let expected = DamageRect::from_scaled(&expected).to_bounds();
        assert!(
            damage.iter().any(|rect| rect.intersect(&expected) == expected),
            "{expected:?} not inside {damage:?}"
        );
    }

    /// An inset shadow draws across its element, not inside the hole its
    /// bounds leave, so a fade of it damages the whole element.
    #[test]
    fn a_fading_inset_shadow_damages_its_element() {
        let viewport = device_viewport(1000, 1000);
        let mut damage = Vec::new();
        let landed_at = gpui_scheduler::Instant::now() - std::time::Duration::from_secs(1);
        let mut scene = Scene::default();
        let Some(transition) = scene.push_transition(rolling_in(landed_at)) else {
            panic!("a first transition always fits");
        };
        scene.set_current_transition(transition);
        let element = Bounds {
            origin: point(ScaledPixels(400.), ScaledPixels(400.)),
            size: Size {
                width: ScaledPixels(100.),
                height: ScaledPixels(60.),
            },
        };
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(0.),
            bounds: element.dilate(ScaledPixels(-20.)),
            corner_radii: Corners::default(),
            content_mask: ContentMask {
                bounds: element.dilate(ScaledPixels(100.)),
            },
            color: crate::black(),
            element_bounds: element,
            element_corner_radii: Corners::default(),
            inset: 1,
            pad: 0,
            rounded_clip: 0,
            clip_padding: 0,
        });
        scene.finish();
        scene.advance_time_animations();
        assert!(scene.time_animation_damage(viewport, Some(landed_at), &mut damage));
        assert_damage_covers(&damage, element);
    }

    /// A bouncing quad inside a moving transition sweeps its whole cycle
    /// from where the transition rested it at the present and now, whatever
    /// phase each present caught it in.
    #[test]
    fn a_bouncing_quad_in_a_moving_transition_damages_both_sweeps() {
        let viewport = device_viewport(1000, 1000);
        let mut damage = Vec::new();
        let landed_at = gpui_scheduler::Instant::now() - std::time::Duration::from_secs(1);
        let mut scene = Scene::default();
        let Some(transition) = scene.push_transition(rolling_in(landed_at)) else {
            panic!("a first transition always fits");
        };
        scene.set_current_transition(transition);
        let quad = bouncing_quad(&mut scene, 0.25);
        let bounds = quad.bounds;
        scene.insert_primitive(quad);
        scene.finish();
        scene.advance_time_animations();
        assert!(scene.time_animation_damage(viewport, Some(landed_at), &mut damage));
        // Rests at y 200 now and 20 device pixels lower at the present;
        // bounces up to 18 above either.
        let sweep_from = |y: f32| Bounds {
            origin: point(bounds.origin.x, ScaledPixels(y - 18.)),
            size: Size {
                width: bounds.size.width,
                height: bounds.size.height + ScaledPixels(18.),
            },
        };
        assert_damage_covers(&damage, sweep_from(200.));
        assert_damage_covers(&damage, sweep_from(220.));
    }

    fn turning_sprite(scene: &mut Scene, period_ms: u64) -> MonochromeSprite {
        let animation = scene.push_rotation_animation(RotationAnimation {
            period: std::time::Duration::from_millis(period_ms),
        });
        let bounds = Bounds {
            origin: point(ScaledPixels(100.), ScaledPixels(200.)),
            size: Size {
                width: ScaledPixels(20.),
                height: ScaledPixels(20.),
            },
        };
        MonochromeSprite {
            bounds,
            content_mask: ContentMask { bounds },
            effect: SpriteEffect {
                kind: SpriteEffect::MASK_KIND,
                animation,
                ..SpriteEffect::default()
            },
            ..shimmering_glyph(0)
        }
    }

    fn turned_point(sprite: &MonochromeSprite, x: f32, y: f32) -> (f32, f32) {
        let matrix = sprite.transformation;
        (
            matrix.rotation_scale[0][0] * x + matrix.rotation_scale[0][1] * y + matrix.translation[0],
            matrix.rotation_scale[1][0] * x + matrix.rotation_scale[1][1] * y + matrix.translation[1],
        )
    }

    /// A turning sprite is rotated about its own centre from the
    /// transformation it was painted with on every advance, so the turn
    /// never compounds, and a replay of the frame keeps it turning.
    #[test]
    fn a_turning_sprite_rotates_about_its_centre_on_every_advance() {
        let mut scene = Scene::default();
        let sprite = turning_sprite(&mut scene, 1000);
        scene.insert_primitive(sprite);
        scene.finish();
        assert!(scene.has_time_animations());
        assert!(scene.animated_monochrome_sprites.is_empty(), "a turn is not a shimmer");

        for _ in 0..3 {
            scene.advance_time_animations();
            let sprite = &scene.monochrome_sprites[0];
            let (x, y) = turned_point(sprite, 110., 210.);
            assert!((x - 110.).abs() < 1e-3 && (y - 210.).abs() < 1e-3, "the centre stays put");
            let (x, y) = turned_point(sprite, 120., 210.);
            let radius = ((x - 110.).powi(2) + (y - 210.).powi(2)).sqrt();
            assert!((radius - 10.).abs() < 1e-3, "a turn keeps distances from the centre: {radius}");
            let determinant = sprite.transformation.rotation_scale[0][0]
                * sprite.transformation.rotation_scale[1][1]
                - sprite.transformation.rotation_scale[0][1]
                    * sprite.transformation.rotation_scale[1][0];
            assert!((determinant - 1.).abs() < 1e-4, "turns never compound into a scale");
        }
        assert_eq!(
            scene.painted_monochrome_sprites[0].transformation,
            TransformationMatrix::unit(),
            "the painted copy keeps the transformation it was painted with"
        );

        let mut replayed = Scene::default();
        replayed.push_shimmer_animation(ShimmerAnimation {
            band_start: 0.0,
            travel: 0.0,
            period: std::time::Duration::from_millis(1),
            hold: 0.0,
        });
        replayed.replay(0..scene.len(), &scene);
        replayed.finish();
        assert_eq!(replayed.rotating_monochrome_sprites.len(), 1);
        assert_eq!(replayed.rotation_animations.len(), 1);
        assert_eq!(replayed.shimmer_animations.len(), 1, "the turn is not copied as a sweep");
        replayed.advance_time_animations();
        assert_ne!(replayed.monochrome_sprites[0].transformation, TransformationMatrix::unit());
    }

    /// A sprite painted translated, or moved by a transition, turns in place
    /// where it is shown rather than orbiting the spot it was laid out at.
    #[test]
    fn a_turning_sprite_turns_where_it_is_shown() {
        let painted = TransformationMatrix::unit().translate(point(ScaledPixels(10.), ScaledPixels(0.)));
        let apply = |matrix: TransformationMatrix, x: f32, y: f32| {
            (
                matrix.rotation_scale[0][0] * x + matrix.rotation_scale[0][1] * y + matrix.translation[0],
                matrix.rotation_scale[1][0] * x + matrix.rotation_scale[1][1] * y + matrix.translation[1],
            )
        };
        for angle in [0.0, 1.0, std::f32::consts::FRAC_PI_2, std::f32::consts::PI, 4.0] {
            let still = turned(painted, Point::default(), point(ScaledPixels(110.), ScaledPixels(210.)), angle);
            let (x, y) = apply(still, 110., 210.);
            assert!((x - 120.).abs() < 1e-3 && (y - 210.).abs() < 1e-3, "orbited to ({x}, {y}) at {angle}");
            let moved = turned(
                painted,
                point(ScaledPixels(5.), ScaledPixels(-7.)),
                point(ScaledPixels(115.), ScaledPixels(203.)),
                angle,
            );
            let (x, y) = apply(moved, 115., 203.);
            assert!((x - 125.).abs() < 1e-3 && (y - 203.).abs() < 1e-3, "moved one orbited to ({x}, {y})");
            // A scaled matrix does not commute with the move: unless it is
            // carried along, the sprite is scaled about where it was laid
            // out and shows at (120, 196).
            let doubled = TransformationMatrix::unit()
                .translate(point(ScaledPixels(110.), ScaledPixels(210.)))
                .scale(Size { width: 2., height: 2. })
                .translate(point(ScaledPixels(-110.), ScaledPixels(-210.)));
            let moved = turned(
                doubled,
                point(ScaledPixels(5.), ScaledPixels(-7.)),
                point(ScaledPixels(115.), ScaledPixels(203.)),
                angle,
            );
            let (x, y) = apply(moved, 115., 203.);
            assert!((x - 115.).abs() < 1e-3 && (y - 203.).abs() < 1e-3, "moved scaled one showed at ({x}, {y})");
        }
    }

    /// A turning sprite is culled and ordered by the square it sweeps: a quad
    /// it only reaches while turned still draws over it, and one whose own
    /// rectangle misses its mask is kept for the corners that do not.
    #[test]
    fn a_turning_sprite_is_ordered_by_the_square_it_sweeps() {
        let mut scene = Scene::default();
        let sprite = turning_sprite(&mut scene, 800);
        scene.insert_primitive(MonochromeSprite {
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: Size {
                        width: ScaledPixels(1000.),
                        height: ScaledPixels(1000.),
                    },
                },
            },
            ..sprite
        });
        let reached = Bounds {
            origin: point(ScaledPixels(122.), ScaledPixels(208.)),
            size: Size {
                width: ScaledPixels(4.),
                height: ScaledPixels(4.),
            },
        };
        scene.insert_primitive(Quad {
            bounds: reached,
            content_mask: ContentMask { bounds: reached },
            ..opaque_quad()
        });
        let mut corner_only = turning_sprite(&mut scene, 800);
        corner_only.content_mask = ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(121.), ScaledPixels(200.)),
                size: Size {
                    width: ScaledPixels(10.),
                    height: ScaledPixels(20.),
                },
            },
        };
        scene.insert_primitive(corner_only);
        scene.finish();
        assert_eq!(scene.monochrome_sprites.len(), 2, "the sprite reaching its mask only turned was kept");
        assert!(
            scene.quads[0].order > scene.monochrome_sprites[0].order,
            "the quad the turning sprite reaches must draw over it"
        );
    }

    /// The square a sprite sweeps follows the transformation it is painted
    /// with: one painted at twice its size reaches twice as far.
    #[test]
    fn a_scaled_turning_sprite_sweeps_its_scaled_corners() {
        let bounds = Bounds {
            origin: point(ScaledPixels(100.), ScaledPixels(200.)),
            size: Size {
                width: ScaledPixels(20.),
                height: ScaledPixels(20.),
            },
        };
        let center = bounds.center();
        let doubled = TransformationMatrix::unit()
            .translate(center)
            .scale(Size { width: 2., height: 2. })
            .translate(point(ScaledPixels(-center.x.0), ScaledPixels(-center.y.0)));
        let swept = swept_by_turning(&bounds, doubled);
        let reach = 2. * (200f32).sqrt();
        assert!((swept.origin.x.0 - (110. - reach)).abs() < 1e-3);
        assert!((swept.size.height.0 - 2. * reach).abs() < 1e-3);
        assert!(swept.bottom().0 > 238.28, "a 45 degree corner at y = 238.28 must be inside");
    }

    /// A retained view moved within its mask refuses the move when a turning
    /// sprite's swept corners would cross an edge its own rectangle only
    /// touches.
    #[test]
    fn a_turning_sprite_is_clipped_by_the_square_it_sweeps_when_moved() {
        let mut scene = Scene::default();
        let mut sprite = turning_sprite(&mut scene, 800);
        sprite.content_mask = ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: Size {
                    width: ScaledPixels(120.),
                    height: ScaledPixels(400.),
                },
            },
        };
        scene.insert_primitive(sprite);
        let outer = [0.0, 0.0, 120.0, 400.0];
        assert!(
            !scene.clipped_only_inside(0..scene.paint_operations.len(), outer),
            "the swept corners reach past the right edge the rectangle only touches"
        );
    }

    /// A present that only turns a spinner damages the square its corners
    /// sweep, and nothing else.
    #[test]
    fn a_turning_sprite_damages_the_square_it_sweeps() {
        let mut scene = Scene::default();
        let mut sprite = turning_sprite(&mut scene, 800);
        sprite.content_mask = ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: Size {
                    width: ScaledPixels(1000.),
                    height: ScaledPixels(1000.),
                },
            },
        };
        scene.insert_primitive(sprite);
        scene.insert_primitive(opaque_quad());
        scene.finish();
        scene.advance_time_animations();
        let mut damage = Vec::new();
        assert!(scene.time_animation_damage(device_viewport(1000, 1000), scene.last_advanced_at(), &mut damage));
        // Centre (110, 210), half-diagonal 14.14, a pixel of slack.
        assert_eq!(damage, vec![device_rect(94, 194, 126, 226)]);
    }

    #[test]
    fn a_scaled_spinner_has_bounded_damage() {
        let mut scene = Scene::default();
        let mut spinner = turning_sprite(&mut scene, 800);
        spinner.transformation = TransformationMatrix::unit().scale(crate::size(1.5, 1.5));
        spinner.content_mask.bounds = Bounds::new(point(ScaledPixels(0.), ScaledPixels(0.)),
            crate::size(ScaledPixels(1000.), ScaledPixels(1000.)));
        let swept = super::swept_by_turning(&spinner.bounds, spinner.transformation);
        scene.insert_primitive(spinner);
        scene.finish();
        scene.advance_time_animations();
        let mut damage = Vec::new();
        assert!(scene.time_animation_damage(device_viewport(1000, 1000), scene.last_advanced_at(), &mut damage));
        assert_damage_covers(&damage, swept);
    }

    /// A stretched spinner turns about a pivot that a transition can move, and
    /// then its sweep moves too. One that only fades leaves it where it is.
    #[test]
    fn a_stretched_spinner_has_bounded_damage_unless_it_travels() {
        let now = gpui_scheduler::Instant::now();
        let fading = TimeTransition::new(now, std::time::Duration::from_secs(9)).opacity(0., 1.);
        let sliding = fading.offset(point(px(0.), px(9.)), Point::default());
        for (transition, bounded) in [(fading, true), (sliding, false)] {
            let mut scene = Scene::default();
            let mut spinner = turning_sprite(&mut scene, 700);
            spinner.transformation = TransformationMatrix::unit().scale(crate::size(1.5, 1.5));
            let id = scene.push_transition(SceneTransition { transition, scale_factor: 1., parent: 0 }).unwrap();
            scene.set_current_transition(id);
            scene.insert_monochrome_sprite(spinner);
            scene.finish();
            assert_eq!(scene.swept_by_loops(|_, _| {}).is_some(), bounded);
        }
    }

    #[test]
    fn clipped_spinners_do_not_keep_the_window_awake() {
        for count in [0, 1, 12] {
            let mut scene = Scene::default();
            for index in 0..count {
                let mut sprite = turning_sprite(&mut scene, 800);
                sprite.content_mask.bounds.origin.y = ScaledPixels(1000. + index as f32 * 40.);
                scene.insert_primitive(sprite);
            }
            scene.finish();
            assert!(!scene.has_time_animations());
        }
    }

    fn bouncing_quad(scene: &mut Scene, phase: f32) -> Quad {
        let animation = scene.push_quad_animation(QuadAnimation {
            opacity: None,
            offset: Some(
                OffsetCycle::bounce(
                    std::time::Duration::from_millis(1000),
                    0.55,
                    point(crate::px(0.), crate::px(-9.)),
                )
                .phase(phase)
                .scaled(2.0),
            ),
            background: opaque_quad().background,
            border_color: opaque_quad().border_color,
        });
        let bounds = Bounds {
            origin: point(ScaledPixels(100.), ScaledPixels(200.)),
            size: Size {
                width: ScaledPixels(8.),
                height: ScaledPixels(8.),
            },
        };
        Quad {
            bounds,
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: Size {
                        width: ScaledPixels(1000.),
                        height: ScaledPixels(1000.),
                    },
                },
            },
            background: opaque_quad().background.with_time_animation(animation),
            ..opaque_quad()
        }
    }

    #[test]
    fn an_offset_cycle_rests_outside_its_active_window_and_peaks_inside_it() {
        let cycle = OffsetCycle::bounce(std::time::Duration::from_secs(1), 0.5, point(crate::px(0.), crate::px(-4.)));
        assert!(cycle.rise_at(0.0).abs() < 1e-6);
        assert!((cycle.rise_at(0.25) - 1.0).abs() < 1e-6);
        assert!(cycle.rise_at(0.5).abs() < 1e-6);
        assert!(cycle.rise_at(0.8).abs() < 1e-6, "at rest for the rest of the period");
        let late = cycle.phase(-0.25);
        assert!((late.rise_at(0.5) - 1.0).abs() < 1e-6, "a negative phase starts later");
    }

    /// A bouncing quad is moved from where it was painted on every advance,
    /// by whole device pixels, never compounding, and only ever between its
    /// rest and its peak; its damage covers that whole span.
    #[test]
    fn an_offset_quad_moves_from_where_it_was_painted() {
        let mut scene = Scene::default();
        let quad = bouncing_quad(&mut scene, 0.0);
        scene.insert_primitive(quad);
        scene.finish();
        assert!(scene.has_time_animations());
        for _ in 0..5 {
            scene.advance_time_animations();
            let origin = scene.quads[0].bounds.origin;
            assert_eq!(origin.x, ScaledPixels(100.));
            assert!(origin.y.0 <= 200. && origin.y.0 >= 182., "out of its span: {origin:?}");
            assert_eq!(origin.y.0.fract(), 0., "moves by whole device pixels");
        }
        let mut damage = Vec::new();
        assert!(scene.time_animation_damage(device_viewport(1000, 1000), scene.last_advanced_at(), &mut damage));
        assert_eq!(damage, vec![device_rect(99, 181, 109, 209)]);
    }

    /// A bouncing quad inside a transition takes the transition's fade once
    /// per present, not compounded, and once the transition has landed away
    /// from where it was painted its damage follows it there.
    #[test]
    fn an_offset_quad_in_a_transition_neither_compounds_nor_loses_its_damage() {
        let landed_at = gpui_scheduler::Instant::now() - std::time::Duration::from_secs(1);
        let mut scene = Scene::default();
        let Some(transition) = scene.push_transition(SceneTransition {
            transition: TimeTransition::new(landed_at, std::time::Duration::from_millis(100))
                .offset(point(px(50.), px(0.)), point(px(50.), px(0.)))
                .opacity(0.5, 0.5),
            scale_factor: 2.0,
            parent: 0,
        }) else {
            panic!("a first transition always fits");
        };
        scene.set_current_transition(transition);
        let quad = bouncing_quad(&mut scene, 0.0);
        let painted_alpha = quad.background.solid.a;
        scene.insert_primitive(quad);
        scene.finish();
        for _ in 0..4 {
            scene.advance_time_animations();
            let alpha = scene.quads[0].background.solid.a;
            assert!((alpha - painted_alpha * 0.5).abs() < 1e-5, "the fade compounded to {alpha}");
            assert!(scene.quads[0].bounds.origin.x.0 >= 199.9, "moved with the transition");
        }
        let mut damage = Vec::new();
        assert!(scene.time_animation_damage(device_viewport(1000, 1000), scene.last_advanced_at(), &mut damage));
        assert_eq!(damage, vec![device_rect(199, 181, 209, 209)]);
    }

    /// A bouncing quad is ordered by every rectangle it passes through: a
    /// quad painted after it, which it only reaches at its peak, draws over
    /// it.
    #[test]
    fn an_offset_quad_is_ordered_by_the_span_it_moves_through() {
        let mut scene = Scene::default();
        let quad = bouncing_quad(&mut scene, 0.0);
        scene.insert_primitive(quad);
        let above = Bounds {
            origin: point(ScaledPixels(100.), ScaledPixels(183.)),
            size: Size {
                width: ScaledPixels(8.),
                height: ScaledPixels(4.),
            },
        };
        scene.insert_primitive(Quad {
            bounds: above,
            content_mask: ContentMask { bounds: above },
            ..opaque_quad()
        });
        scene.finish();
        let order = |y: f32| {
            scene
                .quads
                .iter()
                .find(|quad| quad.bounds.origin.y.0 == y)
                .map(|quad| quad.order)
        };
        assert!(order(183.) > order(200.), "the later quad must draw over the bounce's peak");
    }

    fn card_bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: Size {
                width: ScaledPixels(width),
                height: ScaledPixels(height),
            },
        }
    }

    /// An opaque card painted again inside nested rounded clips of its own
    /// rectangle takes the opaque prepass for each copy, so the copies
    /// beneath are rejected by the depth test instead of shaded in full; a
    /// quad reaching into a clip's antialiased edge or corner keeps the
    /// blended pass.
    #[test]
    fn opaque_quads_inside_rounded_clips_take_the_prepass_where_the_clips_cover_them() {
        let card = card_bounds(100., 50., 900., 700.);
        let mut scene = Scene::default();
        for parent in 0..3u32 {
            scene.rounded_clips.push(RoundedClipNode {
                bounds: card,
                corner_radii: Corners::all(ScaledPixels(24.)),
                parent,
                transition: 0,
                base_origin: Default::default(),
            });
        }
        let opaque = |bounds: Bounds<ScaledPixels>, radius: f32, clip: u32| Quad {
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::all(ScaledPixels(radius)),
            rounded_clip: clip,
            ..opaque_quad()
        };
        scene.insert_primitive(opaque(card, 24., 0));
        scene.insert_primitive(opaque(card, 24., 1));
        scene.insert_primitive(opaque(card, 24., 3));
        // Unrounded, flush with the clip's top-left corner: the arc cuts it.
        scene.insert_primitive(opaque(card_bounds(100., 50., 200., 700.), 0., 3));
        // Unrounded, well inside: covered throughout.
        scene.insert_primitive(opaque(card_bounds(200., 150., 300., 300.), 0., 3));
        scene.finish();

        let prepass: Vec<_> = scene.opaque_quad_indices.iter().copied().collect();
        let opaque_bounds = |index: u32| scene.quads[index as usize].bounds;
        assert_eq!(prepass.len(), 4, "the card thrice and the inner quad: {prepass:?}");
        assert!(prepass.iter().all(|&index| opaque_bounds(index).origin.x.0 != 100. || opaque_bounds(index).size.width.0 != 200.),
            "a quad the clip's corner arc cuts keeps the blended pass");
        let inner = scene.quads.iter().position(|quad| quad.bounds.size.width.0 == 300.).unwrap_or(usize::MAX) as u32;
        assert!(!scene.blended_quad_indices.contains(&inner), "a covered unrounded quad needs no blended edge");
    }

    /// A clip a transition moves can stop covering a quad that stands
    /// still, after the scene was partitioned; the quad keeps the blended
    /// pass.
    #[test]
    fn a_quad_under_a_moving_clip_keeps_the_blended_pass() {
        let mut scene = Scene::default();
        scene.rounded_clips.push(RoundedClipNode {
            bounds: card_bounds(0., 0., 100., 100.),
            corner_radii: Corners::all(ScaledPixels(20.)),
            parent: 0,
            transition: 1,
            base_origin: Default::default(),
        });
        let bounds = card_bounds(10., 10., 80., 80.);
        scene.insert_primitive(Quad {
            bounds,
            content_mask: ContentMask { bounds },
            rounded_clip: 1,
            ..opaque_quad()
        });
        scene.finish();
        assert!(scene.opaque_quad_indices.is_empty());
        assert_eq!(scene.blended_quad_indices, vec![0]);
    }

    /// The glyph sprite inserts build the same scene `insert_primitive` builds
    /// from the same sprites: culling, draw order, transition tagging and paint
    /// operations alike.
    #[test]
    fn glyph_sprite_inserts_match_insert_primitive() {
        fn subpixel(sprite: MonochromeSprite) -> SubpixelSprite {
            SubpixelSprite {
                rounded_clip: 0,
                clip_padding: 0,
                order: sprite.order,
                pad: sprite.pad,
                bounds: sprite.bounds,
                content_mask: sprite.content_mask,
                color: sprite.color,
                effect: sprite.effect,
                tile: sprite.tile,
                transformation: sprite.transformation,
            }
        }
        let started_at = gpui_scheduler::Instant::now();
        let offscreen = MonochromeSprite {
            bounds: Bounds {
                origin: point(ScaledPixels::from(50.), ScaledPixels::from(0.)),
                ..unit_bounds()
            },
            ..shimmering_glyph(0)
        };
        let shifted = MonochromeSprite {
            bounds: Bounds {
                origin: point(ScaledPixels::from(4.), ScaledPixels::from(2.)),
                ..unit_bounds()
            },
            ..shimmering_glyph(0)
        };
        let build = |fast: bool| {
            let mut scene = Scene::default();
            let insert = |scene: &mut Scene, sprite: MonochromeSprite| {
                if fast {
                    scene.insert_monochrome_sprite(sprite);
                    scene.insert_subpixel_sprite(subpixel(sprite));
                } else {
                    scene.insert_primitive(sprite);
                    scene.insert_primitive(subpixel(sprite));
                }
            };
            insert(&mut scene, shimmering_glyph(0));
            insert(&mut scene, offscreen);
            scene.insert_primitive(opaque_quad());
            let Some(transition) = scene.push_transition(rolling_in(started_at)) else {
                panic!("a first transition always fits");
            };
            scene.set_current_transition(transition);
            insert(&mut scene, shifted);
            scene.set_current_transition(0);
            scene.push_layer(unit_bounds());
            insert(&mut scene, shifted);
            scene.pop_layer();
            scene.finish();
            scene
        };
        let primitive = build(false);
        let fast = build(true);
        assert_eq!(fast.paint_operations.len(), primitive.paint_operations.len());
        assert_eq!(fast.monochrome_sprites.len(), 3);
        assert_eq!(fast.subpixel_sprites.len(), 3);
        let key = |order: DrawOrder, pad: u32, bounds: Bounds<ScaledPixels>| (order, pad, bounds);
        let monochrome = |scene: &Scene| {
            scene
                .monochrome_sprites
                .iter()
                .map(|sprite| key(sprite.order, sprite.pad, sprite.bounds))
                .collect::<Vec<_>>()
        };
        let subpixel_keys = |scene: &Scene| {
            scene
                .subpixel_sprites
                .iter()
                .map(|sprite| key(sprite.order, sprite.pad, sprite.bounds))
                .collect::<Vec<_>>()
        };
        assert_eq!(monochrome(&fast), monochrome(&primitive));
        assert_eq!(subpixel_keys(&fast), subpixel_keys(&primitive));
        assert_eq!(fast.quads[0].order, primitive.quads[0].order);
        assert_eq!(fast.transitioned.len(), primitive.transitioned.len());
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Surface,
}

/// How far primitives replayed from the last frame move, and the content
/// mask around them then and now: what a view drawn again elsewhere drew
/// moves with it, the mask edges it pushed itself move with it, and the
/// edges of the mask around it are the new mask's. See
/// [`crate::window::view_retention::moving::ViewMove`].
#[derive(Clone, Debug)]
pub(crate) struct SceneMove {
    pub(crate) delta: Point<ScaledPixels>,
    /// The edges of the mask around what moved, then and now.
    pub(crate) old_outer: [f32; 4],
    pub(crate) new_outer: [f32; 4],
    pub(crate) inherited_clip_depth: usize,
    pub(crate) inherited_clip: u32,
}

impl SceneMove {
    pub(crate) fn bounds(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        Bounds {
            origin: bounds.origin + self.delta,
            size: bounds.size,
        }
    }

    fn mask(&self, mask: &ContentMask<ScaledPixels>) -> ContentMask<ScaledPixels> {
        use crate::window::view_retention::moving::{rebase_edges, scaled_edges};
        let [left, top, right, bottom] = rebase_edges(
            scaled_edges(&mask.bounds),
            self.old_outer,
            self.new_outer,
            [self.delta.x.0, self.delta.y.0],
        );
        ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(left), ScaledPixels(top)),
                size: crate::size(ScaledPixels(right - left), ScaledPixels(bottom - top)),
            },
        }
    }

    fn move_primitive(&self, primitive: &mut Primitive) {
        match primitive {
            Primitive::Shadow(shadow) => {
                shadow.bounds = self.bounds(shadow.bounds);
                shadow.element_bounds = self.bounds(shadow.element_bounds);
                shadow.content_mask = self.mask(&shadow.content_mask);
            }
            Primitive::Quad(quad) => {
                quad.bounds = self.bounds(quad.bounds);
                quad.content_mask = self.mask(&quad.content_mask);
            }
            Primitive::Path(path) => {
                let content_mask = self.mask(&path.paint.content_mask);
                path.translate(self.delta, content_mask);
            }
            Primitive::Underline(underline) => {
                underline.bounds = self.bounds(underline.bounds);
                underline.content_mask = self.mask(&underline.content_mask);
            }
            Primitive::MonochromeSprite(sprite) => {
                sprite.bounds = self.bounds(sprite.bounds);
                sprite.content_mask = self.mask(&sprite.content_mask);
                if sprite.effect.kind == SpriteEffect::SHIMMER_KIND {
                    sprite.effect.origin = sprite.effect.origin + self.delta;
                }
                sprite.transformation = self.transformation(sprite.transformation);
            }
            Primitive::SubpixelSprite(sprite) => {
                sprite.bounds = self.bounds(sprite.bounds);
                sprite.content_mask = self.mask(&sprite.content_mask);
                if sprite.effect.kind == SpriteEffect::SHIMMER_KIND {
                    sprite.effect.origin = sprite.effect.origin + self.delta;
                }
                sprite.transformation = self.transformation(sprite.transformation);
            }
            Primitive::PolychromeSprite(sprite) => {
                sprite.bounds = self.bounds(sprite.bounds);
                sprite.content_mask = self.mask(&sprite.content_mask);
            }
            Primitive::Surface(surface) => {
                surface.bounds = self.bounds(surface.bounds);
                surface.content_mask = self.mask(&surface.content_mask);
            }
        }
    }

    /// A sprite's transformation, which maps scene positions, moved: it is
    /// conjugated with the move, `T(d) * M * T(-d)`.
    fn transformation(&self, matrix: TransformationMatrix) -> TransformationMatrix {
        if matrix == TransformationMatrix::unit() {
            return matrix;
        }
        let [dx, dy] = [self.delta.x.0, self.delta.y.0];
        let [[a, b], [c, d]] = matrix.rotation_scale;
        let [tx, ty] = matrix.translation;
        TransformationMatrix {
            rotation_scale: matrix.rotation_scale,
            translation: [tx + dx - (a * dx + b * dy), ty + dy - (c * dx + d * dy)],
        }
    }
}

/// The box a primitive can draw into: its bounds, for a drop shadow the blur
/// around them, and for an inset shadow the element it shades.
pub(crate) fn primitive_extent(primitive: &Primitive) -> Bounds<ScaledPixels> {
    match primitive {
        Primitive::Shadow(shadow) if shadow.inset != 0 => shadow.element_bounds,
        Primitive::Shadow(shadow) => {
            let margin = shadow.blur_radius * 3.;
            shadow.bounds.dilate(margin)
        }
        Primitive::MonochromeSprite(sprite) => monochrome_sprite_extent(sprite),
        primitive => *primitive.bounds(),
    }
}

/// `painted` carried along with a sprite a transition moved by `moved`, then
/// turned by `angle` about where that puts the sprite's `center`: the sprite
/// turns in place, wherever its painted transformation and the transition
/// put it, rather than orbiting the spot it was laid out at.
fn turned(
    painted: TransformationMatrix,
    moved: Point<ScaledPixels>,
    center: Point<ScaledPixels>,
    angle: f32,
) -> TransformationMatrix {
    let negate = |point: Point<ScaledPixels>| Point::new(ScaledPixels(-point.x.0), ScaledPixels(-point.y.0));
    let carried = TransformationMatrix::unit()
        .translate(moved)
        .compose(painted)
        .translate(negate(moved));
    let [[a, b], [c, d]] = carried.rotation_scale;
    let shown = Point::new(
        ScaledPixels(a * center.x.0 + b * center.y.0 + carried.translation[0]),
        ScaledPixels(c * center.x.0 + d * center.y.0 + carried.translation[1]),
    );
    TransformationMatrix::unit()
        .translate(shown)
        .rotate(Radians(angle))
        .translate(negate(shown))
        .compose(carried)
}

/// Where a monochrome sprite can draw: its rectangle, or for one that turns,
/// the square it sweeps.
fn monochrome_sprite_extent(sprite: &MonochromeSprite) -> Bounds<ScaledPixels> {
    if sprite.effect.animation & ROTATION_ANIMATION != 0 {
        swept_by_turning(&sprite.bounds, sprite.transformation)
    } else {
        sprite.bounds
    }
}

/// The square a sprite of `bounds`, drawn through `painted`, stays inside
/// while turning about its centre as shown: centred there, as far out as
/// its farthest transformed corner.
pub(crate) fn swept_by_turning(
    bounds: &Bounds<ScaledPixels>,
    painted: TransformationMatrix,
) -> Bounds<ScaledPixels> {
    let [[a, b], [c, d]] = painted.rotation_scale;
    let shown = |x: f32, y: f32| {
        (
            a * x + b * y + painted.translation[0],
            c * x + d * y + painted.translation[1],
        )
    };
    let center = bounds.center();
    let (center_x, center_y) = shown(center.x.0, center.y.0);
    let (left, top) = (bounds.left().0, bounds.top().0);
    let (right, bottom) = (bounds.right().0, bounds.bottom().0);
    let reach = [(left, top), (right, top), (left, bottom), (right, bottom)]
        .into_iter()
        .map(|(x, y)| {
            let (x, y) = shown(x, y);
            ((x - center_x).powi(2) + (y - center_y).powi(2)).sqrt()
        })
        .fold(0f32, f32::max);
    Bounds {
        origin: Point::new(ScaledPixels(center_x - reach), ScaledPixels(center_y - reach)),
        size: Size {
            width: ScaledPixels(reach * 2.0),
            height: ScaledPixels(reach * 2.0),
        },
    }
}

/// See [`Scene::glyph_watermark`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct GlyphWatermark {
    operations: usize,
    /// Monochrome and subpixel ones.
    sprites: [usize; 2],
}

/// A layer a paint operation starts: the bounds it orders what is in it by,
/// and the extent and content mask they were clipped from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layer {
    bounds: Bounds<ScaledPixels>,
    extent: Bounds<ScaledPixels>,
    mask: Bounds<ScaledPixels>,
}

enum PaintOperation {
    Primitive(u32),
    MonochromeSprite(u32),
    SubpixelSprite(u32),
    BackdropBlur(u32),
    NativeView(u32),
    StartLayer(u32),
    EndLayer,
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(PaintedPath),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Surface(PaintSurface),
}

#[expect(missing_docs)]
impl Primitive {
    pub(crate) fn rounded_clip(&self) -> u32 {
        match self {
            Self::Shadow(value) => value.rounded_clip,
            Self::Quad(value) => value.rounded_clip,
            Self::Path(value) => value.paint.rounded_clip,
            Self::Underline(value) => value.rounded_clip,
            Self::MonochromeSprite(value) => value.rounded_clip,
            Self::SubpixelSprite(value) => value.rounded_clip,
            Self::PolychromeSprite(value) => value.rounded_clip,
            Self::Surface(value) => value.rounded_clip,
        }
    }

    pub(crate) fn set_rounded_clip(&mut self, index: u32) {
        match self {
            Self::Shadow(value) => value.rounded_clip = index,
            Self::Quad(value) => value.rounded_clip = index,
            Self::Path(value) => value.paint.rounded_clip = index,
            Self::Underline(value) => value.rounded_clip = index,
            Self::MonochromeSprite(value) => value.rounded_clip = index,
            Self::SubpixelSprite(value) => value.rounded_clip = index,
            Self::PolychromeSprite(value) => value.rounded_clip = index,
            Self::Surface(value) => value.rounded_clip = index,
        }
    }

    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
        }
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.paint.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    blended_quad_indices: &'a [u32],
    blended_quad_indices_start: usize,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, PaintedPath>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites_iter: Peekable<slice::Iter<'a, MonochromeSprite>>,
    subpixel_sprites_start: usize,
    subpixel_sprites_iter: Peekable<slice::Iter<'a, SubpixelSprite>>,
    polychrome_sprites_start: usize,
    polychrome_sprites_iter: Peekable<slice::Iter<'a, PolychromeSprite>>,
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    backdrop_blurs_iter: Peekable<slice::Iter<'a, BackdropBlur>>,
    native_views_iter: Peekable<slice::Iter<'a, PaintNativeView>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            (self.paths_iter.peek().map(|q| q.order), PrimitiveKind::Path),
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
        ];
        orders_and_kinds.sort_by_key(|(order, kind)| (order.unwrap_or(u32::MAX), *kind));

        let first = orders_and_kinds[0];
        let second = orders_and_kinds[1];
        let (batch_kind, mut max_order_and_kind) = if let Some(first_order) = first.0 {
            // A blur at or below this batch's order runs before it; the next
            // one ends the batch, so nothing at or above its order is drawn
            // before the blur samples the framebuffer.
            while self
                .backdrop_blurs_iter
                .next_if(|blur| blur.order <= first_order)
                .is_some()
            {}
            // A native view is erased at its order in the same way, so it
            // ends the batch beneath it too.
            while self
                .native_views_iter
                .next_if(|native_view| native_view.order <= first_order)
                .is_some()
            {}
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };
        if let Some(blur) = self.backdrop_blurs_iter.peek() {
            max_order_and_kind = max_order_and_kind.min((blur.order, PrimitiveKind::Shadow));
        }
        if let Some(native_view) = self.native_views_iter.peek() {
            max_order_and_kind =
                max_order_and_kind.min((native_view.order, PrimitiveKind::Shadow));
        }

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;

                let blended_quad_indices_start = self.blended_quad_indices_start;
                let mut blended_quad_indices_end = blended_quad_indices_start;
                while self
                    .blended_quad_indices
                    .get(blended_quad_indices_end)
                    .is_some_and(|&quad_id| (quad_id as usize) < quads_end)
                {
                    blended_quad_indices_end += 1;
                }
                self.blended_quad_indices_start = blended_quad_indices_end;

                Some(PrimitiveBatch::Quads {
                    range: quads_start..quads_end,
                    blended_range: blended_quad_indices_start..blended_quad_indices_end,
                })
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| (path.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let texture_id = self.monochrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.monochrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.monochrome_sprites_iter.next();
                while self
                    .monochrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let texture_id = self.subpixel_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.subpixel_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.subpixel_sprites_iter.next();
                while self
                    .subpixel_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let texture_id = self.polychrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.polychrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_sprites_iter.next();
                while self
                    .polychrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads {
        range: Range<usize>,
        blended_range: Range<usize>,
    },
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads { range, .. } => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
        }
    }
}

/// One intersection in a rounded clip chain, in device coordinates.
#[derive(PartialEq, Default, Debug, Copy, Clone)]
#[repr(C)]
pub struct RoundedClipNode {
    /// The rectangle before rounding, independent of rectangular overflow masks.
    pub bounds: Bounds<ScaledPixels>,
    /// Radii clamped to the rectangle, in clockwise order.
    pub corner_radii: Corners<ScaledPixels>,
    /// One-based parent index, or zero for the outermost clip.
    pub parent: u32,
    /// The transition containing this clip, independent of its children.
    pub transition: u32,
    /// The unanimated origin, so advancing a transition never compounds offsets.
    pub base_origin: Point<ScaledPixels>,
}

#[derive(PartialEq, Default, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
    pub rounded_clip: u32,
    pub clip_padding: u32,
}

impl Quad {
    fn has_opaque_core(&self) -> bool {
        let zero = ScaledPixels(0.);
        // Glass content deliberately leaves the destination alpha of the
        // translucent surface beneath it untouched. The opaque pass blends
        // nothing and so would write alpha 1 over that surface, so glass quads
        // never take it, however solid their color is. A rounded clip is
        // checked by the scene (see `core_is_fully_covered`).
        !self.background.is_glass_content()
            && self
                .background
                .as_solid()
                .is_some_and(|solid| solid.a >= 1.0)
            && self.border_widths.top == zero
            && self.border_widths.right == zero
            && self.border_widths.bottom == zero
            && self.border_widths.left == zero
    }

    fn has_rounded_corners(&self) -> bool {
        let zero = ScaledPixels(0.);
        self.corner_radii.top_left != zero
            || self.corner_radii.top_right != zero
            || self.corner_radii.bottom_right != zero
            || self.corner_radii.bottom_left != zero
    }
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(PartialEq, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    pub wave_thickness: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
    pub rounded_clip: u32,
    pub clip_padding: u32,
}

impl Underline {
    /// Where it can draw, before its content mask.
    fn drawn_extent(&self) -> Bounds<ScaledPixels> {
        self.bounds.dilate(self.thickness)
    }
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

/// A frosted backdrop: what is drawn beneath `bounds` at the time the
/// renderer reaches `order`, blurred, its saturation scaled, and painted back
/// inside the rounded rect, the way a within-window `NSVisualEffectView`
/// treats the content behind it. Painted with
/// [`crate::Window::paint_backdrop_blur`].
#[derive(PartialEq, Debug, Copy, Clone)]
#[repr(C)]
pub struct BackdropBlur {
    /// The draw order the blur runs at, before every primitive of this order.
    pub order: DrawOrder,
    /// The gaussian's standard deviation.
    pub blur_radius: ScaledPixels,
    /// `1.0` keeps the backdrop's colour; above it the blurred backdrop is
    /// more vivid, as system materials make it.
    pub saturation: f32,
    /// How much of the effect replaces the unblurred backdrop, so that an
    /// element fading in or out fades its frost with it.
    pub opacity: f32,
    /// The rect the frosted backdrop fills.
    pub bounds: Bounds<ScaledPixels>,
    /// The mask the rect is clipped to.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The rect's rounding, matching the surface painted over it.
    pub corner_radii: Corners<ScaledPixels>,
}

/// Where a platform view shows through the scene. Painted by
/// [`crate::NativeView`] as an element.
///
/// The view sits beneath the window's rendered content, so the renderer
/// erases everything painted earlier within these bounds, and everything
/// painted later covers the view. The view is therefore treated as opaque.
/// The opening is the rect itself: rounded clips, element opacity and
/// transitions around the element don't apply to it.
#[derive(Clone, Copy, Debug)]
pub struct PaintNativeView {
    /// The view's position among the scene's other primitives.
    pub order: DrawOrder,
    /// The view these bounds belong to.
    pub id: NativeViewId,
    /// The hitbox that decides whether a mouse position reaches the view.
    pub hitbox_id: HitboxId,
    /// Where the view is laid out, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The clip applied to the view.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The color to show where the view has not caught up with these bounds,
    /// or a transparent color for none.
    pub background: Hsla,
}

#[derive(PartialEq, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub element_bounds: Bounds<ScaledPixels>,
    pub element_corner_radii: Corners<ScaledPixels>,
    /// 0 = drop shadow (rendered outside the element), 1 = inset shadow (rendered inside).
    pub inset: u32,
    pub pad: u32, // align to 8 bytes
    pub rounded_clip: u32,
    pub clip_padding: u32,
}

impl Shadow {
    /// Where it can draw, before its content mask. A drop shadow is blurred
    /// out to three radii past its bounds by the shader; an inset one, whose
    /// bounds are the hole it leaves, draws across the element.
    fn drawn_extent(&self) -> Bounds<ScaledPixels> {
        if self.inset != 0 {
            self.element_bounds
        } else {
            self.bounds.dilate(self.blur_radius * 3.)
        }
    }
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// Per-sprite highlight the text fragment shaders apply on top of the glyph
/// color, and what kind of mask the sprite's tile holds. The struct is embedded
/// in *every* [`MonochromeSprite`] and [`SubpixelSprite`], so it is
/// deliberately held to 64 bytes and the shaders early-out on a `kind` without
/// a band before reading it.
#[derive(PartialEq, Copy, Clone, Debug)]
#[repr(C)]
pub struct SpriteEffect {
    /// `0` for plain text, [`SpriteEffect::SHIMMER_KIND`] for the shimmer band,
    /// [`SpriteEffect::MASK_KIND`] for a tile that is not text at all.
    pub kind: u32,
    /// Where the band reaches full strength, as a fraction of `band_width`
    /// measured from the trailing edge. `0.5` is a symmetric band; values above
    /// it push the peak towards the leading edge, leaving a longer tail behind
    /// the sweep.
    pub peak: f32,
    /// Exponent applied to each side's smoothstep ramp. `1.0` is the plain
    /// smoothstep; larger values pull the highlight in towards the peak.
    pub falloff: f32,
    /// Fraction of the highlight withheld from the band's shoulders, so only
    /// the core reaches the full highlight color. `0.0` lights the whole band
    /// evenly.
    pub core_gain: f32,
    /// Point band offsets are measured from, in device pixels.
    pub origin: Point<ScaledPixels>,
    /// Half-width of the core, as a fraction of `band_width`.
    pub core_spread: f32,
    /// One more than the index of the [`ShimmerAnimation`] in the owning
    /// scene that moves `band_origin` with time, or `0` for a still band; or,
    /// with [`ROTATION_ANIMATION`] set, one more than the index of the
    /// [`RotationAnimation`] that turns the sprite. The shaders never read it
    /// (they see it as padding); the scene rewrites `band_origin`, or the
    /// sprite's transformation, from it before every present, so a sweeping
    /// shimmer or a turning spinner animates without its view drawing again.
    pub animation: u32,
    /// Color the band blends towards at full intensity.
    pub highlight_color: Hsla,
    /// Trailing edge of the highlight band, measured along `direction` from
    /// `origin`. Sweeping this past the projected extent of the text animates
    /// the shimmer.
    pub band_origin: f32,
    /// Width of the highlight band along `direction`.
    pub band_width: f32,
    /// Unit vector the band sweeps along, in y-down screen space. A CSS
    /// `linear-gradient(<angle>, ...)` maps to `(sin angle, -cos angle)`.
    pub direction: [f32; 2],
}

impl SpriteEffect {
    pub(crate) const SHIMMER_KIND: u32 = 1;
    /// The tile is an alpha mask that is not a glyph (today: a rasterized SVG).
    /// Windows renders text through DirectWrite's contrast and gamma ramp and
    /// its fragment shader reproduces that for every monochrome sprite; an
    /// icon's mask must be sampled as authored instead, or every
    /// partial-coverage pixel in it is lifted. The other backends apply no
    /// ramp, so for them this kind only means "no shimmer band".
    pub(crate) const MASK_KIND: u32 = 2;
}

/// How a sweeping shimmer band moves with time, kept beside the scene rather
/// than in [`SpriteEffect`] so every glyph in the window does not pay for it.
///
/// The band's trailing edge is `band_start + travel * sweep(t)`, where the
/// sweep runs from 0 to 1 over `period`, then holds past the end for the
/// `hold` fraction of the cycle.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ShimmerAnimation {
    /// Trailing edge at the start of a sweep, in device pixels along the
    /// effect's `direction`.
    pub band_start: f32,
    /// Distance the trailing edge covers in one sweep, in device pixels.
    pub travel: f32,
    pub period: std::time::Duration,
    pub hold: f32,
}

/// Set in a [`SpriteEffect::animation`] that names a [`RotationAnimation`]
/// rather than a [`ShimmerAnimation`]. The shaders never read the field.
pub(crate) const ROTATION_ANIMATION: u32 = 1 << 31;

#[derive(Clone, Copy, Debug)]
pub(crate) enum SpriteMotion {
    Rotation(RotationAnimation),
    Timed {
        transform: crate::TimedTransformation,
        rotation: Option<RotationAnimation>,
        scale_factor: f32,
    },
}

/// A continuous clockwise turn of one sprite about its centre, evaluated by
/// the scene before every present so a spinner turns without its view
/// drawing again. Painted inside [`crate::Window::with_rotation_animation`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RotationAnimation {
    /// How long one full turn takes.
    pub period: std::time::Duration,
}

impl RotationAnimation {
    fn current_angle(&self) -> f32 {
        time_animation_phase(self.period) * std::f32::consts::TAU
    }
}

/// A repeating opacity curve for quads, evaluated by the scene before every
/// present so the quads animate without their view drawing again.
///
/// `keyframes` are `(phase, opacity)` points over one cycle, in increasing
/// phase from `0.0` to `1.0`; opacity is interpolated linearly between them.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OpacityCycle {
    period: std::time::Duration,
    phase: f32,
    keyframes: [(f32, f32); 4],
}

impl OpacityCycle {
    /// A cycle of `period` through four `(phase, opacity)` keyframes.
    pub fn new(period: std::time::Duration, keyframes: [(f32, f32); 4]) -> Self {
        Self {
            period,
            phase: 0.0,
            keyframes,
        }
    }

    /// Fully visible for `interval`, then hidden for as long, over and over,
    /// becoming visible at `visible_since`: a text caret. A caret that moved
    /// or was typed at starts again from then.
    ///
    /// A window that shows only cycles like this presents once per step, and
    /// on platforms that can blink the quad themselves not even then.
    pub fn blink(interval: std::time::Duration, visible_since: gpui_scheduler::Instant) -> Self {
        let period = interval * 2;
        let epoch = *TIME_ANIMATION_EPOCH;
        let since_epoch = visible_since.saturating_duration_since(epoch).as_secs_f64()
            - epoch.saturating_duration_since(visible_since).as_secs_f64();
        let phase = if period.is_zero() { 0.0 } else { since_epoch / period.as_secs_f64() };
        Self::new(period, [(0.0, 1.0), (0.5, 1.0), (0.5, 0.0), (1.0, 0.0)])
            .phase((-phase).rem_euclid(1.0) as f32)
    }

    /// How long one run through the cycle takes.
    pub fn period(&self) -> std::time::Duration {
        self.period
    }

    /// Where this cycle is now, in `0..1`.
    pub fn current_phase(&self) -> f32 {
        (time_animation_phase(self.period) + self.phase).rem_euclid(1.0)
    }

    /// The opacities a cycle that only ever jumps holds, each with the phase
    /// it starts at, from phase zero. `None` for one that also fades.
    pub fn steps(&self) -> Option<smallvec::SmallVec<[(f32, f32); 4]>> {
        let mut steps = smallvec::smallvec![(0.0, self.keyframes[0].1)];
        for pair in self.keyframes.windows(2) {
            let ((start, from), (end, to)) = (pair[0], pair[1]);
            if from != to {
                if end > start {
                    return None;
                }
                steps.push((end, to));
            }
        }
        Some(steps)
    }

    /// Until this cycle's opacity next jumps, or `None` for one that fades.
    fn until_next_step(&self) -> Option<std::time::Duration> {
        // Bounds the wake for a cycle that never changes.
        const LONGEST: std::time::Duration = std::time::Duration::from_secs(60);
        let steps = self.steps()?;
        if steps.len() < 2 || self.period.is_zero() {
            return Some(LONGEST);
        }
        let phase = self.current_phase();
        let next = steps.iter().map(|step| step.0).find(|&start| start > phase).unwrap_or(1.0);
        Some(self.period.mul_f64(f64::from(next - phase)).min(LONGEST))
    }

    /// Offsets this cycle by a fraction of its period, so several quads can
    /// run the same curve out of step.
    pub fn phase(mut self, phase: f32) -> Self {
        self.phase = phase;
        self
    }

    /// Opacity at `phase` through the cycle (wrapped into `0..1`).
    pub fn opacity_at(&self, phase: f32) -> f32 {
        let phase = phase.rem_euclid(1.0);
        for pair in self.keyframes.windows(2) {
            let ((start, from), (end, to)) = (pair[0], pair[1]);
            if phase <= end {
                let progress = if end > start {
                    ((phase - start) / (end - start)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                return from + (to - from) * progress;
            }
        }
        self.keyframes[3].1
    }

    /// Opacity now, on the clock every time-animated primitive shares.
    pub fn current_opacity(&self) -> f32 {
        self.opacity_at(self.current_phase())
    }
}

static TIME_ANIMATION_EPOCH: std::sync::LazyLock<gpui_scheduler::Instant> =
    std::sync::LazyLock::new(gpui_scheduler::Instant::now);

/// How far through a cycle of `period` the shared animation clock is, in
/// `0..1`. Computed in `f64` so the phase does not step after long uptimes.
fn time_animation_phase(period: std::time::Duration) -> f32 {
    let period = period.as_secs_f64();
    if period <= 0.0 {
        return 0.0;
    }
    (TIME_ANIMATION_EPOCH.elapsed().as_secs_f64() / period).rem_euclid(1.0) as f32
}

/// A one-shot move and fade, evaluated by the scene before every present so
/// what it applies to animates without its view drawing again.
///
/// Everything painted inside [`crate::Window::with_time_transition`] is laid
/// out and painted at rest; the transition offsets it from there by
/// `from_offset` → `to_offset` and scales its opacity `from_opacity` →
/// `to_opacity`, both along `easing` over `duration` from `started_at`. The
/// fade can run over a sub-span of that progress (see
/// [`Self::opacity_span`]). Clipping stays where the element was painted,
/// so content can travel into or out of a clipped slot.
#[derive(Copy, Clone, Debug)]
pub struct TimeTransition {
    started_at: gpui_scheduler::Instant,
    duration: std::time::Duration,
    from_offset: Point<Pixels>,
    to_offset: Point<Pixels>,
    from_opacity: f32,
    to_opacity: f32,
    opacity_span: (f32, f32),
    opacity_exponent: f32,
    min_frame_interval: std::time::Duration,
    easing: fn(f32) -> f32,
}

impl TimeTransition {
    /// A transition of `duration` from `started_at` that, until configured,
    /// neither moves nor fades anything.
    pub fn new(started_at: gpui_scheduler::Instant, duration: std::time::Duration) -> Self {
        Self {
            started_at,
            duration,
            from_offset: Point::default(),
            to_offset: Point::default(),
            from_opacity: 1.0,
            to_opacity: 1.0,
            opacity_span: (0.0, 1.0),
            opacity_exponent: 1.0,
            min_frame_interval: std::time::Duration::ZERO,
            easing: |progress| progress,
        }
    }

    /// Travel from `from` to `to`, relative to where the content was painted.
    pub fn offset(mut self, from: Point<Pixels>, to: Point<Pixels>) -> Self {
        self.from_offset = from;
        self.to_offset = to;
        self
    }

    /// Fade from `from` to `to`, multiplied into the painted opacity.
    pub fn opacity(mut self, from: f32, to: f32) -> Self {
        self.from_opacity = from;
        self.to_opacity = to;
        self
    }

    /// Apply a power ease-out to opacity after the shared easing curve.
    pub fn opacity_exponent(mut self, exponent: f32) -> Self {
        if exponent.is_finite() && exponent > 0.0 {
            self.opacity_exponent = exponent;
        }
        self
    }

    /// Limit presentations requested by this transition alone. Faster
    /// animations and content updates still sample it at the current time.
    pub fn min_frame_interval(mut self, interval: std::time::Duration) -> Self {
        self.min_frame_interval = interval;
        self
    }

    /// Run the fade over this fraction of the transition's progress rather
    /// than all of it, so an outgoing copy can be gone before an incoming one
    /// arrives.
    pub fn opacity_span(mut self, start: f32, end: f32) -> Self {
        self.opacity_span = (start, end);
        self
    }

    /// The curve both the offset and the fade follow, from linear progress in
    /// `0..=1` to eased progress.
    pub fn easing(mut self, easing: fn(f32) -> f32) -> Self {
        self.easing = easing;
        self
    }

    /// Whether the transition has landed by `now` and rests where it was
    /// painted: no offset, full opacity. An easing that does not end at 1,
    /// or a fade span that ends past the transition, leaves the content short
    /// of its endpoints, so it does not rest there.
    pub(crate) fn rests_at_identity_by(&self, now: gpui_scheduler::Instant) -> bool {
        self.ends_at() <= now
            && self.to_offset == Point::default()
            && self.to_opacity == 1.0
            && self.opacity_span.1 <= 1.0
            && (self.easing)(1.0) == 1.0
    }

    /// When the transition lands.
    pub fn ends_at(&self) -> gpui_scheduler::Instant {
        self.started_at + self.duration
    }

    /// Linear progress at `now`, in `0..=1`.
    pub fn progress_at(&self, now: gpui_scheduler::Instant) -> f32 {
        let duration = self.duration.as_secs_f32();
        if duration <= 0.0 {
            return 1.0;
        }
        (now.saturating_duration_since(self.started_at).as_secs_f32() / duration).clamp(0.0, 1.0)
    }

    /// Offset from the painted position at `now`.
    pub fn offset_at(&self, now: gpui_scheduler::Instant) -> Point<Pixels> {
        let eased = (self.easing)(self.progress_at(now));
        self.from_offset + (self.to_offset - self.from_offset) * eased
    }

    /// Opacity factor at `now`.
    pub fn opacity_at(&self, now: gpui_scheduler::Instant) -> f32 {
        let (start, end) = self.opacity_span;
        let progress = self.progress_at(now);
        let span_progress = if end > start {
            ((progress - start) / (end - start)).clamp(0.0, 1.0)
        } else if progress >= end {
            1.0
        } else {
            0.0
        };
        let mut eased = (self.easing)(span_progress);
        if self.opacity_exponent != 1.0 {
            eased = 1.0 - (1.0 - eased.clamp(0.0, 1.0)).powf(self.opacity_exponent);
        }
        self.from_opacity + (self.to_opacity - self.from_opacity) * eased
    }
}

/// A presentation-time transition attached to glyphs by their UTF-8 cluster start.
#[derive(Clone, Debug)]
pub struct GlyphFade {
    /// Byte offsets in the complete styled text, including newline bytes.
    pub range: std::ops::Range<usize>,
    /// Multiplies the foreground opacity without changing shaping or hit testing.
    pub transition: TimeTransition,
}

/// A [`TimeTransition`] as the scene applies it: offsets in device pixels.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SceneTransition {
    pub transition: TimeTransition,
    pub scale_factor: f32,
    /// The transition this one was pushed inside, or `0`. Its offset adds to
    /// this one's and its opacity multiplies in, so a label rolling inside a
    /// row that slides moves with both.
    pub parent: u32,
}

impl SceneTransition {
    fn offset_at(&self, now: gpui_scheduler::Instant) -> Point<ScaledPixels> {
        self.transition.offset_at(now).scale(self.scale_factor)
    }
}

/// The transition id a primitive carries, or `0`.
fn primitive_transition(primitive: &Primitive) -> u32 {
    match primitive {
        Primitive::MonochromeSprite(MonochromeSprite { pad, .. })
        | Primitive::SubpixelSprite(SubpixelSprite { pad, .. })
        | Primitive::PolychromeSprite(PolychromeSprite { pad, .. })
        | Primitive::Underline(Underline { clip_padding: pad, .. })
        | Primitive::Shadow(Shadow { pad, .. }) => *pad,
        Primitive::Quad(quad) => quad.background.time_transition(),
        Primitive::Path(_) | Primitive::Surface(_) => 0,
    }
}

fn set_primitive_transition(primitive: &mut Primitive, transition: u32) {
    match primitive {
        Primitive::MonochromeSprite(MonochromeSprite { pad, .. })
        | Primitive::SubpixelSprite(SubpixelSprite { pad, .. })
        | Primitive::PolychromeSprite(PolychromeSprite { pad, .. })
        | Primitive::Underline(Underline { clip_padding: pad, .. })
        | Primitive::Shadow(Shadow { pad, .. }) => *pad = transition,
        Primitive::Quad(quad) => {
            quad.background = quad.background.with_time_transition(transition);
        }
        Primitive::Path(_) | Primitive::Surface(_) => {}
    }
}

/// A primitive moved by a transition, with what it was painted as so every
/// present computes its state from rest rather than from the last present.
#[derive(Copy, Clone, Debug)]
struct TransitionedPrimitive {
    transition: u32,
    target: TransitionTarget,
}

#[derive(Copy, Clone, Debug)]
enum TransitionTarget {
    MonochromeSprite { index: u32, origin: Point<ScaledPixels>, alpha: f32 },
    SubpixelSprite { index: u32, origin: Point<ScaledPixels>, alpha: f32 },
    PolychromeSprite { index: u32, origin: Point<ScaledPixels>, opacity: f32 },
    Underline { index: u32, origin: Point<ScaledPixels>, alpha: f32 },
    Shadow {
        index: u32,
        origin: Point<ScaledPixels>,
        element_origin: Point<ScaledPixels>,
        alpha: f32,
    },
    Quad {
        index: u32,
        origin: Point<ScaledPixels>,
        background: Background,
        border_color: Hsla,
    },
}

/// A quad whose background and border fade with an [`OpacityCycle`], whose
/// position moves with an [`OffsetCycle`], or both; the colors are the ones
/// it was painted with at full cycle opacity.
#[derive(Copy, Clone, Debug)]
pub(crate) struct QuadAnimation {
    pub opacity: Option<OpacityCycle>,
    pub offset: Option<ScaledOffsetCycle>,
    pub background: Background,
    pub border_color: Hsla,
}

/// A blinking quad that a platform shows itself; see
/// [`crate::PlatformWindow::shows_lifted_quads`].
#[derive(Copy, Clone, Debug)]
pub struct LiftedQuad {
    /// Where it is in the scene, and its background there.
    index: u32,
    painted: Background,
    /// The device pixels it fills, with its clip applied.
    pub bounds: Bounds<DevicePixels>,
    /// Its color, which is opaque.
    pub color: Hsla,
    /// When it is visible: every step is at opacity 0 or 1.
    pub cycle: OpacityCycle,
}

/// A repeating move out to a peak offset and back: a raised cosine over the
/// first `active` fraction of each `period`, at rest for the remainder. A
/// bouncing loader's dots are each one, out of step by their `phase`.
/// Painted inside [`crate::Window::with_offset_cycle`], it moves quads
/// without their view drawing again.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OffsetCycle {
    period: std::time::Duration,
    phase: f32,
    active: f32,
    peak: Point<Pixels>,
}

impl OffsetCycle {
    /// Out to `peak` and back over the first `active` fraction (clamped to
    /// `0..=1`) of every `period`.
    pub fn bounce(period: std::time::Duration, active: f32, peak: Point<Pixels>) -> Self {
        Self {
            period,
            phase: 0.0,
            active: active.clamp(0.0, 1.0),
            peak,
        }
    }

    /// Offsets this cycle by a fraction of its period: with a negative
    /// phase it starts that much later.
    pub fn phase(mut self, phase: f32) -> Self {
        self.phase = phase;
        self
    }

    /// How far out the cycle is at `phase` of its period, from `0.0` at rest
    /// to `1.0` at the peak.
    pub fn rise_at(&self, phase: f32) -> f32 {
        let phase = (phase + self.phase).rem_euclid(1.0);
        if self.active <= 0.0 || phase >= self.active {
            return 0.0;
        }
        (1.0 - (phase / self.active * std::f32::consts::TAU).cos()) * 0.5
    }

    pub(crate) fn scaled(self, scale_factor: f32) -> ScaledOffsetCycle {
        ScaledOffsetCycle {
            cycle: self,
            peak: self.peak.scale(scale_factor),
        }
    }
}

/// A quad an [`OffsetCycle`] moves; see `Scene::offset_quads`.
#[derive(Copy, Clone, Debug)]
struct OffsetQuad {
    index: u32,
    painted_origin: Point<ScaledPixels>,
    rest_origin: Point<ScaledPixels>,
}

/// An [`OffsetCycle`] with its peak in device pixels, as a scene keeps it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ScaledOffsetCycle {
    cycle: OffsetCycle,
    peak: Point<ScaledPixels>,
}

impl ScaledOffsetCycle {
    /// Where the cycle has moved its quads now, snapped to whole device
    /// pixels so a moving quad keeps the size it rasterizes at.
    fn current_displacement(&self) -> Point<ScaledPixels> {
        let rise = self.cycle.rise_at(time_animation_phase(self.cycle.period));
        Point::new(
            ScaledPixels((self.peak.x.0 * rise).round()),
            ScaledPixels((self.peak.y.0 * rise).round()),
        )
    }

    /// Every rectangle `bounds` passes through, moved from `painted_origin`
    /// (or where `bounds` is, when that is not known) out to the peak.
    fn swept(
        &self,
        bounds: &Bounds<ScaledPixels>,
        painted_origin: Option<Point<ScaledPixels>>,
    ) -> Bounds<ScaledPixels> {
        let rest = Bounds {
            origin: painted_origin.unwrap_or(bounds.origin),
            size: bounds.size,
        };
        let peak = Bounds {
            origin: rest.origin
                + Point::new(
                    ScaledPixels(self.peak.x.0.round()),
                    ScaledPixels(self.peak.y.0.round()),
                ),
            size: rest.size,
        };
        rest.union(&peak)
    }
}

// Every glyph in the window carries one of these, and the four shader backends
// mirror the layout by hand, so growing it is a decision rather than an
// accident. `pad` exists to keep this assertion true.
const _: () = assert!(std::mem::size_of::<SpriteEffect>() == 64);

impl Default for SpriteEffect {
    fn default() -> Self {
        Self {
            kind: 0,
            peak: 0.5,
            falloff: 1.0,
            core_gain: 0.0,
            origin: Point::default(),
            core_spread: 0.5,
            animation: 0,
            highlight_color: Hsla::default(),
            band_origin: 0.0,
            band_width: 0.0,
            direction: [1.0, 0.0],
        }
    }
}

#[derive(PartialEq, Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub effect: SpriteEffect,
    pub transformation: TransformationMatrix,
    pub rounded_clip: u32,
    pub clip_padding: u32,
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(PartialEq, Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub effect: SpriteEffect,
    pub transformation: TransformationMatrix,
    pub rounded_clip: u32,
    pub clip_padding: u32,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(PartialEq, Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub rounded_clip: u32,
    pub clip_padding: u32,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub image_buffer: objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>,
    pub rounded_clip: u32,
    pub clip_padding: u32,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// Identifies a [`crate::Hitbox`] within its window.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct HitboxId(pub(crate) u64);

impl HitboxId {
    pub(crate) const FIRST: Self = Self(0);

    pub(crate) fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }

    /// A placeholder for tests where the identity of the hitbox does not matter.
    #[cfg(any(test, feature = "test-support"))]
    pub const fn placeholder() -> Self {
        Self::FIRST
    }
}

/// Identifies a [`crate::NativeView`] within its window.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeViewId(u64);

impl NativeViewId {
    pub(crate) const FIRST: Self = Self(0);

    pub(crate) fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// Makes an ID for a test that needs one without a window to attach a view to.
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_test(id: u64) -> Self {
        Self(id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathPaint {
    /// The path's bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Background,
    pub even_odd: PaddedBool32,
    /// One-based index into [`Scene::rounded_clips`], or zero for no mask.
    pub rounded_clip: u32,
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(PartialEq))]
#[expect(missing_docs)]
pub struct PaintedPath {
    pub(crate) order: DrawOrder,
    pub(crate) bounds: Bounds<ScaledPixels>,
    tiles: Rc<PathTiles>,
    pub(crate) paint: PathPaint,
}

#[expect(missing_docs)]
impl PaintedPath {
    /// Whether it is `other`, drawn again from the last frame. One tiled
    /// anew counts as another, whatever its curves.
    fn draws_the_same(&self, other: &Self) -> bool {
        self.order == other.order && self.paint == other.paint && Rc::ptr_eq(&self.tiles, &other.tiles)
    }

    /// Bins `path` into tiles, to be filled with `color` within `content_mask`.
    pub fn new(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        let content_mask = content_mask.scale(scale_factor);
        let mut tiles = path.bin(scale_factor);
        tiles.retain_visible(content_mask.bounds);
        let paint = PathPaint {
            bounds: tiles.bounds(),
            content_mask,
            color,
            even_odd: path.even_odd().into(),
            rounded_clip: 0,
        };
        Self {
            order: 0,
            bounds: tiles.painted_bounds(),
            tiles: Rc::new(tiles),
            paint,
        }
    }

    pub fn order(&self) -> DrawOrder {
        self.order
    }

    /// The device pixels the path may paint, before its content mask.
    pub fn bounds(&self) -> Bounds<ScaledPixels> {
        self.bounds
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        &self.paint.content_mask
    }

    pub fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
        self.bounds.intersect(&self.paint.content_mask.bounds)
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.tiles().len()
    }

    pub fn append_to(
        &self,
        paints: &mut Vec<PathPaint>,
        curves: &mut Vec<PathCurve>,
        tiles: &mut Vec<PathTile>,
    ) {
        let paint_index = paints.len() as u32;
        let curve_start = curves.len() as u32;
        paints.push(self.paint);
        curves.extend_from_slice(self.tiles.curves());
        tiles.extend(self.tiles.tiles().iter().map(|tile| PathTile {
            paint: paint_index,
            curve_start: curve_start + tile.curve_start,
            ..*tile
        }));
    }

    /// Moves the path by `delta` and gives it `content_mask`. The tiles were
    /// culled against the mask the path was painted with, so one that a wider
    /// mask would show is not drawn until the path is painted again.
    pub(crate) fn translate(
        &mut self,
        delta: Point<ScaledPixels>,
        content_mask: ContentMask<ScaledPixels>,
    ) {
        self.bounds.origin = self.bounds.origin + delta;
        self.paint.bounds.origin = self.paint.bounds.origin + delta;
        self.paint.content_mask = content_mask;
        if delta != Point::default() {
            self.tiles = Rc::new(self.tiles.translated(point(delta.x.0, delta.y.0)));
        }
    }
}

impl From<PaintedPath> for Primitive {
    fn from(path: PaintedPath) -> Self {
        Primitive::Path(path)
    }
}

#[cfg(test)]
mod glyph_drop_diagnostic_tests {
    use super::{GLYPH_NEAR_MISS_PIXELS, mask_miss_distances};
    use crate::{Bounds, ScaledPixels, point, size};

    fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    /// The diagnostic is only useful if it separates a clip edge cutting into a line of text
    /// from the line above a scroll viewport. Both are "culled by the content mask", both can
    /// miss by well under a pixel, and only the first is a bug -- so distance alone is not
    /// enough, the axis carries the signal.
    #[test]
    fn horizontal_near_misses_are_distinguished_from_scroll_edges() {
        let mask = bounds(100., 100., 400., 200.);

        // A clip edge landing inside a line of text: overlaps vertically, misses horizontally
        // by a hair. This is the case worth waking someone up for.
        for glyph in [bounds(99.4, 150., 0.5, 10.), bounds(500.1, 150., 8., 10.)] {
            let (horizontal, vertical) = mask_miss_distances(&glyph, &mask);
            assert!(
                horizontal > 0.0 && horizontal < GLYPH_NEAR_MISS_PIXELS && vertical == 0.0,
                "{glyph:?} should read as a horizontal near miss, got {horizontal}x / {vertical}y"
            );
        }

        // The line just above or below a scroll viewport. Misses by a hair too, but vertically,
        // and is supposed to be invisible. A transcript emits hundreds of these per second, so
        // reporting them would bury the case above.
        for glyph in [bounds(150., 90., 8., 9.), bounds(150., 300.5, 8., 10.)] {
            let (horizontal, vertical) = mask_miss_distances(&glyph, &mask);
            assert_eq!(horizontal, 0.0, "{glyph:?} does not miss horizontally at all");
            assert!(vertical > 0.0, "{glyph:?} is a scroll-edge cull");
        }

        // The commonest shape in a real transcript: the line above the viewport ends exactly
        // on the mask's top edge, so the intersection is empty and it is dropped while missing
        // by zero on both axes. It must NOT read as horizontal, or every scrolling frame
        // reports hundreds of false positives.
        let (horizontal, vertical) = mask_miss_distances(&bounds(150., 91., 8., 9.), &mask);
        assert_eq!((horizontal, vertical), (0.0, 0.0));

        // Scrolled well out of the viewport: correctly culled, far away on both counts.
        let (_, vertical) = mask_miss_distances(&bounds(150., -400., 8., 10.), &mask);
        assert!(vertical >= GLYPH_NEAR_MISS_PIXELS);

        // Exactly touching an edge yields an empty intersection and so is dropped, with a zero
        // miss. That is the most suspicious geometry of all and must not read as "far away".
        assert_eq!(mask_miss_distances(&bounds(92., 150., 8., 10.), &mask).0, 0.0);
        assert_eq!(mask_miss_distances(&bounds(150., 150., 8., 10.), &mask), (0.0, 0.0));
    }
}
