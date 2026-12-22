use crate::{
    AbsoluteLength, App, Bounds, DefiniteLength, Edges, GridTemplate, Length, Pixels, Point, Size,
    Style, Window, size,
    util::{
        CapacityShrink, MIN_RETAINED_CAPACITY, ceil_to_device_pixel, round_half_toward_zero,
        round_stroke_to_device_pixel, round_to_device_pixel,
    },
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use smallvec::{SmallVec, smallvec};
use std::{fmt::Debug, ops::Range};
use taffy::{
    TaffyTree, TraversePartialTree as _,
    geometry::{Point as TaffyPoint, Rect as TaffyRect, Size as TaffySize},
    prelude::{max_content, min_content},
    style::AvailableSpace as TaffyAvailableSpace,
    tree::NodeId,
};

mod retained_nodes;

pub(crate) use retained_nodes::{Adopted, RetentionCounts};
#[cfg(test)]
pub(crate) use retained_nodes::LINGERING_NODES;

#[cfg(feature = "stacker")]
type StackSafe<T> = stacksafe::StackSafe<T>;
#[cfg(not(feature = "stacker"))]
type StackSafe<T> = T;

type MeasureFn =
    dyn FnMut(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>;
type NodeMeasureFn = StackSafe<Box<MeasureFn>>;

struct NodeContext {
    measure: NodeMeasureFn,
}
pub(crate) struct TaffyLayoutEngine {
    taffy: TaffyTree<NodeContext>,
    retention: retained_nodes::LayoutRetention,
    absolute_layout_bounds: FxHashMap<LayoutId, Bounds<Pixels>>,
    /// Unrounded absolute border-box top-left per-node coordinate in device pixels.
    absolute_outer_origins: FxHashMap<LayoutId, Point<f32>>,
    computed_layouts: FxHashSet<LayoutId>,
    /// Nodes laid out this frame as the root of a tree while they are a
    /// child in another, as a view built at its bounds is: Taffy placed
    /// them at the origin, and the element offset they are prepainted at
    /// places them, so their bounds do not add their parents' origins.
    detached_layouts: FxHashSet<LayoutId>,
    /// Where the nodes of a tree, by its root, are drawn, if
    /// [`Self::lay_out_again_in_place`] left some of them somewhere else and
    /// the tree was not laid out where it is drawn, or drawn where it is laid
    /// out, since.
    drawn_layouts: FxHashMap<LayoutId, FxHashMap<LayoutId, [f32; 4]>>,
    layout_bounds_scratch_space: Vec<LayoutId>,
    /// Nodes the last cleared frame held, and the most any frame has held
    /// since the tree was last built. `TaffyTree::clear` empties its node
    /// slotmaps but keeps their capacity, which is at least the high-water
    /// mark, so one elaborate frame sizes them for the life of the window
    /// unless [`Self::reclaim_idle_capacity`] rebuilds the tree.
    last_frame_node_count: usize,
    node_high_water: usize,
    low_use: CapacityShrink,
}

const EXPECT_MESSAGE: &str = "we should avoid taffy layout errors by construction if possible";

impl TaffyLayoutEngine {
    pub(crate) fn new() -> Self {
        let mut taffy = TaffyTree::new();
        taffy.disable_rounding();
        TaffyLayoutEngine {
            taffy,
            retention: retained_nodes::LayoutRetention::default(),
            absolute_layout_bounds: FxHashMap::default(),
            absolute_outer_origins: FxHashMap::default(),
            computed_layouts: FxHashSet::default(),
            detached_layouts: FxHashSet::default(),
            drawn_layouts: FxHashMap::default(),
            layout_bounds_scratch_space: Vec::new(),
            last_frame_node_count: 0,
            node_high_water: 0,
            low_use: CapacityShrink::default(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.node_high_water = self.node_high_water.max(self.taffy.total_node_count());
        let transient = self.transient_count();
        self.release_unclaimed_nodes();
        // The tree also held kept nodes this frame did not claim, which were
        // just released; the frame itself used what is left plus its
        // transient nodes.
        self.last_frame_node_count = self.taffy.total_node_count() + transient;
        self.absolute_layout_bounds.clear();
        self.absolute_outer_origins.clear();
        self.computed_layouts.clear();
        self.detached_layouts.clear();
        self.drawn_layouts.clear();
    }

    /// Rebuilds the cleared tree at twice the last frame's node count, for a
    /// window that has stopped drawing, when it has held more than that.
    ///
    /// Layout ids are handed out while a draw requests layout and consumed by
    /// that same draw's prepaint, and only the retained nodes' records keep
    /// one across draws; they are dropped with the tree, so between draws no
    /// id names a node in the new tree and replacing it is safe. The next
    /// frame lays out afresh, as every frame did before nodes were kept. The
    /// doubled capacity is the headroom the per-frame collections keep, so
    /// the frame still on screen redraws without reallocating. Returns
    /// whether it rebuilt.
    pub(crate) fn reclaim_idle_capacity(&mut self) -> bool {
        let target = self
            .last_frame_node_count
            .saturating_mul(2)
            .max(MIN_RETAINED_CAPACITY);
        self.rebuild(target)
    }

    /// Rebuilds the cleared tree like [`Self::reclaim_idle_capacity`] once
    /// `SHRINK_AFTER_FRAMES` frames in a row have used at most half of it,
    /// sized to twice the most any of them used.
    ///
    /// A window that never stops drawing, such as one with a blinking caret
    /// or a spinner, is never quiet for long enough to reclaim, so the tree
    /// would keep the largest frame it ever laid out. The next frame lays
    /// out afresh, which is one full layout per shrink. Returns whether it
    /// rebuilt.
    pub(crate) fn shrink_after_low_use(&mut self) -> bool {
        match self
            .low_use
            .record(self.last_frame_node_count, self.node_high_water)
        {
            Some(target) => self.rebuild(target),
            None => false,
        }
    }

    fn rebuild(&mut self, target: usize) -> bool {
        if self.node_high_water <= target {
            return false;
        }
        self.low_use = CapacityShrink::default();
        let mut taffy = TaffyTree::with_capacity(target);
        taffy.disable_rounding();
        self.taffy = taffy;
        self.retention.forget_all();
        self.node_high_water = target;
        self.absolute_layout_bounds.shrink_to(target);
        self.absolute_outer_origins.shrink_to(target);
        self.computed_layouts.shrink_to(target);
        self.detached_layouts.shrink_to(target);
        self.drawn_layouts.shrink_to(target);
        // Emptied by every recompute that fills it, so between draws it holds
        // only the capacity of the largest subtree ever walked.
        self.layout_bounds_scratch_space.shrink_to(target);
        true
    }

    /// Drops every kept node so the next frame lays out from scratch, which
    /// tests use to compare a retained layout with a fresh one. Safe between
    /// draws for the reason [`Self::reclaim_idle_capacity`] gives.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn clear_layout_cache(&mut self) {
        let mut taffy = TaffyTree::new();
        taffy.disable_rounding();
        self.taffy = taffy;
        self.retention.forget_all();
    }

    #[cfg(test)]
    fn node_high_water(&self) -> usize {
        self.node_high_water
    }

    /// The retained layout work done since the last [`Self::reset_retention_counts`].
    pub(crate) fn retention_counts(&self) -> RetentionCounts {
        self.retention.counts
    }

    pub(crate) fn restore_retention_counts(&mut self, counts: RetentionCounts) {
        self.retention.counts = counts;
    }

    pub(crate) fn reset_retention_counts(&mut self) {
        self.retention.counts = RetentionCounts::default();
    }

    /// How many nodes the tree holds, retained and transient alike.
    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.taffy.total_node_count()
    }

    /// Treats any `auto` dimension of the given node's style as filling `size`.
    ///
    /// This is applied to window roots before layout so they behave like the
    /// root element on the web, which stretches to fill the initial containing
    /// block (the viewport) unless given an explicit size. Explicitly styled
    /// dimensions are preserved.
    pub(crate) fn stretch_auto_size_to_fill(
        &mut self,
        id: LayoutId,
        size: Size<Pixels>,
        scale_factor: f32,
    ) {
        self.stretch_retained_auto_size_to_fill(id, size, scale_factor);
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn count_all_children(&self, parent: LayoutId) -> anyhow::Result<u32> {
        let mut count = 0;

        for child in self.taffy.children(parent.0)? {
            // Count this child.
            count += 1;

            // Count all of this child's children.
            count += self.count_all_children(LayoutId(child))?
        }

        Ok(count)
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn max_depth(&self, depth: u32, parent: LayoutId) -> anyhow::Result<u32> {
        println!(
            "{parent:?} at depth {depth} has {} children",
            self.taffy.child_count(parent.0)
        );

        let mut max_child_depth = 0;

        for child in self.taffy.children(parent.0)? {
            max_child_depth = std::cmp::max(max_child_depth, self.max_depth(0, LayoutId(child))?);
        }

        Ok(depth + 1 + max_child_depth)
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn get_edges(&self, parent: LayoutId) -> anyhow::Result<Vec<(LayoutId, LayoutId)>> {
        let mut edges = Vec::new();

        for child in self.taffy.children(parent.0)? {
            edges.push((parent, LayoutId(child)));

            edges.extend(self.get_edges(LayoutId(child))?);
        }

        Ok(edges)
    }

    #[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
    pub(crate) fn compute_layout(
        &mut self,
        id: LayoutId,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) {
        // Leaving this here until we have a better instrumentation approach.
        // println!("Laying out {} children", self.count_all_children(id)?);
        // println!("Max layout depth: {}", self.max_depth(0, id)?);

        // Output the edges (branches) of the tree in Mermaid format for visualization.
        // println!("Edges:");
        // for (a, b) in self.get_edges(id)? {
        //     println!("N{} --> N{}", u64::from(a), u64::from(b));
        // }
        //

        // A node laid out on its own while it is a child in another tree
        // was, or will be, placed in that tree too: what was worked out of
        // its bounds there no longer holds, nor do its descendants'.
        let detached = self.taffy.parent(id.0).is_some();
        if detached {
            self.detached_layouts.insert(id);
        } else {
            self.drawn_layouts.remove(&id);
        }
        if !self.computed_layouts.insert(id) || detached {
            let stack = &mut self.layout_bounds_scratch_space;
            stack.push(id);
            while let Some(id) = stack.pop() {
                self.absolute_layout_bounds.remove(&id);
                self.absolute_outer_origins.remove(&id);
                stack.extend(
                    self.taffy
                        .children(id.into())
                        .expect(EXPECT_MESSAGE)
                        .into_iter()
                        .map(LayoutId::from),
                );
            }
        }

        self.run_layout(id, available_space, window, cx);
    }

    /// Lays the tree rooted at `id` out again in `available_space`, after
    /// something in it was written to, forgetting every absolute bounds
    /// worked out this frame rather than walking the tree for its own.
    pub(crate) fn lay_out_again(
        &mut self,
        id: LayoutId,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.computed_layouts.insert(id);
        self.forget_layout_bounds();
        self.run_layout(id, available_space, window, cx);
    }

    #[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
    fn run_layout(
        &mut self,
        id: LayoutId,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.check_remeasured_leaves(window, cx);
        let scale_factor = window.scale_factor();

        let transform = |v: AvailableSpace| match v {
            AvailableSpace::Definite(pixels) => {
                AvailableSpace::Definite(Pixels(pixels.0 * scale_factor))
            }
            AvailableSpace::MinContent => AvailableSpace::MinContent,
            AvailableSpace::MaxContent => AvailableSpace::MaxContent,
        };
        let available_space = size(
            transform(available_space.width),
            transform(available_space.height),
        );

        // Taffy lays an absolutely positioned root out as a box positioned
        // against the available space: sized to fit its content and moved by
        // its insets. A root here is placed by the element offset it is
        // prepainted at, as an anchored overlay drawn on its own is, so it is
        // laid out in flow, filling the space it is given, and keeps the
        // position it asked for afterwards.
        let absolute_root = self.taffy.style(id.into()).expect(EXPECT_MESSAGE).position
            == taffy::style::Position::Absolute;
        if absolute_root {
            self.set_root_position(id, taffy::style::Position::Relative);
        }

        self.taffy
            .compute_layout_with_measure(
                id.into(),
                available_space.into(),
                |input, _id, node_context, style| {
                    taffy::compute_leaf_layout(
                        input,
                        style,
                        |_, _| 0.0,
                        |known_dimensions, available_space| {
                            let Some(node_context) = node_context else {
                                return taffy::geometry::Size::default();
                            };

                            let known_dimensions = Size {
                                width: known_dimensions.width.map(|e| Pixels(e / scale_factor)),
                                height: known_dimensions.height.map(|e| Pixels(e / scale_factor)),
                            };

                            let available_space: Size<AvailableSpace> = available_space.into();
                            let untransform = |ev: AvailableSpace| match ev {
                                AvailableSpace::Definite(pixels) => {
                                    AvailableSpace::Definite(Pixels(pixels.0 / scale_factor))
                                }
                                AvailableSpace::MinContent => AvailableSpace::MinContent,
                                AvailableSpace::MaxContent => AvailableSpace::MaxContent,
                            };
                            let available_space = size(
                                untransform(available_space.width),
                                untransform(available_space.height),
                            );

                            let started_at = window.frame_work.clock();
                            let measured_size: Size<Pixels> = (node_context.measure)(
                                known_dimensions,
                                available_space,
                                window,
                                cx,
                            );
                            window.frame_work.stats.measure_calls += 1;
                            crate::window::add_elapsed(
                                &mut window.frame_work.stats.measure_time,
                                started_at,
                            );
                            snap_measured_size_to_device_pixels(measured_size, scale_factor).into()
                        },
                    )
                },
            )
            .expect(EXPECT_MESSAGE);

        if absolute_root {
            self.set_root_position(id, taffy::style::Position::Absolute);
        }
    }

    fn set_root_position(&mut self, id: LayoutId, position: taffy::style::Position) {
        let mut style = self.taffy.style(id.into()).expect(EXPECT_MESSAGE).clone();
        style.position = position;
        self.taffy
            .set_style(id.into(), style)
            .expect(EXPECT_MESSAGE);
    }

    // Pixel snapping
    //
    // Painting primitives at non-integer pixel coordinates produces blurry
    // output. Pixel snapping converts layout coordinates into integer
    // device-pixel coordinates so painted edges land exactly on physical
    // pixel boundaries.
    //
    // Non-integer coordinates can arise for several reasons, including:
    //   - flex distribution, percentages, centering, and text measurement
    //     can produce fractional element sizes and positions;
    //   - at fractional scale factors (for example 125% or 150%), integer
    //     logical-pixel values can map to non-integer device-pixel values.
    //
    // We pixel-snap by rounding in device-pixel space, after multiplying
    // by `scale_factor`, so that snapping targets physical pixels. Bounds
    // are divided by `scale_factor` before being returned to GPUI.
    //
    // Midpoints are rounded toward zero. This is a stylistic choice: a
    // 1-logical-pixel line at 150% scale should render as 1 dp rather than
    // 2 dp.
    //
    // Pixel snapping is done in two phases:
    //
    //  1. Pre-layout metric snapping. Before Taffy computes layout, all
    //     authored absolute lengths are rounded in `to_taffy`. This
    //     includes borders, padding, gaps, and explicit sizes.
    //     Custom-measured leaf nodes have their measured sizes rounded up
    //     to integer device-pixel lengths.
    //
    //  2. Post-layout edge snapping. After Taffy resolves the tree, layout
    //     relationships such as flex shares, grid tracks, percentages, and
    //     centering can produce new fractional edge positions. Boxes now
    //     have edges in absolute coordinates, and snapping must decide
    //     where those edges land on the device-pixel grid.
    //
    // Ideally, post-layout snapping would satisfy:
    //
    //  - Edge closure. Two raw layout edges at the same absolute position
    //    should snap to the same pixel column.
    //  - Translation stability. A component's internal geometry should not
    //    change when it moves to a new absolute position.
    //
    // These goals are in tension because rounding is not associative.
    // The simple local schemes make different tradeoffs:
    //
    //  - Absolute edge rounding gives each window coordinate one answer,
    //    so coincident edges always close globally. But a span's snapped
    //    length is `round(far) - round(near)`, which may change by 1 dp
    //    as its absolute origin moves.
    //
    //  - Parent-relative edge rounding rounds each child inside its
    //    parent's coordinate space. This guarantees translation stability,
    //    but a shared edge reached through different parents can
    //    accumulate different rounding, causing non-closure between
    //    cousins.
    //
    //  - Length rounding rounds each width, height, and thickness
    //    independently and then places boxes from those rounded lengths.
    //    Sizes stay stable under translation, but neighboring boxes derive
    //    their shared boundary from different sources, so closure is not
    //    guaranteed.
    //
    // We apply absolute edge rounding for each element's outer box in
    // post-layout rounding to preserve closure. Border and padding widths
    // are not touched by post-layout rounding; they keep their pre-layout
    // rounded value so that they remain stable under translation.
    //
    // This gives both closure and translation stability in the case that
    // all local metrics are integer device-pixel lengths. Pre-layout
    // rounding covers that in most cases. The exception is metrics
    // resolved by layout relationships, such as percentages. Outer box
    // edges will still close globally, and painted border widths are still
    // snapped independently, but the raw content-box origin can carry a
    // 1dp residual into descendants.

    /// Forgets the absolute bounds worked out this frame. A node laid out
    /// again as a root (a list item) for the first time in a frame keeps
    /// what was worked out for it before, which is out of date once layout
    /// requests made since were rolled back and asked again.
    pub(crate) fn forget_layout_bounds(&mut self) {
        self.absolute_layout_bounds.clear();
        self.absolute_outer_origins.clear();
    }

    /// Whether the node's layout is out of date: something in it changed
    /// since its layout was last computed, as for a tree laid out on its own
    /// (a list item) that nothing laid out again since.
    pub(crate) fn needs_layout(&self, id: LayoutId) -> bool {
        self.taffy.dirty(id.into()).unwrap_or(true)
    }

    /// The root of the tree `id` is in, which is `id` if it has no parent.
    pub(crate) fn tree_root(&self, id: LayoutId) -> LayoutId {
        let mut root = id;
        while let Some(parent) = self.taffy.parent(root.into()) {
            root = parent.into();
        }
        root
    }

    /// Whether a node was laid out this frame on its own while it is a child
    /// in another tree.
    pub(crate) fn has_detached_layouts(&self) -> bool {
        !self.detached_layouts.is_empty()
    }

    /// Whether the tree `id` is in holds layouts it is not drawn at, left by
    /// a [`Self::lay_out_again_in_place`] that moved something.
    pub(crate) fn laid_out_elsewhere(&self, id: LayoutId) -> bool {
        !self.drawn_layouts.is_empty() && self.drawn_layouts.contains_key(&self.tree_root(id))
    }

    /// Lays the tree rooted at `root` out again in `available_space`, after
    /// what is in its node `inside` was written to, and returns whether every
    /// node but the descendants of `inside` came out where it is drawn.
    ///
    /// Where they are drawn is remembered if they did not: what is built then
    /// is a node around `inside`, which is compared with that and not with
    /// the layouts this left.
    pub(crate) fn lay_out_again_in_place(
        &mut self,
        root: LayoutId,
        inside: LayoutId,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) -> bool {
        let mut drawn = self.layouts_around(root, inside);
        if let Some(drawn_layouts) = self.drawn_layouts.get(&root) {
            for (id, layout) in &mut drawn {
                if let Some(drawn) = drawn_layouts.get(id) {
                    *layout = *drawn;
                }
            }
        }
        self.lay_out_again(root, available_space, window, cx);
        let in_place = self.layouts_around(root, inside) == drawn;
        if in_place {
            self.drawn_layouts.remove(&root);
        } else {
            let drawn_layouts = self.drawn_layouts.entry(root).or_default();
            for (id, layout) in drawn {
                drawn_layouts.entry(id).or_insert(layout);
            }
        }
        in_place
    }

    /// Where Taffy last placed every node of the tree rooted at `root` but
    /// the descendants of `inside`, in tree order: each node's location and
    /// size, in device pixels and unrounded.
    fn layouts_around(&self, root: LayoutId, inside: LayoutId) -> Vec<(LayoutId, [f32; 4])> {
        let mut layouts = Vec::new();
        let mut stack: SmallVec<[NodeId; 32]> = smallvec![root.into()];
        while let Some(id) = stack.pop() {
            let layout = self.taffy.layout(id).expect(EXPECT_MESSAGE);
            layouts.push((
                id.into(),
                [
                    layout.location.x,
                    layout.location.y,
                    layout.size.width,
                    layout.size.height,
                ],
            ));
            if id != inside.into() {
                stack.extend(self.taffy.child_ids(id));
            }
        }
        layouts
    }

    pub(crate) fn layout_bounds(&mut self, id: LayoutId, scale_factor: f32) -> Bounds<Pixels> {
        if let Some(layout) = self.absolute_layout_bounds.get(&id).cloned() {
            return layout;
        }

        let layout = self.taffy.layout(id.into()).expect(EXPECT_MESSAGE);
        let layout_location = layout.location;
        let layout_size = layout.size;
        // Laid out on its own, it is placed by the element offset it is
        // prepainted at alone; adding its parents' origins would place it
        // twice.
        let parent = if !self.detached_layouts.is_empty() && self.detached_layouts.contains(&id) {
            None
        } else {
            self.taffy.parent(id.0)
        };

        let absolute_outer_origin = match parent {
            Some(parent_id) => {
                let parent_id = LayoutId::from(parent_id);
                self.layout_bounds(parent_id, scale_factor);
                let parent_origin = *self
                    .absolute_outer_origins
                    .get(&parent_id)
                    .expect("parent absolute outer origin should be cached");
                parent_origin + Point::from(layout_location)
            }
            // Taffy places a root's margin box at the origin and moves it by
            // its insets; a root here is placed by the element offset it is
            // prepainted at, its margins only narrowing the space it fills.
            None => Point::default(),
        };
        self.absolute_outer_origins
            .insert(id, absolute_outer_origin);

        let absolute_far = absolute_outer_origin + Point::from(Size::from(layout_size));
        let snapped_bounds = Bounds::from_corners(
            absolute_outer_origin.map(round_half_toward_zero),
            absolute_far.map(round_half_toward_zero),
        );

        let bounds = (snapped_bounds / scale_factor).map(Pixels);
        self.absolute_layout_bounds.insert(id, bounds);
        bounds
    }
}

/// A unique identifier for a layout node, generated when requesting a layout from Taffy
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(transparent)]
pub struct LayoutId(NodeId);

impl LayoutId {
    fn to_taffy_slice(node_ids: &[Self]) -> &[taffy::NodeId] {
        // SAFETY: LayoutId is repr(transparent) to taffy::tree::NodeId.
        unsafe { std::mem::transmute::<&[LayoutId], &[taffy::NodeId]>(node_ids) }
    }
}

impl std::hash::Hash for LayoutId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        u64::from(self.0).hash(state);
    }
}

impl From<NodeId> for LayoutId {
    fn from(node_id: NodeId) -> Self {
        Self(node_id)
    }
}

impl From<LayoutId> for NodeId {
    fn from(layout_id: LayoutId) -> NodeId {
        layout_id.0
    }
}

fn snap_measured_size_to_device_pixels(size: Size<Pixels>, scale_factor: f32) -> Size<f32> {
    size.map(|d| ceil_to_device_pixel(d.0.max(0.0), scale_factor))
}

fn border_widths_to_taffy(
    widths: &Edges<AbsoluteLength>,
    rem_size: Pixels,
    scale_factor: f32,
) -> TaffyRect<taffy::style::LengthPercentage> {
    let snap = |w: &AbsoluteLength| {
        taffy::style::LengthPercentage::length(round_stroke_to_device_pixel(
            w.to_pixels(rem_size).0,
            scale_factor,
        ))
    };
    TaffyRect {
        top: snap(&widths.top),
        right: snap(&widths.right),
        bottom: snap(&widths.bottom),
        left: snap(&widths.left),
    }
}

trait ToTaffy<Output> {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> Output;
}

impl ToTaffy<taffy::style::Style> for Style {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Style {
        use taffy::style_helpers::{fr, length, minmax, repeat};

        fn to_grid_line(
            placement: &Range<crate::GridPlacement>,
        ) -> taffy::Line<taffy::GridPlacement> {
            taffy::Line {
                start: placement.start.into(),
                end: placement.end.into(),
            }
        }

        fn to_grid_repeat<T: taffy::style::CheapCloneStr>(
            unit: &Option<GridTemplate>,
        ) -> Vec<taffy::GridTemplateComponent<T>> {
            unit.map(|template| {
                match template.min_size {
                    // grid-template-*: repeat(<number>, minmax(0, 1fr));
                    crate::GridTemplateMinSize::Zero => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(length(0.0_f32), fr(1.0_f32))],
                        )]
                    }
                    // grid-template-*: repeat(<number>, minmax(min-content, 1fr));
                    crate::GridTemplateMinSize::MinContent => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(min_content(), fr(1.0_f32))],
                        )]
                    }
                    // grid-template-*: repeat(<number>, minmax(0, max-content))
                    crate::GridTemplateMinSize::MaxContent => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(length(0.0_f32), max_content())],
                        )]
                    }
                }
            })
            .unwrap_or_default()
        }

        taffy::style::Style {
            display: self.display.into(),
            overflow: self.overflow.into(),
            scrollbar_width: self.scrollbar_width.to_taffy(rem_size, scale_factor),
            position: self.position.into(),
            inset: self.inset.to_taffy(rem_size, scale_factor),
            size: self.size.to_taffy(rem_size, scale_factor),
            min_size: self.min_size.to_taffy(rem_size, scale_factor),
            max_size: self.max_size.to_taffy(rem_size, scale_factor),
            aspect_ratio: self.aspect_ratio,
            margin: self.margin.to_taffy(rem_size, scale_factor),
            padding: self.padding.to_taffy(rem_size, scale_factor),
            border: border_widths_to_taffy(&self.border_widths, rem_size, scale_factor),
            align_items: self.align_items.map(Into::into).unwrap_or_default(),
            align_self: self.align_self.map(|x| x.into()),
            align_content: self.align_content.map(Into::into).unwrap_or_default(),
            justify_content: self.justify_content.map(Into::into).unwrap_or_default(),
            gap: self.gap.to_taffy(rem_size, scale_factor),
            flex_direction: self.flex_direction.into(),
            flex_wrap: self.flex_wrap.into(),
            flex_basis: self.flex_basis.to_taffy(rem_size, scale_factor),
            flex_grow: self.flex_grow,
            flex_shrink: self.flex_shrink,
            grid_template_rows: to_grid_repeat(&self.grid_rows),
            grid_template_columns: to_grid_repeat(&self.grid_cols),
            grid_row: self
                .grid_location
                .as_ref()
                .map(|location| to_grid_line(&location.row))
                .unwrap_or_default(),
            grid_column: self
                .grid_location
                .as_ref()
                .map(|location| to_grid_line(&location.column))
                .unwrap_or_default(),
            ..Default::default()
        }
    }
}

impl ToTaffy<f32> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> f32 {
        round_to_device_pixel(self.to_pixels(rem_size).0, scale_factor)
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for Length {
    fn to_taffy(
        &self,
        rem_size: Pixels,
        scale_factor: f32,
    ) -> taffy::prelude::LengthPercentageAuto {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, scale_factor),
            Length::Auto => taffy::prelude::LengthPercentageAuto::auto(),
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for Length {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::prelude::Dimension {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, scale_factor),
            Length::Auto => taffy::prelude::Dimension::auto(),
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentage> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentage {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => {
                taffy::style::LengthPercentage::percent(*fraction)
            }
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentageAuto {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => {
                taffy::style::LengthPercentageAuto::percent(*fraction)
            }
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Dimension {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => taffy::style::Dimension::percent(*fraction),
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentage> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentage {
        taffy::style::LengthPercentage::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentageAuto {
        taffy::style::LengthPercentageAuto::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl ToTaffy<taffy::style::Dimension> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Dimension {
        taffy::style::Dimension::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl<T, T2> From<TaffyPoint<T>> for Point<T2>
where
    T: Into<T2>,
    T2: Clone + Debug + Default + PartialEq,
{
    fn from(point: TaffyPoint<T>) -> Point<T2> {
        Point {
            x: point.x.into(),
            y: point.y.into(),
        }
    }
}

impl<T, T2> From<Point<T>> for TaffyPoint<T2>
where
    T: Into<T2> + Clone + Debug + Default + PartialEq,
{
    fn from(val: Point<T>) -> Self {
        TaffyPoint {
            x: val.x.into(),
            y: val.y.into(),
        }
    }
}

impl<T, U> ToTaffy<TaffySize<U>> for Size<T>
where
    T: ToTaffy<U> + Clone + Debug + Default + PartialEq,
{
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> TaffySize<U> {
        TaffySize {
            width: self.width.to_taffy(rem_size, scale_factor),
            height: self.height.to_taffy(rem_size, scale_factor),
        }
    }
}

impl<T, U> ToTaffy<TaffyRect<U>> for Edges<T>
where
    T: ToTaffy<U> + Clone + Debug + Default + PartialEq,
{
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> TaffyRect<U> {
        TaffyRect {
            top: self.top.to_taffy(rem_size, scale_factor),
            right: self.right.to_taffy(rem_size, scale_factor),
            bottom: self.bottom.to_taffy(rem_size, scale_factor),
            left: self.left.to_taffy(rem_size, scale_factor),
        }
    }
}

impl<T, U> From<TaffySize<T>> for Size<U>
where
    T: Into<U>,
    U: Clone + Debug + Default + PartialEq,
{
    fn from(taffy_size: TaffySize<T>) -> Self {
        Size {
            width: taffy_size.width.into(),
            height: taffy_size.height.into(),
        }
    }
}

impl<T, U> From<Size<T>> for TaffySize<U>
where
    T: Into<U> + Clone + Debug + Default + PartialEq,
{
    fn from(size: Size<T>) -> Self {
        TaffySize {
            width: size.width.into(),
            height: size.height.into(),
        }
    }
}

/// The space available for an element to be laid out in
#[derive(Copy, Clone, Default, Debug, Eq, PartialEq)]
pub enum AvailableSpace {
    /// The amount of space available is the specified number of pixels
    Definite(Pixels),
    /// The amount of space available is indefinite and the node should be laid out under a min-content constraint
    #[default]
    MinContent,
    /// The amount of space available is indefinite and the node should be laid out under a max-content constraint
    MaxContent,
}

impl AvailableSpace {
    /// Returns a `Size` with both width and height set to `AvailableSpace::MinContent`.
    ///
    /// This function is useful when you want to create a `Size` with the minimum content constraints
    /// for both dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use gpui::AvailableSpace;
    /// let min_content_size = AvailableSpace::min_size();
    /// assert_eq!(min_content_size.width, AvailableSpace::MinContent);
    /// assert_eq!(min_content_size.height, AvailableSpace::MinContent);
    /// ```
    pub const fn min_size() -> Size<Self> {
        Size {
            width: Self::MinContent,
            height: Self::MinContent,
        }
    }
}

impl From<AvailableSpace> for TaffyAvailableSpace {
    fn from(space: AvailableSpace) -> TaffyAvailableSpace {
        match space {
            AvailableSpace::Definite(Pixels(value)) => TaffyAvailableSpace::Definite(value),
            AvailableSpace::MinContent => TaffyAvailableSpace::MinContent,
            AvailableSpace::MaxContent => TaffyAvailableSpace::MaxContent,
        }
    }
}

impl From<TaffyAvailableSpace> for AvailableSpace {
    fn from(space: TaffyAvailableSpace) -> AvailableSpace {
        match space {
            TaffyAvailableSpace::Definite(value) => AvailableSpace::Definite(Pixels(value)),
            TaffyAvailableSpace::MinContent => AvailableSpace::MinContent,
            TaffyAvailableSpace::MaxContent => AvailableSpace::MaxContent,
        }
    }
}

impl From<Pixels> for AvailableSpace {
    fn from(pixels: Pixels) -> Self {
        AvailableSpace::Definite(pixels)
    }
}

impl From<Size<Pixels>> for Size<AvailableSpace> {
    fn from(size: Size<Pixels>) -> Self {
        Size {
            width: AvailableSpace::Definite(size.width),
            height: AvailableSpace::Definite(size.height),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn border_widths_to_taffy_use_stroke_snapping() {
        let border_widths = Edges {
            top: Pixels(0.0).into(),
            right: Pixels(0.4).into(),
            bottom: Pixels(0.5).into(),
            left: Pixels(1.6).into(),
        };
        let taffy_border = border_widths_to_taffy(&border_widths, Pixels(16.0), 1.0);

        assert_eq!(
            taffy_border.top,
            taffy::style::LengthPercentage::length(0.0)
        );
        assert_eq!(
            taffy_border.right,
            taffy::style::LengthPercentage::length(1.0)
        );
        assert_eq!(
            taffy_border.bottom,
            taffy::style::LengthPercentage::length(1.0)
        );
        assert_eq!(
            taffy_border.left,
            taffy::style::LengthPercentage::length(2.0)
        );
    }

    fn request_leaves(engine: &mut TaffyLayoutEngine, count: usize) {
        for _ in 0..count {
            engine.request_keyed_layout(None, &Style::default(), crate::px(16.), 1.0, &[]);
        }
    }

    /// `TaffyTree::clear` keeps its node slotmaps' capacity, so a quiet
    /// window would hold its largest frame's layout tree; the idle rebuild
    /// sizes it to the frame still on screen instead.
    #[test]
    fn idle_rebuild_sizes_the_tree_to_the_last_frame() {
        let mut engine = TaffyLayoutEngine::new();
        let ids: Vec<LayoutId> = (0..10_000)
            .map(|_| engine.request_keyed_layout(None, &Style::default(), crate::px(16.), 1.0, &[]))
            .collect();
        // What a recompute over the whole tree leaves behind: the scratch
        // stack has held every node and is empty again.
        engine.layout_bounds_scratch_space.extend(ids);
        engine.layout_bounds_scratch_space.clear();
        engine.clear();
        assert_eq!(engine.node_high_water(), 10_000);
        assert!(engine.layout_bounds_scratch_space.capacity() >= 10_000);

        // A frame that still fills more than half of it keeps the tree.
        request_leaves(&mut engine, 6_000);
        engine.clear();
        assert!(!engine.reclaim_idle_capacity());
        assert_eq!(engine.node_high_water(), 10_000);

        request_leaves(&mut engine, 100);
        engine.clear();
        assert!(engine.reclaim_idle_capacity());
        assert_eq!(engine.node_high_water(), 200);
        assert!(engine.layout_bounds_scratch_space.capacity() <= 200);
        assert!(!engine.reclaim_idle_capacity());

        // The rebuilt tree hands out ids and grows again.
        request_leaves(&mut engine, 300);
        assert_eq!(engine.taffy.total_node_count(), 300);
        engine.clear();
        assert_eq!(engine.node_high_water(), 300);
    }

    /// Kept nodes a smaller frame did not claim are released when it ends,
    /// and do not count toward the frame the idle rebuild sizes to.
    #[test]
    fn idle_rebuild_sizes_to_the_nodes_the_last_frame_claimed() {
        let mut engine = TaffyLayoutEngine::new();
        for key in 0..10_000u64 {
            engine.request_keyed_layout(Some(key), &Style::default(), crate::px(16.), 1.0, &[]);
        }
        engine.clear();
        for key in 0..100u64 {
            engine.request_keyed_layout(Some(key), &Style::default(), crate::px(16.), 1.0, &[]);
        }
        engine.clear();
        assert!(engine.reclaim_idle_capacity());
        assert_eq!(engine.node_high_water(), 200);
    }

    /// A window that keeps drawing small frames, as one with a blinking
    /// caret does, never goes quiet for the idle rebuild; after
    /// `SHRINK_AFTER_FRAMES` frames that used at most half of the tree, it is
    /// rebuilt at twice the most any of them used.
    #[test]
    fn low_use_frames_rebuild_a_window_that_keeps_drawing() {
        let mut engine = TaffyLayoutEngine::new();
        request_leaves(&mut engine, 10_000);
        engine.clear();
        assert!(!engine.shrink_after_low_use());

        for frame in 1..crate::util::SHRINK_AFTER_FRAMES {
            request_leaves(&mut engine, if frame == 7 { 150 } else { 100 });
            engine.clear();
            assert!(!engine.shrink_after_low_use());
        }
        // A frame that fills more than half of the tree starts the run over.
        request_leaves(&mut engine, 6_000);
        engine.clear();
        assert!(!engine.shrink_after_low_use());
        assert_eq!(engine.node_high_water(), 10_000);

        for frame in 1..=crate::util::SHRINK_AFTER_FRAMES {
            request_leaves(&mut engine, if frame == 7 { 150 } else { 100 });
            engine.clear();
            let rebuilt = engine.shrink_after_low_use();
            assert_eq!(rebuilt, frame == crate::util::SHRINK_AFTER_FRAMES);
        }
        assert_eq!(engine.node_high_water(), 300);

        request_leaves(&mut engine, 100);
        assert_eq!(engine.taffy.total_node_count(), 100);
        engine.clear();
        assert!(!engine.shrink_after_low_use());
    }

    #[test]
    fn idle_rebuild_never_replaces_a_tree_holding_nodes() {
        let mut engine = TaffyLayoutEngine::new();
        request_leaves(&mut engine, 10_000);
        engine.clear();
        request_leaves(&mut engine, 1);
        assert!(!engine.reclaim_idle_capacity());
        assert_eq!(engine.taffy.total_node_count(), 1);
    }

    /// Elements laid out on their own and prepainted at an offset, as list
    /// rows and popovers are: an anchored overlay, absolutely and relatively
    /// positioned boxes with insets, and a box with margins.
    struct LaidOutRootsView;

    impl crate::Render for LaidOutRootsView {
        fn render(
            &mut self,
            _window: &mut Window,
            _cx: &mut crate::Context<Self>,
        ) -> impl crate::IntoElement {
            use crate::{InteractiveElement as _, IntoElement as _, ParentElement as _, Styled as _, px};

            let grow_row = |selector: &'static str| {
                crate::div()
                    .flex()
                    .child(crate::div().w(px(60.)).h(px(10.)))
                    .child(
                        crate::div()
                            .flex_1()
                            .h(px(10.))
                            .debug_selector(move || selector.into()),
                    )
            };
            crate::div().size_full().child(
                crate::canvas(
                    move |bounds, window, cx| {
                        let roots = [
                            crate::anchored()
                                .position(crate::point(px(10.), px(20.)))
                                .child(grow_row("ANCHORED_GROW"))
                                .into_any_element(),
                            crate::div()
                                .absolute()
                                .top(px(40.))
                                .left(px(30.))
                                .w(px(50.))
                                .h(px(20.))
                                .debug_selector(|| "ABSOLUTE_ROOT".into())
                                .into_any_element(),
                            grow_row("ABSOLUTE_ROOT_GROW")
                                .absolute()
                                .top(px(40.))
                                .left(px(30.))
                                .into_any_element(),
                            crate::div()
                                .relative()
                                .top(px(5.))
                                .left(px(7.))
                                .w(px(40.))
                                .h(px(20.))
                                .debug_selector(|| "RELATIVE_ROOT".into())
                                .into_any_element(),
                            crate::div()
                                .m(px(12.))
                                .w(px(40.))
                                .h(px(20.))
                                .debug_selector(|| "MARGIN_ROOT".into())
                                .into_any_element(),
                            grow_row("MARGIN_ROOT_GROW")
                                .m(px(12.))
                                .into_any_element(),
                            crate::div()
                                .absolute()
                                .top(px(40.))
                                .child(
                                    crate::div()
                                        .w_full()
                                        .h(px(10.))
                                        .debug_selector(|| "ABSOLUTE_ROOT_FILL".into()),
                                )
                                .into_any_element(),
                            crate::div()
                                .m(px(12.))
                                .child(
                                    crate::div()
                                        .w_full()
                                        .h(px(10.))
                                        .debug_selector(|| "MARGIN_ROOT_FILL".into()),
                                )
                                .into_any_element(),
                        ];
                        roots.map(|mut root| {
                            root.prepaint_as_root(
                                bounds.origin + crate::point(px(100.), px(50.)),
                                size(
                                    AvailableSpace::Definite(px(300.)),
                                    AvailableSpace::Definite(px(200.)),
                                ),
                                window,
                                cx,
                            );
                            root
                        })
                    },
                    |_, roots, window, cx| {
                        for mut root in roots {
                            root.paint(window, cx);
                        }
                    },
                )
                .size_full(),
            )
        }
    }

    /// A self-measuring root is offered the space it is laid out in less its
    /// margins, as before: Taffy now takes the root's margins off before
    /// laying it out, where a leaf used to take its own off.
    #[crate::test]
    fn a_measured_root_is_offered_the_space_inside_its_margins(cx: &mut crate::TestAppContext) {
        use crate::{IntoElement as _, ParentElement as _, Styled as _, px};
        use std::{cell::RefCell, rc::Rc};

        struct MeasuredRootView(Rc<RefCell<Option<(AvailableSpace, Bounds<Pixels>)>>>);

        impl crate::Render for MeasuredRootView {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut crate::Context<Self>,
            ) -> impl crate::IntoElement {
                let measured = self.0.clone();
                crate::div().size_full().child(
                    crate::canvas(
                        move |_, window, cx| {
                            let mut style = Style::default();
                            style.margin = Edges::all(px(12.).into());
                            let offered = Rc::new(RefCell::new(None));
                            let id = window.request_measured_layout(style, {
                                let offered = offered.clone();
                                move |_, available_space, _, _| {
                                    *offered.borrow_mut() = Some(available_space.width);
                                    let width = match available_space.width {
                                        AvailableSpace::Definite(width) => width,
                                        _ => px(1000.),
                                    };
                                    size(width, px(10.))
                                }
                            });
                            window.compute_layout(
                                id,
                                size(
                                    AvailableSpace::Definite(px(300.)),
                                    AvailableSpace::Definite(px(200.)),
                                ),
                                cx,
                            );
                            let bounds = window.layout_bounds(id);
                            let offered = offered.borrow_mut().take();
                            *measured.borrow_mut() = offered.map(|offered| (offered, bounds));
                        },
                        |_, _, _, _| {},
                    )
                    .size_full()
                    .into_any_element(),
                )
            }
        }

        let measured = Rc::new(RefCell::new(None));
        cx.open_window(size(px(800.), px(600.)), {
            let measured = measured.clone();
            move |_, _| MeasuredRootView(measured)
        });
        cx.run_until_parked();

        assert_eq!(
            *measured.borrow(),
            Some((
                AvailableSpace::Definite(px(276.)),
                Bounds::new(crate::point(px(0.), px(0.)), size(px(276.), px(10.)))
            ))
        );
    }

    #[crate::test]
    fn roots_laid_out_on_their_own_are_placed_at_their_offset(cx: &mut crate::TestAppContext) {
        use crate::px;

        let window = cx.open_window(size(px(800.), px(600.)), |_, _| LaidOutRootsView);
        cx.run_until_parked();

        // Each root sits at its offset whatever its insets and margins, its
        // margins only narrowing the space it fills, and an absolutely
        // positioned root fills that space like any other.
        let expected = [
            ("ANCHORED_GROW", (70., 20.), (0., 10.)),
            ("ABSOLUTE_ROOT", (100., 50.), (50., 20.)),
            ("ABSOLUTE_ROOT_GROW", (160., 50.), (0., 10.)),
            ("RELATIVE_ROOT", (100., 50.), (40., 20.)),
            ("MARGIN_ROOT", (100., 50.), (40., 20.)),
            ("MARGIN_ROOT_GROW", (160., 50.), (0., 10.)),
            ("ABSOLUTE_ROOT_FILL", (100., 50.), (300., 10.)),
            ("MARGIN_ROOT_FILL", (100., 50.), (276., 10.)),
        ];
        for frame in 0..2 {
            window
                .update(cx, |_, window, _| {
                    for (selector, (x, y), (width, height)) in expected {
                        let bounds = window.rendered_frame.debug_bounds.get(selector).copied();
                        assert_eq!(
                            bounds,
                            Some(Bounds::new(
                                crate::point(px(x), px(y)),
                                size(px(width), px(height))
                            )),
                            "{selector} in frame {frame}"
                        );
                    }
                })
                .unwrap();
            window.update(cx, |_, _, cx| cx.notify()).unwrap();
            cx.run_until_parked();
        }
    }
}
