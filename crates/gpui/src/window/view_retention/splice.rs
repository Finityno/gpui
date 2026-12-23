//! Drawing a view again from the last frame around the views nested in it
//! that have to be built.
//!
//! Notifying a view marks every view around it dirty, because they have to be
//! walked to reach it, and a change to something a view read is a change to
//! what every view around it depends on. A view that has to be built only for
//! those reasons (it was not notified itself, and nothing it read itself
//! changed) is not built: it is
//! drawn again from the last frame stretch by stretch, with the nested views
//! that have to be built (notified, or something they read changed) built in
//! the gaps where they were, at the layout nodes they kept and with what they
//! inherited there. The views nested in it that do not have to be built are
//! copied along, as they are when a view is drawn again whole.
//!
//! What a gap inherited, it gets again from its record: where it was, the
//! content mask, text style, rem size and opacity around it, the group
//! containers around it, the layout key its element was laid out under, and
//! the dispatch node its element hung off, which is copied with the stretch
//! before it.
//!
//! A view is only spliced where that is what building it would draw:
//! - its layout is the one it had, so it is drawn where it was, and each gap
//!   asks for the layout it had, or for one that, laid out again in its tree
//!   (the window's, or a list item's), moves nothing outside the gap;
//!   otherwise what was built of the splice is rolled back and the view is
//!   built instead. That is found out for every gap before any of them is
//!   prepainted, since what a view does as it is prepainted stays done;
//! - the deferred draws in the stretches it copies (a menu, a popover, a
//!   toast of its own or of a view copied along) are copied with them and
//!   drawn again from the last frame, as a view drawn again whole draws its
//!   own, hung off the dispatch nodes they hung off; a gap's own deferred
//!   draws are not copied, since its prepaint range is not: a gap spliced
//!   in turn copies its own, and a gap built defers them afresh;
//! - each gap can be built on its own: it is an entity or an [`AnyView`],
//!   was laid out with nodes it kept (or is a cached view, laid out at its
//!   bounds), is not under an image cache, a text shimmer or a time
//!   transition of its own.

use super::{
    HoverRead, KeptLayoutRequest, PaintStatus, Recorded, RetainedLayout, ViewPrepaint,
    ViewRebuildReason, ViewRecord, ViewSource, dependencies::{DependencyChange, DependencyGenerations},
};
use crate::{
    AnyElement, App, Bounds, ContentMask, ElementId, EntityId, GlobalElementId, GroupHitboxes, LayoutId, Pixels,
    Point, PrepaintStateIndex, TextStyle, TextStyleRefinement, Window,
    key_dispatch::DispatchNodeId, view::ViewName,
};
use gpui_scheduler::Instant;
use smallvec::SmallVec;
use std::{mem, ops::Range, rc::Rc};

/// A view laid out as it was last frame, to be drawn again around the nested
/// views at `gaps`, all records of the last frame.
pub(crate) struct Splice {
    pub(super) previous: usize,
    pub(super) gaps: SmallVec<[usize; 4]>,
    /// When what the view read itself, and what the views copied along read,
    /// was found unchanged.
    checked: DependencyGenerations,
}

/// What a spliced view's prepaint leaves for its paint.
pub(crate) struct SplicedPrepaint {
    previous: usize,
    /// Its record in this frame.
    index: usize,
    gaps: Vec<PrepaintedGap>,
    /// The records copied along with it, in this frame, each with the gap it
    /// was copied before, or the number of gaps for after the last.
    copied: Vec<(usize, usize)>,
}

/// A splice whose gaps are known to ask for the layout they had, before any
/// of them is prepainted: what a view does as it is prepainted (it counts a
/// pass, it notes a height, it notifies) cannot be taken back, so a view is
/// not prepainted where it would be prepainted again in the same frame.
pub(super) struct PreparedSplice {
    splice: Splice,
    gaps: Vec<PreparedGap>,
}

/// How a gap is drawn, once what it asks to be laid out as is known.
enum PreparedGap {
    /// Drawn again around the views nested in it.
    Spliced(PreparedSplice),
    /// Built at the layout it kept, which stands.
    Built {
        element: AnyElement,
        layout: Option<Rc<RetainedLayout>>,
        dependencies: Recorded,
        /// What it was built by that is hovered.
        hovers: Vec<HoverRead>,
    },
    /// Built as it is prepainted: laid out on its own at its bounds, it takes
    /// up what it did whatever it asks for.
    AtBounds,
}

struct PrepaintedGap {
    /// Its record last frame.
    previous: usize,
    entity: EntityId,
    id: GlobalElementId,
    /// Its element's dispatch node in this frame.
    node: DispatchNodeId,
    prepaint: ViewPrepaint,
}

/// The one view a deferred draw copied from the last frame drew, built (or
/// spliced) where it was because something in it had to be built.
pub(crate) struct RebuiltDeferredView(PrepaintedGap);

/// Why a test has [`Window::rebuild_deferred_view`] refuse, which no view a
/// test can build makes it do, to check what the frame shows then.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum DeferredRebuildRefusal {
    NotOnItsOwn,
    AnotherLayout,
}

#[cfg(test)]
thread_local! {
    static FORCED_REFUSAL: std::cell::Cell<Option<DeferredRebuildRefusal>> =
        const { std::cell::Cell::new(None) };
}

/// Has deferred views refuse to be built where they were, on this thread.
#[cfg(test)]
pub(crate) fn force_deferred_rebuild_refusal(refusal: Option<DeferredRebuildRefusal>) {
    FORCED_REFUSAL.set(refusal);
}

/// Last frame's dispatch nodes copied stretch by stretch, with the nodes the
/// copy is inside of left open between stretches.
#[derive(Default)]
struct OpenDispatchCopy {
    /// Last frame's nodes the copy is inside of, innermost last.
    open: Vec<DispatchNodeId>,
    /// Each stretch copied, and where it landed.
    stretches: Vec<(Range<usize>, usize)>,
}

impl OpenDispatchCopy {
    /// Where last frame's node `node` is now, if it was copied.
    fn copied(&self, node: DispatchNodeId) -> Option<DispatchNodeId> {
        let (range, start) = self
            .stretches
            .iter()
            .find(|(range, _)| range.contains(&node.0))?;
        Some(DispatchNodeId(node.0 - range.start + start))
    }
}

/// What the window inherits where a gap is built, set aside meanwhile.
struct Inherited {
    element_id_stack: crate::window::ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    content_mask_stack: Vec<ContentMask<Pixels>>,
    rounded_clip: Option<std::sync::Arc<crate::window::RoundedClipRegion>>,
    gpu_rounded_clip: u32,
    element_offset_stack: Vec<Point<Pixels>>,
    rem_size_override_stack: SmallVec<[Pixels; 8]>,
    element_opacity: f32,
    /// Restored after a gap's prepaint; its paint sets glass mode with the
    /// rest of what it painted inside.
    glass_content: Option<bool>,
    groups: GroupHitboxes,
}

/// A text style as the one refinement that gives it.
fn text_style_refinement(style: &TextStyle) -> TextStyleRefinement {
    TextStyleRefinement {
        color: Some(style.color),
        font_family: Some(style.font_family.clone()),
        font_features: Some(style.font_features.clone()),
        font_fallbacks: style.font_fallbacks.clone(),
        font_size: Some(style.font_size),
        line_height: Some(style.line_height),
        font_weight: Some(style.font_weight),
        font_style: Some(style.font_style),
        background_color: style.background_color,
        underline: style.underline,
        strikethrough: style.strikethrough,
        white_space: Some(style.white_space),
        text_overflow: style.text_overflow.clone(),
        text_align: Some(style.text_align),
        line_clamp: style.line_clamp,
    }
}

/// The entity of the view whose element has the id `id`.
pub(super) fn view_entity(id: &GlobalElementId) -> Option<EntityId> {
    match id.last()? {
        ElementId::View(entity) => Some(*entity),
        _ => None,
    }
}

impl Window {
    /// Why the view last frame's `record` stands for has to be built, if it
    /// does, leaving out what is around it: it was notified (or a view
    /// nested in it was), or something it read itself, or a hover it was
    /// drawn by itself, changed.
    fn own_rebuild_reason(&self, record: &ViewRecord, cx: &App) -> Option<ViewRebuildReason> {
        let Some(entity) = view_entity(&record.id) else {
            // An item or a list's row, which reads for itself what the view
            // around it then does not count as its own.
            return self.record_rebuild_reason(record, cx);
        };
        if self.dirty_views.contains(&entity) {
            return Some(ViewRebuildReason::Notified);
        }
        self.rebuild_reason_besides_dirty(record, entity, cx)
    }

    /// Why the view `record` stands for has to be built, if it does, besides
    /// a notification of it or of a view nested in it.
    fn rebuild_reason_besides_dirty(
        &self,
        record: &ViewRecord,
        entity: EntityId,
        cx: &App,
    ) -> Option<ViewRebuildReason> {
        if cx.non_retainable_views.contains(&entity) {
            return Some(ViewRebuildReason::OptedOut);
        }
        self.record_rebuild_reason(record, cx)
    }

    /// Why what `record` stands for, a view or not, has to be built, by what
    /// it read itself and was drawn by.
    fn record_rebuild_reason(&self, record: &ViewRecord, cx: &App) -> Option<ViewRebuildReason> {
        if record.layout_blocked
            || (self.view_retention.settling && record.unsettled)
            || !matches!(record.paint, PaintStatus::Painted { .. })
            || record.asked_for_autoscroll()
        {
            return Some(ViewRebuildReason::ContextChanged);
        }
        let now = cx.background_executor().now();
        match cx.dependencies_changed_except(
            &record.own_dependencies,
            self.inside_notified_view(),
            now,
            &[&self.view_retention.every_frame],
        ) {
            Some(DependencyChange::Entity) => return Some(ViewRebuildReason::EntityChanged),
            Some(DependencyChange::Global) => return Some(ViewRebuildReason::GlobalChanged),
            Some(DependencyChange::State) => return Some(ViewRebuildReason::StateChanged),
            Some(DependencyChange::Deadline) => return Some(ViewRebuildReason::Deadline),
            None => {}
        }
        if !record.own_hovers.iter().all(|hover| hover.unchanged(self)) {
            return Some(ViewRebuildReason::HoverChanged);
        }
        None
    }

    /// Whether a deferred draw the splice of `record` around `gaps` would
    /// copy from the last frame drew a view that has to be built. Its records
    /// come after the view's, not nested in it, so no gap builds it; a
    /// deferred draw of that one view is built where it was (see
    /// [`Window::rebuild_deferred_view`]), but one that drew more than the
    /// view (a popover's frame around it) can only be copied as it was, and
    /// would show the view as it was. The deferred draws a copied one
    /// deferred in turn are copied with it, and are looked at too.
    fn copies_a_deferred_view_to_build(
        &self,
        record: &ViewRecord,
        gaps: &[usize],
        cx: &App,
    ) -> bool {
        let records = &self.rendered_frame.retained_views.records;
        let deferred_draws = &self.rendered_frame.deferred_draws;
        let in_a_gap = |index: usize| {
            gaps.iter().any(|gap| {
                let range = &records[*gap].prepaint_range;
                (range.start.deferred_draws_index..range.end.deferred_draws_index).contains(&index)
            })
        };
        let range = &record.prepaint_range;
        let mut pending: SmallVec<[usize; 4]> = (range.start.deferred_draws_index
            ..range.end.deferred_draws_index)
            .filter(|index| !in_a_gap(*index))
            .collect();
        while let Some(index) = pending.pop() {
            let Some(deferred_draw) = deferred_draws.get(index) else {
                return true;
            };
            if !deferred_draw.one_view
                && deferred_draw.retained_records.clone().any(|drawn| {
                    records
                        .get(drawn)
                        .is_none_or(|drawn| self.own_rebuild_reason(drawn, cx).is_some())
                })
            {
                return true;
            }
            let nested = &deferred_draw.prepaint_range;
            pending.extend(
                (nested.start.deferred_draws_index..nested.end.deferred_draws_index)
                    .filter(|nested| *nested > index),
            );
        }
        false
    }

    /// Whether the view `record` stands for can be built on its own, inside
    /// `around`, drawn again around it.
    fn buildable_on_its_own(record: &ViewRecord, around: &ViewRecord) -> bool {
        record.source.any_view.is_some()
            && (record.source.cached || record.layout.is_some())
            && matches!(record.paint, PaintStatus::Painted { .. })
            && record.context.image_cache.is_none()
            && record.paint_context.shimmer.is_none()
            && record.paint_context.transition == around.paint_context.transition
    }

    /// Lays out the view `id`, to be built only because views nested in it
    /// have to be, as it was laid out last frame, if it can be drawn again
    /// around them; see the module documentation.
    pub(super) fn splice_layout(
        &mut self,
        id: &GlobalElementId,
        entity: EntityId,
        cx: &mut App,
    ) -> Option<(LayoutId, Splice)> {
        let previous = self.spliceable_record(id, entity, cx)?;
        let splice = self.splice_gaps(previous, cx)?;
        let layout_id = self.reuse_view_layout(previous)?;
        Some((layout_id, splice))
    }

    /// The record last frame left for the view `id`, if nothing of the
    /// view's own has it built.
    fn spliceable_record(&self, id: &GlobalElementId, entity: EntityId, cx: &App) -> Option<usize> {
        if !self.view_retention.splices_enabled || self.view_retention.notified.contains(&entity) {
            return None;
        }
        let previous = self.rendered_frame.retained_views.find(id)?;
        let record = &self.rendered_frame.retained_views.records[previous];
        // Dirty only because of what is nested in it: nothing else of its
        // own has it built.
        if self
            .rebuild_reason_besides_dirty(record, entity, cx)
            .is_some()
        {
            return None;
        }
        Some(previous)
    }

    /// Draws the view of last frame's record `previous`, laid out to be drawn
    /// again whole where it was, around the views nested in it that have to
    /// be built after all.
    pub(super) fn splice_kept_view(&mut self, previous: usize, cx: &mut App) -> Option<ViewPrepaint> {
        if !self.view_retention.splices_enabled {
            return None;
        }
        let splice = self.splice_gaps(previous, cx)?;
        self.splice_prepaint(splice, cx)
    }

    /// Draws a cached view that is to be built for `reason` again around the
    /// views nested in it, as [`Self::splice_layout`] and
    /// [`Self::splice_prepaint`] do for a view laid out by its content. A
    /// cached view is laid out by its style, and what it holds in a tree of
    /// its own at its bounds, so only where it is drawn has to match.
    pub(super) fn splice_cached_view(
        &mut self,
        id: &GlobalElementId,
        entity: EntityId,
        bounds: Bounds<Pixels>,
        reason: ViewRebuildReason,
        cx: &mut App,
    ) -> Option<ViewPrepaint> {
        if !reason.may_be_nested() {
            return None;
        }
        let previous = self.spliceable_record(id, entity, cx)?;
        if !self.view_context_matches(previous, bounds) {
            return None;
        }
        let splice = self.splice_gaps(previous, cx)?;
        self.splice_prepaint(splice, cx)
    }

    /// The views nested in last frame's record `previous` that have to be
    /// built, the outermost of each, if there are some and each can be
    /// built on its own.
    fn splice_gaps(&self, previous: usize, cx: &App) -> Option<Splice> {
        let checked = cx.dependency_generations();
        let records = &self.rendered_frame.retained_views.records;
        let record = &records[previous];
        let mut gaps = SmallVec::new();
        let mut index = previous + 1;
        while index <= previous + record.nested {
            let nested = &records[index];
            // A view with something to build inside it is a gap even when
            // it has nothing of its own to build: it is spliced in turn.
            // Copied whole, its record would span a gap built at another
            // length than the one it had.
            let mut subtree = index..=index + nested.nested;
            let Some(inner) = subtree
                .find(|inner| self.own_rebuild_reason(&records[*inner], cx).is_some())
            else {
                index += nested.nested + 1;
                continue;
            };
            // An item laid out as the layout of the view around it is asked
            // for writes to that layout as it is built again, which on its
            // own the view would take for another layout than it had. What a
            // view with its items set aside answers for may be an item's.
            let item_changed = !nested.source.cached
                && std::iter::once(inner).chain(subtree).any(|inner| {
                    let record = &records[inner];
                    (record.item || record.set_aside.is_some())
                        && self
                            .own_rebuild_reason(record, cx)
                            .is_some_and(|reason| reason != ViewRebuildReason::Notified)
                });
            if !Self::buildable_on_its_own(nested, record) || item_changed {
                return None;
            }
            gaps.push(index);
            index += nested.nested + 1;
        }
        if gaps.is_empty() || self.copies_a_deferred_view_to_build(record, &gaps, cx) {
            return None;
        }
        Some(Splice {
            previous,
            gaps,
            checked,
        })
    }

    /// Copies last frame's prepaint of `range` as [`Window::reuse_prepaint`]
    /// does, leaving the dispatch nodes it enters open in `dispatch` for
    /// what follows to hang off. A spliced view defers nothing.
    /// Copies last frame's prepaint `range` of the spliced view, returning
    /// false if a deferred draw in it hangs off a dispatch node that was not
    /// copied, which the splice cannot draw again.
    #[must_use]
    fn copy_prepaint_stretch(
        &mut self,
        range: Range<PrepaintStateIndex>,
        dispatch: &mut OpenDispatchCopy,
    ) -> bool {
        let rendered = &mut self.rendered_frame;
        let next = &mut self.next_frame;
        next.hitboxes.extend(
            rendered.hitboxes[range.start.hitboxes_index..range.end.hitboxes_index]
                .iter()
                .cloned(),
        );
        // Copied rather than taken: a splice rolled back must leave the last
        // frame as it was.
        next.tooltip_requests.extend(
            rendered.tooltip_requests[range.start.tooltips_index..range.end.tooltips_index]
                .iter()
                .cloned(),
        );
        next.accessed_element_states.extend(
            rendered.accessed_element_states[range.start.accessed_element_states_index
                ..range.end.accessed_element_states_index]
                .iter()
                .cloned(),
        );
        next.autoscroll_requests.extend_from_slice(
            &rendered.autoscroll_requests
                [range.start.autoscroll_requests_index..range.end.autoscroll_requests_index],
        );
        next.positioned_states.extend(
            rendered.positioned_states
                [range.start.positioned_states_index..range.end.positioned_states_index]
                .iter()
                .map(|(state, _)| (state.clone(), Point::default())),
        );
        self.text_system
            .reuse_layouts(range.start.line_layout_index..range.end.line_layout_index);
        self.replay_a11y_prepaint(
            range.start.a11y_ops_index..range.end.a11y_ops_index,
            Point::default(),
        );
        let nodes = range.start.dispatch_tree_index..range.end.dispatch_tree_index;
        let start = self.next_frame.dispatch_tree.len();
        dispatch.stretches.push((nodes.clone(), start));
        let contains_focus = self.next_frame.dispatch_tree.copy_stretch(
            nodes,
            &self.rendered_frame.dispatch_tree,
            &mut dispatch.open,
            self.focus,
        );
        if contains_focus {
            self.next_frame.focus = self.focus;
        }
        // Drawn again from the last frame after the frame, as a view drawn
        // again whole has its own drawn (see `Window::reuse_prepaint_moved`).
        // In order, at this stretch's place, so the indices the records
        // copied along hold stay in step with them.
        let deferred = range.start.deferred_draws_index..range.end.deferred_draws_index;
        for index in deferred {
            let deferred_draw = &self.rendered_frame.deferred_draws[index];
            let Some(parent_node) = dispatch.copied(deferred_draw.parent_node) else {
                return false;
            };
            let copy = crate::window::DeferredDraw {
                current_view: deferred_draw.current_view,
                parent_node,
                element_id_stack: deferred_draw.element_id_stack.clone(),
                text_style_stack: deferred_draw.text_style_stack.clone(),
                content_mask: deferred_draw.content_mask,
                rounded_clip: deferred_draw.rounded_clip.clone(),
                rem_size: deferred_draw.rem_size,
                priority: deferred_draw.priority,
                element: None,
                absolute_offset: deferred_draw.absolute_offset,
                prepaint_range: deferred_draw.prepaint_range.clone(),
                paint_range: deferred_draw.paint_range.clone(),
                // Its reads are the spliced view's own, carried in its record.
                enclosing_views: super::EnclosingViews::copied(self.inside_notified_view()),
                retained_records: deferred_draw.retained_records.clone(),
                one_view: deferred_draw.one_view,
                rebuilt: None,
                accessed_entities: deferred_draw.accessed_entities.clone(),
            };
            self.next_frame.deferred_draws.push(copy);
        }
        true
    }

    /// Copies last frame's records `records`, whose prepaint was copied from
    /// `from` to `to`, into this frame inside the spliced view `anchor`,
    /// noting in `copied` where each went and the gap it comes before.
    fn copy_records(
        &mut self,
        records: Range<usize>,
        (from, to): (&PrepaintStateIndex, &PrepaintStateIndex),
        (anchor, gap): (usize, usize),
        copied: &mut Vec<(usize, usize)>,
        cx: &App,
    ) {
        let writes_now = cx.entities.write_generation();
        let source = &self.rendered_frame.retained_views;
        let target = &mut self.next_frame.retained_views;
        target.unsettled |= source.records[records.clone()]
            .iter()
            .any(|record| record.unsettled);
        let copy = |record: &ViewRecord, _: usize| {
            let paint = match record.paint {
                PaintStatus::Painted { .. } => PaintStatus::Pending { anchor },
                _ => PaintStatus::Unpainted,
            };
            record.copied(from, to, paint, writes_now)
        };
        target.copy_records(source, records, false, copy, |copy| copied.push((copy, gap)));
    }

    /// Puts the window where the view of last frame's record `gap` was
    /// prepainted (`painting` false) or painted, returning what to put back
    /// with [`Window::leave_gap`].
    fn enter_gap(&mut self, gap: usize, painting: bool) -> Inherited {
        let record = &self.rendered_frame.retained_views.records[gap];
        let context = &record.context;
        let groups = GroupHitboxes::of_tops(&record.inherited_groups);
        let mask = if painting {
            record.paint_mask
        } else {
            context.content_mask
        };
        let rounded_clip = context.rounded_clip.clone();
        let inherited = Inherited {
            element_id_stack: mem::replace(
                &mut self.element_id_stack,
                record.id.iter().cloned().collect(),
            ),
            text_style_stack: mem::replace(
                &mut self.text_style_stack,
                vec![text_style_refinement(&context.text_style)],
            ),
            content_mask_stack: mem::replace(&mut self.content_mask_stack, vec![mask]),
            rounded_clip: self.rounded_clip.take(),
            gpu_rounded_clip: self.next_frame.scene.current_rounded_clip,
            element_offset_stack: mem::take(&mut self.element_offset_stack),
            rem_size_override_stack: mem::replace(
                &mut self.rem_size_override_stack,
                SmallVec::from_slice(&[context.rem_size]),
            ),
            element_opacity: mem::replace(&mut self.element_opacity, context.opacity),
            glass_content: (!painting)
                .then(|| mem::replace(&mut self.glass_content, context.glass_content)),
            groups: if painting {
                mem::replace(&mut self.group_hitboxes, groups)
            } else {
                mem::replace(&mut self.view_retention.prepaint_groups, groups)
            },
        };
        self.install_rounded_clip(rounded_clip);
        inherited
    }

    fn leave_gap(&mut self, inherited: Inherited, painting: bool) {
        self.element_id_stack = inherited.element_id_stack;
        self.text_style_stack = inherited.text_style_stack;
        self.content_mask_stack = inherited.content_mask_stack;
        self.rounded_clip = inherited.rounded_clip;
        self.next_frame.scene.current_rounded_clip = inherited.gpu_rounded_clip;
        self.element_offset_stack = inherited.element_offset_stack;
        self.rem_size_override_stack = inherited.rem_size_override_stack;
        self.element_opacity = inherited.element_opacity;
        if let Some(glass_content) = inherited.glass_content {
            self.glass_content = glass_content;
        }
        if painting {
            self.group_hitboxes = inherited.groups;
        } else {
            self.view_retention.prepaint_groups = inherited.groups;
        }
    }

    /// Puts the window where the view of last frame's record `gap` was
    /// drawn, and runs `draw` there as that view.
    fn in_gap<R>(
        &mut self,
        gap: usize,
        cx: &mut App,
        draw: impl FnOnce(&mut Self, &mut App) -> R,
    ) -> R {
        let record = &self.rendered_frame.retained_views.records[gap];
        let entity = view_entity(&record.id).expect("a gap is a view");
        let layout_scope = record.layout_scope;
        let inherited = self.enter_gap(gap, false);
        let scope = self.layout_keys.enter_prepaint_scope(layout_scope);
        let untracked = cx.push_untracked_reads(entity);
        // Built for what changed in it, whatever the views around it are
        // built for: its items are built, and recorded.
        self.view_retention.build_scopes.push(false);
        let drawn = self.with_named_view(entity, ViewName::default(), |window| {
            draw(window, cx)
        });
        self.view_retention.build_scopes.pop();
        cx.pop_untracked_reads(untracked);
        self.layout_keys.exit_prepaint_scope(scope);
        self.leave_gap(inherited, false);
        drawn
    }

    /// Finds out how each gap of `splice` is drawn, building those that are
    /// built where they were as far as their layout; `None` if one asks for
    /// another layout than the one it had.
    fn prepare_splice(&mut self, splice: Splice, cx: &mut App) -> Option<PreparedSplice> {
        self.keep_copied_layouts(&splice);
        let mut gaps = Vec::with_capacity(splice.gaps.len());
        for &gap in &splice.gaps {
            gaps.push(self.prepare_gap(gap, cx)?);
        }
        Some(PreparedSplice { splice, gaps })
    }

    /// Claims the nodes that the views `splice` copies laid out as they
    /// prepainted, and their layouts' nodes. The gaps claim theirs as they
    /// are built.
    fn keep_copied_layouts(&mut self, splice: &Splice) {
        let Some(engine) = self.layout_engine.as_mut() else {
            return;
        };
        let records = &self.rendered_frame.retained_views.records;
        let keys_before = engine.claimed_keys_len();
        let mut index = splice.previous;
        while index <= splice.previous + records[splice.previous].nested {
            let nested = &records[index];
            if splice.gaps.contains(&index) {
                index += nested.nested + 1;
                continue;
            }
            for keys in nested.prepaint_layout_keys().chain(nested.layout_keys()) {
                engine.keep_retained(keys);
            }
            index += 1;
        }
        let keys_after = engine.claimed_keys_len();
        let retention = &mut self.view_retention;
        if retention.open_recordings > 0 {
            retention.nested_keys.push(keys_before..keys_after);
        }
    }

    /// Finds out how the view of last frame's record `gap` is drawn on its
    /// own, where it was; `None` if it asks for another layout than the one
    /// it had.
    fn prepare_gap(&mut self, gap: usize, cx: &mut App) -> Option<PreparedGap> {
        let record = &self.rendered_frame.retained_views.records[gap];
        let entity = view_entity(&record.id).expect("a gap is a view");
        let reason = self
            .own_rebuild_reason(record, cx)
            .unwrap_or(ViewRebuildReason::Notified);
        // A gap dirty only because views nested in it are is drawn again
        // around them in turn; its layout nodes were kept with the view
        // around it.
        let nested_only = reason == ViewRebuildReason::Notified
            && !self.view_retention.notified.contains(&entity)
            && self.rebuild_reason_besides_dirty(record, entity, cx).is_none();
        if nested_only && let Some(splice) = self.splice_gaps(gap, cx) {
            let rebuilds = self.view_retention.rebuilds.len();
            let prepared = self.in_gap(gap, cx, |window, cx| {
                window.transact(|window| window.prepare_splice(splice, cx).ok_or(()))
            });
            if let Ok(prepared) = prepared {
                return Some(PreparedGap::Spliced(prepared));
            }
            self.view_retention.rebuilds.truncate(rebuilds);
        }
        self.note_rebuild(entity, reason);
        let record = &self.rendered_frame.retained_views.records[gap];
        let Some(kept) = record.layout.clone().filter(|_| !record.source.cached) else {
            return Some(PreparedGap::AtBounds);
        };
        let id = record.id.clone();
        let bounds = record.context.bounds;
        let any_view = record.source.any_view.clone().expect("a gap can be built on its own");
        self.frame_work.stats.views_rendered += 1;
        self.take_hover_reads();
        self.view_retention.view_stack.push(id);
        let hovers_start = self.view_retention.hovers.len();
        let request = self.in_gap(gap, cx, |window, cx| {
            let mut render = |window: &mut Window, cx: &mut App| any_view.render_any(window, cx);
            window.request_kept_layout(gap, &kept, bounds, &mut render, cx)
        });
        self.take_hover_reads();
        self.view_retention.view_stack.pop();
        let hovers = self.view_retention.hovers.drain(hovers_start..).collect();
        let KeptLayoutRequest {
            element,
            layout_id: _,
            layout,
            dependencies,
            unchanged,
        } = request;
        unchanged.then_some(PreparedGap::Built {
            element,
            layout,
            dependencies,
            hovers,
        })
    }

    /// Prepaints the view of last frame's record `gap` where it was, drawn as
    /// [`Self::prepare_gap`] found.
    fn prepaint_gap(
        &mut self,
        gap: usize,
        prepared: PreparedGap,
        cx: &mut App,
    ) -> Option<(EntityId, ViewPrepaint)> {
        let record = &self.rendered_frame.retained_views.records[gap];
        let id = record.id.clone();
        let entity = view_entity(&id).expect("a gap is a view");
        // As a view that opted out does when it is reached in a view being
        // built (see `Window::reusable_view`): the views around it are
        // drawn on every frame it is drawn in.
        if cx.non_retainable_views.contains(&entity) {
            super::dependencies::note_state_read(&self.view_retention.every_frame);
        }
        let bounds = record.context.bounds;
        let any_view = record.source.any_view.clone().expect("a gap can be built on its own");
        let source = ViewSource {
            any_view: Some(any_view.clone()),
            cached: record.source.cached,
        };
        let root = record.layout.as_ref().map(|layout| layout.root);
        self.set_view_id(entity);
        let prepaint = self.in_gap(gap, cx, |window, cx| match prepared {
            PreparedGap::Spliced(splice) => window.prepaint_prepared_splice(splice, cx),
            PreparedGap::AtBounds => {
                let mut render = |window: &mut Window, cx: &mut App| any_view.render_any(window, cx);
                Some(window.build_view_at(bounds, &id, source, &mut render, cx))
            }
            PreparedGap::Built {
                mut element,
                layout,
                dependencies,
                hovers,
            } => {
                let offset = window.gap_offset(root, bounds);
                let record = window.with_absolute_element_offset(offset, |window| {
                    let recording = window.begin_record_prepaint(&id, source, cx);
                    window.view_retention.hovers.extend(hovers);
                    element.prepaint(window, cx);
                    window.finish_view_prepaint(recording, bounds, layout, Some(dependencies), cx)
                });
                Some(ViewPrepaint::Built { element, record })
            }
        });
        Some((entity, prepaint?))
    }

    /// The first of last frame's `records`, about to be copied inside the
    /// spliced view `around`, that is a view to build after all: versioned
    /// state it or a view nested in it read changed since the gaps were
    /// found. One that cannot be built on its own is copied as it was, and
    /// the window drawn once more.
    fn late_gap(&mut self, around: usize, records: Range<usize>) -> Option<usize> {
        let mut index = records.start;
        while index < records.end {
            let all = &self.rendered_frame.retained_views.records;
            let record = &all[index];
            let nested = record.nested;
            if self.read_state_changed(&record.dependencies) {
                if Self::buildable_on_its_own(record, &all[around]) {
                    return Some(index);
                }
                self.draw_once_more();
            }
            index += nested + 1;
        }
        None
    }

    /// Has the next frame drawn, on which what read state that changed in
    /// this one is found changed.
    fn draw_once_more(&self) {
        self.on_next_frame(|window, _| {
            window.invalidator.set_dirty(true, #[cfg(feature = "profiler")] || window.window_profiler.now());
        });
    }

    /// Builds the view of last frame's record `gap`, found by
    /// [`Self::late_gap`], where it was.
    fn prepaint_late_gap(&mut self, gap: usize, cx: &mut App) -> (EntityId, ViewPrepaint) {
        let records = &self.rendered_frame.retained_views.records;
        let record = &records[gap];
        let id = record.id.clone();
        let entity = view_entity(&id).expect("a gap is a view");
        let bounds = record.context.bounds;
        let root = record.layout.as_ref().map(|layout| layout.root);
        let any_view = record.source.any_view.clone().expect("a gap can be built on its own");
        let source = ViewSource {
            any_view: Some(any_view.clone()),
            cached: record.source.cached,
        };
        // Claimed with what the splice copies; the view lays them out again.
        if let Some(engine) = self.layout_engine.as_mut() {
            for record in &records[gap..=gap + record.nested] {
                for keys in record.prepaint_layout_keys() {
                    engine.release_kept(keys);
                }
            }
        }
        self.set_view_id(entity);
        let prepaint = self.in_gap(gap, cx, |window, cx| {
            let offset = window.gap_offset(root, bounds);
            window.with_absolute_element_offset(offset, |window| {
                let mut render = |window: &mut Window, cx: &mut App| any_view.render_any(window, cx);
                window.build_late(
                    gap, entity, ViewName::default(), bounds, &id, source, true, &mut render, cx,
                )
            })
        });
        (entity, prepaint)
    }

    /// Where a gap whose layout is rooted at `root` has to be offset to land
    /// where it was, at `bounds`, from where the layout it kept puts it.
    fn gap_offset(&mut self, root: Option<LayoutId>, bounds: Bounds<Pixels>) -> Point<Pixels> {
        let scale_factor = self.scale_factor();
        let laid_out = root
            .zip(self.layout_engine.as_mut())
            .map(|(root, engine)| engine.layout_bounds(root, scale_factor));
        laid_out.map_or(Point::default(), |laid_out| {
            bounds.origin - laid_out.origin.map(Into::into)
        })
    }

    /// Prepaints the view that [`Window::splice_layout`] laid out: last
    /// frame's prepaint, copied around the gaps, and the gaps built where
    /// they were. `None`, with nothing of it left, if a gap asked for another
    /// layout than the one it had: the view is built instead.
    pub(super) fn splice_prepaint(&mut self, splice: Splice, cx: &mut App) -> Option<ViewPrepaint> {
        let focus = self.next_frame.focus;
        let rebuilds = self.view_retention.rebuilds.len();
        let prepaint = self.transact(|window| {
            window
                .prepare_splice(splice, cx)
                .and_then(|prepared| window.prepaint_prepared_splice(prepared, cx))
                .ok_or(())
        });
        match prepaint {
            Ok(prepaint) => Some(prepaint),
            Err(()) => {
                self.next_frame.focus = focus;
                self.view_retention.rebuilds.truncate(rebuilds);
                // The gaps worked out where their nodes were, which the view
                // built instead lays out again.
                if let Some(engine) = self.layout_engine.as_mut() {
                    engine.forget_layout_bounds();
                }
                None
            }
        }
    }

    fn prepaint_prepared_splice(
        &mut self,
        prepared: PreparedSplice,
        cx: &mut App,
    ) -> Option<ViewPrepaint> {
        let PreparedSplice {
            splice:
                Splice {
                    previous,
                    gaps,
                    checked,
                },
            gaps: prepared_gaps,
        } = prepared;
        let (prepaint_range, last, dependencies, own_hovers, deadline) = {
            let source = &self.rendered_frame.retained_views;
            let record = &source.records[previous];
            // The earliest deadline of the views copied, not the record's,
            // which counts the gaps': a gap built because its deadline
            // passed says when it changes next as it is built, and the one it
            // replaced, already past, would ask for a frame at once, and so
            // on every frame for as long as the view is spliced. The views
            // around it read the same deadline, or they would be built at
            // the next frame for one nothing in them still has.
            let mut deadline: Option<Instant> = None;
            // The gaps were found in record order, so the walk meets them in
            // turn.
            let mut next_gaps = gaps.iter().peekable();
            let mut index = previous;
            while index <= previous + record.nested {
                if next_gaps.next_if_eq(&&index).is_some() {
                    index += source.records[index].nested + 1;
                    continue;
                }
                if let Some(at) = source.records[index].own_dependencies.rebuild_at {
                    deadline = Some(deadline.map_or(at, |earliest| earliest.min(at)));
                }
                index += 1;
            }
            let mut dependencies = record.dependencies.clone();
            dependencies.rebuild_at = deadline;
            (
                record.prepaint_range.clone(),
                previous + record.nested,
                dependencies,
                record.own_hovers.clone(),
                deadline,
            )
        };
        if let Some(deadline) = deadline {
            self.rebuild_at(deadline);
        }
        // What the view and the views copied with it read is read again; the
        // gaps read theirs as they are built.
        cx.replay_dependencies(&dependencies);
        self.take_hover_reads();
        let hovers_start = self.view_retention.hovers.len();
        self.view_retention.hovers.extend_from_slice(&own_hovers);

        let writes_now = cx.entities.write_generation();
        let start = self.prepaint_index();
        let index = {
            let record = &self.rendered_frame.retained_views.records[previous];
            let copy = ViewRecord {
                id: record.id.clone(),
                prepaint_range: start.clone()..start.clone(),
                paint_range: record.paint_range.clone(),
                paint: PaintStatus::Unpainted,
                nested: 0,
                context: record.context.clone(),
                paint_context: record.paint_context.clone(),
                dependencies: record.own_dependencies.written_up_to(writes_now),
                own_dependencies: record.own_dependencies.written_up_to(writes_now),
                prepaint_dependencies: record.own_dependencies.written_up_to(writes_now),
                hovers: own_hovers.clone(),
                own_hovers: own_hovers.clone(),
                groups: record.groups.clone(),
                fresh_hitboxes: 0..0,
                prepaint_layout_keys: record.prepaint_layout_keys.clone(),
                layout: record.layout.clone(),
                unsettled: false,
                stays_put: record.stays_put,
                read_mask: record.read_mask,
                moved: None,
                paint_mask: record.paint_mask,
                source: record.source.clone(),
                layout_scope: record.layout_scope,
                inherited_groups: record.inherited_groups.clone(),
                layout_blocked: false,
                item: false,
                set_aside: None,
            };
            let target = &mut self.next_frame.retained_views;
            target.reused_any = true;
            let index = target.push(copy);
            target.open.push(index);
            index
        };
        let id = self.next_frame.retained_views.records[index].id.clone();
        self.view_retention.view_stack.push(id);

        let mut dispatch = OpenDispatchCopy::default();
        let mut copied = Vec::new();
        let mut prepainted = Vec::with_capacity(gaps.len());
        let mut cursor = prepaint_range.start.clone();
        let mut next_record = previous + 1;
        let mut planned = gaps.iter().copied().zip(prepared_gaps).peekable();
        loop {
            let copied_until = planned.peek().map_or(last + 1, |(gap, _)| *gap);
            // The gaps were found before any was prepainted. What a list
            // among them measured since then changed what a view after it
            // read, which is one more gap.
            let (gap, prepared) = match self.late_gap(previous, next_record..copied_until) {
                Some(gap) => (gap, None),
                None => match planned.next() {
                    Some((gap, prepared)) => (gap, Some(prepared)),
                    None => break,
                },
            };
            let (gap_range, gap_nested) = {
                let gap_record = &self.rendered_frame.retained_views.records[gap];
                (gap_record.prepaint_range.clone(), gap_record.nested)
            };
            let stretch_start = self.prepaint_index();
            if !self.copy_prepaint_stretch(cursor.clone()..gap_range.start.clone(), &mut dispatch)
            {
                return self.abandon_splice_prepaint(&mut dispatch);
            }
            self.copy_records(
                next_record..gap,
                (&cursor, &stretch_start),
                (index, prepainted.len()),
                &mut copied,
                cx,
            );
            // The gap's element pushed its dispatch node just before the
            // gap began, which was copied with the stretch before it: the
            // gap hangs off it again.
            let element_node = gap_range
                .start
                .dispatch_tree_index
                .checked_sub(1)
                .map(DispatchNodeId);
            self.next_frame
                .dispatch_tree
                .close_copied_to(&mut dispatch.open, element_node);
            let node = match element_node.and_then(|node| dispatch.copied(node)) {
                Some(node) if self.next_frame.dispatch_tree.active_node_id() == Some(node) => node,
                _ => {
                    let node = self.next_frame.dispatch_tree.push_node();
                    dispatch.open.push(DispatchNodeId(usize::MAX));
                    node
                }
            };
            let drawn = match prepared {
                Some(prepared) => self.prepaint_gap(gap, prepared, cx),
                None => Some(self.prepaint_late_gap(gap, cx)),
            };
            let Some((entity, prepaint)) = drawn else {
                return self.abandon_splice_prepaint(&mut dispatch);
            };
            prepainted.push(PrepaintedGap {
                previous: gap,
                entity,
                id: self.rendered_frame.retained_views.records[gap].id.clone(),
                node,
                prepaint,
            });
            cursor = gap_range.end;
            next_record = gap + gap_nested + 1;
        }
        let stretch_start = self.prepaint_index();
        if !self.copy_prepaint_stretch(cursor.clone()..prepaint_range.end, &mut dispatch) {
            return self.abandon_splice_prepaint(&mut dispatch);
        }
        self.copy_records(
            next_record..last + 1,
            (&cursor, &stretch_start),
            (index, prepainted.len()),
            &mut copied,
            cx,
        );
        self.next_frame
            .dispatch_tree
            .close_copied_to(&mut dispatch.open, None);
        let end = self.prepaint_index();
        // What the view itself read cannot be read again without building it,
        // and its gaps are prepainted already.
        if self.read_state_changed(&self.next_frame.retained_views.records[index].own_dependencies) {
            self.draw_once_more();
        }

        self.take_hover_reads();
        self.view_retention.view_stack.pop();
        let views = &mut self.next_frame.retained_views;
        views.open.retain(|open| *open != index);
        let nested = views.records.len() - index - 1;
        // What it read, and the hovers it was drawn by: its own, and those
        // of the views nested in it, copied or built, as of when they were
        // checked, as a view built now would have them: what changed before
        // was looked at and changed nothing.
        let mut dependencies = views.records[index].own_dependencies.checked_as_of(checked);
        let mut prepaint_dependencies = dependencies.clone();
        let mut all_hovers: Vec<HoverRead> = own_hovers.to_vec();
        let mut unsettled = false;
        let mut stays_put = views.records[index].stays_put;
        let mut read_mask = views.records[index].read_mask;
        let mut nested_index = index + 1;
        while nested_index <= index + nested {
            let record = &views.records[nested_index];
            dependencies = dependencies.union(&record.dependencies.checked_as_of(checked));
            prepaint_dependencies = prepaint_dependencies
                .union(&record.prepaint_dependencies.checked_as_of(checked));
            // A gap that opted out is built on every frame, and so is drawn
            // in a view that is drawn on every frame, spliced around it.
            if view_entity(&record.id).is_some_and(|view| cx.non_retainable_views.contains(&view))
            {
                dependencies = dependencies.with_state_read(&self.view_retention.every_frame);
            }
            all_hovers.extend_from_slice(&record.hovers);
            unsettled |= record.unsettled;
            stays_put |= record.stays_put;
            read_mask |= record.read_mask;
            nested_index += record.nested + 1;
        }
        let record = &mut views.records[index];
        record.prepaint_range = start..end;
        record.nested = nested;
        record.dependencies = dependencies;
        record.prepaint_dependencies = prepaint_dependencies;
        record.hovers = all_hovers.into();
        record.unsettled = unsettled;
        record.stays_put = stays_put;
        record.read_mask = read_mask;
        let retention = &mut self.view_retention;
        let hovers_end = retention.hovers.len();
        retention.hover_nested.push(hovers_start..hovers_end);
        self.frame_work.stats.views_reused += 1;
        self.frame_work.stats.views_spliced += 1;
        Some(ViewPrepaint::Spliced(SplicedPrepaint {
            previous,
            index,
            gaps: prepainted,
            copied,
        }))
    }

    /// Leaves a splice that cannot be drawn: what it prepainted is rolled back
    /// by the transaction around it, and the view is built instead.
    fn abandon_splice_prepaint(&mut self, dispatch: &mut OpenDispatchCopy) -> Option<ViewPrepaint> {
        self.next_frame
            .dispatch_tree
            .close_copied_to(&mut dispatch.open, None);
        self.take_hover_reads();
        self.view_retention.view_stack.pop();
        None
    }

    /// For a deferred draw copied from the last frame that drew one view,
    /// the views `records` there in `prepaint_range` (see
    /// [`Window::drew_one_view_prepaint`]), builds the view where it was if
    /// something in it has to be built, as a gap of a splice is built (or
    /// spliced in turn), and returns it with where its prepaint began. `None`,
    /// with nothing done, to draw it again from the last frame: nothing in it
    /// has to be built, or it cannot be built on its own, which then has the
    /// frame drawn again from scratch before it is presented.
    pub(crate) fn rebuild_deferred_view(
        &mut self,
        records: &Range<usize>,
        prepaint_range: &Range<PrepaintStateIndex>,
        enclosing: &super::EnclosingViews,
        cx: &mut App,
    ) -> Option<(RebuiltDeferredView, PrepaintStateIndex)> {
        let (view, whole) = {
            let source = &self.rendered_frame.retained_views.records;
            let view = super::one_view(source, records)?;
            (view, super::prepaint_spans(&source[view].prepaint_range, prepaint_range))
        };
        let inside_notified = mem::replace(
            &mut self.view_retention.deferred_inside_notified,
            enclosing.inside_notified(),
        );
        let rebuilt = self.rebuild_deferred_view_at(view, whole, cx);
        self.view_retention.deferred_inside_notified = inside_notified;
        rebuilt
    }

    fn rebuild_deferred_view_at(
        &mut self,
        view: usize,
        whole: bool,
        cx: &mut App,
    ) -> Option<(RebuiltDeferredView, PrepaintStateIndex)> {
        let (needs_building, buildable) = {
            let records = &self.rendered_frame.retained_views.records;
            let record = &records[view];
            let needs_building = (view..=view + record.nested)
                .any(|inner| self.own_rebuild_reason(&records[inner], cx).is_some());
            (needs_building, whole && Self::buildable_on_its_own(record, record))
        };
        #[cfg(test)]
        let buildable =
            buildable && FORCED_REFUSAL.get() != Some(DeferredRebuildRefusal::NotOnItsOwn);
        if !needs_building {
            return None;
        }
        if !buildable {
            // Copied as it was, it shows what it read last frame, so this
            // frame is drawn again from scratch before it is presented.
            self.view_retention.redraw_from_scratch = true;
            return None;
        }
        let built = self.transact(|window| {
            let prepared = window.prepare_gap(view, cx).ok_or(())?;
            // Where the draw begins, as one built with its element does: what
            // the view did to be laid out comes before, not in it.
            let start = window.prepaint_index();
            let node = window.next_frame.dispatch_tree.push_node();
            let built = window.prepaint_gap(view, prepared, cx);
            #[cfg(test)]
            let built = built.filter(|_| {
                FORCED_REFUSAL.get() != Some(DeferredRebuildRefusal::AnotherLayout)
            });
            window.next_frame.dispatch_tree.pop_node();
            built.map(|(entity, prepaint)| (start, node, entity, prepaint)).ok_or(())
        });
        let Ok((start, node, entity, prepaint)) = built else {
            // It asked for another layout than the one it had, which only the
            // views around it can lay out: as above, this frame is drawn
            // again from scratch before it is presented.
            self.view_retention.redraw_from_scratch = true;
            return None;
        };
        Some((
            RebuiltDeferredView(PrepaintedGap {
                previous: view,
                entity,
                id: self.rendered_frame.retained_views.records[view].id.clone(),
                node,
                prepaint,
            }),
            start,
        ))
    }

    /// Paints the view [`Window::rebuild_deferred_view`] built, where it was
    /// painted last frame.
    pub(crate) fn paint_rebuilt_deferred_view(
        &mut self,
        rebuilt: &mut RebuiltDeferredView,
        cx: &mut App,
    ) {
        let gap = &mut rebuilt.0;
        let inherited = self.enter_gap(gap.previous, true);
        let (glass, opacity_cycles, rotations, offset_cycles) = {
            let record = &self.rendered_frame.retained_views.records[gap.previous];
            (
                record.paint_context.glass_content,
                record.paint_context.opacity_cycle,
                record.paint_context.rotation,
                record.paint_context.offset_cycle,
            )
        };
        let glass_before = mem::replace(&mut self.glass_content, glass);
        let cycles_before = mem::replace(
            &mut self.opacity_cycle_stack,
            opacity_cycles.into_iter().collect(),
        );
        let rotations_before = mem::replace(
            &mut self.rotation_animation_stack,
            rotations.into_iter().collect(),
        );
        let offsets_before = mem::replace(
            &mut self.offset_cycle_stack,
            offset_cycles.into_iter().collect(),
        );
        let shimmers_before = mem::take(&mut self.text_shimmer_stack);
        self.next_frame.dispatch_tree.set_active_node(gap.node);
        self.paint_retained_view(gap.entity, ViewName::default(), &gap.id, &mut gap.prepaint, cx);
        self.text_shimmer_stack = shimmers_before;
        self.opacity_cycle_stack = cycles_before;
        self.rotation_animation_stack = rotations_before;
        self.offset_cycle_stack = offsets_before;
        self.glass_content = glass_before;
        self.leave_gap(inherited, true);
    }

    /// Paints the view [`Window::splice_prepaint`] prepainted: last frame's
    /// paint, copied around the gaps, and the gaps painted where they were.
    pub(super) fn splice_paint(&mut self, spliced: &mut SplicedPrepaint, cx: &mut App) {
        let SplicedPrepaint {
            previous,
            index,
            gaps,
            copied,
        } = spliced;
        let (paint_range, recorded) = {
            let record = &self.rendered_frame.retained_views.records[*previous];
            (record.paint_range.clone(), record.paint_context.clone())
        };
        let current = self.paint_context();
        let paint_mask = self.current_content_mask();
        let id = self.next_frame.retained_views.records[*index].id.clone();
        self.take_hover_reads();
        self.view_retention.view_stack.push(id);
        let groups_start = self.view_retention.group_reads.len();
        let hitboxes = {
            let range = &self.next_frame.retained_views.records[*index].prepaint_range;
            range.start.hitboxes_index..range.end.hitboxes_index
        };

        // What the gaps read as they paint (an input's caret, read by its
        // text element) is what this view read too. Its dependencies were
        // put together as it prepainted, before the gaps painted, so without
        // this the next frame would draw it again whole, gaps and all, from a
        // record that never saw those reads. The hovers they are painted by
        // are its own likewise.
        let painted_reads = cx.begin_recording_dependencies();
        let painted_hovers = self.view_retention.hovers.len();
        let start = self.paint_index();
        let mut stretches: Vec<(crate::window::PaintIndex, crate::window::PaintIndex)> =
            Vec::with_capacity(gaps.len() + 1);
        let mut cursor = paint_range.start.clone();
        for gap in gaps.iter_mut() {
            let gap_range = self.rendered_frame.retained_views.records[gap.previous]
                .paint_range
                .clone();
            stretches.push((cursor.clone(), self.paint_index()));
            self.reuse_paint_moved(
                cursor.clone()..gap_range.start.clone(),
                recorded.transition,
                current.transition,
                None,
            );
            let inherited = self.enter_gap(gap.previous, true);
            let (glass, opacity_cycles, rotations, offset_cycles) = {
                let record = &self.rendered_frame.retained_views.records[gap.previous];
                (
                    record.paint_context.glass_content,
                    record.paint_context.opacity_cycle,
                    record.paint_context.rotation,
                    record.paint_context.offset_cycle,
                )
            };
            let glass_before = mem::replace(&mut self.glass_content, glass);
            let cycles_before = mem::replace(
                &mut self.opacity_cycle_stack,
                opacity_cycles.into_iter().collect(),
            );
            let rotations_before = mem::replace(
                &mut self.rotation_animation_stack,
                rotations.into_iter().collect(),
            );
            let offsets_before = mem::replace(
                &mut self.offset_cycle_stack,
                offset_cycles.into_iter().collect(),
            );
            let shimmers_before = mem::take(&mut self.text_shimmer_stack);
            self.next_frame.dispatch_tree.set_active_node(gap.node);
            self.paint_retained_view(
                gap.entity,
                ViewName::default(),
                &gap.id,
                &mut gap.prepaint,
                cx,
            );
            self.text_shimmer_stack = shimmers_before;
            self.opacity_cycle_stack = cycles_before;
            self.rotation_animation_stack = rotations_before;
            self.offset_cycle_stack = offsets_before;
            self.glass_content = glass_before;
            self.leave_gap(inherited, true);
            cursor = gap_range.end;
        }
        stretches.push((cursor.clone(), self.paint_index()));
        self.reuse_paint_moved(
            cursor..paint_range.end,
            recorded.transition,
            current.transition,
            None,
        );
        let end = self.paint_index();

        // The records copied along land where their stretch did.
        for &(copy, stretch) in copied.iter() {
            let (from, to) = &stretches[stretch];
            let record = &mut self.next_frame.retained_views.records[copy];
            if let PaintStatus::Pending { .. } = record.paint {
                record.paint_range =
                    record.paint_range.start.shifted(from, to)..record.paint_range.end.shifted(from, to);
                record.paint = PaintStatus::Painted { source: None };
            }
        }

        let painted_reads = cx.finish_recording_dependencies(painted_reads);
        self.take_hover_reads();
        self.view_retention.view_stack.pop();
        // The groups the gaps resolved outside the view, besides its own.
        let new_groups: Vec<_> = self.view_retention.group_reads[groups_start..]
            .iter()
            .filter(|read| {
                read.hitbox.is_none_or(|hitbox| {
                    !self.next_frame.hitboxes[hitboxes.clone()]
                        .iter()
                        .any(|inside| inside.id == hitbox)
                })
            })
            .cloned()
            .collect();
        let own_hovers;
        {
            let record = &mut self.next_frame.retained_views.records[*index];
            record.paint_range = start..end;
            record.paint = PaintStatus::Painted { source: None };
            record.dependencies = record.dependencies.union(&painted_reads.all);
            let painted_hovers = &self.view_retention.hovers[painted_hovers..];
            if !painted_hovers.is_empty() {
                record.hovers = record.hovers.iter().chain(painted_hovers).copied().collect();
            }
            record.paint_context = current.clone();
            record.paint_mask = paint_mask;
            if !new_groups.is_empty() {
                let mut groups = record.groups.to_vec();
                for read in new_groups {
                    if !groups.contains(&read) {
                        groups.push(read);
                    }
                }
                record.groups = groups.into();
            }
            own_hovers = record.own_hovers.clone();
        }
        // As for a view drawn again whole, what it inherits at paint and the
        // hovers checked against last frame's hitboxes are only known now:
        // either changed builds it on the next frame.
        if !own_hovers.iter().all(|hover| hover.unchanged(self))
            || !recorded.effects_match(&current)
        {
            self.request_animation_frame();
        }
    }
}
