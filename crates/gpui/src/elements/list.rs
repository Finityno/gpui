//! A list element that can be used to render a large number of differently sized elements
//! efficiently. Clients of this API need to ensure that elements outside of the scrolled
//! area do not change their height for this element to function correctly. If your elements
//! do change height, notify the list element via [`ListState::splice`] or [`ListState::reset`].
//! In order to minimize re-renders, this element's state is stored intrusively
//! on your own views, so that your code can coordinate directly with the list element's cached state.
//!
//! If all of your elements are the same height, see [`crate::UniformList`] for a simpler API

use crate::{
    Along as _, AnyElement, App, AvailableSpace, Axis, Bounds, ContentMask, DispatchPhase, Edges,
    Element, EntityId, FocusHandle, GlobalElementId, Hitbox, HitboxBehavior, InspectorElementId,
    Overflow, Pixels, Point, ScrollEvent, Size, Style, StyleRefinement,
    Styled, Window, point, px, size, window::view_retention::list_rows::RowLayout,
};
use smallvec::SmallVec;
use refineable::Refineable as _;
use std::{cell::RefCell, collections::VecDeque, mem, ops::Range, rc::Rc};
use sum_tree::{Bias, Dimensions, SumTree};

type RenderItemFn = dyn FnMut(usize, &mut Window, &mut App) -> AnyElement + 'static;

/// Construct a new list element
pub fn list(
    state: ListState,
    render_item: impl FnMut(usize, &mut Window, &mut App) -> AnyElement + 'static,
) -> List {
    List {
        state,
        render_item: Box::new(render_item),
        style: StyleRefinement::default(),
        sizing_behavior: ListSizingBehavior::default(),
        measured_item_width: None,
        rows_replayed: None,
    }
}

type RowsReplayedFn = dyn FnMut(&[usize], &mut Window, &mut App) + 'static;

/// A list element
pub struct List {
    state: ListState,
    render_item: Box<RenderItemFn>,
    style: StyleRefinement,
    sizing_behavior: ListSizingBehavior,
    measured_item_width: Option<Box<dyn Fn(Pixels) -> Pixels>>,
    rows_replayed: Option<Box<RowsReplayedFn>>,
}

impl List {
    /// Set the sizing behavior for the list.
    pub fn with_sizing_behavior(mut self, behavior: ListSizingBehavior) -> Self {
        self.sizing_behavior = behavior;
        self
    }

    /// Declare the width item content is actually laid out at, as a function of
    /// the list's own width.
    ///
    /// Cached item heights are dropped whenever the list's width changes,
    /// because an item that fills the list re-wraps at the new width. That is
    /// the wrong key for a list whose items do *not* fill it — a transcript
    /// that hands each row a definite width clamped to a maximum keeps laying
    /// its rows out at exactly the same width while the list around them
    /// resizes, so every height is discarded and re-measured to arrive at the
    /// identical answer. Re-measuring means re-shaping text, which is the
    /// expensive part, and a dock animation resizes the list on every frame of
    /// the slide.
    ///
    /// The closure receives the list's width and returns the width items are
    /// laid out at; heights are then invalidated when *that* changes. Callers
    /// must return a width that genuinely determines item layout, or items will
    /// keep stale heights after a resize.
    pub fn measured_item_width(mut self, width: impl Fn(Pixels) -> Pixels + 'static) -> Self {
        self.measured_item_width = Some(Box::new(width));
        self
    }

    /// Calls `handler`, as the list prepaints, with the rows it drew again
    /// from the last frame without calling its row closure for them, with
    /// list row replay on ([`App::set_list_row_replay`]): for what the row
    /// closure notes about the rows it is called for on every frame (that
    /// they are shown, what they hold on to) to be noted for these too.
    pub fn on_rows_replayed(
        mut self,
        handler: impl FnMut(&[usize], &mut Window, &mut App) + 'static,
    ) -> Self {
        self.rows_replayed = Some(Box::new(handler));
        self
    }
}

/// The list state that views must hold on behalf of the list element.
#[derive(Clone)]
pub struct ListState(Rc<RefCell<StateInner>>);

impl crate::window::view_retention::PositionedState for RefCell<StateInner> {
    fn translate(&self, by: Point<Pixels>) {
        if let Some(bounds) = self.borrow_mut().last_layout_bounds.as_mut() {
            bounds.origin += by;
        }
    }
}

impl std::fmt::Debug for ListState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ListState")
    }
}

struct StateInner {
    scroll_bounce: crate::scroll_bounce::ScrollBounce,
    scroll_bounce_bottom_inset: Pixels,
    last_layout_bounds: Option<Bounds<Pixels>>,
    /// Width items were last measured at. Equal to the list's own width unless
    /// the caller overrode it with [`List::measured_item_width`].
    last_measured_item_width: Option<Pixels>,
    last_padding: Option<Edges<Pixels>>,
    items: SumTree<ListItem>,
    logical_scroll_top: Option<ListOffset>,
    alignment: ListAlignment,
    overdraw: Pixels,
    reset: bool,
    scroll_handler: Option<Box<dyn FnMut(&ListScrollEvent, &mut Window, &mut App)>>,
    scrollbar_drag_start_height: Option<Pixels>,
    measuring_behavior: ListMeasuringBehavior,
    pending_scroll: Option<PendingScroll>,
    follow_state: FollowState,
    item_measurement_ready: Option<Box<dyn Fn(usize, &App) -> bool>>,
    height_hint_measurements: HeightHintMeasurements,
    /// Bumped whenever what the list's state answers changes; see
    /// [`ListState::changing`].
    version: crate::window::view_retention::dependencies::StateVersion,
    /// Bumped whenever an item's height or residency changes, which the
    /// per-item readers answer from and `version` does not cover: items can
    /// be measured without the total height changing.
    item_version: crate::window::view_retention::dependencies::StateVersion,
    /// Bumped when the list is scrolled, by the wheel, a scrollbar or a call,
    /// or told to follow its end or how to align, all of which the list
    /// element carries out as it prepaints: the view drawing the list depends
    /// on this rather than on `version`, which that prepaint bumps whenever it
    /// measures or moves anything, and which would build the view on the
    /// frame after every one it was built in. With row replay on, a frame
    /// that built that view only for this draws its rows again.
    scrolls: crate::window::view_retention::dependencies::StateVersion,
    /// Bumped when the rows are spliced, reset or remeasured, or the width
    /// they are laid out at changes: every row's record reads it, with row
    /// replay on, since rows are known by their index.
    rows: crate::window::view_retention::dependencies::StateVersion,
    /// Bumped when what [`ListState::is_scrolled_to_end`] answers changes,
    /// which a view asking it reads instead of `version`; `at_end_answer` is
    /// what it answered when last compared.
    at_end: crate::window::view_retention::dependencies::StateVersion,
    at_end_answer: Option<bool>,
    /// Tells this list's rows' records from another list's; see
    /// [`crate::window::view_retention::list_rows`].
    serial: u64,
    /// With list row replay on, or with recorded items in its rows, the scale
    /// factor the list was last prepainted at: the wheel and the scrollbar
    /// then scroll it by whole device pixels, which is what its rows, or the
    /// items in them, can be drawn again moved by.
    snap_scale: Option<f32>,
    /// Whether a row ever laid out [`crate::RecordedItems`].
    holds_recorded_items: bool,
    /// The wheel scroll the snapping left over, carried into the events of
    /// the next listener painted, and the listener whose events scroll from
    /// that carry: a slow wheel still moves the list, a device pixel at a
    /// time. Each painted listener adds up its own events from zero, so the
    /// carry is taken up per listener, not per position: a list painted
    /// again where it was (its view built for another reason) would
    /// otherwise lose what the last listener left over and stall.
    wheel_remainder: Pixels,
    wheel_carry: Pixels,
    wheel_listener: Option<u64>,
    /// How many wheel listeners the list has painted, which stamps each.
    wheel_listeners_painted: u64,
    /// The run of items `layout_items` walks, kept across frames so its
    /// capacity is reused instead of regrown every frame. Empty between calls.
    measured_items_scratch: VecDeque<ListItem>,
    /// How many item layouts the previous `layout_items` produced, used to
    /// size the next frame's buffer up front.
    last_item_layout_count: usize,
    /// An item whose top the layout keeps where it stands; see
    /// [`ListState::hold_item_top`].
    held_item: Option<HeldItem>,
}

/// How far the held item may stand from where it is held before a layout
/// corrects it: half a pixel, below which rounding moves it no more than it
/// moves anything else.
const HELD_ITEM_TOLERANCE: Pixels = px(0.5);

/// An item [`ListState::hold_item_top`] keeps in place.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HeldItem {
    item_ix: usize,
    /// Its top, below the top of the list's bounds.
    top: Pixels,
}

/// Why a prepaint pass has to be laid out again before anything is drawn.
enum PrepaintRetry {
    /// A child asked to be scrolled into view.
    Autoscroll(ListOffset),
    /// Items above the held item changed height in this layout.
    HeldItem(ListOffset),
    /// A row laid out from its record could not be drawn again, and built
    /// asked for another size than it had: the rows are laid out again,
    /// built.
    ReplayedRowResized,
}

/// What can be read of a list's state, compared before and after a change.
#[derive(PartialEq)]
struct ListObserved {
    scroll_top: (usize, Pixels),
    pending_scroll: Option<PendingScroll>,
    item_count: usize,
    height: Pixels,
    follow_state: FollowState,
    alignment: ListAlignment,
    bounds: Option<Bounds<Pixels>>,
    padding: Option<Edges<Pixels>>,
    scrollbar_drag_start_height: Option<Pixels>,
}

#[derive(Clone, Copy, Debug, Default)]
struct HeightHintMeasurements {
    count: usize,
    signed_error: Pixels,
    absolute_error: Pixels,
    max_absolute_error: Pixels,
}

impl HeightHintMeasurements {
    fn record(&mut self, item: &ListItem, measured_height: Pixels) {
        let ListItem::Unmeasured {
            size_hint: Some(size_hint),
            height_is_exact: false,
            ..
        } = item
        else {
            return;
        };
        let error = measured_height - size_hint.height;
        let absolute_error = px(f32::from(error).abs());
        self.count = self.count.saturating_add(1);
        self.signed_error += error;
        self.absolute_error += absolute_error;
        self.max_absolute_error = self.max_absolute_error.max(absolute_error);
    }
}

/// A zero-allocation snapshot of the state used to size and position a list.
#[derive(Clone, Copy, Debug, Default)]
pub struct ListStateDiagnostics {
    /// Total number of items represented by the list.
    pub item_count: usize,
    /// Items whose exact laid-out height is known.
    pub measured_item_count: usize,
    /// Unmeasured items that contribute a height hint to the scroll extent.
    pub hinted_item_count: usize,
    /// Unmeasured items whose caller-provided height is exact for the current layout key.
    pub exact_unmeasured_item_count: usize,
    /// Unmeasured items that currently contribute no height to the scroll extent.
    pub unknown_item_count: usize,
    /// Current content height, including list padding.
    pub content_height: Pixels,
    /// Height of the last laid-out viewport.
    pub viewport_height: Pixels,
    /// Current pixel scroll position according to measured sizes and hints.
    pub scroll_offset: Pixels,
    /// Maximum pixel scroll position according to measured sizes and hints.
    pub max_scroll_offset: Pixels,
    /// Logical item and intra-item offset anchoring the viewport.
    pub logical_scroll_top: ListOffset,
    /// Whether tail-follow mode is actively following new content.
    pub is_following_tail: bool,
    /// Whether the scrollbar is holding the content extent fixed during a drag.
    pub is_scrollbar_dragging: bool,
    /// Hinted items that have since been measured exactly in this reset cycle.
    pub height_hint_measurement_count: usize,
    /// Sum of `measured - hinted` height across those items.
    pub height_hint_signed_error: Pixels,
    /// Sum of absolute hint error across those items.
    pub height_hint_absolute_error: Pixels,
    /// Largest absolute error observed for one hinted item.
    pub height_hint_max_absolute_error: Pixels,
}

/// The height information retained for one list item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ListItemHeight {
    /// The item has not been measured and has no estimate.
    Unknown,
    /// The item has not been measured, but contributes this height to the extent.
    Hint(Pixels),
    /// The item has not been rendered, but its height is exact for the current layout key.
    Exact(Pixels),
    /// The item has been laid out at this exact height.
    Measured(Pixels),
}

/// Caller-provided height knowledge for an item that has not been rendered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ListItemHeightEstimate {
    /// The height is provisional and should be verified throughout the overdraw band.
    Hint(Pixels),
    /// The height is exact for the current layout key and only needs layout when visible.
    Exact(Pixels),
}

impl ListItemHeightEstimate {
    fn height(self) -> Pixels {
        match self {
            Self::Hint(height) | Self::Exact(height) => height,
        }
    }

    fn is_exact(self) -> bool {
        matches!(self, Self::Exact(_))
    }
}

/// Deferred scroll adjustment applied after the scroll-top item has been remeasured.
///
/// An absolute pending scroll preserves the same pixel offset into the item, which keeps
/// visible text stable while content is appended to or removed from that item. A
/// proportional pending scroll preserves the same fractional position within the item,
/// which is useful when the whole list is being resized and each item scales similarly.
#[derive(Clone, PartialEq)]
enum PendingScroll {
    Reveal { item_ix: usize, space_above: Pixels },
    /// Preserve the same pixel offset into the item after it is remeasured.
    Absolute { item_ix: usize, offset: Pixels },
    /// Preserve the same fractional offset into the item after it is remeasured.
    Proportional(PendingScrollFraction),
}

/// Keeps track of a fractional scroll position within an item for restoration
/// after remeasurement.
#[derive(Clone, PartialEq)]
struct PendingScrollFraction {
    /// The index of the item to scroll within.
    item_ix: usize,
    /// Fractional offset (0.0 to 1.0) within the item's height.
    fraction: f32,
}

/// Determines how remeasurement preserves the scroll position when the scroll-top item
/// changes height.
enum ScrollAnchor {
    /// Preserve the same pixel offset into the scroll-top item.
    Absolute,
    /// Preserve the same fractional position within the scroll-top item.
    Proportional,
}

/// Controls whether the list automatically follows new content at the end.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FollowMode {
    /// Normal scrolling — no automatic following.
    #[default]
    Normal,
    /// The list should auto-scroll along with the tail, when scrolled to bottom.
    Tail,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum FollowState {
    #[default]
    Normal,
    Tail {
        is_following: bool,
    },
}

impl FollowState {
    fn is_following(&self) -> bool {
        matches!(self, FollowState::Tail { is_following: true })
    }

    fn has_stopped_following(&self) -> bool {
        matches!(
            self,
            FollowState::Tail {
                is_following: false
            }
        )
    }

    fn start_following(&mut self) {
        if let FollowState::Tail {
            is_following: false,
        } = self
        {
            *self = FollowState::Tail { is_following: true };
        }
    }

    fn stop_following(&mut self) {
        if let FollowState::Tail { is_following: true } = self {
            *self = FollowState::Tail {
                is_following: false,
            };
        }
    }
}

/// Whether the list is scrolling from top to bottom or bottom to top.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ListAlignment {
    /// The list is scrolling from top to bottom, like most lists.
    Top,
    /// The list is scrolling from bottom to top, like a chat log.
    Bottom,
}

/// A scroll event that has been converted to be in terms of the list's items.
pub struct ListScrollEvent {
    /// The range of items currently visible in the list, after applying the scroll event.
    pub visible_range: Range<usize>,

    /// The number of items that are currently visible in the list, after applying the scroll event.
    pub count: usize,

    /// Whether the list has been scrolled.
    pub is_scrolled: bool,

    /// Whether the list is currently in follow-tail mode (auto-scrolling to end).
    pub is_following_tail: bool,
}

/// The sizing behavior to apply during layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ListSizingBehavior {
    /// The list should calculate its size based on the size of its items.
    Infer,
    /// The list should not calculate a fixed size.
    #[default]
    Auto,
}

/// The measuring behavior to apply during layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ListMeasuringBehavior {
    /// Measure all items in the list.
    /// Note: This can be expensive for the first frame in a large list.
    Measure(bool),
    /// Only measure visible items
    #[default]
    Visible,
}

impl ListMeasuringBehavior {
    fn reset(&mut self) {
        match self {
            ListMeasuringBehavior::Measure(has_measured) => *has_measured = false,
            ListMeasuringBehavior::Visible => {}
        }
    }
}

/// The horizontal sizing behavior to apply during layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ListHorizontalSizingBehavior {
    /// List items' width can never exceed the width of the list.
    #[default]
    FitList,
    /// List items' width may go over the width of the list, if any item is wider.
    Unconstrained,
}

struct LayoutItemsResponse {
    max_item_width: Pixels,
    scroll_top: ListOffset,
    item_layouts: VecDeque<ItemLayout>,
}

struct ItemLayout {
    index: usize,
    element: ItemElement,
    size: Size<Pixels>,
}

/// A row the list draws this frame.
enum ItemElement {
    /// Built by the row closure. With row replay on, it is recorded as `row`
    /// says, to be drawn again on a later frame.
    Built {
        element: AnyElement,
        row: Option<RecordedRow>,
    },
    /// Drawn again from last frame's record `previous` of the row, without
    /// being built; `record` is its record in this frame once prepainted.
    /// See [`crate::window::view_retention::list_rows`].
    Replayed {
        previous: usize,
        record: Option<usize>,
    },
}

/// A row built this frame and recorded under `id`: its layout until it is
/// prepainted, then its record.
struct RecordedRow {
    id: GlobalElementId,
    layout: Option<RowLayout>,
    record: Option<usize>,
}

/// What laying out the rows a frame shows does with their records, with
/// row replay on.
#[derive(Clone, Copy)]
struct RowRecords {
    /// Whether a row nothing changed for is drawn again from its record
    /// instead of being built.
    replay: bool,
}

/// Lays out row `index` of the list `serial`, whose rows version is
/// `rows_version`, at `available_space`: from last frame's record of it with
/// `records` saying so, if nothing it read changed, or built by
/// `render_item`, and recorded with `records`.
#[allow(clippy::too_many_arguments)]
fn lay_out_row(
    index: usize,
    item: &ListItem,
    records: Option<RowRecords>,
    serial: u64,
    rows_version: &crate::window::view_retention::dependencies::StateVersion,
    available_space: Size<AvailableSpace>,
    render_item: &mut RenderItemFn,
    window: &mut Window,
    cx: &mut App,
) -> (ItemElement, Size<Pixels>) {
    let Some(records) = records else {
        let mut element = render_item(index, window, cx);
        let size = window.layout_as_list_item(&mut element, index, available_space, cx);
        return (ItemElement::Built { element, row: None }, size);
    };
    let id = window.list_row_id(serial, index);
    if records.replay
        && let Some(size) = item.size()
        && let Some(previous) = window.replayable_list_row(&id, size, cx)
    {
        return (
            ItemElement::Replayed {
                previous,
                record: None,
            },
            size,
        );
    }
    let (element, size, layout) =
        build_recorded_row(index, rows_version, available_space, render_item, window, cx);
    (
        ItemElement::Built {
            element,
            row: Some(RecordedRow {
                id,
                layout: Some(layout),
                record: None,
            }),
        },
        size,
    )
}

/// Builds row `index` with the row closure and lays it out, recording what
/// it reads and the nodes it claims.
fn build_recorded_row(
    index: usize,
    rows_version: &crate::window::view_retention::dependencies::StateVersion,
    available_space: Size<AvailableSpace>,
    render_item: &mut RenderItemFn,
    window: &mut Window,
    cx: &mut App,
) -> (AnyElement, Size<Pixels>, RowLayout) {
    let recording = window.begin_list_row_layout(rows_version, cx);
    let mut element = render_item(index, window, cx);
    let size = window.layout_as_list_item(&mut element, index, available_space, cx);
    let layout = window.finish_list_row_layout(recording, &element, cx);
    (element, size, layout)
}

impl ItemLayout {
    /// Prepaints the row at `origin`: built, or drawn again from its record
    /// where that draws what building it would. A row that cannot be drawn
    /// again there is built now, and if it then asks for another size than
    /// it had, the frame's layout is wrong and has to be done again.
    #[allow(clippy::too_many_arguments)]
    fn prepaint_at(
        &mut self,
        origin: Point<Pixels>,
        available_space: Size<AvailableSpace>,
        serial: u64,
        rows_version: &crate::window::view_retention::dependencies::StateVersion,
        render_item: &mut RenderItemFn,
        window: &mut Window,
        cx: &mut App,
    ) -> Result<(), PrepaintRetry> {
        match &mut self.element {
            ItemElement::Built { element, row: None } => {
                element.prepaint_at(origin, window, cx);
            }
            ItemElement::Built {
                element,
                row: Some(row),
            } => {
                if let Some(layout) = row.layout.take() {
                    row.record =
                        window.prepaint_list_row(&row.id, layout, origin, self.size, element, cx);
                }
            }
            ItemElement::Replayed { previous, record } => {
                let bounds = Bounds {
                    origin,
                    size: self.size,
                };
                if let Some(index) = window.prepaint_replayed_list_row(*previous, bounds, cx) {
                    *record = Some(index);
                    return Ok(());
                }
                let id = window.list_row_id(serial, self.index);
                let (mut element, size, layout) = build_recorded_row(
                    self.index,
                    rows_version,
                    available_space,
                    render_item,
                    window,
                    cx,
                );
                if size != self.size {
                    return Err(PrepaintRetry::ReplayedRowResized);
                }
                let record = window.prepaint_list_row(&id, layout, origin, size, &mut element, cx);
                self.element = ItemElement::Built {
                    element,
                    row: Some(RecordedRow {
                        id,
                        layout: None,
                        record,
                    }),
                };
            }
        }
        Ok(())
    }

    fn paint(&mut self, window: &mut Window, cx: &mut App) {
        match &mut self.element {
            ItemElement::Built { element, row: None } => element.paint(window, cx),
            ItemElement::Built {
                element,
                row: Some(row),
            } => window.paint_list_row(row.record, &row.id, element, cx),
            ItemElement::Replayed {
                record: Some(index),
                ..
            } => window.paint_replayed_list_row(*index),
            // Not prepainted: the list had no room to show it.
            ItemElement::Replayed { record: None, .. } => {}
        }
    }
}

/// Frame state used by the [List] element after layout.
pub struct ListPrepaintState {
    hitbox: Hitbox,
    layout: LayoutItemsResponse,
}

#[derive(Clone)]
enum ListItem {
    Unmeasured {
        size_hint: Option<Size<Pixels>>,
        height_is_exact: bool,
        focus_handle: Option<FocusHandle>,
    },
    Measured {
        size: Size<Pixels>,
        focus_handle: Option<FocusHandle>,
    },
}

impl ListItem {
    fn with_measurement(&self, size: Size<Pixels>, ready: bool) -> Self {
        let focus_handle = self.focus_handle();
        if ready {
            Self::Measured { size, focus_handle }
        } else {
            Self::Unmeasured { size_hint: Some(size), height_is_exact: false, focus_handle }
        }
    }

    fn height_state(&self) -> ListItemHeight {
        match self {
            ListItem::Unmeasured {
                size_hint: Some(size),
                height_is_exact: true,
                ..
            } => ListItemHeight::Exact(size.height),
            ListItem::Unmeasured {
                size_hint: Some(size),
                ..
            } => ListItemHeight::Hint(size.height),
            ListItem::Unmeasured {
                size_hint: None, ..
            } => ListItemHeight::Unknown,
            ListItem::Measured { size, .. } => ListItemHeight::Measured(size.height),
        }
    }

    fn size(&self) -> Option<Size<Pixels>> {
        if let ListItem::Measured { size, .. } = self {
            Some(*size)
        } else {
            None
        }
    }

    fn extent_size(&self) -> Option<Size<Pixels>> {
        match self {
            ListItem::Unmeasured {
                size_hint,
                height_is_exact: true,
                ..
            } => *size_hint,
            ListItem::Unmeasured { .. } => None,
            ListItem::Measured { size, .. } => Some(*size),
        }
    }

    fn size_hint(&self) -> Option<Size<Pixels>> {
        match self {
            ListItem::Measured { size, .. } => Some(*size),
            ListItem::Unmeasured { size_hint, .. } => *size_hint,
        }
    }

    fn focus_handle(&self) -> Option<FocusHandle> {
        match self {
            ListItem::Unmeasured { focus_handle, .. } | ListItem::Measured { focus_handle, .. } => {
                focus_handle.clone()
            }
        }
    }

    fn contains_focused(&self, window: &Window, cx: &App) -> bool {
        match self {
            ListItem::Unmeasured { focus_handle, .. } | ListItem::Measured { focus_handle, .. } => {
                focus_handle
                    .as_ref()
                    .is_some_and(|handle| handle.contains_focused(window, cx))
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct ListItemSummary {
    count: usize,
    rendered_count: usize,
    unrendered_count: usize,
    height: Pixels,
    has_focus_handles: bool,
    has_unknown_height: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Count(usize);

#[derive(Clone, Debug, Default)]
struct Height(Pixels);

impl ListState {
    /// Notes that the list's state was read, for a view that read it to be
    /// built again rather than drawn from the last frame once it changes,
    /// with view retention on.
    fn note_read(&self) {
        crate::window::view_retention::dependencies::note_state_read(&self.0.borrow().version);
    }

    /// Notes that the list's items were read, as [`Self::note_read`] does.
    fn note_items_read(&self) {
        let state = self.0.borrow();
        crate::window::view_retention::dependencies::note_state_read(&state.version);
        crate::window::view_retention::dependencies::note_state_read(&state.item_version);
    }

    /// Marks the list's state changed, for a change about to be made to its
    /// rows: whether it is scrolled to its end may change too, and every row
    /// is built again.
    fn changed(&self) {
        let state = self.0.borrow();
        state.version.bump();
        state.at_end.bump();
        state.rows.bump();
    }

    /// Runs `change`, marking the list's state changed only if what can be
    /// read of it did: a view scrolling to where the list already is on
    /// every render must not have every view that reads it built again. A
    /// change of where the list is scrolled to also has the view drawing the
    /// list built again, as the wheel does, whether or not its caller
    /// notifies that view.
    fn changing<R>(&self, change: impl FnOnce() -> R) -> R {
        let before = self.0.borrow().observed();
        let result = change();
        let mut state = self.0.borrow_mut();
        let after = state.observed();
        state.version.bump_if(after != before);
        state.scrolls.bump_if(
            after.scroll_top != before.scroll_top
                || after.pending_scroll != before.pending_scroll
                || after.follow_state != before.follow_state
                || after.alignment != before.alignment,
        );
        state.note_at_end();
        result
    }

    /// Construct a new list state, for storage on a view.
    ///
    /// The overdraw parameter controls how much extra space is rendered
    /// above and below the visible area. Elements within this area will
    /// be measured even though they are not visible. This can help ensure
    /// that the list doesn't flicker or pop in when scrolling.
    pub fn new(item_count: usize, alignment: ListAlignment, overdraw: Pixels) -> Self {
        let this = Self(Rc::new(RefCell::new(StateInner {
            scroll_bounce: Default::default(),
            scroll_bounce_bottom_inset: px(0.),
            last_layout_bounds: None,
            last_measured_item_width: None,
            last_padding: None,
            items: SumTree::default(),
            logical_scroll_top: None,
            alignment,
            overdraw,
            scroll_handler: None,
            reset: false,
            scrollbar_drag_start_height: None,
            measuring_behavior: ListMeasuringBehavior::default(),
            pending_scroll: None,
            follow_state: FollowState::default(),
            item_measurement_ready: None,
            height_hint_measurements: HeightHintMeasurements::default(),
            version: Default::default(),
            item_version: Default::default(),
            scrolls: Default::default(),
            rows: Default::default(),
            at_end: Default::default(),
            at_end_answer: None,
            serial: crate::window::view_retention::list_rows::next_list_serial(),
            snap_scale: None,
            holds_recorded_items: false,
            wheel_remainder: px(0.),
            wheel_carry: px(0.),
            wheel_listener: None,
            wheel_listeners_painted: 0,
            measured_items_scratch: VecDeque::new(),
            last_item_layout_count: 0,
            held_item: None,
        })));
        this.splice(0..0, item_count);
        this
    }

    /// Set the list to measure all items in the list in the first layout phase.
    ///
    /// This is useful for ensuring that the scrollbar size is correct instead of based on only rendered elements.
    pub fn measure_all(self) -> Self {
        self.0.borrow_mut().measuring_behavior = ListMeasuringBehavior::Measure(false);
        self
    }

    /// A row whose content is still loading contributes a height hint until
    /// this predicate accepts its measurement. Request layout when it is ready.
    pub fn set_item_measurement_readiness(&self, ready: impl Fn(usize, &App) -> bool + 'static) {
        self.0.borrow_mut().item_measurement_ready = Some(Box::new(ready));
    }

    /// Pre-populate every unmeasured item with a uniform height hint so the scrollbar thumb
    /// is correctly sized from the first frame, without measuring all items up front.
    ///
    /// As items are actually rendered their real heights replace the hint, so the scrollbar
    /// converges to the exact size over time. This is a cheaper alternative to [`Self::measure_all`]
    /// for lists where items have roughly uniform heights (e.g. table rows).
    pub fn with_uniform_item_height(self, height: Pixels) -> Self {
        self.apply_uniform_item_height(height);
        self
    }

    /// Reset this instantiation of the list state.
    ///
    /// Note that this will cause scroll events to be dropped until the next paint.
    pub fn reset(&self, element_count: usize) {
        self.changed();
        let old_count = {
            let state = &mut *self.0.borrow_mut();
            state.scroll_bounce.clear();
            state.reset = true;
            state.measuring_behavior.reset();
            state.logical_scroll_top = None;
            state.pending_scroll = None;
            state.held_item = None;
            state.scrollbar_drag_start_height = None;
            state.height_hint_measurements = HeightHintMeasurements::default();
            state.items.summary().count
        };

        self.splice(0..old_count, element_count);
    }

    /// Reset the list to `element_count` items, pre-populating every item with a
    /// uniform height hint so the scrollbar thumb is correctly sized from the first
    /// frame even for off-screen items.
    pub fn reset_with_uniform_height(&self, element_count: usize, height: Pixels) {
        self.changed();
        self.reset(element_count);
        self.apply_uniform_item_height(height);
    }

    /// Replace every item and seed the scroll extent with a content-derived height
    /// for each replacement. The iterator length becomes the new item count.
    pub fn reset_with_item_heights(&self, heights: impl IntoIterator<Item = Pixels>) {
        self.changed();
        self.reset_with_item_height_estimates(
            heights.into_iter().map(ListItemHeightEstimate::Hint),
        );
    }

    /// Replace every item with an unrendered item carrying explicit height knowledge.
    pub fn reset_with_item_height_estimates(
        &self,
        estimates: impl IntoIterator<Item = ListItemHeightEstimate>,
    ) {
        self.changed();
        let state = &mut *self.0.borrow_mut();
        state.reset = true;
        state.measuring_behavior.reset();
        state.logical_scroll_top = None;
        state.pending_scroll = None;
        state.held_item = None;
        state.scrollbar_drag_start_height = None;
        state.height_hint_measurements = HeightHintMeasurements::default();
        state.items = SumTree::from_iter(
            estimates.into_iter().map(|estimate| ListItem::Unmeasured {
                size_hint: Some(size(px(0.), estimate.height())),
                height_is_exact: estimate.is_exact(),
                focus_handle: None,
            }),
            (),
        );
        state.item_version.bump();
    }

    fn apply_uniform_item_height(&self, height: Pixels) {
        let size_hint = Size {
            width: px(0.),
            height,
        };
        let mut state = self.0.borrow_mut();
        let new_items = state
            .items
            .iter()
            .map(|item| ListItem::Unmeasured {
                size_hint: Some(item.size_hint().unwrap_or(size_hint)),
                height_is_exact: false,
                focus_handle: item.focus_handle(),
            })
            .collect::<Vec<_>>();
        let mut tree = SumTree::default();
        tree.extend(new_items, ());
        state.items = tree;
        state.item_version.bump();
    }

    /// Remeasure all items while preserving proportional scroll position.
    ///
    /// Use this when item heights may have changed (e.g., font size changes)
    /// but the number and identity of items remains the same.
    pub fn remeasure(&self) {
        self.changed();
        let count = self.item_count();
        self.remeasure_items_with_scroll_anchor(0..count, ScrollAnchor::Proportional);
    }

    /// Remeasure every item while replacing its old height with a fresh content-derived
    /// hint. Missing iterator entries retain their previous measurement as a hint.
    pub fn remeasure_with_item_heights(&self, heights: impl IntoIterator<Item = Pixels>) {
        self.changed();
        self.remeasure_with_item_height_estimates(
            heights.into_iter().map(ListItemHeightEstimate::Hint),
        );
    }

    /// Remeasure every item while replacing its previous height knowledge.
    pub fn remeasure_with_item_height_estimates(
        &self,
        estimates: impl IntoIterator<Item = ListItemHeightEstimate>,
    ) {
        self.changed();
        let count = self.item_count();
        self.remeasure_items_with_scroll_anchor_and_estimates(
            0..count,
            ScrollAnchor::Proportional,
            estimates.into_iter(),
        );
    }

    /// Mark items in `range` as needing remeasurement while preserving
    /// the current scroll position. Unlike [`Self::splice`], this does
    /// not change the number of items or blow away `logical_scroll_top`.
    ///
    /// Use this when an item's content has changed and its rendered
    /// height may be different (e.g., streaming text, tool results
    /// loading), but the item itself still exists at the same index.
    pub fn remeasure_items(&self, range: Range<usize>) {
        self.changed();
        self.remeasure_items_with_scroll_anchor(range, ScrollAnchor::Absolute);
    }

    /// Mark items in `range` for remeasurement and replace their provisional
    /// heights while preserving the same pixel offset into the scroll-top item.
    pub fn remeasure_items_with_item_heights(
        &self,
        range: Range<usize>,
        heights: impl IntoIterator<Item = Pixels>,
    ) {
        self.changed();
        self.remeasure_items_with_scroll_anchor_and_estimates(
            range,
            ScrollAnchor::Absolute,
            heights.into_iter().map(ListItemHeightEstimate::Hint),
        );
    }

    fn remeasure_items_with_scroll_anchor(&self, range: Range<usize>, scroll_anchor: ScrollAnchor) {
        let state = &mut *self.0.borrow_mut();
        Self::preserve_scroll_for_remeasurement(state, &range, scroll_anchor);

        // Rebuild the tree, replacing items in the range with
        // Unmeasured copies that keep their focus handles.
        let new_items = {
            let mut cursor = state.items.cursor::<Count>(());
            let mut new_items = cursor.slice(&Count(range.start), Bias::Right);
            let invalidated = cursor.slice(&Count(range.end), Bias::Right);
            new_items.extend(
                invalidated.iter().map(|item| ListItem::Unmeasured {
                    size_hint: item.size_hint(),
                    height_is_exact: false,
                    focus_handle: item.focus_handle(),
                }),
                (),
            );
            new_items.append(cursor.suffix(), ());
            new_items
        };
        state.items = new_items;
        state.item_version.bump();
        state.measuring_behavior.reset();
    }

    fn remeasure_items_with_scroll_anchor_and_estimates(
        &self,
        range: Range<usize>,
        scroll_anchor: ScrollAnchor,
        mut estimates: impl Iterator<Item = ListItemHeightEstimate>,
    ) {
        let state = &mut *self.0.borrow_mut();
        Self::preserve_scroll_for_remeasurement(state, &range, scroll_anchor);

        let new_items = {
            let mut cursor = state.items.cursor::<Count>(());
            let mut new_items = cursor.slice(&Count(range.start), Bias::Right);
            let invalidated = cursor.slice(&Count(range.end), Bias::Right);
            new_items.extend(
                invalidated.iter().map(|item| {
                    let estimate = estimates.next();
                    ListItem::Unmeasured {
                        size_hint: estimate
                            .map(|estimate| size(px(0.), estimate.height()))
                            .or_else(|| item.size_hint()),
                        height_is_exact: estimate.is_some_and(ListItemHeightEstimate::is_exact),
                        focus_handle: item.focus_handle(),
                    }
                }),
                (),
            );
            new_items.append(cursor.suffix(), ());
            new_items
        };
        state.items = new_items;
        state.item_version.bump();
        state.measuring_behavior.reset();
    }

    fn preserve_scroll_for_remeasurement(
        state: &mut StateInner,
        range: &Range<usize>,
        scroll_anchor: ScrollAnchor,
    ) {
        let Some(scroll_top) = state.logical_scroll_top else {
            return;
        };
        if !range.contains(&scroll_top.item_ix) {
            return;
        }

        state.pending_scroll = match scroll_anchor {
            ScrollAnchor::Absolute => Some(PendingScroll::Absolute {
                item_ix: scroll_top.item_ix,
                offset: scroll_top.offset_in_item,
            }),
            ScrollAnchor::Proportional => {
                let mut cursor = state.items.cursor::<Count>(());
                cursor.seek(&Count(scroll_top.item_ix), Bias::Right);
                cursor
                    .item()
                    .and_then(|item| {
                        item.extent_size().map(|size| {
                            let fraction = if size.height.0 > 0.0 {
                                (scroll_top.offset_in_item.0 / size.height.0).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            PendingScroll::Proportional(PendingScrollFraction {
                                item_ix: scroll_top.item_ix,
                                fraction,
                            })
                        })
                    })
                    .or_else(|| state.pending_scroll.clone())
            }
        };
    }

    /// The number of items in this list.
    pub fn item_count(&self) -> usize {
        self.note_read();
        self.0.borrow().items.summary().count
    }

    /// Whether the list is scrolled to the end, or `None` if the list is
    /// not scrollable or the total content height is not yet known.
    ///
    /// A view asking this depends on the answer alone, not on the scroll
    /// position: a scroll that leaves it as it was builds no view for it.
    pub fn is_scrolled_to_end(&self) -> Option<bool> {
        let mut state = self.0.borrow_mut();
        state.note_at_end();
        crate::window::view_retention::dependencies::note_state_read(&state.at_end);
        state.at_end_answer
    }

    /// Inform the list state that the items in `old_range` have been replaced
    /// by `count` new items that must be recalculated.
    pub fn splice(&self, old_range: Range<usize>, count: usize) {
        self.changed();
        self.splice_focusable(old_range, (0..count).map(|_| None))
    }

    /// Replace `old_range` with items whose content-derived heights seed the
    /// scroll extent before any replacement is rendered.
    pub fn splice_with_item_heights(
        &self,
        old_range: Range<usize>,
        heights: impl IntoIterator<Item = Pixels>,
    ) {
        self.changed();
        self.splice_with_item_height_estimates(
            old_range,
            heights.into_iter().map(ListItemHeightEstimate::Hint),
        );
    }

    /// Replace `old_range` with unrendered items carrying explicit height knowledge.
    pub fn splice_with_item_height_estimates(
        &self,
        old_range: Range<usize>,
        estimates: impl IntoIterator<Item = ListItemHeightEstimate>,
    ) {
        self.changed();
        self.splice_with_item_data(
            old_range,
            estimates.into_iter().map(|estimate| {
                (
                    Some(size(px(0.), estimate.height())),
                    estimate.is_exact(),
                    None,
                )
            }),
        );
    }

    /// Register with the list state that the items in `old_range` have been replaced
    /// by new items. As opposed to [`Self::splice`], this method allows an iterator of optional focus handles
    /// to be supplied to properly integrate with items in the list that can be focused. If a focused item
    /// is scrolled out of view, the list will continue to render it to allow keyboard interaction.
    pub fn splice_focusable(
        &self,
        old_range: Range<usize>,
        focus_handles: impl IntoIterator<Item = Option<FocusHandle>>,
    ) {
        self.changed();
        self.splice_with_item_data(
            old_range,
            focus_handles
                .into_iter()
                .map(|focus_handle| (None, false, focus_handle)),
        );
    }

    fn splice_with_item_data(
        &self,
        old_range: Range<usize>,
        items: impl IntoIterator<Item = (Option<Size<Pixels>>, bool, Option<FocusHandle>)>,
    ) {
        let state = &mut *self.0.borrow_mut();

        let mut old_items = state.items.cursor::<Count>(());
        let mut new_items = old_items.slice(&Count(old_range.start), Bias::Right);
        old_items.seek_forward(&Count(old_range.end), Bias::Right);

        let mut spliced_count = 0;
        new_items.extend(
            items.into_iter().map(|(size_hint, height_is_exact, focus_handle)| {
                spliced_count += 1;
                ListItem::Unmeasured {
                    size_hint,
                    height_is_exact,
                    focus_handle,
                }
            }),
            (),
        );
        new_items.append(old_items.suffix(), ());
        drop(old_items);
        state.items = new_items;
        state.item_version.bump();
        // Items spliced in or out at or above the held item renumber it and
        // move it by whole items, which is no change in height to absorb;
        // items appended below it, as a transcript streams, leave it be.
        if state
            .held_item
            .is_some_and(|held| old_range.start <= held.item_ix)
        {
            state.held_item = None;
        }

        if let Some(ListOffset {
            item_ix,
            offset_in_item,
        }) = state.logical_scroll_top.as_mut()
        {
            if old_range.contains(item_ix) {
                *item_ix = old_range.start;
                *offset_in_item = px(0.);
            } else if old_range.end <= *item_ix {
                *item_ix = *item_ix - (old_range.end - old_range.start) + spliced_count;
            }
        }
    }

    /// Set a handler that will be called when the list is scrolled.
    pub fn set_scroll_handler(
        &self,
        handler: impl FnMut(&ListScrollEvent, &mut Window, &mut App) + 'static,
    ) {
        self.0.borrow_mut().scroll_handler = Some(Box::new(handler))
    }

    /// Get the current scroll offset, in terms of the list's items.
    pub fn logical_scroll_top(&self) -> ListOffset {
        self.note_read();
        self.0.borrow().logical_scroll_top()
    }

    /// Set non-content clearance below the visible bottom edge for elastic feedback.
    /// This does not change logical scrolling or tail-following thresholds.
    pub fn set_scroll_bounce_bottom_inset(&self, inset: Pixels) {
        self.0.borrow_mut().scroll_bounce_bottom_inset = inset.max(px(0.));
    }

    /// Scroll the list by the given offset
    pub fn scroll_by(&self, distance: Pixels) {
        self.changing(|| {
            if distance == px(0.) {
                return;
            }

            let current_offset = self.logical_scroll_top();
            let state = &mut *self.0.borrow_mut();
            state.held_item = None;

            if distance < px(0.) {
                state.follow_state.stop_following();
            }

            let mut cursor = state.items.cursor::<ListItemSummary>(());
            cursor.seek(&Count(current_offset.item_ix), Bias::Right);

            let start_pixel_offset = cursor.start().height + current_offset.offset_in_item;
            let new_pixel_offset = (start_pixel_offset + distance).max(px(0.));
            if new_pixel_offset > start_pixel_offset {
                cursor.seek_forward(&Height(new_pixel_offset), Bias::Right);
            } else {
                cursor.seek(&Height(new_pixel_offset), Bias::Right);
            }

            let scroll_top = ListOffset {
                item_ix: cursor.start().count,
                offset_in_item: new_pixel_offset - cursor.start().height,
            };
            drop(cursor);
            state.rebase_pending_scroll(scroll_top);
            state.logical_scroll_top = Some(scroll_top);
        })
    }

    /// Scroll the list to the very end (past the last item).
    ///
    /// Unlike [`scroll_to_reveal_item`], this uses the total item count as the
    /// anchor, so the list's layout pass will walk backwards from the end and
    /// always show the bottom of the last item — even when that item is still
    /// growing (e.g. during streaming).
    pub fn scroll_to_end(&self) {
        self.changing(|| {
            let state = &mut *self.0.borrow_mut();
            let item_count = state.items.summary().count;
            state.pending_scroll = None;
            state.held_item = None;
            state.scroll_bounce.clear();
            state.logical_scroll_top = Some(ListOffset {
                item_ix: item_count,
                offset_in_item: px(0.),
            });
        })
    }

    /// Set the follow mode for the list. In `Tail` mode, the list
    /// will auto-scroll to the end and re-engage after the user
    /// scrolls back to the bottom. In `Normal` mode, no automatic
    /// following occurs.
    pub fn set_follow_mode(&self, mode: FollowMode) {
        self.changing(|| {
            let state = &mut *self.0.borrow_mut();

            match mode {
                FollowMode::Normal => {
                    state.follow_state = FollowState::Normal;
                }
                FollowMode::Tail => {
                    state.follow_state = FollowState::Tail { is_following: true };
                    state.held_item = None;
                    if matches!(mode, FollowMode::Tail) {
                        let item_count = state.items.summary().count;
                        state.logical_scroll_top = Some(ListOffset {
                            item_ix: item_count,
                            offset_in_item: px(0.),
                        });
                    }
                }
            }
        })
    }

    /// Change follow mode at the current anchor, preserving scroll-edge feedback.
    /// Tail following remains suspended until the list reaches the bottom.
    pub fn set_follow_mode_preserving_scroll(&self, mode: FollowMode) {
        self.changing(|| {
            let state = &mut *self.0.borrow_mut();
            let mut scroll_top = state.logical_scroll_top();
            let item_count = state.items.summary().count;
            if scroll_top.item_ix >= item_count {
                scroll_top.item_ix = item_count;
                scroll_top.offset_in_item = px(0.);
            }
            state.follow_state = match mode {
                FollowMode::Normal => FollowState::Normal,
                FollowMode::Tail => FollowState::Tail { is_following: scroll_top.item_ix == item_count },
            };
            state.held_item = None;
            state.rebase_pending_scroll(scroll_top);
            state.logical_scroll_top = Some(scroll_top);
        })
    }

    /// Pause tail-following, freezing the list at its current scroll
    /// position. Unlike [`Self::set_follow_mode`] with [`FollowMode::Normal`],
    /// this keeps the list in `Tail` mode, so it will resume following
    /// automatically once the view returns to the bottom. No-op when the list
    /// isn't currently following.
    ///
    /// Useful when something other than the user grows an item (e.g. zooming a
    /// diagram) and the current position should stay put rather than snapping
    /// to the end.
    pub fn pause_following_tail(&self) {
        self.changing(|| {
            self.0.borrow_mut().follow_state.stop_following();
        })
    }

    /// Keep item `ix`'s top `top` below the top of the list's bounds while
    /// items above it change height. The layout that measures such a change
    /// scrolls by it and lays the frame out once more before anything is
    /// drawn, so no frame shows the item anywhere else.
    ///
    /// Any scroll ends the hold: the wheel, the scrollbar, [`Self::scroll_by`],
    /// [`Self::scroll_to`], [`Self::scroll_to_reveal_item`],
    /// [`Self::scroll_to_end`], following the tail and a child's autoscroll.
    /// So do [`Self::reset`], a splice at or above the item and
    /// [`Self::release_held_item`]. Where the list's ends stop the scroll, the
    /// item moves.
    pub fn hold_item_top(&self, ix: usize, top: Pixels) {
        let state = &mut *self.0.borrow_mut();
        state.held_item = (ix < state.items.summary().count).then_some(HeldItem { item_ix: ix, top });
    }

    /// Ends [`Self::hold_item_top`].
    pub fn release_held_item(&self) {
        self.0.borrow_mut().held_item = None;
    }

    /// The item [`Self::hold_item_top`] holds, and the top it holds it at.
    pub fn held_item(&self) -> Option<(usize, Pixels)> {
        self.note_read();
        self.0.borrow().held_item.map(|held| (held.item_ix, held.top))
    }

    /// Change where content shorter than the viewport rests: against the top
    /// edge for [`ListAlignment::Top`], against the bottom edge for
    /// [`ListAlignment::Bottom`]. Takes effect at the next layout and leaves
    /// the scroll position and follow state alone, so a list can switch while
    /// it is following its tail — a chat that paints the last few rows of a
    /// transcript before the rest has loaded wants them where the full
    /// transcript will put them, not resting at the top for the frames the
    /// load takes.
    pub fn set_alignment(&self, alignment: ListAlignment) {
        self.changing(|| {
            let mut state = self.0.borrow_mut();
            // `None` means "pinned to the end" under `Bottom` and "at the top"
            // under `Top`, so the sentinel has to be spelled out across a switch
            // or a list resting at its end jumps to its first item.
            if state.alignment == ListAlignment::Bottom
                && alignment == ListAlignment::Top
                && state.logical_scroll_top.is_none()
            {
                state.logical_scroll_top = Some(ListOffset {
                    item_ix: state.items.summary().count,
                    offset_in_item: px(0.),
                });
            }
            state.alignment = alignment;
        })
    }

    /// Where content shorter than the viewport rests.
    pub fn alignment(&self) -> ListAlignment {
        self.note_read();
        self.0.borrow().alignment
    }

    /// Returns whether the list is currently actively following the
    /// tail (snapping to the end on each layout).
    pub fn is_following_tail(&self) -> bool {
        self.note_read();
        matches!(
            self.0.borrow().follow_state,
            FollowState::Tail { is_following: true }
        )
    }

    /// Scroll the list to the given offset
    pub fn scroll_to(&self, mut scroll_top: ListOffset) {
        self.changing(|| {
            let state = &mut *self.0.borrow_mut();
            state.scroll_bounce.clear();
            state.held_item = None;
            let item_count = state.items.summary().count;
            if scroll_top.item_ix >= item_count {
                scroll_top.item_ix = item_count;
                scroll_top.offset_in_item = px(0.);
            }

            if scroll_top.item_ix < item_count {
                state.follow_state.stop_following();
            }

            state.rebase_pending_scroll(scroll_top);
            state.logical_scroll_top = Some(scroll_top);
        })
    }

    /// Scrolls until the item is fully visible, pausing tail-following away from the end.
    pub fn scroll_to_reveal_item(&self, ix: usize) {
        self.changing(|| {
            let state = &mut *self.0.borrow_mut();
            state.held_item = None;

            let item_count = state.items.summary().count;
            if ix >= item_count {
                state.pending_scroll = None;
                state.logical_scroll_top = Some(ListOffset {
                    item_ix: item_count,
                    offset_in_item: px(0.),
                });
                return;
            }
            state.follow_state.stop_following();
            let scroll_top = state.logical_scroll_top();
            if scroll_top.item_ix == ix
                && let Some(PendingScroll::Reveal { .. }) =
                    state.pending_scroll
            {
                return;
            }
            let mut position = ListOffset {
                item_ix: ix,
                offset_in_item: px(0.),
            };
            let mut space_above = Some(px(0.));
            if ix > scroll_top.item_ix
                && let Some(bounds) = state.last_layout_bounds
            {
                let padding = state.last_padding.unwrap_or_default();
                let height = bounds.size.height;
                let mut cursor = state.items.cursor::<ListItemSummary>(());
                cursor.seek(&Count(ix), Bias::Right);
                let item_top = cursor.start().height;
                let item_size = cursor.item().and_then(ListItem::size_hint);
                let item_height = item_size.map_or(px(0.), |size| size.height);
                let goal_top = (item_top + reveal_offset(item_height, height, &padding)).max(px(0.));

                cursor.seek(&Height(goal_top), Bias::Left);
                let start_ix = cursor.start().count;
                let start_item_top = cursor.start().height;

                // Check only the span needed to decide or render this reveal, so
                // unmeasured items above a previous far jump do not disable minimal
                // scrolling.
                let check_start = start_ix.clamp(scroll_top.item_ix, ix);
                cursor.seek(&Count(check_start), Bias::Right);
                let span_summary = cursor.summary::<Count, ListItemSummary>(&Count(ix), Bias::Right);

                if !span_summary.has_unknown_height && item_size.is_some() {
                    let goal_offset = goal_top - start_item_top;
                    position = scroll_top;
                    if (start_ix, goal_offset) > (scroll_top.item_ix, scroll_top.offset_in_item) {
                        position = ListOffset {
                            item_ix: start_ix,
                            offset_in_item: goal_offset,
                        };
                    }
                    space_above = None;
                } else if !span_summary.has_unknown_height {
                    space_above = Some((item_top - state.scroll_top(&scroll_top)).max(px(0.)));
                }
            }

            state.logical_scroll_top = Some(position);
            state.pending_scroll = space_above.map(|space_above| PendingScroll::Reveal { item_ix: ix, space_above });
        })
    }

    /// Get the bounds for the given item in window coordinates, if it's
    /// been rendered.
    pub fn bounds_for_item(&self, ix: usize) -> Option<Bounds<Pixels>> {
        self.note_items_read();
        let state = &*self.0.borrow();

        let bounds = state.last_layout_bounds.unwrap_or_default();
        let padding = state.last_padding.unwrap_or_default();
        let scroll_top = state.logical_scroll_top();
        if ix < scroll_top.item_ix {
            return None;
        }

        let mut cursor = state.items.cursor::<Dimensions<Count, Height>>(());
        cursor.seek(&Count(scroll_top.item_ix), Bias::Right);

        let scroll_top = cursor.start().1.0 + scroll_top.offset_in_item;

        cursor.seek_forward(&Count(ix), Bias::Right);
        if let Some(&ListItem::Measured { size, .. }) = cursor.item() {
            let &Dimensions(Count(count), Height(top), _) = cursor.start();
            if count == ix {
                let top = bounds.top() + top - scroll_top;
                return Some(Bounds::from_corners(
                    point(bounds.left() + padding.left, top),
                    point(bounds.right() - padding.right, top + size.height),
                ));
            }
        }
        None
    }

    /// Call this method when the user starts dragging the scrollbar.
    ///
    /// This will prevent the height reported to the scrollbar from changing during the drag
    /// as items in the overdraw get measured, and help offset scroll position changes accordingly.
    pub fn scrollbar_drag_started(&self) {
        self.changing(|| {
            let mut state = self.0.borrow_mut();
            state.scrollbar_drag_start_height = Some(state.items.summary().height);
        })
    }

    /// Called when the user stops dragging the scrollbar.
    ///
    /// See `scrollbar_drag_started`.
    pub fn scrollbar_drag_ended(&self) {
        self.changing(|| {
            self.0.borrow_mut().scrollbar_drag_start_height.take();
        })
    }

    /// Returns `true` if the scrollbar is currently being dragged.
    ///
    /// This is set between [`scrollbar_drag_started`](Self::scrollbar_drag_started)
    /// and [`scrollbar_drag_ended`](Self::scrollbar_drag_ended) calls. Useful for
    /// consumers that need to distinguish scrollbar drags from wheel/trackpad scrolls,
    /// e.g. to suppress auto-scroll behavior during manual positioning.
    pub fn is_scrollbar_dragging(&self) -> bool {
        self.note_read();
        self.0.borrow().scrollbar_drag_start_height.is_some()
    }

    /// Set the offset from the scrollbar
    ///
    /// This scrolls the list as the wheel does: the view drawing the list is
    /// built again for it without being notified, and with row replay on
    /// draws its rows again moved.
    pub fn set_offset_from_scrollbar(&self, point: Point<Pixels>) {
        self.changing(|| {
            self.0.borrow_mut().set_offset_from_scrollbar(point);
        });
    }

    /// Returns the maximum scroll offset according to the items we have measured.
    /// This value remains constant while dragging to prevent the scrollbar from moving away unexpectedly.
    pub fn max_offset_for_scrollbar(&self) -> Point<Pixels> {
        self.note_read();
        let state = self.0.borrow();
        point(Pixels::ZERO, state.max_scroll_offset())
    }

    /// Returns the current scroll offset adjusted for the scrollbar.
    ///
    /// The returned offset has a negative `y` component representing
    /// how far the content has scrolled.
    pub fn scroll_px_offset_for_scrollbar(&self) -> Point<Pixels> {
        self.note_read();
        let state = &self.0.borrow();

        if state.logical_scroll_top.is_none() && state.alignment == ListAlignment::Bottom {
            return Point::new(px(0.), -state.max_scroll_offset());
        }

        let logical_scroll_top = state.logical_scroll_top();

        let mut cursor = state.items.cursor::<ListItemSummary>(());
        let summary: ListItemSummary =
            cursor.summary(&Count(logical_scroll_top.item_ix), Bias::Right);
        let offset = summary.height + logical_scroll_top.offset_in_item;

        Point::new(px(0.), -offset)
    }

    /// Return the bounds of the viewport in pixels.
    pub fn viewport_bounds(&self) -> Bounds<Pixels> {
        self.note_read();
        self.0.borrow().last_layout_bounds.unwrap_or_default()
    }

    /// Inspect current extent and residency without retaining any additional
    /// per-item profiling state.
    pub fn diagnostics(&self) -> ListStateDiagnostics {
        self.note_items_read();
        let state = self.0.borrow();
        let summary = state.items.summary();
        let mut hinted_item_count = 0;
        let mut exact_unmeasured_item_count = 0;
        let mut unknown_item_count = 0;
        for item in state.items.iter() {
            match item {
                ListItem::Unmeasured {
                    size_hint: Some(_),
                    height_is_exact: true,
                    ..
                } => exact_unmeasured_item_count += 1,
                ListItem::Unmeasured {
                    size_hint: Some(_),
                    height_is_exact: false,
                    ..
                } => hinted_item_count += 1,
                ListItem::Unmeasured {
                    size_hint: None, ..
                } => unknown_item_count += 1,
                ListItem::Measured { .. } => {}
            }
        }

        let padding = state.last_padding.unwrap_or_default();
        let viewport_height = state
            .last_layout_bounds
            .map_or(px(0.), |bounds| bounds.size.height);
        let logical_scroll_top = state.logical_scroll_top();
        let max_scroll_offset = state.max_scroll_offset();
        let scroll_offset = if state.logical_scroll_top.is_none()
            && state.alignment == ListAlignment::Bottom
        {
            max_scroll_offset
        } else {
            state.scroll_top(&logical_scroll_top)
        };
        ListStateDiagnostics {
            item_count: summary.count,
            measured_item_count: summary.rendered_count,
            hinted_item_count,
            exact_unmeasured_item_count,
            unknown_item_count,
            content_height: summary.height + padding.top + padding.bottom,
            viewport_height,
            scroll_offset,
            max_scroll_offset,
            logical_scroll_top,
            is_following_tail: state.follow_state.is_following(),
            is_scrollbar_dragging: state.scrollbar_drag_start_height.is_some(),
            height_hint_measurement_count: state.height_hint_measurements.count,
            height_hint_signed_error: state.height_hint_measurements.signed_error,
            height_hint_absolute_error: state.height_hint_measurements.absolute_error,
            height_hint_max_absolute_error: state.height_hint_measurements.max_absolute_error,
        }
    }

    /// Return the retained height state for one item.
    pub fn item_height(&self, index: usize) -> Option<ListItemHeight> {
        self.note_items_read();
        let state = self.0.borrow();
        let mut cursor = state.items.cursor::<Count>(());
        cursor.seek(&Count(index), Bias::Right);
        cursor.item().map(ListItem::height_state)
    }

    /// Visit item height states without allocating a parallel diagnostics vector.
    pub fn inspect_item_heights(&self, mut inspect: impl FnMut(usize, ListItemHeight)) {
        self.note_items_read();
        let state = self.0.borrow();
        for (index, item) in state.items.iter().enumerate() {
            inspect(index, item.height_state());
        }
    }

    /// Returns whether the item is entirely above the viewport, or `None` if
    /// the list has not measured enough layout to know.
    ///
    /// A zero-height viewport still yields a definitive answer: callers may
    /// size sibling UI based on this query (potentially squeezing the list
    /// itself to zero height), so returning `None` in that case would make
    /// the answer oscillate from frame to frame.
    pub fn item_is_above_viewport(&self, ix: usize) -> Option<bool> {
        self.note_items_read();
        let viewport_bounds = self.0.borrow().last_layout_bounds?;

        let scroll_top = self.logical_scroll_top();
        if ix < scroll_top.item_ix {
            // Rows before the logical scroll top have no item bounds, but
            // their position relative to the viewport is known from scroll state.
            return Some(true);
        }

        let item_bounds = self.bounds_for_item(ix)?;
        Some(item_bounds.bottom() <= viewport_bounds.top())
    }

    /// Returns whether the item is entirely below the viewport, or `None` if
    /// the list has not measured enough layout to know.
    ///
    /// See [`Self::item_is_above_viewport`] for why a zero-height viewport
    /// still yields a definitive answer.
    pub fn item_is_below_viewport(&self, ix: usize) -> Option<bool> {
        self.note_items_read();
        let viewport_bounds = self.0.borrow().last_layout_bounds?;

        let scroll_top = self.logical_scroll_top();
        if ix < scroll_top.item_ix {
            // Rows before the logical scroll top have no item bounds, but
            // their position relative to the viewport is known from scroll state.
            return Some(false);
        }

        let item_bounds = self.bounds_for_item(ix)?;
        Some(item_bounds.top() >= viewport_bounds.bottom())
    }
}

impl StateInner {
    /// `scroll_top`, at most `scroll_max`, on a whole device pixel with a
    /// `snap_scale`; as it is otherwise.
    fn snap_to_device_pixels(&self, scroll_top: Pixels, scroll_max: Pixels) -> Pixels {
        let Some(scale) = self.snap_scale.filter(|scale| *scale > 0.) else {
            return scroll_top;
        };
        // The end stays where it is, on a whole pixel or not, so that a list
        // scrolled to it reads as at its end.
        if scroll_top >= scroll_max {
            return scroll_max;
        }
        let snapped = px((scroll_top.0 * scale).round() / scale);
        if snapped > scroll_max { px((scroll_top.0 * scale).floor() / scale) } else { snapped }
    }

    /// See [`ListState::is_scrolled_to_end`].
    fn scrolled_to_end(&self) -> Option<bool> {
        let bounds = self.last_layout_bounds?;
        let summary = self.items.summary();
        if summary.has_unknown_height {
            return None;
        }
        let padding = self.last_padding.unwrap_or_default();
        let content_height = summary.height + padding.top + padding.bottom;
        let scroll_max = (content_height - bounds.size.height).max(px(0.));
        if scroll_max <= px(0.) {
            return None;
        }
        let scroll_top = self.scroll_top(&self.logical_scroll_top());
        Some(scroll_top >= scroll_max)
    }

    /// Marks whether the list is scrolled to its end changed, if it did since
    /// it was last compared.
    fn note_at_end(&mut self) {
        let answer = self.scrolled_to_end();
        if answer != self.at_end_answer {
            self.at_end_answer = answer;
            self.at_end.bump();
        }
    }

    fn observed(&self) -> ListObserved {
        let summary = self.items.summary();
        ListObserved {
            scroll_top: {
                let top = self.logical_scroll_top();
                (top.item_ix, top.offset_in_item)
            },
            pending_scroll: self.pending_scroll.clone(),
            item_count: summary.count,
            height: summary.height,
            follow_state: self.follow_state,
            alignment: self.alignment,
            bounds: self.last_layout_bounds,
            padding: self.last_padding,
            scrollbar_drag_start_height: self.scrollbar_drag_start_height,
        }
    }
    /// Re-anchor a pending scroll adjustment from a remeasure onto a newly set
    /// scroll position, so it clamps to the remeasured item's new height on
    /// the next layout instead of reverting the scroll.
    fn rebase_pending_scroll(&mut self, scroll_top: ListOffset) {
        let Some(pending) = self.pending_scroll.take() else {
            return;
        };
        if scroll_top.item_ix >= self.items.summary().count {
            return;
        }

        self.pending_scroll = match pending {
            PendingScroll::Reveal { .. } => None,
            PendingScroll::Absolute { .. } => Some(PendingScroll::Absolute {
                item_ix: scroll_top.item_ix,
                offset: scroll_top.offset_in_item,
            }),
            PendingScroll::Proportional(_) => {
                let mut cursor = self.items.cursor::<Count>(());
                cursor.seek(&Count(scroll_top.item_ix), Bias::Right);
                cursor
                    .item()
                    .and_then(|item| item.size_hint())
                    .filter(|size| size.height.0 > 0.0)
                    .map(|size| {
                        PendingScroll::Proportional(PendingScrollFraction {
                            item_ix: scroll_top.item_ix,
                            fraction: (scroll_top.offset_in_item.0 / size.height.0).clamp(0.0, 1.0),
                        })
                    })
            }
        };
    }

    fn max_scroll_offset(&self) -> Pixels {
        let bounds = self.last_layout_bounds.unwrap_or_default();
        let height = self
            .scrollbar_drag_start_height
            .unwrap_or_else(|| self.items.summary().height);
        // The same range `scroll` clamps to: the padding scrolls with the
        // content, so a scrollbar or a diagnostic that leaves it out reports a
        // range the list can in fact scroll past.
        let padding = self.last_padding.unwrap_or_default();
        (height + padding.top + padding.bottom - bounds.size.height).max(px(0.))
    }

    fn visible_range(
        items: &SumTree<ListItem>,
        height: Pixels,
        scroll_top: &ListOffset,
    ) -> Range<usize> {
        let mut cursor = items.cursor::<ListItemSummary>(());
        cursor.seek(&Count(scroll_top.item_ix), Bias::Right);
        let start_y = cursor.start().height + scroll_top.offset_in_item;
        cursor.seek_forward(&Height(start_y + height), Bias::Left);
        scroll_top.item_ix..cursor.start().count + 1
    }

    fn scroll(
        &mut self,
        scroll_top: &ListOffset,
        listener: u64,
        height: Pixels,
        accumulated: &mut Pixels,
        delta: Pixels,
        current_view: EntityId,
        window: &mut Window,
        cx: &mut App,
    ) {
        // Drop scroll events after a reset, since we can't calculate
        // the new logical scroll top without the item heights
        if self.reset {
            return;
        }
        self.held_item = None;
        let observed_before = self.observed();

        let padding = self.last_padding.unwrap_or_default();
        let scroll_max =
            (self.items.summary().height + padding.top + padding.bottom - height).max(px(0.));
        let base = self.scroll_top(scroll_top);
        // A listener's events add up from where its frame left the list; what
        // the snapping left over before it is carried into the first.
        if self.wheel_listener != Some(listener) {
            self.wheel_listener = Some(listener);
            self.wheel_carry = self.wheel_remainder;
        }
        *accumulated += delta;
        let unclamped = base - *accumulated + self.wheel_carry;
        let wanted = unclamped.max(px(0.)).min(scroll_max);
        // Movement past an edge is spent, so that turning back moves at once.
        if wanted != unclamped {
            *accumulated = base + self.wheel_carry - wanted;
        }
        let new_scroll_top = self.snap_to_device_pixels(wanted, scroll_max);
        self.wheel_remainder = wanted - new_scroll_top;

        if self.alignment == ListAlignment::Bottom && new_scroll_top == scroll_max {
            self.pending_scroll = None;
            self.logical_scroll_top = None;
        } else {
            let (start, ..) =
                self.items
                    .find::<ListItemSummary, _>((), &Height(new_scroll_top), Bias::Right);
            let scroll_top = ListOffset {
                item_ix: start.count,
                offset_in_item: new_scroll_top - start.height,
            };
            // The user's scroll supersedes the position stashed by a
            // remeasure; re-anchor the pending adjustment so it doesn't revert
            // this scroll on the next layout.
            self.rebase_pending_scroll(scroll_top);
            self.logical_scroll_top = Some(scroll_top);
        }

        if delta > px(0.) {
            self.follow_state.stop_following();
        }
        let changed = self.observed() != observed_before;
        self.version.bump_if(changed);
        self.scrolls.bump_if(changed);
        self.note_at_end();

        if let Some(handler) = self.scroll_handler.as_mut() {
            let (start, ..) =
                self.items
                    .find::<ListItemSummary, _>((), &Height(new_scroll_top), Bias::Right);
            let scroll_top = ListOffset {
                item_ix: start.count,
                offset_in_item: new_scroll_top - start.height,
            };
            let visible_range = Self::visible_range(&self.items, height, &scroll_top);
            handler(
                &ListScrollEvent {
                    visible_range,
                    count: self.items.summary().count,
                    is_scrolled: self.logical_scroll_top.is_some(),
                    is_following_tail: matches!(
                        self.follow_state,
                        FollowState::Tail { is_following: true }
                    ),
                },
                window,
                cx,
            );
        }

        window.show_state_change(changed, current_view, cx);
    }

    fn logical_scroll_top(&self) -> ListOffset {
        self.logical_scroll_top
            .unwrap_or_else(|| match self.alignment {
                ListAlignment::Top => ListOffset {
                    item_ix: 0,
                    offset_in_item: px(0.),
                },
                ListAlignment::Bottom => ListOffset {
                    item_ix: self.items.summary().count,
                    offset_in_item: px(0.),
                },
            })
    }

    fn scroll_top(&self, logical_scroll_top: &ListOffset) -> Pixels {
        let (start, ..) = self.items.find::<ListItemSummary, _>(
            (),
            &Count(logical_scroll_top.item_ix),
            Bias::Right,
        );
        start.height + logical_scroll_top.offset_in_item
    }

    fn layout_all_items(
        &mut self,
        available_width: Pixels,
        render_item: &mut RenderItemFn,
        window: &mut Window,
        cx: &mut App,
    ) {
        match &mut self.measuring_behavior {
            ListMeasuringBehavior::Visible => {
                return;
            }
            ListMeasuringBehavior::Measure(has_measured) => {
                if *has_measured {
                    return;
                }
                *has_measured = true;
            }
        }

        let cursor = self.items.cursor::<Count>(());
        let available_item_space = size(
            AvailableSpace::Definite(available_width),
            AvailableSpace::MinContent,
        );

        let mut measured_items = Vec::default();
        let mut items_changed = false;
        let height_hint_measurements = &mut self.height_hint_measurements;

        for (ix, item) in cursor.enumerate() {
            let size = item.size().unwrap_or_else(|| {
                let mut element = render_item(ix, window, cx);
                window.measure_as_list_item(&mut element, ix, available_item_space, cx)
            });
            if item.size().is_none() {
                height_hint_measurements.record(item, size.height);
                items_changed = true;
            }

            let ready = self.item_measurement_ready.as_ref().is_none_or(|ready| ready(ix, cx));
            items_changed |= !ready && item.size().is_some();
            measured_items.push(item.with_measurement(size, ready));
        }

        self.items = SumTree::from_iter(measured_items, ());
        self.item_version.bump_if(items_changed);
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_items(
        &mut self,
        available_width: Option<Pixels>,
        available_height: Pixels,
        padding: &Edges<Pixels>,
        records: Option<RowRecords>,
        render_item: &mut RenderItemFn,
        window: &mut Window,
        cx: &mut App,
    ) -> LayoutItemsResponse {
        let serial = self.serial;
        let rows_version = self.rows.clone();
        let old_items = self.items.clone();
        let mut measured_items = mem::take(&mut self.measured_items_scratch);
        let mut item_layouts = VecDeque::with_capacity(self.last_item_layout_count);
        let mut rendered_height = padding.top;
        let mut reveal_space = px(0.);
        let mut max_item_width = px(0.);
        let mut scroll_top = self.logical_scroll_top();

        if self.follow_state.is_following() {
            scroll_top = ListOffset {
                item_ix: self.items.summary().count,
                offset_in_item: px(0.),
            };
            self.logical_scroll_top = Some(scroll_top);
        }

        let mut rendered_focused_item = false;
        let mut items_changed = false;

        let available_item_space = size(
            available_width.map_or(AvailableSpace::MaxContent, |width| {
                AvailableSpace::Definite(width)
            }),
            AvailableSpace::MinContent,
        );

        let mut cursor = old_items.cursor::<Count>(());
        let height_hint_measurements = &mut self.height_hint_measurements;

        // Render items after the scroll top, including those in the trailing overdraw
        cursor.seek(&Count(scroll_top.item_ix), Bias::Right);
        for (ix, item) in cursor.by_ref().enumerate() {
            let visible_height = rendered_height + reveal_space - scroll_top.offset_in_item;
            if visible_height >= available_height + self.overdraw {
                break;
            }

            // Exact unrendered heights are sufficient outside the viewport. Provisional
            // hints still render throughout the overdraw band so they can converge.
            let mut item_size = item.extent_size();
            let mut replacement_item = None;

            // If we're within the visible area or the height wasn't cached, render and measure the item's element
            if visible_height < available_height || item_size.is_none() {
                let item_index = scroll_top.item_ix + ix;
                // Only rows shown are prepainted, and so recorded.
                let shown = visible_height < available_height;
                let (element, element_size) = lay_out_row(
                    item_index,
                    item,
                    records.filter(|_| shown),
                    serial,
                    &rows_version,
                    available_item_space,
                    render_item,
                    window,
                    cx,
                );
                item_size = Some(element_size);
                if item.size().is_none() {
                    height_hint_measurements.record(item, element_size.height);
                }
                items_changed |= item.size() != Some(element_size);

                // If there's a pending scroll adjustment for the scroll-top
                // item, apply it.
                if ix == 0 {
                    if let Some(pending_scroll) = self.pending_scroll.take() {
                        match pending_scroll {
                            PendingScroll::Reveal { item_ix, space_above } if item_ix == scroll_top.item_ix => {
                                let offset = reveal_offset(element_size.height, available_height, padding);
                                reveal_space = (-offset).max(px(0.)).min(space_above);
                                scroll_top.offset_in_item = offset.max(px(0.));
                                self.logical_scroll_top = Some(scroll_top);
                            }
                            PendingScroll::Absolute { item_ix, offset }
                                if item_ix == scroll_top.item_ix =>
                            {
                                scroll_top.offset_in_item = offset.min(element_size.height);
                                self.logical_scroll_top = Some(scroll_top);
                            }
                            PendingScroll::Proportional(pending_scroll)
                                if pending_scroll.item_ix == scroll_top.item_ix =>
                            {
                                // Ensuring proportional scroll position is
                                // maintained after re-measuring.
                                scroll_top.offset_in_item =
                                    Pixels(pending_scroll.fraction * element_size.height.0);
                                self.logical_scroll_top = Some(scroll_top);
                            }
                            _ => {}
                        }
                    }
                }

                if visible_height < available_height {
                    item_layouts.push_back(ItemLayout {
                        index: item_index,
                        element,
                        size: element_size,
                    });
                    if item.contains_focused(window, cx) {
                        rendered_focused_item = true;
                    }
                }

                let ready = self.item_measurement_ready.as_ref().is_none_or(|ready| ready(item_index, cx));
                items_changed |= !ready && item.size().is_some();
                replacement_item = Some(item.with_measurement(element_size, ready));
            }

            let item_size = item_size.unwrap();
            rendered_height += item_size.height;
            max_item_width = max_item_width.max(item_size.width);
            measured_items.push_back(replacement_item.unwrap_or_else(|| item.clone()));
        }
        rendered_height += padding.bottom;
        let reached_end = scroll_top.item_ix + item_layouts.len() == old_items.summary().count;

        // Prepare to start walking upward from the item at the scroll top.
        cursor.seek(&Count(scroll_top.item_ix), Bias::Right);

        // If the rendered items do not fill the visible region, then adjust
        // the scroll top upward.
        let mut backfill = available_height - rendered_height;
        if reveal_space > px(0.) { backfill = backfill.max(reveal_space); }
        if backfill > -scroll_top.offset_in_item {
            while backfill > px(0.) {
                cursor.prev();
                if let Some(item) = cursor.item() {
                    let item_index = cursor.start().0;
                    let (element, element_size) = lay_out_row(
                        item_index,
                        item,
                        records,
                        serial,
                        &rows_version,
                        available_item_space,
                        render_item,
                        window,
                        cx,
                    );
                    if item.size().is_none() {
                        height_hint_measurements.record(item, element_size.height);
                    }
                    items_changed |= item.size() != Some(element_size);
                    let ready = self.item_measurement_ready.as_ref().is_none_or(|ready| ready(item_index, cx));
                    items_changed |= !ready && item.size().is_some();
                    backfill -= element_size.height;
                    measured_items.push_front(item.with_measurement(element_size, ready));
                    item_layouts.push_front(ItemLayout {
                        index: item_index,
                        element,
                        size: element_size,
                    });
                    if item.contains_focused(window, cx) {
                        rendered_focused_item = true;
                    }
                } else {
                    break;
                }
            }

            scroll_top = ListOffset { item_ix: cursor.start().0, offset_in_item: -backfill };
            if matches!(self.alignment, ListAlignment::Bottom) && reached_end {
                self.logical_scroll_top = None;
            } else {
                scroll_top.offset_in_item = scroll_top.offset_in_item.max(px(0.));
                self.logical_scroll_top = Some(scroll_top);
            }
        }

        // Measure items in the leading overdraw
        let mut leading_overdraw = scroll_top.offset_in_item;
        while leading_overdraw < self.overdraw {
            cursor.prev();
            if let Some(item) = cursor.item() {
                let (item_size, replacement_item) = if let Some(item_size) = item.extent_size() {
                    (item_size, item.clone())
                } else {
                    let item_index = cursor.start().0;
                    let mut element = render_item(item_index, window, cx);
                    let item_size = window.measure_as_list_item(
                        &mut element,
                        item_index,
                        available_item_space,
                        cx,
                    );
                    height_hint_measurements.record(item, item_size.height);
                    items_changed |= item.size() != Some(item_size);
                    let ready = self.item_measurement_ready.as_ref().is_none_or(|ready| ready(item_index, cx));
                    (item_size, item.with_measurement(item_size, ready))
                };

                leading_overdraw += item_size.height;
                measured_items.push_front(replacement_item);
            } else {
                break;
            }
        }

        // When no walked item changed its measured state, every entry in the
        // run equals the tree's own item, so splicing it back would rebuild
        // the same tree.
        if items_changed {
            let measured_range = cursor.start().0..(cursor.start().0 + measured_items.len());
            let mut cursor = old_items.cursor::<Count>(());
            let mut new_items = cursor.slice(&Count(measured_range.start), Bias::Right);
            new_items.extend(measured_items.drain(..), ());
            cursor.seek(&Count(measured_range.end), Bias::Right);
            new_items.append(cursor.suffix(), ());
            self.items = new_items;
        } else {
            measured_items.clear();
        }
        self.measured_items_scratch = measured_items;
        self.item_version.bump_if(available_width.is_some() && items_changed);

        // If follow_tail mode is on but the user scrolled away
        // (is_following is false), check whether the current scroll
        // position has returned to the bottom.
        if reached_end && self.follow_state.has_stopped_following() {
            let padding = self.last_padding.unwrap_or_default();
            let total_height = self.items.summary().height + padding.top + padding.bottom;
            let scroll_offset = self.scroll_top(&scroll_top);
            if scroll_offset + available_height >= total_height - px(1.0) {
                self.follow_state.start_following();
            }
        }

        // If none of the visible items are focused, check if an off-screen item is focused
        // and include it to be rendered after the visible items so keyboard interaction continues
        // to work for it.
        if !rendered_focused_item {
            let mut cursor = self
                .items
                .filter::<_, Count>((), |summary| summary.has_focus_handles);
            cursor.next();
            while let Some(item) = cursor.item() {
                if item.contains_focused(window, cx) {
                    let item_index = cursor.start().0;
                    // Drawn out of view for keyboard input to reach it, and
                    // not recorded: it is built whenever it is not shown.
                    let mut element = render_item(item_index, window, cx);
                    let size = window.layout_as_list_item(
                        &mut element,
                        item_index,
                        available_item_space,
                        cx,
                    );
                    item_layouts.push_back(ItemLayout {
                        index: item_index,
                        element: ItemElement::Built { element, row: None },
                        size,
                    });
                    break;
                }
                cursor.next();
            }
        }

        self.last_item_layout_count = item_layouts.len();
        LayoutItemsResponse {
            max_item_width,
            scroll_top,
            item_layouts,
        }
    }

    /// Where the scroll top has to move for the held item to stand where it
    /// is held, after a layout that measured the items above it and left the
    /// scroll top at `scroll_top`. `None` when nothing is held, the item
    /// already stands there, or the list's ends keep it from moving there.
    fn held_item_scroll_top(
        &mut self,
        scroll_top: &ListOffset,
        padding: &Edges<Pixels>,
        height: Pixels,
    ) -> Option<ListOffset> {
        let held = self.held_item?;
        if self.follow_state.is_following() || held.item_ix >= self.items.summary().count {
            self.held_item = None;
            return None;
        }
        let (item_start, ..) =
            self.items
                .find::<ListItemSummary, _>((), &Count(held.item_ix), Bias::Right);
        let scroll_offset = self.scroll_top(scroll_top);
        let drift = padding.top + item_start.height - scroll_offset - held.top;
        if drift.abs() <= HELD_ITEM_TOLERANCE {
            return None;
        }
        let scroll_max =
            (self.items.summary().height + padding.top + padding.bottom - height).max(px(0.));
        let target = (scroll_offset + drift).max(px(0.)).min(scroll_max);
        if (target - scroll_offset).abs() <= HELD_ITEM_TOLERANCE {
            return None;
        }
        let (start, ..) = self
            .items
            .find::<ListItemSummary, _>((), &Height(target), Bias::Right);
        Some(ListOffset {
            item_ix: start.count,
            offset_in_item: target - start.height,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepaint_items(
        &mut self,
        bounds: Bounds<Pixels>,
        padding: Edges<Pixels>,
        autoscroll: bool,
        hold: bool,
        records: Option<RowRecords>,
        render_item: &mut RenderItemFn,
        window: &mut Window,
        cx: &mut App,
    ) -> Result<LayoutItemsResponse, PrepaintRetry> {
        let item_width = bounds.size.width - padding.along(Axis::Horizontal);
        window.transact(|window| {
            match self.measuring_behavior {
                ListMeasuringBehavior::Measure(has_measured) if !has_measured => {
                    self.layout_all_items(item_width, render_item, window, cx);
                }
                _ => {}
            }

            let mut layout_response = self.layout_items(
                Some(item_width),
                bounds.size.height,
                &padding,
                records,
                render_item,
                window,
                cx,
            );

            // Before any item is positioned: the frame laid out again from
            // the corrected scroll top is the only one drawn.
            if hold
                && let Some(scroll_top) = self.held_item_scroll_top(
                    &layout_response.scroll_top,
                    &padding,
                    bounds.size.height,
                )
            {
                return Err(PrepaintRetry::HeldItem(scroll_top));
            }

            // Resolve feedback after layout has applied tail following and remeasured
            // streaming rows; stale geometry can otherwise cancel a valid impact.
            let bounce_maximum = (self.max_scroll_offset() - self.scroll_bounce_bottom_inset).max(px(0.));
            let bounce_offset = self.scroll_bounce.offset(
                -self.scroll_top(&layout_response.scroll_top).min(bounce_maximum),
                bounce_maximum, window, cx,
            );

            // Avoid honoring autoscroll requests from elements other than our children.
            window.take_autoscroll();

            // Only paint the visible items, if there is actually any space for them (taking padding into account)
            if bounds.size.height > padding.top + padding.bottom {
                let mut item_origin = bounds.origin + Point::new(padding.left, padding.top);
                item_origin.y -= layout_response.scroll_top.offset_in_item;
                item_origin.y += bounce_offset;
                let item_available_space =
                    size(AvailableSpace::Definite(item_width), AvailableSpace::MinContent);
                for item in &mut layout_response.item_layouts {
                    window.with_content_mask(Some(ContentMask { bounds }), |window| {
                        item.prepaint_at(
                            item_origin,
                            item_available_space,
                            self.serial,
                            &self.rows,
                            render_item,
                            window,
                            cx,
                        )
                    })?;

                    if let Some(autoscroll_bounds) = window.take_autoscroll()
                        && autoscroll
                    {
                        if autoscroll_bounds.top() < bounds.top() {
                            let mut item_ix = item.index;
                            let mut offset_in_item = autoscroll_bounds.top() - item_origin.y;

                            // The requested top can sit above this item's own
                            // top. Walk into earlier items so the offset stays
                            // non-negative and no blank space appears above the
                            // list.
                            if offset_in_item < Pixels::ZERO {
                                let mut cursor = self.items.cursor::<Count>(());
                                cursor.seek(&Count(item_ix), Bias::Right);
                                while offset_in_item < Pixels::ZERO {
                                    cursor.prev();
                                    let Some(prev_item) = cursor.item() else {
                                        offset_in_item = Pixels::ZERO;
                                        break;
                                    };
                                    let size = prev_item.extent_size().unwrap_or_else(|| {
                                        let mut element = render_item(cursor.start().0, window, cx);
                                        let item_available_size =
                                            size(item_width.into(), AvailableSpace::MinContent);
                                        element.layout_as_root(item_available_size, window, cx)
                                    });
                                    item_ix = cursor.start().0;
                                    offset_in_item += size.height;
                                }
                            }

                            return Err(PrepaintRetry::Autoscroll(ListOffset {
                                item_ix,
                                offset_in_item,
                            }));
                        } else if autoscroll_bounds.bottom() > bounds.bottom() {
                            let mut cursor = self.items.cursor::<Count>(());
                            cursor.seek(&Count(item.index), Bias::Right);
                            let mut height = bounds.size.height - padding.top - padding.bottom;

                            // Account for the height of the element down until the autoscroll bottom.
                            height -= autoscroll_bounds.bottom() - item_origin.y;

                            // Keep decreasing the scroll top until we fill all the available space.
                            while height > Pixels::ZERO {
                                cursor.prev();
                                let Some(item) = cursor.item() else { break };

                                let size = item.extent_size().unwrap_or_else(|| {
                                    let mut item = render_item(cursor.start().0, window, cx);
                                    let item_available_size =
                                        size(item_width.into(), AvailableSpace::MinContent);
                                    item.layout_as_root(item_available_size, window, cx)
                                });
                                height -= size.height;
                            }

                            return Err(PrepaintRetry::Autoscroll(ListOffset {
                                item_ix: cursor.start().0,
                                offset_in_item: if height < Pixels::ZERO {
                                    -height
                                } else {
                                    Pixels::ZERO
                                },
                            }));
                        }
                    }

                    item_origin.y += item.size.height;
                }
            } else {
                layout_response.item_layouts.clear();
            }

            Ok(layout_response)
        })
    }

    // Scrollbar support

    fn set_offset_from_scrollbar(&mut self, point: Point<Pixels>) {
        self.scroll_bounce.clear();
        self.held_item = None;
        let Some(bounds) = self.last_layout_bounds else {
            return;
        };
        let height = bounds.size.height;

        let padding = self.last_padding.unwrap_or_default();
        // Scrollbar drag positions are computed from the content height
        // captured at drag start, so map them back using the same height.
        let content_height = self
            .scrollbar_drag_start_height
            .unwrap_or_else(|| self.items.summary().height);
        let scroll_max = (content_height + padding.top + padding.bottom - height).max(px(0.));
        let new_scroll_top =
            self.snap_to_device_pixels((-point.y).max(px(0.)).min(scroll_max), scroll_max);

        // If content grew during the drag, the frozen bottom is below the
        // live bottom. Treat dragging to the frozen end as resuming tail follow.
        let dragged_to_end =
            scroll_max > px(0.) && new_scroll_top >= (scroll_max - px(1.0)).max(px(0.));
        if dragged_to_end && matches!(self.follow_state, FollowState::Tail { .. }) {
            self.follow_state = FollowState::Tail { is_following: true };
            let item_count = self.items.summary().count;
            self.pending_scroll = None;
            self.logical_scroll_top = Some(ListOffset {
                item_ix: item_count,
                offset_in_item: px(0.),
            });
            return;
        }

        self.follow_state.stop_following();

        if self.alignment == ListAlignment::Bottom && new_scroll_top == scroll_max {
            self.pending_scroll = None;
            self.logical_scroll_top = None;
        } else {
            let (start, _, _) =
                self.items
                    .find::<ListItemSummary, _>((), &Height(new_scroll_top), Bias::Right);

            let scroll_top = ListOffset {
                item_ix: start.count,
                offset_in_item: new_scroll_top - start.height,
            };
            self.rebase_pending_scroll(scroll_top);
            self.logical_scroll_top = Some(scroll_top);
        }
    }
}

impl std::fmt::Debug for ListItem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unmeasured { .. } => write!(f, "Unrendered"),
            Self::Measured { size, .. } => f.debug_struct("Rendered").field("size", size).finish(),
        }
    }
}

/// An offset into the list's items, in terms of the item index and the number
/// of pixels off the top left of the item.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ListOffset {
    /// The index of an item in the list
    pub item_ix: usize,
    /// The number of pixels to offset from the item index.
    pub offset_in_item: Pixels,
}

impl Element for List {
    type RequestLayoutState = ();
    type PrepaintState = ListPrepaintState;

    fn id(&self) -> Option<crate::ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (crate::LayoutId, Self::RequestLayoutState) {
        // A wheel scroll takes effect as the list prepaints, so the view
        // drawing it depends on the wheel.
        crate::window::view_retention::dependencies::note_state_read(
            &self.state.0.borrow().scrolls,
        );
        let layout_id = match self.sizing_behavior {
            ListSizingBehavior::Infer => {
                let mut style = Style::default();
                style.overflow.y = Overflow::Scroll;
                style.refine(&self.style);
                window.with_text_style(style.text_style().cloned(), |window| {
                    let state = &mut *self.state.0.borrow_mut();

                    let available_height = if let Some(last_bounds) = state.last_layout_bounds {
                        last_bounds.size.height
                    } else {
                        // If we don't have the last layout bounds (first render),
                        // we might just use the overdraw value as the available height to layout enough items.
                        state.overdraw
                    };
                    let padding = content_insets(
                        &style,
                        state.last_layout_bounds.unwrap_or_default().size,
                        window.rem_size(),
                    );

                    // Max-content measurement can wrap differently from the
                    // viewport. Only prepaint may consume the pending scroll
                    // or commit row measurements and tail following.
                    let items = state.items.clone();
                    let top = state.logical_scroll_top;
                    let pending = state.pending_scroll.clone();
                    let follow = state.follow_state;
                    let measurements = state.height_hint_measurements;
                    let layout_response = state.layout_items(
                        None,
                        available_height,
                        &padding,
                        None,
                        &mut self.render_item,
                        window,
                        cx,
                    );
                    let max_element_width = layout_response.max_item_width;
                    let total_height = state.items.summary().height;
                    state.items = items;
                    state.pending_scroll = pending;
                    state.logical_scroll_top = top;
                    state.follow_state = follow;
                    state.height_hint_measurements = measurements;

                    window.request_measured_layout(
                        style,
                        move |known_dimensions, available_space, _window, _cx| {
                            let width =
                                known_dimensions
                                    .width
                                    .unwrap_or(match available_space.width {
                                        AvailableSpace::Definite(x) => x,
                                        AvailableSpace::MinContent | AvailableSpace::MaxContent => {
                                            max_element_width
                                        }
                                    });
                            let height = match available_space.height {
                                AvailableSpace::Definite(height) => total_height.min(height),
                                AvailableSpace::MinContent | AvailableSpace::MaxContent => {
                                    total_height
                                }
                            };
                            size(width, height)
                        },
                    )
                })
            }
            ListSizingBehavior::Auto => {
                let mut style = Style::default();
                style.refine(&self.style);
                window.with_text_style(style.text_style().cloned(), |window| {
                    window.request_layout(style, None, cx)
                })
            }
        };
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> ListPrepaintState {
        let state = &mut *self.state.0.borrow_mut();
        state.reset = false;
        let observed_before = state.observed();

        let mut style = Style::default();
        style.refine(&self.style);

        let hitbox = window.insert_hitbox(bounds, HitboxBehavior::Normal);

        let padding = content_insets(&style, bounds.size, window.rem_size());
        let item_width = bounds.size.width - padding.along(Axis::Horizontal);

        // If the width item content is laid out at has changed, invalidate all
        // cached item heights. That is the list's width less its horizontal
        // padding and borders, unless the caller sizes items itself and told
        // us so; see `List::measured_item_width`.
        let measured_item_width = self
            .measured_item_width
            .as_ref()
            .map_or(item_width, |width| width(bounds.size.width));
        if state
            .last_measured_item_width
            .is_none_or(|last_width| last_width != measured_item_width)
        {
            let preserve_initial_exact_heights = state.last_measured_item_width.is_none();
            let new_items = SumTree::from_iter(
                state.items.iter().map(|item| ListItem::Unmeasured {
                    // Carry the old measurement forward as an estimate. It is
                    // wrong at the new width, but it is far closer than the
                    // nothing this used to record: with no hint every summary
                    // height collapses to zero, so the total content height,
                    // the scrollbar thumb and any proportional pending scroll
                    // all lurch until the items are re-measured.
                    size_hint: item.size_hint(),
                    height_is_exact: preserve_initial_exact_heights
                        && matches!(
                            item,
                            ListItem::Unmeasured {
                                height_is_exact: true,
                                ..
                            }
                        ),
                    focus_handle: item.focus_handle(),
                }),
                (),
            );

            state.items = new_items;
            state.item_version.bump();
            state.rows.bump();
            state.measuring_behavior.reset();
        }
        state.last_measured_item_width = Some(measured_item_width);
        // Rows are laid out in the list's width less its horizontal insets
        // whatever width they measure at, and what fills it (a centred
        // column, say) moves with it.
        if state
            .last_layout_bounds
            .is_some_and(|last| last.size.width != bounds.size.width)
            || state.last_padding.is_some_and(|last| {
                last.left != padding.left || last.right != padding.right
            })
        {
            state.rows.bump();
        }
        // Asked before the rows are laid out: what the view drawing the list
        // read is compared with what it read when the rows were recorded.
        // Only at a whole scale factor does a whole device pixel keep what
        // the rows lay out on whole pixels as it was; between, rows are
        // scrolled as they were and drawn again only when that lands them on
        // whole device pixels.
        state.snap_scale = Some(window.scale_factor())
            .filter(|scale| {
                (cx.records_list_rows() || (state.holds_recorded_items && cx.records_items()))
                    && scale.fract() == 0.
            });
        let items_before = window.view_retention.items_laid_out;
        let mut records = cx.records_list_rows().then(|| RowRecords {
            replay: window.list_rows_replayable(
                &[&state.scrolls, &state.version, &state.item_version, &state.at_end],
                cx,
            ),
        });

        // Each retry turns its own cause off, so a frame lays the items out at
        // most three times (hold, autoscroll, final), and only on frames where
        // the held item drifted or a child asked to be revealed.
        let mut autoscroll = true;
        let mut hold = true;
        let layout = loop {
            match state.prepaint_items(
                bounds,
                padding,
                autoscroll,
                hold,
                records,
                &mut self.render_item,
                window,
                cx,
            ) {
                Ok(layout) => break layout,
                Err(PrepaintRetry::Autoscroll(scroll_top)) => {
                    state.held_item = None;
                    state.logical_scroll_top = Some(scroll_top);
                    autoscroll = false;
                    hold = false;
                }
                Err(PrepaintRetry::HeldItem(scroll_top)) => {
                    state.logical_scroll_top = Some(scroll_top);
                    hold = false;
                }
                Err(PrepaintRetry::ReplayedRowResized) => {
                    if let Some(records) = records.as_mut() {
                        records.replay = false;
                    }
                }
            }
        };

        state.holds_recorded_items |= window.view_retention.items_laid_out != items_before;
        state.last_layout_bounds = Some(bounds);
        state.last_padding = Some(padding);
        if let Some(handler) = self.rows_replayed.as_mut() {
            let replayed: SmallVec<[usize; 16]> = layout
                .item_layouts
                .iter()
                .filter(|item| matches!(item.element, ItemElement::Replayed { .. }))
                .map(|item| item.index)
                .collect();
            if !replayed.is_empty() {
                handler(&replayed, window, cx);
            }
        }
        window.note_positioned_state(|| self.state.0.clone());
        // Measuring items and following the tail change what the state
        // answers; a prepaint that changed nothing must not mark it changed,
        // or every view reading the list would be built on every frame.
        state.version.bump_if(state.observed() != observed_before);
        state.note_at_end();
        ListPrepaintState { hitbox, layout }
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<crate::Pixels>,
        _: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let current_view = window.current_view();

        // Register the scroll listener before painting children so that, in
        // the bubble phase (which runs in reverse registration order),
        // children's scroll-wheel handlers run first and can stop propagation
        // to prevent the list from scrolling. This matches the ordering of
        // div-based scroll containers.
        let list_state = self.state.clone();
        let height = bounds.size.height;
        let scroll_top = prepaint.layout.scroll_top;
        let hitbox_id = prepaint.hitbox.id;
        let listener = {
            let mut state = self.state.0.borrow_mut();
            state.wheel_listeners_painted += 1;
            state.wheel_listeners_painted
        };
        let mut accumulated = px(0.);
        window.on_mouse_event(move |event: &ScrollEvent, phase, window, cx| {
            if phase == DispatchPhase::Bubble && hitbox_id.should_handle_scroll(window) {
                let delta = event.delta.pixel_delta(px(20.)).y;
                let mut state = list_state.0.borrow_mut();
                state.scroll(
                    &scroll_top,
                    listener,
                    height,
                    &mut accumulated,
                    delta,
                    current_view,
                    window,
                    cx,
                );
                let maximum = state.max_scroll_offset();
                let after = state.scroll_top(&state.logical_scroll_top()).min(maximum);
                if maximum > px(0.) && (delta != px(0.) || matches!(event.touch_phase, crate::TouchPhase::Ended | crate::TouchPhase::Cancelled)) {
                    // Use the arriving step even when it lands exactly on the
                    // boundary: a second outward wheel event is not required.
                    let bottom = (maximum - state.scroll_bounce_bottom_inset).max(px(0.));
                    let impact = if (delta > px(0.) && after == px(0.))
                        || (delta < px(0.) && after >= bottom) { delta } else { px(0.) };
                    window.queue_scroll_bounce(&state.scroll_bounce, impact, height, event, current_view, cx);
                }
            }
        });

        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            for item in &mut prepaint.layout.item_layouts {
                item.paint(window, cx);
            }
        });
    }
}

/// Returns the scroll position relative to the row's start. Negative values leave
/// room for earlier rows; positive values consume at most the top padding.
fn reveal_offset(item_height: Pixels, viewport_height: Pixels, padding: &Edges<Pixels>) -> Pixels {
    (padding.top + item_height + padding.bottom - viewport_height).min(padding.top)
}

fn content_insets(style: &Style, size: Size<Pixels>, rem_size: Pixels) -> Edges<Pixels> {
    let padding = style.padding.to_pixels(size.into(), rem_size);
    let border = style.border_widths.to_pixels(rem_size);

    padding + border
}

impl Styled for List {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.style
    }
}

impl sum_tree::Item for ListItem {
    type Summary = ListItemSummary;

    fn summary(&self, _: ()) -> Self::Summary {
        match self {
            ListItem::Unmeasured {
                size_hint,
                focus_handle,
                ..
            } => ListItemSummary {
                count: 1,
                rendered_count: 0,
                unrendered_count: 1,
                height: if let Some(size) = size_hint {
                    size.height
                } else {
                    px(0.)
                },
                has_focus_handles: focus_handle.is_some(),
                has_unknown_height: size_hint.is_none(),
            },
            ListItem::Measured {
                size, focus_handle, ..
            } => ListItemSummary {
                count: 1,
                rendered_count: 1,
                unrendered_count: 0,
                height: size.height,
                has_focus_handles: focus_handle.is_some(),
                has_unknown_height: false,
            },
        }
    }
}

impl sum_tree::ContextLessSummary for ListItemSummary {
    fn zero() -> Self {
        Default::default()
    }

    fn add_summary(&mut self, summary: &Self) {
        self.count += summary.count;
        self.rendered_count += summary.rendered_count;
        self.unrendered_count += summary.unrendered_count;
        self.height += summary.height;
        self.has_focus_handles |= summary.has_focus_handles;
        self.has_unknown_height |= summary.has_unknown_height;
    }
}

impl<'a> sum_tree::Dimension<'a, ListItemSummary> for Count {
    fn zero(_cx: ()) -> Self {
        Default::default()
    }

    fn add_summary(&mut self, summary: &'a ListItemSummary, _: ()) {
        self.0 += summary.count;
    }
}

impl<'a> sum_tree::Dimension<'a, ListItemSummary> for Height {
    fn zero(_cx: ()) -> Self {
        Default::default()
    }

    fn add_summary(&mut self, summary: &'a ListItemSummary, _: ()) {
        self.0 += summary.height;
    }
}

impl sum_tree::SeekTarget<'_, ListItemSummary, ListItemSummary> for Count {
    fn cmp(&self, other: &ListItemSummary, _: ()) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.count).unwrap()
    }
}

impl sum_tree::SeekTarget<'_, ListItemSummary, ListItemSummary> for Height {
    fn cmp(&self, other: &ListItemSummary, _: ()) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.height).unwrap()
    }
}

#[cfg(test)]
mod test {

    use gpui::{AnyElement, ListOffset, ScrollDelta, ScrollEvent, VisualTestContext};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use crate::{
        self as gpui, AppContext, Bounds, Context, Element, FollowMode, InteractiveElement,
        IntoElement, ListAlignment, ListItemHeight, ListItemHeightEstimate, ListSizingBehavior,
        ListState, ParentElement, Pixels, Render, Styled, TestAppContext, Window, canvas, div, list,
        point, px, size,
    };

    /// Alignment can change between frames: rows shorter than the viewport
    /// move from the top edge to the bottom edge on the next layout, without
    /// disturbing a list that is following its tail.
    #[test]
    fn set_alignment_keeps_a_list_resting_at_its_end_there_from_bottom_to_top() {
        let state = ListState::new(5, ListAlignment::Bottom, px(0.));
        assert_eq!(state.logical_scroll_top().item_ix, 5, "bottom rests at the end");

        state.set_alignment(ListAlignment::Top);

        assert_eq!(
            state.logical_scroll_top().item_ix,
            5,
            "the end anchor survives the switch instead of decaying to item 0"
        );
    }

    #[gpui::test]
    fn set_alignment_moves_short_content_between_the_edges(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let state = ListState::new(2, ListAlignment::Top, px(0.));
        state.set_follow_mode(FollowMode::Tail);
        let last_row_bounds: Rc<Cell<Option<Bounds<Pixels>>>> = Rc::new(Cell::new(None));

        struct TestView {
            state: ListState,
            last_row_bounds: Rc<Cell<Option<Bounds<Pixels>>>>,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let last_row_bounds = self.last_row_bounds.clone();
                list(self.state.clone(), move |ix, _, _| {
                    if ix == 1 {
                        let last_row_bounds = last_row_bounds.clone();
                        canvas(
                            move |bounds, _, _| last_row_bounds.set(Some(bounds)),
                            |_, _, _, _| {},
                        )
                        .h(px(20.))
                        .w_full()
                        .into_any()
                    } else {
                        div().h(px(20.)).w_full().into_any()
                    }
                })
                .w_full()
                .h_full()
            }
        }

        let draw = |cx: &mut gpui::VisualTestContext| {
            let state = state.clone();
            let last_row_bounds = last_row_bounds.clone();
            cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
                cx.new(|_| TestView {
                    state,
                    last_row_bounds,
                })
                .into_any_element()
            });
        };

        draw(cx);
        assert_eq!(
            last_row_bounds.get().map(|bounds| bounds.bottom()),
            Some(px(40.)),
            "40px of rows in a 100px viewport rest at the top by default"
        );

        state.set_alignment(ListAlignment::Bottom);
        draw(cx);
        assert_eq!(
            last_row_bounds.get().map(|bounds| bounds.bottom()),
            Some(px(100.)),
            "the same rows rest against the bottom edge once bottom-aligned"
        );
        assert!(state.is_following_tail());

        state.set_alignment(ListAlignment::Top);
        draw(cx);
        assert_eq!(
            last_row_bounds.get().map(|bounds| bounds.bottom()),
            Some(px(40.)),
            "switching back returns them to the top edge"
        );
    }

    #[test]
    fn content_height_hints_establish_and_update_the_unmeasured_extent() {
        let state = ListState::new(0, ListAlignment::Top, px(0.));
        state.reset_with_item_heights([px(12.), px(24.), px(36.)]);

        let diagnostics = state.diagnostics();
        assert_eq!(diagnostics.item_count, 3);
        assert_eq!(diagnostics.measured_item_count, 0);
        assert_eq!(diagnostics.hinted_item_count, 3);
        assert_eq!(diagnostics.exact_unmeasured_item_count, 0);
        assert_eq!(diagnostics.unknown_item_count, 0);
        assert_eq!(diagnostics.content_height, px(72.));

        state.splice_with_item_heights(1..2, [px(8.), px(10.)]);
        let diagnostics = state.diagnostics();
        assert_eq!(diagnostics.item_count, 4);
        assert_eq!(diagnostics.hinted_item_count, 4);
        assert_eq!(diagnostics.content_height, px(66.));

        state.remeasure_with_item_heights([px(20.), px(30.), px(40.), px(50.)]);
        let diagnostics = state.diagnostics();
        assert_eq!(diagnostics.hinted_item_count, 4);
        assert_eq!(diagnostics.content_height, px(140.));

        state.remeasure_items_with_item_heights(1..3, [px(5.), px(6.)]);
        assert_eq!(state.diagnostics().content_height, px(81.));
        assert_eq!(state.item_height(0), Some(ListItemHeight::Hint(px(20.))));
        assert_eq!(state.item_height(2), Some(ListItemHeight::Hint(px(6.))));
        assert_eq!(state.item_height(4), None);

        let mut heights = Vec::new();
        state.inspect_item_heights(|index, height| heights.push((index, height)));
        assert_eq!(
            heights,
            vec![
                (0, ListItemHeight::Hint(px(20.))),
                (1, ListItemHeight::Hint(px(5.))),
                (2, ListItemHeight::Hint(px(6.))),
                (3, ListItemHeight::Hint(px(50.))),
            ]
        );
    }

    #[gpui::test]
    fn exact_unrendered_heights_skip_overdraw_but_measure_visible_items(
        cx: &mut TestAppContext,
    ) {
        let cx = cx.add_empty_window();
        let state = ListState::new(0, ListAlignment::Top, px(1000.));
        state.reset_with_item_height_estimates(
            (0..10).map(|_| ListItemHeightEstimate::Exact(px(50.))),
        );
        let rendered = Rc::new(RefCell::new(Vec::new()));

        struct TestView {
            state: ListState,
            rendered: Rc<RefCell<Vec<usize>>>,
        }

        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let rendered = self.rendered.clone();
                list(self.state.clone(), move |index, _, _| {
                    rendered.borrow_mut().push(index);
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                rendered: rendered.clone(),
            })
        });
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            view.clone().into_any_element()
        });

        assert_eq!(&*rendered.borrow(), &[0, 1]);
        let diagnostics = state.diagnostics();
        assert_eq!(diagnostics.measured_item_count, 2);
        assert_eq!(diagnostics.exact_unmeasured_item_count, 8);
        assert_eq!(diagnostics.hinted_item_count, 0);

        rendered.borrow_mut().clear();
        cx.draw(point(px(0.), px(0.)), size(px(120.), px(100.)), |_, _| {
            view.into_any_element()
        });

        assert!(rendered.borrow().contains(&9));
        assert_eq!(state.diagnostics().exact_unmeasured_item_count, 0);
    }

    #[gpui::test]
    fn provisional_height_hints_still_measure_the_overdraw_band(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let state = ListState::new(0, ListAlignment::Top, px(1000.));
        state.reset_with_item_heights((0..10).map(|_| px(50.)));
        let rendered = Rc::new(Cell::new(0));

        struct TestView {
            state: ListState,
            rendered: Rc<Cell<usize>>,
        }

        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let rendered = self.rendered.clone();
                list(self.state.clone(), move |_, _, _| {
                    rendered.set(rendered.get() + 1);
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                rendered: rendered.clone(),
            })
        });
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            view.into_any_element()
        });

        assert_eq!(rendered.get(), 10);
        assert_eq!(state.diagnostics().measured_item_count, 10);
    }

    #[gpui::test]
    fn height_hint_diagnostics_record_measurement_error_without_retaining_rows(
        cx: &mut TestAppContext,
    ) {
        let cx = cx.add_empty_window();
        let state = ListState::new(0, ListAlignment::Top, px(0.));
        state.reset_with_item_heights([px(10.), px(20.), px(30.)]);

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |index, _, _| {
                    let height = match index {
                        0 => px(12.),
                        1 => px(18.),
                        _ => px(35.),
                    };
                    div().h(height).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| TestView(state.clone())).into_any_element()
        });

        let diagnostics = state.diagnostics();
        assert_eq!(diagnostics.height_hint_measurement_count, 3);
        assert_eq!(diagnostics.height_hint_signed_error, px(5.));
        assert_eq!(diagnostics.height_hint_absolute_error, px(9.));
        assert_eq!(diagnostics.height_hint_max_absolute_error, px(5.));
    }

    #[gpui::test]
    fn test_autoscroll_above_item_top_renders_items_above(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.));
        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(0.),
        });

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |ix, _, _| {
                    if ix == 2 {
                        // Request an autoscroll whose top sits 30px above item 2's
                        // own top, mimicking a scroll-margin overshoot.
                        canvas(
                            |bounds, window, _| {
                                window.request_autoscroll(Bounds::from_corners(
                                    point(bounds.left(), bounds.top() - px(30.)),
                                    point(bounds.right(), bounds.top() + px(5.)),
                                ));
                            },
                            |_, _, _, _| {},
                        )
                        .h(px(20.))
                        .w_full()
                        .into_any()
                    } else {
                        div().h(px(20.)).w_full().into_any()
                    }
                })
                .w_full()
                .h_full()
            }
        }

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(60.)), |_, cx| {
            cx.new(|_| TestView(state.clone())).into_any_element()
        });

        // 30px above item 2's top, with 20px items, lands 10px into item 0.
        let scroll_top = state.logical_scroll_top();
        assert!(
            scroll_top.offset_in_item >= px(0.),
            "offset_in_item must never be negative (would leave blank space above), got {:?}",
            scroll_top.offset_in_item,
        );
        assert_eq!(scroll_top.item_ix, 0);
        assert_eq!(scroll_top.offset_in_item, px(10.));
    }

    #[gpui::test]
    fn test_reset_after_paint_before_scroll(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.));

        // Ensure that the list is scrolled to the top
        state.scroll_to(gpui::ListOffset {
            item_ix: 0,
            offset_in_item: px(0.0),
        });

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(10.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        // Paint
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(20.)), |_, cx| {
            cx.new(|_| TestView(state.clone())).into_any_element()
        });

        // Reset
        state.reset(5);

        // And then receive a scroll event _before_ the next paint
        cx.simulate_event(ScrollEvent {
            position: point(px(1.), px(1.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(-500.))),
            ..Default::default()
        });

        // Scroll position should stay at the top of the list
        assert_eq!(state.logical_scroll_top().item_ix, 0);
        assert_eq!(state.logical_scroll_top().offset_in_item, px(0.));
    }

    #[gpui::test]
    fn test_scroll_by_positive_and_negative_distance(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.));

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(20.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        // Paint
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| TestView(state.clone())).into_any_element()
        });

        // Test positive distance: start at item 1, move down 30px
        state.scroll_by(px(30.));

        // Should move to item 2
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 1);
        assert_eq!(offset.offset_in_item, px(10.));

        // Test negative distance: start at item 2, move up 30px
        state.scroll_by(px(-30.));

        // Should move back to item 1
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 0);
        assert_eq!(offset.offset_in_item, px(0.));

        // Test zero distance
        state.scroll_by(px(0.));
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 0);
        assert_eq!(offset.offset_in_item, px(0.));
    }

    #[gpui::test]
    fn test_list_applies_scroll_events_in_order_between_paints(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let state = ListState::new(10, crate::ListAlignment::Top, px(200.));
        let pixels = |dy| ScrollDelta::Pixels(point(px(0.), px(dy)));

        for frame in [
            [
                (pixels(-30.), 30.),
                (pixels(-20.), 50.),
                (pixels(0.), 50.),
                (pixels(-10.), 60.),
            ],
            [
                (pixels(-10.), 70.),
                (ScrollDelta::Lines(point(0., -1.)), 90.),
                (pixels(-50.), 100.),
                (pixels(20.), 80.),
            ],
        ] {
            draw_list(&state, 100., |_| div().h(px(20.)).into_any(), cx);
            for (delta, expected_top) in frame {
                cx.simulate_event(ScrollEvent {
                    position: point(px(1.), px(1.)),
                    delta,
                    ..Default::default()
                });
                assert_eq!(-state.scroll_px_offset_for_scrollbar().y, px(expected_top));
            }
        }
    }

    #[gpui::test]
    fn test_child_scroll_handler_can_stop_list_scroll(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.));
        let child_saw_event = Rc::new(Cell::new(false));

        struct TestView {
            state: ListState,
            child_saw_event: Rc<Cell<bool>>,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let child_saw_event = self.child_saw_event.clone();
                list(self.state.clone(), move |_, _, _| {
                    let child_saw_event = child_saw_event.clone();
                    div()
                        .h(px(20.))
                        .w_full()
                        .on_scroll(move |_, _, cx| {
                            child_saw_event.set(true);
                            cx.stop_propagation();
                        })
                        .into_any()
                })
                .w_full()
                .h_full()
            }
        }

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                child_saw_event: child_saw_event.clone(),
            })
            .into_any_element()
        });

        cx.simulate_event(ScrollEvent {
            position: point(px(50.), px(10.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(-30.))),
            ..Default::default()
        });

        assert!(
            child_saw_event.get(),
            "the child's scroll-wheel handler should run"
        );
        // The child stopped propagation, so the list must not have scrolled.
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 0);
        assert_eq!(offset.offset_in_item, px(0.));
    }

    struct TestListView(ListState);
    impl Render for TestListView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            list(self.0.clone(), |_, _, _| {
                div().h(px(20.)).w_full().into_any()
            })
            .w_full()
            .h_full()
        }
    }

    #[gpui::test]
    fn test_item_viewport_queries_return_none_before_layout(_cx: &mut TestAppContext) {
        let state = ListState::new(5, crate::ListAlignment::Top, px(10.)).measure_all();

        assert_eq!(state.item_is_above_viewport(0), None);
        assert_eq!(state.item_is_below_viewport(0), None);
    }

    #[gpui::test]
    fn test_item_viewport_queries_before_logical_scroll_top(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.)).measure_all();

        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(0.),
        });
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(20.)), |_, cx| {
            cx.new(|_| TestListView(state.clone())).into_any_element()
        });

        assert_eq!(state.item_is_above_viewport(1), Some(true));
        assert_eq!(state.item_is_below_viewport(1), Some(false));
    }

    #[gpui::test]
    fn test_item_viewport_queries_measured_item_inside_viewport(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.)).measure_all();

        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(0.),
        });
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(20.)), |_, cx| {
            cx.new(|_| TestListView(state.clone())).into_any_element()
        });

        assert_eq!(state.item_is_above_viewport(2), Some(false));
        assert_eq!(state.item_is_below_viewport(2), Some(false));
    }

    #[gpui::test]
    fn test_item_viewport_queries_measured_item_above_viewport(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.)).measure_all();

        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(20.),
        });
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(20.)), |_, cx| {
            cx.new(|_| TestListView(state.clone())).into_any_element()
        });

        assert_eq!(state.item_is_above_viewport(2), Some(true));
        assert_eq!(state.item_is_below_viewport(2), Some(false));
    }

    #[gpui::test]
    fn test_item_viewport_queries_measured_item_below_viewport(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.)).measure_all();

        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(0.),
        });
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(20.)), |_, cx| {
            cx.new(|_| TestListView(state.clone())).into_any_element()
        });

        assert_eq!(state.item_is_above_viewport(3), Some(false));
        assert_eq!(state.item_is_below_viewport(3), Some(true));
    }

    #[gpui::test]
    fn test_item_viewport_queries_remain_stable_with_zero_height_viewport(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.)).measure_all();

        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(0.),
        });
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(20.)), |_, cx| {
            cx.new(|_| TestListView(state.clone())).into_any_element()
        });

        assert_eq!(state.item_is_above_viewport(3), Some(false));
        assert_eq!(state.item_is_below_viewport(3), Some(true));

        // Squeeze the list to zero height, e.g. because a sibling element
        // (sized based on the queries above) consumed all the space. The
        // answers must remain definitive rather than becoming `None`,
        // otherwise the sibling's size can oscillate between frames.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(0.)), |_, cx| {
            cx.new(|_| TestListView(state.clone())).into_any_element()
        });

        assert_eq!(state.item_is_above_viewport(1), Some(true));
        assert_eq!(state.item_is_below_viewport(1), Some(false));
        assert_eq!(state.item_is_above_viewport(3), Some(false));
        assert_eq!(state.item_is_below_viewport(3), Some(true));
    }

    #[gpui::test]
    fn test_item_viewport_queries_after_scroll_to_end_before_layout(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(10.)).measure_all();

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(20.)), |_, cx| {
            cx.new(|_| TestListView(state.clone())).into_any_element()
        });

        state.scroll_to_end();

        assert_eq!(state.logical_scroll_top().item_ix, state.item_count());
        assert_eq!(state.item_is_above_viewport(0), Some(true));
        assert_eq!(state.item_is_below_viewport(0), Some(false));
    }

    #[gpui::test]
    fn test_measure_all_after_width_change(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| cx.new(|_| TestView(state.clone())));

        // First draw at width 100: all 10 items measured (total 500px).
        // Viewport is 200px, so max scroll offset should be 300px.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert_eq!(state.max_offset_for_scrollbar().y, px(300.));

        // Second draw at a different width: items get invalidated.
        // Without the fix, max_offset would drop because unmeasured items
        // contribute 0 height.
        cx.draw(point(px(0.), px(0.)), size(px(200.), px(200.)), |_, _| {
            view.into_any_element()
        });
        assert_eq!(state.max_offset_for_scrollbar().y, px(300.));
    }

    #[gpui::test]
    fn test_constant_measured_item_width_survives_list_width_change(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();
        let rendered = Rc::new(RefCell::new(Vec::<usize>::new()));

        struct TestView {
            state: ListState,
            rendered: Rc<RefCell<Vec<usize>>>,
        }

        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let rendered = self.rendered.clone();
                list(self.state.clone(), move |ix, _, _| {
                    rendered.borrow_mut().push(ix);
                    // Height cannot depend on the list's width: the row gives
                    // its content a fixed width, which is what a transcript
                    // clamped to a maximum content width does.
                    div().h(px(50.)).w(px(40.)).into_any()
                })
                .measured_item_width(|_| px(40.))
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                rendered: rendered.clone(),
            })
        });

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert_eq!(state.max_offset_for_scrollbar().y, px(300.));
        assert!(
            rendered.borrow().contains(&9),
            "the first draw should have measured every item"
        );

        rendered.borrow_mut().clear();
        cx.draw(point(px(0.), px(0.)), size(px(200.), px(200.)), |_, _| {
            view.into_any_element()
        });

        assert_eq!(state.max_offset_for_scrollbar().y, px(300.));
        assert!(
            !rendered.borrow().contains(&9),
            "doubling the list's width must not re-measure an off-screen item whose \
             own layout width did not change, but item 9 was rendered again"
        );
    }

    #[gpui::test]
    fn test_remeasure(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // Create a list with 10 items, each 100px tall. We'll keep a reference
        // to the item height so we can later change the height and assert how
        // `ListState` handles it.
        let item_height = Rc::new(Cell::new(100usize));
        let state = ListState::new(10, crate::ListAlignment::Top, px(10.));

        struct TestView {
            state: ListState,
            item_height: Rc<Cell<usize>>,
        }

        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let height = self.item_height.get();
                list(self.state.clone(), move |_, _, _| {
                    div().h(px(height as f32)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let state_clone = state.clone();
        let item_height_clone = item_height.clone();
        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state_clone,
                item_height: item_height_clone,
            })
        });

        // Simulate scrolling 40px inside the element with index 2. Since the
        // original item height is 100px, this equates to 40% inside the item.
        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(40.),
        });

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 2);
        assert_eq!(offset.offset_in_item, px(40.));

        // Update the `item_height` to be 50px instead of 100px so we can assert
        // that the scroll position is proportionally preserved, that is,
        // instead of 40px from the top of item 2, it should be 20px, since the
        // item's height has been halved.
        item_height.set(50);
        state.remeasure();

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 2);
        assert_eq!(offset.offset_in_item, px(20.));
    }

    #[gpui::test]
    fn test_unchanged_frame_keeps_item_tree(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let item_height = Rc::new(Cell::new(100usize));
        let state = ListState::new(10, crate::ListAlignment::Top, px(10.));

        struct TestView {
            state: ListState,
            item_height: Rc<Cell<usize>>,
        }

        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let height = self.item_height.get();
                list(self.state.clone(), move |_, _, _| {
                    div().h(px(height as f32)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                item_height: item_height.clone(),
            })
        });
        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(40.),
        });

        let draw = |cx: &mut crate::VisualTestContext| {
            cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
                view.clone().into_any_element()
            });
        };
        let measured_sizes = |state: &ListState| {
            state
                .0
                .borrow()
                .items
                .iter()
                .map(|item| item.size())
                .collect::<Vec<_>>()
        };

        draw(cx);
        let first_sizes = measured_sizes(&state);
        let first_version = state.0.borrow().item_version.get();
        assert_eq!(first_sizes[2], Some(size(px(100.), px(100.))));

        // Nothing changed: the measured run matches the tree, so the frame
        // keeps it and records no item change.
        draw(cx);
        assert_eq!(measured_sizes(&state), first_sizes);
        assert_eq!(state.0.borrow().item_version.get(), first_version);
        assert!(state.0.borrow().measured_items_scratch.is_empty());
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 2);
        assert_eq!(offset.offset_in_item, px(40.));

        // Visible items re-render every frame, so a height change is still
        // recorded without an explicit remeasure.
        item_height.set(50);
        draw(cx);
        let second_sizes = measured_sizes(&state);
        assert_ne!(state.0.borrow().item_version.get(), first_version);
        assert_eq!(second_sizes[2], Some(size(px(100.), px(50.))));
        assert_eq!(second_sizes[3], Some(size(px(100.), px(50.))));
        assert_eq!(second_sizes[0], first_sizes[0]);
        assert!(state.0.borrow().measured_items_scratch.is_empty());
    }

    #[gpui::test]
    fn test_remeasure_item_preserves_scroll_offset(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let item_height = Rc::new(Cell::new(100usize));
        let state = ListState::new(20, crate::ListAlignment::Top, px(10.));

        struct TestView {
            state: ListState,
            item_height: Rc<Cell<usize>>,
        }

        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let height = self.item_height.get();
                list(self.state.clone(), move |index, _, _| {
                    let height = if index == 5 { height } else { 100 };
                    div().h(px(height as f32)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let state_clone = state.clone();
        let item_height_clone = item_height.clone();
        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state_clone,
                item_height: item_height_clone,
            })
        });

        state.scroll_to(gpui::ListOffset {
            item_ix: 5,
            offset_in_item: px(40.),
        });

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        item_height.set(200);
        state.remeasure_items(5..6);

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 5);
        assert_eq!(offset.offset_in_item, px(40.));
    }

    #[gpui::test]
    fn test_remeasure_then_scroll_does_not_revert_scroll_position(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(20, crate::ListAlignment::Top, px(10.));

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(100.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = {
            let state = state.clone();
            cx.update(|_, cx| cx.new(|_| TestView(state)))
        };

        state.scroll_to(gpui::ListOffset {
            item_ix: 5,
            offset_in_item: px(40.),
        });

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        state.remeasure_items(5..6);

        cx.simulate_event(ScrollEvent {
            position: point(px(50.), px(100.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(-30.))),
            ..Default::default()
        });

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 5);
        assert_eq!(offset.offset_in_item, px(70.));

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 5);
        assert_eq!(
            offset.offset_in_item,
            px(70.),
            "scrolling after a remeasure should not be reverted by the stale pending scroll"
        );
    }

    #[gpui::test]
    fn test_scroll_after_remeasure_clamps_to_shrunk_item_height(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let item_height = Rc::new(Cell::new(100usize));
        let state = ListState::new(20, crate::ListAlignment::Top, px(10.));

        struct TestView {
            state: ListState,
            item_height: Rc<Cell<usize>>,
        }

        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let height = self.item_height.get();
                list(self.state.clone(), move |index, _, _| {
                    let height = if index == 5 { height } else { 100 };
                    div().h(px(height as f32)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = {
            let state = state.clone();
            let item_height = item_height.clone();
            cx.update(|_, cx| cx.new(|_| TestView { state, item_height }))
        };

        state.scroll_to(gpui::ListOffset {
            item_ix: 5,
            offset_in_item: px(40.),
        });

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        // Item 5 shrinks from 100px to 50px and is remeasured...
        item_height.set(50);
        state.remeasure_items(5..6);

        // ...and then the user scrolls down by 30px before the next frame,
        // landing at offset 70.
        cx.simulate_event(ScrollEvent {
            position: point(px(50.), px(100.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(-30.))),
            ..Default::default()
        });

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });

        // The rebased pending scroll clamps the user's offset to the item's
        // new height instead of leaving it pointing past the end of the item.
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 5);
        assert_eq!(offset.offset_in_item, px(50.));
    }

    #[gpui::test]
    fn test_follow_tail_stays_at_bottom_as_items_grow(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 10 items, each 50px tall → 500px total content, 200px viewport.
        // With follow-tail on, the list should always show the bottom.
        let item_height = Rc::new(Cell::new(50usize));
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.));

        struct TestView {
            state: ListState,
            item_height: Rc<Cell<usize>>,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let height = self.item_height.get();
                list(self.state.clone(), move |_, _, _| {
                    div().h(px(height as f32)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let state_clone = state.clone();
        let item_height_clone = item_height.clone();
        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state_clone,
                item_height: item_height_clone,
            })
        });

        state.set_follow_mode(FollowMode::Tail);

        // First paint — items are 50px, total 500px, viewport 200px.
        // Follow-tail should anchor to the end.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        // The scroll should be at the bottom: the last visible items fill the
        // 200px viewport from the end of 500px of content (offset 300px).
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 6);
        assert_eq!(offset.offset_in_item, px(0.));
        assert!(state.is_following_tail());

        // Simulate items growing (e.g. streaming content makes each item taller).
        // 10 items × 80px = 800px total.
        item_height.set(80);
        state.remeasure();

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });

        // After growth, follow-tail should have re-anchored to the new end.
        // 800px total − 200px viewport = 600px offset → item 7 at offset 40px,
        // but follow-tail anchors to item_count (10), and layout walks back to
        // fill 200px, landing at item 7 (7 × 80 = 560, 800 − 560 = 240 > 200,
        // so item 8: 8 × 80 = 640, 800 − 640 = 160 < 200 → keeps walking →
        // item 7: offset = 800 − 200 = 600, item_ix = 600/80 = 7, remainder 40).
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 7);
        assert_eq!(offset.offset_in_item, px(40.));
        assert!(state.is_following_tail());
    }

    #[gpui::test]
    fn test_pause_following_tail_reengages_when_still_at_bottom(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 10 items × 50px = 500px total, 200px viewport.
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.));

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| cx.new(|_| TestView(state.clone())));
        state.set_follow_mode(FollowMode::Tail);

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert!(state.is_following_tail());

        // Pausing while the view is still at the bottom (e.g. a no-op zoom)
        // must not strand follow-tail: the next layout has to re-engage so the
        // invariant "at the bottom + new content => visible" is preserved.
        state.pause_following_tail();
        assert!(!state.is_following_tail());

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });
        assert!(
            state.is_following_tail(),
            "pausing while at the bottom must re-engage follow-tail on the next layout"
        );
    }

    #[gpui::test]
    fn test_pause_following_tail_freezes_off_bottom(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 10 items, 200px viewport. Item height is adjustable to simulate a
        // diagram block growing/shrinking on zoom.
        let item_height = Rc::new(Cell::new(50usize));
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.));

        struct TestView {
            state: ListState,
            item_height: Rc<Cell<usize>>,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let height = self.item_height.get();
                list(self.state.clone(), move |_, _, _| {
                    div().h(px(height as f32)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                item_height: item_height.clone(),
            })
        });
        state.set_follow_mode(FollowMode::Tail);

        // At the bottom: 500px content, 200px viewport → top at item 6.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert_eq!(state.logical_scroll_top().item_ix, 6);
        assert!(state.is_following_tail());

        // Pause, then grow items (a zoom-in that pushes content below the fold).
        // The frozen top must stay put rather than snapping to the new end, and
        // following stays paused since we're no longer at the bottom.
        state.pause_following_tail();
        item_height.set(80);
        state.remeasure();
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 6);
        assert_eq!(offset.offset_in_item, px(0.));
        assert!(
            !state.is_following_tail(),
            "a paused list must not re-engage while the frozen top is off the bottom"
        );

        // Shrink back (zoom-out) so the frozen top once again reaches the
        // bottom: follow-tail must re-engage on its own.
        item_height.set(50);
        state.remeasure();
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });
        assert!(
            state.is_following_tail(),
            "returning to the bottom must restore follow-tail"
        );
    }

    #[gpui::test]
    fn scroll_bounce_preserves_list_tail_follow_and_position(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        cx.update(|window, cx| {
            window.activate_window();
            cx.set_global(crate::ScrollEdgeBounce(true));
        });
        cx.run_until_parked();
        // The overdraw measures every row above the tail, so the list knows how
        // far it scrolls.
        let state = ListState::new(10, crate::ListAlignment::Top, px(300.));
        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| div().h(px(50.)).w_full().into_any())
                    .w_full().h_full()
            }
        }
        state.set_follow_mode(FollowMode::Tail);
        let view = cx.new(|_| TestView(state.clone()));
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| view.clone().into_any_element());
        let offset = state.scroll_px_offset_for_scrollbar();
        cx.simulate_event(ScrollEvent {
            position: point(px(50.), px(100.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(-100.))),
            ..Default::default()
        });
        assert_eq!(state.scroll_px_offset_for_scrollbar(), offset);
        assert!(state.is_following_tail());
        cx.update(|window, cx| {
            assert!(state.0.borrow().scroll_bounce.displacement_at(offset.y, px(300.), window, cx).is_some_and(|displacement| displacement < px(0.)));
        });
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| view.into_any_element());
        assert_eq!(state.scroll_px_offset_for_scrollbar(), offset);
        assert!(state.is_following_tail());
    }

    #[gpui::test]
    fn test_follow_tail_disengages_on_user_scroll(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 10 items × 50px = 500px total, 200px viewport.
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.));

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        state.set_follow_mode(FollowMode::Tail);

        // Paint with follow-tail — scroll anchored to the bottom.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, cx| {
            cx.new(|_| TestView(state.clone())).into_any_element()
        });
        assert!(state.is_following_tail());

        // Simulate the user scrolling up.
        // This should disengage follow-tail.
        cx.simulate_event(ScrollEvent {
            position: point(px(50.), px(100.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(100.))),
            ..Default::default()
        });

        assert!(
            !state.is_following_tail(),
            "follow-tail should disengage when the user scrolls toward the start"
        );
    }

    #[gpui::test]
    fn test_follow_tail_disengages_on_scrollbar_reposition(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 10 items × 50px = 500px total, 200px viewport.
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| cx.new(|_| TestView(state.clone())));

        state.set_follow_mode(FollowMode::Tail);

        // Paint with follow-tail — scroll anchored to the bottom.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert!(state.is_following_tail());

        // Simulate the scrollbar moving the viewport to the middle.
        state.set_offset_from_scrollbar(point(px(0.), px(-150.)));

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 3);
        assert_eq!(offset.offset_in_item, px(0.));
        assert!(
            !state.is_following_tail(),
            "follow-tail should disengage when the scrollbar manually repositions the list"
        );

        // A subsequent draw should preserve the user's manual position instead
        // of snapping back to the end.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 3);
        assert_eq!(offset.offset_in_item, px(0.));
    }

    #[gpui::test]
    fn test_scrollbar_drag_with_growing_content(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let last_item_height = Rc::new(Cell::new(50usize));
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();

        struct TestView {
            state: ListState,
            last_item_height: Rc<Cell<usize>>,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let last_item_height = self.last_item_height.clone();
                list(self.state.clone(), move |index, _, _| {
                    let height = if index == 9 {
                        last_item_height.get()
                    } else {
                        50
                    };
                    div().h(px(height as f32)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                last_item_height: last_item_height.clone(),
            })
        });

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        state.scrollbar_drag_started();

        state.set_offset_from_scrollbar(point(px(0.), px(-150.)));
        let scrollbar_offset_before_growth = state.scroll_px_offset_for_scrollbar();

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 3);
        assert_eq!(offset.offset_in_item, px(0.));

        last_item_height.set(550);
        state.remeasure_items(9..10);
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        assert_eq!(state.max_offset_for_scrollbar().y, px(300.));
        assert_eq!(
            state.scroll_px_offset_for_scrollbar(),
            scrollbar_offset_before_growth
        );

        state.set_offset_from_scrollbar(point(px(0.), px(-150.)));
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 3);
        assert_eq!(offset.offset_in_item, px(0.));
    }

    #[gpui::test]
    fn test_set_follow_tail_snaps_to_bottom(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 10 items × 50px = 500px total, 200px viewport.
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.));

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| cx.new(|_| TestView(state.clone())));

        // Scroll to the middle of the list (item 3).
        state.scroll_to(gpui::ListOffset {
            item_ix: 3,
            offset_in_item: px(0.),
        });

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 3);
        assert_eq!(offset.offset_in_item, px(0.));
        assert!(!state.is_following_tail());

        // Enable follow-tail — this should immediately snap the scroll anchor
        // to the end, like the user just sent a prompt.
        state.set_follow_mode(FollowMode::Tail);

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });

        // After paint, scroll should be at the bottom.
        // 500px total − 200px viewport = 300px offset → item 6, offset 0.
        let offset = state.logical_scroll_top();
        assert_eq!(offset.item_ix, 6);
        assert_eq!(offset.offset_in_item, px(0.));
        assert!(state.is_following_tail());
    }

    #[gpui::test]
    fn test_bottom_aligned_scrollbar_offset_at_end(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        const ITEMS: usize = 10;
        const ITEM_SIZE: f32 = 50.0;

        let state = ListState::new(
            ITEMS,
            crate::ListAlignment::Bottom,
            px(ITEMS as f32 * ITEM_SIZE),
        );

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(ITEM_SIZE)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| TestView(state.clone())).into_any_element()
        });

        // Bottom-aligned lists start pinned to the end: logical_scroll_top returns
        // item_ix == item_count, meaning no explicit scroll position has been set.
        assert_eq!(state.logical_scroll_top().item_ix, ITEMS);

        let max_offset = state.max_offset_for_scrollbar();
        let scroll_offset = state.scroll_px_offset_for_scrollbar();

        assert_eq!(
            -scroll_offset.y, max_offset.y,
            "scrollbar offset ({}) should equal max offset ({}) when list is pinned to bottom",
            -scroll_offset.y, max_offset.y,
        );
    }

    /// When the user scrolls away from the bottom during follow_tail,
    /// follow_tail suspends. If they scroll back to the bottom, the
    /// next paint should re-engage follow_tail using fresh measurements.
    #[gpui::test]
    fn test_follow_tail_reengages_when_scrolled_back_to_bottom(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 10 items × 50px = 500px total, 200px viewport.
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.));

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| cx.new(|_| TestView(state.clone())));

        state.set_follow_mode(FollowMode::Tail);

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert!(state.is_following_tail());

        // Scroll up — follow_tail should suspend (not fully disengage).
        cx.simulate_event(ScrollEvent {
            position: point(px(50.), px(100.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(50.))),
            ..Default::default()
        });
        assert!(!state.is_following_tail());

        // Scroll back down to the bottom.
        cx.simulate_event(ScrollEvent {
            position: point(px(50.), px(100.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(-10000.))),
            ..Default::default()
        });

        // After a paint, follow_tail should re-engage because the
        // layout confirmed we're at the true bottom.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert!(
            state.is_following_tail(),
            "follow_tail should re-engage after scrolling back to the bottom"
        );
    }

    /// When an item is spliced to unmeasured (0px) while follow_tail
    /// is suspended, the re-engagement check should still work correctly
    #[gpui::test]
    fn test_follow_tail_reengagement_not_fooled_by_unmeasured_items(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 20 items × 50px = 1000px total, 200px viewport, 1000px
        // overdraw so all items get measured during the follow_tail
        // paint (matching realistic production settings).
        let state = ListState::new(20, crate::ListAlignment::Top, px(1000.));

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| cx.new(|_| TestView(state.clone())));

        state.set_follow_mode(FollowMode::Tail);

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert!(state.is_following_tail());

        // Scroll up a meaningful amount — suspends follow_tail.
        // 20 items × 50px = 1000px. viewport 200px. scroll_max = 800px.
        // Scrolling up 200px puts us at 600px, clearly not at bottom.
        cx.simulate_event(ScrollEvent {
            position: point(px(50.), px(100.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(200.))),
            ..Default::default()
        });
        assert!(!state.is_following_tail());

        // Invalidate the last item (simulates EntryUpdated calling
        // remeasure_items). This makes items.summary().height
        // temporarily wrong (0px for the invalidated item).
        state.remeasure_items(19..20);

        // Paint — layout re-measures the invalidated item with its true
        // height. The re-engagement check uses these fresh measurements.
        // Since we scrolled 200px up from the 800px max, we're at
        // ~600px — NOT at the bottom, so follow_tail should NOT
        // re-engage.
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert!(
            !state.is_following_tail(),
            "follow_tail should not falsely re-engage due to an unmeasured item \
             reducing items.summary().height"
        );
    }

    #[gpui::test]
    fn test_follow_tail_reengages_after_scrollbar_disengagement(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // 10 items × 50px = 500px total, 200px viewport, scroll_max = 300px.
        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| cx.new(|_| TestView(state.clone())));

        state.set_follow_mode(FollowMode::Tail);
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert!(state.is_following_tail());

        // Drag the scrollbar up to the middle — follow_tail should suspend.
        state.set_offset_from_scrollbar(point(px(0.), px(-150.)));
        assert!(!state.is_following_tail());

        // Drag the scrollbar back to the bottom — follow_tail should re-engage
        // on the next paint.
        state.set_offset_from_scrollbar(point(px(0.), px(-300.)));
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });
        assert!(
            state.is_following_tail(),
            "follow_tail should re-engage after scrolling back to the bottom via the scrollbar"
        );
    }

    #[gpui::test]
    fn test_follow_tail_reengages_after_scrollbar_drag_to_bottom_while_growing(
        cx: &mut TestAppContext,
    ) {
        let cx = cx.add_empty_window();

        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div().h(px(50.)).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        let view = cx.update(|_, cx| cx.new(|_| TestView(state.clone())));

        state.set_follow_mode(FollowMode::Tail);
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });
        assert!(state.is_following_tail());

        state.scrollbar_drag_started();

        state.splice(10..10, 10);
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.clone().into_any_element()
        });

        state.set_offset_from_scrollbar(point(px(0.), px(-300.)));
        state.scrollbar_drag_ended();

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(200.)), |_, _| {
            view.into_any_element()
        });

        assert!(
            state.is_following_tail(),
            "follow_tail should re-engage when the user drags the scrollbar to \
             the bottom of its track, even when content has grown during the drag \
             (so frozen_bottom < live_bottom)"
        );
    }

    #[gpui::test]
    fn test_horizontal_padding_insets_items(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();
        let item_bounds = Rc::new(RefCell::new(Vec::new()));

        struct TestView {
            state: ListState,
            item_bounds: Rc<RefCell<Vec<Bounds<Pixels>>>>,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let item_bounds = self.item_bounds.clone();
                list(self.state.clone(), move |_, _, _| {
                    let item_bounds = item_bounds.clone();
                    canvas(
                        move |bounds, _, _| item_bounds.borrow_mut().push(bounds),
                        |_, _, _, _| {},
                    )
                    .w_full()
                    .aspect_ratio(2.)
                    .into_any()
                })
                .pl(px(10.))
                .pr(px(30.))
                .w_full()
                .h_full()
            }
        }

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                item_bounds: item_bounds.clone(),
            })
            .into_any_element()
        });

        for bounds in item_bounds.borrow().iter() {
            assert_eq!(bounds.origin.x, px(10.));
            assert_eq!(bounds.size.width, px(60.));
        }
        // Each item is 60px wide, so 30px tall: 300px in total.
        assert_eq!(state.max_offset_for_scrollbar().y, px(200.));
    }

    #[gpui::test]
    fn test_inferred_width_preserves_proportional_anchor(cx: &mut TestAppContext) {
        struct WrappingList(ListState);
        impl crate::Render for WrappingList {
            fn render(&mut self, _: &mut Window, _: &mut crate::Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |_, _, _| {
                    div()
                        .flex()
                        .flex_wrap()
                        .child(div().size(px(100.)))
                        .child(div().size(px(100.)))
                        .into_any()
                })
                .with_sizing_behavior(ListSizingBehavior::Infer)
                .size_full()
            }
        }

        let cx = cx.add_empty_window();
        let state = ListState::new(10, crate::ListAlignment::Top, px(100.));
        let draw = |width, cx: &mut VisualTestContext| {
            cx.draw(point(px(0.), px(0.)), size(px(width), px(200.)), |_, cx| {
                cx.new(|_| WrappingList(state.clone())).into_any_element()
            });
        };
        draw(200., cx);
        assert_eq!(state.bounds_for_item(0).map(|bounds| bounds.size.height), Some(px(100.)));
        state.scroll_to(list_offset(0, 50.));
        state.remeasure();
        draw(100., cx);
        assert_eq!(state.bounds_for_item(0).map(|bounds| bounds.size.height), Some(px(200.)));
        assert_eq!(state.logical_scroll_top(), list_offset(0, 100.));
    }

    #[gpui::test]
    fn test_inferred_width_includes_horizontal_padding(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(2, crate::ListAlignment::Top, px(10.));
        let full_width_item_bounds = Rc::new(RefCell::new(None));

        struct TestView {
            state: ListState,
            full_width_item_bounds: Rc<RefCell<Option<Bounds<Pixels>>>>,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let full_width_item_bounds = self.full_width_item_bounds.clone();
                div().flex().size_full().child(
                    list(self.state.clone(), move |ix, _, _| {
                        if ix == 0 {
                            div().w(px(50.)).h(px(20.)).into_any()
                        } else {
                            let full_width_item_bounds = full_width_item_bounds.clone();
                            canvas(
                                move |bounds, _, _| {
                                    *full_width_item_bounds.borrow_mut() = Some(bounds)
                                },
                                |_, _, _, _| {},
                            )
                            .h(px(20.))
                            .w_full()
                            .into_any()
                        }
                    })
                    .with_sizing_behavior(ListSizingBehavior::Infer)
                    .pl(px(10.))
                    .pr(px(30.))
                    .h_full(),
                )
            }
        }

        cx.draw(point(px(0.), px(0.)), size(px(200.), px(100.)), |_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                full_width_item_bounds: full_width_item_bounds.clone(),
            })
            .into_any_element()
        });

        let bounds = full_width_item_bounds
            .borrow()
            .expect("item 1 was not painted");
        assert_eq!(bounds.origin.x, px(10.));
        assert_eq!(bounds.size.width, px(50.));
    }

    #[gpui::test]
    fn test_autoscroll_above_item_top_with_horizontal_padding(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(5, crate::ListAlignment::Top, px(0.));
        state.scroll_to(gpui::ListOffset {
            item_ix: 2,
            offset_in_item: px(0.),
        });

        struct TestView(ListState);
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.0.clone(), |ix, _, _| {
                    if ix == 2 {
                        canvas(
                            |bounds, window, _| {
                                window.request_autoscroll(Bounds::from_corners(
                                    point(bounds.left(), bounds.top() - px(30.)),
                                    point(bounds.right(), bounds.top() + px(5.)),
                                ));
                            },
                            |_, _, _, _| {},
                        )
                        .w_full()
                        .aspect_ratio(2.)
                        .into_any()
                    } else {
                        div().w_full().aspect_ratio(2.).into_any()
                    }
                })
                .pl(px(10.))
                .pr(px(30.))
                .w_full()
                .h_full()
            }
        }

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(60.)), |_, cx| {
            cx.new(|_| TestView(state.clone())).into_any_element()
        });

        // Items are 60px wide, so 30px tall: 30px above item 2 is the top of item 1.
        let scroll_top = state.logical_scroll_top();
        assert_eq!(scroll_top.item_ix, 1);
        assert_eq!(scroll_top.offset_in_item, px(0.));
    }

    #[gpui::test]
    fn test_horizontal_padding_change_remeasures_items(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();

        struct TestView {
            state: ListState,
            padding_right: Pixels,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                list(self.state.clone(), |_, _, _| {
                    div().w_full().aspect_ratio(2.).into_any()
                })
                .pl(px(10.))
                .pr(self.padding_right)
                .w_full()
                .h_full()
            }
        }

        // The list width stays at 100px while the padding shrinks, so items go
        // from 60px wide (30px tall) to 80px wide (40px tall).
        for (padding_right, expected_max_offset) in [(px(30.), px(200.)), (px(10.), px(300.))] {
            cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
                cx.new(|_| TestView {
                    state: state.clone(),
                    padding_right,
                })
                .into_any_element()
            });
            assert_eq!(state.max_offset_for_scrollbar().y, expected_max_offset);
        }
    }

    #[gpui::test]
    fn test_border_and_padding_inset_items(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(10, crate::ListAlignment::Top, px(0.)).measure_all();
        let item_bounds = Rc::new(RefCell::new(Vec::new()));

        struct TestView {
            state: ListState,
            item_bounds: Rc<RefCell<Vec<Bounds<Pixels>>>>,
        }
        impl Render for TestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let item_bounds = self.item_bounds.clone();
                list(self.state.clone(), move |_, _, _| {
                    let item_bounds = item_bounds.clone();
                    canvas(
                        move |bounds, _, _| item_bounds.borrow_mut().push(bounds),
                        |_, _, _, _| {},
                    )
                    .w_full()
                    .aspect_ratio(2.)
                    .into_any()
                })
                .border_l_4()
                .pl(px(6.))
                .border_r_8()
                .pr(px(22.))
                .w_full()
                .h_full()
            }
        }

        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| TestView {
                state: state.clone(),
                item_bounds: item_bounds.clone(),
            })
            .into_any_element()
        });

        let painted_bounds = item_bounds.borrow();
        assert!(!painted_bounds.is_empty());
        for bounds in painted_bounds.iter() {
            assert_eq!(bounds.origin.x, px(10.));
            assert_eq!(bounds.size.width, px(60.));
        }
        assert_eq!(state.max_offset_for_scrollbar().y, px(200.));

        let reported_bounds = state.bounds_for_item(0).expect("item 0 should be measured");
        assert_eq!(reported_bounds.origin.x, px(10.));
        assert_eq!(reported_bounds.size.width, px(60.));
    }

    fn draw_variable_list(
        state: &ListState,
        cx: &mut VisualTestContext,
    ) -> Vec<(usize, Pixels, Pixels)> {
        draw_painted_list(state, [0.; 2], |ix| 20. + (ix % 5) as f32 * 10., cx)
    }

    #[gpui::test]
    fn provisional_row_is_remeasured_when_ready(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let state = ListState::new(2, ListAlignment::Top, px(0.));
        let ready = Rc::new(std::cell::Cell::new(false));
        state.set_item_measurement_readiness({
            let ready = ready.clone();
            move |index, _| index != 0 || ready.get()
        });
        draw_list(&state, 100., |_| div().h(px(18.)).into_any(), cx);
        assert_eq!(state.item_height(0), Some(ListItemHeight::Hint(px(18.))));
        assert_eq!(state.item_height(1), Some(ListItemHeight::Measured(px(18.))));
        ready.set(true);
        draw_list(&state, 100., |_| div().h(px(25.)).into_any(), cx);
        assert_eq!(state.item_height(0), Some(ListItemHeight::Measured(px(25.))));
    }

    #[gpui::test]
    fn test_scroll_to_reveal_unmeasured_item(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let state = ListState::new(100, crate::ListAlignment::Top, px(0.));
        draw_variable_list(&state, cx);
        for ix in [60, 99] {
            assert!(state.bounds_for_item(ix).is_none());
            state.scroll_to_reveal_item(ix);
            let painted = draw_variable_list(&state, cx);
            assert!(
                painted.iter().any(|&(index, top, bottom)| {
                    index == ix && top >= px(0.) && bottom <= px(100.)
                }),
                "expected item {ix} fully visible, painted {painted:?}"
            );
        }
    }

    #[gpui::test]
    fn test_scroll_to_reveal_item_after_far_jump_keeps_minimal_scroll(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        // Use overdraw so items immediately below the viewport are measured,
        // while items above a far jump stay unmeasured.
        let state = ListState::new(100, crate::ListAlignment::Top, px(100.));
        draw_variable_list(&state, cx);
        state.scroll_to_reveal_item(60);
        draw_variable_list(&state, cx);

        // The draw measures item 64 in overdraw while leaving an earlier
        // item with no known height.
        assert!(
            state
                .0
                .borrow()
                .items
                .iter()
                .nth(30)
                .unwrap()
                .size_hint()
                .is_none()
        );
        for (ix, top) in [(64, 40.), (65, 80.)] {
            assert!(state.bounds_for_item(ix).is_some());
            state.scroll_to_reveal_item(ix);
            let painted = draw_variable_list(&state, cx);
            assert_eq!(painted.last().copied(), Some((ix, px(top), px(100.))));
        }
    }

    #[gpui::test]
    fn test_scroll_to_reveal_already_visible_item_keeps_scroll_offset(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let state = ListState::new(10, crate::ListAlignment::Top, px(0.));
        let draw = |cx: &mut VisualTestContext| {
            draw_list(&state, 55., |_| div().h(px(20.)).w_full().into_any(), cx);
        };

        draw(cx);
        state.scroll_to(list_offset(0, 10.));
        draw(cx);
        assert_eq!(state.logical_scroll_top(), list_offset(0, 10.));

        // Row 2 occupies [40, 60) inside the [10, 65) viewport, so revealing it
        // must not scroll up to goal_top = 5.
        state.scroll_to_reveal_item(2);
        draw(cx);
        assert_eq!(state.logical_scroll_top(), list_offset(0, 10.));

        // Row 3 occupies [60, 80) and extends past the viewport bottom, so
        // revealing it scrolls down minimally to 25px (row 1 + 5px).
        state.scroll_to_reveal_item(3);
        draw(cx);
        assert_eq!(state.logical_scroll_top(), list_offset(1, 5.));
    }

    #[gpui::test]
    fn test_reveal_with_vertical_padding(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        for (padding, top) in [([20., 0.], 10.), ([20., 20.], 0.)] {
            let state = ListState::new(100, crate::ListAlignment::Top, px(0.));
            let draw = |cx: &mut VisualTestContext| draw_painted_list(&state, padding, |_| 90., cx);
            for measured in [false, true] {
                state.scroll_to(list_offset(0, 0.));
                draw(cx);
                assert_eq!(state.bounds_for_item(60).is_some(), measured);
                for _ in 0..2 {
                    state.scroll_to_reveal_item(60);
                    assert_eq!(draw(cx)[0], (60, px(top), px(top + 90.)));
                }
            }
        }
    }

    #[gpui::test]
    fn test_reveal_next_row_without_overdraw(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let state = ListState::new(100, crate::ListAlignment::Top, px(0.));
        let draw = |cx: &mut VisualTestContext| draw_painted_list(&state, [0.; 2], |_| 20., cx);
        draw(cx);
        state.scroll_to_reveal_item(60);
        assert_eq!(draw(cx)[0].0, 60);
        for ix in [65, 66] {
            state.scroll_to_reveal_item(ix);
            if ix == 66 {
                state.scroll_to_reveal_item(ix);
            }
            let painted = draw(cx);
            assert_eq!(painted[0].0, ix - 4);
            assert_eq!(painted.last().copied(), Some((ix, px(80.), px(100.))));
        }
    }

    #[gpui::test]
    fn test_reveal_pauses_tail_following(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let state = ListState::new(100, crate::ListAlignment::Top, px(0.));
        let draw = |cx: &mut VisualTestContext| {
            draw_list(&state, 100., |_| div().h(px(20.)).w_full().into_any(), cx);
        };
        state.set_follow_mode(FollowMode::Tail);
        draw(cx);
        state.scroll_to_reveal_item(20);
        draw(cx);
        assert_eq!(state.logical_scroll_top(), list_offset(20, 0.));
        assert!(!state.is_following_tail());
        state.scroll_to_reveal_item(99);
        draw(cx);
        assert!(state.is_following_tail());

        state.reset(100);
        state.scroll_to_reveal_item(20);
        draw(cx);
        assert!(!state.is_following_tail());
        draw(cx);
        assert_eq!(state.logical_scroll_top(), list_offset(20, 0.));
    }

    fn draw_painted_list(
        state: &ListState,
        padding: [f32; 2],
        height: fn(usize) -> f32,
        cx: &mut VisualTestContext,
    ) -> Vec<(usize, Pixels, Pixels)> {
        let painted = Rc::new(RefCell::new(Vec::new()));
        let items = painted.clone();
        TestView {
            state: state.clone(),
            padding,
            render_item: Rc::new(move |ix| painted_item(ix, height(ix), &items)),
        }
        .draw(100., cx);
        painted.take()
    }

    fn draw_list(
        state: &ListState,
        viewport_height: f32,
        render_item: impl Fn(usize) -> AnyElement + 'static,
        cx: &mut VisualTestContext,
    ) {
        TestView {
            state: state.clone(),
            padding: [0.; 2],
            render_item: Rc::new(render_item),
        }
        .draw(viewport_height, cx);
    }

    fn painted_item(
        index: usize,
        height: f32,
        painted: &Rc<RefCell<Vec<(usize, Pixels, Pixels)>>>,
    ) -> AnyElement {
        let painted = painted.clone();
        canvas(
            |_, _, _| {},
            move |bounds, _, _, _| {
                painted
                    .borrow_mut()
                    .push((index, bounds.top(), bounds.bottom()));
            },
        )
        .h(px(height))
        .w_full()
        .into_any()
    }


    fn list_offset(item_ix: usize, offset: f32) -> ListOffset {
        ListOffset {
            item_ix,
            offset_in_item: px(offset),
        }
    }

    struct TestView {
        state: ListState,
        padding: [f32; 2],
        render_item: Rc<dyn Fn(usize) -> AnyElement>,
    }

    impl TestView {
        fn draw(self, viewport_height: f32, cx: &mut VisualTestContext) {
            cx.draw(
                point(px(0.), px(0.)),
                size(px(100.), px(viewport_height)),
                |_, cx| cx.new(|_| self).into_any_element(),
            );
        }
    }

    impl Render for TestView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let render_item = self.render_item.clone();
            let [top, bottom] = self.padding;
            list(self.state.clone(), move |index, _, _| render_item(index))
                .pt(px(top))
                .pb(px(bottom))
                .size_full()
        }
    }

    struct ListWithItemHandler {
        state: ListState,
        on_item_scroll: Rc<dyn Fn(&mut gpui::App)>,
    }

    impl Render for ListWithItemHandler {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let on_item_scroll = Rc::clone(&self.on_item_scroll);
            list(self.state.clone(), move |_, _, _| {
                let on_item_scroll = Rc::clone(&on_item_scroll);
                div()
                    .h(px(50.))
                    .w_full()
                    .child(
                        div()
                            .size_full()
                            .block_mouse_except_scroll()
                            .on_scroll(move |_, _, cx| on_item_scroll(cx)),
                    )
                    .into_any()
            })
            .w_full()
            .h_full()
        }
    }

    /// Draws a scrollable list whose items each carry a bubble-phase wheel handler, then
    /// wheels over the first item. Returns whether the list moved.
    fn scroll_over_item_handler(
        cx: &mut TestAppContext,
        on_item_scroll: impl Fn(&mut gpui::App) + 'static,
    ) -> bool {
        let cx = cx.add_empty_window();
        let state = ListState::new(8, crate::ListAlignment::Top, px(10.));
        let view_state = state.clone();
        let on_item_scroll = Rc::new(on_item_scroll);
        cx.draw(point(px(0.), px(0.)), size(px(200.), px(100.)), |_, cx| {
            cx.new(|_| ListWithItemHandler {
                state: view_state,
                on_item_scroll,
            })
            .into_any_element()
        });
        cx.simulate_event(ScrollEvent {
            position: point(px(10.), px(10.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(-30.))),
            ..Default::default()
        });
        let top = state.logical_scroll_top();
        top.item_ix > 0 || top.offset_in_item > px(0.)
    }

    /// The list registers its wheel listener before painting items, so a nested scrollable can
    /// claim an event in the bubble phase. Without that ordering the list scrolls first and
    /// `stop_propagation` from inside an item arrives too late.
    #[gpui::test]
    fn test_item_stop_propagation_prevents_list_scroll(cx: &mut TestAppContext) {
        let observed = Rc::new(Cell::new(false));
        let scrolled = scroll_over_item_handler(cx, {
            let observed = Rc::clone(&observed);
            move |cx| {
                observed.set(true);
                cx.stop_propagation();
            }
        });

        assert!(observed.get(), "the item's handler should see the event");
        assert!(
            !scrolled,
            "an item that stops propagation must keep the list still"
        );
    }

    /// The complement: an item that observes without consuming still chains to the list.
    #[gpui::test]
    fn test_unconsumed_item_scroll_chains_to_list(cx: &mut TestAppContext) {
        let observed = Rc::new(Cell::new(false));
        let scrolled = scroll_over_item_handler(cx, {
            let observed = Rc::clone(&observed);
            move |_| observed.set(true)
        });

        assert!(observed.get(), "the item's handler should see the event");
        assert!(scrolled, "an unconsumed event must still scroll the list");
    }

    mod held_item {
        use super::*;
        use crate::{Entity, ListOffset, VisualTestContext};

        /// Twenty items whose heights the test sets, in a 100 x 400 window,
        /// counting every item the list renders. The item `growing` names
        /// grows by 10 px each time it is rendered.
        struct HeldListView {
            state: ListState,
            heights: Rc<RefCell<Vec<f32>>>,
            growing: Rc<Cell<Option<usize>>>,
            renders: Rc<Cell<usize>>,
        }

        impl Render for HeldListView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let (heights, growing, renders) =
                    (self.heights.clone(), self.growing.clone(), self.renders.clone());
                list(self.state.clone(), move |index, _, _| {
                    renders.set(renders.get() + 1);
                    let mut heights = heights.borrow_mut();
                    if growing.get() == Some(index) {
                        heights[index] += 10.;
                    }
                    div().h(px(heights[index])).w_full().into_any()
                })
                .w_full()
                .h_full()
            }
        }

        struct HeldList {
            state: ListState,
            heights: Rc<RefCell<Vec<f32>>>,
            growing: Rc<Cell<Option<usize>>>,
            renders: Rc<Cell<usize>>,
            view: Entity<HeldListView>,
        }

        impl HeldList {
            fn new(cx: &mut VisualTestContext) -> Self {
                let state = ListState::new(20, ListAlignment::Top, px(0.));
                let heights = Rc::new(RefCell::new(vec![100.; 40]));
                let growing = Rc::new(Cell::new(None));
                let renders = Rc::new(Cell::new(0));
                let view = cx.update(|_, cx| {
                    cx.new(|_| HeldListView {
                        state: state.clone(),
                        heights: heights.clone(),
                        growing: growing.clone(),
                        renders: renders.clone(),
                    })
                });
                Self {
                    state,
                    heights,
                    growing,
                    renders,
                    view,
                }
            }

            /// Draws one frame and returns how many items it rendered.
            fn draw(&self, cx: &mut VisualTestContext) -> usize {
                self.renders.set(0);
                let view = self.view.clone();
                cx.draw(point(px(0.), px(0.)), size(px(100.), px(400.)), |_, _| {
                    view.into_any_element()
                });
                self.renders.get()
            }

            fn top(&self, ix: usize) -> Option<Pixels> {
                let bounds = self.state.viewport_bounds();
                self.state.bounds_for_item(ix).map(|item| item.top() - bounds.top())
            }

            fn set_height(&self, ix: usize, height: f32) {
                self.heights.borrow_mut()[ix] = height;
                self.state.remeasure_items(ix..ix + 1);
            }

            /// Scrolled to item 2 and drawn, with item 5 held where it
            /// stands, 300 px down.
            fn holding_fifth(cx: &mut VisualTestContext) -> Self {
                let list = Self::new(cx);
                list.state.scroll_to(ListOffset {
                    item_ix: 2,
                    offset_in_item: px(0.),
                });
                list.draw(cx);
                assert_eq!(list.top(5), Some(px(300.)));
                list.state.hold_item_top(5, px(300.));
                list
            }
        }

        /// An item above the held one grows or shrinks: the frame that
        /// measures it draws the held item where it was held, by laying the
        /// items out once more from a scroll top moved by the change.
        #[gpui::test]
        fn a_held_item_stays_put_in_the_frame_an_item_above_changes(cx: &mut TestAppContext) {
            let cx = cx.add_empty_window();
            let list = HeldList::holding_fifth(cx);
            let steady = list.draw(cx);

            list.set_height(3, 250.);
            let rendered = list.draw(cx);
            assert_eq!(list.top(5), Some(px(300.)), "the held item stays put");
            let scroll_top = list.state.logical_scroll_top();
            assert_eq!((scroll_top.item_ix, scroll_top.offset_in_item), (3, px(50.)));
            assert!(rendered <= 2 * steady + 2, "one more layout: {rendered} renders against {steady}");
            assert_eq!(list.state.held_item(), Some((5, px(300.))), "the hold stays");

            list.set_height(4, 40.);
            list.draw(cx);
            assert_eq!(list.top(5), Some(px(300.)), "and stays put when one shrinks");
            assert_eq!(list.draw(cx), steady, "a frame with nothing moved lays out once");
        }

        /// The second layout of a frame does not correct again, even when an
        /// item above grew between the two: the next frame does.
        #[gpui::test]
        fn a_frame_lays_a_held_list_out_again_at_most_once(cx: &mut TestAppContext) {
            let cx = cx.add_empty_window();
            let list = HeldList::holding_fifth(cx);
            let steady = list.draw(cx);

            list.growing.set(Some(3));
            list.state.remeasure_items(3..4);
            let rendered = list.draw(cx);
            assert!(rendered <= 2 * steady + 2, "one retry at most: {rendered} renders against {steady}");
            assert_eq!(list.top(5), Some(px(310.)), "the growth in the second layout waits a frame");
            list.growing.set(None);
            list.draw(cx);
            assert_eq!(list.top(5), Some(px(300.)));
        }

        /// Where the list cannot scroll far enough, the held item moves
        /// with the change rather than the frame being laid out again.
        #[gpui::test]
        fn a_held_item_the_list_cannot_scroll_to_moves(cx: &mut TestAppContext) {
            let cx = cx.add_empty_window();
            let list = HeldList::new(cx);
            list.draw(cx);
            list.state.hold_item_top(2, px(200.));
            let steady = list.draw(cx);

            list.set_height(0, 40.);
            assert_eq!(list.draw(cx), steady + 1, "the five items now in view, laid out once");
            assert_eq!(list.top(2), Some(px(140.)));
        }

        /// Every scroll, following the tail, a reset and a splice at or
        /// above the held item end the hold; a splice below it does not.
        #[gpui::test]
        fn a_scroll_reset_or_splice_above_ends_the_hold(cx: &mut TestAppContext) {
            let cx = cx.add_empty_window();
            let list = HeldList::holding_fifth(cx);
            let ends: [(&str, &dyn Fn(&ListState)); 9] = [
                ("scroll_by", &|state| state.scroll_by(px(10.))),
                ("scroll_to", &|state| state.scroll_to(ListOffset {
                    item_ix: 1,
                    offset_in_item: px(0.),
                })),
                ("scroll_to_reveal_item", &|state| state.scroll_to_reveal_item(12)),
                ("scroll_to_end", &|state| state.scroll_to_end()),
                ("set_follow_mode", &|state| state.set_follow_mode(FollowMode::Tail)),
                ("set_offset_from_scrollbar", &|state| {
                    state.set_offset_from_scrollbar(point(px(0.), px(-120.)))
                }),
                ("reset", &|state| state.reset(20)),
                ("splice above", &|state| state.splice(1..1, 1)),
                ("splice at", &|state| state.splice(5..6, 1)),
            ];
            for (name, end) in ends {
                list.state.set_follow_mode(FollowMode::Normal);
                list.state.scroll_to(ListOffset {
                    item_ix: 2,
                    offset_in_item: px(0.),
                });
                list.draw(cx);
                list.state.hold_item_top(5, px(300.));
                end(&list.state);
                assert_eq!(list.state.held_item(), None, "{name} ends the hold");
            }

            list.state.hold_item_top(5, px(300.));
            list.state.splice(20..20, 1);
            list.heights.borrow_mut().push(100.);
            assert_eq!(list.state.held_item(), Some((5, px(300.))), "an item appended below keeps it");

            list.draw(cx);
            cx.simulate_event(ScrollEvent {
                position: point(px(50.), px(100.)),
                delta: ScrollDelta::Pixels(point(px(0.), px(-30.))),
                ..Default::default()
            });
            assert_eq!(list.state.held_item(), None, "the wheel ends the hold");
        }
    }
}
