//! Frames laid out with layout nodes kept from earlier frames must be the
//! frames laid out from scratch.
//!
//! The oracle drives two windows holding the same view through the same
//! random history of changes. One keeps its layout nodes across frames; the
//! other has layout keys turned off, so every node is made afresh and dropped
//! at the end of each frame, as before nodes were kept. Every frame, the two
//! must paint the same primitives in the same places and leave the same
//! hitboxes.

use crate::{
    AnyElement, App, AvailableSpace, Bounds, Context, DevicePixels, Element, ElementId, Font,
    FontId, FontMetrics, FontRun, FrameWorkStats, GlobalElementId, GlyphId, Hsla,
    InspectorElementId, IntoElement, LayoutId, LineLayout, ListAlignment, ListOffset, ListState,
    NoopTextSystem, Pixels, PlatformTextSystem, Render, RenderGlyphParams, Result, SharedString,
    Size, Style, StyleRefinement, TestAppContext, TestDispatcher, TextRenderingMode,
    UniformListScrollHandle, Window, WindowHandle, div, hsla, list, point, prelude::*, px, size,
    uniform_list,
};
use rand::{Rng as _, SeedableRng as _, rngs::StdRng};
use std::{borrow::Cow, cell::RefCell, rc::Rc, sync::Arc};

const WORDS: [&str; 12] = [
    "a",
    "grid",
    "cell",
    "ticking",
    "value",
    "with a longer label",
    "42",
    "17",
    "lorem ipsum dolor",
    "x",
    "a label long enough to be cut short",
    "sit amet",
];

const PALETTE: [Hsla; 5] = [
    hsla(0.0, 0.0, 0.1, 1.0),
    hsla(0.6, 0.7, 0.5, 1.0),
    hsla(0.3, 0.6, 0.4, 1.0),
    hsla(0.0, 0.8, 0.6, 1.0),
    hsla(0.1, 0.9, 0.5, 0.5),
];

const CELLS: usize = 16;
const ROW_HEIGHT: f32 = 20.;
const INITIAL_ROWS: u64 = 30;
const SEGMENT_HEIGHT: f32 = 18.;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CellState {
    word: usize,
    color: usize,
    width: f32,
    background: bool,
    underline: bool,
    truncate: bool,
    hidden: bool,
}

#[derive(Clone, Copy, Debug)]
enum CellFlag {
    Background,
    Underline,
    Truncate,
    Hidden,
}

#[derive(Clone, Copy, Debug)]
enum RowIdentity {
    Position,
    Id,
    Wrapped,
}

#[derive(Clone, Debug)]
enum Change {
    Word { cell: usize, word: usize },
    Color { cell: usize, color: usize },
    Width { cell: usize, width: f32 },
    Toggle { cell: usize, flag: CellFlag },
    Paragraph { words: usize, width: f32 },
    InsertRow { at: usize },
    RemoveRow { at: usize },
    Scroll { top: f32 },
    InsertChip { at: usize },
    RemoveChip { at: usize },
    RotateChips { by: usize },
    RowIdentity(RowIdentity),
    Direction,
    Segment { at: usize, word: usize },
    SegmentCount { count: usize },
    SegmentWidth { width: f32 },
    SegmentKeying,
    Tint,
    Select { row: usize },
    Resize { width: f32, height: f32 },
    ResizeHeight { height: f32 },
    ScaleFactor { scale: f32 },
    RemSize { rem: f32 },
    TextSize { size: Option<f32> },
    LineHeight { height: Option<f32> },
    Column { max_width: Option<f32>, items_start: bool },
    ColumnWords { first: usize, second: usize },
    Highlight { start: usize, len: usize, color: usize },
    LineClamp { lines: Option<usize> },
    WhiteSpace,
    Baseline,
    Redraw,
}

impl Change {
    fn random(rng: &mut StdRng) -> Self {
        let cell = rng.random_range(0..CELLS);
        match rng.random_range(0..125) {
            0..16 => Change::Word {
                cell,
                word: rng.random_range(0..WORDS.len()),
            },
            16..22 => Change::Color {
                cell,
                color: rng.random_range(0..PALETTE.len()),
            },
            22..28 => Change::Width {
                cell,
                width: rng.random_range(20.0..220.0),
            },
            28..37 => Change::Toggle {
                cell,
                flag: [
                    CellFlag::Background,
                    CellFlag::Underline,
                    CellFlag::Truncate,
                    CellFlag::Hidden,
                ][rng.random_range(0..4)],
            },
            37..43 => Change::Paragraph {
                words: rng.random_range(0..40),
                width: rng.random_range(60.0..400.0),
            },
            43..49 => Change::InsertRow {
                at: rng.random_range(0..64),
            },
            49..54 => Change::RemoveRow {
                at: rng.random_range(0..64),
            },
            54..62 => Change::Scroll {
                top: rng.random_range(0.0..400.0),
            },
            62..64 => Change::InsertChip {
                at: rng.random_range(0..16),
            },
            64..66 => Change::RemoveChip {
                at: rng.random_range(0..16),
            },
            66..67 => Change::RotateChips {
                by: rng.random_range(1..4),
            },
            67..70 => Change::RowIdentity(
                [RowIdentity::Position, RowIdentity::Id, RowIdentity::Wrapped]
                    [rng.random_range(0..3)],
            ),
            70..72 => Change::Direction,
            72..78 => Change::Segment {
                at: rng.random_range(0..8),
                word: rng.random_range(0..WORDS.len()),
            },
            78..80 => Change::SegmentCount {
                count: rng.random_range(0..8),
            },
            80..82 => Change::SegmentWidth {
                width: rng.random_range(40.0..300.0),
            },
            82..83 => Change::SegmentKeying,
            83..85 => Change::Tint,
            85..87 => Change::Select {
                row: rng.random_range(0..64),
            },
            87..90 => Change::Resize {
                width: rng.random_range(300.0..1000.0),
                height: rng.random_range(240.0..800.0),
            },
            100..103 => Change::ResizeHeight {
                height: rng.random_range(240.0..800.0),
            },
            103..104 => Change::ScaleFactor {
                scale: [1.0, 1.5, 2.0][rng.random_range(0..3)],
            },
            104..105 => Change::RemSize {
                rem: [14.0, 16.0, 18.0][rng.random_range(0..3)],
            },
            105..107 => Change::TextSize {
                size: [None, Some(12.0), Some(20.0)][rng.random_range(0..3)],
            },
            107..109 => Change::LineHeight {
                height: [None, Some(14.0), Some(26.0)][rng.random_range(0..3)],
            },
            109..113 => Change::Column {
                max_width: [None, Some(75.0), Some(123.0), Some(260.0)][rng.random_range(0..4)],
                items_start: rng.random_bool(0.5),
            },
            113..115 => Change::ColumnWords {
                first: rng.random_range(0..8),
                second: rng.random_range(0..8),
            },
            115..119 => Change::Highlight {
                start: rng.random_range(0..40),
                len: rng.random_range(0..30),
                color: rng.random_range(0..PALETTE.len()),
            },
            119..121 => Change::LineClamp {
                lines: [None, Some(1), Some(2)][rng.random_range(0..3)],
            },
            121..123 => Change::WhiteSpace,
            123..124 => Change::Baseline,
            _ => Change::Redraw,
        }
    }
}

/// A small application: plain cells, wrapping paragraphs, a row of chips,
/// a cached child view, an element laying segments out as roots of their
/// own in its prepaint, and the same rows in a uniform list and a list.
struct OracleView {
    cells: Vec<CellState>,
    paragraph_words: usize,
    paragraph_width: Pixels,
    rows: Vec<u64>,
    chips: Vec<u64>,
    next_row: u64,
    row_identity: RowIdentity,
    scroll_top: Pixels,
    column: bool,
    segments: Vec<usize>,
    segment_width: Pixels,
    /// Whether the segments' extent is measured with a key.
    keyed_segments: bool,
    tint: usize,
    /// The row that asks the list to scroll it into view when it is shown.
    selected: Option<u64>,
    badge: crate::Entity<Badge>,
    uniform_scroll: UniformListScrollHandle,
    list_state: ListState,
    text_size: Option<f32>,
    line_height: Option<f32>,
    column_max_width: Option<f32>,
    column_items_start: bool,
    column_words: (usize, usize),
    highlight: (usize, usize, usize),
    line_clamp: Option<usize>,
    nowrap: bool,
    baseline: bool,
}

impl OracleView {
    fn new(cx: &mut Context<Self>) -> Self {
        Self {
            cells: (0..CELLS)
                .map(|ix| CellState {
                    word: ix % WORDS.len(),
                    color: ix % PALETTE.len(),
                    width: 40. + (ix % 5) as f32 * 30.,
                    background: ix.is_multiple_of(3),
                    truncate: ix.is_multiple_of(4),
                    ..CellState::default()
                })
                .collect(),
            paragraph_words: 12,
            paragraph_width: px(180.),
            rows: (0..INITIAL_ROWS).collect(),
            chips: (INITIAL_ROWS..INITIAL_ROWS + 6).collect(),
            next_row: INITIAL_ROWS + 6,
            row_identity: RowIdentity::Position,
            scroll_top: px(0.),
            column: false,
            segments: vec![0, 5, 8],
            segment_width: px(160.),
            keyed_segments: true,
            tint: 0,
            selected: None,
            badge: cx.new(|_| Badge { count: 0 }),
            uniform_scroll: UniformListScrollHandle::new(),
            list_state: ListState::new(INITIAL_ROWS as usize, ListAlignment::Top, px(40.)),
            text_size: None,
            line_height: None,
            column_max_width: Some(75.),
            column_items_start: true,
            column_words: (3, 5),
            highlight: (4, 9, 1),
            line_clamp: None,
            nowrap: false,
            baseline: true,
        }
    }

    fn apply(&mut self, change: &Change, window: &mut Window, cx: &mut Context<Self>) {
        match *change {
            Change::Word { cell, word } => self.cells[cell].word = word,
            Change::Color { cell, color } => self.cells[cell].color = color,
            Change::Width { cell, width } => self.cells[cell].width = width,
            Change::Toggle { cell, flag } => {
                let cell = &mut self.cells[cell];
                let value = match flag {
                    CellFlag::Background => &mut cell.background,
                    CellFlag::Underline => &mut cell.underline,
                    CellFlag::Truncate => &mut cell.truncate,
                    CellFlag::Hidden => &mut cell.hidden,
                };
                *value = !*value;
            }
            Change::Paragraph { words, width } => {
                self.paragraph_words = words;
                self.paragraph_width = px(width);
            }
            Change::InsertRow { at } => {
                let at = at % (self.rows.len() + 1);
                self.rows.insert(at, self.next_row);
                self.next_row += 1;
                self.list_state.splice(at..at, 1);
            }
            Change::RemoveRow { at } => {
                if self.rows.is_empty() {
                    return;
                }
                let at = at % self.rows.len();
                self.rows.remove(at);
                self.list_state.splice(at..at + 1, 0);
            }
            Change::Scroll { top } => self.scroll_top = px(top),
            Change::InsertChip { at } => {
                let at = at % (self.chips.len() + 1);
                self.chips.insert(at, self.next_row);
                self.next_row += 1;
            }
            Change::RemoveChip { at } => {
                if !self.chips.is_empty() {
                    let at = at % self.chips.len();
                    self.chips.remove(at);
                }
            }
            Change::RotateChips { by } => {
                if !self.chips.is_empty() {
                    let by = by % self.chips.len();
                    self.chips.rotate_left(by);
                }
            }
            Change::RowIdentity(identity) => self.row_identity = identity,
            Change::Direction => self.column = !self.column,
            Change::Segment { at, word } => {
                if !self.segments.is_empty() {
                    let at = at % self.segments.len();
                    self.segments[at] = word;
                }
            }
            Change::SegmentCount { count } => {
                self.segments.resize(count, 1);
            }
            Change::SegmentWidth { width } => self.segment_width = px(width),
            Change::SegmentKeying => self.keyed_segments = !self.keyed_segments,
            Change::Tint => {
                self.tint += 1;
                self.badge.update(cx, |badge, cx| {
                    badge.count += 1;
                    cx.notify();
                });
            }
            Change::Select { row } => {
                self.selected = (!self.rows.is_empty()).then(|| self.rows[row % self.rows.len()]);
            }
            Change::RemSize { rem } => window.set_rem_size(px(rem)),
            Change::TextSize { size } => self.text_size = size,
            Change::LineHeight { height } => self.line_height = height,
            Change::Column {
                max_width,
                items_start,
            } => {
                self.column_max_width = max_width;
                self.column_items_start = items_start;
            }
            Change::ColumnWords { first, second } => self.column_words = (first, second),
            Change::Highlight { start, len, color } => self.highlight = (start, len, color),
            Change::LineClamp { lines } => self.line_clamp = lines,
            Change::WhiteSpace => self.nowrap = !self.nowrap,
            Change::Baseline => self.baseline = !self.baseline,
            Change::Resize { .. }
            | Change::ResizeHeight { .. }
            | Change::ScaleFactor { .. }
            | Change::Redraw => return,
        }
        cx.notify();
    }
}

fn render_cell(cell: CellState, tint: usize) -> AnyElement {
    div()
        .flex()
        .flex_row()
        .w(px(cell.width))
        .h(px(18.))
        .text_color(PALETTE[(cell.color + tint + 1) % PALETTE.len()])
        .when(cell.background, |this| this.bg(PALETTE[cell.color]))
        .when(cell.underline, |this| this.underline())
        .when(cell.truncate, |this| {
            this.overflow_hidden().whitespace_nowrap().text_ellipsis()
        })
        .when(cell.hidden, |this| this.hidden())
        .child(WORDS[cell.word])
        .into_any_element()
}

/// `count` words, starting at `first`, as one string.
fn words(first: usize, count: usize) -> String {
    (first..first + count)
        .map(|ix| WORDS[ix % WORDS.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

fn render_row(row: u64, identity: RowIdentity, selected: bool) -> AnyElement {
    let word = WORDS[(row as usize * 7) % WORDS.len()];
    let row_element = div()
        .when(selected, |this| {
            // Asks the list to scroll the row into view, which rolls the
            // list's prepaint back and lays its items out again.
            this.child(
                crate::canvas(
                    |bounds, window, _| window.request_autoscroll(bounds),
                    |_, _, _, _| {},
                )
                .w(px(4.))
                .h(px(ROW_HEIGHT)),
            )
        })
        .flex()
        .flex_row()
        .gap_2()
        .h(px(ROW_HEIGHT))
        .child(SharedString::from(format!("row {row}")))
        .child(
            div()
                .w(px(8. + (row % 4) as f32 * 6.))
                .h(px(8.))
                .bg(PALETTE[row as usize % PALETTE.len()]),
        )
        .child(
            div()
                .border_1()
                .border_color(PALETTE[1])
                .px_1()
                .child(word),
        );
    match identity {
        RowIdentity::Position => row_element.into_any_element(),
        RowIdentity::Id => row_element.id(("row", row)).into_any_element(),
        RowIdentity::Wrapped => div().id(("row", row)).child(row_element).into_any_element(),
    }
}

fn render_chip(chip: u64, identity: RowIdentity) -> AnyElement {
    let chip_element = div()
        .flex()
        .flex_row()
        .px_1()
        .h(px(16.))
        .min_w(px(10. + (chip % 5) as f32 * 8.))
        .bg(PALETTE[chip as usize % PALETTE.len()])
        .when(chip.is_multiple_of(2), |this| {
            this.border_1().border_color(PALETTE[0])
        })
        .child(SharedString::from(chip.to_string()));
    match identity {
        RowIdentity::Position => chip_element.into_any_element(),
        RowIdentity::Id => chip_element.id(("chip", chip)).into_any_element(),
        RowIdentity::Wrapped => div()
            .id(("chip", chip))
            .child(chip_element)
            .into_any_element(),
    }
}

impl Render for OracleView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let paragraph: String = (0..self.paragraph_words)
            .map(|ix| WORDS[ix % WORDS.len()])
            .collect::<Vec<_>>()
            .join(" ");

        let rows = self.rows.clone();
        let identity = self.row_identity;
        self.uniform_scroll
            .0
            .borrow()
            .base_handle
            .set_offset(point(px(0.), -self.scroll_top));
        let uniform_rows = uniform_list("uniform rows", rows.len(), {
            let rows = rows.clone();
            move |range, _, _| {
                range
                    .map(|ix| render_row(rows[ix], identity, false))
                    .collect()
            }
        })
        .track_scroll(&self.uniform_scroll)
        .w(px(260.))
        .h(px(120.));

        if !rows.is_empty() {
            let item_ix =
                ((self.scroll_top / px(ROW_HEIGHT)).floor() as usize).min(rows.len() - 1);
            self.list_state.scroll_to(ListOffset {
                item_ix,
                offset_in_item: px(self.scroll_top.as_f32() % ROW_HEIGHT),
            });
        }
        let selected = self.selected;
        let list_rows = list(self.list_state.clone(), move |ix, _, _| {
            render_row(rows[ix], identity, selected == Some(rows[ix]))
        })
        .w(px(260.))
        .h(px(120.));

        let tint = self.tint;
        let (first_words, second_words) = self.column_words;
        let styled_paragraph: SharedString = words(2, self.paragraph_words / 2 + 3).into();
        let (highlight_start, highlight_len, highlight_color) = self.highlight;
        let highlight_start = highlight_start.min(styled_paragraph.len());
        let highlight_end = (highlight_start + highlight_len).min(styled_paragraph.len());
        let highlights = [(
            highlight_start..highlight_end,
            crate::HighlightStyle {
                color: Some(PALETTE[highlight_color]),
                ..Default::default()
            },
        )];
        div()
            .size_full()
            .flex()
            .flex_wrap()
            .gap_2()
            .when(self.column, |this| this.flex_col())
            .child(
                // Items sized to their content inside a capped column: Taffy
                // probes their text at one width and lays it out at another.
                div().flex().flex_col().flex_grow(1.).child(
                    div()
                        .flex()
                        .flex_col()
                        .when(self.column_items_start, |this| this.items_start())
                        .when_some(self.column_max_width, |this, width| this.max_w(px(width)))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .child(SharedString::from(words(0, first_words + 1)))
                                .child(
                                    div()
                                        .flex()
                                        .child(SharedString::from(words(5, second_words + 2))),
                                ),
                        ),
                ),
            )
            .child(
                // A block holding a capped block holding text.
                div().child(
                    div()
                        .when_some(self.column_max_width, |this, width| this.max_w(px(width)))
                        .child(SharedString::from(words(3, first_words + 2))),
                ),
            )
            .child(
                // Styled runs, recoloured, clamped, unwrapped and resized.
                div()
                    .w(self.paragraph_width)
                    .when_some(self.text_size, |this, size| this.text_size(px(size)))
                    .when_some(self.line_height, |this, height| this.line_height(px(height)))
                    .when_some(self.line_clamp, |this, lines| this.line_clamp(lines))
                    .when(self.nowrap, |this| this.whitespace_nowrap())
                    .child(crate::StyledText::new(styled_paragraph).with_highlights(highlights)),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .when(self.baseline, |this| this.items_baseline())
                    .child(div().text_size(px(22.)).child("tall"))
                    .child(div().w(px(90.)).child(SharedString::from(words(1, first_words + 2))))
                    .child(div().flex().flex_col().child("a").child("b")),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .w(px(420.))
                    .gap_1()
                    .children(self.cells.iter().map(|&cell| render_cell(cell, tint))),
            )
            .child(
                div()
                    .w(self.paragraph_width)
                    .text_color(PALETTE[tint % PALETTE.len()])
                    .child(paragraph.clone()),
            )
            .child(
                // A flex item is measured for its content size before it is
                // shrunk to fit, so this text is shaped unconstrained and then
                // at whatever width it ends up with.
                div()
                    .flex()
                    .flex_row()
                    .w(self.paragraph_width * 0.8)
                    .child(div().text_color(PALETTE[1]).child(paragraph))
                    .child(div().w(px(24.)).h(px(12.)).bg(PALETTE[2])),
            )
            .child(
                self.badge
                    .clone()
                    .cached(StyleRefinement::default().w(px(120.)).h(px(24.))),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_1()
                    .children(self.chips.iter().map(|&chip| render_chip(chip, identity))),
            )
            .child(Segments {
                words: self.segments.clone(),
                width: self.segment_width,
                tint,
                keyed: self.keyed_segments,
            })
            .child(uniform_rows)
            .child(list_rows)
    }
}

/// A child view that is cached, and sometimes notified on its own.
struct Badge {
    count: usize,
}

impl Render for Badge {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_row()
            .gap_1()
            .size_full()
            .children((0..self.count % 4 + 1).map(|ix| {
                div()
                    .w(px(6. + ix as f32 * 3.))
                    .h(px(10.))
                    .bg(PALETTE[ix % PALETTE.len()])
            }))
            .child(SharedString::from(self.count.to_string()))
    }
}

/// Lays a segment out per word, each as a root of its own in prepaint, in a
/// box whose height a measurement reports: how virtualized content measures
/// what it shows.
struct Segments {
    words: Vec<usize>,
    width: Pixels,
    tint: usize,
    /// Measures with a key naming the extent, as an element that knows what
    /// its measurement depends on does.
    keyed: bool,
}


impl Element for Segments {
    type RequestLayoutState = ();
    type PrepaintState = Vec<AnyElement>;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        let extent = size(self.width, px(SEGMENT_HEIGHT * self.words.len() as f32));
        let measure = move |_, _, _: &mut Window, _: &mut App| extent;
        let layout_id = if self.keyed {
            let key = u64::from(extent.width.0.to_bits()) << 32
                | u64::from(extent.height.0.to_bits());
            window.request_measured_layout_with_key(Style::default(), key, measure, cx)
        } else {
            window.request_measured_layout(Style::default(), measure)
        };
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> Vec<AnyElement> {
        self.words
            .iter()
            .enumerate()
            .map(|(ix, &word)| {
                let mut segment = div()
                    .flex()
                    .flex_row()
                    .bg(PALETTE[(ix + self.tint) % PALETTE.len()])
                    .child(div().w(px(6.)).h(px(6.)).bg(PALETTE[ix % PALETTE.len()]))
                    .child(WORDS[word])
                    .into_any_element();
                segment.layout_as_root(
                    size(
                        AvailableSpace::Definite(bounds.size.width),
                        AvailableSpace::MinContent,
                    ),
                    window,
                    cx,
                );
                segment.prepaint_at(
                    bounds.origin + point(px(0.), px(SEGMENT_HEIGHT * ix as f32)),
                    window,
                    cx,
                );
                segment
            })
            .collect()
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut (),
        segments: &mut Vec<AnyElement>,
        window: &mut Window,
        cx: &mut App,
    ) {
        for segment in segments {
            segment.paint(window, cx);
        }
    }
}

/// The no-op text system, except that every glyph rasterizes to a small box,
/// so text paints a sprite per glyph and what went where is compared.
struct GlyphBoxTextSystem(NoopTextSystem, bool);

impl PlatformTextSystem for GlyphBoxTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.0.add_fonts(fonts)
    }

    fn all_font_names(&self) -> Vec<String> {
        self.0.all_font_names()
    }

    fn font_id(&self, descriptor: &Font) -> Result<FontId> {
        self.0.font_id(descriptor)
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        let mut metrics = self.0.font_metrics(font_id);
        if self.1 {
            // Two ems on every side of the baseline: more than any glyph's
            // box at the sizes the tests draw text at.
            let em = metrics.units_per_em as f32;
            metrics.bounding_box = Bounds {
                origin: point(-2. * em, -2. * em),
                size: size(4. * em, 4. * em),
            };
        }
        metrics
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        self.0.typographic_bounds(font_id, glyph_id)
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        self.0.advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.0.glyph_for_char(font_id, ch)
    }

    /// Each glyph's box is sized by its id, one size per id, so which glyph
    /// was painted shows as well as where.
    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let id = params.glyph_id.0 as i32;
        Ok(Bounds {
            origin: point(DevicePixels(0), DevicePixels(-8)),
            size: size(DevicePixels(2 + id % 7), DevicePixels(9 + id / 7)),
        })
    }

    fn rasterize_glyph(
        &self,
        _params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        let area = raster_bounds.size.width.0 * raster_bounds.size.height.0;
        Ok((raster_bounds.size, vec![u8::MAX; area.max(0) as usize]))
    }

    /// The no-op layout, with each glyph named after its character, so that
    /// glyphs of different characters paint differently.
    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
        let mut layout = self.0.layout_line(text, font_size, runs);
        for run in &mut layout.runs {
            let mut glyphs = std::mem::take(&mut run.glyphs).into_vec();
            for glyph in &mut glyphs {
                if let Some(character) = text[glyph.index..].chars().next() {
                    glyph.id = GlyphId(character as u32 + 16);
                }
            }
            run.glyphs = crate::ShapedGlyphs::from_vec(glyphs);
        }
        layout
    }

    fn recommended_rendering_mode(&self, font_id: FontId, font_size: Pixels) -> TextRenderingMode {
        self.0.recommended_rendering_mode(font_id, font_size)
    }

    fn glyph_dilation_for_color(&self, color: Hsla) -> u8 {
        self.0.glyph_dilation_for_color(color)
    }
}

/// What the last drawn frame shows and where it can be hit, as text two
/// frames can be compared by. Atlas tiles are left out, since two windows
/// need not place a glyph in the same tile.
fn describe_rendered_frame(window: &Window) -> Vec<String> {
    let scene = &window.rendered_frame.scene;
    let mut lines = Vec::new();
    lines.extend(scene.shadows.iter().map(|shadow| format!("{shadow:?}")));
    lines.extend(scene.quads.iter().map(|quad| format!("{quad:?}")));
    lines.extend(
        scene
            .underlines
            .iter()
            .map(|underline| format!("{underline:?}")),
    );
    lines.extend(scene.monochrome_sprites.iter().map(|sprite| {
        format!(
            "monochrome {} {:?} {:?} {:?}",
            sprite.order, sprite.bounds, sprite.content_mask, sprite.color
        )
    }));
    lines.extend(scene.subpixel_sprites.iter().map(|sprite| {
        format!(
            "subpixel {} {:?} {:?} {:?}",
            sprite.order, sprite.bounds, sprite.content_mask, sprite.color
        )
    }));
    lines.extend(scene.polychrome_sprites.iter().map(|sprite| {
        format!(
            "polychrome {} {:?} {:?}",
            sprite.order, sprite.bounds, sprite.content_mask
        )
    }));
    lines.extend(
        scene
            .paths
            .iter()
            .map(|path| format!("path {} {:?}", path.order, path.bounds)),
    );
    lines.extend(window.rendered_frame.hitboxes.iter().map(|hitbox| {
        format!(
            "hitbox {:?} {:?} {:?}",
            hitbox.bounds, hitbox.content_mask, hitbox.behavior
        )
    }));
    lines
}

fn apply(cx: &mut TestAppContext, window: WindowHandle<OracleView>, change: &Change) {
    match *change {
        Change::Resize { width, height } => {
            cx.simulate_window_resize(window.into(), size(px(width), px(height)));
        }
        Change::ResizeHeight { height } => {
            let width = window
                .update(cx, |_, window, _| window.viewport_size().width)
                .unwrap();
            cx.simulate_window_resize(window.into(), size(width, px(height)));
        }
        Change::ScaleFactor { scale } => {
            cx.test_window(window.into())
                .simulate_scale_factor_change(scale);
        }
        _ => window
            .update(cx, |view, window, cx| view.apply(change, window, cx))
            .unwrap(),
    }
}

fn draw(cx: &mut TestAppContext, window: WindowHandle<OracleView>) -> (Vec<String>, FrameWorkStats) {
    cx.update_window(window.into(), |_, window, cx| {
        window.reset_frame_work_stats(false);
        window.draw(cx).clear(cx);
        (describe_rendered_frame(window), window.frame_work_stats())
    })
    .unwrap()
}

pub(crate) fn text_system_context(seed: u64) -> TestAppContext {
    TestAppContext::build_with_text_system(
        TestDispatcher::new(seed),
        None,
        Arc::new(GlyphBoxTextSystem(NoopTextSystem, false)),
    )
}

/// [`text_system_context`], with fonts whose bounding box covers every
/// glyph's box, as a real font's covers every glyph's ink: what text culls
/// out of view is then never what shows.
pub(crate) fn text_system_context_with_ink_in_font_bounds(seed: u64) -> TestAppContext {
    TestAppContext::build_with_text_system(
        TestDispatcher::new(seed),
        None,
        Arc::new(GlyphBoxTextSystem(NoopTextSystem, true)),
    )
}

/// The work both windows did over a run: what the retaining window did, and
/// what the window laying out from scratch did.
#[derive(Default)]
struct RunWork {
    retaining: FrameWorkStats,
    from_scratch: FrameWorkStats,
}

fn add(total: &mut FrameWorkStats, frame: &FrameWorkStats) {
    total.layout_nodes += frame.layout_nodes;
    total.layout_nodes_reused += frame.layout_nodes_reused;
    total.layout_nodes_created += frame.layout_nodes_created;
    total.measure_calls += frame.measure_calls;
    total.measured_nodes_dirtied += frame.measured_nodes_dirtied;
}

fn run(seed: u64, steps: usize) -> RunWork {
    let mut cx = text_system_context(seed);
    let retaining = cx.add_window(|_, cx| OracleView::new(cx));
    let from_scratch = cx.add_window(|_, cx| OracleView::new(cx));
    cx.update_window(from_scratch.into(), |_, window, _| {
        window.layout_keys.set_enabled(false)
    })
    .unwrap();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut history: Vec<Vec<Change>> = Vec::new();
    let mut work = RunWork::default();

    for step in 0..steps {
        let changes: Vec<Change> = if step == 0 {
            Vec::new()
        } else {
            (0..rng.random_range(1..=3))
                .map(|_| Change::random(&mut rng))
                .collect()
        };
        for change in &changes {
            apply(&mut cx, retaining, change);
            apply(&mut cx, from_scratch, change);
        }
        history.push(changes);

        let (expected, scratch_work) = draw(&mut cx, from_scratch);
        let (actual, retaining_work) = draw(&mut cx, retaining);
        assert_eq!(
            scratch_work.layout_nodes_reused, 0,
            "a window without layout keys cannot reuse a node"
        );
        add(&mut work.retaining, &retaining_work);
        add(&mut work.from_scratch, &scratch_work);

        if actual != expected {
            let first = actual
                .iter()
                .zip(&expected)
                .position(|(actual, expected)| actual != expected)
                .unwrap_or(actual.len().min(expected.len()));
            let excerpt = |lines: &[String]| {
                lines
                    .iter()
                    .enumerate()
                    .skip(first.saturating_sub(2))
                    .take(5)
                    .map(|(ix, line)| format!("  {ix}: {line}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            let history = history
                .iter()
                .enumerate()
                .map(|(step, changes)| format!("  {step}: {changes:?}"))
                .collect::<Vec<_>>()
                .join("\n");
            panic!(
                "seed {seed}, step {step}: the retained frame differs from the frame laid out \
                 from scratch at line {first} ({} lines against {})\n\
                 retained:\n{}\nfrom scratch:\n{}\nchanges so far:\n{history}",
                actual.len(),
                expected.len(),
                excerpt(&actual),
                excerpt(&expected),
            );
        }
    }
    work
}

#[test]
fn retained_layout_frames_match_frames_laid_out_from_scratch() {
    let mut retaining = FrameWorkStats::default();
    for seed in 0..24 {
        let work = run(seed, 60);
        add(&mut retaining, &work.retaining);
    }
    assert!(
        retaining.layout_nodes_reused > retaining.layout_nodes_created,
        "the retaining window should reuse most of its nodes: {retaining:?}"
    );
}

/// Draws a view once, then again after `change`, and returns the work of
/// the frame that followed the change.
///
/// Notifying a view can draw a frame of its own before the explicit one
/// here, so the counters start before the change rather than before the
/// draw, and whichever frame took the change is the one counted.
fn work_after<V: Render>(
    build: impl FnOnce(&mut Context<V>) -> V + 'static,
    change: impl FnOnce(&mut V, &mut Context<V>),
) -> FrameWorkStats {
    let mut cx = text_system_context(0);
    let window = cx.add_window(|_, cx| build(cx));
    cx.update_window(window.into(), |_, window, cx| {
        window.draw(cx).clear(cx);
        window.reset_frame_work_stats(false);
    })
    .unwrap();
    window
        .update(&mut cx, |view, _, cx| {
            change(view, cx);
            cx.notify();
        })
        .unwrap();
    cx.update_window(window.into(), |_, window, cx| {
        if window.frame_work_stats().frames == 0 {
            window.draw(cx).clear(cx);
        }
        window.frame_work_stats()
    })
    .unwrap()
}

/// A frame asking for exactly what the last one did makes no node and
/// writes to none: every style, child list and measurement stands.
#[test]
fn an_unchanged_frame_reuses_every_layout_node() {
    let work = work_after(OracleView::new, |_, _| {});
    assert_eq!(work.layout_nodes_created, 0, "{work:?}");
    assert_eq!(work.layout_style_writes, 0, "{work:?}");
    assert_eq!(work.layout_children_writes, 0, "{work:?}");
    assert!(work.layout_nodes_reused > 100, "{work:?}");
}

/// A chip row whose chips are identified keeps every chip's node when one is
/// inserted ahead of them; identified by position, every chip after it lands
/// on its neighbour's node.
#[test]
fn identified_children_keep_their_nodes_when_one_is_inserted_ahead() {
    let insert_at_head = |identity: RowIdentity| {
        work_after(
            move |cx| {
                let mut view = OracleView::new(cx);
                view.row_identity = identity;
                view.chips = (100..140).collect();
                view
            },
            |view, _| view.chips.insert(0, 999),
        )
    };
    let by_position = insert_at_head(RowIdentity::Position);
    let by_id = insert_at_head(RowIdentity::Id);
    assert!(
        by_id.layout_style_writes + 3 < by_position.layout_style_writes,
        "identified: {by_id:?}\npositional: {by_position:?}"
    );
}

/// List items without an id are keyed by their index, so a list scrolled by
/// a row keeps the nodes of the items still in view.
#[test]
fn list_items_keep_their_nodes_when_the_list_scrolls() {
    let work = work_after(OracleView::new, |view, _| view.scroll_top = px(ROW_HEIGHT));
    let still = work_after(OracleView::new, |_, _| {});
    // The row scrolled in is new on both lists; the ones still in view are
    // not, so hardly anything more is made than on a still frame.
    assert!(
        work.layout_nodes_created <= still.layout_nodes_created + 30,
        "scrolled: {work:?}\nstill: {still:?}"
    );
}

/// Nodes no element asks for any more are released: however long the
/// history, the tree holds no more than the last frame asked for.
#[test]
fn keeping_layout_nodes_does_not_grow_the_tree() {
    let mut cx = text_system_context(7);
    let window = cx.add_window(|_, cx| OracleView::new(cx));
    let mut rng = StdRng::seed_from_u64(7);
    for _ in 0..200 {
        let change = Change::random(&mut rng);
        apply(&mut cx, window, &change);
        let (_, work) = draw(&mut cx, window);
        let held = cx
            .update_window(window.into(), |_, window, _| {
                window.layout_engine.as_ref().map_or(0, |engine| engine.node_count())
            })
            .unwrap();
        assert!(
            held as u64 <= work.layout_nodes + work.layout_nodes_kept,
            "{held} nodes held after a frame that asked for {} and kept {}",
            work.layout_nodes,
            work.layout_nodes_kept
        );
    }
}

/// A dashboard of panels of labels, one of which changes a label per frame.
struct Dashboard {
    panels: usize,
    labels: usize,
    frame: usize,
}

impl Render for Dashboard {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let changing = self.frame % self.panels;
        div()
            .size_full()
            .flex()
            .flex_row()
            .flex_wrap()
            .gap_1()
            .children((0..self.panels).map(|panel| {
                div()
                    .flex()
                    .flex_col()
                    .w(px(180.))
                    .p_1()
                    .border_1()
                    .border_color(PALETTE[panel % PALETTE.len()])
                    .children((0..self.labels).map(|label| {
                        let value = if panel == changing && label == 0 {
                            self.frame
                        } else {
                            panel * self.labels + label
                        };
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .child(WORDS[(panel + label) % WORDS.len()])
                            .child(SharedString::from(format!("{:>5}", value % 100_000)))
                    }))
            }))
    }
}

/// A transcript of paragraphs in a list, the last of which grows by a word a
/// frame, as a streamed reply does.
struct Transcript {
    list_state: ListState,
    paragraphs: usize,
    last_words: usize,
}

impl Render for Transcript {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let paragraphs = self.paragraphs;
        let last_words = self.last_words;
        div()
            .size_full()
            .flex()
            .flex_row()
            .child(
                // A sidebar that does not change, as most of a window does not
                // while one reply streams in.
                div().flex().flex_col().w(px(240.)).children((0..120).map(|row| {
                    div()
                        .flex()
                        .flex_row()
                        .gap_1()
                        .child(div().size(px(10.)).bg(PALETTE[row % PALETTE.len()]))
                        .child(WORDS[row % WORDS.len()])
                        .child(SharedString::from(format!("{row}")))
                })),
            )
            .child(
            list(self.list_state.clone(), move |ix, _, _| {
                let words = if ix + 1 == paragraphs {
                    last_words
                } else {
                    20 + ix % 30
                };
                let text: String = (0..words)
                    .map(|word| WORDS[(ix + word) % WORDS.len()])
                    .collect::<Vec<_>>()
                    .join(" ");
                div()
                    .flex()
                    .flex_col()
                    .p_2()
                    .child(div().text_color(PALETTE[1]).child(format!("message {ix}")))
                    .child(div().w(px(560.)).child(text))
                    .into_any_element()
            })
            .w(px(600.))
            .h_full(),
        )
    }
}

fn measure_frames<V: Render>(
    name: &str,
    view: impl Fn(&mut Context<V>) -> V + Clone + 'static,
    mut step: impl FnMut(&mut V, &mut Context<V>),
) {
    for retained in [false, true] {
        let mut cx = text_system_context(0);
        let window = cx.add_window({
            let view = view.clone();
            move |_, cx| view(cx)
        });
        cx.update_window(window.into(), |_, window, _| {
            window.layout_keys.set_enabled(retained)
        })
        .unwrap();
        cx.simulate_window_resize(window.into(), size(px(1600.), px(1200.)));
        for _ in 0..3 {
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        }
        cx.update_window(window.into(), |_, window, _| {
            window.reset_frame_work_stats(true)
        })
        .unwrap();
        for _ in 0..30 {
            window
                .update(&mut cx, |view, _, cx| {
                    step(view, cx);
                    cx.notify();
                })
                .unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                if window.frame_work_stats().frames == 0 {
                    window.draw(cx).clear(cx);
                }
            })
            .unwrap();
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        }
        let work = cx
            .update_window(window.into(), |_, window, _| window.frame_work_stats())
            .unwrap();
        let per_frame = |count: u64| count as f64 / work.frames as f64;
        let per_frame_ms =
            |duration: std::time::Duration| duration.as_secs_f64() * 1000. / work.frames as f64;
        eprintln!(
            "{name}, layout nodes kept {retained}: per frame {:.0} nodes, {:.0} reused, \
             {:.1} created, {:.1} measured nodes dirtied, {:.0} carried, {:.1} replayed, \
             {:.0} measure calls, {:.1} replay measure calls, {:.1} lines shaped; \
             build {:.2} ms, prepaint {:.2} ms (layout {:.2} ms, measuring {:.2} ms), \
             paint {:.2} ms",
            per_frame(work.layout_nodes),
            per_frame(work.layout_nodes_reused),
            per_frame(work.layout_nodes_created),
            per_frame(work.measured_nodes_dirtied),
            per_frame(work.measurements_carried),
            per_frame(work.measurements_replayed),
            per_frame(work.measure_calls),
            per_frame(work.replay_measure_calls),
            per_frame(work.lines_shaped),
            per_frame_ms(work.build_time),
            per_frame_ms(work.prepaint_time),
            per_frame_ms(work.compute_layout_time),
            per_frame_ms(work.measure_time),
            per_frame_ms(work.paint_time),
        );
    }
}

/// Prints what frames of a few large, mostly unchanging windows cost with
/// layout nodes kept and without: a dashboard where one label ticks, a
/// transcript whose last paragraph grows, and the same transcript scrolled.
/// Every frame is drawn twice, once with the change and once as it is, as a
/// window redrawn for a hover or an animation would be. Run with
/// `cargo test -p gpui --lib --features test-support frame_work_of_large_windows -- --ignored --nocapture`.
#[test]
#[ignore]
fn frame_work_of_large_windows() {
    measure_frames(
        "dashboard, one label ticking",
        |_| Dashboard {
            panels: 40,
            labels: 40,
            frame: 0,
        },
        |view, _| view.frame += 1,
    );
    let transcript = |_: &mut Context<Transcript>| Transcript {
        list_state: {
            let state = ListState::new(200, ListAlignment::Bottom, px(200.));
            state.set_follow_mode(crate::FollowMode::Tail);
            state
        },
        paragraphs: 200,
        last_words: 1,
    };
    measure_frames("transcript, streaming", transcript, |view, _| {
        view.last_words += 1
    });
    measure_frames(
        "transcript, scrolling 7 px a frame",
        move |cx| {
            let view = transcript(cx);
            view.list_state.scroll_to(ListOffset {
                item_ix: 100,
                offset_in_item: px(0.),
            });
            view
        },
        |view, _| view.list_state.scroll_by(px(7.)),
    );
}

/// Text in a narrow box, above a probe that lands below it.
struct WrappedText {
    text: SharedString,
    color: Hsla,
}

impl Render for WrappedText {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .w(px(200.))
            .child(
                div()
                    .w(px(120.))
                    .text_color(self.color)
                    .child(self.text.clone()),
            )
            .child(div().w(px(20.)).h(px(10.)).bg(PALETTE[2]))
    }
}

fn wrapped_text(text: &'static str) -> impl FnOnce(&mut Context<WrappedText>) -> WrappedText {
    move |_| WrappedText {
        text: text.into(),
        color: PALETTE[0],
    }
}

/// Text drawn again as it was takes last frame's measurement over, and
/// recolored text does too, repainted with its new colour: neither is
/// measured again nor dirties the nodes above it.
#[test]
fn text_measured_the_same_way_keeps_its_measurement() {
    let unchanged = work_after(wrapped_text("a label that wraps in the box"), |_, _| {});
    assert_eq!(unchanged.measured_nodes_dirtied, 0, "{unchanged:?}");
    assert_eq!(unchanged.measure_calls, 0, "{unchanged:?}");
    assert!(unchanged.measurements_carried >= 1, "{unchanged:?}");

    let recolored = work_after(wrapped_text("a label that wraps in the box"), |view, _| {
        view.color = PALETTE[3]
    });
    assert_eq!(recolored.measured_nodes_dirtied, 0, "{recolored:?}");
    assert_eq!(recolored.measure_calls, 0, "{recolored:?}");
    assert!(recolored.measurements_carried >= 1, "{recolored:?}");
}

/// Changed text that measures what it measured before, under every
/// constraint it was measured under, leaves its node and the nodes above it
/// clean; text that wraps differently is measured again.
#[test]
fn changed_text_is_measured_again_only_when_its_size_changes() {
    let same_size = work_after(wrapped_text("value 42"), |view, _| {
        view.text = "value 17".into()
    });
    assert_eq!(same_size.measured_nodes_dirtied, 0, "{same_size:?}");
    assert_eq!(same_size.measure_calls, 0, "{same_size:?}");
    assert_eq!(same_size.measurements_replayed, 1, "{same_size:?}");

    let longer = work_after(wrapped_text("value 42"), |view, _| {
        view.text = "a value long enough to wrap onto a second line".into()
    });
    assert_eq!(longer.measured_nodes_dirtied, 1, "{longer:?}");
    assert!(longer.measure_calls > 0, "{longer:?}");
}

/// Rows without ids, whose text lands on a neighbour's node when a row is
/// inserted ahead of them.
struct ShiftingRows {
    rows: Vec<u64>,
}

impl Render for ShiftingRows {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().children(
            self.rows
                .iter()
                .map(|row| div().child(SharedString::from(format!("row number {row}")))),
        )
    }
}

/// Text a node carries over from frame to frame never asks the line layout
/// cache for its lines, which the cache would then drop; the element hands
/// them back, so text shifting onto another node is not shaped again.
#[test]
fn text_moving_to_another_node_is_not_shaped_again() {
    let mut cx = text_system_context(0);
    let window = cx.add_window(|_, _| ShiftingRows {
        rows: (0..8).collect(),
    });
    for _ in 0..4 {
        cx.update_window(window.into(), |_, window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
        })
        .unwrap();
    }
    cx.update_window(window.into(), |_, window, _| {
        window.reset_frame_work_stats(false)
    })
    .unwrap();
    window
        .update(&mut cx, |view, _, cx| {
            view.rows.insert(0, 100);
            cx.notify();
        })
        .unwrap();
    let work = cx
        .update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            window.frame_work_stats()
        })
        .unwrap();
    assert!(
        work.measurements_replayed >= 7,
        "rows landed on their neighbours' nodes: {work:?}"
    );
    assert_eq!(work.lines_shaped, 1, "only the inserted row is new: {work:?}");
}

/// A box whose measurement is keyed by what it measures to.
struct KeyedBox {
    extent: Size<Pixels>,
    /// The key the measurement is given, which callers keep in step with
    /// what it depends on.
    key: u64,
}

impl Render for KeyedBox {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(div().h(px(4.)).bg(PALETTE[1])).child(KeyedLeaf {
            extent: self.extent,
            key: self.key,
        })
    }
}

struct KeyedLeaf {
    extent: Size<Pixels>,
    key: u64,
}


impl Element for KeyedLeaf {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        let extent = self.extent;
        (
            window.request_measured_layout_with_key(
                Style::default(),
                self.key,
                move |_, _, _, _| extent,
                cx,
            ),
            (),
        )
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut (),
        _: &mut Window,
        _: &mut App,
    ) {
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        _: &mut (),
        window: &mut Window,
        _: &mut App,
    ) {
        window.paint_quad(crate::fill(bounds, PALETTE[2]));
    }
}

fn keyed_box(extent: Size<Pixels>, key: u64) -> impl FnOnce(&mut Context<KeyedBox>) -> KeyedBox {
    move |_| KeyedBox { extent, key }
}

/// A measurement asked for with the key it had last frame leaves its node
/// clean; with another key it is measured again, and dirties the nodes
/// above it only when it measures to another size.
#[test]
fn a_keyed_measurement_is_taken_again_only_when_its_key_changes() {
    let extent = size(px(40.), px(30.));
    let same_key = work_after(keyed_box(extent, 1), |_, _| {});
    assert_eq!(same_key.measured_nodes_dirtied, 0, "{same_key:?}");
    assert_eq!(same_key.measure_calls, 0, "{same_key:?}");
    assert!(same_key.measurements_carried >= 1, "{same_key:?}");

    let new_key_same_size = work_after(keyed_box(extent, 1), |view, _| view.key = 2);
    assert_eq!(
        new_key_same_size.measured_nodes_dirtied, 0,
        "{new_key_same_size:?}"
    );
    assert_eq!(new_key_same_size.measurements_replayed, 1, "{new_key_same_size:?}");

    let new_size = work_after(keyed_box(extent, 1), |view, _| {
        view.key = 2;
        view.extent = size(px(40.), px(60.));
    });
    assert_eq!(new_size.measured_nodes_dirtied, 1, "{new_size:?}");
    assert!(new_size.measure_calls > 0, "{new_size:?}");
}

/// A leaf in a box of a given width, whose measurement is carried over as
/// the view says, logging which element's state each measurement and binding
/// was given.
struct CarriedBox {
    width: Pixels,
    generation: usize,
    adopted: crate::taffy::Adopted,
    log: Rc<CarryLog>,
}

#[derive(Default)]
struct CarryLog {
    bound: RefCell<Vec<usize>>,
    measured: RefCell<Vec<usize>>,
}

impl Render for CarriedBox {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().w(self.width).child(CarriedLeaf {
            generation: self.generation,
            adopted: self.adopted,
            log: self.log.clone(),
        })
    }
}

struct CarriedLeaf {
    generation: usize,
    adopted: crate::taffy::Adopted,
    log: Rc<CarryLog>,
}

/// The state a [`CarriedLeaf`] leaves on its node.
struct CarriedState(usize);


impl Element for CarriedLeaf {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        let adopted = self.adopted;
        let (bind_log, measure_log) = (self.log.clone(), self.log.clone());
        (
            window.request_carried_measured_layout(
                None,
                CarriedState(self.generation),
                move |_, previous| {
                    if previous.is::<CarriedState>() {
                        adopted
                    } else {
                        crate::taffy::Adopted::No
                    }
                },
                move |state| bind_log.bound.borrow_mut().push(state.0),
                move |state, _, available, _, _| {
                    measure_log.measured.borrow_mut().push(state.0);
                    let width = match available.width {
                        AvailableSpace::Definite(width) => width.min(px(60.)),
                        _ => px(60.),
                    };
                    size(width, px(10.))
                },
                cx,
            ),
            (),
        )
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut (),
        _: &mut Window,
        _: &mut App,
    ) {
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        _: &mut (),
        window: &mut Window,
        _: &mut App,
    ) {
        window.paint_quad(crate::fill(bounds, PALETTE[2]));
    }
}

/// Which elements' states measured the leaf, and were bound, on the frame
/// after the next element adopts the measurement as `adopted` and the box
/// narrows, so Taffy measures the leaf again.
fn carried_after_narrowing(adopted: crate::taffy::Adopted) -> (Vec<usize>, Vec<usize>) {
    let log = Rc::new(CarryLog::default());
    let work = work_after(
        {
            let log = log.clone();
            move |_| CarriedBox {
                width: px(100.),
                generation: 0,
                adopted,
                log,
            }
        },
        {
            let log = log.clone();
            move |view, _| {
                log.bound.borrow_mut().clear();
                log.measured.borrow_mut().clear();
                view.width = px(40.);
                view.generation = 1;
            }
        },
    );
    assert_eq!(work.measurements_carried, 1, "{work:?}");
    assert_eq!(work.measured_nodes_dirtied, 0, "{work:?}");
    let measured = log.measured.borrow().clone();
    assert!(!measured.is_empty(), "the narrower box measures the leaf again");
    (log.bound.borrow().clone(), measured)
}

/// A node carried over as it is keeps measuring with last frame's state, and
/// the element's own is dropped without being bound; one whose measurement is
/// taken over measures from then on with the state it was bound to.
#[test]
fn a_carried_measurement_measures_with_the_state_it_was_bound_to() {
    let (bound, measured) = carried_after_narrowing(crate::taffy::Adopted::Node);
    assert_eq!(bound, Vec::<usize>::new());
    assert!(measured.iter().all(|&generation| generation == 0), "{measured:?}");

    let (bound, measured) = carried_after_narrowing(crate::taffy::Adopted::Measurement);
    assert_eq!(bound, vec![1]);
    assert!(measured.iter().all(|&generation| generation == 1), "{measured:?}");
}

/// Text in a box narrower than the text, which Taffy probes at one width and
/// lays out at another; kept nodes may answer the layout from a probe's
/// cached size.
#[derive(Clone, Copy)]
enum CappedText {
    /// A block holding a block capped at 123px holding text about 185px wide.
    Block,
    /// A growing column holding a column of items sized to their content,
    /// capped at 75px, holding a column of two texts.
    Column,
    /// A capped row holding a wrapping row aligning its items by baseline.
    BaselineWrap,
    /// A capped column holding a row aligning its items by baseline, whose
    /// first item holds a wrapping row.
    BaselineColumn,
}

impl Render for CappedText {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let root = div().size_full().flex().flex_col();
        match self {
            CappedText::Block => {
                root.child(div().child(div().max_w(px(123.)).child("aaaa bbbb cccc dddd")))
            }
            CappedText::Column => root.child(
                div().flex().flex_col().flex_grow(1.).child(
                    div().flex().flex_col().items_start().max_w(px(75.)).child(
                        div()
                            .flex()
                            .flex_col()
                            .child("aaaa bbbb cccc ddd")
                            .child(div().flex().child("aaaa bbbb cccc dddd eeee fff")),
                    ),
                ),
            ),
            CappedText::BaselineWrap => root.child(
                div().flex().flex_row().items_start().max_w(px(103.)).child(
                    div()
                        .flex()
                        .flex_row()
                        .flex_wrap()
                        .items_baseline()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .flex_grow(1.)
                                .child("aaaa bbbb cccc dddd eeee ffff"),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .child("aa bbbb")
                                .child("aaaa bbbb cccc dddd eee"),
                        ),
                ),
            ),
            CappedText::BaselineColumn => root.child(
                div().flex().flex_col().max_w(px(49.)).child(
                    div()
                        .flex()
                        .flex_row()
                        .items_baseline()
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .flex_wrap()
                                        .child("aaaa bbbb c")
                                        .child("aaaa bbbb cc"),
                                )
                                .child("aa bb"),
                        )
                        .child(div().flex().flex_row()),
                ),
            ),
        }
    }
}

/// Draws `view` in a window keeping its layout nodes and in one laying out
/// from scratch, at each of `sizes` in turn, and asserts the two frames match
/// at every size.
fn assert_kept_layout_matches_scratch(view: CappedText, sizes: &[(f32, f32)]) {
    let mut cx = text_system_context(0);
    let retaining = cx.add_window(move |_, _| view);
    let from_scratch = cx.add_window(move |_, _| view);
    cx.update_window(from_scratch.into(), |_, window, _| {
        window.layout_keys.set_enabled(false)
    })
    .unwrap();
    for (step, &(width, height)) in sizes.iter().enumerate() {
        let describe = |cx: &mut TestAppContext, window: WindowHandle<CappedText>| {
            cx.simulate_window_resize(window.into(), size(px(width), px(height)));
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                describe_rendered_frame(window)
            })
            .unwrap()
        };
        let expected = describe(&mut cx, from_scratch);
        let actual = describe(&mut cx, retaining);
        assert_eq!(actual, expected, "step {step}, {width}x{height}");
    }
}

/// Text probed wide and laid out narrow paints the lines of its box's width,
/// not of the probe's.
#[test]
fn text_paints_the_lines_of_the_width_it_was_laid_out_at() {
    assert_kept_layout_matches_scratch(CappedText::Block, &[(300., 400.), (224., 400.)]);
    assert_kept_layout_matches_scratch(
        CappedText::Column,
        &[(300., 400.), (300., 436.), (300., 400.), (224., 436.)],
    );
}

/// A row aligning by baseline lays its items out in full while it is only
/// sized, which a kept row must not answer from its cache afterwards.
#[test]
fn rows_aligned_by_baseline_are_laid_out_again() {
    let sizes = [(300., 400.), (368., 400.), (188., 400.), (300., 300.), (520., 400.)];
    assert_kept_layout_matches_scratch(CappedText::BaselineWrap, &sizes);
    assert_kept_layout_matches_scratch(CappedText::BaselineColumn, &sizes);
}

/// A cached view drawn from the last frame keeps the layout nodes of its
/// content, so the frame that lays it out again makes none.
#[test]
fn a_reused_cached_view_keeps_its_layout_nodes() {
    let mut cx = text_system_context(0);
    let window = cx.add_window(|_, cx| OracleView::new(cx));
    // Notifying a view can draw a frame of its own, so the counters start
    // before the change and the explicit draw only runs if none did.
    let work_after = |cx: &mut TestAppContext, change: &dyn Fn(&mut TestAppContext)| {
        cx.update_window(window.into(), |_, window, _| window.reset_frame_work_stats(false))
            .unwrap();
        change(cx);
        cx.update_window(window.into(), |_, window, cx| {
            if window.frame_work_stats().frames == 0 {
                window.draw(cx).clear(cx);
            }
            window.frame_work_stats()
        })
        .unwrap()
    };
    cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
        .unwrap();
    // The view is notified, and the cached badge drawn from the last frame.
    let reused = work_after(&mut cx, &|cx| {
        window.update(cx, |_, _, cx| cx.notify()).unwrap();
    });
    assert!(reused.views_reused >= 1, "{reused:?}");
    assert!(reused.layout_nodes_kept >= 1, "{reused:?}");
    // The badge is laid out again, at the nodes it kept.
    let rebuilt = work_after(&mut cx, &|cx| {
        let badge = window.update(cx, |view, _, _| view.badge.clone()).unwrap();
        badge.update(cx, |_, cx| cx.notify());
    });
    assert!(rebuilt.views_rendered >= 2, "{rebuilt:?}");
    assert_eq!(rebuilt.layout_nodes_created, 0, "{rebuilt:?}");
}

/// Text measured at a fractional width is laid out in a box whose edges are
/// snapped to device pixels, up to a device pixel narrower: it keeps the
/// lines it was measured into rather than breaking a word earlier and
/// painting a line more than its box holds. Retention plays no part.
#[test]
fn text_in_a_box_snapped_narrower_keeps_its_lines() {
    struct Row {
        layout: Rc<RefCell<Option<crate::TextLayout>>>,
    }
    impl Render for Row {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let text = crate::StyledText::new("aaaa aaaa");
            *self.layout.borrow_mut() = Some(text.layout().clone());
            div()
                .flex()
                .flex_row()
                .w(px(101.))
                .text_size(px(16.75))
                .child(div().flex_1().min_w_0().child(text))
                .child(div().flex_1().min_w_0())
        }
    }
    let mut cx = crate::TestAppContext::single();
    let layout = Rc::new(RefCell::new(None));
    let window = cx.add_window({
        let layout = layout.clone();
        move |_, _| Row { layout }
    });
    cx.update_window(window.into(), |_, window, cx| {
        window.set_scale_factor(1.0);
        window.draw(cx).clear(cx);
    })
    .unwrap();
    let layout = layout.borrow().clone().unwrap();
    let lines: usize = layout
        .line_layouts()
        .iter()
        .map(|line| line.wrap_boundaries.len() + 1)
        .sum();
    let bounds = layout.bounds();
    let painted = layout.line_height() * lines as f32;
    assert!(
        painted <= bounds.size.height,
        "{lines} lines paint {painted:?} tall into {bounds:?}"
    );
}

/// A long block clipped to a few lines paints the glyphs of those lines
/// and their neighbours, not every line it holds: sprites outside the clip
/// were always dropped, but each line's glyphs were still worked out.
#[test]
fn lines_outside_the_clip_are_not_painted() {
    struct Block;
    impl Render for Block {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let text = (0..200)
                .map(|line| format!("line {line:03}"))
                .collect::<Vec<_>>()
                .join("\n");
            div()
                .h(px(60.))
                .overflow_hidden()
                .child(div().child(SharedString::from(text)))
        }
    }

    let mut cx = text_system_context(0);
    let window = cx.add_window(|_, _| Block);
    let painted = cx
        .update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            window.line_glyph_cache.lines_painted_last_draw()
        })
        .unwrap();
    assert!(painted > 0, "the visible lines are painted");
    assert!(
        painted < 20,
        "{painted} of 200 lines painted into a 60 px clip"
    );
}

/// With a line height far tighter than the font, glyphs overhang their line
/// box by several lines, and the lines they belong to are painted.
#[test]
fn lines_whose_glyphs_reach_into_the_clip_are_painted() {
    struct TightBlock;
    impl Render for TightBlock {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let text = (0..200)
                .map(|line| format!("line {line:03}"))
                .collect::<Vec<_>>()
                .join("\n");
            div().h(px(60.)).overflow_hidden().child(
                div()
                    .text_size(px(40.))
                    .line_height(px(4.))
                    .child(SharedString::from(text)),
            )
        }
    }

    let mut cx = text_system_context(0);
    let window = cx.add_window(|_, _| TightBlock);
    let painted = cx
        .update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            window.line_glyph_cache.lines_painted_last_draw()
        })
        .unwrap();
    // The test font's box reaches 44.8 px above the baseline at 40 px, and
    // a 4 px line puts the baseline 17 px below the top of its box, so ink
    // rises 27.8 px above the box: the lines whose boxes start before 87.8 px,
    // the first 22, put ink inside the 60 px clip.
    assert!(
        painted >= 22,
        "only {painted} lines painted, though glyphs of lines below the clip reach into it"
    );
    assert!(painted < 200, "every line painted into a 60 px clip");
}
