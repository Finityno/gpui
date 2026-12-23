//! Items of an element drawn again from the last frame, with item replay on,
//! must draw what building them draws.
//!
//! As in [`super::list_rows_tests`], every test drives two windows of one app
//! through the same changes: the first draws what it can again from the last
//! frame, the second is refreshed before every frame, so that everything in
//! it is built. Their frames must show the same primitives in the same
//! places and leave the same hitboxes.

use super::{describe_frame, first_difference};
use crate::{
    App, AvailableSpace, Bounds, Context, Element, ElementId, Entity, FrameWorkStats, GlobalElementId,
    HighlightStyle, Hsla, InspectorElementId, IntoElement, LayoutId, Modifiers, MouseButton, Pixels,
    Point, RecordedItem, RecordedItems, Render, SharedString, Style, StyledText, TestAppContext,
    Window, WindowHandle, div, hsla, point, prelude::*, px, size,
};
use rand::{Rng as _, SeedableRng as _, rngs::StdRng};
use std::{
    cell::{Cell, RefCell},
    ops::Range,
    rc::Rc,
};

const PALETTE: [Hsla; 4] = [
    hsla(0.0, 0.0, 0.1, 1.0),
    hsla(0.6, 0.7, 0.5, 1.0),
    hsla(0.3, 0.6, 0.4, 1.0),
    hsla(0.0, 0.8, 0.6, 1.0),
];

const ITEMS: usize = 60;
const VIEW_TOP: f32 = 24.;
const VIEW_HEIGHT: f32 = 260.;
/// How far past the view the stack lays items out, as a virtualized one does.
const MARGIN: f32 = 80.;
const WORDS: [&str; 4] = ["short", "a longer paragraph of an answer", "42", "code"];

fn item_height(ix: usize) -> f32 {
    40. + (ix % 4) as f32 * 9.
}

fn item_top(ix: usize) -> f32 {
    (0..ix).map(item_height).sum()
}

/// What an item shows.
#[derive(Default)]
struct Paragraph {
    words: usize,
    selected: Range<usize>,
    caret: Option<usize>,
}

/// A view nested in every fourth item.
struct Badge {
    ix: usize,
}

impl Render for Badge {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("badge")
            .w(px(30.))
            .h(px(12.))
            .bg(PALETTE[self.ix % PALETTE.len()])
            .hover(|style| style.bg(PALETTE[0]))
    }
}

/// What the stack keeps across frames.
struct StackState {
    items: RecordedItems,
    laid_out: Range<usize>,
}

/// The items whose closure was called, and the ones clicked.
#[derive(Clone, Default)]
struct Calls {
    built: Rc<RefCell<Vec<usize>>>,
    clicked: Rc<RefCell<Vec<usize>>>,
}

/// A view drawing its items through a [`Stack`], as a long answer does.
struct StackView {
    state: Rc<RefCell<StackState>>,
    paragraphs: Vec<Entity<Paragraph>>,
    badges: Vec<Entity<Badge>>,
    accent: usize,
    calls: Calls,
}

impl Render for StackView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let paragraphs = self.paragraphs.clone();
        let badges = self.badges.clone();
        let accent = self.accent;
        let calls = self.calls.clone();
        div().w(px(180.)).child(Stack {
            state: self.state.clone(),
            render: Box::new(move |ix, _, cx| {
                calls.built.borrow_mut().push(ix);
                let clicked = calls.clicked.clone();
                let paragraph = paragraphs[ix].read(cx);
                let tint = cx.try_global::<Tint>().map_or(0, |tint| tint.0);
                let text = format!("{ix}: {}", WORDS[paragraph.words % WORDS.len()]);
                let selected = paragraph.selected.start..paragraph.selected.end.min(text.len());
                let caret = paragraph.caret;
                div()
                    .id(("item", ix))
                    .group("item")
                    .relative()
                    .flex()
                    .w_full()
                    .h(px(item_height(ix)))
                    .line_height(px(36.))
                    .overflow_hidden()
                    .bg(PALETTE[(ix + accent + tint) % PALETTE.len()])
                    .hover(|style| style.bg(PALETTE[3]))
                    .on_mouse_down(MouseButton::Left, move |_, _, _| clicked.borrow_mut().push(ix))
                    .child(
                        StyledText::new(SharedString::from(text)).with_highlights(
                            (!selected.is_empty()).then(|| {
                                (selected, HighlightStyle { background_color: Some(PALETTE[1]), ..Default::default() })
                            }),
                        ),
                    )
                    .child(
                        div()
                            .size(px(10.))
                            .bg(PALETTE[2])
                            .group_hover("item", |style| style.bg(PALETTE[1])),
                    )
                    .when_some(caret, |item, at| {
                        item.child(
                            div()
                                .absolute()
                                .top(px(4.))
                                .left(px(at as f32 * 7.))
                                .w(px(2.))
                                .h(px(18.))
                                .bg(PALETTE[0]),
                        )
                    })
                    .when_some(badges.get(ix).filter(|_| ix % 4 == 0).cloned(), |item, badge| {
                        item.child(badge)
                    })
                    .when(ix % 7 == 3, |item| item.child(sticky_marker()))
                    .into_any_element()
            }),
        })
    }
}

/// A marker kept at the top of what shows of its item: where it is drawn
/// depends on the content mask it prepaints in.
fn sticky_marker() -> impl IntoElement {
    crate::canvas(
        |bounds, window, _| bounds.top().max(window.content_mask().bounds.top()),
        |bounds, top, window, _| {
            window.paint_quad(crate::fill(
                Bounds { origin: point(bounds.left(), top), size: size(px(8.), px(4.)) },
                PALETTE[2],
            ));
        },
    )
    .absolute()
    .top_0()
    .left_0()
    .size_full()
}

/// Lays out the items around the view: the ones the last frame laid out as
/// its layout is asked for, the ones that came into reach as it prepaints.
struct Stack {
    state: Rc<RefCell<StackState>>,
    render: Box<dyn Fn(usize, &mut Window, &mut App) -> crate::AnyElement>,
}

impl Stack {
    fn lay_out(&self, ix: usize, replay: bool, window: &mut Window, cx: &mut App) -> RecordedItem {
        let items = self.state.borrow().items.clone();
        let space = size(AvailableSpace::Definite(px(180.)), AvailableSpace::MinContent);
        let mut render = |window: &mut Window, cx: &mut App| (self.render)(ix, window, cx);
        if replay {
            window.lay_out_item(&items, ix, space, &mut render, cx)
        } else {
            window.build_item(&items, ix, space, &mut render, cx)
        }
    }
}

impl Element for Stack {
    type RequestLayoutState = Vec<(usize, RecordedItem)>;
    type PrepaintState = Vec<RecordedItem>;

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
    ) -> (LayoutId, Self::RequestLayoutState) {
        let laid_out = self.state.borrow().laid_out.clone();
        let items = laid_out.map(|ix| (ix, self.lay_out(ix, true, window, cx))).collect();
        let mut style = Style::default();
        style.size = size(px(180.).into(), px(item_top(ITEMS)).into());
        (window.request_layout(style, [], cx), items)
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        laid_out: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let (top, bottom) = (px(VIEW_TOP - MARGIN), px(VIEW_TOP + VIEW_HEIGHT + MARGIN));
        let mut items = Vec::new();
        let mut range = None;
        for ix in 0..ITEMS {
            let origin = bounds.origin + point(px(0.), px(item_top(ix)));
            if origin.y + px(item_height(ix)) <= top || origin.y >= bottom {
                continue;
            }
            range = Some(range.map_or(ix, |(start, _)| start)).map(|start: usize| (start, ix + 1));
            let mut item = match laid_out.iter().position(|(laid_out, _)| *laid_out == ix) {
                Some(position) => laid_out.swap_remove(position).1,
                None => self.lay_out(ix, true, window, cx),
            };
            if !window.prepaint_item(&mut item, origin, cx) {
                item = self.lay_out(ix, false, window, cx);
                assert!(window.prepaint_item(&mut item, origin, cx), "a built item prepaints");
            }
            // Laid out on whole device pixels.
            let height = item.size().height;
            assert!((height - px(item_height(ix))).abs() < px(1.), "item {ix} is {height:?} tall");
            items.push(item);
        }
        let (start, end) = range.unwrap_or_default();
        self.state.borrow_mut().laid_out = start..end;
        items
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        items: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        for item in items {
            window.paint_item(item, cx);
        }
    }
}

/// Draws the stack scrolled inside a clip.
struct Host {
    stack: Entity<StackView>,
    /// Drawn beside the stack, for a frame to have something to build that
    /// leaves the stack alone.
    side: Entity<Badge>,
    /// Draws the stack as a cached view, laid out by the size given for it.
    cached: bool,
    scroll: f32,
}

impl Render for Host {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let stack = crate::AnyView::from(self.stack.clone());
        let stack = if self.cached {
            stack.cached(crate::StyleRefinement::default().w(px(180.)).h(px(item_top(ITEMS)))).into_any_element()
        } else {
            stack.into_any_element()
        };
        div().size_full().relative().child(
            div()
                .absolute()
                .top(px(VIEW_TOP))
                .left(px(10.))
                .w(px(180.))
                .h(px(VIEW_HEIGHT))
                .overflow_hidden()
                .child(div().absolute().top(px(-self.scroll)).child(stack)),
        )
        .child(div().absolute().top_0().left(px(300.)).child(self.side.clone()))
    }
}

struct Fixture {
    windows: [WindowHandle<Host>; 2],
    calls: [Calls; 2],
}

fn fixture(cx: &mut TestAppContext) -> Fixture {
    fixture_with(true, false, cx)
}

/// `badges`: whether every fourth item has a view in it; `cached`: whether
/// the stack is a cached view.
fn fixture_with(badges: bool, cached: bool, cx: &mut TestAppContext) -> Fixture {
    cx.update(|cx| {
        cx.set_view_retention(true);
        cx.set_item_replay(true);
    });
    let calls = [Calls::default(), Calls::default()];
    let windows = [0, 1].map(|window| {
        let calls = calls[window].clone();
        cx.add_window(move |_, cx| {
            let paragraphs = (0..ITEMS)
                .map(|ix| cx.new(|_| Paragraph { words: ix, ..Default::default() }))
                .collect();
            let badges = (0..if badges { ITEMS } else { 0 }).map(|ix| cx.new(|_| Badge { ix })).collect();
            let state = Rc::new(RefCell::new(StackState { items: RecordedItems::new(), laid_out: 0..0 }));
            Host {
                stack: cx.new(|_| StackView { state, paragraphs, badges, accent: 0, calls }),
                side: cx.new(|_| Badge { ix: 0 }),
                cached,
                scroll: 0.,
            }
        })
    });
    Fixture { windows, calls }
}

impl Fixture {
    /// Draws both windows, the second from scratch, checks that they show the
    /// same, and returns the first's work and the items its closure was
    /// called for since the last call.
    fn draw_matching(&self, cx: &mut TestAppContext, what: &str) -> (FrameWorkStats, Vec<usize>) {
        let (retained, work) = cx
            .update_window(self.windows[0].into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let work = window.frame_work_stats();
                window.reset_frame_work_stats(false);
                (describe_frame(window), work)
            })
            .unwrap();
        let from_scratch = cx
            .update_window(self.windows[1].into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                describe_frame(window)
            })
            .unwrap();
        if let Some(difference) = first_difference(&retained, &from_scratch) {
            let only = |a: &[String], b: &[String]| -> Vec<String> {
                a.iter().filter(|line| !b.contains(line)).cloned().collect()
            };
            panic!(
                "{what}: {difference}\nonly drawn again: {:#?}\nonly from scratch: {:#?}",
                only(&retained, &from_scratch),
                only(&from_scratch, &retained)
            );
        }
        (work, std::mem::take(&mut *self.calls[0].built.borrow_mut()))
    }

    fn settle(&self, cx: &mut TestAppContext) {
        self.move_mouse(cx, point(px(500.), px(500.)));
        self.draw_matching(cx, "first frame");
        self.draw_matching(cx, "second frame");
    }

    fn scroll_by(&self, cx: &mut TestAppContext, by: f32) {
        for window in self.windows {
            window
                .update(cx, |host, _, cx| {
                    host.scroll = (host.scroll + by).clamp(0., item_top(ITEMS) - VIEW_HEIGHT);
                    cx.notify();
                })
                .unwrap();
        }
    }

    fn move_mouse(&self, cx: &mut TestAppContext, position: Point<Pixels>) {
        for window in self.windows {
            cx.update_window(window.into(), |_, window, cx| {
                window.dispatch_event(
                    crate::PlatformInput::MouseMove(crate::MouseMoveEvent {
                        position,
                        pressed_button: None,
                        modifiers: Modifiers::default(),
                    }),
                    cx,
                );
            })
            .unwrap();
        }
    }

    fn click(&self, cx: &mut TestAppContext, position: Point<Pixels>) {
        for window in self.windows {
            cx.update_window(window.into(), |_, window, cx| {
                window.dispatch_event(
                    crate::PlatformInput::MouseDown(crate::MouseDownEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }),
                    cx,
                );
            })
            .unwrap();
        }
    }

    fn update_stacks(&self, cx: &mut TestAppContext, update: impl Fn(&mut StackView, &mut Context<StackView>)) {
        for window in self.windows {
            let stack = window.read_with(cx, |host, _| host.stack.clone()).unwrap();
            stack.update(cx, |stack, cx| update(stack, cx));
        }
    }

    fn update_side(&self, cx: &mut TestAppContext) {
        for window in self.windows {
            let side = window.read_with(cx, |host, _| host.side.clone()).unwrap();
            side.update(cx, |side, cx| {
                side.ix += 1;
                cx.notify();
            });
        }
    }

    /// How many records the first window's last frame holds.
    fn records(&self, cx: &mut TestAppContext) -> usize {
        cx.update_window(self.windows[0].into(), |_, window, _| {
            window.rendered_frame.retained_views.records.len()
        })
        .unwrap()
    }

    fn update_paragraph(&self, cx: &mut TestAppContext, ix: usize, update: impl Fn(&mut Paragraph)) {
        self.update_stacks(cx, |stack, cx| {
            stack.paragraphs[ix].update(cx, |paragraph, cx| {
                update(paragraph);
                cx.notify();
            });
        });
    }
}

fn context(seed: u64) -> TestAppContext {
    super::super::layout_retention_tests::text_system_context_with_ink_in_font_bounds(seed)
}

/// Scrolled, the items nothing changed for are drawn again without calling
/// their closure, also the ones cut by the edge they leave by. The ones
/// coming into view past an edge are built: what they drew was culled.
#[test]
fn scrolled_items_are_drawn_again_and_edges_are_complete() {
    let mut cx = context(0);
    let fixture = fixture(&mut cx);
    fixture.settle(&mut cx);
    let mut replayed = 0;
    let mut built_items = 0;
    for (step, by) in [30., 30., 30., 7., -30., -30., 120., -7., 1., 1., 240., -240.].into_iter().enumerate() {
        fixture.scroll_by(&mut cx, by);
        let (work, built) = fixture.draw_matching(&mut cx, &format!("scroll {step} by {by}"));
        assert!(work.items_replayed > 0, "scroll {step} by {by}: {work:?}");
        assert_eq!(work.items_built, built.len() as u64, "every item built is recorded");
        replayed += work.items_replayed;
        built_items += work.items_built;
    }
    assert!(replayed > built_items / 2, "{replayed} drawn again, {built_items} built");
}

/// With item replay off, or once told that they changed, all are built.
#[test]
fn items_are_built_when_told_to_or_when_off() {
    let mut cx = context(0);
    let fixture = fixture(&mut cx);
    fixture.settle(&mut cx);
    fixture.update_stacks(&mut cx, |stack, _| stack.state.borrow().items.changed());
    fixture.scroll_by(&mut cx, 5.);
    let (work, built) = fixture.draw_matching(&mut cx, "changed");
    assert_eq!(work.items_replayed, 0, "{work:?}");
    assert!(!built.is_empty());
    cx.update(|cx| cx.set_item_replay(false));
    fixture.draw_matching(&mut cx, "off");
    fixture.scroll_by(&mut cx, 5.);
    let (work, built) = fixture.draw_matching(&mut cx, "scrolled while off");
    assert_eq!((work.items_replayed, work.items_built), (0, 0), "{work:?}");
    assert!(!built.is_empty());
}

/// An item under the pointer draws its hover, and its group's, wherever a
/// scroll takes it: an item moving under the pointer lights up, and the one
/// it leaves goes back.
#[test]
fn hover_follows_the_pointer_over_moved_items() {
    let mut cx = context(0);
    let fixture = fixture(&mut cx);
    fixture.settle(&mut cx);
    fixture.move_mouse(&mut cx, point(px(60.), px(VIEW_TOP + 100.)));
    fixture.draw_matching(&mut cx, "hovered");
    let mut replayed = 0;
    for (step, by) in [2., 3., 30., 30., -4., 45., -90., 1.].into_iter().enumerate() {
        fixture.scroll_by(&mut cx, by);
        let (work, _) = fixture.draw_matching(&mut cx, &format!("hovered, scroll {step} by {by}"));
        replayed += work.items_replayed;
    }
    assert!(replayed > 0);
    fixture.move_mouse(&mut cx, point(px(60.), px(VIEW_TOP + 30.)));
    fixture.draw_matching(&mut cx, "pointer moved to an item drawn moved");
}

/// A selection and a caret in an item move with it, and a change to either
/// is drawn in the frame that also moves the item.
#[test]
fn selection_and_caret_move_with_their_item() {
    let mut cx = context(0);
    let fixture = fixture(&mut cx);
    fixture.settle(&mut cx);
    fixture.update_paragraph(&mut cx, 2, |paragraph| paragraph.selected = 1..6);
    fixture.update_paragraph(&mut cx, 3, |paragraph| paragraph.caret = Some(4));
    fixture.draw_matching(&mut cx, "selected");
    fixture.scroll_by(&mut cx, 11.);
    let (work, built) = fixture.draw_matching(&mut cx, "selection and caret moved");
    assert!(work.items_replayed > 0 && !built.contains(&2), "{built:?} {work:?}");
    fixture.update_paragraph(&mut cx, 2, |paragraph| paragraph.selected = 3..9);
    fixture.scroll_by(&mut cx, 11.);
    let (_, built) = fixture.draw_matching(&mut cx, "selection extended while scrolling");
    assert!(built.contains(&2), "{built:?}");
    for step in 0..4 {
        fixture.update_paragraph(&mut cx, 3, |paragraph| {
            paragraph.caret = if paragraph.caret.is_some() { None } else { Some(4) };
        });
        fixture.scroll_by(&mut cx, 2.);
        fixture.draw_matching(&mut cx, &format!("caret blink {step} while scrolling"));
    }
}

/// A press lands on the item under the pointer after items were drawn moved,
/// not on the one that was there when its listeners were registered.
#[test]
fn a_press_lands_on_the_moved_item_under_it() {
    let mut cx = context(0);
    let fixture = fixture(&mut cx);
    fixture.settle(&mut cx);
    for by in [30., 50., -20., 75.] {
        fixture.scroll_by(&mut cx, by);
        fixture.draw_matching(&mut cx, "scrolled");
        fixture.click(&mut cx, point(px(60.), px(VIEW_TOP + 120.)));
        let clicked = fixture.calls.clone().map(|calls| std::mem::take(&mut *calls.clicked.borrow_mut()));
        assert_eq!(clicked[0].len(), 1);
        assert_eq!(clicked[0], clicked[1]);
        fixture.draw_matching(&mut cx, "pressed");
        fixture.move_mouse(&mut cx, point(px(500.), px(500.)));
        fixture.draw_matching(&mut cx, "pointer away");
    }
}

/// Random histories of scrolls by whole and fractional pixels, pointer
/// moves, presses, and changes to an item, a view in one and the view drawing
/// them draw what drawing from scratch draws, at scale factors 1, 1.25 and 2.
#[test]
fn random_histories_match_frames_drawn_from_scratch() {
    for seed in 0..24u64 {
        let mut replayed = 0;
        let mut cx = context(seed);
        let fixture = fixture_with(seed % 2 == 0, seed % 4 < 2, &mut cx);
        for window in fixture.windows {
            cx.test_window(window.into()).simulate_scale_factor_change([1.0, 1.25, 2.0][seed as usize % 3]);
        }
        let mut rng = StdRng::seed_from_u64(seed);
        fixture.draw_matching(&mut cx, "first frame");
        for step in 0..60 {
            let ix = rng.random_range(0..ITEMS / 3);
            let position = point(px(rng.random_range(0..220) as f32), px(rng.random_range(0..320) as f32));
            let mut what = String::new();
            // Half the steps change something in the frame that scrolls.
            if rng.random_bool(0.7) {
                let by = if rng.random_bool(0.8) {
                    rng.random_range(-90..120) as f32
                } else {
                    rng.random_range(-300..300) as f32 / 10.
                };
                fixture.scroll_by(&mut cx, by);
                what += &format!("scroll by {by} ");
            }
            // Often enough in a frame of its own, which leaves the stack be.
            if rng.random_bool(0.3) {
                fixture.update_side(&mut cx);
                what += "side ";
            }
            match rng.random_range(0..12) {
                0 | 1 => {
                    fixture.move_mouse(&mut cx, position);
                    what += &format!("mouse to {position:?}");
                }
                2 => {
                    fixture.click(&mut cx, position);
                    what += &format!("press at {position:?}");
                }
                3 => {
                    fixture.update_paragraph(&mut cx, ix, |paragraph| paragraph.words += 1);
                    what += &format!("words of {ix}");
                }
                4 => {
                    let start = rng.random_range(0..4);
                    fixture.update_paragraph(&mut cx, ix, |paragraph| paragraph.selected = start..start + 4);
                    what += &format!("selection in {ix}");
                }
                5 => {
                    fixture.update_paragraph(&mut cx, ix, |paragraph| {
                        paragraph.caret = if paragraph.caret.is_some() { None } else { Some(3) };
                    });
                    what += &format!("caret in {ix}");
                }
                6 if seed % 2 == 0 => {
                    fixture.update_stacks(&mut cx, |stack, cx| stack.badges[ix / 4 * 4].update(cx, |_, cx| cx.notify()));
                    what += &format!("badge {} notified", ix / 4 * 4);
                }
                7 => {
                    fixture.update_stacks(&mut cx, |stack, cx| {
                        stack.accent += 1;
                        cx.notify();
                    });
                    what += "accent";
                }
                // Drawn on a frame that something else asks for.
                8 => {
                    cx.update(|cx| cx.set_global(Tint(step)));
                    fixture.update_side(&mut cx);
                    what += "tint";
                }
                _ => {}
            }
            let (work, _) = fixture.draw_matching(&mut cx, &format!("seed {seed} step {step}: {what}"));
            replayed += work.items_replayed;
        }
        assert!(replayed > 0, "seed {seed} drew no item again");
    }
}

/// What the items are tinted by: read by each as it is built, and by nothing
/// around them. Nothing is notified when it changes.
struct Tint(usize);

impl crate::Global for Tint {}

/// A change to what only an item read is drawn also on a frame where a view
/// beside the stack is built, and the views around both are drawn again
/// around what changed.
#[test]
fn a_changed_item_is_built_beside_another_changed_view() {
    for (badges, cached) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut cx = context(0);
        let fixture = fixture_with(badges, cached, &mut cx);
        fixture.settle(&mut cx);
        for step in 0..3 {
            fixture.update_paragraph(&mut cx, 2, |paragraph| paragraph.words += 1);
            fixture.update_side(&mut cx);
            fixture.draw_matching(&mut cx, &format!("item and side changed, {step}, badges {badges}, cached {cached}"));
            fixture.update_side(&mut cx);
            fixture.draw_matching(&mut cx, &format!("side changed, {step}, badges {badges}, cached {cached}"));
            cx.update(|cx| cx.set_global(Tint(step + 1)));
            fixture.update_side(&mut cx);
            fixture.draw_matching(&mut cx, &format!("tint and side changed, {step}, badges {badges}, cached {cached}"));
        }
    }
}

/// A frame that leaves the stack alone holds no record for each of its items,
/// and the next that scrolls it still finds them.
#[test]
fn items_of_a_view_left_alone_cost_its_frames_nothing() {
    let mut cx = context(0);
    let fixture = fixture_with(false, false, &mut cx);
    fixture.settle(&mut cx);
    let leave_alone = |cx: &mut TestAppContext| {
        for _ in 0..3 {
            fixture.update_side(cx);
            let (work, built) = fixture.draw_matching(cx, "side changed");
            assert_eq!((work.items_built, work.items_replayed, built.len()), (0, 0, 0), "{work:?}");
        }
        fixture.records(cx)
    };
    let alone = leave_alone(&mut cx);
    fixture.update_paragraph(&mut cx, 3, |paragraph| paragraph.selected = 1..6);
    let (_, built) = fixture.draw_matching(&mut cx, "an item set aside changed");
    assert!(built.contains(&3), "{built:?}");
    assert_eq!(leave_alone(&mut cx), alone);
    for (step, by) in [30., 2., -30.].into_iter().enumerate() {
        fixture.scroll_by(&mut cx, by);
        let (work, _) = fixture.draw_matching(&mut cx, &format!("scroll {step} after a pause"));
        assert!(work.items_replayed > work.items_built, "scroll {step}: {work:?}");
        let with_items = fixture.records(&mut cx);
        assert!(alone + 5 < with_items, "{alone} records with the stack alone, {with_items} with its items");
        fixture.update_side(&mut cx);
        fixture.draw_matching(&mut cx, "side changed between scrolls");
    }
}

/// What a [`Column`] is drawn by that no draw reads: nothing tells it when
/// this changes.
#[derive(Clone)]
struct ColumnState {
    items: RecordedItems,
    width: Rc<Cell<f32>>,
    font_size: Rc<Cell<f32>>,
    forget: Rc<Cell<Option<usize>>>,
}

/// Items one below the other, each as tall as its text in the column's width
/// and in the font it inherits.
struct Column(ColumnState);

const COLUMN_ITEMS: usize = 12;

impl Column {
    fn lay_out(&self, ix: usize, replay: bool, window: &mut Window, cx: &mut App) -> RecordedItem {
        let space = size(AvailableSpace::Definite(px(self.0.width.get())), AvailableSpace::MinContent);
        let mut render = |_: &mut Window, _: &mut App| {
            div()
                .w_full()
                .bg(PALETTE[ix % PALETTE.len()])
                .child(SharedString::from(format!("{ix}: {}", WORDS[1])))
                .into_any_element()
        };
        if replay {
            window.lay_out_item(&self.0.items, ix, space, &mut render, cx)
        } else {
            window.build_item(&self.0.items, ix, space, &mut render, cx)
        }
    }
}

impl Element for Column {
    type RequestLayoutState = Vec<RecordedItem>;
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
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut items: Vec<_> = (0..COLUMN_ITEMS).map(|ix| self.lay_out(ix, true, window, cx)).collect();
        if let Some(ix) = self.0.forget.take() {
            items[ix].forget();
        }
        let mut style = Style::default();
        style.size = size(px(self.0.width.get()).into(), px(600.).into());
        (window.request_layout(style, [], cx), items)
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        items: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) {
        // Placed by the sizes they were laid out at, all known by now.
        let mut top = bounds.origin.y;
        for (ix, item) in items.iter_mut().enumerate() {
            let origin = point(bounds.origin.x, top);
            top += item.size().height;
            if !window.prepaint_item(item, origin, cx) {
                *item = self.lay_out(ix, false, window, cx);
                assert!(window.prepaint_item(item, origin, cx), "a built item prepaints");
            }
        }
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        items: &mut Self::RequestLayoutState,
        _: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        for item in items {
            window.paint_item(item, cx);
        }
    }
}

struct ColumnView(ColumnState);

impl Render for ColumnView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().h(px(600.)).text_size(px(self.0.font_size.get())).child(Column(self.0.clone()))
    }
}

struct ColumnHost {
    column: Entity<ColumnView>,
    top: f32,
}

impl Render for ColumnHost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().relative().child(
            div()
                .absolute()
                .top(px(40.))
                .left(px(10.))
                .w(px(200.))
                .h(px(300.))
                .overflow_hidden()
                .child(div().absolute().top(px(self.top)).w(px(200.)).child(self.column.clone())),
        )
    }
}

fn column_windows(cx: &mut TestAppContext) -> ([WindowHandle<ColumnHost>; 2], [ColumnState; 2]) {
    cx.update(|cx| {
        cx.set_view_retention(true);
        cx.set_item_replay(true);
    });
    let states = [(); 2].map(|()| ColumnState {
        items: RecordedItems::new(),
        width: Rc::new(Cell::new(180.)),
        font_size: Rc::new(Cell::new(12.)),
        forget: Rc::default(),
    });
    let windows = states.clone().map(|state| {
        cx.add_window(move |_, cx| ColumnHost { column: cx.new(|_| ColumnView(state)), top: 0. })
    });
    (windows, states)
}

/// Draws the column at `top` in both windows, the second from scratch, and
/// returns the first's work.
fn draw_columns(windows: &[WindowHandle<ColumnHost>; 2], top: f32, what: &str, cx: &mut TestAppContext) -> FrameWorkStats {
    let [(replayed, work), (from_scratch, _)] = [0, 1].map(|window| {
        windows[window]
            .update(cx, |host, _, cx| {
                host.top = top;
                cx.notify();
            })
            .unwrap();
        cx.update_window(windows[window].into(), |_, view, cx| {
            if window == 1 {
                view.refresh();
            }
            view.draw(cx).clear(cx);
            let work = view.frame_work_stats();
            view.reset_frame_work_stats(false);
            (describe_frame(view), work)
        })
        .unwrap()
    });
    if let Some(difference) = first_difference(&replayed, &from_scratch) {
        panic!("{what}: {difference}");
    }
    work
}

/// Laid out in another width, the items are built at their new height
/// without their owner telling of it.
#[test]
fn items_in_another_width_are_built() {
    let mut cx = context(0);
    let (windows, states) = column_windows(&mut cx);
    for top in [0., -10., -20.] {
        draw_columns(&windows, top, "scrolled", &mut cx);
    }
    let work = draw_columns(&windows, -30., "scrolled again", &mut cx);
    assert!(work.items_replayed > 0, "{work:?}");
    states.iter().for_each(|state| state.width.set(60.));
    let work = draw_columns(&windows, -40., "narrower", &mut cx);
    assert_eq!((work.items_replayed, work.items_built), (0, COLUMN_ITEMS as u64), "{work:?}");
    let work = draw_columns(&windows, -50., "scrolled while narrow", &mut cx);
    assert!(work.items_replayed > 0, "{work:?}");
}

/// Inheriting another font, though nothing told the view of it, the items
/// are built before the ones below are placed by their height.
#[test]
fn items_inheriting_another_font_are_built() {
    let mut cx = context(0);
    let (windows, states) = column_windows(&mut cx);
    for top in [0., -10., -20.] {
        draw_columns(&windows, top, "scrolled", &mut cx);
    }
    states.iter().for_each(|state| state.font_size.set(24.));
    let work = draw_columns(&windows, -30., "in a larger font", &mut cx);
    assert_eq!((work.items_replayed, work.items_built), (0, COLUMN_ITEMS as u64), "{work:?}");
    let work = draw_columns(&windows, -40., "scrolled in it", &mut cx);
    assert!(work.items_replayed > 0, "{work:?}");
}

/// An item forgotten once it was to be drawn again is built on that frame,
/// and the ones around it are not.
#[test]
fn a_forgotten_item_is_built_at_once() {
    let mut cx = context(0);
    let (windows, states) = column_windows(&mut cx);
    for top in [0., -10., -20.] {
        draw_columns(&windows, top, "scrolled", &mut cx);
    }
    let before = draw_columns(&windows, -21., "nothing forgotten", &mut cx);
    states[0].forget.set(Some(4));
    let work = draw_columns(&windows, -22., "one forgotten", &mut cx);
    assert_eq!((work.items_replayed, work.items_built), (before.items_replayed - 1, before.items_built + 1), "{work:?}");
}

/// A list of rows that each hold a [`Column`], or none of them.
struct ColumnList {
    list: crate::ListState,
    column: Option<ColumnState>,
}

impl Render for ColumnList {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let column = self.column.clone();
        crate::list(self.list.clone(), move |ix, _, _| match &column {
            Some(column) if ix == 0 => div().h(px(600.)).child(Column(column.clone())).into_any_element(),
            _ => div().h(px(600.)).w(px(180.)).bg(PALETTE[ix % PALETTE.len()]).into_any_element(),
        })
        .w(px(180.))
        .h(px(300.))
    }
}

/// Only a list with recorded items in its rows scrolls by whole device
/// pixels for them; any other list keeps the scroll it is given.
#[test]
fn only_a_list_holding_items_scrolls_by_device_pixels() {
    let mut cx = context(0);
    let (_, [state, _]) = column_windows(&mut cx);
    for (column, scrolled) in [(Some(state), px(-7.5)), (None, px(-7.3))] {
        let list = crate::ListState::new(4, crate::ListAlignment::Top, px(100.));
        let window = cx.add_window({
            let list = list.clone();
            move |_, _| ColumnList { list, column }
        });
        for frame in 0..3 {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                if frame == 1 {
                    window.dispatch_event(
                        crate::PlatformInput::Scroll(crate::ScrollEvent {
                            position: point(px(60.), px(60.)),
                            delta: crate::ScrollDelta::Pixels(point(px(0.), px(-7.3))),
                            modifiers: Modifiers::default(),
                            touch_phase: crate::TouchPhase::Moved,
                            is_momentum: false,
                            source: crate::ScrollSource::Pointer,
                            wheel_notches: None,
                        }),
                        cx,
                    );
                }
            })
            .unwrap();
        }
        assert_eq!(list.scroll_px_offset_for_scrollbar().y, scrolled);
    }
}
