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
    ink: Ink,
    /// How far past its own sides the stack paints, if not as far as it
    /// prepaints.
    paint_reach: Rc<Cell<Option<f32>>>,
}

/// What the items draw past their bounds.
#[derive(Clone, Copy, PartialEq)]
enum Ink {
    None,
    /// Past the left and right edges, as letters, links and shadows do.
    Sides,
    /// Past the top and bottom edges too.
    AllAround,
}

/// Draws past the sides of an item: a quad with a shadow, a sliver wholly
/// outside, a link, an image and a clip with something in it.
fn side_ink(ix: usize, image: std::sync::Arc<crate::RenderImage>) -> impl IntoElement {
    let at = |top: f32| div().absolute().top(px(top));
    div()
        .absolute()
        .top_0()
        .left_0()
        .size_full()
        .child(at(12.).left(px(-5.)).w(px(12.)).h(px(8.)).bg(PALETTE[1]).shadow(vec![crate::BoxShadow {
            color: PALETTE[0],
            offset: point(px(-1.), px(0.)),
            blur_radius: px(2.),
            spread_radius: px(1.),
            inset: false,
        }]))
        .child(at(20.).left(px(-6.)).w(px(2.)).h(px(4.)).bg(PALETTE[3]))
        .child(
            at(0.)
                .id(("link", ix))
                .left(px(-3.))
                .line_height(px(16.))
                .underline()
                .hover(|style| style.bg(PALETTE[2]))
                .child("link"),
        )
        .child(at(8.).right(px(-6.)).child(crate::img(crate::ImageSource::Render(image)).size(px(14.))))
        .child(
            at(24.).right(px(-8.)).w(px(30.)).h(px(12.)).rounded(px(4.)).overflow_hidden().child(
                div()
                    .id(("clipped", ix))
                    .absolute()
                    .left(px(10.))
                    .w(px(40.))
                    .h(px(12.))
                    .bg(PALETTE[ix % PALETTE.len()])
                    .hover(|style| style.bg(PALETTE[3])),
            ),
        )
}

impl Render for StackView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let paragraphs = self.paragraphs.clone();
        let badges = self.badges.clone();
        let accent = self.accent;
        let calls = self.calls.clone();
        let ink = self.ink;
        let image = std::sync::Arc::new(crate::RenderImage::for_test(1, 4, 4));
        div().w(px(180.)).child(Stack {
            state: self.state.clone(),
            paint_reach: self.paint_reach.clone(),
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
                    // The test's glyphs reach well below their line: with ink, not
                    // below the item too.
                    .line_height(px(if ink == Ink::None { 36. } else { 18. }))
                    .map(|item| if ink == Ink::None { item.overflow_hidden() } else { item.whitespace_nowrap() })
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
                    .when(ink == Ink::None && ix % 7 == 3, |item| item.child(sticky_marker()))
                    .when(ink != Ink::None, |item| item.child(side_ink(ix, image.clone())))
                    .when(ink == Ink::AllAround, |item| {
                        item.child(div().absolute().top(px(-5.)).bottom(px(-5.)).left(px(90.)).w(px(3.)).bg(PALETTE[0]))
                            .child(div().absolute().top(px(-5.)).left(px(95.)).w(px(3.)).h(px(2.)).bg(PALETTE[1]))
                    })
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
    paint_reach: Rc<Cell<Option<f32>>>,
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
        bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        items: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let mask = self.paint_reach.get().map(|reach| crate::ContentMask {
            bounds: Bounds {
                origin: bounds.origin - point(px(reach), px(0.)),
                size: bounds.size + size(px(2. * reach), px(0.)),
            },
        });
        window.with_content_mask(mask, |window| {
            for item in items {
                window.paint_item(item, cx);
            }
        });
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
    /// How far the stack is scrolled to the side.
    aside: f32,
    clip_left: f32,
    clip_width: f32,
    /// The radius of the clip's corners.
    corners: f32,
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
                .left(px(self.clip_left))
                .w(px(self.clip_width))
                .h(px(VIEW_HEIGHT))
                .rounded(px(self.corners))
                .overflow_hidden()
                .child(div().absolute().top(px(-self.scroll)).left(px(-self.aside)).child(stack)),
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
    fixture_drawing(Ink::None, badges, cached, cx)
}

fn fixture_drawing(ink: Ink, badges: bool, cached: bool, cx: &mut TestAppContext) -> Fixture {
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
                stack: cx.new(|_| StackView { state, paragraphs, badges, accent: 0, calls, ink, paint_reach: Rc::default() }),
                side: cx.new(|_| Badge { ix: 0 }),
                cached,
                scroll: 0.,
                aside: 0.,
                clip_left: 10.,
                clip_width: 180.,
                corners: 0.,
            }
        })
    });
    Fixture { windows, calls }
}

/// The hitboxes under each point of a grid that is finer at the clip's edges
/// and corners, by their place in the frame.
fn hits(window: &Window) -> Vec<(f32, f32, Vec<usize>)> {
    let frame = &window.rendered_frame;
    let mut hits = Vec::new();
    for x in [2., 6., 10., 11., 14., 18., 60., 150., 180., 187., 189., 191., 196.] {
        for y in [0., 25., 28., 33., 60., 100., 140., 200., 250., 276., 281., 283., 290.] {
            let ids = frame.hit_test(point(px(x), px(y))).ids;
            let places = ids.iter().filter_map(|id| frame.hitboxes.iter().position(|hitbox| hitbox.id == *id));
            hits.push((x, y, places.collect()));
        }
    }
    hits
}

impl Fixture {
    /// Draws both windows, the second from scratch, checks that they show the
    /// same, and returns the first's work and the items its closure was
    /// called for since the last call.
    fn draw_matching(&self, cx: &mut TestAppContext, what: &str) -> (FrameWorkStats, Vec<usize>) {
        let (retained, retained_hits, work) = cx
            .update_window(self.windows[0].into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let work = window.frame_work_stats();
                window.reset_frame_work_stats(false);
                (describe_frame(window), hits(window), work)
            })
            .unwrap();
        let (from_scratch, hits_from_scratch) = cx
            .update_window(self.windows[1].into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                (describe_frame(window), hits(window))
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
        assert_eq!(retained_hits, hits_from_scratch, "{what}");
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

    fn update_hosts(&self, cx: &mut TestAppContext, update: impl Fn(&mut Host)) {
        for window in self.windows {
            window
                .update(cx, |host, _, cx| {
                    update(host);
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
    random_histories(0..24, Ink::None);
}

/// The same, of items that draw past their sides, in a clip that is square
/// or rounded, that they also scroll sideways in and that changes its width and
/// the radius of its corners.
#[test]
fn random_histories_of_ink_past_the_clip_match_frames_drawn_from_scratch() {
    random_histories(0..18, Ink::Sides);
}

fn random_histories(seeds: Range<u64>, ink: Ink) {
    for seed in seeds {
        let mut replayed = 0;
        let mut cx = context(seed);
        let fixture = fixture_drawing(ink, seed % 2 == 0, seed % 4 < 2, &mut cx);
        if ink != Ink::None && seed % 6 < 3 {
            fixture.update_hosts(&mut cx, |host| host.corners = 24.);
        }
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
            if ink != Ink::None && rng.random_bool(0.25) {
                let aside = [0., 0., -2., -5., 4., -100., -150.][rng.random_range(0..7)];
                fixture.update_hosts(&mut cx, |host| host.aside = aside);
                what += &format!("aside to {aside} ");
            }
            if ink != Ink::None && rng.random_bool(0.25) {
                let width = [180., 180., 183., 190., 170.][rng.random_range(0..5)];
                fixture.update_hosts(&mut cx, |host| host.clip_width = width);
                what += &format!("clip {width} wide ");
            }
            if ink != Ink::None && seed % 6 < 3 && rng.random_bool(0.25) {
                let corners = [24., 16., 8., 0.][rng.random_range(0..4)];
                fixture.update_hosts(&mut cx, |host| host.corners = corners);
                what += &format!("corners {corners} ");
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

/// Ink past the sides of the clip is no reason to build an item that is
/// scrolled up or down: as many are drawn again as of items without any.
#[test]
fn ink_past_the_sides_is_drawn_again() {
    let mut cx = context(0);
    let [with_ink, without] = [Ink::Sides, Ink::None].map(|ink| {
        let fixture = fixture_drawing(ink, false, false, &mut cx);
        fixture.settle(&mut cx);
        [30., 30., 7., -30., 120., 1., -90.].map(|by| {
            fixture.scroll_by(&mut cx, by);
            let (work, _) = fixture.draw_matching(&mut cx, &format!("scrolled by {by}"));
            assert!(work.items_replayed > 0, "{work:?}");
            work.items_built
        })
    });
    // The items without ink have a marker placed by the clip, which has them
    // built at the edges they leave by.
    for (ink, none) in with_ink.into_iter().zip(without) {
        assert!(ink <= none, "{with_ink:?} built, {without:?} without ink");
    }
}

/// Ink that a sideways scroll or a wider clip brings into view is drawn, and
/// what a narrower clip cuts off is not, also while scrolling up or down.
#[test]
fn ink_past_the_sides_shows_once_the_clip_stands_elsewhere() {
    for (corners, scale) in [(0., 1.), (0., 1.25), (0., 2.), (24., 1.), (24., 2.)] {
        let mut cx = context(0);
        let fixture = fixture_drawing(Ink::Sides, false, false, &mut cx);
        for window in fixture.windows {
            cx.test_window(window.into()).simulate_scale_factor_change(scale);
        }
        fixture.update_hosts(&mut cx, |host| host.corners = corners);
        fixture.settle(&mut cx);
        for (step, (aside, width, by)) in [
            (-4., 180., 0.),
            (0., 180., 20.),
            (-8., 180., 20.),
            (-4., 190., -20.),
            (-8., 200., 10.),
            (0., 180., 10.),
            (0., 186., 0.),
            (0., 192., 20.),
            (0., 183., 20.),
            (0., 176., -10.),
            (0., 190., -10.),
        ]
        .into_iter()
        .enumerate()
        {
            fixture.update_hosts(&mut cx, |host| (host.aside, host.clip_width) = (aside, width));
            fixture.scroll_by(&mut cx, by);
            fixture.draw_matching(&mut cx, &format!("corners {corners}, scale {scale}, step {step}"));
        }
        // Only the clip's left edge moves, the stack staying where it is.
        for (left, by) in [(10., 0.), (2., 0.), (10., 10.), (2., 10.), (6., -10.)] {
            fixture.update_hosts(&mut cx, |host| {
                (host.clip_left, host.clip_width, host.aside) = (left, 190. - left, left - 10.);
            });
            fixture.scroll_by(&mut cx, by);
            fixture.draw_matching(&mut cx, &format!("corners {corners}, scale {scale}, left edge at {left}"));
        }
    }
}

/// Ink past the top of an item in view, out of sight past the edge it scrolls
/// away from, comes into view.
#[test]
fn ink_past_the_top_and_bottom_comes_into_view() {
    for scale in [1., 1.25, 2.] {
        let mut cx = context(0);
        let fixture = fixture_drawing(Ink::AllAround, false, false, &mut cx);
        for window in fixture.windows {
            cx.test_window(window.into()).simulate_scale_factor_change(scale);
        }
        fixture.settle(&mut cx);
        // Item 2 stands at the top edge, its ink cut off by it.
        fixture.scroll_by(&mut cx, item_top(2));
        fixture.draw_matching(&mut cx, "at the top edge");
        for (step, by) in [-2., -8., -20.].into_iter().enumerate() {
            fixture.scroll_by(&mut cx, by);
            fixture.draw_matching(&mut cx, &format!("scale {scale}, step {step} by {by}"));
        }
    }
}

/// An item beside the clip, only its ink inside it, is built when more of
/// that ink comes into view past the edge it is scrolled along.
#[test]
fn ink_of_an_item_beside_the_clip_comes_into_view() {
    let mut cx = context(0);
    let fixture = fixture_drawing(Ink::Sides, false, false, &mut cx);
    // Item 5 reaches past the bottom edge, some of its ink above it.
    fixture.update_hosts(&mut cx, |host| (host.aside, host.scroll) = (-181., 10.));
    fixture.settle(&mut cx);
    for by in [6., 2.] {
        fixture.scroll_by(&mut cx, by);
        fixture.draw_matching(&mut cx, &format!("beside the clip, by {by}"));
    }
}

/// Painted in another clip than it is prepainted in, an item is not known to
/// be clipped at its sides as it was.
#[test]
fn ink_past_a_clip_of_the_paint_alone_comes_into_view() {
    let mut cx = context(0);
    let fixture = fixture_drawing(Ink::Sides, false, false, &mut cx);
    // Nothing is told of it: an update of the stack would have it all built.
    let reaches = fixture.windows.map(|window| {
        window.read_with(&cx, |host, cx| host.stack.read(cx).paint_reach.clone()).unwrap()
    });
    let reach = |reach: Option<f32>| reaches.iter().for_each(|cell| cell.set(reach));
    fixture.update_hosts(&mut cx, |host| (host.aside, host.clip_width) = (-10., 200.));
    reach(Some(2.));
    fixture.settle(&mut cx);
    for (step, (paint_reach, by)) in
        [(Some(2.), 10.), (Some(9.), 10.), (None, 10.), (Some(1.), -5.), (None, -5.)].into_iter().enumerate()
    {
        reach(paint_reach);
        fixture.scroll_by(&mut cx, by);
        fixture.draw_matching(&mut cx, &format!("step {step}, painted {paint_reach:?} past the stack"));
    }
}

/// In a clip with rounded corners, an item whose ink is cut off at the side
/// is built while it passes a corner, and drawn again between them.
#[test]
fn ink_past_the_sides_is_built_at_rounded_corners() {
    let mut cx = context(0);
    let fixture = fixture_drawing(Ink::Sides, false, false, &mut cx);
    fixture.settle(&mut cx);
    // Item 1 wholly in view, just below the top edge.
    fixture.scroll_by(&mut cx, item_top(1) - 4.);
    fixture.draw_matching(&mut cx, "square");
    fixture.scroll_by(&mut cx, 2.);
    let (_, built) = fixture.draw_matching(&mut cx, "square, scrolled");
    assert!(!built.contains(&1) && !built.contains(&3), "{built:?}");
    fixture.update_hosts(&mut cx, |host| host.corners = 24.);
    fixture.draw_matching(&mut cx, "rounded");
    fixture.scroll_by(&mut cx, 1.);
    let (_, built) = fixture.draw_matching(&mut cx, "rounded, scrolled");
    assert!(built.contains(&1) && !built.contains(&3), "{built:?}");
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
