//! Views that read versioned state which changes after they were found
//! unchanged, in the frame that draws them: a list measures its rows as it is
//! prepainted, and a scrollbar after it reads the length that gave.

use super::{describe_frame, first_difference};
use crate::{
    Context, Entity, ListAlignment, ListState, Pixels, TestAppContext, Window, WindowHandle, bounds,
    canvas, div, fill, list, prelude::*, px, rgb, size,
};
use std::{cell::Cell, rc::Rc};

struct Row(f32);

impl Render for Row {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().w(px(50.)).h(px(self.0))
    }
}

struct Rows {
    list: ListState,
    row: Entity<Row>,
}

impl Render for Rows {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let row = self.row.clone();
        list(self.list.clone(), move |ix, _, _| match ix {
            0 => row.clone().into_any_element(),
            _ => div().w(px(50.)).h(px(40.)).into_any_element(),
        })
        .w_full()
        .h(px(200.))
    }
}

/// Draws a thumb as long as the list as it is prepainted, or, `sized`, takes
/// up that much itself.
struct Bar {
    list: ListState,
    sized: bool,
    renders: Rc<Cell<usize>>,
}

impl Render for Bar {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.renders.set(self.renders.get() + 1);
        if self.sized {
            return div().w(px(8.)).h(length(&self.list)).bg(rgb(0x00ff00)).into_any_element();
        }
        div()
            .id("bar")
            .hover(|style| style.bg(rgb(0xffff00)))
            .child(thumb(&self.list))
            .into_any_element()
    }
}

fn length(list: &ListState) -> Pixels {
    list.max_offset_for_scrollbar().y / 100.
}

fn thumb(list: &ListState) -> impl IntoElement {
    let list = list.clone();
    canvas(
        move |place, _, _| bounds(place.origin, size(px(8.), length(&list))),
        |_, thumb, window, _| window.paint_quad(fill(thumb, rgb(0xff0000))),
    )
    .size(px(8.))
}

/// A list whose first row is as high as another list is long, and a bar that
/// reads this one.
struct Mirror {
    rows: Entity<MirrorRows>,
    bar: Entity<Bar>,
}

struct MirrorRows {
    of: ListState,
    list: ListState,
}

impl Render for MirrorRows {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let of = self.of.clone();
        list(self.list.clone(), move |ix, _, _| {
            let height = if ix == 0 { length(&of) } else { px(40.) };
            div().w(px(50.)).h(height).into_any_element()
        })
        .w_full()
        .h(px(60.))
    }
}

impl Render for Mirror {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().child(self.rows.clone()).child(self.bar.clone())
    }
}

/// A view around a bar that reads nothing itself.
struct Frame(Entity<Bar>);

impl Render for Frame {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().p(px(3.)).child(self.0.clone())
    }
}

struct Root {
    rows: Entity<Rows>,
    bars: Vec<Entity<Bar>>,
    framed: Entity<Frame>,
    mirror: Option<Entity<Mirror>>,
    /// Drawn by this view itself.
    own_thumb: Option<ListState>,
}

impl Render for Root {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .child(self.rows.clone())
            .children(self.bars.iter().cloned())
            .child(self.framed.clone())
            .children(self.mirror.clone())
            .children(self.own_thumb.as_ref().map(thumb))
            .child(div().size(px(4.)).bg(rgb(0x0000ff)))
    }
}

struct Fixture {
    window: WindowHandle<Root>,
    row: Entity<Row>,
    renders: Rc<Cell<usize>>,
    /// Last, to be dropped after the handles.
    cx: TestAppContext,
}

impl Fixture {
    /// `bars` bars side by side and one in a view of its own, settled.
    fn new(bars: usize, sized: bool, own_thumb: bool) -> Self {
        let mut cx = TestAppContext::single();
        cx.update(|cx| cx.set_view_retention(true));
        let list = ListState::new(100, ListAlignment::Top, px(0.)).measure_all();
        let renders = Rc::new(Cell::new(0));
        let row = cx.new(|_| Row(40.));
        let window = cx.add_window({
            let (row, renders) = (row.clone(), renders.clone());
            move |_, cx| {
                let mut bar = || {
                    let (list, renders) = (list.clone(), renders.clone());
                    cx.new(|_| Bar { list, sized, renders })
                };
                let bars = (0..bars).map(|_| bar()).collect();
                let framed = bar();
                Root {
                    mirror: None,
                    own_thumb: own_thumb.then(|| list.clone()),
                    rows: cx.new(|_| Rows { list, row }),
                    bars,
                    framed: cx.new(|_| Frame(framed)),
                }
            }
        });
        let mut fixture = Self { cx, window, row, renders };
        for _ in 0..4 {
            fixture.notify_root();
            fixture.frame();
        }
        fixture.rest();
        fixture
    }

    fn notify_root(&mut self) {
        self.window.update(&mut self.cx, |_, _, cx| cx.notify()).unwrap();
    }

    /// Draws a frame, and says what it shows.
    fn frame(&mut self) -> Vec<String> {
        self.cx
            .update_window(self.window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                describe_frame(window)
            })
            .unwrap()
    }

    /// What the frame shows drawn from scratch.
    fn from_scratch(&mut self) -> Vec<String> {
        self.cx
            .update_window(self.window.into(), |_, window, _| window.refreshing = true)
            .unwrap();
        self.frame()
    }

    /// Runs the frames the window asks for until it asks for none, and
    /// returns how many there were.
    fn rest(&mut self) -> usize {
        for frames in 0..10 {
            let asked = self
                .cx
                .update_window(self.window.into(), |_, window, cx| {
                    let callbacks = window.simulate_next_frame(cx);
                    callbacks > 0 || window.invalidator.is_dirty()
                })
                .unwrap();
            if !asked {
                return frames;
            }
            self.frame();
        }
        panic!("the window never comes to rest");
    }
}

fn assert_shows(shown: &[String], expected: &[String], when: &str) {
    if let Some(difference) = first_difference(shown, expected) {
        panic!("{when}: {difference}");
    }
}

/// Makes a row `height` high and draws one frame, in one update: a test's
/// app draws a dirty window by itself as an update ends.
fn change_and_draw(fixture: &mut Fixture, height: f32, notify_root: bool) -> Vec<String> {
    let row = fixture.row.clone();
    fixture
        .cx
        .update_window(fixture.window.into(), |root, window, cx| {
            row.update(cx, |row, cx| {
                row.0 = height;
                cx.notify();
            });
            if notify_root {
                cx.notify(root.entity_id());
            }
            window.draw(cx).clear(cx);
            describe_frame(window)
        })
        .unwrap()
}

/// Bars after a list whose row grew, then shrank, show its length in that
/// frame, whether the view around them is drawn again around the list or
/// built, and one of them inside a view that read nothing itself.
#[test]
fn a_view_reading_a_list_follows_what_the_list_measures_in_the_same_frame() {
    for bars in [0, 1, 2] {
        for notify_root in [false, true] {
            let mut fixture = Fixture::new(bars, false, false);
            for height in [90., 20., 400., 40.] {
                let shown = change_and_draw(&mut fixture, height, notify_root);
                let case = format!("{bars} bars, root notified {notify_root}, row {height}");
                let resting = {
                    let frames = fixture.rest();
                    assert!(frames <= 1, "{case}: {frames} frames after the change");
                    fixture.frame()
                };
                let expected = fixture.from_scratch();
                assert_shows(&shown, &expected, &case);
                assert_shows(&resting, &expected, &format!("{case}, at rest"));
                fixture.frame();
            }
        }
    }
}

/// A view that takes up another size for what it read is drawn at the size it
/// was given, and the window asks for the frame that lays it out anew.
#[test]
fn a_view_that_changes_size_for_a_late_change_is_laid_out_in_the_next_frame() {
    for notify_root in [false, true] {
        let mut fixture = Fixture::new(2, true, false);
        for height in [900., 40.] {
            change_and_draw(&mut fixture, height, notify_root);
            let frames = fixture.rest();
            assert!((1..=3).contains(&frames), "{frames} frames after the change");
            let resting = fixture.frame();
            let expected = fixture.from_scratch();
            assert_shows(&resting, &expected, &format!("root notified {notify_root}, row {height}"));
            fixture.frame();
        }
    }
}

/// A view that reads the list itself, drawn again around it, cannot be built
/// any more once the list was prepainted: the window asks for one more frame.
#[test]
fn a_view_reading_a_list_nested_in_it_follows_in_the_next_frame() {
    let mut fixture = Fixture::new(1, false, true);
    for height in [90., 20.] {
        change_and_draw(&mut fixture, height, false);
        assert_eq!(fixture.rest(), 1, "one more frame for a row {height} high");
        let resting = fixture.frame();
        let expected = fixture.from_scratch();
        assert_shows(&resting, &expected, &format!("row {height}"));
        fixture.frame();
    }
}

/// A view built for a late change can hold a list that measures its rows by
/// it, and a view that reads that list in turn: each is built in the same
/// frame, from the outermost in.
#[test]
fn a_late_change_reaches_the_views_reading_a_list_it_changed() {
    let mut fixture = Fixture::new(1, false, false);
    let renders = Rc::new(Cell::new(0));
    fixture
        .window
        .update(&mut fixture.cx, |root, _, cx| {
            let of = root.bars[0].read(cx).list.clone();
            let list = ListState::new(5, ListAlignment::Top, px(0.)).measure_all();
            let rows = cx.new(|_| MirrorRows { of, list: list.clone() });
            let bar = cx.new(|_| Bar { list, sized: false, renders: renders.clone() });
            root.mirror = Some(cx.new(|_| Mirror { rows, bar }));
            cx.notify();
        })
        .unwrap();
    fixture.frame();
    fixture.rest();
    fixture.frame();
    for notify_root in [false, true] {
        for height in [4000., 90.] {
            let before = renders.get();
            let shown = change_and_draw(&mut fixture, height, notify_root);
            assert_eq!(renders.get(), before + 1, "the inner reader is built once");
            assert!(fixture.rest() <= 1);
            let expected = fixture.from_scratch();
            assert_shows(&shown, &expected, &format!("root notified {notify_root}, row {height}"));
            fixture.frame();
        }
    }
}

/// A view built late under the pointer is drawn hovered, and is drawn again
/// without it once the pointer leaves.
#[test]
fn a_view_built_late_keeps_the_hover_it_is_drawn_by() {
    let mut fixture = Fixture::new(1, false, false);
    // The bar is right below the list, which is 200 px high.
    let on_the_bar = crate::point(px(4.), px(204.));
    let away = crate::point(px(300.), px(20.));
    let hovered = |shown: &[String]| {
        let yellow = format!("{:?}", crate::Hsla::from(rgb(0xffff00)));
        shown.iter().any(|line| line.contains(&yellow))
    };
    for (at, height) in [(on_the_bar, 90.), (on_the_bar, 20.), (away, 20.), (away, 90.)] {
        let mut cx = crate::VisualTestContext::from_window(fixture.window.into(), &fixture.cx);
        cx.simulate_mouse_move(at, None, crate::Modifiers::default());
        fixture.frame();
        fixture.rest();
        let shown = change_and_draw(&mut fixture, height, false);
        assert_eq!(hovered(&shown), at == on_the_bar, "row {height}");
        assert!(fixture.rest() <= 1);
        let expected = fixture.from_scratch();
        assert_shows(&shown, &expected, &format!("row {height}"));
        fixture.frame();
    }
    // Moved away with nothing else changed since a late build.
    let mut cx = crate::VisualTestContext::from_window(fixture.window.into(), &fixture.cx);
    cx.simulate_mouse_move(on_the_bar, None, crate::Modifiers::default());
    fixture.frame();
    let shown = change_and_draw(&mut fixture, 40., false);
    assert!(hovered(&shown));
    let mut cx = crate::VisualTestContext::from_window(fixture.window.into(), &fixture.cx);
    cx.simulate_mouse_move(away, None, crate::Modifiers::default());
    assert!(!hovered(&fixture.frame()));
}

/// A list that measures what it did builds no view that reads it, and asks
/// for no frame.
#[test]
fn an_unchanged_list_builds_no_reader_and_asks_for_no_frame() {
    let mut fixture = Fixture::new(2, false, true);
    fixture.frame();
    let renders = fixture.renders.get();
    for notify_root in [false, true] {
        change_and_draw(&mut fixture, 40., notify_root);
        assert_eq!(fixture.rest(), 0, "root notified {notify_root}");
    }
    assert_eq!(fixture.renders.get(), renders);
}
