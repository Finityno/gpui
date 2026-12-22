use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, Message, define_class, msg_send,
    rc::Retained,
    runtime::{AnyObject, Sel},
    sel,
};
use objc2_foundation::{NSObject, NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes};
use objc2_quartz_core::CAFrameRateRange;
pub use objc2_quartz_core::CADisplayLink;
use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

struct DisplayLinkTargetIvars {
    callback: Box<dyn Fn()>,
}

define_class!(
    // SAFETY: `NSObject` has no subclassing requirements.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = DisplayLinkTargetIvars]
    struct DisplayLinkTarget;

    unsafe impl NSObjectProtocol for DisplayLinkTarget {}

    impl DisplayLinkTarget {
        #[unsafe(method(displayLinkFired:))]
        fn display_link_fired(&self, _link: &CADisplayLink) {
            // The callback may drop its `DisplayLink`, which calls `invalidate`
            // and releases the link's strong reference to `self`.
            let target = self.retain();
            (target.ivars().callback)();
        }
    }
);

impl DisplayLinkTarget {
    fn new(main_thread: MainThreadMarker, callback: impl Fn() + 'static) -> Retained<Self> {
        let this = Self::alloc(main_thread).set_ivars(DisplayLinkTargetIvars {
            callback: Box::new(callback),
        });
        // SAFETY: `NSObject`'s `init` is its designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

/// How often a running link ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum TickRate {
    /// On every refresh of the display.
    #[default]
    EveryRefresh,
    /// On one in `refreshes`, which last `refresh` each.
    OneIn { refreshes: u32, refresh: Duration },
}

impl TickRate {
    /// The slowest rate whose next tick is the refresh a frame due in `wait`
    /// would have been drawn on anyway. Counted in the display's own
    /// refreshes: a rate that does not divide the display's is rounded to one
    /// that does, which could make the tick late.
    fn for_wait(wait: Duration, refresh: Duration) -> Self {
        // No slower than 20 a second, which every display divides into. A
        // later frame is reached in several ticks.
        const LONGEST_PERIOD: Duration = Duration::from_millis(50);
        const ROUNDING: f64 = 0.01;
        let refreshes_in = |time: Duration| time.as_secs_f64() / refresh.as_secs_f64();
        let needed = refreshes_in(wait.saturating_sub(DUE_FRAME_SLACK)).ceil();
        let longest = (refreshes_in(LONGEST_PERIOD) + ROUNDING).floor();
        let refreshes = needed.min(longest) as u32;
        if refreshes > 1 {
            Self::OneIn { refreshes, refresh }
        } else {
            Self::EveryRefresh
        }
    }

    fn range(self) -> CAFrameRateRange {
        let rate = match self {
            // What `CAFrameRateRangeDefault` holds: no preference.
            Self::EveryRefresh => 0.0,
            Self::OneIn { refreshes, refresh } => 1.0 / (refresh * refreshes).as_secs_f32(),
        };
        CAFrameRateRange {
            minimum: rate,
            maximum: rate,
            preferred: rate,
        }
    }
}

/// A main-run-loop `CADisplayLink` shared across Apple platforms (macOS 14+ and
/// iOS/iPadOS).
///
/// Unlike `CAMetalDisplayLink`, `CADisplayLink` only paces frames: the renderer
/// acquires drawables from `CAMetalLayer` and presents them immediately instead
/// of queuing them for a `targetPresentationTimestamp` several refreshes ahead.
pub struct DisplayLink {
    link: Retained<CADisplayLink>,
    target: Retained<DisplayLinkTarget>,
    rate: Cell<TickRate>,
    invalidated: Cell<bool>,
    _main_thread: MainThreadMarker,
}

impl DisplayLink {
    /// Starts delivering vsync ticks on the main run loop in common modes using
    /// the `CADisplayLink` returned by `create(target, selector)`.
    pub fn new(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self::build(main_thread, false, create, callback)
    }

    /// Creates a `CADisplayLink` registered on the main run loop in common
    /// modes, initially paused until [`Self::set_paused`] resumes it.
    pub fn new_paused(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self::build(main_thread, true, create, callback)
    }

    fn build(
        main_thread: MainThreadMarker,
        paused: bool,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        let target = DisplayLinkTarget::new(main_thread, callback);
        let link = Self::attach(&target, paused, create);
        Self {
            link,
            target,
            rate: Cell::new(TickRate::EveryRefresh),
            invalidated: Cell::new(false),
            _main_thread: main_thread,
        }
    }

    fn attach(
        target: &DisplayLinkTarget,
        paused: bool,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
    ) -> Retained<CADisplayLink> {
        let link = create(target, sel!(displayLinkFired:));
        link.setPaused(paused);
        // SAFETY: `DisplayLinkTarget` is main-thread-only, so this runs on the
        // main thread, and the main run loop outlives the link.
        unsafe { link.addToRunLoop_forMode(&NSRunLoop::mainRunLoop(), NSRunLoopCommonModes) };
        link
    }

    /// Replaces the `CADisplayLink` with a new one from `create`, keeping the
    /// callback and paused state. Does nothing once invalidated.
    pub fn recreate(&mut self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        if self.is_invalidated() {
            return;
        }
        let paused = self.is_paused();
        self.link.invalidate();
        self.link = Self::attach(&self.target, paused, create);
        self.rate.set(TickRate::EveryRefresh);
    }

    /// Slowing down takes effect from the last tick on, and speeding up within
    /// a refresh, as if the link had been ticking on every one.
    fn set_rate(&self, rate: TickRate) {
        if self.rate.replace(rate) != rate {
            self.link.setPreferredFrameRateRange(rate.range());
        }
    }

    /// How long one refresh of the display takes, whatever the tick rate.
    /// Not known until the link has ticked, and until then reported as zero.
    fn refresh_interval(&self) -> Option<Duration> {
        Duration::try_from_secs_f64(self.link.duration())
            .ok()
            .filter(|interval| !interval.is_zero())
    }

    /// Starts delivering vsync ticks for the main display on iOS/iPadOS.
    #[cfg(target_os = "ios")]
    pub fn for_main_display(main_thread: MainThreadMarker, callback: impl Fn() + 'static) -> Self {
        Self::new(
            main_thread,
            |target, selector| {
                // SAFETY: `DisplayLink::new` supplies a target implementing `selector`.
                unsafe { CADisplayLink::displayLinkWithTarget_selector(target, selector) }
            },
            callback,
        )
    }

    pub fn set_paused(&self, paused: bool) {
        self.link.setPaused(paused);
    }

    pub fn is_paused(&self) -> bool {
        self.link.isPaused()
    }

    pub fn invalidate(&self) {
        if !self.invalidated.replace(true) {
            self.link.invalidate();
        }
    }

    pub fn is_invalidated(&self) -> bool {
        self.invalidated.get()
    }
}

impl Drop for DisplayLink {
    fn drop(&mut self) {
        self.invalidate();
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DisplayLinkDebugState {
    pub attached: bool,
    pub active: bool,
    pub paused: bool,
    pub woken: bool,
}

#[derive(Default)]
struct FrameDemand {
    /// Whether the owner currently permits display-link ticks (e.g. visible and
    /// not inside a synchronous transaction draw).
    active: Cell<bool>,
    /// Whether GPUI asked for a frame since the current tick began.
    woken: Cell<bool>,
    /// When GPUI presented, if it has since the previous tick began.
    presented_at: Cell<Option<Instant>>,
    /// The next frame's time, when it was asked for ahead and is too near to
    /// pause the link for. It counts as a wake that has yet to come.
    due: Cell<Option<Instant>>,
    /// When the latest tick began.
    ticked_at: Cell<Option<Instant>>,
    /// Whether that tick is running its frame. What the link does next is
    /// settled when it ends.
    in_frame: Cell<bool>,
}

/// How long before a frame is due a tick may already serve it: what passes
/// between the tick reading the time and GPUI reading it again.
const DUE_FRAME_SLACK: Duration = Duration::from_millis(1);

impl FrameDemand {
    fn stop(&self) {
        self.active.set(false);
        self.presented_at.set(None);
        self.due.set(None);
    }

    fn wake(&self) -> bool {
        self.woken.set(true);
        self.active.get()
    }

    /// Whether the refresh `now` is in has had no present yet. A present is
    /// taken to be this refresh's until the next tick, or, with ticks further
    /// apart than refreshes, until one refresh has gone by, if how long that
    /// takes is known.
    fn can_draw_early(&self, now: Instant, refresh_interval: Option<Duration>) -> bool {
        self.active.get()
            && self.presented_at.get().is_none_or(|presented_at| {
                refresh_interval.is_some_and(|interval| {
                    now.saturating_duration_since(presented_at) >= interval
                })
            })
    }

    fn begin_frame(&self, now: Instant) {
        self.woken.set(false);
        self.presented_at.set(None);
        self.due.set(None);
        self.ticked_at.set(Some(now));
        self.in_frame.set(true);
    }

    /// Whether the tick at `now` comes before the only frame asked for, and
    /// so has nothing to serve. It is a tick all the same: an early draw may
    /// present again after it.
    fn passes_over_tick(&self, now: Instant) -> bool {
        let early = !self.woken.get()
            && self
                .due
                .get()
                .is_some_and(|due| now + DUE_FRAME_SLACK < due);
        if early {
            self.presented_at.set(None);
            self.ticked_at.set(Some(now));
        }
        early
    }

    /// The rate to tick at once a tick is over. Only a tick may slow the link:
    /// the next one comes a period after it, so whether that is soon enough
    /// for the frame that is due is known.
    fn rate_after_tick(&self, refresh_interval: Option<Duration>) -> TickRate {
        match (self.woken.get(), self.due.get(), self.ticked_at.get(), refresh_interval) {
            (false, Some(due), Some(ticked_at), Some(refresh)) => {
                TickRate::for_wait(due.saturating_duration_since(ticked_at), refresh)
            }
            _ => TickRate::EveryRefresh,
        }
    }

    fn wants_another_frame(&self) -> bool {
        self.woken.get() || self.due.get().is_some()
    }

    /// Also when the link was stopped while the frame ran, whatever the frame
    /// did after that.
    fn should_pause_after_frame(&self) -> bool {
        !self.active.get() || self.presented_at.get().is_none() && !self.wants_another_frame()
    }
}

/// Demand-driven `CADisplayLink` frame state shared with GPUI's frame waker so
/// that waking a paused link does not need to acquire a platform window lock.
///
/// The link pauses after any tick in which GPUI neither presented nor asked for
/// another frame, so an idle window receives no callbacks. While all it has to
/// serve are the steps of an animation, it ticks at their rate and not the
/// display's: on a 120 Hz display most of a tick's cost is the system's own.
/// Pausing it between steps instead costs more than it saves.
pub struct DisplayLinkFrames {
    link: RefCell<DisplayLink>,
    demand: FrameDemand,
}

impl DisplayLinkFrames {
    pub fn new(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self {
            link: RefCell::new(DisplayLink::new_paused(main_thread, create, callback)),
            demand: FrameDemand::default(),
        }
    }

    pub fn resume(&self) {
        self.demand.active.set(true);
        self.run_at_every_refresh();
    }

    pub fn stop(&self) {
        self.demand.stop();
        self.link.borrow().set_paused(true);
    }

    pub fn invalidate(&self) {
        self.demand.stop();
        self.link.borrow().invalidate();
    }

    /// Replaces the `CADisplayLink` with a new one from `create`, keeping the
    /// frame demand and paused state.
    pub fn rebuild(&self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        self.link.borrow_mut().recreate(create);
    }

    pub fn wake(&self) {
        if self.demand.wake() && !self.demand.in_frame.get() {
            self.run_at_every_refresh();
        }
    }

    fn run_at_every_refresh(&self) {
        let link = self.link.borrow();
        link.set_rate(TickRate::EveryRefresh);
        link.set_paused(false);
    }

    pub fn has_pending_wake(&self) -> bool {
        self.demand.woken.get()
    }

    /// Whether GPUI has asked for another frame, now or at a later time.
    pub fn wants_another_frame(&self) -> bool {
        self.demand.wants_another_frame()
    }

    /// Asks for a frame at `due` and for none before it, for a frame too near
    /// to stop the link for. A wake before `due` is served by the next tick as
    /// ever. Returns whether the link took it: one that is not running at all
    /// keeps no time.
    pub fn frame_due_at(&self, due: Instant) -> bool {
        if !self.demand.active.get() {
            return false;
        }
        self.demand.due.set(Some(due));
        // Asked for by a frame drawn outside a tick, the link may be paused,
        // or its next tick be late for the frame.
        if !self.demand.in_frame.get() {
            self.run_at_every_refresh();
        }
        true
    }

    /// Whether to leave this tick at that, without running a frame: GPUI's
    /// next frame was asked for at a time that has not come. The link keeps
    /// running, so that the tick the frame falls on is not late.
    pub fn passes_over_tick(&self) -> bool {
        let passes_over = self.demand.passes_over_tick(Instant::now());
        if passes_over {
            let link = self.link.borrow();
            link.set_rate(self.demand.rate_after_tick(link.refresh_interval()));
        }
        passes_over
    }

    pub fn clear_pending_wake(&self) {
        self.demand.woken.set(false);
    }

    pub fn did_present(&self) {
        self.demand.presented_at.set(Some(Instant::now()));
    }

    /// Whether an input-triggered draw can present immediately without
    /// presenting more than once in the current refresh interval.
    pub fn can_draw_early(&self) -> bool {
        let refresh_interval = self.link.borrow().refresh_interval();
        self.demand.can_draw_early(Instant::now(), refresh_interval)
    }

    pub fn begin_frame(&self) {
        self.demand.begin_frame(Instant::now());
    }

    /// Ends a tick, pausing the link if GPUI neither presented nor asked for
    /// another frame while it ran, or stopped it. Returns whether it paused.
    pub fn end_frame(&self) -> bool {
        self.demand.in_frame.set(false);
        let pause = self.demand.should_pause_after_frame();
        let link = self.link.borrow();
        if pause {
            link.set_paused(true);
        } else {
            link.set_rate(self.demand.rate_after_tick(link.refresh_interval()));
            link.set_paused(false);
        }
        pause
    }

    pub fn debug_state(&self) -> DisplayLinkDebugState {
        DisplayLinkDebugState {
            attached: !self.link.borrow().is_invalidated(),
            active: self.demand.active.get(),
            paused: self.link.borrow().is_paused(),
            woken: self.demand.woken.get(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFRESH: Duration = Duration::from_micros(8_333);

    #[test]
    fn frames_pause_only_when_gpui_neither_presents_nor_asks_again() {
        let demand = FrameDemand::default();
        let now = Instant::now();
        demand.active.set(true);

        demand.begin_frame(now);
        demand.presented_at.set(Some(now));
        assert!(
            !demand.should_pause_after_frame(),
            "a frame that presented keeps the link running"
        );

        demand.begin_frame(now);
        demand.wake();
        assert!(
            !demand.should_pause_after_frame(),
            "a wake during the tick, like a throttled frame's retry, keeps it running"
        );

        demand.wake();
        demand.begin_frame(now);
        assert!(
            demand.should_pause_after_frame(),
            "a wake before the tick was served by it"
        );

        demand.presented_at.set(Some(now));
        demand.begin_frame(now);
        assert!(
            demand.should_pause_after_frame(),
            "a present before the tick, like an input-driven frame, was not this tick's"
        );

        demand.begin_frame(now);
        assert!(
            demand.should_pause_after_frame(),
            "an idle tick pauses the link"
        );
    }

    #[test]
    fn ticks_before_a_frame_due_later_are_passed_over_unless_something_wakes() {
        let demand = FrameDemand::default();
        let now = Instant::now();
        demand.active.set(true);
        let due = now + Duration::from_millis(31);

        demand.begin_frame(now);
        demand.presented_at.set(Some(now));
        demand.due.set(Some(due));
        assert!(!demand.should_pause_after_frame(), "the link runs on");
        assert!(!demand.can_draw_early(now, Some(REFRESH)), "this refresh already presented");

        assert!(demand.passes_over_tick(now + REFRESH));
        assert!(
            demand.can_draw_early(now, Some(REFRESH)),
            "a tick passed over still opens the next refresh to a key press"
        );
        assert!(demand.passes_over_tick(now + REFRESH * 2));
        assert!(demand.passes_over_tick(now + REFRESH * 3));
        assert!(
            !demand.passes_over_tick(now + REFRESH * 4),
            "the tick the frame falls on runs it"
        );
        assert!(
            !demand.passes_over_tick(due - DUE_FRAME_SLACK),
            "a tick a hair early is not the one before"
        );

        demand.wake();
        assert!(
            !demand.passes_over_tick(now + REFRESH),
            "anything else that asks for a frame has the next tick"
        );

        demand.begin_frame(now);
        assert!(
            !demand.passes_over_tick(now + REFRESH),
            "a frame forgets the time asked for before it"
        );
        assert!(demand.should_pause_after_frame());

        demand.due.set(Some(due));
        demand.stop();
        assert!(!demand.passes_over_tick(now + REFRESH));
    }

    /// Which refreshes a frame is drawn on, and how many ticks that took, when
    /// each frame asks for the next `ahead` of it. With `slowed` false the
    /// link ticks on every refresh, as it did before it could be slowed.
    fn frames_of_an_animation(ahead: Duration, refresh: Duration, slowed: bool) -> (Vec<u32>, u32) {
        let demand = FrameDemand::default();
        demand.active.set(true);
        let start = Instant::now();
        let mut at = 0;
        let mut frames = Vec::new();
        let mut ticks = 0;
        while at < 60 {
            let now = start + refresh * at;
            ticks += 1;
            if !demand.passes_over_tick(now) {
                demand.begin_frame(now);
                demand.presented_at.set(Some(now));
                demand.due.set(Some(now + ahead));
                demand.in_frame.set(false);
                frames.push(at);
            }
            at += match demand.rate_after_tick(Some(refresh)) {
                TickRate::OneIn { refreshes, .. } if slowed => refreshes,
                _ => 1,
            };
        }
        (frames, ticks)
    }

    #[test]
    fn a_slowed_link_draws_on_the_same_refreshes_as_one_that_ticks_on_all() {
        for hertz in [24.0, 30.0, 50.0, 59.94, 60.0, 75.0, 100.0, 120.0, 144.0, 165.0, 240.0] {
            let refresh = Duration::from_secs_f64(1.0 / hertz);
            for ahead_ms in [4.0, 8.0, 14.667, 23.0, 31.333, 40.0, 50.0, 64.667, 98.0] {
                let ahead = Duration::from_secs_f64(ahead_ms / 1000.0);
                let (every, all_ticks) = frames_of_an_animation(ahead, refresh, false);
                let (slowed, ticks) = frames_of_an_animation(ahead, refresh, true);
                assert_eq!(slowed, every, "{ahead_ms} ms ahead at {hertz} Hz");
                assert!(ticks <= all_ticks);
            }
        }
    }

    #[test]
    fn an_animation_gets_one_tick_a_step() {
        let slack = Duration::from_millis(2);
        for (steps, hertz) in [(30.0, 120.0), (30.0, 60.0), (30.0, 144.0), (60.0, 120.0), (60.0, 240.0)] {
            let ahead = Duration::from_secs_f64(1.0 / steps) - slack;
            let (frames, ticks) = frames_of_an_animation(ahead, Duration::from_secs_f64(1.0 / hertz), true);
            assert_eq!(ticks as usize, frames.len(), "{steps} steps a second at {hertz} Hz");
        }
    }

    #[test]
    fn a_link_stopped_during_a_frame_stays_stopped() {
        let demand = FrameDemand::default();
        let now = Instant::now();
        demand.active.set(true);
        demand.begin_frame(now);
        demand.stop();
        demand.presented_at.set(Some(now));
        demand.wake();
        assert!(demand.should_pause_after_frame());
    }

    #[test]
    fn a_second_early_draw_waits_for_a_tick_until_the_refresh_is_known() {
        let demand = FrameDemand::default();
        let now = Instant::now();
        demand.active.set(true);
        demand.presented_at.set(Some(now));
        assert!(!demand.can_draw_early(now + REFRESH * 10, None));
        let slow = Duration::from_micros(33_333);
        assert!(!demand.can_draw_early(now + REFRESH * 3, Some(slow)));
        assert!(demand.can_draw_early(now + slow, Some(slow)));
    }

    #[test]
    fn a_wake_or_a_frame_already_due_has_the_link_tick_on_every_refresh() {
        let demand = FrameDemand::default();
        let now = Instant::now();
        demand.active.set(true);
        demand.begin_frame(now);
        demand.due.set(Some(now + Duration::from_millis(31)));
        assert_eq!(
            demand.rate_after_tick(Some(REFRESH)),
            TickRate::OneIn { refreshes: 4, refresh: REFRESH }
        );
        demand.wake();
        assert_eq!(demand.rate_after_tick(Some(REFRESH)), TickRate::EveryRefresh);

        demand.begin_frame(now);
        demand.presented_at.set(Some(now));
        assert_eq!(
            demand.rate_after_tick(Some(REFRESH)),
            TickRate::EveryRefresh,
            "a present with nothing asked for after it"
        );
    }

    #[test]
    fn a_key_pressed_between_slow_ticks_draws_at_once() {
        let demand = FrameDemand::default();
        let now = Instant::now();
        demand.active.set(true);
        demand.begin_frame(now);
        demand.presented_at.set(Some(now));
        assert!(!demand.can_draw_early(now + REFRESH / 2, Some(REFRESH)));
        assert!(
            demand.can_draw_early(now + REFRESH, Some(REFRESH)),
            "the refresh the step was presented in is over, though the next tick is not here"
        );
    }

    #[test]
    fn early_draws_cap_at_one_present_until_next_tick() {
        let demand = FrameDemand::default();
        let now = Instant::now();
        assert!(
            !demand.can_draw_early(now, Some(REFRESH)),
            "an inactive link does not draw early"
        );

        demand.active.set(true);
        assert!(
            demand.can_draw_early(now, Some(REFRESH)),
            "idle active window draws the first keypress immediately"
        );

        demand.presented_at.set(Some(now));
        assert!(
            !demand.can_draw_early(now, Some(REFRESH)),
            "a second keypress before vsync waits for the display-link tick"
        );

        demand.begin_frame(now);
        assert!(
            demand.can_draw_early(now, Some(REFRESH)),
            "the next vsync tick re-allows an early draw once idle"
        );

        demand.presented_at.set(Some(now));
        demand.stop();
        assert!(!demand.can_draw_early(now, Some(REFRESH)));
        demand.active.set(true);
        assert!(
            demand.can_draw_early(now, Some(REFRESH)),
            "stopping resets the presented flag"
        );
    }
}
