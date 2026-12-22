use crate::{PlatformDispatcher, RunnableMeta};
use async_task::Runnable;
use futures::channel::oneshot;
use gpui_scheduler::{
    Clock, DedicatedOptions, LocalDispatch, LocalExecutor, Priority, Scheduler, SessionId, Task,
    ThreadPriority, Timer, spawn_dedicated_thread_with,
};
use gpui_scheduler::{Instant, SystemTime};
#[cfg(not(target_family = "wasm"))]
use std::task::{Context, Poll};
use std::{
    any::Any,
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU16, Ordering},
    },
    time::Duration,
};

/// A production implementation of [`Scheduler`] that wraps a [`PlatformDispatcher`].
///
/// This allows GPUI to use the gpui_scheduler crate's executor types with the platform's
/// native dispatch mechanisms (e.g., Grand Central Dispatch on macOS).
pub(crate) struct PlatformScheduler {
    dispatcher: Arc<dyn PlatformDispatcher>,
    clock: Arc<PlatformClock>,
    next_session_id: AtomicU16,
    #[cfg(feature = "profiler")]
    foreground_runnables: crate::profiler::journal::ForegroundRunnableCounter,
}

impl PlatformScheduler {
    pub(crate) fn new(dispatcher: Arc<dyn PlatformDispatcher>) -> Self {
        Self {
            dispatcher: dispatcher.clone(),
            clock: Arc::new(PlatformClock { dispatcher }),
            next_session_id: AtomicU16::new(0),
            #[cfg(feature = "profiler")]
            foreground_runnables: crate::profiler::journal::foreground_runnable_counter(),
        }
    }

    pub(crate) fn next_session_id(&self) -> SessionId {
        SessionId::new(self.next_session_id.fetch_add(1, Ordering::SeqCst))
    }
}

impl Scheduler for PlatformScheduler {
    fn is_main_thread(&self) -> bool {
        self.dispatcher.is_main_thread()
    }

    fn num_cpus(&self) -> usize {
        num_cpus::get()
    }

    #[cfg(not(target_family = "wasm"))]
    fn block(
        &self,
        _session_id: Option<SessionId>,
        mut future: Pin<&mut dyn Future<Output = ()>>,
        timeout: Option<Duration>,
    ) -> bool {
        use waker_fn::waker_fn;
        let deadline = timeout.map(|t| Instant::now() + t);
        let parker = parking::Parker::new();
        let unparker = parker.unparker();
        let waker = waker_fn(move || {
            unparker.unpark();
        });
        let mut cx = Context::from_waker(&waker);
        if let Poll::Ready(()) = future.as_mut().poll(&mut cx) {
            return true;
        }

        let park_deadline = |deadline: Instant| {
            // Timer expirations are only delivered every ~15.6 milliseconds by default on Windows.
            // We increase the resolution during this wait so that short timeouts stay reasonably short.
            let _timer_guard = self.dispatcher.increase_timer_resolution();
            parker.park_deadline(deadline)
        };

        loop {
            match deadline {
                Some(deadline) if !park_deadline(deadline) && deadline <= Instant::now() => {
                    return false;
                }
                Some(_) => (),
                None => parker.park(),
            }
            if let Poll::Ready(()) = future.as_mut().poll(&mut cx) {
                break true;
            }
        }
    }

    fn schedule_local(
        &self,
        _session_id: SessionId,
        runnable: Runnable<RunnableMeta>,
        policy: LocalDispatch,
    ) {
        #[cfg(feature = "profiler")]
        self.foreground_runnables.queued();
        match policy {
            LocalDispatch::Normal => self
                .dispatcher
                .dispatch_on_main_thread(runnable, Priority::default()),
            LocalDispatch::WhenIdle { timeout } => self
                .dispatcher
                .dispatch_on_main_thread_when_idle(runnable, timeout),
        }
    }

    fn idle_time_remaining(&self) -> Option<Duration> {
        self.dispatcher.idle_time_remaining()
    }

    fn schedule_background_with_priority(
        &self,
        runnable: Runnable<RunnableMeta>,
        priority: Priority,
    ) {
        self.dispatcher.dispatch(runnable, priority);
    }

    fn schedule_blocking(&self, runnable: Runnable<RunnableMeta>) {
        self.dispatcher.dispatch_blocking(runnable);
    }

    fn spawn_dedicated_thread(
        &self,
        name: String,
        priority: ThreadPriority,
        body: Box<dyn FnOnce() + Send>,
    ) {
        self.dispatcher
            .spawn_dedicated_thread(name, priority, body)
            .expect("failed to spawn dedicated thread");
    }

    #[track_caller]
    fn timer(&self, duration: Duration) -> Timer {
        let (sender, receiver) = oneshot::channel();
        let location = std::panic::Location::caller();
        if duration <= FIRST_LONG_TIMER_WAIT {
            dispatch_timer(self.dispatcher.clone(), duration, location, move || {
                sender.send(()).ok();
            });
        } else {
            LongTimer {
                dispatcher: self.dispatcher.clone(),
                started_at: self.dispatcher.now(),
                duration,
                location,
                sender,
            }
            .wait(duration, FIRST_LONG_TIMER_WAIT);
        }

        Timer::new(receiver)
    }

    fn clock(&self) -> Arc<dyn Clock> {
        self.clock.clone()
    }

    fn spawn_dedicated(
        self: Arc<Self>,
        f: Box<
            dyn FnOnce(
                    LocalExecutor,
                )
                    -> Pin<Box<dyn Future<Output = Box<dyn Any + Send + Sync>> + 'static>>
                + Send
                + 'static,
        >,
    ) -> Task<Box<dyn Any + Send + Sync>> {
        self.spawn_dedicated_with(DedicatedOptions::default(), f)
    }

    fn spawn_dedicated_with(
        self: Arc<Self>,
        options: DedicatedOptions,
        f: Box<
            dyn FnOnce(
                    LocalExecutor,
                )
                    -> Pin<Box<dyn Future<Output = Box<dyn Any + Send + Sync>> + 'static>>
                + Send
                + 'static,
        >,
    ) -> Task<Box<dyn Any + Send + Sync>> {
        let session_id = self.next_session_id();
        spawn_dedicated_thread_with(session_id, self, options, f)
    }
}

/// The longest wait a timer hands to the platform in one piece, and the
/// first wait of a longer one.
const FIRST_LONG_TIMER_WAIT: Duration = Duration::from_secs(60);

/// Runs `fire` on the platform's timer after `wait`. The platform keeps the
/// allocation until then, whatever happens to the timer meanwhile.
fn dispatch_timer(
    dispatcher: Arc<dyn PlatformDispatcher>,
    wait: Duration,
    location: &'static std::panic::Location<'static>,
    fire: impl FnOnce() + Send + 'static,
) {
    let (runnable, task) = async_task::Builder::new()
        .metadata(RunnableMeta {
            location,
            spawned: gpui_scheduler::SpawnTime(Instant::now()),
        })
        .spawn(
            move |_| async move { fire() },
            move |runnable| dispatcher.dispatch_after(wait, runnable),
        );
    task.detach();
    runnable.schedule();
}

/// A timer longer than [`FIRST_LONG_TIMER_WAIT`], waited out in steps.
///
/// A platform timer cannot be cancelled, so a dropped [`Timer`] stays
/// allocated until it would have fired. A window that asks on every frame for
/// a wakeup a day ahead, dropping the one before, kept every one of them for
/// a day. Each step here ends by checking whether anyone still waits. Steps
/// double, so a dropped timer is freed within a minute, or within about the
/// time it had already waited if that is longer, and one that is kept wakes
/// about eleven times in a day.
struct LongTimer {
    dispatcher: Arc<dyn PlatformDispatcher>,
    started_at: Instant,
    duration: Duration,
    location: &'static std::panic::Location<'static>,
    sender: oneshot::Sender<()>,
}

impl LongTimer {
    fn wait(self, remaining: Duration, step: Duration) {
        dispatch_timer(
            self.dispatcher.clone(),
            remaining.min(step),
            self.location,
            move || {
                if self.sender.is_canceled() {
                    return;
                }
                let waited = self
                    .dispatcher
                    .now()
                    .saturating_duration_since(self.started_at);
                let remaining = self.duration.saturating_sub(waited);
                if remaining.is_zero() {
                    self.sender.send(()).ok();
                } else {
                    self.wait(remaining, step.saturating_mul(2));
                }
            },
        );
    }
}

/// A production clock that uses the platform dispatcher's time.
struct PlatformClock {
    dispatcher: Arc<dyn PlatformDispatcher>,
}

impl Clock for PlatformClock {
    fn utc_now(&self) -> SystemTime {
        SystemTime::now()
    }

    fn now(&self) -> Instant {
        self.dispatcher.now()
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::RunnableVariant;
    use gpui_scheduler::BackgroundExecutor;

    #[derive(Default)]
    struct SmokeDispatcher {
        expected_priority: ThreadPriority,
        idle: parking_lot::Mutex<Option<(RunnableVariant, Option<Duration>)>>,
    }

    fn background_executor(expected_priority: ThreadPriority) -> BackgroundExecutor {
        let dispatcher = Arc::new(SmokeDispatcher {
            expected_priority,
            ..Default::default()
        });
        BackgroundExecutor::new(Arc::new(PlatformScheduler::new(dispatcher)))
    }

    impl PlatformDispatcher for SmokeDispatcher {
        fn is_main_thread(&self) -> bool {
            false
        }
        fn dispatch(&self, _runnable: RunnableVariant, _priority: Priority) {
            panic!("SmokeDispatcher should not be asked to dispatch in this test");
        }
        fn dispatch_on_main_thread(&self, _runnable: RunnableVariant, _priority: Priority) {
            panic!("SmokeDispatcher does not implement a main thread");
        }
        fn dispatch_on_main_thread_when_idle(
            &self,
            runnable: RunnableVariant,
            timeout: Option<Duration>,
        ) {
            assert!(self.idle.lock().replace((runnable, timeout)).is_none());
        }
        fn idle_time_remaining(&self) -> Option<Duration> {
            Some(Duration::from_millis(5))
        }
        fn dispatch_after(&self, _duration: Duration, _runnable: RunnableVariant) {
            panic!("SmokeDispatcher does not implement timers");
        }
        fn spawn_dedicated_thread(
            &self,
            name: String,
            priority: ThreadPriority,
            body: Box<dyn FnOnce() + Send>,
        ) -> anyhow::Result<()> {
            assert_eq!(priority, self.expected_priority);
            std::thread::Builder::new().name(name).spawn(body)?;
            Ok(())
        }
    }

    /// Keeps what a platform's timer queue would, on a clock the test moves.
    struct TimerQueue {
        start: Instant,
        elapsed: parking_lot::Mutex<Duration>,
        pending: parking_lot::Mutex<Vec<(Duration, RunnableVariant)>>,
    }

    impl TimerQueue {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                start: Instant::now(),
                elapsed: Default::default(),
                pending: Default::default(),
            })
        }

        /// Moves the clock to the next wakeup and runs it.
        fn run_next(&self) -> bool {
            let runnable = {
                let mut pending = self.pending.lock();
                let Some(next) = (0..pending.len()).min_by_key(|index| pending[*index].0) else {
                    return false;
                };
                let (due, runnable) = pending.swap_remove(next);
                *self.elapsed.lock() = due;
                runnable
            };
            runnable.run();
            true
        }
    }

    impl PlatformDispatcher for TimerQueue {
        fn is_main_thread(&self) -> bool {
            false
        }
        fn dispatch(&self, _runnable: RunnableVariant, _priority: Priority) {
            panic!("a timer should not dispatch a task");
        }
        fn dispatch_on_main_thread(&self, _runnable: RunnableVariant, _priority: Priority) {
            panic!("a timer should not dispatch a task");
        }
        fn dispatch_after(&self, duration: Duration, runnable: RunnableVariant) {
            let due = *self.elapsed.lock() + duration;
            self.pending.lock().push((due, runnable));
        }
        fn spawn_dedicated_thread(
            &self,
            _name: String,
            _priority: ThreadPriority,
            _body: Box<dyn FnOnce() + Send>,
        ) -> anyhow::Result<()> {
            panic!("a timer should not start a thread");
        }
        fn now(&self) -> Instant {
            self.start + *self.elapsed.lock()
        }
    }

    #[test]
    fn dropped_long_timers_leave_the_platform_queue_within_a_minute() {
        let day = Duration::from_secs(24 * 60 * 60);
        let queue = TimerQueue::new();
        let scheduler = PlatformScheduler::new(queue.clone());
        // A window asking on each frame for a wakeup a day ahead.
        let mut wake = scheduler.timer(day);
        for _ in 0..100 {
            wake = scheduler.timer(day);
        }
        assert_eq!(queue.pending.lock().len(), 101);

        while queue.pending.lock().len() > 1 {
            assert!(queue.run_next());
        }
        assert_eq!(*queue.elapsed.lock(), FIRST_LONG_TIMER_WAIT);
        assert!(futures::FutureExt::now_or_never(&mut wake).is_none());

        drop(wake);
        while queue.run_next() {}
        assert!(*queue.elapsed.lock() <= FIRST_LONG_TIMER_WAIT * 3);
    }

    #[test]
    fn timers_fire_once_their_whole_duration_has_passed() {
        for (seconds, most_wakeups) in [(1, 1), (60, 1), (61, 2), (600, 4), (24 * 60 * 60, 11)] {
            let duration = Duration::from_secs(seconds);
            let queue = TimerQueue::new();
            let mut timer = PlatformScheduler::new(queue.clone()).timer(duration);
            let mut wakeups = 0;
            while futures::FutureExt::now_or_never(&mut timer).is_none() {
                assert!(queue.run_next(), "a {seconds} s timer was lost");
                wakeups += 1;
            }
            assert_eq!(*queue.elapsed.lock(), duration);
            assert!(
                wakeups <= most_wakeups,
                "{wakeups} wakeups for a {seconds} s timer"
            );
            assert!(queue.pending.lock().is_empty());
        }
    }

    #[test]
    fn idle_polls_forward_timeout_and_budget_on_every_wake() {
        let dispatcher = Arc::new(SmokeDispatcher::default());
        let foreground = crate::ForegroundExecutor::new(dispatcher.clone());
        let timeout = Some(Duration::from_millis(100));
        let (tx, rx) = oneshot::channel();
        let executor = foreground.clone();
        let task = foreground.spawn_when_idle(timeout, async move {
            rx.await.unwrap();
            executor.idle_time_remaining()
        });
        let poll = || {
            let (runnable, requested_timeout) = dispatcher.idle.lock().take().unwrap();
            assert_eq!(requested_timeout, timeout);
            runnable.run();
        };
        poll();
        assert!(!task.is_ready());
        tx.send(()).unwrap();
        poll();
        assert_eq!(
            futures::executor::block_on(task),
            Some(Duration::from_millis(5))
        );
    }

    #[test]
    fn high_priority_reaches_the_platform_and_pins_local_work() {
        let foreground = crate::ForegroundExecutor::new(Arc::new(SmokeDispatcher {
            expected_priority: ThreadPriority::High,
            ..Default::default()
        }));
        let task = foreground
            .background_executor()
            .spawn_dedicated_with_priority(ThreadPriority::High, |local| async move {
                let thread = std::thread::current().id();
                let child = local.spawn(async { std::thread::current().id() }).await;
                let idle = local
                    .spawn_when_idle(None, async { std::thread::current().id() })
                    .await;
                assert_eq!(idle, thread);
                (thread, child)
            });
        let (thread, child) = futures::executor::block_on(task);
        assert_ne!(thread, std::thread::current().id());
        assert_eq!(child, thread);
    }

    #[test]
    fn spawn_blocking_uses_a_separate_pool() {
        let foreground = crate::ForegroundExecutor::new(Arc::new(SmokeDispatcher::default()));
        let background = foreground.background_executor();
        let task = background.spawn_blocking(|| (std::thread::current().id(), 42));
        let (worker, result) = futures::executor::block_on(task);
        assert_ne!(worker, std::thread::current().id());
        assert_eq!(result, 42);
    }

    #[test]
    fn platform_executors_share_scheduler() {
        let foreground = crate::ForegroundExecutor::new(Arc::new(SmokeDispatcher::default()));
        let background = foreground.background_executor();
        assert!(Arc::ptr_eq(
            foreground.as_ref().scheduler(),
            background.as_ref().scheduler(),
        ));
    }

    #[test]
    fn dedicated_executor_tasks_share_one_thread() {
        let foreground = crate::ForegroundExecutor::new(Arc::new(SmokeDispatcher::default()));
        let dedicated = foreground.background_executor().dedicated_executor();

        let first = dedicated.spawn(async { std::thread::current().id() });
        let second = dedicated.spawn(async { std::thread::current().id() });

        let first = futures::executor::block_on(first);
        let second = futures::executor::block_on(second);

        assert_eq!(first, second, "tasks must share the dedicated thread");
        assert_ne!(
            first,
            std::thread::current().id(),
            "dedicated tasks must not run on the spawning thread"
        );
    }

    #[test]
    fn spawn_dedicated_runs_on_a_real_separate_thread() {
        let background = background_executor(ThreadPriority::Normal);
        let task = background.spawn_dedicated(|_executor| async move {
            let thread_id_before = std::thread::current().id();
            futures::future::ready(()).await;
            let thread_id_after = std::thread::current().id();
            assert_eq!(thread_id_before, thread_id_after);
            (thread_id_before, "ran")
        });
        let (dedicated_thread_id, message) = futures::executor::block_on(task);
        assert_eq!(message, "ran");
        assert_ne!(
            dedicated_thread_id,
            std::thread::current().id(),
            "dedicated future ran on the test thread"
        );
    }

    #[test]
    fn dedicated_builder_names_the_thread() {
        let background = background_executor(ThreadPriority::Normal);
        let task = background
            .dedicated()
            .name("named-dedicated")
            .spawn(|_executor| async move { std::thread::current().name().map(str::to_owned) });
        let name = futures::executor::block_on(task);
        assert_eq!(name.as_deref(), Some("named-dedicated"));
    }

    #[test]
    fn dedicated_builder_executor_uses_configured_name_and_priority() {
        let background = background_executor(ThreadPriority::UserInteractive);
        let dedicated = background
            .dedicated()
            .name("named-executor")
            .priority(Priority::High)
            .executor();
        let name = futures::executor::block_on(
            dedicated.spawn(async { std::thread::current().name().map(str::to_owned) }),
        );
        assert_eq!(name.as_deref(), Some("named-executor"));
    }

    #[test]
    fn spawn_dedicated_returns_not_send_future_output() {
        // The whole point of `spawn_dedicated` is that the future can be
        // `!Send`. Constructing one with `Rc<RefCell<_>>` ensures the
        // signature actually permits it.
        use std::cell::RefCell;
        use std::rc::Rc;

        let background = background_executor(ThreadPriority::Normal);
        let task = background.spawn_dedicated(|_executor| async move {
            let state = Rc::new(RefCell::new(0_i32));
            for _ in 0..3 {
                *state.borrow_mut() += 1;
            }
            *state.borrow()
        });
        let output = futures::executor::block_on(task);
        assert_eq!(output, 3);
    }

    #[test]
    fn spawn_dedicated_dropping_task_cancels_future() {
        use parking_lot::Mutex;
        use std::sync::mpsc;

        let background = background_executor(ThreadPriority::Normal);

        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (after_park_tx, after_park_rx) = mpsc::channel::<()>();
        let observed_post_await_write = Arc::new(Mutex::new(false));

        let task = {
            let observed_post_await_write = observed_post_await_write.clone();
            background.spawn_dedicated(move |_executor| async move {
                // Announce that the future is live on the dedicated thread.
                started_tx
                    .send(())
                    .expect("started signal must be received");
                // Park forever. Dropping the `Task` must cancel us here so
                // the code below this `await` never runs.
                futures::future::pending::<()>().await;
                *observed_post_await_write.lock() = true;
                after_park_tx
                    .send(())
                    .expect("after-park signal must be received");
            })
        };

        // Wait until the dedicated future is actually parked at the await.
        started_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("dedicated future failed to start");

        // Drop the root Task: this must cancel the future.
        drop(task);

        // If cancellation works, the future never advances past `pending`,
        // so this recv must time out.
        assert!(
            after_park_rx
                .recv_timeout(Duration::from_millis(100))
                .is_err(),
            "dedicated future advanced past the await after its Task was dropped"
        );
        assert!(
            !*observed_post_await_write.lock(),
            "dedicated future ran code past the cancellation point"
        );
    }

    #[test]
    fn spawn_dedicated_thread_tears_down_after_work_completes() {
        use std::sync::mpsc;

        // Fires from `Drop` so we observe teardown of the dedicated future's
        // captured state on whichever thread runs its destructor.
        struct DropSignal {
            tx: Option<mpsc::Sender<std::thread::ThreadId>>,
        }
        impl Drop for DropSignal {
            fn drop(&mut self) {
                if let Some(tx) = self.tx.take() {
                    let _ = tx.send(std::thread::current().id());
                }
            }
        }

        let background = background_executor(ThreadPriority::Normal);
        let (started_tx, started_rx) = mpsc::channel::<std::thread::ThreadId>();
        let (drop_tx, drop_rx) = mpsc::channel::<std::thread::ThreadId>();

        let task = background.spawn_dedicated(move |_executor| async move {
            // Captured by the future's state. When the future completes and
            // its state is dropped on the dedicated thread, this guard's
            // `Drop` fires and reports the thread id it ran on.
            let _guard = DropSignal { tx: Some(drop_tx) };
            started_tx
                .send(std::thread::current().id())
                .expect("started signal must be received");
            // Future returns immediately. The dedicated thread should then
            // drop the future (firing _guard), exit the recv loop, and exit.
        });

        let dedicated_thread_id = started_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("dedicated future failed to start");
        assert_ne!(
            dedicated_thread_id,
            std::thread::current().id(),
            "dedicated future ran on the test thread"
        );

        // Drive the root task to completion so its body finishes.
        futures::executor::block_on(task);

        // The guard's drop runs from the dedicated thread as it tears down
        // the future's captured state. If the executor/recv-loop were
        // keeping the future alive past task completion, this would hang.
        let drop_thread_id = drop_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("dedicated future's captured state was not dropped after task completion");
        assert_eq!(
            drop_thread_id, dedicated_thread_id,
            "dedicated future's captured state must be dropped on the dedicated thread, not elsewhere"
        );
    }

    #[test]
    fn spawn_dedicated_detached_child_outlives_root() {
        use std::sync::mpsc;

        let background = background_executor(ThreadPriority::Normal);

        // `gate_rx` lets the detached child park until the test explicitly
        // releases it — after we've already observed the root completing.
        let (gate_tx, gate_rx) = mpsc::channel::<()>();
        let (child_done_tx, child_done_rx) = mpsc::channel::<std::thread::ThreadId>();

        let task = background.spawn_dedicated(move |executor| async move {
            executor
                .spawn(async move {
                    // Blocking on `recv` is normally wrong inside an
                    // executor, but the dedicated thread is exclusive to
                    // this session, so blocking the only future on it is
                    // fine — this is the property `spawn_dedicated` is
                    // designed to provide.
                    gate_rx
                        .recv()
                        .expect("gate sender dropped before child resumed");
                    child_done_tx
                        .send(std::thread::current().id())
                        .expect("child_done receiver dropped");
                })
                .detach();
            // Root finishes here. The detached child must keep the
            // dedicated thread alive until it completes.
        });

        futures::executor::block_on(task);

        // Negative assertion: the child has not finished, because the gate
        // hasn't been released yet.
        assert!(
            child_done_rx
                .recv_timeout(Duration::from_millis(50))
                .is_err(),
            "detached child finished before being released"
        );

        // Release the gate. The detached child should now complete on the
        // dedicated thread.
        gate_tx.send(()).expect("gate receiver dropped");

        let child_thread_id = child_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("detached child failed to complete after gate was released");
        assert_ne!(
            child_thread_id,
            std::thread::current().id(),
            "detached child ran on the test thread instead of the dedicated thread"
        );
    }
}
