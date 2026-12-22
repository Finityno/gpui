use std::{
    cell::{Cell, RefCell},
    ffi::{OsStr, OsString},
    os::windows::ffi::{OsStrExt as _, OsStringExt as _},
    path::{Path, PathBuf},
    rc::{Rc, Weak},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context as _, Result, anyhow};
use futures::channel::oneshot::Receiver;
use gpui_util::{ResultExt, get_powershell, new_std_command};
use itertools::Itertools;
use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;
use windows::{
    UI::ViewManagement::UISettings,
    Win32::{
        Foundation::*,
        Graphics::{Direct3D11::ID3D11Device, Gdi::*},
        Security::Credentials::*,
        System::{
            Com::*,
            LibraryLoader::*,
            Ole::*,
            Power::*,
            SystemInformation::*,
            SystemServices::{GUID_POWER_SAVING_STATUS, POWER_REQUEST_CONTEXT_VERSION},
            Threading::{
                GetCurrentThreadId, POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT,
                REASON_CONTEXT_0,
            },
        },
        UI::{Input::KeyboardAndMouse::*, Shell::*, WindowsAndMessaging::*},
    },
    core::*,
};

use crate::*;
use gpui::*;

pub(crate) struct TrackedWindow {
    handle: SafeHwnd,
    frame_request: Arc<FrameRequest>,
    frame_signal: Arc<PlatformFrameSignal>,
}

impl TrackedWindow {
    pub(crate) fn as_raw(&self) -> HWND {
        self.handle.as_raw()
    }
}

pub struct WindowsPlatform {
    inner: Rc<WindowsPlatformInner>,
    raw_window_handles: Arc<RwLock<SmallVec<[TrackedWindow; 4]>>>,
    /// The windowing mode to start in, applied when `run` starts. Windowed when unset.
    initial_windowing: RefCell<Option<WindowingRequest>>,
    /// The clock threads (the `VSyncProvider` compositor clock and a
    /// `MonitorVBlank` per monitor), which run while windowed.
    frame_clocks: RefCell<Option<Arc<FrameClocks>>>,
    // The below members will never change throughout the entire lifecycle of the app.
    /// Created with `headless()`: never windowed, and without a real text system.
    headless: bool,
    icon: HICON,
    background_executor: BackgroundExecutor,
    foreground_executor: ForegroundExecutor,
    text_system: Arc<dyn PlatformTextSystem>,
    drop_target_helper: Option<IDropTargetHelper>,
    /// Flag to instruct the `VSyncProvider` thread to invalidate the directx devices
    /// as resizing them has failed, causing us to have lost at least the render target.
    invalidate_devices: Arc<AtomicBool>,
    handle: HWND,
    suspend_resume_notification: RefCell<Option<HPOWERNOTIFY>>,
    power_saving_notification: RefCell<Option<HPOWERNOTIFY>>,
    disable_direct_composition: bool,
    windows_build_number: u32,
    has_package_identity: bool,
    app_identity: RefCell<Option<(String, String)>>,
    system_notifications: RefCell<SystemNotificationState>,
}

struct WindowsPlatformInner {
    state: WindowsPlatformState,
    clipboard_image_preferences: RefCell<Option<ClipboardImagePreferences>>,
    raw_window_handles: std::sync::Weak<RwLock<SmallVec<[TrackedWindow; 4]>>>,
    // The below members will never change throughout the entire lifecycle of the app.
    validation_number: usize,
    main_receiver: PriorityQueueReceiver<RunnableVariant>,
    dispatcher: Arc<WindowsDispatcher>,
}

pub(crate) struct WindowsPlatformState {
    callbacks: PlatformCallbacks,
    jump_list: RefCell<JumpList>,
    // NOTE: standard cursor handles don't need to close.
    pub(crate) current_cursor: Cell<Option<HCURSOR>>,
    /// Shared with each window so `WM_SETCURSOR` can read it directly.
    pub(crate) cursor_visible: Arc<AtomicBool>,
    /// Shared with each window to coordinate draws across windows on the UI
    /// thread; see [`DrawCoordinator`].
    pub(crate) draw_coordinator: Rc<DrawCoordinator>,
    directx_devices: RefCell<Option<DirectXDevices>>,
    low_power_mode_enabled: Cell<bool>,
    /// Reaches the compositor clock while it runs, to bring a device
    /// recovery that is backing off forward when the displays change.
    recovery_nudge: RefCell<Option<RecoveryNudge>>,
}

/// Brings the compositor clock's device recovery forward, if it is backing
/// off, and wakes the clock to try it.
struct RecoveryNudge {
    display_changed: Arc<AtomicBool>,
    compositor: Arc<FrameWake>,
}

impl RecoveryNudge {
    fn displays_changed(&self) {
        self.display_changed.store(true, Ordering::Release);
        self.compositor.wake();
    }
}

#[derive(Default)]
struct PlatformCallbacks {
    open_urls: Cell<Option<Box<dyn FnMut(Vec<String>)>>>,
    quit: Cell<Option<Box<dyn FnMut() -> bool>>>,
    reopen: Cell<Option<Box<dyn FnMut()>>>,
    app_menu_action: Cell<Option<Box<dyn FnMut(&dyn Action)>>>,
    keyboard_layout_change: Cell<Option<Box<dyn FnMut()>>>,
    system_sleep: Cell<Option<Box<dyn FnMut()>>>,
    system_wake: Cell<Option<Box<dyn FnMut()>>>,
    low_power_mode_change: Cell<Option<Box<dyn FnMut()>>>,
    displays_changed: Cell<Option<Box<dyn FnMut()>>>,
}

impl WindowsPlatformState {
    fn new(directx_devices: Option<DirectXDevices>) -> Self {
        let callbacks = PlatformCallbacks::default();
        let jump_list = JumpList::new();
        let current_cursor = load_cursor(CursorStyle::Arrow);

        Self {
            callbacks,
            jump_list: RefCell::new(jump_list),
            current_cursor: Cell::new(current_cursor),
            cursor_visible: Arc::new(AtomicBool::new(true)),
            draw_coordinator: Rc::new(DrawCoordinator::new()),
            directx_devices: RefCell::new(directx_devices),
            recovery_nudge: RefCell::new(None),
            low_power_mode_enabled: Cell::new(false),
        }
    }
}

struct PowerRequest {
    handle: HANDLE,
    // `PowerCreateRequest` retains a pointer into the reason string for the
    // lifetime of the handle, so the UTF-16 buffer must outlive the request.
    _reason: Vec<u16>,
}

unsafe impl Send for PowerRequest {}

impl PowerRequest {
    fn prevent_idle_sleep(reason: &str) -> Result<Self> {
        let mut reason = reason.encode_utf16().chain([0]).collect::<Vec<_>>();
        let context = REASON_CONTEXT {
            Version: POWER_REQUEST_CONTEXT_VERSION,
            Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
            Reason: REASON_CONTEXT_0 {
                SimpleReasonString: PWSTR(reason.as_mut_ptr()),
            },
        };
        let handle = unsafe { PowerCreateRequest(&context) }
            .context("Failed to create a Windows power request")?;
        if let Err(error) = unsafe { PowerSetRequest(handle, PowerRequestSystemRequired) } {
            unsafe { CloseHandle(handle) }
                .context("Failed to close the Windows power request")
                .log_err();
            return Err(error).context("Failed to set the Windows power request");
        }
        Ok(Self {
            handle,
            _reason: reason,
        })
    }
}

impl Drop for PowerRequest {
    fn drop(&mut self) {
        unsafe { PowerClearRequest(self.handle, PowerRequestSystemRequired) }
            .context("Failed to clear the Windows power request")
            .log_err();
        unsafe { CloseHandle(self.handle) }
            .context("Failed to close the Windows power request")
            .log_err();
    }
}

impl WindowsPlatform {
    pub fn new(headless: bool) -> Result<Self> {
        keep_winrt_factories_loaded()?;
        unsafe {
            OleInitialize(None).context("unable to initialize Windows OLE")?;
        }
        // A platform that can become windowed needs the real text system from the start: the app
        // keeps the one it's created with.
        let text_system: Arc<dyn PlatformTextSystem> = if !headless {
            Arc::new(DirectWriteTextSystem::new().context("Error creating DirectWriteTextSystem")?)
        } else {
            Arc::new(gpui::NoopTextSystem::new())
        };

        let (main_sender, main_receiver) = PriorityQueueReceiver::new();
        // The foreground queue is the one that can be grown without bound by a
        // producer the drain cannot keep up with, so it is the one that has to
        // hand the burst's capacity back as it empties.
        let main_receiver = main_receiver.reclaiming_capacity();
        let validation_number = if usize::BITS == 64 {
            rand::random::<u64>() as usize
        } else {
            rand::random::<u32>() as usize
        };
        let raw_window_handles = Arc::new(RwLock::new(SmallVec::new()));

        register_platform_window_class();
        let mut context = PlatformWindowCreateContext {
            inner: None,
            raw_window_handles: Arc::downgrade(&raw_window_handles),
            validation_number,
            main_sender: Some(main_sender),
            main_receiver: Some(main_receiver),
            directx_devices: None,
            dispatcher: None,
        };
        // A hidden top-level window rather than a message-only one, since only
        // top-level windows receive system broadcasts such as `WM_DISPLAYCHANGE`
        // and `WM_ENDSESSION`, which the app needs even with no windows open.
        let result = unsafe {
            CreateWindowExW(
                WS_EX_TOOLWINDOW,
                PLATFORM_WINDOW_CLASS_NAME,
                None,
                WINDOW_STYLE(0),
                0,
                0,
                0,
                0,
                None,
                None,
                None,
                Some(&raw const context as *const _),
            )
        };
        let inner = context
            .inner
            .take()
            .context("CreateWindowExW did not run correctly")??;
        let mut power_status = SYSTEM_POWER_STATUS::default();
        match unsafe { GetSystemPowerStatus(&mut power_status) } {
            Ok(()) => inner
                .state
                .low_power_mode_enabled
                .set(power_status.SystemStatusFlag == 1),
            Err(error) => log::warn!("Failed to query Windows battery saver status: {error}"),
        }
        let dispatcher = context
            .dispatcher
            .take()
            .context("CreateWindowExW did not run correctly")?;
        let handle = result?;

        let disable_direct_composition = std::env::var(DISABLE_DIRECT_COMPOSITION)
            .is_ok_and(|value| value == "true" || value == "1");
        let foreground_executor = ForegroundExecutor::new(dispatcher);
        let background_executor = foreground_executor.background_executor();
        let system_notifications = SystemNotificationState::new(background_executor.clone());

        let drop_target_helper: Option<IDropTargetHelper> = if !headless {
            Some(unsafe {
                CoCreateInstance(&CLSID_DragDropHelper, None, CLSCTX_INPROC_SERVER)
                    .context("Error creating drop target helper.")?
            })
        } else {
            None
        };
        let icon = if !headless {
            load_icon().unwrap_or_default()
        } else {
            HICON::default()
        };

        Ok(Self {
            inner,
            handle,
            raw_window_handles,
            initial_windowing: RefCell::new(None),
            frame_clocks: RefCell::new(None),
            headless,
            icon,
            background_executor,
            foreground_executor,
            text_system,
            suspend_resume_notification: RefCell::new(None),
            power_saving_notification: RefCell::new(None),
            disable_direct_composition,
            windows_build_number: windows_build_number(),
            has_package_identity: has_package_identity(),
            drop_target_helper,
            invalidate_devices: Arc::new(AtomicBool::new(false)),
            app_identity: RefCell::new(None),
            system_notifications: RefCell::new(system_notifications),
        })
    }

    pub(crate) fn window_from_hwnd(&self, hwnd: HWND) -> Option<Rc<WindowsWindowInner>> {
        self.inner.window_from_hwnd(hwnd)
    }

    #[inline]
    fn post_message(&self, message: u32, wparam: WPARAM, lparam: LPARAM) {
        self.raw_window_handles
            .read()
            .iter()
            .for_each(|handle| unsafe {
                PostMessageW(Some(handle.as_raw()), message, wparam, lparam).log_err();
            });
    }

    fn generate_creation_info(
        &self,
        frame_clocks: Arc<FrameClocks>,
    ) -> Result<WindowCreationInfo> {
        let directx_devices = self
            .inner
            .state
            .directx_devices
            .borrow()
            .clone()
            .context("cannot open windows while headless")?;
        Ok(WindowCreationInfo {
            icon: self.icon,
            executor: self.foreground_executor.clone(),
            current_cursor: self.inner.state.current_cursor.get(),
            cursor_visible: self.inner.state.cursor_visible.clone(),
            drop_target_helper: self
                .drop_target_helper
                .clone()
                .context("Windows drag-and-drop helper is unavailable")?,
            validation_number: self.inner.validation_number,
            main_receiver: self.inner.main_receiver.clone(),
            platform_window_handle: self.handle,
            windows_build_number: self.windows_build_number,
            disable_direct_composition: self.disable_direct_composition,
            directx_devices,
            invalidate_devices: self.invalidate_devices.clone(),
            frame_clocks,
            draw_coordinator: self.inner.state.draw_coordinator.clone(),
        })
    }

    fn set_dock_menus(&self, menus: Vec<MenuItem>) {
        let mut actions = Vec::new();
        menus.into_iter().for_each(|menu| {
            if let Some(dock_menu) = DockMenuItem::new(menu).log_err() {
                actions.push(dock_menu);
            }
        });
        self.inner.state.jump_list.borrow_mut().dock_menus = actions;
        let borrow = self.inner.state.jump_list.borrow();
        let dock_menus = borrow
            .dock_menus
            .iter()
            .map(|menu| (menu.name.clone(), menu.description.clone()))
            .collect::<Vec<_>>();
        let recent_workspaces = borrow.recent_workspaces.clone();
        self.background_executor
            .spawn(async move {
                update_jump_list(&recent_workspaces, &dock_menus).log_err();
            })
            .detach();
    }

    fn update_jump_list(
        &self,
        menus: Vec<MenuItem>,
        entries: Vec<SmallVec<[PathBuf; 2]>>,
    ) -> Task<Vec<SmallVec<[PathBuf; 2]>>> {
        let mut actions = Vec::new();
        menus.into_iter().for_each(|menu| {
            if let Some(dock_menu) = DockMenuItem::new(menu).log_err() {
                actions.push(dock_menu);
            }
        });
        let mut jump_list = self.inner.state.jump_list.borrow_mut();
        jump_list.dock_menus = actions;
        jump_list.recent_workspaces = entries.into();
        let dock_menus = jump_list
            .dock_menus
            .iter()
            .map(|menu| (menu.name.clone(), menu.description.clone()))
            .collect::<Vec<_>>();
        let recent_workspaces = jump_list.recent_workspaces.clone();
        self.background_executor.spawn(async move {
            update_jump_list(&recent_workspaces, &dock_menus)
                .log_err()
                .unwrap_or_default()
        })
    }

    fn find_current_active_window(&self) -> Option<HWND> {
        let active_window_hwnd = unsafe { GetActiveWindow() };
        if active_window_hwnd.is_invalid() {
            return None;
        }
        self.raw_window_handles
            .read()
            .iter()
            .find(|hwnd| hwnd.as_raw() == active_window_hwnd)
            .map(|hwnd| hwnd.as_raw())
    }

    fn is_windowed(&self) -> bool {
        self.inner.state.directx_devices.borrow().is_some()
    }

    /// Connects in the initial windowing mode, before the app finishes launching.
    ///
    /// # Panics
    ///
    /// Panics if DirectX can't be initialized, since the app can't start. Starts headless if this
    /// process can't show windows, for example when started over SSH.
    fn connect_initially(&self) {
        let request = self
            .initial_windowing
            .borrow_mut()
            .take()
            .unwrap_or_else(|| WindowingRequest::Windowed(GraphicalEnvironment::detect()));
        let WindowingRequest::Windowed(environment) = request else {
            return;
        };
        if let Err(error) = check_can_show_windows(&environment) {
            log::info!("starting headless: {error:#}");
            return;
        }
        self.attach_gpu()
            .unwrap_or_else(|error| panic!("failed to initialize DirectX: {error:#}"));
    }

    /// Creates the DirectX devices that windows draw with, and starts vsync.
    fn attach_gpu(&self) -> Result<()> {
        let devices = DirectXDevices::new().context("Creating DirectX devices")?;
        *self.inner.state.directx_devices.borrow_mut() = Some(devices);
        if let Err(error) = self.begin_vsync_thread() {
            self.inner.state.directx_devices.borrow_mut().take();
            return Err(error);
        }
        Ok(())
    }

    /// Stops vsync and releases the DirectX devices. No window may be open.
    fn detach_gpu(&self) {
        // Not joined: a clock can be sending this thread a message. Each
        // exits once it wakes, and the compositor clock drops its reference
        // to the devices then.
        if let Some(clocks) = self.frame_clocks.borrow_mut().take() {
            clocks.stop();
        }
        self.inner.state.recovery_nudge.borrow_mut().take();
        self.inner.state.directx_devices.borrow_mut().take();
    }

    /// Recreates the GPU devices the way a failed resize does, without
    /// resetting the GPU: what the native recovery tests drive.
    #[cfg(test)]
    pub(crate) fn recreate_devices(&self) {
        self.invalidate_devices.store(true, Ordering::Release);
        if let Some(clocks) = &*self.frame_clocks.borrow() {
            clocks.compositor().wake();
        }
    }

    /// Starts the clock threads: the compositor clock at once, and a clock
    /// per monitor once the monitors are enumerated. Each sleeps until a
    /// window it ticks asks for a frame; see `frame_schedule`.
    fn begin_vsync_thread(&self) -> Result<()> {
        let Some(directx_devices) = self.inner.state.directx_devices.borrow().clone() else {
            return Ok(());
        };
        let clocks = FrameClocks::new()?;
        let all_windows = Arc::downgrade(&self.raw_window_handles);
        // One cache for every clock thread, so a window moving between
        // monitors switches clocks at once instead of falling between two
        // caches that disagree.
        let monitors: Arc<Mutex<WindowMonitors>> = Arc::default();
        let display_changed = Arc::new(AtomicBool::new(false));
        *self.inner.state.recovery_nudge.borrow_mut() = Some(RecoveryNudge {
            display_changed: display_changed.clone(),
            compositor: clocks.compositor().clone(),
        });
        let recovery = DeviceRecovery {
            devices: directx_devices,
            platform_window: self.handle.into(),
            validation_number: self.inner.validation_number,
            ui_thread: unsafe { GetCurrentThreadId() },
            invalidate: self.invalidate_devices.clone(),
            display_changed,
            attempts: RecoveryAttempts::default(),
        };

        std::thread::Builder::new()
            .name("VSyncProvider".to_owned())
            .spawn({
                let (clocks, all_windows, monitors) =
                    (clocks.clone(), all_windows.clone(), monitors.clone());
                move || {
                    set_vsync_thread_id(unsafe { GetCurrentThreadId() });
                    let watch = DeviceRemovedWatch::new(&recovery.devices.device);
                    let mut source = ClockSource::Compositor {
                        provider: VSyncProvider::new(),
                        recovery,
                        watch,
                    };
                    run_clock(
                        &mut source,
                        clocks.compositor(),
                        &clocks,
                        &all_windows,
                        &monitors,
                    );
                }
            })
            .context("spawning the VSyncProvider thread")?;

        // Enumerating the outputs takes milliseconds the first window should
        // not wait for; the compositor clock covers every window until then,
        // and afterwards every monitor without a clock of its own: one
        // without a DXGI output, one plugged in later, a clock that stopped.
        std::thread::Builder::new()
            .name("MonitorClocks".to_owned())
            .spawn({
                let clocks = clocks.clone();
                move || {
                    for clock in MonitorClock::all() {
                        let monitor = clock.monitor;
                        let Some(wake) = FrameWake::new()
                            .context("creating a monitor clock's wake")
                            .log_err()
                        else {
                            continue;
                        };
                        if !clocks.add_monitor(monitor, wake.clone()) {
                            return;
                        }
                        let spawned = std::thread::Builder::new()
                            .name("MonitorVBlank".to_owned())
                            .spawn({
                                let (clocks, all_windows, monitors) =
                                    (clocks.clone(), all_windows.clone(), monitors.clone());
                                move || {
                                    // However the clock ends, its windows
                                    // fall back to the compositor clock.
                                    let _registered = RegisteredClock(&clocks, monitor);
                                    run_clock(
                                        &mut ClockSource::Monitor(clock),
                                        &wake,
                                        &clocks,
                                        &all_windows,
                                        &monitors,
                                    );
                                }
                            });
                        if let Err(error) = spawned {
                            log::error!(
                                "failed to spawn a vblank thread, the compositor clock ticks its monitor: {error}"
                            );
                            clocks.remove_monitor(monitor);
                        }
                    }
                }
            })
            .log_err();
        *self.frame_clocks.borrow_mut() = Some(clocks);
        Ok(())
    }
}

/// Unregisters a monitor's clock when its thread ends, so that a request is
/// never left with a clock that will not wake.
struct RegisteredClock<'a>(&'a FrameClocks, isize);

impl Drop for RegisteredClock<'_> {
    fn drop(&mut self) {
        self.0.remove_monitor(self.1);
    }
}

/// What the compositor clock needs to recover lost devices.
struct DeviceRecovery {
    devices: DirectXDevices,
    platform_window: SafeHwnd,
    validation_number: usize,
    ui_thread: u32,
    /// Set when a resize failed and the devices must be recreated.
    invalidate: Arc<AtomicBool>,
    /// Set when the displays changed, which brings a recovery that is
    /// backing off forward: a driver that finished installing resets them.
    display_changed: Arc<AtomicBool>,
    /// The recoveries that failed since the last one that worked.
    attempts: RecoveryAttempts,
}

impl DeviceRecovery {
    /// Whether the clock has devices to recreate, or to check, at its next
    /// vblank rather than parking.
    fn pending(&self, now: std::time::Instant) -> bool {
        self.display_changed.load(Ordering::Acquire)
            || self.attempts.due(now, || self.invalidate.load(Ordering::Acquire))
    }
}

/// What a clock thread waits on.
enum ClockSource {
    /// The compositor's clock, for every window no monitor clock ticks. It
    /// also owns device loss.
    Compositor {
        provider: VSyncProvider,
        recovery: DeviceRecovery,
        /// `None` when Windows cannot notify of a removal; the clock then
        /// polls while parked.
        watch: Option<DeviceRemovedWatch>,
    },
    /// One monitor's vblank.
    Monitor(MonitorClock),
}

impl ClockSource {
    fn id(&self) -> isize {
        match self {
            Self::Compositor { .. } => COMPOSITOR_CLOCK,
            Self::Monitor(clock) => clock.monitor,
        }
    }

    fn interval(&self) -> std::time::Duration {
        match self {
            Self::Compositor { provider, .. } => provider.interval(),
            Self::Monitor(clock) => clock.interval(),
        }
    }

    fn device_loss(&self) -> DeviceLoss<'_> {
        match self {
            Self::Compositor {
                recovery, watch, ..
            } => match (recovery.attempts.backoff_until(), watch) {
                (Some(next_attempt), _) => DeviceLoss::RetryAt(next_attempt),
                (None, Some(watch)) => DeviceLoss::Watched(watch),
                (None, None) => DeviceLoss::Polled,
            },
            Self::Monitor(_) => DeviceLoss::NotOwned,
        }
    }

    /// Whether the clock woke to check the devices rather than for a frame.
    fn woke_for_devices(&self, reason: WakeReason) -> bool {
        match self {
            Self::Compositor { recovery, .. } => {
                matches!(reason, WakeReason::DeviceRemoved | WakeReason::TimedOut)
                    || recovery.pending(std::time::Instant::now())
            }
            Self::Monitor(_) => false,
        }
    }

    /// Whether devices must be recreated before the clock parks. A request
    /// for that made while the clock was awake (a window's renderer failing
    /// to resize, which can happen inside the clock's own recovery) is
    /// dropped with the other signals the clock clears.
    fn devices_pending(&self) -> bool {
        match self {
            Self::Compositor { recovery, .. } => recovery.pending(std::time::Instant::now()),
            Self::Monitor(_) => false,
        }
    }

    /// Waits for the next vblank; `None` once the clock has stopped for good
    /// (its monitor is gone).
    fn wait_for_vsync(&self) -> Option<FrameRequestSource> {
        count(Count::VsyncWait);
        match self {
            Self::Compositor { provider, .. } => Some(provider.wait_for_vsync()),
            Self::Monitor(clock) => {
                count(Count::MonitorVsyncWait);
                clock.wait()
            }
        }
    }

    fn recover_lost_devices(
        &mut self,
        all_windows: &std::sync::Weak<RwLock<SmallVec<[TrackedWindow; 4]>>>,
    ) {
        let Self::Compositor {
            recovery, watch, ..
        } = self
        else {
            return;
        };
        let now = std::time::Instant::now();
        if recovery.display_changed.swap(false, Ordering::AcqRel) {
            recovery.attempts.expedite(now);
        }
        let asked = recovery.invalidate.swap(false, Ordering::AcqRel);
        let device = &recovery.devices.device;
        if !recovery.attempts.due(now, || asked || check_device_lost(device)) {
            return;
        }
        let result = handle_gpu_device_lost(
            &mut recovery.devices,
            recovery.platform_window.as_raw(),
            recovery.validation_number,
            recovery.ui_thread,
            all_windows,
        );
        // The devices may have been replaced before a step that failed.
        *watch = DeviceRemovedWatch::new(&recovery.devices.device);
        let error = match result {
            Ok(()) => {
                if let Some(failed) = recovery.attempts.recovered() {
                    log::info!("Recovered from lost device after {failed} failed attempts");
                }
                return;
            }
            Err(error) => error,
        };
        match recovery.attempts.failed(std::time::Instant::now()) {
            FailedRecovery::RetryNow { failed } => log::error!(
                "Failed to recover from lost device (attempt {failed} of \
                 {FAST_RECOVERY_ATTEMPTS}), trying again: {error:#}"
            ),
            FailedRecovery::BackoffStarted { .. } => log::error!(
                "Failed to recover from lost device {FAST_RECOVERY_ATTEMPTS} times; trying \
                 again every {SLOW_RECOVERY_INTERVAL:?} until it works: {error:#}"
            ),
            FailedRecovery::BackingOff { failed, .. } => log::debug!(
                "Failed to recover from lost device (attempt {failed}), trying again in \
                 {SLOW_RECOVERY_INTERVAL:?}: {error:#}"
            ),
        }
    }
}

/// One clock thread: parks until a window it ticks asks for a frame, then
/// invalidates the windows whose demand is due at each vblank of `source`.
/// Returns once the clocks are stopped, the platform is gone, or `source`
/// stops.
fn run_clock(
    source: &mut ClockSource,
    wake: &FrameWake,
    clocks: &FrameClocks,
    all_windows: &std::sync::Weak<RwLock<SmallVec<[TrackedWindow; 4]>>>,
    monitors: &Mutex<WindowMonitors>,
) {
    let clock = source.id();
    // Reused every vblank so a frame never allocates on this thread.
    let mut requested = Vec::new();
    // The earliest frame a window this clock ticks asked for with a deadline.
    let mut next_deadline = None;
    // After a vblank that painted, the clock either goes straight to the
    // next vblank or parks. While frames come back to back (an animation,
    // dense streaming) waiting is cheaper: parking costs a wake each time
    // the paint it just asked for re-arms its demand. For a frame on its own
    // (a notify, a blink, a time animation's step) parking is: waiting costs
    // a vblank nothing asked for. Which one the frames are doing is learned
    // as they come.
    let mut painting = false;
    let mut next_frame_follows = FollowingFrames::default();
    // Whether the vblank just processed came straight after one that
    // painted, and so says whether frames followed it.
    let mut straight_after_paint = false;
    let back_to_back = source.interval().max(BACK_TO_BACK_FLOOR);
    loop {
        if !painting {
            // Park until a window asks for a frame. The clock says it is
            // parked, and until when, before it looks at the windows a last
            // time: a request made before that found it awake and did not
            // wake it, and is seen here instead.
            let Some(windows) = all_windows.upgrade() else {
                break;
            };
            let mut deadline = next_deadline;
            wake.clear_signal();
            let park = loop {
                wake.arm(deadline);
                let (due, earliest) = earliest_demand(
                    &windows.read(),
                    clock,
                    clocks,
                    monitors,
                    std::time::Instant::now(),
                );
                if due {
                    break false;
                }
                if earliest == deadline {
                    break true;
                }
                deadline = earliest;
            };
            let park = park && !source.devices_pending();
            // Not kept while parked: the list going away is how the clock
            // learns the platform did.
            drop(windows);
            if park {
                let parked_at = std::time::Instant::now();
                let parked_after_paint = straight_after_paint;
                straight_after_paint = false;
                // A device removed while parked is noticed here, by
                // notification or (without one) by a periodic poll.
                let reason = wake.wait(source.device_loss());
                wake.disarm();
                // Woken again within about a frame of a paint, the next
                // frame followed it back to back.
                if parked_after_paint {
                    next_frame_follows.learn(
                        reason == WakeReason::Requested && parked_at.elapsed() <= back_to_back,
                    );
                }
                if clocks.is_stopped() {
                    break;
                }
                // Woken with nothing due (a deadline moved, a demand an
                // earlier vblank already took, demand handed to another
                // clock), the clock sleeps again rather than wait for a
                // vblank to paint nothing.
                if !source.woke_for_devices(reason) {
                    let Some(windows) = all_windows.upgrade() else {
                        break;
                    };
                    // The timer may fire a hair before the deadline it was
                    // set for.
                    let now = std::time::Instant::now() + DEADLINE_SLACK;
                    let (due, deadline) =
                        earliest_demand(&windows.read(), clock, clocks, monitors, now);
                    if !due {
                        next_deadline = deadline;
                        count(Count::VsyncWaitSkipped);
                        continue;
                    }
                }
            } else {
                wake.disarm();
            }
        }
        if clocks.is_stopped() {
            break;
        }
        let Some(signal_source) = source.wait_for_vsync() else {
            break;
        };
        let signal_at = PlatformFrameSignal::capture(gpui_scheduler::Instant::now);
        if clocks.is_stopped() {
            break;
        }
        source.recover_lost_devices(all_windows);
        let Some(all_windows) = all_windows.upgrade() else {
            break;
        };
        // Only windows that asked for a frame are painted, so an idle window
        // costs no main-thread wakeup per vblank. Taking consumes the demand:
        // GPUI re-arms it after each frame for as long as it still needs
        // frames. Demand with a deadline is kept until it falls due, give or
        // take the slack GPUI allows for vsync jitter.
        let now = std::time::Instant::now() + DEADLINE_SLACK;
        next_deadline = None;
        {
            let windows = all_windows.read();
            let mut routes = Routes::new(&windows, clocks, monitors);
            for window in windows.iter() {
                #[cfg(test)]
                crate::native_tests::before_frame_request(window.as_raw());
                let demand = window.frame_request.peek(now);
                if demand == FrameDemand::None || !routes.ticks(clock, window, demand) {
                    continue;
                }
                match window.frame_request.take(now) {
                    FrameDemand::Due => {
                        window.frame_request.served_by(clock);
                        requested.push((
                            window.handle,
                            window.frame_request.clone(),
                            window.frame_signal.clone(),
                        ));
                    }
                    FrameDemand::NotBefore(due_at) => {
                        next_deadline = Some(
                            next_deadline
                                .map_or(due_at, |next: std::time::Instant| next.min(due_at)),
                        );
                    }
                    FrameDemand::None => {}
                }
            }
        }
        drop(all_windows);
        let painted = !requested.is_empty();
        if !painted {
            count(Count::VsyncWithoutPaint);
        }
        if straight_after_paint {
            next_frame_follows.learn(painted);
        }
        painting = painted && next_frame_follows.likely();
        straight_after_paint = painted;
        for (hwnd, frame_request, frame_signal) in requested.drain(..) {
            invalidate_for_frame(hwnd, &frame_request, &frame_signal, signal_at, signal_source);
        }
    }
}

/// Which clock ticks each window with demand, for one look at the windows:
/// the clock of the fastest monitor the window is on, or the compositor
/// clock for a monitor without one.
struct Routes<'a> {
    windows: &'a [TrackedWindow],
    clocks: &'a FrameClocks,
    monitors: &'a Mutex<WindowMonitors>,
    /// Locked on the first window with demand, so an idle look costs no
    /// lookup.
    locked: Option<parking_lot::MutexGuard<'a, WindowMonitors>>,
    now: std::time::Instant,
}

impl<'a> Routes<'a> {
    fn new(
        windows: &'a [TrackedWindow],
        clocks: &'a FrameClocks,
        monitors: &'a Mutex<WindowMonitors>,
    ) -> Self {
        Self {
            windows,
            clocks,
            monitors,
            locked: None,
            now: std::time::Instant::now(),
        }
    }

    /// Whether `clock` ticks `window`. If another clock does, the window's
    /// `demand` is handed to it, and its requests go there from now on.
    fn ticks(&mut self, clock: isize, window: &TrackedWindow, demand: FrameDemand) -> bool {
        let windows = self.windows;
        let monitors = self.locked.get_or_insert_with(|| {
            let mut monitors = self.monitors.lock();
            monitors.retain(|raw| windows.iter().any(|window| window.as_raw().0 as isize == raw));
            monitors
        });
        let owner = self.clocks.clock_for(monitors.of(window.as_raw(), self.now));
        if owner == clock {
            return true;
        }
        window.frame_request.hand_to(owner, demand);
        false
    }
}

/// How often a paint has been followed by another frame within about a
/// refresh, recently: a running average, so that a few frames of a new
/// pattern are enough to change what a clock does after a paint.
#[derive(Default)]
struct FollowingFrames(f32);

impl FollowingFrames {
    fn learn(&mut self, followed: bool) {
        self.0 = self.0 * 0.75 + if followed { 0.25 } else { 0.0 };
    }

    fn likely(&self) -> bool {
        self.0 >= 0.5
    }
}

/// The shortest park after which the next frame still counts as following
/// the last one back to back: a frame's paint can take longer than a
/// refresh of a fast display without the animation having stopped.
const BACK_TO_BACK_FLOOR: std::time::Duration = std::time::Duration::from_millis(8);

/// How far ahead of a deadline a clock counts it as due once woken: a
/// waitable timer can fire a little early, and the vblank waited for next
/// lands after the deadline anyway.
const DEADLINE_SLACK: std::time::Duration = std::time::Duration::from_millis(1);

/// Whether the demand of any window `clock` ticks is due at `now`, and the
/// earliest deadline of those deferred, without consuming anything. Demand
/// of windows another clock ticks is handed to that clock.
fn earliest_demand(
    windows: &[TrackedWindow],
    clock: isize,
    clocks: &FrameClocks,
    monitors: &Mutex<WindowMonitors>,
    now: std::time::Instant,
) -> (bool, Option<std::time::Instant>) {
    let mut routes = Routes::new(windows, clocks, monitors);
    let mut due = false;
    let mut deadline: Option<std::time::Instant> = None;
    // Every window is looked at, even once one is due, so that demand for
    // another clock is handed on now rather than after this clock's vblank.
    for window in windows {
        let demand = window.frame_request.peek(now);
        if demand == FrameDemand::None || !routes.ticks(clock, window, demand) {
            continue;
        }
        match demand {
            FrameDemand::Due => due = true,
            FrameDemand::NotBefore(due_at) => {
                deadline = Some(deadline.map_or(due_at, |earliest| earliest.min(due_at)));
            }
            FrameDemand::None => {}
        }
    }
    (due, if due { None } else { deadline })
}

/// Asks a window that wanted a frame to paint. Runs with the window list
/// unlocked, like every call the worker makes to a window.
fn invalidate_for_frame(
    hwnd: SafeHwnd,
    frame_request: &FrameRequest,
    frame_signal: &PlatformFrameSignal,
    signal_at: Option<gpui_scheduler::Instant>,
    signal_source: FrameRequestSource,
) {
    // Destroyed after its demand was taken.
    if frame_request.is_closed() {
        return;
    }
    unsafe {
        if let Some(signal_at) = signal_at {
            if IsWindowVisible(hwnd.as_raw()).as_bool() && !IsIconic(hwnd.as_raw()).as_bool() {
                frame_signal.record(signal_at, signal_source);
            } else {
                // Hidden windows may not consume WM_PAINT until shown again.
                frame_signal.take();
            }
        }
        // A hidden or minimized window keeps its update region until it is
        // shown, so its frame is not lost while the worker sleeps.
        RedrawWindow(Some(hwnd.as_raw()), None, None, RDW_INVALIDATE)
            .ok()
            .log_err();
    }
    count(Count::Invalidation);
    #[cfg(test)]
    crate::native_tests::paint_invalidated(hwnd.as_raw());
}

fn encode_restart_arguments(arguments: &[OsString]) -> OsString {
    // `Start-Process` accepts a single native command line, so quote each argument according to
    // the Windows argv parsing rules before passing the complete string through the environment.
    let mut encoded = Vec::new();

    for (index, argument) in arguments.iter().enumerate() {
        if index > 0 {
            encoded.push(b' ' as u16);
        }
        encoded.push(b'"' as u16);

        let mut backslash_count = 0;
        for code_unit in argument.encode_wide() {
            if code_unit == b'\\' as u16 {
                backslash_count += 1;
            } else {
                if code_unit == b'"' as u16 {
                    encoded.extend(std::iter::repeat_n(b'\\' as u16, backslash_count * 2 + 1));
                } else {
                    encoded.extend(std::iter::repeat_n(b'\\' as u16, backslash_count));
                }
                backslash_count = 0;
                encoded.push(code_unit);
            }
        }

        encoded.extend(std::iter::repeat_n(b'\\' as u16, backslash_count * 2));
        encoded.push(b'"' as u16);
    }

    OsString::from_wide(&encoded)
}

impl Platform for WindowsPlatform {
    fn platform_info(&self) -> gpui::PlatformInfo {
        gpui::PlatformInfo {
            os: gpui::OperatingSystem::Windows,
            target: gpui::PlatformTarget::Native,
        }
    }

    fn background_executor(&self) -> BackgroundExecutor {
        self.background_executor.clone()
    }

    fn foreground_executor(&self) -> ForegroundExecutor {
        self.foreground_executor.clone()
    }

    fn text_system(&self) -> Arc<dyn PlatformTextSystem> {
        self.text_system.clone()
    }

    fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout> {
        Box::new(
            WindowsKeyboardLayout::new()
                .log_err()
                .unwrap_or(WindowsKeyboardLayout::unknown()),
        )
    }

    fn on_keyboard_layout_change(&self, callback: Box<dyn FnMut()>) {
        self.inner
            .state
            .callbacks
            .keyboard_layout_change
            .set(Some(callback));
    }

    fn prevent_app_nap(&self, _reason: &str) -> ActivityGuard {
        ActivityGuard::noop()
    }

    fn prevent_idle_sleep(&self, reason: &str) -> Task<Result<ActivityGuard>> {
        Task::ready(
            PowerRequest::prevent_idle_sleep(reason)
                .map(|request| ActivityGuard::new(move || drop(request))),
        )
    }

    fn run(&self, on_finish_launching: Box<dyn 'static + FnOnce()>) {
        if !self.headless {
            self.connect_initially();
        }
        on_finish_launching();

        let mut msg = MSG::default();
        unsafe {
            loop {
                // `GetMessageW` is where the main thread sleeps, so this is the
                // one point at which it is reliably between units of work
                // rather than mid-frame -- but only when it is actually about
                // to sleep. With messages still queued it returns at once, and
                // announcing there would land the hook between two messages of
                // the same burst; a hook that paces itself would then spend its
                // budget mid-burst and skip the genuine idle point after it.
                // The MFC-style `PM_NOREMOVE` peek is the conventional
                // "is the queue empty" test. See `gpui::set_thread_idle_hook`.
                if !PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE).as_bool() {
                    gpui::thread_idle();
                }
                if !GetMessageW(&mut msg, None, 0, 0).as_bool() {
                    break;
                }
                // Only a GPUI window's keystrokes go through the accelerator
                // path; a hosted native child (a WebView2) keeps its own.
                if !self.inner.translate_accelerator(&msg) {
                    _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }

        self.inner.with_callback(
            |callbacks| &callbacks.quit,
            |callback| {
                callback();
            },
        );
    }

    fn quit(&self) {
        self.foreground_executor()
            .spawn(async { unsafe { PostQuitMessage(0) } })
            .detach();
    }

    fn set_initial_windowing(&self, request: WindowingRequest) {
        *self.initial_windowing.borrow_mut() = Some(request);
    }

    fn request_windowing(&self, request: WindowingRequest) -> Task<Result<()>> {
        if self.headless {
            return Task::ready(Err(anyhow!(
                "a platform created headless can't switch windowing modes"
            )));
        }
        let windowed = self.is_windowed();
        Task::ready(match request {
            WindowingRequest::Headless if !windowed => Err(anyhow!("already headless")),
            WindowingRequest::Headless => {
                self.detach_gpu();
                Ok(())
            }
            WindowingRequest::Windowed(_) if windowed => Err(anyhow!("already windowed")),
            WindowingRequest::Windowed(environment) => {
                check_can_show_windows(&environment).and_then(|()| self.attach_gpu())
            }
        })
    }

    fn graphical_environment(&self) -> Option<GraphicalEnvironment> {
        self.is_windowed().then(GraphicalEnvironment::detect)
    }

    fn restart(&self, binary_path: Option<PathBuf>, arguments: Vec<OsString>) {
        let pid = std::process::id();
        let Some(app_path) = binary_path.or(self.app_path().log_err()) else {
            return;
        };
        let script = r#"
            $pidToWaitFor = $env:ZED_RESTART_PID
            $exePath = $env:ZED_RESTART_EXECUTABLE
            $argumentList = $env:ZED_RESTART_ARGUMENTS

            [Environment]::SetEnvironmentVariable("ZED_RESTART_PID", $null)
            [Environment]::SetEnvironmentVariable("ZED_RESTART_EXECUTABLE", $null)
            [Environment]::SetEnvironmentVariable("ZED_RESTART_ARGUMENTS", $null)

            while ($true) {
                $process = Get-Process -Id $pidToWaitFor -ErrorAction SilentlyContinue
                if (-not $process) {
                    if ([string]::IsNullOrEmpty($argumentList)) {
                        Start-Process -FilePath $exePath
                    } else {
                        Start-Process -FilePath $exePath -ArgumentList $argumentList
                    }
                    break
                }
                Start-Sleep -Seconds 0.1
            }
            "#;

        // Defer spawning to the foreground executor so it runs after the
        // current `AppCell` borrow is released. On Windows, `Command::spawn()`
        // can pump the Win32 message loop (via `CreateProcessW`), which
        // re-enters message handling possibly resulting in another mutable
        // borrow of the `AppCell` ending up with a double borrow panic
        let Some(powershell) = get_powershell() else {
            log::error!("failed to restart: PowerShell is unavailable");
            return;
        };
        self.foreground_executor
            .spawn(async move {
                let mut command = new_std_command(powershell);
                let arguments = encode_restart_arguments(&arguments);
                command
                    .arg("-command")
                    .arg(script)
                    .env("ZED_RESTART_PID", pid.to_string())
                    .env("ZED_RESTART_EXECUTABLE", app_path)
                    .env("ZED_RESTART_ARGUMENTS", arguments);
                #[allow(
                    clippy::disallowed_methods,
                    reason = "We are restarting ourselves, using std command thus is fine"
                )]
                let restart_process = command.spawn();

                match restart_process {
                    Ok(_) => unsafe { PostQuitMessage(0) },
                    Err(e) => log::error!("failed to spawn restart script: {:?}", e),
                }
            })
            .detach();
    }

    fn activate(&self, _ignoring_other_apps: bool) {}

    fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        WindowsDisplay::displays()
    }

    fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        WindowsDisplay::primary_monitor().map(|display| Rc::new(display) as Rc<dyn PlatformDisplay>)
    }

    fn on_displays_changed(&self, callback: Box<dyn FnMut()>) {
        self.inner
            .state
            .callbacks
            .displays_changed
            .set(Some(callback));
    }

    #[cfg(feature = "screen-capture")]
    fn is_screen_capture_supported(&self) -> bool {
        true
    }

    #[cfg(feature = "screen-capture")]
    fn screen_capture_sources(
        &self,
    ) -> futures::channel::oneshot::Receiver<Result<Vec<Rc<dyn ScreenCaptureSource>>>> {
        gpui::scap_screen_capture::scap_screen_sources(&self.foreground_executor)
    }

    fn active_window(&self) -> Option<AnyWindowHandle> {
        let active_window_hwnd = unsafe { GetActiveWindow() };
        self.window_from_hwnd(active_window_hwnd)
            .map(|inner| inner.handle)
    }

    fn open_window(
        &self,
        handle: AnyWindowHandle,
        options: WindowParams,
    ) -> Result<Box<dyn PlatformWindow>> {
        let frame_clocks = match &*self.frame_clocks.borrow() {
            Some(clocks) if self.is_windowed() => clocks.clone(),
            _ => return Err(anyhow!("cannot open windows while headless")),
        };
        let bounds = options.window_bounds;
        let window = WindowsWindow::new(handle, options, self.generate_creation_info(frame_clocks)?)?;
        match bounds {
            WindowBounds::Fullscreen(_) => window.toggle_fullscreen(),
            WindowBounds::Maximized(_) => window.zoom(),
            WindowBounds::Windowed(_) => {}
        }
        let handle = window.get_raw_handle();
        window.state.registered_with_platform.set(true);
        self.raw_window_handles.write().push(TrackedWindow {
            handle: handle.into(),
            frame_request: window.state.frame_request.clone(),
            frame_signal: window.state.frame_signal.clone(),
        });
        // The first frame, and any demand raised while the window was created,
        // before the worker could see it in the list.
        window.state.frame_request.request_and_wake();

        Ok(Box::new(window))
    }

    fn window_appearance(&self) -> WindowAppearance {
        system_appearance().log_err().unwrap_or_default()
    }

    fn open_url(&self, url: &str) {
        if url.is_empty() {
            return;
        }
        let url_string = url.to_string();
        self.foreground_executor.background_executor()
            .spawn(async move {
                open_target(&url_string)
                    .with_context(|| format!("Opening url: {}", url_string))
                    .log_err();
            })
            .detach();
    }

    fn on_open_urls(&self, callback: Box<dyn FnMut(Vec<String>)>) {
        self.inner.state.callbacks.open_urls.set(Some(callback));
    }

    fn prompt_for_paths(
        &self,
        options: PathPromptOptions,
    ) -> Receiver<Result<Option<Vec<PathBuf>>>> {
        let owner = self
            .find_current_active_window()
            .and_then(|hwnd| self.window_from_hwnd(hwnd))
            .map(|window| window.dialog_owner.clone());
        crate::dialog::show_dialog(owner, &self.foreground_executor, move |window| {
            file_open_dialog(options, Some(window))
        })
    }

    fn prompt_for_new_path(
        &self,
        directory: &Path,
        suggested_name: Option<&str>,
    ) -> Receiver<Result<Option<PathBuf>>> {
        let directory = directory.to_owned();
        let suggested_name = suggested_name.map(|s| s.to_owned());
        let owner = self
            .find_current_active_window()
            .and_then(|hwnd| self.window_from_hwnd(hwnd))
            .map(|window| window.dialog_owner.clone());
        crate::dialog::show_dialog(owner, &self.foreground_executor, move |window| {
            file_save_dialog(directory, suggested_name, Some(window))
        })
    }

    fn reveal_path(&self, path: &Path) {
        if path.as_os_str().is_empty() {
            return;
        }
        let path = path.to_path_buf();
        self.foreground_executor.background_executor()
            .spawn(async move {
                open_target_in_explorer(&path)
                    .with_context(|| format!("Revealing path {} in explorer", path.display()))
                    .log_err();
            })
            .detach();
    }

    fn open_with_system(&self, path: &Path) {
        if path.as_os_str().is_empty() {
            return;
        }
        let path = path.to_path_buf();
        self.foreground_executor.background_executor()
            .spawn(async move {
                open_target(&path)
                    .with_context(|| format!("Opening {} with system", path.display()))
                    .log_err();
            })
            .detach();
    }

    fn on_quit(&self, callback: Box<dyn FnMut() -> bool>) {
        self.inner.state.callbacks.quit.set(Some(callback));
    }

    fn on_reopen(&self, callback: Box<dyn FnMut()>) {
        self.inner.state.callbacks.reopen.set(Some(callback));
    }

    fn on_system_sleep(&self, callback: Box<dyn FnMut()>) {
        self.inner.state.callbacks.system_sleep.set(Some(callback));
    }

    fn on_system_wake(&self, callback: Box<dyn FnMut()>) {
        self.inner.state.callbacks.system_wake.set(Some(callback));
        let mut notification = self.suspend_resume_notification.borrow_mut();
        if notification.is_none() {
            *notification = unsafe {
                // SAFETY: self.handle is the platform window receiving WM_POWERBROADCAST.
                RegisterSuspendResumeNotification(
                    HANDLE(self.handle.0),
                    DEVICE_NOTIFY_WINDOW_HANDLE,
                )
                .log_err()
            };
        }
    }

    fn power_mode(&self) -> PowerMode {
        if self.inner.state.low_power_mode_enabled.get() {
            PowerMode::LowPower
        } else {
            PowerMode::HighPower
        }
    }

    fn on_power_mode_change(&self, callback: Box<dyn FnMut()>) {
        self.inner
            .state
            .callbacks
            .low_power_mode_change
            .set(Some(callback));
        let mut notification = self.power_saving_notification.borrow_mut();
        if notification.is_none() {
            *notification = unsafe {
                RegisterPowerSettingNotification(
                    HANDLE(self.handle.0),
                    &GUID_POWER_SAVING_STATUS,
                    DEVICE_NOTIFY_WINDOW_HANDLE,
                )
                .log_err()
            };
        }
    }

    fn set_app_identity(&self, identifier: &str, name: &str) {
        // If the process has package identity, it's automatally granted an AUMID by the system.
        if self.has_package_identity {
            return;
        }

        let identifier_utf16 = windows::core::HSTRING::from(identifier);
        // SAFETY: `identifier_utf16` outlives the call and is null-terminated.
        if let Err(error) = unsafe {
            windows::Win32::UI::Shell::SetCurrentProcessExplicitAppUserModelID(
                windows::core::PCWSTR(identifier_utf16.as_ptr()),
            )
        } {
            log::warn!("failed to set the process AppUserModelID: {error}");
        }
        *self.app_identity.borrow_mut() = Some((identifier.to_string(), name.to_string()));
    }

    fn show_system_notification(&self, notification: gpui::SystemNotification) {
        let app_identity = self.app_identity.borrow().clone();
        self.system_notifications.borrow_mut().show(
            self.has_package_identity,
            app_identity,
            notification,
        );
    }

    fn dismiss_system_notification(&self, tag: &str) -> Task<()> {
        self.system_notifications
            .borrow_mut()
            .dismiss(&self.foreground_executor, tag)
    }

    fn on_system_notification_response(
        &self,
        callback: Box<dyn FnMut(gpui::SystemNotificationResponse)>,
    ) {
        self.system_notifications
            .borrow_mut()
            .on_response(&self.foreground_executor, callback);
    }

    fn set_dock_menu(&self, menus: Vec<MenuItem>, _keymap: &Keymap) {
        self.set_dock_menus(menus);
    }

    fn on_app_menu_action(&self, callback: Box<dyn FnMut(&dyn Action)>) {
        self.inner
            .state
            .callbacks
            .app_menu_action
            .set(Some(callback));
    }

    fn app_path(&self) -> Result<PathBuf> {
        Ok(std::env::current_exe()?)
    }

    fn path_for_auxiliary_executable(&self, name: &str) -> Result<PathBuf> {
        gpui_util::sibling_executable(name)
    }

    fn set_cursor_style(&self, style: CursorStyle) {
        let hcursor = load_cursor(style);
        if self.inner.state.current_cursor.get().map(|c| c.0) != hcursor.map(|c| c.0) {
            self.post_message(
                WM_GPUI_CURSOR_STYLE_CHANGED,
                WPARAM(self.inner.validation_number),
                LPARAM(hcursor.map_or(0, |c| c.0 as isize)),
            );
            self.inner.state.current_cursor.set(hcursor);
        }
    }

    fn hide_cursor_until_mouse_moves(&self) {
        if !self
            .inner
            .state
            .cursor_visible
            .swap(false, Ordering::Relaxed)
        {
            return;
        }

        for handle in self.raw_window_handles.read().iter() {
            let Some(window) = window_from_hwnd(handle.as_raw()) else {
                continue;
            };
            if window.state.hovered.get() {
                unsafe { SetCursor(None) };
                break;
            }
        }
    }

    fn is_cursor_visible(&self) -> bool {
        self.inner.state.cursor_visible.load(Ordering::Relaxed)
    }

    fn should_auto_hide_scrollbars(&self) -> bool {
        should_auto_hide_scrollbars().log_err().unwrap_or(false)
    }

    fn write_to_clipboard(&self, item: ClipboardItem) {
        write_to_clipboard(item);
    }

    fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        self.inner.read_from_clipboard()
    }

    fn set_clipboard_image_preferences(&self, preferences: ClipboardImagePreferences) {
        self.inner
            .clipboard_image_preferences
            .replace(Some(preferences));
    }

    fn write_credentials(&self, url: &str, username: &str, password: &[u8]) -> Task<Result<()>> {
        // CredWriteW rejects larger blobs with the opaque RPC error
        // 0x800706F7 "The stub received bad data", so fail with a clear
        // message instead.
        if password.len() > CRED_MAX_CREDENTIAL_BLOB_SIZE as usize {
            return Task::ready(Err(anyhow!(
                "credential for {url} is {} bytes, which exceeds the Windows Credential Manager limit of {CRED_MAX_CREDENTIAL_BLOB_SIZE} bytes",
                password.len()
            )));
        }
        let password = password.to_vec();
        let mut username = username.encode_utf16().chain(Some(0)).collect_vec();
        let mut target_name = windows_credentials_target_name(url)
            .encode_utf16()
            .chain(Some(0))
            .collect_vec();
        self.foreground_executor.background_executor().spawn(async move {
            let credentials = CREDENTIALW {
                LastWritten: unsafe { GetSystemTimeAsFileTime() },
                Flags: CRED_FLAGS(0),
                Type: CRED_TYPE_GENERIC,
                TargetName: PWSTR::from_raw(target_name.as_mut_ptr()),
                CredentialBlobSize: password.len() as u32,
                CredentialBlob: password.as_ptr() as *mut _,
                Persist: CRED_PERSIST_LOCAL_MACHINE,
                UserName: PWSTR::from_raw(username.as_mut_ptr()),
                ..CREDENTIALW::default()
            };
            unsafe {
                CredWriteW(&credentials, 0).map_err(|err| {
                    anyhow!(
                        "Failed to write credentials to Windows Credential Manager: {}",
                        err,
                    )
                })?;
            }
            Ok(())
        })
    }

    fn read_credentials(&self, url: &str) -> Task<Result<Option<(String, Vec<u8>)>>> {
        let target_name = windows_credentials_target_name(url)
            .encode_utf16()
            .chain(Some(0))
            .collect_vec();
        self.foreground_executor.background_executor().spawn(async move {
            let mut credentials: *mut CREDENTIALW = std::ptr::null_mut();
            let result = unsafe {
                CredReadW(
                    PCWSTR::from_raw(target_name.as_ptr()),
                    CRED_TYPE_GENERIC,
                    None,
                    &mut credentials,
                )
            };

            if let Err(err) = result {
                // ERROR_NOT_FOUND means the credential doesn't exist.
                // Return Ok(None) to match macOS and Linux behavior.
                if err.code() == ERROR_NOT_FOUND.to_hresult() {
                    return Ok(None);
                }
                return Err(err.into());
            }

            if credentials.is_null() {
                return Ok(None);
            }

            // SAFETY: `CredReadW` succeeded, so this points to a valid `CREDENTIALW` until `CredFree` below.
            let result = unsafe { username_and_password(&*credentials) };
            unsafe { CredFree(credentials as *const _ as _) };
            result.map(Some)
        })
    }

    fn delete_credentials(&self, url: &str) -> Task<Result<()>> {
        let target_name = windows_credentials_target_name(url)
            .encode_utf16()
            .chain(Some(0))
            .collect_vec();
        self.foreground_executor.background_executor().spawn(async move {
            unsafe {
                CredDeleteW(
                    PCWSTR::from_raw(target_name.as_ptr()),
                    CRED_TYPE_GENERIC,
                    None,
                )?
            };
            Ok(())
        })
    }

    fn register_url_scheme(&self, _: &str) -> Task<anyhow::Result<()>> {
        Task::ready(Err(anyhow!("register_url_scheme unimplemented")))
    }

    fn perform_dock_menu_action(&self, action: usize) {
        unsafe {
            PostMessageW(
                Some(self.handle),
                WM_GPUI_DOCK_MENU_ACTION,
                WPARAM(self.inner.validation_number),
                LPARAM(action as isize),
            )
            .log_err();
        }
    }

    fn update_jump_list(
        &self,
        menus: Vec<MenuItem>,
        entries: Vec<SmallVec<[PathBuf; 2]>>,
    ) -> Task<Vec<SmallVec<[PathBuf; 2]>>> {
        self.update_jump_list(menus, entries)
    }
}

impl WindowsPlatformInner {
    pub(crate) fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        let preferences = self.clipboard_image_preferences.borrow().clone();
        read_from_clipboard(preferences.as_ref())
    }

    fn new(context: &mut PlatformWindowCreateContext) -> Result<Rc<Self>> {
        let state = WindowsPlatformState::new(context.directx_devices.take());
        Ok(Rc::new(Self {
            state,
            clipboard_image_preferences: RefCell::default(),
            raw_window_handles: context.raw_window_handles.clone(),
            dispatcher: context
                .dispatcher
                .as_ref()
                .context("missing dispatcher")?
                .clone(),
            validation_number: context.validation_number,
            main_receiver: context
                .main_receiver
                .take()
                .context("missing main receiver")?,
        }))
    }

    fn window_from_hwnd(&self, hwnd: HWND) -> Option<Rc<WindowsWindowInner>> {
        self.raw_window_handles
            .upgrade()?
            .read()
            .iter()
            .find(|window| window.as_raw() == hwnd)
            .and_then(|window| window_from_hwnd(window.as_raw()))
    }

    fn translate_accelerator(&self, msg: &MSG) -> bool {
        if msg.message != WM_KEYDOWN && msg.message != WM_SYSKEYDOWN {
            return false;
        }

        self.window_from_hwnd(msg.hwnd)
            .is_some_and(|window| window.handle_keydown_msg(msg.wParam, msg.lParam) == Some(0))
    }

    /// Calls `project` to project to the corresponding callback field, removes it from callbacks, calls `f` with the callback and then puts the callback back.
    fn with_callback<T>(
        &self,
        project: impl Fn(&PlatformCallbacks) -> &Cell<Option<T>>,
        f: impl FnOnce(&mut T),
    ) {
        let callback = project(&self.state.callbacks).take();
        if let Some(mut callback) = callback {
            f(&mut callback);
            project(&self.state.callbacks).set(Some(callback));
        }
    }

    fn handle_msg(
        self: &Rc<Self>,
        handle: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let handled = match msg {
            WM_GPUI_CLOSE_ONE_WINDOW
            | WM_GPUI_TASK_DISPATCHED_ON_MAIN_THREAD
            | WM_GPUI_DOCK_MENU_ACTION
            | WM_GPUI_KEYBOARD_LAYOUT_CHANGED
            | WM_GPUI_DISPLAYS_CHANGED
            | WM_GPUI_GPU_DEVICE_LOST => self.handle_gpui_events(msg, wparam, lparam),
            WM_POWERBROADCAST => self.handle_power_broadcast(wparam, lparam),
            WM_DISPLAYCHANGE => self.handle_display_change(handle),
            WM_QUERYENDSESSION => Some(1),
            WM_ENDSESSION if wparam.0 != 0 => self.handle_end_session(),
            _ => None,
        };
        if let Some(result) = handled {
            LRESULT(result)
        } else {
            unsafe { DefWindowProcW(handle, msg, wparam, lparam) }
        }
    }

    fn handle_gpui_events(&self, message: u32, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        if wparam.0 != self.validation_number {
            log::error!("Wrong validation number while processing message: {message}");
            return None;
        }
        match message {
            WM_GPUI_CLOSE_ONE_WINDOW => {
                self.close_one_window(HWND(lparam.0 as _));
                Some(0)
            }
            WM_GPUI_TASK_DISPATCHED_ON_MAIN_THREAD => self.run_foreground_task(),
            WM_GPUI_DOCK_MENU_ACTION => self.handle_dock_action_event(lparam.0 as _),
            WM_GPUI_KEYBOARD_LAYOUT_CHANGED => self.handle_keyboard_layout_change(),
            WM_GPUI_DISPLAYS_CHANGED => self.handle_displays_changed(),
            WM_GPUI_GPU_DEVICE_LOST => self.handle_device_lost(lparam),
            _ => unreachable!(),
        }
    }

    fn handle_display_change(&self, handle: HWND) -> Option<isize> {
        // Broadcasts can be delivered while the app is mid-update, e.g. inside a
        // COM call, so report the change from the message loop instead.
        unsafe {
            PostMessageW(
                Some(handle),
                WM_GPUI_DISPLAYS_CHANGED,
                WPARAM(self.validation_number),
                LPARAM(0),
            )
            .log_err();
        }
        Some(0)
    }

    fn handle_displays_changed(&self) -> Option<isize> {
        if let Some(nudge) = &*self.state.recovery_nudge.borrow() {
            nudge.displays_changed();
        }
        self.with_callback(
            |callbacks| &callbacks.displays_changed,
            |callback| callback(),
        );
        Some(0)
    }

    fn handle_end_session(&self) -> Option<isize> {
        let mut shutdown_completed = false;
        self.with_callback(
            |callbacks| &callbacks.quit,
            |callback| shutdown_completed = callback(),
        );
        log::logger().flush();
        if shutdown_completed {
            std::process::exit(0);
        }

        // Shutdown couldn't run synchronously, since the AppCell is already borrowed.
        // Windows may terminate the application as soon as we return from this handler, but if we post a WM_QUIT message now,
        // we may get to gracefully shut down the app before we're terminated by the OS.
        unsafe { PostQuitMessage(0) };
        Some(0)
    }

    fn close_one_window(&self, target_window: HWND) -> bool {
        let Some(all_windows) = self.raw_window_handles.upgrade() else {
            log::error!("Failed to upgrade raw window handles");
            return false;
        };
        let mut lock = all_windows.write();
        // Upstream asserts that a close request always names a registered
        // window; `WindowsWindowState::registered_with_platform` is what keeps
        // that true here, by not posting the request at all for a window whose
        // creation failed before `open_window` could register it. The handle
        // value can already name a newer window, so the destroyed entry (its
        // request was closed in `WM_DESTROY`) is the one to remove.
        let index = lock
            .iter()
            .position(|handle| {
                handle.as_raw() == target_window && handle.frame_request.is_closed()
            })
            .or_else(|| {
                lock.iter()
                    .position(|handle| handle.as_raw() == target_window)
            })
            .unwrap();
        lock.remove(index);

        lock.is_empty()
    }

    #[inline]
    fn run_foreground_task(&self) -> Option<isize> {
        const MAIN_TASK_TIMEOUT: u128 = 10;

        let start = std::time::Instant::now();
        'tasks: loop {
            'timeout_loop: loop {
                if start.elapsed().as_millis() >= MAIN_TASK_TIMEOUT {
                    log::debug!("foreground task timeout reached");
                    // we spent our budget on gpui tasks, we likely have a lot of work queued so drain system events first to stay responsive
                    // then quit out of foreground work to allow us to process other gpui events first before returning back to foreground task work
                    // if we don't we might not for example process window quit events
                    let mut msg = MSG::default();
                    let process_message = |msg: &_| {
                        if !self.translate_accelerator(msg) {
                            _ = unsafe { TranslateMessage(msg) };
                            unsafe { DispatchMessageW(msg) };
                        }
                    };
                    let peek_msg = |msg: &mut _, msg_kind| unsafe {
                        PeekMessageW(msg, None, 0, 0, PM_REMOVE | msg_kind).as_bool()
                    };
                    // We need to process a paint message here as otherwise we will re-enter `run_foreground_task` before painting if we have work remaining.
                    // The reason for this is that windows prefers custom application message processing over system messages.
                    if peek_msg(&mut msg, PM_QS_PAINT) {
                        process_message(&msg);
                    }
                    while peek_msg(&mut msg, PM_QS_INPUT) {
                        process_message(&msg);
                    }
                    // Allow the main loop to process other gpui events before going back into `run_foreground_task`
                    self.dispatcher.repost_wake();
                    break 'tasks;
                }
                let mut main_receiver = self.main_receiver.clone();
                match main_receiver.try_pop() {
                    Ok(Some(runnable)) => WindowsDispatcher::execute_runnable(runnable),
                    _ => break 'timeout_loop,
                }
            }

            // Someone could enqueue a Runnable here. The flag is still true, so they will not PostMessage.
            // We need to check for those Runnables after we clear the flag.
            self.dispatcher.wake_posted.store(false, Ordering::Release);
            let mut main_receiver = self.main_receiver.clone();
            match main_receiver.try_pop() {
                Ok(Some(runnable)) => {
                    self.dispatcher.wake_posted.store(true, Ordering::Release);

                    WindowsDispatcher::execute_runnable(runnable);
                }
                _ => break 'tasks,
            }
        }

        // Re-stamp the depth at drain exit: the enqueue-side stamp goes stale
        // downward once the queue empties and nothing new is sent, which
        // would make an idle-time crash report claim a deep queue.
        let queued = self.main_receiver.len();
        gpui::queue::MAIN_THREAD_QUEUE_DEPTH.store(queued, Ordering::Relaxed);
        if queued == 0 {
            // Draining to empty is the only proof the starvation ended, and so
            // the only safe point to re-arm the runaway-queue alarm.
            self.dispatcher.rearm_queue_alarm();
        }

        Some(0)
    }

    fn handle_dock_action_event(&self, action_idx: usize) -> Option<isize> {
        let Some(action) = self
            .state
            .jump_list
            .borrow()
            .dock_menus
            .get(action_idx)
            .map(|dock_menu| dock_menu.action.boxed_clone())
        else {
            log::error!("Dock menu for index {action_idx} not found");
            return Some(1);
        };
        self.with_callback(
            |callbacks| &callbacks.app_menu_action,
            |callback| callback(&*action),
        );
        Some(0)
    }

    fn handle_keyboard_layout_change(&self) -> Option<isize> {
        self.with_callback(
            |callbacks| &callbacks.keyboard_layout_change,
            |callback| callback(),
        );
        Some(0)
    }

    fn handle_power_broadcast(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        match wparam.0 as u32 {
            PBT_APMSUSPEND => {
                self.with_callback(|callbacks| &callbacks.system_sleep, |callback| callback());
            }
            PBT_APMRESUMEAUTOMATIC => {
                self.with_callback(|callbacks| &callbacks.system_wake, |callback| callback());
            }
            PBT_POWERSETTINGCHANGE => {
                if let Some(enabled) = unsafe { power_saving_status(lparam) } {
                    if self.state.low_power_mode_enabled.replace(enabled) != enabled {
                        self.with_callback(
                            |callbacks| &callbacks.low_power_mode_change,
                            |callback| callback(),
                        );
                    }
                }
            }
            _ => {}
        }
        Some(1)
    }

    fn handle_device_lost(&self, lparam: LPARAM) -> Option<isize> {
        let directx_devices = lparam.0 as *const DirectXDevices;
        let directx_devices = unsafe { &*directx_devices };
        let mut current = self.state.directx_devices.borrow_mut();
        // The platform may have switched to headless while the device was being recovered.
        if current.is_some() {
            *current = Some(directx_devices.clone());
        }

        Some(0)
    }
}

unsafe fn power_saving_status(lparam: LPARAM) -> Option<bool> {
    let setting = unsafe { (lparam.0 as *const POWERBROADCAST_SETTING).as_ref()? };
    if setting.PowerSetting != GUID_POWER_SAVING_STATUS || setting.DataLength != 4 {
        return None;
    }
    let data = unsafe {
        std::ptr::addr_of!(setting.Data)
            .cast::<u32>()
            .read_unaligned()
    };
    match data {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

impl Drop for WindowsPlatform {
    fn drop(&mut self) {
        // Not joined: a clock can be sending this thread a message. Each
        // exits once it wakes, and the compositor clock drops its reference
        // to the devices then.
        if let Some(clocks) = self.frame_clocks.borrow_mut().take() {
            clocks.stop();
        }
        unsafe {
            if let Some(notification) = self.suspend_resume_notification.borrow_mut().take() {
                // SAFETY: notification was returned by RegisterSuspendResumeNotification.
                UnregisterSuspendResumeNotification(notification).log_err();
            }
            if let Some(notification) = self.power_saving_notification.borrow_mut().take() {
                UnregisterPowerSettingNotification(notification).log_err();
            }
            DestroyWindow(self.handle)
                .context("Destroying platform window")
                .log_err();
            OleUninitialize();
        }
    }
}

pub(crate) struct WindowCreationInfo {
    pub(crate) icon: HICON,
    pub(crate) executor: ForegroundExecutor,
    pub(crate) current_cursor: Option<HCURSOR>,
    pub(crate) cursor_visible: Arc<AtomicBool>,
    pub(crate) drop_target_helper: IDropTargetHelper,
    pub(crate) validation_number: usize,
    pub(crate) main_receiver: PriorityQueueReceiver<RunnableVariant>,
    pub(crate) platform_window_handle: HWND,
    pub(crate) windows_build_number: u32,
    pub(crate) disable_direct_composition: bool,
    pub(crate) directx_devices: DirectXDevices,
    /// Flag to instruct the `VSyncProvider` thread to invalidate the directx devices
    /// as resizing them has failed, causing us to have lost at least the render target.
    pub(crate) invalidate_devices: Arc<AtomicBool>,
    /// Wakes the clock that ticks the window when it asks for a frame.
    pub(crate) frame_clocks: Arc<FrameClocks>,
    /// Shared with [`WindowsPlatformState::draw_coordinator`] and every other window.
    pub(crate) draw_coordinator: Rc<DrawCoordinator>,
}

struct PlatformWindowCreateContext {
    inner: Option<Result<Rc<WindowsPlatformInner>>>,
    raw_window_handles: std::sync::Weak<RwLock<SmallVec<[TrackedWindow; 4]>>>,
    validation_number: usize,
    main_sender: Option<PriorityQueueSender<RunnableVariant>>,
    main_receiver: Option<PriorityQueueReceiver<RunnableVariant>>,
    directx_devices: Option<DirectXDevices>,
    dispatcher: Option<Arc<WindowsDispatcher>>,
}

fn has_package_identity() -> bool {
    let mut package_full_name_length = 0;
    let result = unsafe {
        windows::Win32::Storage::Packaging::Appx::GetCurrentPackageFullName(
            &mut package_full_name_length,
            None,
        )
    };
    if result == ERROR_INSUFFICIENT_BUFFER {
        true
    } else if result == APPMODEL_ERROR_NO_PACKAGE {
        false
    } else {
        log::warn!("failed to determine whether the process has package identity: {result:?}");
        false
    }
}

fn open_target(target: impl AsRef<OsStr>) -> Result<()> {
    let target = target.as_ref();
    let ret = unsafe {
        ShellExecuteW(
            None,
            windows::core::w!("open"),
            &HSTRING::from(target),
            None,
            None,
            SW_SHOWDEFAULT,
        )
    };
    if ret.0 as isize <= 32 {
        Err(anyhow::anyhow!(
            "Unable to open target: {}",
            std::io::Error::last_os_error()
        ))
    } else {
        Ok(())
    }
}

fn open_target_in_explorer(target: &Path) -> Result<()> {
    let dir = target.parent().context("No parent folder found")?;
    let desktop = unsafe { SHGetDesktopFolder()? };

    let mut dir_item = std::ptr::null_mut();
    unsafe {
        desktop.ParseDisplayName(
            HWND::default(),
            None,
            &HSTRING::from(dir),
            None,
            &mut dir_item,
            std::ptr::null_mut(),
        )?;
    }

    let mut file_item = std::ptr::null_mut();
    unsafe {
        desktop.ParseDisplayName(
            HWND::default(),
            None,
            &HSTRING::from(target),
            None,
            &mut file_item,
            std::ptr::null_mut(),
        )?;
    }

    let highlight = [file_item as *const _];
    unsafe { SHOpenFolderAndSelectItems(dir_item as _, Some(&highlight), 0) }.or_else(|err| {
        if err.code().0 == ERROR_FILE_NOT_FOUND.0 as i32 {
            // On some systems, the above call mysteriously fails with "file not
            // found" even though the file is there.  In these cases, ShellExecute()
            // seems to work as a fallback (although it won't select the file).
            open_target(dir).context("Opening target parent folder")
        } else {
            Err(anyhow::anyhow!("Can not open target path: {}", err))
        }
    })
}

fn file_open_dialog(
    options: PathPromptOptions,
    window: Option<HWND>,
) -> Result<Option<Vec<PathBuf>>> {
    let folder_dialog: IFileOpenDialog =
        unsafe { CoCreateInstance(&FileOpenDialog, None, CLSCTX_ALL)? };

    let mut dialog_options = FOS_FILEMUSTEXIST;
    if options.multiple {
        dialog_options |= FOS_ALLOWMULTISELECT;
    }
    if options.directories {
        dialog_options |= FOS_PICKFOLDERS;
    }

    unsafe {
        folder_dialog.SetOptions(dialog_options)?;

        if let Some(prompt) = options.prompt {
            let prompt: &str = &prompt;
            folder_dialog.SetOkButtonLabel(&HSTRING::from(prompt))?;
        }

        if let Err(error) = folder_dialog.Show(window) {
            if error.code() == HRESULT::from_win32(ERROR_CANCELLED.0) {
                return Ok(None);
            }
            return Err(error.into());
        }
    }

    let results = unsafe { folder_dialog.GetResults()? };
    let file_count = unsafe { results.GetCount()? };
    if file_count == 0 {
        return Ok(None);
    }

    let mut paths = Vec::with_capacity(file_count as usize);
    for i in 0..file_count {
        let item = unsafe { results.GetItemAt(i)? };
        paths.push(shell_item_path(&item)?);
    }

    Ok(Some(paths))
}

fn file_save_dialog(
    directory: PathBuf,
    suggested_name: Option<String>,
    window: Option<HWND>,
) -> Result<Option<PathBuf>> {
    let dialog: IFileSaveDialog = unsafe { CoCreateInstance(&FileSaveDialog, None, CLSCTX_ALL)? };
    if !directory.to_string_lossy().is_empty()
        && let Some(full_path) = directory
            .canonicalize()
            .context("failed to canonicalize directory")
            .log_err()
    {
        let full_path = dunce::simplified(&full_path);
        let full_path_string = full_path.display().to_string();
        let path_item: IShellItem =
            unsafe { SHCreateItemFromParsingName(&HSTRING::from(full_path_string), None)? };
        unsafe {
            dialog
                .SetFolder(&path_item)
                .context("failed to set dialog folder")
                .log_err()
        };
    }

    if let Some(suggested_name) = suggested_name {
        unsafe {
            dialog
                .SetFileName(&HSTRING::from(suggested_name))
                .context("failed to set file name")
                .log_err()
        };
    }

    unsafe {
        dialog.SetFileTypes(&[Common::COMDLG_FILTERSPEC {
            pszName: windows::core::w!("All files"),
            pszSpec: windows::core::w!("*.*"),
        }])?;
        if let Err(error) = dialog.Show(window) {
            if error.code() == HRESULT::from_win32(ERROR_CANCELLED.0) {
                return Ok(None);
            }
            return Err(error.into());
        }
    }
    let shell_item = unsafe { dialog.GetResult()? };
    shell_item_path(&shell_item).map(Some)
}

fn shell_item_path(item: &IShellItem) -> Result<PathBuf> {
    // SAFETY: The item belongs to the calling dialog thread's COM apartment.
    let path = unsafe { item.GetDisplayName(SIGDN_FILESYSPATH)? };
    anyhow::ensure!(!path.is_null(), "Shell item has no file system path");
    // SAFETY: GetDisplayName returns a null-terminated string allocated by the COM task allocator.
    // Copy it before releasing it, including when UTF-16 conversion fails.
    unsafe {
        let result = path.to_string();
        CoTaskMemFree(Some(path.0.cast()));
        Ok(PathBuf::from(result?))
    }
}

fn load_icon() -> Result<HICON> {
    let module = unsafe { GetModuleHandleW(None).context("unable to get module handle")? };
    let handle = unsafe {
        LoadImageW(
            Some(module.into()),
            windows::core::PCWSTR(1 as _),
            IMAGE_ICON,
            0,
            0,
            LR_DEFAULTSIZE | LR_SHARED,
        )
        .context("unable to load icon file")?
    };
    Ok(HICON(handle.0))
}

/// `windows-core` caches agile WinRT factories for the process lifetime but
/// doesn't keep COM alive if OLE is already initialized on first activation.
/// Without a persistent MTA, the last `OleUninitialize` can unload the DLL
/// behind a cached factory. Establish the MTA before allowing any activation:
/// pinning it later cannot repair a stale pointer.
/// See https://github.com/microsoft/windows-rs/issues/1169.
fn keep_winrt_factories_loaded() -> Result<()> {
    static PINNED: Mutex<bool> = Mutex::new(false);

    let mut pinned = PINNED.lock();
    if !*pinned {
        // SAFETY: This runs during platform startup, outside DllMain and process
        // shutdown. We intentionally never decrement the MTA usage count so it
        // outlives every platform, just like the cached factories.
        unsafe { CoIncrementMTAUsage() }.context("unable to keep WinRT factories loaded")?;
        *pinned = true;
    }
    Ok(())
}

#[inline]
fn should_auto_hide_scrollbars() -> Result<bool> {
    let ui_settings = UISettings::new()?;
    Ok(ui_settings.AutoHideScrollBars()?)
}

fn check_device_lost(device: &ID3D11Device) -> bool {
    let device_state = unsafe { device.GetDeviceRemovedReason() };
    match device_state {
        Ok(_) => false,
        Err(err) => {
            #[cfg(test)]
            crate::native_tests::device_removed(err.code().0);
            log::error!("DirectX device lost detected: {:?}", err);
            true
        }
    }
}

/// Checks that this process can show windows in the session `environment` names.
fn check_can_show_windows(environment: &GraphicalEnvironment) -> Result<()> {
    let current = GraphicalEnvironment::detect().session_id;
    if let (Some(requested), Some(current)) = (environment.session_id, current)
        && requested != current
    {
        return Err(anyhow!(
            "windows can only be shown in this process's session ({current}), not session \
             {requested}"
        ));
    }
    if !is_window_station_visible() {
        return Err(anyhow!(
            "this process's window station is not interactive, so it can't show windows"
        ));
    }
    Ok(())
}

/// Whether this process's window station has a visible desktop. A service's, or an SSH login's,
/// doesn't.
fn is_window_station_visible() -> bool {
    use windows::Win32::System::StationsAndDesktops::{
        GetProcessWindowStation, GetUserObjectInformationW, UOI_FLAGS, USEROBJECTFLAGS,
    };

    let Ok(station) = (unsafe { GetProcessWindowStation() }) else {
        return false;
    };
    let mut flags = USEROBJECTFLAGS::default();
    // SAFETY: `flags` is valid for writes of the size passed.
    let result = unsafe {
        GetUserObjectInformationW(
            HANDLE(station.0),
            UOI_FLAGS,
            Some(&mut flags as *mut USEROBJECTFLAGS as *mut std::ffi::c_void),
            std::mem::size_of::<USEROBJECTFLAGS>() as u32,
            None,
        )
    };
    result.is_ok() && flags.dwFlags & WSF_VISIBLE as u32 != 0
}

/// The open windows at one moment, copied out of the platform's list so that
/// the list is not locked while the caller talks to them.
fn snapshot_windows(
    all_windows: &RwLock<SmallVec<[TrackedWindow; 4]>>,
) -> SmallVec<[(SafeHwnd, Arc<FrameRequest>); 4]> {
    all_windows
        .read()
        .iter()
        .filter(|window| !window.frame_request.is_closed())
        .map(|window| (window.handle, window.frame_request.clone()))
        .collect()
}

/// Synchronously sends `message` to each window of `windows` that is still
/// open, returning how many answered [`DEVICE_REBUILD_FAILED`].
///
/// Must be called with the window list unlocked. `SendMessageW` blocks until
/// the UI thread handles the message, and the UI thread takes the list for
/// writing whenever a window opens or closes: holding even a read lock across
/// the send leaves each thread waiting on the other. A window destroyed (or
/// whose handle value was reused by another thread's window) since the
/// snapshot is skipped; one destroyed during the send makes `SendMessageW`
/// fail harmlessly, and the receiving window checks `validation_number`.
fn send_to_windows(
    windows: &[(SafeHwnd, Arc<FrameRequest>)],
    ui_thread: u32,
    message: u32,
    validation_number: usize,
    lparam: Option<LPARAM>,
) -> usize {
    let mut failed = 0;
    for (hwnd, frame_request) in windows {
        if frame_request.is_closed()
            || unsafe { GetWindowThreadProcessId(hwnd.as_raw(), None) } != ui_thread
        {
            continue;
        }
        #[cfg(test)]
        crate::native_tests::recovery_sending();
        let result = unsafe {
            SendMessageW(
                hwnd.as_raw(),
                message,
                Some(WPARAM(validation_number)),
                lparam,
            )
        };
        if result.0 == DEVICE_REBUILD_FAILED {
            failed += 1;
        }
    }
    failed
}

fn handle_gpu_device_lost(
    directx_devices: &mut DirectXDevices,
    platform_window: HWND,
    validation_number: usize,
    ui_thread: u32,
    all_windows: &std::sync::Weak<RwLock<SmallVec<[TrackedWindow; 4]>>>,
) -> Result<()> {
    #[cfg(test)]
    crate::native_tests::recovery_started();
    // Here we wait a bit to ensure the system has time to recover from the device lost state.
    // If we don't wait, the final drawing result will be blank.
    std::thread::sleep(std::time::Duration::from_millis(350));

    *directx_devices = try_to_recover_from_device_lost(|| {
        DirectXDevices::new().context("Failed to recreate new DirectX devices after device lost")
    })?;
    log::info!("DirectX devices successfully recreated.");

    let lparam = LPARAM(directx_devices as *const _ as _);
    unsafe {
        SendMessageW(
            platform_window,
            WM_GPUI_GPU_DEVICE_LOST,
            Some(WPARAM(validation_number)),
            Some(lparam),
        );
    }

    // Taken after the platform window has the new devices: a window opened
    // from here on is created with them, so missing it here is harmless.
    let Some(windows) = all_windows.upgrade().map(|all_windows| snapshot_windows(&all_windows))
    else {
        return Ok(());
    };
    let failed = send_to_windows(
        &windows,
        ui_thread,
        WM_GPUI_GPU_DEVICE_LOST,
        validation_number,
        Some(lparam),
    );
    std::thread::sleep(std::time::Duration::from_millis(200));
    send_to_windows(
        &windows,
        ui_thread,
        WM_GPUI_FORCE_UPDATE_WINDOW,
        validation_number,
        None,
    );
    #[cfg(test)]
    crate::native_tests::recovery_finished();
    // Recovered again, the devices are offered to every window, so one whose
    // renderer failed to rebuild is retried with the others.
    if failed > 0 {
        return Err(anyhow!(
            "{failed} of {} windows failed to rebuild their renderers on the new devices",
            windows.len()
        ));
    }
    Ok(())
}

const PLATFORM_WINDOW_CLASS_NAME: PCWSTR = w!("Zed::PlatformWindow");

fn register_platform_window_class() {
    let wc = WNDCLASSW {
        lpfnWndProc: Some(window_procedure),
        lpszClassName: PCWSTR(PLATFORM_WINDOW_CLASS_NAME.as_ptr()),
        ..Default::default()
    };
    unsafe { RegisterClassW(&wc) };
}

unsafe extern "system" fn window_procedure(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_NCCREATE {
        let params = unsafe { &*(lparam.0 as *const CREATESTRUCTW) };
        let creation_context = params.lpCreateParams as *mut PlatformWindowCreateContext;
        let creation_context = unsafe { &mut *creation_context };

        let Some(main_sender) = creation_context.main_sender.take() else {
            creation_context.inner = Some(Err(anyhow!("missing main sender")));
            return LRESULT(0);
        };
        creation_context.dispatcher = Some(Arc::new(WindowsDispatcher::new(
            main_sender,
            hwnd,
            creation_context.validation_number,
        )));

        return match WindowsPlatformInner::new(creation_context) {
            Ok(inner) => {
                let weak = Box::new(Rc::downgrade(&inner));
                unsafe { set_window_long(hwnd, GWLP_USERDATA, Box::into_raw(weak) as isize) };
                creation_context.inner = Some(Ok(inner));
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            Err(error) => {
                creation_context.inner = Some(Err(error));
                LRESULT(0)
            }
        };
    }

    let ptr = get_window_long(hwnd, GWLP_USERDATA) as *mut Weak<WindowsPlatformInner>;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let inner = unsafe { &*ptr };
    let result = if let Some(inner) = inner.upgrade() {
        if cfg!(debug_assertions) {
            let inner = std::panic::AssertUnwindSafe(inner);
            match std::panic::catch_unwind(|| { inner }.handle_msg(hwnd, msg, wparam, lparam)) {
                Ok(result) => result,
                Err(_) => std::process::abort(),
            }
        } else {
            inner.handle_msg(hwnd, msg, wparam, lparam)
        }
    } else {
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    };

    if msg == WM_NCDESTROY {
        unsafe { set_window_long(hwnd, GWLP_USERDATA, 0) };
        unsafe { drop(Box::from_raw(ptr)) };
    }

    result
}

/// Copies the username and secret out of a credential returned by `CredReadW`.
///
/// Both `UserName` and `CredentialBlob` are optional in Credential Manager and
/// come back as null pointers when absent, so they are treated as empty here.
///
/// # Safety
///
/// A non-null `UserName` must point to a NUL-terminated wide string and a
/// non-null `CredentialBlob` must be readable for `CredentialBlobSize` bytes,
/// as is the case for credentials returned by `CredReadW`.
unsafe fn username_and_password(credential: &CREDENTIALW) -> Result<(String, Vec<u8>)> {
    let username = if credential.UserName.is_null() {
        String::new()
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { credential.UserName.to_string()? }
    };
    let password = if credential.CredentialBlob.is_null() {
        Vec::new()
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe {
            std::slice::from_raw_parts(
                credential.CredentialBlob,
                credential.CredentialBlobSize as usize,
            )
        }
        .to_vec()
    };
    Ok((username, password))
}

#[cfg(test)]
mod tests {
    use std::ffi::{OsStr, OsString};

    use crate::clipboard::read_raw_clipboard_text;
    use crate::write_to_clipboard;
    use gpui::ClipboardItem;
    use windows::Win32::Security::Credentials::{
        CRED_PERSIST_SESSION, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree, CredReadW,
        CredWriteW,
    };
    use windows::core::{PCWSTR, PWSTR};

    use super::{encode_restart_arguments, username_and_password};

    #[test]
    fn test_read_credential_with_username() {
        assert_eq!(
            round_trip_credential(Some("alice"), b"secret"),
            ("alice".to_string(), b"secret".to_vec())
        );
    }

    #[test]
    fn test_read_credential_without_username() {
        assert_eq!(
            round_trip_credential(None, b"secret"),
            (String::new(), b"secret".to_vec())
        );
    }

    fn round_trip_credential(username: Option<&str>, secret: &[u8]) -> (String, Vec<u8>) {
        let mut target_name: Vec<u16> = format!(
            "zed-test-{}-{}",
            std::process::id(),
            username.unwrap_or_default()
        )
        .encode_utf16()
        .chain(Some(0))
        .collect();
        let mut username: Vec<u16> = username
            .map(|username| username.encode_utf16().chain(Some(0)).collect())
            .unwrap_or_default();
        let mut secret = secret.to_vec();
        let credential = CREDENTIALW {
            Type: CRED_TYPE_GENERIC,
            TargetName: PWSTR::from_raw(target_name.as_mut_ptr()),
            CredentialBlobSize: secret.len() as u32,
            CredentialBlob: secret.as_mut_ptr(),
            Persist: CRED_PERSIST_SESSION,
            UserName: if username.is_empty() {
                PWSTR::null()
            } else {
                PWSTR::from_raw(username.as_mut_ptr())
            },
            ..CREDENTIALW::default()
        };
        let target_name = PCWSTR::from_raw(target_name.as_ptr());
        unsafe { CredWriteW(&credential, 0) }.unwrap();

        let mut credentials: *mut CREDENTIALW = std::ptr::null_mut();
        unsafe { CredReadW(target_name, CRED_TYPE_GENERIC, None, &mut credentials) }.unwrap();
        let result = unsafe { username_and_password(&*credentials) };
        unsafe { CredFree(credentials as *const _ as _) };
        unsafe { CredDeleteW(target_name, CRED_TYPE_GENERIC, None) }.unwrap();
        result.unwrap()
    }

    #[test]
    fn test_encode_restart_arguments() {
        assert_eq!(encode_restart_arguments(&[]), OsStr::new(""));
        assert_eq!(
            encode_restart_arguments(&[
                OsString::from("--user-data-dir"),
                OsString::from(r"C:\Zed Data"),
            ]),
            OsStr::new(r#""--user-data-dir" "C:\Zed Data""#)
        );
        assert_eq!(
            encode_restart_arguments(&[OsString::from(r"C:\")]),
            OsStr::new(r#""C:\\""#)
        );
    }

    #[test]
    fn test_clipboard() {
        let read_from_clipboard = || crate::read_from_clipboard(None);
        let item = ClipboardItem::new_string("你好，我是张小白".to_string());
        write_to_clipboard(item.clone());
        assert_eq!(read_from_clipboard(), Some(item));

        let item = ClipboardItem::new_string("12345".to_string());
        write_to_clipboard(item.clone());
        assert_eq!(read_from_clipboard(), Some(item));

        let item = ClipboardItem::new_string_with_json_metadata("abcdef".to_string(), vec![3, 4]);
        write_to_clipboard(item.clone());
        assert_eq!(read_from_clipboard(), Some(item));

        let item =
            ClipboardItem::new_string_with_json_metadata("before\0after".to_string(), vec![12]);
        write_to_clipboard(item);
        assert_eq!(
            read_from_clipboard(),
            Some(ClipboardItem::new_string_with_json_metadata(
                "before after".to_string(),
                vec![12],
            )),
        );

        let item = ClipboardItem::new_string_with_json_metadata("a\nb\nc".to_string(), vec![5]);
        write_to_clipboard(item.clone());
        assert_eq!(read_raw_clipboard_text().as_deref(), Some("a\r\nb\r\nc"));
        assert_eq!(read_from_clipboard(), Some(item));

        let item =
            ClipboardItem::new_string_with_json_metadata("a\r\nb\nc\rd".to_string(), vec![6]);
        write_to_clipboard(item);
        assert_eq!(read_raw_clipboard_text().as_deref(), Some("a\r\nb\r\nc\rd"));
        assert_eq!(
            read_from_clipboard(),
            Some(ClipboardItem::new_string_with_json_metadata(
                "a\nb\nc\rd".to_string(),
                vec![6],
            )),
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_winrt_factories_survive_sequential_platform_lifetimes() {
        const CHILD_ENV: &str = "GPUI_WINRT_FACTORY_CHILD";
        const COMPLETED: &str = "Both WinRT platform lifetimes completed";

        if std::env::var_os(CHILD_ENV).is_some() {
            for _ in 0..2 {
                let _platform =
                    super::WindowsPlatform::new(true).expect("WindowsPlatform::new(true)");
                // Release UISettings before teardown, leaving only the cached factory.
                super::should_auto_hide_scrollbars().expect("read scrollbar settings");
            }
            println!("{COMPLETED}");
            return;
        }

        let exe = std::env::current_exe().expect("current test executable path");
        let output = super::new_std_command(&exe)
            .args([
                "--exact",
                "platform::tests::test_winrt_factories_survive_sequential_platform_lifetimes",
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .output()
            .expect("failed to spawn isolated child test process");

        // libtest also exits successfully when the exact filter matches no tests.
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains(COMPLETED),
            "child test did not complete (status {:?})\nstdout:\n{stdout}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

#[cfg(test)]
mod window_broadcast_tests {
    use std::{
        sync::{Arc, Once, mpsc},
        time::{Duration, Instant},
    };

    use gpui::PlatformFrameSignal;
    use parking_lot::{Mutex, RwLock};
    use smallvec::SmallVec;
    use windows::{
        Win32::{
            Foundation::{HWND, LPARAM, LRESULT, WPARAM},
            System::Threading::GetCurrentThreadId,
            UI::WindowsAndMessaging::{
                CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW,
                GetQueueStatus, HWND_MESSAGE, MSG, PM_REMOVE, PeekMessageW, PostQuitMessage,
                QS_SENDMESSAGE, RegisterClassW, WINDOW_EX_STYLE, WINDOW_STYLE, WM_USER,
                WNDCLASSW,
            },
        },
        core::w,
    };

    use super::{TrackedWindow, send_to_windows, snapshot_windows};
    use crate::{FrameClocks, FrameRequest};

    const TEST_MESSAGE: u32 = WM_USER + 0x200;
    const STOP_MESSAGE: u32 = WM_USER + 0x201;

    /// Handles that received `TEST_MESSAGE`, as `isize`.
    static RECEIVED: Mutex<Vec<isize>> = Mutex::new(Vec::new());

    unsafe extern "system" fn receiver_procedure(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match message {
            TEST_MESSAGE => {
                RECEIVED.lock().push(hwnd.0 as isize);
                LRESULT(0)
            }
            STOP_MESSAGE => {
                unsafe { PostQuitMessage(0) };
                LRESULT(0)
            }
            _ => unsafe { DefWindowProcW(hwnd, message, wparam, lparam) },
        }
    }

    /// A message-only window owned by the calling thread.
    fn receiver_window() -> HWND {
        static REGISTER: Once = Once::new();
        let class_name = w!("GpuiWindowBroadcastTest");
        REGISTER.call_once(|| {
            let class = WNDCLASSW {
                lpfnWndProc: Some(receiver_procedure),
                lpszClassName: class_name,
                ..Default::default()
            };
            assert_ne!(unsafe { RegisterClassW(&class) }, 0);
        });
        unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                class_name,
                None,
                WINDOW_STYLE(0),
                0,
                0,
                0,
                0,
                Some(HWND_MESSAGE),
                None,
                None,
                None,
            )
        }
        .unwrap()
    }

    fn tracked(hwnd: HWND, clocks: &Arc<FrameClocks>) -> TrackedWindow {
        TrackedWindow {
            handle: hwnd.into(),
            frame_request: FrameRequest::new(clocks.clone()),
            frame_signal: Arc::new(PlatformFrameSignal::new()),
        }
    }

    fn received(hwnd: HWND) -> usize {
        RECEIVED
            .lock()
            .iter()
            .filter(|received| **received == hwnd.0 as isize)
            .count()
    }

    /// The hang the device-loss recovery used to leave open: the clock thread
    /// held the window list's read lock while `SendMessageW` waited for the UI
    /// thread, and the UI thread, opening or closing a window, waited for the
    /// write lock instead of pumping that message. Each waited for the other.
    ///
    /// Reproduced without a GPU reset by blocking the sender in the broadcast
    /// itself: the UI thread does not pump until the sent message is queued
    /// for it, then takes the write lock as `open_window` would.
    #[test]
    fn a_window_can_open_while_the_device_recovery_waits_on_the_ui_thread() {
        let hwnd = receiver_window();
        let clocks = FrameClocks::new().unwrap();
        let all_windows = Arc::new(RwLock::new(SmallVec::<[TrackedWindow; 4]>::new()));
        all_windows.write().push(tracked(hwnd, &clocks));
        let ui_thread = unsafe { GetCurrentThreadId() };

        let sender = std::thread::spawn({
            let all_windows = all_windows.clone();
            move || {
                let windows = snapshot_windows(&all_windows);
                send_to_windows(&windows, ui_thread, TEST_MESSAGE, 0, None);
            }
        });

        // `GetQueueStatus` reports the pending send without dispatching it,
        // so the sender is still blocked inside `SendMessageW` afterwards.
        let deadline = Instant::now() + Duration::from_secs(10);
        while (unsafe { GetQueueStatus(QS_SENDMESSAGE) } >> 16) & QS_SENDMESSAGE.0 == 0 {
            assert!(Instant::now() < deadline, "the broadcast never sent");
            std::thread::sleep(Duration::from_millis(1));
        }
        let opening = all_windows.try_write_for(Duration::from_secs(2));
        assert!(
            opening.is_some(),
            "the window list stayed locked while its holder waited on the UI thread"
        );
        drop(opening);

        let deadline = Instant::now() + Duration::from_secs(10);
        while received(hwnd) == 0 {
            assert!(Instant::now() < deadline, "the sent message was never handled");
            let mut message = MSG::default();
            // Peeking delivers pending sent messages.
            while unsafe { PeekMessageW(&mut message, None, 0, 0, PM_REMOVE) }.as_bool() {
                unsafe { DispatchMessageW(&message) };
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        sender.join().unwrap();
        assert_eq!(received(hwnd), 1);
        unsafe { DestroyWindow(hwnd) }.unwrap();
    }

    /// A window destroyed since the snapshot (its request closed in
    /// `WM_DESTROY`), and a handle value now owned by another thread, are
    /// skipped rather than sent a pointer meant for a live GPUI window.
    #[test]
    fn closed_and_foreign_windows_are_not_messaged() {
        let clocks = FrameClocks::new().unwrap();
        let open = receiver_window();
        let closed = receiver_window();

        let (foreign_sender, foreign_receiver) = mpsc::channel();
        let foreign_thread = std::thread::spawn(move || {
            let hwnd = receiver_window();
            foreign_sender.send(hwnd.0 as isize).unwrap();
            let mut message = MSG::default();
            while unsafe { GetMessageW(&mut message, None, 0, 0) }.as_bool() {
                unsafe { DispatchMessageW(&message) };
            }
            unsafe { DestroyWindow(hwnd) }.unwrap();
        });
        let foreign = HWND(foreign_receiver.recv().unwrap() as _);

        let all_windows = RwLock::new(SmallVec::<[TrackedWindow; 4]>::new());
        for hwnd in [open, closed, foreign] {
            all_windows.write().push(tracked(hwnd, &clocks));
        }
        let windows = snapshot_windows(&all_windows);
        assert_eq!(windows.len(), 3);
        windows[1].1.close();

        // Sent from the owning thread, so delivery is a direct call.
        send_to_windows(
            &windows,
            unsafe { GetCurrentThreadId() },
            TEST_MESSAGE,
            0,
            None,
        );
        assert_eq!(received(open), 1);
        assert_eq!(received(closed), 0);
        assert_eq!(received(foreign), 0);

        // A snapshot leaves out windows already closed when it is taken.
        assert_eq!(snapshot_windows(&all_windows).len(), 2);

        unsafe {
            super::SendMessageW(foreign, STOP_MESSAGE, None, None);
            DestroyWindow(open).unwrap();
            DestroyWindow(closed).unwrap();
        }
        foreign_thread.join().unwrap();
    }
}
