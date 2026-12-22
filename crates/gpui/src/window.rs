#[cfg(feature = "profiler")]
use crate::DebugFrameOverlayMode;
#[cfg(any(feature = "inspector", debug_assertions))]
use crate::Inspector;
#[cfg(feature = "profiler")]
use crate::profiler;
use crate::subscription::SingleSubscriberSet;
use crate::taffy::TaffyLayoutEngine;
use crate::{
    Action, AnyElement, AnyImageCache, AnyTooltip, AnyView, App, AppContext, Arena, Asset,
    AsyncWindowContext, AtlasKey, AtlasTextureId, AtlasTile, AvailableSpace, BackdropBlur,
    Background, BorderStyle, Bounds, BoxShadow, Capslock, Context, Corners, CursorHideMode,
    CursorStyle, Decorations, DevicePixels, DispatchActionListener, DispatchNodeId, DispatchTree,
    DisplayId, Edges, Effect, Entity, EntityId, EventEmitter, FileDropEvent, FontId, Global,
    GlobalElementId, GlyphId, GpuSpecs, Hsla, ImageId, InputHandler, InputPreference, IsZero,
    KeyBinding, KeyContext, KeyDownEvent, KeyEvent, Keystroke, KeystrokeEvent, LayoutId,
    LineLayoutIndex, Modifiers, ModifiersChangedEvent, MonochromeSprite, MouseButton, MouseEvent,
    MouseMoveEvent, MouseUpEvent, NativeMenuItem, OffsetCycle, OpacityCycle, PaintedPath, Path,
    PathHash, Pixels, PlatformAtlas, PlatformDisplay, PlatformInput, PlatformInputHandler,
    PlatformWindow, Point, PolychromeSprite, PresentOutcome, Priority, PromptButton, PromptLevel,
    Quad, Render, RenderGlyphParams, RenderImage, RenderImageParams, RenderSvgParams, Replay,
    ResizeEdge, Rgba, SMOOTH_SVG_SCALE_FACTOR, SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y,
    ScaledPixels, Scene, Shadow, SharedString, Size, SpriteEffect, StrikethroughStyle, Style,
    Subscription, SystemWindowTab, SystemWindowTabController, Task,
    TextInputConfiguration, TextInputStateChange, TextRenderingMode, TextStyle,
    TextStyleRefinement, ThermalState, TimeTransition, TransformationMatrix, Underline,
    UnderlineStyle, WindowAppearance, WindowBackgroundAppearance, WindowBounds, WindowControls,
    WindowDecorations, WindowGlassStyle, WindowInsets, WindowOptions, WindowParams,
    WindowTextSystem, WindowVisibility, point, prelude::*, px, rems, size, transparent_black,
};

use crate::gestures::{GestureTuning, RecognizedTouchGesture, TouchGestureRecognizer};
use crate::interactive::TouchEvent;
use anyhow::{Context as _, Result, anyhow};
use derive_more::{Deref, DerefMut};
use futures::channel::oneshot;
use gpui_scheduler::Instant;
use gpui_util::{
    ResultExt,
    collections::{FxHashMap, FxHashSet},
    measure, post_inc,
};
use itertools::FoldWhile::{Continue, Done};
use itertools::Itertools;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_foundation::CFRetained;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_video::CVPixelBuffer;
use parking_lot::{RwLock, RwLockUpgradableReadGuard};
use raw_window_handle::{HandleError, HasDisplayHandle, HasWindowHandle};
use refineable::Refineable;
use slotmap::SlotMap;
use smallvec::SmallVec;
use std::{
    any::{Any, TypeId},
    borrow::Cow,
    cell::{Cell, RefCell},
    cmp,
    fmt::{Debug, Display},
    hash::{Hash, Hasher},
    marker::PhantomData,
    mem,
    ops::Range,
    rc::Rc,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    },
    thread::AccessError,
    time::Duration,
};
use uuid::Uuid;

pub(crate) mod a11y;
#[cfg(feature = "profiler")]
mod draw_profile;
mod frame_work;
mod glyph_painting;
mod rounded_clip;
pub(crate) use rounded_clip::RoundedClipRegion;
mod layout_keys;
#[cfg(test)]
mod layout_retention_tests;
#[cfg(test)]
mod replay_tests;
pub(crate) mod view_retention;
mod prompts;
mod tab_stop;

pub use a11y::A11ySubtreeBuilder;
pub use frame_work::{FrameWorkStats, ViewRebuildCounts};
pub use view_retention::{DrawDependency, ViewRebuildReason};
pub(crate) use frame_work::add_elapsed;
pub(crate) use glyph_painting::{LineGlyphPainter, LineGlyphsLayout};
mod native_view;
use native_view::NativeViewState;
pub use native_view::{NativeView, NativeViewId};
use tab_stop::TabStopMap;

use self::a11y::A11y;
#[cfg(not(target_family = "wasm"))]
use self::a11y::ROOT_NODE_ID;
use crate::arena::SHRINK_AFTER_DURATION;
use crate::util::{
    CapacityShrink, atomic_incr_if_not_zero, ceil_to_device_pixel, floor_to_device_pixel,
    round_half_toward_zero, round_half_toward_zero_f64, round_stroke_to_device_pixel,
    round_to_device_pixel,
};
pub use prompts::*;

/// Default window size used when no explicit size is provided.
pub const DEFAULT_WINDOW_SIZE: Size<Pixels> = size(px(1536.), px(1095.));

/// A 6:5 aspect ratio minimum window size to be used for functional,
/// additional-to-main-Zed windows, like the settings and rules library windows.
pub const DEFAULT_ADDITIONAL_WINDOW_SIZE: Size<Pixels> = Size {
    width: Pixels(900.),
    height: Pixels(750.),
};

/// Represents the two different phases when dispatching events.
#[derive(Default, Copy, Clone, Debug, Eq, PartialEq)]
pub enum DispatchPhase {
    /// After the capture phase comes the bubble phase, in which mouse event listeners are
    /// invoked front to back and keyboard event listeners are invoked from the focused element
    /// to the root of the element tree. This is the phase you'll most commonly want to use when
    /// registering event listeners.
    #[default]
    Bubble,
    /// During the initial capture phase, mouse event listeners are invoked back to front, and keyboard
    /// listeners are invoked from the root of the tree downward toward the focused element. This phase
    /// is used for special purposes such as clearing the "pressed" state for click events. If
    /// you stop event propagation during this phase, you need to know what you're doing. Handlers
    /// outside of the immediate region may rely on detecting non-local events during this phase.
    Capture,
}

impl DispatchPhase {
    /// Returns true if this represents the "bubble" phase.
    #[inline]
    pub fn bubble(self) -> bool {
        self == DispatchPhase::Bubble
    }

    /// Returns true if this represents the "capture" phase.
    #[inline]
    pub fn capture(self) -> bool {
        self == DispatchPhase::Capture
    }
}

struct WindowInvalidatorInner {
    #[cfg(feature = "profiler")]
    window_id: WindowId,
    dirty: bool,
    draw_phase: DrawPhase,
    dirty_views: FxHashSet<EntityId>,
    update_count: usize,
    #[cfg(feature = "profiler")]
    frame_dirty: FrameDirtyAccumulator,
    platform_waker: Option<Rc<dyn Fn()>>,
}

/// Per-frame invalidation bookkeeping, drained at draw time and emitted to the
/// frame profiler. Tracks when the current frame first became dirty and how
/// many invalidations were coalesced into it, whenever the profiler is
/// compiled in. Retention of the resulting per-frame records is what
/// `profiler::trace_enabled()` controls, not this measurement.
#[cfg(feature = "profiler")]
#[derive(Default)]
struct FrameDirtyAccumulator {
    dirty_at: Option<Instant>,
    invalidations: u64,
}

#[derive(Clone)]
pub(crate) struct WindowInvalidator {
    inner: Rc<RefCell<WindowInvalidatorInner>>,
}

impl WindowInvalidator {
    pub(crate) fn new(#[allow(unused_variables)] window_id: WindowId) -> Self {
        WindowInvalidator {
            inner: Rc::new(RefCell::new(WindowInvalidatorInner {
                #[cfg(feature = "profiler")]
                window_id,
                dirty: true,
                draw_phase: DrawPhase::None,
                dirty_views: FxHashSet::default(),
                update_count: 0,
                #[cfg(feature = "profiler")]
                frame_dirty: FrameDirtyAccumulator::default(),
                platform_waker: None,
            })),
        }
    }

    pub(crate) fn invalidate_view(&self, entity: EntityId, cx: &mut App) -> bool {
        let mut inner = self.inner.borrow_mut();
        inner.update_count += 1;
        inner.dirty_views.insert(entity);
        if inner.draw_phase == DrawPhase::None {
            #[cfg(feature = "profiler")]
            let dirty_at = Self::record_frame_dirty(&mut inner, || cx.background_executor().now());
            let became_dirty = !inner.dirty;
            inner.dirty = true;
            let waker = became_dirty.then(|| inner.platform_waker.clone()).flatten();
            #[cfg(feature = "profiler")]
            let window_id = inner.window_id;
            drop(inner);
            #[cfg(feature = "profiler")]
            if became_dirty {
                profiler::journal::record_frame_pending(window_id, dirty_at);
            }
            cx.push_effect(Effect::Notify { emitter: entity });
            if let Some(waker) = waker {
                waker();
            }
            true
        } else {
            false
        }
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.inner.borrow().dirty
    }

    /// Marks the window dirty or clean. `now` reads the clock of the window's
    /// app scheduler, for timestamping when the frame became dirty.
    pub(crate) fn set_dirty(
        &self,
        dirty: bool,
        #[cfg(feature = "profiler")] now: impl FnOnce() -> Instant,
    ) {
        let mut inner = self.inner.borrow_mut();
        let became_dirty = dirty && !inner.dirty;
        inner.dirty = dirty;
        if dirty {
            inner.update_count += 1;
        }
        #[cfg(feature = "profiler")]
        let dirty_at = dirty.then(|| Self::record_frame_dirty(&mut inner, now));
        let waker = became_dirty.then(|| inner.platform_waker.clone()).flatten();
        #[cfg(feature = "profiler")]
        let window_id = inner.window_id;
        drop(inner);
        #[cfg(feature = "profiler")]
        if became_dirty && let Some(dirty_at) = dirty_at {
            profiler::journal::record_frame_pending(window_id, dirty_at);
        }
        if let Some(waker) = waker {
            waker();
        }
    }

    pub(crate) fn set_platform_waker(&self, waker: Option<Rc<dyn Fn()>>) {
        let mut inner = self.inner.borrow_mut();
        inner.platform_waker = waker;
        let waker = inner.dirty.then(|| inner.platform_waker.clone()).flatten();
        drop(inner);
        if let Some(waker) = waker {
            waker();
        }
    }

    /// Wakes the platform's frame-request source so a frame request is
    /// delivered even if the platform stops requesting frames for idle
    /// windows. No-op on platforms without a frame waker.
    pub(crate) fn wake_platform(&self) {
        let waker = self.inner.borrow().platform_waker.clone();
        if let Some(waker) = waker {
            waker();
        }
    }

    pub(crate) fn set_phase(&self, phase: DrawPhase) {
        self.inner.borrow_mut().draw_phase = phase
    }

    pub(crate) fn update_count(&self) -> usize {
        self.inner.borrow().update_count
    }

    #[cfg(feature = "profiler")]
    fn record_frame_dirty(
        inner: &mut WindowInvalidatorInner,
        now: impl FnOnce() -> Instant,
    ) -> Instant {
        let dirty_at = *inner.frame_dirty.dirty_at.get_or_insert_with(now);
        inner.frame_dirty.invalidations += 1;
        dirty_at
    }

    #[cfg(feature = "profiler")]
    fn take_frame_dirty(&self) -> FrameDirtyAccumulator {
        mem::take(&mut self.inner.borrow_mut().frame_dirty)
    }

    pub(crate) fn take_views(&self) -> FxHashSet<EntityId> {
        mem::take(&mut self.inner.borrow_mut().dirty_views)
    }

    pub(crate) fn replace_views(&self, views: FxHashSet<EntityId>) {
        self.inner.borrow_mut().dirty_views = views;
    }

    pub(crate) fn not_drawing(&self) -> bool {
        self.inner.borrow().draw_phase == DrawPhase::None
    }

    #[track_caller]
    pub(crate) fn debug_assert_paint(&self) {
        debug_assert!(
            matches!(self.inner.borrow().draw_phase, DrawPhase::Paint),
            "this method can only be called during paint"
        );
    }

    #[track_caller]
    pub(crate) fn debug_assert_prepaint(&self) {
        debug_assert!(
            matches!(self.inner.borrow().draw_phase, DrawPhase::Prepaint),
            "this method can only be called during request_layout, or prepaint"
        );
    }

    pub(crate) fn is_painting(&self) -> bool {
        matches!(self.inner.borrow().draw_phase, DrawPhase::Paint)
    }

    #[track_caller]
    pub(crate) fn debug_assert_paint_or_prepaint(&self) {
        debug_assert!(
            matches!(
                self.inner.borrow().draw_phase,
                DrawPhase::Paint | DrawPhase::Prepaint
            ),
            "this method can only be called during request_layout, prepaint, or paint"
        );
    }
}

type AnyObserver = Box<dyn FnMut(&mut Window, &mut App) -> bool + 'static>;

pub(crate) type AnyWindowFocusListener =
    Box<dyn FnMut(&WindowFocusEvent, &mut Window, &mut App) -> bool + 'static>;

pub(crate) struct WindowFocusEvent {
    pub(crate) previous_focus_path: SmallVec<[FocusId; 8]>,
    pub(crate) current_focus_path: SmallVec<[FocusId; 8]>,
}

impl WindowFocusEvent {
    pub(crate) fn is_focus_in(&self, focus_id: FocusId) -> bool {
        !self.previous_focus_path.contains(&focus_id) && self.current_focus_path.contains(&focus_id)
    }

    pub(crate) fn is_focus_out(&self, focus_id: FocusId) -> bool {
        self.previous_focus_path.contains(&focus_id) && !self.current_focus_path.contains(&focus_id)
    }
}

/// This is provided when subscribing for `Context::on_focus_out` events.
pub struct FocusOutEvent {
    /// A weak focus handle representing what was blurred.
    pub blurred: WeakFocusHandle,
}

slotmap::new_key_type! {
    /// A globally unique identifier for a focusable element.
    pub struct FocusId;
}

thread_local! {
    /// Fallback arena used when no app-specific arena is active.
    /// In production, each window draw sets CURRENT_ELEMENT_ARENA to the app's arena.
    pub(crate) static ELEMENT_ARENA: RefCell<Arena> = RefCell::new(Arena::new(1024 * 1024));

    /// Points to the current App's element arena during draw operations.
    /// This allows multiple test Apps to have isolated arenas, preventing
    /// cross-session corruption when the scheduler interleaves their tasks.
    static CURRENT_ELEMENT_ARENA: Cell<Option<*const RefCell<Arena>>> = const { Cell::new(None) };
}

/// Whether a window draw is currently in progress on this thread.
///
/// This holds exactly while an `ElementArenaScope` is active: nested scopes
/// restore the previous (still set) arena pointer, so `CURRENT_ELEMENT_ARENA`
/// is `Some` from the outermost draw's start to its end.
///
/// The `on_request_frame` callback uses this to defer draw requests that
/// arrive re-entrantly while a draw is already on the stack (e.g. via nested
/// message pumping in the Windows window procedure), instead of running a
/// nested draw or panicking on the already-borrowed App.
pub(crate) fn draw_in_progress() -> bool {
    CURRENT_ELEMENT_ARENA.with(|current| current.get().is_some())
}

/// Allocates an element in the current arena. Uses the app-specific arena if one
/// is active (during draw), otherwise falls back to the thread-local ELEMENT_ARENA.
#[inline(always)]
pub(crate) fn with_element_arena<R>(callback: impl FnOnce(&mut Arena) -> R) -> R {
    let mut callback = Some(callback);
    let mut result = None;
    let access = with_element_arena_erased(&mut |arena| {
        result = Some(callback.take().expect("arena callback runs once")(arena));
    });
    drop(callback);
    access.expect("cannot access a Thread Local Storage value during or after destruction");
    result.expect("arena callback produces a result")
}

/// Scope guard that sets CURRENT_ELEMENT_ARENA for the duration of a draw
/// operation and tracks the arena's scope depth, so that a nested draw's
/// `ArenaClearNeeded::clear` is deferred rather than freeing memory the outer
/// draw still references (see `Arena::clear`).
///
/// Call [`ElementArenaScope::exit`] with the same arena that was entered to
/// obtain the [`ArenaClearNeeded`] token the draw now owes; requiring `exit`
/// makes it impossible to request a clear before the scope has ended. The
/// scope's teardown — restoring the thread-local and balancing `begin_scope`
/// with `end_scope` — happens in `Drop`, so the arena's scope depth stays
/// balanced on every path, including when a panic unwinds a draw before `exit`
/// is reached. (If teardown lived only in `exit`, such a panic would leave the
/// scope depth permanently elevated and defer every future clear, leaking
/// memory unboundedly.)
pub(crate) struct ElementArenaScope {
    /// The entered arena: compared against the argument in `exit`, and
    /// dereferenced in `Drop` to end its scope (see the SAFETY note there).
    entered: *const RefCell<Arena>,
    previous: Option<*const RefCell<Arena>>,
    exited: bool,
}

impl ElementArenaScope {
    /// Enter a scope where element allocations use the given arena.
    pub(crate) fn enter(arena: &RefCell<Arena>) -> Self {
        arena.borrow_mut().begin_scope();
        let previous = CURRENT_ELEMENT_ARENA.with(|current| {
            let prev = current.get();
            current.set(Some(arena as *const RefCell<Arena>));
            prev
        });
        Self {
            entered: arena as *const RefCell<Arena>,
            previous,
            exited: false,
        }
    }

    /// End the scope: restores the previously-current arena and ends the
    /// arena's clear-deferral scope. Returns the token for the arena clear the
    /// draw now owes; producing it here makes it impossible to request a clear
    /// before the scope has ended (which would be silently deferred forever).
    ///
    /// Panics if passed a different arena than was entered: ending the scope
    /// of the wrong arena would unbalance two arenas' scope depths, allowing
    /// one of them to clear while a draw still references its memory.
    pub(crate) fn exit(mut self, arena: &RefCell<Arena>) -> ArenaClearNeeded {
        assert!(
            std::ptr::eq(self.entered, arena),
            "ElementArenaScope::exit called with a different arena than was entered"
        );
        self.exited = true;
        // Teardown (restoring the thread-local and ending the arena's
        // clear-deferral scope) runs in `Drop`, which fires both here — `self`
        // is dropped as `exit` returns, before the token reaches the caller —
        // and when a panic unwinds the draw before `exit` is reached.
        ArenaClearNeeded::new(arena)
    }
}

impl Drop for ElementArenaScope {
    fn drop(&mut self) {
        // Teardown lives here (rather than in `exit`) so it runs exactly once on
        // every path: `exit` consumes and drops the guard on the normal path,
        // and unwinding drops it on the panic path. Balancing `begin_scope` here
        // keeps the arena's scope depth correct even when a draw panics; if this
        // only happened in `exit`, a panic between `enter` and `exit` would leave
        // the depth elevated and defer every future clear.
        CURRENT_ELEMENT_ARENA.with(|current| {
            current.set(self.previous);
        });
        // SAFETY: `entered` came from a `&RefCell<Arena>` in `enter`, and the
        // arena (owned by the `App` being drawn) outlives this guard on both the
        // normal and unwinding paths, since the guard is a local of the draw.
        unsafe { &*self.entered }.borrow_mut().end_scope();
        if !self.exited && !std::thread::panicking() {
            debug_assert!(false, "ElementArenaScope dropped without calling exit()");
            log::error!(
                "ElementArenaScope dropped without calling exit(); \
                 the arena clear for this draw was never requested"
            );
        }
    }
}

/// Returned when the element arena has been used and so must be cleared before the next draw.
#[must_use]
pub struct ArenaClearNeeded {
    /// Identity of the arena that was drawn into. Only ever compared against
    /// another pointer in `clear`; never dereferenced.
    arena: *const RefCell<Arena>,
}

impl ArenaClearNeeded {
    /// Create a new ArenaClearNeeded token for the App whose arena was drawn
    /// into. Private: the only way to obtain one is [`ElementArenaScope::exit`].
    fn new(arena: &RefCell<Arena>) -> Self {
        Self {
            arena: arena as *const RefCell<Arena>,
        }
    }

    /// Clear the element arena of the App the draw ran against. If an enclosing
    /// draw is still in progress (this draw was nested inside it), the clear is
    /// deferred to the enclosing draw's own `ArenaClearNeeded` so that its live
    /// allocations aren't freed.
    ///
    /// Panics if passed a different App than the draw ran against, since
    /// clearing another App's arena could free memory its draws still
    /// reference.
    pub fn clear(self, cx: &mut App) {
        assert!(
            std::ptr::eq(self.arena, &*cx.element_arena),
            "ArenaClearNeeded::clear called with a different App than the draw ran against"
        );
        let now = cx.background_executor().now();
        RefCell::borrow_mut(&cx.element_arena).clear_at(now);
    }
}

#[derive(Default)]
pub(crate) struct FocusMap {
    pub(crate) handles: SlotMap<FocusId, FocusRef>,
    pub(crate) dropped_handles: Vec<FocusId>,
}

pub(crate) struct FocusRef {
    pub(crate) ref_count: AtomicUsize,
    pub(crate) tab_index: isize,
    pub(crate) tab_stop: bool,
}

impl FocusId {
    /// Obtains whether the element associated with this handle is currently focused.
    pub fn is_focused(&self, window: &Window) -> bool {
        window.focus == Some(*self)
    }

    /// Obtains whether the element associated with this handle contains the focused
    /// element or is itself focused.
    pub fn contains_focused(&self, window: &Window, cx: &App) -> bool {
        window
            .focused(cx)
            .is_some_and(|focused| self.contains(focused.id, window))
    }

    /// Obtains whether the element associated with this handle is contained within the
    /// focused element or is itself focused.
    pub fn within_focused(&self, window: &Window, cx: &App) -> bool {
        let focused = window.focused(cx);
        focused.is_some_and(|focused| focused.id.contains(*self, window))
    }

    /// Obtains whether this handle contains the given handle in the most recently rendered frame.
    pub(crate) fn contains(&self, other: Self, window: &Window) -> bool {
        window.note_actions_read();
        window
            .rendered_frame
            .dispatch_tree
            .focus_contains(*self, other)
    }
}

/// A handle which can be used to track and manipulate the focused element in a window.
pub struct FocusHandle {
    pub(crate) id: FocusId,
    handles: Arc<RwLock<FocusMap>>,
    /// The index of this element in the tab order.
    pub tab_index: isize,
    /// Whether this element can be focused by tab navigation.
    pub tab_stop: bool,
}

impl std::fmt::Debug for FocusHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_fmt(format_args!("FocusHandle({:?})", self.id))
    }
}

impl FocusHandle {
    pub(crate) fn new(handles: &Arc<RwLock<FocusMap>>) -> Self {
        let id = handles.write().handles.insert(FocusRef {
            ref_count: AtomicUsize::new(1),
            tab_index: 0,
            tab_stop: false,
        });

        Self {
            id,
            tab_index: 0,
            tab_stop: false,
            handles: handles.clone(),
        }
    }

    pub(crate) fn for_id(id: FocusId, handles: &Arc<RwLock<FocusMap>>) -> Option<Self> {
        let lock = handles.read();
        let focus = lock.handles.get(id)?;
        if atomic_incr_if_not_zero(&focus.ref_count) == 0 {
            return None;
        }
        Some(Self {
            id,
            tab_index: focus.tab_index,
            tab_stop: focus.tab_stop,
            handles: handles.clone(),
        })
    }

    /// Sets the tab index of the element associated with this handle.
    pub fn tab_index(mut self, index: isize) -> Self {
        self.tab_index = index;
        if let Some(focus) = self.handles.write().handles.get_mut(self.id) {
            focus.tab_index = index;
        }
        self
    }

    /// Sets whether the element associated with this handle is a tab stop.
    ///
    /// When `false`, the element will not be included in the tab order.
    pub fn tab_stop(mut self, tab_stop: bool) -> Self {
        self.tab_stop = tab_stop;
        if let Some(focus) = self.handles.write().handles.get_mut(self.id) {
            focus.tab_stop = tab_stop;
        }
        self
    }

    /// Converts this focus handle into a weak variant, which does not prevent it from being released.
    pub fn downgrade(&self) -> WeakFocusHandle {
        WeakFocusHandle {
            id: self.id,
            handles: Arc::downgrade(&self.handles),
        }
    }

    /// Moves the focus to the element associated with this handle.
    pub fn focus(&self, window: &mut Window, cx: &mut App) {
        window.focus(self, cx)
    }

    /// Obtains whether the element associated with this handle is currently focused.
    pub fn is_focused(&self, window: &Window) -> bool {
        self.id.is_focused(window)
    }

    /// Obtains whether the element associated with this handle contains the focused
    /// element or is itself focused.
    pub fn contains_focused(&self, window: &Window, cx: &App) -> bool {
        self.id.contains_focused(window, cx)
    }

    /// Obtains whether the element associated with this handle is contained within the
    /// focused element or is itself focused.
    pub fn within_focused(&self, window: &Window, cx: &mut App) -> bool {
        self.id.within_focused(window, cx)
    }

    /// Obtains whether this handle contains the given handle in the most recently rendered frame.
    pub fn contains(&self, other: &Self, window: &Window) -> bool {
        self.id.contains(other.id, window)
    }

    /// Obtains whether the element associated with this handle is part of the most recently rendered frame.
    pub fn is_rendered(&self, window: &Window) -> bool {
        window
            .rendered_frame
            .dispatch_tree
            .focusable_node_id(self.id)
            .is_some()
    }

    /// Dispatch an action on the element that rendered this focus handle
    pub fn dispatch_action(&self, action: &dyn Action, window: &mut Window, cx: &mut App) {
        if let Some(node_id) = window
            .rendered_frame
            .dispatch_tree
            .focusable_node_id(self.id)
        {
            window.dispatch_action_on_node(node_id, action, cx)
        }
    }
}

impl Clone for FocusHandle {
    fn clone(&self) -> Self {
        Self::for_id(self.id, &self.handles).unwrap()
    }
}

impl PartialEq for FocusHandle {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for FocusHandle {}

impl Drop for FocusHandle {
    fn drop(&mut self) {
        let handles = self.handles.upgradable_read();
        let focus = handles.handles.get(self.id).expect("focus handle missing");
        let previous_count = focus.ref_count.fetch_sub(1, SeqCst);
        assert_ne!(previous_count, 0, "over-released focus handle");
        if previous_count == 1 {
            RwLockUpgradableReadGuard::upgrade(handles)
                .dropped_handles
                .push(self.id);
        }
    }
}

/// A weak reference to a focus handle.
#[derive(Clone, Debug)]
pub struct WeakFocusHandle {
    pub(crate) id: FocusId,
    pub(crate) handles: Weak<RwLock<FocusMap>>,
}

impl WeakFocusHandle {
    /// Attempts to upgrade the [WeakFocusHandle] to a [FocusHandle].
    pub fn upgrade(&self) -> Option<FocusHandle> {
        let handles = self.handles.upgrade()?;
        FocusHandle::for_id(self.id, &handles)
    }
}

impl PartialEq for WeakFocusHandle {
    fn eq(&self, other: &WeakFocusHandle) -> bool {
        self.id == other.id
    }
}

impl Eq for WeakFocusHandle {}

impl PartialEq<FocusHandle> for WeakFocusHandle {
    fn eq(&self, other: &FocusHandle) -> bool {
        self.id == other.id
    }
}

impl PartialEq<WeakFocusHandle> for FocusHandle {
    fn eq(&self, other: &WeakFocusHandle) -> bool {
        self.id == other.id
    }
}

/// Focusable allows users of your view to easily
/// focus it (using window.focus_view(cx, view))
pub trait Focusable: 'static {
    /// Returns the focus handle associated with this view.
    fn focus_handle(&self, cx: &App) -> FocusHandle;
}

impl<V: Focusable> Focusable for Entity<V> {
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        self.read(cx).focus_handle(cx)
    }
}

/// ManagedView is a view (like a Modal, Popover, Menu, etc.)
/// where the lifecycle of the view is handled by another view.
pub trait ManagedView: Focusable + EventEmitter<DismissEvent> + Render {}

impl<M: Focusable + EventEmitter<DismissEvent> + Render> ManagedView for M {}

/// Emitted by implementers of [`ManagedView`] to indicate the view should be dismissed, such as when a view is presented as a modal.
pub struct DismissEvent;

type FrameCallback = Box<dyn FnOnce(&mut Window, &mut App)>;

pub(crate) type AnyMouseListener =
    Box<dyn FnMut(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static>;

/// A mouse listener registered for the next frame.
pub(crate) enum MouseListener {
    Any(AnyMouseListener),
    Hover(HoverListener),
    Active(ActiveListener),
}

/// Notifies `view` when a mouse move changes whether `hitbox` is hovered.
///
/// Every element with hover styling registers one of these each frame, so it
/// is kept as plain data next to the boxed listeners, in the same order, rather
/// than as one more boxed closure.
pub(crate) struct HoverListener {
    pub(crate) hitbox: HitboxId,
    /// Whether `hitbox` was hovered in the frame the listener belongs to,
    /// updated on each transition the listener observes.
    pub(crate) was_hovered: bool,
    pub(crate) hover_state: Option<Rc<RefCell<crate::ElementHoverState>>>,
    /// Whether this tracks the element's group, rather than the element.
    pub(crate) group: bool,
    pub(crate) view: EntityId,
}

/// Tracks whether an element is pressed: a mouse down on its hitbox (or its
/// active group's) marks it clicked, and any mouse up clears that.
///
/// Every element with an id registers this each frame, so like
/// [`HoverListener`] it is plain data. It stands in for two adjacent closures,
/// one for each event type, so every event still meets it at the same place
/// among the other listeners.
pub(crate) struct ActiveListener {
    pub(crate) clicked_state: Rc<RefCell<crate::ElementClickedState>>,
    pub(crate) hitbox: HitboxId,
    pub(crate) group_hitbox: Option<HitboxId>,
}

impl MouseListener {
    fn dispatch(
        &mut self,
        event: &dyn Any,
        phase: DispatchPhase,
        window: &mut Window,
        cx: &mut App,
    ) {
        match self {
            MouseListener::Any(listener) => listener(event, phase, window, cx),
            MouseListener::Hover(listener) => {
                if phase == DispatchPhase::Capture && event.is::<MouseMoveEvent>() {
                    let hovered = listener.hitbox.is_hovered(window);
                    if hovered != listener.was_hovered {
                        listener.was_hovered = hovered;
                        if let Some(hover_state) = &listener.hover_state {
                            let mut hover_state = hover_state.borrow_mut();
                            if listener.group {
                                hover_state.group = hovered;
                            } else {
                                hover_state.element = hovered;
                            }
                        }
                        cx.notify(listener.view);
                    }
                }
            }
            MouseListener::Active(listener) => {
                if event.is::<MouseUpEvent>() {
                    let clicked_state = &listener.clicked_state;
                    if phase == DispatchPhase::Capture && clicked_state.borrow().is_clicked() {
                        *clicked_state.borrow_mut() = crate::ElementClickedState::default();
                        window.refresh();
                    }
                } else if event.is::<crate::MouseDownEvent>()
                    && phase == DispatchPhase::Bubble
                    && !window.default_prevented()
                {
                    let group_hovered = listener
                        .group_hitbox
                        .is_some_and(|group_hitbox_id| group_hitbox_id.is_hovered(window));
                    let element_hovered = listener.hitbox.is_hovered(window);
                    if group_hovered || element_hovered {
                        *listener.clicked_state.borrow_mut() = crate::ElementClickedState {
                            group: group_hovered,
                            element: element_hovered,
                        };
                        window.refresh();
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct CursorStyleRequest {
    pub(crate) hitbox_id: Option<HitboxId>,
    pub(crate) style: CursorStyle,
}

#[derive(Default, Eq, PartialEq)]
pub(crate) struct HitTest {
    pub(crate) ids: SmallVec<[HitboxId; 8]>,
    pub(crate) hover_hitbox_count: usize,
}

/// A type of window control area that corresponds to the platform window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WindowControlArea {
    /// An area that allows dragging of the platform window.
    Drag,
    /// An area that allows closing of the platform window.
    Close,
    /// An area that allows maximizing of the platform window.
    Max,
    /// An area that allows minimizing of the platform window.
    Min,
}

/// An identifier for a [Hitbox] which also includes [HitboxBehavior].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct HitboxId(u64);

#[cfg(any(test, feature = "test-support"))]
impl HitboxId {
    /// A placeholder HitboxId exclusively for integration testing API's that
    /// need a hitbox but where the value of the hitbox does not matter. The
    /// alternative is to make the Hitbox optional but that complicates the
    /// implementation.
    pub const fn placeholder() -> Self {
        Self(0)
    }
}

impl HitboxId {
    /// Checks if the hitbox with this ID is currently hovered. Returns `false` during keyboard
    /// input modality so that keyboard navigation suppresses hover highlights. Except when handling
    /// `ScrollEvent`, this is typically what you want when determining whether to handle mouse
    /// events or paint hover styles.
    ///
    /// See [`Hitbox::is_hovered`] for details.
    pub fn is_hovered(self, window: &Window) -> bool {
        if let Some(hovered) = view_retention::note_hover_read(window, self, false) {
            return hovered;
        }
        // If this hitbox has captured the pointer, it's always considered hovered
        if window.captured_hitbox == Some(self) {
            return true;
        }
        if window.last_input_was_keyboard() {
            return false;
        }
        self.hit_test(window)
    }

    /// Checks if the hitbox with this ID is currently hovered, regardless of the last
    /// input modality used.
    ///
    /// See [`HitboxId::is_hovered`] for more details.
    pub(crate) fn is_hovered_ignoring_last_input(self, window: &Window) -> bool {
        if let Some(hovered) = view_retention::note_hover_read(window, self, true) {
            return hovered;
        }
        // If this hitbox has captured the pointer, it's always considered hovered
        if window.captured_hitbox == Some(self) {
            return true;
        }
        self.hit_test(window)
    }

    /// What [`Self::is_hovered`], or with `ignoring_modality`
    /// [`Self::is_hovered_ignoring_last_input`], answers, without noting that
    /// it was asked.
    pub(crate) fn hovered_now(self, window: &Window, ignoring_modality: bool) -> bool {
        if window.captured_hitbox == Some(self) {
            return true;
        }
        if !ignoring_modality && window.last_input_modality == InputModality::Keyboard {
            return false;
        }
        self.hit_test(window)
    }

    fn hit_test(self, window: &Window) -> bool {
        let hit_test = &window.mouse_hit_test;
        for id in hit_test.ids.iter().take(hit_test.hover_hitbox_count) {
            if self == *id {
                return true;
            }
        }
        false
    }

    /// Checks if the hitbox with this ID contains the mouse and should handle scroll events.
    /// Typically this should only be used when handling `ScrollEvent`, and otherwise
    /// `is_hovered` should be used. See the documentation of `Hitbox::is_hovered` for details about
    /// this distinction.
    pub fn should_handle_scroll(self, window: &Window) -> bool {
        window.mouse_hit_test.ids.contains(&self)
    }

    pub(crate) fn next(self) -> HitboxId {
        HitboxId(self.0.wrapping_add(1))
    }
}

/// A rectangular region that can block hitboxes behind it.
/// See [Window::insert_hitbox] for more details.
#[derive(Clone, Debug, Deref)]
pub struct Hitbox {
    /// A unique identifier for the hitbox.
    pub id: HitboxId,
    /// The bounds of the hitbox.
    #[deref]
    pub bounds: Bounds<Pixels>,
    /// The content mask when the hitbox was inserted.
    pub content_mask: ContentMask<Pixels>,
    /// Flags that specify hitbox behavior.
    pub behavior: HitboxBehavior,
    pub(crate) rounded_clip: Option<Arc<RoundedClipRegion>>,
}

impl Hitbox {
    /// Checks if the hitbox is currently hovered. Returns `false` during keyboard input modality
    /// so that keyboard navigation suppresses hover highlights. Except when handling
    /// `ScrollEvent`, this is typically what you want when determining whether to handle mouse
    /// events or paint hover styles.
    ///
    /// This can return `false` even when the hitbox contains the mouse, if a hitbox in front of
    /// this sets `HitboxBehavior::BlockMouse` (`InteractiveElement::occlude`) or
    /// `HitboxBehavior::BlockMouseExceptScroll` (`InteractiveElement::block_mouse_except_scroll`),
    /// or if the current input modality is keyboard (see [`Window::last_input_was_keyboard`]).
    ///
    /// Handling of `ScrollEvent` should typically use `should_handle_scroll` instead.
    /// Concretely, this is due to use-cases like overlays that cause the elements under to be
    /// non-interactive while still allowing scrolling. More abstractly, this is because
    /// `is_hovered` is about element interactions directly under the mouse - mouse moves, clicks,
    /// hover styling, etc. In contrast, scrolling is about finding the current outer scrollable
    /// container.
    pub fn is_hovered(&self, window: &Window) -> bool {
        self.id.is_hovered(window)
    }

    /// Checks whether this hitbox would be hovered at `position`, regardless of the current input
    /// modality or mouse position.
    pub fn is_hovered_at(&self, position: Point<Pixels>, window: &Window) -> bool {
        let hit_test = window.rendered_frame.hit_test(position);
        hit_test
            .ids
            .iter()
            .take(hit_test.hover_hitbox_count)
            .any(|id| self.id == *id)
    }

    /// Checks if the hitbox contains the mouse and should handle scroll events. Typically this
    /// should only be used when handling `ScrollEvent`, and otherwise `is_hovered` should be
    /// used. See the documentation of `Hitbox::is_hovered` for details about this distinction.
    ///
    /// This can return `false` even when the hitbox contains the mouse, if a hitbox in front of
    /// this sets `HitboxBehavior::BlockMouse` (`InteractiveElement::occlude`).
    pub fn should_handle_scroll(&self, window: &Window) -> bool {
        self.id.should_handle_scroll(window)
    }
}

/// How the hitbox affects mouse behavior.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HitboxBehavior {
    /// Normal hitbox mouse behavior, doesn't affect mouse handling for other hitboxes.
    #[default]
    Normal,

    /// All hitboxes behind this hitbox will be ignored and so will have `hitbox.is_hovered() ==
    /// false` and `hitbox.should_handle_scroll() == false`. Typically for elements this causes
    /// skipping of all mouse events, hover styles, and tooltips. This flag is set by
    /// [`InteractiveElement::occlude`].
    ///
    /// For mouse handlers that check those hitboxes, this behaves the same as registering a
    /// bubble-phase handler for every mouse event type:
    ///
    /// ```ignore
    /// window.on_mouse_event(move |_: &EveryMouseEventTypeHere, phase, window, cx| {
    ///     if phase == DispatchPhase::Capture && hitbox.is_hovered(window) {
    ///         cx.stop_propagation();
    ///     }
    /// })
    /// ```
    ///
    /// This has effects beyond event handling - any use of hitbox checking, such as hover
    /// styles and tooltips. These other behaviors are the main point of this mechanism. An
    /// alternative might be to not affect mouse event handling - but this would allow
    /// inconsistent UI where clicks and moves interact with elements that are not considered to
    /// be hovered.
    BlockMouse,

    /// All hitboxes behind this hitbox will have `hitbox.is_hovered() == false`, even when
    /// `hitbox.should_handle_scroll() == true`. Typically for elements this causes all mouse
    /// interaction except scroll events to be ignored - see the documentation of
    /// [`Hitbox::is_hovered`] for details. This flag is set by
    /// [`InteractiveElement::block_mouse_except_scroll`].
    ///
    /// For mouse handlers that check those hitboxes, this behaves the same as registering a
    /// bubble-phase handler for every mouse event type **except** `ScrollEvent`:
    ///
    /// ```ignore
    /// window.on_mouse_event(move |_: &EveryMouseEventTypeExceptScroll, phase, window, cx| {
    ///     if phase == DispatchPhase::Bubble && hitbox.should_handle_scroll(window) {
    ///         cx.stop_propagation();
    ///     }
    /// })
    /// ```
    ///
    /// See the documentation of [`Hitbox::is_hovered`] for details of why `ScrollEvent` is
    /// handled differently than other mouse events. If also blocking these scroll events is
    /// desired, then a `cx.stop_propagation()` handler like the one above can be used.
    ///
    /// This has effects beyond event handling - this affects any use of `is_hovered`, such as
    /// hover styles and tooltips. These other behaviors are the main point of this mechanism.
    /// An alternative might be to not affect mouse event handling - but this would allow
    /// inconsistent UI where clicks and moves interact with elements that are not considered to
    /// be hovered.
    BlockMouseExceptScroll,
}

/// An identifier for a tooltip.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TooltipId(usize);

impl TooltipId {
    /// Checks if the tooltip is currently hovered.
    pub fn is_hovered(&self, window: &Window) -> bool {
        window
            .tooltip_bounds
            .as_ref()
            .is_some_and(|tooltip_bounds| {
                tooltip_bounds.id == *self
                    && tooltip_bounds.bounds.contains(&window.mouse_position())
            })
    }
}

/// A measurement closure with the key [`Window::request_measured_layout_with_key`]
/// was given, and the type of the closure, which the key is only compared
/// within.
struct KeyedMeasurement {
    key: u64,
    closure: std::any::TypeId,
    measure: Box<
        dyn Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>,
    >,
}

pub(crate) struct TooltipBounds {
    id: TooltipId,
    bounds: Bounds<Pixels>,
}

#[derive(Clone)]
pub(crate) struct TooltipRequest {
    id: TooltipId,
    tooltip: AnyTooltip,
}

/// The ids of the elements being drawn, root first, with the hash of every
/// prefix alongside: a [`GlobalElementId`] for the current element is then
/// the ids cloned out and the hash on top of the stack, without walking the
/// path — the ids of every ancestor, string names byte by byte — for each
/// element on every frame.
#[derive(Clone, Default)]
pub(crate) struct ElementIdStack {
    ids: SmallVec<[ElementId; 32]>,
    hashes: SmallVec<[PathHash; 32]>,
}

impl ElementIdStack {
    pub(crate) fn push(&mut self, id: ElementId) {
        self.hashes.push(self.hash().extend(&id));
        self.ids.push(id);
    }

    pub(crate) fn pop(&mut self) -> Option<ElementId> {
        self.hashes.pop();
        self.ids.pop()
    }

    pub(crate) fn clear(&mut self) {
        self.ids.clear();
        self.hashes.clear();
    }

    /// The hash of the whole path on the stack.
    fn hash(&self) -> PathHash {
        self.hashes.last().copied().unwrap_or(PathHash::EMPTY)
    }

    pub(crate) fn global_id(&self, cache: &mut crate::element::GlobalElementIdCache) -> GlobalElementId {
        cache.get(&self.ids, self.hash())
    }
}

impl FromIterator<ElementId> for ElementIdStack {
    fn from_iter<T: IntoIterator<Item = ElementId>>(ids: T) -> Self {
        let mut stack = Self::default();
        for id in ids {
            stack.push(id);
        }
        stack
    }
}

impl std::ops::Deref for ElementIdStack {
    type Target = [ElementId];

    fn deref(&self) -> &Self::Target {
        &self.ids
    }
}

pub(crate) struct DeferredDraw {
    current_view: EntityId,
    priority: usize,
    parent_node: DispatchNodeId,
    element_id_stack: ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    content_mask: Option<ContentMask<Pixels>>,
    rounded_clip: Option<Arc<RoundedClipRegion>>,
    rem_size: Pixels,
    element: Option<AnyElement>,
    absolute_offset: Point<Pixels>,
    prepaint_range: Range<PrepaintStateIndex>,
    paint_range: Range<PaintIndex>,
    /// The retained views it was deferred from, whose dependencies what it
    /// reads while it is drawn are.
    enclosing_views: view_retention::EnclosingViews,
    /// The records of the retained views it drew, in its frame's records.
    retained_records: Range<usize>,
    /// Whether it drew one retained view and nothing else (`deferred(view)`),
    /// whose reads are then that view's alone: drawn again from the last
    /// frame, the view is built where it was if it has to be, rather than
    /// the views it was deferred from.
    one_view: bool,
    /// The view it drew, built again this frame though the draw was copied
    /// from the last one; see [`Window::rebuild_deferred_view`].
    rebuilt: Option<view_retention::splice::RebuiltDeferredView>,
    /// The entities the deferred element accessed while it was last drawn, in
    /// any phase, restored when its prepaint is reused.
    accessed_entities: FxHashSet<EntityId>,
}

pub(crate) struct Frame {
    pub(crate) generation: u64,
    pub(crate) focus: Option<FocusId>,
    pub(crate) window_active: bool,
    pub(crate) element_states: FxHashMap<(GlobalElementId, TypeId), ElementStateBox>,
    accessed_element_states: Vec<(GlobalElementId, TypeId)>,
    pub(crate) mouse_listeners: Vec<Option<MouseListener>>,
    pub(crate) dispatch_tree: DispatchTree,
    pub(crate) scene: Scene,
    pub(crate) hitboxes: Vec<Hitbox>,
    deferred_hitbox_range: Range<usize>,
    deferred_hitbox_order: Vec<Range<usize>>,
    pub(crate) native_view_hitboxes: Vec<(NativeViewId, usize)>,
    pub(crate) window_control_hitboxes: Vec<(WindowControlArea, HitboxId)>,
    pub(crate) deferred_draws: Vec<DeferredDraw>,
    /// State outside the frame that elements wrote their position into as
    /// they prepainted (a scroll handle's bounds, a text layout's), with
    /// view retention on, and how far each was moved with the view it was
    /// copied with; see [`view_retention::PositionedState`].
    pub(crate) positioned_states: Vec<(Rc<dyn view_retention::PositionedState>, Point<Pixels>)>,
    /// The bounds elements inside retained views asked to be scrolled into
    /// view as they prepainted (see [`Window::request_autoscroll`]). A
    /// request is for the frame it is made in, and whatever scrolls answers
    /// it as it prepaints, so a view that made one is built again.
    pub(crate) autoscroll_requests: Vec<Bounds<Pixels>>,
    /// What elements registered as they painted to be moved with the view
    /// they were painted in (see [`Window::on_replayed_at_offset`]).
    pub(crate) painted_positions: Vec<Rc<dyn view_retention::PositionedState>>,
    pub(crate) input_handlers: Vec<Option<PlatformInputHandler>>,
    pub(crate) tooltip_requests: Vec<Option<TooltipRequest>>,
    pub(crate) cursor_styles: Vec<CursorStyleRequest>,
    pub(crate) painted_images: Vec<RenderImageParams>,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) debug_bounds: FxHashMap<String, Bounds<Pixels>>,
    #[cfg(any(test, feature = "test-support"))]
    debug_bounds_records: Vec<(String, Bounds<Pixels>)>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) next_inspector_instance_ids: FxHashMap<Rc<crate::InspectorElementPath>, usize>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) inspector_hitboxes: FxHashMap<HitboxId, crate::InspectorElementId>,
    pub(crate) tab_stops: TabStopMap,
    /// The views drawn in this frame with view retention on, for the next
    /// frame to draw again from it.
    pub(crate) retained_views: view_retention::RetainedViews,
    shrink: FrameShrink,
}

/// Hysteresis trackers for the per-frame collections a `Frame` refills every
/// draw; see [`CapacityShrink`].
#[derive(Default)]
struct FrameShrink {
    /// Fed from [`Frame::finish`] rather than [`Frame::clear`]: live element
    /// states are moved forward into the new frame there, so by the time the
    /// old frame is cleared its map holds only the states that died, and
    /// measuring that would shrink the map every window and regrow it the
    /// next frame.
    element_states: CapacityShrink,
    accessed_element_states: CapacityShrink,
    mouse_listeners: CapacityShrink,
    hitboxes: CapacityShrink,
    window_control_hitboxes: CapacityShrink,
    deferred_draws: CapacityShrink,
    input_handlers: CapacityShrink,
    tooltip_requests: CapacityShrink,
    cursor_styles: CapacityShrink,
}

#[derive(Clone, Default)]
pub(crate) struct PrepaintStateIndex {
    hitboxes_index: usize,
    native_view_hitboxes_index: usize,
    tooltips_index: usize,
    deferred_draws_index: usize,
    positioned_states_index: usize,
    autoscroll_requests_index: usize,
    dispatch_tree_index: usize,
    accessed_element_states_index: usize,
    line_layout_index: LineLayoutIndex,
    /// Where the accessibility tree being built stands in its log; see
    /// [`a11y::replay`].
    a11y_ops_index: usize,
}

#[derive(Clone, Default)]
pub(crate) struct PaintIndex {
    scene_index: usize,
    window_control_hitboxes_index: usize,
    #[cfg(any(test, feature = "test-support"))]
    debug_bounds_index: usize,
    mouse_listeners_index: usize,
    input_handlers_index: usize,
    cursor_styles_index: usize,
    accessed_element_states_index: usize,
    tab_handle_index: usize,
    painted_positions_index: usize,
    line_layout_index: LineLayoutIndex,
    a11y_actions_index: usize,
    painted_images_index: usize,
}

impl Frame {
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn record_debug_bounds(&mut self, selector: String, bounds: Bounds<Pixels>) {
        self.debug_bounds.insert(selector.clone(), bounds);
        self.debug_bounds_records.push((selector, bounds));
    }

    pub(crate) fn new(dispatch_tree: DispatchTree) -> Self {
        Frame {
            generation: 0,
            focus: None,
            window_active: false,
            element_states: FxHashMap::default(),
            accessed_element_states: Vec::new(),
            mouse_listeners: Vec::new(),
            dispatch_tree,
            scene: Scene::default(),
            hitboxes: Vec::new(),
            deferred_hitbox_range: 0..0,
            deferred_hitbox_order: Vec::new(),
            native_view_hitboxes: Vec::new(),
            window_control_hitboxes: Vec::new(),
            deferred_draws: Vec::new(),
            positioned_states: Vec::new(),
            autoscroll_requests: Vec::new(),
            painted_positions: Vec::new(),
            input_handlers: Vec::new(),
            tooltip_requests: Vec::new(),
            cursor_styles: Vec::new(),
            painted_images: Vec::new(),

            #[cfg(any(test, feature = "test-support"))]
            debug_bounds: FxHashMap::default(),
            #[cfg(any(test, feature = "test-support"))]
            debug_bounds_records: Vec::new(),

            #[cfg(any(feature = "inspector", debug_assertions))]
            next_inspector_instance_ids: FxHashMap::default(),

            #[cfg(any(feature = "inspector", debug_assertions))]
            inspector_hitboxes: FxHashMap::default(),
            tab_stops: TabStopMap::default(),
            retained_views: Default::default(),
            shrink: FrameShrink::default(),
        }
    }

    pub(crate) fn clear(&mut self) {
        let shrink = &mut self.shrink;
        self.element_states.clear();
        shrink
            .accessed_element_states
            .clear_vec(&mut self.accessed_element_states);
        shrink.mouse_listeners.clear_vec(&mut self.mouse_listeners);
        self.dispatch_tree.clear();
        self.scene.clear();
        shrink.input_handlers.clear_vec(&mut self.input_handlers);
        shrink.tooltip_requests.clear_vec(&mut self.tooltip_requests);
        shrink.cursor_styles.clear_vec(&mut self.cursor_styles);
        self.painted_images.clear();
        shrink.hitboxes.clear_vec(&mut self.hitboxes);
        shrink
            .window_control_hitboxes
            .clear_vec(&mut self.window_control_hitboxes);
        shrink.deferred_draws.clear_vec(&mut self.deferred_draws);
        self.positioned_states.clear();
        self.autoscroll_requests.clear();
        self.painted_positions.clear();
        self.deferred_hitbox_range = 0..0;
        self.deferred_hitbox_order.clear();
        self.native_view_hitboxes.clear();
        self.tab_stops.clear();
        self.retained_views.clear();
        self.focus = None;

        #[cfg(any(test, feature = "test-support"))]
        {
            self.debug_bounds.clear();
            self.debug_bounds_records.clear();
        }

        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            self.next_inspector_instance_ids.clear();
            self.inspector_hitboxes.clear();
        }
    }

    /// Shrinks this frame's collections to twice the fill of `rendered`, the
    /// frame still on screen, once the window has stopped drawing; see
    /// [`CapacityShrink::idle_target`]. With `None` this is the frame on
    /// screen, and keeps twice its own fill: its contents stay as they are,
    /// for event dispatch, presentation and the next draw's reuse to read,
    /// and only the room past them goes. It is drawn into again two draws
    /// from now, so without this it kept the capacity of the heaviest frame
    /// it ever held for as long as the window stayed quiet.
    pub(crate) fn shrink_idle(&mut self, rendered: Option<&Frame>) {
        let fill = |frame: &Frame| {
            [
                frame.element_states.len(),
                frame.accessed_element_states.len(),
                frame.mouse_listeners.len(),
                frame.input_handlers.len(),
                frame.tooltip_requests.len(),
                frame.cursor_styles.len(),
                frame.hitboxes.len(),
                frame.window_control_hitboxes.len(),
                frame.deferred_draws.len(),
            ]
        };
        let [
            element_states,
            accessed_element_states,
            mouse_listeners,
            input_handlers,
            tooltip_requests,
            cursor_styles,
            hitboxes,
            window_control_hitboxes,
            deferred_draws,
        ] = fill(rendered.unwrap_or(&*self));
        let shrink = &mut self.shrink;
        shrink
            .element_states
            .shrink_map_idle(&mut self.element_states, element_states);
        shrink
            .accessed_element_states
            .shrink_vec_idle(&mut self.accessed_element_states, accessed_element_states);
        shrink
            .mouse_listeners
            .shrink_vec_idle(&mut self.mouse_listeners, mouse_listeners);
        shrink
            .input_handlers
            .shrink_vec_idle(&mut self.input_handlers, input_handlers);
        shrink
            .tooltip_requests
            .shrink_vec_idle(&mut self.tooltip_requests, tooltip_requests);
        shrink
            .cursor_styles
            .shrink_vec_idle(&mut self.cursor_styles, cursor_styles);
        shrink.hitboxes.shrink_vec_idle(&mut self.hitboxes, hitboxes);
        shrink
            .window_control_hitboxes
            .shrink_vec_idle(&mut self.window_control_hitboxes, window_control_hitboxes);
        shrink
            .deferred_draws
            .shrink_vec_idle(&mut self.deferred_draws, deferred_draws);
        self.dispatch_tree
            .shrink_idle(rendered.map(|rendered| &rendered.dispatch_tree));
        self.scene.shrink_idle(rendered.map(|rendered| &rendered.scene));
    }

    pub(crate) fn cursor_style(&self, window: &Window) -> Option<CursorStyle> {
        self.cursor_styles
            .iter()
            .rev()
            .fold_while(None, |style, request| match request.hitbox_id {
                None => Done(Some(request.style)),
                Some(hitbox_id) => Continue(style.or_else(|| {
                    hitbox_id
                        .is_hovered_ignoring_last_input(window)
                        .then_some(request.style)
                })),
            })
            .into_inner()
    }

    pub(crate) fn hit_test(&self, position: Point<Pixels>) -> HitTest {
        if self.deferred_hitbox_order.is_empty() {
            return Self::hit_test_in_order(position, self.hitboxes.iter().rev());
        }

        let range = &self.deferred_hitbox_range;
        let deferred = self
            .deferred_hitbox_order
            .iter()
            .rev()
            .flat_map(|r| self.hitboxes[r.clone()].iter().rev());
        let hitboxes = self.hitboxes[range.end..]
            .iter()
            .rev()
            .chain(deferred)
            .chain(self.hitboxes[..range.start].iter().rev());
        Self::hit_test_in_order(position, hitboxes)
    }

    fn hit_test_in_order<'a>(
        position: Point<Pixels>,
        hitboxes: impl Iterator<Item = &'a Hitbox>,
    ) -> HitTest {
        let mut set_hover_hitbox_count = false;
        let mut hit_test = HitTest::default();
        for hitbox in hitboxes {
            let bounds = hitbox.bounds.intersect(&hitbox.content_mask.bounds);
            if bounds.contains(&position)
                && hitbox.rounded_clip.as_ref().is_none_or(|clip| clip.contains(position))
            {
                hit_test.ids.push(hitbox.id);
                if !set_hover_hitbox_count
                    && hitbox.behavior == HitboxBehavior::BlockMouseExceptScroll
                {
                    hit_test.hover_hitbox_count = hit_test.ids.len();
                    set_hover_hitbox_count = true;
                }
                if hitbox.behavior == HitboxBehavior::BlockMouse {
                    break;
                }
            }
        }
        if !set_hover_hitbox_count {
            hit_test.hover_hitbox_count = hit_test.ids.len();
        }
        hit_test
    }

    fn prepare_hitboxes(&mut self, order: &[usize], prepainted: usize, deferred: Range<usize>) {
        // Prompts, drags and tooltips prepaint after the deferred rounds. Only
        // draws visited in those rounds have ranges in this frame's buffers.
        let draws = &self.deferred_draws[..prepainted];
        let ranges = order
            .iter()
            .filter_map(|&ix| draws.get(ix).map(|draw| &draw.prepaint_range));
        if !self.deferred_hitbox_range.is_empty() {
            self.deferred_hitbox_order.extend(
                ranges
                    .clone()
                    .map(|range| range.start.hitboxes_index..range.end.hitboxes_index)
                    .filter(|range| !range.is_empty()),
            );
        }
        if self.native_view_hitboxes.is_empty() {
            return;
        }
        let nested = ranges.flat_map(|range| {
            range.start.native_view_hitboxes_index..range.end.native_view_hitboxes_index
        });
        let mut seen = FxHashSet::default();
        for ix in (0..deferred.start)
            .chain(nested)
            .chain(deferred.end..self.native_view_hitboxes.len())
        {
            let (id, index) = self.native_view_hitboxes[ix];
            self.hitboxes[index].behavior = if seen.insert(id) {
                HitboxBehavior::BlockMouse
            } else {
                HitboxBehavior::Normal
            };
        }
    }

    pub(crate) fn focus_path(&self) -> SmallVec<[FocusId; 8]> {
        self.focus
            .map(|focus_id| self.dispatch_tree.focus_path(focus_id))
            .unwrap_or_default()
    }

    pub(crate) fn finish(&mut self, prev_frame: &mut Self) {
        for element_state_key in &self.accessed_element_states {
            if let Some((element_state_key, element_state)) =
                prev_frame.element_states.remove_entry(element_state_key)
            {
                self.element_states.insert(element_state_key, element_state);
            }
        }
        // The old frame's map is nearly empty now, so shrinking it here is a
        // rehash of a handful of dead entries; it comes back as the live map
        // next frame at a capacity sized for the live count.
        if let Some(target) = prev_frame
            .shrink
            .element_states
            .record(self.element_states.len(), prev_frame.element_states.capacity())
        {
            prev_frame.element_states.shrink_to(target);
        }

        static COMPARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let compare = *COMPARE.get_or_init(|| cfg!(target_os = "macos")
            && std::env::var("GPUI_REBUILT_DAMAGE").as_deref() == Ok("1"));
        self.scene.finish_frame(&mut prev_frame.scene, compare);
    }
}

const MAX_INACTIVE_IMAGE_ATLAS_BYTES: usize = 64 * 1024 * 1024;

struct ResidentImageTile {
    texture_id: AtlasTextureId,
    bytes: usize,
    last_used_frame: u64,
    drop_requested: bool,
    animation_over_budget: bool,
}

#[derive(Default)]
struct InactiveTextureGroup {
    has_active: bool,
    max_last_used_frame: u64,
    tile_bytes_sum: usize,
    inactive_keys: Vec<RenderImageParams>,
}

struct WindowImageAtlasCache {
    frame_counter: u64,
    max_inactive_bytes: usize,
    resident_tiles: FxHashMap<RenderImageParams, ResidentImageTile>,
    live_images: FxHashMap<ImageId, std::sync::Weak<RenderImage>>,
}

impl WindowImageAtlasCache {
    fn new(max_inactive_bytes: usize) -> Self {
        Self {
            frame_counter: 0,
            max_inactive_bytes,
            resident_tiles: FxHashMap::default(),
            live_images: FxHashMap::default(),
        }
    }

    fn record_painted(
        &mut self,
        data: &Arc<RenderImage>,
        frame_index: usize,
        texture_id: AtlasTextureId,
        bytes: usize,
    ) {
        let params = RenderImageParams {
            image_id: data.id,
            frame_index,
        };
        self.live_images
            .entry(data.id)
            .or_insert_with(|| Arc::downgrade(data));
        let frame_count = data.frame_count();
        let entry = self.resident_tiles.entry(params);
        let drop_requested = match &entry {
            std::collections::hash_map::Entry::Occupied(tile) => tile.get().drop_requested,
            std::collections::hash_map::Entry::Vacant(_) => false,
        };
        entry.insert_entry(ResidentImageTile {
            texture_id,
            bytes,
            last_used_frame: self.frame_counter,
            drop_requested,
            animation_over_budget: frame_count > 1
                && bytes.saturating_mul(frame_count) > self.max_inactive_bytes,
        });
    }

    fn request_drop(
        &mut self,
        data: &RenderImage,
        sprite_atlas: &dyn PlatformAtlas,
        rendered_painted: &[RenderImageParams],
        next_painted: &[RenderImageParams],
    ) {
        for frame_index in 0..data.frame_count() {
            let params = RenderImageParams {
                image_id: data.id,
                frame_index,
            };
            if rendered_painted.contains(&params) || next_painted.contains(&params) {
                if let Some(tile) = self.resident_tiles.get_mut(&params) {
                    tile.drop_requested = true;
                }
            } else {
                self.resident_tiles.remove(&params);
                sprite_atlas.remove(&AtlasKey::from(params));
            }
        }
        self.prune_dead_live_images();
    }

    fn finish_frame(
        &mut self,
        sprite_atlas: &dyn PlatformAtlas,
        rendered_painted: &[RenderImageParams],
    ) {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        if self.resident_tiles.is_empty() {
            return;
        }
        let current_frame = self.frame_counter;

        for params in rendered_painted {
            if let Some(tile) = self.resident_tiles.get_mut(params) {
                tile.last_used_frame = current_frame;
            }
        }

        let live_images = &self.live_images;
        let mut has_inactive = false;
        self.resident_tiles.retain(|params, tile| {
            if tile.last_used_frame == current_frame {
                return true;
            }
            let image_dropped = live_images
                .get(&params.image_id)
                .is_some_and(|weak| weak.strong_count() == 0);
            if tile.drop_requested || tile.animation_over_budget || image_dropped {
                sprite_atlas.remove(&AtlasKey::from(*params));
                return false;
            }
            has_inactive = true;
            true
        });

        if has_inactive {
            self.trim_inactive(sprite_atlas, self.max_inactive_bytes);
        }
        self.prune_dead_live_images();
    }

    fn trim_inactive(&mut self, sprite_atlas: &dyn PlatformAtlas, budget: usize) {
        let current_frame = self.frame_counter;
        let mut texture_groups = FxHashMap::<AtlasTextureId, InactiveTextureGroup>::default();
        for (params, tile) in &self.resident_tiles {
            let group = texture_groups.entry(tile.texture_id).or_default();
            if tile.last_used_frame == current_frame {
                group.has_active = true;
            } else {
                group.max_last_used_frame = group.max_last_used_frame.max(tile.last_used_frame);
                group.tile_bytes_sum = group.tile_bytes_sum.saturating_add(tile.bytes);
                group.inactive_keys.push(*params);
            }
        }

        let mut total_inactive_bytes = 0usize;
        let mut inactive_groups = Vec::new();
        for (texture_id, group) in texture_groups {
            if group.inactive_keys.is_empty() {
                continue;
            }
            let retained_bytes = if group.has_active {
                group.tile_bytes_sum
            } else {
                match sprite_atlas.texture_bytes(texture_id) {
                    0 => group.tile_bytes_sum,
                    bytes => bytes,
                }
            };
            total_inactive_bytes = total_inactive_bytes.saturating_add(retained_bytes);
            inactive_groups.push((
                group.max_last_used_frame,
                retained_bytes,
                group.inactive_keys,
            ));
        }

        if total_inactive_bytes > budget {
            inactive_groups.sort_unstable_by_key(|(last_used_frame, _, _)| *last_used_frame);
            for (_, retained_bytes, keys) in inactive_groups {
                if total_inactive_bytes <= budget {
                    break;
                }
                for params in keys {
                    self.resident_tiles.remove(&params);
                    sprite_atlas.remove(&AtlasKey::from(params));
                }
                total_inactive_bytes = total_inactive_bytes.saturating_sub(retained_bytes);
            }
        }
    }

    fn reap_dropped_images(
        &mut self,
        sprite_atlas: &dyn PlatformAtlas,
        rendered_painted: &[RenderImageParams],
        next_painted: &[RenderImageParams],
    ) {
        if !self
            .live_images
            .values()
            .any(|weak| weak.strong_count() == 0)
        {
            return;
        }
        let live_images = &self.live_images;
        self.resident_tiles.retain(|params, _| {
            let image_dropped = live_images
                .get(&params.image_id)
                .is_some_and(|weak| weak.strong_count() == 0);
            if !image_dropped || rendered_painted.contains(params) || next_painted.contains(params)
            {
                return true;
            }
            sprite_atlas.remove(&AtlasKey::from(*params));
            false
        });
        self.prune_dead_live_images();
    }

    fn prune_dead_live_images(&mut self) {
        let resident_tiles = &self.resident_tiles;
        self.live_images.retain(|image_id, weak| {
            weak.strong_count() > 0
                || resident_tiles
                    .keys()
                    .any(|params| params.image_id == *image_id)
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]
enum InputModality {
    Mouse,
    Keyboard,
    Touch,
}

/// Subpixel text needs both platform support and an opaque background to blend against.
fn can_use_subpixel_rendering(platform_window: &dyn PlatformWindow) -> bool {
    platform_window.is_subpixel_rendering_supported()
        && platform_window.background_appearance() == WindowBackgroundAppearance::Opaque
}

const MAX_GLYPH_CACHE_ENTRIES: usize = 16_384;

#[derive(Clone, Copy)]
struct CachedGlyph {
    raster_bounds: Bounds<DevicePixels>,
    tile: Option<AtlasTile>,
}

/// Foreground-only cache for glyph raster bounds and atlas tiles.
///
/// Every entry in the cache is valid; the window clears it on scale-factor
/// changes or when [`PlatformAtlas::take_glyphs_invalidated`] reports that the
/// atlas was cleared or glyph tiles were removed.
struct WindowGlyphCache {
    entries: FxHashMap<RenderGlyphParams, CachedGlyph>,
}

impl WindowGlyphCache {
    fn new() -> Self {
        Self {
            entries: FxHashMap::default(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn resolve_glyph(
        &mut self,
        params: RenderGlyphParams,
        text_system: &WindowTextSystem,
        sprite_atlas: &dyn PlatformAtlas,
    ) -> Result<(Bounds<DevicePixels>, Option<AtlasTile>)> {
        if let Some(&entry) = self.entries.get(&params) {
            return Ok((entry.raster_bounds, entry.tile));
        }

        let raster_bounds = text_system.raster_bounds(&params)?;
        let tile = if raster_bounds.is_zero() {
            None
        } else {
            let tile = sprite_atlas
                .get_or_insert_with(params.clone().into(), &mut || {
                    let (size, bytes) =
                        text_system.rasterize_glyph_with_bounds(&params, raster_bounds)?;
                    Ok(Some((size, Cow::Owned(bytes))))
                })?
                .context("missing atlas tile for glyph")?;
            Some(tile)
        };

        if self.entries.len() >= MAX_GLYPH_CACHE_ENTRIES {
            self.entries.clear();
        }
        self.entries.insert(
            params,
            CachedGlyph {
                raster_bounds,
                tile,
            },
        );
        Ok((raster_bounds, tile))
    }
}

/// Holds the state for a specific window.
pub struct Window {
    pub(crate) pending_scroll_bounce: Option<crate::scroll_bounce::ScrollBounceRequest>,
    pub(crate) handle: AnyWindowHandle,
    pub(crate) invalidator: WindowInvalidator,
    pub(crate) removed: bool,
    pub(crate) platform_window: Box<dyn PlatformWindow>,
    pub(crate) display_id: Option<DisplayId>,
    pub(crate) display_observers: SingleSubscriberSet<AnyObserver>,
    is_resizable: bool,
    is_minimizable: bool,
    pub(crate) sprite_atlas: Rc<dyn PlatformAtlas>,
    /// The sprite atlas's frame counter when this window last presented. The
    /// retained scene's tiles were all marked used at that frame, so while it is
    /// recent they cannot have been retired; see `rendered_scene_may_reference_retired_tiles`.
    atlas_frame_at_last_present: u64,
    /// Set when the frame loop rebuilds the scene because its tiles may have
    /// been retired, and cleared by the next present that is not deferred. A
    /// deferral does not move `atlas_frame_at_last_present`, so without this
    /// every retry of the owed frame would rebuild the scene again, once per
    /// display refresh.
    retired_tile_redraw_deferred: bool,
    image_atlas_cache: WindowImageAtlasCache,
    last_atlas_scale_factor: f32,
    text_system: Rc<WindowTextSystem>,
    glyph_cache: WindowGlyphCache,
    text_rendering_mode: Rc<Cell<TextRenderingMode>>,
    /// Whether the platform window can show subpixel text, read once per frame because some
    /// platforms borrow or lock the window to answer.
    can_use_subpixel_rendering: bool,
    rem_size: Pixels,
    /// The stack of override values for the window's rem size.
    ///
    /// This is used by `with_rem_size` to allow rendering an element tree with
    /// a given rem size.
    rem_size_override_stack: SmallVec<[Pixels; 8]>,
    pub(crate) viewport_size: Size<Pixels>,
    layout_engine: Option<TaffyLayoutEngine>,
    pub(crate) layout_keys: layout_keys::LayoutKeys,
    pub(crate) root: Option<AnyView>,
    pub(crate) element_id_stack: ElementIdStack,
    pub(crate) global_element_ids: crate::element::GlobalElementIdCache,
    pub(crate) text_style_stack: Vec<TextStyleRefinement>,
    pub(crate) rendered_entity_stack: Vec<EntityId>,
    pub(crate) element_offset_stack: Vec<Point<Pixels>>,
    pub(crate) element_opacity: f32,
    pub(crate) glass_content: bool,
    pub(crate) content_mask_stack: Vec<ContentMask<Pixels>>,
    pub(crate) rounded_clip: Option<Arc<RoundedClipRegion>>,
    pub(crate) text_shimmer_stack: Vec<TextShimmerStyle>,
    glyph_raster_cache: glyph_painting::GlyphRasterCache,
    pub(crate) line_glyph_cache: glyph_painting::LineGlyphCache,
    pub(crate) frame_work: frame_work::FrameWorkCounters,
    pub(crate) opacity_cycle_stack: Vec<OpacityCycle>,
    pub(crate) rotation_animation_stack: Vec<crate::scene::RotationAnimation>,
    pub(crate) offset_cycle_stack: Vec<OffsetCycle>,
    pub(crate) view_retention: view_retention::ViewRetention,
    pub(crate) requested_autoscroll: Option<Bounds<Pixels>>,
    /// The [`TextInputConfiguration`] most recently forwarded to the platform
    /// window, so that only actual changes are forwarded (reconfiguring a live
    /// input session can restart the IME connection).
    last_text_input_configuration: Option<TextInputConfiguration>,
    focused_text_input: Option<FocusId>,
    pub(crate) image_cache_stack: Vec<AnyImageCache>,
    pub(crate) rendered_frame: Frame,
    pub(crate) next_frame: Frame,
    next_hitbox_id: HitboxId,
    native_views: Vec<std::rc::Weak<NativeViewState>>,
    next_native_view_id: u64,
    pub(crate) next_tooltip_id: TooltipId,
    pub(crate) tooltip_bounds: Option<TooltipBounds>,
    pub(crate) next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>>,
    pub(crate) dirty_views: FxHashSet<EntityId>,
    /// The group containers around what is being painted.
    pub(crate) group_hitboxes: crate::GroupHitboxes,
    focus_listeners: SingleSubscriberSet<AnyWindowFocusListener>,
    pub(crate) focus_lost_listeners: SingleSubscriberSet<AnyObserver>,
    focus_lost_path: SmallVec<[FocusId; 8]>,
    default_prevented: bool,
    mouse_position: Point<Pixels>,
    mouse_hit_test: HitTest,
    modifiers: Modifiers,
    capslock: Capslock,
    scale_factor: f32,
    pub(crate) bounds_observers: SingleSubscriberSet<AnyObserver>,
    appearance: WindowAppearance,
    pub(crate) appearance_observers: SingleSubscriberSet<AnyObserver>,
    pub(crate) button_layout_observers: SingleSubscriberSet<AnyObserver>,
    active: Rc<Cell<bool>>,
    visibility: WindowVisibility,
    pub(crate) visibility_observers:
        SingleSubscriberSet<Box<dyn FnMut(WindowVisibility, &mut Window, &mut App) -> bool>>,
    hovered: Rc<Cell<bool>>,
    pub(crate) needs_present: Rc<Cell<bool>>,
    /// Whether the rendered scene moves with time on its own, so the window
    /// keeps presenting it while nothing redraws it.
    scene_animates: Rc<Cell<bool>>,
    /// Whether that animation moves something (see
    /// [`Scene::has_motion_animations`]), which presents at the faster
    /// motion rate.
    scene_moves: Rc<Cell<(bool, Duration)>>,
    /// Whether a transition in the rendered scene has yet to land, so the
    /// window presents it on every frame rather than at the time-animation
    /// rate.
    scene_transitioning: Rc<Cell<Option<Duration>>>,
    /// When the rendered scene was last presented.
    last_present_at: Rc<Cell<Option<Instant>>>,
    /// Tracks recent input event timestamps to determine if input is arriving at a high rate.
    /// Used to selectively enable VRR optimization only when input rate exceeds 60fps.
    present_trace: Option<crate::PresentTrace>,
    input_rate_tracker: Rc<RefCell<InputRateTracker>>,
    /// Until when this window's frames answer the user, as last told to the
    /// platform: see [`Window::mark_frames_interactive`].
    interactive_until: Option<Instant>,
    #[cfg(feature = "profiler")]
    pub(crate) window_profiler: profiler::WindowProfiler,
    #[cfg(feature = "profiler")]
    pub(crate) draw_clock: draw_profile::DrawClock,
    #[cfg(feature = "profiler")]
    draw_resources: draw_profile::DrawResourceSampler,
    #[cfg(feature = "profiler")]
    view_timer: draw_profile::ViewTimer,
    last_input_modality: InputModality,
    touch_gestures: TouchGestureRecognizer,
    touch_prediction_enabled: bool,
    long_press_timer: Option<Task<()>>,
    long_press_capture: Option<EntityId>,
    /// When the last draw finished, by the executor's clock, and the timer
    /// that reclaims per-frame capacity once that is `SHRINK_AFTER_DURATION`
    /// ago; see [`Self::reclaim_idle_capacity`].
    last_draw_at: Instant,
    pub(crate) idle_capacity_reclaim: Option<Task<()>>,
    /// Whether that reclaim ran since the last draw.
    idle_capacity_reclaimed: bool,
    pub(crate) refreshing: bool,
    pub(crate) activation_observers: SingleSubscriberSet<AnyObserver>,
    pub(crate) focus: Option<FocusId>,
    focus_enabled: bool,
    /// Incremented every time focus moves. Used to invalidate a
    /// pending keyboard activation state when focus changes.
    pub(crate) focus_generation: u64,
    pending_input: Option<PendingInput>,
    pending_modifier: ModifierState,
    pub(crate) pending_input_observers: SingleSubscriberSet<AnyObserver>,
    prompt: Option<RenderablePromptHandle>,
    pub(crate) client_inset: Option<Pixels>,
    /// The hitbox that has captured the pointer, if any.
    /// While captured, mouse events route to this hitbox regardless of hit testing.
    captured_hitbox: Option<HitboxId>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    inspector: Option<Entity<Inspector>>,
    #[cfg(feature = "profiler")]
    debug_frame_overlay: crate::debug_overlay::DebugFrameOverlay,
    pub(crate) a11y: A11y,
}

#[derive(Clone, Debug, Default)]
struct ModifierState {
    modifiers: Modifiers,
    saw_other_input: bool,
}

impl ModifierState {
    fn reset(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
        self.saw_other_input = true;
    }
}

/// Tracks input event timestamps to determine if input is arriving at a high rate.
/// Used for selective VRR (Variable Refresh Rate) optimization.
#[derive(Clone, Debug)]
struct InputRateTracker {
    timestamps: Vec<Instant>,
    window: Duration,
    inputs_per_second: u32,
    sustain_until: Instant,
    sustain_duration: Duration,
}

const FRAME_INTERVAL_TOLERANCE: Duration = Duration::from_millis(1);

/// Keeps throttled frames on a stable cadence despite callback delivery jitter.
#[derive(Default)]
struct FramePacer {
    last_frame: Option<Instant>,
}

impl FramePacer {
    fn should_defer(&mut self, now: Instant, minimum_interval: Option<Duration>) -> bool {
        if let Some(interval) = minimum_interval
            && let Some(last_frame) = self.last_frame
        {
            let deadline = last_frame + interval;
            if now + FRAME_INTERVAL_TOLERANCE < deadline {
                return true;
            }
            // Correct small dispatch delays without shifting subsequent deadlines,
            // but bound the correction to a quarter interval. Larger delays restart
            // the cadence so recovery cannot produce closely spaced catch-up frames.
            self.last_frame = Some(if now.saturating_duration_since(deadline) <= interval / 4 {
                deadline
            } else {
                now
            });
        } else {
            self.last_frame = Some(now);
        }
        false
    }

    /// The earliest time a frame [`Self::should_defer`] just refused is let
    /// through, for platforms that can wait for a deadline instead of being
    /// asked on every request until then.
    fn allowed_at(&self, minimum_interval: Option<Duration>) -> Option<Instant> {
        let deadline = self.last_frame? + minimum_interval?;
        Some(
            deadline
                .checked_sub(FRAME_INTERVAL_TOLERANCE)
                .unwrap_or(deadline),
        )
    }
}

fn minimum_frame_interval(
    should_throttle: bool,
    inactive_without_high_rate_input: bool,
    inactive_frame_interval: Option<Duration>,
    low_power_frame_interval: Option<Duration>,
    thermal_frame_interval: Option<Duration>,
    thermal_state: ThermalState,
    power_mode: crate::PowerMode,
) -> Option<Duration> {
    if !should_throttle {
        return None;
    }

    [
        inactive_frame_interval.filter(|_| inactive_without_high_rate_input),
        low_power_frame_interval.filter(|_| power_mode == crate::PowerMode::LowPower),
        thermal_frame_interval.filter(|_| {
            matches!(
                thermal_state,
                ThermalState::Critical | ThermalState::Serious
            )
        }),
    ]
    .into_iter()
    .flatten()
    .max()
}

impl Default for InputRateTracker {
    fn default() -> Self {
        Self {
            timestamps: Vec::new(),
            window: Duration::from_millis(100),
            inputs_per_second: 60,
            sustain_until: Instant::now(),
            sustain_duration: Duration::from_secs(1),
        }
    }
}

impl InputRateTracker {
    fn record_input(&mut self) {
        let now = Instant::now();
        self.timestamps.push(now);
        self.prune_old_timestamps(now);

        let min_events = self.inputs_per_second as u128 * self.window.as_millis() / 1000;
        if self.timestamps.len() as u128 >= min_events {
            self.sustain_until = now + self.sustain_duration;
        }
    }

    fn is_high_rate(&self) -> bool {
        Instant::now() < self.sustain_until
    }

    /// Ends a sustain started by input the window received before it lost
    /// focus. That input is over, and keeping its window presenting at the
    /// display's rate for the rest of the second spent GPU on an app the
    /// user had just left; input that reaches the window while it is
    /// unfocused (a scroll over it) starts a sustain of its own.
    pub(crate) fn end_sustain(&mut self) {
        self.timestamps.clear();
        self.sustain_until = Instant::now();
    }

    fn prune_old_timestamps(&mut self, now: Instant) {
        self.timestamps
            .retain(|&t| now.duration_since(t) <= self.window);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DrawPhase {
    None,
    Prepaint,
    Paint,
    Focus,
}

pub(crate) const PENDING_INPUT_TIMEOUT: Duration = Duration::from_secs(1);

/// Pending input for a potential multi-stroke key binding.
pub struct PendingInputStatus<'a> {
    keystrokes: &'a [Keystroke],
    timeout: Option<PendingInputTimeoutStatus>,
}

impl<'a> PendingInputStatus<'a> {
    /// Returns the keystrokes entered so far.
    pub fn keystrokes(&self) -> &'a [Keystroke] {
        self.keystrokes
    }

    /// Returns the timeout state for flushing this input, if it needs a timeout.
    pub fn timeout(&self) -> Option<PendingInputTimeoutStatus> {
        self.timeout
    }
}

/// The timeout state for pending input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingInputTimeoutStatus {
    duration: Duration,
    remaining: Duration,
    started_at: Option<Instant>,
    paused: bool,
}

impl PendingInputTimeoutStatus {
    /// Returns the full timeout duration.
    pub fn duration(&self) -> Duration {
        self.duration
    }

    /// Returns the duration remaining before pending input is flushed.
    pub fn remaining(&self, cx: &App) -> Duration {
        self.started_at
            .map(|started_at| {
                self.remaining
                    .saturating_sub(cx.background_executor().now() - started_at)
            })
            .unwrap_or(self.remaining)
    }

    /// Returns whether the timeout is paused.
    pub fn is_paused(&self) -> bool {
        self.paused
    }
}

#[derive(Debug)]
struct PendingInputTimeout {
    duration: Duration,
    remaining: Duration,
    state: PendingInputTimeoutState,
}

#[derive(Debug)]
enum PendingInputTimeoutState {
    Running { started_at: Instant, task: Task<()> },
    Paused { pause: PendingInputTimeoutPause },
}

#[derive(Debug)]
struct PendingInputTimeoutPause {
    owner_id: EntityId,
    _release_subscription: Subscription,
}

impl PendingInputTimeout {
    fn is_paused(&self) -> bool {
        matches!(&self.state, PendingInputTimeoutState::Paused { .. })
    }

    fn pause(&mut self, pause: PendingInputTimeoutPause, now: Instant) -> bool {
        match std::mem::replace(&mut self.state, PendingInputTimeoutState::Paused { pause }) {
            PendingInputTimeoutState::Running { started_at, task } => {
                self.remaining = self.remaining.saturating_sub(now - started_at);
                drop(task);
                true
            }
            previous_state @ PendingInputTimeoutState::Paused { .. } => {
                self.state = previous_state;
                false
            }
        }
    }

    fn pause_owner_id(&self) -> Option<EntityId> {
        match &self.state {
            PendingInputTimeoutState::Running { .. } => None,
            PendingInputTimeoutState::Paused { pause } => Some(pause.owner_id),
        }
    }

    fn resume(&mut self, owner_id: EntityId, started_at: Instant, task: Task<()>) -> bool {
        match std::mem::replace(
            &mut self.state,
            PendingInputTimeoutState::Running { started_at, task },
        ) {
            PendingInputTimeoutState::Paused { pause } if pause.owner_id == owner_id => true,
            previous_state @ (PendingInputTimeoutState::Running { .. }
            | PendingInputTimeoutState::Paused { .. }) => {
                self.state = previous_state;
                false
            }
        }
    }

    fn reset_duration(&mut self, duration: Duration) {
        self.duration = duration;
        self.remaining = duration;
    }

    fn status(&self) -> PendingInputTimeoutStatus {
        let (started_at, paused) = match &self.state {
            PendingInputTimeoutState::Running { started_at, .. } => (Some(*started_at), false),
            PendingInputTimeoutState::Paused { .. } => (None, true),
        };
        PendingInputTimeoutStatus {
            duration: self.duration,
            remaining: self.remaining,
            started_at,
            paused,
        }
    }
}

#[derive(Default, Debug)]
struct PendingInput {
    keystrokes: SmallVec<[Keystroke; 1]>,
    focus: Option<FocusId>,
    timeout: Option<PendingInputTimeout>,
}

pub(crate) struct ElementStateBox {
    pub(crate) inner: Box<dyn Any>,
    #[cfg(debug_assertions)]
    pub(crate) type_name: &'static str,
}

fn default_bounds(
    active_window_bounds: Option<WindowBounds>,
    display: Option<&dyn PlatformDisplay>,
) -> WindowBounds {
    const CASCADE_OFFSET: f32 = 25.0;

    let default_placement = || Bounds::new(point(px(0.), px(0.)), DEFAULT_WINDOW_SIZE);

    // Use visible_bounds to exclude taskbar/dock areas
    let display_bounds = display
        .map(|d| d.visible_bounds())
        .unwrap_or_else(default_placement);

    let (
        Bounds {
            origin: base_origin,
            size: base_size,
        },
        window_bounds_ctor,
    ): (_, fn(Bounds<Pixels>) -> WindowBounds) = match active_window_bounds {
        Some(bounds) => match bounds {
            WindowBounds::Windowed(bounds) => (bounds, WindowBounds::Windowed),
            WindowBounds::Maximized(bounds) => (bounds, WindowBounds::Maximized),
            WindowBounds::Fullscreen(bounds) => (bounds, WindowBounds::Fullscreen),
        },
        None => (
            display
                .map(|d| d.default_bounds())
                .unwrap_or_else(default_placement),
            WindowBounds::Windowed,
        ),
    };

    let cascade_offset = point(px(CASCADE_OFFSET), px(CASCADE_OFFSET));
    let proposed_origin = base_origin + cascade_offset;
    let proposed_bounds = Bounds::new(proposed_origin, base_size);

    let display_right = display_bounds.origin.x + display_bounds.size.width;
    let display_bottom = display_bounds.origin.y + display_bounds.size.height;
    let window_right = proposed_bounds.origin.x + proposed_bounds.size.width;
    let window_bottom = proposed_bounds.origin.y + proposed_bounds.size.height;

    let fits_horizontally = window_right <= display_right;
    let fits_vertically = window_bottom <= display_bottom;

    let final_origin = match (fits_horizontally, fits_vertically) {
        (true, true) => proposed_origin,
        (false, true) => point(display_bounds.origin.x, base_origin.y),
        (true, false) => point(base_origin.x, display_bounds.origin.y),
        (false, false) => display_bounds.origin,
    };
    window_bounds_ctor(Bounds::new(final_origin, base_size))
}

impl Window {
    pub(crate) fn new(
        handle: AnyWindowHandle,
        options: WindowOptions,
        cx: &mut App,
    ) -> Result<Self> {
        let WindowOptions {
            window_bounds,
            titlebar,
            focus,
            show,
            kind,
            is_movable,
            app_owns_titlebar_drag,
            inactive_frame_interval,
            low_power_frame_interval,
            thermal_frame_interval,
            is_resizable,
            is_minimizable,
            display_id,
            window_background,
            app_id,
            window_min_size,
            window_decorations,
            #[cfg_attr(
                not(any(target_os = "linux", target_os = "freebsd")),
                allow(unused_variables)
            )]
            icon,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            tabbing_identifier,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            render_while_hidden,
            use_display_p3,
        } = options;

        let initial_window_title = titlebar
            .as_ref()
            .and_then(|titlebar| titlebar.title.clone());

        // Explicit bounds only make sense on the display they were computed for.
        let active_window = cx
            .active_window()
            .filter(|_| window_bounds.is_none())
            .and_then(|handle| cx.windows.get(handle.window_id())?.as_deref());
        let target_display_id = display_id.or_else(|| active_window.and_then(Window::display_id));
        let display = target_display_id
            .and_then(|display_id| cx.find_display(display_id))
            .or_else(|| cx.primary_display());
        let display_id = display
            .as_ref()
            .map(|display| display.id())
            .or(target_display_id);
        let window_bounds = window_bounds.unwrap_or_else(|| {
            let active_window_bounds = active_window
                .filter(|window| window.display_id() == display_id)
                .map(Window::window_bounds);
            default_bounds(active_window_bounds, display.as_deref())
        });
        let mut platform_window = cx.platform.open_window(
            handle,
            WindowParams {
                window_bounds,
                titlebar,
                kind,
                is_movable,
                app_owns_titlebar_drag,
                is_resizable,
                is_minimizable,
                focus,
                show,
                display_id,
                window_min_size,
                app_id: app_id.clone(),
                icon,
                #[cfg(target_os = "macos")]
                tabbing_identifier,
                #[cfg(target_os = "macos")]
                render_while_hidden,
                use_display_p3,
            },
        )?;

        let tab_bar_visible = platform_window.tab_bar_visible();
        SystemWindowTabController::init_visible(cx, tab_bar_visible);
        if let Some(tabs) = platform_window.tabbed_windows() {
            SystemWindowTabController::add_tab(cx, handle.window_id(), tabs);
        }

        let display_id = platform_window.display().map(|display| display.id());
        let sprite_atlas = platform_window.sprite_atlas();
        let mouse_position = platform_window.mouse_position();
        let modifiers = platform_window.modifiers();
        let capslock = platform_window.capslock();
        let appearance = platform_window.appearance();
        let text_system = Rc::new(WindowTextSystem::new(cx.text_system().clone()));
        #[cfg(feature = "profiler")]
        let clock = cx.background_executor().clock();
        let invalidator = WindowInvalidator::new(handle.window_id());
        let active = Rc::new(Cell::new(platform_window.is_active()));
        let visibility = platform_window.visibility();
        #[cfg(feature = "profiler")]
        profiler::journal::record_window_visibility(handle.window_id(), visibility);
        let hovered = Rc::new(Cell::new(platform_window.is_hovered()));
        let needs_present = Rc::new(Cell::new(false));
        let scene_animates = Rc::new(Cell::new(false));
        let scene_moves = Rc::new(Cell::new((false, Duration::ZERO)));
        let scene_transitioning = Rc::new(Cell::new(None::<Duration>));
        let last_present_at = Rc::new(Cell::new(None));
        let next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>> = Default::default();
        let input_rate_tracker = Rc::new(RefCell::new(InputRateTracker::default()));

        platform_window
            .request_decorations(window_decorations.unwrap_or(WindowDecorations::Server));
        platform_window.set_background_appearance(window_background);

        // Read once the window is in the mode it opens in: a platform that
        // sizes a still-hidden window for it (Windows, for a maximized one)
        // has the first frame laid out at the size the window is shown at.
        let content_size = platform_window.content_size();
        let scale_factor = platform_window.scale_factor();

        let accessibility_force_disabled = cx.accessibility_force_disabled;
        let can_use_subpixel_rendering = can_use_subpixel_rendering(platform_window.as_ref());
        let a11y_active_flag = Arc::new(AtomicBool::new(false));

        #[cfg(not(target_family = "wasm"))]
        if !accessibility_force_disabled {
            let mut initial_root_node = accesskit::Node::new(accesskit::Role::Window);
            if let Some(title) = &initial_window_title {
                initial_root_node.set_label(title.to_string());
            }
            let initial_tree = accesskit::TreeUpdate {
                nodes: vec![(ROOT_NODE_ID, initial_root_node)],
                tree: Some(accesskit::TreeInfo::new(ROOT_NODE_ID)),
                tree_id: accesskit::TreeId::ROOT,
                focus: ROOT_NODE_ID,
            };
            let (activation_sender, activation_receiver) = async_channel::unbounded::<()>();
            let (deactivation_sender, deactivation_receiver) = async_channel::unbounded::<()>();
            let (action_sender, action_receiver) =
                async_channel::unbounded::<accesskit::ActionRequest>();

            platform_window.a11y_init(crate::A11yCallbacks {
                activation: {
                    let active_flag = a11y_active_flag.clone();
                    Box::new(move || {
                        log::info!("Accessibility activated");
                        active_flag.store(true, SeqCst);
                        activation_sender
                            .send_blocking(())
                            .with_context(|| {
                                format!(
                                    "queuing accessibility activation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                        Some(initial_tree.clone())
                    })
                },
                action: Box::new(move |request| {
                    action_sender
                        .send_blocking(request)
                        .with_context(|| {
                            format!(
                                "queuing accessibility action for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                }),
                deactivation: {
                    let active_flag = a11y_active_flag.clone();
                    Box::new(move || {
                        log::info!("Accessibility deactivated");
                        active_flag.store(false, SeqCst);
                        deactivation_sender
                            .send_blocking(())
                            .with_context(|| {
                                format!(
                                    "queuing accessibility deactivation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                },
            });

            // A11y can be activated at any time, and so we cannot compute a
            // correct `TreeUpdate` on-demand. When this happens, we return a
            // default empty `TreeUpdate`.
            //
            // So we force a new frame, which will then send a correct `TreeUpdate`.
            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while activation_receiver.recv().await.is_ok() {
                        handle
                            .update(&mut async_cx, |_, window, _| window.refresh())
                            .with_context(|| {
                                format!(
                                    "handling accessibility activation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();

            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while deactivation_receiver.recv().await.is_ok() {
                        handle
                            .update(&mut async_cx, |_, window, _| window.refresh())
                            .with_context(|| {
                                format!(
                                    "handling accessibility deactivation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();

            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while let Ok(request) = action_receiver.recv().await {
                        handle
                            .update(&mut async_cx, |_, window, cx| {
                                window.handle_a11y_action(request, cx);
                            })
                            .with_context(|| {
                                format!(
                                    "handling accessibility action for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();
        }

        platform_window.on_close(Box::new({
            let window_id = handle.window_id();
            let cx = cx.to_async();
            move || {
                // Native destruction can re-enter while the app is borrowed.
                // Schedule both operations without borrowing the app here.
                cx.spawn(async move |cx| {
                    cx.update(|cx| {
                        // App-driven closure may already have removed the window.
                        if cx.windows.contains_key(window_id) {
                            handle
                                .update(cx, |_, window, _| window.remove_window())
                                .with_context(|| format!("handling close for window {window_id:?}"))
                                .log_err();
                        }
                        SystemWindowTabController::remove_tab(cx, window_id);
                    });
                })
                .detach();
            }
        }));
        platform_window.on_request_frame(Box::new({
            let mut cx = cx.to_async();
            let invalidator = invalidator.clone();
            let active = active.clone();
            let needs_present = needs_present.clone();
            let scene_animates = scene_animates.clone();
            let scene_moves = scene_moves.clone();
            let scene_transitioning = scene_transitioning.clone();
            let last_present_at = last_present_at.clone();
            let next_frame_callbacks = next_frame_callbacks.clone();
            let input_rate_tracker = input_rate_tracker.clone();
            let mut deferred_force_render = false;
            let mut frame_pacer = FramePacer::default();
            #[cfg(feature = "profiler")]
            let clock = clock.clone();
            move |request_frame_options| {
                #[cfg(feature = "profiler")]
                let (_foreground_turn, window_id) = {
                    let foreground_turn = profiler::journal::foreground_turn();
                    let window_id = handle.window_id();
                    profiler::journal::record_platform_signal(profiler::journal::PlatformSignal {
                        window_id,
                        signal_at: request_frame_options.signal_at,
                        handled_at: clock.now(),
                        source: request_frame_options.signal_source,
                    });
                    (foreground_turn, window_id)
                };
                // This must be checked before accessing App: if this request
                // arrived re-entrantly while a draw is on this thread's stack
                // (e.g. via a nested message pump in the Windows window
                // procedure), drawing would nest draws, and even touching the
                // App would panic on its already-mutable borrow. Skip instead;
                // the platform leaves the window invalidated (or re-invalidates
                // it), so a fresh request arrives once the in-progress draw
                // unwinds. Remember force_render so the deferred frame still
                // bypasses the view cache.
                //
                // Returning here skips `complete_frame`, which on Wayland would
                // stall the window's frame callbacks (no `surface.commit()`) —
                // but calling it would hit the App borrow panic above, and this
                // branch is unreachable there in practice: only Windows pumps
                // platform events (and thus requests frames) mid-draw.
                if draw_in_progress() {
                    log::debug!("deferring re-entrant window draw request");
                    deferred_force_render |= request_frame_options.force_render;
                    // Platforms that stop requesting frames for idle windows
                    // would otherwise never deliver the deferred frame. The
                    // waker only touches the invalidator, never the App.
                    invalidator.wake_platform();
                    #[cfg(feature = "profiler")]
                    profiler::journal::record_reentrant_frame_skipped(window_id, clock.now());
                    return;
                }
                // Take the deferred flag first: `||` short-circuits, and leaving
                // the flag set when this request already forces a render would
                // force a second, redundant render on the next frame.
                let force_render =
                    mem::take(&mut deferred_force_render) || request_frame_options.force_render;

                let power_state = handle
                    .update(&mut cx, |_, _, cx| (cx.thermal_state(), cx.power_mode()))
                    .with_context(|| {
                        format!(
                            "reading power state for frame request for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();

                // A link-only tick must not use the pacing slot a real input
                // may need on the next refresh.
                //
                // An unfocused window's own redraws are demand like any other:
                // an app that paces its animations with timers and notifies per
                // streamed chunk has no next-frame callbacks for the cap to see,
                // and would otherwise redraw at the display's rate in the
                // background. Input-driven redraws stay exempt from the inactive
                // cap through the rate tracker.
                let high_rate_input = input_rate_tracker.borrow_mut().is_high_rate();
                let has_next_frame_callbacks = !next_frame_callbacks.borrow().is_empty();
                let has_frame_demand = invalidator.is_dirty()
                    || force_render
                    || has_next_frame_callbacks
                    || request_frame_options.require_presentation
                    || needs_present.get()
                    || (high_rate_input && !skip_clean_sustain());

                let should_throttle = !request_frame_options.require_presentation;
                let inactive_without_high_rate_input =
                    should_throttle && !active.get() && !high_rate_input;
                let (thermal_state, power_mode) =
                    power_state.unwrap_or((ThermalState::Nominal, crate::PowerMode::Unknown));
                let min_frame_interval = minimum_frame_interval(
                    should_throttle,
                    inactive_without_high_rate_input,
                    inactive_frame_interval,
                    low_power_frame_interval,
                    thermal_frame_interval,
                    thermal_state,
                    power_mode,
                );

                let now = Instant::now();
                // Idle display-link ticks must neither consume a frame slot nor
                // wake a demand-driven frame source.
                if has_frame_demand && frame_pacer.should_defer(now, min_frame_interval) {
                    // Don't lose a pending forced render to throttling.
                    deferred_force_render |= force_render;
                    // Deferred by throttling: ask demand-driven platforms to
                    // retry once the cap allows a frame. The demand is still
                    // unserved; platforms that stop requesting frames for idle
                    // windows need a wakeup to deliver the retry, unless they
                    // took the deadline.
                    let allowed_at = frame_pacer.allowed_at(min_frame_interval);
                    let retry_scheduled = handle
                        .update(&mut cx, |_, window, _| {
                            // Scene animations are paced by their own timer
                            // rather than this cap, so every deferral here
                            // holds back input or invalidation.
                            #[cfg(feature = "profiler")]
                            window.window_profiler.record_frame_throttled();
                            window.platform_window.schedule_frame();
                            allowed_at.is_some_and(|allowed_at| {
                                window.platform_window.request_frame_at(allowed_at)
                            })
                        })
                        .with_context(|| {
                            format!(
                                "rescheduling throttled frame for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err()
                        .unwrap_or(false);
                    if !retry_scheduled {
                        invalidator.wake_platform();
                    }
                    #[cfg(feature = "profiler")]
                    profiler::journal::record_frame_skipped(
                        window_id,
                        Instant::now(),
                        if inactive_without_high_rate_input
                            && inactive_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::InactiveFrameRateLimit
                        } else if power_mode == crate::PowerMode::LowPower
                            && low_power_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::LowPowerFrameRateLimit
                        } else {
                            profiler::journal::FrameSkipReason::ThermalFrameRateLimit
                        },
                    );
                    return;
                }

                let pending_next_frame_callbacks = next_frame_callbacks.take();
                if !pending_next_frame_callbacks.is_empty() {
                    handle
                        .update(&mut cx, |_, window, cx| {
                            for callback in pending_next_frame_callbacks {
                                callback(window, cx);
                            }
                        })
                        .with_context(|| {
                            format!(
                                "running next-frame callbacks for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                }

                // Keep the display link warm during a burst. On Metal a clean
                // optional tick need not acquire a drawable or copy a window.
                // The frame source is still rearmed below for the full sustain.
                //
                // A scene that animates on its own (a sweeping text shimmer)
                // is presented again at the time-animation rate, with nothing
                // rendered, laid out or painted: `present` moves it to now.
                // A transition is a short one-shot move the reader is
                // watching, so it presents at the faster transition rate.
                let presented_within = |interval: Duration| {
                    last_present_at.get().is_none_or(|last_present| {
                        now.duration_since(last_present) + TIME_ANIMATION_FRAME_SLACK >= interval
                    })
                };
                let needs_present_before = needs_present.get();
                let needs_present = request_frame_options.require_presentation
                    || needs_present.get()
                    || (high_rate_input && !skip_clean_sustain())
                    || (scene_transitioning.get().is_some_and(|interval|
                        presented_within(time_transition_frame_interval().max(interval))))
                    || (scene_animates.get()
                        && last_present_at.get().is_none_or(|last_present| {
                            let interval = scene_animation_interval(
                                active.get(),
                                scene_moves.get().0,
                                inactive_frame_interval,
                            ).max(scene_moves.get().1);
                            // Frame requests arrive on vsync, so an interval
                            // that is a whole number of refreshes lands a hair
                            // early or late; without the slack, 30 fps on a
                            // 120 Hz display would present every fifth vsync.
                            now.duration_since(last_present)
                                + TIME_ANIMATION_FRAME_SLACK
                                >= interval
                        }));

                let should_draw = invalidator.is_dirty() || force_render;
                let request = || format!(
                    "draw={should_draw} force={force_render} dirty_views={} callbacks={has_next_frame_callbacks} active={} required={} owed={} sustain={high_rate_input} transitions={} animation={}",
                    invalidator.inner.borrow().dirty_views.len(), active.get(),
                    request_frame_options.require_presentation, needs_present_before,
                    scene_transitioning.get().is_some(), scene_animates.get()
                );
                if should_draw {
                    measure("frame duration", || {
                        handle
                            .update(&mut cx, |_, window, cx| {
                                #[cfg(feature = "profiler")]
                                window
                                    .window_profiler
                                    .record_frame_signal(request_frame_options.signal_at);
                                if force_render {
                                    // Bypass cached view reuse so we don't replay stale
                                    // atlas tile references after a GPU device recovery.
                                    window.refresh();
                                }
                                let trace = window.begin_present_trace(request);
                                let arena_clear_needed = window.draw(cx);
                                window.present_traced(trace);
                                arena_clear_needed.clear(cx);
                            })
                            .with_context(|| {
                                format!(
                                    "drawing and presenting frame for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                } else if needs_present {
                    handle
                        .update(&mut cx, |_, window, cx| {
                            let trace = window.begin_present_trace(request);
                            if window.rendered_scene_may_reference_retired_tiles()
                                && !window.retired_tile_redraw_deferred
                            {
                                // The retained scene is old enough that the atlas may
                                // have reclaimed tiles it names. Rebuild it without
                                // cached-view replay so every tile is fetched afresh.
                                // Once per run of deferred presents: the retries
                                // present this rebuild.
                                window.retired_tile_redraw_deferred = true;
                                window.refresh();
                                let arena_clear_needed = window.draw(cx);
                                window.present_traced(trace);
                                arena_clear_needed.clear(cx);
                            } else {
                                window.present_traced(trace);
                            }
                        })
                        .log_err();
                }

                // `needs_present` is still set after the present above only
                // when the platform deferred it (see `PresentOutcome`):
                // presented and dropped frames both clear it. That is what
                // keeps this from looping: a platform that reported a
                // repeating error as deferred would be asked for a frame on
                // every request, so errors must stay `Dropped`.
                let present_owed = handle
                    .update(&mut cx, |_, window, _| {
                        if !should_draw && !needs_present && high_rate_input
                            && let Some(trace) = &mut window.present_trace
                        {
                            trace.next().record(format_args!("skipped clean sustain"));
                        }
                        window.needs_present.get()
                    })
                    .log_err()
                    .unwrap_or(false);

                // Platforms that stop requesting frames for idle windows only
                // deliver another request after a wakeup. If demand remains
                // after this frame, re-arm the frame source explicitly:
                // - the window was re-invalidated mid-draw;
                // - animations scheduled next-frame callbacks;
                // - the scene animates on its own, or a transition is running
                //   (both present on later requests without being dirty);
                // - the present was deferred;
                // - high-rate input keeps the frame source awake briefly;
                // - a forced render is still owed (a throttled frame, or a
                //   re-entrant request deferred above).
                // A platform-required presentation is served by this frame
                // and needs no follow-up unless it was deferred, which
                // `present_owed` covers. A missed wake leaves the window frozen until unrelated
                // activity, so this errs toward waking.
                //
                // When the scene animating or transitioning is the only
                // reason, the next useful request is when its next step is
                // due, so a platform that can wait for that is asked to, and
                // is then asked for nothing sooner: scheduling a frame as
                // well would resume a frame source it stopped to wait.
                let needs_next_frame_now = invalidator.is_dirty()
                    || !next_frame_callbacks.borrow().is_empty()
                    || present_owed
                    || deferred_force_render
                    || input_rate_tracker.borrow().is_high_rate();
                let animating = scene_animates.get() || scene_transitioning.get().is_some();
                let waits_for_next_step = !needs_next_frame_now
                    && animating
                    && next_time_animation_present_at(
                        last_present_at.get(),
                        scene_animates.get(),
                        scene_moves.get(),
                        scene_transitioning.get(),
                        active.get(),
                        inactive_frame_interval,
                    )
                    .is_some_and(|due_at| {
                        handle
                            .update(&mut cx, |_, window, _| {
                                window.platform_window.request_frame_at(due_at)
                            })
                            .log_err()
                            .unwrap_or(false)
                    });
                if needs_next_frame_now || (animating && !waits_for_next_step) {
                    if invalidator.is_dirty()
                        || !next_frame_callbacks.borrow().is_empty()
                        || animating
                        || present_owed
                    {
                        handle
                            .update(&mut cx, |_, window, _| {
                                window.platform_window.schedule_frame();
                            })
                            .with_context(|| {
                                format!(
                                    "scheduling follow-up frame for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                    invalidator.wake_platform();
                }
                #[cfg(feature = "profiler")]
                if !should_draw {
                    profiler::journal::record_frame_skipped(
                        window_id,
                        clock.now(),
                        profiler::journal::FrameSkipReason::NoRenderNeeded,
                    );
                }
            }
        }));
        invalidator.set_platform_waker(platform_window.frame_waker());
        platform_window.on_visual_viewport_changed(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, _| window.refresh())
                    .with_context(|| {
                        format!(
                            "handling visual viewport change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_insets_changed(Box::new({
            let mut cx = cx.to_async();
            move |_| {
                handle
                    .update(&mut cx, |_, window, _| window.refresh())
                    .with_context(|| {
                        format!("handling insets change for window {:?}", handle.window_id())
                    })
                    .log_err();
            }
        }));
        platform_window.on_resize(Box::new({
            let mut cx = cx.to_async();
            move |_, _| {
                handle
                    .update(&mut cx, |_, window, cx| window.bounds_changed(cx))
                    .with_context(|| format!("handling resize for window {:?}", handle.window_id()))
                    .log_err();
            }
        }));
        platform_window.on_moved(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, cx| window.bounds_changed(cx))
                    .with_context(|| format!("handling move for window {:?}", handle.window_id()))
                    .log_err();
            }
        }));
        platform_window.on_display_changed(Box::new({
            let cx = cx.to_async();
            move || cx.update(|cx| Window::display_changed(handle, cx))
        }));
        platform_window.on_appearance_changed(Box::new({
            let cx = cx.to_async();
            let foreground_executor = cx.foreground_executor().clone();
            move || {
                let mut cx = cx.clone();
                // Defer the update because changing the AppKit appearance may
                // synchronously invoke this callback while App is already borrowed.
                foreground_executor
                    .spawn(async move {
                        handle
                            .update(&mut cx, |_, window, cx| window.appearance_changed(cx))
                            .with_context(|| {
                                format!(
                                    "handling appearance change for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                    .detach();
            }
        }));
        platform_window.on_button_layout_changed(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, cx| window.button_layout_changed(cx))
                    .with_context(|| {
                        format!(
                            "handling button layout change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_active_status_change(Box::new({
            let mut cx = cx.to_async();
            move |active| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.active.set(active);
                        if !active {
                            window.input_rate_tracker.borrow_mut().end_sustain();
                        }
                        if active && let Some(tabs) = window.platform_window.tabbed_windows() {
                            SystemWindowTabController::sync_tab_group(cx, tabs);
                        }
                        window.modifiers = window.platform_window.modifiers();
                        window.capslock = window.platform_window.capslock();
                        window.pending_modifier.reset(window.modifiers);
                        window
                            .activation_observers
                            .clone()
                            .retain(|callback| callback(window, cx));

                        window.bounds_changed(cx);
                        window.refresh();

                        SystemWindowTabController::update_last_active(cx, window.handle.id);
                    })
                    .with_context(|| {
                        format!(
                            "handling active status change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_visibility_change(Box::new({
            let mut cx = cx.to_async();
            move |_| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.refresh_visibility(cx);
                    })
                    .with_context(|| {
                        format!(
                            "handling visibility change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_hover_status_change(Box::new({
            let mut cx = cx.to_async();
            move |active| {
                handle
                    .update(&mut cx, |_, window, _| {
                        window.hovered.set(active);
                        window.refresh();
                    })
                    .with_context(|| {
                        format!(
                            "handling hover status change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_input({
            let mut cx = cx.to_async();
            Box::new(move |event| {
                handle
                    .update(&mut cx, |_, window, cx| window.dispatch_event(event, cx))
                    .with_context(|| {
                        format!("dispatching input for window {:?}", handle.window_id())
                    })
                    .log_err()
                    .unwrap_or(DispatchEventResult::default())
            })
        });
        platform_window.on_hit_test_window_control({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, window, _cx| {
                        for (area, hitbox_id) in &window.rendered_frame.window_control_hitboxes {
                            if window.mouse_hit_test.ids.contains(hitbox_id) {
                                return Some(*area);
                            }
                        }
                        None
                    })
                    .with_context(|| {
                        format!(
                            "hit-testing window controls for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err()
                    .unwrap_or(None)
            })
        });
        platform_window.on_hit_test_native_view({
            let mut cx = cx.to_async();
            Box::new(move |position| {
                // The platform can ask while this window is already being
                // updated, in which case the event stays with GPUI.
                handle
                    .update(&mut cx, |_, window, _| {
                        window.hit_test_native_view(position)
                    })
                    .ok()
                    .flatten()
            })
        });
        platform_window.on_key_down_before_native_view({
            let mut cx = cx.to_async();
            Box::new(move |event| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.dispatch_key_down_before_native_view(event, cx)
                    })
                    .unwrap_or(false)
            })
        });
        platform_window.on_native_view_focused({
            let mut cx = cx.to_async();
            Box::new(move |id| {
                handle
                    .update(&mut cx, |_, window, cx| window.focus_native_view(id, cx))
                    .with_context(|| {
                        format!("focusing a native view in window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        platform_window.on_move_tab_to_new_window({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, _window, cx| {
                        SystemWindowTabController::move_tab_to_new_window(cx, handle.window_id());
                    })
                    .with_context(|| {
                        format!(
                            "moving tab to new window from window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            })
        });
        platform_window.on_merge_all_windows({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, _window, cx| {
                        SystemWindowTabController::merge_all_windows(cx, handle.window_id());
                    })
                    .with_context(|| {
                        format!("merging all windows into window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        platform_window.on_select_next_tab({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, _window, cx| {
                        SystemWindowTabController::select_next_tab(cx, handle.window_id());
                    })
                    .with_context(|| {
                        format!("selecting next tab for window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        platform_window.on_select_previous_tab({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, _window, cx| {
                        SystemWindowTabController::select_previous_tab(cx, handle.window_id())
                    })
                    .with_context(|| {
                        format!("selecting previous tab for window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        platform_window.on_toggle_tab_bar({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, window, cx| {
                        let tab_bar_visible = window.platform_window.tab_bar_visible();
                        SystemWindowTabController::set_visible(cx, tab_bar_visible);
                    })
                    .with_context(|| {
                        format!("toggling tab bar for window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });

        if let Some(app_id) = app_id {
            platform_window.set_app_id(&app_id);
        }

        platform_window.map_window().unwrap();

        Ok(Window {
            handle,
            invalidator,
            removed: false,
            pending_scroll_bounce: None,
            platform_window,
            display_id,
            display_observers: SingleSubscriberSet::new(),
            is_resizable,
            is_minimizable,
            sprite_atlas,
            atlas_frame_at_last_present: 0,
            retired_tile_redraw_deferred: false,
            image_atlas_cache: WindowImageAtlasCache::new(MAX_INACTIVE_IMAGE_ATLAS_BYTES),
            last_atlas_scale_factor: scale_factor,
            text_system,
            glyph_cache: WindowGlyphCache::new(),
            text_rendering_mode: cx.text_rendering_mode.clone(),
            can_use_subpixel_rendering,
            rem_size: px(16.),
            rem_size_override_stack: SmallVec::new(),
            viewport_size: content_size,
            layout_engine: Some(TaffyLayoutEngine::new()),
            layout_keys: layout_keys::LayoutKeys::default(),
            root: None,
            element_id_stack: ElementIdStack::default(),
            global_element_ids: crate::element::GlobalElementIdCache::default(),
            text_style_stack: Vec::new(),
            rendered_entity_stack: Vec::new(),
            element_offset_stack: Vec::new(),
            content_mask_stack: Vec::new(),
            rounded_clip: None,
            text_shimmer_stack: Vec::new(),
            glyph_raster_cache: glyph_painting::GlyphRasterCache::default(),
            line_glyph_cache: glyph_painting::LineGlyphCache::default(),
            frame_work: frame_work::FrameWorkCounters::default(),
            opacity_cycle_stack: Vec::new(),
            rotation_animation_stack: Vec::new(),
            offset_cycle_stack: Vec::new(),
            view_retention: view_retention::ViewRetention::new(cx),
            element_opacity: 1.0,
            glass_content: false,
            requested_autoscroll: None,
            last_text_input_configuration: None,
            focused_text_input: None,
            rendered_frame: Frame::new(DispatchTree::new(cx.keymap.clone(), cx.actions.clone())),
            next_frame: Frame::new(DispatchTree::new(cx.keymap.clone(), cx.actions.clone())),
            next_frame_callbacks,
            next_hitbox_id: HitboxId(0),
            native_views: Vec::new(),
            next_native_view_id: 0,
            next_tooltip_id: TooltipId::default(),
            tooltip_bounds: None,
            dirty_views: FxHashSet::default(),
            group_hitboxes: Default::default(),
            focus_listeners: SingleSubscriberSet::new(),
            focus_lost_listeners: SingleSubscriberSet::new(),
            focus_lost_path: SmallVec::new(),
            default_prevented: true,
            mouse_position,
            mouse_hit_test: HitTest::default(),
            modifiers,
            capslock,
            scale_factor,
            bounds_observers: SingleSubscriberSet::new(),
            appearance,
            appearance_observers: SingleSubscriberSet::new(),
            button_layout_observers: SingleSubscriberSet::new(),
            active,
            visibility,
            visibility_observers: SingleSubscriberSet::new(),
            hovered,
            needs_present,
            scene_animates,
            scene_moves,
            scene_transitioning,
            last_present_at,
            present_trace: crate::PresentTrace::new(),
            input_rate_tracker,
            interactive_until: None,
            #[cfg(feature = "profiler")]
            window_profiler: profiler::WindowProfiler::new(handle.window_id())?,
            #[cfg(feature = "profiler")]
            draw_clock: draw_profile::DrawClock::new(),
            #[cfg(feature = "profiler")]
            draw_resources: draw_profile::DrawResourceSampler::new(),
            #[cfg(feature = "profiler")]
            view_timer: draw_profile::ViewTimer::new(),
            last_input_modality: InputModality::Mouse,
            touch_gestures: TouchGestureRecognizer::new(
                cx.platform
                    .gestures()
                    .map_or_else(GestureTuning::default, |gestures| gestures.tuning()),
            ),
            touch_prediction_enabled: true,
            long_press_timer: None,
            long_press_capture: None,
            last_draw_at: cx.background_executor().now(),
            idle_capacity_reclaim: None,
            idle_capacity_reclaimed: false,
            refreshing: false,
            activation_observers: SingleSubscriberSet::new(),
            focus: None,
            focus_enabled: true,
            focus_generation: 0,
            pending_input: None,
            pending_modifier: ModifierState::default(),
            pending_input_observers: SingleSubscriberSet::new(),
            prompt: None,
            client_inset: None,
            image_cache_stack: Vec::new(),
            captured_hitbox: None,
            #[cfg(any(feature = "inspector", debug_assertions))]
            inspector: None,
            #[cfg(feature = "profiler")]
            debug_frame_overlay: crate::debug_overlay::DebugFrameOverlay::new(),
            a11y: A11y::new(
                a11y_active_flag,
                accessibility_force_disabled,
                initial_window_title,
            ),
        })
    }

    pub(crate) fn new_focus_listener(
        &self,
        value: AnyWindowFocusListener,
    ) -> (Subscription, impl FnOnce() + use<>) {
        self.focus_listeners.insert_pending(value)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[expect(missing_docs)]
pub struct DispatchEventResult {
    pub propagate: bool,
    pub default_prevented: bool,
}

/// Indicates which region of the window is visible. Content falling outside of this mask will not be
/// rendered. Currently, only rectangular content masks are supported, but we give the mask its own type
/// to leave room to support more complex shapes in the future.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ContentMask<P: Clone + Debug + Default + PartialEq> {
    /// The bounds
    pub bounds: Bounds<P>,
}

impl ContentMask<Pixels> {
    /// Scale the content mask's pixel units by the given scaling factor.
    pub fn scale(&self, factor: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.bounds.scale(factor),
        }
    }

    /// Intersect the content mask with the given content mask.
    pub fn intersect(&self, other: &Self) -> Self {
        let bounds = self.bounds.intersect(&other.bounds);
        ContentMask { bounds }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TextShimmerStyle {
    pub origin: Point<Pixels>,
    pub highlight_color: Hsla,
    pub band_origin: Pixels,
    pub band_width: Pixels,
    pub direction: [f32; 2],
    pub peak: f32,
    pub falloff: f32,
    pub core_gain: f32,
    pub core_spread: f32,
    /// The scene's [`SpriteEffect::animation`] for this band; set by
    /// [`Window::with_text_shimmer`] when the band sweeps.
    pub animation: u32,
}

/// How a [`TextShimmerStyle`]'s band moves with time, in logical pixels along
/// its direction. See [`crate::scene::ShimmerAnimation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TextShimmerSweep {
    pub band_start: Pixels,
    pub travel: Pixels,
    pub period: Duration,
    pub hold: f32,
}

impl TextShimmerStyle {
    fn scale(self, factor: f32) -> SpriteEffect {
        // `direction` is a unit vector and the profile fields are all fractions
        // of the band, so they are scale-invariant; only the band's position and
        // width along `direction` convert to device pixels.
        SpriteEffect {
            kind: SpriteEffect::SHIMMER_KIND,
            peak: self.peak,
            falloff: self.falloff,
            core_gain: self.core_gain,
            origin: self.origin.scale(factor),
            core_spread: self.core_spread,
            animation: self.animation,
            highlight_color: self.highlight_color,
            band_origin: self.band_origin.0 * factor,
            band_width: self.band_width.0 * factor,
            direction: self.direction,
        }
    }
}

/// How early a time-animation frame may be presented, so an interval that is
/// a whole number of display refreshes is not pushed to the next one by vsync
/// jitter.
const TIME_ANIMATION_FRAME_SLACK: Duration = Duration::from_millis(2);

static TIME_ANIMATION_FRAME_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(33_333_333);

/// Sets how often a window whose scene animates on its own (a sweeping text
/// shimmer) presents that scene again while nothing redraws it. Defaults to
/// 30 fps. An inactive window never goes faster than its
/// [`WindowOptions::inactive_frame_interval`].
///
/// These frames render, lay out and paint nothing, but each one still uploads
/// and encodes the whole scene, and rasterizes whatever its animations reach
/// (all of it on renderers without partial presents), so an app in the
/// background may want to slow them down.
pub fn set_time_animation_frame_interval(interval: Duration) {
    TIME_ANIMATION_FRAME_NANOS.store(
        u64::try_from(interval.as_nanos()).unwrap_or(u64::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

fn time_animation_frame_interval() -> Duration {
    Duration::from_nanos(TIME_ANIMATION_FRAME_NANOS.load(std::sync::atomic::Ordering::Relaxed))
}

/// How often a scene that animates on its own presents: an inactive window
/// never faster than its inactive frame interval.
fn scene_animation_interval(
    active: bool,
    moves: bool,
    inactive_frame_interval: Option<Duration>,
) -> Duration {
    let interval = if moves {
        time_motion_frame_interval().min(time_animation_frame_interval())
    } else {
        time_animation_frame_interval()
    };
    if active {
        interval
    } else {
        interval.max(inactive_frame_interval.unwrap_or_default())
    }
}

/// Sets how often a window whose scene moves something on its own (a
/// bouncing loader's dots, see [`crate::OffsetCycle`]) presents it again
/// while nothing redraws it. Defaults to 60 fps: a short repeating move steps
/// visibly at the 30 fps a sweep or a pulse is presented at. Never slower
/// than [`set_time_animation_frame_interval`]'s interval, and an inactive
/// window never faster than its [`WindowOptions::inactive_frame_interval`].
pub fn set_time_motion_frame_interval(interval: Duration) {
    TIME_MOTION_FRAME_NANOS.store(
        u64::try_from(interval.as_nanos()).unwrap_or(u64::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

static TIME_MOTION_FRAME_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(16_666_667);

fn time_motion_frame_interval() -> Duration {
    Duration::from_nanos(TIME_MOTION_FRAME_NANOS.load(std::sync::atomic::Ordering::Relaxed))
}

/// When the frame loop's next present of a scene that animates or
/// transitions on its own falls due, by the same cadence (and slack) its
/// `needs_present` check applies. `None` when it is due now: nothing has
/// presented yet.
fn next_time_animation_present_at(
    last_present: Option<Instant>,
    animates: bool,
    moves: (bool, Duration),
    transitioning: Option<Duration>,
    active: bool,
    inactive_frame_interval: Option<Duration>,
) -> Option<Instant> {
    let last_present = last_present?;
    let due_after = |interval: Duration| {
        last_present + interval.saturating_sub(TIME_ANIMATION_FRAME_SLACK)
    };
    let animation = animates
        .then(|| due_after(scene_animation_interval(active, moves.0, inactive_frame_interval).max(moves.1)));
    let transition = transitioning.map(|interval| due_after(time_transition_frame_interval().max(interval)));
    match (animation, transition) {
        (Some(animation), Some(transition)) => Some(animation.min(transition)),
        (animation, transition) => animation.or(transition),
    }
}

/// Sets how often a window presents while a [`TimeTransition`] in its scene
/// has yet to land. Defaults to 60 fps: a transition is a short move the
/// reader is watching, but presenting on every refresh of a 120 Hz display
/// doubles its cost for a step nobody sees.
pub fn set_time_transition_frame_interval(interval: Duration) {
    TIME_TRANSITION_FRAME_NANOS.store(
        u64::try_from(interval.as_nanos()).unwrap_or(u64::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

static TIME_TRANSITION_FRAME_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(16_666_667);

fn skip_clean_sustain() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| cfg!(target_os = "macos")
        && std::env::var("GPUI_PRESENT_CLEAN_SUSTAIN").as_deref() != Ok("1"))
}

fn time_transition_frame_interval() -> Duration {
    Duration::from_nanos(TIME_TRANSITION_FRAME_NANOS.load(std::sync::atomic::Ordering::Relaxed))
}

/// `GPUI_DISABLE_TEXT_SHIMMER=1` paints shimmered text as plain text without
/// changing anything else about the scene. The primitive stream keeps the same
/// shape and count, so an A/B of the same binary isolates exactly what the
/// shimmer costs on the GPU (see fincode's `docs/gpu-profiling.md`).
pub(crate) fn text_shimmer_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("GPUI_DISABLE_TEXT_SHIMMER")
            .is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
    })
}

/// Move a transformed SVG's pivot from the point its matrix was built around
/// onto `center`, the centre of the rect it is actually drawn in.
///
/// `Svg::paint` builds the matrix around the element's *unsnapped* centre,
/// while the sprite rect is snapped to device pixels and its origin rounded, so
/// the rect's own centre ends up as much as a device pixel from that pivot. A
/// rotating icon then orbits the offset rather than spinning in place: on a
/// 12px spinner — 18 device pixels at 150% scaling — over 5% of its diameter,
/// and fractional scaling is what makes the snap move anything, which is why it
/// showed up on Windows first. Re-pivoting rather than unsnapping the rect
/// keeps every icon exactly as pixel-aligned as it was, and makes a quarter
/// turn of a square land back on its own snapped rect.
///
/// The matrix is `T(pivot) · R · T(-pivot)`; the same `R` about `center` is
/// `T(center - pivot) · M · T(pivot - center)`, so no decomposition is needed.
fn recentered_transformation(
    transformation: TransformationMatrix,
    pivot: Point<ScaledPixels>,
    center: Point<ScaledPixels>,
) -> TransformationMatrix {
    let delta = Point::new(
        ScaledPixels(center.x.0 - pivot.x.0),
        ScaledPixels(center.y.0 - pivot.y.0),
    );
    if transformation == TransformationMatrix::unit() || (delta.x.0 == 0. && delta.y.0 == 0.) {
        return transformation;
    }
    let back = Point::new(ScaledPixels(-delta.x.0), ScaledPixels(-delta.y.0));
    TransformationMatrix::unit()
        .translate(delta)
        .compose(transformation)
        .compose(TransformationMatrix::unit().translate(back))
}

impl Window {
    fn mark_view_dirty(&mut self, view_id: EntityId) {
        // Mark ancestor views as dirty. If already in the `dirty_views` set, then all its ancestors
        // should already be dirty.
        for view_id in self
            .rendered_frame
            .dispatch_tree
            .view_path_reversed(view_id)
        {
            if !self.dirty_views.insert(view_id) {
                break;
            }
        }
    }

    pub(crate) fn refresh_visibility(&mut self, cx: &mut App) {
        let visibility = self.platform_window.visibility();
        if self.visibility != visibility {
            self.visibility = visibility;
            #[cfg(feature = "profiler")]
            profiler::journal::record_window_visibility(self.handle.window_id(), visibility);
            self.visibility_observers
                .clone()
                .retain(|callback| callback(visibility, self, cx));
        }
        #[cfg(feature = "profiler")]
        if self.invalidator.is_dirty() || self.needs_present.get() {
            profiler::journal::record_frame_pending(
                self.handle.window_id(),
                self.window_profiler.now(),
            );
        }
    }

    /// This window's part of [`App::debug_state`].
    ///
    /// Values GPUI caches are reported next to what the platform reports now,
    /// so a stale cache shows up as a mismatch.
    pub(crate) fn debug_state(&self) -> serde_json::Value {
        let platform_window = &self.platform_window;
        serde_json::json!({
            "id": self.handle.window_id().as_u64(),
            "title": platform_window.get_title(),
            "bounds": platform_window.bounds(),
            "window_bounds": format!("{:?}", platform_window.window_bounds()),
            "content_size": platform_window.content_size(),
            "viewport_size": self.viewport_size,
            "scale_factor": {
                "cached": self.scale_factor,
                "platform": platform_window.scale_factor(),
            },
            "display_id": {
                "cached": self.display_id.map(u64::from),
                "platform": platform_window.display().map(|display| u64::from(display.id())),
            },
            "active": {
                "cached": self.active.get(),
                "platform": platform_window.is_active(),
            },
            "hovered": {
                "cached": self.hovered.get(),
                "platform": platform_window.is_hovered(),
            },
            "visibility": {
                "cached": format!("{:?}", self.visibility),
                "platform": format!("{:?}", platform_window.visibility()),
            },
            "appearance": {
                "cached": format!("{:?}", self.appearance),
                "platform": format!("{:?}", platform_window.appearance()),
            },
            "is_fullscreen": platform_window.is_fullscreen(),
            "is_maximized": platform_window.is_maximized(),
            "mouse_position": {
                "cached": self.mouse_position,
                "platform": platform_window.mouse_position(),
            },
            "modifiers": {
                "cached": self.modifiers,
                "platform": platform_window.modifiers(),
            },
            "cursor_style": self.rendered_frame.cursor_style(self),
            "frame": {
                "dirty": self.invalidator.is_dirty(),
                "needs_present": self.needs_present.get(),
                "refreshing": self.refreshing,
                "next_frame_callbacks": self.next_frame_callbacks.borrow().len(),
            },
            "gpu": platform_window.gpu_specs(),
            "platform": platform_window.debug_state(),
        })
    }

    /// Whether the platform is presenting this window's frames (see
    /// [`WindowVisibility`]).
    pub fn visibility(&self) -> WindowVisibility {
        self.visibility
    }

    /// Whether frames drawn for this window will be shown.
    ///
    /// This is not the window's shown/hidden state: a shown window that is
    /// fully behind another window, minimized, or on a sleeping display is not
    /// visible here.
    pub fn is_visible(&self) -> bool {
        self.visibility.is_visible()
    }

    /// Registers a callback to be invoked when the window's visibility changes.
    pub fn observe_window_visibility(
        &self,
        mut callback: impl FnMut(WindowVisibility, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.visibility_observers
            .insert(Box::new(move |visibility, window, cx| {
                callback(visibility, window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window appearance changes.
    pub fn observe_window_appearance(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.appearance_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window button layout changes.
    pub fn observe_button_layout_changed(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.button_layout_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Replaces the root entity of the window with a new one.
    pub fn replace_root<E>(
        &mut self,
        cx: &mut App,
        build_view: impl FnOnce(&mut Window, &mut Context<E>) -> E,
    ) -> Entity<E>
    where
        E: 'static + Render,
    {
        let view = cx.new(|cx| build_view(self, cx));
        self.root = Some(view.clone().into());
        self.refresh();
        view
    }

    /// Returns the root entity of the window, if it has one.
    pub fn root<E>(&self) -> Option<Option<Entity<E>>>
    where
        E: 'static + Render,
    {
        self.root
            .as_ref()
            .map(|view| view.clone().downcast::<E>().ok())
    }

    /// Obtain a handle to the window that belongs to this context.
    pub fn window_handle(&self) -> AnyWindowHandle {
        self.handle
    }

    /// Creates a slot for native content beneath the window's rendered scene,
    /// on platforms whose native content is a compositor visual and has to be
    /// made by the window (Windows, with DirectComposition). The slot shows
    /// once its handle is given to [`NativeView::new`] and the view is
    /// painted.
    pub fn create_native_surface(&self) -> anyhow::Result<Rc<dyn crate::PlatformNativeSurface>> {
        self.platform_window.create_native_surface()
    }

    /// Mark the window as dirty, scheduling it to be redrawn on the next frame.
    pub fn refresh(&mut self) {
        if self.invalidator.not_drawing() {
            self.refreshing = true;
            self.invalidator.set_dirty(
                true,
                #[cfg(feature = "profiler")]
                || self.window_profiler.now(),
            );
        }
    }

    /// Close this window.
    pub fn remove_window(&mut self) {
        self.removed = true;
    }

    /// Obtain the currently focused [`FocusHandle`]. If no elements are focused, returns `None`.
    pub fn focused(&self, cx: &App) -> Option<FocusHandle> {
        self.focus
            .and_then(|id| FocusHandle::for_id(id, &cx.focus_handles))
    }

    /// While focus-lost listeners are being dispatched, returns the closest ancestor of the
    /// previously focused element that can still receive focus, making it a suitable target
    /// for focus restoration. Returns `None` at all other times, or when no such ancestor exists.
    pub fn focus_lost_restore_target(&self, cx: &App) -> Option<FocusHandle> {
        let (_leaf, ancestors) = self.focus_lost_path.split_last()?;
        ancestors.iter().rev().find_map(|id| {
            self.rendered_frame.dispatch_tree.focusable_node_id(*id)?;
            FocusHandle::for_id(*id, &cx.focus_handles)
        })
    }

    /// Move focus to the element associated with the given [`FocusHandle`].
    pub fn focus(&mut self, handle: &FocusHandle, cx: &mut App) {
        if !self.focus_enabled || self.focus == Some(handle.id) {
            return;
        }

        self.end_composition_before_focusing_native_view(handle.id, cx);
        self.focus = Some(handle.id);
        self.sync_native_view_focus();
        self.focus_generation = self.focus_generation.wrapping_add(1);
        self.clear_pending_keystrokes(cx);

        self.refresh();
    }

    /// Remove focus from all elements within this context's window.
    pub fn blur(&mut self, cx: &mut App) {
        self.clear_pending_keystrokes(cx);

        if !self.focus_enabled {
            return;
        }

        if self.focus.is_some() {
            self.focus_generation = self.focus_generation.wrapping_add(1);
        }
        self.focus = None;
        self.sync_native_view_focus();
        self.refresh();
    }

    /// Blur the window and don't allow anything in it to be focused again.
    pub fn disable_focus(&mut self, cx: &mut App) {
        self.blur(cx);
        self.focus_enabled = false;
    }

    /// Move focus to next tab stop.
    pub fn focus_next(&mut self, cx: &mut App) {
        if !self.focus_enabled {
            return;
        }

        if let Some(handle) = self.rendered_frame.tab_stops.next(self.focus.as_ref()) {
            self.focus(&handle, cx)
        }
    }

    /// Move focus to previous tab stop.
    pub fn focus_prev(&mut self, cx: &mut App) {
        if !self.focus_enabled {
            return;
        }

        if let Some(handle) = self.rendered_frame.tab_stops.prev(self.focus.as_ref()) {
            self.focus(&handle, cx)
        }
    }

    /// Accessor for the text system.
    pub fn text_system(&self) -> &Rc<WindowTextSystem> {
        &self.text_system
    }

    /// The current text style. Which is composed of all the style refinements provided to `with_text_style`.
    pub fn text_style(&self) -> TextStyle {
        let mut style = TextStyle::default();
        for refinement in &self.text_style_stack {
            style.refine(refinement);
        }
        style
    }

    /// Check if the platform window is maximized.
    ///
    /// On some platforms (namely Windows) this is different than the bounds being the size of the display
    pub fn is_maximized(&self) -> bool {
        self.platform_window.is_maximized()
    }

    /// request a certain window decoration (Wayland)
    pub fn request_decorations(&self, decorations: WindowDecorations) {
        self.platform_window.request_decorations(decorations);
    }

    /// Set the exclusive zone for a layer-shell surface: how much screen space it
    /// reserves so other surfaces avoid occluding it (e.g. a panel reserving space).
    /// Positive values reserve that distance from the anchored edge, 0 lets the
    /// surface be moved out of others' exclusive zones, and -1 ignores reserved
    /// space and may extend under other surfaces. (Wayland layer-shell windows only)
    pub fn set_exclusive_zone(&self, zone: Pixels) {
        self.platform_window.set_exclusive_zone(zone);
    }

    /// Set which anchored edge a layer-shell surface's exclusive zone applies to.
    /// This is only needed to disambiguate a corner-anchored surface; otherwise the
    /// edge is deduced from the anchor. The edge must be a single edge the surface
    /// is anchored to, or it is ignored. (Wayland layer-shell windows only)
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    pub fn set_exclusive_edge(&self, edge: crate::layer_shell::Anchor) {
        self.platform_window.set_exclusive_edge(edge);
    }

    /// Start an interactive window resize operation if this window is resizable.
    pub fn start_window_resize(&self, edge: ResizeEdge) {
        if self.is_resizable {
            self.platform_window.start_window_resize(edge);
        }
    }

    /// Linux (wayland) only: Set the window's input region, the area that receives pointer
    /// and touch input. Events outside it pass through to whatever is below the window.
    ///
    /// - `Some(rects)` restricts input to the union of `rects`, in window coordinates.
    /// - `Some(&[])` is an empty region, so the window receives no pointer or touch input.
    /// - `None` resets the region to the default, so the whole window receives input again.
    pub fn set_input_region(&self, region: Option<&[Bounds<Pixels>]>) {
        self.platform_window.set_input_region(region);
    }

    /// Return the `WindowBounds` to indicate that how a window should be opened
    /// after it has been closed
    pub fn window_bounds(&self) -> WindowBounds {
        self.platform_window.window_bounds()
    }

    pub(crate) fn display_id(&self) -> Option<DisplayId> {
        self.display_id
    }

    /// Return the `WindowBounds` excluding insets (Wayland and X11)
    pub fn inner_window_bounds(&self) -> WindowBounds {
        self.platform_window.inner_window_bounds()
    }

    /// Encode the window's native restorable state into an opaque blob.
    /// Returns `None` on platforms without native state restoration or if encoding fails.
    pub fn native_window_state(&self) -> Option<Vec<u8>> {
        self.platform_window.native_window_state()
    }

    /// Restore the window's native state from a blob previously produced
    /// by [`Window::native_window_state`]. A no-op on platforms without native state restoration.
    pub fn restore_native_window_state(&self, state: &[u8]) {
        self.platform_window.restore_native_window_state(state);
    }

    /// Dispatch the given action on the currently focused element.
    pub fn dispatch_action(&mut self, action: Box<dyn Action>, cx: &mut App) {
        let focus_id = self.focused(cx).map(|handle| handle.id);

        let window = self.handle;
        cx.defer(move |cx| {
            window
                .update(cx, |_, window, cx| {
                    let node_id = window.focus_node_id_in_rendered_frame(focus_id);
                    window.dispatch_action_on_node(node_id, action.as_ref(), cx);
                })
                .with_context(|| format!("dispatching action for window {:?}", window.window_id()))
                .log_err();
        })
    }

    pub(crate) fn dispatch_keystroke_observers(
        &mut self,
        keystroke: &Keystroke,
        input_preference: InputPreference,
        action: Option<&dyn Action>,
        context_stack: Vec<KeyContext>,
        cx: &mut App,
    ) {
        cx.keystroke_observers.clone().retain(move |callback| {
            (callback)(
                &KeystrokeEvent {
                    keystroke: keystroke.clone(),
                    input_preference,
                    action: action.map(|action| action.boxed_clone()),
                    context_stack: context_stack.clone(),
                },
                self,
                cx,
            )
        });
    }

    pub(crate) fn dispatch_keystroke_interceptors(
        &mut self,
        keystroke: &Keystroke,
        input_preference: InputPreference,
        context_stack: Vec<KeyContext>,
        cx: &mut App,
    ) {
        cx.keystroke_interceptors.clone().retain(move |callback| {
            (callback)(
                &KeystrokeEvent {
                    keystroke: keystroke.clone(),
                    input_preference,
                    action: None,
                    context_stack: context_stack.clone(),
                },
                self,
                cx,
            )
        });
    }

    /// Schedules the given function to be run at the end of the current effect cycle, allowing entities
    /// that are currently on the stack to be returned to the app.
    pub fn defer(&self, cx: &mut App, f: impl FnOnce(&mut Window, &mut App) + 'static) {
        let handle = self.handle;
        cx.defer(move |cx| {
            handle.update(cx, |_, window, cx| f(window, cx)).ok();
        });
    }

    /// Subscribe to events emitted by a entity.
    /// The entity to which you're subscribing must implement the [`EventEmitter`] trait.
    /// The callback will be invoked a handle to the emitting entity, the event, and a window context for the current window.
    pub fn observe<T: 'static>(
        &mut self,
        observed: &Entity<T>,
        cx: &mut App,
        mut on_notify: impl FnMut(Entity<T>, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        let entity_id = observed.entity_id();
        let observed = observed.downgrade();
        let window_handle = self.handle;
        cx.new_observer(
            entity_id,
            Box::new(move |cx| {
                window_handle
                    .update(cx, |_, window, cx| {
                        if let Some(handle) = observed.upgrade() {
                            on_notify(handle, window, cx);
                            true
                        } else {
                            false
                        }
                    })
                    .unwrap_or(false)
            }),
        )
    }

    /// Subscribe to events emitted by a entity.
    /// The entity to which you're subscribing must implement the [`EventEmitter`] trait.
    /// The callback will be invoked a handle to the emitting entity, the event, and a window context for the current window.
    pub fn subscribe<Emitter, Evt>(
        &mut self,
        entity: &Entity<Emitter>,
        cx: &mut App,
        mut on_event: impl FnMut(Entity<Emitter>, &Evt, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        Emitter: EventEmitter<Evt>,
        Evt: 'static,
    {
        let entity_id = entity.entity_id();
        let handle = entity.downgrade();
        let window_handle = self.handle;
        cx.new_subscription(
            entity_id,
            (
                TypeId::of::<Evt>(),
                Box::new(move |event, cx| {
                    window_handle
                        .update(cx, |_, window, cx| {
                            if let Some(entity) = handle.upgrade() {
                                let event = event.downcast_ref().expect("invalid event type");
                                on_event(entity, event, window, cx);
                                true
                            } else {
                                false
                            }
                        })
                        .unwrap_or(false)
                }),
            ),
        )
    }

    /// Register a callback to be invoked when the given `Entity` is released.
    pub fn observe_release<T>(
        &self,
        entity: &Entity<T>,
        cx: &mut App,
        on_release: impl FnOnce(&mut T, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        T: 'static,
    {
        let entity_id = entity.entity_id();
        let window_handle = self.handle;
        cx.release_listeners.insert(
            entity_id,
            Box::new(move |entity, cx| {
                let entity = entity.downcast_mut().expect("invalid entity type");
                let _ = window_handle.update(cx, |_, window, cx| on_release(entity, window, cx));
            }),
        )
    }

    /// Creates an [`AsyncWindowContext`], which has a static lifetime and can be held across
    /// await points in async code.
    pub fn to_async(&self, cx: &App) -> AsyncWindowContext {
        AsyncWindowContext::new_context(cx.to_async(), self.handle)
    }

    /// Schedule the given closure to be run directly after the current frame is rendered.
    pub fn on_next_frame(&self, callback: impl FnOnce(&mut Window, &mut App) + 'static) {
        RefCell::borrow_mut(&self.next_frame_callbacks).push(Box::new(callback));
        self.platform_window.schedule_frame();
        // Next-frame callbacks create frame demand without dirtying the
        // window, so the platform's frame source must be woken explicitly.
        self.invalidator.wake_platform();
    }

    /// Schedule a frame to be drawn on the next animation frame.
    ///
    /// This is useful for elements that need to animate continuously, such as a video player or an animated GIF.
    /// It will cause the window to redraw on the next frame, even if no other changes have occurred.
    ///
    /// If called from within a view, it will notify that view on the next frame. Otherwise, it will refresh the entire window.
    ///
    /// Callers driving purely decorative animations (spinners, pulses, and the
    /// like) should prefer [`AnimationExt::with_animation`](crate::AnimationExt::with_animation),
    /// which automatically respects [`App::reduce_motion`]. When using this
    /// method directly for decorative motion, check [`App::reduce_motion`]
    /// and skip the frame request when it is set.
    #[track_caller]
    pub fn request_animation_frame(&self) {
        let entity = self.current_view();
        if let Some(trace) = &self.present_trace {
            let caller = std::panic::Location::caller();
            let file = caller.file().rsplit(['/', '\\']).next().unwrap_or("unknown");
            trace.record(format_args!("animation_callback owner={file}:{} entity={entity:?}", caller.line()));
        }
        self.on_next_frame(move |_, cx| cx.notify(entity));
    }

    /// Runs all callbacks scheduled via [`Self::on_next_frame`], returning how many ran.
    ///
    /// Tests have no platform frame loop, so this simulates the delivery of the
    /// next frame.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_next_frame(&mut self, cx: &mut App) -> usize {
        let callbacks = self.next_frame_callbacks.take();
        let count = callbacks.len();
        for callback in callbacks {
            callback(self, cx);
        }
        count
    }

    /// Spawn the future returned by the given closure on the application thread pool.
    /// The closure is provided a handle to the current window and an `AsyncWindowContext` for
    /// use within your future.
    #[track_caller]
    pub fn spawn<AsyncFn, R>(&self, cx: &App, f: AsyncFn) -> Task<R>
    where
        R: 'static,
        AsyncFn: AsyncFnOnce(&mut AsyncWindowContext) -> R + 'static,
    {
        let handle = self.handle;
        cx.spawn(async move |app| {
            let mut async_window_cx = AsyncWindowContext::new_context(app.clone(), handle);
            f(&mut async_window_cx).await
        })
    }

    /// Spawn the future returned by the given closure on the application thread
    /// pool, with the given priority. The closure is provided a handle to the
    /// current window and an `AsyncWindowContext` for use within your future.
    #[track_caller]
    pub fn spawn_with_priority<AsyncFn, R>(
        &self,
        priority: Priority,
        cx: &App,
        f: AsyncFn,
    ) -> Task<R>
    where
        R: 'static,
        AsyncFn: AsyncFnOnce(&mut AsyncWindowContext) -> R + 'static,
    {
        let handle = self.handle;
        cx.spawn_with_priority(priority, async move |app| {
            let mut async_window_cx = AsyncWindowContext::new_context(app.clone(), handle);
            f(&mut async_window_cx).await
        })
    }

    /// Notify the window that its bounds have changed.
    ///
    /// This updates internal state like `viewport_size` and `scale_factor` from
    /// the platform window, then notifies observers. Normally called automatically
    /// by the platform's resize callback, but exposed publicly for test infrastructure.
    pub fn bounds_changed(&mut self, cx: &mut App) {
        // Test input updates Window directly; every bounds callback must preserve that cursor.
        #[cfg(any(test, feature = "test-support"))]
        if let Some(window) = self.platform_window.as_test() {
            window.set_mouse_position(self.mouse_position);
        }
        self.scale_factor = self.platform_window.scale_factor();
        self.viewport_size = self.platform_window.content_size();
        cx.sync_window_update_display(self);
        self.mouse_position = self.platform_window.mouse_position();

        self.refresh();

        self.bounds_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    fn display_changed(handle: AnyWindowHandle, cx: &mut App) {
        let moved_to = handle
            .update(cx, |_, window, _| {
                let display_id = window.platform_window.display().map(|display| display.id());
                let moved = display_id != window.display_id;
                window.display_id = display_id;
                moved.then_some(display_id)
            })
            .with_context(|| {
                format!(
                    "handling display change for window {:?}",
                    handle.window_id()
                )
            })
            .log_err()
            .flatten();
        let Some(display_id) = moved_to else {
            return;
        };
        // The platform's notifications about the window and about displays
        // arrive in no guaranteed order, so make sure App knows the display
        // before the window's observers read its state.
        if let Some(display_id) = display_id
            && !cx.knows_display(display_id)
        {
            cx.displays_changed();
        }
        handle
            .update(cx, |_, window, cx| window.notify_display_observers(cx))
            .with_context(|| {
                format!(
                    "notifying display observers for window {:?}",
                    handle.window_id()
                )
            })
            .log_err();
    }

    pub(crate) fn notify_display_observers(&mut self, cx: &mut App) {
        self.display_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    /// The time between refreshes of the display the window is on, as of the
    /// platform's last display change notification. Variable refresh rate
    /// displays report their maximum rate. Returns `None` when the platform
    /// doesn't report it.
    pub fn refresh_interval(&self, cx: &App) -> Option<Duration> {
        cx.display_refresh_interval(self.display_id?)
    }

    /// Registers a callback invoked when the window moves to another display
    /// or its display's properties change, for example its refresh
    /// interval. [`Self::refresh_interval`] already returns the new value
    /// when the callback runs.
    pub fn observe_window_display(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.display_observers.insert(Box::new(move |window, cx| {
            callback(window, cx);
            true
        }))
    }

    /// Returns the window's bounds as the platform reports them.
    ///
    /// What they cover and which coordinate space they use depends on the
    /// platform:
    /// - macOS: the outer frame, including a native titlebar, relative to the
    ///   window's display.
    /// - Windows: the client area, in the scaled virtual-desktop coordinates
    ///   that [`PlatformDisplay::bounds`] also uses.
    /// - X11: the window including client-side decoration insets, in X screen
    ///   coordinates.
    /// - Wayland: the surface. Compositors don't report where they place a
    ///   window, so the origin can be the one requested at creation rather than
    ///   the actual position.
    /// - Web: the canvas, with a zero origin.
    ///
    /// The size equals [`Self::viewport_size`] except on macOS when the
    /// window has an opaque native titlebar.
    pub fn bounds(&self) -> Bounds<Pixels> {
        self.platform_window.bounds()
    }

    /// Returns the regions of this window obscured by system UI and the keyboard.
    pub fn insets(&self) -> WindowInsets {
        self.platform_window.insets()
    }

    /// Renders the current frame's scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing where we want
    /// to capture what would be rendered without displaying it or requiring the window to be visible.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&self) -> anyhow::Result<crate::BgraImage> {
        self.platform_window
            .render_to_image(&self.rendered_frame.scene)
    }

    /// Borrows the most recently rendered frame's scene, so benchmarks can validate their
    /// output and report batch counts without cloning it.
    #[cfg(feature = "bench-support")]
    pub fn rendered_scene(&self) -> &Scene {
        &self.rendered_frame.scene
    }

    /// Returns the quads in the most recently rendered frame's scene, so tests can assert on
    /// painted output without rasterizing the frame. Quad bounds are in scaled pixels and are
    /// not clipped; each quad carries the content mask it will be clipped to when drawn. Quads
    /// whose bounds don't intersect their content mask are culled at paint time and won't appear.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_quads(&self) -> Vec<Quad> {
        self.rendered_frame.scene.quads.clone()
    }

    /// Returns the underlines in the most recently rendered frame's scene.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_underlines(&self) -> Vec<Underline> {
        self.rendered_frame.scene.underlines.clone()
    }

    /// How many glyph sprites the last rendered frame put in the scene.
    ///
    /// Lets a test tell "the scene never had the glyph" apart from "the draw path lost it",
    /// which are very different bugs with the same symptom.
    #[cfg(any(test, feature = "test-support"))]
    pub fn rendered_glyph_sprite_count(&self) -> usize {
        self.rendered_frame.scene.monochrome_sprites.len()
            + self.rendered_frame.scene.subpixel_sprites.len()
    }

    /// Glyph sprites in the last rendered frame, split as `(monochrome, subpixel)`.
    ///
    /// Which of the two a glyph lands in is decided by `should_use_subpixel_rendering`, and the
    /// two take entirely different atlases, shaders and blend states. A test that means to cover
    /// the Windows pipeline has to assert it actually got subpixel sprites, because the flag
    /// defaults off and the grayscale path would otherwise pass while covering nothing.
    #[cfg(any(test, feature = "test-support"))]
    pub fn rendered_glyph_sprite_counts(&self) -> (usize, usize) {
        (
            self.rendered_frame.scene.monochrome_sprites.len(),
            self.rendered_frame.scene.subpixel_sprites.len(),
        )
    }

    /// Requests a new size for the window's content area without requesting a
    /// move.
    ///
    /// The size has the same meaning as [`Self::viewport_size`]. The platform
    /// or window manager may still move the window. To restore geometry read
    /// from [`Self::bounds`], use [`Self::set_bounds`] instead.
    pub fn resize(&mut self, size: Size<Pixels>) {
        self.platform_window.resize(size);
    }

    /// Requests new bounds (origin and size) for the window.
    ///
    /// `bounds` uses the same terms as [`Self::bounds`], so passing back saved
    /// bounds restores them. The size can therefore differ from the one
    /// [`Self::resize`] takes. How `display_id` is used depends on the platform:
    /// - macOS: `bounds` is relative to that display (the window's current
    ///   display when `None`), so it chooses where the window goes.
    /// - Windows: `bounds` is in virtual-desktop coordinates, so its origin
    ///   chooses where the window goes. `display_id` only selects the scale
    ///   factor used to convert it (the window's current one when `None`).
    /// - X11: ignored. The move is best-effort within the window's X screen.
    ///
    /// Bounds updates are asynchronous on native desktop backends and subject
    /// to platform and window-manager constraints. On backends that honor
    /// `display_id` (macOS, Windows, and `TestWindow`), ignored when an
    /// explicit `Some(display_id)` is not currently connected. Ignored while
    /// the window is fullscreen (and while maximized or minimized on Windows,
    /// or maximized on X11). Platforms that cannot position top-level windows
    /// (such as Wayland, web, and iOS) delegate to [`Self::resize`] when not
    /// fullscreen, which may itself be a no-op (for example on iOS).
    pub fn set_bounds(&mut self, bounds: Bounds<Pixels>, display_id: Option<DisplayId>) {
        self.platform_window.set_bounds(bounds, display_id);
    }

    /// Returns whether or not the window is currently fullscreen
    pub fn is_fullscreen(&self) -> bool {
        self.platform_window.is_fullscreen()
    }

    /// Returns whether the window is currently in simple (borderless) fullscreen,
    /// where it covers the entire screen including the menu bar and notch area.
    /// Always `false` on platforms other than macOS.
    pub fn is_simple_fullscreen(&self) -> bool {
        self.platform_window.is_simple_fullscreen()
    }

    pub(crate) fn appearance_changed(&mut self, cx: &mut App) {
        let appearance = self.platform_window.appearance();
        if appearance != self.appearance {
            view_retention::dependencies::ambient_changed::<view_retention::dependencies::ambient::Appearance>(cx);
        }
        self.appearance = appearance;

        self.appearance_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    pub(crate) fn button_layout_changed(&mut self, cx: &mut App) {
        self.button_layout_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    /// Returns the appearance of the current window.
    pub fn appearance(&self) -> WindowAppearance {
        self.view_retention
            .ambient_reads
            .note::<view_retention::dependencies::ambient::Appearance>();
        self.appearance
    }

    /// Returns the size of the drawable area within the window.
    pub fn viewport_size(&self) -> Size<Pixels> {
        self.viewport_size
    }

    /// Returns the platform's visible viewport in window-local logical pixels.
    ///
    /// Unlike `viewport_size`, this can shrink or move when the keyboard opens.
    /// During drawing this is a consistent frame snapshot. Outside drawing it
    /// reflects the latest platform sample, not a synchronous geometry query.
    pub fn visual_viewport_bounds(&self) -> Bounds<Pixels> {
        self.platform_window.visual_viewport_bounds()
    }

    /// Returns a conservative rectangle avoiding platform-known obscured content.
    ///
    /// Intersects the visual viewport with the full layout area inset by system
    /// safe areas and keyboard occlusion. Unknown overlays cannot be excluded.
    pub fn fully_visible_bounds(&self) -> Bounds<Pixels> {
        let insets = self.platform_window.insets().effective();
        let viewport = self.viewport_size();
        let left = insets.left.max(Pixels::ZERO).min(viewport.width);
        let top = insets.top.max(Pixels::ZERO).min(viewport.height);
        let right = (viewport.width - insets.right.max(Pixels::ZERO)).max(left);
        let bottom = (viewport.height - insets.bottom.max(Pixels::ZERO)).max(top);
        let safe_bounds = Bounds::from_corners(point(left, top), point(right, bottom));
        let mut visible = safe_bounds.intersect(&self.visual_viewport_bounds());
        visible.size.width = visible.size.width.max(Pixels::ZERO);
        visible.size.height = visible.size.height.max(Pixels::ZERO);
        visible
    }

    /// Requests the virtual keyboard for the currently focused text input.
    ///
    /// Call from a user gesture on platforms that require one. The platform may
    /// decline the request; this does not change focus or the layout viewport.
    pub fn request_virtual_keyboard(&self) {
        self.platform_window.show_soft_keyboard();
    }

    /// Requests dismissal of the virtual keyboard without changing GPUI focus.
    pub fn dismiss_virtual_keyboard(&self) {
        self.platform_window.hide_soft_keyboard();
    }

    /// Returns whether this window is focused by the operating system (receiving key events).
    pub fn is_window_active(&self) -> bool {
        self.active.get()
    }

    /// Returns whether this window is considered to be the window
    /// that currently owns the mouse cursor.
    /// On mac, this is equivalent to `is_window_active`.
    pub fn is_window_hovered(&self) -> bool {
        if cfg!(any(
            target_os = "windows",
            target_os = "linux",
            target_os = "freebsd"
        )) {
            self.hovered.get()
        } else {
            self.is_window_active()
        }
    }

    /// Toggle zoom on the window.
    pub fn zoom_window(&self) {
        self.platform_window.zoom();
    }

    /// Opens the native window menu at a position relative to the client area on Windows,
    /// Wayland and X11.
    pub fn show_window_menu(&self, position: Point<Pixels>) {
        self.platform_window.show_window_menu(position)
    }

    /// Handle window movement for Linux and macOS.
    /// Tells the compositor to take control of window movement (Wayland and X11)
    ///
    /// Events may not be received during a move operation.
    pub fn start_window_move(&self) {
        self.platform_window.start_window_move()
    }

    /// When using client side decorations, set this to the width of the invisible decorations (Wayland and X11)
    pub fn set_client_inset(&mut self, inset: Pixels) {
        self.client_inset = Some(inset);
        self.platform_window.set_client_inset(inset);
    }

    /// Sets the client-drawn corner radii so platform effects can match the window's shape.
    pub fn set_client_corner_radii(&mut self, radii: Corners<Pixels>) {
        self.platform_window.set_client_corner_radii(radii);
    }

    /// Returns the client_inset value by [`Self::set_client_inset`].
    pub fn client_inset(&self) -> Option<Pixels> {
        self.client_inset
    }

    /// Returns whether the title bar window controls need to be rendered by the application (Wayland and X11)
    pub fn window_decorations(&self) -> Decorations {
        self.platform_window.window_decorations()
    }

    /// Returns whether this window is resizable.
    pub fn is_resizable(&self) -> bool {
        self.is_resizable
    }

    /// Returns whether this window is minimizable.
    pub fn is_minimizable(&self) -> bool {
        self.is_minimizable
    }

    /// Returns the controls supported by the platform.
    pub fn window_controls(&self) -> WindowControls {
        self.platform_window.window_controls()
    }

    /// Updates the window's title at the platform level.
    pub fn set_window_title(&mut self, title: &str) {
        self.platform_window.set_title(title);
        self.a11y.set_window_title(title.to_string());
    }

    /// Sets the position of the macOS traffic light buttons.
    #[cfg(target_os = "macos")]
    pub fn set_traffic_light_position(&self, position: Point<Pixels>) {
        self.platform_window.set_traffic_light_position(position);
    }

    /// Shows or hides the native macOS titlebar, including the traffic light buttons.
    #[cfg(target_os = "macos")]
    pub fn set_native_titlebar_visibility(&self, visible: bool) {
        self.platform_window.set_native_titlebar_visibility(visible);
    }

    /// Sets the application identifier.
    pub fn set_app_id(&mut self, app_id: &str) {
        self.platform_window.set_app_id(app_id);
    }

    /// Sets the window background appearance.
    ///
    /// Text is drawn with the rendering mode chosen for the appearance at the start of the frame,
    /// so a change made while painting applies to text from the next frame.
    pub fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        self.platform_window
            .set_background_appearance(background_appearance);
    }

    /// Pins the window's system appearance (macOS `NSWindow.appearance`) to
    /// the given value, or restores following the system when `None`. System
    /// materials embedded in the window follow it — notably the glass/blur
    /// background view, so a dark-themed window over a light system keeps a
    /// dark glass material. No-op on platforms without per-window appearance.
    pub fn set_appearance_override(&self, appearance: Option<WindowAppearance>) {
        self.platform_window.set_appearance_override(appearance);
    }

    /// Tints the system glass backdrop (macOS 26+ `NSGlassEffectView`) with
    /// the given color, or restores the untinted adaptive material when
    /// `None`. The tint replaces the material's adaptive brightening wash
    /// while keeping the backdrop translucent. No-op on platforms without a
    /// tintable glass backdrop.
    pub fn set_background_glass_tint(&self, tint: Option<Rgba>) {
        self.platform_window.set_background_glass_tint(tint);
    }

    /// Selects the system glass backdrop style (macOS 26+
    /// `NSGlassEffectView`): the standard adaptive material, or the clearer
    /// variant that composites far less wash over the backdrop. No-op on
    /// platforms without a styleable glass backdrop.
    pub fn set_background_glass_style(&self, style: WindowGlassStyle) {
        self.platform_window.set_background_glass_style(style);
    }

    /// Mark the window as dirty at the platform level.
    pub fn set_window_edited(&mut self, edited: bool) {
        self.platform_window.set_edited(edited);
    }

    /// Set the path of the file this window represents.
    /// On macOS, this sets the window's accessibility document property (AXDocument).
    pub fn set_document_path(&self, path: Option<&std::path::Path>) {
        self.platform_window.set_document_path(path);
    }

    /// Returns whether `preview_file` can show a preview in this window.
    pub fn can_preview_files(&self) -> bool {
        self.platform_window.can_preview_files()
    }

    /// Shows the platform's preview of a local file. Does nothing on platforms without one.
    /// Previewing the same file again closes the preview, and so do single-keystroke
    /// bindings for `toggle_action` while the preview has focus.
    /// On macOS, calls made during a key repeat are ignored, so holding the shortcut
    /// doesn't reopen the preview it just closed.
    pub fn preview_file(&self, path: &std::path::Path, toggle_action: &dyn Action) {
        // `Window::bindings_for_action` uses the stack from building the frame, which is
        // empty in an action handler, so look up the focused element's contexts instead.
        let dismiss_keystrokes = self
            .rendered_frame
            .dispatch_tree
            .bindings_for_action(toggle_action, &self.context_stack())
            .into_iter()
            .filter_map(|binding| match binding.keystrokes() {
                [keystroke] => Some(keystroke.clone()),
                _ => None,
            })
            .collect();
        self.platform_window.preview_file(path, dismiss_keystrokes);
    }

    /// Determine the display on which the window is visible.
    pub fn display(&self, cx: &App) -> Option<Rc<dyn PlatformDisplay>> {
        cx.platform
            .displays()
            .into_iter()
            .find(|display| Some(display.id()) == self.display_id)
    }

    /// Show the platform character palette.
    pub fn show_character_palette(&self) {
        self.platform_window.show_character_palette();
    }

    /// Whether the platform can present a native (OS-drawn) context menu for this
    /// window. Currently macOS only; callers should fall back to a GPUI-drawn menu
    /// when this returns `false`.
    pub fn can_show_native_context_menu(&self) -> bool {
        self.platform_window.can_show_native_context_menu()
    }

    /// Presents a native (OS-drawn) context menu at `position`, in window content
    /// coordinates. Entry handlers run inside this window's update context. On
    /// platforms without native context menus nothing is shown; check
    /// [`Self::can_show_native_context_menu`] first.
    pub fn show_native_context_menu(
        &self,
        mut menu: Vec<NativeMenuItem>,
        position: Point<Pixels>,
        cx: &mut App,
    ) {
        fn take_handlers(
            items: &mut [NativeMenuItem],
            handlers: &mut Vec<Option<Box<dyn FnOnce(&mut Window, &mut App)>>>,
        ) {
            for item in items {
                match item {
                    NativeMenuItem::Entry(entry) => handlers.push(entry.handler.take()),
                    NativeMenuItem::Submenu { items, .. } => take_handlers(items, handlers),
                    NativeMenuItem::Separator => {}
                }
            }
        }

        let mut handlers = Vec::new();
        take_handlers(&mut menu, &mut handlers);
        let handle = self.handle;
        let mut async_cx = cx.to_async();
        let keymap = cx.keymap.clone();
        self.platform_window.show_native_context_menu(
            menu,
            position,
            &keymap.borrow(),
            Box::new(move |selected| {
                let Some(handler) = selected
                    .and_then(|index| handlers.get_mut(index))
                    .and_then(|handler| handler.take())
                else {
                    return;
                };
                handle
                    .update(&mut async_cx, |_, window, cx| handler(window, cx))
                    .log_err();
            }),
        );
    }

    /// The scale factor of the display associated with the window. For example, it could
    /// return 2.0 for a "retina" display, indicating that each logical pixel should actually
    /// be rendered as two pixels on screen.
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// Overrides the display scale factor for tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_scale_factor(&mut self, scale_factor: f32) {
        if self.scale_factor != scale_factor {
            self.scale_factor = scale_factor;
            if let Some(layout_engine) = self.layout_engine.as_mut() {
                layout_engine.clear_layout_cache();
            }
        }
        self.refresh();
    }

    /// The size of an em for the base font of the application. Adjusting this value allows the
    /// UI to scale, just like zooming a web page.
    pub fn rem_size(&self) -> Pixels {
        self.rem_size_override_stack
            .last()
            .copied()
            .unwrap_or(self.rem_size)
    }

    /// Sets the size of an em for the base font of the application. Adjusting this value allows the
    /// UI to scale, just like zooming a web page.
    pub fn set_rem_size(&mut self, rem_size: impl Into<Pixels>) {
        self.rem_size = rem_size.into();
    }

    /// Acquire a globally unique identifier for the given ElementId.
    /// Only valid for the duration of the provided closure.
    pub fn with_global_id<R>(
        &mut self,
        element_id: ElementId,
        f: impl FnOnce(&GlobalElementId, &mut Self) -> R,
    ) -> R {
        self.with_id(element_id, |this| {
            let global_id = this.element_id_stack.global_id(&mut this.global_element_ids);

            f(&global_id, this)
        })
    }

    /// Calls the provided closure with the element ID pushed on the stack.
    #[inline]
    pub fn with_id<R>(
        &mut self,
        element_id: impl Into<ElementId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    /// Executes the provided function with the specified rem size.
    ///
    /// This method must only be called as part of element drawing.
    // This function is called in a highly recursive manner in editor
    // prepainting, make sure its inlined to reduce the stack burden
    #[inline]
    pub fn with_rem_size<F, R>(&mut self, rem_size: Option<impl Into<Pixels>>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        if let Some(rem_size) = rem_size {
            self.rem_size_override_stack.push(rem_size.into());
            let result = f(self);
            self.rem_size_override_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// The line height associated with the current text style.
    pub fn line_height(&self) -> Pixels {
        self.text_style().line_height_in_pixels(self.rem_size())
    }

    /// Rounds a logical value to the nearest device pixel.
    #[inline]
    pub fn pixel_snap(&self, value: Pixels) -> Pixels {
        px(round_to_device_pixel(value.0, self.scale_factor()) / self.scale_factor())
    }

    /// f64 variant of [`Self::pixel_snap`].
    #[inline]
    pub fn pixel_snap_f64(&self, value: f64) -> f64 {
        let scale_factor = f64::from(self.scale_factor());
        round_half_toward_zero_f64(value * scale_factor) / scale_factor
    }

    /// Snaps a bounds' origin and size to the nearest device pixel.
    #[inline]
    pub fn pixel_snap_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        bounds.map(|c| self.pixel_snap(c))
    }

    /// Snaps a point's coordinates to the nearest device pixel.
    #[inline]
    pub fn pixel_snap_point(&self, position: Point<Pixels>) -> Point<Pixels> {
        position.map(|c| self.pixel_snap(c))
    }

    /// Returns the device-space bounds used to paint an underline.
    ///
    /// The origin, the width and a straight underline's height snap to device pixels. A wavy
    /// underline is three times its unrounded thickness tall, so its wave scales with the
    /// requested thickness rather than with the rounded stroke.
    pub fn underline_bounds(
        &self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
    ) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let height = if style.wavy {
            self.wave_thickness(style.thickness) * 3.
        } else {
            self.snap_stroke(style.thickness)
        };
        Bounds {
            origin: origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor))),
            size: size(self.snap_stroke(width), height),
        }
    }

    /// Paints an underline excluding absolute device-space horizontal spans.
    pub fn paint_underline_with_exclusions(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
        exclusions: &[Range<ScaledPixels>],
    ) {
        self.invalidator.debug_assert_paint();
        let underline = self.underline(origin, width, style);
        if exclusions.is_empty() {
            self.next_frame.scene.insert_primitive(underline);
            return;
        }

        let bounds = underline.bounds.intersect(&underline.content_mask.bounds);
        if bounds.is_empty() {
            return;
        }

        let mut exclusions = exclusions
            .iter()
            .filter_map(|span| {
                let start = span.start.max(bounds.left());
                let end = span.end.min(bounds.right());
                (start < end).then_some(start..end)
            })
            .collect::<SmallVec<[_; 4]>>();
        if exclusions.is_empty() {
            self.next_frame.scene.insert_primitive(underline);
            return;
        }
        exclusions.sort_unstable_by_key(|span| span.start);

        let mut paint_span = |start, end| {
            self.next_frame.scene.insert_primitive(Underline {
                content_mask: ContentMask {
                    bounds: Bounds::from_corners(
                        point(start, bounds.top()),
                        point(end, bounds.bottom()),
                    ),
                },
                ..underline
            });
        };
        let mut start = bounds.left();
        for exclusion in exclusions {
            if start < exclusion.start {
                paint_span(start, exclusion.start);
            }
            start = start.max(exclusion.end);
        }
        if start < bounds.right() {
            paint_span(start, bounds.right());
        }
    }

    fn underline(&self, origin: Point<Pixels>, width: Pixels, style: &UnderlineStyle) -> Underline {
        Underline {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            wave_thickness: self.wave_thickness(style.thickness),
            bounds: self.underline_bounds(origin, width, style),
            content_mask: self.snapped_content_mask(),
            color: style
                .color
                .unwrap_or_default()
                .opacity(self.element_opacity()),
            thickness: self.snap_stroke(style.thickness),
            wavy: style.wavy.into(),
        }
    }

    #[inline]
    fn snap_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let left = round_to_device_pixel(bounds.left().0, scale_factor);
        let top = round_to_device_pixel(bounds.top().0, scale_factor);
        let right = round_to_device_pixel(bounds.right().0, scale_factor).max(left);
        let bottom = round_to_device_pixel(bounds.bottom().0, scale_factor).max(top);
        Bounds::from_corners(
            point(ScaledPixels(left), ScaledPixels(top)),
            point(ScaledPixels(right), ScaledPixels(bottom)),
        )
    }

    /// Rounds half-to-zero but clamps any non-zero input up to 1 dp so thin strokes do not disappear.
    #[inline]
    fn snap_stroke(&self, value: Pixels) -> ScaledPixels {
        ScaledPixels(round_stroke_to_device_pixel(value.0, self.scale_factor()))
    }

    /// Scales a stroke to device pixels without rounding, for the geometry of a wavy underline.
    #[inline]
    fn wave_thickness(&self, value: Pixels) -> ScaledPixels {
        value.max(px(0.)).scale(self.scale_factor())
    }

    /// Scales `corner_radii` to device pixels. Radii that fit within `size` are clamped to fit
    /// within `snapped_size`, since rounding the edges can make the painted quad smaller. Larger
    /// radii are kept, as `paint_quad` allows radii to exceed the bounds.
    #[inline]
    fn snap_corner_radii(
        &self,
        corner_radii: Corners<Pixels>,
        size: Size<Pixels>,
        snapped_size: Size<ScaledPixels>,
    ) -> Corners<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let max = size.width.min(size.height) / 2.;
        let snapped_max = snapped_size.width.min(snapped_size.height) / 2.;
        corner_radii.map(|radius| {
            let scaled = radius.scale(scale_factor);
            if *radius <= max {
                scaled.min(snapped_max)
            } else {
                scaled
            }
        })
    }

    #[inline]
    fn snap_border_widths(&self, edges: Edges<Pixels>) -> Edges<ScaledPixels> {
        edges.map(|e| self.snap_stroke(*e))
    }

    /// Floors the near edge and ceils the far edge, producing a strict superset of the raw region.
    #[inline]
    fn cover_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let left = floor_to_device_pixel(bounds.left().0, scale_factor);
        let top = floor_to_device_pixel(bounds.top().0, scale_factor);
        // Rounding outward would turn an empty region into a 1px strip at
        // fractional positions, so return a zero size instead. Negative
        // sizes become zero too, because the blurred shadow shader draws a
        // negative-size hole the same as a positive one.
        if bounds.is_empty() {
            return Bounds::new(
                point(ScaledPixels(left), ScaledPixels(top)),
                Size::default(),
            );
        }
        let right = ceil_to_device_pixel(bounds.right().0, scale_factor).max(left);
        let bottom = ceil_to_device_pixel(bounds.bottom().0, scale_factor).max(top);
        Bounds::from_corners(
            point(ScaledPixels(left), ScaledPixels(top)),
            point(ScaledPixels(right), ScaledPixels(bottom)),
        )
    }

    #[inline]
    fn snapped_content_mask(&self) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.cover_bounds(self.current_content_mask().bounds),
        }
    }

    /// Call to prevent the default action of an event. Currently only used to prevent
    /// parent elements from becoming focused on mouse down.
    pub fn prevent_default(&mut self) {
        self.default_prevented = true;
    }

    /// Obtain whether default has been prevented for the event currently being dispatched.
    pub fn default_prevented(&self) -> bool {
        self.default_prevented
    }

    fn note_actions_read(&self) {
        self.view_retention
            .ambient_reads
            .note::<view_retention::dependencies::ambient::Actions>();
    }

    /// Determine whether the given action is available along the dispatch path to the currently
    /// focused element, or is handled by a global action listener.
    pub fn is_action_available(&self, action: &dyn Action, cx: &App) -> bool {
        self.note_actions_read();
        let node_id =
            self.focus_node_id_in_rendered_frame(self.focused(cx).map(|handle| handle.id));
        self.is_action_available_on_node(action, node_id, cx)
    }

    /// Determine whether the given action is available along the dispatch path to the given
    /// focus_handle, or is handled by a global action listener. Returns false if the focus_handle
    /// was not rendered in the last frame, since actions can't be dispatched to it.
    pub fn is_action_available_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
        cx: &App,
    ) -> bool {
        self.note_actions_read();
        self.rendered_frame
            .dispatch_tree
            .focusable_node_id(focus_handle.id)
            .is_some_and(|node_id| self.is_action_available_on_node(action, node_id, cx))
    }

    fn is_action_available_on_node(
        &self,
        action: &dyn Action,
        node_id: DispatchNodeId,
        cx: &App,
    ) -> bool {
        self.rendered_frame
            .dispatch_tree
            .is_action_available(action, node_id)
            || cx
                .global_action_listeners
                .contains_key(&action.as_any().type_id())
    }

    /// The position of the mouse relative to the window.
    pub fn mouse_position(&self) -> Point<Pixels> {
        self.view_retention
            .ambient_reads
            .note::<view_retention::dependencies::ambient::Pointer>();
        self.mouse_position
    }

    /// Captures the pointer for the given hitbox. While captured, all mouse move and mouse up
    /// events will be routed to listeners that check this hitbox's `is_hovered` status,
    /// regardless of actual hit testing. This enables drag operations that continue
    /// even when the pointer moves outside the element's bounds.
    ///
    /// The capture is automatically released on mouse up.
    pub fn capture_pointer(&mut self, hitbox_id: HitboxId) {
        self.captured_hitbox = Some(hitbox_id);
    }

    /// Releases any active pointer capture.
    pub fn release_pointer(&mut self) {
        self.captured_hitbox = None;
    }

    /// Returns the hitbox that has captured the pointer, if any.
    pub fn captured_hitbox(&self) -> Option<HitboxId> {
        self.captured_hitbox
    }

    /// Captures the current long press for the given entity.
    ///
    /// The capture is released when the gesture ends or is cancelled, or when
    /// a replacement touch begins. A listener must also call
    /// [`Self::prevent_default`] on the started event to claim the gesture.
    pub fn capture_long_press<T: 'static>(&mut self, entity: &Entity<T>) {
        self.long_press_capture = Some(entity.entity_id());
    }

    /// Returns whether the given entity has captured the current long press.
    pub fn has_long_press_capture<T: 'static>(&self, entity: &Entity<T>) -> bool {
        self.long_press_capture == Some(entity.entity_id())
    }

    /// The current state of the keyboard's modifiers
    pub fn modifiers(&self) -> Modifiers {
        self.view_retention
            .ambient_reads
            .note::<view_retention::dependencies::ambient::Keys>();
        self.modifiers
    }

    /// Returns true if the last input event was keyboard-based (key press, tab navigation, etc.)
    /// This is used for focus-visible styling to show focus indicators only for keyboard navigation.
    pub fn last_input_was_keyboard(&self) -> bool {
        self.last_input_modality == InputModality::Keyboard
    }

    /// Returns whether the last input event came from a touch screen.
    pub fn last_input_was_touch(&self) -> bool {
        self.last_input_modality == InputModality::Touch
    }

    /// The current state of the keyboard's capslock
    pub fn capslock(&self) -> Capslock {
        self.view_retention
            .ambient_reads
            .note::<view_retention::dependencies::ambient::Keys>();
        self.capslock
    }

    /// Produces a new frame and assigns it to `rendered_frame`. To actually show
    /// the contents of the new [`Scene`], use [`Self::present`].
    pub fn draw(&mut self, cx: &mut App) -> ArenaClearNeeded {
        let mut arena_clear_needed = self.draw_frame(cx);
        if mem::take(&mut self.view_retention.redraw_from_scratch) {
            // A view drawn deferred had to be built and could not be where
            // it was, so the frame shows it as it was last frame: it is
            // drawn again from scratch before anything presents it.
            arena_clear_needed.clear(cx);
            self.refreshing = true;
            arena_clear_needed = self.draw_frame(cx);
            self.frame_work.stats.redrawn_from_scratch += 1;
        }
        if cx.view_retention() {
            return self.verify_retained_frame(arena_clear_needed, cx);
        }
        arena_clear_needed
    }

    #[profiling::function]
    fn draw_frame(&mut self, cx: &mut App) -> ArenaClearNeeded {
        // Drain every draw in profiler builds so a previous frame's
        // first-invalidation timestamp can't be attributed to this one.
        #[cfg(feature = "profiler")]
        let frame_dirty = self.invalidator.take_frame_dirty();
        #[cfg(feature = "profiler")]
        self.begin_draw_profile(cx);

        // Set up the per-App arena for element allocation during this draw.
        // This ensures that multiple test Apps have isolated arenas.
        let arena_scope = ElementArenaScope::enter(&cx.element_arena);

        if self.platform_window.prepare_frame() {
            self.refresh();
        }
        self.can_use_subpixel_rendering = can_use_subpixel_rendering(self.platform_window.as_ref());
        self.invalidate_entities(cx);
        cx.entities.clear_accessed();
        debug_assert!(self.rendered_entity_stack.is_empty());
        if self.rendered_scene_may_reference_retired_tiles() {
            // Cached views replay last frame's primitives, tiles included, without
            // going back to the atlas. If that frame is older than the atlas's idle
            // window those tiles may be gone, so bypass reuse for this draw.
            self.refresh();
            self.line_glyph_cache.forget_previous();
        }
        self.next_frame.generation = self.rendered_frame.generation.wrapping_add(1);
        self.line_glyph_cache.start_draw(self.sprite_atlas.generation());
        self.invalidator.set_dirty(false, #[cfg(feature = "profiler")] || self.window_profiler.now());
        self.requested_autoscroll = None;

        // Restore the previously-used input handler.
        // Place it back into a None slot (left by a previous .take()) so that
        // cached paint_range indices in reuse_paint find the handler at the
        // expected position.
        if let Some(input_handler) = self.platform_window.take_input_handler() {
            if let Some(slot) = self
                .rendered_frame
                .input_handlers
                .iter_mut()
                .rev()
                .find(|h| h.is_none())
            {
                *slot = Some(input_handler);
            } else {
                self.rendered_frame.input_handlers.push(Some(input_handler));
            }
        }
        if !cx.mode.skip_drawing() {
            self.frame_work.stats.frames += 1;
            if self.scale_factor != self.last_atlas_scale_factor && self.refreshing {
                let scale_factor = self.scale_factor;
                self.sprite_atlas.remove_where(&mut |key| match key {
                    AtlasKey::Glyph(params) => params.scale_factor != scale_factor,
                    AtlasKey::Svg(_) => true,
                    AtlasKey::Image(_) => false,
                });
                self.last_atlas_scale_factor = scale_factor;
                self.glyph_raster_cache.start_draw(None);
                self.glyph_cache.clear();
                self.line_glyph_cache.forget_previous();
            }
            let invalidated = self.sprite_atlas.take_glyphs_invalidated();
            let changed = self.glyph_raster_cache.start_draw(self.sprite_atlas.glyph_generation());
            if invalidated || changed {
                self.glyph_cache.clear();
                self.line_glyph_cache.forget_previous();
            }
            self.draw_roots(cx);
            #[cfg(feature = "profiler")]
            {
                let viewport_size = self.viewport_size;
                let scale_factor = self.scale_factor();
                self.debug_frame_overlay.paint(
                    &mut self.next_frame.scene,
                    viewport_size,
                    scale_factor,
                );
            }
        }
        // Drawing marks this at the end of paint already; a draw that skips
        // drawing has only its finish left.
        #[cfg(feature = "profiler")]
        self.mark_draw_phase(draw_profile::DrawClockPhase::Finish);
        self.dirty_views.clear();
        self.next_frame.window_active = self.active.get();

        // Register requested input handler with the platform window.
        // Use .take() instead of .pop() to preserve Vec length, so that cached
        // paint_range indices remain valid for reuse_paint on the next frame.
        // Search backwards to find the last Some entry, since reuse_paint may
        // have copied None slots from the previous frame. (Fixes #50456)
        let focused_text_input = if let Some(mut input_handler) = self
            .next_frame
            .input_handlers
            .iter_mut()
            .rev()
            .find_map(|h| h.take())
        {
            let accepts_text_input = input_handler.accepts_text_input(self, cx);
            self.platform_window.set_input_handler(input_handler);
            self.focus.filter(|_| accepts_text_input)
        } else {
            None
        };
        self.apply_text_input_configuration(cx);
        let previous = mem::replace(&mut self.focused_text_input, focused_text_input);
        if previous.is_some() != focused_text_input.is_some() {
            self.platform_window
                .text_input_state_changed(if focused_text_input.is_some() {
                    TextInputStateChange::FocusGained
                } else {
                    TextInputStateChange::FocusLost
                });
        }

        self.finish_retained_views_frame(cx);
        self.layout_engine.as_mut().unwrap().clear();
        self.layout_keys.end_frame();
        self.text_system().finish_frame();
        self.line_glyph_cache.finish_draw();
        self.global_element_ids.finish_frame();
        self.next_frame.finish(&mut self.rendered_frame);

        // Prepaint predicts native-view blocking for hover while painting;
        // after scene finish, the kept scene copy decides event delivery.
        let frame = &mut self.next_frame;
        let mut changed = false;
        let kept: FxHashSet<_> = frame
            .scene
            .native_views
            .iter()
            .map(|p| p.hitbox_id)
            .collect();
        for &(_, ix) in &frame.native_view_hitboxes {
            let hitbox = &mut frame.hitboxes[ix];
            let behavior = if kept.contains(&hitbox.id) {
                HitboxBehavior::BlockMouse
            } else {
                HitboxBehavior::Normal
            };
            changed |= hitbox.behavior != behavior;
            hitbox.behavior = behavior;
        }
        if changed {
            self.mouse_hit_test = frame.hit_test(self.mouse_position);
        }

        self.invalidator.set_phase(DrawPhase::Focus);
        let previous_focus_path = self.rendered_frame.focus_path();
        let previous_window_active = self.rendered_frame.window_active;
        mem::swap(&mut self.rendered_frame, &mut self.next_frame);
        self.next_frame.clear();
        self.image_atlas_cache.finish_frame(
            self.sprite_atlas.as_ref(),
            &self.rendered_frame.painted_images,
        );
        if self.layout_engine.as_mut().unwrap().shrink_after_low_use() {
            // As after an idle reclaim: the records name nodes of the old tree.
            self.rendered_frame.retained_views.forget_layouts();
        }
        self.scene_animates
            .set(self.rendered_frame.scene.has_looping_animations());
        self.scene_moves
            .set((self.rendered_frame.scene.has_motion_animations(), self.rendered_frame.scene.animation_frame_interval().unwrap_or_default()));
        self.scene_transitioning
            .set(self.rendered_frame.scene.transition_interval());
        #[cfg(feature = "profiler")]
        self.mark_draw_phase(draw_profile::DrawClockPhase::Focus);
        let current_focus_path = self.rendered_frame.focus_path();
        let current_window_active = self.rendered_frame.window_active;
        let mut focus_before_listeners = self.focus;

        if previous_focus_path != current_focus_path
            || previous_window_active != current_window_active
        {
            if !previous_focus_path.is_empty() && current_focus_path.is_empty() {
                self.focus_lost_path = previous_focus_path.clone();
                self.focus_lost_listeners
                    .clone()
                    .retain(|listener| listener(self, cx));
                self.focus_lost_path = SmallVec::new();
                // The focus-lost fallback (e.g. a workspace refocusing itself) may target
                // an element that isn't part of the element tree, in which case scheduling
                // a redraw below would dispatch focus-lost again, looping forever. Only
                // track focus movement caused by the focus listeners.
                focus_before_listeners = self.focus;
            }

            let event = WindowFocusEvent {
                previous_focus_path: if previous_window_active {
                    previous_focus_path
                } else {
                    Default::default()
                },
                current_focus_path: if current_window_active {
                    current_focus_path
                } else {
                    Default::default()
                },
            };
            self.focus_listeners
                .clone()
                .retain(|listener| listener(&event, self, cx));
        }
        #[cfg(feature = "profiler")]
        self.mark_draw_phase(draw_profile::DrawClockPhase::Other);

        debug_assert!(self.rendered_entity_stack.is_empty());
        cx.record_frame_entity_accesses(self.handle, self.invalidator.clone());
        self.reset_cursor_style(cx);
        self.refreshing = false;
        self.invalidator.set_phase(DrawPhase::None);
        // Focus listeners may move focus (e.g. a dock forwarding focus to its active
        // panel). `Window::focus` suppresses `refresh` while a draw is in progress, so
        // schedule another frame here to render the new focus state and dispatch the
        // resulting focus events.
        if self.focus != focus_before_listeners {
            self.refresh();
        }
        self.needs_present.set(true);

        self.last_draw_at = cx.background_executor().now();
        self.idle_capacity_reclaimed = false;
        if self.idle_capacity_reclaim.is_none() {
            self.schedule_idle_capacity_reclaim(SHRINK_AFTER_DURATION, cx);
        }

        #[cfg(feature = "profiler")]
        {
            self.window_profiler
                .set_refresh_interval(self.refresh_interval(cx));
            let draw_duration =
                self.end_draw_profile(frame_dirty.dirty_at, frame_dirty.invalidations, cx);
            self.debug_frame_overlay.record_frame(draw_duration);
        }

        // Exit the scope to obtain the arena-clear token this draw owes; the
        // scope's teardown itself happens in `ElementArenaScope::drop`.
        arena_scope.exit(&cx.element_arena)
    }

    fn schedule_idle_capacity_reclaim(&mut self, delay: Duration, cx: &mut App) {
        self.idle_capacity_reclaim = Some(self.spawn(cx, async move |cx| {
            cx.background_executor.timer(delay).await;
            cx.update(|window, cx| window.reclaim_idle_capacity(cx))
                .log_err();
        }));
    }

    /// Frees the per-frame capacity a window that has stopped drawing no
    /// longer uses.
    ///
    /// The shrink policies behind [`CapacityShrink`], the element arena and
    /// [`TaffyLayoutEngine`] all advance on draws, so a heavy scene followed
    /// by a quiet or hidden window — a long transcript whose panels were then
    /// hidden, a window moved behind another — kept the capacity of the
    /// largest frame it ever drew for as long as it stayed quiet:
    /// `SHRINK_AFTER_FRAMES` frames is not two seconds idle. This runs the
    /// same shrink from a timer once no draw has finished for
    /// `SHRINK_AFTER_DURATION`, keeping twice the on-screen frame's use so the
    /// next draw of that scene does not regrow everything.
    ///
    /// It runs as a foreground task, so no draw is in flight. It touches the
    /// retired frame's storage, the cleared layout tree and arena chunks
    /// nothing points into, and of the rendered frame, which dispatch and
    /// presentation still read, only the room past what it holds: the
    /// retired frame becomes the one drawn into next, and the rendered one
    /// the draw after, so both would otherwise keep the heaviest frame's
    /// capacity through the quiet period. Rather than re-arming on every
    /// draw, the timer checks how long ago the last draw finished and, if a
    /// draw landed since it was armed, waits out the remainder; an animating
    /// window costs one timer per quiet period instead of one per frame. It
    /// never draws: reclaiming is not a reason to redraw.
    fn reclaim_idle_capacity(&mut self, cx: &mut App) {
        self.idle_capacity_reclaim = None;
        let now = cx.background_executor().now();
        let quiet_for = now.saturating_duration_since(self.last_draw_at);
        if quiet_for < SHRINK_AFTER_DURATION {
            self.schedule_idle_capacity_reclaim(SHRINK_AFTER_DURATION - quiet_for, cx);
            return;
        }
        if !self.invalidator.not_drawing() {
            self.schedule_idle_capacity_reclaim(SHRINK_AFTER_DURATION, cx);
            return;
        }
        // Reuse the one quiet-period wake. Only images absent from the
        // rendered frame are candidates. Never advance the shared atlas clock.
        static IDLE_BUDGET: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        if let Some(bytes) = *IDLE_BUDGET.get_or_init(|| {
            std::env::var("GPUI_IDLE_IMAGE_MIB").ok()?.parse::<usize>().ok()?.checked_mul(1024 * 1024)
        }) {
            self.image_atlas_cache.trim_inactive(self.sprite_atlas.as_ref(), bytes);
        }
        self.next_frame.shrink_idle(Some(&self.rendered_frame));
        self.rendered_frame.shrink_idle(None);
        if let Some(layout_engine) = self.layout_engine.as_mut()
            && layout_engine.reclaim_idle_capacity()
        {
            // The retained views' records name nodes of the tree just
            // replaced; drawn again from them, a view would hand its parent
            // a node that is gone.
            self.rendered_frame.retained_views.forget_layouts();
        }
        cx.element_arena.borrow_mut().release_idle_chunks(now);
        self.idle_capacity_reclaimed = true;
    }

    /// Whether the window has freed the per-frame capacity of its current
    /// quiet period: false from each draw until no draw has finished for
    /// `SHRINK_AFTER_DURATION` and the idle reclaim ran. A
    /// reading of what an idle window holds is taken once this is true, as
    /// before it the window still holds the capacity of its busiest frames.
    pub fn has_reclaimed_idle_capacity(&self) -> bool {
        self.idle_capacity_reclaimed
    }

    fn invalidate_entities(&mut self, cx: &App) {
        let mut views = self.invalidator.take_views();
        if cx.view_retention() {
            self.begin_retained_views_frame(&views);
            self.view_retention.shrinking_moves = cx.records_list_rows();
        }
        for entity in views.drain() {
            self.mark_view_dirty(entity);
        }
        self.invalidator.replace_views(views);
    }

    /// Drain this window's bounded journal when GPUI_PRESENT_TRACE=1.
    pub fn take_present_trace(&self) -> Vec<String> {
        self.present_trace.as_ref().map_or_else(Vec::new, crate::PresentTrace::drain)
    }

    fn begin_present_trace(&mut self, reason: impl FnOnce() -> String) -> Option<crate::PresentTrace> {
        let trace = self.present_trace.as_mut()?.next();
        trace.record(format_args!("{} visibility={:?}", reason(), self.visibility));
        Some(trace)
    }

    #[cfg(any(feature = "bench-support", all(test, feature = "profiler")))]
    fn present(&mut self) {
        let trace = self.begin_present_trace(|| "explicit flush".into());
        self.present_traced(trace);
    }

    #[profiling::function]
    fn present_traced(&mut self, trace: Option<crate::PresentTrace>) {
        #[cfg(feature = "profiler")]
        let _foreground_turn = profiler::journal::foreground_turn();
        #[cfg(feature = "profiler")]
        let present_start = Instant::now();
        let atlas_frame_before_draw = self.sprite_atlas.frame_index();
        self.rendered_frame.scene.advance_time_animations();
        // A transition that has landed stops asking for frames here, since
        // nothing draws the scene again to say so.
        self.scene_transitioning
            .set(self.rendered_frame.scene.transition_interval());
        self.scene_animates
            .set(self.rendered_frame.scene.has_looping_animations());
        self.scene_moves
            .set((self.rendered_frame.scene.has_motion_animations(), self.rendered_frame.scene.animation_frame_interval().unwrap_or_default()));
        let previous_present_at = self.last_present_at.replace(Some(Instant::now()));
        if let Some(trace) = &trace {
            self.rendered_frame.scene.trace_animation_owners(trace);
        }
        self.rendered_frame.scene.present_trace = trace;
        let report = self.platform_window.present(&self.rendered_frame.scene);
        if let Some(trace) = self.rendered_frame.scene.present_trace.take() {
            trace.record(format_args!("scene={} {report:?}", self.rendered_frame.scene.content_id()));
        }
        // A draw that bailed before rendering (no drawable, a render error)
        // marked nothing, so the scene's tiles are no newer than they were.
        // The atlas frame decides this rather than the outcome: a present
        // that rendered part of the scene before reporting a failure still
        // marked those tiles in use.
        let atlas_frame_after_draw = self.sprite_atlas.frame_index();
        if atlas_frame_after_draw > atlas_frame_before_draw {
            self.atlas_frame_at_last_present = atlas_frame_after_draw;
        }
        if report.outcome == PresentOutcome::Deferred {
            // Nothing reached the screen, so the frame stays owed, even when
            // this present was asked for without a new draw (a required
            // presentation, a time animation's tick): `needs_present` makes
            // the frame loop re-arm and the next request present again
            // (without drawing, unless the window was invalidated meanwhile),
            // and the time-animation cadence still measures from the last
            // present that landed.
            self.needs_present.set(true);
            self.last_present_at.set(previous_present_at);
            #[cfg(feature = "profiler")]
            self.window_profiler
                .record_deferred_present(present_start, Instant::now(), report);
            return;
        }
        self.retired_tile_redraw_deferred = false;
        #[cfg(feature = "profiler")]
        self.window_profiler.record_present(
            present_start,
            self.window_profiler.now(),
            self.active.get(),
            !self.next_frame_callbacks.borrow().is_empty() || self.scene_animates.get() || self.scene_transitioning.get().is_some(),
            self.scene_animates.get() || self.scene_transitioning.get().is_some(),
            report,
        );
        self.needs_present.set(false);
        profiling::finish_frame!();
    }

    /// Has the window draw with `atlas` from now on, as if it last presented
    /// at the atlas's current frame.
    #[cfg(test)]
    pub(crate) fn replace_sprite_atlas(&mut self, atlas: Rc<dyn PlatformAtlas>) {
        self.atlas_frame_at_last_present = atlas.frame_index();
        self.glyph_raster_cache.start_draw(None);
        self.glyph_cache.clear();
        self.line_glyph_cache.forget_previous();
        self.sprite_atlas = atlas;
    }

    /// What [`Self::present`] records once the platform has drawn the
    /// rendered scene, marking its tiles in the atlas.
    #[cfg(test)]
    pub(crate) fn note_rendered_scene_presented(&mut self) {
        self.atlas_frame_at_last_present = self.sprite_atlas.frame_index();
    }

    /// Whether the retained scene was last presented so long ago, in sprite-atlas
    /// frames, that glyph or SVG tiles it references may since have been retired
    /// by [`PlatformAtlas::retire_unused`]. The atlas can be shared by several
    /// windows, so another window's frames age this one's scene too.
    fn rendered_scene_may_reference_retired_tiles(&self) -> bool {
        self.sprite_atlas
            .frame_index()
            .saturating_sub(self.atlas_frame_at_last_present)
            >= crate::ATLAS_TILE_MAX_IDLE_FRAMES
    }

    /// Presents the most recently drawn frame if it hasn't been presented yet.
    ///
    /// Benchmarks built on `TestAppContext` drive drawing synchronously rather
    /// than through a platform frame-request loop, so they call this after
    /// each measured update to submit the frame like production presentation
    /// would.
    #[cfg(any(feature = "bench-support", all(test, feature = "profiler")))]
    pub fn present_if_needed(&mut self) {
        if self.needs_present.get() {
            self.present();
        }
    }

    /// Returns a snapshot of the current input-latency histograms.
    #[cfg(feature = "profiler")]
    pub fn input_latency_snapshot(&self) -> profiler::InputLatencySnapshot {
        self.window_profiler.input_latency_snapshot()
    }

    /// Returns a snapshot of the current frame-duration histograms.
    #[cfg(feature = "profiler")]
    pub fn frame_duration_snapshot(&self) -> profiler::FrameDurationSnapshot {
        self.window_profiler.frame_duration_snapshot()
    }

    /// Returns the current mode of the debug frame overlay.
    #[cfg(feature = "profiler")]
    pub fn debug_frame_overlay_mode(&self) -> DebugFrameOverlayMode {
        self.debug_frame_overlay.mode()
    }

    /// Sets the mode of the debug frame overlay and schedules a redraw.
    #[cfg(feature = "profiler")]
    pub fn set_debug_frame_overlay_mode(&mut self, mode: DebugFrameOverlayMode) {
        self.debug_frame_overlay.set_mode(mode);
        self.refresh();
    }

    /// Advances the debug frame overlay through its hidden, frame-time-only,
    /// and detailed modes.
    #[cfg(feature = "profiler")]
    pub fn cycle_debug_frame_overlay_mode(&mut self) {
        self.set_debug_frame_overlay_mode(self.debug_frame_overlay.mode().next());
    }

    /// Clears the debug frame overlay's frame-time statistics, except for the
    /// total frame count, and schedules a redraw.
    #[cfg(feature = "profiler")]
    pub fn reset_debug_frame_overlay_stats(&mut self) {
        self.debug_frame_overlay.reset_stats();
        self.refresh();
    }

    fn draw_roots(&mut self, cx: &mut App) {
        self.invalidator.set_phase(DrawPhase::Prepaint);
        self.tooltip_bounds.take();

        self.a11y.nodes.log.new_frame();
        self.a11y.sync_active_flag();
        if self.a11y.is_active() {
            self.a11y.begin_frame();
        }

        let _inspector_width: Pixels = rems(30.0).to_pixels(self.rem_size());
        let root_size = {
            #[cfg(any(feature = "inspector", debug_assertions))]
            {
                if self.inspector.is_some() {
                    let mut size = self.viewport_size;
                    size.width = (size.width - _inspector_width).max(px(0.0));
                    size
                } else {
                    self.viewport_size
                }
            }
            #[cfg(not(any(feature = "inspector", debug_assertions)))]
            {
                self.viewport_size
            }
        };

        // Layout all root elements. Like the root element on the web, which
        // stretches to fill the viewport unless explicitly sized, window roots
        // fill the window when their size is `auto`.
        let scale_factor = self.scale_factor();
        let build_started_at = self.frame_work.clock();
        #[cfg(feature = "profiler")]
        let request_layout_start = self.window_profiler.now();
        let mut root_element = self.root.as_ref().unwrap().clone().into_any_element();
        #[cfg(feature = "profiler")]
        self.mark_draw_phase(draw_profile::DrawClockPhase::RequestLayout);
        let root_layout_id = root_element.request_layout(self, cx);
        #[cfg(feature = "profiler")]
        self.mark_draw_phase(draw_profile::DrawClockPhase::Prepaint);
        frame_work::add_elapsed(&mut self.frame_work.stats.build_time, build_started_at);
        let prepaint_started_at = self.frame_work.clock();
        #[cfg(feature = "profiler")]
        let prepaint_start = Instant::now();
        self.layout_engine
            .as_mut()
            .unwrap()
            .stretch_auto_size_to_fill(root_layout_id, root_size, scale_factor);
        root_element.prepaint_as_root(Point::default(), root_size.into(), self, cx);

        #[cfg(any(feature = "inspector", debug_assertions))]
        let inspector_element = self.prepaint_inspector(_inspector_width, cx);

        let native_start = self.next_frame.native_view_hitboxes.len();
        self.prepaint_deferred_draws(cx);
        let deferred_native_views = native_start..self.next_frame.native_view_hitboxes.len();
        let prepainted_count = self.next_frame.deferred_draws.len();

        let mut prompt_element = None;
        let mut active_drag_element = None;
        let mut tooltip_element = None;
        if let Some(prompt) = self.prompt.take() {
            let mut element = prompt.view.any_view().into_any_element();
            let prompt_layout_id = element.request_layout(self, cx);
            self.layout_engine
                .as_mut()
                .unwrap()
                .stretch_auto_size_to_fill(prompt_layout_id, root_size, scale_factor);
            element.prepaint_as_root(Point::default(), root_size.into(), self, cx);
            prompt_element = Some(element);
            self.prompt = Some(prompt);
        } else if let Some(element) = cx.prepaint_drag_preview(self) {
            active_drag_element = Some(element);
        } else {
            tooltip_element = self.prepaint_tooltip(cx);
        }

        let order = self.deferred_draw_traversal_order();
        self.next_frame
            .prepare_hitboxes(&order, prepainted_count, deferred_native_views);
        self.mouse_hit_test = self.next_frame.hit_test(self.mouse_position);
        frame_work::add_elapsed(&mut self.frame_work.stats.prepaint_time, prepaint_started_at);

        // Now actually paint the elements.
        #[cfg(feature = "profiler")]
        self.mark_draw_phase(draw_profile::DrawClockPhase::Paint);
        let paint_started_at = self.frame_work.clock();
        #[cfg(feature = "profiler")]
        let paint_start = Instant::now();
        self.invalidator.set_phase(DrawPhase::Paint);
        root_element.paint(self, cx);

        #[cfg(any(feature = "inspector", debug_assertions))]
        self.paint_inspector(inspector_element, cx);

        self.paint_deferred_draws(order, cx);

        if let Some(mut prompt_element) = prompt_element {
            prompt_element.paint(self, cx);
        } else if let Some(mut drag_element) = active_drag_element {
            drag_element.paint(self, cx);
        } else if let Some(mut tooltip_element) = tooltip_element {
            tooltip_element.paint(self, cx);
        }

        #[cfg(any(feature = "inspector", debug_assertions))]
        self.paint_inspector_hitbox(cx);
        frame_work::add_elapsed(&mut self.frame_work.stats.paint_time, paint_started_at);

        #[cfg(feature = "profiler")]
        self.mark_draw_phase(draw_profile::DrawClockPhase::Finish);

        #[cfg(feature = "profiler")]
        self.window_profiler
            .record_draw_phases(profiler::DrawPhases {
                request_layout: prepaint_start.duration_since(request_layout_start),
                prepaint: paint_start.duration_since(prepaint_start),
                paint: self.window_profiler.now().duration_since(paint_start),
            });

        // a11y may have been activated/deactivated halfway through the frame
        let a11y_active_start_of_frame = self.a11y.is_active();
        self.a11y.sync_active_flag();
        let a11y_active_end_of_frame = self.a11y.is_active();

        let should_send_a11y_update = a11y_active_start_of_frame && a11y_active_end_of_frame;

        if a11y_active_start_of_frame {
            // Harvest frame metadata for the debug dump while the live window
            // and frame are still in scope.
            let frame_info = crate::window::a11y::debug::FrameDebugInfo {
                viewport_size: self.viewport_size,
                scale_factor: self.scale_factor,
                tab_stop_count: self.next_frame.tab_stops.tab_stop_count(),
            };
            // clear the builder state regardless
            let tree_update = self.a11y.end_frame(frame_info);

            if should_send_a11y_update {
                log::debug!(
                    "Sending a11y tree update: {} nodes",
                    tree_update.nodes.len()
                );
                self.platform_window.a11y_tree_update(tree_update);
            }
        }
    }

    fn prepaint_tooltip(&mut self, cx: &mut App) -> Option<AnyElement> {
        // Use indexing instead of iteration to avoid borrowing self for the duration of the loop.
        for tooltip_request_index in (0..self.next_frame.tooltip_requests.len()).rev() {
            let Some(Some(tooltip_request)) = self
                .next_frame
                .tooltip_requests
                .get(tooltip_request_index)
                .cloned()
            else {
                log::error!("Unexpectedly absent TooltipRequest");
                continue;
            };
            let mut element = tooltip_request.tooltip.view.clone().into_any_element();
            let mouse_position = tooltip_request.tooltip.mouse_position;
            let tooltip_size = element.layout_as_root(AvailableSpace::min_size(), self, cx);

            let mut tooltip_bounds =
                Bounds::new(mouse_position + point(px(1.), px(1.)), tooltip_size);
            let window_bounds = Bounds {
                origin: Point::default(),
                size: self.viewport_size(),
            };

            if tooltip_bounds.right() > window_bounds.right() {
                let new_x = mouse_position.x - tooltip_bounds.size.width - px(1.);
                if new_x >= Pixels::ZERO {
                    tooltip_bounds.origin.x = new_x;
                } else {
                    tooltip_bounds.origin.x = cmp::max(
                        Pixels::ZERO,
                        tooltip_bounds.origin.x - tooltip_bounds.right() - window_bounds.right(),
                    );
                }
            }

            if tooltip_bounds.bottom() > window_bounds.bottom() {
                let new_y = mouse_position.y - tooltip_bounds.size.height - px(1.);
                if new_y >= Pixels::ZERO {
                    tooltip_bounds.origin.y = new_y;
                } else {
                    tooltip_bounds.origin.y = cmp::max(
                        Pixels::ZERO,
                        tooltip_bounds.origin.y - tooltip_bounds.bottom() - window_bounds.bottom(),
                    );
                }
            }

            // It's possible for an element to have an active tooltip while not being painted (e.g.
            // via the `visible_on_hover` method). Since mouse listeners are not active in this
            // case, instead update the tooltip's visibility here.
            let is_visible =
                (tooltip_request.tooltip.check_visible_and_update)(tooltip_bounds, self, cx);
            if !is_visible {
                continue;
            }

            self.with_absolute_element_offset(tooltip_bounds.origin, |window| {
                element.prepaint(window, cx)
            });

            self.tooltip_bounds = Some(TooltipBounds {
                id: tooltip_request.id,
                bounds: tooltip_bounds,
            });
            return Some(element);
        }
        None
    }

    fn prepaint_deferred_draws(&mut self, cx: &mut App) {
        assert_eq!(self.element_id_stack.len(), 0);

        // Process deferred draws in multiple rounds to support nesting.
        // Each round processes all current deferred draws, which may push new ones.
        //
        // The draws are processed in place rather than being moved out of
        // `next_frame.deferred_draws`: `prepaint_index` snapshots that vector's
        // length, so any prepaint range recorded during a round (view caches,
        // nested deferred draws) must index the same vector `reuse_prepaint`
        // slices on the next frame. Moving the draws out and re-appending them
        // shifts the indices of nested draws, causing reused subtrees to graft
        // the wrong deferred draws and panic in the dispatch tree.
        let deferred_hitboxes_start = self.next_frame.hitboxes.len();
        let mut round_start = 0;
        let mut depth = 0;
        loop {
            let round_end = self.next_frame.deferred_draws.len();
            if round_start == round_end {
                break;
            }
            // Limit maximum nesting depth to prevent infinite loops.
            assert!(depth < 10, "Exceeded maximum (10) deferred depth");
            depth += 1;

            // Sort this round the way `paint_deferred_draws` will paint, so
            // hitboxes are registered in draw order.
            let mut traversal_order = (round_start..round_end).collect::<SmallVec<[usize; 8]>>();
            traversal_order.sort_by_key(|ix| {
                let deferred_draw = &self.next_frame.deferred_draws[*ix];
                deferred_draw.priority
            });

            for deferred_draw_ix in traversal_order {
                let (
                    element,
                    parent_node,
                    current_view,
                    rem_size,
                    absolute_offset,
                    prepaint_range,
                    enclosing_views,
                    rounded_clip,
                    content_mask,
                ) = {
                    let deferred_draw = &mut self.next_frame.deferred_draws[deferred_draw_ix];
                    self.element_id_stack
                        .clone_from(&deferred_draw.element_id_stack);
                    self.text_style_stack
                        .clone_from(&deferred_draw.text_style_stack);
                    (
                        deferred_draw.element.take(),
                        deferred_draw.parent_node,
                        deferred_draw.current_view,
                        deferred_draw.rem_size,
                        deferred_draw.absolute_offset,
                        deferred_draw.prepaint_range.clone(),
                        deferred_draw.enclosing_views.clone(),
                        deferred_draw.rounded_clip.clone(),
                        deferred_draw.content_mask,
                    )
                };
                self.next_frame.dispatch_tree.set_active_node(parent_node);

                let previous_rounded_clip = self.rounded_clip.clone();
                let previous_gpu_clip = self.next_frame.scene.current_rounded_clip;
                self.install_rounded_clip(rounded_clip);
                let prepaint_start = self.prepaint_index();
                let records_start = self.retained_records_len();
                let retained_records = if let Some(mut element) = element {
                    let recording = self.begin_deferred_view(&enclosing_views, cx);
                    let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                        self.with_rendered_view(current_view, |window| {
                            window.with_rem_size(Some(rem_size), |window| {
                                window.with_absolute_element_offset(absolute_offset, |window| {
                                    window.with_content_mask(content_mask, |window| {
                                        element.prepaint(window, cx);
                                    });
                                });
                            });
                        });
                    });
                    let records = records_start..self.retained_records_len();
                    let one_view = self.drew_one_view_prepaint(&records, &prepaint_start);
                    self.finish_deferred_view(recording, one_view.then_some(records.start), false, cx);
                    let deferred_draw = &mut self.next_frame.deferred_draws[deferred_draw_ix];
                    deferred_draw.accessed_entities = accessed_entities;
                    deferred_draw.element = Some(element);
                    deferred_draw.one_view = one_view;
                    records
                } else {
                    let (records, one_view) = {
                        let deferred_draw = &self.next_frame.deferred_draws[deferred_draw_ix];
                        (deferred_draw.retained_records.clone(), deferred_draw.one_view)
                    };
                    let rebuilt = if one_view {
                        let (rebuilt, accessed_entities) = cx.detect_accessed_entities(|cx| {
                            self.with_rendered_view(current_view, |window| {
                                window.rebuild_deferred_view(
                                    &records,
                                    &prepaint_range,
                                    &enclosing_views,
                                    cx,
                                )
                            })
                        });
                        rebuilt.map(|rebuilt| (rebuilt, accessed_entities))
                    } else {
                        None
                    };
                    if let Some((rebuilt, accessed_entities)) = rebuilt {
                        let deferred_draw = &mut self.next_frame.deferred_draws[deferred_draw_ix];
                        deferred_draw.rebuilt = Some(rebuilt);
                        deferred_draw.accessed_entities = accessed_entities;
                        records_start..self.retained_records_len()
                    } else {
                        cx.entities.extend_accessed(
                            self.next_frame.deferred_draws[deferred_draw_ix]
                                .accessed_entities
                                .iter()
                                .copied(),
                        );
                        self.reuse_prepaint(prepaint_range.clone());
                        self.copy_deferred_records(records, &prepaint_range.start, &prepaint_start, cx)
                    }
                };
                self.rounded_clip = previous_rounded_clip;
                self.next_frame.scene.current_rounded_clip = previous_gpu_clip;
                let prepaint_end = self.prepaint_index();
                let deferred_draw = &mut self.next_frame.deferred_draws[deferred_draw_ix];
                deferred_draw.prepaint_range = prepaint_start..prepaint_end;
                deferred_draw.retained_records = retained_records;
            }

            self.element_id_stack.clear();
            self.text_style_stack.clear();
            round_start = round_end;
        }

        // Nested draws are prepainted a round at a time. Record their hitbox
        // ranges in paint order because cached views index the original buffer.
        if depth > 1 {
            self.next_frame.deferred_hitbox_range =
                deferred_hitboxes_start..self.next_frame.hitboxes.len();
        }
    }

    fn paint_deferred_draws(&mut self, traversal_order: SmallVec<[usize; 8]>, cx: &mut App) {
        assert_eq!(self.element_id_stack.len(), 0);

        // Paint all deferred draws in priority order.
        // Since prepaint has already processed nested deferreds, we just paint them all.
        if self.next_frame.deferred_draws.len() == 0 {
            return;
        }

        let mut deferred_draws = mem::take(&mut self.next_frame.deferred_draws);
        for deferred_draw_ix in traversal_order {
            let mut deferred_draw = &mut deferred_draws[deferred_draw_ix];
            self.element_id_stack
                .clone_from(&deferred_draw.element_id_stack);
            self.next_frame
                .dispatch_tree
                .set_active_node(deferred_draw.parent_node);

            let paint_start = self.paint_index();
            let previous_rounded_clip = self.rounded_clip.clone();
            let previous_gpu_clip = self.next_frame.scene.current_rounded_clip;
            self.install_rounded_clip(deferred_draw.rounded_clip.clone());
            let content_mask = deferred_draw.content_mask;
            if let Some(element) = deferred_draw.element.as_mut() {
                let recording = self.begin_deferred_view(&deferred_draw.enclosing_views, cx);
                let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                    self.with_rendered_view(deferred_draw.current_view, |window| {
                        window.with_content_mask(content_mask, |window| {
                            window.with_rem_size(Some(deferred_draw.rem_size), |window| {
                                element.paint(window, cx);
                            });
                        })
                    })
                });
                deferred_draw.accessed_entities.extend(accessed_entities);
                let one_view = deferred_draw.one_view
                    && self.drew_one_view_paint(&deferred_draw.retained_records, &paint_start);
                if deferred_draw.one_view && !one_view {
                    // Its prepaint left the view's reads to the view alone;
                    // its paint drew more, so the views it was deferred
                    // from take them after all.
                    self.give_deferred_reads_to_enclosing(
                        &deferred_draw.enclosing_views,
                        &deferred_draw.retained_records,
                    );
                }
                deferred_draw.one_view = one_view;
                let view = one_view.then_some(deferred_draw.retained_records.start);
                self.finish_deferred_view(recording, view, true, cx);
            } else if let Some(mut rebuilt) = deferred_draw.rebuilt.take() {
                let current_view = deferred_draw.current_view;
                let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                    self.with_rendered_view(current_view, |window| {
                        window.paint_rebuilt_deferred_view(&mut rebuilt, cx)
                    })
                });
                deferred_draw = &mut deferred_draws[deferred_draw_ix];
                deferred_draw.accessed_entities.extend(accessed_entities);
            } else {
                self.reuse_paint(deferred_draw.paint_range.clone());
                let records = deferred_draw.retained_records.clone();
                let painted_from = deferred_draw.paint_range.start.clone();
                self.paint_deferred_records(records, &painted_from, &paint_start);
                deferred_draw = &mut deferred_draws[deferred_draw_ix];
            }
            let paint_end = self.paint_index();
            deferred_draw.paint_range = paint_start..paint_end;
            self.rounded_clip = previous_rounded_clip;
            self.next_frame.scene.current_rounded_clip = previous_gpu_clip;
        }
        self.next_frame.deferred_draws = deferred_draws;
        self.element_id_stack.clear();
    }

    fn deferred_draw_traversal_order(&mut self) -> SmallVec<[usize; 8]> {
        let deferred_count = self.next_frame.deferred_draws.len();
        let mut sorted_indices = (0..deferred_count).collect::<SmallVec<[_; 8]>>();
        sorted_indices.sort_by_key(|ix| {
            let deferred_draw = &self.next_frame.deferred_draws[*ix];
            deferred_draw.priority
        });
        sorted_indices
    }

    pub(crate) fn prepaint_index(&self) -> PrepaintStateIndex {
        PrepaintStateIndex {
            hitboxes_index: self.next_frame.hitboxes.len(),
            native_view_hitboxes_index: self.next_frame.native_view_hitboxes.len(),
            tooltips_index: self.next_frame.tooltip_requests.len(),
            deferred_draws_index: self.next_frame.deferred_draws.len(),
            positioned_states_index: self.next_frame.positioned_states.len(),
            autoscroll_requests_index: self.next_frame.autoscroll_requests.len(),
            dispatch_tree_index: self.next_frame.dispatch_tree.len(),
            accessed_element_states_index: self.next_frame.accessed_element_states.len(),
            line_layout_index: self.text_system.layout_index(),
            a11y_ops_index: self.a11y.nodes.log.ops_len(),
        }
    }

    pub(crate) fn reuse_prepaint(&mut self, range: Range<PrepaintStateIndex>) {
        self.reuse_prepaint_moved(range, None);
    }

    /// Reuses `range` of the last frame's prepaint, as
    /// [`Self::reuse_prepaint`] does, `moved` as a view drawn again elsewhere
    /// is: see [`view_retention::moving`]. A range moved defers nothing.
    pub(crate) fn reuse_prepaint_moved(
        &mut self,
        range: Range<PrepaintStateIndex>,
        moved: Option<&view_retention::ViewMove>,
    ) {
        let hitboxes_start = self.next_frame.hitboxes.len();
        let hitboxes =
            &self.rendered_frame.hitboxes[range.start.hitboxes_index..range.end.hitboxes_index];
        match moved {
            Some(moved) => self
                .next_frame
                .hitboxes
                .extend(hitboxes.iter().map(|hitbox| moved.hitbox(hitbox))),
            None => self.next_frame.hitboxes.extend(hitboxes.iter().cloned()),
        }
        self.next_frame.native_view_hitboxes.extend(
            self.rendered_frame.native_view_hitboxes
                [range.start.native_view_hitboxes_index..range.end.native_view_hitboxes_index]
                .iter()
                .map(|&(id, ix)| (id, ix - range.start.hitboxes_index + hitboxes_start)),
        );
        self.next_frame.tooltip_requests.extend(
            self.rendered_frame.tooltip_requests
                [range.start.tooltips_index..range.end.tooltips_index]
                .iter_mut()
                .map(|request| request.take()),
        );
        self.next_frame.accessed_element_states.extend(
            self.rendered_frame.accessed_element_states[range.start.accessed_element_states_index
                ..range.end.accessed_element_states_index]
                .iter()
                .map(|(id, type_id)| (id.clone(), *type_id)),
        );
        self.text_system
            .reuse_layouts(range.start.line_layout_index..range.end.line_layout_index);
        // Copied so the ranges of the records copied along stay in step; a
        // view that asked to be scrolled into view is not drawn again.
        self.next_frame.autoscroll_requests.extend_from_slice(
            &self.rendered_frame.autoscroll_requests
                [range.start.autoscroll_requests_index..range.end.autoscroll_requests_index],
        );
        let moved_by = moved.map_or(Point::default(), |moved| moved.delta);
        self.next_frame.positioned_states.extend(
            self.rendered_frame.positioned_states
                [range.start.positioned_states_index..range.end.positioned_states_index]
                .iter()
                .map(|(state, _)| {
                    if moved_by != Point::default() {
                        state.translate(moved_by);
                    }
                    (state.clone(), moved_by)
                }),
        );

        let reused_subtree = self.next_frame.dispatch_tree.reuse_subtree(
            range.start.dispatch_tree_index..range.end.dispatch_tree_index,
            &mut self.rendered_frame.dispatch_tree,
            self.focus,
        );

        if reused_subtree.contains_focus() {
            self.next_frame.focus = self.focus;
        }

        let inside_notified = self.inside_notified_view();
        self.next_frame.deferred_draws.extend(
            self.rendered_frame.deferred_draws
                [range.start.deferred_draws_index..range.end.deferred_draws_index]
                .iter()
                .map(|deferred_draw| DeferredDraw {
                    current_view: deferred_draw.current_view,
                    parent_node: reused_subtree.refresh_node_id(deferred_draw.parent_node),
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
                    // Drawn from the last frame: what it read is part of the
                    // records copied along with the views it came from.
                    enclosing_views: view_retention::EnclosingViews::copied(inside_notified),
                    retained_records: deferred_draw.retained_records.clone(),
                    one_view: deferred_draw.one_view,
                    rebuilt: None,
                    accessed_entities: deferred_draw.accessed_entities.clone(),
                }),
        );
        self.replay_a11y_prepaint(
            range.start.a11y_ops_index..range.end.a11y_ops_index,
            moved_by,
        );
    }

    pub(crate) fn was_view_rendered(&self, view_id: EntityId) -> bool {
        self.rendered_frame
            .dispatch_tree
            .view_path_reversed(view_id)
            .next()
            .is_some()
    }

    pub(crate) fn invalidate_for_refresh(&mut self) {
        self.refreshing = true;
        self.invalidator.set_dirty(
            true,
            #[cfg(feature = "profiler")]
            || self.window_profiler.now(),
        );
    }

    #[inline]
    pub(crate) fn prepaint_dispatch_node<R>(
        &mut self,
        prepaint: impl FnOnce(&mut Self) -> R,
    ) -> (DispatchNodeId, R) {
        let node_id = self.next_frame.dispatch_tree.push_node();
        let result = prepaint(self);
        self.next_frame.dispatch_tree.pop_node();
        (node_id, result)
    }

    #[inline]
    pub(crate) fn paint_dispatch_node(
        &mut self,
        node_id: DispatchNodeId,
        paint: impl FnOnce(&mut Self),
    ) {
        self.next_frame.dispatch_tree.set_active_node(node_id);
        paint(self);
    }

    #[inline]
    pub(crate) fn prepaint_and_find_focus(
        &mut self,
        cx: &mut App,
        prepaint: impl FnOnce(&mut Self, &mut App),
    ) -> Option<FocusHandle> {
        let focus_assigned = self.next_frame.focus.is_some();
        prepaint(self, cx);
        if focus_assigned {
            return None;
        }
        FocusHandle::for_id(self.next_frame.focus?, &cx.focus_handles)
    }

    pub(crate) fn resolve_image_cache(
        &self,
        explicit: Option<&AnyImageCache>,
    ) -> Option<AnyImageCache> {
        explicit.or_else(|| self.image_cache_stack.last()).cloned()
    }

    pub(crate) fn paint_index(&self) -> PaintIndex {
        PaintIndex {
            scene_index: self.next_frame.scene.len(),
            window_control_hitboxes_index: self.next_frame.window_control_hitboxes.len(),
            #[cfg(any(test, feature = "test-support"))]
            debug_bounds_index: self.next_frame.debug_bounds_records.len(),
            mouse_listeners_index: self.next_frame.mouse_listeners.len(),
            input_handlers_index: self.next_frame.input_handlers.len(),
            cursor_styles_index: self.next_frame.cursor_styles.len(),
            accessed_element_states_index: self.next_frame.accessed_element_states.len(),
            tab_handle_index: self.next_frame.tab_stops.paint_index(),
            painted_positions_index: self.next_frame.painted_positions.len(),
            line_layout_index: self.text_system.layout_index(),
            a11y_actions_index: self.a11y.nodes.log.actions_len(),
            painted_images_index: self.next_frame.painted_images.len(),
        }
    }

    pub(crate) fn reuse_paint(&mut self, range: Range<PaintIndex>) {
        self.reuse_paint_inside(range, None, None);
    }

    /// Reuses `range` of the last frame's paint, as [`Self::reuse_paint`]
    /// does, rebasing its primitives from the time transition they were
    /// painted inside to the one current now (see [`Scene::replay_inside`]),
    /// and `moved` as a view drawn again elsewhere is (see
    /// [`view_retention::moving`]). Mouse listeners are copied as they are; a
    /// range moved holds no input handler.
    pub(crate) fn reuse_paint_moved(
        &mut self,
        range: Range<PaintIndex>,
        painted_inside: u32,
        replayed_inside: u32,
        moved: Option<&view_retention::ViewMove>,
    ) {
        self.reuse_paint_inside(range, Some((painted_inside, replayed_inside)), moved);
    }

    fn reuse_paint_inside(
        &mut self,
        range: Range<PaintIndex>,
        rebase: Option<(u32, u32)>,
        moved: Option<&view_retention::ViewMove>,
    ) {
        // Cached elements still exist in the frame even when their paint methods don't run.
        #[cfg(any(test, feature = "test-support"))]
        for (selector, bounds) in &self.rendered_frame.debug_bounds_records
            [range.start.debug_bounds_index..range.end.debug_bounds_index]
        {
            let bounds = match moved {
                Some(moved) => Bounds {
                    origin: bounds.origin + moved.delta,
                    size: bounds.size,
                },
                None => *bounds,
            };
            self.next_frame.record_debug_bounds(selector.clone(), bounds);
        }
        self.next_frame.cursor_styles.extend(
            self.rendered_frame.cursor_styles
                [range.start.cursor_styles_index..range.end.cursor_styles_index]
                .iter()
                .cloned(),
        );
        self.next_frame.input_handlers.extend(
            self.rendered_frame.input_handlers
                [range.start.input_handlers_index..range.end.input_handlers_index]
                .iter_mut()
                .map(|handler| handler.take()),
        );
        self.next_frame.mouse_listeners.extend(
            self.rendered_frame.mouse_listeners
                [range.start.mouse_listeners_index..range.end.mouse_listeners_index]
                .iter_mut()
                .map(|listener| listener.take()),
        );
        // Window controls (the caption, drag strips, minimize, maximize and
        // close buttons) are hit-tested against the rendered frame's list, so
        // a view reused without painting would otherwise lose them. A view
        // drawn again elsewhere keeps its hitbox ids.
        self.next_frame.window_control_hitboxes.extend_from_slice(
            &self.rendered_frame.window_control_hitboxes[range.start.window_control_hitboxes_index
                ..range.end.window_control_hitboxes_index],
        );
        self.next_frame.accessed_element_states.extend(
            self.rendered_frame.accessed_element_states[range.start.accessed_element_states_index
                ..range.end.accessed_element_states_index]
                .iter()
                .map(|(id, type_id)| (id.clone(), *type_id)),
        );
        self.next_frame.tab_stops.replay(
            &self.rendered_frame.tab_stops,
            range.start.tab_handle_index..range.end.tab_handle_index,
        );
        self.replay_a11y_paint(range.start.a11y_actions_index..range.end.a11y_actions_index);

        self.text_system
            .reuse_layouts(range.start.line_layout_index..range.end.line_layout_index);
        let moved_by = moved.map_or(Point::default(), |moved| moved.delta);
        self.next_frame.painted_positions.extend(
            self.rendered_frame.painted_positions
                [range.start.painted_positions_index..range.end.painted_positions_index]
                .iter()
                .map(|state| {
                    if moved_by != Point::default() {
                        state.translate(moved_by);
                    }
                    state.clone()
                }),
        );
        let moved = moved.map(|moved| moved.scaled(self));
        self.next_frame.scene.replay_inside(
            range.start.scene_index..range.end.scene_index,
            &self.rendered_frame.scene,
            rebase,
            moved.as_ref(),
            Some((self.rounded_clip.as_ref().map_or(0, |clip| clip.depth()), self.next_frame.scene.current_rounded_clip)),
        );
        self.next_frame.painted_images.extend_from_slice(
            &self.rendered_frame.painted_images
                [range.start.painted_images_index..range.end.painted_images_index],
        );
    }

    /// Push a text style onto the stack, and call a function with that style active.
    /// Use [`Window::text_style`] to get the current, combined text style. This method
    /// should only be called as part of element drawing.
    pub fn with_text_style<F, R>(&mut self, style: Option<TextStyleRefinement>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(style) = style {
            self.text_style_stack.push(style);
            let result = f(self);
            self.text_style_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// Updates the cursor style at the platform level. This method should only be called
    /// during the paint phase of element drawing.
    pub fn set_cursor_style(&mut self, style: CursorStyle, hitbox: &Hitbox) {
        self.invalidator.debug_assert_paint();
        self.next_frame.cursor_styles.push(CursorStyleRequest {
            hitbox_id: Some(hitbox.id),
            style,
        });
    }

    /// Updates the cursor style for the entire window at the platform level. A cursor
    /// style using this method will have precedence over any cursor style set using
    /// `set_cursor_style`. This method should only be called during the paint
    /// phase of element drawing.
    pub fn set_window_cursor_style(&mut self, style: CursorStyle) {
        self.invalidator.debug_assert_paint();
        self.next_frame.cursor_styles.push(CursorStyleRequest {
            hitbox_id: None,
            style,
        })
    }

    /// Sets a tooltip to be rendered for the upcoming frame. This method should only be called
    /// during the paint phase of element drawing.
    pub fn set_tooltip(&mut self, tooltip: AnyTooltip) -> TooltipId {
        self.invalidator.debug_assert_prepaint();
        let id = TooltipId(post_inc(&mut self.next_tooltip_id.0));
        self.next_frame
            .tooltip_requests
            .push(Some(TooltipRequest { id, tooltip }));
        id
    }

    /// Invoke the given function with the given content mask after intersecting it
    /// with the current mask. This method should only be called during element drawing.
    // This function is called in a highly recursive manner in editor
    // prepainting, make sure its inlined to reduce the stack burden
    #[inline]
    pub fn with_content_mask<R>(
        &mut self,
        mask: Option<ContentMask<Pixels>>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(mask) = mask {
            let mask = mask.intersect(&self.current_content_mask());
            self.content_mask_stack.push(mask);
            let result = f(self);
            self.content_mask_stack.pop();
            result
        } else {
            f(self)
        }
    }

    pub(crate) fn with_text_shimmer<R>(
        &mut self,
        mut shimmer: TextShimmerStyle,
        sweep: Option<TextShimmerSweep>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(sweep) = sweep
            && !text_shimmer_disabled()
        {
            let scale_factor = self.scale_factor();
            shimmer.animation =
                self.next_frame
                    .scene
                    .push_shimmer_animation(crate::scene::ShimmerAnimation {
                        band_start: sweep.band_start.0 * scale_factor,
                        travel: sweep.travel.0 * scale_factor,
                        period: sweep.period,
                        hold: sweep.hold,
                    });
        }
        self.text_shimmer_stack.push(shimmer);
        let result = f(self);
        self.text_shimmer_stack.pop();
        result
    }

    /// Fades every quad painted inside `f` with `cycle`, driven by the window
    /// rather than by drawing again: the scene sets each quad's opacity before
    /// every present, and keeps presenting while such a quad is on screen.
    /// For a looping decorative animation (a pulsing loader) that would
    /// otherwise redraw its whole window at its frame rate.
    ///
    /// The painted colors are the ones at full cycle opacity. Nested cycles do
    /// not compose; the innermost applies.
    pub fn with_opacity_cycle<R>(
        &mut self,
        cycle: OpacityCycle,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint();
        self.opacity_cycle_stack.push(cycle);
        let result = f(self);
        self.opacity_cycle_stack.pop();
        result
    }

    /// Moves every quad painted inside `f` with `cycle`, driven by the
    /// window rather than by drawing again: the scene offsets each quad from
    /// where it was painted before every present, and keeps presenting while
    /// one is on screen. For a looping decorative motion (a bouncing loader)
    /// that would otherwise redraw its whole window at its frame rate. The
    /// quads are painted at rest; nested cycles do not compose.
    pub fn with_offset_cycle<R>(&mut self, cycle: OffsetCycle, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint();
        self.offset_cycle_stack.push(cycle);
        let result = f(self);
        self.offset_cycle_stack.pop();
        result
    }

    /// Turns every SVG painted inside `f` clockwise about its centre, one
    /// full turn per `period`, driven by the window rather than by drawing
    /// again: the scene sets each one's rotation before every present, and
    /// keeps presenting while one is on screen. For a spinner that would
    /// otherwise redraw its whole window at its frame rate. The rotation
    /// applies on top of the transformation the SVG is painted with.
    pub fn with_rotation_animation<R>(
        &mut self,
        period: std::time::Duration,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint();
        self.rotation_animation_stack
            .push(crate::scene::RotationAnimation { period });
        let result = f(self);
        self.rotation_animation_stack.pop();
        result
    }

    /// Moves and fades everything painted inside `f` with `transition`,
    /// driven by the window rather than by drawing again: the scene sets each
    /// primitive's position and opacity before every present, and the window
    /// presents on every frame until the transition lands. For a short
    /// one-shot swap (a line rolling out of a slot as its successor rolls in)
    /// that would otherwise redraw its whole window for every frame of it.
    ///
    /// Paint the content at rest; the transition's offsets are relative to
    /// it, and clipping stays where it was painted. Hitboxes do not move.
    /// Paths and surfaces are not moved. A transition nested inside another
    /// composes with it: the offsets add and the opacities multiply.
    pub fn with_time_transition<R>(
        &mut self,
        transition: TimeTransition,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint();
        let parent = self.next_frame.scene.current_transition();
        let Some(id) = self.next_frame.scene.push_transition(crate::scene::SceneTransition {
            transition,
            scale_factor: self.scale_factor(),
            parent,
        }) else {
            return f(self);
        };
        let previous = self.next_frame.scene.set_current_transition(id);
        let result = f(self);
        self.next_frame.scene.set_current_transition(previous);
        result
    }

    fn current_text_effect(&self) -> SpriteEffect {
        if self.text_shimmer_stack.is_empty() || text_shimmer_disabled() {
            return SpriteEffect::default();
        }
        self.text_shimmer_stack
            .last()
            .copied()
            .map(|shimmer| shimmer.scale(self.scale_factor()))
            .unwrap_or_default()
    }

    /// Updates the global element offset relative to the current offset. This is used to implement
    /// scrolling. This method should only be called during the prepaint phase of element drawing.
    pub fn with_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();

        if offset.is_zero() {
            return f(self);
        };

        let abs_offset = self.element_offset() + offset;
        self.with_absolute_element_offset(abs_offset, f)
    }

    /// Updates the global element offset based on the given offset. This is used to implement
    /// drag handles and other manual painting of elements. This method should only be called during
    /// the prepaint phase of element drawing.
    pub fn with_absolute_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();
        self.element_offset_stack.push(offset);
        let result = f(self);
        self.element_offset_stack.pop();
        result
    }

    pub(crate) fn with_element_opacity<R>(
        &mut self,
        opacity: Option<f32>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();

        let Some(opacity) = opacity else {
            return f(self);
        };

        let previous_opacity = self.element_opacity;
        self.element_opacity = previous_opacity * opacity;
        let result = f(self);
        self.element_opacity = previous_opacity;
        result
    }

    /// Perform prepaint on child elements in a "retryable" manner, so that any side effects
    /// of prepaints can be discarded before prepainting again. This is used to support autoscroll
    /// where we need to prepaint children to detect the autoscroll bounds, then adjust the
    /// element offset and prepaint again. See [`crate::List`] for an example. This method should only be
    /// called during the prepaint phase of element drawing.
    pub fn transact<T, U>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, U>) -> Result<T, U> {
        self.invalidator.debug_assert_prepaint();
        let index = self.prepaint_index();
        let layout_transaction = self
            .layout_engine
            .as_mut()
            .map(|engine| engine.begin_transaction());
        let retained_transaction = self.begin_retained_transaction();
        let a11y_savepoint = self.a11y.savepoint();
        let result = f(self);
        if let Some(start) = layout_transaction
            && let Some(engine) = self.layout_engine.as_mut()
        {
            engine.end_transaction(start, result.is_err());
        }
        if result.is_err() {
            self.truncate_prepaint(&index);
            // The retained views recorded since point into what was truncated.
            self.roll_back_retained_transaction(retained_transaction);
            if let Some(savepoint) = a11y_savepoint {
                self.a11y.roll_back(savepoint);
            }
        }
        result
    }

    /// Forgets what was prepainted since `index`, as a rolled-back
    /// transaction does.
    pub(crate) fn truncate_prepaint(&mut self, index: &PrepaintStateIndex) {
        {
            self.next_frame.hitboxes.truncate(index.hitboxes_index);
            self.next_frame
                .native_view_hitboxes
                .truncate(index.native_view_hitboxes_index);
            self.next_frame
                .tooltip_requests
                .truncate(index.tooltips_index);
            self.next_frame
                .deferred_draws
                .truncate(index.deferred_draws_index);
            self.next_frame
                .autoscroll_requests
                .truncate(index.autoscroll_requests_index);
            // Positions moved with a view drawn again elsewhere are moved
            // back: the prepaint tried again may move it by another amount.
            for (state, moved_by) in self
                .next_frame
                .positioned_states
                .drain(index.positioned_states_index..)
            {
                if moved_by != Point::default() {
                    state.translate(-moved_by);
                }
            }
            self.next_frame
                .dispatch_tree
                .truncate(index.dispatch_tree_index);
            self.next_frame
                .accessed_element_states
                .truncate(index.accessed_element_states_index);
            self.text_system.truncate_layouts(index.line_layout_index.clone());
        }
    }

    /// When you call this method during [`Element::prepaint`], containing elements will attempt to
    /// scroll to cause the specified bounds to become visible. When they decide to autoscroll, they will call
    /// [`Element::prepaint`] again with a new set of bounds. See [`crate::List`] for an example of an element
    /// that supports this method being called on the elements it contains. This method should only be
    /// called during the prepaint phase of element drawing.
    pub fn request_autoscroll(&mut self, bounds: Bounds<Pixels>) {
        self.invalidator.debug_assert_prepaint();
        self.requested_autoscroll = Some(bounds);
        if !self.view_retention.view_stack_is_empty() {
            self.next_frame.autoscroll_requests.push(bounds);
        }
    }

    /// This method can be called from a containing element such as [`crate::List`] to support the autoscroll behavior
    /// described in [`Self::request_autoscroll`].
    pub fn take_autoscroll(&mut self) -> Option<Bounds<Pixels>> {
        self.invalidator.debug_assert_prepaint();
        self.requested_autoscroll.take()
    }

    /// Asynchronously load an asset, if the asset hasn't finished loading this will return None.
    /// Your view will be re-drawn once the asset has finished loading.
    ///
    /// Note that the multiple calls to this method will only result in one `Asset::load` call at a
    /// time.
    pub fn use_asset<A: Asset>(&mut self, source: &A::Source, cx: &mut App) -> Option<A::Output> {
        cx.asset_entry::<A>(source).use_by(self.current_view())
    }

    /// Asynchronously load an asset, if the asset hasn't finished loading or doesn't exist this will return None.
    /// Your view will not be re-drawn once the asset has finished loading.
    ///
    /// Note that the multiple calls to this method will only result in one `Asset::load` call at a
    /// time.
    pub fn get_asset<A: Asset>(&mut self, source: &A::Source, cx: &mut App) -> Option<A::Output> {
        cx.fetch_asset::<A>(source)
    }
    /// Obtain the current element offset. This method should only be called during the
    /// prepaint phase of element drawing.
    pub fn element_offset(&self) -> Point<Pixels> {
        self.invalidator.debug_assert_prepaint();
        self.element_offset_stack
            .last()
            .copied()
            .unwrap_or_default()
    }

    /// Obtain the current element opacity. This method should only be called during the
    /// prepaint phase of element drawing.
    #[inline]
    pub(crate) fn element_opacity(&self) -> f32 {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.element_opacity
    }

    /// Obtain the current content mask. This method should only be called during element drawing.
    ///
    /// With view retention on, a view whose elements read it as they
    /// prepaint (to lay out only what shows, say) is taken to draw by it: it
    /// is not drawn again moved while part of it is out of view.
    pub fn content_mask(&self) -> ContentMask<Pixels> {
        if !self.view_retention.view_stack_is_empty() && !self.invalidator.is_painting() {
            let reads = &self.view_retention.mask_reads;
            reads.set(reads.get() + 1);
        }
        self.current_content_mask()
    }

    /// The current content mask, as [`Self::content_mask`] answers, without
    /// noting the read: for the window's own bookkeeping and culling.
    pub(crate) fn current_content_mask(&self) -> ContentMask<Pixels> {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.content_mask_stack
            .last()
            .cloned()
            .unwrap_or_else(|| ContentMask {
                bounds: Bounds {
                    origin: Point::default(),
                    size: self.viewport_size,
                },
            })
    }

    /// Provide elements in the called function with a new namespace in which their identifiers must be unique.
    /// This can be used within a custom element to distinguish multiple sets of child elements.
    pub fn with_element_namespace<R>(
        &mut self,
        element_id: impl Into<ElementId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    /// Use a piece of state that exists as long this element is being rendered in consecutive frames.
    pub fn use_keyed_state<S: 'static>(
        &mut self,
        key: impl Into<ElementId>,
        cx: &mut App,
        init: impl FnOnce(&mut Self, &mut Context<S>) -> S,
    ) -> Entity<S> {
        let current_view = self.current_view();
        self.with_global_id(key.into(), |global_id, window| {
            window.with_element_state(global_id, |state: Option<Entity<S>>, window| {
                if let Some(state) = state {
                    (state.clone(), state)
                } else {
                    let new_state = cx.new(|cx| init(window, cx));
                    Self::observe_keyed_state(&new_state, current_view, cx);
                    (new_state.clone(), new_state)
                }
            })
        })
    }

    /// Use a piece of state that exists as long this element is being rendered in consecutive frames, without needing to specify a key
    ///
    /// NOTE: This method uses the location of the caller to generate an ID for this state.
    ///       If this is not sufficient to identify your state (e.g. you're rendering a list item),
    ///       you can provide a custom ElementID using the `use_keyed_state` method.
    #[track_caller]
    pub fn use_state<S: 'static>(
        &mut self,
        cx: &mut App,
        init: impl FnOnce(&mut Self, &mut Context<S>) -> S,
    ) -> Entity<S> {
        self.use_keyed_state(
            ElementId::CodeLocation(*core::panic::Location::caller()),
            cx,
            init,
        )
    }

    /// Updates or initializes state for an element with the given id that lives across multiple
    /// frames. If an element with this ID existed in the rendered frame, its state will be passed
    /// to the given closure. The state returned by the closure will be stored so it can be referenced
    /// when drawing the next frame. This method should only be called as part of element drawing.
    #[inline(always)]
    pub fn with_element_state<S, R>(
        &mut self,
        global_id: &GlobalElementId,
        f: impl FnOnce(Option<S>, &mut Self) -> (R, S),
    ) -> R
    where
        S: 'static,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        let (key, state) = self.take_element_state(global_id, TypeId::of::<S>());

        if let Some(any) = state {
            let ElementStateBox {
                inner,
                #[cfg(debug_assertions)]
                type_name,
            } = any;
            // Using the extra inner option to avoid needing to reallocate a new box.
            let mut state_box = inner
                .downcast::<Option<S>>()
                .map_err(|_| {
                    #[cfg(debug_assertions)]
                    {
                        anyhow::anyhow!(
                            "invalid element state type for id, requested {:?}, actual: {:?}",
                            std::any::type_name::<S>(),
                            type_name
                        )
                    }

                    #[cfg(not(debug_assertions))]
                    {
                        anyhow::anyhow!(
                            "invalid element state type for id, requested {:?}",
                            std::any::type_name::<S>(),
                        )
                    }
                })
                .unwrap();

            let state = state_box.take().expect(
                "reentrant call to with_element_state for the same state type and element id",
            );
            let (result, state) = f(Some(state), self);
            state_box.replace(state);
            self.insert_element_state(
                key,
                ElementStateBox {
                    inner: state_box,
                    #[cfg(debug_assertions)]
                    type_name,
                },
            );
            result
        } else {
            let (result, state) = f(None, self);
            self.insert_element_state(
                key,
                ElementStateBox {
                    inner: Box::new(Some(state)),
                    #[cfg(debug_assertions)]
                    type_name: std::any::type_name::<S>(),
                },
            );
            result
        }
    }

    /// A variant of `with_element_state` that allows the element's id to be optional. This is a convenience
    /// method for elements where the element id may or may not be assigned. Prefer using `with_element_state`
    /// when the element is guaranteed to have an id.
    ///
    /// The first option means 'no ID provided'
    /// The second option means 'not yet initialized'
    pub fn with_optional_element_state<S, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        f: impl FnOnce(Option<Option<S>>, &mut Self) -> (R, Option<S>),
    ) -> R
    where
        S: 'static,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        if let Some(global_id) = global_id {
            self.with_element_state(global_id, |state, cx| {
                let (result, state) = f(Some(state), cx);
                let state =
                    state.expect("you must return some state when you pass some element id");
                (result, state)
            })
        } else {
            let (result, state) = f(None, self);
            debug_assert!(
                state.is_none(),
                "you must not return an element state when passing None for the global id"
            );
            result
        }
    }

    /// Registers the container before painting its children, inside the optional group,
    /// so advancing from the container enters its group rather than a sibling group.
    pub(crate) fn with_element_tab_group<R>(
        &mut self,
        index: Option<isize>,
        focus_handle: Option<FocusHandle>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_tab_group(index, |window| {
            if let Some(focus_handle) = focus_handle {
                window.next_frame.tab_stops.insert(focus_handle);
            }
            f(window)
        })
    }

    /// Executes the given closure within the context of a tab group.
    #[inline]
    pub fn with_tab_group<R>(&mut self, index: Option<isize>, f: impl FnOnce(&mut Self) -> R) -> R {
        if let Some(index) = index {
            self.next_frame.tab_stops.begin_group(index);
            let result = f(self);
            self.next_frame.tab_stops.end_group();
            result
        } else {
            f(self)
        }
    }

    /// Defers the drawing of the given element, scheduling it to be painted on top of the currently-drawn tree
    /// at a later time. The `priority` parameter determines the drawing order relative to other deferred elements,
    /// with higher values being drawn on top.
    ///
    /// When `content_mask` is provided, the deferred element will be clipped to that region during
    /// both prepaint and paint. When `None`, no additional clipping is applied.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn defer_draw(
        &mut self,
        element: AnyElement,
        absolute_offset: Point<Pixels>,
        priority: usize,
        content_mask: Option<ContentMask<Pixels>>,
    ) {
        self.invalidator.debug_assert_prepaint();
        let parent_node = self.next_frame.dispatch_tree.active_node_id().unwrap();
        self.next_frame.deferred_draws.push(DeferredDraw {
            current_view: self.current_view(),
            parent_node,
            element_id_stack: self.element_id_stack.clone(),
            text_style_stack: self.text_style_stack.clone(),
            content_mask,
            rounded_clip: content_mask.and(self.rounded_clip.clone()),
            rem_size: self.rem_size(),
            priority,
            element: Some(element),
            absolute_offset,
            prepaint_range: PrepaintStateIndex::default()..PrepaintStateIndex::default(),
            paint_range: PaintIndex::default()..PaintIndex::default(),
            enclosing_views: self.enclosing_views(),
            retained_records: 0..0,
            one_view: false,
            rebuilt: None,
            accessed_entities: FxHashSet::default(),
        });
    }

    /// Creates a new painting layer for the specified bounds. A "layer" is a batch
    /// of geometry that are non-overlapping and have the same draw order. This is typically used
    /// for performance reasons.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_layer<R>(&mut self, bounds: Bounds<Pixels>, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint();

        let content_mask = self.current_content_mask();
        let clipped_bounds = bounds.intersect(&content_mask.bounds);
        if !clipped_bounds.is_empty() {
            let scale_factor = self.scale_factor();
            let covered = self.cover_bounds(clipped_bounds);
            // The mask as primitives keep theirs, so that a move tells the
            // mask around what moved from the masks inside it alike.
            let mask = self.snapped_content_mask().bounds;
            self.next_frame
                .scene
                .push_clipped_layer(covered, bounds.scale(scale_factor), mask);
        }

        let result = f(self);

        if !clipped_bounds.is_empty() {
            self.next_frame.scene.pop_layer();
        }

        result
    }

    /// Paints a frosted backdrop: what was drawn beneath `bounds` before this
    /// call is blurred by `blur_radius`, its saturation scaled by
    /// `saturation`, and painted back inside the rounded rect; whatever is
    /// painted after it composites on top. The current element opacity fades
    /// the effect in and out. Renderers without support draw nothing, so keep
    /// a translucent fill over it.
    ///
    /// Call it first inside a [`Self::paint_layer`] that also paints the
    /// frosted surface's content. A layer gives everything in it one draw
    /// order, which is what keeps the content above the blur; outside one,
    /// content that overlaps nothing beneath it can be ordered before the
    /// blur and be blurred away.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_backdrop_blur(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        blur_radius: Pixels,
        saturation: f32,
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        self.next_frame.scene.insert_backdrop_blur(BackdropBlur {
            order: 0,
            blur_radius: blur_radius.scale(scale_factor),
            saturation,
            opacity: self.element_opacity(),
            bounds: self.cover_bounds(bounds),
            content_mask: self.snapped_content_mask(),
            corner_radii: corner_radii.scale(scale_factor),
        });
    }

    /// Paint the drop (non-inset) shadows from `shadows` into the scene at the current
    /// z-index. Inset shadows are skipped; paint those with [`Self::paint_inset_shadows`]
    /// after the element's background so they layer on top of the fill.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_drop_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        let element_bounds = self.cover_bounds(bounds);
        let element_corner_radii = corner_radii.scale(scale_factor);
        for shadow in shadows {
            if shadow.inset {
                continue;
            }
            let shadow_bounds = (bounds + shadow.offset).dilate(shadow.spread_radius);
            self.next_frame.scene.insert_primitive(Shadow {
                rounded_clip: 0,
                clip_padding: 0,
                order: 0,
                blur_radius: shadow.blur_radius.scale(scale_factor),
                bounds: self.cover_bounds(shadow_bounds),
                content_mask,
                corner_radii: corner_radii.scale(scale_factor),
                color: shadow.color.opacity(opacity),
                element_bounds,
                element_corner_radii,
                inset: 0,
                pad: 0,
            });
        }
    }

    /// Paint the inset shadows from `shadows` into the scene at the current z-index. Should
    /// be called after the element's background so the shadow layers on top of the fill.
    /// Drop shadows are skipped; paint those with [`Self::paint_drop_shadows`] before the background.
    pub fn paint_inset_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        let element_bounds = self.cover_bounds(bounds);
        let element_corner_radii = corner_radii.scale(scale_factor);
        for shadow in shadows {
            if !shadow.inset {
                continue;
            }
            let hole = (bounds + shadow.offset).dilate(-shadow.spread_radius);
            // Clamp at zero so a large spread can't produce negative radii, which would
            // break the SDF in the shader.
            let zero = Pixels::ZERO;
            let hole_corner_radii = Corners {
                top_left: (corner_radii.top_left - shadow.spread_radius).max(zero),
                top_right: (corner_radii.top_right - shadow.spread_radius).max(zero),
                bottom_right: (corner_radii.bottom_right - shadow.spread_radius).max(zero),
                bottom_left: (corner_radii.bottom_left - shadow.spread_radius).max(zero),
            };
            self.next_frame.scene.insert_primitive(Shadow {
                rounded_clip: 0,
                clip_padding: 0,
                order: 0,
                blur_radius: shadow.blur_radius.scale(scale_factor),
                bounds: self.cover_bounds(hole),
                content_mask,
                corner_radii: hole_corner_radii.scale(scale_factor),
                color: shadow.color.opacity(opacity),
                element_bounds,
                element_corner_radii,
                inset: 1,
                pad: 0,
            });
        }
    }

    fn largest_border_interior(quad: &Quad) -> Bounds<ScaledPixels> {
        let radii = &quad.corner_radii;
        let widths = &quad.border_widths;
        let edge_radii = Edges {
            top: radii.top_left.max(radii.top_right),
            right: radii.top_right.max(radii.bottom_right),
            bottom: radii.bottom_left.max(radii.bottom_right),
            left: radii.top_left.max(radii.bottom_left),
        };

        let antialias_inset = point(ScaledPixels(1.0), ScaledPixels(1.0));
        let inset_bounds = |top_left_inset, bottom_right_inset| {
            Bounds::from_corners(
                quad.bounds.origin + top_left_inset + antialias_inset,
                quad.bounds.bottom_right() - bottom_right_inset - antialias_inset,
            )
        };

        // Rounded corners need only be excluded on one axis. Either candidate
        // is empty of border pixels, so use the larger interior.
        let horizontal_band = inset_bounds(
            point(widths.left, widths.top.max(edge_radii.top)),
            point(widths.right, widths.bottom.max(edge_radii.bottom)),
        );
        let vertical_band = inset_bounds(
            point(widths.left.max(edge_radii.left), widths.top),
            point(widths.right.max(edge_radii.right), widths.bottom),
        );

        let area = |bounds: &Bounds<ScaledPixels>| {
            bounds.size.width.0.max(0.) * bounds.size.height.0.max(0.)
        };
        if area(&horizontal_band) >= area(&vertical_band) {
            horizontal_band
        } else {
            vertical_band
        }
    }

    /// Paint one or more quads into the scene for the next frame at the current stacking context.
    /// Quads are colored rectangular regions with an optional background, border, and corner radius.
    /// see [`fill`], [`outline`], and [`quad`] to construct this type.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// Note that the `quad.corner_radii` are allowed to exceed the bounds, creating sharp corners
    /// where the circular arcs meet. This will not display well when combined with dashed borders.
    /// Use `Corners::clamp_radii_for_quad_size` if the radii should fit within the bounds.
    /// Radii that fit within the bounds also fit within the painted quad after its edges are
    /// rounded to device pixels.
    pub fn paint_quad(&mut self, quad: PaintQuad) {
        self.invalidator.debug_assert_paint();

        let opacity = self.element_opacity();
        let mut background = quad.background.opacity(opacity);
        if self.glass_content {
            background = background.glass_content();
        }
        let snapped_bounds = self.snap_bounds(quad.bounds);
        let snapped_border_widths = self.snap_border_widths(quad.border_widths);
        let corner_radii =
            self.snap_corner_radii(quad.corner_radii, quad.bounds.size, snapped_bounds.size);
        let quad = Quad {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            bounds: snapped_bounds,
            content_mask: self.snapped_content_mask(),
            background,
            border_color: quad.border_color.opacity(opacity),
            corner_radii,
            border_widths: snapped_border_widths,
            border_style: quad.border_style,
        };

        let opacity_cycle = self.opacity_cycle_stack.last().copied();
        let offset_cycle = self.offset_cycle_stack.last().copied();
        if opacity_cycle.is_some() || offset_cycle.is_some() {
            let scale_factor = self.scale_factor();
            let animation =
                self.next_frame
                    .scene
                    .push_quad_animation(crate::scene::QuadAnimation {
                        opacity: opacity_cycle,
                        offset: offset_cycle.map(|cycle| cycle.scaled(scale_factor)),
                        background: quad.background,
                        border_color: quad.border_color,
                    });
            let opacity = opacity_cycle.map_or(1.0, |cycle| cycle.current_opacity());
            self.next_frame.scene.insert_primitive(Quad {
                background: quad
                    .background
                    .opacity(opacity)
                    .with_time_animation(animation),
                border_color: quad.border_color.opacity(opacity),
                ..quad
            });
            return;
        }

        if !quad.background.is_transparent() {
            self.next_frame.scene.insert_primitive(quad);
            return;
        }

        // Splitting a border-only quad around its empty interior avoids shading
        // every transparent pixel inside large outlines.
        let outer_bounds = quad.bounds;
        let inner_bounds = Self::largest_border_interior(&quad);

        if inner_bounds.is_empty() {
            self.next_frame.scene.insert_primitive(quad);
            return;
        }

        let strips = [
            // Top
            Bounds::from_corners(
                outer_bounds.origin,
                point(outer_bounds.right(), inner_bounds.top()),
            ),
            // Bottom
            Bounds::from_corners(
                point(outer_bounds.left(), inner_bounds.bottom()),
                outer_bounds.bottom_right(),
            ),
            // Left
            Bounds::from_corners(
                point(outer_bounds.left(), inner_bounds.top()),
                inner_bounds.bottom_left(),
            ),
            // Right
            Bounds::from_corners(
                inner_bounds.top_right(),
                point(outer_bounds.right(), inner_bounds.bottom()),
            ),
        ];

        for strip in strips {
            let content_mask_bounds = quad.content_mask.bounds.intersect(&strip);
            if !content_mask_bounds.is_empty() {
                self.next_frame.scene.insert_primitive(Quad {
                    content_mask: ContentMask {
                        bounds: content_mask_bounds,
                    },
                    ..quad
                });
            }
        }
    }

    /// Paint the given `Path` into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_path(&mut self, path: Path, color: impl Into<Background>) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.current_content_mask();
        let opacity = self.element_opacity();
        let color: Background = color.into();
        self.next_frame.scene.insert_primitive(PaintedPath::new(
            path,
            scale_factor,
            content_mask,
            color.opacity(opacity),
        ));
    }

    /// Paint an underline into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_underline(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
    ) {
        self.invalidator.debug_assert_paint();
        let underline = self.underline(origin, width, style);
        self.next_frame.scene.insert_primitive(underline);
    }

    /// Paint a strikethrough into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_strikethrough(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &StrikethroughStyle,
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let height = style.thickness;
        let bounds = Bounds {
            origin: origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor))),
            size: size(self.snap_stroke(width), self.snap_stroke(height)),
        };
        let opacity = self.element_opacity();

        self.next_frame.scene.insert_primitive(Underline {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            wave_thickness: self.wave_thickness(style.thickness),
            bounds,
            content_mask: self.snapped_content_mask(),
            thickness: self.snap_stroke(style.thickness),
            color: style.color.unwrap_or_default().opacity(opacity),
            wavy: false.into(),
        });
    }

    /// Paints a monochrome (non-emoji) glyph into the scene for the next frame at the current z-index.
    ///
    /// The y component of the origin is the baseline of the glyph.
    /// You should generally prefer to use the [`ShapedLine::paint`](crate::ShapedLine::paint) or
    /// [`WrappedLine::paint`](crate::WrappedLine::paint) methods in the [`TextSystem`](crate::TextSystem).
    /// This method is only useful if you need to paint a single glyph that has already been shaped.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_glyph(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Hsla,
    ) -> Result<()> {
        LineGlyphPainter::new(self).paint_glyph(self, origin, font_id, glyph_id, font_size, color)
    }

    /// Paints an emoji glyph into the scene for the next frame at the current z-index.
    ///
    /// The y component of the origin is the baseline of the glyph.
    /// You should generally prefer to use the [`ShapedLine::paint`](crate::ShapedLine::paint) or
    /// [`WrappedLine::paint`](crate::WrappedLine::paint) methods in the [`TextSystem`](crate::TextSystem).
    /// This method is only useful if you need to paint a single emoji that has already been shaped.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_emoji(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let glyph_origin = origin.scale(scale_factor);
        let integer_origin = glyph_origin.map(|c| ScaledPixels(round_half_toward_zero(c.0)));
        let params = RenderGlyphParams {
            font_id,
            glyph_id,
            font_size,
            subpixel_variant: Default::default(),
            scale_factor,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
        };

        let (raster_bounds, tile) =
            self.glyph_cache
                .resolve_glyph(params, &self.text_system, self.sprite_atlas.as_ref())?;
        if let Some(tile) = tile {
            let bounds = Bounds {
                origin: integer_origin + raster_bounds.origin.map(Into::into),
                size: tile.bounds.size.map(Into::into),
            };
            let content_mask = self.snapped_content_mask();
            let opacity = self.element_opacity();

            self.next_frame.scene.insert_primitive(PolychromeSprite {
                rounded_clip: 0,
                clip_padding: 0,
                order: 0,
                pad: 0,
                grayscale: false.into(),
                bounds,
                corner_radii: Default::default(),
                content_mask,
                tile,
                opacity,
            });
        }
        Ok(())
    }

    /// Paint a monochrome SVG into the scene for the next frame at the current stacking context.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        data: Option<&[u8]>,
        transformation: TransformationMatrix,
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        let content = data.map_or(crate::SvgContent::Embedded, crate::SvgContent::Bytes);
        self.paint_animated_svg(bounds, path, content, transformation, None, color, cx)
    }

    pub(crate) fn paint_animated_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        content: crate::SvgContent<'_>,
        transformation: TransformationMatrix,
        timed: Option<crate::TimedTransformation>,
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let element_opacity = self.element_opacity();
        let snapped_bounds = self.snap_bounds(bounds);

        let params = RenderSvgParams {
            path,
            size: snapped_bounds.size.map(|pixels| {
                DevicePixels::from((pixels.0 * SMOOTH_SVG_SCALE_FACTOR).ceil() as i32)
            }),
        };

        let key = RenderSvgParams {
            path: content.atlas_path(&params.path),
            size: params.size,
        };
        let Some(tile) = self.sprite_atlas.get_or_insert_with(key.into(), &mut || {
            let Some((size, bytes)) = cx.svg_renderer.render_alpha_mask(&params, content)? else {
                return Ok(None);
            };
            Ok(Some((size, Cow::Owned(bytes))))
        })?
        else {
            return Ok(());
        };
        let content_mask = self.snapped_content_mask();
        let svg_bounds = Bounds {
            origin: snapped_bounds.center()
                - Point::new(
                    ScaledPixels(tile.bounds.size.width.0 as f32 / SMOOTH_SVG_SCALE_FACTOR / 2.),
                    ScaledPixels(tile.bounds.size.height.0 as f32 / SMOOTH_SVG_SCALE_FACTOR / 2.),
                ),
            size: tile
                .bounds
                .size
                .map(|value| ScaledPixels(value.0 as f32 / SMOOTH_SVG_SCALE_FACTOR)),
        };
        let final_bounds = svg_bounds
            .map_origin(|value| ScaledPixels(round_half_toward_zero(value.0)))
            .map_size(|size| size.ceil());
        // `Svg::paint` built the matrix around the element's unsnapped centre,
        // which the snapping above has since moved away from.
        let transformation = recentered_transformation(
            transformation,
            bounds.center().scale(self.scale_factor()),
            final_bounds.center(),
        );

        let rotation = self.rotation_animation_stack.last().copied();
        let animation = match (timed, rotation) {
            (Some(transform), rotation) => self.next_frame.scene.push_sprite_motion(crate::scene::SpriteMotion::Timed {
                transform, rotation, scale_factor: self.scale_factor(),
            }),
            (None, Some(rotation)) => self.next_frame.scene.push_rotation_animation(rotation),
            (None, None) => 0,
        };
        self.next_frame.scene.insert_primitive(MonochromeSprite {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            pad: 0,
            bounds: final_bounds,
            content_mask,
            color: color.opacity(element_opacity),
            // Not a glyph: the Windows fragment shader must sample this mask
            // without DirectWrite's text contrast and gamma ramp.
            effect: SpriteEffect {
                kind: SpriteEffect::MASK_KIND,
                animation,
                ..SpriteEffect::default()
            },
            tile,
            transformation,
        });

        Ok(())
    }

    /// Paint an image into the scene for the next frame at the current z-index.
    /// This method will panic if the frame_index is not valid
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    /// Paint an image into `bounds`, positioning and scaling it according to `image_bounds`.
    ///
    /// The visible region rendered is `bounds.intersect(&image_bounds)`, with `corner_radii`
    /// applied to `bounds`.
    pub fn paint_image(
        &mut self,
        bounds: Bounds<Pixels>,
        image_bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        data: Arc<RenderImage>,
        frame_index: usize,
        grayscale: bool,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let visible_bounds = bounds.intersect(&image_bounds);
        if visible_bounds.size.width <= Pixels::ZERO || visible_bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }
        if image_bounds.size.width <= Pixels::ZERO || image_bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }

        let visible_bounds_snapped = self.snap_bounds(visible_bounds);
        let content_mask = self.snapped_content_mask();
        if visible_bounds_snapped
            .intersect(&content_mask.bounds)
            .is_empty()
        {
            return Ok(());
        }

        let params = RenderImageParams {
            image_id: data.id,
            frame_index,
        };
        let frame_size = data.size(frame_index);
        let tile_bytes = (frame_size.width.0.max(0) as usize)
            .saturating_mul(frame_size.height.0.max(0) as usize)
            .saturating_mul(4);

        let tile = self.sprite_atlas.get_or_insert_with(AtlasKey::from(params), &mut || {
            let bytes = data.as_bytes(frame_index).context("invalid image frame index")?;
            Ok(Some((frame_size, Cow::Borrowed(bytes))))
        })?;
        let Some(tile) = tile else {
            return Ok(());
        };

        let frame_bytes = if frame_size.width.0 > 512 || frame_size.height.0 > 512 {
            self.sprite_atlas
                .texture_bytes(tile.texture_id)
                .max(tile_bytes)
        } else {
            tile_bytes
        };

        self.next_frame.painted_images.push(params);
        self.image_atlas_cache
            .record_painted(&data, frame_index, tile.texture_id, frame_bytes);

        let sub_tile = if visible_bounds == image_bounds {
            tile
        } else {
            let x_offset_ratio =
                (visible_bounds.origin.x - image_bounds.origin.x) / image_bounds.size.width;
            let y_offset_ratio =
                (visible_bounds.origin.y - image_bounds.origin.y) / image_bounds.size.height;
            let width_ratio = visible_bounds.size.width / image_bounds.size.width;
            let height_ratio = visible_bounds.size.height / image_bounds.size.height;

            let tile_origin_x = tile.bounds.origin.x.0;
            let tile_origin_y = tile.bounds.origin.y.0;
            let tile_width = tile.bounds.size.width.0;
            let tile_height = tile.bounds.size.height.0;

            let sub_origin_x = tile_origin_x + (x_offset_ratio * tile_width as f32).round() as i32;
            let sub_origin_y = tile_origin_y + (y_offset_ratio * tile_height as f32).round() as i32;
            let sub_width = (width_ratio * tile_width as f32).round() as i32;
            let sub_height = (height_ratio * tile_height as f32).round() as i32;

            let max_x = tile_origin_x + tile_width;
            let max_y = tile_origin_y + tile_height;

            let clamped_origin_x = sub_origin_x.clamp(tile_origin_x, max_x);
            let clamped_origin_y = sub_origin_y.clamp(tile_origin_y, max_y);
            let clamped_width = sub_width.min(max_x - clamped_origin_x).max(0);
            let clamped_height = sub_height.min(max_y - clamped_origin_y).max(0);

            AtlasTile {
                bounds: Bounds {
                    origin: point(
                        DevicePixels(clamped_origin_x),
                        DevicePixels(clamped_origin_y),
                    ),
                    size: size(DevicePixels(clamped_width), DevicePixels(clamped_height)),
                },
                ..tile
            }
        };

        let corner_radii = corner_radii
            .scale(self.scale_factor())
            .clamp_radii_for_quad_size(visible_bounds_snapped.size);
        let opacity = self.element_opacity();

        self.next_frame.scene.insert_primitive(PolychromeSprite {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            pad: 0,
            grayscale: grayscale.into(),
            bounds: visible_bounds_snapped,
            content_mask,
            corner_radii,
            tile: sub_tile,
            opacity,
        });
        Ok(())
    }

    /// Paint a surface into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn paint_surface(
        &mut self,
        bounds: Bounds<Pixels>,
        image_buffer: CFRetained<CVPixelBuffer>,
    ) {
        use crate::PaintSurface;

        self.invalidator.debug_assert_paint();

        let bounds = self.snap_bounds(bounds);
        let content_mask = self.snapped_content_mask();
        self.next_frame.scene.insert_primitive(PaintSurface {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            bounds,
            content_mask,
            image_buffer,
        });
    }

    /// Removes an image from the sprite atlas.
    pub fn drop_image(&mut self, data: Arc<RenderImage>) -> Result<()> {
        self.image_atlas_cache.request_drop(
            &data,
            self.sprite_atlas.as_ref(),
            &self.rendered_frame.painted_images,
            &self.next_frame.painted_images,
        );

        Ok(())
    }

    pub(crate) fn reap_dropped_images(&mut self) {
        self.image_atlas_cache.reap_dropped_images(
            self.sprite_atlas.as_ref(),
            &self.rendered_frame.painted_images,
            &self.next_frame.painted_images,
        );
    }

    #[cfg(test)]
    pub(crate) fn set_max_inactive_image_atlas_bytes(&mut self, max_bytes: usize) {
        self.image_atlas_cache.max_inactive_bytes = max_bytes;
    }

    #[cfg(test)]
    pub(crate) fn has_atlas_key(&self, key: &AtlasKey) -> bool {
        self.sprite_atlas.contains(key)
    }

    #[cfg(any(test, feature = "test-support"))]
    #[expect(missing_docs)]
    pub fn has_image_frame_atlas_entry(&self, image_id: ImageId, frame_index: usize) -> bool {
        self.sprite_atlas
            .contains(&AtlasKey::from(RenderImageParams {
                image_id,
                frame_index,
            }))
    }

    /// Returns whether every frame of an image is present in the sprite atlas.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_image_atlas_entry(&self, data: &RenderImage) -> bool {
        data.frame_count() > 0
            && (0..data.frame_count()).all(|frame_index| {
                self.sprite_atlas.contains(
                    &RenderImageParams {
                        image_id: data.id,
                        frame_index,
                    }
                    .into(),
                )
            })
    }

    /// Add a node to the layout tree for the current frame. Takes the `Style` of the element for which
    /// layout is being requested, along with the layout ids of any children. This method is called during
    /// calls to the [`Element::request_layout`] trait method and enables any element to participate in layout.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    #[must_use]
    pub fn request_layout(
        &mut self,
        style: Style,
        children: impl IntoIterator<Item = LayoutId>,
        cx: &mut App,
    ) -> LayoutId {
        self.invalidator.debug_assert_prepaint();

        cx.layout_id_buffer.clear();
        cx.layout_id_buffer.extend(children);
        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();
        self.frame_work.stats.layout_nodes += 1;

        let key = self.layout_keys.current();
        self.layout_engine.as_mut().unwrap().request_keyed_layout(
            key,
            &style,
            rem_size,
            scale_factor,
            &cx.layout_id_buffer,
        )
    }

    /// Add a node to the layout tree for the current frame. Instead of taking a `Style` and children,
    /// this variant takes a function that is invoked during layout so you can use arbitrary logic to
    /// determine the element's size.
    ///
    /// The given closure is invoked with the known dimensions and available space and returns a
    /// `Size`. Taffy invokes it at layout time. A node kept from the last frame is not dirtied by
    /// the new closure: before the next layout, the closure is invoked under every constraint
    /// Taffy measured the node under since it was last dirtied, and only a node that measures
    /// otherwise is dirtied and measured again at layout time. The closure may therefore not be
    /// invoked at layout time at all, and should compute its size from its arguments rather than
    /// rely on side effects of being called then.
    /// [`Self::request_measured_layout_with_key`] keeps a node's layout without measuring it
    /// again while what its size depends on is unchanged.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_measured_layout<F>(&mut self, style: Style, measure: F) -> LayoutId
    where
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure(
            &style,
            (),
            |_, _| false,
            move |_, known_dimensions, available_space, _, window, cx| {
                measure(known_dimensions, available_space, window, cx)
            },
        )
    }

    /// Like [`Self::request_measured_layout`], with `key` describing everything the size depends
    /// on besides the known dimensions and available space.
    ///
    /// This layout engine keeps a node from the last frame by measuring it again under the
    /// constraints it was measured under and leaving it clean when it measures the same, so
    /// `key` does not decide reuse here; [`Self::request_measured_layout_with_key`] skips the
    /// measurement when its key is unchanged.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_keyed_measured_layout<K, F>(
        &mut self,
        style: Style,
        key: K,
        measure: F,
    ) -> LayoutId
    where
        K: PartialEq + 'static,
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure(
            &style,
            key,
            |key, previous| key == previous,
            move |_, known_dimensions, available_space, _, window, cx| {
                measure(known_dimensions, available_space, window, cx)
            },
        )
    }

    /// Like [`Self::request_keyed_measured_layout`], with `measure` given the key and whether
    /// this is the node's final measurement rather than a sizing probe. This layout engine
    /// does not tell the two apart, so `measure` is always told it is final, and it decides
    /// reuse by measuring again rather than through `_reuse`.
    pub(crate) fn request_keyed_measure<K, F>(
        &mut self,
        style: &Style,
        key: K,
        _reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> Size<Pixels>
            + 'static,
    {
        self.invalidator.debug_assert_prepaint();

        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();
        self.frame_work.stats.layout_nodes += 1;
        let layout_key = self.layout_keys.current();
        let mut measure = measure;
        self.layout_engine.as_mut().unwrap().request_remeasured_layout(
            layout_key,
            style,
            rem_size,
            scale_factor,
            Box::new(move |known_dimensions, available_space, window: &mut Window, cx: &mut App| {
                measure(&key, known_dimensions, available_space, true, window, cx)
            }),
        )
    }

    /// Adds a self-measuring leaf, as [`Self::request_measured_layout`] does,
    /// with a `key` saying what the measurement depends on, so that layout
    /// kept from the last frame can be kept on this one.
    ///
    /// A layout node kept across frames that is given a new measurement
    /// closure has to be measured again, and everything above it laid out
    /// again, unless something says the new closure measures what the old one
    /// did. `key` says so: when the element that took this node last frame
    /// asked for it with the same key (and a closure of the same type), the
    /// node is left clean, and the layout engine keeps what it computed for
    /// it and for the nodes above it. The new closure is still the one called
    /// if the engine measures the node under constraints it has not seen.
    ///
    /// When the key changed, the new closure is called here, under every
    /// constraint the engine measured the node under since it was last
    /// dirtied; if it gives every size it gave then, the node is still left
    /// clean. Only a change in size lays out the nodes above it again.
    ///
    /// The key has to cover everything the closure's result depends on: a
    /// closure returning a fixed extent can use a hash of that extent. Two
    /// closures given the same key that would measure differently leave the
    /// layout wrong; when in doubt, use [`Self::request_measured_layout`],
    /// which measures every frame.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_measured_layout_with_key<F>(
        &mut self,
        style: Style,
        key: u64,
        measure: F,
        cx: &mut App,
    ) -> LayoutId
    where
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_carried_measured_layout(
            Some(&style),
            KeyedMeasurement {
                key,
                closure: std::any::TypeId::of::<F>(),
                measure: Box::new(measure),
            },
            |measurement, previous| {
                match previous.downcast_ref::<KeyedMeasurement>() {
                    Some(previous)
                        if previous.key == measurement.key
                            && previous.closure == measurement.closure =>
                    {
                        crate::taffy::Adopted::Measurement
                    }
                    _ => crate::taffy::Adopted::No,
                }
            },
            |_| {},
            |measurement, known, available, window, cx| {
                (measurement.measure)(known, available, window, cx)
            },
            cx,
        )
    }

    /// Adds a self-measuring leaf in `style`, the default one if `None`, as
    /// [`Self::request_measured_layout`] does, whose measurement can be carried
    /// over from the element that measured the same node last frame.
    ///
    /// `adopt` is given `state` and what that element left, and takes its
    /// measurement over when it still stands; the node then stays clean, and
    /// Taffy keeps what it cached for it and the nodes above it. When the node
    /// is given `state` along with the measurement, `bind` is given it as the
    /// node will share it. Otherwise `measure` may run here, under the constraints Taffy measured the node
    /// under, to tell whether it still measures the same.
    pub(crate) fn request_carried_measured_layout<S: 'static>(
        &mut self,
        style: Option<&Style>,
        state: S,
        adopt: impl FnOnce(&S, &Rc<dyn std::any::Any>) -> crate::taffy::Adopted,
        bind: impl FnOnce(&Rc<S>),
        measure: impl Fn(&Rc<S>, Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
        + 'static,
        cx: &mut App,
    ) -> LayoutId {
        self.invalidator.debug_assert_prepaint();
        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();
        self.frame_work.stats.layout_nodes += 1;
        let key = self.layout_keys.current();
        let mut layout_engine = self.layout_engine.take().unwrap();
        let id = layout_engine.request_carried_measured_layout(
            key,
            style,
            rem_size,
            scale_factor,
            state,
            adopt,
            bind,
            measure,
            self,
            cx,
        );
        self.layout_engine = Some(layout_engine);
        id
    }

    /// Starts recording the layout nodes claimed from here on, for a view to
    /// keep them on frames it is drawn from the last one without being laid
    /// out. Returns where the recording begins; recordings nest.
    pub(crate) fn record_claimed_layout_keys(&mut self) -> usize {
        self.layout_engine
            .as_mut()
            .map_or(0, |engine| engine.record_claimed_keys())
    }

    /// Ends the recording begun at `start`, returning the keys of the layout
    /// nodes claimed while it was open.
    pub(crate) fn finish_recording_claimed_layout_keys(&mut self, start: usize) -> Vec<u64> {
        self.layout_engine
            .as_mut()
            .map(|engine| engine.finish_recording_claimed_keys(start))
            .unwrap_or_default()
    }

    /// Keeps the layout nodes under `keys` through this frame without laying
    /// them out, for the frame that lays them out again.
    pub(crate) fn keep_layout_keys(&mut self, keys: &[u64]) {
        if let Some(engine) = self.layout_engine.as_mut() {
            engine.keep_retained(keys);
        }
    }

    /// Drops the layout nodes kept from earlier frames, so the next frame builds its
    /// layout tree from scratch.
    #[cfg(test)]
    pub(crate) fn clear_layout_cache(&mut self) {
        self.layout_engine.as_mut().unwrap().clear_layout_cache();
    }

    /// Compute the layout for the given id within the given available space.
    /// This method is called for its side effect, typically by the framework prior to painting.
    /// After calling it, you can request the bounds of the given layout node id or any descendant.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn compute_layout(
        &mut self,
        layout_id: LayoutId,
        available_space: Size<AvailableSpace>,
        cx: &mut App,
    ) {
        self.invalidator.debug_assert_prepaint();

        #[cfg(feature = "profiler")]
        let layout_started_at = self.draw_clock.begin_layout();
        let started_at = self.frame_work.clock();
        let mut layout_engine = self.layout_engine.take().unwrap();
        if cx.view_retention() {
            layout_engine.note_root_space(layout_id, available_space);
        }
        layout_engine.compute_layout(layout_id, available_space, self, cx);
        self.layout_engine = Some(layout_engine);
        self.frame_work.stats.compute_layout_calls += 1;
        frame_work::add_elapsed(&mut self.frame_work.stats.compute_layout_time, started_at);
        #[cfg(feature = "profiler")]
        self.end_draw_layout(layout_started_at);
    }

    /// Obtain the bounds computed for the given LayoutId relative to the window. This method will usually be invoked by
    /// GPUI itself automatically in order to pass your element its `Bounds` automatically.
    ///
    /// This method should only be called as part of element drawing.
    pub fn layout_bounds(&mut self, layout_id: LayoutId) -> Bounds<Pixels> {
        self.invalidator.debug_assert_prepaint();

        let scale_factor = self.scale_factor();
        let mut bounds = self
            .layout_engine
            .as_mut()
            .unwrap()
            .layout_bounds(layout_id, scale_factor)
            .map(Into::into);
        let snapped_offset = self.pixel_snap_point(self.element_offset());
        bounds.origin += snapped_offset;
        bounds
    }

    /// This method should be called during `prepaint`. You can use
    /// the returned [Hitbox] during `paint` or in an event handler
    /// to determine whether the inserted hitbox was the topmost.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn insert_hitbox(&mut self, bounds: Bounds<Pixels>, behavior: HitboxBehavior) -> Hitbox {
        self.invalidator.debug_assert_prepaint();

        let content_mask = self.current_content_mask();
        let id = self.next_hitbox_id;
        self.next_hitbox_id = self.next_hitbox_id.next();
        let hitbox = Hitbox {
            id,
            bounds,
            content_mask,
            behavior,
            rounded_clip: self.rounded_clip.clone(),
        };
        self.next_frame.hitboxes.push(hitbox.clone());
        hitbox
    }

    /// Registers an existing hitbox as a control area of the platform window.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn insert_window_control_hitbox(&mut self, area: WindowControlArea, hitbox_id: HitboxId) {
        self.invalidator.debug_assert_paint();
        self.next_frame
            .window_control_hitboxes
            .push((area, hitbox_id));
    }

    /// Sets the key context for the current element. This context will be used to translate
    /// keybindings into actions.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn set_key_context(&mut self, context: KeyContext) {
        self.invalidator.debug_assert_paint();
        self.next_frame.dispatch_tree.set_key_context(context);
    }

    /// Sets the focus handle for the current element. This handle will be used to manage focus state
    /// and keyboard event dispatch for the element.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn set_focus_handle(&mut self, focus_handle: &FocusHandle, _: &App) {
        self.invalidator.debug_assert_prepaint();
        if focus_handle.is_focused(self) {
            self.next_frame.focus = Some(focus_handle.id);
        }
        self.next_frame.dispatch_tree.set_focus_id(focus_handle.id);
    }

    /// Sets the view id for the current element, which will be used to manage view caching.
    ///
    /// This method should only be called as part of element prepaint. We plan on removing this
    /// method eventually when we solve some issues that require us to construct editor elements
    /// directly instead of always using editors via views.
    pub fn set_view_id(&mut self, view_id: EntityId) {
        self.invalidator.debug_assert_prepaint();
        self.next_frame.dispatch_tree.set_view_id(view_id);
    }

    /// Get the entity ID for the currently rendering view
    pub fn current_view(&self) -> EntityId {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.rendered_entity_stack.last().copied().unwrap()
    }

    #[inline]
    pub(crate) fn with_rendered_view<R>(
        &mut self,
        id: EntityId,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_named_view(id, Default::default(), f)
    }

    /// Like [`Self::with_rendered_view`], naming the view for the profiler.
    #[inline]
    #[cfg_attr(not(feature = "profiler"), allow(unused_variables))]
    pub(crate) fn with_named_view<R>(
        &mut self,
        id: EntityId,
        view_name: crate::view::ViewName,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.rendered_entity_stack.push(id);
        #[cfg(feature = "profiler")]
        self.view_timer.enter();
        let result = f(self);
        #[cfg(feature = "profiler")]
        self.view_timer.exit(id, view_name);
        self.rendered_entity_stack.pop();
        result
    }

    /// Executes the provided function with the specified image cache.
    pub fn with_image_cache<F, R>(&mut self, image_cache: Option<AnyImageCache>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        if let Some(image_cache) = image_cache {
            self.image_cache_stack.push(image_cache);
            let result = f(self);
            self.image_cache_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// Sets an input handler, such as [`ElementInputHandler`][element_input_handler], which interfaces with the
    /// platform to receive textual input with proper integration with concerns such
    /// as IME interactions. This handler will be active for the upcoming frame until the following frame is
    /// rendered.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// [element_input_handler]: crate::ElementInputHandler
    pub fn handle_input(
        &mut self,
        focus_handle: &FocusHandle,
        input_handler: impl InputHandler,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint();

        if focus_handle.is_focused(self) {
            let cx = self.to_async(cx);
            self.next_frame.input_handlers.push(Some(
                PlatformInputHandler::new(cx, Box::new(input_handler)).with_focus(focus_handle.id),
            ));
        }
    }

    /// Notifies native text services that the focused component's text changed.
    ///
    /// Text components should call this after application-driven edits, in addition
    /// to notifying GPUI to redraw. Unfocused or unregistered components are ignored.
    pub fn notify_text_input_changed(&self, focus_handle: &FocusHandle) {
        if self.focused_text_input == Some(focus_handle.id) && focus_handle.is_focused(self) {
            self.platform_window
                .text_input_state_changed(TextInputStateChange::ContentChanged);
        }
    }

    /// Notifies native text services that the focused component's selection changed.
    ///
    /// Text components should call this after application-driven selection changes,
    /// in addition to notifying GPUI to redraw.
    pub fn notify_text_selection_changed(&self, focus_handle: &FocusHandle) {
        if self.focused_text_input == Some(focus_handle.id) && focus_handle.is_focused(self) {
            self.platform_window
                .text_input_state_changed(TextInputStateChange::SelectionChanged);
        }
    }

    /// Forwards the focused input handler's [`TextInputConfiguration`] to the
    /// platform window when it differs from the last forwarded value. With no
    /// input handler the default configuration applies, so a field's
    /// preferences don't outlive its focus.
    fn apply_text_input_configuration(&mut self, cx: &mut App) {
        let configuration = match self.platform_window.take_input_handler() {
            Some(mut input_handler) => {
                let configuration = input_handler.text_input_configuration(self, cx);
                self.platform_window.set_input_handler(input_handler);
                configuration
            }
            None => TextInputConfiguration::default(),
        };
        if self.last_text_input_configuration.as_ref() != Some(&configuration) {
            self.platform_window
                .set_text_input_configuration(configuration.clone());
            self.last_text_input_configuration = Some(configuration);
        }
    }

    /// Register a mouse event listener on the window for the next frame. The type of event
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_mouse_event<Event: MouseEvent>(
        &mut self,
        mut listener: impl FnMut(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.next_frame
            .mouse_listeners
            .push(Some(MouseListener::Any(Box::new(
                move |event: &dyn Any, phase: DispatchPhase, window: &mut Window, cx: &mut App| {
                    if let Some(event) = event.downcast_ref() {
                        listener(event, phase, window, cx)
                    }
                },
            ))));
    }

    /// Register a [`HoverListener`] for the next frame, which dispatches in
    /// order with the listeners [`Self::on_mouse_event`] registers.
    pub(crate) fn on_hover_transition(&mut self, listener: HoverListener) {
        self.invalidator.debug_assert_paint();
        self.next_frame
            .mouse_listeners
            .push(Some(MouseListener::Hover(listener)));
    }

    /// Register an [`ActiveListener`] for the next frame, which dispatches in
    /// order with the listeners [`Self::on_mouse_event`] registers.
    pub(crate) fn on_press_transition(&mut self, listener: ActiveListener) {
        self.invalidator.debug_assert_paint();
        self.next_frame
            .mouse_listeners
            .push(Some(MouseListener::Active(listener)));
    }

    /// Register a key event listener on this node for the next frame. The type of event
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using event handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_key_event<Event: KeyEvent>(
        &mut self,
        listener: impl Fn(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.next_frame.dispatch_tree.on_key_event(Rc::new(
            move |event: &dyn Any, phase, window: &mut Window, cx: &mut App| {
                if let Some(event) = event.downcast_ref::<Event>() {
                    listener(event, phase, window, cx)
                }
            },
        ));
    }

    /// Register a modifiers changed event listener on the window for the next frame.
    ///
    /// This is a fairly low-level method, so prefer using event handlers on elements unless you have
    /// a specific need to register a global listener.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_modifiers_changed(
        &mut self,
        listener: impl Fn(&ModifiersChangedEvent, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.next_frame.dispatch_tree.on_modifiers_changed(Rc::new(
            move |event: &ModifiersChangedEvent, window: &mut Window, cx: &mut App| {
                listener(event, window, cx)
            },
        ));
    }

    /// Register a listener to be called when the given focus handle or one of its descendants receives focus.
    /// This does not fire if the given focus handle - or one of its descendants - was previously focused.
    /// Returns a subscription and persists until the subscription is dropped.
    pub fn on_focus_in(
        &mut self,
        handle: &FocusHandle,
        cx: &mut App,
        mut listener: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        let focus_id = handle.id;
        let (subscription, activate) =
            self.new_focus_listener(Box::new(move |event, window, cx| {
                if event.is_focus_in(focus_id) {
                    listener(window, cx);
                }
                true
            }));
        cx.defer(move |_| activate());
        subscription
    }

    /// Register a listener to be called when the given focus handle or one of its descendants loses focus.
    /// Returns a subscription and persists until the subscription is dropped.
    pub fn on_focus_out(
        &mut self,
        handle: &FocusHandle,
        cx: &mut App,
        mut listener: impl FnMut(FocusOutEvent, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        let focus_id = handle.id;
        let (subscription, activate) =
            self.new_focus_listener(Box::new(move |event, window, cx| {
                if let Some(blurred_id) = event.previous_focus_path.last().copied()
                    && event.is_focus_out(focus_id)
                {
                    let event = FocusOutEvent {
                        blurred: WeakFocusHandle {
                            id: blurred_id,
                            handles: Arc::downgrade(&cx.focus_handles),
                        },
                    };
                    listener(event, window, cx)
                }
                true
            }));
        cx.defer(move |_| activate());
        subscription
    }

    fn reset_cursor_style(&self, cx: &mut App) {
        // Set the cursor only if we're the active window.
        if self.is_window_hovered() {
            // A drag can start before the next paint records its cursor in the frame.
            let style = cx
                .active_drag_cursor_style()
                .or_else(|| self.rendered_frame.cursor_style(self))
                .unwrap_or(CursorStyle::Arrow);
            cx.platform.set_cursor_style(style);
        }
    }

    /// Dispatch a given keystroke as though the user had typed it.
    /// You can create a keystroke with Keystroke::parse("").
    pub fn dispatch_keystroke(&mut self, keystroke: Keystroke, cx: &mut App) -> bool {
        let keystroke = keystroke.with_simulated_ime();
        let result = self.dispatch_event(
            PlatformInput::KeyDown(KeyDownEvent {
                keystroke: keystroke.clone(),
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
        if !result.propagate {
            return true;
        }

        if let Some(input) = keystroke.key_char
            && let Some(mut input_handler) = self.platform_window.take_input_handler()
        {
            input_handler.dispatch_input(&input, self, cx);
            self.platform_window.set_input_handler(input_handler);
            return true;
        }

        false
    }

    /// Return a key binding string for an action, to display in the UI. Uses the highest precedence
    /// binding for the action (last binding added to the keymap).
    pub fn keystroke_text_for(&self, action: &dyn Action, cx: &App) -> String {
        self.highest_precedence_binding_for_action(action)
            .map(|binding| {
                binding
                    .keystrokes()
                    .iter()
                    .map(|keystroke| keystroke.display(cx.platform_info().os).to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_else(|| action.name().to_string())
    }

    /// Dispatch a mouse, keyboard, or touch event on the window.
    #[profiling::function]
    pub fn dispatch_event(&mut self, event: PlatformInput, cx: &mut App) -> DispatchEventResult {
        #[cfg(feature = "profiler")]
        self.window_profiler.begin_input(event.kind_name());
        let update_count_before = self.invalidator.update_count();
        let ambient_before = view_retention::dependencies::AmbientInput::of(self);
        // Track input modality for focus-visible styling and hover suppression.
        // Hover is suppressed during keyboard modality so that keyboard navigation
        // doesn't show hover highlights on the item under the mouse cursor.
        let old_modality = self.last_input_modality;
        self.last_input_modality = match &event {
            PlatformInput::KeyDown(_) => InputModality::Keyboard,
            // A key pressed or repeating while a mouse button is down must not make the release
            // find nothing hovered, which would drop the click.
            PlatformInput::MouseMove(_)
            | PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_) => InputModality::Mouse,
            // The platform reports a file dragged in from another application through these
            // events instead of mouse events, so without this a drop after a key press would
            // find nothing hovered.
            PlatformInput::FileDrop(
                FileDropEvent::Entered { .. }
                | FileDropEvent::Pending { .. }
                | FileDropEvent::Submit { .. },
            ) => InputModality::Mouse,
            PlatformInput::Touch(_) => InputModality::Touch,
            PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::MouseExited(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::FileDrop(FileDropEvent::Exited | FileDropEvent::Ended) => {
                self.last_input_modality
            }
        };
        if self.last_input_modality != old_modality {
            self.refresh();
        }

        // Handlers may set this to false by calling `stop_propagation`.
        cx.propagate_event = true;
        // Handlers may set this to true by calling `prevent_default`.
        self.default_prevented = false;

        let event = match event {
            // Track the mouse position with our own state, since accessing the platform
            // API for the mouse position can only occur on the main thread.
            PlatformInput::MouseMove(mouse_move) => {
                self.mouse_position = mouse_move.position;
                self.modifiers = mouse_move.modifiers;
                PlatformInput::MouseMove(mouse_move)
            }
            PlatformInput::MouseDown(mouse_down) => {
                self.mouse_position = mouse_down.position;
                self.modifiers = mouse_down.modifiers;
                PlatformInput::MouseDown(mouse_down)
            }
            PlatformInput::MouseUp(mouse_up) => {
                self.mouse_position = mouse_up.position;
                self.modifiers = mouse_up.modifiers;
                PlatformInput::MouseUp(mouse_up)
            }
            PlatformInput::MouseExited(mouse_exited) => {
                self.modifiers = mouse_exited.modifiers;
                PlatformInput::MouseExited(mouse_exited)
            }
            PlatformInput::ModifiersChanged(modifiers_changed) => {
                if self.capslock != modifiers_changed.capslock {
                    self.pending_modifier.reset(modifiers_changed.modifiers);
                }
                self.modifiers = modifiers_changed.modifiers;
                self.capslock = modifiers_changed.capslock;
                PlatformInput::ModifiersChanged(modifiers_changed)
            }
            PlatformInput::Scroll(scroll_wheel) => {
                self.mouse_position = scroll_wheel.position;
                self.modifiers = scroll_wheel.modifiers;
                PlatformInput::Scroll(scroll_wheel)
            }
            PlatformInput::Pinch(pinch) => {
                self.mouse_position = pinch.position;
                self.modifiers = pinch.modifiers;
                PlatformInput::Pinch(pinch)
            }
            // Translate dragging and dropping of external files from the operating system
            // to internal drag and drop events.
            PlatformInput::FileDrop(file_drop) => match file_drop {
                FileDropEvent::Entered { position, paths } => {
                    self.mouse_position = position;
                    cx.enter_platform_file_drag(self.handle.window_id(), position, paths);
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::Pending { position } => {
                    self.mouse_position = position;
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::Submit { position } => {
                    cx.activate(true);
                    self.mouse_position = position;
                    PlatformInput::MouseUp(MouseUpEvent {
                        button: MouseButton::Left,
                        position,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    })
                }
                FileDropEvent::Exited => {
                    cx.exit_platform_file_drag(self.handle.window_id());
                    self.refresh();
                    PlatformInput::FileDrop(FileDropEvent::Exited)
                }
                FileDropEvent::Ended => {
                    cx.end_platform_drag(self.handle.window_id());
                    self.refresh();
                    PlatformInput::FileDrop(FileDropEvent::Ended)
                }
            },
            PlatformInput::LongPress(long_press) => {
                self.mouse_position = if long_press.phase == crate::TouchPhase::Started {
                    long_press.start_position
                } else {
                    long_press.position
                };
                if long_press.phase == crate::TouchPhase::Started {
                    self.long_press_capture = None;
                }
                PlatformInput::LongPress(long_press)
            }
            PlatformInput::TouchDrag(touch_drag) => {
                self.mouse_position = touch_drag.start_position;
                PlatformInput::TouchDrag(touch_drag)
            }
            PlatformInput::BackGesture(back) => {
                self.mouse_position = back.start_position;
                PlatformInput::BackGesture(back)
            }
            PlatformInput::MousePressure(_)
            | PlatformInput::Touch(_)
            | PlatformInput::KeyDown(_)
            | PlatformInput::KeyUp(_) => event,
        };

        self.pending_modifier.saw_other_input |= match &event {
            PlatformInput::MouseMove(event) => event.pressed_button.is_some(),
            PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::Touch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::KeyDown(_) => true,
            PlatformInput::MouseExited(_)
            | PlatformInput::FileDrop(_)
            | PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_) => false,
        };
        ambient_before.stamp_changes(self, cx);

        // Views drawn again moved since they were built still have their
        // mouse listeners answer for where they were: they are built before
        // anything but a wheel or a key reaches them.
        if !matches!(
            event,
            PlatformInput::Scroll(_) | PlatformInput::KeyDown(_) | PlatformInput::KeyUp(_)
        ) {
            self.settle_moved_views(cx);
        }

        if let Some(any_mouse_event) = event.mouse_event() {
            self.dispatch_mouse_event(any_mouse_event, cx);
        } else if let Some(any_key_event) = event.keyboard_event() {
            self.dispatch_key_event(any_key_event, cx);
        } else if let Some(touch_event) = event.touch_event() {
            self.dispatch_touch_event(touch_event, cx);
        }
        if let PlatformInput::LongPress(long_press) = &event {
            match long_press.phase {
                crate::TouchPhase::Started if !self.default_prevented => {
                    self.long_press_capture = None;
                }
                crate::TouchPhase::Ended | crate::TouchPhase::Cancelled => {
                    self.long_press_capture = None;
                }
                crate::TouchPhase::Started | crate::TouchPhase::Moved => {}
            }
        }

        // Must run after the move is dispatched: the platform owns the gesture afterwards, so this
        // is the last chance for drag listeners to see the pointer leave and reset their state.
        self.promote_external_drag_to_platform(&event, cx);

        if let (Some(trace), PlatformInput::Scroll(scroll)) = (&self.present_trace, &event) {
            trace.record(format_args!("scroll phase={:?} momentum={} delta={:?} invalidations={}",
                scroll.touch_phase, scroll.is_momentum, scroll.delta,
                self.invalidator.update_count().saturating_sub(update_count_before)));
        }
        let caused_invalidation = self.invalidator.update_count() > update_count_before;
        if caused_invalidation {
            let became_high_rate = {
                let mut tracker = self.input_rate_tracker.borrow_mut();
                let was_high_rate = tracker.is_high_rate();
                tracker.record_input();
                !was_high_rate && tracker.is_high_rate()
            };
            // High-rate input lifts an unfocused window's frame-rate cap, so
            // a frame deferred by the cap is due now. The window is already
            // dirty, so nothing else wakes a platform holding it until then.
            if became_high_rate {
                self.invalidator.wake_platform();
            }
            self.extend_interactive_frames();
        }
        #[cfg(feature = "profiler")]
        self.window_profiler.end_input(caused_invalidation);

        DispatchEventResult {
            propagate: cx.propagate_event,
            default_prevented: self.default_prevented,
        }
    }

    /// Marks this window's frames, for a short while, as answering the user,
    /// as input dispatched through [`Window::dispatch_event`] that redraws
    /// something already does. Call it on every frame of an animation the
    /// user started (a disclosure opening, a scroll gliding to rest), and when
    /// acting for the user without going through `dispatch_event`. Frames
    /// drawn for anything else (streamed text, background work landing,
    /// timers) stay on the platform's default scheduling.
    pub fn mark_frames_interactive(&mut self) {
        self.extend_interactive_frames();
    }

    /// Whether this window's frames are answering the user now: input that
    /// redrew something, or an animation step marked by
    /// [`Self::mark_frames_interactive`], within the last moments. Work that
    /// would change what the user is looking at can wait until this is false.
    pub fn frames_are_interactive(&self) -> bool {
        self.interactive_until
            .is_some_and(|until| Instant::now() < until)
    }

    fn extend_interactive_frames(&mut self) {
        /// How long frames stay interactive after the last input or animation
        /// step: long enough to cover the frames an input's consequences take
        /// to draw (a click that loads rows, a key whose result arrives a
        /// little later), short enough that redraws after the user stops are
        /// back on the default scheduling within half a second.
        const INTERACTIVE_FRAME_TAIL: Duration = Duration::from_millis(400);
        /// Input arrives up to a few hundred times a second; the platform
        /// hears about it only when the window moves on by this much.
        const REPORT_GRANULARITY: Duration = Duration::from_millis(50);

        let until = Instant::now() + INTERACTIVE_FRAME_TAIL;
        if self
            .interactive_until
            .is_some_and(|reported| until < reported + REPORT_GRANULARITY)
        {
            return;
        }
        self.interactive_until = Some(until);
        self.platform_window.set_interactive_until(until);
    }

    fn promote_external_drag_to_platform(&mut self, event: &PlatformInput, cx: &mut App) {
        let PlatformInput::MouseMove(mouse_move) = event else {
            return;
        };
        if mouse_move.pressed_button != Some(MouseButton::Left) {
            return;
        }
        if Bounds::new(Point::default(), self.viewport_size).contains(&mouse_move.position) {
            return;
        }
        if !self.platform_window.can_start_external_drag() {
            return;
        }
        cx.promote_active_drag(self, |window, payload| {
            window.platform_window.start_external_drag(payload)
        });
    }

    /// Whether recognized touch pans may use the platform's predicted touch
    /// positions ([`TouchEvent::predicted_position`]) to compensate for input
    /// latency. Defaults to true.
    pub fn touch_prediction_enabled(&self) -> bool {
        self.touch_prediction_enabled
    }

    /// Sets whether recognized touch pans may use the platform's predicted
    /// touch positions. Disabling drops [`TouchEvent::predicted_position`]
    /// before gesture recognition, so pans track only raw touch positions.
    pub fn set_touch_prediction_enabled(&mut self, enabled: bool) {
        self.touch_prediction_enabled = enabled;
    }

    /// Runs the portable gesture recognizer over a raw touch event and
    /// dispatches whatever it resolves (scroll steps, synthesized taps)
    /// through the ordinary mouse-event path.
    fn dispatch_touch_event(&mut self, event: &TouchEvent, cx: &mut App) {
        let mut event = event.clone();
        if !self.touch_prediction_enabled {
            event.predicted_position = None;
        }
        let recognized_gestures = self.touch_gestures.handle_event(&event);
        if event.phase == crate::TouchPhase::Started
            && let Some(touch_drag) = self.touch_gestures.offer_touch_drag(event.id)
        {
            self.dispatch_recognized_touch_gesture(touch_drag, cx);
        }
        if event.phase == crate::TouchPhase::Started
            && self.touch_gestures.pending_long_press().is_some()
        {
            self.long_press_capture = None;
        }
        let mut tapped = false;
        for gesture in recognized_gestures {
            tapped |= matches!(gesture, RecognizedTouchGesture::Tap { .. });
            self.dispatch_recognized_touch_gesture(gesture, cx);
        }
        if event.phase == crate::TouchPhase::Started {
            self.schedule_long_press_timer(cx);
        } else if self.touch_gestures.pending_long_press().is_none() {
            self.long_press_timer.take();
        }
        // The platform's touch-release handler may inspect the input handler
        // as soon as this dispatch returns (the web platform decides virtual
        // keyboard visibility there, inside the user gesture). Input handlers
        // are registered during draw, so draw now to make them reflect any
        // focus change the tap just caused.
        if tapped && self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
            // This draw is presented by the next frame request.
            self.invalidator.wake_platform();
        }
        if self.touch_gestures.has_momentum() {
            self.schedule_touch_momentum_tick();
        }
    }

    fn dispatch_recognized_touch_gesture(&mut self, gesture: RecognizedTouchGesture, cx: &mut App) {
        match gesture {
            RecognizedTouchGesture::Scroll(scroll_wheel) => {
                self.mouse_position = scroll_wheel.position;
                cx.propagate_event = true;
                self.dispatch_mouse_event(&scroll_wheel, cx);
            }
            RecognizedTouchGesture::Tap { down, up } => {
                self.mouse_position = up.position;
                cx.propagate_event = true;
                self.dispatch_mouse_event(&down, cx);
                cx.propagate_event = true;
                self.dispatch_mouse_event(&up, cx);
            }
            RecognizedTouchGesture::TouchDrag(touch_drag) => {
                self.mouse_position = touch_drag.start_position;
                cx.propagate_event = true;
                self.default_prevented = false;
                let started = touch_drag.phase == crate::TouchPhase::Started;
                self.dispatch_mouse_event(&touch_drag, cx);
                if started {
                    self.touch_gestures
                        .resolve_touch_drag(self.default_prevented);
                }
            }
            RecognizedTouchGesture::LongPress(long_press) => {
                self.mouse_position = if long_press.phase == crate::TouchPhase::Started {
                    long_press.start_position
                } else {
                    long_press.position
                };
                cx.propagate_event = true;
                self.default_prevented = false;
                let started = long_press.phase == crate::TouchPhase::Started;
                let ended = matches!(
                    long_press.phase,
                    crate::TouchPhase::Ended | crate::TouchPhase::Cancelled
                );
                self.dispatch_mouse_event(&long_press, cx);
                if started {
                    let claimed = self.default_prevented;
                    self.touch_gestures.resolve_long_press(claimed);
                    if !claimed {
                        self.long_press_capture = None;
                    }
                }
                if ended {
                    self.long_press_capture = None;
                }
            }
        }
    }

    fn schedule_long_press_timer(&mut self, cx: &mut App) {
        self.long_press_timer.take();
        let Some((touch_id, duration)) = self.touch_gestures.pending_long_press() else {
            return;
        };
        self.long_press_timer = Some(self.spawn(cx, async move |cx| {
            cx.background_executor.timer(duration).await;
            cx.update(move |window, cx| {
                window.long_press_timer.take();
                if let Some(gesture) = window.touch_gestures.offer_long_press(touch_id) {
                    window.dispatch_recognized_touch_gesture(gesture, cx);
                }
            })
            .with_context(|| {
                format!(
                    "handling long-press timer for window {:?}",
                    cx.window_handle().window_id()
                )
            })
            .log_err();
        }));
    }

    fn schedule_touch_momentum_tick(&mut self) {
        self.on_next_frame(|window, cx| {
            if let Some(gesture) = window.touch_gestures.tick_momentum() {
                window.dispatch_recognized_touch_gesture(gesture, cx);
            }
            if window.touch_gestures.has_momentum() {
                window.schedule_touch_momentum_tick();
            }
        });
    }

    fn dispatch_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        self.mouse_hit_test = self.rendered_frame.hit_test(self.mouse_position());

        #[cfg(any(feature = "inspector", debug_assertions))]
        if self.is_inspector_picking(cx) {
            self.reset_cursor_style(cx);
            self.handle_inspector_mouse_event(event, cx);
            // When inspector is picking, all other mouse handling is skipped.
            return;
        }

        let mut mouse_listeners = mem::take(&mut self.rendered_frame.mouse_listeners);

        // Capture phase, events bubble from back to front. Handlers for this phase are used for
        // special purposes, such as detecting events outside of a given Bounds.
        for listener in &mut mouse_listeners {
            let listener = listener.as_mut().unwrap();
            listener.dispatch(event, DispatchPhase::Capture, self, cx);
            if !cx.propagate_event {
                break;
            }
        }

        // Bubble phase, where most normal handlers do their work.
        if cx.propagate_event {
            for listener in mouse_listeners.iter_mut().rev() {
                let listener = listener.as_mut().unwrap();
                listener.dispatch(event, DispatchPhase::Bubble, self, cx);
                if !cx.propagate_event {
                    break;
                }
            }
        }

        self.rendered_frame.mouse_listeners = mouse_listeners;
        self.apply_scroll_bounce(cx);

        if event.is::<MouseUpEvent>() {
            cx.finish_mouse_drag(self);
        } else if event.is::<MouseMoveEvent>() && cx.has_active_drag() {
            self.refresh();
        }

        // Auto-release pointer capture on mouse up
        if event.is::<MouseUpEvent>() && self.captured_hitbox.is_some() {
            self.captured_hitbox = None;
        }

        // Runs after the listeners so that a drag they start takes effect in this event. Resolving
        // the cursor any earlier would briefly select whatever is under the pointer instead.
        self.reset_cursor_style(cx);
    }

    // If modifiers are not excessive (e.g. AltGr), and the input handler is accepting text input,
    // we prefer the text input over bindings.
    fn input_preference(&mut self, event: &dyn Any, cx: &mut App) -> InputPreference {
        let prefer_character_input = event
            .downcast_ref::<KeyDownEvent>()
            .is_some_and(|key_down_event| key_down_event.prefer_character_input);
        if !prefer_character_input {
            return InputPreference::KeyBindings;
        }
        let Some(mut input_handler) = self.platform_window.take_input_handler() else {
            return InputPreference::KeyBindings;
        };
        let accepts_text_input = input_handler.accepts_text_input(self, cx);
        self.platform_window.set_input_handler(input_handler);
        if accepts_text_input {
            InputPreference::CharacterInput
        } else {
            InputPreference::KeyBindings
        }
    }

    fn dispatch_key_event(&mut self, event: &dyn Any, cx: &mut App) {
        if self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
            // This draw is presented by the next frame request.
            self.invalidator.wake_platform();
        }

        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        let mut keystroke: Option<Keystroke> = None;

        if let Some(event) = event.downcast_ref::<ModifiersChangedEvent>() {
            if !self.active.get() {
                self.pending_modifier.reset(event.modifiers);
            } else {
                if event.modifiers.number_of_modifiers() == 0
                    && self.pending_modifier.modifiers.number_of_modifiers() == 1
                    && !self.pending_modifier.saw_other_input
                {
                    let key = match self.pending_modifier.modifiers {
                        modifiers if modifiers.shift => Some("shift"),
                        modifiers if modifiers.control => Some("control"),
                        modifiers if modifiers.alt => Some("alt"),
                        modifiers if modifiers.platform => Some("platform"),
                        modifiers if modifiers.function => Some("function"),
                        _ => None,
                    };
                    if let Some(key) = key {
                        keystroke = Some(Keystroke {
                            key: key.to_string(),
                            key_char: None,
                            modifiers: Modifiers::default(),
                        });
                        if self.last_input_modality != InputModality::Keyboard {
                            self.last_input_modality = InputModality::Keyboard;
                            self.refresh();
                        }
                    }
                }

                if self.pending_modifier.modifiers.number_of_modifiers() == 0
                    && event.modifiers.number_of_modifiers() == 1
                {
                    self.pending_modifier.saw_other_input = false
                } else if event.modifiers.number_of_modifiers() > 1 {
                    self.pending_modifier.saw_other_input = true
                }
                self.pending_modifier.modifiers = event.modifiers
            }
        } else if let Some(key_down_event) = event.downcast_ref::<KeyDownEvent>() {
            keystroke = Some(key_down_event.keystroke.clone());
            if key_down_event.keystroke.key_char.is_some()
                && matches!(
                    cx.cursor_hide_mode,
                    CursorHideMode::OnTyping | CursorHideMode::OnTypingAndAction
                )
            {
                cx.platform.hide_cursor_until_mouse_moves();
            }
        }

        let Some(keystroke) = keystroke else {
            self.finish_dispatch_key_event(
                event,
                None,
                InputPreference::KeyBindings,
                dispatch_path,
                self.context_stack(),
                cx,
            );
            return;
        };

        let input_preference = self.input_preference(event, cx);

        cx.propagate_event = true;
        self.dispatch_keystroke_interceptors(
            &keystroke,
            input_preference,
            self.context_stack(),
            cx,
        );
        if !cx.propagate_event {
            self.finish_dispatch_key_event(
                event,
                Some(&keystroke),
                input_preference,
                dispatch_path,
                self.context_stack(),
                cx,
            );
            return;
        }

        let mut currently_pending = self.pending_input.take().unwrap_or_default();
        if currently_pending.focus.is_some() && currently_pending.focus != self.focus {
            currently_pending = PendingInput::default();
        }

        let match_result = self.rendered_frame.dispatch_tree.dispatch_key(
            currently_pending.keystrokes,
            keystroke.clone(),
            &dispatch_path,
        );

        if !match_result.to_replay.is_empty() {
            self.replay_pending_input(match_result.to_replay, cx);
            cx.propagate_event = true;
        }

        if !match_result.pending.is_empty() {
            let previous_timeout = currently_pending.timeout.take();
            currently_pending.keystrokes = match_result.pending;
            currently_pending.focus = self.focus;

            let text_input_requires_timeout = event
                .downcast_ref::<KeyDownEvent>()
                .filter(|key_down| key_down.keystroke.key_char.is_some())
                .and_then(|_| self.platform_window.take_input_handler())
                .map_or(false, |mut input_handler| {
                    let accepts = input_handler.accepts_text_input(self, cx);
                    self.platform_window.set_input_handler(input_handler);
                    accepts
                });

            let standalone_modifier = matches!(currently_pending.keystrokes.as_slice(), [keystroke] if keystroke.is_modifier_key());
            let needs_timeout = previous_timeout.is_some()
                || match_result.pending_has_binding
                || text_input_requires_timeout
                || standalone_modifier;
            currently_pending.timeout = if needs_timeout {
                match previous_timeout {
                    Some(mut timeout) if timeout.is_paused() => {
                        timeout.reset_duration(PENDING_INPUT_TIMEOUT);
                        Some(timeout)
                    }
                    previous_timeout => {
                        drop(previous_timeout);
                        Some(self.new_pending_input_timeout(PENDING_INPUT_TIMEOUT, cx))
                    }
                }
            } else {
                None
            };
            self.pending_input = Some(currently_pending);
            self.pending_input_changed(cx);
            cx.propagate_event = false;
            return;
        }

        // Interceptors or replayed actions may have changed whether the input handler accepts text.
        let input_preference = self.input_preference(event, cx);
        if input_preference == InputPreference::KeyBindings {
            for binding in match_result.bindings {
                self.dispatch_action_on_node(node_id, binding.action.as_ref(), cx);
                if !cx.propagate_event {
                    self.dispatch_keystroke_observers(
                        &keystroke,
                        input_preference,
                        Some(binding.action.as_ref()),
                        match_result.context_stack,
                        cx,
                    );
                    self.pending_input_changed(cx);
                    return;
                }
            }
        }

        self.finish_dispatch_key_event(
            event,
            Some(&keystroke),
            input_preference,
            dispatch_path,
            match_result.context_stack,
            cx,
        );
        self.pending_input_changed(cx);
    }

    fn new_pending_input_timeout(&self, duration: Duration, cx: &App) -> PendingInputTimeout {
        let (started_at, task) = self.start_pending_input_timeout(duration, cx);
        PendingInputTimeout {
            duration,
            remaining: duration,
            state: PendingInputTimeoutState::Running { started_at, task },
        }
    }

    fn start_pending_input_timeout(&self, remaining: Duration, cx: &App) -> (Instant, Task<()>) {
        let started_at = cx.background_executor().now();
        let task = self.spawn(cx, async move |cx| {
            cx.background_executor.timer(remaining).await;
            cx.update(move |window, cx| window.flush_pending_input(cx))
                .with_context(|| {
                    format!(
                        "handling pending input timeout for window {:?}",
                        cx.window_handle().window_id()
                    )
                })
                .log_err();
        });
        (started_at, task)
    }

    /// Ends a pending multi-key binding as its timeout does, dispatching what
    /// the keys pressed so far are bound to on their own.
    fn flush_pending_input(&mut self, cx: &mut App) {
        let Some(currently_pending) = self
            .pending_input
            .take()
            .filter(|pending| pending.focus == self.focus)
        else {
            return;
        };

        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        let to_replay = self
            .rendered_frame
            .dispatch_tree
            .flush_dispatch(currently_pending.keystrokes, &dispatch_path);

        self.pending_input_changed(cx);
        self.replay_pending_input(to_replay, cx)
    }

    fn finish_dispatch_key_event(
        &mut self,
        event: &dyn Any,
        recognized_keystroke: Option<&Keystroke>,
        input_preference: InputPreference,
        dispatch_path: SmallVec<[DispatchNodeId; 32]>,
        context_stack: Vec<KeyContext>,
        cx: &mut App,
    ) {
        self.dispatch_key_down_up_event(event, &dispatch_path, cx);
        if !cx.propagate_event {
            return;
        }

        self.dispatch_modifiers_changed_event(event, &dispatch_path, cx);
        if !cx.propagate_event {
            return;
        }

        if let Some(keystroke) = recognized_keystroke {
            self.dispatch_keystroke_observers(keystroke, input_preference, None, context_stack, cx);
        }
    }

    pub(crate) fn pending_input_changed(&mut self, cx: &mut App) {
        self.pending_input_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    fn defer_pending_input_changed(&self, cx: &mut App) {
        // Avoid re-entrant entity updates by deferring observer notifications to the end of the
        // current effect cycle, and only for this window.
        let window_handle = self.handle;
        cx.defer(move |cx| {
            window_handle
                .update(cx, |_, window, cx| {
                    window.pending_input_changed(cx);
                })
                .ok();
        });
    }

    fn dispatch_key_down_up_event(
        &mut self,
        event: &dyn Any,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
        cx: &mut App,
    ) {
        // Capture phase
        for node_id in dispatch_path {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);

            for key_listener in node.key_listeners.clone() {
                key_listener(event, DispatchPhase::Capture, self, cx);
                if !cx.propagate_event {
                    return;
                }
            }
        }

        // Bubble phase
        for node_id in dispatch_path.iter().rev() {
            // Handle low level key events
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for key_listener in node.key_listeners.clone() {
                key_listener(event, DispatchPhase::Bubble, self, cx);
                if !cx.propagate_event {
                    return;
                }
            }
        }
    }

    fn dispatch_modifiers_changed_event(
        &mut self,
        event: &dyn Any,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
        cx: &mut App,
    ) {
        let Some(event) = event.downcast_ref::<ModifiersChangedEvent>() else {
            return;
        };
        for node_id in dispatch_path.iter().rev() {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for listener in node.modifiers_changed_listeners.clone() {
                listener(event, self, cx);
                if !cx.propagate_event {
                    return;
                }
            }
        }
    }

    /// Determine whether a potential multi-stroke key binding is in progress on this window.
    pub fn has_pending_keystrokes(&self) -> bool {
        self.pending_input().is_some()
    }

    #[cfg(test)]
    pub(crate) fn pending_input_is_none(&self) -> bool {
        self.pending_input.is_none()
    }

    pub(crate) fn clear_pending_keystrokes(&mut self, cx: &mut App) {
        if self.pending_input.take().is_some() {
            self.defer_pending_input_changed(cx);
        }
    }

    /// Returns pending input that can still complete a multi-stroke key binding. Input left over
    /// from a previous focus can never complete one.
    pub fn pending_input(&self) -> Option<PendingInputStatus<'_>> {
        self.pending_input
            .as_ref()
            .filter(|pending_input| pending_input.focus == self.focus)
            .map(|pending_input| PendingInputStatus {
                keystrokes: pending_input.keystrokes.as_slice(),
                timeout: pending_input
                    .timeout
                    .as_ref()
                    .map(PendingInputTimeout::status),
            })
    }

    /// Pauses or resumes the current pending input timeout on behalf of `owner`.
    ///
    /// A paused timeout resumes automatically if `owner` is released. Returns whether the timeout
    /// state changed. A timeout paused by one owner cannot be resumed by another.
    pub fn set_pending_input_timeout_paused<T: 'static>(
        &mut self,
        owner: &Entity<T>,
        paused: bool,
        cx: &mut App,
    ) -> bool {
        let owner_id = owner.entity_id();
        if !paused {
            return self.resume_pending_input_timeout(owner_id, cx);
        }

        let timeout = self
            .pending_input
            .as_ref()
            .filter(|pending_input| pending_input.focus == self.focus)
            .and_then(|pending_input| pending_input.timeout.as_ref());
        let Some(timeout) = timeout else {
            return false;
        };
        if timeout.is_paused() {
            return false;
        }

        let release_subscription = self.observe_release(owner, cx, move |_, window, cx| {
            window.resume_pending_input_timeout(owner_id, cx);
        });
        let now = cx.background_executor().now();
        let changed = self
            .pending_input
            .as_mut()
            .filter(|pending_input| pending_input.focus == self.focus)
            .and_then(|pending_input| pending_input.timeout.as_mut())
            .is_some_and(|timeout| {
                timeout.pause(
                    PendingInputTimeoutPause {
                        owner_id,
                        _release_subscription: release_subscription,
                    },
                    now,
                )
            });

        if changed {
            self.defer_pending_input_changed(cx);
        }
        changed
    }

    fn resume_pending_input_timeout(&mut self, owner_id: EntityId, cx: &mut App) -> bool {
        let Some(remaining) = self
            .pending_input
            .as_ref()
            .and_then(|pending_input| pending_input.timeout.as_ref())
            .filter(|timeout| timeout.pause_owner_id() == Some(owner_id))
            .map(|timeout| timeout.remaining)
        else {
            return false;
        };

        let (started_at, task) = self.start_pending_input_timeout(remaining, cx);
        let changed = self
            .pending_input
            .as_mut()
            .and_then(|pending_input| pending_input.timeout.as_mut())
            .is_some_and(|timeout| timeout.resume(owner_id, started_at, task));

        if changed {
            self.defer_pending_input_changed(cx);
        }
        changed
    }

    /// Returns the currently pending input keystrokes that might result in a multi-stroke key binding.
    pub fn pending_input_keystrokes(&self) -> Option<&[Keystroke]> {
        self.pending_input()
            .map(|pending_input| pending_input.keystrokes())
    }

    fn replay_pending_input(&mut self, replays: SmallVec<[Replay; 1]>, cx: &mut App) {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        'replay: for replay in replays {
            let event = KeyDownEvent {
                keystroke: replay.keystroke.clone(),
                is_held: false,
                prefer_character_input: true,
            };

            cx.propagate_event = true;
            for binding in replay.bindings {
                self.dispatch_action_on_node(node_id, binding.action.as_ref(), cx);
                if !cx.propagate_event {
                    self.dispatch_keystroke_observers(
                        &replay.keystroke,
                        InputPreference::KeyBindings,
                        Some(binding.action.as_ref()),
                        Vec::default(),
                        cx,
                    );
                    continue 'replay;
                }
            }

            self.dispatch_key_down_up_event(&event, &dispatch_path, cx);
            if !cx.propagate_event {
                continue 'replay;
            }
            if let Some(input) = replay.keystroke.key_char.as_ref().cloned()
                && let Some(mut input_handler) = self.platform_window.take_input_handler()
            {
                input_handler.dispatch_input(&input, self, cx);
                self.platform_window.set_input_handler(input_handler)
            }
        }
    }

    fn focus_node_id_in_rendered_frame(&self, focus_id: Option<FocusId>) -> DispatchNodeId {
        focus_id
            .and_then(|focus_id| {
                self.rendered_frame
                    .dispatch_tree
                    .focusable_node_id(focus_id)
            })
            .unwrap_or_else(|| self.rendered_frame.dispatch_tree.root_node_id())
    }

    fn dispatch_action_on_node(
        &mut self,
        node_id: DispatchNodeId,
        action: &dyn Action,
        cx: &mut App,
    ) {
        self.dispatch_action_on_node_inner(node_id, action, cx);

        if !cx.propagate_event
            && cx.cursor_hide_mode == CursorHideMode::OnTypingAndAction
            && self.last_input_was_keyboard()
        {
            cx.platform.hide_cursor_until_mouse_moves();
        }
    }

    fn dispatch_action_on_node_inner(
        &mut self,
        node_id: DispatchNodeId,
        action: &dyn Action,
        cx: &mut App,
    ) {
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        // Capture phase for global actions.
        cx.propagate_event = true;
        if let Some(mut global_listeners) = cx
            .global_action_listeners
            .remove(&action.as_any().type_id())
        {
            for listener in &global_listeners {
                #[cfg(feature = "profiler")]
                self.window_profiler.begin_action_handler(action, cx);
                listener(action.as_any(), DispatchPhase::Capture, cx);
                #[cfg(feature = "profiler")]
                self.window_profiler.end_action_handler();
                if !cx.propagate_event {
                    break;
                }
            }

            global_listeners.extend(
                cx.global_action_listeners
                    .remove(&action.as_any().type_id())
                    .unwrap_or_default(),
            );

            cx.global_action_listeners
                .insert(action.as_any().type_id(), global_listeners);
        }

        if !cx.propagate_event {
            return;
        }

        // Capture phase for window actions.
        for node_id in &dispatch_path {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for DispatchActionListener {
                action_type,
                listener,
            } in node.action_listeners.clone()
            {
                let any_action = action.as_any();
                if action_type == any_action.type_id() {
                    #[cfg(feature = "profiler")]
                    self.window_profiler.begin_action_handler(action, cx);
                    listener(any_action, DispatchPhase::Capture, self, cx);
                    #[cfg(feature = "profiler")]
                    self.window_profiler.end_action_handler();

                    if !cx.propagate_event {
                        return;
                    }
                }
            }
        }

        // Bubble phase for window actions.
        for node_id in dispatch_path.iter().rev() {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for DispatchActionListener {
                action_type,
                listener,
            } in node.action_listeners.clone()
            {
                let any_action = action.as_any();
                if action_type == any_action.type_id() {
                    cx.propagate_event = false; // Actions stop propagation by default during the bubble phase
                    #[cfg(feature = "profiler")]
                    self.window_profiler.begin_action_handler(action, cx);
                    listener(any_action, DispatchPhase::Bubble, self, cx);
                    #[cfg(feature = "profiler")]
                    self.window_profiler.end_action_handler();

                    if !cx.propagate_event {
                        return;
                    }
                }
            }
        }

        // Bubble phase for global actions.
        if let Some(mut global_listeners) = cx
            .global_action_listeners
            .remove(&action.as_any().type_id())
        {
            for listener in global_listeners.iter().rev() {
                cx.propagate_event = false; // Actions stop propagation by default during the bubble phase

                #[cfg(feature = "profiler")]
                self.window_profiler.begin_action_handler(action, cx);
                listener(action.as_any(), DispatchPhase::Bubble, cx);
                #[cfg(feature = "profiler")]
                self.window_profiler.end_action_handler();
                if !cx.propagate_event {
                    break;
                }
            }

            global_listeners.extend(
                cx.global_action_listeners
                    .remove(&action.as_any().type_id())
                    .unwrap_or_default(),
            );

            cx.global_action_listeners
                .insert(action.as_any().type_id(), global_listeners);
        }
    }

    /// Register the given handler to be invoked whenever the global of the given type
    /// is updated.
    pub fn observe_global<G: Global>(
        &mut self,
        cx: &mut App,
        f: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        let window_handle = self.handle;
        let (subscription, activate) = cx.global_observers.insert_pending(
            TypeId::of::<G>(),
            Box::new(move |cx| {
                window_handle
                    .update(cx, |_, window, cx| f(window, cx))
                    .is_ok()
            }),
        );
        cx.defer(move |_| activate());
        subscription
    }

    /// Focus the current window and bring it to the foreground at the platform level.
    pub fn activate_window(&self) {
        self.platform_window.activate();
    }

    /// Requests that the operating system draw attention to this window.
    pub fn request_attention(&self) {
        self.platform_window.request_attention();
    }

    /// Minimize the current window at the platform level.
    pub fn minimize_window(&self) {
        self.platform_window.minimize();
    }

    /// Toggle full screen status on the current window at the platform level.
    pub fn toggle_fullscreen(&self) {
        self.platform_window.toggle_fullscreen();
    }

    /// Toggle simple (borderless) fullscreen, where the window covers the entire
    /// screen including the menu bar and, on notched displays, the area around the
    /// notch. Unlike [`Window::toggle_fullscreen`], this does not move the window
    /// into its own Mission Control space. Only has an effect on macOS.
    pub fn toggle_simple_fullscreen(&self) {
        self.platform_window.toggle_simple_fullscreen();
    }

    /// Updates the IME panel position suggestions for languages like japanese, chinese.
    pub fn invalidate_character_coordinates(&self) {
        self.on_next_frame(|window, cx| {
            if let Some(mut input_handler) = window.platform_window.take_input_handler() {
                if let Some(bounds) = input_handler.selected_bounds(window, cx) {
                    window.platform_window.update_ime_position(bounds);
                }
                window.platform_window.set_input_handler(input_handler);
            }
        });
    }

    /// Opens this window's native print dialog for an immutable PDF snapshot.
    ///
    /// Dropping the returned receiver requests cancellation. The platform retains
    /// native resources until completion; callers should distinguish cancellation
    /// from failure and never infer physical paper output from submission.
    pub fn print_pdf(&self, options: crate::PrintPdfOptions) -> oneshot::Receiver<anyhow::Result<crate::PrintOutcome>> {
        if let Err(error) = options.validate() {
            let (sender, receiver) = oneshot::channel();
            if sender.send(Err(error)).is_err() { log::debug!("Print receiver closed before input validation finished"); }
            return receiver;
        }
        self.platform_window.print_pdf(options)
    }

    /// Present a platform dialog.
    /// The provided message will be presented, along with buttons for each answer.
    /// When a button is clicked, the returned Receiver will receive the index of the clicked button.
    pub fn prompt<T>(
        &mut self,
        level: PromptLevel,
        message: &str,
        detail: Option<&str>,
        answers: &[T],
        cx: &mut App,
    ) -> oneshot::Receiver<usize>
    where
        T: Clone + Into<PromptButton>,
    {
        let prompt_builder = cx.prompt_builder.take();
        let Some(prompt_builder) = prompt_builder else {
            unreachable!("Re-entrant window prompting is not supported by GPUI");
        };

        let answers = answers
            .iter()
            .map(|answer| answer.clone().into())
            .collect::<Vec<_>>();

        let receiver = match &prompt_builder {
            PromptBuilder::Default => self
                .platform_window
                .prompt(level, message, detail, &answers)
                .unwrap_or_else(|| {
                    self.build_custom_prompt(&prompt_builder, level, message, detail, &answers, cx)
                }),
            PromptBuilder::Custom(_) => {
                self.build_custom_prompt(&prompt_builder, level, message, detail, &answers, cx)
            }
        };

        cx.prompt_builder = Some(prompt_builder);

        receiver
    }

    fn build_custom_prompt(
        &mut self,
        prompt_builder: &PromptBuilder,
        level: PromptLevel,
        message: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
        cx: &mut App,
    ) -> oneshot::Receiver<usize> {
        let (sender, receiver) = oneshot::channel();
        let handle = PromptHandle::new(sender);
        let handle = (prompt_builder)(level, message, detail, answers, handle, self, cx);
        self.prompt = Some(handle);
        receiver
    }

    /// Returns whether a prompt rendered by GPUI is currently active in this window.
    ///
    /// This is only true for prompts rendered in the window (see
    /// [`App::set_prompt_builder`]), not for platform-native prompt dialogs.
    pub fn has_active_prompt(&self) -> bool {
        self.prompt.is_some()
    }

    /// Returns the current context stack.
    pub fn context_stack(&self) -> Vec<KeyContext> {
        self.note_actions_read();
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree
            .dispatch_path(node_id)
            .iter()
            .filter_map(move |&node_id| dispatch_tree.node(node_id).context.clone())
            .collect()
    }

    /// Returns all available actions for the focused element.
    pub fn available_actions(&self, cx: &App) -> Vec<Box<dyn Action>> {
        self.note_actions_read();
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let mut actions = self.rendered_frame.dispatch_tree.available_actions(node_id);
        for action_type in cx.global_action_listeners.keys() {
            if let Err(ix) = actions.binary_search_by_key(action_type, |a| a.as_any().type_id()) {
                let action = cx.actions.build_action_type(action_type).ok();
                if let Some(action) = action {
                    actions.insert(ix, action);
                }
            }
        }
        actions
    }

    /// Returns key bindings that invoke an action on the currently focused element. Bindings are
    /// returned in the order they were added. For display, the last binding should take precedence.
    pub fn bindings_for_action(&self, action: &dyn Action) -> Vec<KeyBinding> {
        self.note_actions_read();
        self.rendered_frame
            .dispatch_tree
            .bindings_for_action(action, &self.rendered_frame.dispatch_tree.context_stack)
    }

    /// Returns the highest precedence key binding that invokes an action on the currently focused
    /// element. This is more efficient than getting the last result of `bindings_for_action`.
    pub fn highest_precedence_binding_for_action(&self, action: &dyn Action) -> Option<KeyBinding> {
        self.note_actions_read();
        self.rendered_frame
            .dispatch_tree
            .highest_precedence_binding_for_action(
                action,
                &self.rendered_frame.dispatch_tree.context_stack,
            )
    }

    /// Returns the key bindings for an action in a context.
    pub fn bindings_for_action_in_context(
        &self,
        action: &dyn Action,
        context: KeyContext,
    ) -> Vec<KeyBinding> {
        self.note_actions_read();
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree.bindings_for_action(action, &[context])
    }

    /// Returns the highest precedence key binding for an action in a context. This is more
    /// efficient than getting the last result of `bindings_for_action_in_context`.
    pub fn highest_precedence_binding_for_action_in_context(
        &self,
        action: &dyn Action,
        context: KeyContext,
    ) -> Option<KeyBinding> {
        self.note_actions_read();
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree.highest_precedence_binding_for_action(action, &[context])
    }

    /// Returns any bindings that would invoke an action on the given focus handle if it were
    /// focused. Bindings are returned in the order they were added. For display, the last binding
    /// should take precedence.
    pub fn bindings_for_action_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
    ) -> Vec<KeyBinding> {
        self.note_actions_read();
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let Some(context_stack) = self.context_stack_for_focus_handle(focus_handle) else {
            return vec![];
        };
        dispatch_tree.bindings_for_action(action, &context_stack)
    }

    /// Returns the highest precedence key binding that would invoke an action on the given focus
    /// handle if it were focused. This is more efficient than getting the last result of
    /// `bindings_for_action_in`.
    pub fn highest_precedence_binding_for_action_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
    ) -> Option<KeyBinding> {
        self.note_actions_read();
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let context_stack = self.context_stack_for_focus_handle(focus_handle)?;
        dispatch_tree.highest_precedence_binding_for_action(action, &context_stack)
    }

    /// Find the bindings that can follow the current input sequence for the current context stack.
    pub fn possible_bindings_for_input(&self, input: &[Keystroke]) -> Vec<KeyBinding> {
        self.note_actions_read();
        self.rendered_frame
            .dispatch_tree
            .possible_next_bindings_for_input(input, &self.context_stack())
    }

    fn context_stack_for_focus_handle(
        &self,
        focus_handle: &FocusHandle,
    ) -> Option<Vec<KeyContext>> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let node_id = dispatch_tree.focusable_node_id(focus_handle.id)?;
        let context_stack: Vec<_> = dispatch_tree
            .dispatch_path(node_id)
            .into_iter()
            .filter_map(|node_id| dispatch_tree.node(node_id).context.clone())
            .collect();
        Some(context_stack)
    }

    /// Returns a generic event listener that invokes the given listener with the view and context associated with the given view handle.
    pub fn listener_for<T: 'static, E>(
        &self,
        view: &Entity<T>,
        f: impl Fn(&mut T, &E, &mut Window, &mut Context<T>) + 'static,
    ) -> impl Fn(&E, &mut Window, &mut App) + 'static {
        let view = view.downgrade();
        move |e: &E, window: &mut Window, cx: &mut App| {
            view.update(cx, |view, cx| f(view, e, window, cx)).ok();
        }
    }

    /// Returns a generic handler that invokes the given handler with the view and context associated with the given view handle.
    pub fn handler_for<E: 'static, Callback: Fn(&mut E, &mut Window, &mut Context<E>) + 'static>(
        &self,
        entity: &Entity<E>,
        f: Callback,
    ) -> impl Fn(&mut Window, &mut App) + 'static {
        let entity = entity.downgrade();
        move |window: &mut Window, cx: &mut App| {
            entity.update(cx, |entity, cx| f(entity, window, cx)).ok();
        }
    }

    /// Register a callback that can interrupt the closing of the current window based the returned boolean.
    /// If the callback returns false, the window won't be closed.
    pub fn on_window_should_close(
        &self,
        cx: &App,
        f: impl Fn(&mut Window, &mut App) -> bool + 'static,
    ) {
        let mut cx = self.to_async(cx);
        self.platform_window.on_should_close(Box::new(move || {
            cx.update(|window, cx| f(window, cx)).unwrap_or(true)
        }))
    }

    /// Register an action listener on this node for the next frame. The type of action
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using action handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_action(
        &mut self,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.next_frame
            .dispatch_tree
            .on_action(action_type, Rc::new(listener));
    }

    /// Register a capturing action listener on this node for the next frame if the condition is true.
    /// The type of action is determined by the first parameter of the given listener. When the next
    /// frame is rendered the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using action handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_action_when(
        &mut self,
        condition: bool,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        if condition {
            self.next_frame
                .dispatch_tree
                .on_action(action_type, Rc::new(listener));
        }
    }

    /// Read information about the GPU backing this window.
    /// Currently returns None on Mac and Windows.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.platform_window.gpu_specs()
    }

    /// Perform titlebar double-click action.
    /// This is macOS specific.
    pub fn titlebar_double_click(&self) {
        self.platform_window
            .titlebar_double_click(self.is_resizable, self.is_minimizable);
    }

    /// Gets the window's title at the platform level.
    /// This is macOS specific.
    pub fn window_title(&self) -> String {
        self.platform_window.get_title()
    }

    /// Returns a list of all tabbed windows and their titles.
    /// This is macOS specific.
    pub fn tabbed_windows(&self) -> Option<Vec<SystemWindowTab>> {
        self.platform_window.tabbed_windows()
    }

    /// Returns the tab bar visibility.
    /// This is macOS specific.
    pub fn tab_bar_visible(&self) -> bool {
        self.platform_window.tab_bar_visible()
    }

    /// Merges all open windows into a single tabbed window.
    /// This is macOS specific.
    pub fn merge_all_windows(&self) {
        self.platform_window.merge_all_windows()
    }

    /// Moves the tab to a new containing window.
    /// This is macOS specific.
    pub fn move_tab_to_new_window(&self) {
        self.platform_window.move_tab_to_new_window()
    }

    /// Shows or hides the window tab overview.
    /// This is macOS specific.
    pub fn toggle_window_tab_overview(&self) {
        self.platform_window.toggle_window_tab_overview()
    }

    /// Sets the tabbing identifier for the window.
    /// This is macOS specific.
    pub fn set_tabbing_identifier(&self, tabbing_identifier: Option<String>) {
        self.platform_window
            .set_tabbing_identifier(tabbing_identifier)
    }

    /// Request the OS to play an alert sound. On some platforms this is associated
    /// with the window, for others it's just a simple global function call.
    pub fn play_system_bell(&self) {
        self.platform_window.play_system_bell()
    }

    /// Returns whether accessibility support is enabled for this window.
    ///
    /// This is false when the app was created with [`crate::Application::new_inaccessible`].
    /// Unlike [`Self::is_a11y_active`], this does not depend on whether assistive
    /// technology is currently connected, so it can be used to gate subscriptions
    /// that are only needed for accessibility.
    pub fn is_a11y_enabled(&self) -> bool {
        self.a11y.is_enabled()
    }

    /// Returns whether accessibility features are active for this frame,
    /// i.e. whether assistive technology (such as a screen reader) is
    /// connected and an accessibility tree is being built.
    ///
    /// Use this to skip computing data during rendering that is only
    /// observable through the accessibility tree. When accessibility is
    /// activated, a redraw is forced, so gated work is recomputed before the
    /// next tree update is sent to the platform.
    ///
    /// See the [accessibility guide](https://gpui.rs/docs/app/accessibility/) for an overview.
    pub fn is_a11y_active(&self) -> bool {
        self.a11y.is_active()
    }

    /// Debug representation of the last frame's accessibility information.
    pub fn debug_a11y_tree_json(&self) -> Option<String> {
        self.a11y.debug_tree_json()
    }

    /// Register a listener for an accessibility action on a specific node.
    /// The listener will be called when a screen reader requests the given
    /// action on the node identified by `node_id`.
    ///
    /// See the [accessibility guide](https://gpui.rs/docs/app/accessibility/) for an overview.
    pub fn on_a11y_action(
        &mut self,
        node_id: accesskit::NodeId,
        action: accesskit::Action,
        listener: impl FnMut(Option<&accesskit::ActionData>, &mut Window, &mut App) + 'static,
    ) {
        self.a11y.nodes.log.action(node_id, action);
        self.a11y
            .action_listeners
            .entry(node_id)
            .or_default()
            .push((action, Box::new(listener)));
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn handle_a11y_action(&mut self, request: accesskit::ActionRequest, cx: &mut App) {
        // Take listeners out temporarily so the closures can borrow Window
        // mutably, then restore them afterward.
        if let Some(mut listeners) = self.a11y.action_listeners.remove(&request.target_node) {
            let extra_data = request.data.as_ref();
            let mut matched = false;
            for (action, listener) in &mut listeners {
                if *action == request.action {
                    listener(extra_data, self, cx);
                    matched = true;
                }
            }
            self.a11y
                .action_listeners
                .insert(request.target_node, listeners);
            if matched {
                return;
            }
        }

        // Fall back to built-in action handling.
        match request.action {
            accesskit::Action::Click => {
                if let Some(bounds) = self.a11y.node_bounds.get(&request.target_node).copied() {
                    let center = bounds.center();
                    let mouse_down = PlatformInput::MouseDown(crate::MouseDownEvent {
                        button: MouseButton::Left,
                        position: center,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    });
                    let mouse_up = PlatformInput::MouseUp(MouseUpEvent {
                        button: MouseButton::Left,
                        position: center,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    });
                    self.dispatch_event(mouse_down, cx);
                    self.dispatch_event(mouse_up, cx);
                }
            }
            accesskit::Action::Focus => {
                if let Some(focus_id) = self.a11y.focus_ids.get(&request.target_node).copied()
                    && let Some(handle) = FocusHandle::for_id(focus_id, &cx.focus_handles)
                {
                    self.focus(&handle, cx);
                }
            }
            accesskit::Action::Blur => {
                self.blur(cx);
            }
            _ => {
                log::debug!(
                    "Unhandled a11y action: {:?} on {:?}",
                    request.action,
                    request.target_node
                );
            }
        }
    }

    /// Toggles the inspector mode on this window.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn toggle_inspector(&mut self, cx: &mut App) {
        self.inspector = match self.inspector {
            None => Some(cx.new(|_| Inspector::new())),
            Some(_) => {
                self.rendered_frame.next_inspector_instance_ids = FxHashMap::default();
                self.rendered_frame.inspector_hitboxes = FxHashMap::default();
                self.next_frame.next_inspector_instance_ids = FxHashMap::default();
                self.next_frame.inspector_hitboxes = FxHashMap::default();
                None
            }
        };
        self.refresh();
    }

    /// Returns true if the window is in inspector mode.
    pub fn is_inspector_picking(&self, _cx: &App) -> bool {
        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            if let Some(inspector) = &self.inspector {
                return inspector.read(_cx).is_picking();
            }
        }
        false
    }

    /// Executes the provided function with mutable access to an inspector state.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn with_inspector_state<T: 'static, R>(
        &mut self,
        inspector_id: Option<&crate::InspectorElementId>,
        cx: &mut App,
        f: impl FnOnce(&mut Option<T>, &mut Self) -> R,
    ) -> Option<R> {
        let inspector_id = inspector_id?;
        let inspector = self.inspector.as_ref()?;
        if inspector.read(cx).active_element_id() != Some(inspector_id) {
            return None;
        }
        let inspector = inspector.clone();
        Some(inspector.update(cx, |inspector, _cx| {
            inspector.with_active_element_state(self, f)
        }))
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) fn inspector_enabled(&self) -> bool {
        self.inspector.is_some()
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) fn build_inspector_element_id(
        &mut self,
        path: crate::InspectorElementPath,
    ) -> crate::InspectorElementId {
        self.invalidator.debug_assert_paint_or_prepaint();
        let path = Rc::new(path);
        let next_instance_id = self
            .next_frame
            .next_inspector_instance_ids
            .entry(path.clone())
            .or_insert(0);
        let instance_id = *next_instance_id;
        *next_instance_id += 1;
        crate::InspectorElementId { path, instance_id }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn prepaint_inspector(&mut self, inspector_width: Pixels, cx: &mut App) -> Option<AnyElement> {
        if let Some(inspector) = self.inspector.take() {
            let mut inspector_element = AnyView::from(inspector.clone()).into_any_element();
            inspector_element.prepaint_as_root(
                point(self.viewport_size.width - inspector_width, px(0.0)),
                size(inspector_width, self.viewport_size.height).into(),
                self,
                cx,
            );
            self.inspector = Some(inspector);
            Some(inspector_element)
        } else {
            None
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn paint_inspector(&mut self, inspector_element: Option<AnyElement>, cx: &mut App) {
        if let Some(mut inspector_element) = inspector_element {
            inspector_element.paint(self, cx);
        };
    }

    /// Registers a hitbox that can be used for inspector picking mode, allowing users to select and
    /// inspect UI elements by clicking on them.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn insert_inspector_hitbox(
        &mut self,
        hitbox_id: HitboxId,
        inspector_id: Option<&crate::InspectorElementId>,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint_or_prepaint();
        if !self.is_inspector_picking(cx) {
            return;
        }
        if let Some(inspector_id) = inspector_id {
            self.next_frame
                .inspector_hitboxes
                .insert(hitbox_id, inspector_id.clone());
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn paint_inspector_hitbox(&mut self, cx: &App) {
        if let Some(inspector) = self.inspector.as_ref() {
            let inspector = inspector.read(cx);
            if let Some((hitbox_id, _)) = self.hovered_inspector_hitbox(inspector, &self.next_frame)
                && let Some(hitbox) = self
                    .next_frame
                    .hitboxes
                    .iter()
                    .find(|hitbox| hitbox.id == hitbox_id)
            {
                self.paint_quad(crate::fill(hitbox.bounds, crate::rgba(0x61afef4d)));
            }
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn handle_inspector_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        let Some(inspector) = self.inspector.clone() else {
            return;
        };
        if event.downcast_ref::<MouseMoveEvent>().is_some() {
            inspector.update(cx, |inspector, _cx| {
                if let Some((_, inspector_id)) =
                    self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                {
                    inspector.hover(inspector_id, self);
                }
            });
        } else if event.downcast_ref::<crate::MouseDownEvent>().is_some() {
            inspector.update(cx, |inspector, _cx| {
                if let Some((_, inspector_id)) =
                    self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                {
                    inspector.select(inspector_id, self);
                }
            });
        } else if let Some(event) = event.downcast_ref::<crate::ScrollEvent>() {
            // This should be kept in sync with SCROLL_LINES in x11 platform.
            const SCROLL_LINES: f32 = 3.0;
            const SCROLL_PIXELS_PER_LAYER: f32 = 36.0;
            let delta_y = event
                .delta
                .pixel_delta(px(SCROLL_PIXELS_PER_LAYER / SCROLL_LINES))
                .y;
            inspector.update(cx, |inspector, _cx| {
                if let Some(depth) = inspector.pick_depth.as_mut() {
                    *depth += f32::from(delta_y) / SCROLL_PIXELS_PER_LAYER;
                    let max_depth = self.mouse_hit_test.ids.len() as f32 - 0.5;
                    if *depth < 0.0 {
                        *depth = 0.0;
                    } else if *depth > max_depth {
                        *depth = max_depth;
                    }
                    if let Some((_, inspector_id)) =
                        self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                    {
                        inspector.set_active_element_id(inspector_id, self);
                    }
                }
            });
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn hovered_inspector_hitbox(
        &self,
        inspector: &Inspector,
        frame: &Frame,
    ) -> Option<(HitboxId, crate::InspectorElementId)> {
        if let Some(pick_depth) = inspector.pick_depth {
            let depth = (pick_depth as i64).try_into().unwrap_or(0);
            let max_skipped = self.mouse_hit_test.ids.len().saturating_sub(1);
            let skip_count = (depth as usize).min(max_skipped);
            for hitbox_id in self.mouse_hit_test.ids.iter().skip(skip_count) {
                if let Some(inspector_id) = frame.inspector_hitboxes.get(hitbox_id) {
                    return Some((*hitbox_id, inspector_id.clone()));
                }
            }
        }
        None
    }

    /// For testing: set the current modifier keys state.
    /// This does not generate any events.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
    }

    /// For testing: set the cursor position without generating input events.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_mouse_position(&mut self, position: Point<Pixels>) {
        self.mouse_position = position;
    }

    /// For testing: simulate a mouse move event to the given position.
    /// This dispatches the event through the normal event handling path,
    /// which will trigger hover states and tooltips.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_mouse_move(&mut self, position: Point<Pixels>, cx: &mut App) {
        let event = PlatformInput::MouseMove(MouseMoveEvent {
            position,
            modifiers: self.modifiers,
            pressed_button: None,
        });
        let _ = self.dispatch_event(event, cx);
    }

    #[inline(never)]
    fn take_element_state(
        &mut self,
        global_id: &GlobalElementId,
        state_type: TypeId,
    ) -> ((GlobalElementId, TypeId), Option<ElementStateBox>) {
        let key = (global_id.clone(), state_type);
        self.next_frame.accessed_element_states.push(key.clone());
        let state = self
            .next_frame
            .element_states
            .remove(&key)
            .or_else(|| self.rendered_frame.element_states.remove(&key));
        (key, state)
    }

    #[inline(never)]
    fn insert_element_state(
        &mut self,
        key: (GlobalElementId, TypeId),
        state: ElementStateBox,
    ) -> Option<ElementStateBox> {
        self.next_frame.element_states.insert(key, state)
    }

    #[inline(never)]
    fn observe_keyed_state<S: 'static>(state: &Entity<S>, current_view: EntityId, cx: &mut App) {
        cx.observe(state, move |_, cx| {
            cx.notify(current_view);
        })
        .detach();
    }
}

// #[derive(Clone, Copy, Eq, PartialEq, Hash)]
slotmap::new_key_type! {
    /// A unique identifier for a window.
    pub struct WindowId;
}

impl WindowId {
    /// Converts this window ID to a `u64`.
    pub fn as_u64(&self) -> u64 {
        self.0.as_ffi()
    }
}

impl From<u64> for WindowId {
    fn from(value: u64) -> Self {
        WindowId(slotmap::KeyData::from_ffi(value))
    }
}

/// A handle to a window with a specific root view type.
/// Note that this does not keep the window alive on its own.
#[derive(Deref, DerefMut)]
pub struct WindowHandle<V> {
    #[deref]
    #[deref_mut]
    pub(crate) any_handle: AnyWindowHandle,
    state_type: PhantomData<fn(V) -> V>,
}

impl<V> Debug for WindowHandle<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowHandle")
            .field("any_handle", &self.any_handle.id.as_u64())
            .finish()
    }
}

impl<V: 'static + Render> WindowHandle<V> {
    /// Creates a new handle from a window ID.
    /// This does not check if the root type of the window is `V`.
    pub fn new(id: WindowId) -> Self {
        WindowHandle {
            any_handle: AnyWindowHandle {
                id,
                state_type: TypeId::of::<V>(),
                root_entity_type_name: std::any::type_name::<V>(),
            },
            state_type: PhantomData,
        }
    }

    /// Get the root view out of this window.
    ///
    /// This will fail if the window is closed or if the root view's type does not match `V`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn root<C>(&self, cx: &mut C) -> Result<Entity<V>>
    where
        C: AppContext,
    {
        cx.update_window(self.any_handle, |root_view, _, _| {
            root_view
                .downcast::<V>()
                .map_err(|_| anyhow!("the type of the window's root view has changed"))
        })?
    }

    /// Updates the root view of this window.
    ///
    /// This will fail if the window has been closed or if the root view's type does not match
    #[track_caller]
    pub fn update<C, R>(
        &self,
        cx: &mut C,
        update: impl FnOnce(&mut V, &mut Window, &mut Context<V>) -> R,
    ) -> Result<R>
    where
        C: AppContext,
    {
        cx.update_window(self.any_handle, |root_view, window, cx| {
            let view = root_view
                .downcast::<V>()
                .map_err(|_| anyhow!("the type of the window's root view has changed"))?;

            Ok(view.update(cx, |view, cx| update(view, window, cx)))
        })?
    }

    /// Read the root view out of this window.
    ///
    /// This will fail if the window is closed or if the root view's type does not match `V`.
    pub fn read<'a>(&self, cx: &'a App) -> Result<&'a V> {
        let x = cx
            .windows
            .get(self.id)
            .and_then(|window| {
                window
                    .as_deref()
                    .and_then(|window| window.root.clone())
                    .map(|root_view| root_view.downcast::<V>())
            })
            .context("window not found")?
            .map_err(|_| anyhow!("the type of the window's root view has changed"))?;

        Ok(x.read(cx))
    }

    /// Read the root view out of this window, with a callback
    ///
    /// This will fail if the window is closed or if the root view's type does not match `V`.
    pub fn read_with<C, R>(&self, cx: &C, read_with: impl FnOnce(&V, &App) -> R) -> Result<R>
    where
        C: AppContext,
    {
        cx.read_window(self, |root_view, cx| read_with(root_view.read(cx), cx))
    }

    /// Read the root view pointer off of this window.
    ///
    /// This will fail if the window is closed or if the root view's type does not match `V`.
    pub fn entity<C>(&self, cx: &C) -> Result<Entity<V>>
    where
        C: AppContext,
    {
        cx.read_window(self, |root_view, _cx| root_view)
    }

    /// Check if this window is 'active'.
    ///
    /// Will return `None` if the window is closed or currently
    /// borrowed.
    pub fn is_active(&self, cx: &mut App) -> Option<bool> {
        cx.update_window(self.any_handle, |_, window, _| window.is_window_active())
            .ok()
    }
}

impl<V> Copy for WindowHandle<V> {}

impl<V> Clone for WindowHandle<V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> PartialEq for WindowHandle<V> {
    fn eq(&self, other: &Self) -> bool {
        self.any_handle == other.any_handle
    }
}

impl<V> Eq for WindowHandle<V> {}

impl<V> Hash for WindowHandle<V> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.any_handle.hash(state);
    }
}

impl<V: 'static> From<WindowHandle<V>> for AnyWindowHandle {
    fn from(val: WindowHandle<V>) -> Self {
        val.any_handle
    }
}

/// A handle to a window with any root view type, which can be downcast to a window with a specific root view type.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct AnyWindowHandle {
    pub(crate) id: WindowId,
    state_type: TypeId,
    root_entity_type_name: &'static str,
}

impl AnyWindowHandle {
    /// Get the ID of this window.
    pub fn window_id(&self) -> WindowId {
        self.id
    }

    /// Returns the name of the window's declared root entity type.
    pub fn root_entity_type_name(&self) -> &'static str {
        self.root_entity_type_name
    }

    /// Attempt to convert this handle to a window handle with a specific root view type.
    /// If the types do not match, this will return `None`.
    pub fn downcast<T: 'static>(&self) -> Option<WindowHandle<T>> {
        if TypeId::of::<T>() == self.state_type {
            Some(WindowHandle {
                any_handle: *self,
                state_type: PhantomData,
            })
        } else {
            None
        }
    }

    /// Updates the state of the root view of this window.
    ///
    /// This will fail if the window has been closed.
    #[track_caller]
    pub fn update<C, R>(
        self,
        cx: &mut C,
        update: impl FnOnce(AnyView, &mut Window, &mut App) -> R,
    ) -> Result<R>
    where
        C: AppContext,
    {
        cx.update_window(self, update)
    }

    /// Read the state of the root view of this window.
    ///
    /// This will fail if the window has been closed.
    pub fn read<T, C, R>(self, cx: &C, read: impl FnOnce(Entity<T>, &App) -> R) -> Result<R>
    where
        C: AppContext,
        T: 'static,
    {
        let view = self
            .downcast::<T>()
            .context("the type of the window's root view has changed")?;

        cx.read_window(&view, read)
    }
}

impl HasWindowHandle for Window {
    fn window_handle(&self) -> Result<raw_window_handle::WindowHandle<'_>, HandleError> {
        self.platform_window.window_handle()
    }
}

impl HasDisplayHandle for Window {
    fn display_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, HandleError> {
        self.platform_window.display_handle()
    }
}

/// An identifier for an [`Element`].
///
/// Can be constructed with a string, a number, or both, as well
/// as other internal representations.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ElementId {
    /// The ID of a View element
    View(EntityId),
    /// An integer ID.
    Integer(u64),
    /// A string based ID.
    Name(SharedString),
    /// A UUID.
    Uuid(Uuid),
    /// An ID that's equated with a focus handle.
    FocusHandle(FocusId),
    /// A combination of a name and an integer.
    NamedInteger(SharedString, u64),
    /// A path.
    Path(Arc<std::path::Path>),
    /// A code location.
    CodeLocation(core::panic::Location<'static>),
    /// A labeled child of an element.
    NamedChild(Arc<ElementId>, SharedString),
    /// A byte array ID (used for text-anchors)
    OpaqueId([u8; 20]),
}

impl ElementId {
    /// Constructs an `ElementId::NamedInteger` from a name and `usize`.
    pub fn named_usize(name: impl Into<SharedString>, integer: usize) -> ElementId {
        Self::NamedInteger(name.into(), integer as u64)
    }
}

impl Display for ElementId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ElementId::View(entity_id) => write!(f, "view-{}", entity_id)?,
            ElementId::Integer(ix) => write!(f, "{}", ix)?,
            ElementId::Name(name) => write!(f, "{}", name)?,
            ElementId::FocusHandle(_) => write!(f, "FocusHandle")?,
            ElementId::NamedInteger(s, i) => write!(f, "{}-{}", s, i)?,
            ElementId::Uuid(uuid) => write!(f, "{}", uuid)?,
            ElementId::Path(path) => write!(f, "{}", path.display())?,
            ElementId::CodeLocation(location) => write!(f, "{}", location)?,
            ElementId::NamedChild(id, name) => write!(f, "{}-{}", id, name)?,
            ElementId::OpaqueId(opaque_id) => write!(f, "{:x?}", opaque_id)?,
        }

        Ok(())
    }
}

impl TryInto<SharedString> for ElementId {
    type Error = anyhow::Error;

    fn try_into(self) -> anyhow::Result<SharedString> {
        if let ElementId::Name(name) = self {
            Ok(name)
        } else {
            anyhow::bail!("element id is not string")
        }
    }
}

impl From<u64> for ElementId {
    fn from(id: u64) -> Self {
        ElementId::Integer(id)
    }
}

impl From<usize> for ElementId {
    fn from(id: usize) -> Self {
        ElementId::Integer(id as u64)
    }
}

impl From<i32> for ElementId {
    fn from(id: i32) -> Self {
        Self::Integer(id as u64)
    }
}

impl From<SharedString> for ElementId {
    fn from(name: SharedString) -> Self {
        ElementId::Name(name)
    }
}

impl From<String> for ElementId {
    fn from(name: String) -> Self {
        ElementId::Name(name.into())
    }
}

impl From<Arc<str>> for ElementId {
    fn from(name: Arc<str>) -> Self {
        ElementId::Name(name.into())
    }
}

impl From<Arc<std::path::Path>> for ElementId {
    fn from(path: Arc<std::path::Path>) -> Self {
        ElementId::Path(path)
    }
}

impl From<&'static str> for ElementId {
    fn from(name: &'static str) -> Self {
        ElementId::Name(SharedString::new_static(name))
    }
}

impl<'a> From<&'a FocusHandle> for ElementId {
    fn from(handle: &'a FocusHandle) -> Self {
        ElementId::FocusHandle(handle.id)
    }
}

impl From<(&'static str, EntityId)> for ElementId {
    fn from((name, id): (&'static str, EntityId)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id.as_u64())
    }
}

impl From<(&'static str, usize)> for ElementId {
    fn from((name, id): (&'static str, usize)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id as u64)
    }
}

impl From<(SharedString, usize)> for ElementId {
    fn from((name, id): (SharedString, usize)) -> Self {
        ElementId::NamedInteger(name, id as u64)
    }
}

impl From<(&'static str, u64)> for ElementId {
    fn from((name, id): (&'static str, u64)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id)
    }
}

impl From<Uuid> for ElementId {
    fn from(value: Uuid) -> Self {
        Self::Uuid(value)
    }
}

impl From<(&'static str, u32)> for ElementId {
    fn from((name, id): (&'static str, u32)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), u64::from(id))
    }
}

impl<T: Into<SharedString>> From<(ElementId, T)> for ElementId {
    fn from((id, name): (ElementId, T)) -> Self {
        ElementId::NamedChild(Arc::new(id), name.into())
    }
}

impl From<&'static core::panic::Location<'static>> for ElementId {
    fn from(location: &'static core::panic::Location<'static>) -> Self {
        ElementId::CodeLocation(*location)
    }
}

impl From<[u8; 20]> for ElementId {
    fn from(opaque_id: [u8; 20]) -> Self {
        ElementId::OpaqueId(opaque_id)
    }
}

/// A rectangle to be rendered in the window at the given position and size.
/// Passed as an argument [`Window::paint_quad`].
#[derive(Clone)]
pub struct PaintQuad {
    /// The bounds of the quad within the window.
    pub bounds: Bounds<Pixels>,
    /// The radii of the quad's corners.
    pub corner_radii: Corners<Pixels>,
    /// The background color of the quad.
    pub background: Background,
    /// The widths of the quad's borders.
    pub border_widths: Edges<Pixels>,
    /// The color of the quad's borders.
    pub border_color: Hsla,
    /// The style of the quad's borders.
    pub border_style: BorderStyle,
}

impl PaintQuad {
    /// Sets the corner radii of the quad.
    pub fn corner_radii(self, corner_radii: impl Into<Corners<Pixels>>) -> Self {
        PaintQuad {
            corner_radii: corner_radii.into(),
            ..self
        }
    }

    /// Sets the border widths of the quad.
    pub fn border_widths(self, border_widths: impl Into<Edges<Pixels>>) -> Self {
        PaintQuad {
            border_widths: border_widths.into(),
            ..self
        }
    }

    /// Sets the border color of the quad.
    pub fn border_color(self, border_color: impl Into<Hsla>) -> Self {
        PaintQuad {
            border_color: border_color.into(),
            ..self
        }
    }

    /// Sets the background color of the quad.
    pub fn background(self, background: impl Into<Background>) -> Self {
        PaintQuad {
            background: background.into(),
            ..self
        }
    }
}

/// Creates a quad with the given parameters.
pub fn quad(
    bounds: Bounds<Pixels>,
    corner_radii: impl Into<Corners<Pixels>>,
    background: impl Into<Background>,
    border_widths: impl Into<Edges<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds,
        corner_radii: corner_radii.into(),
        background: background.into(),
        border_widths: border_widths.into(),
        border_color: border_color.into(),
        border_style,
    }
}

/// Creates a filled quad with the given bounds and background color.
pub fn fill(bounds: impl Into<Bounds<Pixels>>, background: impl Into<Background>) -> PaintQuad {
    PaintQuad {
        bounds: bounds.into(),
        corner_radii: (0.).into(),
        background: background.into(),
        border_widths: (0.).into(),
        border_color: transparent_black(),
        border_style: BorderStyle::default(),
    }
}

/// Creates a rectangle outline with the given bounds, border color, and a 1px border width
pub fn outline(
    bounds: impl Into<Bounds<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds: bounds.into(),
        corner_radii: (0.).into(),
        background: transparent_black().into(),
        border_widths: (1.).into(),
        border_color: border_color.into(),
        border_style,
    }
}

#[inline(never)]
fn with_element_arena_erased(callback: &mut dyn FnMut(&mut Arena)) -> Result<(), AccessError> {
    if let Some(arena_pointer) = CURRENT_ELEMENT_ARENA.try_with(Cell::get)? {
        // SAFETY: The pointer is valid for the duration of the draw operation
        // that set it, and we're being called during that same draw.
        let arena_cell = unsafe { &*arena_pointer };
        callback(&mut arena_cell.borrow_mut());
        Ok(())
    } else {
        ELEMENT_ARENA.try_with(|arena| callback(&mut arena.borrow_mut()))
    }
}

/// Splits a device-space glyph origin into the integer pixel the sprite is placed at and the
/// subpixel variant the glyph should be rasterized for.
///
/// Both halves have to agree: the variant selects the fractional offset DirectWrite/CoreText
/// rasterizes at, and the integer origin is where that bitmap is painted. If they disagree the
/// glyph lands on the wrong pixel with the wrong shape.
///
/// `f32::fract` keeps the sign of its input, so taking the fractional part relative to
/// `floor` matters at negative device coordinates (content scrolled past the left edge, or a
/// window straddling x = 0): a negative fraction cast to `u8` saturates to variant 0, and
/// `trunc` rounds toward zero rather than down. For non-negative coordinates — every ordinary
/// layout — this is exactly what the straightforward `fract`/`trunc` version computes.
fn quantize_glyph_origin(glyph_origin: Point<ScaledPixels>) -> (Point<ScaledPixels>, Point<u8>) {
    let (x, variant_x) = quantize_glyph_coordinate::<SUBPIXEL_VARIANTS_X>(glyph_origin.x.0);
    let (y, variant_y) = quantize_glyph_coordinate::<SUBPIXEL_VARIANTS_Y>(glyph_origin.y.0);
    (
        Point::new(ScaledPixels(x), ScaledPixels(y)),
        Point::new(variant_x, variant_y),
    )
}

/// One coordinate of [`quantize_glyph_origin`]: rounded half toward zero to a whole number of
/// `1 / VARIANTS` steps, then split into the pixel at or below it and the step within it.
///
/// Every glyph painted comes through here, and without SSE4.1 (the default x86-64 target)
/// `f32::ceil` and `f32::floor` are libm calls. While the step count fits an `i32` exactly it
/// is worked out in integers instead: `magnitude` is at least -0.5, so truncating it is its
/// ceiling unless it has a positive fraction, and with `VARIANTS` a power of two the float
/// quotient and floor are exact, so they are the Euclidean quotient and remainder. That gives
/// the same numbers as the float path, except a zero origin is never `-0.0`, which adding the
/// glyph's integer raster offset erases anyway. Larger coordinates, infinities and NaN take
/// the float path.
#[inline]
fn quantize_glyph_coordinate<const VARIANTS: u8>(coordinate: f32) -> (f32, u8) {
    const { assert!(VARIANTS.is_power_of_two()) };
    const EXACT_LIMIT: f32 = (1u32 << (f32::MANTISSA_DIGITS - 1)) as f32;
    let scaled = coordinate * VARIANTS as f32;
    let magnitude = scaled.abs() - 0.5;
    if magnitude < EXACT_LIMIT {
        // SAFETY: `magnitude` is finite and within [-0.5, 2^23), which truncates into an
        // `i32`; the checked `as` cast costs every glyph its saturation and NaN tests.
        let truncated: i32 = unsafe { magnitude.to_int_unchecked() };
        let ceiling = truncated + ((truncated as f32) < magnitude) as i32;
        let steps = if scaled.is_sign_negative() {
            -ceiling
        } else {
            ceiling
        };
        // An arithmetic shift is the Euclidean quotient by a power of two, and the low bits
        // its remainder.
        return (
            (steps >> VARIANTS.trailing_zeros()) as f32,
            (steps & (VARIANTS as i32 - 1)) as u8,
        );
    }
    let quantized = round_half_toward_zero(scaled) / VARIANTS as f32;
    let floor = quantized.floor();
    (floor, ((quantized - floor) * VARIANTS as f32) as u8)
}

#[cfg(test)]
mod glyph_quantization_tests {
    use super::quantize_glyph_origin;
    use crate::{Point, SUBPIXEL_VARIANTS_X, ScaledPixels};

    fn quantize(x: f32) -> (f32, u8) {
        let (origin, variant) = quantize_glyph_origin(Point::new(ScaledPixels(x), ScaledPixels(0.)));
        (origin.x.0, variant.x)
    }

    #[test]
    fn quantizes_positive_origins_to_the_pixel_below_and_its_fraction() {
        assert_eq!(quantize(10.0), (10.0, 0));
        assert_eq!(quantize(10.25), (10.0, 1));
        assert_eq!(quantize(10.5), (10.0, 2));
        assert_eq!(quantize(10.75), (10.0, 3));
        // Rounds to the nearest quarter before splitting.
        assert_eq!(quantize(10.24), (10.0, 1));
        assert_eq!(quantize(10.99), (11.0, 0));
    }

    /// The regression: a negative fraction used to saturate to variant 0 and `trunc` rounded
    /// the origin up, so glyphs left of the origin were placed a pixel off and rasterized for
    /// the wrong subpixel offset.
    #[test]
    fn quantizes_negative_origins_downward_rather_than_toward_zero() {
        assert_eq!(quantize(-10.0), (-10.0, 0));
        assert_eq!(quantize(-9.75), (-10.0, 1));
        assert_eq!(quantize(-9.5), (-10.0, 2));
        assert_eq!(quantize(-9.25), (-10.0, 3));
    }

    /// The two halves have to agree: painting at `origin` a bitmap rasterized for `variant`
    /// must land within half a quantization step of the position that was asked for, and the
    /// variant must be a real index or the rasterizer is asked for an offset that lookup
    /// tables do not have. Swept across zero, where the sign handling used to be wrong.
    #[test]
    fn origin_and_variant_reconstruct_the_requested_position() {
        let step = 1.0 / SUBPIXEL_VARIANTS_X as f32;
        let tolerance = step / 2.0 + 1e-4;

        let mut coordinate = -50.0f32;
        while coordinate < 50.0 {
            let (origin, variant) = quantize(coordinate);
            assert!(
                variant < SUBPIXEL_VARIANTS_X,
                "variant {variant} out of range at {coordinate}"
            );
            let reconstructed = origin + variant as f32 * step;
            assert!(
                (reconstructed - coordinate).abs() <= tolerance,
                "{coordinate} quantized to origin {origin} + variant {variant} = \
                 {reconstructed}, which is more than {tolerance} away"
            );
            coordinate += 0.05;
        }
    }

    /// The integer path gives the numbers the float formula does, on both sides of zero, at
    /// every quarter and the ties between them, and on either side of where it hands over to
    /// the float path.
    #[test]
    fn integer_path_matches_the_float_formula() {
        fn float_formula(x: f32) -> (f32, u8) {
            let variants = SUBPIXEL_VARIANTS_X as f32;
            let quantized = crate::util::round_half_toward_zero(x * variants) / variants;
            (
                quantized.floor(),
                ((quantized - quantized.floor()) * variants) as u8,
            )
        }

        let mut coordinates = vec![0.0f32, -0.0, 0.125, -0.125, 0.124, -0.126, f32::MIN_POSITIVE];
        for whole in -300..300 {
            for eighth in 0..8 {
                let coordinate = whole as f32 + eighth as f32 / 8.0;
                coordinates.extend([
                    coordinate,
                    coordinate.next_up(),
                    coordinate.next_down(),
                    coordinate * 1.37,
                ]);
            }
        }
        let limit = (1u32 << (f32::MANTISSA_DIGITS - 1)) as f32 / SUBPIXEL_VARIANTS_X as f32;
        for edge in [limit, limit * 2.0, 1.0e9, f32::MAX] {
            for coordinate in [edge, edge.next_up(), edge.next_down()] {
                coordinates.extend([coordinate, -coordinate]);
            }
        }

        for coordinate in coordinates {
            let (origin, variant) = quantize(coordinate);
            let (expected_origin, expected_variant) = float_formula(coordinate);
            assert!(
                origin == expected_origin && variant == expected_variant,
                "{coordinate}: got ({origin}, {variant}), float formula gives \
                 ({expected_origin}, {expected_variant})"
            );
        }

        let (origin, variant) = quantize(f32::NAN);
        assert!(origin.is_nan());
        assert_eq!(variant, 0);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        borrow::Cow,
        cell::{Cell, RefCell},
        path::PathBuf,
        rc::Rc,
        sync::Arc,
        time::Duration,
    };

    use crate::executor::TaskExt as _;
    use crate::{
        AnyWindowHandle, AppContext as _, AtlasKey, BackGestureEvent, BackGesturePhase, Bounds,
        ContentMask, Context, Corners, CursorStyle, DevicePixels, DispatchPhase, DragMoveEvent,
        Empty, Entity, ExternalDragPayload, ExternalPaths, FileDragPaths, FileDropEvent,
        FocusHandle, FontId, GlyphId, InputEvent as _, InteractiveElement as _, IntoElement,
        KeyDownEvent, Keystroke, LongPressEvent, MouseButton, MouseDownEvent, MouseMoveEvent,
        MouseUpEvent, ParentElement, Pixels, PlatformAtlas as _, PlatformInput, Point,
        PresentOutcome, Render, RenderGlyphParams, RenderImage, RenderSvgParams,
        RequestFrameOptions, ScaledPixels, SharedString, StatefulInteractiveElement as _, Styled,
        TestAppContext, TestWindow, ThermalState, TouchDragEvent, TouchEvent, TouchId, TouchPhase,
        Underline, UnderlineStyle, Window, WindowAppearance, WindowBounds, WindowHandle,
        WindowOptions, canvas, div, hsla, point, prelude::FluentBuilder as _, px, rgb, size,
        util::MIN_RETAINED_CAPACITY,
    };
    use crate::arena::SHRINK_AFTER_DURATION;

    /// Where `transformation` sends `point`, in the same raw units.
    fn transformed(
        transformation: crate::TransformationMatrix,
        point: Point<ScaledPixels>,
    ) -> (f32, f32) {
        let [x, y] = [point.x.0, point.y.0];
        let [[a, b], [c, d]] = transformation.rotation_scale;
        let [tx, ty] = transformation.translation;
        (a * x + b * y + tx, c * x + d * y + ty)
    }

    /// A rotation fixes the point it turns about, so re-pivoting onto the
    /// drawn rect's centre is exactly "that centre does not move". It used to,
    /// and the icon orbited the offset. See `recentered_transformation`.
    #[test]
    fn a_rotated_svg_turns_about_the_centre_of_the_rect_it_is_drawn_in() {
        // 12px at 150%: an 18-device-pixel sprite whose element centre lands on
        // a half pixel, which is what the snapping then rounds away from.
        let pivot = point(ScaledPixels(159.5), ScaledPixels(80.5));
        let center = point(ScaledPixels(159.), ScaledPixels(80.));
        let built = crate::TransformationMatrix::unit()
            .translate(pivot)
            .rotate(crate::radians(0.7))
            .translate(point(ScaledPixels(-pivot.x.0), ScaledPixels(-pivot.y.0)));

        let (moved_x, moved_y) = transformed(built, center);
        assert!(
            (moved_x - center.x.0).hypot(moved_y - center.y.0) > 0.1,
            "the matrix as built turns the drawn rect about a point off its centre"
        );

        let recentered = super::recentered_transformation(built, pivot, center);

        let (fixed_x, fixed_y) = transformed(recentered, center);
        assert!((fixed_x - center.x.0).abs() < 1e-3);
        assert!((fixed_y - center.y.0).abs() < 1e-3);
    }

    /// Nothing to re-pivot, and nothing is touched.
    #[test]
    fn an_untransformed_svg_keeps_the_unit_matrix() {
        assert_eq!(
            super::recentered_transformation(
                crate::TransformationMatrix::unit(),
                point(ScaledPixels(159.5), ScaledPixels(80.5)),
                point(ScaledPixels(159.), ScaledPixels(80.)),
            ),
            crate::TransformationMatrix::unit()
        );
    }

    #[gpui::test]
    async fn test_focus_handle_release(cx: &mut TestAppContext) {
        let (handle, survivor) = cx.update(|cx| (cx.focus_handle(), cx.focus_handle()));
        let handle_id = handle.id;
        let weak_handle = handle.downgrade();
        let retained = handle.clone();
        drop(handle);

        cx.update(|_| {});
        cx.read(|cx| {
            let handles = cx.focus_handles.read();
            assert_eq!(handles.handles.len(), 2);
            assert!(handles.dropped_handles.is_empty());
        });
        assert_eq!(weak_handle.upgrade().as_ref(), Some(&retained));

        cx.background_spawn(async move { drop(retained) }).await;
        assert_eq!(weak_handle.upgrade(), None);
        cx.read(|cx| {
            assert_eq!(cx.focus_handles.read().dropped_handles, [handle_id]);
        });
        cx.update(|_| {});
        cx.read(|cx| {
            let handles = cx.focus_handles.read();
            assert_eq!(handles.handles.keys().collect::<Vec<_>>(), [survivor.id]);
            assert!(handles.dropped_handles.is_empty());
        });

        let replacements = cx.update(|cx| [cx.focus_handle(), cx.focus_handle()]);
        assert_eq!(weak_handle.upgrade(), None);
        cx.update(|cx| {
            drop(replacements);
            cx.defer(move |_| drop(survivor));
        });
        cx.read(|cx| {
            let handles = cx.focus_handles.read();
            assert_eq!(handles.handles.len(), 0);
            assert!(handles.dropped_handles.is_empty());
        });
    }

    #[gpui::test]
    fn test_dropped_focus_handle_blurs_only_its_windows(cx: &mut TestAppContext) {
        let windows = [
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
        ];
        let (handle, other_handle, survivor) =
            cx.update(|cx| (cx.focus_handle(), cx.focus_handle(), cx.focus_handle()));
        for window in &windows[..2] {
            window
                .update(cx, |_, window, cx| window.focus(&handle, cx))
                .expect("window exists");
        }
        windows[2]
            .update(cx, |_, window, cx| window.focus(&other_handle, cx))
            .expect("window exists");
        windows[3]
            .update(cx, |_, window, cx| window.focus(&survivor, cx))
            .expect("window exists");

        cx.update(|cx| {
            for _ in 0..1_000 {
                drop(cx.focus_handle());
            }
            drop((handle, other_handle));
        });
        for window in &windows[..3] {
            window
                .update(cx, |_, window, _| assert_eq!(window.focus, None))
                .expect("window exists");
        }
        windows[3]
            .update(cx, |_, window, cx| {
                assert_eq!(window.focused(cx).as_ref(), Some(&survivor));
                assert_eq!(window.focus_generation, 1);
            })
            .expect("window exists");
        windows[4]
            .update(cx, |_, window, _| {
                assert_eq!(window.focus, None);
                assert_eq!(window.focus_generation, 0);
            })
            .expect("window exists");
    }

    #[gpui::test]
    fn test_native_close_defers_app_access(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.test_window(window.into());
        {
            let app = cx.app.borrow_mut();
            platform_window.simulate_close();
            assert!(app.windows.contains_key(window.window_id()));
        }
        cx.run_until_parked();
        assert!(!cx.app.borrow().windows.contains_key(window.window_id()));
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_frame_requests_and_skips_are_journaled(cx: &mut TestAppContext) {
        use crate::FrameRequestSource;
        use crate::profiler::journal::{
            self, ForegroundJournalEntry, FrameSkipReason, IntervalBoundary,
        };

        cx.app.borrow_mut().mode = crate::app::GpuiMode::Production;
        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.test_window(window.into());
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let (journal, _guard) =
            journal::install_test_foreground_journal(64, 4, cx.executor().into());
        let mut collector = journal.collector();

        for (signal_at, source) in [
            (
                Some(cx.executor().now()),
                FrameRequestSource::NativeCallback,
            ),
            (Some(cx.executor().now()), FrameRequestSource::LocalSchedule),
            (None, FrameRequestSource::NativeCallback),
        ] {
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at,
                signal_source: source,
                require_presentation: true,
                ..Default::default()
            });
            let entries = collector.collect_unseen().entries;
            let signal_index = entries
                .iter()
                .position(|entry| {
                    matches!(
                        entry,
                        ForegroundJournalEntry::PlatformSignal(signal)
                            if signal.window_id == window.window_id()
                                && signal.signal_at == signal_at
                                && signal.source == source
                                && signal_at.is_none_or(|at| signal.handled_at >= at)
                    )
                })
                .expect("frame request metadata");
            let skip_index = entries
                .iter()
                .position(|entry| {
                    matches!(
                        entry,
                        ForegroundJournalEntry::Boundary(IntervalBoundary::FrameSkipped(skipped))
                            if skipped.window_id == window.window_id()
                                && skipped.reason == FrameSkipReason::NoRenderNeeded
                    )
                })
                .expect("completed no-render boundary");
            assert!(signal_index < skip_index);
        }
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_frame_demand_survives_throttling(cx: &mut TestAppContext) {
        use crate::profiler::journal::{
            self, ForegroundJournalEntry, FrameSkipReason, IntervalBoundary,
        };
        use gpui_scheduler::Instant;

        // Test mode draws during effect flushing, bypassing platform frame throttling.
        cx.app.borrow_mut().mode = crate::app::GpuiMode::Production;
        let (journal, _guard) =
            journal::install_test_foreground_journal(256, 4, cx.executor().into());
        let mut collector = journal.collector();
        for (initially_dirty, schedule_callback) in [(true, false), (false, true)] {
            // Keep the throttle closed without depending on short wall-clock deadlines.
            let window = cx
                .app
                .borrow_mut()
                .open_window_sync(
                    WindowOptions {
                        inactive_frame_interval: Some(Duration::from_secs(3600)),
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| EmptyView),
                )
                .expect("open inactive test window");
            let platform_window = cx.test_window(window.into());
            platform_window.simulate_active_status_change(false);
            platform_window.simulate_frame_request(RequestFrameOptions::default());
            let callback_ran = Rc::new(Cell::new(false));
            let draws_before = window
                .update(cx, |_, window, _| {
                    let draws_before = window
                        .frame_duration_snapshot()
                        .draw_duration_histogram
                        .len();
                    if initially_dirty {
                        window.refresh();
                    }
                    if schedule_callback {
                        window.on_next_frame({
                            let callback_ran = callback_ran.clone();
                            move |window, _| {
                                callback_ran.set(true);
                                window.refresh();
                            }
                        });
                    }
                    draws_before
                })
                .expect("schedule throttled frame");
            // Skips only seal retained work, so give the throttled skip some.
            let input_at = Instant::now();
            journal::record_input(journal::InputTiming {
                kind: "test",
                start: input_at,
                end: input_at,
                caused_invalidation: false,
            });
            collector.collect_unseen();
            let wakes_before = platform_window.frame_wake_count();
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                ..Default::default()
            });
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window
                            .frame_duration_snapshot()
                            .draw_duration_histogram
                            .len(),
                        draws_before,
                    );
                })
                .expect("inspect deferred frame");
            assert!(!callback_ran.get());
            assert!(platform_window.frame_scheduled());
            assert!(platform_window.frame_wake_count() > wakes_before);
            assert!(collector.collect_unseen().entries.iter().any(|entry| {
                matches!(
                    entry,
                    ForegroundJournalEntry::Boundary(IntervalBoundary::FrameSkipped(skipped))
                        if skipped.window_id == window.window_id()
                            && skipped.reason == FrameSkipReason::InactiveFrameRateLimit
                )
            }));
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                require_presentation: true,
                ..Default::default()
            });
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window
                            .frame_duration_snapshot()
                            .draw_duration_histogram
                            .len(),
                        draws_before + 1,
                    );
                })
                .expect("inspect presented frame");
            assert_eq!(callback_ran.get(), schedule_callback);
        }
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_throttled_input_records_no_input_latency(cx: &mut TestAppContext) {
        struct NotifiesOnMouseMove;

        impl Render for NotifiesOnMouseMove {
            fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .on_mouse_move(cx.listener(|_, _, _, cx| cx.notify()))
            }
        }

        // Test mode draws during effect flushing, bypassing platform frame throttling.
        cx.app.borrow_mut().mode = crate::app::GpuiMode::Production;
        let window = cx
            .app
            .borrow_mut()
            .open_window_sync(
                WindowOptions {
                    // Keep the throttle closed without depending on short
                    // wall-clock deadlines.
                    inactive_frame_interval: Some(Duration::from_secs(3600)),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| NotifiesOnMouseMove),
            )
            .expect("open test window");
        let mut platform_window = cx.test_window(window.into());
        let unthrottled_frame = RequestFrameOptions {
            require_presentation: true,
            ..Default::default()
        };
        let move_mouse = |platform_window: &mut crate::TestWindow, x| {
            platform_window.simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
                position: point(px(x), px(10.)),
                pressed_button: None,
                modifiers: Default::default(),
            }));
        };
        // Input latency, dirty-to-present and draw sample counts.
        let samples = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| {
                    let frames = window.frame_duration_snapshot();
                    (
                        window.input_latency_snapshot().latency_histogram.len(),
                        frames.dirty_to_present_histogram.len(),
                        frames.draw_duration_histogram.len(),
                    )
                })
                .expect("read window profiler")
        };

        platform_window.simulate_active_status_change(false);
        platform_window.simulate_frame_request(unthrottled_frame);
        let (_, dirty_before, draws_before) = samples(cx);

        move_mouse(&mut platform_window, 10.);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            samples(cx),
            (0, dirty_before, draws_before),
            "the inactive window's frame should be throttled"
        );
        move_mouse(&mut platform_window, 20.);
        platform_window.simulate_frame_request(unthrottled_frame);
        assert_eq!(samples(cx), (0, dirty_before, draws_before + 1));

        platform_window.simulate_active_status_change(true);
        platform_window.simulate_frame_request(unthrottled_frame);
        move_mouse(&mut platform_window, 30.);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let (input_samples, dirty_samples, _) = samples(cx);
        assert_eq!(input_samples, 1);
        assert!(dirty_samples > dirty_before);
    }

    /// A stale cache is only visible if the snapshot reports GPUI's cached
    /// value separately from what the platform reports now.
    #[gpui::test]
    fn test_debug_state_reports_cached_and_platform_values(cx: &mut TestAppContext) {
        use crate::WindowVisibility;

        let window = cx.add_window(|_, _| EmptyView);
        let window_id = window.window_id().as_u64();
        let window_state = |cx: &mut TestAppContext| {
            let state = cx.update(|cx| cx.debug_state());
            state["windows"]
                .as_array()
                .and_then(|windows| windows.iter().find(|window| window["id"] == window_id))
                .cloned()
                .expect("the open window is listed")
        };

        let state = window_state(cx);
        assert_eq!(state["visibility"]["cached"], "Visible");
        assert_eq!(state["visibility"]["platform"], "Visible");

        cx.test_window(window.into())
            .simulate_visibility_change(WindowVisibility::Hidden);
        let state = window_state(cx);
        assert_eq!(state["visibility"]["cached"], "Hidden");
        assert_eq!(state["visibility"]["platform"], "Hidden");
    }

    /// Visibility transitions reach observers exactly once each, with the new
    /// state already stored on the window, and never wake the platform for a
    /// frame: the platform requests one itself when it resumes presenting.
    #[gpui::test]
    fn test_window_visibility(cx: &mut TestAppContext) {
        use crate::WindowVisibility;

        let window = cx.add_window(|_, _| EmptyView);
        let observed = Rc::new(RefCell::new(Vec::new()));
        let _subscription = window
            .update(cx, {
                let observed = observed.clone();
                move |_, window, _| {
                    assert_eq!(window.visibility(), WindowVisibility::Visible);
                    assert!(window.is_visible());
                    window.observe_window_visibility(move |visibility, window, _| {
                        assert_eq!(window.visibility(), visibility);
                        observed.borrow_mut().push(visibility);
                    })
                }
            })
            .unwrap();
        let test_window = cx.test_window(window.into());
        let frame_wake_count = test_window.frame_wake_count();

        test_window.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(*observed.borrow(), [WindowVisibility::Hidden]);
        window
            .update(cx, |_, window, _| assert!(!window.is_visible()))
            .unwrap();

        // Platforms may report the same state again; observers only see changes.
        test_window.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(observed.borrow().len(), 1);

        test_window.simulate_visibility_change(WindowVisibility::Visible);
        assert_eq!(
            *observed.borrow(),
            [WindowVisibility::Hidden, WindowVisibility::Visible]
        );
        window
            .update(cx, |_, window, _| assert!(window.is_visible()))
            .unwrap();
        assert_eq!(test_window.frame_wake_count(), frame_wake_count);
    }

    /// A window tells the platform its frames answer the user only after input
    /// that redrew something, or an animation the app marks as the user's;
    /// until then, as for streamed redraws, it says nothing.
    #[gpui::test]
    fn test_interactive_frames_follow_redrawing_input_and_marked_animations(
        cx: &mut TestAppContext,
    ) {
        use gpui_scheduler::Instant;

        struct Clickable;
        impl Render for Clickable {
            fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .on_mouse_down(MouseButton::Left, cx.listener(|_, _, _, cx| cx.notify()))
            }
        }

        let window = cx.add_window(|_, _| Clickable);
        cx.run_until_parked();
        let mut test_window = cx.test_window(window.into());
        window
            .update(cx, |_, _, cx| cx.notify())
            .expect("a redraw no input asked for");
        cx.run_until_parked();
        assert_eq!(test_window.interactive_until(), None);
        let interactive = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| window.frames_are_interactive())
                .expect("the window is open")
        };
        assert!(!interactive(cx), "a redraw no input asked for is not interactive");

        let clicked_at = Instant::now();
        test_window.simulate_input(PlatformInput::MouseDown(MouseDownEvent {
            button: MouseButton::Left,
            position: point(px(10.), px(10.)),
            click_count: 1,
            ..Default::default()
        }));
        let after_click = test_window
            .interactive_until()
            .expect("a click that redraws makes the window's frames interactive");
        assert!(after_click > clicked_at);
        assert!(interactive(cx), "the window says so until the interaction window passes");

        let other = cx.add_window(|_, _| EmptyView);
        let other_window = cx.test_window(other.into());
        assert_eq!(other_window.interactive_until(), None);
        let animated_at = Instant::now();
        other
            .update(cx, |_, window, _| window.mark_frames_interactive())
            .expect("an animation step");
        let after_animation = other_window
            .interactive_until()
            .expect("a marked animation makes its own window's frames interactive");
        assert!(after_animation > animated_at);
        assert_eq!(test_window.interactive_until(), Some(after_click));
    }

    /// App learns display state from the platform's display notifications,
    /// and a window from the platform's report of which display it is on.
    #[gpui::test]
    fn test_display_tracking(cx: &mut TestAppContext) {
        use crate::{DisplayChanges, DisplayEvent, DisplayId, Subscription};

        let sixty_hertz = Duration::from_secs(1) / 60;
        let one_hundred_twenty_hertz = Duration::from_secs(1) / 120;
        let one_hundred_forty_four_hertz = Duration::from_secs(1) / 144;

        let display_events = Rc::new(RefCell::new(Vec::new()));
        let _display_subscription = cx.update({
            let display_events = display_events.clone();
            move |cx| cx.observe_displays(move |event, _| display_events.borrow_mut().push(event))
        });

        let window = cx.add_window(|window, cx| DisplayTracker {
            refresh_intervals: Vec::new(),
            _subscription: cx.observe_window_display(
                window,
                |tracker: &mut DisplayTracker, window, cx| {
                    tracker.refresh_intervals.push(window.refresh_interval(cx));
                },
            ),
        });
        let window_notifications = Rc::new(RefCell::new(Vec::new()));
        let _window_subscription = window
            .update(cx, {
                let window_notifications = window_notifications.clone();
                move |_, window, cx| {
                    assert_eq!(window.refresh_interval(cx), Some(sixty_hertz));
                    window.observe_window_display(move |window, cx| {
                        window_notifications
                            .borrow_mut()
                            .push((window.display_id, window.refresh_interval(cx)));
                    })
                }
            })
            .unwrap();
        let test_window = cx.test_window(window.into());

        // The window may hear that it moved before App hears the display was
        // connected. App learns about the display before the window's
        // observers run, and the platform's later notification changes
        // nothing.
        cx.test_platform()
            .connect_display(DisplayId(2), Some(one_hundred_twenty_hertz));
        test_window.simulate_move_to_display(DisplayId(2));
        assert_eq!(
            window_notifications.take(),
            [(Some(DisplayId(2)), Some(one_hundred_twenty_hertz))]
        );
        assert_eq!(display_events.take(), [DisplayEvent::Added(DisplayId(2))]);
        cx.simulate_display_refresh_interval_change(DisplayId(2), Some(one_hundred_twenty_hertz));
        assert!(window_notifications.borrow().is_empty());

        // Platforms may report a move that isn't one.
        test_window.simulate_move_to_display(DisplayId(2));
        assert!(window_notifications.borrow().is_empty());

        cx.simulate_display_refresh_interval_change(
            DisplayId(2),
            Some(one_hundred_forty_four_hertz),
        );
        assert_eq!(
            window_notifications.take(),
            [(Some(DisplayId(2)), Some(one_hundred_forty_four_hertz))]
        );

        // Changes to a display the window isn't on don't notify it.
        cx.simulate_display_refresh_interval_change(DisplayId(1), Some(one_hundred_twenty_hertz));
        cx.simulate_display_removed(DisplayId(1));
        assert!(window_notifications.borrow().is_empty());

        assert_eq!(
            display_events.take(),
            [
                DisplayEvent::Changed {
                    id: DisplayId(2),
                    changes: DisplayChanges::REFRESH_INTERVAL,
                },
                DisplayEvent::Changed {
                    id: DisplayId(1),
                    changes: DisplayChanges::REFRESH_INTERVAL,
                },
                DisplayEvent::Removed(DisplayId(1)),
            ]
        );
        window
            .update(cx, |tracker, _, _| {
                assert_eq!(
                    tracker.refresh_intervals,
                    [
                        Some(one_hundred_twenty_hertz),
                        Some(one_hundred_forty_four_hertz)
                    ]
                );
            })
            .unwrap();

        struct DisplayTracker {
            refresh_intervals: Vec<Option<Duration>>,
            _subscription: Subscription,
        }

        impl Render for DisplayTracker {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }
    }

    #[gpui::test]
    fn test_window_set_bounds_and_stable_display_uuid(cx: &mut TestAppContext) {
        use crate::{Bounds, DisplayId, WindowBounds, WindowOptions, point, px, size};

        let second_id = DisplayId::new(2);
        let display_uuid = |cx: &mut TestAppContext, id| {
            cx.update(|cx| {
                cx.displays()
                    .into_iter()
                    .find(|display| display.id() == id)
                    .unwrap()
                    .uuid()
                    .unwrap()
            })
        };

        // Removing and re-adding the same simulated display keeps its UUID.
        cx.simulate_display_added(second_id, None);
        let original_uuid = display_uuid(cx, second_id);
        cx.simulate_display_removed(second_id);
        cx.simulate_display_added(second_id, None);
        assert_eq!(original_uuid, display_uuid(cx, second_id));

        let moved_to = Rc::new(RefCell::new(Vec::new()));
        let observed_bounds = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let observed_bounds = observed_bounds.clone();
            move |window, cx| {
                cx.observe_window_bounds(window, move |_, window, _| {
                    observed_bounds
                        .borrow_mut()
                        .push((window.bounds(), window.viewport_size()));
                })
                .detach();
                Empty
            }
        });
        let _display_sub = window
            .update(cx, {
                let moved_to = moved_to.clone();
                move |_, window, _| {
                    window.observe_window_display(move |window, cx| {
                        moved_to
                            .borrow_mut()
                            .push(window.display(cx).map(|display| display.id()));
                    })
                }
            })
            .unwrap();

        let apply_bounds = |cx: &mut TestAppContext, bounds, display_id| {
            window
                .update(cx, |_, window, _| window.set_bounds(bounds, display_id))
                .unwrap();
            cx.run_until_parked();
            window
                .update(cx, |_, window, cx| {
                    (
                        window.bounds(),
                        window.viewport_size(),
                        window.display(cx).map(|display| display.id()),
                    )
                })
                .unwrap()
        };

        // Cross-display move + resize updates bounds, viewport, and display.
        let target = Bounds::new(point(px(120.), px(80.)), size(px(1604.), px(1318.)));
        assert_eq!(
            apply_bounds(cx, target, Some(second_id)),
            (target, target.size, Some(second_id))
        );
        assert_eq!(*moved_to.borrow(), vec![Some(second_id)]);
        assert_eq!(observed_bounds.take(), vec![(target, target.size)]);

        // Same-display resize updates viewport_size and notifies bounds observers.
        let resized = Bounds::new(point(px(120.), px(80.)), size(px(900.), px(700.)));
        assert_eq!(
            apply_bounds(cx, resized, None),
            (resized, resized.size, Some(second_id))
        );
        assert_eq!(observed_bounds.take(), vec![(resized, resized.size)]);

        // Move-only update notifies bounds observers without changing viewport_size.
        let moved = Bounds::new(point(px(240.), px(160.)), resized.size);
        assert_eq!(
            apply_bounds(cx, moved, None),
            (moved, moved.size, Some(second_id))
        );
        assert_eq!(observed_bounds.take(), vec![(moved, moved.size)]);

        // Explicit disconnected display ID is a no-op.
        let missing = Bounds::new(point(px(15.), px(25.)), size(px(500.), px(400.)));
        assert_eq!(
            apply_bounds(cx, missing, Some(DisplayId::new(999))),
            (moved, moved.size, Some(second_id))
        );
        assert!(observed_bounds.borrow().is_empty());

        // Fullscreen windows ignore set_bounds rather than desyncing restore state.
        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.run_until_parked();
        observed_bounds.borrow_mut().clear();
        let ignored = Bounds::new(point(px(10.), px(10.)), size(px(400.), px(300.)));
        assert_eq!(
            apply_bounds(cx, ignored, None),
            (moved, moved.size, Some(second_id))
        );
        assert!(observed_bounds.borrow().is_empty());

        // Opening a window targeting a specific display binds it to that display.
        let second_window = cx
            .update(|cx| {
                cx.open_window_sync(
                    WindowOptions {
                        window_bounds: Some(WindowBounds::Windowed(target)),
                        display_id: Some(second_id),
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| Empty),
                )
            })
            .unwrap();
        let opened_display = second_window
            .update(cx, |_, window, cx| window.display(cx).map(|d| d.id()))
            .unwrap();
        assert_eq!(opened_display, Some(second_id));
    }

    #[gpui::test]
    async fn test_window_opened_from_bounds_observer_uses_new_bounds(cx: &mut TestAppContext) {
        use crate::Subscription;

        struct BoundsObserver {
            _subscription: Subscription,
        }

        impl Render for BoundsObserver {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }

        let opened_window = Rc::new(Cell::new(None));
        let window = cx.add_window({
            let opened_window = opened_window.clone();
            move |window, cx| BoundsObserver {
                _subscription: cx.observe_window_bounds(window, move |_, _, cx| {
                    opened_window.set(Some(
                        cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)),
                    ));
                }),
            }
        });
        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();

        let new_size = size(px(400.), px(300.));
        cx.simulate_window_resize(window.into(), new_size);

        let opened_window = opened_window
            .take()
            .expect("bounds observer should have requested a window")
            .await
            .expect("requested window should open");
        let opened_size = opened_window
            .update(cx, |_, window, _| window.bounds().size)
            .unwrap();
        assert_eq!(opened_size, new_size);
    }

    #[gpui::test]
    fn test_fully_visible_bounds_preserve_layout_viewport(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let mut platform_window = cx.test_window(window.into());
        platform_window.simulate_resize(size(px(400.), px(800.)));
        window
            .update(cx, |_, window, _| {
                assert_eq!(
                    window.visual_viewport_bounds(),
                    Bounds::new(Point::default(), size(px(400.), px(800.)))
                );
                assert_eq!(
                    window.fully_visible_bounds(),
                    window.visual_viewport_bounds()
                );
            })
            .unwrap();

        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let wakes = platform_window.frame_wake_count();
        let visual_bounds = Bounds::new(point(px(10.), px(40.)), size(px(380.), px(460.)));
        platform_window.simulate_visual_viewport_change(visual_bounds);
        assert!(platform_window.frame_wake_count() > wakes);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let wakes = platform_window.frame_wake_count();
        let insets = crate::WindowInsets {
            safe_area: crate::Edges {
                top: px(60.),
                right: px(20.),
                bottom: px(30.),
                left: px(-10.),
            },
            ime: crate::Edges {
                bottom: px(350.),
                ..Default::default()
            },
            ..Default::default()
        };
        platform_window.simulate_insets_change(insets.clone());
        assert!(platform_window.frame_wake_count() > wakes);
        window
            .update(cx, |_, window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                assert_eq!(window.insets(), insets);
                assert_eq!(window.viewport_size(), size(px(400.), px(800.)));
                assert_eq!(window.visual_viewport_bounds(), visual_bounds);
                assert_eq!(
                    window.fully_visible_bounds(),
                    Bounds::new(point(px(10.), px(60.)), size(px(370.), px(390.)))
                );
                window.request_virtual_keyboard();
                window.dismiss_virtual_keyboard();
                assert!(focus.is_focused(window));
                assert_eq!(window.viewport_size(), size(px(400.), px(800.)));
            })
            .unwrap();
        assert_eq!(platform_window.virtual_keyboard_requests(), 1);
        assert_eq!(platform_window.virtual_keyboard_dismissals(), 1);

        platform_window.simulate_insets_change(crate::WindowInsets {
            safe_area: crate::Edges {
                top: px(900.),
                left: px(500.),
                ..Default::default()
            },
            ..Default::default()
        });
        window
            .update(cx, |_, window, _| {
                assert_eq!(
                    window.fully_visible_bounds().size,
                    size(Pixels::ZERO, Pixels::ZERO)
                );
            })
            .unwrap();

        // Some backends update geometry snapshots without delivering inset callbacks.
        use crate::PlatformWindow as _;
        platform_window.on_insets_changed(Box::new(|_| {}));
        platform_window.simulate_insets_change(crate::WindowInsets::default());
        window
            .update(cx, |_, window, _| {
                assert_eq!(window.insets(), crate::WindowInsets::default());
            })
            .unwrap();
    }

    #[test]
    fn frame_throttle_tracks_display_refreshes() {
        let start = super::Instant::now();
        for (elapsed, interval) in [
            (Duration::from_micros(16_666), Duration::from_micros(16_667)),
            (Duration::from_micros(33_332), Duration::from_micros(33_333)),
        ] {
            let mut pacer = super::FramePacer::default();
            assert!(!pacer.should_defer(start, Some(interval)));
            assert!(pacer.should_defer(start + elapsed / 2, Some(interval)));
            assert!(!pacer.should_defer(start + elapsed, Some(interval)));
        }
    }

    #[test]
    fn frame_throttle_preserves_cadence_without_catching_up_after_stalls() {
        let start = super::Instant::now();
        let interval = Duration::from_micros(33_333);
        let mut pacer = super::FramePacer::default();
        assert!(!pacer.should_defer(start, Some(interval)));
        let delayed_frame = start + interval + Duration::from_millis(5);
        assert!(!pacer.should_defer(delayed_frame, Some(interval)));
        assert!(pacer.should_defer(start + interval + interval / 2, Some(interval)));
        assert!(!pacer.should_defer(start + interval * 2, Some(interval)));

        // Even a stall just short of another full interval must not cause a burst.
        let after_stall = start + interval * 4 - Duration::from_millis(1);
        assert!(!pacer.should_defer(after_stall, Some(interval)));
        assert!(pacer.should_defer(after_stall + interval / 2, Some(interval)));
        assert!(!pacer.should_defer(after_stall + interval, Some(interval)));
        // Mandatory presentation bypasses the limit and establishes a fresh cadence.
        let mandatory_frame = after_stall + interval + Duration::from_millis(2);
        assert!(!pacer.should_defer(mandatory_frame, None));
        assert!(pacer.should_defer(mandatory_frame + interval / 2, Some(interval)));
    }

    #[test]
    fn power_modes_preserve_frame_limits() {
        let options = WindowOptions::default();
        for (power_mode, active_interval, thermal_interval) in [
            (
                crate::PowerMode::LowPower,
                Some(Duration::from_micros(33_333)),
                Duration::from_micros(33_333),
            ),
            (
                crate::PowerMode::Unknown,
                None,
                Duration::from_micros(16_667),
            ),
            (
                crate::PowerMode::Balanced,
                None,
                Duration::from_micros(16_667),
            ),
            (
                crate::PowerMode::HighPower,
                None,
                Duration::from_micros(16_667),
            ),
        ] {
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    false,
                    options.inactive_frame_interval,
                    options.low_power_frame_interval,
                    options.thermal_frame_interval,
                    ThermalState::Nominal,
                    power_mode,
                ),
                active_interval,
            );
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    false,
                    options.inactive_frame_interval,
                    options.low_power_frame_interval,
                    options.thermal_frame_interval,
                    ThermalState::Serious,
                    power_mode,
                ),
                Some(thermal_interval),
            );
        }
    }

    #[test]
    fn frame_limits_combine_enabled_intervals() {
        let short = Some(Duration::from_millis(10));
        let long = Some(Duration::from_millis(100));
        for (inactive, low_power, thermal, expected) in [
            (long, short, short, long),
            (short, long, short, long),
            (short, short, long, long),
            (long, None, None, long),
            (None, long, None, long),
            (None, None, long, long),
            (None, None, None, None),
        ] {
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    true,
                    inactive,
                    low_power,
                    thermal,
                    ThermalState::Critical,
                    crate::PowerMode::LowPower,
                ),
                expected,
            );
        }
        assert_eq!(
            super::minimum_frame_interval(
                false,
                true,
                long,
                long,
                long,
                ThermalState::Critical,
                crate::PowerMode::LowPower,
            ),
            None,
        );
    }

    #[test]
    fn glyph_cache_reuses_tiles_until_cleared() {
        use crate::{
            AtlasKey, AtlasTextureId, AtlasTile, DevicePixels, FontId, GlyphId, HeadlessAtlas,
            IsZero as _, PlatformAtlas, RenderGlyphParams, Result, Size, TextSystem,
            WindowTextSystem, text_system::font_resolution_tests::CountingTextSystem,
        };
        use std::{
            borrow::Cow,
            cell::Cell,
            sync::{Arc, atomic::Ordering},
        };

        struct CountingAtlas {
            inner: HeadlessAtlas,
            lookup_calls: Cell<usize>,
        }

        impl CountingAtlas {
            fn clear(&self) {
                self.inner.remove_where(&mut |_| true);
            }
        }

        impl PlatformAtlas for CountingAtlas {
            fn get_or_insert_with<'a>(
                &self,
                key: AtlasKey,
                build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
            ) -> Result<Option<AtlasTile>> {
                self.lookup_calls.set(self.lookup_calls.get() + 1);
                self.inner.get_or_insert_with(key, build)
            }

            fn remove(&self, key: &AtlasKey) {
                self.inner.remove(key);
            }

            fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
                self.inner.remove_where(predicate);
            }

            fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
                self.inner.texture_bytes(texture_id)
            }

            fn take_glyphs_invalidated(&self) -> bool {
                self.inner.take_glyphs_invalidated()
            }
        }

        let platform = Arc::new(CountingTextSystem::new(1));
        let text_system = WindowTextSystem::new(Arc::new(TextSystem::new(platform.clone())));
        let atlas = CountingAtlas {
            inner: HeadlessAtlas::default(),
            lookup_calls: Cell::new(0),
        };
        let mut cache = super::WindowGlyphCache::new();

        let visible_glyph = RenderGlyphParams {
            font_id: FontId(1),
            glyph_id: GlyphId(42),
            font_size: px(14.),
            subpixel_variant: Point::default(),
            scale_factor: 2.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let empty_glyph = RenderGlyphParams {
            glyph_id: GlyphId(0),
            ..visible_glyph
        };

        let (bounds, tile) = cache
            .resolve_glyph(visible_glyph.clone(), &text_system, &atlas)
            .unwrap();
        assert!(tile.is_some());
        for _ in 0..4 {
            assert_eq!(
                cache
                    .resolve_glyph(visible_glyph.clone(), &text_system, &atlas)
                    .unwrap(),
                (bounds, tile)
            );
        }
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 1);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 1);
        assert_eq!(atlas.lookup_calls.get(), 1);
        assert!(!atlas.take_glyphs_invalidated());

        for _ in 0..3 {
            let (empty_bounds, empty_tile) = cache
                .resolve_glyph(empty_glyph.clone(), &text_system, &atlas)
                .unwrap();
            assert!(empty_bounds.is_zero());
            assert!(empty_tile.is_none());
        }
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 2);
        assert_eq!(atlas.lookup_calls.get(), 1);

        atlas.clear();
        assert!(atlas.take_glyphs_invalidated());
        assert!(!atlas.take_glyphs_invalidated());
        cache.clear();
        let (rechecked_bounds, rechecked_tile) = cache
            .resolve_glyph(visible_glyph.clone(), &text_system, &atlas)
            .unwrap();
        assert_eq!(rechecked_bounds, bounds);
        assert!(rechecked_tile.is_some());
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 2);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 2);
        assert_eq!(atlas.lookup_calls.get(), 2);

        for glyph_index in 1..=(super::MAX_GLYPH_CACHE_ENTRIES as u32 + 16) {
            let params = RenderGlyphParams {
                glyph_id: GlyphId(glyph_index),
                ..visible_glyph
            };
            cache.resolve_glyph(params, &text_system, &atlas).unwrap();
        }
        assert!(cache.entries.len() <= super::MAX_GLYPH_CACHE_ENTRIES);
    }

    struct EmptyView;

    impl Render for EmptyView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            div()
        }
    }

    fn insert_image(window: &mut Window, image: &crate::RenderImage) {
        let params = crate::RenderImageParams {
            image_id: image.id,
            frame_index: 0,
        };
        window
            .sprite_atlas
            .get_or_insert_with(params.into(), &mut || {
                Ok(Some((
                    image.size(0),
                    std::borrow::Cow::Borrowed(image.as_bytes(0).expect("one frame")),
                )))
            })
            .expect("the headless atlas inserts");
        assert!(window.has_image_atlas_entry(image));
    }

    fn image_in_atlas(window: &mut Window) -> std::sync::Arc<crate::RenderImage> {
        let frame = image::Frame::new(image::ImageBuffer::from_pixel(
            8,
            8,
            image::Rgba([255, 0, 0, 255]),
        ));
        let image = std::sync::Arc::new(crate::RenderImage::new(smallvec::SmallVec::from_const([
            frame,
        ])));
        insert_image(window, &image);
        image
    }

    /// A drop issued while its window is leased out of `App`, as from that
    /// window's render or a listener, reaches the window's atlas once the
    /// lease ends instead of leaving the texture there for good.
    #[gpui::test]
    fn an_image_dropped_while_its_window_is_leased_leaves_that_atlas(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let image = window
            .update(cx, |_, window, cx| {
                let image = image_in_atlas(window);
                cx.drop_image(image.clone(), None);
                image
            })
            .expect("window is open");
        window
            .update(cx, |_, window, _| {
                assert!(!window.has_image_atlas_entry(&image));
            })
            .expect("window is open");

        let other_window = cx.add_window(|_, _| EmptyView);
        let image = other_window
            .update(cx, |_, window, _| image_in_atlas(window))
            .expect("window is open");
        window
            .update(cx, |_, window, cx| {
                cx.drop_image(image.clone(), Some(window));
                other_window
                    .update(cx, |_, other_window, _| {
                        assert!(!other_window.has_image_atlas_entry(&image));
                    })
                    .expect("window is open");
            })
            .expect("window is open");
    }

    struct OpensWindowOnPaint {
        opened: Rc<Cell<bool>>,
        synchronous: bool,
    }

    impl Render for OpensWindowOnPaint {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let opened = self.opened.clone();
            let synchronous = self.synchronous;
            div()
                .size_full()
                .child(canvas(
                    |_, _, _| {},
                    move |_, _, _window, cx| {
                        if !opened.replace(true) {
                            if synchronous {
                                cx.open_window_sync(WindowOptions::default(), |_, cx| {
                                    cx.new(|_| EmptyView)
                                })
                                .expect("open nested window");
                            } else {
                                cx.open_window(WindowOptions::default(), |_, cx| {
                                    cx.new(|_| EmptyView)
                                })
                                .detach_and_log_err(cx);
                            }
                        }
                    },
                ))
                .child(div().child("after"))
        }
    }

    #[test]
    fn test_window_requested_during_draw() {
        let mut cx = TestAppContext::single();

        let opened = Rc::new(Cell::new(false));
        // add_window draws once, which requests the second window mid-draw.
        let window = cx.add_window({
            let opened = opened.clone();
            move |_, _| OpensWindowOnPaint {
                opened,
                synchronous: false,
            }
        });

        assert!(opened.get());
        assert_eq!(cx.windows().len(), 1);
        cx.run_until_parked();
        assert_eq!(cx.windows().len(), 2);

        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
    }

    #[test]
    fn test_window_opened_during_draw_defers_arena_clear() {
        let mut cx = TestAppContext::single();
        let opened = Rc::new(Cell::new(false));
        let window = cx.add_window({
            let opened = opened.clone();
            move |_, _| OpensWindowOnPaint {
                opened,
                synchronous: true,
            }
        });

        assert!(opened.get());
        assert_eq!(cx.windows().len(), 2);
        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
    }

    #[gpui::test]
    async fn test_open_window_cascades_after_active_window_update(cx: &mut TestAppContext) {
        let first = cx.open_window(size(px(300.), px(300.)), |_, _| EmptyView);
        first
            .update(cx, |_, window, _| window.activate_window())
            .expect("first window exists");
        let first_bounds = first
            .update(cx, |_, window, _| window.window_bounds())
            .expect("first window exists");
        let task = first
            .update(cx, |_, _, cx| {
                assert_eq!(cx.active_window(), Some(first.into()));
                let task = cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView));
                assert_eq!(cx.windows().len(), 1);
                task
            })
            .expect("first window exists");
        let second = task.await.expect("second window opens");
        assert_eq!(cx.windows().len(), 2);
        let second_bounds = second
            .update(cx, |_, window, _| window.window_bounds())
            .expect("second window exists");

        assert!(matches!(second_bounds, WindowBounds::Windowed(_)));
        assert_eq!(
            second_bounds.get_bounds().size,
            first_bounds.get_bounds().size
        );
        assert_eq!(
            second_bounds.get_bounds().origin,
            first_bounds.get_bounds().origin + point(px(25.), px(25.))
        );
    }

    #[gpui::test]
    fn test_dropped_open_window_task_does_not_create_window(cx: &mut TestAppContext) {
        let task =
            cx.update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)));
        drop(task);
        cx.run_until_parked();
        assert!(cx.windows().is_empty());
    }

    #[gpui::test]
    fn test_dropping_completed_open_window_task_keeps_window(cx: &mut TestAppContext) {
        let task =
            cx.update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)));
        cx.run_until_parked();
        assert_eq!(cx.windows().len(), 1);
        drop(task);
        assert_eq!(cx.windows().len(), 1);
    }

    #[gpui::test]
    async fn test_async_app_open_window(cx: &mut TestAppContext) {
        let async_app = cx.update(|cx| cx.to_async());
        let task = async_app.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView));
        drop(async_app);
        assert!(cx.windows().is_empty());
        let window = task.await.expect("window opens without retaining AsyncApp");
        assert_eq!(cx.windows(), vec![window.into()]);
    }

    #[test]
    fn test_scale_factor_change_preserves_bounds_and_survives_resize() {
        let mut cx = TestAppContext::single();
        let window = cx.add_window(|_, _| EmptyView);
        let handle: AnyWindowHandle = window.into();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.scale_factor(),
                    window.bounds(),
                    window.viewport_size(),
                )
            })
            .unwrap()
        };

        let (scale_factor, mut expected_bounds, _) = window_state(&mut cx);
        assert_eq!(scale_factor, 2.0);

        for (scale_factor, resized_size) in [
            (1.0, size(px(800.), px(600.))),
            (1.25, size(px(640.), px(480.))),
            (2.0, size(px(1024.), px(768.))),
        ] {
            cx.simulate_window_scale_factor_change(handle, scale_factor);
            assert_eq!(
                window_state(&mut cx),
                (scale_factor, expected_bounds, expected_bounds.size)
            );

            cx.simulate_window_resize(handle, resized_size);
            expected_bounds.size = resized_size;
            assert_eq!(
                window_state(&mut cx),
                (scale_factor, expected_bounds, resized_size)
            );
        }
    }

    /// A root that paints `quads` one-pixel quads. Each child is a layout
    /// node, an arena-allocated element and a scene quad, so the count sizes
    /// every per-frame store the idle reclaim covers; 20,000 is the order of
    /// a dozen long chat transcripts drawn side by side.
    struct QuadGrid {
        quads: Rc<Cell<usize>>,
    }

    impl Render for QuadGrid {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .flex()
                .flex_wrap()
                .children((0..self.quads.get()).map(|_| div().size(px(1.)).bg(rgb(0xff0000))))
        }
    }

    fn draw_window(cx: &mut TestAppContext, window: AnyWindowHandle) {
        cx.update_window(window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
    }

    /// What the window holds for its next draw: the retired frame's quad
    /// vector capacity and the element arena's capacity.
    fn retained_capacity(cx: &mut TestAppContext, window: AnyWindowHandle) -> (usize, usize) {
        cx.update_window(window, |_, window, cx| {
            (
                window.next_frame.scene.quads.capacity(),
                cx.element_arena.borrow().capacity(),
            )
        })
        .unwrap()
    }

    /// The draw-driven shrink policies only advance on draws, so a heavy
    /// scene followed by a quiet window kept its high-water capacity for as
    /// long as it stayed quiet. A window that has not drawn for the shrink
    /// duration must give it back without being drawn.
    #[gpui::test]
    fn test_quiet_window_reclaims_idle_capacity(cx: &mut TestAppContext) {
        const HEAVY: usize = 20_000;
        let quads = Rc::new(Cell::new(HEAVY));
        let window = cx.add_window({
            let quads = quads.clone();
            move |_, _| QuadGrid { quads }
        });
        // add_window drew once; a second draw puts the heavy scene through
        // the other frame lineage too.
        draw_window(cx, window.into());
        let (heavy_quads, heavy_arena) = retained_capacity(cx, window.into());
        assert!(heavy_quads >= HEAVY);
        assert!(
            heavy_arena > 1024 * 1024,
            "the heavy scene must grow the arena past its first chunk"
        );

        // Far fewer small frames than the draw-driven policy needs.
        quads.set(1);
        draw_window(cx, window.into());
        draw_window(cx, window.into());
        assert_eq!(
            retained_capacity(cx, window.into()),
            (heavy_quads, heavy_arena)
        );

        cx.executor().advance_clock(Duration::from_secs(3));
        cx.run_until_parked();
        let (idle_quads, idle_arena) = retained_capacity(cx, window.into());
        assert!(
            idle_quads <= MIN_RETAINED_CAPACITY,
            "quad capacity {idle_quads} was not reclaimed from {heavy_quads}"
        );
        assert_eq!(
            idle_arena,
            1024 * 1024,
            "the arena kept {heavy_arena} bytes for a one-quad scene"
        );

        // The window still draws, and regrows what the next scene needs.
        quads.set(HEAVY);
        draw_window(cx, window.into());
        let rendered_quads = cx
            .update_window(window.into(), |_, window, _| {
                window.rendered_frame.scene.quads.len()
            })
            .unwrap();
        assert!(rendered_quads >= HEAVY);
    }

    /// What the frame on screen holds: its quads' bounds, its quad vector's
    /// capacity, and its hitboxes and their vector's capacity.
    fn rendered_frame_state(
        cx: &mut TestAppContext,
        window: AnyWindowHandle,
    ) -> (Vec<Bounds<ScaledPixels>>, usize, usize, usize) {
        cx.update_window(window, |_, window, _| {
            let frame = &window.rendered_frame;
            (
                frame.scene.quads.iter().map(|quad| quad.bounds).collect(),
                frame.scene.quads.capacity(),
                frame.hitboxes.len(),
                frame.hitboxes.capacity(),
            )
        })
        .unwrap()
    }

    fn has_reclaimed(cx: &mut TestAppContext, window: AnyWindowHandle) -> bool {
        cx.update_window(window, |_, window, _| window.has_reclaimed_idle_capacity())
            .unwrap()
    }

    /// The frame on screen is drawn into again two draws later, and a window
    /// that went quiet right after a heavy frame kept that frame's capacity
    /// on screen for as long as it stayed quiet: only the retired frame was
    /// shrunk. The idle reclaim shrinks the frame on screen to twice its own
    /// fill too, leaving what it holds as it was.
    #[gpui::test]
    fn test_quiet_window_shrinks_the_frame_on_screen_to_its_own_fill(cx: &mut TestAppContext) {
        const HEAVY: usize = 20_000;
        let quads = Rc::new(Cell::new(HEAVY));
        let window = cx.add_window({
            let quads = quads.clone();
            move |_, _| QuadGrid { quads }
        });
        draw_window(cx, window.into());
        quads.set(3);
        draw_window(cx, window.into());
        draw_window(cx, window.into());
        let (bounds, heavy_quads, hitboxes, _) = rendered_frame_state(cx, window.into());
        assert!(bounds.len() >= 3 && bounds.len() < 16);
        assert!(
            heavy_quads >= HEAVY,
            "both frames carry the heavy frame's capacity"
        );
        assert!(!has_reclaimed(cx, window.into()));

        cx.executor().advance_clock(SHRINK_AFTER_DURATION * 3 / 2);
        cx.run_until_parked();
        assert!(has_reclaimed(cx, window.into()));
        let (idle_bounds, idle_quads, idle_hitboxes, idle_hitbox_capacity) =
            rendered_frame_state(cx, window.into());
        assert_eq!(idle_bounds, bounds, "the frame on screen keeps what it drew");
        assert_eq!(idle_hitboxes, hitboxes);
        assert!(
            idle_quads <= MIN_RETAINED_CAPACITY,
            "the frame on screen kept quad capacity {idle_quads} for {} quads",
            bounds.len()
        );
        assert!(idle_hitbox_capacity <= MIN_RETAINED_CAPACITY.max(hitboxes * 2));

        // The next two draws go into both shrunk frames, and the window
        // draws the heavy scene again.
        quads.set(HEAVY);
        draw_window(cx, window.into());
        assert!(
            !has_reclaimed(cx, window.into()),
            "a draw starts a new quiet period"
        );
        draw_window(cx, window.into());
        let (redrawn, _, _, _) = rendered_frame_state(cx, window.into());
        assert!(redrawn.len() >= HEAVY);
    }

    /// A window that goes quiet on a heavy frame keeps that frame whole on
    /// screen: twice its fill is never less than it holds.
    #[gpui::test]
    fn test_quiet_window_keeps_a_heavy_frame_on_screen(cx: &mut TestAppContext) {
        const HEAVY: usize = 20_000;
        let window = cx.add_window(|_, _| QuadGrid {
            quads: Rc::new(Cell::new(HEAVY)),
        });
        draw_window(cx, window.into());
        let (bounds, _, hitboxes, _) = rendered_frame_state(cx, window.into());
        assert!(bounds.len() >= HEAVY);

        cx.executor().advance_clock(SHRINK_AFTER_DURATION * 3 / 2);
        cx.run_until_parked();
        assert!(has_reclaimed(cx, window.into()));
        let (idle_bounds, idle_quads, idle_hitboxes, _) = rendered_frame_state(cx, window.into());
        assert_eq!(idle_bounds, bounds);
        assert_eq!(idle_hitboxes, hitboxes);
        assert!(idle_quads >= HEAVY);
    }

    /// A window that keeps drawing is never reclaimed: a timer that fires
    /// within the shrink duration of a draw waits out the remainder.
    #[gpui::test]
    fn test_idle_reclaim_waits_for_a_full_quiet_period(cx: &mut TestAppContext) {
        let quads = Rc::new(Cell::new(20_000));
        let window = cx.add_window({
            let quads = quads.clone();
            move |_, _| QuadGrid { quads }
        });
        draw_window(cx, window.into());
        let heavy = retained_capacity(cx, window.into());
        quads.set(1);
        draw_window(cx, window.into());

        cx.executor()
            .advance_clock(SHRINK_AFTER_DURATION * 3 / 4);
        draw_window(cx, window.into());
        cx.executor()
            .advance_clock(SHRINK_AFTER_DURATION * 3 / 4);
        cx.run_until_parked();
        assert_eq!(
            retained_capacity(cx, window.into()),
            heavy,
            "a window drawn within the shrink duration must keep its capacity"
        );

        cx.executor()
            .advance_clock(SHRINK_AFTER_DURATION / 2);
        cx.run_until_parked();
        let (quads_after, arena_after) = retained_capacity(cx, window.into());
        assert!(quads_after < heavy.0);
        assert!(arena_after < heavy.1);
    }

    /// A window that went quiet on its heavy scene, with no other window
    /// drawing, kept every chunk of that scene's arena for as long as the app
    /// sat idle. The idle reclaim gives the arena back down to one chunk.
    #[gpui::test]
    fn test_idle_app_releases_the_last_heavy_draws_arena(cx: &mut TestAppContext) {
        let quads = Rc::new(Cell::new(20_000));
        let window = cx.add_window(move |_, _| QuadGrid { quads });
        draw_window(cx, window.into());
        let arena_retained = |cx: &mut TestAppContext| {
            cx.update(|cx| {
                let arena = cx.element_arena.borrow();
                (
                    arena.capacity(),
                    arena.element_list_capacity() * 2 * std::mem::size_of::<usize>(),
                )
            })
        };
        let (heavy_chunks, heavy_elements) = arena_retained(cx);
        assert!(heavy_elements > 0);
        assert!(heavy_chunks > 1024 * 1024);

        cx.executor().advance_clock(Duration::from_secs(3));
        cx.run_until_parked();
        let (idle_chunks, idle_elements) = arena_retained(cx);
        assert_eq!(idle_chunks, 1024 * 1024);
        assert_eq!(idle_elements, 0);

        draw_window(cx, window.into());
        assert_eq!(arena_retained(cx).0, heavy_chunks);
    }

    #[gpui::test]
    fn test_closing_a_window_before_its_reclaim_still_frees_its_arena(cx: &mut TestAppContext) {
        let idle_window = cx.add_window(|_, _| QuadGrid {
            quads: Rc::new(Cell::new(1)),
        });
        draw_window(cx, idle_window.into());
        cx.executor().advance_clock(Duration::from_secs(3));
        cx.run_until_parked();

        let heavy_window = cx.add_window(|_, _| QuadGrid {
            quads: Rc::new(Cell::new(20_000)),
        });
        draw_window(cx, heavy_window.into());
        assert!(cx.update(|cx| cx.element_arena.borrow().capacity()) > 1024 * 1024);
        heavy_window
            .update(cx, |_, window, _| window.remove_window())
            .unwrap();

        cx.executor().advance_clock(Duration::from_secs(3));
        cx.run_until_parked();
        assert_eq!(
            cx.update(|cx| cx.element_arena.borrow().capacity()),
            1024 * 1024
        );
    }

    /// Prints how long the first heavy draw after an idle reclaim takes next
    /// to the same draw with the high-water capacity still retained, three
    /// runs each. Run with `--release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn regrow_after_idle_reclaim_timing() {
        const HEAVY: usize = 20_000;
        let mut cx = TestAppContext::single();
        let quads = Rc::new(Cell::new(HEAVY));
        let window = cx.add_window({
            let quads = quads.clone();
            move |_, _| QuadGrid { quads }
        });
        let mut retained = Vec::new();
        let mut regrown = Vec::new();
        for _ in 0..3 {
            quads.set(HEAVY);
            draw_window(&mut cx, window.into());
            quads.set(1);
            draw_window(&mut cx, window.into());
            quads.set(HEAVY);
            let start = std::time::Instant::now();
            draw_window(&mut cx, window.into());
            retained.push(start.elapsed());

            quads.set(1);
            draw_window(&mut cx, window.into());
            cx.executor().advance_clock(Duration::from_secs(3));
            cx.run_until_parked();
            let (quads_capacity, arena_capacity) = retained_capacity(&mut cx, window.into());
            assert!(quads_capacity <= MIN_RETAINED_CAPACITY && arena_capacity == 1024 * 1024);
            quads.set(HEAVY);
            let start = std::time::Instant::now();
            draw_window(&mut cx, window.into());
            regrown.push(start.elapsed());
        }
        println!("first heavy draw with capacity retained: {retained:?}");
        println!("first heavy draw after idle reclaim:     {regrown:?}");
    }

    #[gpui::test]
    fn test_fullscreen_toggle_reports_current_bounds(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let handle = AnyWindowHandle::from(window);
        let notifications = Rc::new(Cell::new(0));
        window
            .update(cx, {
                let notifications = notifications.clone();
                |_, window, cx| {
                    cx.observe_window_bounds(window, move |_, _, _| {
                        notifications.set(notifications.get() + 1)
                    })
                    .detach();
                }
            })
            .unwrap();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.is_fullscreen(),
                    window.bounds().size,
                    window.viewport_size(),
                )
            })
            .unwrap()
        };
        let initial_size = window_state(cx).1;

        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.run_until_parked();
        assert_eq!(window_state(cx), (true, initial_size, initial_size));
        assert_eq!(notifications.get(), 1);

        let resized_size = size(px(800.), px(600.));
        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.simulate_window_resize(handle, resized_size);
        cx.run_until_parked();
        assert_eq!(window_state(cx), (false, resized_size, resized_size));
    }

    /// Platforms that stop requesting frames for idle windows (currently web)
    /// rely on the frame waker firing whenever frame demand arises; a demand
    /// source that skips the waker shows up there as a window that silently
    /// stops repainting until unrelated activity wakes it.
    #[gpui::test]
    fn test_frame_waker_fires_on_frame_demand(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.test_window(window.into());
        // This test exercises idle wakeups, not the inactive-window frame limit.
        test_window.simulate_active_status_change(true);

        // Windows start dirty, and that can predate waker installation;
        // installing the waker must deliver the pending wake or the first
        // frame would never be requested.
        assert!(
            test_window.frame_wake_count() >= 1,
            "opening a window must wake the frame source for the initial frame"
        );

        // Serve outstanding demand (present the frame drawn by `add_window`).
        test_window.simulate_frame_request(RequestFrameOptions::default());

        // An idle window must not wake on clean frames or plain updates, or
        // the frame source could never stop.
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        window.update(cx, |_, _, _| {}).unwrap();
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "clean frames and non-notifying updates must not wake the frame source"
        );

        // Notifying a view in an idle window is the core demand signal.
        window.update(cx, |_, _, cx| cx.notify()).unwrap();
        assert!(
            test_window.frame_wake_count() > baseline,
            "notifying a view in an idle window must wake the frame source"
        );

        // Serving that demand returns to idle without further wakes.
        test_window.simulate_frame_request(RequestFrameOptions::default());
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "serving demand must return the window to idle"
        );

        // Next-frame callbacks create demand without dirtying the window.
        window
            .update(cx, |_, window, _| window.on_next_frame(|_, _| {}))
            .unwrap();
        assert!(
            test_window.frame_wake_count() > baseline,
            "scheduling a next-frame callback in an idle window must wake the frame source"
        );
    }

    /// Demand that is not a dirty window must still re-arm the frame source
    /// after a frame, or platforms that stop requesting frames for idle
    /// windows (macOS, Windows, X11) stop presenting while GPUI still wants
    /// presentation: high-rate input sustains presentation for a while after
    /// it stops.
    /// A scene that moves something presents at the motion rate while the
    /// window is active, never slower than a sweep, and an inactive window
    /// keeps its cap.
    #[test]
    fn moving_scenes_present_at_the_motion_rate() {
        let inactive = Some(Duration::from_millis(250));
        let still = super::scene_animation_interval(true, false, inactive);
        let moving = super::scene_animation_interval(true, true, inactive);
        assert!(moving <= still);
        assert_eq!(moving, super::time_motion_frame_interval().min(super::time_animation_frame_interval()));
        assert_eq!(super::scene_animation_interval(false, true, inactive), Duration::from_millis(250));
    }

    /// Input before the window lost focus no longer keeps it presenting at
    /// the display's rate once it is unfocused; input after does.
    #[gpui::test]
    fn losing_focus_ends_a_high_rate_input_sustain(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.test_window(window.into());
        let burst = |window: &mut Window| {
            let mut tracker = window.input_rate_tracker.borrow_mut();
            for _ in 0..64 {
                tracker.record_input();
            }
            tracker.is_high_rate()
        };
        assert!(window.update(cx, |_, window, _| burst(window)).unwrap());
        test_window.simulate_active_status_change(false);
        cx.run_until_parked();
        assert!(
            !window
                .update(cx, |_, window, _| window.input_rate_tracker.borrow().is_high_rate())
                .unwrap(),
            "the sustain from before the window lost focus should have ended"
        );
        assert!(
            window.update(cx, |_, window, _| burst(window)).unwrap(),
            "input to the unfocused window sustains presentation again"
        );
    }

    #[gpui::test]
    fn test_frame_waker_rearms_for_non_dirty_demand(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.test_window(window.into());
        test_window.simulate_frame_request(RequestFrameOptions::default());
        test_window.simulate_frame_request(RequestFrameOptions::default());

        // Record a burst of input fast enough to count as high-rate.
        window
            .update(cx, |_, window, _| {
                let mut tracker = window.input_rate_tracker.borrow_mut();
                for _ in 0..64 {
                    tracker.record_input();
                }
                assert!(tracker.is_high_rate());
            })
            .unwrap();
        let baseline = test_window.frame_wake_count();
        let presented = window.update(cx, |_, window, _| {
            window.present_trace = Some(crate::PresentTrace::journal(false));
            window.last_present_at.get()
        }).unwrap();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        if super::skip_clean_sustain() {
            assert_eq!(window.update(cx, |_, window, _| window.last_present_at.get()).unwrap(), presented);
            test_window.queue_present_outcomes([PresentOutcome::Deferred]);
            test_window.simulate_frame_request(PRESENT_ONLY);
            assert!(window.update(cx, |_, window, _| window.needs_present.get()).unwrap());
            test_window.simulate_frame_request(RequestFrameOptions::default());
            assert!(!window.update(cx, |_, window, _| window.needs_present.get()).unwrap());
            let events = window.update(cx, |_, window, _| window.take_present_trace()).unwrap().join("\n");
            assert!(events.contains("skipped clean sustain"));
            assert!(events.contains("required=true") && events.contains("Deferred"));
            assert!(events.contains("owed=true") && events.contains("Presented"));
        }
        assert!(
            test_window.frame_wake_count() > baseline,
            "sustained presentation after high-rate input must re-arm the frame source"
        );

        // Once the sustain period ends, a clean frame returns to idle.
        window
            .update(cx, |_, window, _| {
                window.input_rate_tracker.borrow_mut().sustain_until = std::time::Instant::now();
            })
            .unwrap();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "a clean frame after high-rate input ends must return to idle"
        );
    }

    /// A frame request that arrives while next-frame callbacks are pending
    /// must never strand them: either the frame runs them, or (when the
    /// inactive-window frame-rate throttle defers the frame) the waker fires
    /// so another request is delivered.
    #[gpui::test]
    fn test_pending_next_frame_callbacks_are_not_stranded(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.test_window(window.into());
        // Establish a recent last-frame time so the inactive-window throttle
        // can engage on the next request.
        test_window.simulate_frame_request(RequestFrameOptions::default());

        let callback_ran = Rc::new(Cell::new(false));
        window
            .update(cx, {
                let callback_ran = callback_ran.clone();
                move |_, window, _| {
                    window.on_next_frame(move |_, _| callback_ran.set(true));
                }
            })
            .unwrap();

        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        // The test window is inactive, so this request throttles to ~30fps
        // when it lands within the throttle interval of the previous frame
        // (the common case here, but timing-dependent): the callback is
        // deferred and the waker must re-arm the frame source. On a slow run
        // the request instead lands outside the interval and runs the
        // callback directly.
        assert!(
            test_window.frame_wake_count() > baseline || callback_ran.get(),
            "a frame request with pending next-frame callbacks must either run them or re-arm the frame source"
        );
    }

    struct CountsRenders(Rc<Cell<usize>>);

    impl Render for CountsRenders {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.0.set(self.0.get() + 1);
            div()
        }
    }

    /// An unfocused window that is dirty only because a view notified, with
    /// no next-frame callback pending, is held to the inactive frame interval
    /// like an animating one, and the deferred redraw is not lost.
    #[gpui::test]
    fn test_inactive_window_throttles_notify_driven_redraws(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let window = cx.update(|cx| {
            cx.open_window_sync(
                WindowOptions {
                    inactive_frame_interval: Some(Duration::from_secs(3600)),
                    ..Default::default()
                },
                {
                    let renders = renders.clone();
                    move |_, cx| cx.new(|_| CountsRenders(renders))
                },
            )
            .unwrap()
        });
        let test_window = cx.test_window(window.into());
        test_window.simulate_frame_request(RequestFrameOptions::default());
        // Dirtied from outside an update: in tests an effect flush draws
        // every dirty window itself, and the frame request would find a
        // clean one.
        let invalidator = window
            .update(cx, |_, window, _| window.invalidator.clone())
            .unwrap();
        invalidator.set_dirty(true, #[cfg(feature = "profiler")] gpui_scheduler::Instant::now);
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        // Only the deferral re-arms the frame source. The render count cannot
        // tell the two apart here: deferring schedules a frame through an
        // update, and the test harness draws on that flush.
        assert!(
            test_window.frame_wake_count() > baseline,
            "the redraw waits out the inactive interval and re-arms the frame source"
        );

        test_window.simulate_active_status_change(true);
        let drawn = renders.get();
        invalidator.set_dirty(true, #[cfg(feature = "profiler")] gpui_scheduler::Instant::now);
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert!(renders.get() > drawn, "an active window redraws at once");
        assert_eq!(test_window.frame_wake_count(), baseline, "and defers nothing");
    }

    /// A frame the inactive-window cap refuses is asked for again for when
    /// the cap allows it, from a platform that can wait for a deadline,
    /// rather than on every request until then.
    #[gpui::test]
    fn test_throttled_frame_is_requested_for_when_the_cap_allows_it(cx: &mut TestAppContext) {
        let interval = Duration::from_secs(3600);
        let renders = Rc::new(Cell::new(0));
        let window = cx.update(|cx| {
            cx.open_window_sync(
                WindowOptions {
                    inactive_frame_interval: Some(interval),
                    ..Default::default()
                },
                {
                    let renders = renders.clone();
                    move |_, cx| cx.new(|_| CountsRenders(renders))
                },
            )
            .unwrap()
        });
        let test_window = cx.test_window(window.into());
        test_window.simulate_frame_request(RequestFrameOptions::default());
        let drawn_at = std::time::Instant::now();
        test_window.accept_frame_deadlines();
        let invalidator = window
            .update(cx, |_, window, _| window.invalidator.clone())
            .unwrap();
        invalidator.set_dirty(true, #[cfg(feature = "profiler")] gpui_scheduler::Instant::now);
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());

        let deadlines = test_window.frame_deadlines();
        assert_eq!(deadlines.len(), 1, "the refused frame is asked for once");
        assert!(
            deadlines[0] >= drawn_at + interval - Duration::from_secs(1)
                && deadlines[0] <= std::time::Instant::now() + interval,
            "for when the cap allows the next frame"
        );
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "instead of waking the frame source for the next request"
        );
    }

    /// A scene that animates on its own, with nothing else to draw, asks for
    /// its next step's frame from a platform that can wait for it, instead of
    /// waking for every request in between; one that cannot is woken as
    /// before.
    #[gpui::test]
    fn test_time_animation_asks_for_its_next_step(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.test_window(window.into());
        test_window.simulate_frame_request(RequestFrameOptions::default());
        test_window.simulate_frame_request(RequestFrameOptions::default());

        let presented_at = std::time::Instant::now();
        let animate = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| {
                    window.scene_animates.set(true);
                    window.last_present_at.set(Some(presented_at));
                })
                .unwrap();
        };

        animate(cx);
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert!(
            test_window.frame_wake_count() > baseline,
            "a platform without deadlines is woken for the next request"
        );

        test_window.accept_frame_deadlines();
        animate(cx);
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        let inactive_frame_interval = WindowOptions::default().inactive_frame_interval;
        assert_eq!(
            test_window.frame_deadlines(),
            vec![
                presented_at
                    + super::scene_animation_interval(false, false, inactive_frame_interval)
                    - super::TIME_ANIMATION_FRAME_SLACK
            ],
            "the next step is asked for when its present falls due"
        );
        assert_eq!(test_window.frame_wake_count(), baseline);

        // Other demand still asks for the next frame at once: here an
        // animation whose callback schedules the next one, in an active
        // window so the inactive-window cap does not defer it.
        test_window.simulate_active_status_change(true);
        animate(cx);
        window
            .update(cx, |_, window, _| {
                window.on_next_frame(|window, _| window.on_next_frame(|_, _| {}))
            })
            .unwrap();
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert!(test_window.frame_wake_count() > baseline);
    }

    /// A platform that took the deadline of an animating scene's next step
    /// has stopped its frame source to wait for it, so it is not also asked
    /// to schedule a frame, which would start the source again; one that
    /// declined is scheduled as before.
    #[gpui::test]
    fn test_time_animation_waiting_for_its_next_step_schedules_no_frame(cx: &mut TestAppContext) {
        for takes_deadlines in [true, false] {
            let window = cx.add_window(|_, _| EmptyView);
            let test_window = cx.test_window(window.into());
            test_window.simulate_frame_request(RequestFrameOptions::default());
            test_window.simulate_frame_request(RequestFrameOptions::default());
            // An idle window's frames ask for no further one.
            for _ in 0..4 {
                test_window.simulate_scheduled_frame();
            }
            assert!(!test_window.frame_scheduled());

            if takes_deadlines {
                test_window.accept_frame_deadlines();
            }
            window
                .update(cx, |_, window, _| {
                    window.scene_animates.set(true);
                    window.last_present_at.set(Some(std::time::Instant::now()));
                })
                .unwrap();
            test_window.simulate_frame_request(RequestFrameOptions::default());
            assert_eq!(
                test_window.frame_scheduled(),
                !takes_deadlines,
                "takes deadlines: {takes_deadlines}"
            );
        }
    }

    #[gpui::test]
    fn test_window_reports_no_raw_handle_instead_of_panicking(cx: &mut TestAppContext) {
        use raw_window_handle::{HandleError, HasDisplayHandle as _, HasWindowHandle as _};

        let window = cx.add_window(|_, _| EmptyView);
        window
            .update(cx, |_, window, _| {
                assert!(matches!(
                    window.window_handle(),
                    Err(HandleError::NotSupported)
                ));
                assert!(matches!(
                    window.display_handle(),
                    Err(HandleError::NotSupported)
                ));
            })
            .unwrap();
    }

    #[gpui::test]
    fn test_appearance_change_runs_after_app_update(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let observed_appearance = Rc::new(Cell::new(None));
        let _subscription = window
            .update(cx, {
                let observed_appearance = observed_appearance.clone();
                move |_, window, _| {
                    window.observe_window_appearance(move |window, _| {
                        observed_appearance.set(Some(window.appearance()));
                    })
                }
            })
            .unwrap();
        let test_window = cx.test_window(window.into());

        cx.update(|_| {
            test_window.simulate_appearance_change(WindowAppearance::Dark);
            assert_eq!(observed_appearance.get(), None);
        });
        cx.run_until_parked();

        assert_eq!(observed_appearance.get(), Some(WindowAppearance::Dark));
    }

    #[gpui::test]
    fn queued_frame_callback_wakes_a_parked_render_loop(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.test_window(window.into());

        assert!(test_window.simulate_scheduled_frame());
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());

        cx.update_window(window.into(), |_, window, _| {
            window.active.set(true);
            window.on_next_frame(|_, _| {});
        })
        .unwrap();
        assert!(
            test_window.frame_scheduled(),
            "queuing work on a parked window must wake the render loop"
        );

        assert!(test_window.simulate_scheduled_frame());
        assert!(
            test_window.frame_scheduled(),
            "presenting the frame must await one compositor callback"
        );
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());
    }

    #[gpui::test]
    fn pending_presentation_wakes_a_parked_render_loop(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.test_window(window.into());

        assert!(test_window.simulate_scheduled_frame());
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());

        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        assert!(
            test_window.frame_scheduled(),
            "a rendered scene awaiting presentation must wake the render loop"
        );
    }

    fn open_render_counting_window(
        cx: &mut TestAppContext,
    ) -> (WindowHandle<CountsRenders>, TestWindow, Rc<Cell<usize>>) {
        let renders = Rc::new(Cell::new(0));
        let window = cx.update(|cx| {
            cx.open_window_sync(WindowOptions::default(), {
                let renders = renders.clone();
                move |_, cx| cx.new(|_| CountsRenders(renders))
            })
            .unwrap()
        });
        let test_window = cx.test_window(window.into());
        test_window.simulate_active_status_change(true);
        test_window.simulate_frame_request(RequestFrameOptions::default());
        (window, test_window, renders)
    }

    const PRESENT_ONLY: RequestFrameOptions = RequestFrameOptions {
        require_presentation: true,
        force_render: false,
        signal_at: None,
        signal_source: crate::FrameRequestSource::NativeCallback,
    };

    /// A present the platform deferred (no surface to render into) keeps its
    /// frame owed: the window stays marked for presentation, the frame
    /// source is re-armed, the last present is not moved, and the next
    /// request presents the retained scene without rendering it again.
    #[gpui::test]
    fn a_deferred_present_keeps_the_frame_owed(cx: &mut TestAppContext) {
        let (window, test_window, renders) = open_render_counting_window(cx);
        let presented_at = window
            .update(cx, |_, window, _| {
                assert!(!window.needs_present.get(), "the first frame presented");
                window.last_present_at.get()
            })
            .unwrap();
        assert!(presented_at.is_some());

        test_window.queue_present_outcomes([PresentOutcome::Deferred]);
        let drawn = renders.get();
        let wakes = test_window.frame_wake_count();
        test_window.simulate_frame_request(PRESENT_ONLY);
        window
            .update(cx, |_, window, _| {
                assert!(
                    window.needs_present.get(),
                    "a deferred present leaves the frame owed"
                );
                assert_eq!(
                    window.last_present_at.get(),
                    presented_at,
                    "and does not count as a present"
                );
            })
            .unwrap();
        assert_eq!(
            test_window.frame_wake_count(),
            wakes + 1,
            "the frame source is re-armed once for the retry"
        );

        test_window.simulate_frame_request(RequestFrameOptions::default());
        window
            .update(cx, |_, window, _| {
                assert!(
                    !window.needs_present.get(),
                    "the retry presented the owed frame"
                );
                assert_ne!(window.last_present_at.get(), presented_at);
            })
            .unwrap();
        assert_eq!(
            renders.get(),
            drawn,
            "the retry re-presents the retained scene without rendering it"
        );
        assert_eq!(
            test_window.frame_wake_count(),
            wakes + 1,
            "and once it lands nothing re-arms the frame source"
        );
    }

    /// An atlas that has run far enough ahead of every window's last present
    /// that each retained scene may name retired tiles.
    struct AgedAtlas(crate::HeadlessAtlas);

    impl crate::PlatformAtlas for AgedAtlas {
        fn get_or_insert_with<'a>(
            &self,
            key: crate::AtlasKey,
            build: &mut dyn FnMut() -> anyhow::Result<
                Option<(crate::Size<crate::DevicePixels>, std::borrow::Cow<'a, [u8]>)>,
            >,
        ) -> anyhow::Result<Option<crate::AtlasTile>> {
            self.0.get_or_insert_with(key, build)
        }

        fn remove(&self, key: &crate::AtlasKey) {
            self.0.remove(key);
        }

        fn remove_where(&self, predicate: &mut dyn FnMut(&crate::AtlasKey) -> bool) {
            self.0.remove_where(predicate);
        }

        fn texture_bytes(&self, texture_id: crate::AtlasTextureId) -> usize {
            self.0.texture_bytes(texture_id)
        }

        fn take_glyphs_invalidated(&self) -> bool {
            self.0.take_glyphs_invalidated()
        }

        fn frame_index(&self) -> u64 {
            crate::ATLAS_TILE_MAX_IDLE_FRAMES
        }
    }

    /// A deferral does not advance the window's last-presented atlas frame,
    /// so a stale scene's owed frame still looks stale on every retry. The
    /// scene is rebuilt once for the run of deferrals, not once per retry,
    /// and the next stale present after one lands rebuilds it again.
    #[gpui::test]
    fn retries_of_a_deferred_present_rebuild_a_stale_scene_once(cx: &mut TestAppContext) {
        let (window, test_window, renders) = open_render_counting_window(cx);
        window
            .update(cx, |_, window, _| {
                window.sprite_atlas =
                    Rc::new(AgedAtlas(crate::HeadlessAtlas::default()));
                assert!(window.rendered_scene_may_reference_retired_tiles());
            })
            .unwrap();

        test_window.queue_present_outcomes([
            PresentOutcome::Deferred,
            PresentOutcome::Deferred,
            PresentOutcome::Deferred,
        ]);
        let drawn = renders.get();
        for _ in 0..3 {
            test_window.simulate_frame_request(PRESENT_ONLY);
        }
        assert_eq!(
            renders.get(),
            drawn + 1,
            "the first retry rebuilds the stale scene and the rest present it"
        );

        test_window.simulate_frame_request(PRESENT_ONLY);
        assert_eq!(renders.get(), drawn + 1, "the landing present draws nothing");
        window
            .update(cx, |_, window, _| assert!(!window.needs_present.get()))
            .unwrap();

        test_window.simulate_frame_request(PRESENT_ONLY);
        assert_eq!(
            renders.get(),
            drawn + 2,
            "a stale present after one landed rebuilds the scene again"
        );
    }

    /// The frame loop re-arms while a present is owed, which is only safe
    /// because presented and dropped frames both clear it: a platform whose
    /// every present failed would otherwise be asked for a frame on every
    /// request. Errors must stay `Dropped`, never `Deferred`.
    #[gpui::test]
    fn presented_and_dropped_frames_do_not_re_arm_the_frame_source(cx: &mut TestAppContext) {
        let (window, test_window, _renders) = open_render_counting_window(cx);

        for outcome in [PresentOutcome::Presented, PresentOutcome::Dropped] {
            test_window.queue_present_outcomes([outcome]);
            let wakes = test_window.frame_wake_count();
            test_window.simulate_frame_request(PRESENT_ONLY);
            window
                .update(cx, |_, window, _| {
                    assert!(
                        !window.needs_present.get(),
                        "a {outcome:?} present clears the owed frame"
                    );
                })
                .unwrap();
            assert_eq!(
                test_window.frame_wake_count(),
                wakes,
                "a {outcome:?} present does not re-arm the frame source"
            );
        }
    }

    #[gpui::test]
    fn callback_queued_during_a_frame_requests_a_follow_up(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.test_window(window.into());

        let callback_ran = Rc::new(Cell::new(false));
        cx.update_window(window.into(), |_, window, _| {
            // Inactive windows are frame-rate throttled, which would defer the
            // ticks this test drives manually.
            window.active.set(true);
            let callback_ran = callback_ran.clone();
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |_, _| callback_ran.set(true));
            });
        })
        .unwrap();

        assert!(test_window.simulate_scheduled_frame());
        assert!(!callback_ran.get());
        assert!(
            test_window.frame_scheduled(),
            "a callback queued mid-frame must schedule a follow-up before the loop parks"
        );

        assert!(test_window.simulate_scheduled_frame());
        assert!(callback_ran.get());
    }

    struct RootView {
        explicit_size: bool,
        child_bounds: Rc<Cell<Bounds<Pixels>>>,
    }

    impl Render for RootView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let child_bounds = self.child_bounds.clone();
            let root = div().flex().flex_col().child(
                canvas(
                    move |bounds, _, _| child_bounds.set(bounds),
                    |_, _, _, _| {},
                )
                .size_full(),
            );
            if self.explicit_size {
                root.w(px(300.)).h(px(200.))
            } else {
                root
            }
        }
    }

    #[test]
    fn auto_sized_window_root_fills_the_window() {
        let mut cx = TestAppContext::single();
        let child_bounds = Rc::new(Cell::new(Bounds::default()));
        let window = cx.add_window({
            let child_bounds = child_bounds.clone();
            move |_, _| RootView {
                explicit_size: false,
                child_bounds,
            }
        });

        let viewport_size = cx
            .update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                window.viewport_size()
            })
            .unwrap();

        assert_eq!(child_bounds.get().size, viewport_size);
    }

    #[test]
    fn explicitly_sized_window_root_keeps_its_size() {
        let mut cx = TestAppContext::single();
        let child_bounds = Rc::new(Cell::new(Bounds::default()));
        let window = cx.add_window({
            let child_bounds = child_bounds.clone();
            move |_, _| RootView {
                explicit_size: true,
                child_bounds,
            }
        });

        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();

        assert_eq!(child_bounds.get().size, size(px(300.), px(200.)));
    }

    struct FileDragView {
        path: PathBuf,
        observed_drag_moves: Rc<RefCell<Vec<Point<Pixels>>>>,
        observed_drops: Rc<RefCell<Vec<PathBuf>>>,
    }

    struct FileDropExitView(Rc<Cell<usize>>);

    impl Render for FileDropExitView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().on_file_drop_exit({
                let observed_file_drop_exit = self.0.clone();
                move |_, _, _| observed_file_drop_exit.set(observed_file_drop_exit.get() + 1)
            })
        }
    }

    impl Render for FileDragView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("file-drag")
                .size_full()
                .on_drag(self.path.clone(), |_, _, _, cx| {
                    assert!(!cx.has_active_drag());
                    cx.new(|_| Empty)
                })
                .external_drag_payload(|path: &PathBuf, _, cx| {
                    assert!(cx.has_active_drag());
                    Some(ExternalDragPayload::Files(FileDragPaths::new([(
                        path.clone(),
                        true,
                    )])))
                })
                .on_drag_move({
                    let observed_drag_moves = self.observed_drag_moves.clone();
                    move |event: &DragMoveEvent<PathBuf>, _, cx| {
                        assert_eq!(event.dragged_item().downcast_ref(), Some(event.drag(cx)));
                        observed_drag_moves.borrow_mut().push(event.event.position);
                    }
                })
                .can_drop(|_, _, cx| {
                    assert!(!cx.has_active_drag());
                    true
                })
                .on_drop({
                    let observed_drops = self.observed_drops.clone();
                    move |path: &PathBuf, _, cx| {
                        assert!(!cx.has_active_drag());
                        observed_drops.borrow_mut().push(path.clone());
                    }
                })
        }
    }

    struct Drag {
        window: AnyWindowHandle,
        observed_drag_moves: Rc<RefCell<Vec<Point<Pixels>>>>,
        observed_drops: Rc<RefCell<Vec<PathBuf>>>,
    }

    fn start_drag(cx: &mut TestAppContext, path: PathBuf, platform_result: bool) -> Drag {
        let observed_drag_moves = Rc::new(RefCell::new(Vec::new()));
        let observed_drops = Rc::new(RefCell::new(Vec::new()));
        let window: AnyWindowHandle = cx
            .add_window({
                let observed_drag_moves = observed_drag_moves.clone();
                let observed_drops = observed_drops.clone();
                move |_, _| FileDragView {
                    path,
                    observed_drag_moves,
                    observed_drops,
                }
            })
            .into();
        cx.test_window(window)
            .set_start_external_drag_result(platform_result);

        let update_result = cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseDownEvent {
                    position: point(px(10.), px(10.)),
                    button: MouseButton::Left,
                    modifiers: Default::default(),
                    click_count: 1,
                    first_mouse: false,
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseMoveEvent {
                    position: point(px(20.), px(20.)),
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to start drag: {update_result:?}"
        );

        assert!(cx.test_window(window).external_drag_files().is_empty());
        Drag {
            window,
            observed_drag_moves,
            observed_drops,
        }
    }

    #[gpui::test]
    fn file_drag_hands_the_platform_absolute_paths(cx: &mut TestAppContext) {
        let current_dir = std::env::current_dir().unwrap();
        for (path, expected) in [
            (
                PathBuf::from("relative-drag"),
                vec![(current_dir.join("relative-drag"), true)],
            ),
            (PathBuf::new(), Vec::new()),
        ] {
            let drag = start_drag(cx, path, true);
            let update_result = cx.update_window(drag.window, |_, window, cx| {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(-1.), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
            });
            assert!(
                update_result.is_ok(),
                "failed to promote drag: {update_result:?}"
            );
            assert_eq!(cx.test_window(drag.window).external_drag_files(), expected);
        }
    }

    #[gpui::test]
    fn file_drag_is_promoted_once_and_restored_in_source_window(cx: &mut TestAppContext) {
        let successful_path = std::env::temp_dir().join("successful-drag");
        let successful = start_drag(cx, successful_path.clone(), true);
        let outside_position = point(px(-1.), px(20.));
        let update_result = cx.update_window(successful.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to promote drag: {update_result:?}"
        );
        assert_eq!(
            cx.test_window(successful.window).external_drag_files(),
            [(successful_path.clone(), true)]
        );
        // Views must still see the move that leaves the window, otherwise they never learn to tear
        // down the drag state they built up while the pointer was inside.
        assert_eq!(
            successful.observed_drag_moves.borrow().last(),
            Some(&outside_position)
        );

        let first_destination_exit_count = Rc::new(Cell::new(0));
        let first_destination: AnyWindowHandle = cx
            .add_window({
                let first_destination_exit_count = first_destination_exit_count.clone();
                move |_, _| FileDropExitView(first_destination_exit_count)
            })
            .into();
        let second_destination_exit_count = Rc::new(Cell::new(0));
        let second_destination: AnyWindowHandle = cx
            .add_window({
                let second_destination_exit_count = second_destination_exit_count.clone();
                move |_, _| FileDropExitView(second_destination_exit_count)
            })
            .into();
        let reentry_position = point(px(30.), px(30.));
        let external_paths = || ExternalPaths([successful_path.clone()].into_iter().collect());
        let update_result = cx.update_window(first_destination, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 0);
        });
        assert!(
            update_result.is_ok(),
            "failed to handle drag in first destination window: {update_result:?}"
        );

        let update_result = cx.update_window(second_destination, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke: Keystroke::parse("down").expect("valid keystroke"),
                    is_held: false,
                    prefer_character_input: false,
                }),
                cx,
            );
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 0);

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 1);
        });
        assert!(
            update_result.is_ok(),
            "failed to handle drag in second destination window: {update_result:?}"
        );

        let update_result = cx.update_window(successful.window, |_, window, cx| {
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );
            assert_eq!(
                successful.observed_drag_moves.borrow().last(),
                Some(&reentry_position)
            );

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );

            window.dispatch_event(
                FileDropEvent::Submit {
                    position: reentry_position,
                }
                .to_platform_input(),
                cx,
            );
            assert_eq!(
                successful.observed_drops.borrow().as_slice(),
                std::slice::from_ref(&successful_path)
            );
            assert!(!cx.has_active_drag());

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            window.dispatch_event(FileDropEvent::Ended.to_platform_input(), cx);
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to restore drag in source window: {update_result:?}"
        );

        let cancelled_path = PathBuf::from("/tmp/cancelled-drag");
        let cancelled = start_drag(cx, cancelled_path.clone(), true);
        let update_result = cx.update_window(cancelled.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: ExternalPaths([cancelled_path].into_iter().collect()),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );
            assert!(cx.stop_active_drag(window));
            assert!(!cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to cancel restored drag: {update_result:?}"
        );
        assert!(!cx.update(|cx| cx.end_platform_drag(cancelled.window.window_id())));

        let removed_path = PathBuf::from("/tmp/removed-window-drag");
        let removed = start_drag(cx, removed_path, true);
        let removed_window_id = removed.window.window_id();
        let update_result = cx.update_window(removed.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());
            window.remove_window();
        });
        assert!(
            update_result.is_ok(),
            "failed to remove drag source window: {update_result:?}"
        );
        assert!(!cx.update(|cx| cx.end_platform_drag(removed_window_id)));

        let failed_path = std::env::temp_dir().join("failed-drag");
        let failed = start_drag(cx, failed_path.clone(), false);
        let update_result = cx.update_window(failed.window, |_, window, cx| {
            for x_position in [-1., -2.] {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(x_position), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
            }
            assert!(cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to retain drag after platform failure: {update_result:?}"
        );
        assert_eq!(
            cx.test_window(failed.window).external_drag_files(),
            [(failed_path, true)]
        );
    }

    #[gpui::test]
    fn test_external_file_drop_after_key_down(cx: &mut TestAppContext) {
        struct FileDropView(Rc<RefCell<Vec<PathBuf>>>);

        impl Render for FileDropView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().on_drop({
                    let observed_drops = self.0.clone();
                    move |paths: &ExternalPaths, _, _| {
                        observed_drops
                            .borrow_mut()
                            .extend(paths.paths().iter().cloned())
                    }
                })
            }
        }

        let observed_drops = Rc::new(RefCell::new(Vec::new()));
        let window: AnyWindowHandle = cx
            .add_window({
                let observed_drops = observed_drops.clone();
                move |_, _| FileDropView(observed_drops)
            })
            .into();
        let dropped_path = PathBuf::from("/tmp/dropped-after-key-down");
        let position = point(px(30.), px(30.));

        let update_result = cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke: Keystroke::parse("down").expect("valid keystroke"),
                    is_held: false,
                    prefer_character_input: false,
                }),
                cx,
            );
            assert!(window.last_input_was_keyboard());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position,
                    paths: ExternalPaths([dropped_path.clone()].into_iter().collect()),
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(FileDropEvent::Pending { position }.to_platform_input(), cx);
            window.dispatch_event(FileDropEvent::Submit { position }.to_platform_input(), cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to drop files: {update_result:?}"
        );
        assert_eq!(observed_drops.borrow().as_slice(), [dropped_path]);
    }

    struct FocusForwarder {
        a: FocusHandle,
        b: FocusHandle,
    }

    impl Render for FocusForwarder {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .child(div().w(px(50.)).h(px(50.)).track_focus(&self.a))
                .child(div().w(px(50.)).h(px(50.)).track_focus(&self.b))
        }
    }

    /// When a focus listener moves focus again (e.g. a dock forwarding focus to its
    /// active panel), the resulting focus events must be dispatched without waiting
    /// for an unrelated redraw of the window.
    #[gpui::test]
    fn test_focus_moved_by_focus_listener_is_dispatched(cx: &mut TestAppContext) {
        let b_focus_count = Rc::new(Cell::new(0));
        let window = cx.add_window({
            let b_focus_count = b_focus_count.clone();
            move |window, cx| {
                let a = cx.focus_handle();
                let b = cx.focus_handle();
                cx.on_focus(&a, window, |this: &mut FocusForwarder, window, cx| {
                    let b = this.b.clone();
                    window.focus(&b, cx);
                })
                .detach();
                cx.on_focus(&b, window, move |_, _, _| {
                    b_focus_count.set(b_focus_count.get() + 1);
                })
                .detach();
                FocusForwarder { a, b }
            }
        });

        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();
        cx.executor().run_until_parked();

        window
            .update(cx, |this, window, cx| {
                let a = this.a.clone();
                window.focus(&a, cx);
            })
            .unwrap();
        cx.executor().run_until_parked();

        window
            .update(cx, |this, window, _| {
                assert!(this.b.is_focused(window));
            })
            .unwrap();
        assert_eq!(b_focus_count.get(), 1);
    }

    #[gpui::test]
    fn claimed_touch_drag_receives_movement_and_release(cx: &mut TestAppContext) {
        let events = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let events = events.clone();
            move |_, _| TouchDragListener { events }
        });
        let touch = TouchId(1);

        dispatch_touch(window, cx, touch, TouchPhase::Started, 10.);
        dispatch_touch(window, cx, touch, TouchPhase::Moved, 30.);
        dispatch_touch(window, cx, touch, TouchPhase::Ended, 40.);

        assert_eq!(
            events.borrow().as_slice(),
            [
                (TouchPhase::Started, px(10.)),
                (TouchPhase::Moved, px(30.)),
                (TouchPhase::Ended, px(40.)),
            ]
        );
    }

    #[gpui::test]
    fn back_gesture_is_claimed_by_the_innermost_listener(cx: &mut TestAppContext) {
        let claims = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let claims = claims.clone();
            move |_, _| BackListeners { claims }
        });
        let dispatch_back = |cx: &mut TestAppContext, x: f32| {
            window
                .update(cx, |_, window, cx| {
                    window
                        .dispatch_event(
                            BackGestureEvent {
                                phase: BackGesturePhase::Started,
                                start_position: point(px(x), px(10.)),
                                progress: 0.,
                            }
                            .to_platform_input(),
                            cx,
                        )
                        .default_prevented
                })
                .unwrap()
        };
        assert!(dispatch_back(cx, 10.));
        assert!(dispatch_back(cx, 80.));
        assert!(!dispatch_back(cx, 150.));
        assert_eq!(claims.borrow().as_slice(), ["inner", "outer"]);
    }

    struct BackListeners {
        claims: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for BackListeners {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let claim = |name: &'static str| {
                let claims = self.claims.clone();
                move |_: &BackGestureEvent, _: &mut Window, _: &mut crate::App| {
                    claims.borrow_mut().push(name)
                }
            };
            div().size_full().child(
                div()
                    .w(px(100.))
                    .h_full()
                    .on_back_gesture(claim("outer"))
                    .child(div().w(px(50.)).h_full().on_back_gesture(claim("inner"))),
            )
        }
    }

    struct TouchDragListener {
        events: Rc<RefCell<Vec<(TouchPhase, Pixels)>>>,
    }

    impl Render for TouchDragListener {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let events = self.events.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.on_mouse_event(move |event: &TouchDragEvent, phase, window, _cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        events.borrow_mut().push((event.phase, event.position.x));
                        if event.phase == TouchPhase::Started {
                            window.prevent_default();
                        }
                    });
                },
            )
        }
    }

    #[gpui::test]
    fn long_press_is_claimed_only_when_started_prevents_default(cx: &mut TestAppContext) {
        for response in [
            LongPressResponse::PreventDefault,
            LongPressResponse::StopPropagation,
            LongPressResponse::None,
        ] {
            let phases = Rc::new(RefCell::new(Vec::new()));
            let window = cx.add_window({
                let phases = phases.clone();
                move |_, _| LongPressListener { phases, response }
            });
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
            cx.executor().advance_clock(Duration::from_millis(501));
            cx.executor().run_until_parked();
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window.long_press_capture.is_some(),
                        response == LongPressResponse::PreventDefault
                    );
                })
                .unwrap();
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 2.);
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Ended, 2.);
            window
                .update(cx, |_, window, _| {
                    assert!(window.long_press_capture.is_none());
                })
                .unwrap();

            let phases = phases.borrow();
            if response == LongPressResponse::PreventDefault {
                assert_eq!(
                    phases.as_slice(),
                    [TouchPhase::Started, TouchPhase::Moved, TouchPhase::Ended]
                );
            } else {
                assert_eq!(phases.as_slice(), [TouchPhase::Started]);
            }
        }
    }

    #[gpui::test]
    fn stale_default_prevention_does_not_claim_long_press(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::None,
            }
        });
        window
            .update(cx, |_, window, _| {
                window.prevent_default();
            })
            .unwrap();

        dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
        cx.executor().advance_clock(Duration::from_millis(501));
        cx.executor().run_until_parked();
        dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 2.);

        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn resolved_touch_cancels_scheduled_long_press(cx: &mut TestAppContext) {
        for (phase, position) in [
            (TouchPhase::Ended, 0.),
            (TouchPhase::Cancelled, 0.),
            (TouchPhase::Moved, 20.),
        ] {
            let phases = Rc::new(RefCell::new(Vec::new()));
            let window = cx.add_window({
                let phases = phases.clone();
                move |_, _| LongPressListener {
                    phases,
                    response: LongPressResponse::PreventDefault,
                }
            });
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
            dispatch_touch(window, cx, TouchId(1), phase, position);
            cx.executor().advance_clock(Duration::from_millis(501));
            cx.executor().run_until_parked();

            assert!(phases.borrow().is_empty(), "{phase:?} allowed long press");
        }
    }

    #[gpui::test]
    fn stale_long_press_timer_cannot_affect_replacement_touch(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::PreventDefault,
            }
        });
        let first_touch = TouchId(1);
        dispatch_touch(window, cx, first_touch, TouchPhase::Started, 0.);
        cx.executor().advance_clock(Duration::from_millis(250));
        dispatch_touch(window, cx, first_touch, TouchPhase::Cancelled, 0.);
        dispatch_touch(window, cx, TouchId(2), TouchPhase::Started, 10.);

        cx.executor().advance_clock(Duration::from_millis(251));
        cx.executor().run_until_parked();
        assert!(phases.borrow().is_empty());

        cx.executor().advance_clock(Duration::from_millis(250));
        cx.executor().run_until_parked();
        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_device_geometry(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let (numerator, denominator) = match window.scale_factor() {
                1.0 => (1, 1),
                1.25 => (5, 4),
                1.5 => (3, 2),
                2.0 => (2, 1),
                3.0 => (3, 1),
                scale => panic!("unexpected scale {scale}"),
            };
            let snap = |quarters: i32| {
                let scaled = quarters * numerator;
                let divisor = 4 * denominator;
                let rounded =
                    scaled.abs() / divisor + i32::from(2 * (scaled.abs() % divisor) > divisor);
                ScaledPixels((scaled.signum() * rounded) as f32)
            };
            let stroke = |quarters| {
                if quarters == 0 {
                    ScaledPixels(0.)
                } else {
                    snap(quarters).max(ScaledPixels(1.))
                }
            };

            for origin in [-101, -3, -2, -1, 0, 1, 2, 3, 101] {
                for width in [0, 1, 3, 84] {
                    for thickness in [0, 1, 4, 7] {
                        for wavy in [false, true] {
                            let style = UnderlineStyle {
                                thickness: px(thickness as f32 / 4.),
                                color: Some(hsla(0.25, 0.5, 0.75, 0.5)),
                                wavy,
                            };
                            let bounds = Bounds::new(
                                point(snap(origin), snap(-origin)),
                                size(
                                    stroke(width),
                                    if wavy {
                                        ScaledPixels(thickness as f32 / 4. * window.scale_factor())
                                            * 3.
                                    } else {
                                        stroke(thickness)
                                    },
                                ),
                            );
                            let origin = point(px(origin as f32 / 4.), px(-origin as f32 / 4.));
                            let width = px(width as f32 / 4.);
                            assert_eq!(window.underline_bounds(origin, width, &style), bounds);
                            let original = paint_test_underlines(window, |window| {
                                window.paint_underline(origin, width, &style);
                            })
                            .to_vec();
                            assert_eq!(original.len(), usize::from(!bounds.is_empty()));
                            if let Some(underline) = original.first() {
                                assert_eq!(underline.bounds, bounds);
                                assert_eq!(underline.thickness, stroke(thickness));
                                assert_eq!(underline.wavy, wavy.into());
                                assert_eq!(underline.color, hsla(0.25, 0.5, 0.75, 0.5));
                            }

                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(origin, width, &style, &[]);
                            });
                            assert_eq!(underlines.len(), original.len());
                            for (actual, original) in underlines.iter().zip(&original) {
                                assert_same_underline_geometry(actual, original);
                                assert_eq!(actual.content_mask, original.content_mask);
                            }

                            let left = bounds.left().0 as i32;
                            let right = bounds.right().0 as i32;
                            let exclusions = [
                                (15, 25),
                                (3, 7),
                                (5, 10),
                                (10, 12),
                                (0, 0),
                                (4, 2),
                                (-50, -1),
                                (70, 100),
                            ]
                            .map(|(start, end)| {
                                ScaledPixels((left + start) as f32)
                                    ..ScaledPixels((left + end) as f32)
                            });
                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(
                                    origin,
                                    width,
                                    &style,
                                    &exclusions,
                                );
                            });
                            let expected = (left..right)
                                .filter(|column| {
                                    !bounds.is_empty()
                                        && !exclusions.iter().any(|span| {
                                            span.contains(&ScaledPixels(*column as f32))
                                        })
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(underline_device_columns(underlines), expected);
                            for underline in underlines {
                                assert_same_underline_geometry(underline, &original[0]);
                            }
                        }
                    }
                }
            }
        });
    }

    #[gpui::test]
    fn test_wavy_underline_wave_does_not_depend_on_scale_factor(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale_factor = window.scale_factor();
            for thickness in [1., 1.5, 2., 3.] {
                let style = UnderlineStyle {
                    thickness: px(thickness),
                    color: None,
                    wavy: true,
                };
                let underlines = paint_test_underlines(window, |window| {
                    window.paint_underline(point(px(10.), px(20.)), px(100.), &style);
                });
                let [underline] = underlines else {
                    panic!("expected one underline, got {underlines:?}");
                };
                let WavyUnderlineWave { period, amplitude } = wavy_underline_wave(underline);
                let period = period / scale_factor;
                let amplitude = amplitude / scale_factor;
                assert!(
                    (period - 9. * thickness).abs() < 1e-3,
                    "period {period} for thickness {thickness} at scale {scale_factor}",
                );
                assert!(
                    (amplitude - 0.8 * thickness).abs() < 1e-3,
                    "amplitude {amplitude} for thickness {thickness} at scale {scale_factor}",
                );
            }
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_helvetica_warning_edge(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            if window.scale_factor() != 2.0 {
                return;
            }
            let style = UnderlineStyle {
                thickness: px(1.),
                color: None,
                wavy: true,
            };
            let origin = point(px(2.888_183_8), px(15.357_917));
            let width = px(23.848_145) - origin.x;
            let original = paint_test_underlines(window, |window| {
                window.paint_underline(origin, width, &style);
            })[0];
            assert_eq!(original.bounds.left(), ScaledPixels(6.));
            assert_eq!(original.bounds.right(), ScaledPixels(48.));
            let point_bounds = window.underline_bounds(origin, px(10.829_102), &style);
            assert_eq!(point_bounds.left(), ScaledPixels(6.));
            assert_eq!(point_bounds.right(), ScaledPixels(28.));

            let underlines = paint_test_underlines(window, |window| {
                window.paint_underline_with_exclusions(
                    origin,
                    width,
                    &style,
                    &[point_bounds.left()..point_bounds.right()],
                );
            });
            assert_eq!(underlines.len(), 1);
            assert_same_underline_geometry(&underlines[0], &original);
            assert_eq!(
                underline_device_columns(underlines),
                (28..48).collect::<Vec<_>>()
            );
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_content_mask_and_opacity(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale = window.scale_factor();
            let original_mask = window.content_mask();
            let original_opacity = window.element_opacity();
            let mask = ContentMask {
                bounds: Bounds::from_corners(point(px(4.), px(10.)), point(px(16.), px(12.))),
            };
            let style = UnderlineStyle {
                thickness: px(2.),
                color: Some(hsla(0.25, 0.5, 0.75, 0.5)),
                wavy: true,
            };
            let origin = point(px(-1.25), px(9.25));
            let width = px(24.);
            window.with_content_mask(Some(mask), |window| {
                window.with_element_opacity(Some(0.5), |window| {
                    window.with_element_opacity(Some(0.5), |window| {
                        let original = paint_test_underlines(window, |window| {
                            window.paint_underline(origin, width, &style);
                        })[0];
                        assert_eq!(original.color, hsla(0.25, 0.5, 0.75, 0.125));
                        let underlines = paint_test_underlines(window, |window| {
                            window.paint_underline_with_exclusions(
                                origin,
                                width,
                                &style,
                                &[ScaledPixels(6. * scale)..ScaledPixels(8. * scale)],
                            );
                        });
                        assert_eq!(underlines.len(), 2);
                        let expected = [(4. * scale, 6. * scale), (8. * scale, 16. * scale)].map(
                            |(left, right)| {
                                Bounds::from_corners(
                                    point(ScaledPixels(left), ScaledPixels((10. * scale).floor())),
                                    point(ScaledPixels(right), ScaledPixels((12. * scale).ceil())),
                                )
                            },
                        );
                        assert_eq!(
                            underlines
                                .iter()
                                .map(|underline| underline.content_mask.bounds)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        for underline in underlines {
                            assert_same_underline_geometry(underline, &original);
                        }
                    });
                });
            });
            assert_eq!(window.content_mask(), original_mask);
            assert_eq!(window.element_opacity(), original_opacity);
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_adversarial_permutations(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let style = UnderlineStyle {
                thickness: px(1.),
                color: None,
                wavy: true,
            };
            let origin = point(px(-4.), px(-1.));
            let width = px(8.);
            let left = (-4. * window.scale_factor()) as i32;
            let right = (4. * window.scale_factor()) as i32;
            let endpoints = [-16, -8, -1, 0, 1, 8, 16];
            for first_start in endpoints {
                for first_end in endpoints {
                    for second_start in endpoints {
                        for second_end in endpoints {
                            let exclusions = [first_start..first_end, second_start..second_end];
                            let expected = (left..right)
                                .filter(|column| {
                                    !exclusions.iter().any(|span| span.contains(column))
                                })
                                .collect::<Vec<_>>();
                            let exclusions = exclusions.map(|span| {
                                ScaledPixels(span.start as f32)..ScaledPixels(span.end as f32)
                            });
                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(
                                    origin,
                                    width,
                                    &style,
                                    &exclusions,
                                );
                            });
                            assert_eq!(
                                underline_device_columns(underlines),
                                expected,
                                "{exclusions:?}"
                            );
                        }
                    }
                }
            }
        });
    }

    #[gpui::test]
    fn test_empty_content_masks_remain_empty_when_snapped(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let viewport = ContentMask {
                bounds: Bounds::from_corners(point(px(20.), px(20.)), point(px(100.), px(100.))),
            };
            for fraction in [0., 0.25, 0.5, 0.75] {
                for bounds in [
                    Bounds::new(point(px(30.), px(120. + fraction)), size(px(40.), px(20.))),
                    Bounds::new(point(px(120. + fraction), px(30.)), size(px(20.), px(40.))),
                    Bounds::new(
                        point(px(120. + fraction), px(120. + fraction)),
                        size(px(20.), px(20.)),
                    ),
                    Bounds::new(
                        point(px(30. + fraction), px(40. + fraction)),
                        size(px(0.), px(20.)),
                    ),
                    Bounds::new(
                        point(px(30. + fraction), px(40. + fraction)),
                        size(px(20.), px(0.)),
                    ),
                ] {
                    window.with_content_mask(Some(viewport), |window| {
                        window.with_content_mask(Some(ContentMask { bounds }), |window| {
                            assert!(window.content_mask().bounds.is_empty());
                            assert!(
                                window.snapped_content_mask().bounds.is_empty(),
                                "scale={}, bounds={bounds:?}",
                                window.scale_factor(),
                            );
                            let count = window.next_frame.scene.len();
                            window.paint_quad(crate::fill(bounds, crate::red()));
                            window.paint_quad(crate::outline(
                                bounds,
                                crate::red(),
                                Default::default(),
                            ));
                            assert_eq!(window.next_frame.scene.len(), count);
                        });
                    });
                }
            }
        });
    }

    #[gpui::test]
    fn test_nonempty_content_masks_keep_covering_fractional_edges(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(0.125), px(0.125)));
            window.with_content_mask(Some(ContentMask { bounds }), |window| {
                let snapped = window.snapped_content_mask().bounds;
                let scale = window.scale_factor();
                assert_eq!(snapped, window.cover_bounds(bounds));
                assert!(!snapped.is_empty());
                assert_eq!(snapped.left().0, (30.25 * scale).floor());
                assert_eq!(snapped.top().0, (40.25 * scale).floor());
                assert_eq!(snapped.right().0, (30.375 * scale).ceil());
                assert_eq!(snapped.bottom().0, (40.375 * scale).ceil());
            });
        });
    }

    #[gpui::test]
    fn test_empty_shadow_bounds_are_not_painted(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let shadow = crate::BoxShadow::new(px(0.25), px(0.5), crate::red()).blur_radius(px(4.));
            for origin in [point(px(30.25), px(40.25)), point(px(-30.25), px(-40.25))] {
                for size in [
                    size(px(20.), px(0.)),
                    size(px(0.), px(20.)),
                    size(px(0.), px(0.)),
                ] {
                    let bounds = Bounds::new(origin, size);
                    let count = window.next_frame.scene.len();
                    window.paint_drop_shadows(
                        bounds,
                        Default::default(),
                        std::slice::from_ref(&shadow),
                    );
                    assert_eq!(
                        window.next_frame.scene.len(),
                        count,
                        "scale={}, bounds={bounds:?}",
                        window.scale_factor()
                    );
                    assert!(window.cover_bounds(bounds).is_empty());
                }
            }
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(20.), px(20.)));
            let collapsed_shadow = shadow.clone().spread_radius(px(-10.));
            let shape_bounds =
                (bounds + collapsed_shadow.offset).dilate(collapsed_shadow.spread_radius);
            let count = window.next_frame.scene.len();
            window.paint_drop_shadows(bounds, Default::default(), &[collapsed_shadow]);
            assert_eq!(window.next_frame.scene.len(), count);
            assert!(window.cover_bounds(shape_bounds).is_empty());

            window.paint_drop_shadows(bounds, Default::default(), &[shadow]);
            assert_eq!(window.next_frame.scene.len(), count + 1);
        });
    }

    #[gpui::test]
    fn test_collapsed_inset_shadow_hole_is_an_empty_point_on_the_pixel_grid(
        cx: &mut TestAppContext,
    ) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(20.), px(20.)));
            for blur_radius in [px(0.), px(4.)] {
                for spread_radius in [px(10.), px(12.3), px(15.), px(30.)] {
                    let shadow = crate::BoxShadow::new(px(0.), px(0.), crate::red())
                        .blur_radius(blur_radius)
                        .spread_radius(spread_radius)
                        .inset();
                    window.next_frame.scene.clear();
                    window.paint_inset_shadows(bounds, Default::default(), &[shadow]);
                    let shadows = &window.next_frame.scene.shadows;
                    assert_eq!(shadows.len(), 1);
                    let hole = shadows[0].bounds;
                    let message = format!(
                        "scale={}, blur={blur_radius:?}, spread={spread_radius:?}, hole={hole:?}",
                        window.scale_factor()
                    );
                    assert_eq!(hole.size, crate::Size::default(), "{message}");
                    assert_eq!(hole.origin.x.0.fract(), 0., "{message}");
                    assert_eq!(hole.origin.y.0.fract(), 0., "{message}");
                }
            }
        });
    }

    #[gpui::test]
    fn test_clamped_quad_radii_fit_snapped_bounds(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            window.next_frame.scene.clear();
            for (offset, size) in [
                (px(0.), size(px(17.), px(17.))),
                (px(0.3), size(px(17.), px(17.))),
                (px(0.1), size(px(9.3), px(9.3))),
                (px(0.6), size(px(13.), px(13.))),
                (px(0.2), size(px(17.3), px(40.))),
                (px(0.45), size(px(40.), px(11.1))),
            ] {
                let bounds = Bounds::new(point(offset, offset), size);
                let corner_radii = Corners::all(px(100.)).clamp_radii_for_quad_size(bounds.size);
                window.paint_quad(crate::fill(bounds, crate::red()).corner_radii(corner_radii));
                window.paint_quad(
                    crate::outline(bounds, crate::blue(), Default::default())
                        .corner_radii(corner_radii),
                );
            }
            let quads = &window.next_frame.scene.quads;
            assert!(!quads.is_empty());
            for quad in quads {
                assert_eq!(
                    quad.corner_radii,
                    quad.corner_radii
                        .clamp_radii_for_quad_size(quad.bounds.size),
                    "scale={}, bounds={:?}",
                    window.scale_factor(),
                    quad.bounds,
                );
            }
        });
    }

    #[gpui::test]
    fn test_unclamped_quad_radii_are_kept(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            window.next_frame.scene.clear();
            let bounds = Bounds::new(point(px(0.3), px(0.3)), size(px(17.), px(17.)));
            window.paint_quad(crate::fill(bounds, crate::red()).corner_radii(px(12.)));
            let expected = Corners::all(px(12.)).scale(window.scale_factor());
            let rounded = window
                .next_frame
                .scene
                .quads
                .iter()
                .filter(|quad| quad.corner_radii != Corners::default())
                .collect::<Vec<_>>();
            assert!(!rounded.is_empty());
            for quad in rounded {
                assert_eq!(quad.corner_radii, expected);
            }
        });
    }

    struct PaintTestView(Rc<dyn Fn(&mut Window)>);

    impl Render for PaintTestView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let paint = self.0.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.content_mask_stack.push(ContentMask {
                        bounds: Bounds::from_corners(
                            point(px(-1000.), px(-1000.)),
                            point(px(1000.), px(1000.)),
                        ),
                    });
                    paint(window);
                    window.content_mask_stack.pop();
                },
            )
            .size_full()
        }
    }

    fn test_paint_at_scales(cx: &mut TestAppContext, paint: impl Fn(&mut Window) + 'static) {
        let window = cx.add_window(move |_, _| PaintTestView(Rc::new(paint)));
        for scale in [1., 1.25, 1.5, 2., 3.] {
            cx.simulate_window_scale_factor_change(window.into(), scale);
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum LongPressResponse {
        PreventDefault,
        StopPropagation,
        None,
    }

    struct LongPressListener {
        phases: Rc<RefCell<Vec<TouchPhase>>>,
        response: LongPressResponse,
    }

    impl Render for LongPressListener {
        fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let entity = cx.entity();
            let phases = self.phases.clone();
            let response = self.response;
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.on_mouse_event(move |event: &LongPressEvent, phase, window, cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        phases.borrow_mut().push(event.phase);
                        match response {
                            LongPressResponse::PreventDefault => {
                                window.capture_long_press(&entity);
                                window.prevent_default();
                            }
                            LongPressResponse::StopPropagation => cx.stop_propagation(),
                            LongPressResponse::None => {}
                        }
                    });
                },
            )
        }
    }

    fn paint_test_underlines(window: &mut Window, paint: impl FnOnce(&mut Window)) -> &[Underline] {
        window.next_frame.scene.clear();
        paint(window);
        &window.next_frame.scene.underlines
    }

    fn assert_same_underline_geometry(actual: &Underline, expected: &Underline) {
        assert_eq!(actual.bounds, expected.bounds);
        assert_eq!(actual.thickness, expected.thickness);
        assert_eq!(actual.wavy, expected.wavy);
        assert_eq!(actual.color, expected.color);
        assert_eq!(actual.wave_thickness, expected.wave_thickness);
    }

    struct WavyUnderlineWave {
        period: f32,
        amplitude: f32,
    }

    /// The device-pixel period and amplitude of the sine that `underline_fragment` draws.
    fn wavy_underline_wave(underline: &Underline) -> WavyUnderlineWave {
        const WAVE_FREQUENCY: f32 = 2.;
        const WAVE_HEIGHT_RATIO: f32 = 0.8;
        let height = underline.bounds.size.height.0;
        let thickness = underline.wave_thickness.0;
        let frequency = std::f32::consts::PI * WAVE_FREQUENCY * thickness / height;
        let amplitude = thickness * WAVE_HEIGHT_RATIO / height;
        WavyUnderlineWave {
            period: std::f32::consts::TAU / frequency * height,
            amplitude: amplitude * height,
        }
    }

    fn underline_device_columns(underlines: &[Underline]) -> Vec<i32> {
        underlines
            .iter()
            .flat_map(|underline| {
                let bounds = underline.bounds.intersect(&underline.content_mask.bounds);
                bounds.left().0 as i32..bounds.right().0 as i32
            })
            .collect()
    }

    actions!(window_test, [StandaloneModifierAction]);

    struct StandaloneModifierView {
        focus_handle: FocusHandle,
        action_count: usize,
    }

    impl Render for StandaloneModifierView {
        fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div()
                .key_context("StandaloneModifier")
                .track_focus(&self.focus_handle)
                .on_action(cx.listener(|this, _: &StandaloneModifierAction, _, _| {
                    this.action_count += 1;
                }))
        }
    }

    #[gpui::test]
    fn test_action_availability_includes_global_listeners(cx: &mut TestAppContext) {
        actions!(window_test, [GlobalListenerAction]);

        let window = cx.add_window(|_, cx| StandaloneModifierView {
            focus_handle: cx.focus_handle(),
            action_count: 0,
        });
        window
            .update(cx, |view, window, cx| window.focus(&view.focus_handle, cx))
            .expect("window exists");
        cx.run_until_parked();

        let assert_available = |expected: bool, cx: &mut TestAppContext| {
            window
                .update(cx, |view, window, cx| {
                    assert_eq!(
                        window.is_action_available(&GlobalListenerAction, cx),
                        expected
                    );
                    assert_eq!(
                        window.is_action_available_in(
                            &GlobalListenerAction,
                            &view.focus_handle,
                            cx
                        ),
                        expected
                    );
                })
                .expect("window exists");
        };
        assert_available(false, cx);

        let handled = Rc::new(Cell::new(0));
        cx.update(|cx| {
            let handled = handled.clone();
            cx.on_action(move |_: &GlobalListenerAction, _| handled.set(handled.get() + 1));
        });
        assert_available(true, cx);

        let unrendered_handle = cx.update(|cx| cx.focus_handle());
        window
            .update(cx, |_, window, cx| {
                assert!(!window.is_action_available_in(
                    &GlobalListenerAction,
                    &unrendered_handle,
                    cx
                ));
            })
            .expect("window exists");

        window
            .update(cx, |_, window, cx| {
                window.dispatch_action(Box::new(GlobalListenerAction), cx)
            })
            .expect("window exists");
        cx.run_until_parked();
        assert_eq!(handled.get(), 1);
    }

    #[gpui::test]
    fn test_standalone_modifier_sequence_timeout_and_recovery(cx: &mut TestAppContext) {
        use crate::{KeyBinding, Modifiers};

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new(
                "shift shift",
                StandaloneModifierAction,
                Some("StandaloneModifier"),
            )]);
        });
        let (view, cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            window.activate_window();
            StandaloneModifierView {
                focus_handle,
                action_count: 0,
            }
        });
        cx.run_until_parked();
        let shift = Modifiers {
            shift: true,
            ..Modifiers::default()
        };
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, _| {
            assert_eq!(
                window.pending_input_keystrokes(),
                Some([Keystroke::parse("shift").expect("valid keystroke")].as_slice())
            );
        });
        cx.background_executor.advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });

        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });

        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
    }

    #[gpui::test]
    fn test_standalone_modifier_sequence_dispatches_before_timeout(cx: &mut TestAppContext) {
        use crate::{KeyBinding, Modifiers};

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new(
                "shift shift",
                StandaloneModifierAction,
                Some("StandaloneModifier"),
            )]);
        });
        let (view, cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            window.activate_window();
            StandaloneModifierView {
                focus_handle,
                action_count: 0,
            }
        });
        cx.run_until_parked();
        let shift = Modifiers {
            shift: true,
            ..Modifiers::default()
        };
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.background_executor
            .advance_clock(Duration::from_millis(500));
        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
        cx.background_executor.advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
    }

    fn dispatch_touch<T: 'static>(
        window: crate::WindowHandle<T>,
        cx: &mut TestAppContext,
        id: TouchId,
        phase: TouchPhase,
        x: f32,
    ) {
        window
            .update(cx, |_, window, cx| {
                window.dispatch_event(
                    TouchEvent {
                        id,
                        phase,
                        position: point(px(x), px(0.)),
                        predicted_position: None,
                        force: None,
                        timestamp: None,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();
    }

    #[gpui::test]
    fn cached_view_follows_inherited_opacity(cx: &mut TestAppContext) {
        struct Child {
            renders: usize,
        }

        impl Render for Child {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full().bg(crate::rgb(0xff0000))
            }
        }

        struct Root {
            opacity: f32,
            width: Pixels,
            child: crate::Entity<Child>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .w(self.width)
                    .h(px(200.))
                    .opacity(self.opacity)
                    .hover(|style| style.opacity(1.))
                    .child(
                        self.child
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
            }
        }

        /// Updates the root, draws until no more frames are requested, and returns the
        /// child's painted alpha and how many times it has rendered.
        fn update_and_draw(
            window: crate::WindowHandle<Root>,
            child: &crate::Entity<Child>,
            cx: &mut TestAppContext,
            update: impl FnOnce(&mut Root, &mut Window, &mut Context<Root>),
        ) -> (f32, usize) {
            window
                .update(cx, |root, window, cx| {
                    update(root, window, cx);
                    cx.notify();
                })
                .expect("update root");
            for _ in 0..3 {
                let (alpha, renders, requested_frames) = cx
                    .update_window(window.into(), |_, window, cx| {
                        window.draw(cx).clear(cx);
                        let quads = &window.rendered_frame.scene.quads;
                        assert_eq!(quads.len(), 1);
                        let alpha = quads.first().expect("child quad").background.solid.a;
                        (
                            alpha,
                            child.read(cx).renders,
                            window.simulate_next_frame(cx),
                        )
                    })
                    .expect("draw window");
                if requested_frames == 0 {
                    return (alpha, renders);
                }
            }
            panic!("cached child kept requesting frames");
        }

        let child = cx.new(|_| Child { renders: 0 });
        let window = cx.add_window(|_, _| Root {
            opacity: 1.,
            width: px(200.),
            child: child.clone(),
        });
        let outside = point(px(500.), px(500.));
        let inside = point(px(50.), px(50.));
        let beside = point(px(250.), px(50.));

        // Changing the wrapper's opacity redraws the child; unchanged opacity reuses it.
        let move_outside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.simulate_mouse_move(outside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_outside), (1., 1));
        assert_eq!(update_and_draw(window, &child, cx, |_, _, _| {}), (1., 1));
        let fade = |root: &mut Root, _: &mut Window, _: &mut Context<Root>| root.opacity = 0.5;
        assert_eq!(update_and_draw(window, &child, cx, fade), (0.5, 2));
        assert_eq!(update_and_draw(window, &child, cx, |_, _, _| {}), (0.5, 2));

        // Hover opacity applies when the mouse enters and leaves.
        let move_inside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.simulate_mouse_move(inside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_inside).0, 1.);
        let move_beside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.simulate_mouse_move(beside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_beside).0, 0.5);

        // Widening the wrapper puts it under a still mouse, so only paint's hit test sees
        // the hover.
        let widen = |root: &mut Root, _: &mut Window, _: &mut Context<Root>| root.width = px(300.);
        assert_eq!(update_and_draw(window, &child, cx, widen).0, 1.);
    }

    #[gpui::test]
    fn cached_view_preserves_window_control_hitboxes(cx: &mut TestAppContext) {
        use crate::{StyleRefinement, WindowControlArea};

        #[derive(Default)]
        struct CloseButton {
            renders: usize,
        }

        impl Render for CloseButton {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div()
                    .size_full()
                    .window_control_area(WindowControlArea::Close)
            }
        }

        struct Root {
            button: Entity<CloseButton>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().child(
                    self.button
                        .clone()
                        .cached(StyleRefinement::default().size(px(32.))),
                )
            }
        }

        let button = cx.new(|_| CloseButton::default());
        let window = cx.add_window(|_, _| Root {
            button: button.clone(),
        });
        let mut platform_window = cx.test_window(window.into());
        platform_window.simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
            position: point(px(16.), px(16.)),
            pressed_button: None,
            modifiers: Default::default(),
        }));
        assert_eq!(
            platform_window.simulate_window_control_hit_test(),
            Some(WindowControlArea::Close),
            "the initial paint registers the close button"
        );

        // Redraw the root without invalidating the cached button. Repeat to
        // check that the hitbox is available to the following frame too.
        for _ in 0..2 {
            window
                .update(cx, |_, _, cx| cx.notify())
                .expect("invalidate the root");
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(button.read(cx).renders, 1, "the close button is reused");
            })
            .expect("redraw the window");
            assert_eq!(
                platform_window.simulate_window_control_hit_test(),
                Some(WindowControlArea::Close),
                "reusing the paint preserves the close button"
            );
        }
    }

    #[gpui::test]
    fn cached_view_follows_rem_size(cx: &mut TestAppContext) {
        struct Child;

        impl Render for Child {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().w(crate::rems(2.)).h(px(10.)).bg(crate::rgb(0xff0000))
            }
        }

        struct Root {
            child: crate::Entity<Child>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size(px(200.)).child(
                    self.child
                        .clone()
                        .cached(crate::StyleRefinement::default().size(px(100.))),
                )
            }
        }

        fn child_width(
            window: crate::WindowHandle<Root>,
            cx: &mut TestAppContext,
            update: impl FnOnce(&mut Window),
        ) -> Pixels {
            window
                .update(cx, |_, window, cx| {
                    update(window);
                    cx.notify();
                })
                .expect("update root");
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let quads = &window.rendered_frame.scene.quads;
                assert_eq!(quads.len(), 1);
                px(quads.first().expect("child quad").bounds.size.width.0 / window.scale_factor())
            })
            .expect("draw window")
        }

        let child = cx.new(|_| Child);
        let window = cx.add_window(|_, _| Root { child });

        assert_eq!(
            child_width(window, cx, |window| window.set_rem_size(px(16.))),
            px(32.)
        );
        // Only the root is notified, so the cached child is redrawn only if the rem
        // size is part of its reuse key.
        assert_eq!(
            child_width(window, cx, |window| window.set_rem_size(px(20.))),
            px(40.)
        );
    }

    #[gpui::test]
    fn test_drag_cursor_applies_before_next_paint(cx: &mut TestAppContext) {
        struct ResizeHandle;

        impl Render for ResizeHandle {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().cursor_text().child(
                    div()
                        .id("resize-handle")
                        .w(px(4.))
                        .h_full()
                        .cursor_col_resize()
                        .on_drag((), |_, _, _, cx| cx.new(|_| Empty)),
                )
            }
        }

        let window = cx.add_window(|_, _| ResizeHandle);
        let handle_position = point(px(1.), px(10.));
        let drag_position = point(px(20.), px(10.));
        let cursor_observer = cx.clone();

        let update_result = cx.update_window(window.into(), |_, window, cx| {
            window.hovered.set(true);
            window.active.set(true);
            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseMoveEvent {
                    position: handle_position,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseDownEvent {
                    position: handle_position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseMoveEvent {
                    position: drag_position,
                    pressed_button: Some(MouseButton::Left),
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.has_active_drag());
            // Asserted here because leaving this update flushes effects, which paints a frame.
            assert_eq!(
                cursor_observer.test_platform().cursor_style(),
                CursorStyle::ResizeColumn
            );

            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseUpEvent {
                    position: drag_position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.draw(cx).clear(cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to run drag: {update_result:?}"
        );
        assert_eq!(
            cursor_observer.test_platform().cursor_style(),
            CursorStyle::IBeam
        );
    }

    #[gpui::test]
    fn test_large_animated_image_evicts_inactive_frames(cx: &mut TestAppContext) {
        let animation = make_test_render_image(3, 16, 16);
        let animation_id = animation.id;
        let active_frame = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|window, _| {
            window.set_max_inactive_image_atlas_bytes(2048);
            AtlasTestView {
                image: Some(animation.clone()),
                frame_index: active_frame.clone(),
                cached_child: None,
            }
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 0)));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 1)));

        active_frame.set(1);
        view.update(cx, |_, cx| cx.notify());
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 1)));

        active_frame.set(2);
        view.update(cx, |_, cx| cx.notify());
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 0)));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 1)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 2)));
    }

    #[gpui::test]
    fn test_small_animated_image_retains_frames_within_budget(cx: &mut TestAppContext) {
        let animation = make_test_render_image(3, 4, 4);
        let animation_id = animation.id;
        let active_frame = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|window, _| {
            window.set_max_inactive_image_atlas_bytes(4096);
            AtlasTestView {
                image: Some(animation.clone()),
                frame_index: active_frame.clone(),
                cached_child: None,
            }
        });

        for frame_index in 0..3 {
            active_frame.set(frame_index);
            view.update(cx, |_, cx| cx.notify());
            cx.update(|window, cx| window.draw(cx).clear(cx));
        }

        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 1)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 2)));
    }

    #[gpui::test]
    fn test_inactive_static_images_evict_lru_above_budget(cx: &mut TestAppContext) {
        let image_a = make_test_render_image(1, 16, 16);
        let image_b = make_test_render_image(1, 16, 16);
        let image_c = make_test_render_image(1, 16, 16);
        let frame_index = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|window, _| {
            window.set_max_inactive_image_atlas_bytes(1024);
            AtlasTestView {
                image: Some(image_a.clone()),
                frame_index: frame_index.clone(),
                cached_child: None,
            }
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_a.id, 0)));

        view.update(cx, |view, cx| {
            view.image = Some(image_b.clone());
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_a.id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_b.id, 0)));

        view.update(cx, |view, cx| {
            view.image = Some(image_c.clone());
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(image_a.id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_b.id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_c.id, 0)));
    }

    #[gpui::test]
    fn test_fully_clipped_images_skip_atlas_and_paint_recording(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| {
            PaintTestView(Rc::new(|window| {
                let mask = ContentMask {
                    bounds: Bounds::new(point(px(0.), px(0.)), size(px(16.), px(16.))),
                };
                window.with_content_mask(Some(mask), |window| {
                    for (left, visible) in [(12., true), (16., false), (20., false)] {
                        let image = make_test_render_image(1, 8, 8);
                        let image_id = image.id;
                        let bounds = Bounds::new(point(px(left), px(0.)), size(px(8.), px(8.)));
                        let painted_images = window.next_frame.painted_images.len();
                        let sprites = window.next_frame.scene.polychrome_sprites.len();

                        assert!(window
                            .paint_image(bounds, bounds, Corners::default(), image, 0, false)
                            .is_ok());

                        assert_eq!(
                            window.has_image_frame_atlas_entry(image_id, 0),
                            visible,
                            "atlas entry at x={left}"
                        );
                        assert_eq!(
                            window.next_frame.painted_images.len() - painted_images,
                            usize::from(visible),
                            "paint record at x={left}"
                        );
                        assert_eq!(
                            window.next_frame.scene.polychrome_sprites.len() - sprites,
                            usize::from(visible),
                            "sprite at x={left}"
                        );
                    }
                });
            }))
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
    }

    #[gpui::test]
    fn test_dropping_last_render_image_arc_reaps_atlas_entry(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 8, 8);
        let image_id = image.id;
        let frame_index = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|_, _| AtlasTestView {
            image: Some(image.clone()),
            frame_index: frame_index.clone(),
            cached_child: None,
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        view.update(cx, |view, cx| {
            view.image = None;
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        drop(image);
        cx.update(|_, _| {});
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));
    }

    #[gpui::test]
    fn test_drop_image_survives_repaint_until_inactive(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 8, 8);
        let (view, cx) = cx.add_window_view(|_, _| AtlasTestView {
            image: Some(image.clone()),
            frame_index: Default::default(),
            cached_child: None,
        });

        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(window.drop_image(image.clone()).is_ok());
            assert!(window.has_image_atlas_entry(&image));

            window.refresh();
            window.draw(cx).clear(cx);
            assert!(window.has_image_atlas_entry(&image));
        });

        view.update(cx, |view, cx| {
            view.image = None;
            cx.notify();
        });
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(!window.has_image_atlas_entry(&image));
        });
    }

    #[gpui::test]
    fn test_app_drop_image_with_none_reaches_current_window_and_respects_cached_paint(
        cx: &mut TestAppContext,
    ) {
        let image = make_test_render_image(1, 8, 8);
        let image_id = image.id;
        let frame_index = Rc::new(Cell::new(0usize));
        let child_render_count = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|_, cx| {
            let cached_child = cx.new(|_| CachedImageChild {
                image: Some(image.clone()),
                render_count: child_render_count.clone(),
            });
            AtlasTestView {
                image: None,
                frame_index: frame_index.clone(),
                cached_child: Some(cached_child),
            }
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(child_render_count.get(), 1);
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        cx.update(|_, cx| cx.drop_image(image.clone(), None));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        view.update(cx, |_, cx| cx.notify());
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(child_render_count.get(), 1);
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        view.update(cx, |view, cx| {
            view.cached_child = None;
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));
        drop(image);
    }

    #[gpui::test]
    fn test_scale_factor_change_evicts_stale_glyphs_and_svgs(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 8, 8);
        let image_id = image.id;
        let frame_index = Rc::new(Cell::new(0usize));

        let (_view, cx) = cx.add_window_view(|_, _| AtlasTestView {
            image: Some(image.clone()),
            frame_index: frame_index.clone(),
            cached_child: None,
        });

        let initial_scale = cx.update(|window, _| window.scale_factor());
        let stale_glyph = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(1),
            font_size: px(14.),
            subpixel_variant: Point::default(),
            scale_factor: initial_scale,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        });
        let stale_svg = AtlasKey::Svg(RenderSvgParams {
            path: SharedString::from("icons/test.svg"),
            size: size(DevicePixels(32), DevicePixels(32)),
        });

        cx.update(|window, cx| {
            window
                .sprite_atlas
                .get_or_insert_with(stale_glyph.clone(), &mut || {
                    Ok(Some((
                        size(DevicePixels(8), DevicePixels(8)),
                        Cow::Owned(vec![255; 64]),
                    )))
                })
                .unwrap();
            window
                .sprite_atlas
                .get_or_insert_with(stale_svg.clone(), &mut || {
                    Ok(Some((
                        size(DevicePixels(32), DevicePixels(32)),
                        Cow::Owned(vec![255; 32 * 32]),
                    )))
                })
                .unwrap();
            window.draw(cx).clear(cx);
        });

        assert!(cx.update(|window, _| window.has_atlas_key(&stale_glyph)));
        assert!(cx.update(|window, _| window.has_atlas_key(&stale_svg)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        cx.update(|window, cx| {
            window.set_scale_factor(initial_scale + 1.0);
            window.draw(cx).clear(cx);
        });

        assert!(!cx.update(|window, _| window.has_atlas_key(&stale_glyph)));
        assert!(!cx.update(|window, _| window.has_atlas_key(&stale_svg)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));
    }

    struct CachedControl;

    impl Render for CachedControl {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .bg(crate::black())
                .window_control_area(crate::WindowControlArea::Close)
        }
    }

    struct ControlRoot {
        hidden: bool,
        child: Entity<CachedControl>,
    }

    impl Render for ControlRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().when(self.hidden, |div| div.invisible()).child(
                self.child
                    .clone()
                    .cached(crate::StyleRefinement::default().size(px(100.))),
            )
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_hidden_ancestor(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, cx| ControlRoot {
            hidden: false,
            child: cx.new(|_| CachedControl),
        });
        for hidden in [false, true, false] {
            assert!(window.update(cx, |root, _, cx| {
                    root.hidden = hidden;
                    cx.notify();
                }).is_ok());
            assert!(cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(
                    window.rendered_frame.scene.quads.len(),
                    usize::from(!hidden)
                );
            }).is_ok());
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_ancestor_stops_caching(cx: &mut TestAppContext) {
        struct Root {
            background: bool,
            cached: bool,
            parent: Entity<ControlRoot>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let root = div()
                    .size_full()
                    .when(self.background, |div| div.bg(crate::black()));
                if self.cached {
                    root.child(
                        self.parent
                            .clone()
                            .cached(crate::StyleRefinement::default().size_full()),
                    )
                } else {
                    root.child(self.parent.clone())
                }
            }
        }

        let window = cx.add_window(|_, cx| Root {
            background: true,
            cached: true,
            parent: cx.new(|cx| ControlRoot {
                hidden: false,
                child: cx.new(|_| CachedControl),
            }),
        });
        for (background, cached) in [(true, true), (false, true), (false, false)] {
            assert!(window.update(cx, |root, _, cx| {
                    root.background = background;
                    root.cached = cached;
                    cx.notify();
                }).is_ok());
            assert!(cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(
                    window.rendered_frame.scene.quads.len(),
                    1 + usize::from(background)
                );
            }).is_ok());
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_prepaint_retry(cx: &mut TestAppContext) {
        struct RetryRoot(Entity<CachedControl>);

        impl Render for RetryRoot {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let child = self.0.clone();
                canvas(
                    move |bounds, window, cx| {
                        let mut prepaint = |window: &mut Window| {
                            let mut element = child
                                .clone()
                                .cached(crate::StyleRefinement::default().size(px(100.)))
                                .into_any_element();
                            element.prepaint_as_root(bounds.origin, bounds.size.into(), window, cx);
                            element
                        };
                        let result = window.transact(|window| {
                            prepaint(window);
                            Err::<(), _>(())
                        });
                        assert!(result.is_err());
                        prepaint(window)
                    },
                    |_, mut element, window, cx| element.paint(window, cx),
                )
                .size_full()
            }
        }

        let window = cx.add_window(|_, cx| RetryRoot(cx.new(|_| CachedControl)));
        assert!(cx.update_window(window.into(), |_, window, cx| {
            for _ in 0..2 {
                window.draw(cx).clear(cx);
                assert_eq!(window.rendered_frame.scene.quads.len(), 1);
                assert_eq!(window.rendered_frame.window_control_hitboxes.len(), 1);
            }
        }).is_ok());
    }


    #[gpui::test]
    fn test_paint_image_skips_missing_atlas_tile(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 8, 8);
        let params = crate::RenderImageParams {
            image_id: image.id,
            frame_index: 0,
        };
        let atlas = Rc::new(FixedTextureBytesAtlas::new(0));
        let window = cx.add_empty_window();
        window.update(|window, cx| {
            window.sprite_atlas = atlas.clone();
            window.replace_root(cx, |_, _| AtlasTestView {
                image: Some(image),
                frame_index: Rc::new(Cell::new(0)),
                cached_child: None,
            });

            window.draw(cx).clear(cx);
            assert!(window.rendered_frame.scene.polychrome_sprites.is_empty());
            assert!(window.rendered_frame.painted_images.is_empty());

            assert!(atlas.insert_image_on_texture(params, 0).is_some());
            window.draw(cx).clear(cx);
            assert_eq!(window.rendered_frame.scene.polychrome_sprites.len(), 1);
        });
    }

    #[test]
    fn test_inactive_budget_accounts_for_retained_texture_bytes() {
        const TEXTURE_BYTES: usize = 4 * 1024 * 1024;
        let atlas = FixedTextureBytesAtlas::new(TEXTURE_BYTES);
        let mut cache = super::WindowImageAtlasCache::new(TEXTURE_BYTES);

        let image_a = make_test_render_image(1, 8, 8);
        let image_b = make_test_render_image(1, 8, 8);
        let params_a = crate::RenderImageParams {
            image_id: image_a.id,
            frame_index: 0,
        };
        let params_b = crate::RenderImageParams {
            image_id: image_b.id,
            frame_index: 0,
        };

        let tile_a = atlas
            .insert_image_on_texture(params_a, 0)
            .expect("tile a inserted");
        cache.record_painted(&image_a, 0, tile_a.texture_id, 8 * 8 * 4);
        cache.finish_frame(&atlas, &[params_a]);

        let tile_b = atlas
            .insert_image_on_texture(params_b, 1)
            .expect("tile b inserted");
        cache.record_painted(&image_b, 0, tile_b.texture_id, 8 * 8 * 4);
        cache.finish_frame(&atlas, &[params_b]);

        assert!(atlas.contains(&AtlasKey::from(params_a)));
        assert!(atlas.contains(&AtlasKey::from(params_b)));

        cache.finish_frame(&atlas, &[]);

        assert!(!atlas.contains(&AtlasKey::from(params_a)));
        assert!(atlas.contains(&AtlasKey::from(params_b)));
    }

    #[test]
    fn idle_trim_protects_the_current_frame_without_aging_tiles() -> anyhow::Result<()> {
        let atlas = FixedTextureBytesAtlas::new(4 * 1024 * 1024);
        let mut cache = super::WindowImageAtlasCache::new(64 * 1024 * 1024);
        let images = [make_test_render_image(1, 8, 8), make_test_render_image(1, 8, 8)];
        let keys = images.each_ref().map(|image| crate::RenderImageParams {
            image_id: image.id, frame_index: 0,
        });
        for (index, image) in images.iter().enumerate() {
            let tile = atlas.insert_image_on_texture(keys[index], index as u32)
                .ok_or_else(|| anyhow::anyhow!("missing tile"))?;
            cache.record_painted(image, 0, tile.texture_id, 256);
            cache.finish_frame(&atlas, &[keys[index]]);
        }
        let before = cache.frame_counter;
        cache.trim_inactive(&atlas, 0);
        assert_eq!(before, cache.frame_counter);
        assert!(!atlas.contains(&AtlasKey::from(keys[0])));
        assert!(atlas.contains(&AtlasKey::from(keys[1])));
        Ok(())
    }

    struct FixedTextureBytesAtlas {
        texture_bytes: usize,
        keys: parking_lot::Mutex<super::FxHashMap<AtlasKey, crate::AtlasTile>>,
    }

    impl FixedTextureBytesAtlas {
        fn new(texture_bytes: usize) -> Self {
            Self {
                texture_bytes,
                keys: parking_lot::Mutex::new(super::FxHashMap::default()),
            }
        }

        fn insert_image_on_texture(
            &self,
            params: crate::RenderImageParams,
            texture_index: u32,
        ) -> Option<crate::AtlasTile> {
            let tile = crate::AtlasTile {
                texture_id: crate::AtlasTextureId {
                    index: texture_index,
                    kind: crate::AtlasTextureKind::Polychrome,
                },
                tile_id: crate::TileId(texture_index + 1),
                padding: 0,
                bounds: Bounds {
                    origin: Point::default(),
                    size: size(DevicePixels(8), DevicePixels(8)),
                },
            };
            self.keys.lock().insert(AtlasKey::from(params), tile);
            Some(tile)
        }
    }

    impl crate::PlatformAtlas for FixedTextureBytesAtlas {
        fn get_or_insert_with<'a>(
            &self,
            key: AtlasKey,
            _build: &mut dyn FnMut() -> anyhow::Result<
                Option<(crate::Size<DevicePixels>, Cow<'a, [u8]>)>,
            >,
        ) -> anyhow::Result<Option<crate::AtlasTile>> {
            Ok(self.keys.lock().get(&key).copied())
        }

        fn remove(&self, key: &AtlasKey) {
            self.keys.lock().remove(key);
        }

        fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
            self.keys.lock().retain(|key, _| !predicate(key));
        }

        fn texture_bytes(&self, texture_id: crate::AtlasTextureId) -> usize {
            let has_tile = self
                .keys
                .lock()
                .values()
                .any(|tile| tile.texture_id == texture_id);
            if has_tile { self.texture_bytes } else { 0 }
        }

        fn take_glyphs_invalidated(&self) -> bool {
            false
        }

        fn contains(&self, key: &AtlasKey) -> bool {
            self.keys.lock().contains_key(key)
        }
    }

    struct AtlasTestView {
        image: Option<Arc<RenderImage>>,
        frame_index: Rc<Cell<usize>>,
        cached_child: Option<Entity<CachedImageChild>>,
    }

    impl Render for AtlasTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let image = self.image.clone();
            let frame_index = self.frame_index.get();
            div()
                .size(px(64.))
                .when_some(image, |element, image| {
                    element.child(
                        crate::canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                window
                                    .paint_image(
                                        bounds,
                                        bounds,
                                        Corners::default(),
                                        image,
                                        frame_index,
                                        false,
                                    )
                                    .unwrap();
                            },
                        )
                        .size(px(64.)),
                    )
                })
                .when_some(self.cached_child.clone(), |element, child| {
                    element.child(child.cached(crate::StyleRefinement::default().size(px(32.))))
                })
        }
    }

    struct CachedImageChild {
        image: Option<Arc<RenderImage>>,
        render_count: Rc<Cell<usize>>,
    }

    impl Render for CachedImageChild {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.render_count.set(self.render_count.get() + 1);
            let image = self.image.clone();
            div().size(px(32.)).when_some(image, |element, image| {
                element.child(
                    crate::canvas(
                        |_, _, _| {},
                        move |bounds, _, window, _| {
                            window
                                .paint_image(bounds, bounds, Corners::default(), image, 0, false)
                                .unwrap();
                        },
                    )
                    .size(px(32.)),
                )
            })
        }
    }

    fn make_test_render_image(frame_count: usize, width: u32, height: u32) -> Arc<RenderImage> {
        Arc::new(RenderImage::for_test(frame_count, width, height))
    }
}

#[cfg(all(test, any(feature = "inspector", debug_assertions)))]
mod inspector_tests {
    use super::*;
    use crate::{
        DivInspectorState, InspectorElementId, MouseDownEvent, StyleRefinement, TestAppContext, div,
    };

    #[gpui::test]
    fn inspector_only_tracks_its_open_window(cx: &mut TestAppContext) {
        let windows = [
            cx.add_window(|_, cx| InspectorTestRoot {
                child: cx.new(|_| InspectorTestView::default()),
            }),
            cx.add_window(|_, cx| InspectorTestRoot {
                child: cx.new(|_| InspectorTestView::default()),
            }),
        ];
        for window in windows {
            assert_closed_inspector(window.into(), cx);
        }
        for _ in 0..2 {
            cx.update_window(windows[0].into(), |root, window, cx| {
                let root = root.downcast::<InspectorTestRoot>().expect("test root");
                let child_widths = root.read(cx).child.read(cx).child_widths.clone();
                window.toggle_inspector(cx);
                window.draw(cx).clear(cx);
                assert_eq!(child_widths.borrow().as_slice(), &[px(10.); 3]);
                let path = window
                    .rendered_frame
                    .next_inspector_instance_ids
                    .iter()
                    .find_map(|(path, count)| (*count == 3).then(|| path.clone()))
                    .expect("anonymous siblings share an inspector path");
                let selected_id = InspectorElementId {
                    path,
                    instance_id: 1,
                };
                let position = window
                    .rendered_frame
                    .hitboxes
                    .iter()
                    .find(|hitbox| {
                        window.rendered_frame.inspector_hitboxes.get(&hitbox.id)
                            == Some(&selected_id)
                    })
                    .expect("middle sibling is pickable")
                    .bounds
                    .center();
                window.simulate_mouse_move(position, cx);
                window.dispatch_event(
                    PlatformInput::MouseDown(MouseDownEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }),
                    cx,
                );
                window.dispatch_event(
                    PlatformInput::MouseUp(MouseUpEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    }),
                    cx,
                );
                assert!(!window.is_inspector_picking(cx));
                assert_eq!(
                    window
                        .inspector
                        .as_ref()
                        .expect("open inspector")
                        .read(cx)
                        .active_element_id(),
                    Some(&selected_id)
                );
                window.draw(cx).clear(cx);
                window.with_inspector_state::<DivInspectorState, _>(
                    Some(&selected_id),
                    cx,
                    |state, _| {
                        let state = state.as_mut().expect("selected div has style state");
                        assert_eq!(
                            state.base_style.size.width,
                            Some(crate::Length::from(px(10.)))
                        );
                        state.base_style.size.width = Some(crate::Length::from(px(25.)));
                    },
                );
                window.refresh();
                window.draw(cx).clear(cx);
                assert_eq!(
                    child_widths.borrow().as_slice(),
                    &[px(10.), px(25.), px(10.)]
                );
            })
            .expect("pick and edit a cached child");
            assert_closed_inspector(windows[1].into(), cx);
            windows[0]
                .update(cx, |_, window, cx| window.toggle_inspector(cx))
                .expect("close inspector");
            assert_closed_inspector(windows[0].into(), cx);
        }
    }

    struct InspectorTestRoot {
        child: Entity<InspectorTestView>,
    }

    impl Render for InspectorTestRoot {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.child
                .clone()
                .cached(StyleRefinement::default().size(px(100.)))
        }
    }

    #[derive(Default)]
    struct InspectorTestView {
        child_widths: Rc<RefCell<Vec<Pixels>>>,
    }

    impl Render for InspectorTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let child_widths = self.child_widths.clone();
            div()
                .on_children_prepainted(move |bounds, _, _| {
                    *child_widths.borrow_mut() =
                        bounds.iter().map(|bounds| bounds.size.width).collect();
                })
                .with_dynamic_prepaint_order(|_, _| SmallVec::from_iter([2, 0, 1]))
                .id("inspector-root")
                .flex()
                .children((0..3).map(|_| div().size(px(10.)).flex_shrink_0()))
        }
    }

    fn assert_closed_inspector(window: AnyWindowHandle, cx: &mut TestAppContext) {
        cx.update_window(window, |root, window, cx| {
            window.draw(cx).clear(cx);
            window.draw(cx).clear(cx);
            let root = root.downcast::<InspectorTestRoot>().expect("test root");
            assert_eq!(
                root.read(cx)
                    .child
                    .read(cx)
                    .child_widths
                    .borrow()
                    .as_slice(),
                &[px(10.); 3]
            );
            for frame in [&window.rendered_frame, &window.next_frame] {
                assert_eq!(frame.next_inspector_instance_ids.capacity(), 0);
                assert_eq!(frame.inspector_hitboxes.capacity(), 0);
            }
        })
        .expect("closed inspector has no bookkeeping and no style overrides");
    }
}
