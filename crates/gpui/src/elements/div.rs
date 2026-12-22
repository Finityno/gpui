//! Div is the central, reusable element that most GPUI trees will be built from.
//! It functions as a container for other elements, and provides a number of
//! useful features for laying out and styling its children as well as binding
//! mouse events and action handlers. It is meant to be similar to the HTML `<div>`
//! element, but for GPUI.
//!
//! # Build your own div
//!
//! GPUI does not directly provide APIs for stateful, multi step events like `click`
//! and `drag`. We want GPUI users to be able to build their own abstractions for
//! their own needs. However, as a UI framework, we're also obliged to provide some
//! building blocks to make the process of building your own elements easier.
//! For this we have the [`Interactivity`] and the [`StyleRefinement`] structs, as well
//! as several associated traits. Together, these provide the full suite of Dom-like events
//! and Tailwind-like styling that you can use to build your own custom elements. Div is
//! constructed by combining these two systems into an all-in-one element.

use crate::{
    Action, AnyDrag, AnyElement, AnyTooltip, AnyView, App, Axis, BackGestureEvent, Bounds,
    ClickEvent, DispatchPhase, Display, Element, ElementId, Entity, EntityId, ExternalDragPayload,
    ExternalDragPayloadSource, FileDropEvent, FocusHandle, GlobalElementId, Hitbox,
    HitboxBehavior, HitboxId, InspectorElementId, IsZero, KeyContext, KeyDownEvent,
    KeyUpEvent, KeyboardButton, KeyboardClickEvent, LayoutId, LongPressEvent,
    ModifiersChangedEvent, MouseButton, MouseClickEvent, MouseDownEvent, MouseExitEvent,
    MouseMoveEvent, MousePressureEvent, MouseUpEvent, OngoingScroll, Overflow, ParentElement,
    PinchEvent, Pixels, Point, Render, ScrollAxisLock, ScrollEvent, SharedString,
    Size, Style, StyleRefinement, Styled, Task, TooltipId, TouchPhase, Visibility, Window,
    WindowControlArea, point, px, size,
};
use crate::window::{ActiveListener, HoverListener};
use gpui_util::{ResultExt, collections::FxHashMap};
use refineable::Refineable;
use smallvec::SmallVec;
use std::{
    any::{Any, TypeId},
    cell::{Cell, RefCell},
    fmt::Debug,
    marker::PhantomData,
    mem,
    ops::{Deref, DerefMut},
    rc::Rc,
    sync::Arc,
    time::Duration,
};

use crate::{ImageCacheProvider, elements::uniform_list::UniformChildBounds};

#[cfg(feature = "stacker")]
type StackSafe<T> = stacksafe::StackSafe<T>;
#[cfg(not(feature = "stacker"))]
type StackSafe<T> = T;

const DRAG_THRESHOLD: f64 = 2.;
const DEFAULT_TOOLTIP_SHOW_DELAY: Duration = Duration::from_millis(500);
const HOVERABLE_TOOLTIP_HIDE_DELAY: Duration = Duration::from_millis(500);

/// The styling information for a given group.
pub struct GroupStyle {
    /// The identifier for this group.
    pub group: SharedString,

    /// The specific style refinement that this group would apply
    /// to its children.
    pub style: Box<StyleRefinement>,
}

/// An event for when a drag is moving over this element, with the given state type.
pub struct DragMoveEvent<T> {
    /// The mouse move event that triggered this drag move event.
    pub event: MouseMoveEvent,

    /// The bounds of this element.
    pub bounds: Bounds<Pixels>,
    drag: PhantomData<T>,
    dragged_item: Arc<dyn Any>,
}

impl<T: 'static> DragMoveEvent<T> {
    /// Returns the drag state for this event.
    pub fn drag<'b>(&self, cx: &'b App) -> &'b T {
        cx.active_drag_value()
            .and_then(|value| value.downcast_ref::<T>())
            .expect("DragMoveEvent is only valid when the stored active drag is of the same type.")
    }

    /// An item that is about to be dropped.
    pub fn dragged_item(&self) -> &dyn Any {
        self.dragged_item.as_ref()
    }
}

impl Interactivity {
    /// Create an `Interactivity`, capturing the caller location in debug mode.
    #[cfg(any(feature = "inspector", debug_assertions))]
    #[track_caller]
    pub fn new() -> Interactivity {
        Interactivity {
            source_location: Some(core::panic::Location::caller()),
            ..Default::default()
        }
    }

    /// Create an `Interactivity`, capturing the caller location in debug mode.
    #[cfg(not(any(feature = "inspector", debug_assertions)))]
    pub fn new() -> Interactivity {
        Interactivity::default()
    }

    /// Gets the source location of construction. Returns `None` when not in debug mode.
    pub fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            self.source_location
        }

        #[cfg(not(any(feature = "inspector", debug_assertions)))]
        {
            None
        }
    }

    /// Bind the given callback to the mouse down event for the given mouse button, during the bubble phase.
    /// The imperative API equivalent of [`InteractiveElement::on_mouse_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to the view state from this callback.
    pub fn on_mouse_down(
        &mut self,
        button: MouseButton,
        listener: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_down_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble
                    && event.button == button
                    && hitbox.is_hovered(window)
                {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse down event for any button, during the capture phase.
    /// The imperative API equivalent of [`InteractiveElement::capture_any_mouse_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn capture_any_mouse_down(
        &mut self,
        listener: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_down_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Capture && hitbox.is_hovered(window) {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse down event for any button, during the bubble phase.
    /// The imperative API equivalent to [`InteractiveElement::on_any_mouse_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_any_mouse_down(
        &mut self,
        listener: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_down_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.is_hovered(window) {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse pressure event, during the bubble phase
    /// the imperative API equivalent to [`InteractiveElement::on_mouse_pressure`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_mouse_pressure(
        &mut self,
        listener: impl Fn(&MousePressureEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_pressure_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.is_hovered(window) {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse pressure event, during the capture phase
    /// the imperative API equivalent to [`InteractiveElement::on_mouse_pressure`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn capture_mouse_pressure(
        &mut self,
        listener: impl Fn(&MousePressureEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_pressure_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Capture && hitbox.is_hovered(window) {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse up event for the given button, during the bubble phase.
    /// The imperative API equivalent to [`InteractiveElement::on_mouse_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_mouse_up(
        &mut self,
        button: MouseButton,
        listener: impl Fn(&MouseUpEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_up_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble
                    && event.button == button
                    && hitbox.is_hovered(window)
                {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse up event for any button, during the capture phase.
    /// The imperative API equivalent to [`InteractiveElement::capture_any_mouse_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn capture_any_mouse_up(
        &mut self,
        listener: impl Fn(&MouseUpEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_up_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Capture && hitbox.is_hovered(window) {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse up event for any button, during the bubble phase.
    /// The imperative API equivalent to [`Interactivity::on_any_mouse_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_any_mouse_up(
        &mut self,
        listener: impl Fn(&MouseUpEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_up_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.is_hovered(window) {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse down event, on any button, during the capture phase,
    /// when the mouse is outside of the bounds of this element.
    /// The imperative API equivalent to [`InteractiveElement::on_mouse_down_out`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_mouse_down_out(
        &mut self,
        listener: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_down_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Capture
                    && !window.has_active_prompt()
                    && !hitbox.contains(&window.mouse_position())
                {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to the mouse up event, for the given button, during the capture phase,
    /// when the mouse is outside of the bounds of this element.
    /// The imperative API equivalent to [`InteractiveElement::on_mouse_up_out`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_mouse_up_out(
        &mut self,
        button: MouseButton,
        listener: impl Fn(&MouseUpEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_up_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Capture
                    && event.button == button
                    && !hitbox.is_hovered(window)
                {
                    (listener)(event, window, cx);
                }
            }));
    }

    /// Bind the given callback to the mouse move event, during the bubble phase.
    /// The imperative API equivalent to [`InteractiveElement::on_mouse_move`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_mouse_move(
        &mut self,
        listener: impl Fn(&MouseMoveEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_move_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.is_hovered(window) {
                    (listener)(event, window, cx);
                }
            }));
    }

    /// Bind the given callback to the mouse exit event, during the bubble phase.
    /// The imperative API equivalent to [`InteractiveElement::on_mouse_exit`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_mouse_exit(
        &mut self,
        listener: impl Fn(&MouseExitEvent, &mut Window, &mut App) + 'static,
    ) {
        self.mouse_exit_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.is_hovered(window) {
                    (listener)(event, window, cx);
                }
            }));
    }

    /// Bind the given callback to [`FileDropEvent::Exited`] when a platform file drag
    /// leaves this element's window while the element is hovered.
    ///
    /// This is a window-local exit event, not notification that the platform drag session ended.
    /// The imperative API equivalent to [`InteractiveElement::on_file_drop_exit`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_file_drop_exit(
        &mut self,
        listener: impl Fn(&FileDropEvent, &mut Window, &mut App) + 'static,
    ) {
        self.file_drop_exit_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble
                    && matches!(event, FileDropEvent::Exited)
                    && hitbox.id.is_hovered_ignoring_last_input(window)
                {
                    (listener)(event, window, cx);
                }
            }));
    }

    /// Bind the given callback to the mouse drag event of the given type. Note that this
    /// will be called for all move events, inside or outside of this element, as long as the
    /// drag was started with this element under the mouse. Useful for implementing draggable
    /// UIs that don't conform to a drag and drop style interaction, like resizing.
    /// The imperative API equivalent to [`InteractiveElement::on_drag_move`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_drag_move<T>(
        &mut self,
        listener: impl Fn(&DragMoveEvent<T>, &mut Window, &mut App) + 'static,
    ) where
        T: 'static,
    {
        self.mouse_move_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Capture
                    && let Some(value) = cx.active_drag_value()
                    && value.is::<T>()
                {
                    (listener)(
                        &DragMoveEvent {
                            event: event.clone(),
                            bounds: hitbox.bounds,
                            drag: PhantomData,
                            dragged_item: Arc::clone(value),
                        },
                        window,
                        cx,
                    );
                }
            }));
    }

    /// Bind the given callback to scroll events during the bubble phase.
    /// The imperative API equivalent to [`InteractiveElement::on_scroll`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_scroll(&mut self, listener: impl Fn(&ScrollEvent, &mut Window, &mut App) + 'static) {
        self.scroll_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.should_handle_scroll(window) {
                    (listener)(event, window, cx);
                }
            }));
    }

    /// The former name of [`Interactivity::on_scroll`].
    #[deprecated(since = "0.3.0", note = "renamed to `on_scroll`")]
    pub fn on_scroll_wheel(
        &mut self,
        listener: impl Fn(&ScrollEvent, &mut Window, &mut App) + 'static,
    ) {
        self.on_scroll(listener);
    }

    /// Bind the given callback to pinch gesture events during the bubble phase.
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_pinch(&mut self, listener: impl Fn(&PinchEvent, &mut Window, &mut App) + 'static) {
        self.pinch_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.is_hovered(window) {
                    (listener)(event, window, cx);
                }
            }));
    }

    /// Bind the given callback to back-navigation gestures that start over this element.
    /// The imperative API equivalent to [`InteractiveElement::on_back_gesture`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_back_gesture(
        &mut self,
        listener: impl Fn(&BackGestureEvent, &mut Window, &mut App) + 'static,
    ) {
        self.back_gesture_listeners
            .push(Box::new(move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.is_hovered(window) {
                    (listener)(event, window, cx);
                    window.prevent_default();
                    cx.stop_propagation();
                }
            }));
    }

    /// Bind the given callback to pinch gesture events during the capture phase.
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn capture_pinch(
        &mut self,
        listener: impl Fn(&PinchEvent, &mut Window, &mut App) + 'static,
    ) {
        self.pinch_listeners
            .push(Box::new(move |event, phase, _hitbox, window, cx| {
                if phase == DispatchPhase::Capture {
                    (listener)(event, window, cx);
                } else {
                    cx.propagate();
                }
            }));
    }

    /// Bind the given callback to an action dispatch during the capture phase.
    /// The imperative API equivalent to [`InteractiveElement::capture_action`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn capture_action<A: Action>(
        &mut self,
        listener: impl Fn(&A, &mut Window, &mut App) + 'static,
    ) {
        self.action_listeners.push((
            TypeId::of::<A>(),
            Box::new(move |action, phase, window, cx| {
                let action = action.downcast_ref().unwrap();
                if phase == DispatchPhase::Capture {
                    (listener)(action, window, cx)
                } else {
                    cx.propagate();
                }
            }),
        ));
    }

    /// Bind the given callback to an action dispatch during the bubble phase.
    /// The imperative API equivalent to [`InteractiveElement::on_action`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    #[track_caller]
    #[inline(always)]
    pub fn on_action<A: Action>(&mut self, listener: impl Fn(&A, &mut Window, &mut App) + 'static) {
        self.action_listeners.push((
            TypeId::of::<A>(),
            Box::new(move |action, phase, window, cx| {
                let action = action.downcast_ref().unwrap();
                if phase == DispatchPhase::Bubble {
                    (listener)(action, window, cx)
                }
            }),
        ));
    }

    /// Bind the given callback to an action dispatch, based on a dynamic action parameter
    /// instead of a type parameter. Useful for component libraries that want to expose
    /// action bindings to their users.
    /// The imperative API equivalent to [`InteractiveElement::on_boxed_action`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_boxed_action(
        &mut self,
        action: &dyn Action,
        listener: impl Fn(&dyn Action, &mut Window, &mut App) + 'static,
    ) {
        let action = action.boxed_clone();
        self.action_listeners.push((
            (*action).type_id(),
            Box::new(move |_, phase, window, cx| {
                if phase == DispatchPhase::Bubble {
                    (listener)(&*action, window, cx)
                }
            }),
        ));
    }

    /// Bind the given callback to key down events during the bubble phase.
    /// The imperative API equivalent to [`InteractiveElement::on_key_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_key_down(
        &mut self,
        listener: impl Fn(&KeyDownEvent, &mut Window, &mut App) + 'static,
    ) {
        self.key_down_listeners
            .push(Box::new(move |event, phase, window, cx| {
                if phase == DispatchPhase::Bubble {
                    (listener)(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to key down events during the capture phase.
    /// The imperative API equivalent to [`InteractiveElement::capture_key_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn capture_key_down(
        &mut self,
        listener: impl Fn(&KeyDownEvent, &mut Window, &mut App) + 'static,
    ) {
        self.key_down_listeners
            .push(Box::new(move |event, phase, window, cx| {
                if phase == DispatchPhase::Capture {
                    listener(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to key up events during the bubble phase.
    /// The imperative API equivalent to [`InteractiveElement::on_key_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_key_up(&mut self, listener: impl Fn(&KeyUpEvent, &mut Window, &mut App) + 'static) {
        self.key_up_listeners
            .push(Box::new(move |event, phase, window, cx| {
                if phase == DispatchPhase::Bubble {
                    listener(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to key up events during the capture phase.
    /// The imperative API equivalent to [`InteractiveElement::on_key_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn capture_key_up(
        &mut self,
        listener: impl Fn(&KeyUpEvent, &mut Window, &mut App) + 'static,
    ) {
        self.key_up_listeners
            .push(Box::new(move |event, phase, window, cx| {
                if phase == DispatchPhase::Capture {
                    listener(event, window, cx)
                }
            }));
    }

    /// Bind the given callback to modifiers changing events.
    /// The imperative API equivalent to [`InteractiveElement::on_modifiers_changed`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_modifiers_changed(
        &mut self,
        listener: impl Fn(&ModifiersChangedEvent, &mut Window, &mut App) + 'static,
    ) {
        self.modifiers_changed_listeners.push(Box::new(listener));
    }

    /// Bind the given callback to drop events of the given type, whether or not the drag started on this element.
    /// The imperative API equivalent to [`InteractiveElement::on_drop`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_drop<T: 'static>(&mut self, listener: impl Fn(&T, &mut Window, &mut App) + 'static) {
        self.drop_listeners.push((
            TypeId::of::<T>(),
            Box::new(move |dragged_value, window, cx| {
                listener(dragged_value.downcast_ref().unwrap(), window, cx);
            }),
        ));
    }

    /// Use the given predicate to determine whether or not a drop event should be dispatched to this element.
    /// The imperative API equivalent to [`InteractiveElement::can_drop`].
    pub fn can_drop(
        &mut self,
        predicate: impl Fn(&dyn Any, &mut Window, &mut App) -> bool + 'static,
    ) {
        self.can_drop_predicate = Some(Box::new(predicate));
    }

    /// Bind the given callback to click events of this element.
    /// The imperative API equivalent to [`StatefulInteractiveElement::on_click`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    #[inline(always)]
    pub fn on_click(&mut self, listener: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static)
    where
        Self: Sized,
    {
        self.click_listeners.push(Rc::new(listener));
    }

    /// Bind the given callback to non-primary click events of this element.
    /// The imperative API equivalent to [`StatefulInteractiveElement::on_aux_click`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_aux_click(&mut self, listener: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static)
    where
        Self: Sized,
    {
        self.aux_click_listeners.push(Rc::new(listener));
    }

    /// On drag initiation, this callback will be used to create a new view to render the dragged value for a
    /// drag and drop operation. This API should also be used as the equivalent of 'on drag start' with
    /// the [`Self::on_drag_move`] API.
    /// The imperative API equivalent to [`StatefulInteractiveElement::on_drag`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_drag<T, W>(
        &mut self,
        value: T,
        constructor: impl Fn(&T, Point<Pixels>, &mut Window, &mut App) -> Entity<W> + 'static,
    ) where
        Self: Sized,
        T: 'static,
        W: 'static + Render,
    {
        debug_assert!(
            self.drag_listener.is_none(),
            "calling on_drag more than once on the same element is not supported"
        );
        self.drag_listener = Some(Box::new(DragListener {
            value: Arc::new(value),
            render: Box::new(move |value, offset, window, cx| {
                constructor(value.downcast_ref().unwrap(), offset, window, cx).into()
            }),
            external_payload: None,
        }));
    }

    /// Registers a callback resolving a payload to offer the platform if a drag started by this
    /// element leaves the window. It is invoked at most once per drag gesture, when the pointer
    /// exits the viewport. Must be called after [`Self::on_drag`], with the same dragged value
    /// type `T`.
    pub fn external_drag_payload<T>(
        &mut self,
        resolver: impl Fn(&T, &mut Window, &mut App) -> Option<ExternalDragPayload> + 'static,
    ) where
        Self: Sized,
        T: 'static,
    {
        let Some(drag_listener) = self.drag_listener.as_mut() else {
            debug_assert!(false, "external_drag_payload must be called after on_drag");
            return;
        };
        debug_assert!(
            drag_listener.value.as_ref().type_id() == TypeId::of::<T>(),
            "external_drag_payload must use the same dragged value type as on_drag"
        );
        debug_assert!(
            drag_listener.external_payload.is_none(),
            "calling external_drag_payload more than once on the same element is not supported"
        );
        drag_listener.external_payload = Some(Box::new(move |value, window, cx| {
            resolver(value.downcast_ref::<T>()?, window, cx)
        }));
    }

    /// Bind the given callback on the hover start and end events of this element. Note that the boolean
    /// passed to the callback is true when the hover starts and false when it ends.
    /// Transitions caused by layout changes under a stationary mouse also invoke the callback.
    ///
    /// By default, keyboard input suppresses hover until the next mouse move, mouse down, or touch. Set
    /// [`HoverListenerMode::InputModalityIndependent`] with [`Self::hover_listener_mode`] to
    /// continue hit-testing hover after keyboard input.
    /// The imperative API equivalent to [`StatefulInteractiveElement::on_hover`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    pub fn on_hover(&mut self, listener: impl Fn(&bool, &mut Window, &mut App) + 'static)
    where
        Self: Sized,
    {
        debug_assert!(
            self.hover_listener.is_none(),
            "calling on_hover more than once on the same element is not supported"
        );
        self.hover_listener = Some(Box::new(listener));
    }

    /// Sets how [`Self::on_hover`] responds to key presses while the mouse is stationary.
    /// This affects only the hover listener, not hover styles or tooltips. The imperative API
    /// equivalent to [`StatefulInteractiveElement::hover_listener_mode`].
    pub fn hover_listener_mode(&mut self, mode: HoverListenerMode)
    where
        Self: Sized,
    {
        self.hover_listener_mode = mode;
    }

    /// Constructs a tooltip when the element is hovered or long-pressed.
    /// The imperative API equivalent to [`StatefulInteractiveElement::tooltip`].
    pub fn tooltip(&mut self, build_tooltip: impl Fn(&mut Window, &mut App) -> AnyView + 'static)
    where
        Self: Sized,
    {
        debug_assert!(
            self.tooltip_builder.is_none(),
            "calling tooltip more than once on the same element is not supported"
        );
        self.tooltip_builder = Some(Box::new(TooltipBuilder {
            build: Rc::new(build_tooltip),
            hoverable: false,
        }));
    }

    /// Constructs a tooltip when the element is hovered or long-pressed.
    /// The tooltip itself is also hoverable and won't disappear when the user moves the mouse into
    /// the tooltip. The imperative API equivalent to [`StatefulInteractiveElement::hoverable_tooltip`].
    pub fn hoverable_tooltip(
        &mut self,
        build_tooltip: impl Fn(&mut Window, &mut App) -> AnyView + 'static,
    ) where
        Self: Sized,
    {
        debug_assert!(
            self.tooltip_builder.is_none(),
            "calling tooltip more than once on the same element is not supported"
        );
        self.tooltip_builder = Some(Box::new(TooltipBuilder {
            build: Rc::new(build_tooltip),
            hoverable: true,
        }));
    }

    /// Sets the delay before this element's tooltip is shown on hover.
    ///
    /// Touch long presses show the tooltip immediately once the gesture is recognized.
    /// The imperative API equivalent to [`StatefulInteractiveElement::tooltip_show_delay`].
    pub fn tooltip_show_delay(&mut self, delay: Duration) {
        self.tooltip_show_delay = Some(delay);
    }

    /// Block the mouse from all interactions with elements behind this element's hitbox. Typically
    /// `block_mouse_except_scroll` should be preferred.
    ///
    /// The imperative API equivalent to [`InteractiveElement::occlude`]
    pub fn occlude_mouse(&mut self) {
        self.hitbox_behavior = HitboxBehavior::BlockMouse;
    }

    /// Set the bounds of this element as a window control area for the platform window.
    /// The imperative API equivalent to [`InteractiveElement::window_control_area`]
    pub fn window_control_area(&mut self, area: WindowControlArea) {
        self.window_control = Some(area);
    }

    /// Block non-scroll mouse interactions with elements behind this element's hitbox.
    /// The imperative API equivalent to [`InteractiveElement::block_mouse_except_scroll`].
    ///
    /// See [`Hitbox::is_hovered`] for details.
    pub fn block_mouse_except_scroll(&mut self) {
        self.hitbox_behavior = HitboxBehavior::BlockMouseExceptScroll;
    }

    fn has_pinch_listeners(&self) -> bool {
        !self.pinch_listeners.is_empty()
    }
}

/// A trait for elements that want to use the standard GPUI event handlers that don't
/// require any state.
pub trait InteractiveElement: Sized {
    /// Retrieve the interactivity state associated with this element
    fn interactivity(&mut self) -> &mut Interactivity;

    /// Assign this element to a group of elements that can be styled together
    fn group(mut self, group: impl Into<SharedString>) -> Self {
        self.interactivity().group = Some(group.into());
        self
    }

    /// Assign this element an ID, so that it can be used with interactivity
    fn id(mut self, id: impl Into<ElementId>) -> Stateful<Self> {
        self.interactivity().element_id = Some(id.into());

        Stateful { element: self }
    }

    /// Track a focus handle so this element can apply its focused styles.
    ///
    /// To configure tab navigation, set [`FocusHandle::tab_index`] and
    /// [`FocusHandle::tab_stop`] on the handle before passing it in.
    fn track_focus(mut self, focus_handle: &FocusHandle) -> Self {
        self.interactivity().focusable = true;
        self.interactivity().tracked_focus_handle = Some(focus_handle.clone());
        self
    }

    /// Sets whether Tab can reach this stateful, focusable element.
    ///
    /// A skipped element keeps its position in the tab order. For example, you can
    /// focus a skipped tab group container programmatically and call
    /// [`Window::focus_next`] to move focus to the first tab stop inside it.
    ///
    /// For an element using [`Self::track_focus`], use [`FocusHandle::tab_stop`].
    fn tab_stop(mut self, tab_stop: bool) -> Self {
        self.interactivity().tab_stop = tab_stop;
        self
    }

    /// Sets the tab index and makes this stateful element a tab stop unless it
    /// tracks a focus handle.
    ///
    /// With [`Self::track_focus`], use [`FocusHandle::tab_index`] to set the
    /// index and [`FocusHandle::tab_stop`] to enable tab navigation. This method
    /// still sets the group's index when paired with [`Self::tab_group`].
    fn tab_index(mut self, index: isize) -> Self {
        self.interactivity().focusable = true;
        self.interactivity().tab_index = Some(index);
        self.interactivity().tab_stop = true;
        self
    }

    /// Designate this div as a "tab group". Tab groups have their own location in the tab-index order,
    /// but for children of the tab group, the tab index is reset to 0. This can be useful for swapping
    /// the order of tab stops within the group, without having to renumber all the tab stops in the whole
    /// application.
    fn tab_group(mut self) -> Self {
        self.interactivity().tab_group = true;
        if self.interactivity().tab_index.is_none() {
            self.interactivity().tab_index = Some(0);
        }
        self
    }

    /// Set the keymap context for this element. This will be used to determine
    /// which action to dispatch from the keymap.
    fn key_context<C, E>(mut self, key_context: C) -> Self
    where
        C: TryInto<KeyContext, Error = E>,
        E: std::fmt::Display,
    {
        if let Some(key_context) = key_context.try_into().log_err() {
            self.interactivity().key_context = Some(key_context);
        }
        self
    }

    /// Apply the given style to this element when the mouse hovers over it
    fn hover(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self {
        debug_assert!(
            self.interactivity().hover_style.is_none(),
            "hover style already set"
        );
        self.interactivity().hover_style = Some(Box::new(f(StyleRefinement::default())));
        self
    }

    /// Apply the given style to this element when the mouse hovers over a group member
    fn group_hover(
        mut self,
        group_name: impl Into<SharedString>,
        f: impl FnOnce(StyleRefinement) -> StyleRefinement,
    ) -> Self {
        self.interactivity().group_hover_style = Some(Box::new(GroupStyle {
            group: group_name.into(),
            style: Box::new(f(StyleRefinement::default())),
        }));
        self
    }

    /// Bind the given callback to the mouse down event for the given mouse button.
    /// The fluent API equivalent to [`Interactivity::on_mouse_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to the view state from this callback.
    #[inline(always)]
    fn on_mouse_down(
        mut self,
        button: MouseButton,
        listener: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_mouse_down(button, listener);
        self
    }

    /// Set a key that can be used to look up this element's bounds
    /// in the [`crate::VisualTestContext::debug_bounds`] map.
    ///
    /// Selectors are only recorded in debug builds with the `test-support`
    /// feature. Elsewhere this is a no-op, so `test-support` can stay enabled
    /// in release builds without the per-frame cost.
    #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
    fn debug_selector(mut self, f: impl FnOnce() -> String) -> Self {
        self.interactivity().debug_selector = Some(f());
        self
    }

    /// Set a key that can be used to look up this element's bounds
    /// in the [`crate::VisualTestContext::debug_bounds`] map.
    ///
    /// Selectors are only recorded in debug builds with the `test-support`
    /// feature. Elsewhere this is a no-op, so `test-support` can stay enabled
    /// in release builds without the per-frame cost.
    #[cfg(not(any(test, all(debug_assertions, feature = "test-support"))))]
    #[inline]
    fn debug_selector(self, _: impl FnOnce() -> String) -> Self {
        self
    }

    /// Bind the given callback to the mouse down event for any button, during the capture phase.
    /// The fluent API equivalent to [`Interactivity::capture_any_mouse_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn capture_any_mouse_down(
        mut self,
        listener: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().capture_any_mouse_down(listener);
        self
    }

    /// Bind the given callback to the mouse down event for any button, during the capture phase.
    /// The fluent API equivalent to [`Interactivity::on_any_mouse_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_any_mouse_down(
        mut self,
        listener: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_any_mouse_down(listener);
        self
    }

    /// Bind the given callback to the mouse up event for the given button, during the bubble phase.
    /// The fluent API equivalent to [`Interactivity::on_mouse_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_mouse_up(
        mut self,
        button: MouseButton,
        listener: impl Fn(&MouseUpEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_mouse_up(button, listener);
        self
    }

    /// Bind the given callback to the mouse up event for any button, during the capture phase.
    /// The fluent API equivalent to [`Interactivity::capture_any_mouse_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn capture_any_mouse_up(
        mut self,
        listener: impl Fn(&MouseUpEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().capture_any_mouse_up(listener);
        self
    }

    /// Bind the given callback to the mouse pressure event, during the bubble phase
    /// the fluent API equivalent to [`Interactivity::on_mouse_pressure`]
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_mouse_pressure(
        mut self,
        listener: impl Fn(&MousePressureEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_mouse_pressure(listener);
        self
    }

    /// Bind the given callback to the mouse pressure event, during the capture phase
    /// the fluent API equivalent to [`Interactivity::on_mouse_pressure`]
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn capture_mouse_pressure(
        mut self,
        listener: impl Fn(&MousePressureEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().capture_mouse_pressure(listener);
        self
    }

    /// Bind the given callback to the mouse down event, on any button, during the capture phase,
    /// when the mouse is outside of the bounds of this element.
    /// The fluent API equivalent to [`Interactivity::on_mouse_down_out`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_mouse_down_out(
        mut self,
        listener: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_mouse_down_out(listener);
        self
    }

    /// Bind the given callback to the mouse up event, for the given button, during the capture phase,
    /// when the mouse is outside of the bounds of this element.
    /// The fluent API equivalent to [`Interactivity::on_mouse_up_out`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_mouse_up_out(
        mut self,
        button: MouseButton,
        listener: impl Fn(&MouseUpEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_mouse_up_out(button, listener);
        self
    }

    /// Bind the given callback to the mouse move event, during the bubble phase.
    /// The fluent API equivalent to [`Interactivity::on_mouse_move`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_mouse_move(
        mut self,
        listener: impl Fn(&MouseMoveEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_mouse_move(listener);
        self
    }

    /// Bind the given callback to the mouse exit event, during the bubble phase.
    /// The fluent API equivalent to [`Interactivity::on_mouse_exit`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_mouse_exit(
        mut self,
        listener: impl Fn(&MouseExitEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_mouse_exit(listener);
        self
    }

    /// Bind the given callback to [`FileDropEvent::Exited`] when a platform file drag
    /// leaves this element's window while the element is hovered.
    ///
    /// This is a window-local exit event, not notification that the platform drag session ended.
    /// The fluent API equivalent to [`Interactivity::on_file_drop_exit`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_file_drop_exit(
        mut self,
        listener: impl Fn(&FileDropEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_file_drop_exit(listener);
        self
    }

    /// Bind the given callback to the mouse drag event of the given type. Note that this
    /// will be called for all move events, inside or outside of this element, as long as the
    /// drag was started with this element under the mouse. Useful for implementing draggable
    /// UIs that don't conform to a drag and drop style interaction, like resizing.
    /// The fluent API equivalent to [`Interactivity::on_drag_move`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_drag_move<T: 'static>(
        mut self,
        listener: impl Fn(&DragMoveEvent<T>, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_drag_move(listener);
        self
    }

    /// Bind the given callback to scroll events during the bubble phase.
    /// The fluent API equivalent to [`Interactivity::on_scroll`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_scroll(
        mut self,
        listener: impl Fn(&ScrollEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_scroll(listener);
        self
    }

    /// The former name of [`InteractiveElement::on_scroll`].
    #[deprecated(since = "0.3.0", note = "renamed to `on_scroll`")]
    fn on_scroll_wheel(
        self,
        listener: impl Fn(&ScrollEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_scroll(listener)
    }

    /// Bind the given callback to pinch gesture events during the bubble phase.
    /// The fluent API equivalent to [`Interactivity::on_pinch`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_pinch(mut self, listener: impl Fn(&PinchEvent, &mut Window, &mut App) + 'static) -> Self {
        self.interactivity().on_pinch(listener);
        self
    }

    /// Bind the given callback to back-navigation gestures that start over this
    /// element, such as the iOS swipe from the leading screen edge. The innermost
    /// element with a back listener claims the gesture and receives every phase.
    /// The fluent API equivalent to [`Interactivity::on_back_gesture`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_back_gesture(
        mut self,
        listener: impl Fn(&BackGestureEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_back_gesture(listener);
        self
    }

    /// Bind the given callback to pinch gesture events during the capture phase.
    /// The fluent API equivalent to [`Interactivity::capture_pinch`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn capture_pinch(
        mut self,
        listener: impl Fn(&PinchEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().capture_pinch(listener);
        self
    }
    /// Capture the given action, before normal action dispatch can fire.
    /// The fluent API equivalent to [`Interactivity::capture_action`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn capture_action<A: Action>(
        mut self,
        listener: impl Fn(&A, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().capture_action(listener);
        self
    }

    /// Bind the given callback to an action dispatch during the bubble phase.
    /// The fluent API equivalent to [`Interactivity::on_action`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    #[track_caller]
    #[inline(always)]
    fn on_action<A: Action>(
        mut self,
        listener: impl Fn(&A, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_action(listener);
        self
    }

    /// Bind the given callback to an action dispatch, based on a dynamic action parameter
    /// instead of a type parameter. Useful for component libraries that want to expose
    /// action bindings to their users.
    /// The fluent API equivalent to [`Interactivity::on_boxed_action`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_boxed_action(
        mut self,
        action: &dyn Action,
        listener: impl Fn(&dyn Action, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_boxed_action(action, listener);
        self
    }

    /// Bind the given callback to key down events during the bubble phase.
    /// The fluent API equivalent to [`Interactivity::on_key_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_key_down(
        mut self,
        listener: impl Fn(&KeyDownEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_key_down(listener);
        self
    }

    /// Bind the given callback to key down events during the capture phase.
    /// The fluent API equivalent to [`Interactivity::capture_key_down`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn capture_key_down(
        mut self,
        listener: impl Fn(&KeyDownEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().capture_key_down(listener);
        self
    }

    /// Bind the given callback to key up events during the bubble phase.
    /// The fluent API equivalent to [`Interactivity::on_key_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_key_up(
        mut self,
        listener: impl Fn(&KeyUpEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_key_up(listener);
        self
    }

    /// Bind the given callback to key up events during the capture phase.
    /// The fluent API equivalent to [`Interactivity::capture_key_up`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn capture_key_up(
        mut self,
        listener: impl Fn(&KeyUpEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().capture_key_up(listener);
        self
    }

    /// Bind the given callback to modifiers changing events.
    /// The fluent API equivalent to [`Interactivity::on_modifiers_changed`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    #[inline(always)]
    fn on_modifiers_changed(
        mut self,
        listener: impl Fn(&ModifiersChangedEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_modifiers_changed(listener);
        self
    }

    /// Apply the given style when the given data type is dragged over this element
    fn drag_over<S: 'static>(
        mut self,
        f: impl 'static + Fn(StyleRefinement, &S, &mut Window, &mut App) -> StyleRefinement,
    ) -> Self {
        self.interactivity().drag_over_styles.push((
            TypeId::of::<S>(),
            Box::new(move |currently_dragged: &dyn Any, window, cx| {
                f(
                    StyleRefinement::default(),
                    currently_dragged.downcast_ref::<S>().unwrap(),
                    window,
                    cx,
                )
            }),
        ));
        self
    }

    /// Apply the given style when the given data type is dragged over this element's group
    fn group_drag_over<S: 'static>(
        mut self,
        group_name: impl Into<SharedString>,
        f: impl FnOnce(StyleRefinement) -> StyleRefinement,
    ) -> Self {
        self.interactivity().group_drag_over_styles.push((
            TypeId::of::<S>(),
            GroupStyle {
                group: group_name.into(),
                style: Box::new(f(StyleRefinement::default())),
            },
        ));
        self
    }

    /// Bind the given callback to drop events of the given type, whether or not the drag started on this element.
    /// The fluent API equivalent to [`Interactivity::on_drop`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_drop<T: 'static>(
        mut self,
        listener: impl Fn(&T, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().on_drop(listener);
        self
    }

    /// Use the given predicate to determine whether or not a drop event should be dispatched to this element.
    /// The fluent API equivalent to [`Interactivity::can_drop`].
    fn can_drop(
        mut self,
        predicate: impl Fn(&dyn Any, &mut Window, &mut App) -> bool + 'static,
    ) -> Self {
        self.interactivity().can_drop(predicate);
        self
    }

    /// Block the mouse from all interactions with elements behind this element's hitbox. Typically
    /// `block_mouse_except_scroll` should be preferred.
    /// The fluent API equivalent to [`Interactivity::occlude_mouse`].
    fn occlude(mut self) -> Self {
        self.interactivity().occlude_mouse();
        self
    }

    /// Set the bounds of this element as a window control area for the platform window.
    /// The fluent API equivalent to [`Interactivity::window_control_area`].
    fn window_control_area(mut self, area: WindowControlArea) -> Self {
        self.interactivity().window_control_area(area);
        self
    }

    /// Block non-scroll mouse interactions with elements behind this element's hitbox.
    /// The fluent API equivalent to [`Interactivity::block_mouse_except_scroll`].
    ///
    /// See [`Hitbox::is_hovered`] for details.
    fn block_mouse_except_scroll(mut self) -> Self {
        self.interactivity().block_mouse_except_scroll();
        self
    }

    /// Set the given styles to be applied when this element, specifically, is focused.
    /// Requires that the element is focusable. Elements can be made focusable using [`InteractiveElement::track_focus`].
    fn focus(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self
    where
        Self: Sized,
    {
        self.interactivity().focus_style = Some(Box::new(f(StyleRefinement::default())));
        self
    }

    /// Set the given styles to be applied when this element is inside another element that is focused.
    /// Requires that the element is focusable. Elements can be made focusable using [`InteractiveElement::track_focus`].
    fn in_focus(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self
    where
        Self: Sized,
    {
        self.interactivity().in_focus_style = Some(Box::new(f(StyleRefinement::default())));
        self
    }

    /// Set the given styles to be applied when this element is focused via keyboard navigation.
    /// This is similar to CSS's `:focus-visible` pseudo-class - it only applies when the element
    /// is focused AND the user is navigating via keyboard (not mouse clicks).
    /// Requires that the element is focusable. Elements can be made focusable using [`InteractiveElement::track_focus`].
    fn focus_visible(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self
    where
        Self: Sized,
    {
        self.interactivity().focus_visible_style = Some(Box::new(f(StyleRefinement::default())));
        self
    }
}

/// A trait for elements that want to use the standard GPUI interactivity features
/// that require state.
pub trait StatefulInteractiveElement: InteractiveElement {
    /// Set the accessible role for this element.
    ///
    /// See the [accessibility guide](crate::_accessibility) for an overview.
    fn role(mut self, role: accesskit::Role) -> Self {
        debug_assert!(
            role != accesskit::Role::GenericContainer,
            "GenericContainer is filtered out of the a11y tree and has no effect"
        );
        self.interactivity().override_role = Some(role);
        self
    }

    /// Set the author-provided identifier exposed to accessibility clients.
    ///
    /// Unlike the GPUI element ID, this value is visible outside the process.
    /// Keep it stable and unique within its accessibility tree.
    /// AccessKit maps it to platform identifiers where supported, including
    /// UIA `AutomationId` on Windows, `AXIdentifier` on macOS, and AT-SPI
    /// `AccessibleId` on Linux stacks whose deployed adapter exposes it.
    fn accessibility_id(mut self, id: impl Into<SharedString>) -> Self {
        self.interactivity().aria.author_id = Some(id.into());
        self
    }

    /// Set the accessible label for this element.
    fn aria_label(mut self, label: impl Into<SharedString>) -> Self {
        self.interactivity().aria.label = Some(label.into());
        self
    }

    /// Set the accessible description for this element. Unlike the label (which
    /// names the element), the description provides supplementary information
    /// that assistive technology announces after the name, role, and value -
    /// for example a settings subtitle or a hint.
    fn aria_description(mut self, description: impl Into<SharedString>) -> Self {
        self.interactivity().aria.description = Some(description.into());
        self
    }

    /// Set the keyboard shortcut(s) that activate this element, announced by
    /// assistive technology (maps to AccessKit's `keyboard_shortcut`).
    ///
    /// Note that this does not create a keymap. It simply instructs assistive
    /// technology what the keymap is.
    fn aria_keyshortcuts(mut self, keyshortcuts: impl Into<SharedString>) -> Self {
        self.interactivity().aria.keyshortcuts = Some(keyshortcuts.into());
        self
    }

    /// Report this element as the focused node in the accessibility tree,
    /// overriding the element that holds real keyboard focus — but only while
    /// one of its ancestors actually holds focus.
    ///
    /// This implements the `aria-activedescendant` pattern for composite
    /// widgets that keep keyboard focus on a container (e.g. a menu or
    /// listbox) while a child is "selected": set this on the selected child so
    /// assistive technology announces and highlights it as focused.
    ///
    /// The element must also have a [`role`][Self::role] (and an id) so it
    /// produces an accessibility node. Unlike the web's container-side
    /// `aria-activedescendant`, this is set on the descendant; GPUI honors it
    /// only when a focused ancestor is present in the tree, so it is safe to
    /// set unconditionally on the selected child — if the container isn't
    /// focused, the claim is ignored.
    fn aria_active_descendant(mut self) -> Self {
        self.interactivity().report_active_descendant_focus = true;
        self
    }

    /// Contribute synthetic accessibility nodes — nodes that don't correspond
    /// to any element — as children of this element's a11y node. For example,
    /// text runs describing an editor's text content.
    ///
    /// The closure is called after this element is prepainted, and only if it
    /// contributed a node to the accessibility tree (i.e. it has an id and a
    /// [`role`][StatefulInteractiveElement::role]).
    ///
    /// See [`Element::a11y_synthetic_children`] for details.
    fn a11y_synthetic_children(
        mut self,
        f: impl FnOnce(&mut crate::A11ySubtreeBuilder) + 'static,
    ) -> Self {
        self.interactivity().a11y_synthetic_children = Some(Box::new(f));
        self
    }

    /// Set the selected state for this element.
    fn aria_selected(mut self, selected: bool) -> Self {
        self.interactivity().aria.selected = Some(selected);
        self
    }

    /// Mark this element as disabled for assistive technology.
    ///
    /// Note that this does not block input events or focus on its own; it only
    /// reports the disabled state in the accessibility tree.
    fn aria_disabled(mut self, disabled: bool) -> Self {
        self.interactivity().aria.disabled = disabled;
        self
    }

    /// Set the expanded state for this element.
    fn aria_expanded(mut self, expanded: bool) -> Self {
        self.interactivity().aria.expanded = Some(expanded);
        self
    }

    /// Set the toggled state for this element.
    fn aria_toggled(mut self, toggled: accesskit::Toggled) -> Self {
        self.interactivity().aria.toggled = Some(toggled);
        self
    }

    /// Set the numeric value for this element.
    fn aria_numeric_value(mut self, value: f64) -> Self {
        self.interactivity().aria.numeric_value = Some(value);
        self
    }

    /// Set the step by which assistive technology should expect the numeric
    /// value of this element to change (e.g. when incrementing a spin button).
    fn aria_numeric_value_step(mut self, step: f64) -> Self {
        self.interactivity().aria.numeric_value_step = Some(step);
        self
    }

    /// Set the string value of this element, e.g. the text content of a simple
    /// text input.
    fn aria_value(mut self, value: impl Into<SharedString>) -> Self {
        self.interactivity().aria.value = Some(value.into());
        self
    }

    /// Set the placeholder text reported to assistive technology for this
    /// element, shown when a text input is empty.
    fn aria_placeholder(mut self, placeholder: impl Into<SharedString>) -> Self {
        self.interactivity().aria.placeholder = Some(placeholder.into());
        self
    }

    /// Set the minimum numeric value for this element.
    fn aria_min_numeric_value(mut self, value: f64) -> Self {
        self.interactivity().aria.min_numeric_value = Some(value);
        self
    }

    /// Set the maximum numeric value for this element.
    fn aria_max_numeric_value(mut self, value: f64) -> Self {
        self.interactivity().aria.max_numeric_value = Some(value);
        self
    }

    /// Set the orientation of this element.
    fn aria_orientation(mut self, orientation: accesskit::Orientation) -> Self {
        self.interactivity().aria.orientation = Some(orientation);
        self
    }

    /// Set the heading level of this element.
    fn aria_level(mut self, level: usize) -> Self {
        self.interactivity().aria.level = Some(level);
        self
    }

    /// Set the 1-based position in set of this element (WAI-ARIA `aria-posinset`:
    /// `1` is the first item; `0` is ignored), converted to AccessKit's 0-based
    /// `position_in_set`.
    fn aria_position_in_set(mut self, position: usize) -> Self {
        self.interactivity().aria.position_in_set = Some(position);
        self
    }

    /// Set the total number of items in the set held by this container element
    /// (maps to AccessKit's container-scoped `size_of_set`).
    fn aria_size_of_set(mut self, size: usize) -> Self {
        self.interactivity().aria.size_of_set = Some(size);
        self
    }

    /// Set the row index for this element.
    fn aria_row_index(mut self, index: usize) -> Self {
        self.interactivity().aria.row_index = Some(index);
        self
    }

    /// Set the column index for this element.
    fn aria_column_index(mut self, index: usize) -> Self {
        self.interactivity().aria.column_index = Some(index);
        self
    }

    /// Set the row count for this element.
    fn aria_row_count(mut self, count: usize) -> Self {
        self.interactivity().aria.row_count = Some(count);
        self
    }

    /// Set the column count for this element.
    fn aria_column_count(mut self, count: usize) -> Self {
        self.interactivity().aria.column_count = Some(count);
        self
    }

    /// Register a handler for an accessibility action on this element.
    /// The handler is called when a screen reader requests the given action.
    ///
    /// See the [accessibility guide](crate::_accessibility) for an overview.
    #[inline(always)]
    fn on_a11y_action(
        mut self,
        action: accesskit::Action,
        listener: impl FnMut(Option<&accesskit::ActionData>, &mut crate::Window, &mut crate::App)
        + 'static,
    ) -> Self {
        self.interactivity()
            .a11y_action_listeners
            .push((action, Box::new(listener)));
        self
    }

    /// Set this element to focusable.
    fn focusable(mut self) -> Self {
        self.interactivity().focusable = true;
        self
    }

    /// Set the overflow x and y to scroll.
    fn overflow_scroll(mut self) -> Self {
        self.interactivity().base_style.overflow.x = Some(Overflow::Scroll);
        self.interactivity().base_style.overflow.y = Some(Overflow::Scroll);
        self
    }

    /// Set the overflow x to scroll.
    fn overflow_x_scroll(mut self) -> Self {
        self.interactivity().base_style.overflow.x = Some(Overflow::Scroll);
        self
    }

    /// Set the overflow y to scroll.
    fn overflow_y_scroll(mut self) -> Self {
        self.interactivity().base_style.overflow.y = Some(Overflow::Scroll);
        self
    }

    /// Restrict scrolling of this element to the axis of the input gesture.
    ///
    /// See [`Style::restrict_scroll_to_axis`](crate::Style::restrict_scroll_to_axis) for details.
    fn restrict_scroll_to_axis(mut self) -> Self {
        self.interactivity().base_style.restrict_scroll_to_axis = Some(true);
        self
    }

    /// Restrict scrolling to the input gesture's axis, with an explicit tuning for how eagerly
    /// the gesture commits to an axis and how hard the user must push to break the lock.
    ///
    /// See [`ScrollAxisLock`](crate::ScrollAxisLock) for the shipped presets.
    fn scroll_axis_lock(mut self, tuning: ScrollAxisLock) -> Self {
        let interactivity = self.interactivity();
        interactivity.base_style.restrict_scroll_to_axis = Some(true);
        interactivity.scroll_axis_lock = Some(tuning);
        self
    }

    /// Consume wheel events this element actually scrolled, so the gesture only chains to an
    /// ancestor scroller once this element reaches the end of its content.
    ///
    /// See [`Style::propagate_scroll_at_bounds_only`](crate::Style::propagate_scroll_at_bounds_only).
    fn propagate_scroll_at_bounds_only(mut self) -> Self {
        self.interactivity()
            .base_style
            .propagate_scroll_at_bounds_only = Some(true);
        self
    }

    /// Track the scroll state of this element with the given handle.
    fn track_scroll(mut self, scroll_handle: &ScrollHandle) -> Self {
        self.interactivity().tracked_scroll_handle = Some(scroll_handle.clone());
        self
    }

    /// Track the scroll state of this element with the given handle.
    fn anchor_scroll(mut self, scroll_anchor: Option<ScrollAnchor>) -> Self {
        self.interactivity().scroll_anchor = scroll_anchor.map(Box::new);
        self
    }

    /// Set the given styles to be applied when this element is active.
    fn active(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self
    where
        Self: Sized,
    {
        self.interactivity().active_style = Some(Box::new(f(StyleRefinement::default())));
        self
    }

    /// Set the given styles to be applied when this element's group is active.
    fn group_active(
        mut self,
        group_name: impl Into<SharedString>,
        f: impl FnOnce(StyleRefinement) -> StyleRefinement,
    ) -> Self
    where
        Self: Sized,
    {
        self.interactivity().group_active_style = Some(Box::new(GroupStyle {
            group: group_name.into(),
            style: Box::new(f(StyleRefinement::default())),
        }));
        self
    }

    /// Bind the given callback to click events of this element.
    /// The fluent API equivalent to [`Interactivity::on_click`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    #[inline(always)]
    fn on_click(mut self, listener: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static) -> Self
    where
        Self: Sized,
    {
        self.interactivity().on_click(listener);
        self
    }

    /// Bind the given callback to non-primary click events of this element.
    /// The fluent API equivalent to [`Interactivity::on_aux_click`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_aux_click(
        mut self,
        listener: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self
    where
        Self: Sized,
    {
        self.interactivity().on_aux_click(listener);
        self
    }

    /// On drag initiation, this callback will be used to create a new view to render the dragged value for a
    /// drag and drop operation. This API should also be used as the equivalent of 'on drag start' with
    /// the [`InteractiveElement::on_drag_move`] API.
    /// The callback also has access to the offset of triggering click from the origin of parent element.
    /// The fluent API equivalent to [`Interactivity::on_drag`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_drag<T, W>(
        mut self,
        value: T,
        constructor: impl Fn(&T, Point<Pixels>, &mut Window, &mut App) -> Entity<W> + 'static,
    ) -> Self
    where
        Self: Sized,
        T: 'static,
        W: 'static + Render,
    {
        self.interactivity().on_drag(value, constructor);
        self
    }

    /// Registers a callback resolving a payload to offer the platform if a drag started by this
    /// element leaves the window. It is invoked at most once per drag gesture, when the pointer
    /// exits the viewport. Must be called after [`Self::on_drag`], with the same dragged value
    /// type `T`.
    /// The fluent API equivalent to [`Interactivity::external_drag_payload`].
    fn external_drag_payload<T>(
        mut self,
        resolver: impl Fn(&T, &mut Window, &mut App) -> Option<ExternalDragPayload> + 'static,
    ) -> Self
    where
        Self: Sized,
        T: 'static,
    {
        self.interactivity().external_drag_payload(resolver);
        self
    }

    /// Bind the given callback on the hover start and end events of this element. Note that the boolean
    /// passed to the callback is true when the hover starts and false when it ends.
    /// Transitions caused by layout changes under a stationary mouse also invoke the callback.
    ///
    /// By default, keyboard input suppresses hover until the next mouse move, mouse down, or touch. Set
    /// [`HoverListenerMode::InputModalityIndependent`] with [`Self::hover_listener_mode`] to
    /// continue hit-testing hover after keyboard input.
    /// The fluent API equivalent to [`Interactivity::on_hover`].
    ///
    /// See [`Context::listener`](crate::Context::listener) to get access to a view's state from this callback.
    fn on_hover(mut self, listener: impl Fn(&bool, &mut Window, &mut App) + 'static) -> Self
    where
        Self: Sized,
    {
        self.interactivity().on_hover(listener);
        self
    }

    /// Sets how [`Self::on_hover`] responds to key presses while the mouse is stationary.
    /// This affects only the hover listener, not hover styles or tooltips. The fluent API
    /// equivalent to [`Interactivity::hover_listener_mode`].
    fn hover_listener_mode(mut self, mode: HoverListenerMode) -> Self
    where
        Self: Sized,
    {
        self.interactivity().hover_listener_mode(mode);
        self
    }

    /// Constructs a tooltip when the element is hovered or long-pressed.
    /// The fluent API equivalent to [`Interactivity::tooltip`].
    fn tooltip(mut self, build_tooltip: impl Fn(&mut Window, &mut App) -> AnyView + 'static) -> Self
    where
        Self: Sized,
    {
        self.interactivity().tooltip(build_tooltip);
        self
    }

    /// Constructs a tooltip when the element is hovered or long-pressed.
    /// The tooltip itself is also hoverable and won't disappear when the user moves the mouse into
    /// the tooltip. The fluent API equivalent to [`Interactivity::hoverable_tooltip`].
    fn hoverable_tooltip(
        mut self,
        build_tooltip: impl Fn(&mut Window, &mut App) -> AnyView + 'static,
    ) -> Self
    where
        Self: Sized,
    {
        self.interactivity().hoverable_tooltip(build_tooltip);
        self
    }

    /// Sets the delay before this element's tooltip is shown on hover.
    ///
    /// Touch long presses show the tooltip immediately once the gesture is recognized.
    /// The fluent API equivalent to [`Interactivity::tooltip_show_delay`].
    fn tooltip_show_delay(mut self, delay: Duration) -> Self
    where
        Self: Sized,
    {
        self.interactivity().tooltip_show_delay(delay);
        self
    }
}

pub(crate) type MouseDownListener =
    Box<dyn Fn(&MouseDownEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;
pub(crate) type MouseUpListener =
    Box<dyn Fn(&MouseUpEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;
pub(crate) type MousePressureListener =
    Box<dyn Fn(&MousePressureEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;
pub(crate) type MouseMoveListener =
    Box<dyn Fn(&MouseMoveEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;
pub(crate) type MouseExitListener =
    Box<dyn Fn(&MouseExitEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;

pub(crate) type FileDropExitListener =
    Box<dyn Fn(&FileDropEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;

pub(crate) type ScrollListener =
    Box<dyn Fn(&ScrollEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;

pub(crate) type PinchListener =
    Box<dyn Fn(&PinchEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;

pub(crate) type BackGestureListener =
    Box<dyn Fn(&BackGestureEvent, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static>;

pub(crate) type ClickListener = Rc<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>;

/// Controls how [`StatefulInteractiveElement::on_hover`] responds to key presses while the mouse
/// is stationary.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HoverListenerMode {
    /// Use input-modality-aware hit testing. Keyboard input suppresses hover until the mouse moves
    /// again, unless pointer capture or an active mouse-down interaction keeps the listener hovered.
    #[default]
    InputModalityAware,
    /// Use hit testing even when the last input was from the keyboard. This changes only
    /// keyboard-modality filtering; all other [`StatefulInteractiveElement::on_hover`] behavior
    /// remains unchanged.
    InputModalityIndependent,
}

impl HoverListenerMode {
    fn is_hovered(self, hitbox: &Hitbox, window: &Window) -> bool {
        match self {
            Self::InputModalityAware => hitbox.is_hovered(window),
            Self::InputModalityIndependent => hitbox.id.is_hovered_ignoring_last_input(window),
        }
    }
}

pub(crate) struct DragListener {
    value: Arc<dyn Any>,
    render: Box<dyn Fn(&dyn Any, Point<Pixels>, &mut Window, &mut App) -> AnyView + 'static>,
    external_payload: Option<ExternalDragPayloadResolver>,
}

type ExternalDragPayloadResolver =
    Box<dyn Fn(&dyn Any, &mut Window, &mut App) -> Option<ExternalDragPayload> + 'static>;

type DropListener = Box<dyn Fn(&dyn Any, &mut Window, &mut App) + 'static>;

type CanDropPredicate = Box<dyn Fn(&dyn Any, &mut Window, &mut App) -> bool + 'static>;

pub(crate) struct TooltipBuilder {
    build: Rc<dyn Fn(&mut Window, &mut App) -> AnyView + 'static>,
    hoverable: bool,
}

pub(crate) type KeyDownListener =
    Box<dyn Fn(&KeyDownEvent, DispatchPhase, &mut Window, &mut App) + 'static>;

pub(crate) type KeyUpListener =
    Box<dyn Fn(&KeyUpEvent, DispatchPhase, &mut Window, &mut App) + 'static>;

pub(crate) type ModifiersChangedListener =
    Box<dyn Fn(&ModifiersChangedEvent, &mut Window, &mut App) + 'static>;

pub(crate) type ActionListener =
    Box<dyn Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static>;

/// Construct a new [`Div`] element
#[track_caller]
pub fn div() -> Div {
    #[allow(unused_mut)]
    let mut interactivity = InteractivityBox::new();
    #[cfg(any(feature = "inspector", debug_assertions))]
    {
        interactivity.source_location = Some(core::panic::Location::caller());
    }
    Div {
        interactivity,
        children: SmallVec::default(),
        prepaint_listener: None,
        image_cache: None,
        prepaint_order_fn: None,
    }
}

/// Where a [`Div`]'s [`Interactivity`] lives. Divs built while a frame is drawn, which is
/// nearly all of them, use the element arena so they don't each cost a heap allocation;
/// the arena outlives every element built during the frame.
enum InteractivityBox {
    Arena(crate::ArenaBox<Interactivity>),
    Heap(Box<Interactivity>),
}

impl InteractivityBox {
    /// Builds the `Interactivity` in place, since moving one in would copy over a kilobyte.
    #[inline]
    fn new() -> Self {
        if crate::window::draw_in_progress() {
            Self::Arena(crate::window::with_element_arena(|arena| {
                arena.alloc(Interactivity::default)
            }))
        } else {
            Self::Heap(Box::default())
        }
    }
}

impl std::ops::Deref for InteractivityBox {
    type Target = Interactivity;

    #[inline]
    fn deref(&self) -> &Interactivity {
        match self {
            Self::Arena(interactivity) => interactivity,
            Self::Heap(interactivity) => interactivity,
        }
    }
}

impl std::ops::DerefMut for InteractivityBox {
    #[inline]
    fn deref_mut(&mut self) -> &mut Interactivity {
        match self {
            Self::Arena(interactivity) => interactivity,
            Self::Heap(interactivity) => interactivity,
        }
    }
}

/// A [`Div`] element, the all-in-one element for building complex UIs in GPUI
pub struct Div {
    // Kept out of line because builder methods move the `Div` by value on every call,
    // and `Interactivity` is over a kilobyte.
    interactivity: InteractivityBox,
    children: SmallVec<[StackSafe<AnyElement>; 2]>,
    prepaint_listener: Option<Box<dyn Fn(Vec<Bounds<Pixels>>, &mut Window, &mut App) + 'static>>,
    image_cache: Option<Box<dyn ImageCacheProvider>>,
    prepaint_order_fn: Option<Box<dyn Fn(&mut Window, &mut App) -> SmallVec<[usize; 8]>>>,
}

impl Div {
    /// Add a listener to be called when the children of this `Div` are prepainted.
    /// This allows you to store the [`Bounds`] of the children for later use.
    pub fn on_children_prepainted(
        mut self,
        listener: impl Fn(Vec<Bounds<Pixels>>, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.prepaint_listener = Some(Box::new(listener));
        self
    }

    /// Add an image cache at the location of this div in the element tree.
    pub fn image_cache(mut self, cache: impl ImageCacheProvider) -> Self {
        self.image_cache = Some(Box::new(cache));
        self
    }

    /// Specify a function that determines the order in which children are prepainted.
    ///
    /// The function is called at prepaint time and should return a vector of child indices
    /// in the desired prepaint order. Each index should appear exactly once.
    ///
    /// This is useful when the prepaint of one child affects state that another child reads.
    /// For example, in split editor views, the editor with an autoscroll request should
    /// be prepainted first so its scroll position update is visible to the other editor.
    pub fn with_dynamic_prepaint_order(
        mut self,
        order_fn: impl Fn(&mut Window, &mut App) -> SmallVec<[usize; 8]> + 'static,
    ) -> Self {
        self.prepaint_order_fn = Some(Box::new(order_fn));
        self
    }
}

/// A frame state for a `Div` element, which contains layout IDs for its children.
///
/// This struct is used internally by the `Div` element to manage the layout state of its children
/// during the UI update cycle. It holds a small vector of `LayoutId` values, each corresponding to
/// a child element of the `Div`. These IDs are used to query the layout engine for the computed
/// bounds of the children after the layout phase is complete.
pub struct DivFrameState {
    child_layout_ids: SmallVec<[LayoutId; 2]>,
}

/// Interactivity state displayed an manipulated in the inspector.
#[derive(Clone)]
pub struct DivInspectorState {
    /// The inspected element's base style. This is used for both inspecting and modifying the
    /// state. In the future it will make sense to separate the read and write, possibly tracking
    /// the modifications.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub base_style: Box<StyleRefinement>,
    /// Inspects the bounds of the element.
    pub bounds: Bounds<Pixels>,
    /// Size of the children of the element, or `bounds.size` if it has no children.
    pub content_size: Size<Pixels>,
}

impl Styled for Div {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.interactivity.base_style
    }
}

impl InteractiveElement for Div {
    fn interactivity(&mut self) -> &mut Interactivity {
        &mut self.interactivity
    }
}

impl ParentElement for Div {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        #[cfg(feature = "stacker")]
        self.children
            .extend(elements.into_iter().map(StackSafe::new));
        #[cfg(not(feature = "stacker"))]
        self.children.extend(elements);
    }
}

impl Element for Div {
    type RequestLayoutState = DivFrameState;
    type PrepaintState = Option<Hitbox>;

    fn id(&self) -> Option<ElementId> {
        self.interactivity.element_id.clone()
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        self.interactivity.source_location()
    }

    fn a11y_role(&self) -> Option<accesskit::Role> {
        // Nodes with `GenericContainer` should never be reported to accesskit.
        // Equivalent to an HTML div with no role.
        self.interactivity
            .override_role
            .filter(|role| *role != accesskit::Role::GenericContainer)
    }

    fn write_a11y_info(&self, node: &mut accesskit::Node) {
        self.interactivity.write_a11y_info(node);
    }

    fn a11y_synthetic_children(
        &mut self,
        _prepaint: &mut Self::PrepaintState,
        builder: &mut crate::A11ySubtreeBuilder,
    ) {
        if let Some(f) = self.interactivity.a11y_synthetic_children.take() {
            f(builder);
        }
    }

    #[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
    fn request_layout(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut child_layout_ids = SmallVec::new();
        let image_cache = self
            .image_cache
            .as_mut()
            .map(|provider| provider.provide(window, cx));

        let layout_id = window.with_image_cache(image_cache, |window| {
            self.interactivity.request_layout(
                global_id,
                inspector_id,
                window,
                cx,
                |style, window, cx| {
                    window.with_text_style(style.text_style().cloned(), |window| {
                        child_layout_ids = self
                            .children
                            .iter_mut()
                            .map(|child| child.request_layout(window, cx))
                            .collect::<SmallVec<_>>();
                        window.request_layout(style, child_layout_ids.iter().copied(), cx)
                    })
                },
            )
        });

        (layout_id, DivFrameState { child_layout_ids })
    }

    #[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<Hitbox> {
        let image_cache = self
            .image_cache
            .as_mut()
            .map(|provider| provider.provide(window, cx));

        let has_prepaint_listener = self.prepaint_listener.is_some();
        let mut children_bounds = Vec::with_capacity(if has_prepaint_listener {
            request_layout.child_layout_ids.len()
        } else {
            0
        });

        let mut child_min = point(Pixels::MAX, Pixels::MAX);
        let mut child_max = Point::default();
        if let Some(anchor) = self.interactivity.scroll_anchor.as_ref() {
            let offset = window.element_offset();
            let ancestor_offset = offset - anchor.handle.offset();
            *anchor.last_origin.borrow_mut() = bounds.origin - window.pixel_snap_point(offset)
                + window.pixel_snap_point(ancestor_offset);
        }
        let content_size = if let Some(scroll_handle) =
            self.interactivity.tracked_scroll_handle.as_ref()
        {
            let mut state = scroll_handle.0.borrow_mut();
            let mut children = Vec::with_capacity(request_layout.child_layout_ids.len());
            for child_layout_id in &request_layout.child_layout_ids {
                let child_bounds = window.layout_bounds(*child_layout_id);
                child_min = child_min.min(&child_bounds.origin);
                child_max = child_max.max(&child_bounds.bottom_right());
                children.push(child_bounds);
            }
            if !matches!(&state.child_bounds, ChildBounds::Explicit(old) if *old == children) {
                // Moved along with the element, as when it is built
                // somewhere else, the children say the same of themselves
                // relative to it.
                let moved_by = bounds.origin - state.bounds.origin;
                if matches!(&state.child_bounds, ChildBounds::Explicit(old) if translated(old, &children, moved_by)) {
                    state.placement.bump();
                } else {
                    state.version.bump();
                }
            }
            state.child_bounds = ChildBounds::Explicit(children);
            drop(state);
            window.note_positioned_state(|| scroll_handle.0.clone());
            if request_layout.child_layout_ids.is_empty() {
                bounds.size
            } else {
                (child_max - child_min).into()
            }
        } else if request_layout.child_layout_ids.is_empty() {
            bounds.size
        } else {
            for child_layout_id in &request_layout.child_layout_ids {
                let child_bounds = window.layout_bounds(*child_layout_id);
                child_min = child_min.min(&child_bounds.origin);
                child_max = child_max.max(&child_bounds.bottom_right());

                if has_prepaint_listener {
                    children_bounds.push(child_bounds);
                }
            }
            (child_max - child_min).into()
        };

        let scroll_bounce = self.interactivity.scroll_bounce.clone();
        let scroll_max = self.interactivity.scroll_max.clone();
        self.interactivity.prepaint(
            global_id,
            inspector_id,
            bounds,
            content_size,
            window,
            cx,
            |style, mut scroll_offset, hitbox, window, cx| {
                if let Some(bounce) = scroll_bounce.as_ref() {
                    let maximum = scroll_max.as_ref().map_or(px(0.), |maximum| maximum.get().y);
                    scroll_offset.y += bounce.offset(scroll_offset.y, maximum, window, cx);
                }
                // skip children
                if style.display == Display::None {
                    return hitbox;
                }

                window.with_image_cache(image_cache, |window| {
                    window.with_element_offset(scroll_offset, |window| {
                        if let Some(order_fn) = &self.prepaint_order_fn {
                            let order = order_fn(window, cx);
                            for idx in order {
                                if let Some(child) = self.children.get_mut(idx) {
                                    child.prepaint(window, cx);
                                }
                            }
                        } else {
                            for child in &mut self.children {
                                child.prepaint(window, cx);
                            }
                        }
                    });

                    if let Some(listener) = self.prepaint_listener.as_ref() {
                        listener(children_bounds, window, cx);
                    }
                });

                hitbox
            },
        )
    }

    #[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        hitbox: &mut Option<Hitbox>,
        window: &mut Window,
        cx: &mut App,
    ) {
        let image_cache = self
            .image_cache
            .as_mut()
            .map(|provider| provider.provide(window, cx));

        window.with_image_cache(image_cache, |window| {
            self.interactivity.paint(
                global_id,
                inspector_id,
                bounds,
                hitbox.as_ref(),
                window,
                cx,
                |style, window, cx| {
                    // skip children
                    if style.display == Display::None {
                        return;
                    }

                    for child in &mut self.children {
                        child.paint(window, cx);
                    }
                },
            )
        });
    }
}

#[derive(Default)]
pub(crate) struct AriaProperties {
    pub(crate) author_id: Option<SharedString>,
    pub(crate) label: Option<SharedString>,
    pub(crate) description: Option<SharedString>,
    pub(crate) keyshortcuts: Option<SharedString>,
    pub(crate) selected: Option<bool>,
    pub(crate) disabled: bool,
    pub(crate) expanded: Option<bool>,
    pub(crate) toggled: Option<accesskit::Toggled>,
    pub(crate) numeric_value: Option<f64>,
    pub(crate) min_numeric_value: Option<f64>,
    pub(crate) max_numeric_value: Option<f64>,
    pub(crate) numeric_value_step: Option<f64>,
    pub(crate) value: Option<SharedString>,
    pub(crate) placeholder: Option<SharedString>,
    pub(crate) orientation: Option<accesskit::Orientation>,
    pub(crate) level: Option<usize>,
    pub(crate) position_in_set: Option<usize>,
    pub(crate) size_of_set: Option<usize>,
    pub(crate) row_index: Option<usize>,
    pub(crate) column_index: Option<usize>,
    pub(crate) row_count: Option<usize>,
    pub(crate) column_count: Option<usize>,
}

/// An element's accessibility properties, allocated once one of them is set.
///
/// Few elements set any, and an [`Interactivity`] moves with its element
/// through every call of its builder, so the properties' 300-odd bytes stay
/// out of it until they are needed. Reads see every property unset until
/// then.
#[derive(Default)]
pub(crate) struct SparseAria(Option<Box<AriaProperties>>);

static NO_ARIA_PROPERTIES: AriaProperties = AriaProperties {
    disabled: false,
    author_id: None,
    label: None,
    description: None,
    keyshortcuts: None,
    selected: None,
    expanded: None,
    toggled: None,
    numeric_value: None,
    min_numeric_value: None,
    max_numeric_value: None,
    numeric_value_step: None,
    value: None,
    placeholder: None,
    orientation: None,
    level: None,
    position_in_set: None,
    size_of_set: None,
    row_index: None,
    column_index: None,
    row_count: None,
    column_count: None,
};

impl Deref for SparseAria {
    type Target = AriaProperties;

    fn deref(&self) -> &AriaProperties {
        self.0.as_deref().unwrap_or(&NO_ARIA_PROPERTIES)
    }
}

impl DerefMut for SparseAria {
    fn deref_mut(&mut self) -> &mut AriaProperties {
        self.0.get_or_insert_with(Default::default)
    }
}

/// A list one pointer wide that allocates nothing while it is empty.
///
/// An [`Interactivity`] holds a score of listener lists, nearly all empty on
/// any one element, and moves with its element through every call of its
/// builder; as `Vec`s they were over 400 of its bytes, copied every time.
// A boxed `Vec` is one pointer where a `Vec` is three, which is the point;
// only a list that has something in it pays the second allocation.
#[allow(clippy::box_collection)]
pub(crate) struct SparseList<T>(Option<Box<Vec<T>>>);

impl<T> Default for SparseList<T> {
    fn default() -> Self {
        SparseList(None)
    }
}

impl<T: Clone> Clone for SparseList<T> {
    fn clone(&self) -> Self {
        SparseList(self.0.clone())
    }
}

impl<T> SparseList<T> {
    pub(crate) fn push(&mut self, item: T) {
        self.0.get_or_insert_with(Default::default).push(item);
    }

    /// Takes every item out, leaving the list empty.
    pub(crate) fn drain(&mut self, _: std::ops::RangeFull) -> std::vec::IntoIter<T> {
        mem::take(self).into_iter()
    }
}

impl<T> Deref for SparseList<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.0.as_deref().map_or(&[], Vec::as_slice)
    }
}

impl<T> IntoIterator for SparseList<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.map(|items| *items).unwrap_or_default().into_iter()
    }
}

impl<'a, T> IntoIterator for &'a SparseList<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// The interactivity struct. Powers all of the general-purpose
/// interactivity in the `Div` element.
#[derive(Default)]
pub struct Interactivity {
    /// The element ID of the element. In id is required to support a stateful subset of the interactivity such as on_click.
    pub element_id: Option<ElementId>,
    /// Whether the element was clicked. This will only be present after layout.
    pub active: Option<bool>,
    /// Whether the element was hovered. This will only be present after paint if an hitbox
    /// was created for the interactive element.
    pub hovered: Option<bool>,
    pub(crate) tooltip_id: Option<TooltipId>,
    pub(crate) content_size: Size<Pixels>,
    pub(crate) key_context: Option<KeyContext>,
    pub(crate) focusable: bool,
    pub(crate) tracked_focus_handle: Option<FocusHandle>,
    pub(crate) tracked_scroll_handle: Option<ScrollHandle>,
    pub(crate) scroll_anchor: Option<Box<ScrollAnchor>>,
    pub(crate) scroll_offset: Option<Rc<RefCell<Point<Pixels>>>>,
    pub(crate) scroll_bounce: Option<crate::scroll_bounce::ScrollBounce>,
    pub(crate) ongoing_scroll: Option<Rc<Cell<OngoingScroll>>>,
    pub(crate) scroll_max: Option<Rc<Cell<Point<Pixels>>>>,
    /// Kept out of `Style`: a tuning is per scroll container, and `Style` is rebuilt and
    /// refined for every element on every frame, so a 32-byte field there is paid app-wide.
    pub(crate) scroll_axis_lock: Option<ScrollAxisLock>,
    pub(crate) group: Option<SharedString>,
    /// The base style of the element, before any modifications are applied
    /// by focus, active, etc.
    pub base_style: StyleRefinement,
    pub(crate) focus_style: Option<Box<StyleRefinement>>,
    pub(crate) in_focus_style: Option<Box<StyleRefinement>>,
    pub(crate) focus_visible_style: Option<Box<StyleRefinement>>,
    pub(crate) hover_style: Option<Box<StyleRefinement>>,
    pub(crate) group_hover_style: Option<Box<GroupStyle>>,
    pub(crate) active_style: Option<Box<StyleRefinement>>,
    pub(crate) group_active_style: Option<Box<GroupStyle>>,
    pub(crate) drag_over_styles: SparseList<(
        TypeId,
        Box<dyn Fn(&dyn Any, &mut Window, &mut App) -> StyleRefinement>,
    )>,
    pub(crate) group_drag_over_styles: SparseList<(TypeId, GroupStyle)>,
    pub(crate) mouse_down_listeners: SparseList<MouseDownListener>,
    pub(crate) mouse_up_listeners: SparseList<MouseUpListener>,
    pub(crate) mouse_pressure_listeners: SparseList<MousePressureListener>,
    pub(crate) mouse_move_listeners: SparseList<MouseMoveListener>,
    pub(crate) mouse_exit_listeners: SparseList<MouseExitListener>,
    pub(crate) file_drop_exit_listeners: SparseList<FileDropExitListener>,
    pub(crate) scroll_listeners: SparseList<ScrollListener>,
    pub(crate) pinch_listeners: SparseList<PinchListener>,
    pub(crate) back_gesture_listeners: SparseList<BackGestureListener>,
    pub(crate) key_down_listeners: SparseList<KeyDownListener>,
    pub(crate) key_up_listeners: SparseList<KeyUpListener>,
    pub(crate) modifiers_changed_listeners: SparseList<ModifiersChangedListener>,
    pub(crate) action_listeners: SparseList<(TypeId, ActionListener)>,
    pub(crate) drop_listeners: SparseList<(TypeId, DropListener)>,
    pub(crate) can_drop_predicate: Option<CanDropPredicate>,
    pub(crate) click_listeners: SparseList<ClickListener>,
    pub(crate) aux_click_listeners: SparseList<ClickListener>,
    pub(crate) drag_listener: Option<Box<DragListener>>,
    pub(crate) hover_listener: Option<Box<dyn Fn(&bool, &mut Window, &mut App)>>,
    pub(crate) hover_listener_mode: HoverListenerMode,
    pub(crate) tooltip_builder: Option<Box<TooltipBuilder>>,
    pub(crate) tooltip_show_delay: Option<Duration>,
    pub(crate) window_control: Option<WindowControlArea>,
    pub(crate) hitbox_behavior: HitboxBehavior,
    pub(crate) tab_index: Option<isize>,
    pub(crate) tab_group: bool,
    pub(crate) tab_stop: bool,

    pub(crate) a11y_action_listeners:
        SparseList<(accesskit::Action, crate::window::a11y::A11yActionListener)>,
    pub(crate) a11y_synthetic_children: Option<Box<dyn FnOnce(&mut crate::A11ySubtreeBuilder)>>,
    pub(crate) report_active_descendant_focus: bool,
    pub(crate) override_role: Option<accesskit::Role>,
    pub(crate) aria: SparseAria,

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) source_location: Option<&'static core::panic::Location<'static>>,

    #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
    pub(crate) debug_selector: Option<String>,
}

impl Interactivity {
    /// Layout this element according to this interactivity state's configured styles
    pub fn request_layout(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
        f: impl FnOnce(Style, &mut Window, &mut App) -> LayoutId,
    ) -> LayoutId {
        #[cfg(any(feature = "inspector", debug_assertions))]
        window.with_inspector_state(
            _inspector_id,
            cx,
            |inspector_state: &mut Option<DivInspectorState>, _window| {
                if let Some(inspector_state) = inspector_state {
                    self.base_style = (*inspector_state.base_style).clone();
                } else {
                    *inspector_state = Some(DivInspectorState {
                        base_style: Box::new(self.base_style.clone()),
                        bounds: Default::default(),
                        content_size: Default::default(),
                    })
                }
            },
        );

        window.with_optional_element_state::<InteractiveElementState, _>(
            global_id,
            |element_state, window| {
                let mut element_state =
                    element_state.map(|element_state| element_state.unwrap_or_default());

                if let Some(element_state) = element_state.as_ref()
                    && cx.has_active_drag()
                {
                    if let Some(pending_mouse_down) = element_state.pending_mouse_down.as_ref() {
                        *pending_mouse_down.borrow_mut() = None;
                    }
                    if let Some(clicked_state) = element_state.clicked_state.as_ref() {
                        *clicked_state.borrow_mut() = ElementClickedState::default();
                    }
                }

                // Ensure we store a focus handle in our element state if we're focusable.
                // If there's an explicit focus handle we're tracking, use that. Otherwise
                // create a new handle and store it in the element state, which lives for as
                // as frames contain an element with this id.
                if self.focusable
                    && self.tracked_focus_handle.is_none()
                    && let Some(element_state) = element_state.as_mut()
                {
                    let mut handle = element_state
                        .focus_handle
                        .get_or_insert_with(|| cx.focus_handle())
                        .clone()
                        .tab_stop(self.tab_stop);

                    if let Some(index) = self.tab_index {
                        handle = handle.tab_index(index);
                    }

                    self.tracked_focus_handle = Some(handle);
                }

                if let Some(scroll_handle) = self.tracked_scroll_handle.as_ref() {
                    let scroll_handle_state = scroll_handle.0.borrow();
                    // What the handle is asked to do (scroll to an item, to the
                    // bottom) takes effect as this element prepaints, so the
                    // view drawing it depends on the handle.
                    crate::window::view_retention::dependencies::note_state_read(
                        &scroll_handle_state.requests,
                    );
                    self.scroll_bounce = Some(scroll_handle_state.scroll_bounce.clone());
                    self.scroll_offset = Some(scroll_handle_state.offset.clone());
                    self.ongoing_scroll = Some(scroll_handle_state.ongoing_scroll.clone());
                    self.scroll_max = Some(scroll_handle_state.max_offset.clone());
                } else if (self.base_style.overflow.x == Some(Overflow::Scroll)
                    || self.base_style.overflow.y == Some(Overflow::Scroll))
                    && let Some(element_state) = element_state.as_mut()
                {
                    self.scroll_bounce = Some(element_state.scroll_bounce.get_or_insert_with(Default::default).clone());
                    self.scroll_offset = Some(
                        element_state
                            .scroll_offset
                            .get_or_insert_with(Rc::default)
                            .clone(),
                    );
                    self.ongoing_scroll = Some(
                        element_state
                            .ongoing_scroll
                            .get_or_insert_with(Rc::default)
                            .clone(),
                    );
                    self.scroll_max = Some(
                        element_state
                            .scroll_max
                            .get_or_insert_with(Rc::default)
                            .clone(),
                    );
                }

                let style = self.compute_style_internal(None, element_state.as_mut(), window, cx);
                let layout_id = f(style, window, cx);
                (layout_id, element_state)
            },
        )
    }

    /// Commit the bounds of this element according to this interactivity state's configured styles.
    pub fn prepaint<R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        content_size: Size<Pixels>,
        window: &mut Window,
        cx: &mut App,
        f: impl FnOnce(&Style, Point<Pixels>, Option<Hitbox>, &mut Window, &mut App) -> R,
    ) -> R {
        self.content_size = content_size;

        #[cfg(any(feature = "inspector", debug_assertions))]
        window.with_inspector_state(
            _inspector_id,
            cx,
            |inspector_state: &mut Option<DivInspectorState>, _window| {
                if let Some(inspector_state) = inspector_state {
                    inspector_state.bounds = bounds;
                    inspector_state.content_size = content_size;
                }
            },
        );

        if let Some(focus_handle) = self.tracked_focus_handle.as_ref() {
            window.set_focus_handle(focus_handle, cx);

            if window.a11y.is_active() {
                if let Some(global_id) = global_id {
                    let node_id = global_id.accesskit_node_id();
                    window.a11y.set_focusable(node_id, focus_handle.id);
                    if focus_handle.is_focused(window) {
                        window.a11y.set_focus(node_id);
                    }
                } else if focus_handle.is_focused(window) {
                    // Focusable, but with no element id it can't have an
                    // accessibility node, so screen readers fall back to the
                    // whole window.
                    window
                        .a11y
                        .note_focus_without_node(focus_handle.id, "it has no element id");
                }
            }
        }

        if self.report_active_descendant_focus && window.a11y.is_active() {
            if let Some(global_id) = global_id {
                window
                    .a11y
                    .set_active_descendant(global_id.accesskit_node_id());
            }
        }
        window.with_optional_element_state::<InteractiveElementState, _>(
            global_id,
            |element_state, window| {
                let mut element_state =
                    element_state.map(|element_state| element_state.unwrap_or_default());
                let style = self.compute_style_internal(None, element_state.as_mut(), window, cx);

                if let Some(element_state) = element_state.as_mut() {
                    if let Some(clicked_state) = element_state.clicked_state.as_ref() {
                        let clicked_state = clicked_state.borrow();
                        self.active = Some(clicked_state.element);
                    }
                    if self.hover_style.is_some() || self.group_hover_style.is_some() {
                        element_state
                            .hover_state
                            .get_or_insert_with(Default::default);
                    }
                    if let Some(active_tooltip) = element_state.active_tooltip.as_ref() {
                        if self.tooltip_builder.is_some() {
                            self.tooltip_id = set_tooltip_on_window(active_tooltip, window);
                        } else {
                            // If there is no longer a tooltip builder, remove the active tooltip.
                            if let Some(long_press_tooltip_active) =
                                element_state.long_press_tooltip_active.as_ref()
                            {
                                long_press_tooltip_active.set(false);
                            }
                            element_state.active_tooltip.take();
                        }
                    }
                }

                // Opacity is applied while the element prepaints as well as
                // while it paints: a cached view nested inside compares the
                // opacity it inherits with the last frame's to decide whether
                // it can be reused.
                window.with_element_opacity(style.opacity, |window| {
                    window.with_text_style(style.text_style().cloned(), |window| {
                        style.with_overflow(bounds, window,
                            |window| {
                                let hitbox = if self.should_insert_hitbox(&style, window, cx) {
                                    Some(window.insert_hitbox(bounds, self.hitbox_behavior))
                                } else {
                                    None
                                };
                                // With view retention on, the group is also
                                // found while what is inside it prepaints,
                                // where a view nested inside compares the
                                // groups it resolved with the last frame's.
                                let prepaint_group = match (&self.group, &hitbox) {
                                    (Some(group), Some(hitbox)) if cx.view_retention() => {
                                        window
                                            .view_retention
                                            .prepaint_groups
                                            .push_group(group.clone(), hitbox.id);
                                        Some(group)
                                    }
                                    _ => None,
                                };

                                // Window prepaint checks whether the active
                                // tooltip is still hovered after this, so it
                                // needs the bounds from this frame rather than
                                // the ones from when the tooltip was scheduled.
                                if self.tooltip_builder.is_some()
                                    && let Some(hitbox) = hitbox.as_ref()
                                    && let Some(element_state) = element_state.as_mut()
                                {
                                    element_state
                                        .tooltip_source_bounds
                                        .get_or_insert_with(Default::default)
                                        .set(hitbox.bounds.intersect(&hitbox.content_mask.bounds));
                                }

                                let scroll_offset =
                                    self.clamp_scroll_position(bounds, &style, window, cx);
                                // Glass mode is applied as the element paints,
                                // and with view retention on also while it
                                // prepaints, for a view nested inside to
                                // compare with the last frame's.
                                let glass_content = window.glass_content;
                                if let Some(glass) = style.glass_content
                                    && cx.view_retention()
                                {
                                    window.glass_content = glass;
                                }
                                let result = f(&style, scroll_offset, hitbox, window, cx);
                                window.glass_content = glass_content;
                                if let Some(group) = prepaint_group {
                                    window.view_retention.prepaint_groups.pop_group(group);
                                }
                                (result, element_state)
                            },
                        )
                    })
                })
            },
        )
    }

    fn should_insert_hitbox(&self, style: &Style, window: &Window, cx: &App) -> bool {
        self.hitbox_behavior != HitboxBehavior::Normal
            || self.window_control.is_some()
            || style.mouse_cursor.is_some()
            || self.group.is_some()
            || self.scroll_offset.is_some()
            || self.tracked_focus_handle.is_some()
            || self.hover_style.is_some()
            || self.group_hover_style.is_some()
            || self.active_style.is_some()
            || self.group_active_style.is_some()
            || self.hover_listener.is_some()
            || !self.mouse_up_listeners.is_empty()
            || !self.mouse_pressure_listeners.is_empty()
            || !self.mouse_down_listeners.is_empty()
            || !self.mouse_move_listeners.is_empty()
            || !self.mouse_exit_listeners.is_empty()
            || !self.file_drop_exit_listeners.is_empty()
            || !self.click_listeners.is_empty()
            || !self.aux_click_listeners.is_empty()
            || !self.scroll_listeners.is_empty()
            || self.has_pinch_listeners()
            || !self.back_gesture_listeners.is_empty()
            || self.drag_listener.is_some()
            || !self.drop_listeners.is_empty()
            || !self.drag_over_styles.is_empty()
            || self.tooltip_builder.is_some()
            || window.is_inspector_picking(cx)
    }

    fn clamp_scroll_position(
        &self,
        bounds: Bounds<Pixels>,
        style: &Style,
        window: &mut Window,
        _cx: &mut App,
    ) -> Point<Pixels> {
        fn round_to_two_decimals(pixels: Pixels) -> Pixels {
            const ROUNDING_FACTOR: f32 = 100.0;
            (pixels * ROUNDING_FACTOR).round() / ROUNDING_FACTOR
        }

        if let Some(scroll_offset) = self.scroll_offset.as_ref() {
            let mut scroll_to_bottom = false;
            // Where the handle had the element in the last frame, which is
            // what tells a view that read it whether it moved or resized.
            let mut bounds_before = bounds;
            if let Some(scroll_handle) = self.tracked_scroll_handle.as_ref() {
                {
                    let mut scroll_handle_state = scroll_handle.0.borrow_mut();
                    scroll_handle_state.overflow = style.overflow;
                    // Scrolling to an item needs this frame's bounds and overflow.
                    // What the handle remembers is from the last frame, and is
                    // empty the first time the element is drawn.
                    bounds_before = mem::replace(&mut scroll_handle_state.bounds, bounds);
                    scroll_to_bottom = mem::take(&mut scroll_handle_state.scroll_to_bottom);
                }
                scroll_handle.scroll_to_active_item();
            }
            let tracked_scroll_handle = self
                .tracked_scroll_handle
                .as_ref()
                .map(|handle| handle.0.borrow_mut());

            let rem_size = window.rem_size();
            // Taffy lays the box out with the padding snapped to the device pixel
            // grid (`to_taffy`); recomputed unsnapped, e.g. py_1 at a fractional
            // rem size, it exceeds `bounds` and leaves the box scrollable by the
            // sub-pixel difference.
            let padding = style
                .padding
                .to_pixels(bounds.size.into(), rem_size)
                .map(|edge| window.pixel_snap(*edge));
            let padding_size = size(padding.left + padding.right, padding.top + padding.bottom);
            // The floating point values produced by Taffy and ours often vary
            // slightly after ~5 decimal places. This can lead to cases where after
            // subtracting these, the container becomes scrollable for less than
            // 0.00000x pixels. As we generally don't benefit from a precision that
            // high for the maximum scroll, we round the scroll max to 2 decimal
            // places here.
            let padded_content_size = self.content_size + padding_size;
            let scroll_max = Point::from(padded_content_size - bounds.size)
                .map(round_to_two_decimals)
                .max(&Default::default());
            // Clamp scroll offset in case scroll max is smaller now (e.g., if children
            // were removed or the bounds became larger).
            let mut scroll_offset = scroll_offset.borrow_mut();
            let offset_before = *scroll_offset;

            scroll_offset.x = scroll_offset.x.clamp(-scroll_max.x, px(0.));
            if scroll_to_bottom {
                scroll_offset.y = -scroll_max.y;
            } else {
                scroll_offset.y = scroll_offset.y.clamp(-scroll_max.y, px(0.));
            }

            // Publish the live bounds so the paint-time wheel listener can tell an event it
            // actually consumed from one that ran into the end of the content. Covers the
            // untracked case too, where there is no `ScrollHandle` to read from.
            let max_before = self.scroll_max.as_ref().map(|cell| cell.replace(scroll_max));

            if let Some(scroll_handle_state) = tracked_scroll_handle {
                // Views that read the handle are built again only when what
                // they read changed; see `ScrollHandleState::version`.
                let changed = bounds_before.size != bounds.size
                    || *scroll_offset != offset_before
                    || max_before != Some(scroll_max);
                let moved = bounds_before.origin != bounds.origin;
                scroll_handle_state.version.bump_if(changed);
                scroll_handle_state.placement.bump_if(moved);
            }

            *scroll_offset
        } else {
            Point::default()
        }
    }

    /// Paint this element according to this interactivity state's configured styles
    /// and bind the element's mouse and keyboard events.
    ///
    /// content_size is the size of the content of the element, which may be larger than the
    /// element's bounds if the element is scrollable.
    ///
    /// the final computed style will be passed to the provided function, along
    /// with the current scroll offset
    pub fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        hitbox: Option<&Hitbox>,
        window: &mut Window,
        cx: &mut App,
        f: impl FnOnce(&Style, &mut Window, &mut App),
    ) {
        self.hovered = hitbox.map(|hitbox| hitbox.is_hovered(window));
        window.with_optional_element_state::<InteractiveElementState, _>(
            global_id,
            |element_state, window| {
                let mut element_state =
                    element_state.map(|element_state| element_state.unwrap_or_default());

                let style = self.compute_style_internal(hitbox, element_state.as_mut(), window, cx);

                #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
                if let Some(debug_selector) = &self.debug_selector {
                    window
                        .next_frame
                        .record_debug_bounds(debug_selector.clone(), bounds);
                }

                if style.visibility == Visibility::Hidden {
                    return ((), element_state);
                }

                let mut tab_group = None;
                if self.tab_group {
                    tab_group = self.tab_index;
                }

                window.with_element_opacity(style.opacity, |window| {
                    style.paint(bounds, window, cx, |window: &mut Window, cx: &mut App| {
                        window.with_text_style(style.text_style().cloned(), |window| {
                            style.with_overflow(bounds, window,
                                |window| {
                                    let focus_handle = self.tracked_focus_handle.clone();
                                    let paint = |window: &mut Window| {
                                        if let Some(hitbox) = hitbox {
                                            #[cfg(debug_assertions)]
                                            self.paint_debug_info(
                                                global_id, hitbox, &style, window, cx,
                                            );

                                            if cx.has_active_drag() {
                                                if let Some(mouse_cursor) =
                                                    cx.active_drag_cursor_style()
                                                {
                                                    window.set_window_cursor_style(mouse_cursor);
                                                }
                                            } else {
                                                if let Some(mouse_cursor) = style.mouse_cursor {
                                                    window.set_cursor_style(mouse_cursor, hitbox);
                                                }
                                            }

                                            if let Some(group) = self.group.clone() {
                                                GroupHitboxes::push(group, hitbox.id, window);
                                            }

                                            if let Some(area) = self.window_control {
                                                window
                                                    .insert_window_control_hitbox(area, hitbox.id);
                                            }

                                            // Registered ahead of the user's own listeners so
                                            // that bubble dispatch (reverse registration order)
                                            // gives `on_scroll_wheel` first refusal: a handler
                                            // that stops propagation now prevents the scroll
                                            // instead of merely observing one that already
                                            // happened, and `propagate_scroll_at_bounds_only`
                                            // cannot swallow the element's own handlers.
                                            self.paint_scroll_listener(hitbox, &style, window, cx);
                                            self.paint_mouse_listeners(
                                                hitbox,
                                                element_state.as_mut(),
                                                window,
                                                cx,
                                            );
                                        }

                                        self.paint_keyboard_listeners(window, cx);

                                        if window.a11y.is_active() {
                                            if let Some(global_id) = global_id {
                                                if !self.a11y_action_listeners.is_empty() {
                                                    let node_id = global_id.accesskit_node_id();
                                                    for (action, listener) in
                                                        self.a11y_action_listeners.drain(..)
                                                    {
                                                        window.on_a11y_action(
                                                            node_id, action, listener,
                                                        );
                                                    }
                                                }
                                            }
                                        }

                                        // Paint children. In glass mode mark them as glass
                                        // content so their fills preserve the backdrop alpha
                                        // (rounded edges don't punch through the glass).
                                        // `Some` overrides the inherited state (`Some(false)`
                                        // turns glass back off for an opaque subtree); `None`
                                        // inherits whatever the ancestors established.
                                        let prev_glass_content = window.glass_content;
                                        if let Some(glass_content) = style.glass_content {
                                            window.glass_content = glass_content;
                                        }
                                        f(&style, window, cx);
                                        window.glass_content = prev_glass_content;

                                        if let Some(_hitbox) = hitbox {
                                            #[cfg(any(feature = "inspector", debug_assertions))]
                                            window.insert_inspector_hitbox(
                                                _hitbox.id,
                                                _inspector_id,
                                                cx,
                                            );

                                            if let Some(group) = self.group.as_ref() {
                                                GroupHitboxes::pop(group, window);
                                            }
                                        }
                                    };
                                    window.with_element_tab_group(tab_group, focus_handle, paint)
                                },
                            );
                        });
                    });
                });

                ((), element_state)
            },
        );
    }

    #[cfg(debug_assertions)]
    fn paint_debug_info(
        &self,
        global_id: Option<&GlobalElementId>,
        hitbox: &Hitbox,
        style: &Style,
        window: &mut Window,
        cx: &mut App,
    ) {
        use crate::{BorderStyle, TextAlign};

        if let Some(global_id) = global_id
            && (style.debug || style.debug_below || cx.has_global::<crate::DebugBelow>())
            && hitbox.is_hovered(window)
        {
            const FONT_SIZE: crate::Pixels = crate::Pixels(10.);
            let element_id = format!("{global_id:?}");
            let str_len = element_id.len();

            let render_debug_text = |window: &mut Window| {
                if let Some(text) = window
                    .text_system()
                    .shape_text(
                        element_id.into(),
                        FONT_SIZE,
                        &[window.text_style().to_run(str_len)],
                        None,
                        None,
                    )
                    .ok()
                    .and_then(|mut text| text.pop())
                {
                    text.paint(hitbox.origin, FONT_SIZE, TextAlign::Left, None, window, cx)
                        .ok();

                    let text_bounds = crate::Bounds {
                        origin: hitbox.origin,
                        size: text.size(FONT_SIZE),
                    };
                    if let Some(source_location) = self.source_location
                        && text_bounds.contains(&window.mouse_position())
                        && window.modifiers().secondary(cx)
                    {
                        let secondary_held = window.modifiers().secondary(cx);
                        window.on_key_event({
                            move |e: &crate::ModifiersChangedEvent, _phase, window, cx| {
                                if e.modifiers.secondary(cx) != secondary_held
                                    && text_bounds.contains(&window.mouse_position())
                                {
                                    window.refresh();
                                }
                            }
                        });

                        let was_hovered = hitbox.is_hovered(window);
                        let current_view = window.current_view();
                        window.on_mouse_event({
                            let hitbox = hitbox.clone();
                            move |_: &MouseMoveEvent, phase, window, cx| {
                                if phase == DispatchPhase::Capture {
                                    let hovered = hitbox.is_hovered(window);
                                    if hovered != was_hovered {
                                        cx.notify(current_view)
                                    }
                                }
                            }
                        });

                        window.on_mouse_event({
                            let hitbox = hitbox.clone();
                            move |e: &crate::MouseDownEvent, phase, window, cx| {
                                if text_bounds.contains(&e.position)
                                    && phase.capture()
                                    && hitbox.is_hovered(window)
                                {
                                    cx.stop_propagation();
                                    let Ok(dir) = std::env::current_dir() else {
                                        return;
                                    };

                                    eprintln!(
                                        "This element was created at:\n{}:{}:{}",
                                        dir.join(source_location.file()).to_string_lossy(),
                                        source_location.line(),
                                        source_location.column()
                                    );
                                }
                            }
                        });
                        window.paint_quad(crate::outline(
                            crate::Bounds {
                                origin: hitbox.origin
                                    + crate::point(crate::px(0.), FONT_SIZE - px(2.)),
                                size: crate::Size {
                                    width: text_bounds.size.width,
                                    height: crate::px(1.),
                                },
                            },
                            crate::red(),
                            BorderStyle::default(),
                        ))
                    }
                }
            };

            window.with_text_style(
                Some(crate::TextStyleRefinement {
                    color: Some(crate::red()),
                    line_height: Some(FONT_SIZE.into()),
                    background_color: Some(crate::white()),
                    ..Default::default()
                }),
                render_debug_text,
            )
        }
    }

    fn paint_mouse_listeners(
        &mut self,
        hitbox: &Hitbox,
        element_state: Option<&mut InteractiveElementState>,
        window: &mut Window,
        cx: &mut App,
    ) {
        let is_focused = self
            .tracked_focus_handle
            .as_ref()
            .map(|handle| handle.is_focused(window))
            .unwrap_or(false);

        // If this element can be focused, register a mouse down listener
        // that will automatically transfer focus when hitting the element.
        // This behavior can be suppressed by using `cx.prevent_default()`.
        if let Some(focus_handle) = self.tracked_focus_handle.clone() {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |_: &MouseDownEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble
                    && hitbox.is_hovered(window)
                    && !window.default_prevented()
                {
                    window.focus(&focus_handle, cx);
                    // If there is a parent that is also focusable, prevent it
                    // from transferring focus because we already did so.
                    window.prevent_default();
                }
            });
        }

        for listener in self.mouse_down_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &MouseDownEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        for listener in self.mouse_up_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        for listener in self.mouse_pressure_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &MousePressureEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        for listener in self.mouse_move_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        for listener in self.mouse_exit_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &MouseExitEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        for listener in self.file_drop_exit_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &FileDropEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        for listener in self.scroll_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &ScrollEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        for listener in self.pinch_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &PinchEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        for listener in self.back_gesture_listeners.drain(..) {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &BackGestureEvent, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx);
            })
        }

        if self.hover_style.is_some()
            || self.base_style.mouse_cursor.is_some()
            || cx.has_active_drag() && !self.drag_over_styles.is_empty()
        {
            let hover_state = self.hover_style.as_ref().and_then(|_| {
                element_state
                    .as_ref()
                    .and_then(|state| state.hover_state.as_ref())
                    .cloned()
            });
            let current_view = window.current_view();
            // The window's hit test is recomputed against this frame's
            // hitboxes just before paint, so this snapshot is the hover state
            // of the frame the listener belongs to. Comparing against it
            // detects transitions without persistent element state, so hover
            // styling re-renders on transitions (and only on transitions)
            // even for elements without an id. Several mouse moves can
            // dispatch against the same frame, so update the snapshot after
            // each transition rather than comparing every event against the
            // state at paint time.
            let was_hovered = hitbox.is_hovered(window);

            window.on_hover_transition(HoverListener {
                hitbox: hitbox.id,
                was_hovered,
                hover_state,
                group: false,
                view: current_view,
            });
        }

        if let Some(group_hover) = self.group_hover_style.as_ref() {
            if let Some(group_hitbox_id) = GroupHitboxes::get(&group_hover.group, window) {
                let hover_state = element_state
                    .as_ref()
                    .and_then(|element| element.hover_state.as_ref())
                    .cloned();
                let current_view = window.current_view();
                // Paint-time snapshot, updated per observed transition; see
                // the element-hover listener above.
                let was_group_hovered = group_hitbox_id.is_hovered(window);

                window.on_hover_transition(HoverListener {
                    hitbox: group_hitbox_id,
                    was_hovered: was_group_hovered,
                    hover_state,
                    group: true,
                    view: current_view,
                });
            }
        }

        let drag_cursor_style = self.base_style.mouse_cursor;

        let mut drag_listener = mem::take(&mut self.drag_listener);
        let drop_listeners = mem::take(&mut self.drop_listeners);
        let click_listeners = mem::take(&mut self.click_listeners);
        let aux_click_listeners = mem::take(&mut self.aux_click_listeners);
        let can_drop_predicate = mem::take(&mut self.can_drop_predicate);

        if !drop_listeners.is_empty() {
            let hitbox = hitbox.clone();
            window.on_mouse_event({
                move |_: &MouseUpEvent, phase, window, cx| {
                    if phase != DispatchPhase::Bubble || !hitbox.is_hovered(window) {
                        return;
                    }
                    let Some(value) = cx.active_drag_value() else {
                        return;
                    };
                    let drag_state_type = value.as_ref().type_id();
                    for (drop_state_type, listener) in &drop_listeners {
                        if *drop_state_type != drag_state_type {
                            continue;
                        }
                        cx.dispatch_drag_drop(|value, cx| {
                            if let Some(predicate) = &can_drop_predicate
                                && !predicate(value, window, cx)
                            {
                                return;
                            }
                            listener(value, window, cx);
                            window.refresh();
                            cx.stop_propagation();
                        })
                        .expect("checked for an active drag of this type above");
                    }
                }
            });
        }

        if let Some(element_state) = element_state {
            if !click_listeners.is_empty()
                || !aux_click_listeners.is_empty()
                || drag_listener.is_some()
            {
                let pending_mouse_down = element_state
                    .pending_mouse_down
                    .get_or_insert_with(Default::default)
                    .clone();

                let pending_keyboard_down = element_state
                    .pending_keyboard_down
                    .get_or_insert_with(Default::default)
                    .clone();

                let clicked_state = element_state
                    .clicked_state
                    .get_or_insert_with(Default::default)
                    .clone();

                window.on_mouse_event({
                    let pending_mouse_down = pending_mouse_down.clone();
                    let hitbox = hitbox.clone();
                    let has_aux_click_listeners = !aux_click_listeners.is_empty();
                    move |event: &MouseDownEvent, phase, window, _cx| {
                        if phase == DispatchPhase::Bubble
                            && (event.button == MouseButton::Left || has_aux_click_listeners)
                            && hitbox.is_hovered(window)
                        {
                            *pending_mouse_down.borrow_mut() = Some(event.clone());
                            window.refresh();
                        }
                    }
                });

                window.on_mouse_event({
                    let pending_mouse_down = pending_mouse_down.clone();
                    let hitbox = hitbox.clone();
                    move |event: &MouseMoveEvent, phase, window, cx| {
                        if phase == DispatchPhase::Capture {
                            return;
                        }

                        let mut pending_mouse_down = pending_mouse_down.borrow_mut();
                        if let Some(mouse_down) = pending_mouse_down.clone()
                            && !cx.has_active_drag()
                            && (event.position - mouse_down.position).magnitude() > DRAG_THRESHOLD
                            && let Some(listener) = drag_listener.take()
                            && mouse_down.button == MouseButton::Left
                        {
                            *clicked_state.borrow_mut() = ElementClickedState::default();
                            let cursor_offset = event.position - hitbox.origin;
                            let drag = (listener.render)(
                                listener.value.as_ref(),
                                cursor_offset,
                                window,
                                cx,
                            );
                            let external_payload_source =
                                listener.external_payload.map(|external_payload| {
                                    let value = listener.value.clone();
                                    Box::new(move |window: &mut Window, cx: &mut App| {
                                        external_payload(value.as_ref(), window, cx)
                                    })
                                        as ExternalDragPayloadSource
                                });
                            cx.start_local_drag(AnyDrag {
                                view: drag,
                                value: listener.value,
                                cursor_offset,
                                cursor_style: drag_cursor_style,
                                external_payload_source,
                            });
                            pending_mouse_down.take();
                            window.refresh();
                            cx.stop_propagation();
                        }
                    }
                });

                if is_focused {
                    // Record the focus generation at which an enter/space key
                    // down event happened on this element. The next key up
                    // event will be mapped to a click event if both of the
                    // following are true:
                    // - no other key events happen in between
                    // - the focus generation is the same (implying focus did not move)
                    //
                    // This design avoids an ABA problem that happens if you
                    // store the focus handle that registered the keypress.
                    window.on_key_event({
                        let pending_keyboard_down = pending_keyboard_down.clone();
                        move |event: &KeyDownEvent, phase, window, _cx| {
                            if phase.bubble() && !window.default_prevented() {
                                let stroke = &event.keystroke;
                                let is_activation_key = (stroke.key.eq("enter")
                                    || stroke.key.eq("space"))
                                    && !stroke.modifiers.modified();
                                *pending_keyboard_down.borrow_mut() =
                                    is_activation_key.then_some(window.focus_generation);
                            }
                        }
                    });

                    // Press enter, space to trigger click, when the element is focused.
                    window.on_key_event({
                        let click_listeners = click_listeners.clone();
                        let hitbox = hitbox.clone();
                        move |event: &KeyUpEvent, phase, window, cx| {
                            if phase.bubble() && !window.default_prevented() {
                                let stroke = &event.keystroke;
                                let keyboard_button = if stroke.key.eq("enter") {
                                    Some(KeyboardButton::Enter)
                                } else if stroke.key.eq("space") {
                                    Some(KeyboardButton::Space)
                                } else {
                                    None
                                };

                                if let Some(button) = keyboard_button
                                    && !stroke.modifiers.modified()
                                {
                                    let pending =
                                        std::mem::take(&mut *pending_keyboard_down.borrow_mut());
                                    if pending != Some(window.focus_generation) {
                                        return;
                                    }

                                    let click_event = ClickEvent::Keyboard(KeyboardClickEvent {
                                        button,
                                        bounds: hitbox.bounds,
                                    });

                                    for listener in &click_listeners {
                                        listener(&click_event, window, cx);
                                    }
                                } else {
                                    // Releasing any other key mid-press means
                                    // this isn't a clean activation, so cancel
                                    // the pending keydown.
                                    *pending_keyboard_down.borrow_mut() = None;
                                }
                            }
                        }
                    });
                }

                window.on_mouse_event({
                    let mut captured_mouse_down = None;
                    let hitbox = hitbox.clone();
                    move |event: &MouseUpEvent, phase, window, cx| match phase {
                        // Clear the pending mouse down during the capture phase,
                        // so that it happens even if another event handler stops
                        // propagation.
                        DispatchPhase::Capture => {
                            let mut pending_mouse_down = pending_mouse_down.borrow_mut();
                            if pending_mouse_down.is_some() && hitbox.is_hovered(window) {
                                captured_mouse_down = pending_mouse_down.take();
                                window.refresh();
                            } else if pending_mouse_down.is_some() {
                                // Clear the pending mouse down event (without firing click handlers)
                                // if the hitbox is not being hovered.
                                // This avoids dragging elements that changed their position
                                // immediately after being clicked.
                                // See https://github.com/zed-industries/zed/issues/24600 for more details
                                pending_mouse_down.take();
                                window.refresh();
                            }
                        }
                        // Fire click handlers during the bubble phase.
                        DispatchPhase::Bubble => {
                            if let Some(mouse_down) = captured_mouse_down.take() {
                                let btn = mouse_down.button;

                                let mouse_click = ClickEvent::Mouse(MouseClickEvent {
                                    down: mouse_down,
                                    up: event.clone(),
                                });

                                match btn {
                                    MouseButton::Left => {
                                        for listener in &click_listeners {
                                            listener(&mouse_click, window, cx);
                                        }
                                    }
                                    _ => {
                                        for listener in &aux_click_listeners {
                                            listener(&mouse_click, window, cx);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }

            if let Some(hover_listener) = self.hover_listener.take() {
                let was_hovered = element_state
                    .hover_listener_state
                    .get_or_insert_with(Default::default)
                    .clone();
                let has_mouse_down = element_state
                    .pending_mouse_down
                    .get_or_insert_with(Default::default)
                    .clone();
                let hover_listener = Rc::new(hover_listener);
                let hover_listener_state = was_hovered.clone();
                let update_hover = move |is_hovered: bool, window: &mut Window, cx: &mut App| {
                    let mut was_hovered = hover_listener_state.borrow_mut();
                    if is_hovered != *was_hovered {
                        *was_hovered = is_hovered;
                        drop(was_hovered);
                        hover_listener(&is_hovered, window, cx);
                    }
                };
                let hover_listener_mode = self.hover_listener_mode;

                if has_mouse_down.borrow().is_none() {
                    let is_hovered =
                        !cx.has_active_drag() && hover_listener_mode.is_hovered(hitbox, window);
                    if is_hovered != *was_hovered.borrow() {
                        let update_hover = update_hover.clone();
                        window.defer(cx, move |window, cx| {
                            update_hover(is_hovered, window, cx);
                        });
                    }
                }

                window.on_mouse_event({
                    let update_hover = update_hover.clone();
                    let hitbox = hitbox.clone();
                    move |_: &MouseMoveEvent, phase, window, cx| {
                        if phase == DispatchPhase::Bubble {
                            let is_hovered = has_mouse_down.borrow().is_none()
                                && !cx.has_active_drag()
                                && hover_listener_mode.is_hovered(&hitbox, window);
                            update_hover(is_hovered, window, cx);
                        }
                    }
                });

                // The pointer can leave the window without a final MouseMove, so also
                // clear hover on MouseExited.
                window.on_mouse_event(move |_: &MouseExitEvent, phase, window, cx| {
                    if phase == DispatchPhase::Bubble {
                        update_hover(false, window, cx);
                    }
                });
            }

            if let Some(tooltip_builder) = self.tooltip_builder.take() {
                let active_tooltip = element_state
                    .active_tooltip
                    .get_or_insert_with(Default::default)
                    .clone();
                let pending_mouse_down = element_state
                    .pending_mouse_down
                    .get_or_insert_with(Default::default)
                    .clone();
                let long_press_tooltip_active = element_state
                    .long_press_tooltip_active
                    .get_or_insert_with(Default::default)
                    .clone();

                let tooltip_is_hoverable = tooltip_builder.hoverable;
                let build_tooltip = Rc::new(move |window: &mut Window, cx: &mut App| {
                    Some(((tooltip_builder.build)(window, cx), tooltip_is_hoverable))
                });
                // Use bounds instead of testing hitbox since this is called during prepaint. They
                // are updated every prepaint, so the check follows the element when it moves.
                let check_is_hovered_during_prepaint = Rc::new({
                    let pending_mouse_down = pending_mouse_down.clone();
                    let source_bounds = element_state.tooltip_source_bounds.clone();
                    move |window: &Window| {
                        !window.last_input_was_keyboard()
                            && pending_mouse_down.borrow().is_none()
                            && source_bounds.as_ref().is_some_and(|bounds| {
                                bounds.get().contains(&window.mouse_position())
                            })
                    }
                });
                let check_is_hovered = Rc::new({
                    let hitbox = hitbox.clone();
                    move |window: &Window| {
                        pending_mouse_down.borrow().is_none() && hitbox.is_hovered(window)
                    }
                });
                register_tooltip_mouse_handlers(
                    &active_tooltip,
                    self.tooltip_id,
                    build_tooltip,
                    check_is_hovered,
                    check_is_hovered_during_prepaint,
                    long_press_tooltip_active,
                    self.tooltip_show_delay,
                    window,
                );
            }

            // We unconditionally bind both the mouse up and mouse down active state handlers
            // Because we might not get a chance to render a frame before the mouse up event arrives.
            let active_state = element_state
                .clicked_state
                .get_or_insert_with(Default::default)
                .clone();

            let active_group_hitbox = self
                .group_active_style
                .as_ref()
                .and_then(|group_active| GroupHitboxes::get(&group_active.group, window));
            window.on_press_transition(ActiveListener {
                clicked_state: active_state,
                hitbox: hitbox.id,
                group_hitbox: active_group_hitbox,
            });
        }
    }

    fn paint_keyboard_listeners(&mut self, window: &mut Window, _cx: &mut App) {
        let key_down_listeners = mem::take(&mut self.key_down_listeners);
        let key_up_listeners = mem::take(&mut self.key_up_listeners);
        let modifiers_changed_listeners = mem::take(&mut self.modifiers_changed_listeners);
        let action_listeners = mem::take(&mut self.action_listeners);
        if let Some(context) = self.key_context.clone() {
            window.set_key_context(context);
        }

        for listener in key_down_listeners {
            window.on_key_event(move |event: &KeyDownEvent, phase, window, cx| {
                listener(event, phase, window, cx);
            })
        }

        for listener in key_up_listeners {
            window.on_key_event(move |event: &KeyUpEvent, phase, window, cx| {
                listener(event, phase, window, cx);
            })
        }

        for listener in modifiers_changed_listeners {
            window.on_modifiers_changed(move |event: &ModifiersChangedEvent, window, cx| {
                listener(event, window, cx);
            })
        }

        for (action_type, listener) in action_listeners {
            window.on_action(action_type, listener)
        }
    }

    fn paint_scroll_listener(
        &self,
        hitbox: &Hitbox,
        style: &Style,
        window: &mut Window,
        _cx: &mut App,
    ) {
        if let Some(scroll_offset) = self.scroll_offset.clone() {
            let scroll_bounce = self.scroll_bounce.clone();
            let extent = hitbox.bounds.size.height;
            let ongoing_scroll = self.ongoing_scroll.clone();
            let scroll_max = self.scroll_max.clone();
            let overflow = style.overflow;
            let allow_concurrent_scroll = style.allow_concurrent_scroll;
            let restrict_scroll_to_axis = style.restrict_scroll_to_axis;
            let scroll_axis_lock = self.scroll_axis_lock.unwrap_or(ScrollAxisLock::BALANCED);
            let propagate_scroll_at_bounds_only = style.propagate_scroll_at_bounds_only;
            let line_height = window.line_height();
            let hitbox = hitbox.clone();
            let current_view = window.current_view();
            let scroll_versions = self.tracked_scroll_handle.as_ref().map(|handle| {
                let state = handle.0.borrow();
                (state.version.clone(), state.requests.clone())
            });
            window.on_mouse_event(move |event: &ScrollEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble && hitbox.should_handle_scroll(window) {
                    let mut scroll_offset = scroll_offset.borrow_mut();
                    let old_scroll_offset = *scroll_offset;
                    let mut delta = event.delta.pixel_delta(line_height);

                    let mut locked_axis = None;
                    if restrict_scroll_to_axis
                        && event.delta.precise()
                        && let Some(ongoing_scroll) = &ongoing_scroll
                    {
                        let mut gesture = ongoing_scroll.get();
                        if event.modifiers.shift && overflow.x == Overflow::Scroll {
                            // Shift names the axis outright. Platforms only remap the axes for
                            // line-based wheels, so a Shift-modified trackpad swipe arrives with
                            // its magnitude still on whichever axis the fingers moved along.
                            let magnitude = if delta.x.abs() > delta.y.abs() {
                                delta.x
                            } else {
                                delta.y
                            };
                            delta = point(magnitude, Pixels::ZERO);
                            gesture.lock_to(Axis::Horizontal, event.touch_phase);
                        } else {
                            gesture.filter(&scroll_axis_lock, &mut delta, event.touch_phase);
                        }
                        locked_axis = gesture.axis();
                        ongoing_scroll.set(gesture);
                    }

                    // A container that scrolls one way takes the *other* axis's delta as a
                    // fallback, which is the only way a wheel with no horizontal notch can
                    // drive a horizontal strip. It is wrong for a trackpad: both axes are
                    // already there, so remapping turns a sideways swipe into vertical travel
                    // on every frame the platform happens to report an exact zero on the minor
                    // axis. Restricting to the gesture's axis opts out of it entirely.
                    let cross_axis_wheel_fallback =
                        !restrict_scroll_to_axis && !event.delta.precise();
                    let mut delta_x = match overflow.x {
                        Overflow::Scroll if !delta.x.is_zero() => delta.x,
                        Overflow::Scroll
                            if cross_axis_wheel_fallback && overflow.y != Overflow::Scroll =>
                        {
                            delta.y
                        }
                        _ => Pixels::ZERO,
                    };
                    let mut delta_y = match overflow.y {
                        Overflow::Scroll if !delta.y.is_zero() => delta.y,
                        Overflow::Scroll
                            if cross_axis_wheel_fallback && overflow.x != Overflow::Scroll =>
                        {
                            delta.x
                        }
                        _ => Pixels::ZERO,
                    };
                    if !allow_concurrent_scroll && !delta_x.is_zero() && !delta_y.is_zero() {
                        if delta_x.abs() > delta_y.abs() {
                            delta_y = Pixels::ZERO;
                        } else {
                            delta_x = Pixels::ZERO;
                        }
                    }
                    // Clamp here rather than leaving it to the next prepaint: whether the offset
                    // actually changed is the signal for `propagate_scroll_at_bounds_only`, and
                    // an unclamped offset reports movement even at the end of the content.
                    if let Some(scroll_max) = scroll_max.as_ref().map(|scroll_max| scroll_max.get())
                    {
                        scroll_offset.x =
                            (scroll_offset.x + delta_x).clamp(-scroll_max.x, Pixels::ZERO);
                        scroll_offset.y =
                            (scroll_offset.y + delta_y).clamp(-scroll_max.y, Pixels::ZERO);
                    } else {
                        scroll_offset.x += delta_x;
                        scroll_offset.y += delta_y;
                    }

                    if let Some(bounce) = scroll_bounce.as_ref()
                        && let Some(maximum) = scroll_max.as_ref().map(|maximum| maximum.get())
                        && maximum.y > px(0.)
                        && (delta_y != px(0.) || matches!(event.touch_phase, TouchPhase::Ended | TouchPhase::Cancelled))
                    {
                        let excess = delta_y - (scroll_offset.y - old_scroll_offset.y);
                        window.queue_scroll_bounce(bounce, excess, extent, event, current_view, cx);
                    }

                    let moved = *scroll_offset != old_scroll_offset;
                    if moved {
                        match &scroll_versions {
                            // The view drawing the element depends on the
                            // handle's requests, and views reading the
                            // handle on its version: they are built without
                            // the view being notified.
                            Some((version, requests)) => {
                                version.bump();
                                requests.bump();
                                window.show_state_change(true, current_view, cx);
                            }
                            None => cx.notify(current_view),
                        }
                    }
                    if propagate_scroll_at_bounds_only {
                        // A gesture locked to the horizontal axis stays with a horizontal
                        // scroller for its whole duration, even once the content runs out.
                        // The asymmetry with the vertical axis is deliberate: vertical is the
                        // ambient axis of almost every layout, so a vertical gesture that
                        // exhausts a nested list should carry on in the document behind it,
                        // which is what every platform does. Horizontal has no such ambient
                        // meaning — chaining a sideways flick that reached the end of a long
                        // line hands it to an ancestor that only scrolls vertically, and the
                        // document jumps mid-swipe. Pushing hard enough on the other axis is
                        // what releases the gesture: the filter unlocks, and the event chains.
                        let owns_gesture =
                            locked_axis == Some(Axis::Horizontal) && overflow.x == Overflow::Scroll;
                        if moved || owns_gesture {
                            cx.stop_propagation();
                        }
                    }
                }
            });
        }
    }

    /// Compute the visual style for this element, based on the current bounds and the element's state.
    pub fn compute_style(
        &self,
        global_id: Option<&GlobalElementId>,
        hitbox: Option<&Hitbox>,
        window: &mut Window,
        cx: &mut App,
    ) -> Style {
        window.with_optional_element_state(global_id, |element_state, window| {
            let mut element_state =
                element_state.map(|element_state| element_state.unwrap_or_default());
            let style = self.compute_style_internal(hitbox, element_state.as_mut(), window, cx);
            (style, element_state)
        })
    }

    /// Called from internal methods that have already called with_element_state.
    fn compute_style_internal(
        &self,
        hitbox: Option<&Hitbox>,
        element_state: Option<&mut InteractiveElementState>,
        window: &mut Window,
        cx: &mut App,
    ) -> Style {
        let mut style = Style::default();
        style.refine(&self.base_style);

        if let Some(focus_handle) = self.tracked_focus_handle.as_ref() {
            if let Some(in_focus_style) = self.in_focus_style.as_ref()
                && focus_handle.within_focused(window, cx)
            {
                style.refine(in_focus_style);
            }

            if let Some(focus_style) = self.focus_style.as_ref()
                && focus_handle.is_focused(window)
            {
                style.refine(focus_style);
            }

            if let Some(focus_visible_style) = self.focus_visible_style.as_ref()
                && focus_handle.is_focused(window)
                && window.last_input_was_keyboard()
            {
                style.refine(focus_visible_style);
            }
        }

        if !cx.has_active_drag() {
            if let Some(group_hover) = self.group_hover_style.as_ref() {
                let is_group_hovered =
                    if let Some(group_hitbox_id) = GroupHitboxes::get(&group_hover.group, window) {
                        !window.last_input_was_touch() && group_hitbox_id.is_hovered(window)
                    } else if let Some(element_state) = element_state.as_ref() {
                        !window.last_input_was_touch()
                            && element_state
                                .hover_state
                                .as_ref()
                                .map(|state| state.borrow().group)
                                .unwrap_or(false)
                    } else {
                        false
                    };

                if is_group_hovered {
                    style.refine(&group_hover.style);
                }
            }

            if let Some(hover_style) = self.hover_style.as_ref() {
                let is_hovered = if let Some(hitbox) = hitbox {
                    !window.last_input_was_touch() && hitbox.is_hovered(window)
                } else if let Some(element_state) = element_state.as_ref() {
                    !window.last_input_was_touch()
                        && element_state
                            .hover_state
                            .as_ref()
                            .map(|state| state.borrow().element)
                            .unwrap_or(false)
                } else {
                    false
                };

                if is_hovered {
                    style.refine(hover_style);
                }
            }
        }

        if let Some(hitbox) = hitbox
            && let Some(cursor_style) = cx.style_drag_over(|value, cx| {
                if let Some(predicate) = &self.can_drop_predicate
                    && !predicate(value, window, cx)
                {
                    return;
                }
                for (state_type, group_drag_style) in &self.group_drag_over_styles {
                    if let Some(group_hitbox_id) = GroupHitboxes::get(&group_drag_style.group, window)
                        && *state_type == value.type_id()
                        && group_hitbox_id.is_hovered(window)
                    {
                        style.refine(&group_drag_style.style);
                    }
                }
                for (state_type, build_drag_over_style) in &self.drag_over_styles {
                    if *state_type == value.type_id() && hitbox.is_hovered(window) {
                        style.refine(&build_drag_over_style(value, window, cx));
                    }
                }
            })
        {
            style.mouse_cursor = cursor_style;
        }

        if let Some(element_state) = element_state {
            let clicked_state = element_state
                .clicked_state
                .get_or_insert_with(Default::default)
                .borrow();
            if clicked_state.group
                && let Some(group) = self.group_active_style.as_ref()
            {
                style.refine(&group.style)
            }

            if let Some(active_style) = self.active_style.as_ref()
                && clicked_state.element
            {
                style.refine(active_style)
            }
        }

        style
    }

    pub(crate) fn write_a11y_info(&self, node: &mut accesskit::Node) {
        if let Some(id) = &self.aria.author_id {
            node.set_author_id(id.to_string());
        }
        if let Some(label) = &self.aria.label {
            node.set_label(label.to_string());
        }
        if let Some(description) = &self.aria.description {
            node.set_description(description.to_string());
        }
        if let Some(keyshortcuts) = &self.aria.keyshortcuts {
            node.set_keyboard_shortcut(keyshortcuts.to_string());
        }
        if let Some(selected) = self.aria.selected {
            node.set_selected(selected);
        }
        if self.aria.disabled {
            node.set_disabled();
        }
        if let Some(expanded) = self.aria.expanded {
            node.set_expanded(expanded);
        }
        if let Some(toggled) = self.aria.toggled {
            node.set_toggled(toggled);
        }
        if let Some(value) = self.aria.numeric_value {
            node.set_numeric_value(value);
        }
        if let Some(value) = self.aria.min_numeric_value {
            node.set_min_numeric_value(value);
        }
        if let Some(value) = self.aria.max_numeric_value {
            node.set_max_numeric_value(value);
        }
        if let Some(step) = self.aria.numeric_value_step {
            node.set_numeric_value_step(step);
        }
        if let Some(value) = &self.aria.value {
            node.set_value(value.to_string());
        }
        if let Some(placeholder) = &self.aria.placeholder {
            node.set_placeholder(placeholder.to_string());
        }
        if let Some(orientation) = self.aria.orientation {
            node.set_orientation(orientation);
        }
        if let Some(level) = self.aria.level {
            node.set_level(level);
        }
        if let Some(position) = self.aria.position_in_set.and_then(|p| p.checked_sub(1)) {
            node.set_position_in_set(position);
        }
        if let Some(size) = self.aria.size_of_set {
            node.set_size_of_set(size);
        }
        if let Some(index) = self.aria.row_index {
            node.set_row_index(index);
        }
        if let Some(index) = self.aria.column_index {
            node.set_column_index(index);
        }
        if let Some(count) = self.aria.row_count {
            node.set_row_count(count);
        }
        if let Some(count) = self.aria.column_count {
            node.set_column_count(count);
        }
        if !self.click_listeners.is_empty() {
            node.add_action(accesskit::Action::Click);
        }
        if self.tracked_focus_handle.is_some() || self.focusable {
            node.add_action(accesskit::Action::Focus);
        }
        for (action, _) in &self.a11y_action_listeners {
            node.add_action(*action);
        }
    }
}

/// The per-frame state of an interactive element. Used for tracking stateful interactions like clicks
/// and scroll offsets.
#[derive(Default)]
pub struct InteractiveElementState {
    pub(crate) focus_handle: Option<FocusHandle>,
    pub(crate) clicked_state: Option<Rc<RefCell<ElementClickedState>>>,
    pub(crate) hover_state: Option<Rc<RefCell<ElementHoverState>>>,
    pub(crate) hover_listener_state: Option<Rc<RefCell<bool>>>,
    pub(crate) pending_mouse_down: Option<Rc<RefCell<Option<MouseDownEvent>>>>,
    /// Set to the window's [`focus_generation`](crate::Window::focus_generation)
    /// when an Enter/Space keydown is received while this element is focused,
    /// recording that we are waiting for the matching keyup to fire a keyboard
    /// click. On keyup the click only fires if the stored generation still
    /// matches the window's current one, i.e. focus never moved during the
    /// press (mirroring the browser clearing a control's pressed state on
    /// blur). `None` means no activation key is pending.
    pub(crate) pending_keyboard_down: Option<Rc<RefCell<Option<u64>>>>,
    pub(crate) scroll_offset: Option<Rc<RefCell<Point<Pixels>>>>,
    pub(crate) scroll_bounce: Option<crate::scroll_bounce::ScrollBounce>,
    ongoing_scroll: Option<Rc<Cell<OngoingScroll>>>,
    scroll_max: Option<Rc<Cell<Point<Pixels>>>>,
    pub(crate) active_tooltip: Option<Rc<RefCell<Option<ActiveTooltip>>>>,
    /// The bounds of the element's hitbox in the latest prepaint, used to check whether a pending
    /// or visible tooltip is still hovered after the element has moved.
    tooltip_source_bounds: Option<Rc<Cell<Bounds<Pixels>>>>,
    long_press_tooltip_active: Option<Rc<Cell<bool>>>,
}

/// Whether or not the element or a group that contains it is clicked by the mouse.
#[derive(Copy, Clone, Default, Eq, PartialEq)]
pub struct ElementClickedState {
    /// True if this element's group has been clicked, false otherwise
    pub group: bool,

    /// True if this element has been clicked, false otherwise
    pub element: bool,
}

impl ElementClickedState {
    pub(crate) fn is_clicked(&self) -> bool {
        self.group || self.element
    }
}

/// Whether or not the element or a group that contains it is hovered.
#[derive(Copy, Clone, Default, Eq, PartialEq)]
pub struct ElementHoverState {
    /// True if this element's group is hovered, false otherwise
    pub group: bool,

    /// True if this element is hovered, false otherwise
    pub element: bool,
}

pub(crate) enum ActiveTooltip {
    /// Currently delaying before showing the tooltip.
    WaitingForShow { _task: Task<()> },
    /// Tooltip is visible, element was hovered or for hoverable tooltips, the tooltip was hovered.
    Visible {
        tooltip: AnyTooltip,
        is_hoverable: bool,
    },
    /// Tooltip is visible and hoverable, but the mouse is no longer hovering. Currently delaying
    /// before hiding it.
    WaitingForHide {
        tooltip: AnyTooltip,
        _task: Task<()>,
    },
}

pub(crate) fn clear_active_tooltip(
    active_tooltip: &Rc<RefCell<Option<ActiveTooltip>>>,
    window: &mut Window,
) {
    match active_tooltip.borrow_mut().take() {
        None => {}
        Some(ActiveTooltip::WaitingForShow { .. }) => {}
        Some(ActiveTooltip::Visible { .. }) => window.refresh(),
        Some(ActiveTooltip::WaitingForHide { .. }) => window.refresh(),
    }
}

pub(crate) fn clear_active_tooltip_if_not_hoverable(
    active_tooltip: &Rc<RefCell<Option<ActiveTooltip>>>,
    window: &mut Window,
) {
    let should_clear = match active_tooltip.borrow().as_ref() {
        None => false,
        Some(ActiveTooltip::WaitingForShow { .. }) => false,
        Some(ActiveTooltip::Visible { is_hoverable, .. }) => !is_hoverable,
        Some(ActiveTooltip::WaitingForHide { .. }) => false,
    };
    if should_clear {
        active_tooltip.borrow_mut().take();
        window.refresh();
    }
}

pub(crate) fn set_tooltip_on_window(
    active_tooltip: &Rc<RefCell<Option<ActiveTooltip>>>,
    window: &mut Window,
) -> Option<TooltipId> {
    let tooltip = match active_tooltip.borrow().as_ref() {
        None => return None,
        Some(ActiveTooltip::WaitingForShow { .. }) => return None,
        Some(ActiveTooltip::Visible { tooltip, .. }) => tooltip.clone(),
        Some(ActiveTooltip::WaitingForHide { tooltip, .. }) => tooltip.clone(),
    };
    Some(window.set_tooltip(tooltip))
}

pub(crate) fn register_tooltip_mouse_handlers(
    active_tooltip: &Rc<RefCell<Option<ActiveTooltip>>>,
    tooltip_id: Option<TooltipId>,
    build_tooltip: Rc<dyn Fn(&mut Window, &mut App) -> Option<(AnyView, bool)>>,
    check_is_hovered: Rc<dyn Fn(&Window) -> bool>,
    check_is_hovered_during_prepaint: Rc<dyn Fn(&Window) -> bool>,
    long_press_tooltip_active: Rc<Cell<bool>>,
    show_delay: Option<Duration>,
    window: &mut Window,
) {
    let current_view = window.current_view();
    let show_delay = show_delay.unwrap_or(DEFAULT_TOOLTIP_SHOW_DELAY);

    window.on_mouse_event({
        let active_tooltip = active_tooltip.clone();
        let build_tooltip = build_tooltip.clone();
        let check_is_hovered = check_is_hovered.clone();
        let check_is_hovered_during_prepaint = check_is_hovered_during_prepaint.clone();
        move |_: &MouseMoveEvent, phase, window, cx| {
            handle_tooltip_mouse_move(
                &active_tooltip,
                &build_tooltip,
                &check_is_hovered,
                &check_is_hovered_during_prepaint,
                tooltip_id,
                current_view,
                phase,
                show_delay,
                window,
                cx,
            )
        }
    });

    window.on_mouse_event({
        let active_tooltip = active_tooltip.clone();
        move |_: &MouseDownEvent, _phase, window: &mut Window, _cx| {
            if !tooltip_id.is_some_and(|tooltip_id| tooltip_id.is_hovered(window)) {
                clear_active_tooltip_if_not_hoverable(&active_tooltip, window);
            }
        }
    });

    window.on_mouse_event({
        let active_tooltip = active_tooltip.clone();
        let build_tooltip = build_tooltip.clone();
        let check_is_hovered_during_prepaint = check_is_hovered_during_prepaint.clone();
        move |event: &LongPressEvent, phase, window, cx| {
            if !phase.bubble() {
                return;
            }

            match event.phase {
                TouchPhase::Started if !window.default_prevented() && check_is_hovered(window) => {
                    if show_tooltip(
                        &active_tooltip,
                        &build_tooltip,
                        &check_is_hovered_during_prepaint,
                        Some(long_press_tooltip_active.clone()),
                        window,
                        cx,
                    ) {
                        long_press_tooltip_active.set(true);
                        window.prevent_default();
                        cx.stop_propagation();
                    }
                }
                TouchPhase::Ended | TouchPhase::Cancelled
                    if long_press_tooltip_active.replace(false) =>
                {
                    clear_active_tooltip(&active_tooltip, window);
                    cx.stop_propagation();
                }
                TouchPhase::Started
                | TouchPhase::Moved
                | TouchPhase::Ended
                | TouchPhase::Cancelled => {}
            }
        }
    });

    window.on_mouse_event({
        let active_tooltip = active_tooltip.clone();
        move |_: &ScrollEvent, _phase, window: &mut Window, _cx| {
            // Scrolling moves content under a still pointer, so a pending tooltip would otherwise
            // be shown over whatever element ends up beneath it.
            let is_waiting_for_show = matches!(
                active_tooltip.borrow().as_ref(),
                Some(ActiveTooltip::WaitingForShow { .. })
            );
            if is_waiting_for_show {
                active_tooltip.borrow_mut().take();
            } else if !tooltip_id.is_some_and(|tooltip_id| tooltip_id.is_hovered(window)) {
                clear_active_tooltip_if_not_hoverable(&active_tooltip, window);
            }
        }
    });
}

/// Handles displaying tooltips when an element is hovered.
///
/// The mouse hovering logic also relies on being called from window prepaint in order to handle the
/// case where the element the tooltip is on is not rendered - in that case its mouse listeners are
/// also not registered. During window prepaint, the hitbox information is not available, so
/// `check_is_hovered_during_prepaint` is used which bases the check off of the absolute bounds of
/// the element.
///
/// TODO: There's a minor bug due to the use of absolute bounds while checking during prepaint - it
/// does not know if the hitbox is occluded. In the case where a tooltip gets displayed and then
/// gets occluded after display, it will stick around until the mouse exits the hover bounds.
fn handle_tooltip_mouse_move(
    active_tooltip: &Rc<RefCell<Option<ActiveTooltip>>>,
    build_tooltip: &Rc<dyn Fn(&mut Window, &mut App) -> Option<(AnyView, bool)>>,
    check_is_hovered: &Rc<dyn Fn(&Window) -> bool>,
    check_is_hovered_during_prepaint: &Rc<dyn Fn(&Window) -> bool>,
    tooltip_id: Option<TooltipId>,
    current_view: EntityId,
    phase: DispatchPhase,
    show_delay: Duration,
    window: &mut Window,
    cx: &mut App,
) {
    // Separates logic for what mutation should occur from applying it, to avoid overlapping
    // RefCell borrows.
    enum Action {
        None,
        CancelShow,
        ScheduleShow,
        CheckVisible,
    }

    let action = match active_tooltip.borrow().as_ref() {
        None => {
            let is_hovered = check_is_hovered(window);
            if is_hovered && phase.bubble() {
                Action::ScheduleShow
            } else {
                Action::None
            }
        }
        Some(ActiveTooltip::WaitingForShow { .. }) => {
            let is_hovered = check_is_hovered(window);
            if is_hovered {
                Action::None
            } else {
                Action::CancelShow
            }
        }
        Some(ActiveTooltip::Visible { is_hoverable, .. }) => {
            if phase.capture()
                && !check_is_hovered(window)
                && (!*is_hoverable
                    || !tooltip_id.is_some_and(|tooltip_id| tooltip_id.is_hovered(window)))
            {
                Action::CheckVisible
            } else {
                Action::None
            }
        }
        Some(ActiveTooltip::WaitingForHide { .. }) => {
            if phase.capture()
                && (check_is_hovered(window)
                    || tooltip_id.is_some_and(|tooltip_id| tooltip_id.is_hovered(window)))
            {
                Action::CheckVisible
            } else {
                Action::None
            }
        }
    };

    match action {
        Action::None => {}
        Action::CancelShow => {
            // Cancel waiting to show tooltip when it is no longer hovered.
            active_tooltip.borrow_mut().take();
        }
        Action::ScheduleShow => {
            let delayed_show_task = window.spawn(cx, {
                let weak_active_tooltip = Rc::downgrade(active_tooltip);
                let build_tooltip = build_tooltip.clone();
                let check_is_hovered_during_prepaint = check_is_hovered_during_prepaint.clone();
                async move |cx| {
                    cx.background_executor().timer(show_delay).await;
                    let Some(active_tooltip) = weak_active_tooltip.upgrade() else {
                        return;
                    };
                    cx.update(|window, cx| {
                        if !check_is_hovered_during_prepaint(window) {
                            active_tooltip.borrow_mut().take();
                            return;
                        }
                        show_tooltip(
                            &active_tooltip,
                            &build_tooltip,
                            &check_is_hovered_during_prepaint,
                            None,
                            window,
                            cx,
                        );
                    })
                    .ok();
                }
            });
            active_tooltip
                .borrow_mut()
                .replace(ActiveTooltip::WaitingForShow {
                    _task: delayed_show_task,
                });
        }
        Action::CheckVisible => cx.notify(current_view),
    }
}

fn show_tooltip(
    active_tooltip: &Rc<RefCell<Option<ActiveTooltip>>>,
    build_tooltip: &Rc<dyn Fn(&mut Window, &mut App) -> Option<(AnyView, bool)>>,
    check_is_hovered_during_prepaint: &Rc<dyn Fn(&Window) -> bool>,
    long_press_tooltip_active: Option<Rc<Cell<bool>>>,
    window: &mut Window,
    cx: &mut App,
) -> bool {
    let new_tooltip = build_tooltip(window, cx).map(|(view, tooltip_is_hoverable)| {
        let weak_active_tooltip = Rc::downgrade(active_tooltip);
        let check_is_hovered_during_prepaint = check_is_hovered_during_prepaint.clone();
        ActiveTooltip::Visible {
            tooltip: AnyTooltip {
                view,
                mouse_position: window.mouse_position(),
                check_visible_and_update: Rc::new(move |tooltip_bounds, window, cx| {
                    if long_press_tooltip_active
                        .as_ref()
                        .is_some_and(|active| active.get())
                    {
                        return true;
                    }
                    let Some(active_tooltip) = weak_active_tooltip.upgrade() else {
                        return false;
                    };
                    handle_tooltip_check_visible_and_update(
                        &active_tooltip,
                        tooltip_is_hoverable,
                        &check_is_hovered_during_prepaint,
                        tooltip_bounds,
                        window,
                        cx,
                    )
                }),
            },
            is_hoverable: tooltip_is_hoverable,
        }
    });
    let did_show = new_tooltip.is_some();
    *active_tooltip.borrow_mut() = new_tooltip;
    window.refresh();
    did_show
}

/// Returns a callback which will be called by window prepaint to update tooltip visibility. The
/// purpose of doing this logic here instead of the mouse move handler is that the mouse move
/// handler won't get called when the element is not painted (e.g. via use of `visible_on_hover`).
fn handle_tooltip_check_visible_and_update(
    active_tooltip: &Rc<RefCell<Option<ActiveTooltip>>>,
    tooltip_is_hoverable: bool,
    check_is_hovered: &Rc<dyn Fn(&Window) -> bool>,
    tooltip_bounds: Bounds<Pixels>,
    window: &mut Window,
    cx: &mut App,
) -> bool {
    // Separates logic for what mutation should occur from applying it, to avoid overlapping RefCell
    // borrows.
    enum Action {
        None,
        Hide,
        ScheduleHide(AnyTooltip),
        CancelHide(AnyTooltip),
    }

    let is_hovered = check_is_hovered(window)
        || (tooltip_is_hoverable && tooltip_bounds.contains(&window.mouse_position()));
    let action = match active_tooltip.borrow().as_ref() {
        Some(ActiveTooltip::Visible { tooltip, .. }) => {
            if is_hovered {
                Action::None
            } else {
                if tooltip_is_hoverable {
                    Action::ScheduleHide(tooltip.clone())
                } else {
                    Action::Hide
                }
            }
        }
        Some(ActiveTooltip::WaitingForHide { tooltip, .. }) => {
            if is_hovered {
                Action::CancelHide(tooltip.clone())
            } else {
                Action::None
            }
        }
        None | Some(ActiveTooltip::WaitingForShow { .. }) => Action::None,
    };

    match action {
        Action::None => {}
        Action::Hide => clear_active_tooltip(active_tooltip, window),
        Action::ScheduleHide(tooltip) => {
            let delayed_hide_task = window.spawn(cx, {
                let weak_active_tooltip = Rc::downgrade(active_tooltip);
                async move |cx| {
                    cx.background_executor()
                        .timer(HOVERABLE_TOOLTIP_HIDE_DELAY)
                        .await;
                    let Some(active_tooltip) = weak_active_tooltip.upgrade() else {
                        return;
                    };
                    if active_tooltip.borrow_mut().take().is_some() {
                        cx.update(|window, _cx| window.refresh()).ok();
                    }
                }
            });
            active_tooltip
                .borrow_mut()
                .replace(ActiveTooltip::WaitingForHide {
                    tooltip,
                    _task: delayed_hide_task,
                });
        }
        Action::CancelHide(tooltip) => {
            // Cancel waiting to hide tooltip when it becomes hovered.
            active_tooltip.borrow_mut().replace(ActiveTooltip::Visible {
                tooltip,
                is_hoverable: true,
            });
        }
    }

    active_tooltip.borrow().is_some()
}

/// The group containers (see [`InteractiveElement::group`]) around what is
/// being painted, innermost last per name, which `group_hover`,
/// `group_active` and `group_drag_over` find a group's hitbox in.
///
/// A scratch stack each paint fills and empties, kept by the window. It was
/// an app global, but every push, pop and lookup of a global counts as a
/// write to it with view retention on, which built every view with a group
/// style again whenever any group container was painted after it. What a
/// view resolved a group to is recorded instead; see
/// [`crate::window::view_retention`].
#[derive(Default)]
pub(crate) struct GroupHitboxes(FxHashMap<SharedString, SmallVec<[HitboxId; 1]>>);

impl GroupHitboxes {
    /// The innermost container of each group around what is being drawn.
    pub(crate) fn tops(&self) -> Vec<(SharedString, HitboxId)> {
        self.0
            .iter()
            .filter_map(|(name, stack)| Some((name.clone(), *stack.last()?)))
            .collect()
    }

    /// Stacks the containers `tops` names, as [`Self::tops`] gave them.
    pub(crate) fn of_tops(tops: &[(SharedString, HitboxId)]) -> Self {
        Self(
            tops.iter()
                .map(|(name, hitbox)| (name.clone(), smallvec::smallvec![*hitbox]))
                .collect(),
        )
    }

    pub(crate) fn top(&self, name: &SharedString) -> Option<HitboxId> {
        self.0
            .get(name)
            .and_then(|bounds_stack| bounds_stack.last())
            .copied()
    }

    pub(crate) fn push_group(&mut self, name: SharedString, hitbox_id: HitboxId) {
        self.0.entry(name).or_default().push(hitbox_id);
    }

    pub(crate) fn pop_group(&mut self, name: &SharedString) {
        if let Some(stack) = self.0.get_mut(name) {
            stack.pop();
            // The window keeps this map for its whole life and `tops` walks
            // every key for each retained view it paints, so a name left with
            // an empty stack would cost every later frame something forever.
            if stack.is_empty() {
                self.0.remove(name);
            }
        }
    }

    pub(crate) fn get(name: &SharedString, window: &mut Window) -> Option<HitboxId> {
        let hitbox = window.group_hitboxes.top(name);
        crate::window::view_retention::note_group_read(window, name, hitbox);
        hitbox
    }

    pub(crate) fn push(name: SharedString, hitbox_id: HitboxId, window: &mut Window) {
        window.group_hitboxes.push_group(name, hitbox_id);
    }

    pub(crate) fn pop(name: &SharedString, window: &mut Window) {
        window.group_hitboxes.pop_group(name);
    }
}

/// A wrapper around an element that can store state, produced after assigning an ElementId.
pub struct Stateful<E> {
    pub(crate) element: E,
}

impl<E> Styled for Stateful<E>
where
    E: Styled,
{
    fn style(&mut self) -> &mut StyleRefinement {
        self.element.style()
    }
}

impl<E> StatefulInteractiveElement for Stateful<E>
where
    E: Element,
    Self: InteractiveElement,
{
}

impl<E> InteractiveElement for Stateful<E>
where
    E: InteractiveElement,
{
    fn interactivity(&mut self) -> &mut Interactivity {
        self.element.interactivity()
    }
}

impl<E> Element for Stateful<E>
where
    E: Element,
{
    type RequestLayoutState = E::RequestLayoutState;
    type PrepaintState = E::PrepaintState;

    fn id(&self) -> Option<ElementId> {
        self.element.id()
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        self.element.source_location()
    }

    fn a11y_role(&self) -> Option<accesskit::Role> {
        self.element.a11y_role()
    }

    fn write_a11y_info(&self, node: &mut accesskit::Node) {
        self.element.write_a11y_info(node);
    }

    fn a11y_synthetic_children(
        &mut self,
        prepaint: &mut Self::PrepaintState,
        builder: &mut crate::A11ySubtreeBuilder,
    ) {
        self.element.a11y_synthetic_children(prepaint, builder);
    }

    fn request_layout(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        self.element.request_layout(id, inspector_id, window, cx)
    }

    fn prepaint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        state: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> E::PrepaintState {
        self.element
            .prepaint(id, inspector_id, bounds, state, window, cx)
    }

    fn paint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.element.paint(
            id,
            inspector_id,
            bounds,
            request_layout,
            prepaint,
            window,
            cx,
        );
    }
}

impl<E> ParentElement for Stateful<E>
where
    E: ParentElement,
{
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.element.extend(elements)
    }
}

/// Represents an element that can be scrolled *to* in its parent element.
/// Contrary to [ScrollHandle::scroll_to_active_item], an anchored element does not have to be an immediate child of the parent.
#[derive(Clone)]
pub struct ScrollAnchor {
    handle: ScrollHandle,
    last_origin: Rc<RefCell<Point<Pixels>>>,
}

impl ScrollAnchor {
    /// Creates a [ScrollAnchor] associated with a given [ScrollHandle].
    pub fn for_handle(handle: ScrollHandle) -> Self {
        Self {
            handle,
            last_origin: Default::default(),
        }
    }
    /// Request scroll to this item on the next frame.
    pub fn scroll_to(&self, window: &mut Window, _cx: &mut App) {
        let this = self.clone();

        window.on_next_frame(move |_, _| {
            let viewport_bounds = this.handle.bounds();
            let self_bounds = *this.last_origin.borrow();
            this.handle.set_offset(viewport_bounds.origin - self_bounds);
        });
    }
}

#[derive(Default, Debug)]
struct ScrollHandleState {
    offset: Rc<RefCell<Point<Pixels>>>,
    scroll_bounce: crate::scroll_bounce::ScrollBounce,
    ongoing_scroll: Rc<Cell<OngoingScroll>>,
    bounds: Bounds<Pixels>,
    /// Shared so the paint-time scroll listener can clamp against the live bounds. Written
    /// during prepaint, read while dispatching a wheel event later in the same frame.
    max_offset: Rc<Cell<Point<Pixels>>>,
    child_bounds: ChildBounds,
    scroll_to_bottom: bool,
    overflow: Point<Overflow>,
    active_item: Option<ScrollActiveItem>,
    /// Bumped whenever what the handle answers changes, so that a view that
    /// read it is built again rather than drawn from the last frame, with
    /// view retention on.
    version: crate::window::view_retention::dependencies::StateVersion,
    /// Bumped only when the handle is asked to scroll (to an item, to the
    /// bottom, to an offset), which the element tracking it carries out as it
    /// prepaints: the view drawing that element depends on this rather than
    /// on `version`, which the element's own prepaint bumps whenever it moves
    /// or resizes, and which would otherwise build the view on the frame
    /// after every one it was built in somewhere else.
    requests: crate::window::view_retention::dependencies::StateVersion,
    /// Bumped when the element and its children only moved together, which
    /// changes where the handle says they are in the window and nothing it
    /// says of them relative to each other: only a view that read where they
    /// are ([`ScrollHandle::bounds`], [`ScrollHandle::bounds_for_item`])
    /// depends on it.
    placement: crate::window::view_retention::dependencies::StateVersion,
}

/// Whether `now` is `before` moved by `by`, element for element.
fn translated(before: &[Bounds<Pixels>], now: &[Bounds<Pixels>], by: Point<Pixels>) -> bool {
    before.len() == now.len()
        && before.iter().zip(now).all(|(before, now)| {
            before.size == now.size && before.origin + by == now.origin
        })
}

#[derive(Debug)]
enum ChildBounds {
    Explicit(Vec<Bounds<Pixels>>),
    Uniform(UniformChildBounds),
}

impl Default for ChildBounds {
    fn default() -> Self {
        Self::Explicit(Vec::new())
    }
}

#[derive(Clone, Copy)]
enum ViewportEdge {
    Top,
    Bottom,
}

impl ViewportEdge {
    fn position(self, bounds: &Bounds<Pixels>) -> Pixels {
        match self {
            Self::Top => bounds.top(),
            Self::Bottom => bounds.bottom(),
        }
    }
}

impl ChildBounds {
    fn len(&self) -> usize {
        match self {
            Self::Explicit(children) => children.len(),
            Self::Uniform(children) => children.count,
        }
    }

    fn get(&self, index: usize) -> Option<Bounds<Pixels>> {
        match self {
            Self::Explicit(children) => children.get(index).copied(),
            Self::Uniform(children) => {
                if index >= children.count {
                    return None;
                }
                let mut bounds = children.first;
                bounds.origin.y += bounds.size.height * children.flip_index(index);
                Some(bounds)
            }
        }
    }
}

impl ScrollHandleState {
    fn logical_position(&self, edge: ViewportEdge) -> (usize, Pixels) {
        let viewport = edge.position(&self.bounds);
        let offset = self.offset.borrow().y;
        match &self.child_bounds {
            ChildBounds::Explicit(children) => {
                let top = ViewportEdge::Top.position(&self.bounds) - offset;
                let bottom = ViewportEdge::Bottom.position(&self.bounds) - offset;
                let start =
                    children.partition_point(|child| ViewportEdge::Bottom.position(child) <= top);
                let end =
                    children.partition_point(|child| ViewportEdge::Top.position(child) < bottom);
                let has_height = |index: &usize| !children[*index].size.height.is_zero();
                let index = match edge {
                    ViewportEdge::Top => (start..end).find(has_height),
                    ViewportEdge::Bottom => (start..end).rfind(has_height),
                };
                let Some(index) = index else {
                    return (0, Pixels::ZERO);
                };
                let distance = edge.position(&children[index]) + offset - viewport;
                (index, distance)
            }
            ChildBounds::Uniform(children) => {
                let rows = children.visible_rows(offset);
                if rows.is_empty() {
                    return (0, Pixels::ZERO);
                }
                let (row, boundary) = match edge {
                    ViewportEdge::Top => (rows.start, rows.start),
                    ViewportEdge::Bottom => (rows.end - 1, rows.end),
                };
                let y = boundary as f64 * children.first.size.height.to_f64() + offset.to_f64();
                let distance = children.first.top() - viewport + Pixels::from(y);
                (children.flip_index(row), distance)
            }
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct ScrollActiveItem {
    index: usize,
    strategy: ScrollStrategy,
}

#[derive(Default, Debug, Clone, Copy)]
enum ScrollStrategy {
    #[default]
    FirstVisible,
    Top,
}

impl crate::window::view_retention::PositionedState for RefCell<ScrollHandleState> {
    fn translate(&self, by: Point<Pixels>) {
        let mut state = self.borrow_mut();
        state.bounds.origin += by;
        match &mut state.child_bounds {
            ChildBounds::Explicit(children) => {
                for child in children { child.origin += by; }
            }
            ChildBounds::Uniform(children) => children.first.origin += by,
        }
    }
}

/// A handle to the scrollable aspects of an element.
/// Used for accessing scroll state, like the current scroll offset,
/// and for mutating the scroll state, like scrolling to a specific child.
#[derive(Clone, Debug)]
pub struct ScrollHandle(Rc<RefCell<ScrollHandleState>>);

impl Default for ScrollHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl ScrollHandle {
    pub(super) fn set_uniform_children(&self, children: UniformChildBounds) {
        let mut state = self.0.borrow_mut();
        if !matches!(state.child_bounds, ChildBounds::Uniform(previous) if previous == children) {
            state.child_bounds = ChildBounds::Uniform(children);
            state.version.bump();
        }
    }

    /// Construct a new scroll handle.
    pub fn new() -> Self {
        Self(Rc::default())
    }

    /// Get the current scroll offset.
    pub fn offset(&self) -> Point<Pixels> {
        self.note_read();
        *self.0.borrow().offset.borrow()
    }

    pub(crate) fn note_read(&self) {
        crate::window::view_retention::dependencies::note_state_read(&self.0.borrow().version);
    }

    /// Notes a read of where the element and its children are in the
    /// window, which depends on where it is drawn as well.
    fn note_placement_read(&self) {
        let state = self.0.borrow();
        crate::window::view_retention::dependencies::note_state_read(&state.version);
        crate::window::view_retention::dependencies::note_state_read(&state.placement);
    }

    /// Marks what the handle answers changed, for state kept beside it (a
    /// uniform list's item size) that its readers read through it.
    pub(crate) fn mark_changed(&self) {
        self.0.borrow().version.bump();
    }

    /// Marks the handle asked to scroll, as a uniform list asked to scroll
    /// to an item is, which the element tracking it carries out as it
    /// prepaints: the view drawing that element is built again.
    pub(crate) fn note_scroll_request(&self) {
        let state = self.0.borrow();
        state.version.bump();
        state.requests.bump();
    }

    /// Marks the handle changed if its offset is no longer `before`, for an
    /// element that moved it without going through the handle.
    pub(crate) fn changed_if_moved_from(&self, before: Point<Pixels>) {
        let state = self.0.borrow();
        let moved = *state.offset.borrow() != before;
        state.version.bump_if(moved);
    }

    /// Get the maximum scroll offset.
    pub fn max_offset(&self) -> Point<Pixels> {
        self.note_read();
        self.0.borrow().max_offset.get()
    }

    /// Get the top child that's scrolled into view.
    pub fn top_item(&self) -> usize {
        self.logical_scroll_top().0
    }

    /// Get the bottom child that's scrolled into view.
    pub fn bottom_item(&self) -> usize {
        self.logical_scroll_bottom().0
    }

    /// The size of the viewport the content scrolls in. Unlike
    /// [`Self::bounds`], it does not say where the viewport is in the window,
    /// so with view retention on a view that read it is not built again
    /// because the scroller moved, only when the viewport changed size.
    pub fn viewport_size(&self) -> Size<Pixels> {
        self.note_read();
        self.0.borrow().bounds.size
    }

    /// Return the bounds into which this child is painted
    pub fn bounds(&self) -> Bounds<Pixels> {
        self.note_placement_read();
        self.0.borrow().bounds
    }

    /// Get the bounds for a specific child.
    pub fn bounds_for_item(&self, ix: usize) -> Option<Bounds<Pixels>> {
        self.note_placement_read();
        self.0.borrow().child_bounds.get(ix)
    }

    /// Update [ScrollHandleState]'s active item for scrolling to in prepaint
    pub fn scroll_to_item(&self, ix: usize) {
        self.set_active_item(ScrollActiveItem {
            index: ix,
            strategy: ScrollStrategy::default(),
        });
    }

    /// Asks the next prepaint to scroll `item` into view, marking the handle
    /// changed only if that is a new request: the element tracking the handle
    /// has to be prepainted for it to take effect.
    fn set_active_item(&self, item: ScrollActiveItem) {
        let mut state = self.0.borrow_mut();
        let changed = state.active_item.is_none_or(|active| {
            active.index != item.index
                || mem::discriminant(&active.strategy) != mem::discriminant(&item.strategy)
        });
        state.scroll_bounce.clear();
        state.active_item = Some(item);
        state.version.bump_if(changed);
        state.requests.bump_if(changed);
    }

    /// Update [ScrollHandleState]'s active item for scrolling to in prepaint
    /// This scrolls the minimal amount to ensure that the child is the first visible element
    pub fn scroll_to_top_of_item(&self, ix: usize) {
        self.set_active_item(ScrollActiveItem {
            index: ix,
            strategy: ScrollStrategy::Top,
        });
    }

    /// Scrolls the minimal amount to either ensure that the child is
    /// fully visible or the top element of the view depends on the
    /// scroll strategy
    fn scroll_to_active_item(&self) {
        let mut state = self.0.borrow_mut();

        let Some(active_item) = state.active_item else {
            return;
        };
        let offset_before = *state.offset.borrow();

        let active_item = match state.child_bounds.get(active_item.index) {
            Some(bounds) => {
                let mut scroll_offset = state.offset.borrow_mut();

                match active_item.strategy {
                    ScrollStrategy::FirstVisible => {
                        if state.overflow.y == Overflow::Scroll {
                            let child_height = bounds.size.height;
                            let viewport_height = state.bounds.size.height;
                            if child_height > viewport_height {
                                scroll_offset.y = state.bounds.top() - bounds.top();
                            } else if bounds.top() + scroll_offset.y < state.bounds.top() {
                                scroll_offset.y = state.bounds.top() - bounds.top();
                            } else if bounds.bottom() + scroll_offset.y > state.bounds.bottom() {
                                scroll_offset.y = state.bounds.bottom() - bounds.bottom();
                            }
                        }
                    }
                    ScrollStrategy::Top => {
                        scroll_offset.y = state.bounds.top() - bounds.top();
                    }
                }

                if state.overflow.x == Overflow::Scroll {
                    let child_width = bounds.size.width;
                    let viewport_width = state.bounds.size.width;
                    if child_width > viewport_width {
                        scroll_offset.x = state.bounds.left() - bounds.left();
                    } else if bounds.left() + scroll_offset.x < state.bounds.left() {
                        scroll_offset.x = state.bounds.left() - bounds.left();
                    } else if bounds.right() + scroll_offset.x > state.bounds.right() {
                        scroll_offset.x = state.bounds.right() - bounds.right();
                    }
                }
                None
            }
            None => Some(active_item),
        };
        state.active_item = active_item;
        let moved = *state.offset.borrow() != offset_before;
        state.version.bump_if(moved);
    }

    /// Scrolls to the bottom.
    pub fn scroll_to_bottom(&self) {
        let mut state = self.0.borrow_mut();
        let changed = !state.scroll_to_bottom;
        state.scroll_bounce.clear();
        state.scroll_to_bottom = true;
        state.version.bump_if(changed);
        state.requests.bump_if(changed);
    }

    /// Set the offset explicitly. The offset is the distance from the top left of the
    /// parent container to the top left of the first child.
    /// As you scroll further down the offset becomes more negative.
    pub fn set_offset(&self, position: Point<Pixels>) {
        let state = self.0.borrow();
        state.scroll_bounce.clear();
        let changed = *state.offset.borrow() != position;
        *state.offset.borrow_mut() = position;
        state.version.bump_if(changed);
        state.requests.bump_if(changed);
    }

    /// Get the logical scroll top, based on a child index and a pixel offset.
    pub fn logical_scroll_top(&self) -> (usize, Pixels) {
        self.note_read();
        self.0.borrow().logical_position(ViewportEdge::Top)
    }

    /// Get the logical scroll bottom, based on a child index and a pixel offset.
    pub fn logical_scroll_bottom(&self) -> (usize, Pixels) {
        self.note_read();
        self.0.borrow().logical_position(ViewportEdge::Bottom)
    }

    /// Get the count of children for scrollable item.
    pub fn children_count(&self) -> usize {
        self.note_read();
        self.0.borrow().child_bounds.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyWindowHandle, AppContext as _, Context, GestureTuning, InputEvent, IntoElement,
        Keystroke, Modifiers, MouseMoveEvent, PlatformInput, ScrollDelta, TestAppContext,
        TouchEvent, TouchId, UniformListScrollHandle, VisualTestContext, canvas, size,
        uniform_list, util::FluentBuilder as _,
    };
    use std::cell::Cell;
    use std::rc::Weak;

    /// A group whose containers have all been popped leaves no entry behind,
    /// so the map holds only the groups around what is being drawn.
    #[test]
    fn popped_groups_leave_no_entries() {
        let mut groups = GroupHitboxes::default();
        let hitbox = HitboxId::placeholder();
        for row in 0..100 {
            let name = SharedString::from(format!("row-{row}"));
            groups.push_group(name.clone(), hitbox);
            groups.push_group(name.clone(), hitbox);
            groups.pop_group(&name);
            assert_eq!(groups.top(&name), Some(hitbox));
            groups.pop_group(&name);
            assert_eq!(groups.top(&name), None);
        }
        assert!(groups.0.is_empty());
        assert!(groups.tops().is_empty());

        groups.push_group("outer".into(), hitbox);
        groups.push_group("inner".into(), hitbox);
        groups.pop_group(&"inner".into());
        assert_eq!(groups.tops(), vec![(SharedString::from("outer"), hitbox)]);
    }

    /// Empty listener lists and unset accessibility properties take a
    /// pointer each and allocate nothing, and read as empty; the first item
    /// or property set is kept and read back.
    #[test]
    fn sparse_interactivity_parts_read_as_empty_until_set() {
        let mut interactivity = Interactivity::default();
        assert!(interactivity.click_listeners.is_empty());
        assert!(interactivity.click_listeners.0.is_none());
        assert!(interactivity.aria.label.is_none());
        assert!(interactivity.aria.0.is_none());
        assert_eq!(
            mem::size_of::<SparseList<ClickListener>>(),
            mem::size_of::<usize>()
        );

        interactivity.on_click(|_, _, _| {});
        interactivity.aria.label = Some("Send".into());
        assert_eq!(interactivity.click_listeners.len(), 1);
        assert_eq!(interactivity.aria.label.as_deref(), Some("Send"));

        let drained: Vec<_> = interactivity.click_listeners.drain(..).collect();
        assert_eq!(drained.len(), 1);
        assert!(interactivity.click_listeners.is_empty());
    }

    struct GroupHoverTestView {
        render_count: Rc<Cell<usize>>,
        anonymous_paint_count: Rc<Cell<usize>>,
        stateful_width: Rc<Cell<Pixels>>,
    }

    impl Render for GroupHoverTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.render_count.set(self.render_count.get() + 1);
            let anonymous_paint_count = self.anonymous_paint_count.clone();
            let stateful_width = self.stateful_width.clone();
            div().size_full().child(
                div()
                    .ml(px(20.))
                    .mt(px(20.))
                    .size(px(50.))
                    .relative()
                    .group("hover-group")
                    .child(
                        div()
                            .absolute()
                            .size_full()
                            .invisible()
                            .group_hover("hover-group", |style| style.visible())
                            .child(canvas(
                                |_, _, _| {},
                                move |_, _, _, _| {
                                    anonymous_paint_count.set(anonymous_paint_count.get() + 1)
                                },
                            )),
                    )
                    .child(
                        div()
                            .id("stateful-group-hover-target")
                            .absolute()
                            .top_0()
                            .left_0()
                            .size(px(10.))
                            .group_hover("hover-group", |style| style.size(px(20.)))
                            .child(canvas(
                                move |bounds, _, _| stateful_width.set(bounds.size.width),
                                |_, _, _, _| {},
                            )),
                    ),
            )
        }
    }

    #[gpui::test]
    fn group_hover_styles_update_only_on_transitions(cx: &mut TestAppContext) {
        let render_count = Rc::new(Cell::new(0));
        let anonymous_paint_count = Rc::new(Cell::new(0));
        let stateful_width = Rc::new(Cell::new(px(0.)));
        let window = cx.add_window({
            let render_count = render_count.clone();
            let anonymous_paint_count = anonymous_paint_count.clone();
            let stateful_width = stateful_width.clone();
            move |_, _| GroupHoverTestView {
                render_count,
                anonymous_paint_count,
                stateful_width,
            }
        });
        let window = AnyWindowHandle::from(window);

        cx.update_window(window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        assert_eq!(anonymous_paint_count.get(), 0);
        assert_eq!(stateful_width.get(), px(10.));

        let move_mouse = |cx: &mut TestAppContext, position| {
            cx.update_window(window, |_, window, cx| {
                window.simulate_mouse_move(position, cx)
            })
            .unwrap();
        };

        let initial_render_count = render_count.get();
        move_mouse(cx, point(px(25.), px(25.)));
        assert_eq!(render_count.get(), initial_render_count + 1);
        assert_eq!(anonymous_paint_count.get(), 1);
        assert_eq!(stateful_width.get(), px(20.));

        move_mouse(cx, point(px(30.), px(30.)));
        assert_eq!(render_count.get(), initial_render_count + 1);
        assert_eq!(anonymous_paint_count.get(), 1);
        assert_eq!(stateful_width.get(), px(20.));

        move_mouse(cx, point(px(5.), px(5.)));
        assert_eq!(render_count.get(), initial_render_count + 2);
        assert_eq!(anonymous_paint_count.get(), 1);
        assert_eq!(stateful_width.get(), px(10.));

        move_mouse(cx, point(px(10.), px(10.)));
        assert_eq!(render_count.get(), initial_render_count + 2);
        assert_eq!(anonymous_paint_count.get(), 1);
        assert_eq!(stateful_width.get(), px(10.));
    }

    struct HoverListenerLayoutTestView {
        target_left: Pixels,
        hover_transitions: Rc<RefCell<Vec<bool>>>,
        mouse_moves: Rc<Cell<usize>>,
    }

    impl Render for HoverListenerLayoutTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let hover_transitions = self.hover_transitions.clone();
            let mouse_moves = self.mouse_moves.clone();
            div().relative().size_full().on_mouse_move(move |_, _, _| {
                mouse_moves.set(mouse_moves.get() + 1);
            }).child(
                div()
                    .id("hover-target")
                    .absolute()
                    .left(self.target_left)
                    .top_0()
                    .size(px(20.))
                    .on_click(|_, _, _| {})
                    .on_hover(move |is_hovered, _, _| {
                        hover_transitions.borrow_mut().push(*is_hovered);
                    }),
            )
        }
    }

    #[gpui::test]
    fn default_hover_listener_updates_when_layout_changes_under_stationary_mouse(
        cx: &mut TestAppContext,
    ) {
        let hover_transitions = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let hover_transitions = hover_transitions.clone();
            move |_, _| HoverListenerLayoutTestView {
                target_left: px(40.),
                hover_transitions,
                mouse_moves: Rc::new(Cell::new(0)),
            }
        });
        let any_window = AnyWindowHandle::from(window);

        cx.update_window(any_window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.simulate_mouse_move(point(px(10.), px(10.)), cx);
        })
        .unwrap();
        assert!(hover_transitions.borrow().is_empty());

        window
            .update(cx, |view, _, cx| {
                view.target_left = px(0.);
                cx.notify();
            })
            .unwrap();
        cx.update_window(any_window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);

        window
            .update(cx, |view, _, cx| {
                view.target_left = px(40.);
                cx.notify();
            })
            .unwrap();
        cx.update_window(any_window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true, false]);
    }

    #[gpui::test]
    fn default_hover_listener_updates_after_resize_without_mouse_move(cx: &mut TestAppContext) {
        let hover_transitions = Rc::new(RefCell::new(Vec::new()));
        let mouse_moves = Rc::new(Cell::new(0));
        let window = cx.add_window({
            let hover_transitions = hover_transitions.clone();
            let mouse_moves = mouse_moves.clone();
            move |_, _| HoverListenerLayoutTestView {
                target_left: px(0.),
                hover_transitions,
                mouse_moves,
            }
        });
        let any_window = AnyWindowHandle::from(window);
        let pointer = point(px(10.), px(10.));
        cx.update_window(any_window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.simulate_mouse_move(pointer, cx);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);

        let initial_mouse_moves = mouse_moves.get();
        assert!(initial_mouse_moves > 0);
        cx.simulate_window_resize(any_window, size(px(400.), px(300.)));
        cx.update_window(any_window, |_, window, cx| {
            assert_eq!(window.mouse_position(), pointer);
            window.draw(cx).clear(cx);
            assert_eq!(window.mouse_position(), pointer);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);
        assert_eq!(mouse_moves.get(), initial_mouse_moves);

        let pointer = point(px(15.), px(10.));
        cx.update_window(any_window, |_, window, cx| window.simulate_mouse_move(pointer, cx))
            .unwrap();
        let initial_mouse_moves = mouse_moves.get();
        cx.simulate_window_scale_factor_change(any_window, 1.5);
        cx.update_window(any_window, |_, window, cx| {
            assert_eq!(window.mouse_position(), pointer);
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);
        assert_eq!(mouse_moves.get(), initial_mouse_moves);

        window
            .update(cx, |view, _, cx| {
                view.target_left = px(40.);
                cx.notify();
            })
            .unwrap();
        cx.update_window(any_window, |_, window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(window.mouse_position(), pointer);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true, false]);
        assert_eq!(mouse_moves.get(), initial_mouse_moves);
    }

    #[gpui::test]
    fn default_hover_listener_ends_after_key_press(cx: &mut TestAppContext) {
        let hover_transitions = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let hover_transitions = hover_transitions.clone();
            move |_, _| HoverListenerLayoutTestView {
                target_left: px(0.),
                hover_transitions,
                mouse_moves: Rc::new(Cell::new(0)),
            }
        });
        let any_window = AnyWindowHandle::from(window);

        cx.update_window(any_window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.simulate_mouse_move(point(px(10.), px(10.)), cx);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);

        key_down(cx, any_window, "a");
        cx.update_window(any_window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true, false]);
    }

    struct HoverListenerModeLayoutTestView {
        target_left: Pixels,
        hover_transitions: Rc<RefCell<Vec<bool>>>,
    }

    impl Render for HoverListenerModeLayoutTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let hover_transitions = self.hover_transitions.clone();
            div().relative().size_full().child(
                div()
                    .id("hover-target")
                    .absolute()
                    .left(self.target_left)
                    .top_0()
                    .size(px(20.))
                    .hover_listener_mode(HoverListenerMode::InputModalityIndependent)
                    .on_hover(move |is_hovered, _, _| {
                        hover_transitions.borrow_mut().push(*is_hovered);
                    }),
            )
        }
    }

    #[gpui::test]
    fn input_modality_independent_hover_listener_updates_after_key_press(cx: &mut TestAppContext) {
        let hover_transitions = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let hover_transitions = hover_transitions.clone();
            move |_, _| HoverListenerModeLayoutTestView {
                target_left: px(40.),
                hover_transitions,
            }
        });
        let any_window = AnyWindowHandle::from(window);
        let pointer_position = point(px(10.), px(10.));

        cx.update_window(any_window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.simulate_mouse_move(pointer_position, cx);
        })
        .unwrap();
        assert!(hover_transitions.borrow().is_empty());

        key_down(cx, any_window, "a");
        window
            .update(cx, |view, _, cx| {
                view.target_left = px(0.);
                cx.notify();
            })
            .unwrap();
        cx.update_window(any_window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);

        key_down(cx, any_window, "b");
        cx.update_window(any_window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);

        cx.update_window(any_window, |_, window, cx| {
            window.simulate_mouse_move(point(px(30.), px(10.)), cx);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true, false]);

        cx.update_window(any_window, |_, window, cx| {
            window.simulate_mouse_move(pointer_position, cx);
            window.dispatch_event(
                MouseExitEvent {
                    position: pointer_position,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true, false, true, false]);
    }

    #[gpui::test]
    fn default_hover_listener_remains_hovered_during_stationary_mouse_press(
        cx: &mut TestAppContext,
    ) {
        let hover_transitions = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let hover_transitions = hover_transitions.clone();
            move |_, _| HoverListenerLayoutTestView {
                target_left: px(0.),
                hover_transitions,
                mouse_moves: Rc::new(Cell::new(0)),
            }
        });
        let any_window = AnyWindowHandle::from(window);
        let mouse_position = point(px(10.), px(10.));

        cx.update_window(any_window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.simulate_mouse_move(mouse_position, cx);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);

        cx.update_window(any_window, |_, window, cx| {
            window.dispatch_event(
                MouseDownEvent {
                    position: mouse_position,
                    button: MouseButton::Left,
                    modifiers: Default::default(),
                    click_count: 1,
                    first_mouse: false,
                }
                .to_platform_input(),
                cx,
            );
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);

        cx.update_window(any_window, |_, window, cx| {
            window.dispatch_event(
                MouseUpEvent {
                    position: mouse_position,
                    button: MouseButton::Left,
                    modifiers: Default::default(),
                    click_count: 1,
                }
                .to_platform_input(),
                cx,
            );
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(*hover_transitions.borrow(), [true]);
    }

    struct TestTooltipView;

    impl Render for TestTooltipView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            div().w(px(20.)).h(px(20.)).child("tooltip")
        }
    }

    type CapturedActiveTooltip = Rc<RefCell<Option<Weak<RefCell<Option<ActiveTooltip>>>>>>;

    struct TooltipCaptureElement {
        child: AnyElement,
        captured_active_tooltip: CapturedActiveTooltip,
    }

    impl Element for TooltipCaptureElement {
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
            _id: Option<&GlobalElementId>,
            _inspector_id: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, Self::RequestLayoutState) {
            (self.child.request_layout(window, cx), ())
        }

        fn prepaint(
            &mut self,
            _id: Option<&GlobalElementId>,
            _inspector_id: Option<&InspectorElementId>,
            _bounds: Bounds<Pixels>,
            _request_layout: &mut Self::RequestLayoutState,
            window: &mut Window,
            cx: &mut App,
        ) -> Self::PrepaintState {
            self.child.prepaint(window, cx);
        }

        fn paint(
            &mut self,
            _id: Option<&GlobalElementId>,
            _inspector_id: Option<&InspectorElementId>,
            _bounds: Bounds<Pixels>,
            _request_layout: &mut Self::RequestLayoutState,
            _prepaint: &mut Self::PrepaintState,
            window: &mut Window,
            cx: &mut App,
        ) {
            self.child.paint(window, cx);
            window.with_global_id("target".into(), |global_id, window| {
                window.with_element_state::<InteractiveElementState, _>(
                    global_id,
                    |state, _window| {
                        let state = state.unwrap();
                        *self.captured_active_tooltip.borrow_mut() =
                            state.active_tooltip.as_ref().map(Rc::downgrade);
                        ((), state)
                    },
                )
            });
        }
    }

    struct TooltipOwner {
        captured_active_tooltip: CapturedActiveTooltip,
        show_delay_override: Option<Duration>,
        target_top: Pixels,
        clip_height: Option<Pixels>,
        hoverable: bool,
    }

    impl Render for TooltipOwner {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            TooltipCaptureElement {
                child: div()
                    .size_full()
                    .when_some(self.clip_height, |parent, height| {
                        parent.h(height).overflow_hidden()
                    })
                    .child(
                        div()
                            .id("target")
                            .mt(self.target_top)
                            .w(px(50.))
                            .h(px(50.))
                            .map(|target| {
                                let build = |_: &mut Window, cx: &mut App| {
                                    cx.new(|_| TestTooltipView).into()
                                };
                                if self.hoverable {
                                    target.hoverable_tooltip(build)
                                } else {
                                    target.tooltip(build)
                                }
                            })
                            .when_some(self.show_delay_override, |this, delay| {
                                this.tooltip_show_delay(delay)
                            }),
                    )
                    .into_any_element(),
                captured_active_tooltip: self.captured_active_tooltip.clone(),
            }
        }
    }

    struct ScrollView(Option<AnyElement>);

    impl ScrollView {
        fn wrap(element: impl IntoElement, cx: &mut App) -> AnyElement {
            cx.new(|_| ScrollView(Some(element.into_any_element())))
                .into_any_element()
        }
    }

    impl Render for ScrollView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.0.take().unwrap()
        }
    }

    #[derive(Default)]
    struct ScrollColumn {
        handle: ScrollHandle,
        origin: Point<Pixels>,
        height: Pixels,
        padding: Pixels,
        border: Pixels,
        gap: Pixels,
    }

    impl ScrollColumn {
        fn draw(&self, cx: &mut VisualTestContext, heights: &[Pixels]) {
            let rows = Rc::new(RefCell::new(Vec::new()));
            let viewport = size(px(100.), self.height);
            cx.draw(self.origin, viewport, |_, cx| {
                let column = div()
                    .id("rows")
                    .size_full()
                    .flex()
                    .flex_col()
                    .gap(self.gap)
                    .py(self.padding)
                    .border(self.border)
                    .overflow_y_scroll()
                    .track_scroll(&self.handle)
                    .children(heights.iter().map(|&height| {
                        let rows = rows.clone();
                        canvas(
                            move |bounds, _, _| rows.borrow_mut().push(bounds),
                            |_, _, _, _| {},
                        )
                        .flex_none()
                        .h(height)
                        .w_full()
                    }));
                ScrollView::wrap(column, cx)
            });
            let handle = &self.handle;
            assert_eq!(handle.bounds(), Bounds::new(self.origin, viewport));
            assert_eq!(handle.children_count(), heights.len());
            assert_eq!(handle.bounds_for_item(heights.len()), None);
            let rows = rows.take();
            assert_eq!(rows.len(), heights.len());
            for (index, row) in rows.iter().enumerate() {
                let mut bounds = handle.bounds_for_item(index).unwrap();
                bounds.origin += handle.offset();
                assert_eq!(*row, bounds);
                assert_eq!(row.size.height, heights[index]);
            }
            let visible = |row: &Bounds<Pixels>| {
                row.size.height > px(0.)
                    && row.bottom() > self.origin.y
                    && row.top() < self.origin.y + self.height
            };
            if let Some(first) = rows.iter().position(visible) {
                let last = rows.iter().rposition(visible).unwrap();
                assert_eq!(
                    handle.logical_scroll_top(),
                    (first, rows[first].top() - self.origin.y)
                );
                assert_eq!(
                    handle.logical_scroll_bottom(),
                    (last, rows[last].bottom() - self.origin.y - self.height)
                );
            } else {
                assert_eq!(handle.logical_scroll_top(), (0, px(0.)));
                assert_eq!(handle.logical_scroll_bottom(), (0, px(0.)));
            }
        }
    }

    #[gpui::property_test]
    fn scroll_handle_matches_uniform_list(
        cx: &mut TestAppContext,
        #[strategy = 1..40usize] count: usize,
        #[strategy = 1..40u16] height: u16,
        #[strategy = 1..120u16] viewport: u16,
        target: proptest::sample::Index,
    ) {
        let cx = cx.add_empty_window();
        let list = UniformListScrollHandle::new();
        let uniform = list.0.borrow().base_handle.clone();
        let column = ScrollColumn {
            height: px(f32::from(viewport)),
            ..Default::default()
        };
        let explicit = &column.handle;
        let row = px(f32::from(height));
        let rows = vec![row; count];
        let target = target.index(count);
        let draw = |cx: &mut VisualTestContext| {
            column.draw(cx, &rows);
            cx.draw(column.origin, size(px(100.), column.height), |_, cx| {
                let list = uniform_list("list", count, move |range, _, _| {
                    range.map(|_| div().h(row).w_full()).collect()
                })
                .track_scroll(&list)
                .size_full();
                ScrollView::wrap(list, cx)
            });
            assert_eq!(explicit.bounds(), uniform.bounds());
            assert_eq!(explicit.max_offset(), uniform.max_offset());
            assert_eq!(explicit.offset(), uniform.offset());
            assert_eq!(explicit.children_count(), uniform.children_count());
            for index in 0..=count {
                assert_eq!(
                    explicit.bounds_for_item(index),
                    uniform.bounds_for_item(index)
                );
            }
            assert_eq!(explicit.logical_scroll_top(), uniform.logical_scroll_top());
            assert_eq!(
                explicit.logical_scroll_bottom(),
                uniform.logical_scroll_bottom()
            );
        };
        draw(cx);
        for handle in [explicit, &uniform] {
            handle.scroll_to_top_of_item(target);
        }
        draw(cx);
        for handle in [explicit, &uniform] {
            handle.scroll_to_item(count - 1 - target);
        }
        draw(cx);
    }

    #[gpui::property_test]
    fn scroll_handle_tracks_variable_rows_across_layouts(
        cx: &mut TestAppContext,
        #[strategy = proptest::collection::vec(0..50u16, 1..20)] heights: Vec<u16>,
        #[strategy = 10..120u16] viewport: u16,
        #[strategy = 0..20u16] gap: u16,
        #[strategy = 0..5u16] padding: u16,
        #[strategy = 0..500u16] offset: u16,
    ) {
        let cx = cx.add_empty_window();
        let heights = heights
            .into_iter()
            .map(|h| px(f32::from(h)))
            .collect::<Vec<_>>();
        let mut column = ScrollColumn {
            height: px(f32::from(viewport)),
            gap: px(f32::from(gap)),
            padding: px(f32::from(padding)),
            ..Default::default()
        };
        let content = heights.iter().copied().sum::<Pixels>()
            + column.gap * (heights.len() - 1) as f32
            + column.padding * 2.;
        let mut distance = px(f32::from(offset));
        column.handle.set_offset(point(px(0.), -distance));
        for height in [column.height, column.height * 2., column.height] {
            column.height = height;
            column.draw(cx, &heights);
            let max = (content - height).max(px(0.));
            distance = distance.min(max);
            assert_eq!(column.handle.max_offset().y, max);
            assert_eq!(column.handle.offset().y, -distance);
            column.origin = point(px(7.), px(31.));
        }
    }

    #[gpui::test]
    fn scroll_handle_skips_rows_outside_the_viewport(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let column = ScrollColumn {
            origin: point(px(7.), px(31.)),
            height: px(20.),
            ..Default::default()
        };
        let handle = &column.handle;
        handle.set_offset(point(px(0.), px(-10.)));
        column.draw(cx, &[px(10.), px(0.), px(20.), px(0.), px(30.)]);
        assert_eq!(handle.logical_scroll_top(), (2, px(0.)));
        assert_eq!(handle.logical_scroll_bottom(), (2, px(0.)));
        column.draw(cx, &[]);
        assert_eq!(handle.offset().y, px(0.));
        column.draw(cx, &[px(0.), px(0.)]);
        let column = ScrollColumn {
            gap: px(20.),
            ..column
        };
        column.handle.set_offset(point(px(0.), px(-10.)));
        column.draw(cx, &[px(10.), px(10.)]);
    }

    #[gpui::test]
    fn scroll_handle_ignores_collapsed_rows_inside_gaps(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let column = ScrollColumn {
            height: px(23.),
            padding: px(2.),
            border: px(1.),
            gap: px(4.),
            ..Default::default()
        };
        let rows = [px(0.), px(10.), px(0.), px(20.), px(0.)];
        column.draw(cx, &rows);
        assert_eq!(column.handle.logical_scroll_top(), (1, px(7.)));
        assert_eq!(column.handle.logical_scroll_bottom(), (1, px(-6.)));
        column.handle.scroll_to_bottom();
        column.draw(cx, &rows);
    }

    #[gpui::test]
    fn scroll_handle_reveals_or_aligns_and_clamps_after_removal(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let column = ScrollColumn {
            height: px(40.),
            ..Default::default()
        };
        let handle = &column.handle;
        let rows = [px(10.), px(30.), px(20.), px(45.), px(25.)];
        handle.scroll_to_item(2);
        column.draw(cx, &rows);
        assert_eq!(handle.offset().y, px(-20.));
        handle.scroll_to_item(2);
        column.draw(cx, &rows);
        assert_eq!(handle.offset().y, px(-20.));
        handle.scroll_to_top_of_item(2);
        column.draw(cx, &rows);
        assert_eq!(handle.offset().y, px(-40.));
        handle.scroll_to_item(1);
        column.draw(cx, &rows);
        assert_eq!(handle.offset().y, px(-10.));
        handle.scroll_to_bottom();
        column.draw(cx, &rows[..4]);
        assert_eq!(handle.offset().y, px(-65.));
        column.draw(cx, &rows);
        assert_eq!(handle.offset().y, px(-65.));
        column.draw(cx, &rows[..3]);
        assert_eq!(handle.offset().y, px(-20.));
    }

    #[gpui::test]
    fn scroll_anchor_aligns_nested_target_without_drift(cx: &mut TestAppContext) {
        struct Nested {
            outer: ScrollHandle,
            inner: ScrollHandle,
            anchor: ScrollAnchor,
            target: Rc<Cell<Pixels>>,
        }

        impl Render for Nested {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let target = self.target.clone();
                let target = div()
                    .id("target")
                    .anchor_scroll(Some(self.anchor.clone()))
                    .child(
                        canvas(
                            move |bounds, _, _| target.set(bounds.top()),
                            |_, _, _, _| {},
                        )
                        .h(px(10.)),
                    );
                div()
                    .id("outer")
                    .size(px(100.))
                    .overflow_y_scroll()
                    .track_scroll(&self.outer)
                    .child(div().h(px(50.)))
                    .child(
                        div()
                            .id("inner")
                            .h(px(60.))
                            .overflow_y_scroll()
                            .track_scroll(&self.inner)
                            .child(div().h(px(80.)))
                            .child(div().pt(px(15.)).child(target))
                            .child(div().h(px(100.))),
                    )
                    .child(div().h(px(100.)))
            }
        }

        let outer = ScrollHandle::new();
        let inner = ScrollHandle::new();
        let anchor = ScrollAnchor::for_handle(inner.clone());
        let target = Rc::new(Cell::new(px(0.)));
        inner.set_offset(point(px(0.), px(-20.4)));
        let (_, cx) = cx.add_window_view(|_, _| Nested {
            outer: outer.clone(),
            inner: inner.clone(),
            anchor: anchor.clone(),
            target: target.clone(),
        });
        cx.simulate_scale_factor_change(1.);
        let window = cx.update(|window, _| window.window_handle());
        let platform = cx.test_window(window);
        for offset in [-25.4, -25.4, 0.] {
            outer.set_offset(point(px(0.), px(offset)));
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                anchor.scroll_to(window, cx);
            });
            platform.simulate_frame_request(Default::default());
            cx.run_until_parked();
            cx.update(|window, cx| window.draw(cx).clear(cx));
            assert_eq!(inner.bounds().top(), px(50. + offset.round()));
            assert_eq!(inner.offset().y, px(-95.));
            assert_eq!(target.get(), inner.bounds().top());
        }
    }

    #[gpui::test]
    fn scroll_handle_aligns_oversized_child_to_top_left(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let handle = ScrollHandle::new();
        let origin = point(px(7.), px(11.));
        handle.scroll_to_item(0);
        cx.draw(origin, size(px(80.), px(80.)), |_, cx| {
            let child = canvas(
                move |bounds, _, _| {
                    assert_eq!(bounds, Bounds::new(origin, size(px(200.), px(200.))))
                },
                |_, _, _, _| {},
            )
            .size(px(200.));
            let viewport = div()
                .id("viewport")
                .size_full()
                .overflow_scroll()
                .track_scroll(&handle)
                .pl(px(25.))
                .pt(px(35.))
                .child(child);
            ScrollView::wrap(viewport, cx)
        });
        assert_eq!(handle.offset(), point(px(-25.), px(-35.)));
    }

    #[test]
    fn long_press_shows_tooltip_until_touch_ends() {
        let (mut test_app, any_window, captured_active_tooltip) = create_tooltip_owner_test(None);
        let active_tooltip = captured_active_tooltip
            .borrow()
            .clone()
            .unwrap()
            .upgrade()
            .unwrap();
        let touch_id = TouchId(1);
        let touch_position = point(px(49.), px(10.));

        test_app
            .update_window(any_window, |_, window, cx| {
                window.dispatch_event(
                    TouchEvent {
                        timestamp: None,
                        id: touch_id,
                        phase: TouchPhase::Started,
                        position: touch_position,
                        predicted_position: None,
                        force: None,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();
        test_app
            .dispatcher
            .advance_clock(GestureTuning::default().long_press_duration + Duration::from_millis(1));
        test_app.run_until_parked();

        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::Visible { .. })
        ));

        let moved_position = point(px(55.), px(10.));
        test_app
            .update_window(any_window, |_, window, cx| {
                window.dispatch_event(
                    TouchEvent {
                        timestamp: None,
                        id: touch_id,
                        phase: TouchPhase::Moved,
                        position: moved_position,
                        predicted_position: None,
                        force: None,
                    }
                    .to_platform_input(),
                    cx,
                );
                window.draw(cx).clear(cx);
            })
            .unwrap();
        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::Visible { .. })
        ));

        test_app
            .update_window(any_window, |_, window, cx| {
                window.dispatch_event(
                    TouchEvent {
                        timestamp: None,
                        id: touch_id,
                        phase: TouchPhase::Ended,
                        position: moved_position,
                        predicted_position: None,
                        force: None,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();

        assert!(active_tooltip.borrow().is_none());
    }

    fn setup_tooltip_owner_test(
        show_delay_override: Option<Duration>,
    ) -> (
        TestAppContext,
        crate::AnyWindowHandle,
        CapturedActiveTooltip,
    ) {
        let (mut test_app, any_window, captured_active_tooltip) =
            create_tooltip_owner_test(show_delay_override);

        test_app
            .update_window(any_window, |_, window, cx| {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(10.), px(10.)),
                        modifiers: Default::default(),
                        pressed_button: None,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();

        test_app
            .update_window(any_window, |_, window, cx| {
                window.draw(cx).clear(cx);
            })
            .unwrap();

        (test_app, any_window, captured_active_tooltip)
    }

    fn create_tooltip_owner_test(
        show_delay_override: Option<Duration>,
    ) -> (
        TestAppContext,
        crate::AnyWindowHandle,
        CapturedActiveTooltip,
    ) {
        let mut test_app = TestAppContext::single();
        let captured_active_tooltip: CapturedActiveTooltip = Rc::new(RefCell::new(None));
        let window = test_app.add_window({
            let captured_active_tooltip = captured_active_tooltip.clone();
            move |_, _| TooltipOwner {
                captured_active_tooltip,
                show_delay_override,
                target_top: px(0.),
                clip_height: None,
                hoverable: false,
            }
        });
        let any_window = window.into();

        test_app
            .update_window(any_window, |_, window, cx| {
                window.draw(cx).clear(cx);
            })
            .unwrap();

        (test_app, any_window, captured_active_tooltip)
    }

    #[test]
    fn tooltip_waiting_for_show_is_released_when_its_owner_disappears() {
        let (mut test_app, any_window, captured_active_tooltip) = setup_tooltip_owner_test(None);

        let weak_active_tooltip = captured_active_tooltip.borrow().clone().unwrap();
        let active_tooltip = weak_active_tooltip.upgrade().unwrap();
        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::WaitingForShow { .. })
        ));

        test_app
            .update_window(any_window, |_, window, _| {
                window.remove_window();
            })
            .unwrap();
        test_app.run_until_parked();
        drop(active_tooltip);

        assert!(weak_active_tooltip.upgrade().is_none());
    }

    #[test]
    fn tooltip_respects_custom_show_delay() {
        let extra_delay = Duration::from_secs(1);
        let show_delay_override = DEFAULT_TOOLTIP_SHOW_DELAY + extra_delay;
        let (test_app, _any_window, captured_active_tooltip) =
            setup_tooltip_owner_test(Some(show_delay_override));

        let weak_active_tooltip = captured_active_tooltip.borrow().clone().unwrap();
        let active_tooltip = weak_active_tooltip.upgrade().unwrap();

        test_app
            .dispatcher
            .advance_clock(DEFAULT_TOOLTIP_SHOW_DELAY);
        test_app.run_until_parked();

        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::WaitingForShow { .. })
        ));

        test_app.dispatcher.advance_clock(extra_delay);
        test_app.run_until_parked();

        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::Visible { .. })
        ));
    }

    #[test]
    fn tooltip_is_released_when_its_owner_disappears() {
        let (mut test_app, any_window, captured_active_tooltip) = setup_tooltip_owner_test(None);

        let weak_active_tooltip = captured_active_tooltip.borrow().clone().unwrap();
        let active_tooltip = weak_active_tooltip.upgrade().unwrap();

        test_app
            .dispatcher
            .advance_clock(DEFAULT_TOOLTIP_SHOW_DELAY);
        test_app.run_until_parked();

        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::Visible { .. })
        ));

        test_app
            .update_window(any_window, |_, window, _| {
                window.remove_window();
            })
            .unwrap();
        test_app.run_until_parked();
        drop(active_tooltip);

        assert!(weak_active_tooltip.upgrade().is_none());
    }

    #[test]
    fn tooltip_waiting_for_show_is_cancelled_by_scroll() {
        let (mut test_app, any_window, captured_active_tooltip) = setup_tooltip_owner_test(None);

        let weak_active_tooltip = captured_active_tooltip.borrow().clone().unwrap();
        let active_tooltip = weak_active_tooltip.upgrade().unwrap();
        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::WaitingForShow { .. })
        ));

        test_app
            .update_window(any_window, |_, window, cx| {
                window.dispatch_event(
                    ScrollEvent {
                        position: point(px(10.), px(10.)),
                        delta: ScrollDelta::Lines(point(0., -1.)),
                        ..Default::default()
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();

        assert!(active_tooltip.borrow().is_none());

        test_app
            .dispatcher
            .advance_clock(DEFAULT_TOOLTIP_SHOW_DELAY);
        test_app.run_until_parked();

        assert!(active_tooltip.borrow().is_none());
    }

    #[test]
    fn tooltip_hides_when_parent_clips_the_pointer() {
        let (mut test_app, any_window, captured_active_tooltip) = setup_tooltip_owner_test(None);
        test_app
            .dispatcher
            .advance_clock(DEFAULT_TOOLTIP_SHOW_DELAY);
        test_app.run_until_parked();

        let active_tooltip = captured_active_tooltip
            .borrow()
            .as_ref()
            .unwrap()
            .upgrade()
            .unwrap();
        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::Visible { .. })
        ));

        test_app
            .update_window(any_window, |root_view, window, cx| {
                root_view
                    .downcast::<TooltipOwner>()
                    .unwrap()
                    .update(cx, |owner, _| owner.clip_height = Some(px(5.)));
                window.draw(cx).clear(cx);
            })
            .unwrap();
        assert!(active_tooltip.borrow().is_none());
    }

    #[test]
    fn pending_hoverable_tooltip_does_not_show_after_target_moves() {
        let (mut test_app, any_window, captured_active_tooltip) = create_tooltip_owner_test(None);
        test_app
            .update_window(any_window, |root_view, window, cx| {
                root_view
                    .downcast::<TooltipOwner>()
                    .unwrap()
                    .update(cx, |owner, _| owner.hoverable = true);
                window.draw(cx).clear(cx);
                window.simulate_mouse_move(point(px(10.), px(10.)), cx);
            })
            .unwrap();
        let weak_active_tooltip = captured_active_tooltip.borrow().clone().unwrap();
        let active_tooltip = weak_active_tooltip.upgrade().unwrap();
        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::WaitingForShow { .. })
        ));

        test_app
            .update_window(any_window, |root_view, window, cx| {
                root_view
                    .downcast::<TooltipOwner>()
                    .unwrap()
                    .update(cx, |owner, _| owner.target_top = px(100.));
                window.draw(cx).clear(cx);
            })
            .unwrap();
        test_app
            .dispatcher
            .advance_clock(DEFAULT_TOOLTIP_SHOW_DELAY);
        test_app.run_until_parked();
        test_app
            .update_window(any_window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        assert!(active_tooltip.borrow().is_none());
    }

    #[test]
    fn tooltip_hides_after_mouse_leaves_origin() {
        let (mut test_app, any_window, captured_active_tooltip) = setup_tooltip_owner_test(None);

        let weak_active_tooltip = captured_active_tooltip.borrow().clone().unwrap();
        let active_tooltip = weak_active_tooltip.upgrade().unwrap();

        test_app
            .dispatcher
            .advance_clock(DEFAULT_TOOLTIP_SHOW_DELAY);
        test_app.run_until_parked();

        assert!(matches!(
            active_tooltip.borrow().as_ref(),
            Some(ActiveTooltip::Visible { .. })
        ));

        test_app
            .update_window(any_window, |_, window, cx| {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(75.), px(75.)),
                        modifiers: Default::default(),
                        pressed_button: None,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();

        assert!(active_tooltip.borrow().is_none());
    }

    struct MouseDownOutOwner {
        mouse_down_out_count: Rc<RefCell<usize>>,
    }

    impl Render for MouseDownOutOwner {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let mouse_down_out_count = self.mouse_down_out_count.clone();
            div()
                .size_full()
                .child(div().id("target").w(px(50.)).h(px(50.)).on_mouse_down_out(
                    move |_, _, _| {
                        *mouse_down_out_count.borrow_mut() += 1;
                    },
                ))
        }
    }

    #[test]
    fn mouse_down_out_is_suppressed_while_window_prompt_is_active() {
        let mut test_app = TestAppContext::single();
        let mouse_down_out_count = Rc::new(RefCell::new(0));
        let window = test_app.add_window({
            let mouse_down_out_count = mouse_down_out_count.clone();
            move |_, _| MouseDownOutOwner {
                mouse_down_out_count,
            }
        });
        let any_window: AnyWindowHandle = window.into();

        fn dispatch_mouse_down_outside_target(
            test_app: &mut TestAppContext,
            any_window: AnyWindowHandle,
        ) {
            test_app
                .update_window(any_window, |_, window, cx| {
                    window.dispatch_event(
                        MouseDownEvent {
                            position: point(px(75.), px(75.)),
                            button: MouseButton::Left,
                            modifiers: Default::default(),
                            click_count: 1,
                            first_mouse: false,
                        }
                        .to_platform_input(),
                        cx,
                    );
                })
                .unwrap();
        }

        test_app
            .update_window(any_window, |_, window, cx| {
                window.draw(cx).clear(cx);
            })
            .unwrap();

        dispatch_mouse_down_outside_target(&mut test_app, any_window);
        assert_eq!(
            *mouse_down_out_count.borrow(),
            1,
            "mouse down outside the element should fire mouse-down-out listeners"
        );

        test_app
            .update_window(any_window, |_, window, cx| {
                cx.set_prompt_builder(crate::fallback_prompt_renderer);
                let _receiver =
                    window.prompt(crate::PromptLevel::Warning, "message", None, &["Ok"], cx);
                assert!(window.has_active_prompt());
                window.draw(cx).clear(cx);
            })
            .unwrap();

        dispatch_mouse_down_outside_target(&mut test_app, any_window);
        assert_eq!(
            *mouse_down_out_count.borrow(),
            1,
            "mouse down over an active prompt should not fire mouse-down-out listeners"
        );
    }

    #[test]
    fn touch_tap_out_fires_once_after_release() {
        let mut test_app = TestAppContext::single();
        let mouse_down_out_count = Rc::new(RefCell::new(0));
        let window = test_app.add_window({
            let mouse_down_out_count = mouse_down_out_count.clone();
            move |_, _| MouseDownOutOwner {
                mouse_down_out_count,
            }
        });
        let any_window: AnyWindowHandle = window.into();

        test_app
            .update_window(any_window, |_, window, cx| {
                window.draw(cx).clear(cx);
                let started = TouchEvent {
                    timestamp: None,
                    id: TouchId(1),
                    phase: TouchPhase::Started,
                    position: point(px(75.), px(75.)),
                    force: None,
                    predicted_position: None,
                };
                window.dispatch_event(started.clone().to_platform_input(), cx);
                assert_eq!(*mouse_down_out_count.borrow(), 0);
                window.dispatch_event(
                    TouchEvent {
                        phase: TouchPhase::Ended,
                        ..started
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();

        assert_eq!(
            *mouse_down_out_count.borrow(),
            1,
            "a touch tap outside the element should use mouse-down-out listeners"
        );
    }

    #[crate::test]
    fn touch_pan_and_cancel_do_not_fire_mouse_down_out(cx: &mut TestAppContext) {
        let mouse_down_out_count = Rc::new(RefCell::new(0));
        let window = cx.add_window({
            let mouse_down_out_count = mouse_down_out_count.clone();
            move |_, _| MouseDownOutOwner {
                mouse_down_out_count,
            }
        });
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            for (id, samples) in [
                (
                    TouchId(1),
                    [
                        (TouchPhase::Started, 100.),
                        (TouchPhase::Moved, 75.),
                        (TouchPhase::Ended, 75.),
                    ],
                ),
                (
                    TouchId(2),
                    [
                        (TouchPhase::Started, 100.),
                        (TouchPhase::Moved, 100.),
                        (TouchPhase::Cancelled, 100.),
                    ],
                ),
            ] {
                for (phase, vertical_position) in samples {
                    window.dispatch_event(
                        TouchEvent {
                            timestamp: None,
                            id,
                            phase,
                            position: point(px(75.), px(vertical_position)),
                            predicted_position: None,
                            force: None,
                        }
                        .to_platform_input(),
                        cx,
                    );
                }
            }
        })
        .unwrap();
        assert_eq!(*mouse_down_out_count.borrow(), 0);
    }

    #[test]
    fn test_accessibility_id_builder_writes_author_id() {
        let mut element = div()
            .id("buffer-font-size")
            .accessibility_id("settings.buffer-font-size");
        let mut node = accesskit::Node::new(accesskit::Role::SpinButton);

        element.interactivity().write_a11y_info(&mut node);

        assert_eq!(node.author_id(), Some("settings.buffer-font-size"));
    }

    #[test]
    fn test_aria_disabled_builder_writes_disabled_flag() {
        let default_element = div().id("switch").role(accesskit::Role::Switch);
        let mut default_node = accesskit::Node::new(accesskit::Role::Switch);
        default_element.write_a11y_info(&mut default_node);
        assert!(!default_node.is_disabled());

        let disabled_element = div()
            .id("switch")
            .role(accesskit::Role::Switch)
            .aria_disabled(true);
        let mut disabled_node = accesskit::Node::new(accesskit::Role::Switch);
        disabled_element.write_a11y_info(&mut disabled_node);
        assert!(disabled_node.is_disabled());

        let reenabled_element = div()
            .id("switch")
            .role(accesskit::Role::Switch)
            .aria_disabled(true)
            .aria_disabled(false);
        let mut reenabled_node = accesskit::Node::new(accesskit::Role::Switch);
        reenabled_element.write_a11y_info(&mut reenabled_node);
        assert!(!reenabled_node.is_disabled());
    }

    #[test]
    fn test_write_a11y_info_string_and_numeric_properties() {
        let mut interactivity = Interactivity::default();
        interactivity.aria.author_id = Some("settings.buffer-font-size".into());
        interactivity.aria.label = Some("Buffer Font Size".into());
        interactivity.aria.value = Some("15".into());
        interactivity.aria.placeholder = Some("Search".into());
        interactivity.aria.numeric_value = Some(15.0);
        interactivity.aria.min_numeric_value = Some(6.0);
        interactivity.aria.max_numeric_value = Some(72.0);
        interactivity.aria.numeric_value_step = Some(1.0);

        let mut node = accesskit::Node::new(accesskit::Role::SpinButton);
        interactivity.write_a11y_info(&mut node);

        assert_eq!(node.author_id(), Some("settings.buffer-font-size"));
        assert_eq!(node.label(), Some("Buffer Font Size"));
        assert_eq!(node.value(), Some("15"));
        assert_eq!(node.placeholder(), Some("Search"));
        assert_eq!(node.numeric_value(), Some(15.0));
        assert_eq!(node.min_numeric_value(), Some(6.0));
        assert_eq!(node.max_numeric_value(), Some(72.0));
        assert_eq!(node.numeric_value_step(), Some(1.0));
    }

    #[test]
    fn test_write_a11y_info_position_and_size_of_set() {
        let first_item = div()
            .id("item-1")
            .role(accesskit::Role::ListItem)
            .aria_position_in_set(1);
        let mut first_node = accesskit::Node::new(accesskit::Role::ListItem);
        first_item.write_a11y_info(&mut first_node);
        assert_eq!(first_node.position_in_set(), Some(0));

        let third_item = div()
            .id("item-3")
            .role(accesskit::Role::ListItem)
            .aria_position_in_set(3);
        let mut third_node = accesskit::Node::new(accesskit::Role::ListItem);
        third_item.write_a11y_info(&mut third_node);
        assert_eq!(third_node.position_in_set(), Some(2));

        let zero_item = div()
            .id("item-0")
            .role(accesskit::Role::ListItem)
            .aria_position_in_set(0);
        let mut zero_node = accesskit::Node::new(accesskit::Role::ListItem);
        zero_item.write_a11y_info(&mut zero_node);
        assert_eq!(zero_node.position_in_set(), None);

        let list = div()
            .id("task-list")
            .role(accesskit::Role::List)
            .aria_size_of_set(3);
        let mut list_node = accesskit::Node::new(accesskit::Role::List);
        list.write_a11y_info(&mut list_node);
        assert_eq!(list_node.size_of_set(), Some(3));
    }

    /// Two focusable, clickable elements ("a" and "b") used to exercise the
    /// Enter/Space -> synthesized click press/release pairing.
    struct KeyboardActivationTest {
        focus_a: FocusHandle,
        focus_b: FocusHandle,
        clicks: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for KeyboardActivationTest {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let clicks_a = self.clicks.clone();
            let clicks_b = self.clicks.clone();
            div()
                .size_full()
                .child(
                    div()
                        .id("a")
                        .w(px(50.))
                        .h(px(50.))
                        .track_focus(&self.focus_a)
                        .on_click(move |_, _, _| clicks_a.borrow_mut().push("a")),
                )
                .child(
                    div()
                        .id("b")
                        .w(px(50.))
                        .h(px(50.))
                        .track_focus(&self.focus_b)
                        .on_click(move |_, _, _| clicks_b.borrow_mut().push("b")),
                )
        }
    }

    fn setup_keyboard_activation_test() -> (
        TestAppContext,
        AnyWindowHandle,
        Rc<RefCell<Vec<&'static str>>>,
        FocusHandle,
        FocusHandle,
    ) {
        let mut cx = TestAppContext::single();
        let (focus_a, focus_b) = cx.update(|cx| (cx.focus_handle(), cx.focus_handle()));
        let clicks: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let focus_a = focus_a.clone();
            let focus_b = focus_b.clone();
            let clicks = clicks.clone();
            move |_, _| KeyboardActivationTest {
                focus_a,
                focus_b,
                clicks,
            }
        });
        (cx, window.into(), clicks, focus_a, focus_b)
    }

    /// Move focus to `handle`, flush effects, then paint so the newly focused
    /// element registers its key handlers for the next dispatched event.
    fn focus_and_draw(cx: &mut TestAppContext, window: AnyWindowHandle, handle: &FocusHandle) {
        cx.update_window(window, |_, window, cx| window.focus(handle, cx))
            .unwrap();
        cx.run_until_parked();
        cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
    }

    struct PressStateTestView;

    impl Render for PressStateTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            div().size_full().child(
                div()
                    .id("press-target")
                    .size(px(20.))
                    .bg(crate::black())
                    .hover(|style| style.bg(crate::green()))
                    .active(|style| style.bg(crate::yellow())),
            )
        }
    }

    /// Draws the window and returns the background the press target was painted with.
    fn press_target_background(
        cx: &mut TestAppContext,
        window: AnyWindowHandle,
    ) -> crate::Background {
        cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            let scene = &window.rendered_frame.scene;
            let mut painted = crate::Scene::default();
            painted.replay(0..scene.len(), scene);
            painted.finish();
            let width = crate::ScaledPixels::from(20. * window.scale_factor());
            let targets = painted
                .quads
                .iter()
                .filter(|quad| quad.bounds.size.width == width)
                .map(|quad| quad.background)
                .collect::<Vec<_>>();
            assert_eq!(targets.len(), 1, "one quad paints the press target");
            targets[0]
        })
        .unwrap()
    }

    /// Entering an element with hover styling notifies its view, a press on it
    /// marks it active, and a mouse up clears that, through the listeners such
    /// elements register every frame.
    #[gpui::test]
    fn hover_and_press_listeners_drive_hover_and_active_styles(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| PressStateTestView);
        let window = AnyWindowHandle::from(window);
        let inside = point(px(10.), px(10.));
        cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.simulate_mouse_move(point(px(100.), px(100.)), cx);
        })
        .unwrap();
        assert_eq!(
            press_target_background(cx, window),
            crate::Background::from(crate::black())
        );

        let notified = cx
            .update_window(window, |_, window, cx| {
                window.simulate_mouse_move(inside, cx);
                window.invalidator.is_dirty()
            })
            .unwrap();
        assert!(notified, "entering the element notifies its view");
        assert_eq!(
            press_target_background(cx, window),
            crate::Background::from(crate::green())
        );

        cx.update_window(window, |_, window, cx| {
            window.dispatch_event(
                MouseDownEvent {
                    position: inside,
                    button: MouseButton::Left,
                    click_count: 1,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
        })
        .unwrap();
        assert_eq!(
            press_target_background(cx, window),
            crate::Background::from(crate::yellow())
        );

        cx.update_window(window, |_, window, cx| {
            window.dispatch_event(
                MouseUpEvent {
                    position: inside,
                    button: MouseButton::Left,
                    click_count: 1,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
        })
        .unwrap();
        assert_eq!(
            press_target_background(cx, window),
            crate::Background::from(crate::green())
        );
    }

    fn key_down(cx: &mut TestAppContext, window: AnyWindowHandle, key: &str) {
        let os = cx.read(|cx| cx.platform_info().os);
        let keystroke = Keystroke::parse_with_os(key, os).unwrap();
        cx.update_window(window, |_, window, cx| {
            window.dispatch_event(
                KeyDownEvent {
                    keystroke,
                    is_held: false,
                    prefer_character_input: false,
                }
                .to_platform_input(),
                cx,
            );
        })
        .unwrap();
    }

    fn key_up(cx: &mut TestAppContext, window: AnyWindowHandle, key: &str) {
        let os = cx.read(|cx| cx.platform_info().os);
        let keystroke = Keystroke::parse_with_os(key, os).unwrap();
        cx.update_window(window, |_, window, cx| {
            window.dispatch_event(KeyUpEvent { keystroke }.to_platform_input(), cx);
        })
        .unwrap();
    }

    /// A key press or auto-repeat between mouse down and mouse up must not cancel the click.
    #[test]
    fn key_down_does_not_cancel_mouse_click() {
        for is_held in [false, true] {
            let (mut cx, window, clicks, _focus_a, _focus_b) = setup_keyboard_activation_test();

            cx.update_window(window, |_, window, cx| {
                window.draw(cx).clear(cx);
                let position = point(px(10.), px(10.));
                window.simulate_mouse_move(position, cx);
                window.dispatch_event(
                    MouseDownEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }
                    .to_platform_input(),
                    cx,
                );
                window.dispatch_event(
                    KeyDownEvent {
                        keystroke: Keystroke::parse("a").expect("valid keystroke"),
                        is_held,
                        prefer_character_input: false,
                    }
                    .to_platform_input(),
                    cx,
                );
                window.dispatch_event(
                    MouseUpEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();

            assert_eq!(*clicks.borrow(), vec!["a"], "is_held: {is_held}");
        }
    }

    /// Pressing and releasing Enter on the same focused element fires a click.
    #[test]
    fn keyboard_activation_fires_click_on_same_element() {
        let (mut cx, window, clicks, focus_a, _focus_b) = setup_keyboard_activation_test();

        focus_and_draw(&mut cx, window, &focus_a);
        key_down(&mut cx, window, "enter");
        key_up(&mut cx, window, "enter");

        assert_eq!(*clicks.borrow(), vec!["a"]);
    }

    /// A key-down whose key-up lands on a *different* element (because focus
    /// moved in between) must not leak a synthesized click onto the newly
    /// focused element. This is the core regression: previously the key-up
    /// handler fired unconditionally on whatever was focused at key-up time.
    #[test]
    fn keyboard_activation_does_not_leak_across_focus_change() {
        let (mut cx, window, clicks, focus_a, focus_b) = setup_keyboard_activation_test();

        // Enter pressed while "a" is focused...
        focus_and_draw(&mut cx, window, &focus_a);
        key_down(&mut cx, window, "enter");

        // ...focus moves to "b" before the release (as a confirm action would)...
        focus_and_draw(&mut cx, window, &focus_b);
        key_up(&mut cx, window, "enter");

        // ...so neither element is clicked: "a" never saw the up, and "b"
        // never saw the down.
        assert!(clicks.borrow().is_empty(), "clicks: {:?}", clicks.borrow());
    }

    /// A keydown whose flag is left pending because focus moved away before
    /// the keyup must not fire a click when focus later *returns* to the same
    /// element (the menu trigger reopening case). The stamped focus generation
    /// no longer matches, so the stale pending state is ignored.
    #[test]
    fn keyboard_activation_does_not_leak_when_focus_returns() {
        let (mut cx, window, clicks, focus_a, focus_b) = setup_keyboard_activation_test();

        // Enter pressed on "a"...
        focus_and_draw(&mut cx, window, &focus_a);
        key_down(&mut cx, window, "enter");

        // ...focus leaves "a" before its keyup (so the pending state is never
        // consumed), then comes back to "a"...
        focus_and_draw(&mut cx, window, &focus_b);
        focus_and_draw(&mut cx, window, &focus_a);
        key_up(&mut cx, window, "enter");

        // ...and the now-stale pending keydown must not fire a click.
        assert!(clicks.borrow().is_empty(), "clicks: {:?}", clicks.borrow());
    }

    /// A non-activation key *released* during the press must cancel the pending
    /// activation. For the sequence escape-down, space-down, escape-up,
    /// space-up the space forms a clean down/up pair, but the intervening
    /// escape-up means this isn't a plain space activation, so no click fires.
    #[test]
    fn keyboard_activation_cleared_by_intervening_key_release() {
        let (mut cx, window, clicks, focus_a, _focus_b) = setup_keyboard_activation_test();

        focus_and_draw(&mut cx, window, &focus_a);
        key_down(&mut cx, window, "escape");
        key_down(&mut cx, window, "space");
        key_up(&mut cx, window, "escape");
        key_up(&mut cx, window, "space");

        assert!(clicks.borrow().is_empty(), "clicks: {:?}", clicks.borrow());
    }

    /// The flag is a single activation marker, not keyed by which activation
    /// key was used, so a Space down paired with an Enter up on the same
    /// element still fires a click.
    #[test]
    fn keyboard_activation_does_not_distinguish_space_and_enter() {
        let (mut cx, window, clicks, focus_a, _focus_b) = setup_keyboard_activation_test();

        focus_and_draw(&mut cx, window, &focus_a);
        key_down(&mut cx, window, "space");
        key_up(&mut cx, window, "enter");

        assert_eq!(*clicks.borrow(), vec!["a"]);
    }

    /// A non-activation key pressed between the activation down and up clears
    /// the pending flag, suppressing the click.
    #[test]
    fn keyboard_activation_cleared_by_intervening_keydown() {
        let (mut cx, window, clicks, focus_a, _focus_b) = setup_keyboard_activation_test();

        focus_and_draw(&mut cx, window, &focus_a);
        key_down(&mut cx, window, "enter");
        key_down(&mut cx, window, "a");
        key_up(&mut cx, window, "enter");

        assert!(clicks.borrow().is_empty(), "clicks: {:?}", clicks.borrow());
    }

    /// A modified Enter (e.g. cmd-enter) is not treated as an activation key,
    /// so it neither sets the pending flag nor fires a click on release.
    #[test]
    fn keyboard_activation_ignores_modified_keys() {
        let (mut cx, window, clicks, focus_a, _focus_b) = setup_keyboard_activation_test();

        focus_and_draw(&mut cx, window, &focus_a);
        key_down(&mut cx, window, "cmd-enter");
        key_up(&mut cx, window, "cmd-enter");

        assert!(clicks.borrow().is_empty(), "clicks: {:?}", clicks.borrow());
    }

    struct HoverRenderCountView {
        renders: Rc<Cell<usize>>,
    }

    impl Render for HoverRenderCountView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div().size_full().child(
                div()
                    .absolute()
                    .left(px(100.))
                    .top(px(100.))
                    .w(px(100.))
                    .h(px(100.))
                    .flex()
                    .group("hover-test-group")
                    .child(
                        // Deliberately no id: hover styling must still update
                        // through transition-triggered re-renders.
                        div()
                            .w(px(50.))
                            .h(px(100.))
                            .hover(|style| style.opacity(0.5)),
                    )
                    .child(
                        // Deliberately no id: group hover must notify only on
                        // group transitions, not on every mouse move inside
                        // the hovered group.
                        div()
                            .w(px(50.))
                            .h(px(100.))
                            .group_hover("hover-test-group", |style| style.opacity(0.5)),
                    ),
            )
        }
    }

    /// Hover and group-hover styles on elements without an id re-render the
    /// view exactly once per hover transition. Regression test for id-less
    /// `group_hover` elements re-rendering on every mouse move while their
    /// group was hovered (a full-window redraw per mouse event), and for
    /// id-less `hover` elements never triggering a re-render at all.
    #[gpui::test]
    fn hover_transitions_rerender_once_without_element_id(cx: &mut TestAppContext) {
        let renders: Rc<Cell<usize>> = Rc::new(Cell::new(0));
        let window = cx.open_window(size(px(400.), px(400.)), {
            let renders = renders.clone();
            move |_, _| HoverRenderCountView { renders }
        });
        cx.run_until_parked();

        let mut move_mouse = |x: f32, y: f32| {
            window
                .update(cx, |_, window, cx| {
                    window.dispatch_event(
                        PlatformInput::MouseMove(MouseMoveEvent {
                            position: point(px(x), px(y)),
                            pressed_button: None,
                            modifiers: Modifiers::default(),
                        }),
                        cx,
                    );
                })
                .unwrap();
            cx.run_until_parked();
        };

        // Prime input modality and mouse position outside the group.
        move_mouse(10., 10.);
        let base = renders.get();

        // Moving around outside the group does not re-render.
        move_mouse(20., 10.);
        move_mouse(30., 20.);
        assert_eq!(renders.get(), base, "moves outside the group re-rendered");

        // Entering the group (over the id-less hover child) re-renders once.
        move_mouse(110., 150.);
        assert_eq!(
            renders.get(),
            base + 1,
            "hover transition did not re-render exactly once"
        );

        // Moving within the hovered child/group does not re-render again.
        move_mouse(120., 150.);
        move_mouse(115., 160.);
        move_mouse(125., 145.);
        assert_eq!(
            renders.get(),
            base + 1,
            "moves inside the hovered group re-rendered"
        );

        // Crossing onto the group_hover child re-renders once (hover child
        // un-hovers); moving within it stays quiet.
        move_mouse(175., 150.);
        let after_cross = renders.get();
        assert!(
            after_cross > base + 1,
            "crossing between children did not re-render"
        );
        move_mouse(180., 155.);
        move_mouse(170., 160.);
        assert_eq!(
            renders.get(),
            after_cross,
            "moves inside the hovered group_hover child re-rendered"
        );

        // Leaving the group re-renders again.
        move_mouse(10., 10.);
        assert!(
            renders.get() > after_cross,
            "leaving the group did not re-render"
        );
    }

    struct HoverWidthView {
        group_hover: bool,
        measured_width: Rc<Cell<Pixels>>,
    }

    impl Render for HoverWidthView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let measured_width = self.measured_width.clone();
            let group_hover = self.group_hover;
            div().size_full().child(
                div()
                    .absolute()
                    .left(px(100.))
                    .top(px(100.))
                    .group("hover-width-group")
                    .on_children_prepainted(move |bounds, _, _| {
                        if let Some(first) = bounds.first() {
                            measured_width.set(first.size.width);
                        }
                    })
                    .child(
                        div()
                            .id("hover-width-target")
                            .w(px(50.))
                            .h(px(100.))
                            .when(!group_hover, |element| {
                                element.hover(|style| style.w(px(60.)))
                            })
                            .when(group_hover, |element| {
                                element.group_hover("hover-width-group", |style| style.w(px(60.)))
                            }),
                    ),
            )
        }
    }

    fn assert_hover_state_tracks_enter_and_leave_between_draws(
        group_hover: bool,
        cx: &mut TestAppContext,
    ) {
        let measured_width: Rc<Cell<Pixels>> = Rc::new(Cell::new(px(0.)));
        let window = cx.open_window(size(px(400.), px(400.)), {
            let measured_width = measured_width.clone();
            move |_, _| HoverWidthView {
                group_hover,
                measured_width,
            }
        });
        cx.run_until_parked();

        let mouse_move = |x: f32, y: f32| {
            PlatformInput::MouseMove(MouseMoveEvent {
                position: point(px(x), px(y)),
                pressed_button: None,
                modifiers: Modifiers::default(),
            })
        };

        window
            .update(cx, |_, window, cx| {
                window.dispatch_event(mouse_move(10., 10.), cx);
            })
            .unwrap();
        cx.run_until_parked();
        assert_eq!(measured_width.get(), px(50.));

        window
            .update(cx, |_, window, cx| {
                window.dispatch_event(mouse_move(125., 150.), cx);
                window.dispatch_event(mouse_move(10., 10.), cx);
            })
            .unwrap();
        cx.run_until_parked();
        assert_eq!(
            measured_width.get(),
            px(50.),
            "a leave dispatched against the same frame as the enter was missed"
        );

        window
            .update(cx, |_, window, cx| {
                window.dispatch_event(mouse_move(125., 150.), cx);
            })
            .unwrap();
        cx.run_until_parked();
        assert_eq!(measured_width.get(), px(60.));
    }

    /// A fast sweep can deliver the enter and the leave against the same
    /// rendered frame (mouse events outpace redraws). The listener must diff
    /// each event against the last observed state, not a snapshot frozen at
    /// paint time: with a frozen snapshot the leave compares equal to it and
    /// is dropped, stranding the layout-time hover flag until the element
    /// happens to repaint. Regression test for hover styling sticking to
    /// transcript rows while sweeping the mouse across them quickly.
    #[gpui::test]
    fn hover_state_tracks_enter_and_leave_between_draws(cx: &mut TestAppContext) {
        assert_hover_state_tracks_enter_and_leave_between_draws(false, cx);
    }

    #[gpui::test]
    fn group_hover_state_tracks_enter_and_leave_between_draws(cx: &mut TestAppContext) {
        assert_hover_state_tracks_enter_and_leave_between_draws(true, cx);
    }

    /// Two sibling tab groups, each a focusable container that is *not* itself a
    /// tab stop and holds a single tab stop. Mirrors how the title bar and
    /// status bar expose their controls as ARIA toolbars.
    struct TabGroupFocus {
        group_a: FocusHandle,
        item_a: FocusHandle,
        group_b: FocusHandle,
        item_b: FocusHandle,
    }

    impl Render for TabGroupFocus {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            fn group(container: &FocusHandle, item: &FocusHandle) -> Div {
                div()
                    .track_focus(container)
                    .tab_group()
                    .child(div().track_focus(item))
            }
            div()
                .child(group(&self.group_a, &self.item_a))
                .child(group(&self.group_b, &self.item_b))
        }
    }

    /// Focusing a tab-group container and pressing Tab (`focus_next`) must move
    /// focus to the first tab stop *inside that container*, as documented on
    /// [`InteractiveElement::tab_stop`].
    #[test]
    fn focus_next_from_tab_group_container_enters_that_group() {
        let mut cx = TestAppContext::single();
        let (group_a, item_a, group_b, item_b) = cx.update(|cx| {
            (
                cx.focus_handle(),
                cx.focus_handle().tab_stop(true),
                cx.focus_handle(),
                cx.focus_handle().tab_stop(true),
            )
        });
        let window: AnyWindowHandle = cx
            .add_window({
                let (group_a, item_a, group_b, item_b) =
                    (group_a, item_a, group_b.clone(), item_b.clone());
                move |_, _| TabGroupFocus {
                    group_a,
                    item_a,
                    group_b,
                    item_b,
                }
            })
            .into();
        cx.update_window(window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        // Focus the *second* group's container, then advance like Tab would.
        let focused = cx
            .update_window(window, |_, window, cx| {
                window.focus(&group_b, cx);
                window.focus_next(cx);
                window.focused(cx).map(|handle| handle.id)
            })
            .unwrap();

        assert_eq!(focused, Some(item_b.id));
    }

    #[gpui::test]
    fn tracked_focus_tab_order_uses_focus_handle_settings(cx: &mut TestAppContext) {
        struct TrackedTabOrder([FocusHandle; 3]);

        impl Render for TrackedTabOrder {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut Context<Self>,
            ) -> impl IntoElement {
                let [second, skipped, first] = &self.0;
                div()
                    .child(div().id("second").track_focus(second).tab_index(0))
                    .child(div().id("skipped").track_focus(skipped).tab_stop(true))
                    .child(div().id("first").track_focus(first).tab_index(2))
            }
        }

        let (view, cx) = cx.add_window_view(|_, cx| {
            TrackedTabOrder([
                cx.focus_handle().tab_index(2).tab_stop(true),
                cx.focus_handle().tab_index(1).tab_stop(false),
                cx.focus_handle().tab_index(0).tab_stop(true),
            ])
        });

        cx.update(|window, cx| {
            let [second, skipped, first] = view.read(cx).0.clone();
            window.draw(cx).clear(cx);

            for expected in [&first, &second, &first] {
                window.focus_next(cx);
                assert_eq!(window.focused(cx).as_ref(), Some(expected));
            }
            window.focus_prev(cx);
            assert_eq!(window.focused(cx).as_ref(), Some(&second));

            window.focus(&skipped, cx);
            window.focus_next(cx);
            assert_eq!(window.focused(cx).as_ref(), Some(&second));
        });
    }

    #[gpui::test]
    fn test_fractional_padding_does_not_make_a_fitting_container_scrollable(
        cx: &mut TestAppContext,
    ) {
        struct PaddedContainer {
            scroll_handle: ScrollHandle,
        }

        impl Render for PaddedContainer {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut Context<Self>,
            ) -> impl IntoElement {
                // 4.25px of padding snaps to 4px in layout, so a 42px child
                // fits the 50px box exactly.
                div().size_full().child(
                    div()
                        .id("container")
                        .h(px(50.))
                        .w(px(100.))
                        .py(px(4.25))
                        .overflow_y_scroll()
                        .track_scroll(&self.scroll_handle)
                        .child(div().w_full().h(px(42.))),
                )
            }
        }

        let scroll_handle = ScrollHandle::new();
        let window: AnyWindowHandle = cx
            .add_window({
                let scroll_handle = scroll_handle.clone();
                move |_, _| PaddedContainer { scroll_handle }
            })
            .into();
        cx.update_window(window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        assert_eq!(scroll_handle.max_offset().y, px(0.));
    }

    #[gpui::test]
    fn test_scrolls_to_an_item_requested_before_the_first_frame(cx: &mut TestAppContext) {
        struct Strip {
            scroll_handle: ScrollHandle,
        }

        impl Render for Strip {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut Context<Self>,
            ) -> impl IntoElement {
                div().size_full().child(
                    div()
                        .id("strip")
                        .flex()
                        .h(px(20.))
                        .w(px(100.))
                        .overflow_x_scroll()
                        .track_scroll(&self.scroll_handle)
                        .children((0..5).map(|_| div().flex_none().w(px(40.)).h_full())),
                )
            }
        }

        // The handle has never been drawn, so it knows neither its element's
        // bounds nor that the element scrolls.
        let scroll_handle = ScrollHandle::new();
        scroll_handle.scroll_to_item(4);
        let window: AnyWindowHandle = cx
            .add_window({
                let scroll_handle = scroll_handle.clone();
                move |_, _| Strip { scroll_handle }
            })
            .into();
        cx.update_window(window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        // Five 40px items in a 100px strip: the last one ends at 200px.
        assert_eq!(scroll_handle.offset().x, px(-100.));
    }

    #[gpui::test]
    fn test_a_scroll_container_that_resizes_or_moves_tells_what_read_its_handle(
        cx: &mut TestAppContext,
    ) {
        struct Frame {
            scroll_handle: ScrollHandle,
            left: Rc<Cell<Pixels>>,
            width: Rc<Cell<Pixels>>,
        }

        impl Render for Frame {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut Context<Self>,
            ) -> impl IntoElement {
                div().size_full().child(
                    div()
                        .id("scroller")
                        .ml(self.left.get())
                        .h(px(20.))
                        .w(self.width.get())
                        .overflow_x_scroll()
                        .track_scroll(&self.scroll_handle),
                )
            }
        }

        let scroll_handle = ScrollHandle::new();
        let left = Rc::new(Cell::new(px(0.)));
        let width = Rc::new(Cell::new(px(100.)));
        let window: AnyWindowHandle = cx
            .add_window({
                let (scroll_handle, left, width) =
                    (scroll_handle.clone(), left.clone(), width.clone());
                move |_, _| Frame {
                    scroll_handle,
                    left,
                    width,
                }
            })
            .into();
        let mut draw = || {
            cx.update_window(window, |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx)
            })
            .unwrap();
            let state = scroll_handle.0.borrow();
            (state.version.get(), state.placement.get())
        };
        draw();
        let (version, placement) = draw();

        // Nothing scrolls and the content still fits, so only the bounds
        // the handle remembers from the last frame tell the two apart.
        width.set(px(60.));
        let (resized_version, resized_placement) = draw();
        assert_ne!(resized_version, version);
        assert_eq!(resized_placement, placement);

        left.set(px(30.));
        let (moved_version, moved_placement) = draw();
        assert_eq!(moved_version, resized_version);
        assert_ne!(moved_placement, resized_placement);
    }

    #[gpui::test]
    fn active_styles_apply_to_elements_without_other_mouse_interactivity(cx: &mut TestAppContext) {
        struct View {
            element_width: Rc<Cell<Pixels>>,
            group_width: Rc<Cell<Pixels>>,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let element_width = self.element_width.clone();
                let group_width = self.group_width.clone();
                div()
                    .size_full()
                    .child(
                        div()
                            .id("active-target")
                            .size(px(10.))
                            .active(|style| style.size(px(20.)))
                            .child(canvas(
                                move |bounds, _, _| element_width.set(bounds.size.width),
                                |_, _, _, _| {},
                            )),
                    )
                    .child(
                        div()
                            .id("button")
                            .group("button")
                            .size(px(50.))
                            .on_click(|_, _, _| {})
                            .child(
                                div()
                                    .id("icon")
                                    .size(px(10.))
                                    .group_active("button", |style| style.size(px(30.)))
                                    .child(canvas(
                                        move |bounds, _, _| group_width.set(bounds.size.width),
                                        |_, _, _, _| {},
                                    )),
                            ),
                    )
            }
        }

        let element_width = Rc::new(Cell::new(px(0.)));
        let group_width = Rc::new(Cell::new(px(0.)));
        let window = AnyWindowHandle::from(cx.add_window({
            let element_width = element_width.clone();
            let group_width = group_width.clone();
            move |_, _| View {
                element_width,
                group_width,
            }
        }));
        cx.update_window(window, |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        let press = |cx: &mut TestAppContext, position: Point<Pixels>| {
            cx.update_window(window, |_, window, cx| {
                window.dispatch_event(
                    MouseDownEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }
                    .to_platform_input(),
                    cx,
                );
                window.draw(cx).clear(cx);
            })
            .unwrap();
        };
        let release = |cx: &mut TestAppContext, position: Point<Pixels>| {
            cx.update_window(window, |_, window, cx| {
                window.dispatch_event(
                    MouseUpEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    }
                    .to_platform_input(),
                    cx,
                );
                window.draw(cx).clear(cx);
            })
            .unwrap();
        };

        // Inside the button, outside both 10px targets.
        press(cx, point(px(30.), px(30.)));
        assert_eq!(
            group_width.get(),
            px(30.),
            "group active style while pressed"
        );
        release(cx, point(px(30.), px(30.)));
        assert_eq!(group_width.get(), px(10.));

        press(cx, point(px(5.), px(5.)));
        assert_eq!(element_width.get(), px(20.), "active style while pressed");
        release(cx, point(px(5.), px(5.)));
        assert_eq!(element_width.get(), px(10.));
    }

    struct ContentSizedGrid;

    impl Render for ContentSizedGrid {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let widths = [px(100.), px(200.), px(50.)];
            div().size_full().child(
                div()
                    .w_full()
                    .grid()
                    .grid_cols_max_content(widths.len() as u16)
                    .children(widths.into_iter().enumerate().map(|(index, width)| {
                        div()
                            .debug_selector(move || format!("cell-{index}"))
                            .w(width)
                            .h(px(10.))
                    })),
            )
        }
    }

    #[gpui::test]
    fn grid_cols_max_content_sizes_columns_to_their_content(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| ContentSizedGrid);
        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        let mut bounds = |selector: &'static str| {
            cx.update_window(window.into(), |_, window, _| {
                window.rendered_frame.debug_bounds.get(selector).copied()
            })
            .unwrap()
            .unwrap_or_else(|| panic!("{selector} was not rendered"))
        };

        assert_eq!(bounds("cell-0").origin.x, px(0.));
        assert_eq!(bounds("cell-1").origin.x, px(100.));
        assert_eq!(bounds("cell-2").origin.x, px(300.));
    }

    struct NestedScrollers {
        outer: ScrollHandle,
        inner: ScrollHandle,
        chain_at_bounds_only: bool,
    }

    impl Render for NestedScrollers {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("outer")
                .size(px(100.))
                .overflow_scroll()
                .track_scroll(&self.outer)
                .child(
                    div()
                        .id("inner")
                        .w(px(100.))
                        .h(px(50.))
                        .overflow_scroll()
                        .track_scroll(&self.inner)
                        .when(self.chain_at_bounds_only, |this| {
                            this.propagate_scroll_at_bounds_only()
                        })
                        // Twice the inner viewport's height, so the inner has room to scroll.
                        .child(div().w(px(100.)).h(px(100.))),
                )
                // Taller than the outer viewport, so the outer has room too.
                .child(div().w(px(100.)).h(px(400.)))
        }
    }

    /// Wheels twice over the nested scroller: enough to exhaust the inner's 50px of travel,
    /// then once more. Returns (inner offset, outer offset).
    fn scroll_nested(
        cx: &mut TestAppContext,
        chain_at_bounds_only: bool,
        wheels: usize,
    ) -> (Pixels, Pixels) {
        let cx = cx.add_empty_window();
        let outer = ScrollHandle::new();
        let inner = ScrollHandle::new();
        let (view_outer, view_inner) = (outer.clone(), inner.clone());
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| NestedScrollers {
                outer: view_outer,
                inner: view_inner,
                chain_at_bounds_only,
            })
            .into_any_element()
        });

        for _ in 0..wheels {
            cx.simulate_event(ScrollEvent {
                position: point(px(10.), px(10.)),
                delta: ScrollDelta::Pixels(point(px(0.), px(-40.))),
                ..Default::default()
            });
        }

        (inner.offset().y, outer.offset().y)
    }

    struct OwnHandlerScroller {
        handle: ScrollHandle,
    }

    impl Render for OwnHandlerScroller {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("own")
                .size(px(100.))
                .overflow_scroll()
                .track_scroll(&self.handle)
                .on_scroll(|_, _, cx| cx.stop_propagation())
                .child(div().w(px(100.)).h(px(400.)))
        }
    }

    /// The built-in scroll listener is registered ahead of the element's own handlers, so
    /// bubble dispatch (reverse registration order) gives `on_scroll_wheel` first refusal: a
    /// handler that stops propagation prevents the scroll rather than observing one that
    /// already happened. Upstream registers them the other way round; nested-scroll chaining
    /// and the embedder's scroll routing both depend on this order, so it is pinned here.
    #[gpui::test]
    fn test_own_scroll_wheel_handler_runs_before_the_builtin_scroll(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let handle = ScrollHandle::new();
        let view_handle = handle.clone();
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| OwnHandlerScroller {
                handle: view_handle,
            })
            .into_any_element()
        });

        cx.simulate_event(ScrollEvent {
            position: point(px(10.), px(10.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(-40.))),
            ..Default::default()
        });

        assert_eq!(
            handle.offset().y,
            Pixels::ZERO,
            "a handler that stops propagation must prevent the built-in scroll"
        );
    }

    /// GPUI's default: the event keeps bubbling, so both scrollers move on every wheel.
    #[gpui::test]
    fn test_nested_scroll_propagates_by_default(cx: &mut TestAppContext) {
        let (inner, outer) = scroll_nested(cx, false, 1);

        assert_eq!(inner, px(-40.));
        assert_eq!(outer, px(-40.), "the ancestor scrolls at the same time");
    }

    /// With the opt-in, the inner scroller consumes what it can act on and the outer stays put.
    #[gpui::test]
    fn test_nested_scroll_consumed_when_inner_can_move(cx: &mut TestAppContext) {
        let (inner, outer) = scroll_nested(cx, true, 1);

        assert_eq!(inner, px(-40.));
        assert_eq!(outer, Pixels::ZERO, "the ancestor must not move");
    }

    /// ...and once the inner runs out of content, the gesture chains to the outer.
    #[gpui::test]
    fn test_nested_scroll_chains_once_inner_is_at_its_bound(cx: &mut TestAppContext) {
        let (inner, outer) = scroll_nested(cx, true, 3);

        assert_eq!(inner, px(-50.), "inner is clamped to its own max offset");
        assert!(
            outer < Pixels::ZERO,
            "wheels the inner could not consume must reach the outer, got {outer:?}"
        );
    }

    /// A wheel event is clamped as it is handled, not a frame later, so the offset never
    /// transiently exceeds the scrollable range.
    #[gpui::test]
    fn test_scroll_offset_is_clamped_at_event_time(cx: &mut TestAppContext) {
        let (inner, _) = scroll_nested(cx, false, 5);

        assert_eq!(inner, px(-50.));
    }

    #[gpui::test]
    fn scroll_bounce_is_opt_in_and_keeps_handle_clamped(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        cx.update(|window, _| window.activate_window());
        cx.run_until_parked();
        let handle = ScrollHandle::new();
        let view_handle = handle.clone();
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| OwnHandlerFreeScroller { handle: view_handle }).into_any_element()
        });
        let wheel = || ScrollEvent {
            position: point(px(10.), px(10.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(60.))),
            ..Default::default()
        };
        cx.simulate_event(wheel());
        cx.update(|window, cx| {
            let state = handle.0.borrow();
            assert_eq!(state.scroll_bounce.offset(px(0.), px(300.), window, cx), px(0.));
            cx.set_global(crate::ScrollEdgeBounce(true));
        });
        cx.simulate_event(wheel());
        assert_eq!(handle.offset().y, px(0.));
        cx.update(|window, cx| {
            let state = handle.0.borrow();
            assert!(state.scroll_bounce.offset(px(0.), px(300.), window, cx) > px(0.));
        });
        handle.set_offset(point(px(0.), px(-300.)));
        let mut bottom_wheel = wheel();
        bottom_wheel.delta = ScrollDelta::Pixels(point(px(0.), px(-60.)));
        cx.simulate_event(bottom_wheel);
        assert_eq!(handle.offset().y, px(-300.));
        cx.update(|window, cx| {
            let state = handle.0.borrow();
            assert!(state.scroll_bounce.offset(px(-300.), px(300.), window, cx) < px(0.));
            cx.set_reduce_motion(true);
            assert_eq!(state.scroll_bounce.offset(px(-300.), px(300.), window, cx), px(0.));
        });
    }

    struct OwnHandlerFreeScroller { handle: ScrollHandle }

    impl Render for OwnHandlerFreeScroller {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().id("bounce-scroller").size(px(100.)).overflow_y_scroll()
                .track_scroll(&self.handle)
                .child(div().w(px(100.)).h(px(400.)))
        }
    }

    #[gpui::test]
    fn scroll_bounce_hands_feedback_to_the_ancestor(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        cx.update(|window, cx| {
            window.activate_window();
            cx.set_global(crate::ScrollEdgeBounce(true));
        });
        cx.run_until_parked();
        let outer = ScrollHandle::new();
        let inner = ScrollHandle::new();
        let (view_outer, view_inner) = (outer.clone(), inner.clone());
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| NestedScrollers {
                outer: view_outer, inner: view_inner, chain_at_bounds_only: true,
            }).into_any_element()
        });
        cx.simulate_event(ScrollEvent {
            position: point(px(10.), px(10.)),
            delta: ScrollDelta::Pixels(point(px(0.), px(40.))),
            ..Default::default()
        });
        cx.update(|window, cx| {
            assert_eq!(inner.0.borrow().scroll_bounce.offset(px(0.), px(50.), window, cx), px(0.));
            assert!(outer.0.borrow().scroll_bounce.offset(px(0.), px(350.), window, cx) > px(0.));
        });
        cx.deactivate_window();
        cx.update(|window, cx| {
            assert_eq!(outer.0.borrow().scroll_bounce.offset(px(0.), px(350.), window, cx), px(0.));
        });
    }

    struct AxisLockedRegion {
        outer: ScrollHandle,
        inner: ScrollHandle,
    }

    impl Render for AxisLockedRegion {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("outer")
                .size(px(100.))
                .overflow_y_scroll()
                .track_scroll(&self.outer)
                .child(
                    // A horizontally scrollable strip embedded in the vertical document, the
                    // shape a code block or a wide table takes inside a transcript.
                    div()
                        .id("strip")
                        .w(px(100.))
                        .h(px(50.))
                        .overflow_x_scroll()
                        .track_scroll(&self.inner)
                        .scroll_axis_lock(ScrollAxisLock::EAGER_HORIZONTAL)
                        .propagate_scroll_at_bounds_only()
                        .child(div().w(px(400.)).h(px(50.))),
                )
                .child(div().w(px(100.)).h(px(400.)))
        }
    }

    /// Wheels `deltas` over the embedded horizontal strip. Returns (strip offset, document
    /// offset). `shift` is held for every event.
    fn scroll_axis_locked_region(
        cx: &mut TestAppContext,
        shift: bool,
        deltas: &[ScrollDelta],
    ) -> (Pixels, Pixels) {
        let cx = cx.add_empty_window();
        let outer = ScrollHandle::new();
        let inner = ScrollHandle::new();
        let (view_outer, view_inner) = (outer.clone(), inner.clone());
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| AxisLockedRegion {
                outer: view_outer,
                inner: view_inner,
            })
            .into_any_element()
        });

        for delta in deltas {
            cx.simulate_event(ScrollEvent {
                position: point(px(10.), px(10.)),
                delta: *delta,
                modifiers: Modifiers {
                    shift,
                    ..Default::default()
                },
                touch_phase: crate::TouchPhase::Moved,
                is_momentum: false,
                source: crate::ScrollSource::Pointer,
                wheel_notches: None,
            });
        }

        (inner.offset().x, outer.offset().y)
    }

    /// A sideways swipe that is still drifting downward scrolls the strip and leaves the
    /// document alone — the eager tuning claims it, and the lock keeps the document still.
    #[gpui::test]
    fn test_axis_lock_claims_a_drifting_sideways_swipe(cx: &mut TestAppContext) {
        let (strip, document) = scroll_axis_locked_region(cx, false, &[ScrollDelta::Pixels(point(px(-20.), px(-12.)))]);

        assert_eq!(strip, px(-20.));
        assert_eq!(document, Pixels::ZERO, "the document must not move");
    }

    /// A clearly vertical gesture is left to the document, even though the pointer is over the
    /// strip: the strip does not scroll horizontally and does not consume the event.
    #[gpui::test]
    fn test_axis_lock_leaves_vertical_gestures_to_the_document(cx: &mut TestAppContext) {
        let (strip, document) = scroll_axis_locked_region(cx, false, &[ScrollDelta::Pixels(point(px(-2.), px(-30.)))]);

        assert_eq!(strip, Pixels::ZERO);
        assert_eq!(document, px(-30.));
    }

    /// A horizontal gesture keeps the strip even after it runs out of content. Handing it over
    /// at the bound would make a sideways flick at the end of a long line jump the document.
    #[gpui::test]
    fn test_axis_lock_keeps_the_gesture_past_the_horizontal_bound(cx: &mut TestAppContext) {
        let swipe = ScrollDelta::Pixels(point(px(-150.), px(-12.)));
        let (strip, document) = scroll_axis_locked_region(cx, false, &[swipe, swipe, swipe]);

        assert_eq!(strip, px(-300.), "the strip is at its own max offset");
        assert_eq!(
            document,
            Pixels::ZERO,
            "the document must not pick up the tail of a sideways swipe"
        );
    }

    /// Restricting to the gesture's axis also opts out of the cross-axis wheel fallback, which a
    /// horizontal strip needs as much as a trackpad does: a plain vertical notch over a one-line
    /// input that pans to follow its caret would otherwise drag the text out from under the
    /// pointer instead of scrolling the page.
    #[gpui::test]
    fn test_axis_lock_leaves_a_vertical_wheel_to_the_document(cx: &mut TestAppContext) {
        let (strip, document) =
            scroll_axis_locked_region(cx, false, &[ScrollDelta::Lines(point(0., -2.))]);

        assert_eq!(strip, Pixels::ZERO, "the strip must not pan sideways");
        assert!(
            document < Pixels::ZERO,
            "the wheel belongs to the document, got {document:?}"
        );
    }

    /// Shift names the axis outright. Platforms only remap the axes for line-based wheels, so a
    /// Shift-modified *precise* gesture arrives with its magnitude on the vertical axis and has
    /// to be redirected here.
    #[gpui::test]
    fn test_shift_forces_a_precise_gesture_horizontal(cx: &mut TestAppContext) {
        let (strip, document) = scroll_axis_locked_region(cx, true, &[ScrollDelta::Pixels(point(px(0.), px(-30.)))]);

        assert_eq!(strip, px(-30.), "the vertical magnitude drives the strip");
        assert_eq!(document, Pixels::ZERO);
    }

    /// Two single-axis scrollers stacked vertically, neither restricted to the gesture's axis:
    /// the shape almost every list, panel and one-line input takes. `vertical_only` occupies the
    /// top half of the window, `horizontal_only` the bottom half.
    struct UnrestrictedSingleAxisScrollers {
        vertical_only: ScrollHandle,
        horizontal_only: ScrollHandle,
    }

    impl Render for UnrestrictedSingleAxisScrollers {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size(px(100.))
                .flex()
                .flex_col()
                .child(
                    div()
                        .id("vertical-only")
                        .w(px(100.))
                        .h(px(50.))
                        .overflow_y_scroll()
                        .track_scroll(&self.vertical_only)
                        .child(div().w(px(100.)).h(px(400.))),
                )
                .child(
                    div()
                        .id("horizontal-only")
                        .w(px(100.))
                        .h(px(50.))
                        .overflow_x_scroll()
                        .track_scroll(&self.horizontal_only)
                        .child(div().w(px(400.)).h(px(50.))),
                )
        }
    }

    /// Wheels one event at `position`. Returns (vertical-only offset.y, horizontal-only
    /// offset.x) — each scroller's own axis, so a non-zero result means the delta reached it.
    fn scroll_unrestricted_single_axis(
        cx: &mut TestAppContext,
        position: Point<Pixels>,
        delta: ScrollDelta,
    ) -> (Pixels, Pixels) {
        let cx = cx.add_empty_window();
        let vertical_only = ScrollHandle::new();
        let horizontal_only = ScrollHandle::new();
        let (view_vertical, view_horizontal) = (vertical_only.clone(), horizontal_only.clone());
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| UnrestrictedSingleAxisScrollers {
                vertical_only: view_vertical,
                horizontal_only: view_horizontal,
            })
            .into_any_element()
        });

        cx.simulate_event(ScrollEvent {
            position,
            delta,
            ..Default::default()
        });

        (vertical_only.offset().y, horizontal_only.offset().x)
    }

    /// A wheel with only one notch still drives a scroller that runs the other way. This is the
    /// only way to scroll a horizontal strip with such a wheel, so the fallback has to stay.
    #[gpui::test]
    fn test_line_wheel_still_crosses_axes_on_a_single_axis_scroller(cx: &mut TestAppContext) {
        let (vertical_only, _) = scroll_unrestricted_single_axis(
            cx,
            point(px(10.), px(10.)),
            ScrollDelta::Lines(point(-2., 0.)),
        );
        assert!(
            vertical_only < Pixels::ZERO,
            "a sideways wheel notch must still scroll a vertical-only list, got {vertical_only:?}"
        );

        let (_, horizontal_only) = scroll_unrestricted_single_axis(
            cx,
            point(px(10.), px(60.)),
            ScrollDelta::Lines(point(0., -2.)),
        );
        assert!(
            horizontal_only < Pixels::ZERO,
            "a vertical wheel notch must still pan a horizontal-only strip, got \
             {horizontal_only:?}"
        );
    }

    /// A trackpad already reports both axes, so the same fallback would turn a sideways swipe
    /// into vertical travel — and a vertical swipe over a one-line input into sideways panning —
    /// on every frame the platform reports an exact zero on the minor axis.
    #[gpui::test]
    fn test_precise_gesture_never_crosses_axes_on_a_single_axis_scroller(cx: &mut TestAppContext) {
        let (vertical_only, _) = scroll_unrestricted_single_axis(
            cx,
            point(px(10.), px(10.)),
            ScrollDelta::Pixels(point(px(-30.), Pixels::ZERO)),
        );
        assert_eq!(
            vertical_only,
            Pixels::ZERO,
            "a sideways swipe must not scroll a vertical-only list"
        );

        let (_, horizontal_only) = scroll_unrestricted_single_axis(
            cx,
            point(px(10.), px(60.)),
            ScrollDelta::Pixels(point(Pixels::ZERO, px(-30.))),
        );
        assert_eq!(
            horizontal_only,
            Pixels::ZERO,
            "a vertical swipe must not pan a horizontal-only strip"
        );
    }

    struct VerticalListInDocument {
        outer: ScrollHandle,
        inner: ScrollHandle,
    }

    impl Render for VerticalListInDocument {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("document")
                .size(px(100.))
                .overflow_y_scroll()
                .track_scroll(&self.outer)
                .child(
                    div()
                        .id("nested-list")
                        .w(px(100.))
                        .h(px(50.))
                        .overflow_y_scroll()
                        .track_scroll(&self.inner)
                        .restrict_scroll_to_axis()
                        .propagate_scroll_at_bounds_only()
                        .child(div().w(px(100.)).h(px(100.))),
                )
                .child(div().w(px(100.)).h(px(400.)))
        }
    }

    /// The other half of the asymmetry: vertical is the ambient axis, so a vertical gesture that
    /// exhausts a nested vertical scroller must carry on in the document behind it. Only the
    /// horizontal axis holds a gesture past its bound.
    #[gpui::test]
    fn test_vertical_gesture_chains_once_the_nested_list_is_exhausted(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let outer = ScrollHandle::new();
        let inner = ScrollHandle::new();
        let (view_outer, view_inner) = (outer.clone(), inner.clone());
        cx.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, cx| {
            cx.new(|_| VerticalListInDocument {
                outer: view_outer,
                inner: view_inner,
            })
            .into_any_element()
        });

        for _ in 0..3 {
            cx.simulate_event(ScrollEvent {
                position: point(px(10.), px(10.)),
                delta: ScrollDelta::Pixels(point(px(0.), px(-40.))),
                touch_phase: crate::TouchPhase::Moved,
                ..Default::default()
            });
        }

        assert_eq!(inner.offset().y, px(-50.), "the nested list is exhausted");
        assert!(
            outer.offset().y < Pixels::ZERO,
            "the document must pick the gesture up, got {:?}",
            outer.offset().y
        );
    }
}
