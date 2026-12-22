//! Puts a window's frames on its layer, from a thread of their own.
//!
//! Showing a frame means waiting until the GPU's work for it is scheduled and
//! then committing a Core Animation transaction. Together they take about a
//! quarter of a millisecond, all of which the main thread can spend on the
//! next frame.
//!
//! What makes that safe:
//! - One serial queue per window lands its presents in the order they were
//!   made.
//! - A present the main thread lands itself waits for the queued ones first,
//!   so an earlier frame never lands on top of a later one, and the layers
//!   are changed by one thread at a time.
//! - Core Animation keeps its layers consistent when several threads change
//!   them, and gives each thread a transaction of its own. A commit here
//!   neither sends what the main thread has pending nor runs its layout or
//!   display callbacks. The frame's own transaction is explicit, as this
//!   thread has no run loop to commit an implicit one.
//! - The main thread may wait for this one at any time, as nothing here
//!   waits for the main thread: Core Animation does not hold its lock while
//!   it calls a view back to lay out or display.
//! - Dropping the presenter waits as well, so no frame lands on the layer of
//!   a window that is gone, and the main thread releases the layers last.

use crate::blinking_layers::{BlinkingLayers, Placement};
use crate::surface_swapchain::CommandBuffer;
use dispatch2::{DispatchQueue, DispatchQueueAttr, DispatchQoS, DispatchRetained};
use gpui::{LiftedQuad, PresentTrace};
use objc2::{rc::Retained, runtime::AnyObject};
use objc2_core_foundation::CFRetained;
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::MTLCommandBuffer as _;
use objc2_quartz_core::{CALayer, CATransaction};
use parking_lot::Mutex;
use std::sync::{Arc, OnceLock, atomic::{AtomicU64, Ordering}};

/// What a present shows.
pub(crate) struct Frame {
    pub(crate) surface: CFRetained<IOSurfaceRef>,
    /// The committed work that fills `surface`, `None` if it needed none.
    pub(crate) command_buffer: Option<CommandBuffer>,
    /// The quads left out of the surface, shown above it.
    pub(crate) lifted: Vec<LiftedQuad>,
    pub(crate) placement: Placement,
    pub(crate) trace: Option<PresentTrace>,
}

// SAFETY: The surface and the command buffer are only retained, released and passed on here, and
// asked to wait, all of which their frameworks allow from any thread. A frame moves to the queue
// whole, and the renderer keeps no access to the command buffer once it has handed the frame over.
unsafe impl Send for Frame {}

struct Layers {
    /// Shows the surface.
    window: Retained<CALayer>,
    /// The layers above it.
    blinking: Mutex<BlinkingLayers>,
    /// The number of the last present that landed.
    landed: AtomicU64,
    /// Takes the frames instead of the layers.
    #[cfg(test)]
    recorder: Mutex<Option<Box<dyn FnMut(&Frame) + Send>>>,
}

// SAFETY: The layers are changed only by `Layers::land`, which runs on one thread at a time: on
// the presenter's serial queue, or on the main thread after waiting for that queue. Core
// Animation allows changing a layer from any thread, and the main thread's own changes to the
// window's layer (its bounds and scale) at the same time.
unsafe impl Send for Layers {}
// SAFETY: As above; everything else in it is `Sync` by itself.
unsafe impl Sync for Layers {}

impl Layers {
    fn land(&self, frame: Frame, present: u64) {
        // The transaction and the bridged contents autorelease, and a
        // dispatch thread drains its pool only when it feels like it.
        objc2::rc::autoreleasepool(|_| {
            if let Some(command_buffer) = &frame.command_buffer {
                command_buffer.waitUntilScheduled();
            }
            self.show(&frame);
        });
        // After the commit, which raised the surface's use count.
        self.landed.store(present, Ordering::Release);
        if let Some(trace) = &frame.trace {
            trace.record(format_args!("shown lifted={}", frame.lifted.len()));
        }
    }

    fn show(&self, frame: &Frame) {
        #[cfg(test)]
        if let Some(recorder) = &mut *self.recorder.lock() {
            return recorder(frame);
        }
        let contents: &AnyObject = frame.surface.as_ref();
        // On the main thread this joins the transaction that is open there,
        // such as the one resizing the window. Otherwise the commit sends it
        // to the window server right away.
        CATransaction::begin();
        CATransaction::setDisableActions(true);
        // SAFETY: An IOSurface is a documented kind of layer contents on macOS, and the layer
        // retains it.
        unsafe { self.window.setContents(Some(contents)) };
        self.blinking.lock().show(&frame.lifted, &self.window, frame.placement);
        CATransaction::commit();
    }
}

pub(crate) struct Presenter {
    queue: DispatchRetained<DispatchQueue>,
    layers: Arc<Layers>,
    /// The number of the last present made.
    presented: u64,
}

impl Presenter {
    pub(crate) fn new(window: Retained<CALayer>, blinking: BlinkingLayers) -> Self {
        let attributes = DispatchQueueAttr::with_qos_class(DispatchQueueAttr::SERIAL, DispatchQoS::UserInteractive, 0);
        Self {
            queue: DispatchQueue::new("gpui.present", Some(&attributes)),
            layers: Arc::new(Layers {
                window,
                blinking: Mutex::new(blinking),
                landed: AtomicU64::new(0),
                #[cfg(test)]
                recorder: Mutex::new(None),
            }),
            presented: 0,
        }
    }

    /// Shows `frame` after every frame presented before it, and returns the
    /// present's number for [`Self::has_landed`]. With `on_this_thread` set it
    /// has landed when this returns, as part of this thread's transaction.
    pub(crate) fn present(&mut self, frame: Frame, on_this_thread: bool) -> u64 {
        let on_this_thread = on_this_thread || !uses_queue();
        if on_this_thread {
            self.wait();
        }
        self.presented += 1;
        let present = self.presented;
        if on_this_thread {
            self.layers.land(frame, present);
        } else {
            let layers = self.layers.clone();
            self.queue.exec_async(move || layers.land(frame, present));
        }
        present
    }

    pub(crate) fn has_landed(&self, present: u64) -> bool {
        self.layers.landed.load(Ordering::Acquire) >= present
    }

    /// Returns once every present made has landed. That takes no longer than
    /// the GPU needs to schedule their frames.
    pub(crate) fn wait(&self) {
        if !self.has_landed(self.presented) {
            self.queue.exec_sync(|| {});
        }
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        // Also when the last present has landed: the queue may not have let
        // go of the layers yet.
        self.queue.exec_sync(|| {});
    }
}

/// `GPUI_PRESENT_THREAD=0` lands every present on the main thread.
fn uses_queue() -> bool {
    static USES_QUEUE: OnceLock<bool> = OnceLock::new();
    *USES_QUEUE.get_or_init(|| std::env::var("GPUI_PRESENT_THREAD").as_deref() != Ok("0"))
}

#[cfg(test)]
impl Presenter {
    /// Hands every frame to `recorder` when it lands, and keeps it from the
    /// layers and so from Core Animation.
    pub(crate) fn record(&self, recorder: impl FnMut(&Frame) + Send + 'static) {
        self.wait();
        *self.layers.recorder.lock() = Some(Box::new(recorder));
    }

    /// Lets no queued present land until the returned guard is dropped, which
    /// has to happen before the presenter is.
    pub(crate) fn hold(&self) -> Held {
        use dispatch2::DispatchObject as _;
        self.wait();
        self.queue.suspend();
        Held(self.queue.clone())
    }

    pub(crate) fn layers(&self) -> std::sync::Weak<impl Sized + use<>> {
        Arc::downgrade(&self.layers)
    }

    pub(crate) fn blinking_frames(&self) -> Vec<objc2_core_foundation::CGRect> {
        self.wait();
        self.layers.blinking.lock().frames()
    }
}

#[cfg(test)]
pub(crate) struct Held(DispatchRetained<DispatchQueue>);

// SAFETY: A dispatch queue may be used from any thread.
#[cfg(test)]
unsafe impl Send for Held {}

#[cfg(test)]
impl Held {
    /// Lets presents land again in a moment, from another thread, for a test
    /// whose next step has to wait for one.
    pub(crate) fn release_soon(self) {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            drop(self);
        });
    }
}

#[cfg(test)]
impl Drop for Held {
    fn drop(&mut self) {
        use dispatch2::DispatchObject as _;
        self.0.resume();
    }
}
