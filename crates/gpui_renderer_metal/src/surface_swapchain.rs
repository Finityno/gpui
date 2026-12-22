//! Window-sized surfaces a renderer draws into and shows as the contents of a
//! plain layer, instead of a `CAMetalLayer`'s drawables.
//!
//! A drawable comes back with undefined contents, so presenting a frame in
//! which only a spinner moved means writing every pixel of the window again.
//! A surface here keeps what was drawn into it, and the swapchain remembers
//! which frame that was, so the renderer repaints only what changed since.
//!
//! Safety of reuse. A surface may be written only while nobody reads it:
//! - The one the layer shows is never handed out ([`SurfaceSwapchain::front`]).
//! - A surface that was replaced stays in use until the window server has
//!   stopped reading it. Core Animation raises the surface's use count in
//!   this process before the transaction that shows it is sent, and the
//!   server's own reference lowers it, so `IOSurfaceIsInUse` covers the whole
//!   time from that commit until the server is done.
//! - Contents are set only once the frame's command buffer is scheduled. From
//!   then on the kernel orders the server's read after the GPU's write.
//! - Two frames of this process that write one surface are ordered by Metal,
//!   which tracks the texture on the renderer's single queue.
//!
//! Contents are set on a thread of their own (see `Presenter`), because
//! waiting for the frame to be scheduled and committing the transaction take
//! the main thread longer than encoding a small frame does. Presents land in
//! the order they were made, and between one being queued and landing:
//! - The surface it shows and the one it replaces are never handed out. The
//!   use count protects neither yet: the first is not on the layer, and the
//!   second still is.
//! - No present is queued while the main thread's open transaction holds
//!   changes to the layer (see [`MainThreadChange`]).

use anyhow::{Context as _, Result};
use crate::blinking_layers::{BlinkingLayers, Placement};
use crate::presenter::{Frame, Presenter};
use gpui::{DevicePixels, LiftedQuad, PresentTrace, Size};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFDictionary, CFRetained, CFString, CFType, kCFBooleanTrue};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3, kCGColorSpaceSRGB};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferCreate, CVPixelBufferGetIOSurface,
    kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey,
    kCVPixelFormatType_32BGRA, kCVPixelFormatType_Lossless_32BGRA, kCVReturnSuccess,
};
use objc2_io_surface::{IOSurfaceRef, kIOSurfaceColorSpace};
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTexture, MTLTextureUsage};
use objc2_quartz_core::CALayer;
use std::{ptr::{self, NonNull}, time::{Duration, Instant}};

type MetalTexture = Retained<ProtocolObject<dyn MTLTexture>>;
pub(crate) type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// Two surfaces carry an animation at 60 Hz and below. At higher rates the
/// window server still reads the last one when the next frame starts, so a
/// third is made then, as many as a `CAMetalLayer` keeps.
const MAX_SURFACES: usize = 3;
/// A surface that went unused for this long is given back: the third one
/// after a scroll, and all but the one on screen once the window is quiet.
/// Longer than the half second between a caret's blinks, so a blinking caret
/// does not allocate a surface each time.
pub(crate) const SURFACE_IDLE_AFTER: Duration = Duration::from_millis(1500);

/// Which frame a surface holds.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct HeldFrame {
    pub(crate) reuse_generation: Option<u64>,
    pub(crate) content_id: u64,
    /// When the scene's time animations were advanced for it, which says
    /// where its transitions drew what they carry.
    pub(crate) advanced_at: Option<Instant>,
}

struct WindowSurface {
    surface: CFRetained<IOSurfaceRef>,
    texture: MetalTexture,
    held: Option<HeldFrame>,
    presented_at: Option<Instant>,
    /// The last present that put it on the layer or took it off. Until that
    /// has landed the surface is in use, whatever its use count says.
    changed_by: u64,
}

/// What the main thread's open transaction may hold for the layer.
///
/// A commit on another thread sends all pending changes of the layers it
/// changes itself, though of no others. A frame landing from the presenter's
/// thread would show the layer's new bounds ahead of the window's, and an
/// older frame stretched to them. So presents land on the main thread from
/// before such a change until it is committed.
enum MainThreadChange {
    None,
    /// The layer changed, or is about to, and no frame was presented since.
    Pending,
    /// The front surface was put on the layer in the same transaction. Core
    /// Animation raises its use count when it commits that, not before. So
    /// does the GPU while it draws it, with this command buffer. The GPU's
    /// count can outlast the buffer's completion, but by less than a
    /// microsecond, and this is asked when the next frame is presented.
    Committing(Option<CommandBuffer>),
}

/// A surface to draw the next frame into, by [`SurfaceSwapchain::acquire`].
pub(crate) struct AcquiredSurface {
    index: usize,
    pub(crate) texture: MetalTexture,
    /// What it still shows, or `None` when all of it has to be drawn.
    pub(crate) held: Option<HeldFrame>,
}

pub(crate) struct SurfaceSwapchain {
    layer: Retained<CALayer>,
    pub(crate) presenter: Presenter,
    shows_lifted_quads: bool,
    use_display_p3: bool,
    size: Size<DevicePixels>,
    surfaces: Vec<WindowSurface>,
    /// The surface the layer shows.
    front: Option<usize>,
    released: bool,
    main_thread_change: MainThreadChange,
}

impl SurfaceSwapchain {
    pub(crate) fn new(opaque: bool, use_display_p3: bool) -> Self {
        let layer = CALayer::new();
        layer.setOpaque(opaque);
        layer.setNeedsDisplayOnBoundsChange(true);
        // Not autoresizing: the superlayer would resize it before its view
        // hears of the new size and can call `layer_will_change`. The view
        // sizes its layer itself.
        let blinking = BlinkingLayers::new(use_display_p3);
        let shows_lifted_quads = blinking.is_available();
        Self {
            presenter: Presenter::new(layer.clone(), blinking),
            layer,
            shows_lifted_quads,
            use_display_p3,
            size: Size::default(),
            surfaces: Vec::new(),
            front: None,
            released: false,
            main_thread_change: MainThreadChange::Pending,
        }
    }

    pub(crate) fn layer(&self) -> &Retained<CALayer> {
        &self.layer
    }

    /// Whether [`Self::present`] can show lifted quads.
    pub(crate) fn shows_lifted_quads(&self) -> bool {
        self.shows_lifted_quads
    }

    /// Keeps frames from the layer, and so from Core Animation.
    #[cfg(test)]
    pub(crate) fn detach(&self) {
        self.presenter.record(|_| {});
    }

    pub(crate) fn set_opaque(&mut self, opaque: bool) {
        self.layer_will_change();
        self.layer.setOpaque(opaque);
    }

    /// Has to be called before the main thread changes the layer, such as its
    /// bounds or scale.
    pub(crate) fn layer_will_change(&mut self) {
        self.presenter.wait();
        self.main_thread_change = MainThreadChange::Pending;
    }

    fn main_thread_changes_layer(&self) -> bool {
        match &self.main_thread_change {
            MainThreadChange::None => false,
            MainThreadChange::Pending => true,
            MainThreadChange::Committing(command_buffer) => {
                let drawn = command_buffer.as_ref().is_none_or(|command_buffer| {
                    matches!(command_buffer.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
                });
                let front = self.front.and_then(|front| self.surfaces.get(front));
                !(drawn && front.is_some_and(|front| front.surface.is_in_use()))
            }
        }
    }

    pub(crate) fn size(&self) -> Size<DevicePixels> {
        self.size
    }

    /// Surfaces of another size are dropped; the layer keeps the one it shows
    /// until a frame of the new size replaces it.
    pub(crate) fn set_size(&mut self, size: Size<DevicePixels>) {
        if self.size != size {
            self.size = size;
            self.surfaces.clear();
            self.front = None;
            self.layer_will_change();
        }
    }

    pub(crate) fn is_released(&self) -> bool {
        self.released
    }

    /// Keeps only what the layer shows while the window is not visible.
    pub(crate) fn release(&mut self) {
        self.released = true;
        self.keep_front();
    }

    pub(crate) fn restore(&mut self) {
        self.released = false;
        self.layer_will_change();
    }

    /// Has every surface drawn whole the next time it is used.
    pub(crate) fn forget_frames(&mut self) {
        for surface in &mut self.surfaces {
            surface.held = None;
        }
    }

    /// Surfaces the window server still reads, the one on screen aside.
    pub(crate) fn waiting(&self) -> usize {
        self.surfaces.iter().enumerate()
            .filter(|(index, surface)| Some(*index) != self.front && self.is_read(surface))
            .count()
    }

    /// Whether somebody may still read `surface`, which is not the front one.
    fn is_read(&self, surface: &WindowSurface) -> bool {
        // In this order: the use count of what a present shows is raised
        // before the present counts as landed.
        !self.presenter.has_landed(surface.changed_by) || surface.surface.is_in_use()
    }

    /// The latest one shown changed least since, and leaves a surface that
    /// only a burst needed to grow idle.
    fn free_surface(&self) -> Option<usize> {
        self.surfaces.iter().enumerate()
            .filter(|(index, surface)| Some(*index) != self.front && !self.is_read(surface))
            .max_by_key(|(_, surface)| surface.presented_at)
            .map(|(index, _)| index)
    }

    pub(crate) fn allocated_bytes(&self) -> u64 {
        self.surfaces.iter().map(|surface| surface.surface.alloc_size() as u64).sum()
    }

    /// Whether [`Self::trim`] will have something to give back.
    pub(crate) fn has_spares(&self) -> bool {
        self.surfaces.len() > usize::from(self.front.is_some())
    }

    /// Gives back the surfaces unused for [`SURFACE_IDLE_AFTER`]. The window
    /// server's own reference keeps one alive that it still reads.
    pub(crate) fn trim(&mut self, now: Instant) {
        let front = self.front;
        self.retain(|index, surface| {
            Some(index) == front
                || surface.presented_at
                    .is_some_and(|at| now.saturating_duration_since(at) < SURFACE_IDLE_AFTER)
        });
    }

    fn keep_front(&mut self) {
        let front = self.front;
        self.retain(|index, _| Some(index) == front);
    }

    fn retain(&mut self, keep: impl Fn(usize, &WindowSurface) -> bool) {
        let mut index = 0;
        let mut kept = 0;
        let mut front = None;
        let old_front = self.front;
        self.surfaces.retain(|surface| {
            let keep = keep(index, surface);
            if keep {
                if Some(index) == old_front {
                    front = Some(kept);
                }
                kept += 1;
            }
            index += 1;
            keep
        });
        self.front = front;
    }

    /// The surface for the next frame, or `None` while the window server
    /// reads every one there may be. With `required` set another is made
    /// instead: a frame that lands in the transaction resizing its window
    /// cannot wait for the next refresh.
    ///
    /// The frame it held is forgotten here, and noted again by
    /// [`Self::present`], so a frame that fails halfway leaves nothing behind
    /// that a later one would build on.
    pub(crate) fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        required: bool,
    ) -> Result<Option<AcquiredSurface>> {
        // Asked before looking for a free one: a present may land at any time,
        // and must not be missed by both.
        let front = self.front;
        let given_back = self.surfaces.iter().enumerate().any(|(index, surface)| {
            Some(index) != front && !self.presenter.has_landed(surface.changed_by)
        });
        let free = self.free_surface().or_else(|| {
            // A surface a present is about to give back is worth the wait for
            // it: another one is a window's worth of memory.
            given_back.then(|| self.presenter.wait())?;
            self.free_surface()
        });
        let index = match free {
            Some(index) => index,
            None if self.surfaces.len() < MAX_SURFACES || required => {
                let surface = new_surface(device, self.size, self.use_display_p3)?;
                self.surfaces.push(surface);
                self.surfaces.len() - 1
            }
            None => return Ok(None),
        };
        let surface = &mut self.surfaces[index];
        Ok(Some(AcquiredSurface {
            index,
            texture: surface.texture.clone(),
            held: surface.held.take(),
        }))
    }

    /// Shows `acquired`, which holds `held` once the GPU is done with
    /// `command_buffer`, committed by now; `None` for a frame that needed no
    /// work. `lifted` are the quads left out of the frame, which appear above
    /// it at the same moment.
    ///
    /// The frame lands shortly after this returns, unless it `lands_with_main`
    /// or the main thread is changing the layer: then it is part of whatever
    /// transaction the main thread has open.
    pub(crate) fn present(
        &mut self,
        acquired: AcquiredSurface,
        held: HeldFrame,
        lifted: &[LiftedQuad],
        command_buffer: Option<CommandBuffer>,
        lands_with_main: bool,
        trace: Option<PresentTrace>,
        now: Instant,
    ) {
        let lands_with_main = lands_with_main || self.main_thread_changes_layer();
        self.main_thread_change = if lands_with_main {
            MainThreadChange::Committing(command_buffer.clone())
        } else {
            MainThreadChange::None
        };
        let replaced = self.front.replace(acquired.index);
        let surface = &mut self.surfaces[acquired.index];
        surface.held = Some(held);
        surface.presented_at = Some(now);
        let frame = Frame {
            surface: surface.surface.clone(),
            command_buffer,
            lifted: lifted.to_vec(),
            // Read here: another thread could see a scale the main thread has
            // set for a later frame.
            placement: Placement {
                size: self.size,
                scale: self.layer.contentsScale(),
                flipped: self.layer.isGeometryFlipped(),
            },
            trace,
        };
        let present = self.presenter.present(frame, lands_with_main);
        for index in replaced.into_iter().chain([acquired.index]) {
            self.surfaces[index].changed_by = present;
        }
        if self.surfaces.len() > MAX_SURFACES {
            self.trim_excess();
        }
    }

    /// After frames that could not wait, gives back what is past the limit.
    fn trim_excess(&mut self) {
        let front = self.front;
        let excess = self.surfaces.len() - MAX_SURFACES;
        let mut oldest: Vec<_> = (0..self.surfaces.len()).filter(|index| Some(*index) != front).collect();
        oldest.sort_by_key(|&index| self.surfaces[index].presented_at);
        oldest.truncate(excess);
        self.retain(|index, _| !oldest.contains(&index));
    }
}

/// What one surface of a window that is `size` large takes.
#[cfg(test)]
pub(crate) fn surface_bytes(device: &ProtocolObject<dyn MTLDevice>, size: Size<DevicePixels>) -> Result<u64> {
    Ok(new_surface(device, size, false)?.surface.alloc_size() as u64)
}

/// A surface the size of the window and the texture the renderer draws into
/// it with. It is compressed without loss when the GPU can, as a drawable is;
/// a plain one costs the GPU and the window server more bandwidth.
fn new_surface(
    device: &ProtocolObject<dyn MTLDevice>,
    size: Size<DevicePixels>,
    use_display_p3: bool,
) -> Result<WindowSurface> {
    let mut failure = None;
    for format in [kCVPixelFormatType_Lossless_32BGRA, kCVPixelFormatType_32BGRA] {
        let made = pixel_surface(size, format)
            .and_then(|surface| Ok((surface_texture(device, &surface, size)?, surface)));
        match made {
            Ok((texture, surface)) => {
                tag_color_space(&surface, use_display_p3)?;
                return Ok(WindowSurface { surface, texture, held: None, presented_at: None, changed_by: 0 });
            }
            Err(error) => failure = Some(error),
        }
    }
    Err(failure.context("no window surface format")?)
}

fn pixel_surface(size: Size<DevicePixels>, format: u32) -> Result<CFRetained<IOSurfaceRef>> {
    let surface_properties = CFDictionary::<CFString, CFType>::empty();
    // SAFETY: The keys and the boolean are constants CoreVideo and CoreFoundation export.
    let attributes = unsafe {
        let enabled = kCFBooleanTrue.context("kCFBooleanTrue")?;
        CFDictionary::<CFString, CFType>::from_slices(
            &[kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey],
            &[surface_properties.as_ref(), enabled.as_ref()],
        )
    };
    let mut buffer: *mut CVPixelBuffer = ptr::null_mut();
    // SAFETY: The attributes map the documented keys to values of their documented types, and
    // the output pointer is writable.
    let status = unsafe {
        CVPixelBufferCreate(
            None,
            size.width.0 as usize,
            size.height.0 as usize,
            format,
            Some(attributes.as_opaque()),
            NonNull::from(&mut buffer),
        )
    };
    anyhow::ensure!(status == kCVReturnSuccess, "allocating a window surface: status {status}");
    let buffer = NonNull::new(buffer).context("allocating a window surface")?;
    // SAFETY: The successful create call transfers ownership of this non-null buffer.
    let buffer = unsafe { CFRetained::from_raw(buffer) };
    // The buffer counts as a use of its surface, which would then never read
    // as free, so only the surface outlives this call.
    CVPixelBufferGetIOSurface(Some(&buffer)).context("a window surface without an IOSurface")
}

pub(crate) fn surface_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    surface: &IOSurfaceRef,
    size: Size<DevicePixels>,
) -> Result<MetalTexture> {
    let descriptor = crate::metal_renderer::texture_descriptor(
        size.width.0 as usize,
        size.height.0 as usize,
        MTLPixelFormat::BGRA8Unorm,
        // Metal does not take a private texture for memory other processes read.
        MTLStorageMode::Shared,
        // Backdrop blurs sample the frame they are drawn over.
        MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
    );
    device
        .newTextureWithDescriptor_iosurface_plane(&descriptor, surface, 0)
        .context("making a texture of a window surface")
}

/// Has the window server convert the surface from the color space it is drawn
/// in. AppKit makes a view's `CAMetalLayer` sRGB when it has no color space; a
/// surface without one would show in the display's own, wider on most Macs.
fn tag_color_space(surface: &IOSurfaceRef, use_display_p3: bool) -> Result<()> {
    // SAFETY: Both are constants CoreGraphics exports.
    let name = unsafe { if use_display_p3 { kCGColorSpaceDisplayP3 } else { kCGColorSpaceSRGB } };
    let properties = CGColorSpace::with_name(Some(name))
        .and_then(|space| space.property_list())
        .context("the window's color space")?;
    // SAFETY: The key is documented to take a color space's property list.
    unsafe { surface.set_value(kIOSurfaceColorSpace, &properties) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCreateSystemDefaultDevice;
    use parking_lot::Mutex;
    use std::{sync::Arc, thread::{self, ThreadId}};

    const SIZE: Size<DevicePixels> = Size { width: DevicePixels(200), height: DevicePixels(120) };

    fn frame(content_id: u64) -> HeldFrame {
        HeldFrame { reuse_generation: None, content_id, advanced_at: None }
    }

    fn swapchain() -> anyhow::Result<(SurfaceSwapchain, Retained<ProtocolObject<dyn MTLDevice>>)> {
        let device = MTLCreateSystemDefaultDevice().context("a Metal device")?;
        let mut swapchain = SurfaceSwapchain::new(true, false);
        swapchain.set_size(SIZE);
        // Core Animation holds what a layer shows for as long as it likes, so
        // the tests say themselves which surfaces are being read.
        swapchain.detach();
        Ok((swapchain, device))
    }

    impl SurfaceSwapchain {
        fn show(&mut self, acquired: AcquiredSurface, content_id: u64, at: Instant) {
            self.present(acquired, frame(content_id), &[], None, false, None, at);
        }

        fn surface_id(&self, index: usize) -> usize {
            ptr::from_ref::<IOSurfaceRef>(&self.surfaces[index].surface).addr()
        }

        /// Shows a frame in the next free surface, and returns which it was.
        fn show_next(&mut self, device: &ProtocolObject<dyn MTLDevice>) -> anyhow::Result<usize> {
            let acquired = self.acquire(device, false)?.context("a free surface")?;
            let id = self.surface_id(acquired.index);
            self.show(acquired, 0, Instant::now());
            Ok(id)
        }
    }

    /// Which surfaces landed, in order, and on which threads.
    type Landed = Arc<Mutex<Vec<(usize, ThreadId)>>>;

    fn recorded(swapchain: &SurfaceSwapchain) -> Landed {
        let landed = Landed::default();
        swapchain.presenter.record({
            let landed = landed.clone();
            move |frame| landed.lock().push((ptr::from_ref::<IOSurfaceRef>(&frame.surface).addr(), thread::current().id()))
        });
        landed
    }

    /// A present that lands with the main thread's changes lands after those
    /// still queued, not under them.
    #[test]
    fn presents_land_in_the_order_they_were_made() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        let landed = recorded(&swapchain);
        let mut shown = vec![swapchain.show_next(&device)?];
        let held = swapchain.presenter.hold();
        shown.push(swapchain.show_next(&device)?);
        assert_eq!(landed.lock().len(), 1, "the second present is only queued");
        let acquired = {
            // Another surface, so that taking it does not wait yet.
            let surface = new_surface(&device, SIZE, false)?;
            swapchain.surfaces.push(surface);
            swapchain.acquire(&device, false)?.context("a free surface")?
        };
        shown.push(swapchain.surface_id(acquired.index));
        swapchain.presenter.release_when_waiting(held);
        swapchain.present(acquired, frame(2), &[], None, true, None, Instant::now());
        assert_eq!(landed.lock().iter().map(|&(id, _)| id).collect::<Vec<_>>(), shown);
        Ok(())
    }

    /// While a present is queued the layer still shows the surface it
    /// replaces, and the use count of the new one is not raised yet.
    #[test]
    fn a_surface_is_not_reused_before_the_present_replacing_it_lands() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        let landed = recorded(&swapchain);
        let first = swapchain.show_next(&device)?;
        let held = swapchain.presenter.hold();
        let second = swapchain.show_next(&device)?;
        assert_eq!(swapchain.waiting(), 1, "the first surface is still shown");
        assert!(swapchain.free_surface().is_none());
        swapchain.presenter.release_when_waiting(held);
        let acquired = swapchain.acquire(&device, false)?.context("the first surface")?;
        assert_eq!(landed.lock().last().map(|&(id, _)| id), Some(second), "it came back before it was replaced");
        assert_eq!(swapchain.surface_id(acquired.index), first);
        assert_eq!(swapchain.surfaces.len(), 2, "waiting for it makes no third one");
        Ok(())
    }

    /// The first frame after the main thread changed the layer lands in the
    /// transaction with that change, and the ones after it on their own.
    #[test]
    fn a_frame_lands_with_a_change_to_its_layer() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        let landed = recorded(&swapchain);
        let changes: [fn(&mut SurfaceSwapchain); 5] = [
            |_| {},
            |swapchain| swapchain.set_size(Size { width: DevicePixels(100), height: DevicePixels(80) }),
            |swapchain| {
                swapchain.release();
                swapchain.restore();
            },
            |swapchain| swapchain.set_opaque(false),
            |swapchain| swapchain.layer_will_change(),
        ];
        for change in changes {
            change(&mut swapchain);
            swapchain.show_next(&device)?;
            swapchain.show_next(&device)?;
            swapchain.presenter.wait();
            let landed = std::mem::take(&mut *landed.lock());
            let here = thread::current().id();
            assert_eq!(landed.iter().map(|&(_, thread)| thread == here).collect::<Vec<_>>(), [true, false]);
        }
        Ok(())
    }

    /// A commit on another thread would send the main thread's change along,
    /// before the rest of what it changes.
    #[test]
    fn frames_stay_on_the_main_thread_until_it_commits_a_change() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        let landed = recorded(&swapchain);
        for _ in 0..3 {
            swapchain.show_next(&device)?;
            // The window server only hears of it with the open transaction.
            let front = swapchain.front.context("a frame was shown")?;
            swapchain.surfaces[front].surface.decrement_use_count();
        }
        let front = swapchain.front.context("a frame was shown")?;
        swapchain.surfaces[front].surface.increment_use_count();
        swapchain.show_next(&device)?;
        swapchain.presenter.wait();
        let here = thread::current().id();
        assert_eq!(landed.lock().iter().map(|&(_, thread)| thread == here).collect::<Vec<_>>(), [true, true, true, false]);
        Ok(())
    }

    /// Or a frame of the old size would show stretched to the new one.
    #[test]
    fn a_queued_frame_lands_before_its_layer_changes() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        let landed = recorded(&swapchain);
        swapchain.show_next(&device)?;
        let held = swapchain.presenter.hold();
        swapchain.show_next(&device)?;
        assert_eq!(landed.lock().len(), 1);
        swapchain.presenter.release_when_waiting(held);
        swapchain.layer_will_change();
        assert_eq!(landed.lock().len(), 2);
        // The superlayer must not change it either, as nothing says so first.
        assert!(swapchain.layer.autoresizingMask().is_empty());
        Ok(())
    }

    /// Closing a window waits for the frame on its way to the layer, and
    /// leaves nothing behind that holds the layer.
    #[test]
    fn closing_a_window_waits_for_its_last_frame() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        let landed = recorded(&swapchain);
        swapchain.show_next(&device)?;
        let layers = swapchain.presenter.layers();
        let held = swapchain.presenter.hold();
        swapchain.show_next(&device)?;
        assert_eq!(layers.strong_count(), 2, "the queued present holds the layers");
        swapchain.presenter.release_when_waiting(held);
        drop(swapchain);
        assert_eq!(landed.lock().len(), 2);
        assert_eq!(layers.strong_count(), 0);
        Ok(())
    }

    #[test]
    fn windows_do_not_wait_for_each_other() -> anyhow::Result<()> {
        let (mut one, device) = swapchain()?;
        let (mut other, _) = swapchain()?;
        let landed = (recorded(&one), recorded(&other));
        one.show_next(&device)?;
        let held = one.presenter.hold();
        one.show_next(&device)?;
        for _ in 0..4 {
            other.show_next(&device)?;
        }
        other.presenter.wait();
        assert_eq!((landed.0.lock().len(), landed.1.lock().len()), (1, 4));
        drop(held);
        one.presenter.wait();
        assert_eq!(landed.0.lock().len(), 2);
        Ok(())
    }

    /// A window that moves to another display gets its scale while a frame
    /// for the old one is still queued. That frame's caret stays where its
    /// own scale puts it.
    #[test]
    fn a_queued_frame_keeps_the_scale_it_was_drawn_at() -> anyhow::Result<()> {
        let device = MTLCreateSystemDefaultDevice().context("a Metal device")?;
        let mut swapchain = SurfaceSwapchain::new(true, false);
        swapchain.set_size(SIZE);
        swapchain.layer.setContentsScale(2.0);
        swapchain.show_next(&device)?;
        let scene = crate::blinking_layers::tests::carets(&[(10., 20.)],
            gpui::OpacityCycle::blink(Duration::from_millis(500), Instant::now()));
        swapchain.surfaces[0].surface.increment_use_count();
        let held = swapchain.presenter.hold();
        let acquired = swapchain.acquire(&device, false)?.context("a free surface")?;
        swapchain.present(acquired, frame(1), scene.lifted_quads(), None, false, None, Instant::now());
        swapchain.layer.setContentsScale(1.0);
        drop(held);
        let frames = swapchain.presenter.blinking_frames();
        assert_eq!(frames.iter().map(|frame| (frame.origin.x, frame.size.width)).collect::<Vec<_>>(), [(5., 1.5)]);
        Ok(())
    }

    /// Presents land at any point of the next acquire, which then finds the
    /// surface they gave back instead of making a third.
    #[test]
    fn a_present_landing_during_an_acquire_makes_no_extra_surface() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        for step in 0..20_000 {
            swapchain.show_next(&device)?;
            assert!(swapchain.surfaces.len() <= 2, "a third surface after {step} frames");
        }
        Ok(())
    }

    /// Two surfaces take turns, each coming back with the frame it was given,
    /// and the one on screen is never handed out.
    #[test]
    fn surfaces_alternate_and_remember_their_frames() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        for step in 0..6u64 {
            let acquired = swapchain.acquire(&device, false)?.context("a free surface")?;
            assert_ne!(Some(acquired.index), swapchain.front);
            assert_eq!(acquired.held, step.checked_sub(2).map(frame));
            swapchain.show(acquired, step, Instant::now());
            assert_eq!(swapchain.surfaces.len(), if step == 0 { 1 } else { 2 });
        }
        Ok(())
    }

    /// A surface somebody still reads is passed over: a third is made, then
    /// the frame has to wait, unless it cannot.
    #[test]
    fn a_surface_still_being_read_is_never_written() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        for step in 0..3u64 {
            let acquired = swapchain.acquire(&device, false)?.context("a free surface")?;
            // Stands in for the window server's use of it.
            swapchain.surfaces[acquired.index].surface.increment_use_count();
            swapchain.show(acquired, step, Instant::now());
        }
        assert_eq!(swapchain.surfaces.len(), MAX_SURFACES);
        assert_eq!(swapchain.waiting(), 2);
        assert!(swapchain.acquire(&device, false)?.is_none());

        let required = swapchain.acquire(&device, true)?.context("a surface made for the frame")?;
        assert_eq!(required.held, None);
        swapchain.show(required, 3, Instant::now());
        assert_eq!(swapchain.surfaces.len(), MAX_SURFACES);

        let waiting = swapchain.surfaces.iter().position(|surface| surface.held == Some(frame(1)))
            .context("the second frame's surface")?;
        swapchain.surfaces[waiting].surface.decrement_use_count();
        let acquired = swapchain.acquire(&device, false)?.context("the surface that came back")?;
        assert_eq!((acquired.index, acquired.held), (waiting, Some(frame(1))));
        Ok(())
    }

    /// Without a color space the window server would show the surface in the
    /// display's own.
    #[test]
    fn surfaces_carry_the_windows_color_space() -> anyhow::Result<()> {
        let device = MTLCreateSystemDefaultDevice().context("a Metal device")?;
        // SAFETY: Both are constants CoreGraphics exports.
        let names = unsafe { [(false, kCGColorSpaceSRGB), (true, kCGColorSpaceDisplayP3)] };
        for (use_display_p3, name) in names {
            let surface = super::new_surface(&device, SIZE, use_display_p3)?.surface;
            // SAFETY: Reading a documented property of a live surface.
            let tagged = unsafe { surface.value(kIOSurfaceColorSpace) };
            let expected = CGColorSpace::with_name(Some(name)).and_then(|space| space.property_list());
            assert!(expected.is_some());
            assert_eq!(tagged, expected);
        }
        Ok(())
    }

    /// The layer shows the surface presented last.
    #[test]
    fn a_presented_surface_becomes_the_layers_contents() -> anyhow::Result<()> {
        let device = MTLCreateSystemDefaultDevice().context("a Metal device")?;
        let mut swapchain = SurfaceSwapchain::new(true, false);
        swapchain.set_size(SIZE);
        for step in 0..3 {
            let acquired = swapchain.acquire(&device, false)?.context("a surface")?;
            let expected: *const IOSurfaceRef = &*swapchain.surfaces[acquired.index].surface;
            swapchain.show(acquired, step, Instant::now());
            swapchain.presenter.wait();
            // SAFETY: Reading the contents a layer retains.
            let contents = unsafe { swapchain.layer.contents() }.context("layer contents")?;
            assert_eq!(Retained::as_ptr(&contents).cast::<IOSurfaceRef>(), expected);
        }
        Ok(())
    }

    /// A frame that was started and never presented leaves a surface that is
    /// drawn whole the next time.
    #[test]
    fn an_abandoned_frame_leaves_nothing_to_build_on() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        for step in 0..2 {
            let acquired = swapchain.acquire(&device, false)?.context("a free surface")?;
            swapchain.show(acquired, step, Instant::now());
        }
        assert_eq!(swapchain.acquire(&device, false)?.context("a free surface")?.held, Some(frame(0)));
        assert_eq!(swapchain.acquire(&device, false)?.context("a free surface")?.held, None);
        Ok(())
    }

    #[test]
    fn a_quiet_or_hidden_window_keeps_only_what_it_shows() -> anyhow::Result<()> {
        let (mut swapchain, device) = swapchain()?;
        assert!(!swapchain.has_spares());
        let start = Instant::now();
        for step in 0..2 {
            let acquired = swapchain.acquire(&device, false)?.context("a free surface")?;
            swapchain.show(acquired, step, start);
        }
        assert!(swapchain.has_spares());
        swapchain.trim(start + SURFACE_IDLE_AFTER / 2);
        assert_eq!(swapchain.surfaces.len(), 2);
        swapchain.trim(start + SURFACE_IDLE_AFTER);
        assert_eq!(swapchain.surfaces.len(), 1);
        assert!(!swapchain.has_spares());
        assert_eq!(swapchain.front, Some(0));
        assert_eq!(swapchain.surfaces[0].held, Some(frame(1)));

        let acquired = swapchain.acquire(&device, false)?.context("a free surface")?;
        swapchain.show(acquired, 2, start);
        swapchain.release();
        assert!(swapchain.is_released());
        assert_eq!(swapchain.surfaces.len(), 1);
        assert_eq!(swapchain.surfaces[0].held, Some(frame(2)));

        swapchain.set_size(Size { width: DevicePixels(64), height: DevicePixels(64) });
        assert!(swapchain.surfaces.is_empty() && swapchain.front.is_none());
        Ok(())
    }
}
