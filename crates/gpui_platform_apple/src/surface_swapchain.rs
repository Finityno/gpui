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

use anyhow::{Context as _, Result};
use crate::blinking_layers::BlinkingLayers;
use gpui::{DevicePixels, LiftedQuad, Size};
use objc2::{rc::Retained, runtime::{AnyObject, ProtocolObject}};
use objc2_core_foundation::{CFDictionary, CFRetained, CFString, CFType, kCFBooleanTrue};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3, kCGColorSpaceSRGB};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferCreate, CVPixelBufferGetIOSurface,
    kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey,
    kCVPixelFormatType_32BGRA, kCVPixelFormatType_Lossless_32BGRA, kCVReturnSuccess,
};
use objc2_io_surface::{IOSurfaceRef, kIOSurfaceColorSpace};
use objc2_metal::{MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTexture, MTLTextureUsage};
use objc2_quartz_core::{CAAutoresizingMask, CALayer, CATransaction};
use std::{ptr::{self, NonNull}, time::{Duration, Instant}};

type MetalTexture = Retained<ProtocolObject<dyn MTLTexture>>;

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
    pub(crate) upload_generation: Option<u64>,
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
    blinking: BlinkingLayers,
    use_display_p3: bool,
    size: Size<DevicePixels>,
    surfaces: Vec<WindowSurface>,
    /// The surface the layer shows.
    front: Option<usize>,
    released: bool,
    /// Keeps frames from the layer, and so from Core Animation.
    #[cfg(test)]
    pub(crate) detached: bool,
}

impl SurfaceSwapchain {
    pub(crate) fn new(opaque: bool, use_display_p3: bool) -> Self {
        let layer = CALayer::new();
        layer.setOpaque(opaque);
        layer.setNeedsDisplayOnBoundsChange(true);
        layer.setAutoresizingMask(
            CAAutoresizingMask::LayerWidthSizable | CAAutoresizingMask::LayerHeightSizable,
        );
        Self {
            layer,
            blinking: BlinkingLayers::new(use_display_p3),
            use_display_p3,
            size: Size::default(),
            surfaces: Vec::new(),
            front: None,
            released: false,
            #[cfg(test)]
            detached: false,
        }
    }

    pub(crate) fn layer(&self) -> &Retained<CALayer> {
        &self.layer
    }

    /// Whether [`Self::present`] can show lifted quads.
    pub(crate) fn shows_lifted_quads(&self) -> bool {
        self.blinking.is_available()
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
            .filter(|(index, surface)| Some(*index) != self.front && surface.surface.is_in_use())
            .count()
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
        // The latest one shown changed least since, and leaves a surface that
        // only a burst needed to grow idle.
        let free = self.surfaces.iter().enumerate()
            .filter(|(index, surface)| Some(*index) != self.front && !surface.surface.is_in_use())
            .max_by_key(|(_, surface)| surface.presented_at)
            .map(|(index, _)| index);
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

    /// Shows `acquired`, which holds `held` once the GPU is done. Its command
    /// buffer has to be scheduled by now; see the module's safety note.
    /// `lifted` are the quads left out of the frame, which appear above it at
    /// the same moment.
    pub(crate) fn present(
        &mut self,
        acquired: AcquiredSurface,
        held: HeldFrame,
        lifted: &[LiftedQuad],
        now: Instant,
    ) {
        let surface = &mut self.surfaces[acquired.index];
        surface.held = Some(held);
        surface.presented_at = Some(now);
        self.front = Some(acquired.index);
        self.show(acquired.index, lifted);
        if self.surfaces.len() > MAX_SURFACES {
            self.trim_excess();
        }
    }

    fn show(&mut self, index: usize, lifted: &[LiftedQuad]) {
        #[cfg(test)]
        if self.detached {
            return;
        }
        let contents: &AnyObject = self.surfaces[index].surface.as_ref();
        // Joins the transaction that resizes the window when there is one;
        // otherwise this commit sends it to the window server right away.
        CATransaction::begin();
        CATransaction::setDisableActions(true);
        // SAFETY: An IOSurface is a documented kind of layer contents on macOS, and the layer
        // retains it.
        unsafe { self.layer.setContents(Some(contents)) };
        self.blinking.show(lifted, &self.layer, self.size);
        CATransaction::commit();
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
                return Ok(WindowSurface { surface, texture, held: None, presented_at: None });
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

fn surface_texture(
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

    const SIZE: Size<DevicePixels> = Size { width: DevicePixels(200), height: DevicePixels(120) };

    fn frame(content_id: u64) -> HeldFrame {
        HeldFrame { upload_generation: None, content_id, advanced_at: None }
    }

    fn swapchain() -> anyhow::Result<(SurfaceSwapchain, Retained<ProtocolObject<dyn MTLDevice>>)> {
        let device = MTLCreateSystemDefaultDevice().context("a Metal device")?;
        let mut swapchain = SurfaceSwapchain::new(true, false);
        swapchain.set_size(SIZE);
        // Core Animation holds what a layer shows for as long as it likes, so
        // the tests say themselves which surfaces are being read.
        swapchain.detached = true;
        Ok((swapchain, device))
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
            swapchain.present(acquired, frame(step), &[], Instant::now());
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
            swapchain.present(acquired, frame(step), &[], Instant::now());
        }
        assert_eq!(swapchain.surfaces.len(), MAX_SURFACES);
        assert_eq!(swapchain.waiting(), 2);
        assert!(swapchain.acquire(&device, false)?.is_none());

        let required = swapchain.acquire(&device, true)?.context("a surface made for the frame")?;
        assert_eq!(required.held, None);
        swapchain.present(required, frame(3), &[], Instant::now());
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
        let (mut swapchain, device) = swapchain()?;
        swapchain.detached = false;
        for step in 0..2 {
            let acquired = swapchain.acquire(&device, false)?.context("a surface")?;
            let expected: *const IOSurfaceRef = &*swapchain.surfaces[acquired.index].surface;
            swapchain.present(acquired, frame(step), &[], Instant::now());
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
            swapchain.present(acquired, frame(step), &[], Instant::now());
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
            swapchain.present(acquired, frame(step), &[], start);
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
        swapchain.present(acquired, frame(2), &[], start);
        swapchain.release();
        assert!(swapchain.is_released());
        assert_eq!(swapchain.surfaces.len(), 1);
        assert_eq!(swapchain.surfaces[0].held, Some(frame(2)));

        swapchain.set_size(Size { width: DevicePixels(64), height: DevicePixels(64) });
        assert!(swapchain.surfaces.is_empty() && swapchain.front.is_none());
        Ok(())
    }
}
