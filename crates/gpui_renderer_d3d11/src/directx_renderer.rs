use std::{
    any::Any,
    cell::Cell,
    ffi::c_void,
    ops::Range,
    ptr::NonNull,
    rc::{Rc, Weak},
    slice,
};

use anyhow::{Context, Result};
use gpui_util::ResultExt;
use windows::{
    Win32::{
        Foundation::HWND,
        Graphics::{
            Direct3D::*,
            Direct3D11::*,
            DirectComposition::*,
            Dxgi::{Common::*, *},
        },
    },
    core::{HSTRING, Interface},
};

use crate::directx_renderer::shader_resources::{ShaderModule, ShaderStage, shader_bytes};
use crate::*;
use backdrop_blur::BackdropBlurs;
use gpui::*;

mod backdrop_blur;

/// Set to `true` or `1` to present through an HWND swap chain instead of
/// DirectComposition.
pub const DISABLE_DIRECT_COMPOSITION: &str = "GPUI_DISABLE_DIRECT_COMPOSITION";
const RENDER_TARGET_FORMAT: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;
/// Shader resource slots of the path curve and paint tables (`path_curves`
/// and `path_paints` in shaders.hlsl). The slots before them are taken by the
/// instance buffer, the quad indices, the rounded clips and the backdrop blur
/// source.
const PATH_CURVES_SLOT: u32 = 5;

/// Renders GPUI scenes into a window using Direct3D 11.
pub struct DirectXRenderer {
    rounded_clip_buffer: Option<ID3D11Buffer>,
    rounded_clip_view: Option<ID3D11ShaderResourceView>,
    rounded_clip_capacity: usize,
    hwnd: HWND,
    atlas: Rc<DirectXAtlas>,
    resources: Option<DirectXResources>,
    globals: DirectXGlobalElements,
    pipelines: DirectXRenderPipelines,
    direct_composition: Option<DirectComposition>,
    font_rendering_params: FontRenderingParams,
    frame_scratch: FrameScratch,

    width: u32,
    height: u32,
    /// Set when a resize failed on a device that was not lost. The swap
    /// chains may then have no back buffers to draw into, and `width` and
    /// `height` already name the size that was asked for, so the next
    /// [`DirectXRenderer::resize`] to that size runs again instead of being
    /// skipped as unchanged.
    resize_failed: bool,
    /// What a device-lost recovery in progress rebuilds: whether
    /// DirectComposition was off, taken by its first attempt from the
    /// resources it then releases. An attempt that fails has released them,
    /// so a retry reads it from here.
    recovering_composition: Option<bool>,

    /// Render into an owned offscreen texture rather than the swap chain, so frames can be
    /// read back. Preserved across device-lost recovery.
    headless: bool,

    /// Whether we want to skip drwaing due to device lost events.
    ///
    /// In that case we want to discard the first frame that we draw as we got reset in the middle of a frame
    /// meaning we lost all the allocated gpu textures and scene resources.
    skip_draws: bool,

    /// How many times the swap chain has been resized, and whether the
    /// launch-storm summary (resize count at first present) was logged yet.
    /// Instrumentation for the Windows memory baseline work: launch is a known
    /// resize storm, and each resize used to stack a full generation of
    /// window-sized GPU surfaces.
    resize_count: u32,
    logged_first_present: bool,

    /// The backdrop blur pipeline and scratch textures, created by the first
    /// frame that carries a blur.
    backdrop_blurs: BackdropBlurs,
    // Drop last so the shared context flushes after our resources are released.
    devices: Option<DirectXRendererDevices>,
}

/// Direct3D objects
pub(crate) struct DirectXRendererDevices {
    pub(crate) adapter: IDXGIAdapter1,
    pub(crate) dxgi_factory: IDXGIFactory6,
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
    dxgi_device: Option<IDXGIDevice>,
    annotation: Option<ID3DUserDefinedAnnotation>,
}

struct DirectXResources {
    // Direct3D rendering objects
    swap_chain: IDXGISwapChain1,
    render_target: Option<ID3D11Texture2D>,
    render_target_view: Option<ID3D11RenderTargetView>,
    // `Option` so a resize can drop the outgoing texture before the
    // replacement is created; it is rebuilt in the same call.
    depth_stencil_texture: Option<ID3D11Texture2D>,
    depth_stencil_view: Option<ID3D11DepthStencilView>,
    viewport: D3D11_VIEWPORT,

    /// Render into an owned offscreen texture instead of the swap chain back buffer. A
    /// flip-model back buffer is not a dependable `CopyResource` source, so headless
    /// rendering needs a target it can actually read back.
    headless: bool,
}

struct DirectXRenderPipelines {
    shadow_pipeline: PipelineState<Shadow>,
    quad_pipeline: PipelineState<Quad>,
    /// Alpha-preserving blend for glass-content quads, used instead of
    /// `quad_pipeline`'s blend state for quads marked as glass content.
    quad_glass_blend_state: ID3D11BlendState,
    opaque_quad_pipeline: OpaqueQuadPipeline,
    path_tile_pipeline: PipelineState<PathTile>,
    path_curves: StructuredBuffer<PathCurve>,
    path_paints: StructuredBuffer<PathPaint>,
    underline_pipeline: PipelineState<Underline>,
    mono_sprites: PipelineState<MonochromeSprite>,
    subpixel_sprites: PipelineState<SubpixelSprite>,
    poly_sprites: PipelineState<PolychromeSprite>,
    /// Erases a native view's rect: blending is off, so its transparent
    /// output replaces what was drawn beneath the view.
    native_views: PipelineState<NativeViewInstance>,
}

/// `NativeView` in shaders.hlsl.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct NativeViewInstance {
    bounds: Bounds<ScaledPixels>,
    content_mask: Bounds<ScaledPixels>,
}

#[derive(Default)]
struct FrameScratch {
    /// Every path of the scene being drawn, flattened into the tables the
    /// path tile shader reads.
    path_paints: Vec<PathPaint>,
    path_curves: Vec<PathCurve>,
    path_tiles: Vec<PathTile>,
    native_views: Vec<NativeViewInstance>,
}

struct DirectXGlobalElements {
    rasterizer: ID3D11RasterizerState,
    global_params_buffer: Option<ID3D11Buffer>,
    batch_params_buffer: Option<ID3D11Buffer>,
    sampler: Option<ID3D11SamplerState>,
}

struct Annotation<'a>(&'a ID3DUserDefinedAnnotation);

impl<'a> Annotation<'a> {
    fn new(annotation: &'a ID3DUserDefinedAnnotation, label: HSTRING) -> Self {
        unsafe { annotation.BeginEvent(&label) };
        Self(annotation)
    }
}

impl Drop for Annotation<'_> {
    fn drop(&mut self) {
        unsafe { self.0.EndEvent() };
    }
}

struct DirectComposition {
    comp_device: IDCompositionDevice,
    // Keep these COM objects alive for the lifetime of the visual tree. They
    // are not otherwise read after the tree is attached to the target.
    #[allow(dead_code)]
    comp_target: IDCompositionTarget,
    #[allow(dead_code)]
    root_visual: IDCompositionVisual,
    base_visual: IDCompositionVisual,
    /// Beneath `base_visual`: native surfaces show through the holes the
    /// renderer erases in the scene where their native views are.
    portal_container: IDCompositionVisual,
    /// Every portal created under this tree that may still be alive, so an
    /// attached one can be found from its visual and placed from each scene.
    portals: Vec<Weak<DirectCompositionPortal>>,
    /// The attached native views the last placed scene showed, back to front.
    stacking: Vec<NativeViewId>,
    background: NativeViewBackground,
}

/// A solid colour beneath the portals of an opaque window that shows native
/// views. The window has no redirection bitmap, so wherever a hole in the
/// scene is ahead of or behind its portal (a view moving or resizing, or not
/// painted yet) the desktop would show through instead.
enum NativeViewBackground {
    Absent,
    Shown {
        /// A child of the root visual beneath the portal container, scaled
        /// from its one-pixel surface past any client area, so it needs no
        /// work when the window resizes.
        visual: IDCompositionVisual,
        surface: IDCompositionSurface,
        /// BGRA, as the surface stores it.
        color: [u8; 4],
    },
}

/// What [`NativeViewBackground`]'s one-pixel surface is scaled to: larger
/// than the client area of a window spanning several 8K displays.
const NATIVE_VIEW_BACKGROUND_EXTENT: f32 = 32768.;

/// The colour an opaque window keeps beneath its native views while it draws
/// `scene`, as BGRA bytes: the background of the last painted view that has
/// one, as macOS uses for its window background. A translucent window gets
/// none, since its backdrop is meant to show.
fn native_view_background(scene: &Scene, opaque: bool) -> Option<[u8; 4]> {
    if !opaque {
        return None;
    }
    let to_byte = |channel: f32| (channel.clamp(0., 1.) * 255.).round() as u8;
    scene
        .native_views
        .iter()
        .rev()
        .map(|native_view| Rgba::from(native_view.background))
        .find(|background| background.a > 0.)
        .map(|Rgba { r, g, b, .. }| [to_byte(b), to_byte(g), to_byte(r), u8::MAX])
}

fn fill_native_view_background(
    surface: &IDCompositionSurface,
    device_context: &ID3D11DeviceContext,
    color: [u8; 4],
) -> Result<()> {
    let mut offset = windows::Win32::Foundation::POINT::default();
    let texture: ID3D11Texture2D = unsafe { surface.BeginDraw(None, &mut offset) }?;
    // The surface may be a tile of a shared texture, so only its own texel is
    // written, at the offset BeginDraw hands out.
    let written = u32::try_from(offset.x)
        .ok()
        .zip(u32::try_from(offset.y).ok())
        .context("DirectComposition surface at a negative offset")
        .map(|(left, top)| unsafe {
            device_context.UpdateSubresource(
                &texture,
                0,
                Some(&D3D11_BOX {
                    left,
                    top,
                    front: 0,
                    right: left + 1,
                    bottom: top + 1,
                    back: 1,
                }),
                color.as_ptr().cast(),
                4,
                4,
            );
        });
    let ended = unsafe { surface.EndDraw() }.context("ending a draw into a DirectComposition surface");
    written.and(ended)
}

struct DirectCompositionPortal {
    comp_device: IDCompositionDevice,
    container: IDCompositionVisual,
    visual: IDCompositionVisual,
    clip: IDCompositionRectangleClip,
    /// Whether `visual` is a child of `container`, which is what shows it.
    in_container: Cell<bool>,
    control: Cell<PortalControl>,
}

/// Who places a portal.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PortalControl {
    /// The host, through [`PlatformNativeSurface::set_bounds`] and
    /// [`PlatformNativeSurface::set_visible`].
    Host {
        /// The bounds last committed. Prepaint places every portal each
        /// frame, and a DirectComposition commit for bounds that did not
        /// change is work the compositor does for nothing.
        bounds: Option<Bounds<DevicePixels>>,
    },
    /// GPUI, from every drawn scene, while a native view is attached to it.
    Attached {
        id: NativeViewId,
        placement: AppliedPlacement,
    },
}

/// What the visual tree holds for an attached portal.
#[derive(Clone, Copy, Debug, PartialEq)]
enum AppliedPlacement {
    /// A change was not committed, so the next scene places it again.
    Unknown,
    Hidden,
    Shown(PortalPlacement),
}

/// Where an attached portal shows, in device pixels from the top left of the
/// window's client area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PortalPlacement {
    /// The whole view, where its content is laid out.
    bounds: Bounds<DevicePixels>,
    /// The part of `bounds` its content mask leaves visible.
    visible: Bounds<DevicePixels>,
}

impl PortalPlacement {
    /// Returns `None` when the content mask leaves none of the view visible.
    fn new(bounds: Bounds<ScaledPixels>, content_mask: Bounds<ScaledPixels>) -> Option<Self> {
        // Edges are rounded on their own, as the rasterizer covers the pixels
        // whose centres the hole's edges enclose.
        let to_device = |bounds: Bounds<ScaledPixels>| {
            let left = bounds.origin.x.0.round() as i32;
            let top = bounds.origin.y.0.round() as i32;
            let right = (bounds.origin.x.0 + bounds.size.width.0).round() as i32;
            let bottom = (bounds.origin.y.0 + bounds.size.height.0).round() as i32;
            Bounds {
                origin: point(DevicePixels(left), DevicePixels(top)),
                size: size(DevicePixels(right - left), DevicePixels(bottom - top)),
            }
        };
        let visible = to_device(bounds.intersect(&content_mask));
        if visible.size.width.0 <= 0 || visible.size.height.0 <= 0 {
            return None;
        }
        Some(Self {
            bounds: to_device(bounds),
            visible,
        })
    }
}

/// Keeps a native view attached to its portal. Dropping it hands the portal
/// back to its host, hidden.
struct PortalAttachment {
    portal: Weak<DirectCompositionPortal>,
}

impl Drop for DirectXRendererDevices {
    fn drop(&mut self) {
        // SAFETY: the context is live and every renderer rebinds its pipeline before drawing.
        unsafe {
            self.device_context.ClearState();
            self.device_context.Flush();
        }
    }
}

impl DirectXRendererDevices {
    pub(crate) fn new(
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let DirectXDevices {
            adapter,
            dxgi_factory,
            device,
            device_context,
        } = directx_devices;
        let dxgi_device = if disable_direct_composition {
            None
        } else {
            Some(device.cast().context("Creating DXGI device")?)
        };
        let annotation = device_context.cast().ok();

        Ok(Self {
            adapter: adapter.clone(),
            dxgi_factory: dxgi_factory.clone(),
            device: device.clone(),
            device_context: device_context.clone(),
            dxgi_device,
            annotation,
        })
    }
}

impl DirectXRenderer {
    /// Creates the renderer for a window, drawing text with the platform's
    /// font rendering preferences.
    pub fn new(
        hwnd: HWND,
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
        font_rendering_params: FontRenderingParams,
    ) -> Result<Self> {
        if disable_direct_composition {
            log::info!("Direct Composition is disabled.");
        }

        let devices = DirectXRendererDevices::new(directx_devices, disable_direct_composition)
            .context("Creating DirectX devices")?;
        let atlas = Rc::new(DirectXAtlas::new(&devices.device, &devices.device_context));

        let resources = DirectXResources::new(&devices, 1, 1, hwnd, disable_direct_composition, false)
            .context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectX global elements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectX render pipelines")?;

        let direct_composition = if disable_direct_composition {
            None
        } else {
            let composition = DirectComposition::new(devices.dxgi_device.as_ref().unwrap(), hwnd)
                .context("Creating DirectComposition")?;
            composition
                .set_swap_chain(&resources.swap_chain)
                .context("Setting swap chain for DirectComposition")?;
            Some(composition)
        };

        Ok(DirectXRenderer {
            rounded_clip_buffer: None,
            rounded_clip_view: None,
            rounded_clip_capacity: 0,
            hwnd,
            atlas,
            devices: Some(devices),
            resources: Some(resources),
            globals,
            pipelines,
            direct_composition,
            font_rendering_params,
            frame_scratch: FrameScratch::default(),
            width: 1,
            height: 1,
            resize_failed: false,
            recovering_composition: None,
            headless: false,
            skip_draws: false,
            resize_count: 0,
            logged_first_present: false,
            backdrop_blurs: BackdropBlurs::default(),
        })
    }

    /// A renderer with no window behind it, for rendering scenes to images in tests.
    ///
    /// Uses a composition swap chain, which unlike the HWND variant needs no window to exist,
    /// and skips DirectComposition entirely (that does need an HWND). Everything downstream —
    /// pipelines, shaders, blend states, the atlas — is the same as the windowed path, which is
    /// the point: an image produced here went through the real renderer.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn new_headless(directx_devices: &DirectXDevices) -> Result<Self> {
        Self::new_windowless(directx_devices, true)
    }

    /// A renderer on a composition swap chain with no window and no
    /// DirectComposition tree. `headless` renders into an owned texture that
    /// can be read back; otherwise the render target is the swap chain's own
    /// back buffer, as a windowed renderer's is, so a test can exercise the
    /// contract `ResizeBuffers` holds a windowed renderer to.
    #[cfg(any(feature = "headless-renderer", test))]
    fn new_windowless(directx_devices: &DirectXDevices, headless: bool) -> Result<Self> {
        let devices = DirectXRendererDevices::new(directx_devices, false)
            .context("Creating DirectX devices")?;
        let atlas = Rc::new(DirectXAtlas::new(&devices.device, &devices.device_context));
        let resources = DirectXResources::new(&devices, 1, 1, HWND::default(), false, headless)
            .context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectX global elements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectX render pipelines")?;

        Ok(DirectXRenderer {
            rounded_clip_buffer: None,
            rounded_clip_view: None,
            rounded_clip_capacity: 0,
            hwnd: HWND::default(),
            atlas,
            devices: Some(devices),
            resources: Some(resources),
            globals,
            pipelines,
            direct_composition: None,
            font_rendering_params: FontRenderingParams::system(),
            frame_scratch: FrameScratch::default(),
            width: 1,
            height: 1,
            resize_failed: false,
            recovering_composition: None,
            headless,
            skip_draws: false,
            resize_count: 0,
            logged_first_present: false,
            backdrop_blurs: BackdropBlurs::default(),
        })
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn new_offscreen(devices: &DirectXDevices, params: FontRenderingParams) -> Result<Self> {
        let mut renderer = Self::new_windowless(devices, true)?;
        renderer.font_rendering_params = params;
        Ok(renderer)
    }

    #[cfg(test)]
    pub(crate) fn render_target(&self) -> Option<ID3D11Texture2D> {
        self.resources.as_ref()?.render_target.clone()
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn check_device(&self) -> Result<()> {
        let devices = self.devices.as_ref().context("missing renderer device")?;
        // SAFETY: The renderer holds the device through this query.
        unsafe { devices.device.GetDeviceRemovedReason()? };
        Ok(())
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn flush(&self) {
        if let Some(devices) = &self.devices {
            // SAFETY: The renderer owns the immediate context on the drawing thread.
            unsafe { devices.device_context.Flush() };
        }
    }

    /// Copies the render target back to the CPU as RGBA.
    ///
    /// Must be called after `draw` and before any present. The render target is
    /// `DXGI_FORMAT_B8G8R8A8_UNORM`, so the channels are swapped on the way out.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn read_back_render_target(&self) -> Result<image::RgbaImage> {
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_USAGE_STAGING,
        };

        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let render_target = resources
            .render_target
            .as_ref()
            .context("render target missing")?;

        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { render_target.GetDesc(&mut desc) };
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };

        let mut staging: Option<ID3D11Texture2D> = None;
        unsafe {
            devices
                .device
                .CreateTexture2D(&staging_desc, None, Some(&mut staging))
        }
        .context("Creating staging texture for readback")?;
        let staging = staging.context("staging texture missing")?;

        let mut pixels = vec![0u8; (desc.Width * desc.Height * 4) as usize];
        unsafe {
            devices.device_context.CopyResource(&staging, render_target);
            let mut mapped = std::mem::zeroed();
            devices
                .device_context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .context("Mapping staging texture")?;
            for row in 0..desc.Height as usize {
                let source = (mapped.pData as *const u8).add(row * mapped.RowPitch as usize);
                let destination = row * desc.Width as usize * 4;
                for column in 0..desc.Width as usize {
                    let bgra = source.add(column * 4);
                    let rgba = &mut pixels[destination + column * 4..][..4];
                    rgba[0] = *bgra.add(2);
                    rgba[1] = *bgra.add(1);
                    rgba[2] = *bgra;
                    rgba[3] = *bgra.add(3);
                }
            }
            devices.device_context.Unmap(&staging, 0);
        }

        image::RgbaImage::from_raw(desc.Width, desc.Height, pixels)
            .context("Rendered pixels did not fit the image dimensions")
    }

    pub fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    fn pre_draw(&mut self, clear_color: &[f32; 4]) -> Result<()> {
        let resources = self.resources.as_ref().context("resources missing")?;
        let render_target_view = &resources.render_target_view;
        let device_context = &self
            .devices
            .as_ref()
            .expect("devices missing")
            .device_context;
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        } = self.font_rendering_params;
        update_buffer(
            device_context,
            self.globals.global_params_buffer.as_ref().unwrap(),
            &[GlobalParams {
                gamma_ratios,
                viewport_size: [resources.viewport.Width, resources.viewport.Height],
                grayscale_enhanced_contrast,
                subpixel_enhanced_contrast,
                is_bgr: is_bgr as u32,
                _pad: [0; 3],
            }],
        )?;
        unsafe {
            device_context.ClearRenderTargetView(
                render_target_view
                    .as_ref()
                    .context("missing render target view")?,
                clear_color,
            );
            device_context.ClearDepthStencilView(
                resources
                    .depth_stencil_view
                    .as_ref()
                    .context("missing depth stencil view")?,
                D3D11_CLEAR_DEPTH.0,
                0.0,
                0,
            );
            device_context.OMSetRenderTargets(
                Some(slice::from_ref(render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
            device_context.RSSetState(&self.globals.rasterizer);
            device_context.RSSetViewports(Some(slice::from_ref(&resources.viewport)));
            device_context
                .VSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
            device_context
                .VSSetConstantBuffers(1, Some(slice::from_ref(&self.globals.batch_params_buffer)));
            device_context
                .PSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
        }
        Ok(())
    }

    #[inline]
    fn present(&mut self) -> Result<()> {
        let result = unsafe {
            self.resources
                .as_ref()
                .expect("resources missing")
                .swap_chain
                .Present(0, DXGI_PRESENT(0))
        };
        crate::note_present(self.hwnd, self.direct_composition.is_some(), result.0);
        if !self.logged_first_present {
            self.logged_first_present = true;
            // The launch resize storm in one line: how many swap-chain
            // generations were built before anything reached the screen.
            log::info!(
                "[directx-mem] first present after {} swap-chain resizes (commit {})",
                self.resize_count,
                private_commit_label(),
            );
        }
        result.ok().context("Presenting swap chain failed")
    }

    pub fn handle_device_lost(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        try_to_recover_from_device_lost(|| {
            self.handle_device_lost_impl(directx_devices)
                .context("DirectXRenderer handling device lost")
        })
    }

    fn handle_device_lost_impl(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        let disable_direct_composition = *self
            .recovering_composition
            .get_or_insert(self.direct_composition.is_none());

        #[cfg(debug_assertions)]
        if let Some(devices) = &self.devices {
            report_live_objects(&devices.device)
                .context("Failed to report live objects after device lost")
                .log_err();
        }

        self.resources.take();
        self.backdrop_blurs = BackdropBlurs::default();
        self.rounded_clip_buffer.take();
        self.rounded_clip_view.take();
        self.rounded_clip_capacity = 0;
        #[cfg(debug_assertions)]
        let previous = self.devices.as_ref().map(|devices| devices.device.clone());
        self.direct_composition.take();
        self.devices.take();
        #[cfg(debug_assertions)]
        if let Some(device) = previous {
            report_live_objects(&device)
                .context("Failed to report live objects after device lost")
                .log_err();
        }

        let devices = DirectXRendererDevices::new(directx_devices, disable_direct_composition)
            .context("Recreating DirectX devices")?;
        let resources = DirectXResources::new(
            &devices,
            self.width,
            self.height,
            self.hwnd,
            disable_direct_composition,
            self.headless,
        )
        .context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectXGlobalElements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectXRenderPipelines")?;

        let direct_composition = if disable_direct_composition {
            None
        } else {
            let composition =
                DirectComposition::new(devices.dxgi_device.as_ref().unwrap(), self.hwnd)?;
            composition.set_swap_chain(&resources.swap_chain)?;
            Some(composition)
        };

        self.atlas
            .handle_device_lost(&devices.device, &devices.device_context);

        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }
        self.devices = Some(devices);
        self.resources = Some(resources);
        self.globals = globals;
        self.pipelines = pipelines;
        self.direct_composition = direct_composition;
        self.recovering_composition = None;
        self.skip_draws = true;
        // The rebuilt swap chains were created at the recorded size.
        self.resize_failed = false;
        Ok(())
    }

    /// Whether the Direct3D device has been removed (driver reset, TDR, adapter
    /// change). `GetDeviceRemovedReason` is answered by the D3D runtime, so it
    /// is safe to ask on a dead device — unlike every other call this renderer
    /// makes, which is forwarded into the vendor's user-mode driver.
    fn device_is_lost(&self) -> bool {
        self.devices
            .as_ref()
            .is_none_or(|devices| unsafe { devices.device.GetDeviceRemovedReason() }.is_err())
    }

    /// Stops the renderer touching the driver once the device is gone, and
    /// says whether it did.
    ///
    /// Recovery happens on the vsync thread (`handle_gpu_device_lost`), which
    /// deliberately waits a few hundred milliseconds before recreating the
    /// devices and only then hands them to this renderer through
    /// `handle_device_lost`. Until that arrives the main thread keeps
    /// receiving WM_PAINT, WM_SIZE and input-driven redraws, and each of
    /// those would otherwise drive a removed device through the user-mode
    /// driver. The D3D contract says such calls fail cleanly; in practice
    /// AMD's driver has faulted inside the process heap on exactly this
    /// path, taking the whole app down. So the first sign of removal parks
    /// the renderer in `skip_draws` and every later entry point bails
    /// before its first driver call. `handle_device_lost_impl` re-arms
    /// `skip_draws` on the fresh devices and `mark_drawable` lifts it.
    fn quiesce_if_device_lost(&mut self) -> bool {
        if !self.device_is_lost() {
            return false;
        }
        if !self.skip_draws {
            log::warn!(
                "DirectX device removed; skipping draws until the vsync thread recreates it"
            );
            self.skip_draws = true;
        }
        true
    }

    /// A draw that failed because the device went away mid-frame is not an
    /// error worth reporting — the vsync thread is already on its way with
    /// new devices — but it must park the renderer like a detected removal.
    fn absorb_device_lost(&mut self, result: Result<()>) -> Result<()> {
        if result.is_err() && self.quiesce_if_device_lost() {
            return Ok(());
        }
        result
    }

    pub fn draw(&mut self, scene: &Scene, clear_color: [f32; 4]) -> Result<()> {
        if self.skip_draws || self.quiesce_if_device_lost() || !self.can_draw() {
            // skip drawing this frame, we just recovered from a device lost event
            // and so likely do not have the textures anymore that are required for drawing
            return Ok(());
        }
        let result = self.draw_inner(scene, clear_color);
        self.absorb_device_lost(result)
    }

    fn draw_inner(&mut self, scene: &Scene, clear_color: [f32; 4]) -> Result<()> {
        self.render(scene, clear_color)?;
        self.backdrop_blurs.note_frame(!scene.backdrop_blurs.is_empty());
        self.atlas.on_frame_drawn(scene);
        // An opaque clear colour is what makes the window opaque here: a
        // translucent window renders opaque too while it is inactive.
        let background = native_view_background(scene, clear_color[3] >= 1.);
        let placed = match (self.direct_composition.as_mut(), self.devices.as_ref()) {
            (Some(composition), Some(devices)) => {
                let placed = composition.place_native_views(scene);
                composition.show_native_view_background(&devices.device_context, background)
                    || placed
            }
            _ => false,
        };
        let presented = self.present();
        // Committed right after the present, so the compositor takes the
        // moved portals and the frame with their holes moved together.
        if placed && let Some(composition) = self.direct_composition.as_mut() {
            composition.commit_native_view_placement();
        }
        presented
    }

    /// Clear the base render target to `clear_color` and encode every
    /// primitive batch of `scene` into it, without presenting. Shared by
    /// [`draw`](Self::draw) (which then presents) and
    /// [`render_to_image`](Self::render_to_image) (which reads the target back
    /// instead), so the two cannot drift.
    fn render(&mut self, scene: &Scene, clear_color: [f32; 4]) -> Result<()> {
        self.pre_draw(&clear_color)?;
        self.draw_scene(scene)
    }

    pub fn create_native_surface(&mut self) -> Result<Rc<dyn PlatformNativeSurface>> {
        let portal = self
            .direct_composition
            .as_mut()
            .context("DirectComposition is disabled")?
            .create_portal()?;
        Ok(portal)
    }

    /// Hands the portal whose visual is `view` to GPUI, which places it from
    /// every drawn scene from now on. `None` when DirectComposition is off,
    /// `view` is not a portal this renderer's tree holds, or a native view is
    /// already attached to it.
    pub fn attach_native_view(
        &mut self,
        id: NativeViewId,
        view: NonNull<c_void>,
    ) -> Option<Box<dyn Any>> {
        self.direct_composition.as_mut()?.attach_native_view(id, view)
    }

    fn upload_rounded_clips(&mut self, scene: &Scene) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let required = scene.rounded_clips.len().max(1);
        if self.rounded_clip_capacity < required || self.rounded_clip_capacity > required.saturating_mul(4) {
            anyhow::ensure!(required <= MAX_INSTANCE_BUFFER_SIZE / std::mem::size_of::<gpui::RoundedClipNode>(),
                "rounded clip table exceeds buffer limit");
            let capacity = required.next_power_of_two();
            let buffer = create_buffer(&devices.device, std::mem::size_of::<gpui::RoundedClipNode>(), capacity)?;
            self.rounded_clip_view = create_buffer_view(&devices.device, &buffer)?;
            self.rounded_clip_buffer = Some(buffer);
            self.rounded_clip_capacity = capacity;
        }
        let buffer = self.rounded_clip_buffer.as_ref().context("rounded clip buffer missing")?;
        if !scene.rounded_clips.is_empty() {
            update_buffer(&devices.device_context, buffer, &scene.rounded_clips)?;
        }
        unsafe { devices.device_context.PSSetShaderResources(3, Some(std::slice::from_ref(&self.rounded_clip_view))); }
        Ok(())
    }

    fn draw_scene(&mut self, scene: &Scene) -> Result<()> {
        self.upload_rounded_clips(scene)?;
        self.upload_scene_buffers(scene)?;
        self.update_quad_indices(scene)?;

        let annotation = self
            .devices
            .as_ref()
            .and_then(|devices| devices.annotation.clone())
            .filter(|annotation| unsafe { annotation.GetStatus().as_bool() });

        if !scene.opaque_quad_indices.is_empty() {
            let _annotation = annotation.as_ref().map(|annotation| {
                Annotation::new(
                    annotation,
                    HSTRING::from(format!(
                        "opaque quads ({})",
                        scene.opaque_quad_indices.len()
                    )),
                )
            });
            self.draw_opaque_quads(
                scene.blended_quad_indices.len(),
                scene.opaque_quad_indices.len(),
            )?;
        }

        self.pipelines.opaque_quad_pipeline.enable_depth_test(
            &self
                .devices
                .as_ref()
                .context("devices missing")?
                .device_context,
        );

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        let mut pending_blurs = scene.backdrop_blurs.iter().peekable();
        let mut pending_native_views = scene.native_views.iter().enumerate().peekable();
        let mut native_views_drawn = 0;
        // The pass after the last batch is for a blur or a native view above
        // everything else: the one still frosts what is beneath it, and the
        // other still shows through.
        for batch in scene.batches().map(Some).chain(std::iter::once(None)) {
            let batch_order = batch
                .as_ref()
                .map_or(DrawOrder::MAX, |batch| scene.batch_order(batch));
            loop {
                // Blurs and native views at or beneath this batch run before
                // it, in their own order: a blur painted over a view samples
                // the view's opening, and a view painted over a blur erases
                // its frost.
                let next_view_order = pending_native_views
                    .peek()
                    .map(|(_, native_view)| native_view.order)
                    .filter(|order| *order <= batch_order);
                let blur = match next_view_order {
                    Some(view_order) => pending_blurs.next_if(|blur| blur.order < view_order),
                    None => pending_blurs.next_if(|blur| blur.order <= batch_order),
                };
                if let Some(blur) = blur {
                    let _annotation = annotation.as_ref().map(|annotation| {
                        Annotation::new(annotation, HSTRING::from("backdrop blur"))
                    });
                    self.draw_backdrop_blur(blur, &scene.native_views[..native_views_drawn])
                        .context("drawing a backdrop blur")?;
                    continue;
                }
                let Some((index, _)) = pending_native_views
                    .next_if(|(_, native_view)| native_view.order <= batch_order)
                else {
                    break;
                };
                native_views_drawn = index + 1;
                let _annotation = annotation
                    .as_ref()
                    .map(|annotation| Annotation::new(annotation, HSTRING::from("native view")));
                self.draw_native_view(index, quad_depth(quad_cursor))
                    .context("erasing a native view's rect")?;
            }
            let Some(batch) = batch else {
                break;
            };

            let _annotation = annotation
                .as_ref()
                .map(|annotation| Annotation::new(annotation, HSTRING::from(batch.label())));

            // Quad shaders assign each quad its own depth.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            if matches!(&batch, PrimitiveBatch::Quads { .. }) {
                self.set_viewport_depth_range(0.0, 1.0)?;
            } else {
                let depth = quad_depth(quad_cursor);
                self.set_viewport_depth_range(depth, depth)?;
            }

            match batch {
                PrimitiveBatch::Shadows(range) => self.draw_shadows(range.start, range.len()),
                PrimitiveBatch::Quads {
                    range,
                    blended_range,
                } => {
                    quad_cursor += range.len() as u32;
                    self.draw_blended_quads_segmented(scene, blended_range)
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_paths(tiles_start..path_tile_cursor)
                }
                PrimitiveBatch::Underlines(range) => self.draw_underlines(range.start, range.len()),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                    self.draw_monochrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                    self.draw_subpixel_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                    self.draw_polychrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::Surfaces(range) => self.draw_surfaces(&scene.surfaces[range]),
            }
            .with_context(|| {
                format!(
                    "scene too large:\
                    {} paths, {} shadows, {} quads, {} underlines, {} mono, {} subpixel, {} poly, {} surfaces",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.surfaces.len(),
                )
            })?;
        }

        self.pipelines.opaque_quad_pipeline.disable_depth(
            &self
                .devices
                .as_ref()
                .context("devices missing")?
                .device_context,
        );

        Ok(())
    }

    /// Erases the rect of the scene's native view at `index`, so the portal
    /// beneath the swap chain shows through it. Drawn depth-tested at
    /// `depth`, the depth of the quads painted so far, an opaque quad painted
    /// over the view and already drawn by the depth prepass keeps its pixels.
    fn draw_native_view(&mut self, index: usize, depth: f32) -> Result<()> {
        self.set_viewport_depth_range(depth, depth)?;
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.native_views.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            4,
            u32::try_from(index).context("native view index overflows u32")?,
            1,
            None,
        )
    }

    /// Render `scene` to an offscreen CPU image **without presenting** so
    /// the window need never be shown or visible (the macOS headless path
    /// goes through MetalRenderer; this is the Windows analogue). Draws into
    /// the existing render target, copies it into a `D3D11_USAGE_STAGING`
    /// texture, maps it, and converts BGRA to RGBA.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        clear_color: [f32; 4],
    ) -> Result<image::RgbaImage> {
        // A pending device-lost recovery (`skip_draws`) leaves the atlas holding
        // tile references from the previous device; drawing before the forced
        // re-render rebuilds them panics in `DirectXAtlasTextures::texture`.
        anyhow::ensure!(
            !self.skip_draws,
            "render_to_image unavailable while recovering from a lost device"
        );
        // The window's effective clear colour, so a capture agrees with the
        // live frame for dark and inactive windows too.
        self.render(scene, clear_color)?;

        let devices = self.devices.as_ref().context("devices missing")?;
        let device = &devices.device;
        let context = &devices.device_context;
        let resources = self.resources.as_ref().context("resources missing")?;
        let render_target = resources
            .render_target
            .as_ref()
            .context("render target missing")?;

        // A CPU-readable copy of the render target.
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { render_target.GetDesc(&mut desc) };
        let width = desc.Width;
        let height = desc.Height;
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            MipLevels: 1,
            ArraySize: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..desc
        };
        let mut staging: Option<ID3D11Texture2D> = None;
        unsafe { device.CreateTexture2D(&staging_desc, None, Some(&mut staging))? };
        let staging = staging.context("creating staging texture")?;
        unsafe { context.CopyResource(&staging, render_target) };

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe { context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))? };
        let row_bytes = (width as usize) * 4;
        let mut pixels = vec![0u8; row_bytes * height as usize];
        // SAFETY: `Map` succeeded, so `pData` points at `RowPitch * height`
        // readable bytes for as long as the mapping is held, and `RowPitch >=
        // row_bytes` (it only ever adds trailing padding). `pixels` is sized
        // `row_bytes * height`, so every copy stays in bounds on both sides,
        // and the regions cannot overlap (`pixels` is a fresh allocation).
        unsafe {
            let src = mapped.pData as *const u8;
            for row in 0..height as usize {
                let s = src.add(row * mapped.RowPitch as usize);
                let d = pixels.as_mut_ptr().add(row * row_bytes);
                std::ptr::copy_nonoverlapping(s, d, row_bytes);
            }
            context.Unmap(&staging, 0);
        }
        // The render target is BGRA; image::RgbaImage expects RGBA.
        for px in pixels.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        image::RgbaImage::from_raw(width, height, pixels)
            .context("Failed to build RgbaImage from staging readback")
    }

    fn set_viewport_depth_range(&self, minimum_depth: f32, maximum_depth: f32) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        // Equal endpoints collapse every shader depth to the same value.
        let viewport = D3D11_VIEWPORT {
            MinDepth: minimum_depth,
            MaxDepth: maximum_depth,
            ..resources.viewport
        };
        unsafe {
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&viewport)))
        };
        Ok(())
    }

    fn update_quad_indices(&mut self, scene: &Scene) -> Result<()> {
        if scene.blended_quad_indices.is_empty() && scene.opaque_quad_indices.is_empty() {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.opaque_quad_pipeline.update_quad_indices(
            &devices.device,
            &devices.device_context,
            &scene.blended_quad_indices,
            &scene.opaque_quad_indices,
        )
    }

    fn draw_opaque_quads(&self, quad_indices_start: usize, quad_count: usize) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.opaque_quad_pipeline.draw(
            &devices.device_context,
            &self.pipelines.quad_pipeline.view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            quad_indices_start,
            quad_count,
        )
    }

    pub fn resize(&mut self, new_size: Size<DevicePixels>) -> Result<()> {
        let width = new_size.width.0.max(1) as u32;
        let height = new_size.height.0.max(1) as u32;
        if self.width == width && self.height == height && !self.resize_failed {
            return Ok(());
        }
        self.width = width;
        self.height = height;
        // The size is recorded first: `handle_device_lost_impl` rebuilds the
        // swap chain at `self.width`/`self.height`, so a resize that lands
        // while the device is gone is applied by the recovery instead.
        if self.quiesce_if_device_lost() {
            return Ok(());
        }
        let result = self.resize_buffers(width, height);
        self.resize_failed = result.is_err();
        result
    }

    /// Whether a resize failed on a device that was not lost, so the window
    /// has to retry it before it can draw again.
    pub fn resize_failed(&self) -> bool {
        self.resize_failed
    }

    /// Runs the resize that last failed again, at the size it asked for.
    pub fn retry_resize(&mut self) -> Result<()> {
        if !self.resize_failed {
            return Ok(());
        }
        self.resize(size(
            DevicePixels(self.width as i32),
            DevicePixels(self.height as i32),
        ))
    }

    /// Whether the device was removed, for a caller deciding whether a failed
    /// resize needs new devices or only another try.
    pub fn is_device_lost(&self) -> bool {
        self.device_is_lost()
    }

    /// Whether the swap chain has a render target for the next frame. A
    /// failed resize leaves it without one until it is retried.
    fn can_draw(&self) -> bool {
        !self.resize_failed
            && self
                .resources
                .as_ref()
                .is_some_and(|resources| resources.render_target_view.is_some())
    }

    fn resize_buffers(&mut self, width: u32, height: u32) -> Result<()> {
        // Clear the render target before resizing
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe { devices.device_context.OMSetRenderTargets(None, None) };
        let resources = self.resources.as_mut().context("resources missing")?;
        resources.render_target.take();
        resources.render_target_view.take();

        // Resizing the swap chain requires a call to the underlying DXGI adapter, which can return the device removed error.
        // The app might have moved to a monitor that's attached to a different graphics device.
        // When a graphics device is removed or reset, the desktop resolution often changes, resulting in a window size change.
        // But here we just return the error, because we are handling device lost scenarios elsewhere.
        unsafe {
            resources
                .swap_chain
                .ResizeBuffers(
                    BUFFER_COUNT as u32,
                    width,
                    height,
                    RENDER_TARGET_FORMAT,
                    DXGI_SWAP_CHAIN_FLAG(0),
                )
                .context("Failed to resize swap chain")?;
        }

        self.backdrop_blurs.release_textures();
        resources.recreate_resources(devices, width, height)?;
        self.resize_count += 1;
        log::debug!(
            "[directx-mem] resize #{} to {width}x{height} (commit {})",
            self.resize_count,
            private_commit_label(),
        );

        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }

        Ok(())
    }

    fn upload_scene_buffers(&mut self, scene: &Scene) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;

        if !scene.shadows.is_empty() {
            self.pipelines.shadow_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.shadows,
            )?;
        }

        if !scene.quads.is_empty() {
            self.pipelines.quad_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.quads,
            )?;
        }

        if !scene.paths.is_empty() {
            let scratch = &mut self.frame_scratch;
            scratch.path_paints.clear();
            scratch.path_curves.clear();
            scratch.path_tiles.clear();
            for path in &scene.paths {
                path.append_to(
                    &mut scratch.path_paints,
                    &mut scratch.path_curves,
                    &mut scratch.path_tiles,
                );
            }

            self.pipelines.path_tile_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scratch.path_tiles,
            )?;
            self.pipelines.path_curves.write(
                &devices.device,
                &devices.device_context,
                &scratch.path_curves,
            )?;
            self.pipelines.path_paints.write(
                &devices.device,
                &devices.device_context,
                &scratch.path_paints,
            )?;
            let tables = [
                self.pipelines.path_curves.view.clone(),
                self.pipelines.path_paints.view.clone(),
            ];
            unsafe {
                devices
                    .device_context
                    .VSSetShaderResources(PATH_CURVES_SLOT, Some(&tables));
                devices
                    .device_context
                    .PSSetShaderResources(PATH_CURVES_SLOT, Some(&tables));
            }
        }

        if !scene.underlines.is_empty() {
            self.pipelines.underline_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.underlines,
            )?;
        }

        if !scene.monochrome_sprites.is_empty() {
            self.pipelines.mono_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.monochrome_sprites,
            )?;
        }

        if !scene.subpixel_sprites.is_empty() {
            self.pipelines.subpixel_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.subpixel_sprites,
            )?;
        }

        if !scene.polychrome_sprites.is_empty() {
            self.pipelines.poly_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.polychrome_sprites,
            )?;
        }

        if !scene.native_views.is_empty() {
            let native_views = &mut self.frame_scratch.native_views;
            native_views.clear();
            native_views.extend(scene.native_views.iter().map(|native_view| {
                NativeViewInstance {
                    bounds: native_view.bounds,
                    content_mask: native_view.content_mask.bounds,
                }
            }));
            self.pipelines.native_views.update_buffer(
                &devices.device,
                &devices.device_context,
                native_views,
            )?;
        }

        Ok(())
    }

    fn draw_shadows(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.shadow_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            4,
            start as u32,
            len as u32,
            None,
        )
    }

    fn draw_blended_quads(
        &mut self,
        quad_indices_start: usize,
        quad_count: usize,
        glass: bool,
    ) -> Result<()> {
        if quad_count == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let quad_pipeline = &self.pipelines.quad_pipeline;
        let opaque_quad_pipeline = &self.pipelines.opaque_quad_pipeline;
        let views = [
            quad_pipeline.view.clone(),
            opaque_quad_pipeline.quad_indices_range(quad_indices_start, quad_count)?,
        ];
        update_batch_start(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            quad_indices_start as u32,
        )?;
        // Glass-content quads use the alpha-preserving blend so their
        // anti-aliased edges don't punch through a translucent glass surface.
        let blend_state = if glass {
            &self.pipelines.quad_glass_blend_state
        } else {
            &quad_pipeline.blend_state
        };
        set_pipeline_state(
            &devices.device_context,
            &views,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &quad_pipeline.vertex,
            &quad_pipeline.fragment,
            blend_state,
        );
        unsafe {
            devices
                .device_context
                .DrawInstanced(4, quad_count as u32, 0, 0);
        }
        Ok(())
    }

    /// Draw a range of the frame's quad index buffer, splitting it into runs
    /// that share the same glass flag so glass-content quads use the
    /// alpha-preserving blend. Splitting by run keeps draw order intact.
    fn draw_blended_quads_segmented(
        &mut self,
        scene: &Scene,
        blended_range: Range<usize>,
    ) -> Result<()> {
        let mut start = blended_range.start;
        while start < blended_range.end {
            let is_glass = blended_quad_is_glass(scene, start);
            let mut end = start + 1;
            while end < blended_range.end && blended_quad_is_glass(scene, end) == is_glass {
                end += 1;
            }
            self.draw_blended_quads(start, end - start, is_glass)?;
            start = end;
        }
        Ok(())
    }

    /// Draws one instanced quad per path tile, straight into the plane being
    /// drawn, at the batch's depth like every other non-quad primitive.
    fn draw_paths(&mut self, tile_range: Range<usize>) -> Result<()> {
        if tile_range.is_empty() {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.path_tile_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            4,
            u32::try_from(tile_range.start).context("path tile range start overflows u32")?,
            u32::try_from(tile_range.len()).context("path tile count overflows u32")?,
            None,
        )
    }

    fn draw_underlines(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.underline_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            4,
            start as u32,
            len as u32,
            None,
        )
    }

    fn draw_monochrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.mono_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_subpixel_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.subpixel_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_polychrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.poly_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_surfaces(&mut self, surfaces: &[PaintSurface]) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }
        Ok(())
    }

    pub fn gpu_specs(&self) -> Result<GpuSpecs> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let desc = unsafe { devices.adapter.GetDesc1() }?;
        let is_software_emulated = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
        let device_name = String::from_utf16_lossy(&desc.Description)
            .trim_matches(char::from(0))
            .to_string();
        let driver_name = match desc.VendorId {
            0x10DE => "NVIDIA Corporation".to_string(),
            0x1002 => "AMD Corporation".to_string(),
            0x8086 => "Intel Corporation".to_string(),
            id => format!("Unknown Vendor (ID: {:#X})", id),
        };
        let driver_version = unsafe { devices.adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .map(|version| {
                format!(
                    "{}.{}.{}.{}",
                    version >> 48,
                    (version >> 32) & 0xFFFF,
                    (version >> 16) & 0xFFFF,
                    version & 0xFFFF
                )
            })
            .context("Failed to get gpu driver info")
            .log_err()
            .unwrap_or("Unknown Driver".to_string());
        Ok(GpuSpecs {
            is_software_emulated,
            device_name,
            driver_name,
            driver_info: driver_version,
        })
    }

    pub fn mark_drawable(&mut self) {
        self.skip_draws = false;
    }

    /// Whether draws are being skipped while a lost device is recovered or a
    /// failed resize waits to be retried. `draw` returns `Ok` without
    /// presenting then, both when the renderer was already
    /// parked and when the device went away mid-frame, so after a successful
    /// draw this says nothing was shown.
    pub fn skipping_draws(&self) -> bool {
        self.skip_draws || !self.can_draw()
    }
}

impl DirectXResources {
    pub(crate) fn new(
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
        hwnd: HWND,
        disable_direct_composition: bool,
        headless: bool,
    ) -> Result<Self> {
        let swap_chain = if disable_direct_composition {
            create_swap_chain(&devices.dxgi_factory, &devices.device, hwnd, width, height)?
        } else {
            create_swap_chain_for_composition(
                &devices.dxgi_factory,
                &devices.device,
                width,
                height,
            )?
        };

        let (render_target, render_target_view, depth_stencil_texture, depth_stencil_view, viewport) =
            create_resources(devices, &swap_chain, width, height, headless)?;

        Ok(Self {
            swap_chain,
            headless,
            render_target: Some(render_target),
            render_target_view,
            depth_stencil_texture: Some(depth_stencil_texture),
            depth_stencil_view,
            viewport,
        })
    }

    #[inline]
    fn recreate_resources(
        &mut self,
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
    ) -> Result<()> {
        // Drop the outgoing generation before building its replacement, and
        // flush so the deferred destructions actually retire. Creating first
        // kept two full generations of window-sized surfaces committed across
        // every resize, and with no flush the retired ones lingered until some
        // later implicit flush — measured stacking up to a 2.1GB commit peak
        // during the launch resize storm.
        self.render_target = None;
        self.render_target_view = None;
        self.depth_stencil_view = None;
        self.depth_stencil_texture = None;
        unsafe { devices.device_context.Flush() };

        let (render_target, render_target_view, depth_stencil_texture, depth_stencil_view, viewport) =
            create_resources(devices, &self.swap_chain, width, height, self.headless)?;
        self.render_target = Some(render_target);
        self.render_target_view = render_target_view;
        self.depth_stencil_texture = Some(depth_stencil_texture);
        self.depth_stencil_view = depth_stencil_view;
        self.viewport = viewport;
        Ok(())
    }
}

impl DirectXRenderPipelines {
    pub(crate) fn new(device: &ID3D11Device) -> Result<Self> {
        let shadow_pipeline = PipelineState::new(
            device,
            "shadow_pipeline",
            ShaderModule::Shadow,
            4,
            create_blend_state(device)?,
        )?;
        let quad_pipeline = PipelineState::new(
            device,
            "quad_pipeline",
            ShaderModule::Quad,
            64,
            create_blend_state(device)?,
        )?;
        let quad_glass_blend_state = create_glass_blend_state(device)?;
        let path_tile_pipeline = PipelineState::new(
            device,
            "path_tile_pipeline",
            ShaderModule::PathTile,
            64,
            create_blend_state(device)?,
        )?;
        let path_curves = StructuredBuffer::new(device, "path_curves", 256)?;
        let path_paints = StructuredBuffer::new(device, "path_paints", 64)?;
        let underline_pipeline = PipelineState::new(
            device,
            "underline_pipeline",
            ShaderModule::Underline,
            4,
            create_blend_state(device)?,
        )?;
        let mono_sprites = PipelineState::new(
            device,
            "monochrome_sprite_pipeline",
            ShaderModule::MonochromeSprite,
            512,
            create_blend_state(device)?,
        )?;
        let subpixel_sprites = PipelineState::new(
            device,
            "subpixel_sprite_pipeline",
            ShaderModule::SubpixelSprite,
            512,
            create_blend_state_for_subpixel_rendering(device)?,
        )?;
        let poly_sprites = PipelineState::new(
            device,
            "polychrome_sprite_pipeline",
            ShaderModule::PolychromeSprite,
            16,
            create_blend_state(device)?,
        )?;
        let native_views = PipelineState::new(
            device,
            "native_view_pipeline",
            ShaderModule::NativeView,
            4,
            create_opaque_blend_state(device)?,
        )?;
        let opaque_quad_pipeline = OpaqueQuadPipeline::new(device)?;

        Ok(Self {
            shadow_pipeline,
            quad_pipeline,
            quad_glass_blend_state,
            opaque_quad_pipeline,
            path_tile_pipeline,
            path_curves,
            path_paints,
            underline_pipeline,
            mono_sprites,
            subpixel_sprites,
            poly_sprites,
            native_views,
        })
    }
}

impl DirectComposition {
    pub(crate) fn new(dxgi_device: &IDXGIDevice, hwnd: HWND) -> Result<Self> {
        let comp_device = get_comp_device(dxgi_device)?;
        let comp_target = unsafe { comp_device.CreateTargetForHwnd(hwnd, true) }?;
        let root_visual = unsafe { comp_device.CreateVisual() }?;
        let base_visual = unsafe { comp_device.CreateVisual() }?;
        let portal_container = unsafe { comp_device.CreateVisual() }?;

        unsafe {
            root_visual.AddVisual(&base_visual, false, None)?;
            root_visual.AddVisual(&portal_container, false, &base_visual)?;
            comp_target.SetRoot(&root_visual)?;
            comp_device.Commit()?;
        }

        Ok(Self {
            comp_device,
            comp_target,
            root_visual,
            base_visual,
            portal_container,
            portals: Vec::new(),
            stacking: Vec::new(),
            background: NativeViewBackground::Absent,
        })
    }

    /// Shows `color` beneath the portals, or nothing for `None`, without
    /// committing. Returns whether the tree changed. A failure leaves no
    /// colour, so the next scene tries again.
    fn show_native_view_background(
        &mut self,
        device_context: &ID3D11DeviceContext,
        color: Option<[u8; 4]>,
    ) -> bool {
        let shown = match &self.background {
            NativeViewBackground::Absent => None,
            NativeViewBackground::Shown { color, .. } => Some(*color),
        };
        if shown == color {
            return false;
        }
        if let Err(error) = self.apply_native_view_background(device_context, color) {
            log::error!("showing the colour beneath native views: {error:#}");
            if let NativeViewBackground::Shown { visual, .. } =
                std::mem::replace(&mut self.background, NativeViewBackground::Absent)
            {
                unsafe { self.root_visual.RemoveVisual(&visual) }
                    .context("removing the colour beneath native views")
                    .log_err();
            }
        }
        true
    }

    fn apply_native_view_background(
        &mut self,
        device_context: &ID3D11DeviceContext,
        color: Option<[u8; 4]>,
    ) -> Result<()> {
        let Some(color) = color else {
            if let NativeViewBackground::Shown { visual, .. } =
                std::mem::replace(&mut self.background, NativeViewBackground::Absent)
            {
                unsafe { self.root_visual.RemoveVisual(&visual) }?;
            }
            return Ok(());
        };
        if let NativeViewBackground::Shown {
            surface,
            color: shown,
            ..
        } = &mut self.background
        {
            fill_native_view_background(surface, device_context, color)?;
            *shown = color;
            return Ok(());
        }
        let surface = unsafe {
            self.comp_device.CreateSurface(
                1,
                1,
                RENDER_TARGET_FORMAT,
                DXGI_ALPHA_MODE_IGNORE,
            )
        }?;
        fill_native_view_background(&surface, device_context, color)?;
        let visual = unsafe { self.comp_device.CreateVisual() }?;
        let scale = unsafe { self.comp_device.CreateScaleTransform() }?;
        unsafe {
            scale.SetScaleX2(NATIVE_VIEW_BACKGROUND_EXTENT)?;
            scale.SetScaleY2(NATIVE_VIEW_BACKGROUND_EXTENT)?;
            visual.SetTransform(&scale)?;
            // Hard edges and no filtering, so the one texel fills every pixel
            // instead of fading out towards the scaled surface's edges.
            visual.SetBitmapInterpolationMode(DCOMPOSITION_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR)?;
            visual.SetBorderMode(DCOMPOSITION_BORDER_MODE_HARD)?;
            visual.SetContent(&surface)?;
            self.root_visual
                .AddVisual(&visual, false, &self.portal_container)?;
        }
        self.background = NativeViewBackground::Shown {
            visual,
            surface,
            color,
        };
        Ok(())
    }

    pub(crate) fn set_swap_chain(&self, swap_chain: &IDXGISwapChain1) -> Result<()> {
        unsafe {
            self.base_visual.SetContent(swap_chain)?;
            self.comp_device.Commit()?;
        }
        Ok(())
    }

    fn create_portal(&mut self) -> Result<Rc<DirectCompositionPortal>> {
        let visual = unsafe { self.comp_device.CreateVisual() }?;
        let clip = unsafe { self.comp_device.CreateRectangleClip() }?;
        unsafe {
            visual.SetClip(&clip)?;
            self.portal_container.AddVisual(&visual, true, None)?;
            self.comp_device.Commit()?;
        }
        let portal = Rc::new(DirectCompositionPortal {
            comp_device: self.comp_device.clone(),
            container: self.portal_container.clone(),
            visual,
            clip,
            in_container: Cell::new(true),
            control: Cell::new(PortalControl::Host { bounds: None }),
        });
        self.portals.retain(|portal| portal.strong_count() > 0);
        self.portals.push(Rc::downgrade(&portal));
        Ok(portal)
    }

    fn attach_native_view(
        &mut self,
        id: NativeViewId,
        view: NonNull<c_void>,
    ) -> Option<Box<dyn Any>> {
        self.portals.retain(|portal| portal.strong_count() > 0);
        let portal = self
            .portals
            .iter()
            .filter_map(Weak::upgrade)
            .find(|portal| portal.visual.as_raw() == view.as_ptr())?;
        if !matches!(portal.control.get(), PortalControl::Host { .. }) {
            return None;
        }
        // Hidden until a drawn scene shows the view.
        let placement = match portal.hide().and_then(|()| portal.commit()) {
            Ok(()) => AppliedPlacement::Hidden,
            Err(error) => {
                log::error!("hiding a portal a native view was attached to: {error:#}");
                AppliedPlacement::Unknown
            }
        };
        portal.control.set(PortalControl::Attached { id, placement });
        Some(Box::new(PortalAttachment {
            portal: Rc::downgrade(&portal),
        }))
    }

    /// Places every attached portal where `scene` shows its native view,
    /// clipped to the view's content mask, and hides the others, without
    /// committing. Returns whether anything changed, which the caller commits
    /// with [`Self::commit_native_view_placement`].
    fn place_native_views(&mut self, scene: &Scene) -> bool {
        self.portals.retain(|portal| portal.strong_count() > 0);
        if self.portals.is_empty() {
            return false;
        }
        let mut changed = false;
        let mut attached = Vec::new();
        for portal in self.portals.iter().filter_map(Weak::upgrade) {
            let PortalControl::Attached { id, placement } = portal.control.get() else {
                continue;
            };
            let wanted = scene
                .native_views
                .iter()
                .find(|native_view| native_view.id == id)
                .and_then(|native_view| {
                    PortalPlacement::new(native_view.bounds, native_view.content_mask.bounds)
                });
            let wanted_placement = match wanted {
                Some(wanted) => AppliedPlacement::Shown(wanted),
                None => AppliedPlacement::Hidden,
            };
            if placement != wanted_placement {
                changed = true;
                let result = match wanted {
                    Some(wanted) => portal.place(wanted).and_then(|()| portal.show()),
                    None => portal.hide(),
                };
                let placement = match result {
                    Ok(()) => wanted_placement,
                    Err(error) => {
                        log::error!("placing a native view's portal: {error:#}");
                        AppliedPlacement::Unknown
                    }
                };
                portal.control.set(PortalControl::Attached { id, placement });
            }
            attached.push((id, portal));
        }

        // The scene's native views are in draw order, so the ones painted
        // later, which belong in front, come last.
        let stacking: Vec<NativeViewId> = scene
            .native_views
            .iter()
            .map(|native_view| native_view.id)
            .filter(|id| {
                attached.iter().any(|(attached_id, portal)| {
                    attached_id == id && portal.in_container.get()
                })
            })
            .collect();
        if stacking != self.stacking {
            changed = true;
            let mut stacked = true;
            for id in &stacking {
                if let Some((_, portal)) = attached.iter().find(|(attached_id, _)| attached_id == id)
                {
                    stacked &= portal
                        .raise()
                        .context("stacking a native view's portal")
                        .log_err()
                        .is_some();
                }
            }
            // A portal that could not be raised leaves the order unknown, so
            // the next scene stacks them all again.
            self.stacking = if stacked { stacking } else { Vec::new() };
        }
        changed
    }

    /// Commits what [`Self::place_native_views`] changed. A failed commit
    /// leaves the tree unknown, so the next scene places every portal again.
    fn commit_native_view_placement(&mut self) {
        let Err(error) = (unsafe { self.comp_device.Commit() }) else {
            return;
        };
        log::error!("committing native view placement: {error}");
        self.stacking.clear();
        for portal in self.portals.iter().filter_map(Weak::upgrade) {
            if let PortalControl::Attached { id, .. } = portal.control.get() {
                portal.control.set(PortalControl::Attached {
                    id,
                    placement: AppliedPlacement::Unknown,
                });
            }
        }
    }
}

impl DirectCompositionPortal {
    fn commit(&self) -> Result<()> {
        unsafe { self.comp_device.Commit() }?;
        Ok(())
    }

    fn show(&self) -> Result<()> {
        if !self.in_container.get() {
            unsafe { self.container.AddVisual(&self.visual, true, None) }?;
            self.in_container.set(true);
        }
        Ok(())
    }

    fn hide(&self) -> Result<()> {
        if self.in_container.get() {
            unsafe { self.container.RemoveVisual(&self.visual) }?;
            self.in_container.set(false);
        }
        Ok(())
    }

    /// Moves the portal above its siblings.
    fn raise(&self) -> Result<()> {
        self.hide()?;
        self.show()
    }

    /// Lays the content out at `placement.bounds` and clips it to
    /// `placement.visible`. The clip is in the visual's own coordinates, after
    /// its offset, so clipping never moves the content.
    fn place(&self, placement: PortalPlacement) -> Result<()> {
        let PortalPlacement { bounds, visible } = placement;
        let left = (visible.origin.x.0 - bounds.origin.x.0) as f32;
        let top = (visible.origin.y.0 - bounds.origin.y.0) as f32;
        unsafe {
            self.visual.SetOffsetX2(bounds.origin.x.0 as f32)?;
            self.visual.SetOffsetY2(bounds.origin.y.0 as f32)?;
            self.clip.SetLeft2(left)?;
            self.clip.SetTop2(top)?;
            self.clip.SetRight2(left + visible.size.width.0 as f32)?;
            self.clip.SetBottom2(top + visible.size.height.0 as f32)?;
        }
        Ok(())
    }
}

/// While a native view is attached to the portal
/// ([`DirectXRenderer::attach_native_view`]), GPUI places it from every drawn
/// scene, and calls to `set_bounds` and `set_visible` are ignored.
impl PlatformNativeSurface for DirectCompositionPortal {
    fn set_bounds(&self, bounds: Bounds<DevicePixels>) -> Result<()> {
        let PortalControl::Host { bounds: committed } = self.control.get() else {
            return Ok(());
        };
        if committed == Some(bounds) {
            return Ok(());
        }
        let x = bounds.origin.x.0 as f32;
        let y = bounds.origin.y.0 as f32;
        let width = bounds.size.width.0.max(0) as f32;
        let height = bounds.size.height.0.max(0) as f32;
        unsafe {
            self.visual.SetOffsetX2(x)?;
            self.visual.SetOffsetY2(y)?;
            self.clip.SetLeft2(0.0)?;
            self.clip.SetTop2(0.0)?;
            self.clip.SetRight2(width)?;
            self.clip.SetBottom2(height)?;
            self.comp_device.Commit()?;
        }
        // Recorded only once committed, so bounds that failed to apply are
        // tried again by the next frame.
        self.control.set(PortalControl::Host {
            bounds: Some(bounds),
        });
        Ok(())
    }

    fn set_visible(&self, visible: bool) -> Result<()> {
        if !matches!(self.control.get(), PortalControl::Host { .. })
            || self.in_container.get() == visible
        {
            return Ok(());
        }
        if visible {
            self.show()?;
        } else {
            self.hide()?;
        }
        self.commit()
    }

    fn platform_handle(&self) -> Box<dyn std::any::Any> {
        // The visual's `IUnknown` as a raw COM pointer, not as a
        // `windows::core::IUnknown`: `Any` downcasts by type identity, and a
        // host built against another `windows-core` release (WebView2's
        // bindings trail gpui's) could never recover the typed value. The
        // pointer is borrowed: valid as long as this portal is, and the host
        // adds a reference of its own to keep it longer.
        Box::new(self.visual.as_raw())
    }
}

impl Drop for DirectCompositionPortal {
    fn drop(&mut self) {
        unsafe {
            self.container.RemoveVisual(&self.visual).ok();
            self.comp_device.Commit().ok();
        }
    }
}

impl Drop for PortalAttachment {
    fn drop(&mut self) {
        let Some(portal) = self.portal.upgrade() else {
            return;
        };
        portal.control.set(PortalControl::Host { bounds: None });
        portal
            .hide()
            .and_then(|()| portal.commit())
            .context("hiding a portal its native view was detached from")
            .log_err();
    }
}

impl DirectXGlobalElements {
    pub(crate) fn new(device: &ID3D11Device) -> Result<Self> {
        let global_params_buffer = create_constant_buffer::<GlobalParams>(device)?;
        let batch_params_buffer = create_constant_buffer::<BatchParams>(device)?;

        let sampler = unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                MipLODBias: 0.0,
                MaxAnisotropy: 1,
                ComparisonFunc: D3D11_COMPARISON_ALWAYS,
                BorderColor: [0.0; 4],
                MinLOD: 0.0,
                MaxLOD: D3D11_FLOAT32_MAX,
            };
            let mut output = None;
            device.CreateSamplerState(&desc, Some(&mut output))?;
            output
        };

        Ok(Self {
            rasterizer: create_rasterizer_state(device)?,
            global_params_buffer,
            batch_params_buffer,
            sampler,
        })
    }
}

#[derive(Debug, Default)]
#[repr(C)]
struct GlobalParams {
    gamma_ratios: [f32; 4],
    viewport_size: [f32; 2],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct BatchParams {
    start_index: u32,
    _padding: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<BatchParams>() == 16);

/// A structured buffer read by index rather than drawn as instances, grown to
/// the next power of two when a frame outgrows it.
struct StructuredBuffer<T> {
    label: &'static str,
    buffer: ID3D11Buffer,
    capacity: usize,
    view: Option<ID3D11ShaderResourceView>,
    _marker: std::marker::PhantomData<T>,
}

impl<T> StructuredBuffer<T> {
    fn new(device: &ID3D11Device, label: &'static str, capacity: usize) -> Result<Self> {
        let buffer = create_buffer(device, std::mem::size_of::<T>(), capacity)?;
        let view = create_buffer_view(device, &buffer)?;
        Ok(StructuredBuffer {
            label,
            buffer,
            capacity,
            view,
            _marker: std::marker::PhantomData,
        })
    }

    fn write(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<()> {
        if self.capacity < data.len() {
            let element_size = std::mem::size_of::<T>().max(1);
            let required_size = data.len().checked_mul(element_size);
            anyhow::ensure!(
                required_size.is_some_and(|size| size <= MAX_INSTANCE_BUFFER_SIZE),
                "{} buffer needs {} elements of {element_size} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE} bytes",
                self.label,
                data.len(),
            );
            let new_capacity = data
                .len()
                .next_power_of_two()
                .min(MAX_INSTANCE_BUFFER_SIZE / element_size);
            log::debug!(
                "Updating {} buffer size from {} to {}",
                self.label,
                self.capacity,
                new_capacity
            );
            let buffer = create_buffer(device, std::mem::size_of::<T>(), new_capacity)?;
            let view = create_buffer_view(device, &buffer)?;
            self.buffer = buffer;
            self.view = view;
            self.capacity = new_capacity;
        }
        update_buffer(device_context, &self.buffer, data)
    }
}

struct PipelineState<T> {
    label: &'static str,
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
    buffer: ID3D11Buffer,
    buffer_size: usize,
    view: Option<ID3D11ShaderResourceView>,
    blend_state: ID3D11BlendState,
    _marker: std::marker::PhantomData<T>,
}

impl<T> PipelineState<T> {
    fn new(
        device: &ID3D11Device,
        label: &'static str,
        shader_module: ShaderModule,
        buffer_size: usize,
        blend_state: ID3D11BlendState,
    ) -> Result<Self> {
        let vertex =
            create_vertex_shader(device, shader_bytes(shader_module, ShaderStage::Vertex)?)?;
        let fragment =
            create_fragment_shader(device, shader_bytes(shader_module, ShaderStage::Fragment)?)?;
        let buffer = create_buffer(device, std::mem::size_of::<T>(), buffer_size)?;
        let view = create_buffer_view(device, &buffer)?;

        Ok(PipelineState {
            label,
            vertex,
            fragment,
            buffer,
            buffer_size,
            view,
            blend_state,
            _marker: std::marker::PhantomData,
        })
    }

    fn update_buffer(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<()> {
        if self.buffer_size < data.len() {
            let element_size = std::mem::size_of::<T>();
            let required_size = std::mem::size_of_val(data);
            anyhow::ensure!(
                required_size <= MAX_INSTANCE_BUFFER_SIZE,
                "{} buffer needs {required_size} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}",
                self.label
            );
            let new_buffer_size = data
                .len()
                .next_power_of_two()
                .min(MAX_INSTANCE_BUFFER_SIZE / element_size);
            log::debug!(
                "Updating {} buffer size from {} to {}",
                self.label,
                self.buffer_size,
                new_buffer_size
            );
            let buffer = create_buffer(device, std::mem::size_of::<T>(), new_buffer_size)?;
            let view = create_buffer_view(device, &buffer)?;
            self.buffer = buffer;
            self.view = view;
            self.buffer_size = new_buffer_size;
        }
        update_buffer(device_context, &self.buffer, data)
    }

    fn draw_range(
        &self,
        device_context: &ID3D11DeviceContext,
        batch_params_buffer: &ID3D11Buffer,
        vertex_count: u32,
        first_instance: u32,
        instance_count: u32,
        blend_override: Option<&ID3D11BlendState>,
    ) -> Result<()> {
        anyhow::ensure!(
            first_instance as usize + instance_count as usize <= self.buffer_size,
            "DirectX instance range exceeds the {} buffer",
            self.label
        );
        update_batch_start(device_context, batch_params_buffer, first_instance)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            blend_override.unwrap_or(&self.blend_state),
        );
        unsafe {
            device_context.DrawInstanced(vertex_count, instance_count, 0, 0);
        }
        Ok(())
    }

    fn draw_range_with_texture(
        &self,
        device_context: &ID3D11DeviceContext,
        texture: &[Option<ID3D11ShaderResourceView>],
        batch_params_buffer: &ID3D11Buffer,
        sampler: &[Option<ID3D11SamplerState>],
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        anyhow::ensure!(
            first_instance as usize + instance_count as usize <= self.buffer_size,
            "DirectX instance range exceeds the {} buffer",
            self.label
        );
        update_batch_start(device_context, batch_params_buffer, first_instance)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
        );
        unsafe {
            device_context.PSSetSamplers(0, Some(sampler));
            device_context.VSSetShaderResources(0, Some(texture));
            device_context.PSSetShaderResources(0, Some(texture));
            device_context.DrawInstanced(4, instance_count, 0, 0);
            let unbound = [None];
            device_context.VSSetShaderResources(0, Some(&unbound));
            device_context.PSSetShaderResources(0, Some(&unbound));
        }
        Ok(())
    }
}

struct OpaqueQuadPipeline {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
    quad_indices_buffer: ID3D11Buffer,
    quad_indices_view: Option<ID3D11ShaderResourceView>,
    quad_indices_buffer_size: usize,
    quad_index_count: usize,
    blend_state: ID3D11BlendState,
    depth_write_state: ID3D11DepthStencilState,
    depth_test_state: ID3D11DepthStencilState,
    depth_disabled_state: ID3D11DepthStencilState,
}

impl OpaqueQuadPipeline {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::OpaqueQuad, ShaderStage::Vertex)?,
        )?;
        let fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::OpaqueQuad, ShaderStage::Fragment)?,
        )?;
        let quad_indices_buffer_size = 512;
        let quad_indices_buffer =
            create_buffer(device, std::mem::size_of::<u32>(), quad_indices_buffer_size)?;
        let quad_indices_view = create_buffer_view(device, &quad_indices_buffer)?;
        Ok(OpaqueQuadPipeline {
            vertex,
            fragment,
            quad_indices_buffer,
            quad_indices_view,
            quad_indices_buffer_size,
            quad_index_count: 0,
            blend_state: create_opaque_blend_state(device)?,
            depth_write_state: create_depth_stencil_state(
                device,
                true,
                D3D11_DEPTH_WRITE_MASK_ALL,
            )?,
            depth_test_state: create_depth_stencil_state(
                device,
                true,
                D3D11_DEPTH_WRITE_MASK_ZERO,
            )?,
            depth_disabled_state: create_depth_stencil_state(
                device,
                false,
                D3D11_DEPTH_WRITE_MASK_ZERO,
            )?,
        })
    }

    fn update_quad_indices(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        blended_quad_indices: &[u32],
        opaque_quad_indices: &[u32],
    ) -> Result<()> {
        let quad_index_count = blended_quad_indices.len() + opaque_quad_indices.len();
        if self.quad_indices_buffer_size < quad_index_count {
            let element_size = std::mem::size_of::<u32>();
            let required_size = element_size
                .checked_mul(quad_index_count)
                .context("DirectX quad index buffer size overflow")?;
            anyhow::ensure!(
                required_size <= MAX_INSTANCE_BUFFER_SIZE,
                "quad index buffer needs {required_size} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
            );
            let new_buffer_size = quad_index_count
                .checked_next_power_of_two()
                .context("DirectX quad index count is too large")?
                .min(MAX_INSTANCE_BUFFER_SIZE / element_size);
            self.quad_indices_buffer = create_buffer(device, element_size, new_buffer_size)?;
            self.quad_indices_view = create_buffer_view(device, &self.quad_indices_buffer)?;
            self.quad_indices_buffer_size = new_buffer_size;
        }
        self.quad_index_count = quad_index_count;
        unsafe {
            let mut destination = std::mem::zeroed();
            device_context.Map(
                &self.quad_indices_buffer,
                0,
                D3D11_MAP_WRITE_DISCARD,
                0,
                Some(&mut destination),
            )?;
            let destination = destination.pData as *mut u32;
            std::ptr::copy_nonoverlapping(
                blended_quad_indices.as_ptr(),
                destination,
                blended_quad_indices.len(),
            );
            std::ptr::copy_nonoverlapping(
                opaque_quad_indices.as_ptr(),
                destination.add(blended_quad_indices.len()),
                opaque_quad_indices.len(),
            );
            device_context.Unmap(&self.quad_indices_buffer, 0);
        }
        Ok(())
    }

    /// The whole index buffer stays bound; the batch's starting offset reaches the
    /// shader through the batch params constant buffer, so no ranged view — and
    /// therefore no `FirstElement` — is ever needed.
    fn quad_indices_range(
        &self,
        quad_indices_start: usize,
        quad_count: usize,
    ) -> Result<Option<ID3D11ShaderResourceView>> {
        let range_end = quad_indices_start
            .checked_add(quad_count)
            .context("DirectX quad index range overflow")?;
        anyhow::ensure!(
            range_end <= self.quad_index_count,
            "DirectX quad index range exceeds the {} uploaded quad indices",
            self.quad_index_count
        );
        Ok(self.quad_indices_view.clone())
    }

    fn draw(
        &self,
        device_context: &ID3D11DeviceContext,
        quad_instances_view: &Option<ID3D11ShaderResourceView>,
        batch_params_buffer: &ID3D11Buffer,
        quad_indices_start: usize,
        quad_count: usize,
    ) -> Result<()> {
        if quad_count == 0 {
            return Ok(());
        }
        let views = [
            quad_instances_view.clone(),
            self.quad_indices_range(quad_indices_start, quad_count)?,
        ];
        update_batch_start(device_context, batch_params_buffer, quad_indices_start as u32)?;
        unsafe { device_context.OMSetDepthStencilState(&self.depth_write_state, 0) };
        set_pipeline_state(
            device_context,
            &views,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
        );
        unsafe { device_context.DrawInstanced(4, quad_count as u32, 0, 0) };
        Ok(())
    }

    fn enable_depth_test(&self, device_context: &ID3D11DeviceContext) {
        unsafe { device_context.OMSetDepthStencilState(&self.depth_test_state, 0) };
    }

    fn disable_depth(&self, device_context: &ID3D11DeviceContext) {
        unsafe { device_context.OMSetDepthStencilState(&self.depth_disabled_state, 0) };
    }
}

impl Drop for DirectXRenderer {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        if let Some(devices) = &self.devices {
            report_live_objects(&devices.device).ok();
        }
    }
}

#[inline]
fn get_comp_device(dxgi_device: &IDXGIDevice) -> Result<IDCompositionDevice> {
    Ok(unsafe { DCompositionCreateDevice(dxgi_device)? })
}

fn create_swap_chain_for_composition(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<IDXGISwapChain1> {
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFER_COUNT as u32,
        // Composition SwapChains only support the DXGI_SCALING_STRETCH Scaling.
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_PREMULTIPLIED,
        Flags: 0,
    };
    Ok(unsafe { dxgi_factory.CreateSwapChainForComposition(device, &desc, None)? })
}

fn create_swap_chain(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    hwnd: HWND,
    width: u32,
    height: u32,
) -> Result<IDXGISwapChain1> {
    use windows::Win32::Graphics::Dxgi::DXGI_MWA_NO_ALT_ENTER;

    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFER_COUNT as u32,
        Scaling: DXGI_SCALING_NONE,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_IGNORE,
        Flags: 0,
    };
    let swap_chain =
        unsafe { dxgi_factory.CreateSwapChainForHwnd(device, hwnd, &desc, None, None) }?;
    unsafe { dxgi_factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) }?;
    Ok(swap_chain)
}

#[inline]
fn create_resources(
    devices: &DirectXRendererDevices,
    swap_chain: &IDXGISwapChain1,
    width: u32,
    height: u32,
    headless: bool,
) -> Result<(
    ID3D11Texture2D,
    Option<ID3D11RenderTargetView>,
    ID3D11Texture2D,
    Option<ID3D11DepthStencilView>,
    D3D11_VIEWPORT,
)> {
    let (render_target, render_target_view) =
        create_render_target_and_its_view(swap_chain, &devices.device, width, height, headless)?;
    let (depth_stencil_texture, depth_stencil_view) =
        create_depth_stencil_texture_and_view(&devices.device, width, height)?;
    let viewport = D3D11_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: width as f32,
        Height: height as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    Ok((
        render_target,
        render_target_view,
        depth_stencil_texture,
        depth_stencil_view,
        viewport,
    ))
}

#[inline]
fn create_render_target_and_its_view(
    swap_chain: &IDXGISwapChain1,
    device: &ID3D11Device,
    width: u32,
    height: u32,
    headless: bool,
) -> Result<(ID3D11Texture2D, Option<ID3D11RenderTargetView>)> {
    let render_target: ID3D11Texture2D = if headless {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: RENDER_TARGET_FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
        texture.context("Creating headless render target")?
    } else {
        unsafe { swap_chain.GetBuffer(0) }?
    };
    let mut render_target_view = None;
    unsafe { device.CreateRenderTargetView(&render_target, None, Some(&mut render_target_view))? };
    Ok((render_target, render_target_view))
}

#[inline]
fn create_depth_stencil_texture_and_view(
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<(ID3D11Texture2D, Option<ID3D11DepthStencilView>)> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            // `quad_depth` steps in 1/65535 increments and opaque-quad
            // partitioning is capped at 65534 quads, so 16 unorm bits resolve
            // every slot exactly at half the size of D32_FLOAT. Cleared to 0.0
            // with a GREATER test, both of which are format-independent.
            Format: DXGI_FORMAT_D16_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_DEPTH_STENCIL.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.unwrap()
    };
    let mut view = None;
    unsafe { device.CreateDepthStencilView(&texture, None, Some(&mut view))? };
    Ok((texture, view))
}

/// Private commit of this process formatted for the `[directx-mem]` log
/// lines, or `"?"` when the counter read fails. Commit rather than working
/// set because the GPU sysmem shadows these lines exist to watch are
/// committed-never-touched: they never show up in the working set at all.
fn private_commit_label() -> String {
    use windows::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows::Win32::System::Threading::GetCurrentProcess;

    let mut counters = PROCESS_MEMORY_COUNTERS_EX {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ..Default::default()
    };
    // SAFETY: EX begins with the exact PROCESS_MEMORY_COUNTERS layout and the
    // API dispatches on cb, which names the EX size.
    let result = unsafe {
        GetProcessMemoryInfo(
            GetCurrentProcess(),
            std::ptr::from_mut(&mut counters).cast::<PROCESS_MEMORY_COUNTERS>(),
            counters.cb,
        )
    };
    match result {
        Ok(()) => format!(
            "{:.1} MB",
            counters.PrivateUsage as f64 / (1024.0 * 1024.0)
        ),
        Err(_) => "?".to_string(),
    }
}

#[inline]
fn create_rasterizer_state(device: &ID3D11Device) -> Result<ID3D11RasterizerState> {
    let desc = D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: D3D11_CULL_NONE,
        FrontCounterClockwise: false.into(),
        DepthBias: 0,
        DepthBiasClamp: 0.0,
        SlopeScaledDepthBias: 0.0,
        DepthClipEnable: true.into(),
        ScissorEnable: false.into(),
        MultisampleEnable: true.into(),
        AntialiasedLineEnable: false.into(),
    };
    let mut state = None;
    // SAFETY: the descriptor and output slot live through the call.
    unsafe { device.CreateRasterizerState(&desc, Some(&mut state))? };
    state.context("missing rasterizer state")
}

/// The ordinary "over" blend. The shaders emit straight (non-premultiplied)
/// colour, so `rgb = src * a + dst * (1 - a)` and `alpha = a + dst_a * (1 - a)`
/// together are exactly premultiplied-over against the premultiplied render
/// target the composition swap chain is declared as. The alpha term matters
/// on any target that is not already opaque: the hole erased above a native
/// view, and a Mica or blurred window's translucent surfaces. With an
/// additive `DestBlendAlpha = ONE` a translucent surface over its own shadow
/// saturated to alpha 1 while its colour still carried only the surface's
/// share, so the composited pixel was the surface over black instead of the
/// surface over what lies beneath the window's content.
#[inline]
fn create_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

/// Like [`create_blend_state`] but with `SrcBlendAlpha = ZERO`, so a quad's own
/// alpha is not accumulated into the framebuffer (the destination alpha is
/// preserved). Used for glass-content quads so their rounded, anti-aliased
/// edges don't punch through a translucent glass surface beneath them.
#[inline]
fn create_glass_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_opaque_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = false.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_depth_stencil_state(
    device: &ID3D11Device,
    depth_enable: bool,
    write_mask: D3D11_DEPTH_WRITE_MASK,
) -> Result<ID3D11DepthStencilState> {
    let stencil_op = D3D11_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D11_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D11_STENCIL_OP_KEEP,
        StencilPassOp: D3D11_STENCIL_OP_KEEP,
        StencilFunc: D3D11_COMPARISON_ALWAYS,
    };
    let desc = D3D11_DEPTH_STENCIL_DESC {
        DepthEnable: depth_enable.into(),
        DepthWriteMask: write_mask,
        DepthFunc: D3D11_COMPARISON_GREATER,
        StencilEnable: false.into(),
        StencilReadMask: D3D11_DEFAULT_STENCIL_READ_MASK as u8,
        StencilWriteMask: D3D11_DEFAULT_STENCIL_WRITE_MASK as u8,
        FrontFace: stencil_op,
        BackFace: stencil_op,
    };
    unsafe {
        let mut state = None;
        device.CreateDepthStencilState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_blend_state_for_subpixel_rendering(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC1_COLOR;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC1_COLOR;
    // It does not make sense to draw transparent subpixel-rendered text, since it cannot be meaningfully alpha-blended onto anything else.
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask =
        D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8 & !D3D11_COLOR_WRITE_ENABLE_ALPHA.0 as u8;

    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_vertex_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11VertexShader> {
    unsafe {
        let mut shader = None;
        device.CreateVertexShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_fragment_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11PixelShader> {
    unsafe {
        let mut shader = None;
        device.CreatePixelShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_constant_buffer<T>(device: &ID3D11Device) -> Result<Option<ID3D11Buffer>> {
    const { assert!(std::mem::size_of::<T>() != 0 && std::mem::size_of::<T>().is_multiple_of(16)) };
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: std::mem::size_of::<T>() as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer)
}

#[inline]
fn create_buffer(
    device: &ID3D11Device,
    element_size: usize,
    buffer_size: usize,
) -> Result<ID3D11Buffer> {
    let byte_width = element_size
        .checked_mul(buffer_size)
        .and_then(|size| u32::try_from(size).ok())
        .context("structured buffer size overflows u32")?;
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: u32::try_from(element_size)
            .context("structured buffer stride overflows u32")?,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer.unwrap())
}

#[inline]
fn create_buffer_view(
    device: &ID3D11Device,
    buffer: &ID3D11Buffer,
) -> Result<Option<ID3D11ShaderResourceView>> {
    let mut view = None;
    unsafe { device.CreateShaderResourceView(buffer, None, Some(&mut view)) }?;
    Ok(view)
}

#[inline]
fn update_buffer<T>(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    data: &[T],
) -> Result<()> {
    unsafe {
        let mut dest = std::mem::zeroed();
        device_context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut dest))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), dest.pData as _, data.len());
        device_context.Unmap(buffer, 0);
    }
    Ok(())
}

#[inline]
/// Whether the quad named at `position` in [`Scene::blended_quad_indices`] is
/// glass content. Out-of-range positions report `false` rather than panicking;
/// the caller only ever walks a range the batch iterator produced.
fn blended_quad_is_glass(scene: &Scene, position: usize) -> bool {
    scene
        .blended_quad_indices
        .get(position)
        .and_then(|&quad_id| scene.quads.get(quad_id as usize))
        .is_some_and(|quad| quad.background.is_glass_content())
}

fn update_batch_start(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    first_instance: u32,
) -> Result<()> {
    update_buffer(
        device_context,
        buffer,
        &[BatchParams {
            start_index: first_instance,
            _padding: [0; 3],
        }],
    )
}

#[inline]
fn set_pipeline_state(
    device_context: &ID3D11DeviceContext,
    buffer_view: &[Option<ID3D11ShaderResourceView>],
    topology: D3D_PRIMITIVE_TOPOLOGY,
    vertex_shader: &ID3D11VertexShader,
    fragment_shader: &ID3D11PixelShader,
    blend_state: &ID3D11BlendState,
) {
    unsafe {
        device_context.VSSetShaderResources(1, Some(buffer_view));
        device_context.PSSetShaderResources(1, Some(buffer_view));
        device_context.IASetPrimitiveTopology(topology);
        device_context.VSSetShader(vertex_shader, None);
        device_context.PSSetShader(fragment_shader, None);
        device_context.OMSetBlendState(blend_state, None, 0xFFFFFFFF);
    }
}

#[cfg(debug_assertions)]
fn report_live_objects(device: &ID3D11Device) -> Result<()> {
    let debug_device: ID3D11Debug = device.cast()?;
    unsafe {
        debug_device.ReportLiveDeviceObjects(D3D11_RLDO_DETAIL)?;
    }
    Ok(())
}

const BUFFER_COUNT: usize = 3;

pub(crate) mod shader_resources {
    use anyhow::Result;

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderModule {
        Quad,
        OpaqueQuad,
        Shadow,
        Underline,
        PathTile,
        MonochromeSprite,
        SubpixelSprite,
        PolychromeSprite,
        BackdropBlurPass,
        BackdropBlur,
        NativeView,
    }

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderStage {
        Vertex,
        Fragment,
    }

    macro_rules! compiled_shader {
        ($name:literal) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".cso"))
        };
    }

    pub(crate) fn shader_bytes(module: ShaderModule, stage: ShaderStage) -> Result<&'static [u8]> {
        let bytes: &'static [u8] = match (module, stage) {
            (ShaderModule::Quad, ShaderStage::Vertex) => compiled_shader!("quad_vs"),
            (ShaderModule::Quad, ShaderStage::Fragment) => compiled_shader!("quad_ps"),
            (ShaderModule::OpaqueQuad, ShaderStage::Vertex) => compiled_shader!("opaque_quad_vs"),
            (ShaderModule::OpaqueQuad, ShaderStage::Fragment) => compiled_shader!("opaque_quad_ps"),
            (ShaderModule::Shadow, ShaderStage::Vertex) => compiled_shader!("shadow_vs"),
            (ShaderModule::Shadow, ShaderStage::Fragment) => compiled_shader!("shadow_ps"),
            (ShaderModule::Underline, ShaderStage::Vertex) => compiled_shader!("underline_vs"),
            (ShaderModule::Underline, ShaderStage::Fragment) => compiled_shader!("underline_ps"),
            (ShaderModule::PathTile, ShaderStage::Vertex) => compiled_shader!("path_tile_vs"),
            (ShaderModule::PathTile, ShaderStage::Fragment) => compiled_shader!("path_tile_ps"),
            (ShaderModule::MonochromeSprite, ShaderStage::Vertex) => {
                compiled_shader!("monochrome_sprite_vs")
            }
            (ShaderModule::MonochromeSprite, ShaderStage::Fragment) => {
                compiled_shader!("monochrome_sprite_ps")
            }
            (ShaderModule::SubpixelSprite, ShaderStage::Vertex) => {
                compiled_shader!("subpixel_sprite_vs")
            }
            (ShaderModule::SubpixelSprite, ShaderStage::Fragment) => {
                compiled_shader!("subpixel_sprite_ps")
            }
            (ShaderModule::PolychromeSprite, ShaderStage::Vertex) => {
                compiled_shader!("polychrome_sprite_vs")
            }
            (ShaderModule::PolychromeSprite, ShaderStage::Fragment) => {
                compiled_shader!("polychrome_sprite_ps")
            }
            (ShaderModule::BackdropBlurPass, ShaderStage::Vertex) => {
                compiled_shader!("backdrop_blur_pass_vs")
            }
            (ShaderModule::BackdropBlurPass, ShaderStage::Fragment) => {
                compiled_shader!("backdrop_blur_pass_ps")
            }
            (ShaderModule::BackdropBlur, ShaderStage::Vertex) => {
                compiled_shader!("backdrop_blur_vs")
            }
            (ShaderModule::BackdropBlur, ShaderStage::Fragment) => {
                compiled_shader!("backdrop_blur_ps")
            }
            (ShaderModule::NativeView, ShaderStage::Vertex) => compiled_shader!("native_view_vs"),
            (ShaderModule::NativeView, ShaderStage::Fragment) => {
                compiled_shader!("native_view_ps")
            }
        };
        // The build script emits empty placeholders when it cannot run fxc.exe.
        anyhow::ensure!(
            !bytes.is_empty(),
            "gpui_renderer_d3d11 was built without compiled shaders; see build.rs"
        );
        Ok(bytes)
    }
}

/// Renders scenes to images with no window, so tests can assert on the pixels the real
/// DirectX pipeline actually produces rather than on the scene that was handed to it.
#[cfg(any(test, feature = "headless-renderer"))]
pub struct DirectXHeadlessRenderer {
    renderer: DirectXRenderer,
}

#[cfg(any(test, feature = "headless-renderer"))]
impl DirectXHeadlessRenderer {
    /// Returns `None` when no usable D3D11 adapter is available, so callers can skip rather
    /// than fail for a reason unrelated to what they are testing.
    pub fn new() -> Option<Self> {
        let devices = DirectXDevices::new().log_err()?;
        let renderer = DirectXRenderer::new_headless(&devices).log_err()?;
        Some(Self { renderer })
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
impl gpui::PlatformHeadlessRenderer for DirectXHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<image::RgbaImage> {
        self.renderer.resize(size)?;
        // Opaque black, so anti-aliased text has a stable background to be measured against.
        self.renderer.draw(scene, [0.0, 0.0, 0.0, 1.0])?;
        self.renderer.read_back_render_target()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        self.renderer.resize(size)?;
        self.renderer.draw(scene, [0.0, 0.0, 0.0, 1.0])
    }

    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.renderer.sprite_atlas()
    }
}


/// The DXGI contract behind every resize: `ResizeBuffers` refuses while any
/// reference to a back buffer is outstanding, a render target view included.
#[cfg(test)]
mod swap_chain_tests {
    use super::DirectXRenderer;
    use crate::DirectXDevices;
    use gpui::{DevicePixels, Scene, size};
    use gpui_util::ResultExt as _;

    /// A frame must leave no reference to the swap chain's back buffer
    /// behind, or the next resize is refused. The window answers that refusal
    /// by invalidating the GPU devices, and the recovery builds a new
    /// DirectComposition tree, which strands every native surface portal
    /// created under the old one: a composition-hosted WebView2 keeps
    /// rendering into a visual that is no longer in the window.
    #[test]
    fn a_rendered_frame_leaves_no_reference_to_the_back_buffer() {
        let Some(devices) = DirectXDevices::new().log_err() else {
            eprintln!("SKIPPED: no D3D11 adapter");
            return;
        };
        let Some(mut renderer) = DirectXRenderer::new_windowless(&devices, false).log_err()
        else {
            eprintln!("SKIPPED: no composition swap chain");
            return;
        };
        renderer
            .resize(size(DevicePixels(64), DevicePixels(64)))
            .expect("the first resize has nothing outstanding");

        // The contract itself, so that a pass below is not vacuous.
        let outstanding_view = renderer
            .resources
            .as_ref()
            .and_then(|resources| resources.render_target_view.clone());
        assert!(outstanding_view.is_some(), "the swap chain has a render target view");
        assert!(
            renderer
                .resize(size(DevicePixels(80), DevicePixels(80)))
                .is_err(),
            "ResizeBuffers must refuse while a back-buffer view is held"
        );
        drop(outstanding_view);
        renderer
            .resize(size(DevicePixels(96), DevicePixels(96)))
            .expect("the resize goes through once the view is released");

        let mut scene = Scene::default();
        scene.finish();
        renderer
            .render(&scene, [0.0, 0.0, 0.0, 1.0])
            .expect("a frame renders");
        renderer
            .resize(size(DevicePixels(128), DevicePixels(128)))
            .expect("a rendered frame must not leave the back buffer referenced");
        renderer
            .render(&scene, [0.0, 0.0, 0.0, 1.0])
            .expect("a frame renders after the resize");
    }

    /// A resize refused on a healthy device leaves the swap chain without a
    /// render target view. The renderer has already recorded the new size,
    /// so the retry must not be skipped as unchanged, and nothing may be
    /// drawn until it has gone through.
    #[test]
    fn a_failed_resize_skips_draws_until_it_is_retried() {
        let Some(devices) = DirectXDevices::new().log_err() else {
            eprintln!("SKIPPED: no D3D11 adapter");
            return;
        };
        let Some(mut renderer) = DirectXRenderer::new_windowless(&devices, false).log_err()
        else {
            eprintln!("SKIPPED: no composition swap chain");
            return;
        };
        renderer
            .resize(size(DevicePixels(64), DevicePixels(64)))
            .expect("the first resize has nothing outstanding");
        let outstanding_view = renderer
            .resources
            .as_ref()
            .and_then(|resources| resources.render_target_view.clone());
        assert!(
            renderer
                .resize(size(DevicePixels(80), DevicePixels(80)))
                .is_err(),
            "ResizeBuffers must refuse while a back-buffer view is held"
        );
        assert!(renderer.resize_failed());
        assert!(!renderer.is_device_lost(), "the refusal leaves the device alone");

        let mut scene = Scene::default();
        scene.finish();
        renderer
            .draw(&scene, [0.0, 0.0, 0.0, 1.0])
            .expect("a draw without a render target is skipped, not failed");
        assert!(renderer.skipping_draws());

        drop(outstanding_view);
        renderer
            .retry_resize()
            .expect("the retry goes through once the view is released");
        assert!(!renderer.resize_failed());
        assert!(!renderer.skipping_draws());
        assert_eq!((renderer.width, renderer.height), (80, 80));
        renderer
            .render(&scene, [0.0, 0.0, 0.0, 1.0])
            .expect("a frame renders after the retried resize");
    }
}

/// A native view sits beneath the swap chain and shows through the rect the
/// scene names: what was painted before it is erased there, down to a
/// transparent pixel, and what was painted after it covers it, including an
/// opaque quad the depth prepass drew before the rect was erased.
#[cfg(test)]
mod native_view_tests {
    use super::{DirectXRenderer, PortalPlacement};
    use crate::DirectXDevices;
    use gpui::{
        Background, Bounds, ContentMask, Corners, DevicePixels, Edges, HitboxId, Hsla,
        NativeViewId, PaintNativeView, Point, Quad, ScaledPixels, Scene,
    };
    use gpui_util::ResultExt as _;

    const EXTENT: f32 = 64.;

    fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: Point {
                x: ScaledPixels(x),
                y: ScaledPixels(y),
            },
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    fn quad(bounds: Bounds<ScaledPixels>, color: Hsla) -> Quad {
        Quad {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            border_style: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: Background::from(color),
            border_color: Hsla::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    #[test]
    fn a_native_view_shows_through_what_was_painted_before_it_only() {
        let Some(devices) = DirectXDevices::new().log_err() else {
            eprintln!("SKIPPED: no D3D11 adapter");
            return;
        };
        let Some(mut renderer) = DirectXRenderer::new_windowless(&devices, true).log_err() else {
            eprintln!("SKIPPED: no headless renderer");
            return;
        };

        let view = rect(0., 0., EXTENT / 2., EXTENT);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0., 0., EXTENT, EXTENT), gpui::red()));
        scene.insert_native_view(PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: view,
            content_mask: ContentMask { bounds: view },
            background: Hsla::transparent_black(),
        });
        // An opaque quad over the top of the view, and a translucent one over
        // its middle.
        scene.insert_primitive(quad(rect(0., 0., EXTENT / 2., 16.), gpui::blue()));
        scene.insert_primitive(quad(
            rect(0., 24., EXTENT / 2., 16.),
            Hsla::white().opacity(0.5),
        ));
        scene.finish();
        assert_eq!(
            scene.opaque_quad_indices.len(),
            2,
            "both opaque quads take the depth prepass, which is what this checks the view against"
        );

        renderer
            .resize(gpui::size(DevicePixels(EXTENT as i32), DevicePixels(EXTENT as i32)))
            .expect("resizing the headless target succeeds");
        let image = renderer
            .render_to_image(&scene, [0.0, 0.0, 0.0, 1.0])
            .expect("headless render succeeds");
        let beside = image.get_pixel(48, 32);
        let opening = image.get_pixel(16, 52);
        let opaque_cover = image.get_pixel(16, 8);
        let translucent_cover = image.get_pixel(16, 32);

        assert!(
            beside[0] > 200 && beside[2] < 60 && beside[3] == 255,
            "beside the view the quad painted before it is intact, got {beside:?}"
        );
        assert_eq!(
            opening.0,
            [0, 0, 0, 0],
            "the view's rect is erased to a transparent pixel"
        );
        assert!(
            opaque_cover[2] > 200 && opaque_cover[0] < 60 && opaque_cover[3] == 255,
            "an opaque quad painted after the view covers it, got {opaque_cover:?}"
        );
        // Half-transparent white over nothing: premultiplied 0.5 in every
        // channel, with none of the red that was erased beneath it.
        let half = (0.5 * 255.0f32).round() as i32;
        assert!(
            (0..4).all(|channel| (translucent_cover[channel] as i32 - half).abs() <= 2),
            "a translucent quad painted after the view lets it show through, got {translucent_cover:?}"
        );
    }

    /// The portal's content stays laid out at the view's bounds while the
    /// content mask clips it, as the clip is relative to the content.
    #[test]
    fn a_clipped_portal_keeps_its_content_in_place() {
        let device = |x: i32, y: i32, width: i32, height: i32| Bounds {
            origin: gpui::point(DevicePixels(x), DevicePixels(y)),
            size: gpui::size(DevicePixels(width), DevicePixels(height)),
        };
        let placement = PortalPlacement::new(rect(10., 20., 100., 50.), rect(0., 40., 60., 200.))
            .expect("part of the view is visible");
        assert_eq!(placement.bounds, device(10, 20, 100, 50));
        assert_eq!(placement.visible, device(10, 40, 50, 30));
        assert_eq!(
            PortalPlacement::new(rect(10., 20., 100., 50.), rect(200., 0., 10., 10.)),
            None,
            "a view its content mask hides entirely is not shown"
        );
    }

    fn native_view(id: u64, order: u32, background: Hsla) -> PaintNativeView {
        let bounds = rect(0., 0., EXTENT, EXTENT);
        PaintNativeView {
            order,
            id: NativeViewId::for_test(id),
            hitbox_id: HitboxId::placeholder(),
            bounds,
            content_mask: ContentMask { bounds },
            background,
        }
    }

    /// An opaque window keeps the background of the last painted view that
    /// has one beneath its portals; a translucent window, or a scene without
    /// a view asking for one, keeps nothing.
    #[test]
    fn an_opaque_window_keeps_the_frontmost_view_background_beneath_its_portals() {
        let mut scene = Scene::default();
        scene.insert_native_view(native_view(1, 0, gpui::red()));
        scene.insert_primitive(quad(rect(0., 0., 8., 8.), gpui::blue()));
        scene.insert_native_view(native_view(2, 0, gpui::blue()));
        scene.insert_primitive(quad(rect(0., 0., 8., 8.), gpui::red()));
        scene.insert_native_view(native_view(3, 0, Hsla::transparent_black()));
        scene.finish();
        assert_eq!(
            super::native_view_background(&scene, true),
            Some([255, 0, 0, 255]),
            "blue, in BGRA, from the last view with a background"
        );
        assert_eq!(super::native_view_background(&scene, false), None);

        let mut scene = Scene::default();
        scene.insert_native_view(native_view(1, 0, Hsla::transparent_black()));
        scene.finish();
        assert_eq!(super::native_view_background(&scene, true), None);
        assert_eq!(
            super::native_view_background(&Scene::default(), true),
            None,
            "a scene without native views takes the colour away"
        );
    }
}

/// The shared rounded clipping pixel fixtures, drawn by Direct3D.
#[cfg(all(test, feature = "test-support"))]
mod rounded_clip_pixel_tests {
    use crate::DirectXHeadlessRenderer;
    use gpui::{
        NoopTextSystem, PlatformHeadlessRenderer, TestAppContext, TestDispatcher,
        test::rounded_clip_fixtures::check_rounded_clip_fixtures,
    };
    use std::sync::Arc;

    #[test]
    fn rounded_clip_fixtures_render_on_direct3d() -> anyhow::Result<()> {
        if DirectXHeadlessRenderer::new().is_none() {
            eprintln!("SKIPPED: no D3D11 adapter");
            return Ok(());
        }
        let mut cx = TestAppContext::build_with_platform(
            TestDispatcher::new(0),
            None,
            Arc::new(NoopTextSystem),
            Some(Box::new(|| {
                Ok(DirectXHeadlessRenderer::new()
                    .map(|renderer| Box::new(renderer) as Box<dyn PlatformHeadlessRenderer>))
            })),
        );
        let failures = check_rounded_clip_fixtures(&mut cx)?;
        assert!(failures.is_empty(), "{}", failures.join("\n"));
        Ok(())
    }
}
