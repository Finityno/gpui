use crate::drawable_acquirer::{Acquired, DrawableAcquirer};
use crate::metal_atlas::MetalAtlas;
#[cfg(target_os = "macos")]
use crate::surface_swapchain::{HeldFrame, SurfaceSwapchain};
use anyhow::{Context as _, Result};
use block2::RcBlock;
#[cfg(any(test, feature = "headless-renderer"))]
use gpui::BgraImage;
use gpui::{
    AtlasTextureId, BackdropBlur, Bounds, ContentMask, DevicePixels, PaintSurface,
    Point, PresentBreakdown, PresentOutcome, PresentReport, PrimitiveBatch,
    RenderMemoryGauge, RenderMemoryLedger, ScaledPixels, Scene, Size, point, quad_depth, size,
};
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFRetained, CGSize};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3};
use objc2_core_video::{
    CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBufferGetHeight,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    CVPixelBufferGetWidthOfPlane, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVReturnSuccess,
};
use objc2_foundation::{NSProcessInfo, NSRange, NSString};
#[cfg(any(target_os = "macos", feature = "bench-support"))]
use objc2_metal::MTLCommandBufferStatus;
#[cfg(target_os = "macos")]
use objc2_metal::MTLCopyAllDevices;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBlitCommandEncoder, MTLBuffer, MTLClearColor,
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction,
    MTLCreateSystemDefaultDevice, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice,
    MTLDrawable, MTLGPUFamily, MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResource, MTLResourceOptions,
    MTLScissorRect, MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage, MTLViewport,
};
#[cfg(any(test, feature = "headless-renderer"))]
use objc2_metal::MTLRegion;
use objc2_quartz_core::{CALayer, CAMetalDrawable, CAMetalLayer};
use parking_lot::Mutex;

use std::{
    rc::Rc,
    cell::Cell,
    mem,
    mem::MaybeUninit,
    ops::Range,
    ptr::{self, NonNull},
    slice,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

type MetalDevice = Retained<ProtocolObject<dyn MTLDevice>>;
type MetalTexture = Retained<ProtocolObject<dyn MTLTexture>>;
type MetalBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type MetalCommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type MetalCommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
type MetalRenderEncoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;
type MetalPipelineState = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type MetalDepthStencilState = Retained<ProtocolObject<dyn MTLDepthStencilState>>;
type TextureRef = ProtocolObject<dyn MTLTexture>;
type RenderEncoderRef = ProtocolObject<dyn MTLRenderCommandEncoder>;
type CommandBufferRef = ProtocolObject<dyn MTLCommandBuffer>;

/// How many presents in a row may defer for want of a drawable before the
/// frame is dropped instead: about a second of display refreshes.
const MAX_CONSECUTIVE_DEFERRED_PRESENTS: u32 = 120;

/// The longest a present waits for the layer to hand back a drawable before
/// it defers instead, leaving the frame owed for the next display refresh.
/// A drawable held back by an ordinary GPU or compositor backlog comes back
/// within a refresh at 60 Hz, so those presents land as they did when the
/// wait was unbounded; only a compositor holding the drawables for longer
/// turns into deferred presents, with the main thread free in between.
const DRAWABLE_WAIT: Duration = Duration::from_millis(16);

// Exported to metal
pub(crate) type PointF = gpui::Point<f32>;

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// [`quad_depth`] spaces quads 1/65535 apart and the scene stops partitioning
/// beyond `MAX_DEPTH_PARTITIONED_QUADS`, so a 16-bit attachment resolves
/// every depth the prepass can write at half the memory of a 32-bit one
/// (2 bytes per drawable pixel).
const DEPTH_FORMAT: MTLPixelFormat = MTLPixelFormat::Depth16Unorm;
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
/// Frames without a backdrop blur after which the blur scratch is dropped.
/// Two seconds at 60fps: a window whose frosted surfaces blink in and out
/// (hover reveals, transient popups) keeps the textures; one that stopped
/// drawing them gives the memory back.
const BACKDROP_SCRATCH_IDLE_FRAMES: u32 = 120;
/// A scratch pair that is more than this many times the area a blur needs
/// for [`BACKDROP_SCRATCH_SHRINK_AFTER_USES`] blurs in a row is replaced by
/// one sized to the need.
const BACKDROP_SCRATCH_OVERSIZE_FACTOR: usize = 4;
const BACKDROP_SCRATCH_SHRINK_AFTER_USES: u32 = 120;
/// Scratch textures grow in steps of this many texels on each axis, so a
/// surface animating its size reuses one pair instead of allocating a pair
/// for every frame's size.
const BACKDROP_SCRATCH_GRANULE: usize = 32;
/// A blur over more than one part in this many of the window interrupts the
/// frame's pass: drawing what lies beneath it twice takes up what that saves,
/// measured as a tenth of the frame up to here and nothing at three quarters.
const MAX_BLUR_FIRST_SHARE_DENOMINATOR: i64 = 4;
/// Half floats, so the three passes a blur makes through the scratch do not
/// each round to eight bits; measured, eight-bit scratch doubled the share
/// of channels a step or more off an exact gaussian.
const BACKDROP_SCRATCH_FORMAT: MTLPixelFormat = MTLPixelFormat::RGBA16Float;
/// The fewest scratch texels a region's shorter side is downsampled to.
const BACKDROP_MIN_SCRATCH_EXTENT: usize = 32;
/// The furthest a blur pass samples from its centre, in scratch texels: a
/// gaussian is sampled out to four standard deviations, and the downsample
/// keeps sigma near four texels, so this is never reached by a frosted
/// surface.
const BACKDROP_BLUR_MAX_RADIUS: u32 = 255;
/// The buffer slot the rounded clip node table is bound at, in every
/// pipeline that reads it; see `shaders.metal`.
const ROUNDED_CLIPS_BUFFER_INDEX: usize = 15;
/// Where in the window the texture being drawn into starts, for the fragment
/// shaders; see `shaders.metal`.
const TARGET_ORIGIN_BUFFER_INDEX: usize = 16;

const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;
// A drawable may be reused while Metal's completion callbacks are delayed.
// When targets are replaced, each unfinished submission can retain another full-size
// target, so the layer's three drawables do not bound resource retention.
const MAX_UNFINISHED_SUBMISSIONS: u32 = 3;

struct InFlightSubmission {
    unfinished: Arc<AtomicU32>,
}

impl InFlightSubmission {
    fn try_acquire(unfinished: &Arc<AtomicU32>) -> Option<Self> {
        unfinished
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                (count < MAX_UNFINISHED_SUBMISSIONS).then_some(count + 1)
            })
            .ok()?;
        Some(Self {
            unfinished: Arc::clone(unfinished),
        })
    }
}

impl Drop for InFlightSubmission {
    fn drop(&mut self) {
        self.unfinished.fetch_sub(1, Ordering::Relaxed);
    }
}

fn drawable_matches(
    drawable: &ProtocolObject<dyn CAMetalDrawable>,
    viewport_size: Size<DevicePixels>,
) -> bool {
    texture_matches(&drawable.texture(), viewport_size)
}

fn texture_matches(texture: &TextureRef, size: Size<DevicePixels>) -> bool {
    texture.width() == size.width.0 as usize && texture.height() == size.height.0 as usize
}

fn texture_size(texture: &TextureRef) -> Size<DevicePixels> {
    size(
        DevicePixels(texture.width() as i32),
        DevicePixels(texture.height() as i32),
    )
}

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub fn new_renderer(
    context: self::Context,
    transparent: bool,
    use_display_p3: bool,
) -> Result<Renderer> {
    MetalRenderer::new(context, transparent, use_display_p3)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<InstanceBuffer>,
    /// Frames reported in the current shrink window, and the most any one of
    /// them wrote. Drives the shrink in [`Self::record_frame_usage`].
    window_frames: u32,
    window_peak_bytes: usize,
    /// What the pool has reported into the process-wide render memory gauges:
    /// the buffers waiting here, refreshed as they come and go.
    render_memory: RenderMemoryLedger,
}

/// A pool buffer can never shrink below this; it is also the size every
/// window starts from.
const INSTANCE_BUFFER_FLOOR_SIZE: usize = 128 * 1024;

/// How many consecutive low-use frames it takes to halve the buffer size.
/// Two seconds at 60fps: long enough that a burst of complex frames with
/// brief pauses never thrashes, short enough that one elaborate frame does
/// not set the allocation for the rest of the session.
const INSTANCE_BUFFER_SHRINK_AFTER_FRAMES: u32 = 120;

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: INSTANCE_BUFFER_FLOOR_SIZE,
            buffers: Vec::new(),
            window_frames: 0,
            window_peak_bytes: 0,
            render_memory: RenderMemoryLedger::default(),
        }
    }
}

pub(crate) struct InstanceBuffer {
    metal_buffer: MetalBuffer,
    size: usize,
}

// SAFETY: Each buffer has one CPU writer and returns to the mutex-protected pool only after GPU completion.
unsafe impl Send for InstanceBuffer {}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
        self.publish_memory();
    }

    fn publish_memory(&mut self) {
        self.render_memory.publish(
            RenderMemoryGauge::InstanceBuffers,
            (self.buffers.len() * self.buffer_size) as u64,
        );
    }

    pub(crate) fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        unified_memory: bool,
    ) -> Result<InstanceBuffer> {
        let buffer = match self.buffers.pop() {
            Some(buffer) => buffer,
            None => {
                let options = if unified_memory {
                    MTLResourceOptions::StorageModeShared
                        // Buffers are write only which can benefit from the combined cache
                        // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                        | MTLResourceOptions::CPUCacheModeWriteCombined
                } else {
                    MTLResourceOptions::StorageModeManaged
                };
                let metal_buffer = device
                    .newBufferWithLength_options(self.buffer_size, options)
                    .with_context(|| {
                        format!("allocating {}-byte instance buffer", self.buffer_size)
                    })?;
                InstanceBuffer {
                    metal_buffer,
                    size: self.buffer_size,
                }
            }
        };
        self.publish_memory();
        Ok(buffer)
    }

    pub(crate) fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer);
            self.publish_memory();
        }
    }

    /// Notes how many instance bytes a finished frame actually wrote, and
    /// halves `buffer_size` once a whole window of frames has stayed under
    /// half of it.
    ///
    /// Growth is a ratchet without this: one elaborate frame doubles the
    /// buffer, and every frame after — plus every buffer the in-flight pool
    /// holds — pays that high-water size for the life of the window. The
    /// halving converges on the size the current workload needs (release()
    /// already drops returned buffers of the old size), and stops at the
    /// floor every window starts from. A frame that needs more space again
    /// grows exactly as before.
    ///
    /// The pool is shared by every renderer in the process and each reports
    /// its own frames here, so the window is judged by its peak across all of
    /// them: a small window animating at full rate cannot shrink the buffer
    /// out from under a large one that draws rarely, which made the large one
    /// regrow it — a fresh buffer and a split frame — every couple of seconds.
    pub(crate) fn record_frame_usage(&mut self, used_bytes: usize) {
        self.window_peak_bytes = self.window_peak_bytes.max(used_bytes);
        self.window_frames += 1;
        if self.window_frames < INSTANCE_BUFFER_SHRINK_AFTER_FRAMES {
            return;
        }
        let peak_bytes = self.window_peak_bytes;
        self.window_frames = 0;
        self.window_peak_bytes = 0;
        if self.buffer_size <= INSTANCE_BUFFER_FLOOR_SIZE
            || peak_bytes.saturating_mul(2) > self.buffer_size
        {
            return;
        }
        let buffer_size = (self.buffer_size / 2).max(INSTANCE_BUFFER_FLOOR_SIZE);
        log::info!("decreased instance buffer size to {buffer_size}");
        self.reset(buffer_size);
    }
}

pub struct MetalRenderer {
    device: MetalDevice,
    layer: Option<Retained<CAMetalLayer>>,
    /// What a window draws into instead of `layer`'s drawables; exactly one
    /// of the two is set for a renderer with a window.
    #[cfg(target_os = "macos")]
    swapchain: Option<SurfaceSwapchain>,
    /// Set by a frame the GPU failed to finish: the surfaces do not hold
    /// what was drawn into them.
    #[cfg(target_os = "macos")]
    surfaces_damaged: Arc<std::sync::atomic::AtomicBool>,
    /// Asks `layer` for drawables off the main thread; see
    /// [`Self::acquire_drawable`]. `None` without a layer, and for a layer
    /// from [`Self::from_layer`], which asks on the presenting thread.
    drawable_acquirer: Option<DrawableAcquirer>,
    /// When the presents deferred in a row because the drawable they asked
    /// for had not come back began, and how many there have been; logged
    /// once the drawable comes back.
    awaiting_drawable: Option<(Instant, u32)>,
    /// [`DRAWABLE_WAIT`], except in tests: a layer in no window allocates a
    /// new drawable for every request, which a machine busy running tests in
    /// parallel can take longer than a refresh to do, so tests wait for it
    /// unless they are about deferring.
    drawable_wait: Duration,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// The size the window wants its drawables at, kept while
    /// [`Self::release_drawables`] has them shrunk.
    drawable_size: Size<DevicePixels>,
    drawables_released: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    /// Whether the last scene drawn to the layer let native views show
    /// through it. Those sit beneath the layer, so it can only be opaque, and
    /// eligible for direct-to-display presentation, while none are showing.
    shows_native_views: bool,
    command_queue: MetalCommandQueue,
    unfinished_submissions: Arc<AtomicU32>,
    path_tiles_pipeline_state: MetalPipelineState,
    shadows_pipeline_state: MetalPipelineState,
    quads_pipeline_state: MetalPipelineState,
    // Same as `quads_pipeline_state` but preserves the destination alpha, used
    // for quads painted as glass content (see `Styled::glass`).
    quads_glass_pipeline_state: MetalPipelineState,
    opaque_quads_pipeline_state: MetalPipelineState,
    previous_frame_pipeline: Option<MetalPipelineState>,
    /// Puts the clear color back where a kept frame is drawn again.
    clear_damage_pipeline: MetalPipelineState,
    /// Writes only depth, over the parts of a kept frame that stay.
    seal_undamaged_pipeline: MetalPipelineState,
    underlines_pipeline_state: MetalPipelineState,
    monochrome_sprites_pipeline_state: MetalPipelineState,
    polychrome_sprites_pipeline_state: MetalPipelineState,
    surfaces_pipeline_state: MetalPipelineState,
    /// Erases a native view's rect: blending is off, so its transparent
    /// output replaces what was drawn beneath the view.
    native_views_pipeline_state: MetalPipelineState,
    /// `None` where the device cannot build a dual-source blend: frosted
    /// surfaces then paint their tint over an unblurred backdrop.
    backdrop_blurs_pipeline_state: Option<MetalPipelineState>,
    backdrop_blur_downsample_pipeline_state: MetalPipelineState,
    backdrop_blur_horizontal_pipeline_state: MetalPipelineState,
    backdrop_blur_vertical_pipeline_state: MetalPipelineState,
    /// The downsampled textures every backdrop blur of a frame passes
    /// through in turn, sized to the largest; see [`BackdropScratch`].
    backdrop_scratch: Option<BackdropScratch>,
    /// What lies beneath a frame's only blur; see [`Self::draw_beneath`].
    beneath_blur: Option<BeneathBlur>,
    /// Has an only blur go first or not whatever its size.
    #[cfg(test)]
    blurs_first_override: Option<bool>,
    /// Frames drawn since the scratch was last used; once it reaches
    /// [`BACKDROP_SCRATCH_IDLE_FRAMES`] the scratch goes.
    backdrop_idle_frames: u32,
    /// Blurs in a row that needed less than a
    /// [`BACKDROP_SCRATCH_OVERSIZE_FACTOR`]th of the scratch.
    backdrop_oversized_uses: u32,
    /// Forces the downsample factor, for measuring each one's accuracy.
    #[cfg(test)]
    backdrop_downsample_override: Option<u32>,
    depth_write_state: MetalDepthStencilState,
    depth_test_state: MetalDepthStencilState,
    /// Draws everywhere, whatever is in front, and leaves the depth alone.
    depth_ignore_state: MetalDepthStencilState,
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Rc<MetalAtlas>,
    core_video_texture_cache: CFRetained<CVMetalTextureCache>,
    depth_texture: Option<MetalTexture>,
    /// How many times `render_frame` found the intermediate textures sized
    /// for a stale drawable and recreated them; used to rate-limit the log.
    stale_texture_heals: u32,
    /// When GPU memory stats were last logged, while `FINCODE_GPU_STATS=1`.
    gpu_stats_last_log: Option<Instant>,
    /// Drawables handed to `present` whose presented handler has not run
    /// yet: queued behind the one on screen, or held by a compositor that is
    /// not showing the window. Shared with the handlers, which run on a
    /// Metal thread. A handler that never runs leaves it raised, so it is
    /// clamped when read ([`Self::read_drawables_in_flight`]) and starts
    /// afresh when the window is hidden ([`Self::forget_drawables_in_flight`])
    /// and with every new layer, since a layer is only ever made along with
    /// its renderer.
    drawables_in_flight: Arc<AtomicU32>,
    /// Set once `drawables_in_flight` has read above the layer's maximum,
    /// which only presented handlers that never ran can cause. Clamping
    /// removes only the excess over the maximum, so the count may go on
    /// overstating what is in flight; this stays set, and every report says
    /// so, until the count starts afresh.
    drawables_in_flight_overstated: bool,
    /// Presents deferred in a row because `nextDrawable` returned none; used
    /// to log a run of them once instead of once per display refresh, and to
    /// end a run that goes on too long (see `missing_drawable_outcome`).
    consecutive_deferred_presents: u32,
    /// Set by [`Self::release_intermediate_textures`] while the window is
    /// occluded: the intermediate textures stay dropped through drawable-size
    /// updates and are rebuilt by the next `render_frame` without being
    /// counted as a stale-texture heal.
    intermediate_textures_released: bool,
    /// The drawable presented last and the scene content it shows, so a
    /// present that only advances time animations can copy it and draw just
    /// what moved (see [`Scene::time_animation_damage`]).
    presented_frame: Option<PresentedFrame>,
    compare_rebuilds: bool,
    glyph_layer: Option<GlyphLayer>,
    reuse_glyph_layers: bool,
    packed_glyph_pipeline: Option<MetalPipelineState>,
    compact_glyphs: bool,
    cull_damage: bool,
    sparse_glyphs: bool,
    glyph_coverage: GlyphCoverage,
    /// What the present being encoded redraws, reused across presents.
    damage_rects: Vec<Bounds<DevicePixels>>,
    /// Presents drawn whole and in part since the last `FINCODE_GPU_STATS`
    /// line.
    full_presents: u32,
    partial_presents: u32,
    /// The primitive kinds the render being encoded leaves out, as
    /// `ATTRIBUTED_*` bits; zero outside an attribution render.
    attribution_skips: u16,
    /// Set while an attribution render encodes, so it neither counts as a
    /// present nor ages the atlas.
    attributing: bool,
    /// `FINCODE_GPU_ATTRIBUTION=1`; see [`Self::maybe_attribute_gpu_time`].
    gpu_attribution: Option<GpuAttribution>,
    /// What this renderer has reported into the process-wide render memory
    /// gauges: the depth attachments it holds, refreshed by
    /// [`Self::publish_depth_memory`].
    render_memory: RenderMemoryLedger,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "headless-renderer"))]
    headless_render_target: Option<MetalTexture>,
}

/// The two textures a backdrop blur runs through, smaller than the region by
/// the blur's downsample factor on each axis: the region is box-averaged
/// into `primary`, blurred horizontally into `secondary` and vertically back
/// into `primary`, which the composite upsamples. One pair serves every blur
/// in a frame — Metal orders the passes that write and read it within and
/// across command buffers on the queue — so what a window holds for frosting
/// is one region's worth at a sixteenth or so of its pixels, however many
/// surfaces it frosts.
pub(crate) struct BackdropScratch {
    primary: MetalTexture,
    secondary: MetalTexture,
}

impl BackdropScratch {
    fn fits(&self, width: usize, height: usize) -> bool {
        self.primary.width() >= width && self.primary.height() >= height
    }

    fn texels(&self) -> usize {
        self.primary.width() * self.primary.height()
    }

    fn allocated_bytes(&self) -> u64 {
        (self.primary.allocatedSize() + self.secondary.allocatedSize()) as u64
    }
}

/// What a frame draws beneath its only blur, at the window's scale, for the
/// blur to read; see [`MetalRenderer::draw_beneath`].
struct BeneathBlur {
    color: MetalTexture,
    depth: MetalTexture,
}

/// A blurred backdrop, and how to find a pixel's place in it.
struct BlurredBackdrop {
    pass: BackdropBlurPass,
    texture: MetalTexture,
}

/// Per-pass parameters shared by the blur passes and the composite.
#[derive(Clone, Copy)]
#[repr(C)]
struct BackdropBlurPass {
    /// The region's top-left corner in the target, in device pixels.
    source_origin: PointF,
    /// The region's size, in device pixels.
    source_size: PointF,
    /// The part of the scratch textures the region occupies, in texels,
    /// pads included.
    scratch_size: PointF,
    /// Device pixels per scratch texel on each axis.
    downsample: f32,
    /// Paired taps on either side of the centre; the tap buffer holds one
    /// more, the centre.
    taps: u32,
}

/// How many device pixels one scratch texel stands for, for a gaussian of
/// `sigma` device pixels over a region whose shorter side is `extent`
/// pixels: the largest power of two that keeps sigma at four texels or more
/// and the region at [`BACKDROP_MIN_SCRATCH_EXTENT`] texels across, up to
/// eight. Box-averaging a block that small before a gaussian that wide
/// widens it by under a quarter of a percent; the floor on the extent keeps
/// the blocks at a small surface's edges, where the gaussian is clamped,
/// fine enough to follow the edge pixels it repeats.
fn backdrop_downsample(sigma: f32, extent: usize) -> u32 {
    let mut downsample = 1;
    while downsample < 8
        && sigma / (downsample * 2) as f32 >= 4.
        && extent / (downsample as usize * 2) >= BACKDROP_MIN_SCRATCH_EXTENT
    {
        downsample *= 2;
    }
    downsample
}

/// The taps of a gaussian of `sigma` texels out to four standard deviations,
/// as (offset, weight): the centre first, then neighbouring texels paired
/// into one linear sample each, placed between them in proportion to their
/// weights, which is exact under linear filtering. The centre plus both sides
/// sums to one.
fn gaussian_taps(sigma: f32) -> Vec<[f32; 2]> {
    let sigma = sigma.max(0.01) as f64;
    let radius = ((sigma * 4.).ceil() as u32).clamp(1, BACKDROP_BLUR_MAX_RADIUS);
    let weight = |texel: u32| (-((texel * texel) as f64) / (2. * sigma * sigma)).exp();
    let total = weight(0) + 2. * (1..=radius).map(weight).sum::<f64>();
    let mut taps = vec![[0., (weight(0) / total) as f32]];
    let mut texel = 1;
    while texel <= radius {
        let near = weight(texel);
        let far = if texel < radius { weight(texel + 1) } else { 0. };
        let offset = (texel as f64 * near + (texel + 1) as f64 * far) / (near + far);
        taps.push([offset as f32, ((near + far) / total) as f32]);
        texel += 2;
    }
    taps
}

/// A new 2D texture descriptor. The caller keeps both dimensions positive,
/// which is all Metal asks of them.
pub(crate) fn texture_descriptor(
    width: usize,
    height: usize,
    pixel_format: MTLPixelFormat,
    storage_mode: MTLStorageMode,
    usage: MTLTextureUsage,
) -> Retained<MTLTextureDescriptor> {
    let descriptor = MTLTextureDescriptor::new();
    // SAFETY: Callers pass positive dimensions within the device's limits for a 2D texture.
    unsafe {
        descriptor.setWidth(width);
        descriptor.setHeight(height);
    }
    descriptor.setPixelFormat(pixel_format);
    descriptor.setStorageMode(storage_mode);
    descriptor.setUsage(usage);
    descriptor
}

fn new_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    descriptor: &MTLTextureDescriptor,
    what: &str,
) -> Result<MetalTexture> {
    device
        .newTextureWithDescriptor(descriptor)
        .with_context(|| format!("allocating {what}"))
}

/// Whether glyph layers are reused, and whether glyphs are packed.
fn glyph_layer_settings() -> (bool, bool) {
    let reuse_glyph_layers = std::env::var("GPUI_GLYPH_LAYERS").as_deref() == Ok("1");
    (reuse_glyph_layers, reuse_glyph_layers || std::env::var("GPUI_COMPACT_GLYPHS").as_deref() == Ok("1"))
}

/// Builds the pipelines every window draws with on a thread of its own, so
/// the first window finds them ready. Called as the app starts, while AppKit
/// has the main thread; a window that opens sooner waits for the rest.
///
/// That is about 7 ms when macOS has the compiled shaders in its cache, and
/// more when it does not (the first launch, or after a system update).
#[cfg(target_os = "macos")]
pub fn prepare_pipelines() {
    let prepared = std::thread::Builder::new().name("MetalPipelines".into()).spawn(|| {
        // SAFETY: The call takes no pointers and changes only this thread.
        // The main thread may wait for this one, which `OnceLock` does not
        // tell the scheduler, so it runs at the main thread's priority.
        let status = unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0) };
        if status != 0 {
            log::debug!("Preparing the Metal pipelines at the default priority: status {status}");
        }
        objc2::rc::autoreleasepool(|_| {
            if let Err(error) = MetalRenderer::create_device().and_then(|device| SharedPipelines::for_device(&device)) {
                log::warn!("Could not prepare the Metal pipelines ahead of the first window: {error:#}");
            }
        });
    });
    if let Err(error) = prepared {
        log::warn!("Could not start the thread that prepares the Metal pipelines: {error}");
    }
}

/// The compiled pipeline and depth states, which depend on nothing but the
/// device. Metal's state objects never change and can be used from any thread,
/// so every renderer on a device draws with the same ones.
#[derive(Clone)]
struct SharedPipelines {
    device: MetalDevice,
    path_tiles_pipeline_state: MetalPipelineState,
    shadows_pipeline_state: MetalPipelineState,
    quads_pipeline_state: MetalPipelineState,
    quads_glass_pipeline_state: MetalPipelineState,
    opaque_quads_pipeline_state: MetalPipelineState,
    previous_frame_pipeline: Option<MetalPipelineState>,
    clear_damage_pipeline: MetalPipelineState,
    seal_undamaged_pipeline: MetalPipelineState,
    underlines_pipeline_state: MetalPipelineState,
    monochrome_sprites_pipeline_state: MetalPipelineState,
    packed_glyph_pipeline: Option<MetalPipelineState>,
    polychrome_sprites_pipeline_state: MetalPipelineState,
    surfaces_pipeline_state: MetalPipelineState,
    native_views_pipeline_state: MetalPipelineState,
    backdrop_blurs_pipeline_state: Option<MetalPipelineState>,
    backdrop_blur_downsample_pipeline_state: MetalPipelineState,
    backdrop_blur_horizontal_pipeline_state: MetalPipelineState,
    backdrop_blur_vertical_pipeline_state: MetalPipelineState,
    depth_write_state: MetalDepthStencilState,
    depth_test_state: MetalDepthStencilState,
    depth_ignore_state: MetalDepthStencilState,
}

impl SharedPipelines {
    /// The pipelines for `device`, built the first time they are asked for.
    /// A Mac with several GPUs can change which one it picks, so the shared
    /// ones serve only the device they were built for.
    fn for_device(device: &MetalDevice) -> Result<Self> {
        static SHARED: std::sync::OnceLock<Option<SharedPipelines>> = std::sync::OnceLock::new();
        let shared = SHARED.get_or_init(|| {
            Self::build(device).inspect_err(|error| log::warn!("Building the shared Metal pipelines failed: {error:#}")).ok()
        });
        match shared {
            Some(shared) if Retained::as_ptr(&shared.device) == Retained::as_ptr(device) => Ok(shared.clone()),
            _ => Self::build(device),
        }
    }

    fn build(device: &MetalDevice) -> Result<Self> {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(SHADERS_SOURCE_FILE),
                Some(&objc2_metal::MTLCompileOptions::new()),
            )
            .context("building Metal library")?;
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(
                SHADERS_METALLIB,
            ))
            .context("loading Metal library")?;

        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);
        let path_tiles_pipeline_state = build_pipeline_state(
            device,
            &library,
            "path_tiles",
            "path_tile_vertex",
            "path_tile_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let shadows_pipeline_state = build_pipeline_state(
            device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let quads_pipeline_state = build_pipeline_state(
            device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let quads_glass_pipeline_state = build_pipeline_state_with_blend(
            device,
            &library,
            "quads_glass",
            "quad_vertex",
            "quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            MTLBlendFactor::Zero,
            MTLBlendFactor::One,
        )?;
        let previous_frame_pipeline = if is_apple_gpu
            && std::env::var("GPUI_BLIT_UNDAMAGED").as_deref() != Ok("1")
        {
            Some(build_opaque_quads_pipeline_state(
                device,
                &library,
                "previous frame",
                "previous_frame_vertex",
                "previous_frame_fragment",
                MTLPixelFormat::BGRA8Unorm,
            )?)
        } else {
            None
        };
        let clear_damage_pipeline = build_opaque_quads_pipeline_state(
            device,
            &library,
            "clear damage",
            "previous_frame_vertex",
            "clear_damage_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let seal_undamaged_pipeline = build_depth_only_pipeline_state(
            device,
            &library,
            "seal undamaged",
            "previous_frame_vertex",
            "clear_damage_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let opaque_quads_pipeline_state = build_opaque_quads_pipeline_state(
            device,
            &library,
            "opaque_quads",
            "opaque_quad_vertex",
            "opaque_quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let underlines_pipeline_state = build_pipeline_state(
            device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let (_, compact_glyphs) = glyph_layer_settings();
        let packed_glyph_pipeline = (cfg!(test) || compact_glyphs).then(|| build_pipeline_state(
            device, &library, "packed_glyphs", "packed_glyph_vertex", "packed_glyph_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )).transpose()?;
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let surfaces_pipeline_state = build_pipeline_state(
            device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let native_views_pipeline_state = build_opaque_quads_pipeline_state(
            device,
            &library,
            "native_views",
            "native_view_vertex",
            "native_view_fragment",
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let backdrop_blurs_pipeline_state =
            build_backdrop_blur_pipeline_state(device, &library, MTLPixelFormat::BGRA8Unorm)?;
        let backdrop_blur_downsample_pipeline_state = build_backdrop_blur_pass_pipeline_state(
            device,
            &library,
            "backdrop_blur_downsample",
            "backdrop_blur_downsample_fragment",
            BACKDROP_SCRATCH_FORMAT,
        )?;
        let backdrop_blur_horizontal_pipeline_state = build_backdrop_blur_pass_pipeline_state(
            device,
            &library,
            "backdrop_blur_horizontal",
            "backdrop_blur_horizontal_fragment",
            BACKDROP_SCRATCH_FORMAT,
        )?;
        let backdrop_blur_vertical_pipeline_state = build_backdrop_blur_pass_pipeline_state(
            device,
            &library,
            "backdrop_blur_vertical",
            "backdrop_blur_vertical_fragment",
            BACKDROP_SCRATCH_FORMAT,
        )?;

        let depth_write_state = build_depth_stencil_state(device, MTLCompareFunction::Greater, true)?;
        let depth_test_state = build_depth_stencil_state(device, MTLCompareFunction::Greater, false)?;
        let depth_ignore_state = build_depth_stencil_state(device, MTLCompareFunction::Always, false)?;

        Ok(Self {
            device: device.clone(),
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            quads_glass_pipeline_state,
            opaque_quads_pipeline_state,
            previous_frame_pipeline,
            clear_damage_pipeline,
            seal_undamaged_pipeline,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            packed_glyph_pipeline,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            backdrop_blurs_pipeline_state,
            backdrop_blur_downsample_pipeline_state,
            backdrop_blur_horizontal_pipeline_state,
            backdrop_blur_vertical_pipeline_state,
            depth_write_state,
            depth_test_state,
            depth_ignore_state,
        })
    }
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        #[cfg(target_os = "macos")]
        if Self::keeps_surfaces(&device) {
            let mut renderer = Self::new_internal(device, None, !transparent, instance_buffer_pool)?;
            renderer.swapchain = Some(SurfaceSwapchain::new(!transparent, use_display_p3));
            return Ok(renderer);
        }
        Self::new_with_drawables(device, instance_buffer_pool, transparent, use_display_p3)
    }

    /// [`Self::new`] as on a GPU whose windows present drawables.
    #[cfg(test)]
    fn new_drawable_backed(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        Self::new_with_drawables(Self::create_device()?, instance_buffer_pool, transparent, use_display_p3)
    }

    /// Creates a renderer that presents a `CAMetalLayer`'s drawables.
    fn new_with_drawables(
        device: MetalDevice,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let layer = Self::new_layer(&device, transparent, use_display_p3);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Whether a window draws into surfaces of its own, which keep their
    /// pixels from frame to frame, instead of a `CAMetalLayer`'s drawables.
    /// Only on Apple GPUs, where a surface is GPU memory like any other; a
    /// discrete GPU would have to copy it across the bus for the window
    /// server. `GPUI_METAL_LAYER=1` keeps the drawables.
    #[cfg(target_os = "macos")]
    fn keeps_surfaces(device: &ProtocolObject<dyn MTLDevice>) -> bool {
        static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        device.supportsFamily(MTLGPUFamily::Apple1)
            && !*DISABLED.get_or_init(|| {
                std::env::var("GPUI_METAL_LAYER").is_ok_and(|value| value == "1")
            })
    }

    /// Creates a renderer for a CAMetalLayer owned by a platform view, such as
    /// the backing layer UIKit creates for a view whose `layerClass` is
    /// `CAMetalLayer`. The renderer retains the layer.
    pub fn from_layer(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        layer: &CAMetalLayer,
        transparent: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = layer.retain();
        Self::configure_layer(&layer, &device, transparent, false);
        let mut renderer =
            Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)?;
        // The UIKit window drops the present's outcome, so a deferred present
        // would never be retried; it asks for drawables on the presenting
        // thread and waits, as before.
        renderer.drawable_acquirer = None;
        Ok(renderer)
    }

    fn new_layer(
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Retained<CAMetalLayer> {
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, device, transparent, use_display_p3);
        layer
    }

    fn configure_layer(
        layer: &CAMetalLayer,
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) {
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if use_display_p3 {
            // SAFETY: The constant is extern, from Core Graphics
            let display_p3_name = unsafe { kCGColorSpaceDisplayP3 };
            if let Some(display_p3_color_space) = CGColorSpace::with_name(Some(display_p3_name)) {
                layer.setColorspace(Some(&display_p3_color_space));
            } else {
                log::error!("unable to create the Display P3 color space");
            }
        }
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.setOpaque(!transparent);
        // Core Animation's default three, deliberately.
        //
        // Two was tried, for one fewer drawable-sized IOSurface per window
        // (4 bytes per pixel, 29MB at retina full-screen) while the window is
        // painting, on the reasoning that the frame after a slow one could
        // wait on the previous present. It mattered, and not as a slow frame:
        // with `setAllowsNextDrawableTimeout: NO` below, a request made while
        // both drawables are in flight blocks the calling thread outright,
        // and the WindowServer does not hand one back promptly for a window
        // it is not compositing — occluded, just deactivated, or mid
        // app-switch. Sampled 2026-08-26 during app switching: 1195 of the
        // main thread's 8050 samples (~2.2s of 15s, 58% of every sample where
        // it was doing anything at all) sat in `nextDrawable` on
        // `semaphore_timedwait_trap`. Blocked there, the app cannot answer
        // AppKit's activation handshake, so macOS defers HID delivery
        // system-wide and the whole desktop freezes for about a second per
        // switch.
        //
        // The third drawable costs its IOSurface only while the window is
        // actually painting; the WindowServer purges idle ones. Apple
        // documents 2 and 3 as the only permitted values, so there is no
        // middle ground to take instead.
        layer.setMaximumDrawableCount(3);
        // Backdrop blurs sample the drawable they frost (the downsample pass
        // reads the region beneath a surface straight out of it), which Metal
        // allows only for a texture that is not framebuffer-only. Visual tests
        // and UI automation screenshots read it back too. A window that never
        // frosts pays the display path's lost optimisation as well; the app
        // frosts its composer in every window, so it would anyway.
        layer.setFramebufferOnly(false);
        // The drawable acquirer asks off the main thread and bounds its own
        // wait (`DRAWABLE_WAIT`), so a request never blocks the main thread.
        layer.setAllowsNextDrawableTimeout(false);
        layer.setNeedsDisplayOnBoundsChange(true);
        // UIKit sizes a view's backing layer itself; only AppKit-hosted
        // layers need to track their superlayer's bounds.
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(
            objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
        );
    }

    /// Reports the intermediate textures this renderer holds right now: the
    /// depth attachment and the backdrop blur scratch. Called at the end of
    /// every frame and wherever the textures go away, so a hidden window's
    /// release is seen without a draw. The gauges are device memory, so a
    /// memoryless attachment (tile memory on Apple GPUs) contributes nothing.
    fn publish_depth_memory(&mut self) {
        let depth = self
            .depth_texture
            .as_ref()
            .map_or(0, |texture| texture.allocatedSize() as u64);
        self.render_memory
            .publish(RenderMemoryGauge::DepthTextures, depth);
        let backdrop = self
            .backdrop_scratch
            .as_ref()
            .map_or(0, BackdropScratch::allocated_bytes)
            + self.beneath_blur.as_ref().map_or(0, |beneath| beneath.color.allocatedSize() as u64);
        self.render_memory
            .publish(RenderMemoryGauge::BackdropTextures, backdrop);
        gpui::record_device_allocated_bytes(self.device.currentAllocatedSize() as u64);
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Result<Self> {
        let device = Self::create_device()?;
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    #[cfg(target_os = "macos")]
    fn create_device() -> Result<MetalDevice> {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `MTLCreateSystemDefaultDevice()`.
        if let Some(device) = MTLCopyAllDevices()
            .iter()
            .min_by_key(|device| (device.isRemovable(), !device.isLowPower()))
        {
            Ok(device)
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            Self::system_default_device()
        }
    }

    #[cfg(target_os = "ios")]
    fn create_device() -> Result<MetalDevice> {
        Self::system_default_device()
    }

    fn system_default_device() -> Result<MetalDevice> {
        MTLCreateSystemDefaultDevice().context("accessing a compatible Metal device")
    }

    fn new_internal(
        device: MetalDevice,
        layer: Option<Retained<CAMetalLayer>>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Result<Self> {
        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        // iOS does not support managed resources. Its simulator may report a
        // non-unified host GPU even though resources must still use shared storage.
        let is_unified_memory = cfg!(target_os = "ios") || device.hasUnifiedMemory();
        // Apple GPU families support memoryless textures, which can significantly reduce
        // memory usage by keeping render targets in on-chip tile memory instead of
        // allocating backing store in system memory.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);

        let (reuse_glyph_layers, compact_glyphs) = glyph_layer_settings();
        let SharedPipelines {
            device: _,
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            quads_glass_pipeline_state,
            opaque_quads_pipeline_state,
            previous_frame_pipeline,
            clear_damage_pipeline,
            seal_undamaged_pipeline,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            packed_glyph_pipeline,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            backdrop_blurs_pipeline_state,
            backdrop_blur_downsample_pipeline_state,
            backdrop_blur_horizontal_pipeline_state,
            backdrop_blur_vertical_pipeline_state,
            depth_write_state,
            depth_test_state,
            depth_ignore_state,
        } = SharedPipelines::for_device(&device)?;

        let command_queue = device.newCommandQueue().context("creating command queue")?;
        let supports_shared_storage = cfg!(target_os = "ios") || is_apple_gpu;
        let sprite_atlas = Rc::new(MetalAtlas::new(device.clone(), supports_shared_storage));
        let mut cache = ptr::null_mut();
        // SAFETY: The output pointer is writable and both optional attribute dictionaries are absent.
        let status = unsafe {
            CVMetalTextureCache::create(None, None, &device, None, NonNull::from(&mut cache))
        };
        anyhow::ensure!(
            status == kCVReturnSuccess,
            "creating CoreVideo Metal texture cache: status {status}"
        );
        let cache = NonNull::new(cache).context("retrieving CoreVideo Metal texture cache")?;
        // SAFETY: The successful create call transfers ownership of this non-null cache.
        let core_video_texture_cache = unsafe { CFRetained::from_raw(cache) };

        Ok(Self {
            device,
            drawable_acquirer: layer.clone().map(DrawableAcquirer::new),
            awaiting_drawable: None,
            drawable_wait: if cfg!(test) {
                Duration::from_secs(10)
            } else {
                DRAWABLE_WAIT
            },
            layer,
            #[cfg(target_os = "macos")]
            swapchain: None,
            #[cfg(target_os = "macos")]
            surfaces_damaged: Arc::default(),
            presents_with_transaction: false,
            drawable_size: Size::default(),
            drawables_released: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            shows_native_views: false,
            command_queue,
            unfinished_submissions: Arc::new(AtomicU32::new(0)),
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            quads_glass_pipeline_state,
            opaque_quads_pipeline_state,
            previous_frame_pipeline,
            clear_damage_pipeline,
            seal_undamaged_pipeline,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            backdrop_blurs_pipeline_state,
            backdrop_blur_downsample_pipeline_state,
            backdrop_blur_horizontal_pipeline_state,
            backdrop_blur_vertical_pipeline_state,
            backdrop_scratch: None,
            beneath_blur: None,
            #[cfg(test)]
            blurs_first_override: None,
            backdrop_idle_frames: 0,
            backdrop_oversized_uses: 0,
            #[cfg(test)]
            backdrop_downsample_override: None,
            depth_write_state,
            depth_test_state,
            depth_ignore_state,
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            depth_texture: None,
            stale_texture_heals: 0,
            intermediate_textures_released: false,
            presented_frame: None,
            compare_rebuilds: Scene::compares_rebuilt_frames(),
            glyph_layer: None,
            reuse_glyph_layers,
            compact_glyphs,
            packed_glyph_pipeline,
            sparse_glyphs: std::env::var("GPUI_SPARSE_GLYPHS").as_deref() != Ok("0"),
            glyph_coverage: GlyphCoverage::default(),
            cull_damage: std::env::var("GPUI_DAMAGE_CULL").as_deref() == Ok("1"),
            damage_rects: Vec::new(),
            full_presents: 0,
            partial_presents: 0,
            attribution_skips: 0,
            attributing: false,
            gpu_attribution: GpuAttribution::from_env(),
            render_memory: RenderMemoryLedger::default(),
            gpu_stats_last_log: None,
            drawables_in_flight: Arc::new(AtomicU32::new(0)),
            drawables_in_flight_overstated: false,
            consecutive_deferred_presents: 0,
            #[cfg(any(test, feature = "headless-renderer"))]
            headless_render_target: None,
        })
    }

    pub fn layer(&self) -> Option<&CAMetalLayer> {
        self.layer.as_deref()
    }

    /// Null for a window that draws into surfaces of its own.
    #[deprecated(note = "use `backing_layer_ptr`, which every window has")]
    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut())
            .unwrap_or(ptr::null_mut())
    }

    /// The layer a window's view is backed by.
    pub fn backing_layer_ptr(&self) -> *mut CALayer {
        #[cfg(target_os = "macos")]
        if let Some(swapchain) = &self.swapchain {
            return Retained::as_ptr(swapchain.layer()).cast_mut();
        }
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut().cast())
            .unwrap_or(ptr::null_mut())
    }

    /// The size frames are drawn at, `None` for a renderer without a window.
    pub fn target_size(&self) -> Option<Size<DevicePixels>> {
        #[cfg(target_os = "macos")]
        if let Some(swapchain) = &self.swapchain {
            return Some(swapchain.size());
        }
        let size = self.layer.as_ref()?.drawableSize();
        Some(gpui::size(
            (size.width.ceil() as i32).into(),
            (size.height.ceil() as i32).into(),
        ))
    }

    /// Has to be called before the bounds or the scale of the window's layer
    /// change, so that no frame on its way to it lands in between.
    #[cfg(target_os = "macos")]
    pub fn layer_will_change(&mut self) {
        if let Some(swapchain) = &mut self.swapchain {
            swapchain.layer_will_change();
        }
    }

    fn set_layer_opaque(&mut self, opaque: bool) {
        if let Some(layer) = &self.layer {
            layer.setOpaque(opaque);
        }
        #[cfg(target_os = "macos")]
        if let Some(swapchain) = &mut self.swapchain {
            swapchain.set_opaque(opaque);
        }
    }

    /// How long after a present [`Self::trim_idle_surfaces`] has surfaces to
    /// give back, or `None` when the window holds only the one it shows.
    #[cfg(target_os = "macos")]
    pub fn idle_surface_trim_delay(&self) -> Option<Duration> {
        self.swapchain.as_ref()?.has_spares().then_some(crate::surface_swapchain::SURFACE_IDLE_AFTER)
    }

    /// Gives back the surfaces the window has not drawn into for a while. A
    /// quiet window keeps the one on screen.
    #[cfg(target_os = "macos")]
    pub fn trim_idle_surfaces(&mut self) {
        if let Some(swapchain) = &mut self.swapchain {
            swapchain.trim(Instant::now());
        }
        self.publish_depth_memory();
    }

    pub fn sprite_atlas(&self) -> &Rc<MetalAtlas> {
        &self.sprite_atlas
    }

    /// Reports the device selected for this renderer. Metal drivers ship with
    /// the OS, so the system version and build identify the driver release.
    pub fn gpu_specs(&self) -> gpui::GpuSpecs {
        gpui::GpuSpecs {
            is_software_emulated: false,
            device_name: self.device.name().to_string(),
            driver_name: "Metal".into(),
            driver_info: NSProcessInfo::processInfo()
                .operatingSystemVersionString()
                .to_string(),
        }
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.presents_with_transaction
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.setPresentsWithTransaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        self.drawable_size = size;
        self.presented_frame = None;
        self.glyph_layer = None;
        #[cfg(target_os = "macos")]
        if let Some(swapchain) = &mut self.swapchain {
            swapchain.set_size(size);
        }
        if let Some(layer) = &self.layer
            && !self.drawables_released
        {
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
        if let Err(error) = self.update_intermediate_textures(size) {
            log::error!("failed to resize intermediate textures: {error:#}");
        }
    }

    /// Shrinks the layer's drawables to a single pixel while the window is
    /// not visible. The layer keeps a pool of window-sized drawables (three at
    /// most, 29 MB each for a full-screen retina window) for as long as their
    /// size stands, whether or not anything presents; a new size retires the
    /// pool. What the window last showed stays as the layer's contents, so
    /// that one drawable remains and the window comes back showing it.
    /// Measured on a window hidden with Cmd-H and on one minimized to the
    /// Dock: two drawables went to one, and back to two once shown.
    /// [`Self::restore_drawables`] brings the size back before the next
    /// frame.
    pub fn release_drawables(&mut self) {
        self.presented_frame = None;
        self.glyph_layer = None;
        if let Some(acquirer) = &self.drawable_acquirer {
            acquirer.discard();
        }
        #[cfg(target_os = "macos")]
        if let Some(swapchain) = &mut self.swapchain {
            swapchain.release();
        }
        if let Some(layer) = &self.layer {
            self.drawables_released = true;
            layer.setDrawableSize(CGSize::new(1., 1.));
        }
    }

    /// Undoes [`Self::release_drawables`] at the size the window has now.
    pub fn restore_drawables(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(swapchain) = &mut self.swapchain {
            swapchain.restore();
        }
        if !self.drawables_released {
            return;
        }
        self.drawables_released = false;
        if let Some(layer) = &self.layer {
            let size = self.drawable_size;
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
    }

    /// Drops the depth texture and the backdrop blur scratch while the window
    /// is not visible; the next `render_frame` recreates them at the
    /// drawable's size.
    ///
    /// These are private, drawable-sized textures — tens of MB per window at
    /// retina full-screen — and unlike the layer's drawables, which the window
    /// server purges once a window stops painting, nothing reclaims them
    /// while the window sits minimized, on another Space, or behind another
    /// app. Rebuilding is a fraction of a millisecond, well inside a frame.
    ///
    /// The instance buffer pool is process-wide and shared with visible
    /// windows, so it is deliberately left alone.
    pub fn release_intermediate_textures(&mut self) {
        // A window the compositor is not showing may not keep what it last
        // showed, so the next present must not copy from it.
        self.presented_frame = None;
        self.glyph_layer = None;
        self.glyph_coverage = GlyphCoverage::default();
        self.intermediate_textures_released = true;
        self.depth_texture = None;
        self.backdrop_scratch = None;
        self.beneath_blur = None;
        self.publish_depth_memory();
    }

    fn update_intermediate_textures(&mut self, size: Size<DevicePixels>) -> Result<()> {
        // A resize while occluded (display change, restore geometry) must not
        // rebuild what release_intermediate_textures dropped; the first draw
        // after the window is visible again does that.
        if self.intermediate_textures_released {
            return Ok(());
        }
        // We are uncertain when this happens, but sometimes size can be 0 here. Most likely before
        // the layout pass on window creation. Zero-sized texture creation causes SIGABRT.
        // https://github.com/zed-industries/zed/issues/36229
        if size.width.0 <= 0 || size.height.0 <= 0 {
            self.depth_texture = None;
            return Ok(());
        }

        // A depth texture of this size is kept: the headless path calls this
        // per render, and a fresh allocation per frame is pure churn.
        let depth_matches = self
            .depth_texture
            .as_ref()
            .is_some_and(|texture| texture_matches(texture, size));
        if !depth_matches {
            self.depth_texture = None;
            // Everything but a backdrop blur draws inside one encoder, and a
            // pass resumed after a blur needs none of the depth written before
            // it (see `new_command_encoder_for_texture`), so the attachment can
            // be tile memory on Apple GPUs: no system memory at all.
            let descriptor = texture_descriptor(
                size.width.0 as usize,
                size.height.0 as usize,
                DEPTH_FORMAT,
                if self.is_apple_gpu {
                    MTLStorageMode::Memoryless
                } else {
                    MTLStorageMode::Private
                },
                MTLTextureUsage::RenderTarget,
            );
            self.depth_texture = Some(new_texture(&self.device, &descriptor, "depth texture")?);
        }
        Ok(())
    }

    /// Counts a drawn frame against the backdrop blur scratch and drops it
    /// once enough frames have gone by without a blur. In-flight command
    /// buffers hold their own references.
    fn retire_idle_backdrop_scratch(&mut self) {
        if self.backdrop_scratch.is_none() {
            return;
        }
        self.backdrop_idle_frames = self.backdrop_idle_frames.saturating_add(1);
        if self.backdrop_idle_frames > BACKDROP_SCRATCH_IDLE_FRAMES {
            self.backdrop_scratch = None;
            self.beneath_blur = None;
            self.backdrop_oversized_uses = 0;
        }
    }

    /// The scratch for a blur needing `width` × `height` texels: the one held
    /// when it is large enough, else a new one large enough for this blur and
    /// for everything the old one covered. One held long after the surfaces
    /// it was grown for have gone is replaced by one sized to the need.
    fn backdrop_scratch(
        &mut self,
        width: usize,
        height: usize,
    ) -> Result<(MetalTexture, MetalTexture)> {
        self.backdrop_idle_frames = 0;
        let needed = width * height;
        let reusable = match &self.backdrop_scratch {
            Some(scratch) if scratch.fits(width, height) => {
                if needed * BACKDROP_SCRATCH_OVERSIZE_FACTOR < scratch.texels() {
                    self.backdrop_oversized_uses = self.backdrop_oversized_uses.saturating_add(1);
                } else {
                    self.backdrop_oversized_uses = 0;
                }
                self.backdrop_oversized_uses <= BACKDROP_SCRATCH_SHRINK_AFTER_USES
            }
            _ => false,
        };
        if !reusable {
            let (mut grown_width, mut grown_height) = (width, height);
            if self.backdrop_oversized_uses <= BACKDROP_SCRATCH_SHRINK_AFTER_USES
                && let Some(scratch) = &self.backdrop_scratch
            {
                grown_width = grown_width.max(scratch.primary.width());
                grown_height = grown_height.max(scratch.primary.height());
            }
            let granule = |extent: usize| {
                extent.div_ceil(BACKDROP_SCRATCH_GRANULE) * BACKDROP_SCRATCH_GRANULE
            };
            let descriptor = texture_descriptor(
                granule(grown_width),
                granule(grown_height),
                BACKDROP_SCRATCH_FORMAT,
                MTLStorageMode::Private,
                MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget,
            );
            let primary = new_texture(&self.device, &descriptor, "backdrop blur scratch")?;
            let secondary = new_texture(&self.device, &descriptor, "backdrop blur scratch")?;
            self.backdrop_scratch = Some(BackdropScratch { primary, secondary });
            self.backdrop_oversized_uses = 0;
            self.publish_depth_memory();
        }
        let scratch = self
            .backdrop_scratch
            .as_ref()
            .context("missing backdrop blur scratch")?;
        Ok((scratch.primary.clone(), scratch.secondary.clone()))
    }

    /// Where on `texture` `blur` shows, if anywhere.
    fn backdrop_region(&self, blur: &BackdropBlur, texture: &TextureRef) -> Option<Bounds<DevicePixels>> {
        // Only what lies under the surface is sampled, and the gaussian clamps
        // at the region's edges. Sampling the surroundings too would carry
        // whatever borders the surface (a line of text, a lighter panel) in
        // across its edge as a pale band just inside the outline.
        let visible = blur.bounds.intersect(&blur.content_mask.bounds);
        let left = (visible.origin.x.0.floor() as i32).max(0);
        let top = (visible.origin.y.0.floor() as i32).max(0);
        let right = ((visible.origin.x.0 + visible.size.width.0).ceil() as i32).min(texture.width() as i32);
        let bottom = ((visible.origin.y.0 + visible.size.height.0).ceil() as i32).min(texture.height() as i32);
        (right > left && bottom > top && self.backdrop_blurs_pipeline_state.is_some()).then(|| Bounds {
            origin: point(DevicePixels(left), DevicePixels(top)),
            size: size(DevicePixels(right - left), DevicePixels(bottom - top)),
        })
    }

    /// Blurs what `texture` holds in `region` into the scratch, in a downsample,
    /// a horizontal and a vertical pass, for [`Self::composite_backdrop_blur`].
    fn blur_backdrop(
        &mut self,
        blur: &BackdropBlur,
        region: Bounds<DevicePixels>,
        command_buffer: &CommandBufferRef,
        texture: &TextureRef,
    ) -> Result<BlurredBackdrop> {
        let sigma = blur.blur_radius.0.max(0.5);
        let (width, height) = (region.size.width.0 as usize, region.size.height.0 as usize);
        #[cfg(test)]
        let downsample = self
            .backdrop_downsample_override
            .unwrap_or_else(|| backdrop_downsample(sigma, width.min(height)));
        #[cfg(not(test))]
        let downsample = backdrop_downsample(sigma, width.min(height));
        // A block per `downsample` pixels, plus a pad of edge pixels each side.
        let scratch_width = width.div_ceil(downsample as usize) + 2;
        let scratch_height = height.div_ceil(downsample as usize) + 2;
        let (primary, secondary) = self.backdrop_scratch(scratch_width, scratch_height)?;
        let taps = gaussian_taps(sigma / downsample as f32);
        let pass = BackdropBlurPass {
            source_origin: window_origin(&region),
            source_size: point(width as f32, height as f32),
            scratch_size: point(scratch_width as f32, scratch_height as f32),
            downsample: downsample as f32,
            taps: taps.len() as u32 - 1,
        };

        for (pipeline_state, source, target) in [
            (
                &self.backdrop_blur_downsample_pipeline_state,
                texture,
                &*primary,
            ),
            (
                &self.backdrop_blur_horizontal_pipeline_state,
                &*primary,
                &*secondary,
            ),
            (
                &self.backdrop_blur_vertical_pipeline_state,
                &*secondary,
                &*primary,
            ),
        ] {
            let descriptor = MTLRenderPassDescriptor::new();
            // SAFETY: Index zero is within the render pass's color attachment array.
            let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
            attachment.setTexture(Some(target));
            attachment.setLoadAction(MTLLoadAction::DontCare);
            attachment.setStoreAction(MTLStoreAction::Store);
            let encoder = command_buffer
                .renderCommandEncoderWithDescriptor(&descriptor)
                .context("creating backdrop blur render command encoder")?;
            encoder.setViewport(MTLViewport {
                originX: 0.,
                originY: 0.,
                width: scratch_width as f64,
                height: scratch_height as f64,
                znear: 0.,
                zfar: 1.,
            });
            encoder.setRenderPipelineState(pipeline_state);
            set_fragment_value(&encoder, BackdropBlurPassInputIndex::Pass as usize, &pass);
            set_fragment_slice(
                &encoder,
                BackdropBlurPassInputIndex::Taps as usize,
                taps.as_slice(),
            );
            set_fragment_texture(&encoder, BackdropBlurPassInputIndex::Source as usize, source);
            draw_unit_instances(&encoder, 0..1);
            encoder.endEncoding();
        }
        Ok(BlurredBackdrop { pass, texture: primary })
    }

    /// Draws `backdrop` inside the rounded rect of `blur`, at `depth`.
    fn composite_backdrop_blur(
        &self,
        blur: &BackdropBlur,
        backdrop: &BlurredBackdrop,
        command_encoder: &RenderEncoderRef,
        writer: &mut InstanceBufferWriter,
        viewport_size: Size<DevicePixels>,
        depth: f64,
    ) -> Result<()> {
        let composite = self.backdrop_blurs_pipeline_state.as_ref().context("missing backdrop blur pipeline")?;
        let BlurredBackdrop { pass, texture: primary } = backdrop;
        command_encoder.setDepthStencilState(Some(&self.depth_test_state));
        set_viewport(command_encoder, viewport_size, depth, depth);
        let blurs = writer.write(slice::from_ref(blur))?;
        command_encoder.setRenderPipelineState(composite);
        set_vertex_buffer(
            command_encoder,
            BackdropBlurInputIndex::Blurs as usize,
            &blurs.buffer,
            blurs.offset,
        );
        set_vertex_value(
            command_encoder,
            BackdropBlurInputIndex::ViewportSize as usize,
            &viewport_size,
        );
        set_fragment_buffer(
            command_encoder,
            BackdropBlurInputIndex::Blurs as usize,
            &blurs.buffer,
            blurs.offset,
        );
        set_fragment_value(
            command_encoder,
            BackdropBlurInputIndex::Pass as usize,
            pass,
        );
        set_fragment_texture(
            command_encoder,
            BackdropBlurInputIndex::Blurred as usize,
            primary,
        );
        draw_unit_instances(command_encoder, 0..1);
        Ok(())
    }

    /// Keeps what is drawn next out of `gaps`, whose colour stays as it is.
    /// Leaves the viewport, the scissor and the depth state for the caller.
    fn seal(
        &self,
        command_encoder: &RenderEncoderRef,
        gaps: &[Bounds<DevicePixels>],
        viewport_size: Size<DevicePixels>,
    ) {
        command_encoder.setDepthStencilState(Some(&self.depth_write_state));
        set_fragment_value(command_encoder, 0, &[0f32; 4]);
        draw_rects(command_encoder, &self.seal_undamaged_pipeline, gaps, viewport_size);
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.opaque = !transparent;
        self.presented_frame = None;
        self.glyph_layer = None;
        // The clear color under every kept frame changes with it.
        #[cfg(target_os = "macos")]
        if let Some(swapchain) = &mut self.swapchain {
            swapchain.forget_frames();
        }
        self.set_layer_opaque(self.opaque && !self.shows_native_views);
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    #[cfg(test)]
    fn can_draw(&self) -> bool {
        self.unfinished_submissions.load(Ordering::Relaxed) < MAX_UNFINISHED_SUBMISSIONS
    }

    pub fn draw(&mut self, scene: &Scene) -> PresentReport {
        // `nextDrawable` hands back an autoreleased drawable, and the command
        // buffer and pass descriptors are autoreleased too. Without a pool of
        // its own the frame's drawable stays retained until the main run
        // loop's pool drains, which a main thread busy for several frames in
        // a row puts off; Core Animation cannot reuse a drawable that is still
        // retained, so the layer's three-drawable pool empties faster and the
        // next `nextDrawable` waits. `presentDrawable` retains the drawable
        // for as long as the command buffer needs it, and `render_frame`
        // returns an owned command buffer, so nothing used after the pool
        // outlives it.
        objc2::rc::autoreleasepool(|_| self.draw_in_pool(scene))
    }

    /// Presents `scene` to the layer and reports where the time went:
    /// `acquire` is `nextDrawable`, `encode` is `render_frame`, and `commit`
    /// is the hand-off to the GPU and compositor, including the
    /// in-transaction path's wait for the command buffer to be scheduled.
    /// They are split because a slow present has different causes in each:
    /// a compositor holding the layer's drawables, main-thread CPU (or page
    /// faults) while encoding, or a GPU backlog.
    fn draw_in_pool(&mut self, scene: &Scene) -> PresentReport {
        // Taken before anything can defer or drop this present: the window
        // advanced the scene's time animations for it, so a later present
        // cannot tell what changed since the frame on screen from the
        // scene's latest advance alone (a transition may have landed in
        // between). It goes back only once this present is encoded.
        #[cfg(target_os = "macos")]
        if self.swapchain.is_some() {
            return self.draw_to_surface(scene);
        }
        let presented_frame = self.presented_frame.take();
        let mut breakdown = PresentBreakdown {
            layers: 1,
            ..PresentBreakdown::default()
        };
        let dropped = |breakdown| PresentReport {
            outcome: PresentOutcome::Dropped,
            breakdown,
        };
        let Some(layer) = self.layer.clone() else {
            log::error!("draw() called on headless renderer - use render_scene_to_image() instead");
            return dropped(PresentBreakdown::default());
        };
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            self.set_layer_opaque(self.opaque && !shows_native_views);
        }
        // A frame drawn while the drawables are shrunk would present a single
        // pixel over what the window shows when it comes back; it stays owed
        // and is drawn once the size is restored.
        if self.drawables_released {
            return PresentReport {
                outcome: PresentOutcome::Deferred,
                breakdown,
            };
        }
        let layer_size = layer.drawableSize();
        let viewport_size: Size<DevicePixels> = size(
            (layer_size.width.ceil() as i32).into(),
            (layer_size.height.ceil() as i32).into(),
        );
        // An empty layer has no drawable to give, and waiting for one would
        // retry every refresh for nothing. Resizing it to a real size redraws
        // the window anyway, so the frame is not owed.
        if viewport_size.width.0 <= 0 || viewport_size.height.0 <= 0 {
            // A dropped frame ends any run of deferrals, as it does when the
            // run is cut off, so the next missing drawable starts a new run.
            self.consecutive_deferred_presents = 0;
            return dropped(breakdown);
        }
        let Some(submission) = InFlightSubmission::try_acquire(&self.unfinished_submissions) else {
            return PresentReport {
                outcome: self.deferred_present_outcome(true),
                breakdown,
            };
        };
        let (drawables_in_flight, drawables_in_flight_clamped) =
            self.read_drawables_in_flight(&layer);
        breakdown.drawables_in_flight = drawables_in_flight;
        breakdown.drawables_in_flight_clamped = drawables_in_flight_clamped;
        let acquire_start = Instant::now();
        let drawable = self.acquire_drawable(
            viewport_size,
            drawables_in_flight > 0 || drawables_in_flight_clamped,
            acquire_start + self.drawable_wait,
        );
        breakdown.acquire = acquire_start.elapsed();
        let drawable = match drawable {
            Acquired::Ready(drawable) => drawable,
            // Not counted against MAX_CONSECUTIVE_DEFERRED_PRESENTS: that cut-off
            // is for a layer that answers with no drawable at all, while this
            // one's request is still out and its drawable comes back once the
            // compositor lets one go. Dropping the frame instead would leave the
            // window on a stale frame until something invalidates it, and a
            // retry costs no wait; an occluded window stops its frame source.
            Acquired::Pending => {
                let (_, deferred) = self.awaiting_drawable.get_or_insert((acquire_start, 0));
                *deferred += 1;
                return PresentReport {
                    outcome: PresentOutcome::Deferred,
                    breakdown,
                };
            }
        };
        if let Some((since, deferred)) = self.awaiting_drawable.take() {
            log::info!(
                "drawable came back after {:?} and {deferred} deferred presents \
                 ({} in flight now)",
                since.elapsed(),
                breakdown.drawables_in_flight
            );
        }
        let Some(drawable) = drawable else {
            let outcome = self.missing_drawable_outcome(layer.allowsNextDrawableTimeout());
            match outcome {
                PresentOutcome::Deferred if self.consecutive_deferred_presents == 1 => {
                    log::warn!(
                        "no drawable available (drawable size {viewport_size:?}, \
                         {} in flight); deferring the present",
                        breakdown.drawables_in_flight
                    );
                }
                PresentOutcome::Dropped => {
                    log::error!(
                        "no drawable available (drawable size {viewport_size:?}, \
                         {} in flight); dropping the frame",
                        breakdown.drawables_in_flight
                    );
                }
                _ => {}
            }
            return PresentReport { outcome, breakdown };
        };
        if self.consecutive_deferred_presents > 0 {
            log::info!(
                "drawable available again after {} deferred presents",
                self.consecutive_deferred_presents
            );
            self.consecutive_deferred_presents = 0;
        }

        let encode_start = Instant::now();
        let texture = drawable.texture();
        let reuse_generation = self.compare_rebuilds.then(|| self.sprite_atlas.reuse_generation());
        let previous_frame =
            self.previous_frame_to_copy(presented_frame, scene, &texture, viewport_size);
        let undamaged = previous_frame.as_deref().map(Undamaged::CopiedFrom);
        if let Some(trace) = &scene.present_trace {
            let (mono, images) = self.sprite_atlas.allocated_bytes();
            trace.record(format_args!("atlas_mono_bytes={mono} atlas_image_bytes={images}"));
            let area = i64::from(viewport_size.width.0) * i64::from(viewport_size.height.0);
            let partial = previous_frame.is_some();
            let pixels = if partial {
                self.damage_rects.iter().map(|rect| i64::from(rect.size.width.0) * i64::from(rect.size.height.0)).sum()
            } else { area };
            trace.record(format_args!("metal partial={partial} rects={} damage={pixels} copied={} surfaces={}",
                if partial { self.damage_rects.len() } else { 1 }, area - pixels, scene.surfaces.len()));
        }
        let command_buffer = self.render_frame(
            scene,
            &texture,
            viewport_size,
            Some(submission),
            undamaged,
        );
        breakdown.encode = encode_start.elapsed();
        let command_buffer = match command_buffer {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return dropped(breakdown);
            }
        };
        self.presented_frame = Some(PresentedFrame {
            reuse_generation,
            texture,
            content_id: scene.content_id(),
            advanced_at: scene.last_advanced_at(),
            viewport_size,
        });

        let commit_start = Instant::now();
        self.note_drawable_in_flight(&drawable);
        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.waitUntilScheduled();
            drawable.present();
        } else {
            command_buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
            command_buffer.commit();
        }
        breakdown.commit = commit_start.elapsed();
        self.maybe_log_gpu_stats();
        self.maybe_attribute_gpu_time(scene, viewport_size);
        PresentReport {
            outcome: PresentOutcome::Presented,
            breakdown,
        }
    }

    /// [`Self::draw_in_pool`] into a surface that kept an earlier frame. What
    /// changed since that frame is drawn again in place; a frame that changes
    /// nothing puts no work on the GPU at all.
    ///
    /// `acquire` is finding a surface the window server is done with, and
    /// `commit` handing the frame to the GPU and to the thread that shows it.
    /// It includes showing it, and the wait for the command buffer to be
    /// scheduled, for a frame that has to land with the main thread's changes.
    #[cfg(target_os = "macos")]
    fn draw_to_surface(&mut self, scene: &Scene) -> PresentReport {
        let mut breakdown = PresentBreakdown {
            layers: 1,
            ..PresentBreakdown::default()
        };
        let report = |outcome, breakdown| PresentReport { outcome, breakdown };
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            self.set_layer_opaque(self.opaque && !shows_native_views);
        }
        let device = self.device.clone();
        let required = self.presents_with_transaction;
        let failed = self.surfaces_damaged.swap(false, Ordering::Acquire);
        let Some(swapchain) = &mut self.swapchain else {
            return report(PresentOutcome::Dropped, breakdown);
        };
        if failed {
            swapchain.forget_frames();
        }
        if swapchain.is_released() {
            return report(PresentOutcome::Deferred, breakdown);
        }
        let viewport_size = swapchain.size();
        if viewport_size.width.0 <= 0 || viewport_size.height.0 <= 0 {
            self.consecutive_deferred_presents = 0;
            return report(PresentOutcome::Dropped, breakdown);
        }
        let Some(submission) = InFlightSubmission::try_acquire(&self.unfinished_submissions) else {
            return report(self.deferred_present_outcome(true), breakdown);
        };
        let acquire_start = Instant::now();
        breakdown.drawables_in_flight = swapchain.waiting().min(u8::MAX as usize) as u8;
        let acquired = swapchain.acquire(&device, required);
        breakdown.acquire = acquire_start.elapsed();
        let surface = match acquired {
            Ok(Some(surface)) => surface,
            // The window server still reads every surface. One comes back
            // with a later refresh, however long that takes for a window it
            // is not showing, and a retry costs no wait.
            Ok(None) => return report(PresentOutcome::Deferred, breakdown),
            Err(error) => {
                log::error!("no surface to draw a {viewport_size:?} frame into: {error:#}");
                return report(self.deferred_present_outcome(true), breakdown);
            }
        };
        self.consecutive_deferred_presents = 0;

        let encode_start = Instant::now();
        let reuse_generation = self.compare_rebuilds.then(|| self.sprite_atlas.reuse_generation());
        let undamaged = self
            .damage_since(surface.held, scene, viewport_size)
            .then_some(Undamaged::Kept);
        if let Some(trace) = &scene.present_trace {
            let area = i64::from(viewport_size.width.0) * i64::from(viewport_size.height.0);
            let partial = undamaged.is_some();
            let pixels = if partial {
                self.damage_rects.iter().map(|rect| i64::from(rect.size.width.0) * i64::from(rect.size.height.0)).sum()
            } else { area };
            trace.record(format_args!("metal partial={partial} rects={} damage={pixels} copied=0 surfaces={}",
                if partial { self.damage_rects.len() } else { 1 }, scene.surfaces.len()));
        }
        let command_buffer = if undamaged.is_some() && self.damage_rects.is_empty() {
            drop(submission);
            self.partial_presents = self.partial_presents.saturating_add(1);
            // The frame counts for the atlas and the blur scratch like one that
            // is drawn.
            self.sprite_atlas.on_frame_drawn(scene);
            self.retire_idle_backdrop_scratch();
            None
        } else {
            match self.render_frame(scene, &surface.texture, viewport_size, Some(submission), undamaged) {
                Ok(command_buffer) => Some(command_buffer),
                Err(error) => {
                    log::error!("failed to render: {error:#}");
                    return report(PresentOutcome::Dropped, breakdown);
                }
            }
        };
        breakdown.encode = encode_start.elapsed();

        let commit_start = Instant::now();
        if let Some(command_buffer) = &command_buffer {
            let surfaces_damaged = self.surfaces_damaged.clone();
            let block = RcBlock::new(move |buffer: NonNull<CommandBufferRef>| {
                // SAFETY: Metal holds the completed buffer for this callback.
                if unsafe { buffer.as_ref() }.status() == MTLCommandBufferStatus::Error {
                    surfaces_damaged.store(true, Ordering::Release);
                }
            });
            // SAFETY: Metal copies the live block, whose capture is an atomic flag shared by `Arc`.
            unsafe { command_buffer.addCompletedHandler(RcBlock::as_ptr(&block)) };
            command_buffer.commit();
        }
        if let Some(swapchain) = &mut self.swapchain {
            let held = HeldFrame {
                reuse_generation,
                content_id: scene.content_id(),
                advanced_at: scene.last_advanced_at(),
            };
            // Native views are moved on the main thread after this returns, so
            // the frame around them stays on it too.
            let lands_with_main = required || shows_native_views;
            swapchain.present(surface, held, scene.lifted_quads(), command_buffer, lands_with_main,
                scene.present_trace.clone(), Instant::now());
        }
        breakdown.commit = commit_start.elapsed();
        self.maybe_log_gpu_stats();
        self.maybe_attribute_gpu_time(scene, viewport_size);
        report(PresentOutcome::Presented, breakdown)
    }

    /// Whether presents show [`Scene::lifted_quads`]. A layer whose drawables
    /// this renderer does not own cannot show them with the frame they belong to.
    #[cfg(target_os = "macos")]
    pub fn shows_lifted_quads(&self) -> bool {
        self.swapchain.as_ref().is_some_and(SurfaceSwapchain::shows_lifted_quads)
    }

    /// Whether what `scene` changed since `held` was drawn is known;
    /// `damage_rects` then holds it. A surface can hold a frame several
    /// presents old, and the scene measures from the time that one showed.
    #[cfg(target_os = "macos")]
    fn damage_since(
        &mut self,
        held: Option<HeldFrame>,
        scene: &Scene,
        viewport_size: Size<DevicePixels>,
    ) -> bool {
        let Some(held) = held else { return false };
        // A surface's pixel buffer can change without the scene changing.
        !partial_presents_disabled()
            && scene.surfaces.is_empty()
            && if held.content_id == scene.content_id() {
                scene.time_animation_damage(viewport_size, held.advanced_at, &mut self.damage_rects)
            } else {
                held.reuse_generation.is_some_and(|version| version == self.sprite_atlas.reuse_generation())
                    && scene.rebuilt_damage(held.content_id, held.advanced_at, viewport_size, &mut self.damage_rects)
            }
    }

    /// `presented`'s drawable, when `scene` is what it shows with only its
    /// time animations advanced once since; `damage_rects` then holds what
    /// changed, and the present copies the rest from it instead of drawing
    /// the whole window again for a shimmer or a spinner.
    ///
    /// Only the drawable last presented is taken: it is the one on screen or
    /// queued for it, so the compositor holds it and nothing writes to it.
    /// Earlier ones are back in the layer's pool for `nextDrawable` to hand
    /// out.
    fn previous_frame_to_copy(
        &mut self,
        presented: Option<PresentedFrame>,
        scene: &Scene,
        texture: &TextureRef,
        viewport_size: Size<DevicePixels>,
    ) -> Option<MetalTexture> {
        let presented = presented?;
        let disabled = partial_presents_disabled();
        // A drawable handed back again was released by the compositor, and a
        // copy onto itself is undefined.
        let usable = !disabled
            && presented.viewport_size == viewport_size
            && !ptr::eq(&*presented.texture, texture)
            // A surface's pixel buffer can change without the scene changing.
            && scene.surfaces.is_empty()
            && if presented.content_id == scene.content_id() {
                scene.time_animation_damage(viewport_size, presented.advanced_at, &mut self.damage_rects)
            } else {
                presented.reuse_generation.is_some_and(|version| version == self.sprite_atlas.reuse_generation())
                    && scene.rebuilt_damage(presented.content_id, presented.advanced_at, viewport_size, &mut self.damage_rects)
            };
        usable.then_some(presented.texture)
    }

    /// While `FINCODE_GPU_ATTRIBUTION=1`, every [`ATTRIBUTION_PRESENT_STRIDE`]th
    /// present draws its scene again into an offscreen target, once whole,
    /// once with nothing but the clear, and once without each primitive kind,
    /// timing each on the GPU. Every [`ATTRIBUTION_ROUNDS`] rounds it logs the
    /// medians: what a kind saves when left out is what it costs in this
    /// window's real scene, overdraw and early depth rejection included,
    /// which a Metal trace of the window cannot split out of one pass.
    fn maybe_attribute_gpu_time(&mut self, scene: &Scene, viewport_size: Size<DevicePixels>) {
        let Some(attribution) = self.gpu_attribution.as_mut() else {
            return;
        };
        attribution.presents_since_round += 1;
        if attribution.presents_since_round < ATTRIBUTION_PRESENT_STRIDE {
            return;
        }
        attribution.presents_since_round = 0;
        let target = match &attribution.target {
            Some(target) if texture_matches(target, viewport_size) => target.clone(),
            _ => {
                let descriptor = texture_descriptor(
                    viewport_size.width.0 as usize,
                    viewport_size.height.0 as usize,
                    MTLPixelFormat::BGRA8Unorm,
                    MTLStorageMode::Private,
                    MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
                );
                let target = match new_texture(&self.device, &descriptor, "attribution target") {
                    Ok(target) => target,
                    Err(error) => {
                        log::warn!("[gpu-attribution] {error:#}");
                        return;
                    }
                };
                attribution.target = Some(target.clone());
                // Rounds still in flight at the old size are left out.
                attribution.first_round_at_size = attribution.next_round;
                attribution.rounds = 0;
                target
            }
        };
        attribution.rounds += 1;
        let log_now = attribution.rounds >= ATTRIBUTION_ROUNDS;
        let round = attribution.next_round;
        attribution.next_round += 1;
        let samples = attribution.samples.clone();
        let mut variants = [0; 2 + ATTRIBUTED_KINDS.len()];
        variants[1] = ATTRIBUTED_ALL;
        for (variant, (bit, _)) in variants[2..].iter_mut().zip(ATTRIBUTED_KINDS) {
            *variant = bit;
        }
        // The GPU clocks up through a round, so no variant always goes first.
        let count = variants.len();
        variants.rotate_left(round as usize % count);
        // Every render is encoded before any is committed, so the GPU runs
        // them back to back: each one's cost is then how much later it ends
        // than the one before, beginning with an empty fence. Their own
        // start-to-end spans overlap their neighbours' and overstate it.
        self.attributing = true;
        let mut renders = Vec::with_capacity(variants.len());
        for skips in variants {
            self.attribution_skips = skips;
            match self.render_frame(scene, &target, viewport_size, None, None) {
                Ok(command_buffer) => renders.push((skips, command_buffer)),
                Err(error) => {
                    log::warn!("[gpu-attribution] render failed: {error:#}");
                    break;
                }
            }
        }
        self.attribution_skips = 0;
        self.attributing = false;
        let Some(fence) = self.command_queue.commandBuffer() else {
            log::warn!("[gpu-attribution] could not create a fence command buffer");
            return;
        };
        for (slot, (skips, command_buffer)) in std::iter::once((ATTRIBUTION_FENCE, &fence))
            .chain(renders.iter().map(|(skips, buffer)| (*skips, buffer)))
            .enumerate()
        {
            let samples = samples.clone();
            let block = RcBlock::new(move |buffer: NonNull<CommandBufferRef>| {
                // SAFETY: Metal passes the completed command buffer, live for the handler's call.
                let end = unsafe { buffer.as_ref() }.GPUEndTime();
                samples.lock().push(AttributionSample {
                    round,
                    slot,
                    skips,
                    end,
                });
            });
            // SAFETY: Metal copies the live block and invokes it once after this command buffer completes.
            unsafe {
                command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
            }
            command_buffer.commit();
        }
        if log_now && let Some(attribution) = self.gpu_attribution.as_mut() {
            attribution.rounds = 0;
            let first_round = attribution.first_round_at_size;
            let complete = take_complete_rounds(
                &mut attribution.samples.lock(),
                ATTRIBUTION_SLOTS,
                first_round,
                round,
            );
            if let Some(line) = gpu_attribution_line(&complete, scene, viewport_size) {
                log::info!("{line}");
            }
        }
    }

    /// The layer's next drawable, waited for until `deadline` by the present
    /// that asks for it. A present retried while an earlier one's request is
    /// still out does not wait again: it takes the drawable if it has come
    /// back and otherwise defers at once, so a compositor that holds the
    /// drawables for seconds costs the main thread one wait, not one per
    /// display refresh. Inside a transaction (a live resize) the present
    /// waits for as long as it takes, as `nextDrawable` itself would, since a
    /// deferred retry would land outside the transaction and show the window
    /// stretched.
    ///
    /// A drawable that came back at a size the layer no longer has (the
    /// window was resized while a present was deferred) is released and asked
    /// for again once.
    ///
    /// A present the layer cannot make wait asks on the presenting thread
    /// instead, unless an earlier request is still out. `may_wait` is false
    /// only while no drawable the layer presented is still waiting to be
    /// displayed and that count is known to be exact: the compositor then
    /// holds at most the drawable on screen, so the layer has one to give at
    /// once. Every present hang of a second or more in the field was made
    /// with a drawable in flight or with the count overstated. Handing the
    /// request to the acquire thread and sleeping until it answers costs a
    /// steady window about 100 µs of main-thread time and 70 µs of CPU per
    /// present, and asking for the next frame's drawable ahead of time
    /// instead would hold one while the compositor still holds the other two,
    /// making the layer allocate its third.
    fn acquire_drawable(
        &mut self,
        viewport_size: Size<DevicePixels>,
        may_wait: bool,
        deadline: Instant,
    ) -> Acquired {
        let synchronous = self
            .drawable_acquirer
            .as_ref()
            .is_none_or(|acquirer| !may_wait && acquirer.is_idle());
        if synchronous {
            return Acquired::Ready(self.layer.as_ref().and_then(|layer| layer.nextDrawable()));
        }
        let mut retried = false;
        loop {
            let asked = self.request_drawable();
            self.wait_for_drawable(asked, deadline);
            let Some(acquirer) = &self.drawable_acquirer else {
                return Acquired::Ready(None);
            };
            match acquirer.take() {
                Acquired::Ready(Some(drawable))
                    if !retried && !drawable_matches(&drawable, viewport_size) =>
                {
                    retried = true;
                }
                acquired => return acquired,
            }
        }
    }

    /// Overlap acquisition with the next display interval only while the
    /// window has requested another frame. An idle window returns its slot.
    pub fn prepare_next_frame(&mut self, requested: bool) {
        if !requested {
            if let Some(acquirer) = &self.drawable_acquirer {
                acquirer.discard();
            }
        } else if !self.presents_with_transaction
            && self.unfinished_submissions.load(Ordering::Relaxed) < MAX_UNFINISHED_SUBMISSIONS
        {
            self.request_drawable();
        }
    }

    /// Asks for the layer's next drawable when a present would ask for one
    /// (see the early returns in `draw_in_pool`). `Some(true)` when this made
    /// a new request, `Some(false)` when one was already out or its drawable
    /// is waiting, `None` when nothing was asked for.
    ///
    /// A drawable that came back at a size the layer no longer has is
    /// released first, so a new one at the current size is asked for.
    fn request_drawable(&mut self) -> Option<bool> {
        let viewport_size = self.layer_viewport_size()?;
        if self.drawables_released {
            return None;
        }
        let acquirer = self.drawable_acquirer.as_mut()?;
        acquirer.release_ready_unless(|drawable| drawable_matches(drawable, viewport_size));
        Some(acquirer.request())
    }

    /// The layer's drawable size as a present draws at it, `None` without a
    /// layer or while that size is empty.
    fn layer_viewport_size(&self) -> Option<Size<DevicePixels>> {
        let size = self.layer.as_ref()?.drawableSize();
        let size: Size<DevicePixels> = gpui::size(
            (size.width.ceil() as i32).into(),
            (size.height.ceil() as i32).into(),
        );
        (size.width.0 > 0 && size.height.0 > 0).then_some(size)
    }

    /// Whether the drawable [`Self::request_drawable`] asked for is ready,
    /// waiting for it as [`Self::acquire_drawable`] describes.
    fn wait_for_drawable(&mut self, asked: Option<bool>, deadline: Instant) -> bool {
        let (Some(asked), Some(acquirer)) = (asked, self.drawable_acquirer.as_mut()) else {
            return true;
        };
        if self.presents_with_transaction {
            // A request discarded while it was out (the window was hidden)
            // ends without a drawable; inside a transaction the present asks
            // again rather than defer.
            while !acquirer.wait(None) {
                acquirer.request();
            }
            return true;
        }
        acquirer.wait(Some(if asked { deadline } else { Instant::now() }))
    }

    /// What a present that got no drawable reports. The frame stays owed
    /// (`Deferred`) only while a nil drawable can mean the pool was merely
    /// empty: with `allowsNextDrawableTimeout` off, `nextDrawable` waits for
    /// a drawable instead, so a nil there is a fault (a lost device, a layer
    /// with no usable configuration) that would be retried every display
    /// refresh for as long as it lasts. A run of deferrals is also cut off
    /// after [`MAX_CONSECUTIVE_DEFERRED_PRESENTS`], so a pool that never
    /// refills costs one dropped frame per invalidation rather than a
    /// present attempt per refresh.
    fn missing_drawable_outcome(&mut self, layer_allows_timeout: bool) -> PresentOutcome {
        self.deferred_present_outcome(layer_allows_timeout)
    }

    fn deferred_present_outcome(&mut self, can_retry: bool) -> PresentOutcome {
        if can_retry && self.consecutive_deferred_presents < MAX_CONSECUTIVE_DEFERRED_PRESENTS {
            self.consecutive_deferred_presents += 1;
            PresentOutcome::Deferred
        } else {
            self.consecutive_deferred_presents = 0;
            PresentOutcome::Dropped
        }
    }

    /// How many drawables are in flight, for a present's report, and whether
    /// the count is known to overstate them. More than the layer's maximum
    /// drawable count can only mean presented handlers that never ran (a
    /// command buffer that failed after commit, say); the count is lowered to
    /// the maximum, which still bounds the drawables really in flight from
    /// above, so lost handlers cannot keep it climbing. That removes only the
    /// excess, so the bias below the maximum stays, and so does the flag,
    /// until [`Self::forget_drawables_in_flight`].
    fn read_drawables_in_flight(&mut self, layer: &CAMetalLayer) -> (u8, bool) {
        let maximum = layer.maximumDrawableCount().min(u8::MAX as usize) as u32;
        let count = self
            .drawables_in_flight
            .fetch_min(maximum, Ordering::Relaxed);
        self.drawables_in_flight_overstated |= count > maximum;
        (count.min(maximum) as u8, self.drawables_in_flight_overstated)
    }

    /// Starts the in-flight count afresh, for a window that has just been
    /// hidden, so a count left raised by a presented handler that never ran
    /// does not read as a held pool for the rest of the window's life.
    /// Handlers of drawables presented before this still decrement the count
    /// they were registered with, not the new one; drawables the compositor
    /// holds from before the window was hidden therefore go uncounted once it
    /// is visible again, until it has presented past them.
    pub fn forget_drawables_in_flight(&mut self) {
        self.presented_frame = None;
        self.glyph_layer = None;
        self.drawables_in_flight = Arc::new(AtomicU32::new(0));
        self.drawables_in_flight_overstated = false;
    }

    /// Counts `drawable` as in flight until Core Animation displays or
    /// discards it; the presented handler runs in both cases. Must be called
    /// before the drawable is presented, which is when handlers are fixed.
    fn note_drawable_in_flight(&self, drawable: &ProtocolObject<dyn CAMetalDrawable>) {
        let drawables_in_flight = self.drawables_in_flight.clone();
        drawables_in_flight.fetch_add(1, Ordering::Relaxed);
        let block = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLDrawable>>| {
            drawables_in_flight
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                    count.checked_sub(1)
                })
                .ok();
        });
        // SAFETY: Core Animation copies the live block and invokes it once the drawable is
        // displayed or discarded; its captures are an atomic counter shared by `Arc`.
        unsafe {
            drawable.addPresentedHandler(RcBlock::as_ptr(&block));
        }
    }

    fn gpu_stats_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED
            .get_or_init(|| std::env::var("FINCODE_GPU_STATS").is_ok_and(|value| value == "1"))
    }

    /// Logs where the renderer's device memory sits, at most every ten
    /// seconds, while `FINCODE_GPU_STATS=1`.
    ///
    /// `currentAllocatedSize` is the device's own accounting of live
    /// allocations; the per-category numbers say which of atlas growth, the
    /// instance pool, the depth/path intermediates or the backdrop blur
    /// scratch is responsible when it climbs. Note the OS additionally charges driver-side arenas to the
    /// process ("owned graphics" in footprint output) that no number here
    /// includes.
    fn maybe_log_gpu_stats(&mut self) {
        if !Self::gpu_stats_enabled() {
            return;
        }
        let now = Instant::now();
        if self
            .gpu_stats_last_log
            .is_some_and(|last| now.duration_since(last) < Duration::from_secs(10))
        {
            return;
        }
        self.gpu_stats_last_log = Some(now);
        let (monochrome_bytes, polychrome_bytes) = self.sprite_atlas.allocated_bytes();
        let (pool_buffers, pool_buffer_size) = {
            let pool = self.instance_buffer_pool.lock();
            (pool.buffers.len(), pool.buffer_size)
        };
        let allocated = |texture: &Option<MetalTexture>| {
            texture
                .as_ref()
                .map_or(0, |texture| texture.allocatedSize() as u64)
        };
        let depth_bytes = allocated(&self.depth_texture);
        let backdrop_bytes = self
            .backdrop_scratch
            .as_ref()
            .map_or(0, BackdropScratch::allocated_bytes)
            + self.beneath_blur.as_ref().map_or(0, |beneath| beneath.color.allocatedSize() as u64);
        const MB: u64 = 1024 * 1024;
        log::info!(
            "[gpu-stats] device_allocated={}MB atlas_monochrome={}MB atlas_polychrome={}MB \
             instance_pool={}x{}KB depth={}MB backdrop_scratch={}KB \
             presents_full={} presents_partial={} surfaces={}MB",
            self.device.currentAllocatedSize() as u64 / MB,
            monochrome_bytes / MB,
            polychrome_bytes / MB,
            pool_buffers,
            pool_buffer_size / 1024,
            depth_bytes / MB,
            backdrop_bytes / 1024,
            mem::take(&mut self.full_presents),
            mem::take(&mut self.partial_presents),
            self.surface_bytes() / MB,
        );
    }

    fn surface_bytes(&self) -> u64 {
        #[cfg(target_os = "macos")]
        if let Some(swapchain) = &self.swapchain {
            return swapchain.allocated_bytes();
        }
        0
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &TextureRef,
        viewport_size: Size<DevicePixels>,
        submission: Option<InFlightSubmission>,
        undamaged: Option<Undamaged<'_>>,
    ) -> Result<MetalCommandBuffer> {
        // A window that lives through display, backing-scale, or backing-view
        // changes can be left with renderer textures sized for a stale
        // drawable. A depth attachment whose size disagrees with the color
        // attachment is undefined behavior — with the depth prepass it shows
        // up as blended fills failing arbitrary depth tests (translucent
        // overlays losing their fill) persistently for that window, while
        // fresh windows render correctly. Heal by recreating the textures
        // whenever they disagree with the drawable, and log the stale size so
        // the event that bypassed `update_drawable_size` can be identified.
        let depth_texture_matches_viewport = self
            .depth_texture
            .as_ref()
            .is_some_and(|texture| texture_matches(texture, viewport_size));
        if self.intermediate_textures_released
            && viewport_size.width.0 > 0
            && viewport_size.height.0 > 0
        {
            self.intermediate_textures_released = false;
            self.update_intermediate_textures(viewport_size)?;
        } else if !depth_texture_matches_viewport
            && viewport_size.width.0 > 0
            && viewport_size.height.0 > 0
        {
            self.stale_texture_heals = self.stale_texture_heals.saturating_add(1);
            // In steady state this never fires: draw() reads the drawable
            // size that update_drawable_size set alongside the textures. A
            // recreated layer whose auto-derived drawable size tracks live
            // resizing can heal once per frame during a drag, so cap the log
            // rather than emit sixty lines a second.
            if self.stale_texture_heals == 1 || self.stale_texture_heals.is_multiple_of(100) {
                log::warn!(
                    "renderer textures were stale for a {}x{} drawable (depth texture {:?}, \
                     heal #{}) — recreating; a display or backing change likely bypassed \
                     update_drawable_size",
                    viewport_size.width.0,
                    viewport_size.height.0,
                    self.depth_texture
                        .as_ref()
                        .map(|texture| (texture.width(), texture.height())),
                    self.stale_texture_heals,
                );
            }
            self.update_intermediate_textures(viewport_size)?;
        }

        let mut surface_textures = Vec::new();
        let (command_buffer, writer) = if let Some(Undamaged::CopiedFrom(previous)) =
            undamaged.filter(|_| self.damage_rects.is_empty())
        {
            // A required presentation of unchanged content still needs a
            // drawable. The copy fills every pixel, including alpha.
            let buffer = self.command_queue.commandBuffer().context("creating copy command buffer")?;
            if let Some(pipeline) = &self.previous_frame_pipeline {
                let depth = self.depth_texture.as_deref().context("missing copy depth texture")?;
                let encoder = new_command_encoder_for_texture(
                    &buffer, texture, depth, false, viewport_size, Some(MTLClearColor {
                        red: 0., green: 0., blue: 0., alpha: 0.,
                    }),
                )?;
                draw_undamaged(&encoder, pipeline, previous, &[], viewport_size);
                encoder.endEncoding();
            } else {
                copy_undamaged(&buffer, previous, texture, &[], viewport_size)?;
            }
            if !self.attributing {
                self.partial_presents = self.partial_presents.saturating_add(1);
            }
            (buffer, None)
        } else {
            let repeated = if undamaged.is_some() && self.sparse_glyphs
                && !self.cull_damage && !self.compact_glyphs && !self.attributing
            {
                self.glyph_coverage.repeated(scene, &self.damage_rects)
            } else {
                if undamaged.is_none() && !self.attributing {
                    self.glyph_coverage = GlyphCoverage::default();
                }
                false
            };
            let coverage = repeated.then(|| self.glyph_coverage.take_selection(scene));
            // Reserve the dominant contiguous uploads before renting the first
            // buffer. Paths, packed effects and culled sprites have variable
            // sizes and can still spill through the writer's normal grow path.
            let mut minimum = mem::size_of_val(scene.quads.as_slice())
                + mem::size_of_val(scene.shadows.as_slice())
                + mem::size_of_val(scene.underlines.as_slice())
                + mem::size_of_val(scene.rounded_clips.as_slice());
            if undamaged.is_none() || !self.cull_damage {
                minimum += mem::size_of_val(scene.polychrome_sprites.as_slice())
                    + mem::size_of_val(scene.blended_quad_indices.as_slice())
                    + mem::size_of_val(scene.opaque_quad_indices.as_slice());
                if !self.compact_glyphs {
                    let glyphs = scene.monochrome_sprites.len();
                    let visible = coverage.as_ref().map_or(glyphs, |selection| selection.range(0..glyphs).len());
                    minimum += visible * mem::size_of::<gpui::MonochromeSprite>();
                }
            }
            let mut writer = InstanceBufferWriter::new(
                &self.device,
                &self.instance_buffer_pool,
                self.is_unified_memory,
                minimum,
            )?;
            let layer = if self.reuse_glyph_layers && undamaged.is_none() && !self.attributing {
                GlyphLayer::resolve(&mut self.glyph_layer, &self.device, scene)
            } else { None };
            let instances = upload_frame_instances(
                scene, &mut writer,
                undamaged.filter(|_| self.cull_damage).map(|_| self.damage_rects.as_slice()),
                layer, self.compact_glyphs, coverage,
            ).with_context(|| {
                format!(
                    "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.surfaces.len(),
                )
            })?;
            let command_buffer = self.draw_primitives_to_texture(
                scene,
                &instances,
                &mut writer,
                texture,
                viewport_size,
                undamaged,
                &mut surface_textures,
            )?;
            if repeated {
                self.glyph_coverage.selection = Some(instances.glyph_selection);
            }
            (command_buffer, Some(writer))
        };
        self.retire_idle_backdrop_scratch();

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        // Holds the atlas tiles this frame samples until the GPU is done
        // with it, so a tile removed meanwhile is not freed under the frame.
        let atlas_frame = self.sprite_atlas.begin_frame();
        let trace = scene.present_trace.clone().filter(|_| !self.attributing);
        if let Some(trace) = &trace {
            let bytes = writer.as_ref().map_or(0, |writer| writer.offset + writer.filled.iter().map(|(_, bytes)| bytes).sum::<usize>());
            trace.record(format_args!("upload={bytes} quads={} glyphs={} images={}",
                scene.quads.len(), scene.monochrome_sprites.len(), scene.polychrome_sprites.len()));
        }
        let frame_resources = Cell::new(Some((
            writer.map(InstanceBufferWriter::finish),
            surface_textures,
            submission,
            atlas_frame,
        )));
        let block = RcBlock::new(move |buffer: NonNull<CommandBufferRef>| {
            if let Some(trace) = &trace {
                // SAFETY: Metal holds the completed buffer for this callback.
                let buffer = unsafe { buffer.as_ref() };
                let (start, end) = (buffer.GPUStartTime(), buffer.GPUEndTime());
                let interval = (start > 0. && end >= start).then_some((start, end));
                trace.record(format_args!("gpu_seconds={interval:?}"));
            }
            if let Some((instance_buffer, surface_textures, submission, atlas_frame)) =
                frame_resources.take()
            {
                drop(atlas_frame);
                if let Some(buffer) = instance_buffer {
                    instance_buffer_pool.lock().release(buffer);
                }
                drop(surface_textures);
                drop(submission);
            }
        });
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        // Its captures own the frame resources and use the pool mutex when returning the buffer.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        // Every present goes through here, so this is where a frame's sprite
        // tiles count as used; it also retires tiles idle for too long. Only
        // once the frame has actually been encoded: a frame that failed above
        // drew nothing, so it must not age the atlas. An attribution render
        // draws the frame on screen again; counting it would age the atlas
        // faster than the window presents.
        if !self.attributing {
            self.sprite_atlas.on_frame_drawn(scene);
        }
        self.publish_depth_memory();

        Ok(command_buffer)
    }

    /// Renders the scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<BgraImage> {
        let viewport_size = self
            .target_size()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        // Taking a drawable would cost the window one of its few drawables,
        // so render into a texture we own.
        objc2::rc::autoreleasepool(|_| self.render_offscreen(scene, viewport_size))
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as a BGRA image.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<BgraImage> {
        // Headless callers do not have a Cocoa event-loop pool to release
        // autoreleased command buffers and render-pass descriptors.
        objc2::rc::autoreleasepool(|_| {
            check_render_target_size(size)?;
            self.update_intermediate_textures(size)?;
            self.render_offscreen(scene, size)
        })
    }

    /// Renders a scene into a new offscreen texture of `size` and reads it
    /// back, without presenting anything.
    #[cfg(any(test, feature = "headless-renderer"))]
    fn render_offscreen(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<BgraImage> {
        check_render_target_size(size)?;

        // Like the atlas, only Apple GPUs can create shared textures on macOS;
        // Intel Macs cannot, even with unified memory. iOS has no managed storage.
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        let texture_descriptor = texture_descriptor(
            size.width.0 as usize,
            size.height.0 as usize,
            MTLPixelFormat::BGRA8Unorm,
            if uses_shared_storage {
                MTLStorageMode::Shared
            } else {
                MTLStorageMode::Managed
            },
            MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
        );
        let target_texture = new_texture(
            &self.device,
            &texture_descriptor,
            "offscreen render target",
        )?;

        let command_buffer = self.render_frame(scene, &target_texture, size, None, None)?;

        // Managed textures require an explicit blit synchronize before the CPU
        // can read back the rendered data. Without this, the read returns
        // stale zeros.
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .context("creating blit command encoder")?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }

        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        read_texture_to_image(&target_texture, self.opaque)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<MetalCommandBuffer> {
        check_render_target_size(size)?;

        objc2::rc::autoreleasepool(|_| {
            self.update_intermediate_textures(size)?;

            let needs_new_target = self
                .headless_render_target
                .as_ref()
                .is_none_or(|texture| !texture_matches(texture, size));
            if needs_new_target {
                self.headless_render_target = None;
                let texture_descriptor = texture_descriptor(
                    size.width.0 as usize,
                    size.height.0 as usize,
                    MTLPixelFormat::BGRA8Unorm,
                    MTLStorageMode::Private,
                    MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
                );
                self.headless_render_target = Some(new_texture(
                    &self.device,
                    &texture_descriptor,
                    "headless render target",
                )?);
            }
            let target_texture = self
                .headless_render_target
                .clone()
                .context("retrieving headless render target")?;

            let command_buffer = self.render_frame(scene, &target_texture, size, None, None)?;

            // Commit without waiting, mirroring presentation to a real window where
            // the CPU doesn't block on the GPU.
            command_buffer.commit();
            Ok(command_buffer)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_primitives_to_texture(
        &mut self,
        scene: &Scene,
        instances: &FrameInstances,
        writer: &mut InstanceBufferWriter,
        texture: &TextureRef,
        viewport_size: Size<DevicePixels>,
        undamaged: Option<Undamaged<'_>>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<MetalCommandBuffer> {
        let depth_texture = self
            .depth_texture
            .clone()
            .context("missing depth texture")?;
        // Tile memory cannot be stored. A private depth texture is, so that a
        // pass resumed after a backdrop blur loads what was written before it.
        let store_depth = depth_texture.storageMode() != MTLStorageMode::Memoryless;
        let command_buffer = self
            .command_queue
            .commandBuffer()
            .context("creating command buffer")?;
        let damage = undamaged.map(|_| mem::take(&mut self.damage_rects));
        if !self.attributing {
            if damage.is_some() {
                self.partial_presents = self.partial_presents.saturating_add(1);
            } else {
                self.full_presents = self.full_presents.saturating_add(1);
            }
        }
        let alpha = if self.opaque { 1. } else { 0. };

        // Blurred before the frame's pass, which it would interrupt: that has
        // every tile of the window written out and read back, and what a kept
        // frame keeps sealed again.
        let blurred_first = match self.blurred_first(scene, damage.as_deref(), texture, viewport_size) {
            Some((blur, region)) => {
                let beneath = self.draw_beneath(
                    blur.order, region, scene, instances, &command_buffer, viewport_size, alpha, surface_textures,
                )?;
                let within = Bounds { origin: Point::default(), size: region.size };
                let mut backdrop = self.blur_backdrop(blur, within, &command_buffer, &beneath)?;
                backdrop.pass.source_origin = window_origin(&region);
                Some(backdrop)
            }
            None => None,
        };

        // Render damaged pixels from the same clear colour as a full frame.
        let mut command_encoder = new_command_encoder(
            &command_buffer,
            texture,
            &depth_texture,
            store_depth,
            viewport_size,
            // What a kept frame already shows is loaded, and only for the
            // GPU tiles that something is drawn in.
            if matches!(undamaged, Some(Undamaged::Kept)) {
                PassStart::ClearDepth
            } else {
                PassStart::Clear(MTLClearColor {
                    red: 0.,
                    green: 0.,
                    blue: 0.,
                    alpha,
                })
            },
        )?;
        if let (Some(Undamaged::Kept), Some(damage)) = (undamaged, damage.as_deref()) {
            command_encoder.setDepthStencilState(Some(&self.depth_ignore_state));
            set_fragment_value(&command_encoder, 0, &[0f32, 0., 0., alpha as f32]);
            draw_rects(&command_encoder, &self.clear_damage_pipeline, damage, viewport_size);
        }
        bind_rounded_clips(&command_encoder, &instances.rounded_clips, Point::default());

        // Seal the gaps with the previous colour at depth 1. Every scene
        // pipeline tests strictly Greater, even when quad_depth saturates,
        // so all islands can share one traversal and one opaque prepass.
        // A blur ends this pass: unless depth is stored, it is sealed again
        // in the next one, whose colour already has what was there.
        let mut gaps = Vec::new();
        let reaches_blur = |rects: &[Bounds<DevicePixels>], blur: &BackdropBlur| {
            rects.iter().any(|rect| scissor_reaches_blur(&scissor_rect(rect), blur))
        };
        let joined = if let Some(rects) = damage.as_deref()
            && rects.len() > 1
            && let Some(union) = rects.iter().copied().reduce(|bounds, rect| bounds.union(&rect))
        {
            if matches!(undamaged, Some(Undamaged::Kept))
                || !store_depth && scene.backdrop_blurs.iter().any(|blur| reaches_blur(rects, blur))
            {
                gaps = undamaged_rects(rects, viewport_size)
                    .iter()
                    .map(|rect| rect.intersect(&union))
                    .filter(|rect| rect.size.width.0 > 0 && rect.size.height.0 > 0)
                    .collect();
            }
            match (undamaged, &self.previous_frame_pipeline) {
                (Some(Undamaged::CopiedFrom(previous)), Some(pipeline)) => {
                    command_encoder.setDepthStencilState(Some(&self.depth_write_state));
                    draw_undamaged(&command_encoder, pipeline, previous, rects, viewport_size);
                    Some(union)
                }
                (Some(Undamaged::Kept), _) => {
                    self.seal(&command_encoder, &gaps, viewport_size);
                    Some(union)
                }
                _ => None,
            }
        } else {
            None
        };
        let regions = joined.as_ref().map(slice::from_ref).or(damage.as_deref());
        for region in 0..regions.map_or(1, <[_]>::len) {
            let scissor = regions.map(|rects| scissor_rect(&rects[region]));
            if let Some(scissor) = scissor {
                command_encoder.setScissorRect(scissor);
            }
            // A rectangle that reaches a blur holds all of it (see
            // `Scene::time_animation_damage`), so the blur runs again there
            // from what the rectangle redrew beneath it; the copy brings the
            // frosting of every other blur.
            let mut pending_blurs = scene
                .backdrop_blurs
                .iter()
                .filter(|blur| match damage.as_deref() {
                    Some(rects) if joined.is_some() => reaches_blur(rects, blur),
                    _ => scissor.is_none_or(|scissor| scissor_reaches_blur(&scissor, blur)),
                })
                .peekable();
            // Erased inside every damaged rectangle they reach: the clear
            // put the window's own colour back there.
            let mut pending_native_views = 0..scene.native_views.len();
            let mut quad_cursor: u32 = 0;
            // Tiles are uploaded path by path in draw order, so each path
            // batch draws the tiles that follow the batches before it.
            let mut path_tile_cursor = 0;
            // The previous rectangle may have ended on a batch that collapsed
            // the depth range; the prepass gives each quad its own depth.
            set_viewport(&command_encoder, viewport_size, 0., 1.);
            command_encoder.setDepthStencilState(Some(&self.depth_write_state));
            let opaque_quad_indices = scene.blended_quad_indices.len()
                ..scene.blended_quad_indices.len() + scene.opaque_quad_indices.len();
            if self.attribution_skips & ATTRIBUTED_OPAQUE_QUADS == 0 {
                self.draw_quads(
                    &self.opaque_quads_pipeline_state,
                    opaque_quad_indices,
                    instances,
                    viewport_size,
                    &command_encoder,
                );
            }
            command_encoder.setDepthStencilState(Some(&self.depth_test_state));

            // The pass after the last batch is for a blur or a native view
            // above everything else: the one still frosts what is beneath
            // it, and the other still shows through.
            for batch in scene.batches().map(Some).chain(std::iter::once(None)) {
                let batch_order = batch
                    .as_ref()
                    .map_or(u32::MAX, |batch| scene.batch_order(batch));
                loop {
                    // Blurs and native views at or beneath this batch run
                    // before it, in their own order: a blur painted over a
                    // view samples the view's opening, and a view painted
                    // over a blur erases its frost.
                    let next_view = scene
                        .native_views
                        .get(pending_native_views.start)
                        .filter(|_| !pending_native_views.is_empty())
                        .map(|native_view| native_view.order)
                        .filter(|order| *order <= batch_order);
                    let blur = match next_view {
                        Some(view_order) => pending_blurs.next_if(|blur| blur.order < view_order),
                        None => pending_blurs.next_if(|blur| blur.order <= batch_order),
                    };
                    let Some(blur) = blur else {
                        if next_view.is_none() {
                            break;
                        }
                        self.draw_native_views(
                            pending_native_views.start..pending_native_views.start + 1,
                            instances,
                            viewport_size,
                            quad_depth(quad_cursor) as f64,
                            &command_encoder,
                        );
                        pending_native_views.start += 1;
                        continue;
                    };
                    if self.attribution_skips & ATTRIBUTED_BACKDROP_BLURS != 0 {
                        continue;
                    }
                    let depth = quad_depth(quad_cursor) as f64;
                    if let Some(backdrop) = &blurred_first {
                        if let Err(error) = self.composite_backdrop_blur(blur, backdrop, &command_encoder, writer, viewport_size, depth) {
                            command_encoder.endEncoding();
                            return Err(error);
                        }
                        continue;
                    }
                    let Some(region) = self.backdrop_region(blur, texture) else { continue };
                    command_encoder.endEncoding();
                    let backdrop = self.blur_backdrop(blur, region, &command_buffer, texture)?;
                    command_encoder = new_command_encoder_for_texture(
                        &command_buffer,
                        texture,
                        &depth_texture,
                        store_depth,
                        viewport_size,
                        None,
                    )?;
                    bind_rounded_clips(&command_encoder, &instances.rounded_clips, Point::default());
                    if let Err(error) = self.composite_backdrop_blur(blur, &backdrop, &command_encoder, writer, viewport_size, depth) {
                        command_encoder.endEncoding();
                        return Err(error);
                    }
                    if joined.is_some() && !store_depth {
                        self.seal(&command_encoder, &gaps, viewport_size);
                        command_encoder.setDepthStencilState(Some(&self.depth_test_state));
                    }
                    if let Some(scissor) = scissor {
                        command_encoder.setScissorRect(scissor);
                    }
                }
                let Some(batch) = batch else {
                    break;
                };
                if let Err(error) = self.draw_batch(
                    batch,
                    scene,
                    instances,
                    viewport_size,
                    Point::default(),
                    &mut quad_cursor,
                    &mut path_tile_cursor,
                    &command_encoder,
                    surface_textures,
                ) {
                    command_encoder.endEncoding();
                    return Err(error);
                }
            }
        }

        // A separate blit after the render pass can wake another GPU engine
        // and retain a large graphics allocation for even a tiny fade.
        if let (Some(Undamaged::CopiedFrom(previous)), Some(rects), Some(pipeline)) =
            (undamaged.filter(|_| joined.is_none()), &damage, &self.previous_frame_pipeline)
        {
            // Metal does not allow going back to no state at all.
            command_encoder.setDepthStencilState(Some(&self.depth_ignore_state));
            draw_undamaged(&command_encoder, pipeline, previous, rects, viewport_size);
        }
        command_encoder.endEncoding();

        if let Some(damage) = damage {
            if let Some(Undamaged::CopiedFrom(previous_frame)) = undamaged
                && self.previous_frame_pipeline.is_none()
            {
                copy_undamaged(&command_buffer, previous_frame, texture, &damage, viewport_size)?;
            }
            self.damage_rects = damage;
        }

        Ok(command_buffer)
    }

    /// The blur to blur before the frame's pass begins, and where: the only
    /// one, if it is drawn, so that nothing it reads is itself frosted.
    fn blurred_first<'a>(
        &self,
        scene: &'a Scene,
        damage: Option<&[Bounds<DevicePixels>]>,
        texture: &TextureRef,
        viewport_size: Size<DevicePixels>,
    ) -> Option<(&'a BackdropBlur, Bounds<DevicePixels>)> {
        let [blur] = scene.backdrop_blurs.as_slice() else { return None };
        // Going on with a pass costs little where the window is not drawn in
        // tiles. Video and what a native view shows through are drawn once.
        if !self.is_apple_gpu || self.attributing || !scene.native_views.is_empty() || !scene.surfaces.is_empty() {
            return None;
        }
        if damage.is_some_and(|rects| !rects.iter().any(|rect| scissor_reaches_blur(&scissor_rect(rect), blur))) {
            return None;
        }
        let region = self.backdrop_region(blur, texture)?;
        let area = |size: Size<DevicePixels>| i64::from(size.width.0) * i64::from(size.height.0);
        let pays = area(region.size) * MAX_BLUR_FIRST_SHARE_DENOMINATOR <= area(viewport_size);
        #[cfg(test)]
        let pays = self.blurs_first_override.unwrap_or(pays);
        pays.then_some((blur, region))
    }

    /// Draws what the frame has in `region` beneath draw order `order` into a
    /// texture that starts at the region's corner.
    #[allow(clippy::too_many_arguments)]
    fn draw_beneath(
        &mut self,
        order: u32,
        region: Bounds<DevicePixels>,
        scene: &Scene,
        instances: &FrameInstances,
        command_buffer: &CommandBufferRef,
        viewport_size: Size<DevicePixels>,
        alpha: f64,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<MetalTexture> {
        let (width, height) = (region.size.width.0 as usize, region.size.height.0 as usize);
        let (color, depth) = self.beneath_blur(width, height)?;
        let descriptor = MTLRenderPassDescriptor::new();
        descriptor.setRenderTargetWidth(width);
        descriptor.setRenderTargetHeight(height);
        // SAFETY: Index zero is within the render pass's color attachment array.
        let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        color_attachment.setTexture(Some(&color));
        color_attachment.setLoadAction(MTLLoadAction::Clear);
        color_attachment.setClearColor(MTLClearColor { red: 0., green: 0., blue: 0., alpha });
        color_attachment.setStoreAction(MTLStoreAction::Store);
        let depth_attachment = descriptor.depthAttachment();
        depth_attachment.setTexture(Some(&depth));
        depth_attachment.setLoadAction(MTLLoadAction::Clear);
        depth_attachment.setClearDepth(0.0);
        depth_attachment.setStoreAction(MTLStoreAction::DontCare);
        let command_encoder = command_buffer
            .renderCommandEncoderWithDescriptor(&descriptor)
            .context("creating render command encoder beneath a blur")?;

        let target_origin = window_origin(&region);
        bind_rounded_clips(&command_encoder, &instances.rounded_clips, target_origin);
        set_viewport_at(&command_encoder, target_origin, viewport_size, 0., 1.);
        command_encoder.setDepthStencilState(Some(&self.depth_write_state));
        // All beneath the blur: no other quad takes the prepass.
        let opaque_quad_indices = scene.blended_quad_indices.len()
            ..scene.blended_quad_indices.len() + scene.opaque_quad_indices.len();
        self.draw_quads(
            &self.opaque_quads_pipeline_state,
            opaque_quad_indices,
            instances,
            viewport_size,
            &command_encoder,
        );
        command_encoder.setDepthStencilState(Some(&self.depth_test_state));
        let (mut quad_cursor, mut path_tile_cursor) = (0, 0);
        let mut drawn = Ok(());
        for batch in scene.batches().take_while(|batch| scene.batch_order(batch) < order) {
            if !batch_may_reach(&batch, scene, &region) {
                if let PrimitiveBatch::Quads { range, .. } = &batch {
                    quad_cursor += range.len() as u32;
                }
                continue;
            }
            drawn = self.draw_batch(
                batch,
                scene,
                instances,
                viewport_size,
                target_origin,
                &mut quad_cursor,
                &mut path_tile_cursor,
                &command_encoder,
                surface_textures,
            );
            if drawn.is_err() {
                break;
            }
        }
        command_encoder.endEncoding();
        drawn.map(|()| color)
    }

    /// The color and depth textures to draw at least `width` x `height` pixels
    /// beneath a blur in: the ones held, unless they are too small or by far
    /// too large. They go when the blur's scratch does.
    fn beneath_blur(&mut self, width: usize, height: usize) -> Result<(MetalTexture, MetalTexture)> {
        let fits = |held: &BeneathBlur| {
            held.color.width() >= width
                && held.color.height() >= height
                && held.color.width() * held.color.height() <= width * height * BACKDROP_SCRATCH_OVERSIZE_FACTOR
                    + BACKDROP_SCRATCH_GRANULE * BACKDROP_SCRATCH_GRANULE
        };
        if !self.beneath_blur.as_ref().is_some_and(fits) {
            let granule = |extent: usize| extent.next_multiple_of(2 * BACKDROP_SCRATCH_GRANULE);
            let (width, height) = (granule(width), granule(height));
            let color = texture_descriptor(
                width,
                height,
                MTLPixelFormat::BGRA8Unorm,
                MTLStorageMode::Private,
                MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget,
            );
            let depth =
                texture_descriptor(width, height, DEPTH_FORMAT, MTLStorageMode::Memoryless, MTLTextureUsage::RenderTarget);
            self.beneath_blur = Some(BeneathBlur {
                color: new_texture(&self.device, &color, "beneath blur")?,
                depth: new_texture(&self.device, &depth, "depth beneath blur")?,
            });
            self.publish_depth_memory();
        }
        let held = self.beneath_blur.as_ref().context("missing texture beneath a blur")?;
        Ok((held.color.clone(), held.depth.clone()))
    }

    /// Draws one batch of `scene`; `quad_cursor` and `path_tile_cursor` are how
    /// many quads and path tiles the batches before it had.
    #[allow(clippy::too_many_arguments)]
    fn draw_batch(
        &mut self,
        batch: PrimitiveBatch,
        scene: &Scene,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        target_origin: Point<f32>,
        quad_cursor: &mut u32,
        path_tile_cursor: &mut usize,
        command_encoder: &RenderEncoderRef,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        // Quads carry their own depth. Every other batch is flattened onto
        // the depth of the quad cursor by collapsing the viewport's depth
        // range onto a single value.
        let batch_depth = quad_depth(*quad_cursor) as f64;
        if matches!(batch, PrimitiveBatch::Quads { .. }) {
            set_viewport_at(command_encoder, target_origin, viewport_size, 0., 1.);
        } else {
            set_viewport_at(command_encoder, target_origin, viewport_size, batch_depth, batch_depth);
        }
        if self.attribution_skips & attributed_kind(&batch) != 0 {
            match &batch {
                PrimitiveBatch::Quads { range, .. } => *quad_cursor += range.len() as u32,
                PrimitiveBatch::Paths(range) => {
                    *path_tile_cursor += path_tile_count(scene, range);
                }
                _ => {}
            }
            return Ok(());
        }

        match batch {
            PrimitiveBatch::Shadows(range) => {
                self.draw_shadows(range, instances, viewport_size, command_encoder)
            }
            PrimitiveBatch::Quads {
                range,
                blended_range,
            } => {
                *quad_cursor += range.len() as u32;
                // Paint runs of consecutive quads that share the same glass
                // flag, so glass-content quads use the alpha-preserving
                // pipeline while ordinary quads use the standard one.
                // Splitting by run keeps draw order intact.
                let mut start = blended_range.start;
                while start < blended_range.end {
                    let is_glass = blended_quad_is_glass(scene, start);
                    let mut end = start + 1;
                    while end < blended_range.end
                        && blended_quad_is_glass(scene, end) == is_glass
                    {
                        end += 1;
                    }

                    let pipeline = if is_glass {
                        &self.quads_glass_pipeline_state
                    } else {
                        &self.quads_pipeline_state
                    };
                    self.draw_quads(
                        pipeline,
                        start..end,
                        instances,
                        viewport_size,
                        command_encoder,
                    );
                    start = end;
                }
            }
            PrimitiveBatch::Paths(range) => {
                let tiles_start = *path_tile_cursor;
                *path_tile_cursor += path_tile_count(scene, &range);
                self.draw_path_tiles(
                    tiles_start..*path_tile_cursor,
                    instances,
                    viewport_size,
                    command_encoder,
                )
            }
            PrimitiveBatch::Underlines(range) => {
                self.draw_underlines(range, instances, viewport_size, command_encoder)
            }
            PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                .draw_monochrome_sprites(
                    texture_id,
                    range,
                    instances,
                    viewport_size,
                    command_encoder,
                ),
            PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                .draw_polychrome_sprites(
                    texture_id,
                    range,
                    instances,
                    viewport_size,
                    command_encoder,
                ),
            PrimitiveBatch::Surfaces(range) => {
                if let Err(error) = self.draw_surfaces(
                    &scene.surfaces[range.clone()],
                    range.start,
                    instances,
                    viewport_size,
                    command_encoder,
                    surface_textures,
                ) {
                    return Err(error);
                }
            }
            PrimitiveBatch::SubpixelSprites { .. } => {
                anyhow::bail!("subpixel sprites are not rendered by Metal");
            }
        }
        Ok(())
    }

    /// Erases the rects of `native_views`, so the platform views beneath
    /// the layer show through them. Drawn at `depth`, the depth of the quads
    /// painted so far, an opaque quad painted over a view and already drawn by
    /// the depth prepass keeps its pixels.
    fn draw_native_views(
        &self,
        native_views: Range<usize>,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        depth: f64,
        command_encoder: &RenderEncoderRef,
    ) {
        if native_views.is_empty() {
            return;
        }
        set_viewport(command_encoder, viewport_size, depth, depth);
        command_encoder.setRenderPipelineState(&self.native_views_pipeline_state);
        set_vertex_buffer(
            command_encoder,
            SurfaceInputIndex::Surfaces as usize,
            &instances.native_views.buffer,
            instances.native_views.offset,
        );
        set_vertex_value(
            command_encoder,
            SurfaceInputIndex::ViewportSize as usize,
            &viewport_size,
        );
        draw_unit_instances(command_encoder, native_views);
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        command_encoder: &RenderEncoderRef,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.shadows_pipeline_state);
        set_vertex_buffer(
            command_encoder,
            ShadowInputIndex::Shadows as usize,
            &instances.shadows.buffer,
            instances.shadows.offset,
        );
        set_fragment_buffer(
            command_encoder,
            ShadowInputIndex::Shadows as usize,
            &instances.shadows.buffer,
            instances.shadows.offset,
        );
        set_vertex_value(
            command_encoder,
            ShadowInputIndex::ViewportSize as usize,
            &viewport_size,
        );
        draw_unit_instances(command_encoder, shadows);
    }

    /// Draws the quads named by `quad_indices`, a range of the frame's quad
    /// index buffer, through the blended or the opaque quad pipeline.
    fn draw_quads(
        &self,
        pipeline_state: &ProtocolObject<dyn MTLRenderPipelineState>,
        quad_indices: Range<usize>,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        command_encoder: &RenderEncoderRef,
    ) {
        let quad_indices = instances.quad_selection.range(quad_indices);
        if quad_indices.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(pipeline_state);
        set_vertex_buffer(
            command_encoder,
            QuadInputIndex::Quads as usize,
            &instances.quads.buffer,
            instances.quads.offset,
        );
        set_vertex_buffer(
            command_encoder,
            QuadInputIndex::QuadIndices as usize,
            &instances.quad_indices.buffer,
            instances.quad_indices.offset,
        );
        set_fragment_buffer(
            command_encoder,
            QuadInputIndex::Quads as usize,
            &instances.quads.buffer,
            instances.quads.offset,
        );
        set_vertex_value(
            command_encoder,
            QuadInputIndex::ViewportSize as usize,
            &viewport_size,
        );
        draw_unit_instances(command_encoder, quad_indices);
    }

    /// Draws `tiles`, a range of the frame's path tile buffer.
    fn draw_path_tiles(
        &self,
        tiles: Range<usize>,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        command_encoder: &RenderEncoderRef,
    ) {
        if tiles.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.path_tiles_pipeline_state);
        for (index, region) in [
            (PathTileInputIndex::Tiles as usize, &instances.path_tiles),
            (PathTileInputIndex::Curves as usize, &instances.path_curves),
            (PathTileInputIndex::Paints as usize, &instances.path_paints),
        ] {
            set_vertex_buffer(command_encoder, index, &region.buffer, region.offset);
            set_fragment_buffer(command_encoder, index, &region.buffer, region.offset);
        }
        set_vertex_value(
            command_encoder,
            PathTileInputIndex::ViewportSize as usize,
            &viewport_size,
        );
        draw_unit_instances(command_encoder, tiles);
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        command_encoder: &RenderEncoderRef,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.underlines_pipeline_state);
        set_vertex_buffer(
            command_encoder,
            UnderlineInputIndex::Underlines as usize,
            &instances.underlines.buffer,
            instances.underlines.offset,
        );
        set_fragment_buffer(
            command_encoder,
            UnderlineInputIndex::Underlines as usize,
            &instances.underlines.buffer,
            instances.underlines.offset,
        );
        set_vertex_value(
            command_encoder,
            UnderlineInputIndex::ViewportSize as usize,
            &viewport_size,
        );
        draw_unit_instances(command_encoder, underlines);
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        command_encoder: &RenderEncoderRef,
    ) {
        let sprites = instances.glyph_selection.range(sprites);
        if sprites.is_empty() {
            return;
        }
        let pipeline = if let Some(packed) = self.packed_glyph_pipeline.as_ref().filter(|_| self.compact_glyphs) {
            set_vertex_value(command_encoder, SpriteInputIndex::LayerOffset as usize, &instances.glyph_offset);
            let transforms = &instances.glyph_transforms;
            let effects = &instances.glyph_effects;
            set_vertex_buffer(command_encoder, SpriteInputIndex::Transforms as usize, &transforms.buffer, transforms.offset);
            set_fragment_buffer(command_encoder, SpriteInputIndex::Effects as usize, &effects.buffer, effects.offset);
            packed
        } else {
            &self.monochrome_sprites_pipeline_state
        };
        self.draw_sprites(
            pipeline,
            &instances.monochrome_sprites,
            texture_id,
            sprites,
            viewport_size,
            command_encoder,
        );
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        command_encoder: &RenderEncoderRef,
    ) {
        self.draw_sprites(
            &self.polychrome_sprites_pipeline_state,
            &instances.polychrome_sprites,
            texture_id,
            instances.image_selection.range(sprites),
            viewport_size,
            command_encoder,
        );
    }

    fn draw_sprites(
        &self,
        pipeline_state: &ProtocolObject<dyn MTLRenderPipelineState>,
        sprite_instances: &BufferRegion,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        viewport_size: Size<DevicePixels>,
        command_encoder: &RenderEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let atlas_texture_size = texture_size(&texture);
        command_encoder.setRenderPipelineState(pipeline_state);
        set_vertex_buffer(
            command_encoder,
            SpriteInputIndex::Sprites as usize,
            &sprite_instances.buffer,
            sprite_instances.offset,
        );
        set_vertex_value(
            command_encoder,
            SpriteInputIndex::ViewportSize as usize,
            &viewport_size,
        );
        set_vertex_value(
            command_encoder,
            SpriteInputIndex::AtlasTextureSize as usize,
            &atlas_texture_size,
        );
        set_fragment_buffer(
            command_encoder,
            SpriteInputIndex::Sprites as usize,
            &sprite_instances.buffer,
            sprite_instances.offset,
        );
        set_fragment_texture(
            command_encoder,
            SpriteInputIndex::AtlasTexture as usize,
            &texture,
        );
        draw_unit_instances(command_encoder, sprites);
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instances: &FrameInstances,
        viewport_size: Size<DevicePixels>,
        command_encoder: &RenderEncoderRef,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }

        command_encoder.setRenderPipelineState(&self.surfaces_pipeline_state);
        set_vertex_buffer(
            command_encoder,
            SurfaceInputIndex::Surfaces as usize,
            &instances.surfaces.buffer,
            instances.surfaces.offset,
        );
        set_vertex_value(
            command_encoder,
            SurfaceInputIndex::ViewportSize as usize,
            &viewport_size,
        );

        for (index, surface) in surfaces.iter().enumerate() {
            let image_buffer = &surface.image_buffer;
            let surface_texture_size = size(
                DevicePixels::from(CVPixelBufferGetWidth(image_buffer) as i32),
                DevicePixels::from(CVPixelBufferGetHeight(image_buffer) as i32),
            );

            let pixel_format = CVPixelBufferGetPixelFormatType(image_buffer);
            anyhow::ensure!(
                pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                "unsupported surface pixel format: {pixel_format:#x}"
            );

            let plane_texture = |plane, format| -> Result<CFRetained<CVMetalTexture>> {
                let width = CVPixelBufferGetWidthOfPlane(image_buffer, plane);
                let height = CVPixelBufferGetHeightOfPlane(image_buffer, plane);
                let mut texture = ptr::null_mut();
                // SAFETY: The buffer has two planes matching these formats and dimensions, and the output pointer is writable.
                let status = unsafe {
                    CVMetalTextureCache::create_texture_from_image(
                        None,
                        &self.core_video_texture_cache,
                        image_buffer,
                        None,
                        format,
                        width,
                        height,
                        plane,
                        NonNull::from(&mut texture),
                    )
                };
                anyhow::ensure!(
                    status == kCVReturnSuccess,
                    "creating CoreVideo Metal texture for plane {plane}: status {status}"
                );
                let texture = NonNull::new(texture).context("retrieving CoreVideo Metal texture")?;
                // SAFETY: The successful create call transfers ownership of this non-null texture.
                Ok(unsafe { CFRetained::from_raw(texture) })
            };
            let y_texture = plane_texture(0, MTLPixelFormat::R8Unorm)?;
            let cb_cr_texture = plane_texture(1, MTLPixelFormat::RG8Unorm)?;
            let y_metal_texture =
                CVMetalTextureGetTexture(&y_texture).context("retrieving luma Metal texture")?;
            let cb_cr_metal_texture = CVMetalTextureGetTexture(&cb_cr_texture)
                .context("retrieving chroma Metal texture")?;

            set_vertex_value(
                command_encoder,
                SurfaceInputIndex::TextureSize as usize,
                &surface_texture_size,
            );
            set_fragment_texture(
                command_encoder,
                SurfaceInputIndex::YTexture as usize,
                &y_metal_texture,
            );
            set_fragment_texture(
                command_encoder,
                SurfaceInputIndex::CbCrTexture as usize,
                &cb_cr_metal_texture,
            );
            // The frame's completion handler keeps the CoreVideo wrappers
            // until the GPU has read both planes.
            surface_textures.extend([y_texture, cb_cr_texture]);

            let surface_index = first_surface + index;
            draw_unit_instances(command_encoder, surface_index..surface_index + 1);
        }
        Ok(())
    }
}

fn new_command_encoder_for_texture(
    command_buffer: &CommandBufferRef,
    texture: &TextureRef,
    depth_texture: &TextureRef,
    store_depth: bool,
    viewport_size: Size<DevicePixels>,
    clear_color: Option<MTLClearColor>,
) -> Result<MetalRenderEncoder> {
    new_command_encoder(
        command_buffer, texture, depth_texture, store_depth, viewport_size,
        clear_color.map_or(PassStart::Resume, PassStart::Clear),
    )
}

/// What a render pass finds in its attachments.
enum PassStart {
    /// This color everywhere, and no depth.
    Clear(MTLClearColor),
    /// The frame the texture already holds, and no depth.
    ClearDepth,
    /// Everything an earlier pass of the frame left.
    Resume,
}

fn new_command_encoder(
    command_buffer: &CommandBufferRef,
    texture: &TextureRef,
    depth_texture: &TextureRef,
    store_depth: bool,
    viewport_size: Size<DevicePixels>,
    start: PassStart,
) -> Result<MetalRenderEncoder> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setStoreAction(MTLStoreAction::Store);

    let depth_attachment = render_pass_descriptor.depthAttachment();
    depth_attachment.setTexture(Some(depth_texture));
    depth_attachment.setStoreAction(if store_depth {
        MTLStoreAction::Store
    } else {
        MTLStoreAction::DontCare
    });

    if let PassStart::Clear(clear_color) = start {
        color_attachment.setLoadAction(MTLLoadAction::Clear);
        color_attachment.setClearColor(clear_color);
    } else {
        color_attachment.setLoadAction(MTLLoadAction::Load);
    }
    if !matches!(start, PassStart::Resume) {
        depth_attachment.setLoadAction(MTLLoadAction::Clear);
        // Zero is reserved by `quad_depth` for the cleared buffer, so nothing
        // is occluded until an opaque quad writes over it.
        depth_attachment.setClearDepth(0.0);
    } else {
        if store_depth {
            depth_attachment.setLoadAction(MTLLoadAction::Load);
        } else {
            // A memoryless depth attachment has nothing to load. Only a
            // frame with a backdrop blur resumes its pass on one, and only
            // quads beneath its first blur take the opaque prepass, so
            // nothing drawn from here on can be occluded by what was lost.
            depth_attachment.setLoadAction(MTLLoadAction::Clear);
            depth_attachment.setClearDepth(0.0);
        }
    }

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    set_viewport(&command_encoder, viewport_size, 0.0, 1.0);
    Ok(command_encoder)
}

/// Where a partial frame gets the pixels it does not draw.
#[derive(Clone, Copy)]
enum Undamaged<'a> {
    /// Copied from the frame on screen, into a drawable of unknown contents.
    CopiedFrom(&'a TextureRef),
    /// The texture drawn into holds them already.
    Kept,
}

/// `GPUI_DISABLE_PARTIAL_PRESENTS=1` draws every present in full.
fn partial_presents_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("GPUI_DISABLE_PARTIAL_PRESENTS").is_ok_and(|value| value == "1")
    })
}

/// The drawable a renderer presented last, for [`MetalRenderer::previous_frame_to_copy`].
struct PresentedFrame {
    reuse_generation: Option<u64>,
    texture: MetalTexture,
    content_id: u64,
    /// When the scene's time animations were advanced for it, which says
    /// where its transitions drew what they carry.
    advanced_at: Option<Instant>,
    viewport_size: Size<DevicePixels>,
}

const ATTRIBUTED_OPAQUE_QUADS: u16 = 1 << 0;
const ATTRIBUTED_BLENDED_QUADS: u16 = 1 << 1;
const ATTRIBUTED_SHADOWS: u16 = 1 << 2;
const ATTRIBUTED_PATHS: u16 = 1 << 3;
const ATTRIBUTED_UNDERLINES: u16 = 1 << 4;
const ATTRIBUTED_GLYPHS: u16 = 1 << 5;
const ATTRIBUTED_IMAGES: u16 = 1 << 6;
const ATTRIBUTED_SURFACES: u16 = 1 << 7;
const ATTRIBUTED_BACKDROP_BLURS: u16 = 1 << 8;
const ATTRIBUTED_ALL: u16 = (1 << 9) - 1;
const ATTRIBUTED_KINDS: [(u16, &str); 9] = [
    (ATTRIBUTED_OPAQUE_QUADS, "opaque quads"),
    (ATTRIBUTED_BLENDED_QUADS, "blended quads"),
    (ATTRIBUTED_SHADOWS, "shadows"),
    (ATTRIBUTED_PATHS, "paths"),
    (ATTRIBUTED_UNDERLINES, "underlines"),
    (ATTRIBUTED_GLYPHS, "glyphs"),
    (ATTRIBUTED_IMAGES, "images"),
    (ATTRIBUTED_SURFACES, "surfaces"),
    (ATTRIBUTED_BACKDROP_BLURS, "backdrop blurs"),
];
/// Presents between attribution rounds: a round is eleven extra frames of
/// GPU work, so this keeps the app usable while it measures.
const ATTRIBUTION_PRESENT_STRIDE: u32 = 15;
/// How many of the largest blended quads a line names.
const ATTRIBUTION_LARGEST_QUADS: usize = 8;
/// Rounds per logged line.
const ATTRIBUTION_ROUNDS: u32 = 20;

/// What `FINCODE_GPU_ATTRIBUTION=1` keeps between rounds.
struct GpuAttribution {
    presents_since_round: u32,
    /// Rounds since the last line.
    rounds: u32,
    /// Never reused, so a round's samples cannot mix with a later one's
    /// whatever order their completion handlers run in.
    next_round: u64,
    /// The first round drawn at the target's current size.
    first_round_at_size: u64,
    target: Option<MetalTexture>,
    /// When each render of a round ended, pushed by completion handlers on
    /// a Metal thread.
    samples: Arc<Mutex<Vec<AttributionSample>>>,
}

/// The empty command buffer each round starts with, in place of a variant.
const ATTRIBUTION_FENCE: u16 = u16::MAX;

#[derive(Clone, Copy, Debug)]
struct AttributionSample {
    round: u64,
    /// Submission order within the round; the fence is slot 0.
    slot: usize,
    /// The `ATTRIBUTED_*` bits the render left out.
    skips: u16,
    /// `GPUEndTime`, in seconds.
    end: f64,
}

impl GpuAttribution {
    fn from_env() -> Option<Self> {
        std::env::var("FINCODE_GPU_ATTRIBUTION")
            .is_ok_and(|value| value == "1")
            .then(|| Self {
                presents_since_round: 0,
                rounds: 0,
                next_round: 0,
                first_round_at_size: 0,
                target: None,
                samples: Arc::default(),
            })
    }
}

/// The fence, the whole frame, the clear alone and one render per kind.
const ATTRIBUTION_SLOTS: usize = 3 + ATTRIBUTED_KINDS.len();

/// Removes from `samples` the rounds every render of which has reported, of
/// `slots` renders each, fence included, and returns those drawn at the
/// current size. A round still on the GPU stays for the next line, unless
/// it is a reporting period older than `latest_round` (one that failed to
/// encode never completes).
fn take_complete_rounds(
    samples: &mut Vec<AttributionSample>,
    slots: usize,
    first_round: u64,
    latest_round: u64,
) -> Vec<AttributionSample> {
    let mut reported = gpui_util::collections::FxHashMap::<u64, usize>::default();
    for sample in samples.iter() {
        *reported.entry(sample.round).or_default() += 1;
    }
    let (complete, pending): (Vec<_>, Vec<_>) = samples.drain(..).partition(|sample| {
        reported
            .get(&sample.round)
            .is_some_and(|count| *count >= slots)
    });
    *samples = pending
        .into_iter()
        .filter(|sample| sample.round + u64::from(ATTRIBUTION_ROUNDS) > latest_round)
        .collect();
    complete
        .into_iter()
        .filter(|sample| sample.round >= first_round)
        .collect()
}

fn attributed_kind(batch: &PrimitiveBatch) -> u16 {
    match batch {
        PrimitiveBatch::Shadows(_) => ATTRIBUTED_SHADOWS,
        PrimitiveBatch::Quads { .. } => ATTRIBUTED_BLENDED_QUADS,
        PrimitiveBatch::Paths(_) => ATTRIBUTED_PATHS,
        PrimitiveBatch::Underlines(_) => ATTRIBUTED_UNDERLINES,
        PrimitiveBatch::MonochromeSprites { .. } | PrimitiveBatch::SubpixelSprites { .. } => {
            ATTRIBUTED_GLYPHS
        }
        PrimitiveBatch::PolychromeSprites { .. } => ATTRIBUTED_IMAGES,
        PrimitiveBatch::Surfaces(_) => ATTRIBUTED_SURFACES,
    }
}

/// The `[gpu-attribution]` line: the median GPU time of the whole frame and
/// of the clear alone, then per kind what leaving it out saved, how many it
/// drew and how many window areas they cover between them.
fn gpu_attribution_line(
    samples: &[AttributionSample],
    scene: &Scene,
    viewport_size: Size<DevicePixels>,
) -> Option<String> {
    let mut ordered = samples.to_vec();
    ordered.sort_by_key(|sample| (sample.round, sample.slot));
    // A render's cost is how much later it ended than the one submitted
    // before it in its round.
    let costs: Vec<(u16, f64)> = ordered
        .windows(2)
        .filter(|pair| pair[0].round == pair[1].round && pair[0].slot + 1 == pair[1].slot)
        .map(|pair| (pair[1].skips, (pair[1].end - pair[0].end) * 1000.))
        .collect();
    let median = |skips: u16| {
        let mut times: Vec<f64> = costs
            .iter()
            .filter(|(sample_skips, _)| *sample_skips == skips)
            .map(|(_, milliseconds)| *milliseconds)
            .collect();
        times.sort_by(f64::total_cmp);
        times.get(times.len() / 2).copied()
    };
    let (Some(full), Some(clear)) = (median(0), median(ATTRIBUTED_ALL)) else {
        return None;
    };
    let window = Bounds {
        origin: Point::default(),
        size: gpui::size(
            ScaledPixels(viewport_size.width.0 as f32),
            ScaledPixels(viewport_size.height.0 as f32),
        ),
    };
    // What reaches the window: content masks are not clipped to it.
    let visible = |bounds: &Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>| {
        bounds.intersect(&mask.bounds).intersect(&window)
    };
    let area = |bounds: &Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>| {
        let visible = visible(bounds, mask);
        (visible.size.width.0.max(0.) * visible.size.height.0.max(0.)) as f64
    };
    let quads = |indices: &[u32]| {
        indices
            .iter()
            .filter_map(|&index| scene.quads.get(index as usize))
            .map(|quad| area(&quad.bounds, &quad.content_mask))
            .collect::<Vec<_>>()
    };
    let coverage = |bit: u16| -> Vec<f64> {
        match bit {
            ATTRIBUTED_OPAQUE_QUADS => quads(&scene.opaque_quad_indices),
            ATTRIBUTED_BLENDED_QUADS => quads(&scene.blended_quad_indices),
            ATTRIBUTED_SHADOWS => scene
                .shadows
                .iter()
                .map(|shadow| area(&shadow.bounds, &shadow.content_mask))
                .collect(),
            ATTRIBUTED_PATHS => scene
                .paths
                .iter()
                .map(|path| area(&path.bounds(), path.content_mask()))
                .collect(),
            ATTRIBUTED_UNDERLINES => scene
                .underlines
                .iter()
                .map(|underline| area(&underline.bounds, &underline.content_mask))
                .collect(),
            ATTRIBUTED_GLYPHS => scene
                .monochrome_sprites
                .iter()
                .map(|sprite| area(&sprite.bounds, &sprite.content_mask))
                .chain(
                    scene
                        .subpixel_sprites
                        .iter()
                        .map(|sprite| area(&sprite.bounds, &sprite.content_mask)),
                )
                .collect(),
            ATTRIBUTED_IMAGES => scene
                .polychrome_sprites
                .iter()
                .map(|sprite| area(&sprite.bounds, &sprite.content_mask))
                .collect(),
            ATTRIBUTED_SURFACES => scene
                .surfaces
                .iter()
                .map(|surface| area(&surface.bounds, &surface.content_mask))
                .collect(),
            _ => scene
                .backdrop_blurs
                .iter()
                .map(|blur| area(&blur.bounds, &blur.content_mask))
                .collect(),
        }
    };
    let window_area =
        (viewport_size.width.0.max(1) as f64) * (viewport_size.height.0.max(1) as f64);
    let mut line = format!(
        "[gpu-attribution] {}x{}: frame {full:.2} ms, clear alone {clear:.2} ms",
        viewport_size.width.0, viewport_size.height.0,
    );
    for (bit, name) in ATTRIBUTED_KINDS {
        let Some(without) = median(bit) else {
            continue;
        };
        let areas = coverage(bit);
        if areas.is_empty() {
            continue;
        }
        line.push_str(&format!(
            " | {name} {:.2} ms ({} over {:.1}x the window)",
            full - without,
            areas.len(),
            areas.iter().sum::<f64>() / window_area,
        ));
    }
    // What the overdraw is made of: the blended quads covering the most of
    // the window, in draw order's terms (position, size, fill alpha, the
    // largest corner radius and border, the rounded clip they draw inside).
    let mut largest: Vec<_> = scene
        .blended_quad_indices
        .iter()
        .filter_map(|&index| scene.quads.get(index as usize))
        .map(|quad| (area(&quad.bounds, &quad.content_mask), quad))
        .collect();
    largest.sort_by(|a, b| b.0.total_cmp(&a.0));
    line.push_str(" | largest blended quads:");
    for (covered, quad) in largest.iter().take(ATTRIBUTION_LARGEST_QUADS) {
        let visible = visible(&quad.bounds, &quad.content_mask);
        let fill = match quad.background.as_solid() {
            Some(solid) => format!("a{:.2}", solid.a),
            None => "gradient/pattern".to_string(),
        };
        let radius = [
            quad.corner_radii.top_left,
            quad.corner_radii.top_right,
            quad.corner_radii.bottom_right,
            quad.corner_radii.bottom_left,
        ]
        .into_iter()
        .fold(0f32, |largest, radius| largest.max(radius.0));
        let border = [
            quad.border_widths.top,
            quad.border_widths.right,
            quad.border_widths.bottom,
            quad.border_widths.left,
        ]
        .into_iter()
        .fold(0f32, |largest, width| largest.max(width.0));
        line.push_str(&format!(
            " {:.0}x{:.0}@{:.0},{:.0} {:.2}w {fill} r{radius:.0} b{border:.1} clip{}{}",
            visible.size.width.0,
            visible.size.height.0,
            visible.origin.x.0,
            visible.origin.y.0,
            covered / window_area,
            quad.rounded_clip,
            if quad.background.is_glass_content() {
                " glass"
            } else {
                ""
            },
        ));
    }
    Some(line)
}

fn draw_undamaged(
    encoder: &RenderEncoderRef,
    pipeline: &MetalPipelineState,
    previous: &TextureRef,
    damage: &[Bounds<DevicePixels>],
    viewport: Size<DevicePixels>,
) {
    set_fragment_texture(encoder, 0, previous);
    draw_rects(encoder, pipeline, &undamaged_rects(damage, viewport), viewport);
}

/// Covers `rects` with a `previous_frame_vertex` pipeline, at depth 1.
fn draw_rects(
    encoder: &RenderEncoderRef,
    pipeline: &MetalPipelineState,
    rects: &[Bounds<DevicePixels>],
    viewport: Size<DevicePixels>,
) {
    encoder.setRenderPipelineState(pipeline);
    set_viewport(encoder, viewport, 1., 1.);
    encoder.setScissorRect(MTLScissorRect {
        x: 0, y: 0, width: viewport.width.0 as usize, height: viewport.height.0 as usize,
    });
    let scale_x = 2. / viewport.width.0 as f32;
    let scale_y = -2. / viewport.height.0 as f32;
    // Keep the inline argument below Metal's 4 KiB limit even if the
    // scene's cap on disjoint regions changes.
    let mut edges = [[0.0f32; 4]; 128];
    for chunk in rects.chunks(edges.len()) {
        for (dest, rect) in edges.iter_mut().zip(chunk) {
            *dest = [
                rect.left().0 as f32 * scale_x - 1.,
                rect.top().0 as f32 * scale_y + 1.,
                rect.right().0 as f32 * scale_x - 1.,
                rect.bottom().0 as f32 * scale_y + 1.,
            ];
        }
        let bounds = &edges[..chunk.len()];
        // SAFETY: Metal copies a float4 per instance. The vertex shader
        // indexes one per strip and generates its four corners from ids.
        unsafe {
            encoder.setVertexBytes_length_atIndex(
                NonNull::from(bounds).cast(), mem::size_of_val(bounds), 0,
            );
            encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                MTLPrimitiveType::TriangleStrip, 0, 4, bounds.len(),
            );
        }
    }
}

fn copy_undamaged(command_buffer: &CommandBufferRef, previous_frame: &TextureRef,
    texture: &TextureRef, damage: &[Bounds<DevicePixels>], viewport_size: Size<DevicePixels>) -> Result<()> {
    let blit = command_buffer
        .blitCommandEncoder()
        .context("creating blit command encoder")?;
    for rect in undamaged_rects(damage, viewport_size) {
        let origin = MTLOrigin {
            x: rect.origin.x.0 as usize,
            y: rect.origin.y.0 as usize,
            z: 0,
        };
        // SAFETY: Both textures are retained by the command buffer, share a pixel format
        // and size, and the region lies inside the viewport that bounds both.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                previous_frame,
                0,
                0,
                origin,
                MTLSize {
                    width: rect.size.width.0 as usize,
                    height: rect.size.height.0 as usize,
                    depth: 1,
                },
                texture,
                0,
                0,
                origin,
            );
        }
    }
    blit.endEncoding();
    Ok(())
}

fn scissor_rect(rect: &Bounds<DevicePixels>) -> MTLScissorRect {
    MTLScissorRect {
        x: rect.origin.x.0.max(0) as usize,
        y: rect.origin.y.0.max(0) as usize,
        width: rect.size.width.0.max(0) as usize,
        height: rect.size.height.0.max(0) as usize,
    }
}

fn scissor_reaches_blur(scissor: &MTLScissorRect, blur: &BackdropBlur) -> bool {
    let visible = blur.bounds.intersect(&blur.content_mask.bounds);
    let (left, top) = (scissor.x as f32, scissor.y as f32);
    let (right, bottom) = (left + scissor.width as f32, top + scissor.height as f32);
    visible.size.width.0 > 0.
        && visible.size.height.0 > 0.
        && visible.origin.x.0 < right
        && left < visible.origin.x.0 + visible.size.width.0
        && visible.origin.y.0 < bottom
        && top < visible.origin.y.0 + visible.size.height.0
}

/// The viewport outside `damage`, whose rectangles lie inside it and do not
/// overlap, as rectangles for a blit to copy: the rows between consecutive
/// damage edges, split around the damage those rows cross.
fn undamaged_rects(
    damage: &[Bounds<DevicePixels>],
    viewport: Size<DevicePixels>,
) -> Vec<Bounds<DevicePixels>> {
    let (width, height) = (viewport.width.0, viewport.height.0);
    let mut edges = Vec::with_capacity(damage.len() * 2 + 2);
    edges.extend([0, height]);
    for rect in damage {
        edges.extend([
            rect.top().0.clamp(0, height),
            rect.bottom().0.clamp(0, height),
        ]);
    }
    edges.sort_unstable();
    edges.dedup();
    let mut undamaged = Vec::new();
    let mut crossed = Vec::with_capacity(damage.len());
    for rows in edges.windows(2) {
        let (top, bottom) = (rows[0], rows[1]);
        crossed.clear();
        crossed.extend(
            damage
                .iter()
                .filter(|rect| rect.top().0 <= top && rect.bottom().0 >= bottom)
                .map(|rect| {
                    (
                        rect.left().0.clamp(0, width),
                        rect.right().0.clamp(0, width),
                    )
                }),
        );
        crossed.sort_unstable();
        let mut left = 0;
        let mut push = |left: i32, right: i32| {
            undamaged.push(Bounds {
                origin: point(DevicePixels(left), DevicePixels(top)),
                size: size(DevicePixels(right - left), DevicePixels(bottom - top)),
            });
        };
        for &(damage_left, damage_right) in &crossed {
            if damage_left > left {
                push(left, damage_left);
            }
            left = left.max(damage_right);
        }
        if left < width {
            push(left, width);
        }
    }
    undamaged
}

fn set_viewport(
    command_encoder: &RenderEncoderRef,
    viewport_size: Size<DevicePixels>,
    near_depth: f64,
    far_depth: f64,
) {
    set_viewport_at(command_encoder, point(0., 0.), viewport_size, near_depth, far_depth)
}

fn set_viewport_at(
    command_encoder: &RenderEncoderRef,
    target_origin: Point<f32>,
    viewport_size: Size<DevicePixels>,
    near_depth: f64,
    far_depth: f64,
) {
    command_encoder.setViewport(MTLViewport {
        originX: -target_origin.x as f64,
        originY: -target_origin.y as f64,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: near_depth,
        zfar: far_depth,
    });
}

/// Binds the frame's rounded clip node table for both shader stages, and for
/// fragments where in the window the texture they are drawn into starts.
fn bind_rounded_clips(command_encoder: &RenderEncoderRef, rounded_clips: &BufferRegion, target_origin: Point<f32>) {
    set_fragment_buffer(
        command_encoder,
        ROUNDED_CLIPS_BUFFER_INDEX,
        &rounded_clips.buffer,
        rounded_clips.offset,
    );
    set_vertex_buffer(
        command_encoder,
        ROUNDED_CLIPS_BUFFER_INDEX,
        &rounded_clips.buffer,
        rounded_clips.offset,
    );
    set_fragment_value(command_encoder, TARGET_ORIGIN_BUFFER_INDEX, &[target_origin.x, target_origin.y]);
}

fn window_origin(region: &Bounds<DevicePixels>) -> Point<f32> {
    point(region.origin.x.0 as f32, region.origin.y.0 as f32)
}

// The encoder helpers below bind what a draw reads. Every index they are
// passed is one of the `*InputIndex` slots the matching shader declares for
// that argument, and every buffer region was written by the frame's
// `InstanceBufferWriter` at an aligned offset with the shader's layout, so the
// GPU reads exactly what the CPU wrote. Metal retains bound buffers and
// textures until the command buffer completes, and copies inline bytes when
// they are set.

fn set_vertex_buffer(
    command_encoder: &RenderEncoderRef,
    index: usize,
    buffer: &ProtocolObject<dyn MTLBuffer>,
    offset: usize,
) {
    // SAFETY: See the note above the encoder helpers: a matching slot, an aligned offset
    // inside the buffer, and a buffer Metal retains for the command buffer's lifetime.
    unsafe { command_encoder.setVertexBuffer_offset_atIndex(Some(buffer), offset, index) }
}

fn set_fragment_buffer(
    command_encoder: &RenderEncoderRef,
    index: usize,
    buffer: &ProtocolObject<dyn MTLBuffer>,
    offset: usize,
) {
    // SAFETY: See the note above the encoder helpers: a matching slot, an aligned offset
    // inside the buffer, and a buffer Metal retains for the command buffer's lifetime.
    unsafe { command_encoder.setFragmentBuffer_offset_atIndex(Some(buffer), offset, index) }
}

fn set_vertex_value<T>(command_encoder: &RenderEncoderRef, index: usize, value: &T) {
    // SAFETY: Metal copies `size_of::<T>()` bytes from the live value into a slot whose shader
    // argument has `T`'s layout.
    unsafe {
        command_encoder.setVertexBytes_length_atIndex(
            NonNull::from(value).cast(),
            mem::size_of::<T>(),
            index,
        )
    }
}

fn set_fragment_value<T>(command_encoder: &RenderEncoderRef, index: usize, value: &T) {
    // SAFETY: Metal copies `size_of::<T>()` bytes from the live value into a slot whose shader
    // argument has `T`'s layout.
    unsafe {
        command_encoder.setFragmentBytes_length_atIndex(
            NonNull::from(value).cast(),
            mem::size_of::<T>(),
            index,
        )
    }
}

fn set_fragment_slice<T>(command_encoder: &RenderEncoderRef, index: usize, values: &[T]) {
    // SAFETY: Metal copies the slice's exact byte length from live memory into a slot whose
    // shader argument is an array of `T`.
    unsafe {
        command_encoder.setFragmentBytes_length_atIndex(
            NonNull::from(values).cast(),
            mem::size_of_val(values),
            index,
        )
    }
}

fn set_fragment_texture(command_encoder: &RenderEncoderRef, index: usize, texture: &TextureRef) {
    // SAFETY: The slot is the texture argument the shader samples, and Metal retains the
    // texture until the command buffer completes.
    unsafe { command_encoder.setFragmentTexture_atIndex(Some(texture), index) }
}

/// Each instance emits two triangles sharing the top-right to bottom-left diagonal.
fn draw_unit_instances(command_encoder: &RenderEncoderRef, instances: Range<usize>) {
    // SAFETY: The shader derives all four corners from the vertex id.
    // Callers bind instance data covering the full base-instance range.
    unsafe {
        command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
            MTLPrimitiveType::TriangleStrip,
            0,
            4,
            instances.len(),
            instances.start,
        )
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
fn read_texture_to_image(texture: &TextureRef, opaque: bool) -> Result<BgraImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: width as usize,
            height: height as usize,
            depth: 1,
        },
    };
    // SAFETY: The texture is CPU-readable BGRA8 and `pixels` holds every row of the region.
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            NonNull::from(pixels.as_mut_slice()).cast(),
            bytes_per_row,
            region,
            0,
        );
    }

    if opaque {
        BgraImage::from_bgra(width, height, pixels)
    } else {
        BgraImage::from_premultiplied_bgra(width, height, pixels)
    }
}

fn pipeline_descriptor(
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
) -> Result<Retained<MTLRenderPipelineDescriptor>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(&vertex_fn));
    descriptor.setFragmentFunction(Some(&fragment_fn));
    Ok(descriptor)
}

fn new_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    descriptor: &MTLRenderPipelineDescriptor,
    label: &str,
) -> Result<MetalPipelineState> {
    device
        .newRenderPipelineStateWithDescriptor_error(descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

fn build_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
) -> Result<MetalPipelineState> {
    build_pipeline_state_with_blend(
        device,
        library,
        label,
        vertex_fn_name,
        fragment_fn_name,
        pixel_format,
        // The ordinary "over" blend. The shaders emit straight colour, so
        // `rgb = src * a + dst * (1 - a)` with `alpha = a + dst_a * (1 - a)` is
        // exactly premultiplied-over against the premultiplied drawable. The
        // alpha term only shows on a target that is not already opaque — a
        // layer that lets a native view beneath it show through, or a glass
        // window's translucent surfaces — where an additive destination
        // factor let a translucent surface over its own shadow saturate to
        // alpha 1 while its colour still carried only the surface's share:
        // the surface over black rather than over the page.
        MTLBlendFactor::One,
        MTLBlendFactor::OneMinusSourceAlpha,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_pipeline_state_with_blend(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    source_alpha_blend_factor: MTLBlendFactor,
    destination_alpha_blend_factor: MTLBlendFactor,
) -> Result<MetalPipelineState> {
    let descriptor = pipeline_descriptor(library, label, vertex_fn_name, fragment_fn_name)?;
    descriptor.setDepthAttachmentPixelFormat(DEPTH_FORMAT);
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(true);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
    // `(Zero, One)` keeps the destination alpha unchanged (glass content, so
    // its anti-aliased edge does not punch through the translucent glass
    // surface beneath it); `(One, OneMinusSourceAlpha)` is premultiplied-over.
    color_attachment.setSourceAlphaBlendFactor(source_alpha_blend_factor);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.setDestinationAlphaBlendFactor(destination_alpha_blend_factor);
    new_pipeline_state(device, &descriptor, label)
}

fn build_opaque_quads_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
) -> Result<MetalPipelineState> {
    let descriptor = pipeline_descriptor(library, label, vertex_fn_name, fragment_fn_name)?;
    descriptor.setDepthAttachmentPixelFormat(DEPTH_FORMAT);
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(false);
    new_pipeline_state(device, &descriptor, label)
}

/// The backdrop blur composite: dual-source blending, `source + destination
/// * (1 - source1.a)`, which with the fragment's outputs is
/// `mix(destination, frosted, coverage)` on every channel. The blurred region
/// replaces what was there, alpha included, so a frosted region over a
/// translucent window keeps the window's translucency instead of adding to it.
/// `None`, logged, on a device whose driver refuses the dual-source blend.
/// Like [`build_opaque_quads_pipeline_state`], leaving the color as it is.
fn build_depth_only_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
) -> Result<MetalPipelineState> {
    let descriptor = pipeline_descriptor(library, label, vertex_fn_name, fragment_fn_name)?;
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(false);
    color_attachment.setWriteMask(objc2_metal::MTLColorWriteMask::empty());
    descriptor.setDepthAttachmentPixelFormat(DEPTH_FORMAT);
    new_pipeline_state(device, &descriptor, label)
}

fn build_backdrop_blur_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    pixel_format: MTLPixelFormat,
) -> Result<Option<MetalPipelineState>> {
    let label = "backdrop_blurs";
    let descriptor = pipeline_descriptor(
        library,
        label,
        "backdrop_blur_vertex",
        "backdrop_blur_fragment",
    )?;
    descriptor.setDepthAttachmentPixelFormat(DEPTH_FORMAT);
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(true);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(MTLBlendFactor::One);
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSource1Alpha);
    color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSource1Alpha);

    Ok(new_pipeline_state(device, &descriptor, label)
        .map_err(|error| {
            log::error!("backdrop blurs are unavailable on this device: {error:#}");
        })
        .ok())
}

/// One of the backdrop blur passes: unblended, into a scratch texture, with
/// no depth attachment.
fn build_backdrop_blur_pass_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
) -> Result<MetalPipelineState> {
    let descriptor = pipeline_descriptor(
        library,
        label,
        "backdrop_blur_pass_vertex",
        fragment_fn_name,
    )?;
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(false);
    new_pipeline_state(device, &descriptor, label)
}

fn build_depth_stencil_state(
    device: &ProtocolObject<dyn MTLDevice>,
    compare: MTLCompareFunction,
    write_depth: bool,
) -> Result<MetalDepthStencilState> {
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(compare);
    descriptor.setDepthWriteEnabled(write_depth);
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("creating depth stencil state")
}

#[derive(Clone)]
struct BufferRegion {
    buffer: MetalBuffer,
    offset: usize,
}

// The atlas is already selected by the batch. Effects and transforms
// belong to the run, not to every plain glyph. The CPU scene remains the
// authority for replay, accessibility, clipping and hit testing.
#[repr(C)]
#[derive(Clone, Copy)]
struct MetalGlyph {
    tile: gpui::AtlasTile,
    bounds: Bounds<ScaledPixels>,
    content_mask: ContentMask<ScaledPixels>,
    color: gpui::Hsla,
    rounded_clip: u32,
    transform: u32,
    effect: u32,
    effect_kind: u32,
}

const _: () = assert!(mem::size_of::<MetalGlyph>() == 96);
const _: () = assert!(mem::offset_of!(MetalGlyph, rounded_clip) == 80);

/// A prefix map preserves every original batch boundary even when none
/// of its instances survive. No map is needed on full renders.
#[derive(Default)]
struct Selection {
    ends: Vec<usize>,
    indices: Vec<usize>,
}

impl Selection {
    fn new(len: usize, damage: Option<&[Bounds<DevicePixels>]>,
        mut bounds: impl FnMut(usize) -> Option<Bounds<ScaledPixels>>) -> Self {
        let Some(rects) = damage else { return Self::default() };
        let mut ends = Vec::with_capacity(len + 1);
        let mut indices = Vec::new();
        ends.push(0);
        for index in 0..len {
            // Keep transformed sprites and anything whose extent is unknown.
            // The scene has already expanded damage through every blur.
            if bounds(index).is_none_or(|extent| rects.iter().any(|rect| {
                extent.left().0 <= rect.right().0 as f32 + 1.
                    && extent.right().0 >= rect.left().0 as f32 - 1.
                    && extent.top().0 <= rect.bottom().0 as f32 + 1.
                    && extent.bottom().0 >= rect.top().0 as f32 - 1.
            })) {
                indices.push(index);
            }
            ends.push(indices.len());
        }
        Self { ends, indices }
    }

    fn range(&self, range: Range<usize>) -> Range<usize> {
        if self.ends.is_empty() { range } else { self.ends[range.start]..self.ends[range.end] }
    }

    fn index(&self, index: usize) -> usize {
        if self.ends.is_empty() { index } else { self.indices[index] }
    }
}

/// A single entry per renderer. Only build the prefix map once the damage
/// repeats often enough for [`Self::BUILT_AFTER`], so a moving transition pays
/// no per-glyph search.
/// The map selects indices only. Colours, sweep positions and transforms
/// always come from the current frame and the normal upload buffer.
#[derive(Default)]
struct GlyphCoverage {
    content: u64,
    glyph_count: usize,
    damage: Vec<Bounds<DevicePixels>>,
    /// How many frames in a row redrew just this.
    requests: u32,
    selection: Option<Selection>,
}

impl GlyphCoverage {
    /// A search costs more than uploading every glyph once. After a change,
    /// each of the other surfaces a window alternates between redraws the
    /// same once to catch up, and then never again.
    const BUILT_AFTER: u32 = 3;

    fn repeated(&mut self, scene: &Scene, damage: &[Bounds<DevicePixels>]) -> bool {
        let content = scene.content_id();
        if content == 0 || scene.monochrome_sprites.is_empty() {
            return false;
        }
        let glyph_count = scene.monochrome_sprites.len();
        if self.content == content && self.glyph_count == glyph_count && self.damage == damage {
            self.requests = self.requests.saturating_add(1);
            return self.requests >= Self::BUILT_AFTER;
        }
        self.requests = 1;
        self.content = content;
        self.glyph_count = glyph_count;
        self.damage.clear();
        self.damage.extend_from_slice(damage);
        self.selection = None;
        false
    }

    fn take_selection(&mut self, scene: &Scene) -> Selection {
        self.selection.take().unwrap_or_else(|| {
            let glyphs = &scene.monochrome_sprites;
            let selection = Selection::new(glyphs.len(), Some(&self.damage), |index| {
                let glyph = &glyphs[index];
                // A transition (pad) or time transform can move into a
                // previously empty region without changing the content id.
                (glyph.pad == 0 && glyph.effect.animation == 0 && glyph.transformation.is_unit())
                    .then_some(glyph.bounds)
            });
            // Dense uploads are faster as one contiguous copy.
            if selection.indices.len() * 2 > glyphs.len() {
                Selection::default()
            } else {
                selection
            }
        })
    }
}

/// One immutable upload for a plain text layer. Only a uniform integer
/// displacement is legal. The current scene still supplies the clip chain,
/// batch order, pointer targets and accessibility tree. Offsets are always
/// measured against the upload, never accumulated across frames.
struct GlyphLayer {
    glyphs: Vec<MetalGlyph>,
    region: BufferRegion,
}

impl GlyphLayer {
    fn displacement(&self, glyphs: &[gpui::MonochromeSprite]) -> Option<[f32; 2]> {
        if self.glyphs.len() != glyphs.len() {
            return None;
        }
        let delta = glyphs.first()?.bounds.origin - self.glyphs.first()?.bounds.origin;
        if delta.x.0.fract() != 0. || delta.y.0.fract() != 0. {
            return None;
        }
        self.glyphs.iter().zip(glyphs).all(|(old, new)| {
            old.bounds.origin + delta == new.bounds.origin && old.bounds.size == new.bounds.size
                && old.tile == new.tile && old.color == new.color
                && old.content_mask == new.content_mask && old.rounded_clip == new.rounded_clip
        }).then_some([delta.x.0, delta.y.0])
    }

    fn resolve(cache: &mut Option<Self>, device: &MetalDevice, scene: &Scene) -> Option<(BufferRegion, [f32; 2])> {
        let glyphs = &scene.monochrome_sprites;
        // Cap the experiment at 384 KiB each of Metal and host storage.
        if !(32..=4096).contains(&glyphs.len()) || glyphs.iter().any(|glyph| {
            glyph.effect.kind != 0 || glyph.transformation != gpui::TransformationMatrix::unit()
        }) {
            *cache = None;
            return None;
        }
        if let Some(layer) = cache.as_ref()
            && let Some(delta) = layer.displacement(glyphs)
        {
            if let Some(trace) = &scene.present_trace {
                trace.record(format_args!("layer reuse={} offset={delta:?}", glyphs.len()));
            }
            return Some((layer.region.clone(), delta));
        }
        let glyphs: Vec<_> = glyphs.iter().map(|glyph| MetalGlyph {
            tile: glyph.tile, bounds: glyph.bounds, content_mask: glyph.content_mask,
            color: glyph.color, rounded_clip: glyph.rounded_clip, transform: 0, effect: 0, effect_kind: 0,
        }).collect();
        let bytes = mem::size_of_val(glyphs.as_slice());
        // SAFETY: Metal copies the exact byte length of the nonempty array.
        // A command buffer retains its immutable resources through completion.
        let buffer = unsafe {
            device.newBufferWithBytes_length_options(
                NonNull::from(glyphs.first()?).cast(), bytes, MTLResourceOptions::empty(),
            )
        }?;
        if let Some(trace) = &scene.present_trace {
            trace.record(format_args!("layer upload={bytes}"));
        }
        let region = BufferRegion { buffer, offset: 0 };
        *cache = Some(Self { glyphs, region: region.clone() });
        Some((region, [0., 0.]))
    }
}

struct FrameInstances {
    glyph_offset: [f32; 2],
    glyph_effects: BufferRegion,
    glyph_transforms: BufferRegion,
    glyph_selection: Selection,
    image_selection: Selection,
    quad_selection: Selection,
    rounded_clips: BufferRegion,
    quads: BufferRegion,
    quad_indices: BufferRegion,
    shadows: BufferRegion,
    underlines: BufferRegion,
    monochrome_sprites: BufferRegion,
    polychrome_sprites: BufferRegion,
    surfaces: BufferRegion,
    native_views: BufferRegion,
    path_tiles: BufferRegion,
    path_curves: BufferRegion,
    path_paints: BufferRegion,
}

/// How many tiles the paths in `paths` were uploaded as.
/// Whether `batch` may draw in `region`. Only kinds a frame has many batches of
/// are looked through; the last painted first, as a composer lies at the end of
/// what is painted beneath it.
fn batch_may_reach(batch: &PrimitiveBatch, scene: &Scene, region: &Bounds<DevicePixels>) -> bool {
    let reaches = |bounds: &Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>| {
        // A pixel to spare, as `Selection` leaves.
        let within = |bounds: &Bounds<ScaledPixels>| {
            bounds.left().0 <= region.right().0 as f32 + 1.
                && bounds.right().0 >= region.left().0 as f32 - 1.
                && bounds.top().0 <= region.bottom().0 as f32 + 1.
                && bounds.bottom().0 >= region.top().0 as f32 - 1.
        };
        within(bounds) && within(&mask.bounds)
    };
    match batch {
        PrimitiveBatch::Quads { blended_range, .. } => {
            scene.blended_quad_indices[blended_range.clone()].iter().rev().any(|&index| {
                let quad = &scene.quads[index as usize];
                reaches(&quad.bounds, &quad.content_mask)
            })
        }
        PrimitiveBatch::MonochromeSprites { range, .. } => {
            scene.monochrome_sprites[range.clone()].iter().rev().any(|sprite| {
                !sprite.transformation.is_unit() || reaches(&sprite.bounds, &sprite.content_mask)
            })
        }
        PrimitiveBatch::PolychromeSprites { range, .. } => scene.polychrome_sprites[range.clone()]
            .iter()
            .rev()
            .any(|sprite| reaches(&sprite.bounds, &sprite.content_mask)),
        _ => true,
    }
}

fn path_tile_count(scene: &Scene, paths: &Range<usize>) -> usize {
    scene
        .paths
        .get(paths.clone())
        .map_or(0, |paths| paths.iter().map(|path| path.tile_count()).sum())
}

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

fn upload_frame_instances(
    scene: &Scene,
    writer: &mut InstanceBufferWriter,
    damage: Option<&[Bounds<DevicePixels>]>,
    layer: Option<(BufferRegion, [f32; 2])>,
    compact: bool,
    coverage: Option<Selection>,
) -> Result<FrameInstances> {
    let glyphs = &scene.monochrome_sprites;
    let identity = gpui::TransformationMatrix::unit();
    let glyph_selection = coverage.unwrap_or_else(|| {
        Selection::new(glyphs.len(), damage, |index| {
            let glyph = &glyphs[index];
            (glyph.transformation == identity).then_some(glyph.bounds)
        })
    });
    let images = &scene.polychrome_sprites;
    let image_selection = Selection::new(images.len(), damage, |index| Some(images[index].bounds));
    let blended = &scene.blended_quad_indices;
    let opaque = &scene.opaque_quad_indices;
    let quad_id = |index: usize| if index < blended.len() { blended[index] } else { opaque[index - blended.len()] };
    let quad_selection = Selection::new(blended.len() + opaque.len(), damage, |index| {
        Some(scene.quads[quad_id(index) as usize].bounds)
    });
    let mut effects = Vec::new();
    let mut transforms = Vec::new();
    let visible = glyph_selection.range(0..glyphs.len());
    let packed = visible.map(|position| {
        let glyph = &glyphs[glyph_selection.index(position)];
        let transform = if glyph.transformation == identity {
            0
        } else {
            if transforms.last() != Some(&glyph.transformation) {
                transforms.push(glyph.transformation);
            }
            transforms.len() as u32
        };
        let effect = if glyph.effect.kind == 0 {
            0
        } else {
            effects.push(glyph.effect);
            effects.len() as u32
        };
        MetalGlyph {
            tile: glyph.tile, bounds: glyph.bounds, content_mask: glyph.content_mask,
            color: glyph.color, rounded_clip: glyph.rounded_clip, transform,
            effect, effect_kind: glyph.effect.kind,
        }
    });
    let (monochrome_sprites, glyph_offset) = match layer {
        Some(layer) => layer,
        None if compact => (writer.write_iter(packed)?, [0., 0.]),
        None if !glyph_selection.ends.is_empty() => (writer.write_iter(glyph_selection.indices.iter().map(|&index| glyphs[index]))?, [0., 0.]),
        None => (writer.write(glyphs)?, [0., 0.]),
    };
    // Slots zero are sentinels. Bind a valid dummy buffer for Metal's
    // argument validation, without uploading a dummy per sprite.
    let glyph_effects = if effects.is_empty() { monochrome_sprites.clone() } else { writer.write(&effects)? };
    let glyph_transforms = if transforms.is_empty() { monochrome_sprites.clone() } else { writer.write(&transforms)? };
    let polychrome_sprites = if damage.is_none() { writer.write(images)? } else {
        writer.write_iter(image_selection.indices.iter().map(|&index| images[index]))?
    };
    let quad_indices = if damage.is_none() {
        writer.write_slices(&[blended, opaque])?
    } else {
        writer.write_iter(quad_selection.indices.iter().copied().map(quad_id))?
    };
    if let Some(trace) = &scene.present_trace {
        trace.record(format_args!("visible quads={} glyphs={} images={} effects={} transforms={}",
            quad_selection.range(0..blended.len() + opaque.len()).len(),
            glyph_selection.range(0..glyphs.len()).len(), image_selection.range(0..images.len()).len(),
            effects.len(), transforms.len()));
    }
    let mut path_paints = Vec::with_capacity(scene.paths.len());
    let mut path_curves = Vec::new();
    let mut path_tiles = Vec::new();
    for path in &scene.paths {
        path.append_to(&mut path_paints, &mut path_curves, &mut path_tiles);
    }
    Ok(FrameInstances {
        rounded_clips: if scene.rounded_clips.is_empty() {
            writer.write(&[gpui::RoundedClipNode::default()])?
        } else {
            writer.write(&scene.rounded_clips)?
        },
        quads: writer.write(&scene.quads)?,
        quad_indices,
        quad_selection,
        glyph_selection,
        image_selection,
        glyph_effects,
        glyph_transforms,
        glyph_offset,
        shadows: writer.write(&scene.shadows)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites,
        polychrome_sprites,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
            rounded_clip: surface.rounded_clip,
            clip_padding: 0,
        }))?,
        native_views: writer.write_iter(scene.native_views.iter().map(|native_view| {
            SurfaceBounds {
                bounds: native_view.bounds,
                content_mask: native_view.content_mask,
                rounded_clip: 0,
                clip_padding: 0,
            }
        }))?,
        path_tiles: writer.write(&path_tiles)?,
        path_curves: writer.write(&path_curves)?,
        path_paints: writer.write(&path_paints)?,
    })
}

/// Packs a frame's instance data into pooled Metal buffers.
/// When the current buffer runs out of room the writer moves on to a larger one.
struct InstanceBufferWriter {
    device: MetalDevice,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    /// Buffers the frame has finished with, and how many bytes each holds.
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
        minimum: usize,
    ) -> Result<Self> {
        let current = {
            let mut pool = pool.lock();
            if minimum > pool.buffer_size && minimum <= MAX_INSTANCE_BUFFER_SIZE {
                pool.reset(minimum.next_power_of_two());
            }
            pool.acquire(device, unified_memory)?
        };
        Ok(Self {
            device: device.retain(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        })
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(BufferRegion, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let region = BufferRegion {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // SAFETY: The aligned reservation lies within this frame's exclusively owned buffer and
        // does not overlap prior writes.
        let values = unsafe {
            let start = self
                .current
                .metal_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((region, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<BufferRegion> {
        let (region, destination) = self.allocate::<T>(values.len())?;
        // SAFETY: The disjoint source and destination hold the same number of T values, and the
        // destination stays MaybeUninit.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(region)
    }

    /// Packs several slices end to end into a single reservation, so the shader
    /// can index across all of them with one binding.
    fn write_slices<T>(&mut self, slices: &[&[T]]) -> Result<BufferRegion> {
        let count = slices.iter().map(|slice| slice.len()).sum();
        let (region, destination) = self.allocate::<T>(count)?;
        let mut written = 0;
        for slice in slices {
            // SAFETY: The reservation holds `count` values, the sum of every slice's length, so
            // this slice fits after the ones already written, and source and destination are
            // disjoint.
            unsafe {
                ptr::copy_nonoverlapping(
                    slice.as_ptr(),
                    destination.as_mut_ptr().add(written).cast::<T>(),
                    slice.len(),
                );
            }
            written += slice.len();
        }
        Ok(region)
    }

    fn write_iter<T>(&mut self, values: impl ExactSizeIterator<Item = T>) -> Result<BufferRegion> {
        let (region, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(region)
    }

    /// Replaces the current buffer with one large enough for a `required`-byte reservation.
    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory)?;
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    /// Flushes the frame's writes and returns the buffer worth recycling.
    fn finish(self) -> InstanceBuffer {
        let Self {
            pool,
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;
        let written: usize = filled.iter().map(|(_, written)| *written).sum();
        pool.lock().record_frame_usage(written + offset);

        if !unified_memory {
            let buffers = filled
                .iter()
                .map(|(buffer, written)| (buffer, *written))
                .chain([(&current, offset)]);
            for (buffer, written) in buffers {
                // An allocation larger than the whole buffer retires it before
                // anything has been written to it.
                if written == 0 {
                    continue;
                }
                buffer.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: written,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

#[repr(C)]
enum ShadowInputIndex {
    Shadows = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum BackdropBlurInputIndex {
    Blurs = 1,
    ViewportSize = 2,
    Pass = 3,
    Blurred = 4,
}

#[repr(C)]
enum BackdropBlurPassInputIndex {
    Pass = 1,
    Taps = 2,
    Source = 3,
}

#[repr(C)]
enum QuadInputIndex {
    Quads = 1,
    ViewportSize = 2,
    QuadIndices = 3,
}

#[repr(C)]
enum UnderlineInputIndex {
    Underlines = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Sprites = 1,
    ViewportSize = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
    Effects = 5,
    Transforms = 6,
    LayerOffset = 7,
}

#[repr(C)]
enum SurfaceInputIndex {
    Surfaces = 1,
    ViewportSize = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum PathTileInputIndex {
    Tiles = 1,
    Curves = 2,
    Paints = 3,
    ViewportSize = 4,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub rounded_clip: u32,
    pub clip_padding: u32,
}

#[cfg(any(test, feature = "headless-renderer"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
    /// Frames submitted by `render_scene` whose GPU time hasn't been read yet,
    /// in submission order.
    #[cfg(feature = "bench-support")]
    pending_frames: std::collections::VecDeque<MetalCommandBuffer>,
    #[cfg(feature = "bench-support")]
    gpu_frame_times: Vec<Duration>,
}

#[cfg(feature = "bench-support")]
impl MetalHeadlessRenderer {
    /// Reads the GPU time of each pending frame that has finished, so the
    /// pending queue doesn't keep growing across a long measurement.
    fn collect_completed_frames(&mut self) -> Result<()> {
        while let Some(command_buffer) = self.pending_frames.front() {
            match command_buffer.status() {
                MTLCommandBufferStatus::Completed => {
                    let start = command_buffer.GPUStartTime();
                    let end = command_buffer.GPUEndTime();
                    // Metal leaves GPUStartTime at 0.0 when GPU timing data is unavailable.
                    if start > 0.0 && end >= start {
                        self.gpu_frame_times
                            .push(Duration::from_secs_f64(end - start));
                    }
                }
                MTLCommandBufferStatus::Error => {
                    let error = command_buffer
                        .error()
                        .map(|error| error.to_string())
                        .unwrap_or_default();
                    self.pending_frames.pop_front();
                    anyhow::bail!("Metal command buffer failed: {error}");
                }
                _ => break,
            }
            self.pending_frames.pop_front();
        }
        Ok(())
    }
}

/// Fails unless Metal can create a render target of `size`.
#[cfg(any(test, feature = "headless-renderer"))]
fn check_render_target_size(size: Size<DevicePixels>) -> Result<()> {
    use crate::metal_atlas::MAX_TEXTURE_SIZE;

    let Size { width, height } = size;
    anyhow::ensure!(
        width.0 > 0
            && height.0 > 0
            && width <= MAX_TEXTURE_SIZE.width
            && height <= MAX_TEXTURE_SIZE.height,
        "can't render into a {width:?} by {height:?} target, the most is {MAX_TEXTURE_SIZE:?}"
    );
    Ok(())
}

#[cfg(any(test, feature = "headless-renderer"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Result<Self> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        Ok(Self {
            renderer,
            #[cfg(feature = "bench-support")]
            pending_frames: std::collections::VecDeque::new(),
            #[cfg(feature = "bench-support")]
            gpu_frame_times: Vec::new(),
        })
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<BgraImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        let command_buffer = self.renderer.render_scene(scene, size)?;
        #[cfg(feature = "bench-support")]
        {
            self.pending_frames.push_back(command_buffer);
            self.collect_completed_frames()?;
        }
        #[cfg(not(feature = "bench-support"))]
        drop(command_buffer);
        Ok(())
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        for command_buffer in &self.pending_frames {
            command_buffer.waitUntilCompleted();
        }
        self.collect_completed_frames()?;
        Ok(gpui::GpuStats {
            frame_times: mem::take(&mut self.gpu_frame_times),
            ..Default::default()
        })
    }
}

#[cfg(all(test, feature = "bench-support"))]
mod gpu_stats_tests {
    use super::MetalHeadlessRenderer;
    use gpui::{
        Bounds, ContentMask, DevicePixels, PlatformHeadlessRenderer as _, Point, ScaledPixels,
        Scene, size,
    };

    #[test]
    fn headless_renderer_times_each_rendered_frame_on_the_gpu() -> anyhow::Result<()> {
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.finish();

        let mut renderer = MetalHeadlessRenderer::new()?;
        for _ in 0..3 {
            renderer.render_scene(&scene, size(DevicePixels(32), DevicePixels(32)))?;
        }
        // A frame read back is not one the benchmark submitted.
        renderer.render_scene_to_image(&scene, size(DevicePixels(32), DevicePixels(32)))?;

        assert_eq!(renderer.take_gpu_stats()?.frame_times.len(), 3);
        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }
}
/// The ordinary blend must be premultiplied-over in alpha as well as colour.
/// Over a transparent target (a layer showing a native view beneath it, a
/// glass window's translucent surfaces) an additive destination alpha
/// saturates the alpha of stacked translucent primitives while their colour
/// still carries only their own share, so the composited pixel reads as the
/// top surface over black, darker and less see-through than intended.
/// Reads rendered pixels back in the channel order the tests are written in.
#[cfg(test)]
mod readback {
    use gpui::BgraImage;

    pub(super) trait ReadBack {
        fn get_pixel(&self, x: u32, y: u32) -> image::Rgba<u8>;
        fn dimensions(&self) -> (u32, u32);
    }

    impl ReadBack for BgraImage {
        fn get_pixel(&self, x: u32, y: u32) -> image::Rgba<u8> {
            let (width, _) = self.dimensions();
            let [blue, green, red, alpha] = self.pixels()[(y * width + x) as usize];
            image::Rgba([red, green, blue, alpha])
        }

        fn dimensions(&self) -> (u32, u32) {
            let size = self.size();
            (size.width.0 as u32, size.height.0 as u32)
        }
    }

    pub(super) fn rgba_image(image: BgraImage) -> image::RgbaImage {
        let (width, height) = image.dimensions();
        image::RgbaImage::from_fn(width, height, |x, y| image.get_pixel(x, y))
    }
}

#[cfg(test)]
mod alpha_blend_tests {
    use super::readback::ReadBack as _;
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{
        Background, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, Point, Quad,
        ScaledPixels, Scene,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    const EXTENT: f32 = 64.;

    fn translucent_quad(order: u32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: ScaledPixels(0.),
                y: ScaledPixels(0.),
            },
            size: gpui::size(ScaledPixels(EXTENT), ScaledPixels(EXTENT)),
        };
        Quad {
            rounded_clip: 0,
            clip_padding: 0,
            order,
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
    fn translucent_quads_over_a_transparent_target_composite_as_over() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);

        // A half-transparent black "shadow" with a half-transparent white
        // surface over it, the way a popup's box shadow sits under its fill.
        let mut scene = Scene::default();
        scene
            .quads
            .push(translucent_quad(0, Hsla::black().opacity(0.5)));
        scene
            .quads
            .push(translucent_quad(1, Hsla::white().opacity(0.5)));
        scene.finish();

        let image = renderer
            .render_scene_to_image(
                &scene,
                gpui::size(DevicePixels(EXTENT as i32), DevicePixels(EXTENT as i32)),
            )
            .expect("headless render succeeds");
        let pixel = image.get_pixel(EXTENT as u32 / 2, EXTENT as u32 / 2);

        // Premultiplied over: colour 0.5 (the white surface's own share), alpha
        // 0.5 + 0.5 * (1 - 0.5) = 0.75. The additive blend produced alpha 1.0
        // for the same colour: white at half strength over black, opaque.
        // The readback divides the colour by that alpha.
        let expected_alpha = (0.75 * 255.0f32).round() as i32;
        let expected_color = (0.5 / 0.75 * 255.0f32).round() as i32;
        assert!(
            (pixel[3] as i32 - expected_alpha).abs() <= 2,
            "alpha must be the over-composite of the two quads, got {pixel:?}"
        );
        assert!(
            (0..3).all(|channel| (pixel[channel] as i32 - expected_color).abs() <= 2),
            "colour must be the white surface's share, unpremultiplied, got {pixel:?}"
        );
    }
}

/// A native view sits beneath the layer and shows through the rect the scene
/// names: what was painted before it is erased there, down to a transparent
/// pixel, and what was painted after it covers it, including an opaque quad
/// the depth prepass drew before the rect was erased.
#[cfg(test)]
mod native_view_tests {
    use super::readback::ReadBack as _;
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{
        Background, Bounds, ContentMask, Corners, DevicePixels, Edges, HitboxId, Hsla,
        NativeViewId, PaintNativeView, Point, Quad, ScaledPixels, Scene,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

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
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        )))
        .expect("creating a headless Metal renderer");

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

        let image = renderer
            .render_scene_to_image(
                &scene,
                gpui::size(DevicePixels(EXTENT as i32), DevicePixels(EXTENT as i32)),
            )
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
}

#[cfg(test)]
mod submission_retention_tests {
    use super::{InFlightSubmission, InstanceBufferPool, MAX_UNFINISHED_SUBMISSIONS, MetalRenderer};
    use gpui::{PlatformAtlas, PresentOutcome, Scene};
    use parking_lot::Mutex;
    use std::{
        cell::Cell,
        sync::{Arc, atomic::{AtomicU32, Ordering}},
    };

    #[test]
    fn unfinished_callbacks_hold_capacity_until_they_return_resources() {
        let unfinished = Arc::new(AtomicU32::new(0));
        let mut submissions = Vec::new();
        for _ in 0..MAX_UNFINISHED_SUBMISSIONS {
            submissions.push(InFlightSubmission::try_acquire(&unfinished).expect("capacity"));
        }
        assert!(InFlightSubmission::try_acquire(&unfinished).is_none());
        let callback = Cell::new(submissions.pop());
        assert!(InFlightSubmission::try_acquire(&unfinished).is_none());
        drop(callback.take());
        let replacement = InFlightSubmission::try_acquire(&unfinished).expect("returned capacity");
        drop(callback.take());
        assert_eq!(unfinished.load(Ordering::Relaxed), MAX_UNFINISHED_SUBMISSIONS);
        drop(replacement);
        drop(submissions);
        assert_eq!(unfinished.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn abandoned_submission_and_callback_return_capacity() {
        let unfinished = Arc::new(AtomicU32::new(0));
        let abandoned = InFlightSubmission::try_acquire(&unfinished);
        drop(abandoned);
        assert_eq!(unfinished.load(Ordering::Relaxed), 0);
        let callback = Cell::new(InFlightSubmission::try_acquire(&unfinished));
        drop(callback);
        assert_eq!(unfinished.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn full_submission_queue_defers_before_acquiring_a_drawable_or_rendering() {
        if objc2_metal::MTLCreateSystemDefaultDevice().is_none() {
            return;
        }
        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_drawable_backed(Arc::clone(&pool), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(gpui::size(gpui::DevicePixels(64), gpui::DevicePixels(64)));
        let submissions: Vec<_> = (0..MAX_UNFINISHED_SUBMISSIONS)
            .map(|_| InFlightSubmission::try_acquire(&renderer.unfinished_submissions))
            .collect();
        let atlas_frame = renderer.sprite_atlas.frame_index();
        assert!(!renderer.can_draw());
        assert_eq!(renderer.draw(&Scene::default()).outcome, PresentOutcome::Deferred);
        assert!(pool.lock().buffers.is_empty());
        assert_eq!(renderer.sprite_atlas.frame_index(), atlas_frame);
        for _ in 1..super::MAX_CONSECUTIVE_DEFERRED_PRESENTS {
            assert_eq!(renderer.draw(&Scene::default()).outcome, PresentOutcome::Deferred);
        }
        assert_eq!(renderer.draw(&Scene::default()).outcome, PresentOutcome::Dropped);
        assert!(!renderer.can_draw(), "dropping the frame must not retire retained resources");
        drop(submissions);
        assert!(renderer.can_draw());
    }
}

#[cfg(test)]
mod instance_buffer_pool_tests {
    use objc2_metal::{MTLDevice as _};
    use super::{
        INSTANCE_BUFFER_FLOOR_SIZE, INSTANCE_BUFFER_SHRINK_AFTER_FRAMES, InstanceBufferPool,
    };
    use gpui::RenderMemoryGauge;

    fn pool_at(buffer_size: usize) -> InstanceBufferPool {
        let mut pool = InstanceBufferPool::default();
        pool.reset(buffer_size);
        pool
    }

    /// The pool reports the buffers waiting in it — not the ones a frame has
    /// out — and a size change retires the old ones from the report too.
    #[test]
    fn pooled_buffers_are_reported_to_the_render_memory_gauges() {
        let Some(device) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return;
        };
        let unified = device.hasUnifiedMemory();
        let gauge = RenderMemoryGauge::InstanceBuffers;
        let floor = INSTANCE_BUFFER_FLOOR_SIZE as u64;
        let mut pool = pool_at(INSTANCE_BUFFER_FLOOR_SIZE);
        assert_eq!(pool.render_memory.published(gauge), 0);

        let first = pool.acquire(&device, unified).expect("allocating an instance buffer");
        let second = pool.acquire(&device, unified).expect("allocating an instance buffer");
        assert_eq!(pool.render_memory.published(gauge), 0);

        pool.release(first);
        assert_eq!(pool.render_memory.published(gauge), floor);
        assert!(gpui::render_memory_gauges().instance_buffer_bytes >= floor);

        // Growing drops the idle buffers of the old size, and one of that size
        // coming back is dropped rather than pooled.
        pool.reset(INSTANCE_BUFFER_FLOOR_SIZE * 2);
        assert_eq!(pool.render_memory.published(gauge), 0);
        pool.release(second);
        assert_eq!(pool.render_memory.published(gauge), 0);

        let third = pool.acquire(&device, unified).expect("allocating an instance buffer");
        pool.release(third);
        assert_eq!(pool.render_memory.published(gauge), floor * 2);
    }

    #[test]
    fn small_frames_pool_only_the_buffers_they_need() -> anyhow::Result<()> {
        use objc2_metal::MTLResource as _;
        let Some(device) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return Ok(());
        };
        let mut pool = InstanceBufferPool::default();
        let unified = device.hasUnifiedMemory();
        let mut bytes = 0;
        let mut frames = Vec::new();
        for _ in 0..3 {
            let buffer = pool.acquire(&device, unified)?;
            bytes += buffer.metal_buffer.allocatedSize();
            frames.push(buffer);
        }
        println!("three small Metal buffers allocated {bytes} bytes");
        for buffer in frames {
            pool.release(buffer);
        }
        assert!(pool.render_memory.published(RenderMemoryGauge::InstanceBuffers) <= 3 * 128 * 1024);

        let pool = std::sync::Arc::new(parking_lot::Mutex::new(pool));
        for (bytes, expected) in [(155_248, 256 * 1024), (264_560, 512 * 1024), (1_500_000, 2 * 1024 * 1024)] {
            let mut writer = super::InstanceBufferWriter::new(&device, &pool, unified, bytes)?;
            assert_eq!(writer.current.size, expected);
            writer.allocate::<u8>(bytes)?;
            assert!(writer.filled.is_empty());
            let buffer = writer.finish();
            pool.lock().release(buffer);
        }
        Ok(())
    }

    /// One large frame inside the window — a big window drawing once while a
    /// small one animates — keeps the buffer at its size.
    #[test]
    fn a_single_large_frame_in_the_window_vetoes_the_shrink() {
        let size = INSTANCE_BUFFER_FLOOR_SIZE * 4;
        let mut pool = pool_at(size);
        for frame in 0..INSTANCE_BUFFER_SHRINK_AFTER_FRAMES * 3 {
            let used = if frame % INSTANCE_BUFFER_SHRINK_AFTER_FRAMES == 7 {
                size * 3 / 4
            } else {
                1024
            };
            pool.record_frame_usage(used);
            assert_eq!(pool.buffer_size, size, "frame {frame} shrank the buffer");
        }
    }

    /// A whole window of small frames halves it, and it never goes below the floor.
    #[test]
    fn a_window_of_small_frames_halves_the_buffer_down_to_the_floor() {
        let size = INSTANCE_BUFFER_FLOOR_SIZE * 4;
        let mut pool = pool_at(size);
        for _ in 0..INSTANCE_BUFFER_SHRINK_AFTER_FRAMES {
            pool.record_frame_usage(1024);
        }
        assert_eq!(pool.buffer_size, size / 2);
        for _ in 0..INSTANCE_BUFFER_SHRINK_AFTER_FRAMES * 4 {
            pool.record_frame_usage(1024);
        }
        assert_eq!(pool.buffer_size, INSTANCE_BUFFER_FLOOR_SIZE);
    }
}

#[cfg(test)]
mod render_memory_tests {
    use objc2_metal::{MTLResource as _};
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{DevicePixels, RenderMemoryGauge};
    use parking_lot::Mutex;
    use std::sync::Arc;

    fn headless() -> MetalRenderer {
        MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default()))).expect("creating a headless Metal renderer")
    }

    /// A renderer reports the depth attachment it holds, follows it as it is
    /// released, and the process-wide gauge carries at least what it reports.
    #[test]
    fn a_renderer_reports_the_depth_attachment_it_holds() {
        let gauge = RenderMemoryGauge::DepthTextures;
        let full_screen = gpui::size(DevicePixels(3456), DevicePixels(2168));
        let mut renderer = headless();
        assert_eq!(renderer.render_memory.published(gauge), 0);

        renderer.update_drawable_size(full_screen);
        renderer.publish_depth_memory();
        let held = renderer
            .depth_texture
            .as_ref()
            .map_or(0, |texture| texture.allocatedSize() as u64);
        if !renderer.is_apple_gpu {
            // A private texture: two bytes per pixel, never tile memory.
            assert!(
                held >= 3456 * 2168 * 2,
                "a 16-bit private depth texture at 3456x2168 holds ~15 MB, got {held}"
            );
        }
        println!(
            "depth attachment at {}x{}: {} bytes ({:?})",
            full_screen.width.0,
            full_screen.height.0,
            held,
            renderer.depth_texture.as_ref().map(|texture| texture.storageMode()),
        );
        assert_eq!(renderer.render_memory.published(gauge), held);
        assert!(gpui::render_memory_gauges().depth_texture_bytes >= held);

        // A hidden window's release is seen without a draw.
        renderer.release_intermediate_textures();
        assert_eq!(renderer.render_memory.published(gauge), 0);
    }
}

/// The stripe pattern (tag 4) reads its colour from the solid slot the
/// vertex stage prepares, and that stage only prepared it for the solid,
/// pattern-slash and checkerboard tags, so every stripe fill sampled an
/// unset colour. Each backend's shader mirrors this branch by hand.
#[cfg(test)]
mod stripe_pattern_tests {
    use super::readback::ReadBack as _;
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{
        Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, Point, Quad, ScaledPixels, Scene,
        pattern_stripe,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    #[test]
    fn stripes_are_painted_in_their_configured_color() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);

        let extent = 32.;
        let bounds = Bounds {
            origin: Point {
                x: ScaledPixels(0.),
                y: ScaledPixels(0.),
            },
            size: gpui::size(ScaledPixels(extent), ScaledPixels(extent)),
        };
        let mut scene = Scene::default();
        scene.quads.push(Quad {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            border_style: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            // 8px white stripes with 8px gaps, along the X axis.
            background: pattern_stripe(Hsla::white(), 8., 8.),
            border_color: Hsla::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        });
        scene.finish();

        let image = renderer
            .render_scene_to_image(
                &scene,
                gpui::size(DevicePixels(extent as i32), DevicePixels(extent as i32)),
            )
            .expect("headless render succeeds");

        let column = extent as u32 / 2;
        let lit_rows = (0..extent as u32)
            .filter(|&row| image.get_pixel(column, row)[3] > 200)
            .count();
        let dark_rows = (0..extent as u32)
            .filter(|&row| image.get_pixel(column, row)[3] < 30)
            .count();
        assert!(
            lit_rows >= 12 && dark_rows >= 12,
            "expected about half the rows striped white and half clear, got {lit_rows} lit and {dark_rows} clear"
        );
        let lit = (0..extent as u32)
            .map(|row| image.get_pixel(column, row))
            .find(|pixel| pixel[3] > 200)
            .expect("at least one striped row");
        assert!(
            lit[0] > 200 && lit[1] > 200 && lit[2] > 200,
            "the stripe must carry the configured white, got {lit:?}"
        );
    }
}

/// A window that lives through a display or backing change can keep
/// intermediate textures (depth above all) sized for a stale drawable, and a
/// mismatched depth attachment makes every depth test undefined — observed
/// live as translucent overlays losing their fill in aged windows while fresh
/// windows rendered correctly. `render_frame` must heal the mismatch instead
/// of rendering through it.
#[cfg(test)]
mod stale_texture_healing_tests {
    use objc2_metal::{MTLBlitCommandEncoder as _, MTLCommandBuffer as _, MTLCommandEncoder as _, MTLResource as _, MTLTexture as _};
    use super::readback::ReadBack as _;
    use super::{InstanceBufferPool, MetalRenderer, read_texture_to_image};
    use gpui::{
        Background, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, Point, Quad,
        ScaledPixels, Scene,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    pub(super) fn solid_quad_scene(extent: f32) -> Scene {
        let mut scene = Scene::default();
        let bounds = Bounds {
            origin: Point {
                x: ScaledPixels(0.),
                y: ScaledPixels(0.),
            },
            size: gpui::size(ScaledPixels(extent), ScaledPixels(extent)),
        };
        scene.quads.push(Quad {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            border_style: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: Background::from(Hsla::red()),
            border_color: Hsla::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        });
        scene.finish();
        scene
    }

    #[test]
    fn render_frame_heals_stale_intermediate_textures() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");

        // Size the intermediate textures for a small drawable.
        let small = gpui::size(DevicePixels(64), DevicePixels(64));
        let scene = solid_quad_scene(256.);
        renderer
            .render_scene_to_image(&scene, small)
            .expect("small render succeeds");

        // Now render a bigger drawable through `render_frame` directly, the
        // way a window draw does — without anything resizing the textures
        // first. Before the healing check this pairs a 128x128 color target
        // with a 64x64 depth texture.
        let large = gpui::size(DevicePixels(128), DevicePixels(128));
        let descriptor = super::texture_descriptor(
            large.width.0 as usize,
            large.height.0 as usize,
            objc2_metal::MTLPixelFormat::BGRA8Unorm,
            objc2_metal::MTLStorageMode::Managed,
            objc2_metal::MTLTextureUsage::RenderTarget | objc2_metal::MTLTextureUsage::ShaderRead,
        );
        let target = super::new_texture(&renderer.device, &descriptor, "test target").expect("allocating a test target");

        let command_buffer = renderer
            .render_frame(&scene, &target, large, None, None)
            .expect("stale-texture render heals and succeeds");
        if !renderer.is_unified_memory {
            let blit = command_buffer
                .blitCommandEncoder()
                .expect("creating a blit encoder");
            blit.synchronizeResource(objc2::runtime::ProtocolObject::from_ref(&*target));
            blit.endEncoding();
        }
        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        let depth_texture = renderer
            .depth_texture
            .as_ref()
            .expect("depth texture recreated");
        assert_eq!(
            (depth_texture.width(), depth_texture.height()),
            (large.width.0 as usize, large.height.0 as usize),
            "healing must resize the depth texture to the drawable"
        );

        let image = read_texture_to_image(&target, false).expect("read back");
        let center = image.get_pixel(64, 64);
        assert!(
            center[0] > 200 && center[1] < 60 && center[2] < 60,
            "the opaque red quad must survive the healed render, got {center:?}"
        );
    }

    /// An occluded window releases its drawable-sized intermediate textures,
    /// keeps them released across drawable-size updates, and rebuilds them on
    /// the next draw — without that rebuild registering as a stale-texture
    /// heal. Also prints the device-side bytes they hold for a retina
    /// full-screen drawable.
    #[test]
    fn release_intermediate_textures_reclaims_device_memory_until_next_draw() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        const MB: u64 = 1024 * 1024;

        let full_screen = gpui::size(DevicePixels(3456), DevicePixels(2168));
        // The texture's own size and lifetime: what the device has allocated
        // in all moves with every other test that draws.
        let (held, texture) = objc2::rc::autoreleasepool(|_| {
            renderer.update_drawable_size(full_screen);
            let texture = renderer.depth_texture.as_ref().expect("a depth texture for the drawable");
            (texture.allocatedSize() as u64, objc2::rc::Weak::from_retained(texture))
        });
        objc2::rc::autoreleasepool(|_| renderer.release_intermediate_textures());
        assert!(renderer.depth_texture.is_none());
        println!(
            "intermediate textures for {}x{}: held {}MB",
            full_screen.width.0,
            full_screen.height.0,
            held / MB,
        );
        assert!(texture.load().is_none(), "release must give back the intermediate textures");
        if renderer.is_apple_gpu {
            assert_eq!(held, 0, "tile-memory depth holds no device memory");
        }

        // A drawable-size update while occluded must not rebuild them.
        renderer.update_drawable_size(gpui::size(DevicePixels(1728), DevicePixels(1084)));
        assert!(
            renderer.depth_texture.is_none(),
            "resizing while released must keep the textures dropped"
        );

        // The next draw rebuilds them at the drawable's size, silently.
        let heals_before = renderer.stale_texture_heals;
        let small = gpui::size(DevicePixels(64), DevicePixels(64));
        renderer
            .render_scene_to_image(&solid_quad_scene(32.), small)
            .expect("render after release succeeds");
        let depth_texture = renderer
            .depth_texture
            .as_ref()
            .expect("depth texture rebuilt by the draw");
        assert_eq!(
            (depth_texture.width(), depth_texture.height()),
            (small.width.0 as usize, small.height.0 as usize)
        );
        assert!(!renderer.intermediate_textures_released);
        assert_eq!(
            renderer.stale_texture_heals, heals_before,
            "a rebuild after release is not a stale-texture heal"
        );
    }

    /// A square of `extent` at (`origin`, `origin`), clipped to a `mask` by
    /// `mask` square at the window's origin.
    fn square_path(origin: f32, extent: f32, color: Hsla, mask: f32) -> gpui::PaintedPath {
        use gpui::{PathBuilder, px};
        let corner = |x: f32, y: f32| Point { x: px(x), y: px(y) };
        let mut builder = PathBuilder::fill();
        builder.move_to(corner(origin, origin));
        builder.line_to(corner(origin + extent, origin));
        builder.line_to(corner(origin + extent, origin + extent));
        builder.line_to(corner(origin, origin + extent));
        builder.close();
        let path = builder.build().expect("a square is a valid path");
        gpui::PaintedPath::new(
            path,
            1.,
            ContentMask {
                bounds: Bounds {
                    origin: corner(0., 0.),
                    size: gpui::size(px(mask), px(mask)),
                },
            },
            Background::from(color),
        )
    }

    fn white_quad(origin: f32, extent: f32) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: ScaledPixels(origin),
                y: ScaledPixels(origin),
            },
            size: gpui::size(ScaledPixels(extent), ScaledPixels(extent)),
        };
        Quad {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            border_style: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: Background::from(Hsla::white()),
            border_color: Hsla::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    fn path_batches(scene: &Scene) -> usize {
        scene
            .batches()
            .filter(|batch| matches!(batch, gpui::PrimitiveBatch::Paths(_)))
            .count()
    }

    /// A path fills what its curves enclose and nothing else, inside its
    /// content mask, in the frame's one render pass.
    #[test]
    fn a_path_fills_its_interior_inside_its_content_mask() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);
        let size = gpui::size(DevicePixels(64), DevicePixels(64));
        let mut scene = Scene::default();
        // A 40 by 40 square at (8, 8), of which the mask keeps the first 32
        // pixels on each axis.
        scene.insert_primitive(square_path(8., 40., Hsla::red(), 32.));
        scene.finish();

        let image = renderer
            .render_scene_to_image(&scene, size)
            .expect("path render succeeds");
        let inside = image.get_pixel(20, 20);
        assert!(
            inside[0] > 200 && inside[1] < 60 && inside[2] < 60 && inside[3] > 200,
            "the interior is the fill colour, got {inside:?}"
        );
        for (x, y, what) in [
            (4, 20, "left of the path"),
            (20, 4, "above the path"),
            (40, 20, "inside the path but right of its mask"),
            (20, 40, "inside the path but below its mask"),
            (56, 56, "beyond the path"),
        ] {
            let pixel = image.get_pixel(x, y);
            assert_eq!(pixel[3], 0, "{what} must stay clear, got {pixel:?}");
        }
        if renderer.is_apple_gpu {
            assert_eq!(
                renderer
                    .depth_texture
                    .as_ref()
                    .map(|texture| texture.storageMode()),
                Some(objc2_metal::MTLStorageMode::Memoryless),
                "a frame with paths renders through tile-memory depth"
            );
        }
    }

    /// Draw orders come from overlap: a quad overlapping the first path
    /// draws above it, and the second path overlapping that quad draws above
    /// both, which forces two path batches with the quad between them. Each
    /// batch draws its own tiles, and the later one wins where they overlap,
    /// exactly as painter's order says.
    #[test]
    fn overlapping_path_batches_draw_in_paint_order() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let size = gpui::size(DevicePixels(128), DevicePixels(128));
        let mut scene = Scene::default();
        scene.insert_primitive(square_path(0., 40., Hsla::red(), 64.));
        scene.insert_primitive(white_quad(30., 4.));
        scene.insert_primitive(square_path(24., 40., Hsla::blue(), 64.));
        scene.finish();
        assert_eq!(path_batches(&scene), 2, "the scene must produce two path batches");

        let image = renderer
            .render_scene_to_image(&scene, size)
            .expect("render succeeds");
        let red_only = image.get_pixel(8, 8);
        assert!(
            red_only[0] > 200 && red_only[2] < 60,
            "the first batch's own region must be red, got {red_only:?}"
        );
        let overlap = image.get_pixel(38, 38);
        assert!(
            overlap[2] > 200 && overlap[0] < 60,
            "the later batch must win in the overlap, got {overlap:?}"
        );
        let blue_only = image.get_pixel(56, 56);
        assert!(
            blue_only[2] > 200 && blue_only[0] < 60,
            "the second batch's own region must be blue, got {blue_only:?}"
        );
    }

    /// Every path batch draws the tiles of its own paths out of the one tile
    /// buffer the frame uploads, however many batches the frame splits into.
    #[test]
    fn many_path_batches_each_draw_their_own_tiles() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);
        let size = gpui::size(DevicePixels(64), DevicePixels(64));
        // Each quad overlaps the path before it and the path after it
        // overlaps the quad, so every path lands in its own batch.
        let mut scene = Scene::default();
        for index in 0..8 {
            let origin = index as f32 * 2.;
            scene.insert_primitive(square_path(origin, 40., Hsla::red(), 64.));
            scene.insert_primitive(white_quad(origin + 30., 4.));
        }
        scene.finish();
        assert_eq!(path_batches(&scene), 8);

        let image = renderer
            .render_scene_to_image(&scene, size)
            .expect("render succeeds");
        let inside = image.get_pixel(20, 20);
        assert!(inside[0] > 200 && inside[2] < 60, "got {inside:?}");
        // The first path alone covers the top-left corner, the last alone
        // reaches (53, 53), and only the last quad has no path above it.
        let first_only = image.get_pixel(1, 1);
        assert!(first_only[0] > 200 && first_only[2] < 60, "got {first_only:?}");
        let last_only = image.get_pixel(52, 52);
        assert!(last_only[0] > 200 && last_only[2] < 60, "got {last_only:?}");
        let covered_quad = image.get_pixel(31, 31);
        assert!(
            covered_quad[0] > 200 && covered_quad[2] < 60,
            "a path painted after a quad covers it, got {covered_quad:?}"
        );
        let last_quad = image.get_pixel(46, 46);
        assert!(
            last_quad[0] > 200 && last_quad[1] > 200 && last_quad[2] > 200,
            "the last quad has nothing above it, got {last_quad:?}"
        );
        let outside = image.get_pixel(60, 60);
        assert_eq!(outside[3], 0, "beyond every path stays clear, got {outside:?}");
    }
}

/// A layer-backed draw, the path every window present takes, reports where
/// its time went. The layer is in no window, so nothing reaches the screen,
/// but `nextDrawable`, encoding and commit all run for real.
#[cfg(test)]
mod present_report_tests {
    use super::{
        Acquired, DRAWABLE_WAIT, InstanceBufferPool, MetalRenderer,
        stale_texture_healing_tests::solid_quad_scene,
    };
    use crate::drawable_acquirer::AcquireGate;
    use gpui::{DevicePixels, PresentOutcome};
    #[cfg(target_os = "macos")]
    use objc2_metal::{MTLCommandBuffer as _, MTLCommandQueue as _};
    use parking_lot::Mutex;
    use std::{
        sync::{Arc, atomic::{AtomicU32, Ordering}},
        time::{Duration, Instant},
    };

    #[test]
    fn a_layer_backed_draw_reports_acquire_encode_and_commit_separately() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));

        let report = renderer.draw(&solid_quad_scene(32.));

        assert_eq!(report.outcome, PresentOutcome::Presented);
        let breakdown = report.breakdown;
        assert_eq!(breakdown.layers, 1);
        assert!(
            breakdown.encode > Duration::ZERO,
            "encoding a quad takes measurable time: {breakdown:?}"
        );
        assert_eq!(
            breakdown.drawables_in_flight, 0,
            "nothing was presented before the first draw"
        );

        let report = renderer.draw(&solid_quad_scene(32.));
        assert_eq!(report.outcome, PresentOutcome::Presented);
        assert!(
            report.breakdown.drawables_in_flight <= 1,
            "only the first draw's drawable can still be in flight: {:?}",
            report.breakdown
        );
    }

    /// A window's own surfaces: the first two frames draw everything, and
    /// presenting the same content after that puts nothing on the GPU.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_window_draws_into_surfaces_that_keep_their_frames() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        if renderer.swapchain.is_none() {
            return Ok(());
        }
        assert!(!renderer.backing_layer_ptr().is_null());
        if let Some(swapchain) = &mut renderer.swapchain {
            swapchain.detach();
        }
        let mut scene = solid_quad_scene(32.);
        assert_eq!(renderer.draw(&scene).outcome, PresentOutcome::Dropped, "no size yet");
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));
        for frame in 0..6u32 {
            scene.advance_time_animations();
            assert_eq!(renderer.draw(&scene).outcome, PresentOutcome::Presented);
            // The GPU keeps a surface in use until it has drawn the frame.
            let fence = renderer.command_queue.commandBuffer().expect("a command buffer");
            fence.commit();
            fence.waitUntilCompleted();
            assert_eq!(renderer.full_presents, 2.min(frame + 1));
            assert_eq!(renderer.full_presents + renderer.partial_presents, frame + 1);
        }
        let full_presents = renderer.full_presents;
        renderer.backdrop_scratch(8, 8)?;
        for _ in 0..=super::BACKDROP_SCRATCH_IDLE_FRAMES {
            assert_eq!(renderer.draw(&scene).outcome, PresentOutcome::Presented);
        }
        assert_eq!(renderer.full_presents, full_presents);
        assert!(renderer.backdrop_scratch.is_none(), "unchanged frames count against the blur scratch");
        renderer.release_drawables();
        assert_eq!(renderer.draw(&scene).outcome, PresentOutcome::Deferred);
        renderer.restore_drawables();
        renderer.update_transparency(true);
        assert_eq!(renderer.draw(&scene).outcome, PresentOutcome::Presented);
        assert_eq!(renderer.full_presents, full_presents + 1, "a changed clear color is drawn everywhere");
        renderer.surfaces_damaged.store(true, std::sync::atomic::Ordering::Release);
        assert_eq!(renderer.draw(&scene).outcome, PresentOutcome::Presented);
        assert_eq!(renderer.full_presents, full_presents + 2, "after a frame the GPU did not finish");
        Ok(())
    }

    /// Noting a drawable counts it before it is presented, so before its
    /// presented handler can run: the count rises by one then, whatever the
    /// handler later does.
    #[test]
    fn noting_a_drawable_counts_it_in_flight_before_its_handler_can_run() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));
        let layer = renderer.layer.clone().expect("a window renderer has a layer");

        objc2::rc::autoreleasepool(|_| {
            let drawable = layer
                .nextDrawable()
                .expect("a layer in no window always has a drawable to give");
            assert_eq!(renderer.drawables_in_flight.load(Ordering::Relaxed), 0);
            renderer.note_drawable_in_flight(&drawable);
            assert_eq!(
                renderer.drawables_in_flight.load(Ordering::Relaxed),
                1,
                "the drawable was counted and nothing has presented it yet"
            );
        });
    }

    /// A layer with no size has no drawable to give, and asking for one would
    /// only fail again on every refresh, so the present is dropped without
    /// asking; resizing the layer redraws the window anyway.
    #[test]
    fn a_zero_size_layer_drops_the_present_without_asking_for_a_drawable() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        let drawable_size = renderer
            .layer()
            .expect("a window renderer has a layer")
            .drawableSize();
        assert_eq!(
            (drawable_size.width, drawable_size.height),
            (0., 0.),
            "a layer that was never sized has an empty drawable"
        );
        renderer.consecutive_deferred_presents = 5;

        let report = renderer.draw(&solid_quad_scene(32.));

        assert_eq!(report.outcome, PresentOutcome::Dropped);
        assert_eq!(report.breakdown.layers, 1, "the layer exists, only empty");
        assert_eq!(
            report.breakdown.acquire,
            Duration::ZERO,
            "nextDrawable was never asked"
        );
        assert_eq!(
            renderer.consecutive_deferred_presents, 0,
            "a dropped present ends the run of deferrals before it"
        );
    }

    /// Counts a drawable as presented and not yet displayed, which is when a
    /// present may have to wait for the next one and asks the acquire thread.
    /// A fresh counter, so the presented handler of a drawable an earlier
    /// present submitted cannot bring it back to zero.
    fn mark_drawable_in_flight(renderer: &mut MetalRenderer) {
        renderer.drawables_in_flight = Arc::new(AtomicU32::new(1));
    }

    fn gate(renderer: &MetalRenderer) -> Arc<AcquireGate> {
        renderer
            .drawable_acquirer
            .as_ref()
            .expect("a layer-backed renderer")
            .gate()
    }

    /// While no drawable comes back, as when a compositor holds every one
    /// for a window it is not compositing, a present waits out
    /// [`DRAWABLE_WAIT`] and defers instead of blocking until one does; a
    /// retry while the request is still out defers without waiting again,
    /// and the first retry after the drawable comes back presents.
    #[test]
    fn a_present_whose_drawable_does_not_come_back_defers_instead_of_blocking() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));
        renderer.drawable_wait = DRAWABLE_WAIT;
        mark_drawable_in_flight(&mut renderer);
        gate(&renderer).close();

        let report = renderer.draw(&solid_quad_scene(32.));
        assert_eq!(report.outcome, PresentOutcome::Deferred);
        assert!(
            report.breakdown.acquire >= DRAWABLE_WAIT
                && report.breakdown.acquire < DRAWABLE_WAIT * 10,
            "the present waited about DRAWABLE_WAIT for a drawable: {:?}",
            report.breakdown
        );

        let report = renderer.draw(&solid_quad_scene(32.));
        assert_eq!(report.outcome, PresentOutcome::Deferred);
        assert!(
            report.breakdown.acquire < DRAWABLE_WAIT,
            "a retry does not wait on the request again: {:?}",
            report.breakdown
        );

        gate(&renderer).open();
        let deadline = Instant::now() + Duration::from_secs(5);
        let report = loop {
            let report = renderer.draw(&solid_quad_scene(32.));
            if report.outcome != PresentOutcome::Deferred || Instant::now() > deadline {
                break report;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(
            report.outcome,
            PresentOutcome::Presented,
            "the drawable asked for came back once the layer let it go"
        );
        assert!(renderer.awaiting_drawable.is_none());
    }

    /// With nothing in flight the layer has a drawable to give at once, so
    /// the present asks for it itself and never starts the acquire thread.
    #[test]
    fn a_present_with_nothing_in_flight_asks_on_the_presenting_thread() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));
        gate(&renderer).close();

        let report = renderer.draw(&solid_quad_scene(32.));

        assert_eq!(report.outcome, PresentOutcome::Presented, "the closed gate was never reached");
        gate(&renderer).open();
    }

    #[test]
    fn prefetch_uses_one_slot_and_returns_it_on_idle() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_drawable_backed(
            Arc::new(Mutex::new(InstanceBufferPool::default())), false, false,
        )?;
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));
        renderer.prepare_next_frame(true);
        assert_eq!(renderer.request_drawable(), Some(false));
        assert!(renderer.wait_for_drawable(Some(true), Instant::now() + std::time::Duration::from_secs(2)));
        renderer.prepare_next_frame(false);
        let Some(acquirer) = renderer.drawable_acquirer.as_ref() else {
            anyhow::bail!("missing layer acquirer");
        };
        assert!(acquirer.is_idle());
        renderer.release_drawables();
        renderer.prepare_next_frame(true);
        assert_eq!(renderer.request_drawable(), None);
        assert!(renderer.drawable_acquirer.as_ref().is_some_and(|acquirer| acquirer.is_idle()));
        Ok(())
    }

    /// Hiding a window releases a drawable that came back for a deferred
    /// present instead of holding it, unpresented, out of the layer's pool.
    #[test]
    fn releasing_the_drawables_releases_one_waiting_to_be_presented() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));
        let deadline = Instant::now() + renderer.drawable_wait;
        assert_eq!(renderer.request_drawable(), Some(true));
        assert!(renderer.wait_for_drawable(Some(true), deadline));

        renderer.release_drawables();

        let acquirer = renderer.drawable_acquirer.as_ref().expect("a layer-backed renderer");
        assert!(matches!(acquirer.take(), Acquired::Pending));
    }

    /// Inside a transaction a present never defers for want of a drawable,
    /// not even when the one asked for was discarded on its way back: it
    /// asks again and waits.
    #[test]
    fn a_present_in_a_transaction_asks_again_for_a_drawable_discarded_on_its_way() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));
        renderer.drawable_wait = DRAWABLE_WAIT;
        renderer.set_presents_with_transaction(true);
        gate(&renderer).close();
        assert_eq!(renderer.request_drawable(), Some(true));
        renderer
            .drawable_acquirer
            .as_ref()
            .expect("a layer-backed renderer")
            .discard();

        let gate = gate(&renderer);
        let opener = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            gate.open();
        });

        let report = renderer.draw(&solid_quad_scene(32.));

        opener.join().expect("the opening thread finished");
        assert_eq!(report.outcome, PresentOutcome::Presented);
    }

    #[test]
    fn a_headless_renderer_reports_a_dropped_present() {
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default()))).expect("creating a headless Metal renderer");

        let report = renderer.draw(&solid_quad_scene(32.));

        assert_eq!(report.outcome, PresentOutcome::Dropped);
        assert_eq!(report.breakdown.layers, 0);
    }

    /// A missing drawable defers the frame only while the layer can time out
    /// waiting for one, and only for a bounded run: anything else is a fault
    /// that would otherwise be retried every display refresh.
    #[test]
    fn a_missing_drawable_defers_only_a_bounded_run_on_a_layer_that_can_time_out() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");

        assert_eq!(
            renderer.missing_drawable_outcome(false),
            PresentOutcome::Dropped,
            "a layer that waits for drawables returns none only on a fault"
        );
        assert_eq!(renderer.consecutive_deferred_presents, 0);

        for _ in 0..super::MAX_CONSECUTIVE_DEFERRED_PRESENTS {
            assert_eq!(
                renderer.missing_drawable_outcome(true),
                PresentOutcome::Deferred
            );
        }
        assert_eq!(
            renderer.missing_drawable_outcome(true),
            PresentOutcome::Dropped,
            "a run that outlasts the bound drops the frame"
        );
        assert_eq!(
            renderer.missing_drawable_outcome(true),
            PresentOutcome::Deferred,
            "and the next present starts a fresh run"
        );
    }

    /// A layer never has more drawables out than its maximum, so a count
    /// above it can only come from presented handlers that never ran. It
    /// reads as the maximum, flagged, and is lowered so it stops climbing.
    /// Lowering it removes only the excess, so it stays flagged, however low
    /// it later reads, until hiding the window starts it afresh.
    #[test]
    fn an_in_flight_count_above_the_layer_maximum_is_clamped_flagged_and_forgotten() {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        let layer = renderer.layer.clone().expect("a window renderer has a layer");
        let maximum = layer.maximumDrawableCount() as u8;
        assert_eq!(renderer.read_drawables_in_flight(&layer), (0, false));
        renderer.drawables_in_flight.store(7, Ordering::Relaxed);

        assert_eq!(renderer.read_drawables_in_flight(&layer), (maximum, true));
        assert_eq!(
            renderer.drawables_in_flight.load(Ordering::Relaxed),
            u32::from(maximum),
            "the count is lowered to the maximum"
        );
        assert_eq!(
            renderer.read_drawables_in_flight(&layer),
            (maximum, true),
            "the lost handlers' bias below the maximum is still in the count"
        );
        renderer.drawables_in_flight.store(1, Ordering::Relaxed);
        assert_eq!(
            renderer.read_drawables_in_flight(&layer),
            (1, true),
            "and still may be as it falls"
        );

        renderer.forget_drawables_in_flight();
        assert_eq!(renderer.read_drawables_in_flight(&layer), (0, false));
    }
}

#[cfg(test)]
mod tests {
    use super::{*, readback::ReadBack as _};
    use objc2_core_foundation::{CFBoolean, CFDictionary, CFType};
    use objc2_core_video::{
        CVPixelBufferCreate, CVPixelBufferGetBaseAddressOfPlane,
        CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
        kCVPixelBufferMetalCompatibilityKey,
    };

    #[cfg(target_os = "macos")]
    #[test]
    fn every_renderer_draws_with_the_pipelines_prepared_at_startup() -> Result<()> {
        prepare_pipelines();
        // Whichever of these gets there first builds them; the others wait.
        let on_another_thread = std::thread::spawn(|| {
            SharedPipelines::for_device(&MetalRenderer::create_device()?).map(|shared| shared.quads_pipeline_state)
        });
        let first = MetalRenderer::new(Default::default(), false, false)?;
        let second = MetalRenderer::new(Default::default(), true, true)?;
        let prepared = on_another_thread.join().map_err(|_| anyhow::anyhow!("the preparing thread panicked"))??;
        assert_eq!(Retained::as_ptr(&first.quads_pipeline_state), Retained::as_ptr(&prepared));
        assert_eq!(Retained::as_ptr(&second.quads_pipeline_state), Retained::as_ptr(&prepared));
        Ok(())
    }

    #[test]
    fn render_core_video_surface() {
        // SAFETY: Both keys are immutable CoreVideo constants available on our deployment targets.
        let keys = unsafe {
            [
                kCVPixelBufferIOSurfacePropertiesKey,
                kCVPixelBufferMetalCompatibilityKey,
            ]
        };
        let attributes = CFDictionary::<_, CFType>::from_slices(
            &keys,
            &[
                &CFDictionary::<CFType, CFType>::empty(),
                CFBoolean::new(true),
            ],
        );
        let mut image_buffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            },
            kCVReturnSuccess
        );
        let image_buffer =
            unsafe { CFRetained::from_raw(ptr::NonNull::new(image_buffer).unwrap()) };
        unsafe {
            assert_eq!(
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
            for plane in 0..2 {
                let bytes = CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>();
                let length = CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                    * CVPixelBufferGetHeightOfPlane(&image_buffer, plane);
                slice::from_raw_parts_mut(bytes, length).fill(128);
            }
            assert_eq!(
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
        }

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.0), ScaledPixels(16.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            image_buffer: image_buffer.clone(),
        });
        drop(image_buffer);
        scene.finish();

        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(Default::default()))).expect("creating a headless Metal renderer");
        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))
            .unwrap();
        for [blue, green, red, alpha] in image.pixels() {
            assert!(red.abs_diff(128) <= 2);
            assert!(green.abs_diff(128) <= 2);
            assert!(blue.abs_diff(128) <= 2);
            assert_eq!(*alpha, 255);
        }

        // The frame's completion handler keeps the CoreVideo textures alive,
        // so the frame renders the surface even once the scene and the
        // renderer that encoded it are gone.
        let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
        let descriptor = texture_descriptor(
            16,
            16,
            MTLPixelFormat::BGRA8Unorm,
            if uses_shared_storage {
                MTLStorageMode::Shared
            } else {
                MTLStorageMode::Managed
            },
            MTLTextureUsage::RenderTarget,
        );
        let target_texture =
            new_texture(&renderer.device, &descriptor, "test target").expect("allocating a target");
        let command_buffer = renderer
            .render_frame(
                &scene,
                &target_texture,
                size(DevicePixels(16), DevicePixels(16)),
                None,
                None,
            )
            .expect("encoding the frame");
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .expect("creating a blit encoder");
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }
        drop(scene);
        let opaque = renderer.opaque;
        drop(renderer);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        assert_eq!(
            command_buffer.status(),
            objc2_metal::MTLCommandBufferStatus::Completed,
            "Metal failed to render after dropping the scene and renderer: {:?}",
            command_buffer.error(),
        );
        assert_eq!(
            command_buffer.status(),
            objc2_metal::MTLCommandBufferStatus::Completed
        );
        assert_eq!(
            read_texture_to_image(&target_texture, opaque).expect("reading the target back"),
            image
        );
    }

    #[test]
    fn render_to_image_rejects_zero_sized_layer() -> Result<()> {
        let mut renderer = MetalRenderer::new_drawable_backed(Default::default(), false, false)?;
        for (width, height) in [(0, 0), (0, 64), (64, 0)] {
            renderer.update_drawable_size(size(DevicePixels(width), DevicePixels(height)));
            assert!(renderer.render_to_image(&Scene::default()).is_err());
        }
        Ok(())
    }

    /// A screenshot of a window renders offscreen: it never takes one of the
    /// layer's few drawables from the window.
    #[test]
    fn render_to_image_leaves_the_layers_drawables_alone() -> Result<()> {
        let mut renderer = MetalRenderer::new_drawable_backed(Default::default(), false, false)?;
        renderer.update_drawable_size(size(DevicePixels(64), DevicePixels(64)));
        let image = renderer.render_to_image(&Scene::default())?;
        assert_eq!(image.dimensions(), (64, 64));
        Ok(())
    }
}

/// What a frosted surface costs in device memory, measured with the device's
/// own accounting (`currentAllocatedSize`) rather than with the textures the
/// renderer believes it holds, so allocations made inside Metal Performance
/// Shaders show up too.
#[cfg(test)]
mod backdrop_blur_memory_tests {
    use objc2_metal::{MTLDevice as _, MTLTexture as _};
    use super::readback::ReadBack as _;
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{
        BackdropBlur, Background, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, Point,
        Quad, ScaledPixels, Scene, Size,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    const MIB: f64 = 1024. * 1024.;
    const FULL_SCREEN: Size<DevicePixels> = Size {
        width: DevicePixels(3456),
        height: DevicePixels(2168),
    };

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

    /// Vertical stripes across the whole drawable, so a blur has edges to
    /// soften, then one frosted surface per entry of `blurs` with a tint over
    /// it, as `ui::frosted` paints a menu.
    fn frosted_scene(blurs: &[Bounds<ScaledPixels>]) -> Scene {
        let mut scene = Scene::default();
        let width = FULL_SCREEN.width.0 as f32;
        let height = FULL_SCREEN.height.0 as f32;
        let stripe = 24.;
        let mut x = 0.;
        let mut index = 0;
        while x < width {
            let hue = (index % 12) as f32 / 12.;
            scene.insert_primitive(quad(rect(x, 0., stripe, height), gpui::hsla(hue, 0.7, 0.5, 1.)));
            x += stripe;
            index += 1;
        }
        for bounds in blurs {
            scene.insert_backdrop_blur(BackdropBlur {
                order: 0,
                blur_radius: ScaledPixels(16.),
                saturation: 1.4,
                opacity: 1.,
                bounds: *bounds,
                content_mask: ContentMask { bounds: *bounds },
                corner_radii: Corners::all(ScaledPixels(16.)),
            });
            scene.insert_primitive(quad(*bounds, gpui::hsla(0., 0., 0.1, 0.93)));
        }
        scene.finish();
        scene
    }

    fn allocated(renderer: &MetalRenderer) -> f64 {
        renderer.device.currentAllocatedSize() as u64 as f64 / MIB
    }

    fn scratch_textures(renderer: &MetalRenderer) -> f64 {
        renderer
            .backdrop_scratch
            .as_ref()
            .map_or(0, super::BackdropScratch::allocated_bytes) as f64
            / MIB
    }

    fn render(renderer: &mut MetalRenderer, scene: &Scene) {
        renderer
            .render_scene_to_image(scene, FULL_SCREEN)
            .expect("headless render succeeds");
    }

    const ACCURACY_TARGET: Size<DevicePixels> = Size {
        width: DevicePixels(1600),
        height: DevicePixels(1000),
    };

    /// Coarse hue stripes with a band of one-device-pixel black and white
    /// columns through them: the hardest content for a blur to reproduce,
    /// since every bit of the fine band's detail has to average out exactly.
    fn detailed_scene(
        blurs: &[Bounds<ScaledPixels>],
        sigma: f32,
        saturation: f32,
        tint: Option<Hsla>,
    ) -> Scene {
        let mut scene = Scene::default();
        let width = ACCURACY_TARGET.width.0 as f32;
        let height = ACCURACY_TARGET.height.0 as f32;
        let mut x = 0.;
        let mut index = 0;
        while x < width {
            let hue = (index % 12) as f32 / 12.;
            scene.insert_primitive(quad(rect(x, 0., 24., height), gpui::hsla(hue, 0.7, 0.5, 1.)));
            x += 24.;
            index += 1;
        }
        let mut column = 0.;
        while column < width {
            scene.insert_primitive(quad(rect(column, 380., 1., 160.), gpui::hsla(0., 0., 1., 1.)));
            scene.insert_primitive(quad(rect(column + 1., 380., 1., 160.), gpui::hsla(0., 0., 0., 1.)));
            column += 2.;
        }
        for bounds in blurs {
            scene.insert_backdrop_blur(BackdropBlur {
                order: 0,
                blur_radius: ScaledPixels(sigma),
                saturation,
                opacity: 1.,
                bounds: *bounds,
                content_mask: ContentMask { bounds: *bounds },
                corner_radii: Corners::default(),
            });
            if let Some(tint) = tint {
                scene.insert_primitive(quad(*bounds, tint));
            }
        }
        scene.finish();
        scene
    }

    /// `frost` under an opaque-target "over" of a gray `tint_level` at
    /// `tint_alpha`, as the frosted material paints its tint.
    fn under_tint(frost: &[[f64; 4]], tint_level: f64, tint_alpha: f64) -> Vec<[f64; 4]> {
        frost
            .iter()
            .map(|pixel| {
                let mut output = *pixel;
                for channel in 0..3 {
                    output[channel] = tint_level * tint_alpha + pixel[channel] * (1. - tint_alpha);
                }
                output[3] = tint_alpha + pixel[3] * (1. - tint_alpha);
                output
            })
            .collect()
    }

    /// The blur a renderer should produce for `region` of `source`, computed
    /// on the CPU in double precision: a separable gaussian of `sigma` whose
    /// taps clamp at the region's edges, then the saturation boost.
    fn reference_frost(
        source: &gpui::BgraImage,
        region: (u32, u32, u32, u32),
        sigma: f64,
        saturation: f64,
    ) -> Vec<[f64; 4]> {
        let (left, top, width, height) = region;
        let radius = (sigma * 4.).ceil() as i64;
        let weights: Vec<f64> = (-radius..=radius)
            .map(|offset| (-((offset * offset) as f64) / (2. * sigma * sigma)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let pixel = |x: i64, y: i64| -> [f64; 4] {
            let x = x.clamp(0, width as i64 - 1) as u32 + left;
            let y = y.clamp(0, height as i64 - 1) as u32 + top;
            let image::Rgba(channels) = source.get_pixel(x, y);
            channels.map(|channel| channel as f64 / 255.)
        };
        let mut horizontal = vec![[0.; 4]; (width * height) as usize];
        for y in 0..height as i64 {
            for x in 0..width as i64 {
                let mut sum = [0.; 4];
                for (tap, weight) in weights.iter().enumerate() {
                    let sample = pixel(x + tap as i64 - radius, y);
                    for channel in 0..4 {
                        sum[channel] += sample[channel] * weight / total;
                    }
                }
                horizontal[(y * width as i64 + x) as usize] = sum;
            }
        }
        let mut output = vec![[0.; 4]; (width * height) as usize];
        for y in 0..height as i64 {
            for x in 0..width as i64 {
                let mut sum = [0.; 4];
                for (tap, weight) in weights.iter().enumerate() {
                    let row = (y + tap as i64 - radius).clamp(0, height as i64 - 1);
                    let sample = horizontal[(row * width as i64 + x) as usize];
                    for channel in 0..4 {
                        sum[channel] += sample[channel] * weight / total;
                    }
                }
                let luma = 0.2126 * sum[0] + 0.7152 * sum[1] + 0.0722 * sum[2];
                for channel in 0..3 {
                    sum[channel] = (luma + (sum[channel] - luma) * saturation).clamp(0., sum[3]);
                }
                output[(y * width as i64 + x) as usize] = sum;
            }
        }
        output
    }

    /// Per-channel error of `rendered` against `reference` inside `region`,
    /// in 8-bit steps: (largest, mean, share of channels off by more than one).
    fn frost_error(
        rendered: &gpui::BgraImage,
        reference: &[[f64; 4]],
        region: (u32, u32, u32, u32),
    ) -> (f64, f64, f64, (u32, u32)) {
        let (left, top, width, _) = region;
        let mut largest: f64 = 0.;
        let mut worst = (0, 0);
        let mut total = 0.;
        let mut over_one = 0usize;
        let mut count = 0usize;
        for (index, expected) in reference.iter().enumerate() {
            let x = index as u32 % width + left;
            let y = index as u32 / width + top;
            let image::Rgba(actual) = rendered.get_pixel(x, y);
            for channel in 0..4 {
                let error = (actual[channel] as f64 - expected[channel] * 255.).abs();
                if error > largest {
                    largest = error;
                    worst = (x - left, y - top);
                }
                total += error;
                if error > 1. {
                    over_one += 1;
                }
                count += 1;
            }
        }
        (largest, total / count as f64, over_one as f64 / count as f64, worst)
    }

    /// The frost under the material's tint renders the bytes an exact
    /// gaussian would, to within rounding. The frost alone, before the tint,
    /// is held to what the downsampled blur measures on this region (largest
    /// 2.27 eight-bit steps, mean 0.29; the Metal Performance Shaders blur it
    /// replaced measured 1.78 and 0.28): its largest errors sit where a band
    /// of one-pixel columns meets the region's edge, which box-averaging the
    /// columns in pairs shifts by half a pixel.
    #[test]
    fn frost_matches_an_exact_gaussian() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let source = renderer
            .render_scene_to_image(&detailed_scene(&[], 0., 1., None), ACCURACY_TARGET)
            .expect("headless render succeeds");
        // Over the band of one-pixel columns and the stripes either side.
        let region = (700u32, 330u32, 200u32, 120u32);
        let (left, top, width, height) = region;
        let bounds = rect(left as f32, top as f32, width as f32, height as f32);
        let reference = reference_frost(&source, region, 16., 1.4);

        let frost = renderer
            .render_scene_to_image(&detailed_scene(&[bounds], 16., 1.4, None), ACCURACY_TARGET)
            .expect("headless render succeeds");
        let (largest, mean, _, worst) = frost_error(&frost, &reference, region);
        assert!(
            largest <= 2.5 && mean <= 0.35,
            "frost off an exact gaussian by up to {largest:.2} steps at {worst:?}, {mean:.3} on average"
        );

        let tint = gpui::hsla(0., 0., 0.1, 0.93);
        let tinted = renderer
            .render_scene_to_image(
                &detailed_scene(&[bounds], 16., 1.4, Some(tint)),
                ACCURACY_TARGET,
            )
            .expect("headless render succeeds");
        let (largest, _, over_one, worst) =
            frost_error(&tinted, &under_tint(&reference, 0.1, 0.93), region);
        assert!(
            largest <= 1. && over_one == 0.,
            "the tinted material is off an exact gaussian by up to {largest:.2} steps at {worst:?}"
        );
    }

    /// Opaque quads beneath a blur take the depth prepass, so they are in the
    /// framebuffer before the blur samples it and hide what they cover; an
    /// opaque quad above the blur paints after it and is never frosted into
    /// the surface beneath.
    #[test]
    fn a_frosted_frame_keeps_paint_order_around_the_blur() {
        let target = Size {
            width: DevicePixels(200),
            height: DevicePixels(100),
        };
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0., 0., 200., 100.), gpui::hsla(0., 1., 0.5, 1.)));
        scene.insert_primitive(quad(rect(0., 0., 100., 100.), gpui::hsla(1. / 3., 1., 0.5, 1.)));
        let frosted = rect(50., 0., 100., 100.);
        scene.insert_backdrop_blur(BackdropBlur {
            order: 0,
            blur_radius: ScaledPixels(4.),
            saturation: 1.,
            opacity: 1.,
            bounds: frosted,
            content_mask: ContentMask { bounds: frosted },
            corner_radii: Corners::default(),
        });
        scene.insert_primitive(quad(rect(120., 0., 80., 100.), gpui::hsla(2. / 3., 1., 0.5, 1.)));
        scene.finish();
        assert!(
            !scene.opaque_quad_indices.is_empty(),
            "the quads beneath the blur take the prepass"
        );

        let image = renderer
            .render_scene_to_image(&scene, target)
            .expect("headless render succeeds");
        let pixel = |x: u32| image.get_pixel(x, 50).0;
        assert_eq!(pixel(25)[..3], [0, 255, 0], "green over red, outside the blur");
        assert_eq!(pixel(130)[..3], [0, 0, 255], "the quad above the blur covers it");
        assert_eq!(pixel(175)[..3], [0, 0, 255]);
        assert!(pixel(101)[1] > 0, "green blurs across the frost's left half");
        for x in 100..120 {
            let [red, green, blue, _] = pixel(x);
            assert!(
                blue <= 1 && red > 0,
                "the frost at x={x} blurs red and green only, got {:?}",
                [red, green, blue]
            );
        }
    }

    /// Every frosted surface of a frame runs through one downsampled scratch
    /// pair, which is all the device memory frosting holds: nothing hides
    /// in a cache the gauges cannot see, as Metal Performance Shaders' did.
    #[test]
    fn frosted_surfaces_share_one_small_scratch_and_hold_nothing_else() {
        // The device counts the memory of the whole process, so the renderers of tests running
        // beside this one would show up in it. Measure in a process that runs this test alone.
        const ALONE: &str = "GPUI_FROSTED_MEMORY_TEST_ALONE";
        if std::env::var_os(ALONE).is_none() {
            let test = std::thread::current().name().expect("tests run on named threads").to_owned();
            #[expect(clippy::disallowed_methods, reason = "no executor runs here")]
            let output = std::process::Command::new(std::env::current_exe().expect("the test binary has a path"))
                .args([test.as_str(), "--exact", "--nocapture", "--test-threads=1"])
                .env(ALONE, "1")
                .output()
                .expect("starting the test binary again");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let plain = frosted_scene(&[]);
        render(&mut renderer, &plain);
        let baseline = renderer.device.currentAllocatedSize() as u64;

        let menu = rect(400., 300., 1200., 1600.);
        let many = frosted_scene(&[
            menu,
            rect(1700., 200., 700., 420.),
            rect(600., 1900., 2200., 240.),
            rect(2500., 700., 800., 1100.),
        ]);
        render(&mut renderer, &many);
        render(&mut renderer, &many);
        let scratch = renderer
            .backdrop_scratch
            .as_ref()
            .expect("a frosted frame holds the scratch");
        let scratch_bytes = scratch.allocated_bytes();
        // Sigma 16 is downsampled four times on each axis; the scratch
        // spans the largest region's blocks and pads, in 32-texel steps.
        let (widest, tallest) = (2200usize.div_ceil(4) + 2, 1600usize.div_ceil(4) + 2);
        assert!(
            scratch.primary.width() >= widest
                && scratch.primary.height() >= tallest
                && scratch.primary.width() < widest + 32
                && scratch.primary.height() < tallest + 32,
            "one pair sized to the largest region, got {}x{}",
            scratch.primary.width(),
            scratch.primary.height()
        );
        assert_eq!(
            renderer
                .render_memory
                .published(gpui::RenderMemoryGauge::BackdropTextures),
            scratch_bytes
        );
        let held = renderer.device.currentAllocatedSize() as u64 - baseline;
        assert!(
            held <= scratch_bytes + 256 * 1024,
            "frosting holds {held} bytes of device memory beyond its {scratch_bytes} bytes of scratch"
        );
        assert!(
            scratch_bytes < 4 * 1024 * 1024,
            "four frosted surfaces at 2x hold {scratch_bytes} bytes"
        );
    }

    /// The scratch goes once no blur has used it for the idle window, and a
    /// scratch grown for a large surface gives way to one sized to the small
    /// surfaces that follow.
    #[test]
    fn backdrop_scratch_retires_when_idle_and_shrinks_to_the_need() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let size = gpui::size(DevicePixels(640), DevicePixels(480));
        let large = {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(rect(0., 0., 640., 480.), gpui::hsla(0.5, 0.5, 0.5, 1.)));
            scene.insert_backdrop_blur(BackdropBlur {
                order: 0,
                blur_radius: ScaledPixels(4.),
                saturation: 1.,
                opacity: 1.,
                bounds: rect(0., 0., 640., 480.),
                content_mask: ContentMask { bounds: rect(0., 0., 640., 480.) },
                corner_radii: Corners::default(),
            });
            scene.finish();
            scene
        };
        let small = {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(rect(0., 0., 640., 480.), gpui::hsla(0.5, 0.5, 0.5, 1.)));
            scene.insert_backdrop_blur(BackdropBlur {
                order: 0,
                blur_radius: ScaledPixels(4.),
                saturation: 1.,
                opacity: 1.,
                bounds: rect(10., 10., 64., 48.),
                content_mask: ContentMask { bounds: rect(10., 10., 64., 48.) },
                corner_radii: Corners::default(),
            });
            scene.finish();
            scene
        };
        let plain = {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(rect(0., 0., 640., 480.), gpui::hsla(0.5, 0.5, 0.5, 1.)));
            scene.finish();
            scene
        };
        let draw = |renderer: &mut MetalRenderer, scene: &Scene| {
            renderer.render_scene(scene, size).expect("headless render succeeds");
        };

        draw(&mut renderer, &large);
        let grown = renderer.backdrop_scratch.as_ref().map(|scratch| scratch.texels());
        for _ in 0..=super::BACKDROP_SCRATCH_SHRINK_AFTER_USES + 1 {
            draw(&mut renderer, &small);
        }
        let shrunk = renderer.backdrop_scratch.as_ref().map(|scratch| scratch.texels());
        assert!(
            shrunk.zip(grown).is_some_and(|(shrunk, grown)| shrunk * 16 <= grown),
            "the scratch shrinks to the small surface: {grown:?} -> {shrunk:?}"
        );

        for _ in 0..=super::BACKDROP_SCRATCH_IDLE_FRAMES {
            draw(&mut renderer, &plain);
        }
        assert!(renderer.backdrop_scratch.is_none(), "an idle window gives the scratch back");
        assert_eq!(
            renderer
                .render_memory
                .published(gpui::RenderMemoryGauge::BackdropTextures),
            0
        );
    }

    #[test]
    #[ignore = "measurement"]
    fn measure_small_region_accuracy() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let source = renderer
            .render_scene_to_image(&detailed_scene(&[], 0., 1., None), ACCURACY_TARGET)
            .expect("headless render succeeds");
        for downsample in [None, Some(1)] {
        renderer.backdrop_downsample_override = downsample;
        for region in [(700u32, 330u32, 200u32, 120u32), (300, 420, 96, 64), (1000, 100, 420, 500)] {
            let (left, top, width, height) = region;
            let bounds = rect(left as f32, top as f32, width as f32, height as f32);
            let reference = reference_frost(&source, region, 16., 1.4);
            let frost = renderer
                .render_scene_to_image(&detailed_scene(&[bounds], 16., 1.4, None), ACCURACY_TARGET)
                .expect("headless render succeeds");
            let (largest, mean, over_one, worst) = frost_error(&frost, &reference, region);
            let tint = gpui::hsla(0., 0., 0.1, 0.93);
            let tinted = renderer
                .render_scene_to_image(&detailed_scene(&[bounds], 16., 1.4, Some(tint)), ACCURACY_TARGET)
                .expect("headless render succeeds");
            let (tinted_largest, _, tinted_over, _) = frost_error(&tinted, &under_tint(&reference, 0.1, 0.93), region);
            println!("[small-accuracy] {downsample:?} {region:?}: frost largest {largest:.2} at {worst:?} mean {mean:.3} over-one {:.3}%; tinted largest {tinted_largest:.2} over-one {:.3}%", over_one * 100., tinted_over * 100.);
        }
        }
    }

    /// Run with `--ignored --nocapture`; prints how far the renderer's frost
    /// is from an exact gaussian.
    #[test]
    #[ignore = "measurement, prints the frost's error against a CPU reference"]
    fn measure_backdrop_blur_accuracy() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let source = renderer
            .render_scene_to_image(&detailed_scene(&[], 0., 1., None), ACCURACY_TARGET)
            .expect("headless render succeeds");
        // The frosted material (sigma 8pt, saturation 1.4, a dark gray tint at
        // 93%) and the command menu (24pt, 1.0, about 65%), at 2x.
        for (sigma, saturation, tint_alpha, downsamples) in [
            (16., 1.4, 0.93, vec![None, Some(1), Some(2), Some(4)]),
            (48., 1.0, 0.65, vec![None, Some(4)]),
        ] {
            let tint = gpui::hsla(0., 0., 0.1, tint_alpha);
            for downsample in downsamples {
                renderer.backdrop_downsample_override = downsample;
                for region in [(500u32, 300u32, 600u32, 400u32), (1300, 600, 300, 400)] {
                    let (left, top, width, height) = region;
                    let bounds = rect(left as f32, top as f32, width as f32, height as f32);
                    let reference = reference_frost(&source, region, sigma as f64, saturation as f64);
                    for tinted in [false, true] {
                        let rendered = renderer
                            .render_scene_to_image(
                                &detailed_scene(&[bounds], sigma, saturation, tinted.then_some(tint)),
                                ACCURACY_TARGET,
                            )
                            .expect("headless render succeeds");
                        let expected = if tinted {
                            under_tint(&reference, 0.1, tint_alpha as f64)
                        } else {
                            reference.clone()
                        };
                        let (largest, mean, over_one, worst) =
                            frost_error(&rendered, &expected, region);
                        println!(
                            "[backdrop-accuracy] sigma {sigma} downsample {downsample:?} {} region {width}x{height} at ({left},{top}): largest {largest:.2} at {worst:?} in the region, mean {mean:.3}, over one step {:.4}%",
                            if tinted { "tinted" } else { "frost " },
                            over_one * 100.
                        );
                    }
                }
            }
        }
    }

    /// Run with `--ignored --nocapture`; prints the measurement.
    #[test]
    #[ignore = "measurement, prints device memory per frosted surface"]
    fn measure_backdrop_blur_device_memory() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let plain = frosted_scene(&[]);
        render(&mut renderer, &plain);
        render(&mut renderer, &plain);
        let baseline = allocated(&renderer);

        // A picker at 600x800 points on a 2x display.
        let menu = rect(400., 300., 1200., 1600.);
        let one_menu = frosted_scene(&[menu]);
        render(&mut renderer, &one_menu);
        let first = allocated(&renderer);
        let first_scratch = scratch_textures(&renderer);
        for _ in 0..10 {
            render(&mut renderer, &one_menu);
        }
        let steady = allocated(&renderer);

        // A menu, a hover card, a composer and a sidebar card at once: four
        // distinct region sizes, the most the scratch cache keeps.
        let many = frosted_scene(&[
            menu,
            rect(1700., 200., 700., 420.),
            rect(600., 1900., 2200., 240.),
            rect(2500., 700., 800., 1100.),
        ]);
        for _ in 0..3 {
            render(&mut renderer, &many);
        }
        let four = allocated(&renderer);
        let four_scratch = scratch_textures(&renderer);

        // The idle retirement after BACKDROP_SCRATCH_IDLE_FRAMES frames.
        for _ in 0..(super::BACKDROP_SCRATCH_IDLE_FRAMES + 2) {
            render(&mut renderer, &plain);
        }
        let retired = allocated(&renderer);

        renderer.release_intermediate_textures();
        let released = allocated(&renderer);

        println!("[backdrop-memory] baseline (plain frames)          {baseline:8.2} MiB");
        println!(
            "[backdrop-memory] one 1200x1600 blur, first frame  {first:8.2} MiB (+{:.2}; scratch textures {first_scratch:.2})",
            first - baseline
        );
        println!(
            "[backdrop-memory] one blur, after 10 more frames   {steady:8.2} MiB (+{:.2})",
            steady - baseline
        );
        println!(
            "[backdrop-memory] four blurs                       {four:8.2} MiB (+{:.2}; scratch textures {four_scratch:.2})",
            four - baseline
        );
        println!(
            "[backdrop-memory] {} plain frames later            {retired:8.2} MiB (+{:.2})",
            super::BACKDROP_SCRATCH_IDLE_FRAMES + 2,
            retired - baseline
        );
        println!(
            "[backdrop-memory] after release_intermediate_textures {released:8.2} MiB (+{:.2})",
            released - baseline
        );
    }
}

/// GPU time a frame spends frosting, from the command buffer's own GPU start
/// and end timestamps: the same frame drawn with and without its blurs.
#[cfg(test)]
mod backdrop_blur_timing_tests {
    use objc2_metal::{MTLCommandBuffer as _};
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{
        BackdropBlur, Background, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, Point,
        Quad, ScaledPixels, Scene, Size,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    const TARGET: Size<DevicePixels> = Size {
        width: DevicePixels(3456),
        height: DevicePixels(2168),
    };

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

    fn scene(blurs: &[(Bounds<ScaledPixels>, f32)]) -> Scene {
        let mut scene = Scene::default();
        let mut x = 0.;
        let mut index = 0;
        while x < TARGET.width.0 as f32 {
            let hue = (index % 12) as f32 / 12.;
            scene.insert_primitive(quad(
                rect(x, 0., 24., TARGET.height.0 as f32),
                gpui::hsla(hue, 0.7, 0.5, 1.),
            ));
            x += 24.;
            index += 1;
        }
        for (bounds, sigma) in blurs {
            scene.insert_backdrop_blur(BackdropBlur {
                order: 0,
                blur_radius: ScaledPixels(*sigma),
                saturation: 1.4,
                opacity: 1.,
                bounds: *bounds,
                content_mask: ContentMask { bounds: *bounds },
                corner_radii: Corners::all(ScaledPixels(16.)),
            });
            scene.insert_primitive(quad(*bounds, gpui::hsla(0., 0., 0.1, 0.93)));
        }
        scene.finish();
        scene
    }

    fn frame_gpu_milliseconds(
        renderer: &mut MetalRenderer,
        scene: &Scene,
        target: &super::TextureRef,
    ) -> f64 {
        objc2::rc::autoreleasepool(|_| {
            renderer
            .update_intermediate_textures(TARGET)
            .expect("allocating intermediate textures");
            let command_buffer = renderer
                .render_frame(scene, target, TARGET, None, None)
                .expect("frame encodes");
            command_buffer.commit();
            command_buffer.waitUntilCompleted();
            let (start, end) = (command_buffer.GPUStartTime(), command_buffer.GPUEndTime());
            (end - start) * 1000.
        })
    }

    /// Median over `frames` pairs of the GPU milliseconds `frosted` takes
    /// beyond `plain`, the two drawn alternately so that anything else the
    /// GPU is doing weighs on both alike; and the median plain frame.
    fn gpu_milliseconds(
        renderer: &mut MetalRenderer,
        plain: &Scene,
        frosted: &Scene,
        frames: usize,
    ) -> (f64, f64) {
        let descriptor = super::texture_descriptor(
            TARGET.width.0 as usize,
            TARGET.height.0 as usize,
            objc2_metal::MTLPixelFormat::BGRA8Unorm,
            objc2_metal::MTLStorageMode::Private,
            objc2_metal::MTLTextureUsage::RenderTarget | objc2_metal::MTLTextureUsage::ShaderRead,
        );
        let target = super::new_texture(&renderer.device, &descriptor, "test target").expect("allocating a test target");
        let mut differences = Vec::with_capacity(frames);
        let mut plains = Vec::with_capacity(frames);
        for _ in 0..frames {
            let plain_time = frame_gpu_milliseconds(renderer, plain, &target);
            let frosted_time = frame_gpu_milliseconds(renderer, frosted, &target);
            differences.push(frosted_time - plain_time);
            plains.push(plain_time);
        }
        differences.sort_by(f64::total_cmp);
        plains.sort_by(f64::total_cmp);
        (differences[frames / 2], plains[frames / 2])
    }

    /// Run with `--ignored --nocapture`; prints GPU time per frosted frame.
    #[test]
    #[ignore = "measurement, prints GPU time spent frosting"]
    fn measure_backdrop_blur_gpu_time() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let plain = scene(&[]);
        for (label, blurs) in [
            ("picker 1200x1600 sigma 16", vec![(rect(400., 300., 1200., 1600.), 16.)]),
            ("composer 1400x260 sigma 16", vec![(rect(1000., 1800., 1400., 260.), 16.)]),
            ("command menu 2400x1500 sigma 48", vec![(rect(500., 300., 2400., 1500.), 48.)]),
        ] {
            let frosted = scene(&blurs);
            gpu_milliseconds(&mut renderer, &plain, &frosted, 10);
            let (extra, plain_frame) = gpu_milliseconds(&mut renderer, &plain, &frosted, 200);
            println!(
                "[backdrop-gpu] {label}: {extra:.3} ms over the plain frame ({plain_frame:.3} ms), median of 200 alternating pairs"
            );
        }
    }

    /// A window's surfaces stacked the way an app paints them: a background,
    /// a frame, cards and panels each covering most of the window, rows of
    /// text-sized fills on top, and a frosted composer card near the bottom.
    fn stacked_scene(layers: usize, composer: Bounds<ScaledPixels>, frost_composer: bool) -> Scene {
        let mut scene = Scene::default();
        let width = TARGET.width.0 as f32;
        let height = TARGET.height.0 as f32;
        for layer in 0..layers {
            let inset = layer as f32 * 8.;
            let lightness = 0.08 + layer as f32 * 0.01;
            scene.insert_primitive(quad(
                rect(inset, inset, width - inset * 2., height - inset * 2.),
                gpui::hsla(0.6, 0.05, lightness, 1.),
            ));
        }
        let mut y = 200.;
        while y < height - 400. {
            let mut x = 400.;
            while x < width - 400. {
                scene.insert_primitive(quad(rect(x, y, 14., 22.), gpui::hsla(0., 0., 0.9, 1.)));
                x += 18.;
            }
            y += 44.;
        }
        if frost_composer {
            scene.push_layer(composer);
            scene.insert_backdrop_blur(BackdropBlur {
                order: 0,
                blur_radius: ScaledPixels(16.),
                saturation: 1.4,
                opacity: 1.,
                bounds: composer,
                content_mask: ContentMask { bounds: composer },
                corner_radii: Corners::all(ScaledPixels(16.)),
            });
            scene.insert_primitive(quad(composer, gpui::hsla(0., 0., 0.1, 0.93)));
            scene.pop_layer();
        } else {
            scene.insert_primitive(quad(composer, gpui::hsla(0., 0., 0.1, 0.93)));
        }
        scene.finish();
        scene
    }

    /// Run with `--ignored --nocapture`; prints what one frosted surface costs
    /// a frame whose opaque surfaces overlap, against the same frame unfrosted.
    #[test]
    #[ignore = "measurement, prints GPU time of a frosted frame over stacked surfaces"]
    fn measure_backdrop_blur_gpu_time_over_stacked_surfaces() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        for layers in [4, 12] {
            let composer = rect(1000., 1800., 1400., 260.);
            let plain = stacked_scene(layers, composer, false);
            let frosted = stacked_scene(layers, composer, true);
            gpu_milliseconds(&mut renderer, &plain, &frosted, 10);
            let (extra, plain_frame) = gpu_milliseconds(&mut renderer, &plain, &frosted, 200);
            println!(
                "[backdrop-gpu] {layers} stacked surfaces + frosted composer: {extra:.3} ms over the plain frame ({plain_frame:.3} ms), median of 200 alternating pairs"
            );
        }
    }

    /// Run with `--ignored --nocapture`; prints what blurring before the
    /// frame's pass saves over interrupting it, by how large the blur is.
    #[test]
    #[ignore = "measurement, prints GPU time of a blur before the pass and between two"]
    fn measure_blurring_first_gpu_time() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        let target = {
            let descriptor = super::texture_descriptor(
                TARGET.width.0 as usize,
                TARGET.height.0 as usize,
                objc2_metal::MTLPixelFormat::BGRA8Unorm,
                objc2_metal::MTLStorageMode::Private,
                objc2_metal::MTLTextureUsage::RenderTarget | objc2_metal::MTLTextureUsage::ShaderRead,
            );
            super::new_texture(&renderer.device, &descriptor, "test target").expect("allocating a test target")
        };
        for (width, height) in [(1400., 260.), (1400., 540.), (1400., 1080.), (1400., 1600.), (2400., 1500.), (3000., 1900.)] {
            for layers in [4, 12] {
                let frosted = stacked_scene(layers, rect(200., 100., width, height), true);
                let mut costs = [Vec::new(), Vec::new()];
                for round in 0..210 {
                    for first in [round % 2, 1 - round % 2] {
                        renderer.blurs_first_override = Some(first == 1);
                        let cost = frame_gpu_milliseconds(&mut renderer, &frosted, &target);
                        if round >= 10 {
                            costs[first].push(cost);
                        }
                    }
                }
                let [between, first] = costs.map(|mut costs| {
                    costs.sort_by(f64::total_cmp);
                    costs[costs.len() / 2]
                });
                println!(
                    "[backdrop-gpu] {layers} stacked surfaces + blur over {:.0}% of the window: {between:.3} ms between two passes, {first:.3} ms first ({:+.0}%)",
                    100. * width * height / (TARGET.width.0 * TARGET.height.0) as f32, 100. * (first / between - 1.),
                );
            }
        }
    }
}

#[cfg(test)]
mod hidden_drawable_tests {
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{DevicePixels, PresentOutcome, Scene, size};
    use parking_lot::Mutex;
    use std::sync::Arc;

    fn layer_size(renderer: &MetalRenderer) -> (f64, f64) {
        let layer = renderer.layer().expect("a window renderer has a layer");
        let drawable = layer.drawableSize();
        (drawable.width, drawable.height)
    }

    /// Frosting samples the drawable it blurs, so a window's drawables must
    /// be shader-readable in every build, not only in test builds.
    #[test]
    fn window_drawables_can_be_sampled() {
        let renderer = MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        let layer = renderer.layer().expect("a window renderer has a layer");
        assert!(!layer.framebufferOnly());
    }

    /// A hidden window's layer holds single-pixel drawables, keeps the size
    /// the window wants through resizes made meanwhile, draws nothing, and
    /// gets that size back when shown.
    #[test]
    fn a_hidden_window_shrinks_its_drawables_and_restores_the_latest_size() {
        let mut renderer = MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(size(DevicePixels(3456), DevicePixels(2168)));
        assert_eq!(layer_size(&renderer), (3456., 2168.));

        renderer.release_drawables();
        assert_eq!(layer_size(&renderer), (1., 1.));
        renderer.update_drawable_size(size(DevicePixels(1728), DevicePixels(1084)));
        assert_eq!(layer_size(&renderer), (1., 1.), "a resize while hidden waits");

        let mut scene = Scene::default();
        scene.finish();
        assert_eq!(
            renderer.draw(&scene).outcome,
            PresentOutcome::Deferred,
            "a frame drawn while hidden stays owed instead of presenting a pixel"
        );

        renderer.restore_drawables();
        assert_eq!(layer_size(&renderer), (1728., 1084.));
        renderer.restore_drawables();
        assert_eq!(layer_size(&renderer), (1728., 1084.), "restoring twice is harmless");
    }
}

/// A present that only advances time animations copies the frame presented
/// last and draws just what moved over the clear colour. Whatever the copy
/// brings, the result must be the frame a full draw gives: through a
/// translucent target, around a backdrop blur elsewhere in the window, and
/// with nothing of the previous frame left where the damage is.
#[cfg(test)]
mod partial_present_tests {
    use objc2_metal::{MTLBlitCommandEncoder as _, MTLCommandBuffer as _, MTLCommandEncoder as _, MTLTexture as _};
    use super::{InstanceBufferPool, MetalRenderer, read_texture_to_image, readback::rgba_image, undamaged_rects};
    use gpui::{
        BackdropBlur, Background, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla,
        OpacityCycle, Point, Quad, ScaledPixels, Scene, Underline,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    const SIZE: gpui::Size<DevicePixels> = gpui::Size {
        width: DevicePixels(96),
        height: DevicePixels(64),
    };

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
            corner_radii: Corners::all(ScaledPixels(3.)),
            border_widths: Edges::default(),
        }
    }

    fn target(renderer: &MetalRenderer) -> super::MetalTexture {
        target_of(renderer, SIZE)
    }

    fn target_of(renderer: &MetalRenderer, size: gpui::Size<DevicePixels>) -> super::MetalTexture {
        let descriptor = super::texture_descriptor(
            size.width.0 as usize,
            size.height.0 as usize,
            objc2_metal::MTLPixelFormat::BGRA8Unorm,
            if renderer.is_apple_gpu {
            objc2_metal::MTLStorageMode::Shared
        } else {
            objc2_metal::MTLStorageMode::Managed
        },
            objc2_metal::MTLTextureUsage::RenderTarget | objc2_metal::MTLTextureUsage::ShaderRead,
        );
        super::new_texture(&renderer.device, &descriptor, "test target").expect("allocating a test target")
    }

    fn draw(
        renderer: &mut MetalRenderer,
        scene: &Scene,
        texture: &super::TextureRef,
        previous_frame: Option<&super::TextureRef>,
    ) -> image::RgbaImage {
        draw_over(renderer, scene, texture, SIZE, previous_frame.map(super::Undamaged::CopiedFrom))
    }

    fn draw_over(
        renderer: &mut MetalRenderer,
        scene: &Scene,
        texture: &super::TextureRef,
        size: gpui::Size<DevicePixels>,
        undamaged: Option<super::Undamaged>,
    ) -> image::RgbaImage {
        let command_buffer = renderer
            .render_frame(scene, texture, size, None, undamaged)
            .expect("headless render succeeds");
        if !renderer.is_apple_gpu {
            let blit = command_buffer
                .blitCommandEncoder()
                .expect("creating a blit encoder");
            blit.synchronizeResource(objc2::runtime::ProtocolObject::from_ref(texture));
            blit.endEncoding();
        }
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        rgba_image(read_texture_to_image(texture, renderer.opaque).expect("readback succeeds"))
    }

    #[test]
    fn rebuilt_damage_tracks_old_and_new_pixels_and_copy_only() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_transparency(true);
        renderer.update_intermediate_textures(SIZE)?;
        let scene_at = |x: Option<f32>| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(rect(0., 0., 96., 64.), gpui::blue()));
            if let Some(x) = x {
                scene.insert_primitive(quad(rect(x, 12., 9., 6.), gpui::white()));
            }
            scene.finish();
            scene.advance_time_animations();
            scene
        };
        let mut old = scene_at(None);
        let mut previous = target(&renderer);
        draw(&mut renderer, &old, &previous, None);
        for x in [Some(6.), Some(55.25), Some(55.25), None] {
            let mut scene = scene_at(x);
            scene.compare_static_quads(&old, SIZE);
            assert!(!scene.rebuilt_damage(scene.content_id(), old.last_advanced_at(), SIZE, &mut renderer.damage_rects));
            assert!(!scene.rebuilt_damage(old.content_id(), None, SIZE, &mut renderer.damage_rects));
            assert!(scene.rebuilt_damage(old.content_id(), old.last_advanced_at(), SIZE, &mut renderer.damage_rects));
            assert_eq!(renderer.damage_rects.is_empty(), old.quads == scene.quads);
            let next = target(&renderer);
            let partial = draw(&mut renderer, &scene, &next, Some(&previous));
            let reference = target(&renderer);
            assert_eq!(partial, draw(&mut renderer, &scene, &reference, None));
            previous = next;
            old = scene;
        }
        let mut pulse = pulsing_scene();
        pulse.compare_static_quads(&old, SIZE);
        assert!(!pulse.rebuilt_damage(old.content_id(), old.last_advanced_at(), SIZE, &mut renderer.damage_rects), "a blur came");
        pulse.advance_time_animations();
        let previous = target(&renderer);
        draw(&mut renderer, &pulse, &previous, None);
        let mut again = pulsing_scene();
        again.compare_static_quads(&pulse, SIZE);
        again.advance_time_animations();
        assert!(again.rebuilt_damage(pulse.content_id(), pulse.last_advanced_at(), SIZE, &mut renderer.damage_rects));
        assert!(!renderer.damage_rects.is_empty(), "what pulses is drawn again");
        let next = target(&renderer);
        let partial = draw(&mut renderer, &again, &next, Some(&previous));
        let reference = target(&renderer);
        assert_eq!(partial, draw(&mut renderer, &again, &reference, None));
        Ok(())
    }

    /// Moving a region of a composited drawable is valid only if every
    /// pixel in the overlap moves with it. A fixed selection breaks that
    /// invariant even with integral motion and an opaque background.
    #[test]
    fn translated_pixels_match_only_an_isolated_scroll_layer() -> anyhow::Result<()> {
        use super::{MTLOrigin, MTLSize};
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_intermediate_textures(SIZE)?;
        let scene_at = |offset: i32, overlay: bool| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(rect(0., 0., 96., 64.), gpui::white()));
            let mask = ContentMask { bounds: rect(16., 8., 64., 48.) };
            for row in -4..10 {
                let y = (row * 9 + offset) as f32;
                scene.insert_primitive(Quad {
                    content_mask: mask,
                    ..quad(rect(18., y, 43., 7.), gpui::blue())
                });
            }
            if overlay {
                scene.insert_primitive(quad(rect(46., 26., 28., 6.), gpui::black()));
            }
            scene.finish();
            scene
        };
        for overlay in [false, true] {
            let previous = target(&renderer);
            draw(&mut renderer, &scene_at(0, overlay), &previous, None);
            for shift in [-7_i32, 13] {
                let scene = scene_at(shift, overlay);
                let next = target(&renderer);
                let height = shift.abs();
                renderer.damage_rects = vec![Bounds {
                    origin: gpui::point(DevicePixels(16), DevicePixels(if shift > 0 { 8 } else { 56 - height })),
                    size: gpui::size(DevicePixels(64), DevicePixels(height)),
                }];
                // In this prototype the ordinary partial pass paints the
                // exposed strip and preserves the static border. Overwrite
                // its same-coordinate interior copy with the moved pixels.
                let buffer = renderer.render_frame(&scene, &next, SIZE, None, Some(super::Undamaged::CopiedFrom(&previous)))?;
                let blit = buffer.blitCommandEncoder().ok_or_else(|| anyhow::anyhow!("missing scroll blit"))?;
                // SAFETY: Each 64 by (48 - height) region lies within the
                // 96 by 64 target, and the textures are distinct.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        &previous, 0, 0, MTLOrigin { x: 16, y: (8 - shift.min(0)) as usize, z: 0 },
                        MTLSize { width: 64, height: (48 - height) as usize, depth: 1 },
                        &next, 0, 0, MTLOrigin { x: 16, y: (8 + shift.max(0)) as usize, z: 0 },
                    );
                }
                if !renderer.is_apple_gpu {
                    blit.synchronizeResource(objc2::runtime::ProtocolObject::from_ref(&*next));
                }
                blit.endEncoding();
                buffer.commit();
                buffer.waitUntilCompleted();
                let translated = rgba_image(read_texture_to_image(&next, renderer.opaque)?);
                let reference = target(&renderer);
                let full = draw(&mut renderer, &scene, &reference, None);
                assert_eq!(translated == full, !overlay, "shift={shift}, overlay={overlay}");
            }
        }
        Ok(())
    }

    fn glyph_tile(renderer: &MetalRenderer) -> anyhow::Result<gpui::AtlasTile> {
        use gpui::PlatformAtlas as _;
        let key = gpui::AtlasKey::Glyph(gpui::RenderGlyphParams {
            font_id: gpui::FontId(0), glyph_id: gpui::GlyphId(1), font_size: gpui::px(14.),
            subpixel_variant: Default::default(), scale_factor: 2., is_emoji: false,
            subpixel_rendering: false, dilation: 0,
        });
        renderer.sprite_atlas().get_or_insert_with(key, &mut || {
            Ok(Some((gpui::size(DevicePixels(8), DevicePixels(8)), std::borrow::Cow::Owned(vec![255; 64]))))
        })?.ok_or_else(|| anyhow::anyhow!("missing glyph"))
    }

    fn glyph_scene(tile: gpui::AtlasTile, y: f32, mixed: bool) -> Scene {
        let mut scene = Scene::default();
        let viewport = rect(0., 0., 96., 64.);
        scene.rounded_clips.push(gpui::RoundedClipNode {
            bounds: viewport, corner_radii: Corners::all(ScaledPixels(12.)), ..Default::default()
        });
        for i in 0..32 {
            let bounds = rect((i % 8) as f32 * 12., (i / 8) as f32 * 14. + y, 8., 8.);
            let mut sprite = gpui::MonochromeSprite {
                tile, bounds, content_mask: ContentMask { bounds: viewport },
                color: gpui::black(), effect: Default::default(),
                transformation: gpui::TransformationMatrix::unit(),
                rounded_clip: 1, clip_padding: 0, order: 0, pad: 0,
            };
            if mixed && i == 9 {
                sprite.effect.kind = 1;
                sprite.effect.origin = bounds.origin;
                sprite.effect.highlight_color = gpui::white();
                sprite.effect.band_width = 9.;
            }
            if mixed && i == 10 {
                sprite.transformation = sprite.transformation.translate(gpui::point(ScaledPixels(3.), ScaledPixels(0.)));
            }
            scene.insert_primitive(sprite);
        }
        scene.finish();
        scene
    }

    #[test]
    fn repeated_glyph_damage_reuses_indices_and_invalidates_on_change() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_transparency(true);
        renderer.update_intermediate_textures(SIZE)?;
        renderer.cull_damage = false;
        renderer.compact_glyphs = false;
        renderer.sparse_glyphs = true;
        let tile = glyph_tile(&renderer)?;
        let first = glyph_scene(tile, 0., true);
        let second = glyph_scene(tile, 3., true);
        let previous = target(&renderer);
        let next = target(&renderer);
        for scene in [&first, &second] {
            let reference = draw(&mut renderer, scene, &previous, None);
            for x in [10, 70] {
                renderer.damage_rects = vec![Bounds::new(
                    gpui::point(DevicePixels(x), DevicePixels(12)),
                    gpui::size(DevicePixels(24), DevicePixels(12)),
                )];
                for step in 1..=4 {
                    let actual = draw(&mut renderer, scene, &next, Some(&previous));
                    assert_eq!(actual, reference);
                    let selection = renderer.glyph_coverage.selection.as_ref();
                    assert_eq!(selection.is_some(), step >= super::GlyphCoverage::BUILT_AFTER);
                    if let Some(selection) = selection {
                        assert!(selection.indices.len() < scene.monochrome_sprites.len() / 2);
                        assert!(selection.indices.contains(&10), "keep the transformed glyph");
                    }
                }
            }
        }
        // Simulate a transition moving a glyph into a stationary damage
        // rectangle after selection. The old position is outside the
        // viewport, so the same rectangle covers both samples.
        let mut moving = glyph_scene(tile, 0., false);
        let glyph = &mut moving.monochrome_sprites[0];
        glyph.pad = 1;
        glyph.bounds = rect(-16., 15., 8., 8.);
        glyph.color = gpui::white();
        let before = draw(&mut renderer, &moving, &previous, None);
        renderer.damage_rects = vec![Bounds::new(
            gpui::point(DevicePixels(10), DevicePixels(12)),
            gpui::size(DevicePixels(24), DevicePixels(12)),
        )];
        for _ in 0..super::GlyphCoverage::BUILT_AFTER {
            assert_eq!(draw(&mut renderer, &moving, &next, Some(&previous)), before);
        }
        moving.monochrome_sprites[0].bounds = rect(13., 15., 8., 8.);
        let moved = draw(&mut renderer, &moving, &next, Some(&previous));
        assert_ne!(moved, before);
        assert!(renderer.glyph_coverage.selection.is_some());
        renderer.release_intermediate_textures();
        assert!(renderer.glyph_coverage.selection.is_none());
        assert_eq!(moved, draw(&mut renderer, &moving, &next, None));
        Ok(())
    }

    #[test]
    fn glyph_layer_matches_fresh_upload_and_rejects_fractional_motion() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_transparency(true);
        renderer.update_intermediate_textures(SIZE)?;
        let tile = glyph_tile(&renderer)?;
        let previous = target(&renderer);
        let next = target(&renderer);
        let reference = target(&renderer);
        renderer.cull_damage = true;
        renderer.compact_glyphs = true;
        renderer.reuse_glyph_layers = true;
        let original = draw(&mut renderer, &glyph_scene(tile, 0., false), &previous, None);
        let layer = renderer.glyph_layer.as_ref().ok_or_else(|| anyhow::anyhow!("missing layer"))?;
        assert_eq!(layer.displacement(&glyph_scene(tile, 0.5, false).monochrome_sprites), None);
        let moved = glyph_scene(tile, 3., false);
        assert_eq!(layer.displacement(&moved.monochrome_sprites), Some([0., 3.]));
        let shifted = draw(&mut renderer, &moved, &next, None);
        assert_ne!(shifted, original);
        renderer.reuse_glyph_layers = false;
        assert_eq!(shifted, draw(&mut renderer, &moved, &reference, None));
        let mixed = glyph_scene(tile, 0., true);
        renderer.damage_rects.push(Bounds::new(gpui::point(DevicePixels(10), DevicePixels(12)),
            gpui::size(DevicePixels(30), DevicePixels(12))));
        let partial = draw(&mut renderer, &mixed, &next, Some(&previous));
        assert_eq!(partial, draw(&mut renderer, &mixed, &reference, None));
        renderer.compact_glyphs = false;
        assert_eq!(partial, draw(&mut renderer, &mixed, &reference, None));
        assert_eq!(partial.get_pixel(0, 0)[3], 0);
        assert!(partial.get_pixel(16, 18)[0] > 200);
        assert_eq!(partial.get_pixel(25, 18)[3], 0);
        assert_eq!(partial.get_pixel(33, 18)[3], 255);
        Ok(())
    }

    #[test]
    #[ignore = "GPU and encoding measurements on plain glyphs and mixed effects"]
    fn measure_glyph_upload_and_damage() -> anyhow::Result<()> {
        use std::time::Instant;
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_transparency(true);
        let tile = glyph_tile(&renderer)?;
        renderer.update_intermediate_textures(SIZE)?;
        let image = target(&renderer);
        let mixed = draw(&mut renderer, &glyph_scene(tile, 0., true), &image, None);
        println!("mixed checksum={}", mixed.as_raw().iter().fold(0u64, |sum, &byte| sum.wrapping_mul(31).wrapping_add(byte as u64)));
        let viewport = gpui::size(DevicePixels(1728), DevicePixels(1084));
        renderer.update_intermediate_textures(viewport)?;
        let targets = [0, 1].map(|_| super::new_texture(&renderer.device, &super::texture_descriptor(
            1728, 1084, objc2_metal::MTLPixelFormat::BGRA8Unorm,
            objc2_metal::MTLStorageMode::Private,
            objc2_metal::MTLTextureUsage::RenderTarget | objc2_metal::MTLTextureUsage::ShaderRead,
        ), "glyph benchmark"));
        let [first, second] = targets;
        let targets = [first?, second?];
        let mut scene = Scene::default();
        let mut glyph = glyph_scene(tile, 0., false).monochrome_sprites[0];
        glyph.content_mask.bounds = rect(0., 0., 1728., 1084.);
        glyph.rounded_clip = 0;
        for index in 0..4096 {
            glyph.bounds = rect((index % 128) as f32 * 12., (index / 128) as f32 * 22., 8., 8.);
            scene.insert_primitive(glyph);
        }
        scene.finish();
        for mode in ["full", "partial", "copy"] {
            let mut cpu = Vec::new();
            let mut gpu = Vec::new();
            for step in 0..25 {
                renderer.damage_rects.clear();
                if mode == "partial" {
                    renderer.damage_rects.push(Bounds::new(gpui::point(DevicePixels(50), DevicePixels(40)),
                        gpui::size(DevicePixels(48), DevicePixels(48))));
                }
                let started = Instant::now();
                let buffer = renderer.render_frame(&scene, &targets[step % 2], viewport, None,
                    (mode != "full").then_some(super::Undamaged::CopiedFrom(&targets[(step + 1) % 2])))?;
                let encode = started.elapsed().as_secs_f64() * 1000.;
                buffer.commit();
                buffer.waitUntilCompleted();
                if step >= 4 {
                    cpu.push(encode);
                    let start = buffer.GPUStartTime();
                    assert!(start > 0. && buffer.GPUEndTime() >= start);
                    gpu.push((buffer.GPUEndTime() - start) * 1000.);
                }
            }
            cpu.sort_by(f64::total_cmp);
            gpu.sort_by(f64::total_cmp);
            println!("{mode} encode_ms={:.4} gpu_ms={:.4}", cpu[10], gpu[10]);
        }
        Ok(())
    }

    fn pulsing_scene() -> Scene {
        let mut scene = Scene::default();
        for index in 0..8 {
            let alpha = if index % 2 == 0 { 1. } else { 0.6 };
            scene.insert_primitive(quad(
                rect(index as f32 * 12., 0., 12., 64.),
                gpui::hsla(index as f32 / 8., 0.7, 0.5, alpha),
            ));
        }
        // Opaque cards over opaque stripes under the lone pulses: the depth
        // prepass of each damaged rectangle has to keep them apart.
        scene.insert_primitive(quad(rect(2., 2., 16., 14.), gpui::hsla(0., 0., 0.4, 1.)));
        scene.insert_primitive(quad(rect(26., 36., 14., 14.), gpui::hsla(0., 0., 0.7, 1.)));
        let cycle = OpacityCycle::new(
            std::time::Duration::from_millis(900),
            [(0.0, 0.2), (0.5, 1.0), (0.75, 0.6), (1.0, 0.2)],
        );
        // Beneath the frosted surface, so the frosting changes as it pulses.
        scene.insert_opacity_cycled_quad(
            quad(rect(78., 48., 6., 6.), gpui::hsla(0.3, 0.9, 0.5, 1.)),
            cycle.phase(0.25),
        );
        let frosted = rect(60., 28., 32., 32.);
        scene.insert_backdrop_blur(BackdropBlur {
            order: 0,
            blur_radius: ScaledPixels(3.),
            saturation: 1.4,
            opacity: 1.,
            bounds: frosted,
            content_mask: ContentMask { bounds: frosted },
            corner_radii: Corners::all(ScaledPixels(6.)),
        });
        scene.insert_primitive(quad(frosted, gpui::hsla(0., 0., 0.1, 0.5)));
        // On the frosted surface, as a spinner in a frosted composer is.
        scene.insert_opacity_cycled_quad(
            quad(rect(66., 34., 8., 8.), gpui::hsla(0.8, 0.8, 0.6, 1.)),
            cycle.phase(0.75),
        );
        scene.insert_opacity_cycled_quad(quad(rect(6., 6., 10., 8.), gpui::hsla(0.6, 0.8, 0.6, 1.)), cycle);
        scene.insert_opacity_cycled_quad(
            quad(rect(30., 40., 8., 8.), gpui::hsla(0.1, 0.8, 0.6, 1.)),
            cycle.phase(0.5),
        );
        // A batch that collapses the depth range, ordered last because it
        // crosses the pulse and the frosted surface, ends every rectangle.
        let underlined = rect(0., 44., 96., 2.);
        scene.insert_primitive(Underline {
            order: 0,
            wave_thickness: ScaledPixels(2.),
            bounds: underlined,
            content_mask: ContentMask { bounds: underlined },
            color: gpui::hsla(0.5, 0.5, 0.5, 1.),
            thickness: ScaledPixels(2.),
            wavy: false.into(),
            rounded_clip: 0,
            clip_padding: 0,
        });
        scene.finish();
        scene
    }

    #[test]
    fn disjoint_damage_preserves_the_gap_even_under_a_full_window_quad() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_transparency(true);
        renderer.update_intermediate_textures(SIZE)?;
        let solid = |color| {
            let mut scene = Scene::default();
            let mut fill = quad(rect(0., 0., 96., 64.), color);
            fill.corner_radii = Corners::default();
            scene.insert_primitive(fill);
            scene.insert_primitive(quad(rect(0., 0., 96., 64.), gpui::black().opacity(0.3)));
            scene.finish();
            scene
        };
        let previous = target(&renderer);
        let old = draw(&mut renderer, &solid(gpui::blue().opacity(0.5)), &previous, None);
        let scene = solid(gpui::white());
        let reference = target(&renderer);
        let fresh = draw(&mut renderer, &scene, &reference, None);
        let islands = [(0, 0, 13, 14), (35, 7, 1, 56), (50, 51, 46, 13)];
        for (left, top, width, height) in islands {
            renderer.damage_rects.push(Bounds::new(
                gpui::point(DevicePixels(left), DevicePixels(top)),
                gpui::size(DevicePixels(width), DevicePixels(height)),
            ));
        }
        let next = target(&renderer);
        let partial = draw(&mut renderer, &scene, &next, Some(&previous));
        for (x, y, pixel) in partial.enumerate_pixels() {
            let changed = islands.iter().any(|&(left, top, width, height)| {
                (left..left + width).contains(&(x as i32)) && (top..top + height).contains(&(y as i32))
            });
            let expected = if changed { &fresh } else { &old };
            assert_eq!(pixel, expected.get_pixel(x, y), "at ({x}, {y})");
        }
        Ok(())
    }

    #[test]
    fn a_partial_present_draws_what_a_full_one_does() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);
        renderer
            .update_intermediate_textures(SIZE)
            .expect("allocating intermediate textures");
        renderer.cull_damage = true;
        let mut scene = pulsing_scene();

        scene.advance_time_animations();
        let previous = target(&renderer);
        draw(&mut renderer, &scene, &previous, None);

        let presented_at = scene.last_advanced_at();
        scene.advance_time_animations();
        assert!(scene.time_animation_damage(SIZE, presented_at, &mut renderer.damage_rects));
        assert_eq!(
            renderer.damage_rects.len(),
            3,
            "one rectangle per lone pulse, and one holding the frosted surface and both pulses on it"
        );
        let magenta = [255u8, 0, 255, 255];
        for rect in &renderer.damage_rects {
            let width = rect.size.width.0 as usize;
            let height = rect.size.height.0 as usize;
            let pixels = magenta.repeat(width * height);
            // SAFETY: The region lies inside the CPU-accessible BGRA8 texture and `pixels` holds
            // every one of its rows.
            unsafe {
                previous.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    objc2_metal::MTLRegion {
                        origin: objc2_metal::MTLOrigin {
                            x: rect.origin.x.0 as usize,
                            y: rect.origin.y.0 as usize,
                            z: 0,
                        },
                        size: objc2_metal::MTLSize {
                            width,
                            height,
                            depth: 1,
                        },
                    },
                    0,
                    std::ptr::NonNull::from(pixels.as_slice()).cast(),
                    width * 4,
                );
            }
        }
        let partial_target = target(&renderer);
        let partial = draw(&mut renderer, &scene, &partial_target, Some(&previous));
        let full_target = target(&renderer);
        let full = draw(&mut renderer, &scene, &full_target, None);

        assert_eq!((renderer.partial_presents, renderer.full_presents), (1, 2));
        let mismatch = full
            .enumerate_pixels()
            .find(|(x, y, pixel)| partial.get_pixel(*x, *y) != *pixel);
        assert!(
            mismatch.is_none(),
            "partial present differs at {:?}: partial {:?}",
            mismatch,
            mismatch.map(|(x, y, _)| partial.get_pixel(x, y)),
        );
    }

    /// A card easing in over striped content between two presents draws
    /// the same frame partially as fully: where it was is drawn again
    /// beneath it, and where it is now.
    #[test]
    fn a_partial_present_of_a_moving_transition_draws_what_a_full_one_does() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);
        renderer
            .update_intermediate_textures(SIZE)
            .expect("allocating intermediate textures");
        let mut scene = Scene::default();
        for index in 0..8 {
            scene.insert_primitive(quad(
                rect(index as f32 * 12., 0., 12., 64.),
                gpui::hsla(index as f32 / 8., 0.7, 0.5, 1.),
            ));
        }
        let started_at = std::time::Instant::now();
        scene.insert_transitioned_quad(
            Quad {
                content_mask: ContentMask { bounds: rect(0., 0., 96., 64.) },
                ..quad(rect(20., 30., 24., 10.), gpui::hsla(0., 0., 0.95, 0.8))
            },
            gpui::TimeTransition::new(started_at, std::time::Duration::from_secs(2))
                .offset(Point { x: gpui::px(0.), y: gpui::px(12.) }, Point::default())
                .opacity(0.2, 1.0),
            1.0,
        );
        scene.finish();

        scene.advance_time_animations();
        let previous = target(&renderer);
        draw(&mut renderer, &scene, &previous, None);
        let presented_at = scene.last_advanced_at();
        // Long enough for the card to travel several of its 12 pixels, more
        // than the slack a damage rectangle has.
        std::thread::sleep(std::time::Duration::from_millis(600));
        scene.advance_time_animations();
        assert!(scene.time_animation_damage(SIZE, presented_at, &mut renderer.damage_rects));
        assert!(!renderer.damage_rects.is_empty());

        let partial_target = target(&renderer);
        let partial = draw(&mut renderer, &scene, &partial_target, Some(&previous));
        let full_target = target(&renderer);
        let full = draw(&mut renderer, &scene, &full_target, None);
        assert_eq!(renderer.partial_presents, 1);
        let mismatch = full
            .enumerate_pixels()
            .find(|(x, y, pixel)| partial.get_pixel(*x, *y) != *pixel);
        assert!(
            mismatch.is_none(),
            "partial present differs at {:?}: partial {:?}",
            mismatch,
            mismatch.map(|(x, y, _)| partial.get_pixel(x, y)),
        );
    }

    fn draw_kept(renderer: &mut MetalRenderer, scene: &Scene, texture: &super::TextureRef) -> image::RgbaImage {
        let command_buffer = renderer
            .render_frame(scene, texture, SIZE, None, Some(super::Undamaged::Kept))
            .expect("headless render succeeds");
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        super::readback::rgba_image(
            read_texture_to_image(texture, renderer.opaque).expect("readback succeeds"),
        )
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, limit: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) % u64::from(limit)) as u32
        }

        fn rect(&mut self, largest: u32) -> Bounds<ScaledPixels> {
            let quarter = |value: u32| value as f32 / 4.;
            rect(
                quarter(self.below(4 * 90)), quarter(self.below(4 * 58)),
                quarter(4 + self.below(4 * largest)), quarter(4 + self.below(4 * largest)),
            )
        }

        fn color(&mut self) -> Hsla {
            let alpha = if self.below(2) == 0 { 1. } else { self.below(100) as f32 / 100. };
            gpui::hsla(self.below(360) as f32 / 360., 0.8, self.below(100) as f32 / 100., alpha)
        }
    }

    /// Every kind of primitive the damage of a frame can cut through, the
    /// blurs at the places given.
    fn random_scene(random: &mut Random, tile: gpui::AtlasTile, blurs: &[Bounds<ScaledPixels>]) -> Scene {
        let mut scene = Scene::default();
        let viewport = rect(0., 0., 96., 64.);
        scene.rounded_clips.push(gpui::RoundedClipNode {
            bounds: rect(7.5, 5.25, 70., 50.), corner_radii: Corners::all(ScaledPixels(14.)), ..Default::default()
        });
        if random.below(3) > 0 {
            scene.insert_primitive(Quad { corner_radii: Corners::default(), ..quad(viewport, random.color()) });
        }
        let mut blurs = blurs.iter();
        for index in 0..60 {
            let bounds = random.rect(40);
            let content_mask = ContentMask { bounds: if random.below(2) == 0 { viewport } else { random.rect(60) } };
            let rounded_clip = random.below(2);
            match random.below(7) {
                0 => scene.insert_primitive(gpui::Shadow {
                    order: 0, blur_radius: ScaledPixels(random.below(8) as f32), bounds,
                    corner_radii: Corners::all(ScaledPixels(4.)), content_mask, color: random.color(),
                    element_bounds: bounds, element_corner_radii: Corners::all(ScaledPixels(4.)),
                    inset: 0, pad: 0, rounded_clip, clip_padding: 0,
                }),
                1 => scene.insert_primitive(Underline {
                    order: 0, wave_thickness: ScaledPixels(2.), content_mask,
                    bounds: Bounds { size: gpui::size(bounds.size.width, ScaledPixels(6.)), ..bounds },
                    color: random.color(), thickness: ScaledPixels(2.), wavy: (random.below(2) == 0).into(),
                    rounded_clip, clip_padding: 0,
                }),
                2 | 3 => {
                    let mut sprite = gpui::MonochromeSprite {
                        tile, bounds: Bounds { size: gpui::size(ScaledPixels(8.), ScaledPixels(8.)), ..bounds },
                        content_mask, color: random.color(), effect: Default::default(),
                        transformation: gpui::TransformationMatrix::unit(),
                        rounded_clip, clip_padding: 0, order: 0, pad: 0,
                    };
                    if random.below(2) == 0 {
                        sprite.effect.kind = 1;
                        sprite.effect.origin = bounds.origin;
                        sprite.effect.highlight_color = random.color();
                        sprite.effect.band_width = 9.;
                    }
                    if random.below(4) == 0 {
                        // Drawn elsewhere than its bounds.
                        let by = [80, 50].map(|extent| ScaledPixels(random.below(extent) as f32 - extent as f32 / 2.));
                        sprite.transformation = sprite.transformation.translate(gpui::point(by[0], by[1]));
                    }
                    scene.insert_primitive(sprite)
                }
                _ => scene.insert_primitive(Quad {
                    rounded_clip, content_mask,
                    border_color: random.color(),
                    border_widths: Edges::all(ScaledPixels(random.below(3) as f32)),
                    corner_radii: Corners::all(ScaledPixels(random.below(9) as f32)),
                    ..quad(bounds, random.color())
                }),
            }
            if index % 20 == 19 && let Some(&bounds) = blurs.next() {
                scene.insert_backdrop_blur(BackdropBlur {
                    order: 0, blur_radius: ScaledPixels(3.), saturation: 1.4, opacity: 1., bounds,
                    content_mask: ContentMask { bounds: viewport }, corner_radii: Corners::all(ScaledPixels(6.)),
                });
            }
        }
        scene.finish();
        scene
    }

    /// Disjoint device rectangles that hold the whole of any blur they reach,
    /// as the scene's damage does.
    fn random_damage(random: &mut Random, blurs: &[Bounds<ScaledPixels>]) -> Vec<Bounds<DevicePixels>> {
        let device = |left: i32, top: i32, right: i32, bottom: i32| {
            let (left, top) = (left.clamp(0, 95), top.clamp(0, 63));
            Bounds::new(
                gpui::point(DevicePixels(left), DevicePixels(top)),
                gpui::size(DevicePixels(right.clamp(left + 1, 96) - left), DevicePixels(bottom.clamp(top + 1, 64) - top)),
            )
        };
        let blurs: Vec<_> = blurs.iter().map(|blur| device(
            blur.left().0.floor() as i32 - 1, blur.top().0.floor() as i32 - 1,
            blur.right().0.ceil() as i32 + 1, blur.bottom().0.ceil() as i32 + 1,
        )).collect();
        let mut damage: Vec<Bounds<DevicePixels>> = Vec::new();
        for _ in 0..1 + random.below(4) {
            let (left, top) = (random.below(96) as i32, random.below(64) as i32);
            let mut rect = device(left, top, left + 1 + random.below(30) as i32, top + 1 + random.below(24) as i32);
            loop {
                let before = rect;
                for blur in &blurs {
                    if rect.intersects(blur) {
                        rect = rect.union(blur);
                    }
                }
                damage.retain(|other| {
                    let apart = !other.intersects(&rect);
                    if !apart {
                        rect = rect.union(other);
                    }
                    apart
                });
                if rect == before {
                    break;
                }
            }
            damage.push(rect);
        }
        damage
    }

    /// Damage drawn into a kept frame gives the bytes of the new frame
    /// inside it and leaves the bytes of the old one everywhere else.
    #[test]
    fn a_kept_frame_changes_exactly_inside_random_damage() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_intermediate_textures(SIZE)?;
        let tile = glyph_tile(&renderer)?;
        let mut random = Random(7);
        let kept = target(&renderer);
        let reference = target(&renderer);
        let copied = target(&renderer);
        for round in 0..400 {
            renderer.update_transparency(round % 2 == 0);
            let blurs: Vec<_> = (0..random.below(3)).map(|_| random.rect(24)).collect();
            let old_scene = random_scene(&mut random, tile, &blurs);
            let old = draw(&mut renderer, &old_scene, &kept, None);
            let scene = random_scene(&mut random, tile, &blurs);
            let fresh = draw(&mut renderer, &scene, &reference, None);
            let damage = random_damage(&mut random, &blurs);
            renderer.damage_rects = damage.clone();
            let from_copy = draw(&mut renderer, &scene, &copied, Some(&kept));
            renderer.damage_rects = damage.clone();
            let partial = draw_kept(&mut renderer, &scene, &kept);
            assert!(from_copy == partial, "round {round}, {damage:?}, blurs {blurs:?}");
            for (x, y, pixel) in partial.enumerate_pixels() {
                let at = gpui::point(DevicePixels(x as i32), DevicePixels(y as i32));
                let changed = damage.iter().any(|rect| {
                    (rect.left()..rect.right()).contains(&at.x) && (rect.top()..rect.bottom()).contains(&at.y)
                });
                let expected = if changed { &fresh } else { &old };
                assert_eq!(pixel, expected.get_pixel(x, y),
                    "round {round} at ({x}, {y}), damaged {changed}, {damage:?}, blurs {blurs:?}");
            }
        }
        Ok(())
    }

    /// A blur that goes before the frame's pass gives the bytes that one
    /// between two passes does, across the window's edges, whole and partial.
    #[test]
    fn blurring_first_draws_what_blurring_between_passes_does() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        if !renderer.is_apple_gpu {
            return Ok(());
        }
        renderer.update_intermediate_textures(SIZE)?;
        let tile = glyph_tile(&renderer)?;
        let mut random = Random(11);
        let (first, between) = (target(&renderer), target(&renderer));
        for round in 0..400 {
            renderer.update_transparency(round % 2 == 0);
            let mut blur = random.rect(if round % 8 == 0 { 90 } else { 30 });
            blur.origin.x.0 -= 10.;
            blur.origin.y.0 -= 10.;
            let scene = random_scene(&mut random, tile, &[blur]);
            let damage = random_damage(&mut random, &[blur]);
            for undamaged in [None, Some(super::Undamaged::Kept)] {
                let [ahead, interrupted] = [(true, &first), (false, &between)].map(|(ahead, texture)| {
                    renderer.blurs_first_override = Some(ahead);
                    renderer.damage_rects = if undamaged.is_some() { damage.clone() } else { Vec::new() };
                    draw_over(&mut renderer, &scene, texture, SIZE, undamaged)
                });
                assert!(ahead == interrupted, "round {round}, blur {blur:?}, partial {}", undamaged.is_some());
            }
        }
        assert!(renderer.beneath_blur.is_some(), "none went first");
        Ok(())
    }

    /// Menus, hover cards and toasts come and go beside a frosted composer or
    /// over it, the window is resized, and frames between those are partial:
    /// each shows what it does with every blur between two passes.
    #[test]
    fn blurs_that_come_and_go_draw_the_same_on_either_path() -> anyhow::Result<()> {
        let headless = || MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())));
        let (mut renderer, mut reference) = (headless()?, headless()?);
        reference.blurs_first_override = Some(false);
        let tile = glyph_tile(&renderer)?;
        glyph_tile(&reference)?;
        let composer = rect(20., 48., 40., 12.);
        let (menu, card, toast) = (rect(24., 30., 20., 24.), rect(50.5, 40., 24., 16.), rect(76., -4., 28., 14.));
        let size = |width: i32, height: i32| gpui::size(DevicePixels(width), DevicePixels(height));
        let mut went_first = 0;
        for seed in 0..12 {
            for (step, (blurs, size)) in [
                (vec![composer], SIZE),
                (vec![composer, menu], SIZE),
                (vec![composer], SIZE),
                (vec![composer, card, toast], SIZE),
                (vec![composer, menu, card], SIZE),
                (vec![toast], SIZE),
                (vec![], SIZE),
                (vec![composer], SIZE),
                (vec![composer], size(120, 80)),
                (vec![composer], size(80, 56)),
                (vec![composer, menu], size(80, 56)),
                (vec![composer], size(96, 64)),
            ].into_iter().enumerate() {
                renderer.update_intermediate_textures(size)?;
                reference.update_intermediate_textures(size)?;
                let (kept, held) = (target_of(&renderer, size), target_of(&reference, size));
                let mut random = Random(seed * 100 + step as u64);
                for partial in [false, true, true] {
                    let scene = random_scene(&mut random, tile, &blurs);
                    let damage = random_damage(&mut random, &blurs).into_iter()
                        .map(|rect| rect.intersect(&Bounds { origin: Point::default(), size }))
                        .filter(|rect| !rect.is_empty())
                        .collect::<Vec<_>>();
                    let [now, expected] = [(&mut renderer, &kept), (&mut reference, &held)].map(|(renderer, texture)| {
                        renderer.damage_rects = if partial { damage.clone() } else { Vec::new() };
                        draw_over(renderer, &scene, texture, size, partial.then_some(super::Undamaged::Kept))
                    });
                    assert!(now == expected, "seed {seed}, step {step}, partial {partial}, {blurs:?}, {size:?}");
                    went_first += usize::from(renderer.blurred_first(&scene, None, &kept, size).is_some());
                }
            }
        }
        assert!(!renderer.is_apple_gpu || went_first > 100, "{went_first} frames blurred first");
        assert!(reference.beneath_blur.is_none());
        Ok(())
    }

    /// Every frame lands whole and in order, and nothing writes to the one on
    /// the layer until the next lands, however late that is.
    #[cfg(target_os = "macos")]
    #[test]
    fn frames_that_land_late_are_never_torn_or_stale() -> anyhow::Result<()> {
        use gpui::PresentOutcome;
        use objc2_core_foundation::CFRetained;
        use objc2_io_surface::IOSurfaceRef;
        use std::time::Duration;

        fn read(surface: &IOSurfaceRef) -> image::RgbaImage {
            let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("a Metal device");
            let texture = crate::surface_swapchain::surface_texture(&device, surface, SIZE)
                .expect("a texture of the surface");
            super::readback::rgba_image(read_texture_to_image(&texture, true).expect("readback succeeds"))
        }

        #[derive(Default)]
        struct Shown {
            frames: Vec<image::RgbaImage>,
            surface: Option<CFRetained<IOSurfaceRef>>,
            written_while_shown: Vec<usize>,
        }
        // SAFETY: The surface is only read, by the thread that holds the lock around this.
        unsafe impl Send for Shown {}

        let mut renderer = MetalRenderer::new(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false)?;
        let shown = Arc::new(Mutex::new(Shown::default()));
        let Some(swapchain) = &renderer.swapchain else { return Ok(()) };
        swapchain.presenter.record({
            let shown = shown.clone();
            move |frame| {
                if let Some(command_buffer) = &frame.command_buffer {
                    command_buffer.waitUntilCompleted();
                }
                let shown = &mut *shown.lock();
                std::thread::sleep(Duration::from_micros(shown.frames.len() as u64 % 5 * 700));
                if let (Some(surface), Some(last)) = (&shown.surface, shown.frames.last()) && read(surface) != *last {
                    shown.written_while_shown.push(shown.frames.len());
                }
                shown.frames.push(read(&frame.surface));
                shown.surface = Some(frame.surface.clone());
            }
        });
        renderer.update_drawable_size(SIZE);
        let tile = glyph_tile(&renderer)?;
        let mut random = Random(11);
        let mut presented: Vec<Scene> = Vec::new();
        while presented.len() < 120 {
            // Now and then the same frame again, which needs no GPU work.
            let scene = match presented.pop() {
                Some(last) if random.below(4) == 0 => last,
                last => {
                    presented.extend(last);
                    let blurs: Vec<_> = (0..random.below(3)).map(|_| random.rect(24)).collect();
                    random_scene(&mut random, tile, &blurs)
                }
            };
            renderer.set_presents_with_transaction(random.below(6) == 0);
            // Every surface may be busy: the GPU counts as reading one until
            // it has drawn the frame.
            while renderer.draw(&scene).outcome == PresentOutcome::Deferred {
                std::thread::sleep(Duration::from_micros(200));
            }
            presented.push(scene);
        }
        let Some(swapchain) = &renderer.swapchain else { return Ok(()) };
        swapchain.presenter.wait();
        let shown = std::mem::take(&mut *shown.lock());
        assert_eq!(shown.written_while_shown, Vec::<usize>::new());
        let mut frames = shown.frames;
        frames.dedup();
        for (index, scene) in presented.iter().enumerate() {
            let expected = super::readback::rgba_image(renderer.render_scene_to_image(scene, SIZE)?);
            assert!(frames.get(index) == Some(&expected), "frame {index} is not what was presented");
        }
        assert_eq!(frames.len(), presented.len());
        Ok(())
    }

    /// Frames drawn in part land with the bytes of whole ones, whatever comes
    /// between them: presents that land late, scenes that are never drawn,
    /// failed work on the GPU, a resize, and a window server that keeps
    /// surfaces so long that a third is made.
    #[cfg(target_os = "macos")]
    #[test]
    fn frames_drawn_in_part_land_whole_whatever_comes_between() -> anyhow::Result<()> {
        use gpui::PresentOutcome;
        use objc2_core_foundation::CFRetained;
        use objc2_io_surface::IOSurfaceRef;

        #[derive(Default)]
        struct Shown {
            frames: Vec<image::RgbaImage>,
            read_on: Option<(CFRetained<IOSurfaceRef>, usize)>,
        }
        // SAFETY: The surface is only counted as used, by the thread that holds the lock around this.
        unsafe impl Send for Shown {}

        let mut renderer = MetalRenderer::new(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false)?;
        renderer.compare_rebuilds = true;
        let shown = Arc::new(Mutex::new(Shown::default()));
        let Some(swapchain) = &renderer.swapchain else { return Ok(()) };
        swapchain.presenter.record({
            let shown = shown.clone();
            let device = renderer.device.clone();
            move |frame| {
                if let Some(command_buffer) = &frame.command_buffer {
                    command_buffer.waitUntilCompleted();
                }
                let shown = &mut *shown.lock();
                let landed = shown.frames.len();
                let texture = crate::surface_swapchain::surface_texture(&device, &frame.surface, frame.placement.size)
                    .expect("a texture of the surface");
                shown.frames.push(super::readback::rgba_image(
                    read_texture_to_image(&texture, true).expect("readback succeeds"),
                ));
                // Now and then a surface is read on for three frames more.
                if let Some((surface, _)) = shown.read_on.take_if(|(_, until)| *until <= landed) {
                    surface.decrement_use_count();
                }
                if shown.read_on.is_none() && landed % 9 == 0 {
                    frame.surface.increment_use_count();
                    shown.read_on = Some((frame.surface.clone(), landed + 3));
                }
            }
        });

        let smaller = gpui::size(DevicePixels(80), DevicePixels(48));
        let mut random = Random(3);
        let mut size = SIZE;
        renderer.update_drawable_size(size);
        let mut colors = [gpui::blue(); 24];
        let scene_of = |colors: &[Hsla; 24], frosted: bool| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(rect(0., 0., 96., 64.), gpui::white()));
            for (index, color) in colors.iter().enumerate() {
                let (x, y) = ((index % 6) as f32 * 16., (index / 6) as f32 * 16.);
                scene.insert_primitive(quad(rect(x + 2.5, y + 2.25, 9., 10.), *color));
            }
            if frosted {
                scene.insert_backdrop_blur(BackdropBlur {
                    order: 0, blur_radius: ScaledPixels(3.), saturation: 1.4, opacity: 1., bounds: rect(40., 20., 30., 20.),
                    content_mask: ContentMask { bounds: rect(0., 0., 96., 64.) }, corner_radii: Corners::all(ScaledPixels(6.)),
                });
            }
            scene.finish();
            scene
        };
        let mut previous = scene_of(&colors, false);
        let mut presented = Vec::new();
        let (mut resized, mut failed, mut late, mut most_surfaces) = (0, 0, 0, 0);
        for step in 0..600 {
            for _ in 0..random.below(3) {
                colors[random.below(24) as usize] = random.color();
            }
            // Presents land only once something waits for them: either here,
            // before the next frame is drawn, or while it is, which has to
            // wait when it needs the surface one gives back.
            if let Some(swapchain) = &renderer.swapchain {
                if swapchain.presenter.is_held() && random.below(3) > 0 {
                    late += 1;
                } else {
                    let held = swapchain.presenter.hold();
                    swapchain.presenter.release_when_waiting(held);
                }
            }
            let mut scene = scene_of(&colors, step / 100 % 2 == 1);
            scene.compare_static_quads(&previous, size);
            scene.advance_time_animations();
            let whole = renderer.full_presents;
            let mut has_to_be_whole = step == 0;
            match random.below(40) {
                0 => {
                    size = if size == SIZE { smaller } else { SIZE };
                    renderer.update_drawable_size(size);
                    has_to_be_whole = true;
                    resized += 1;
                }
                1 => {
                    renderer.surfaces_damaged.store(true, std::sync::atomic::Ordering::Release);
                    has_to_be_whole = true;
                    failed += 1;
                }
                _ => {}
            }
            renderer.set_presents_with_transaction(random.below(6) == 0);
            // One that a later scene overtakes is never drawn.
            let drawn = has_to_be_whole || random.below(8) > 0;
            if drawn {
                assert_eq!(renderer.draw(&scene).outcome, PresentOutcome::Presented, "step {step}");
            }
            if has_to_be_whole {
                assert_eq!(renderer.full_presents, whole + 1, "step {step}");
            }
            if let Some(swapchain) = &renderer.swapchain {
                let one = crate::surface_swapchain::surface_bytes(&renderer.device, size)?;
                most_surfaces = most_surfaces.max(swapchain.allocated_bytes() / one);
            }
            if drawn {
                presented.push((step, size, scene_of(&colors, step / 100 % 2 == 1)));
            }
            previous = scene;
        }
        let Some(swapchain) = &renderer.swapchain else { return Ok(()) };
        swapchain.presenter.wait();
        let (partial, whole) = (renderer.partial_presents, renderer.full_presents);
        let frames = std::mem::take(&mut shown.lock().frames);
        assert_eq!(frames.len(), presented.len());
        for ((step, size, scene), frame) in presented.iter().zip(&frames) {
            let expected = super::readback::rgba_image(renderer.render_scene_to_image(scene, *size)?);
            assert!(*frame == expected, "the frame of step {step} is not what a whole one is");
        }
        assert!(partial > 150, "{partial} in part, {whole} whole");
        assert!(late > 150 && resized > 5 && failed > 5, "{late}, {resized}, {failed}");
        assert!(most_surfaces >= 3, "{most_surfaces}");
        Ok(())
    }

    /// A lifted caret leaves the frame as if it had not been painted, and the
    /// color its layer gets is the one drawing it writes, byte for byte.
    #[test]
    fn a_lifted_caret_has_the_bytes_drawing_it_gives() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_intermediate_textures(SIZE)?;
        let texture = target(&renderer);
        let blink = OpacityCycle::blink(std::time::Duration::from_secs(3600), std::time::Instant::now());
        let mut random = Random(5);
        for _ in 0..200 {
            let [h, s, l] = [(); 3].map(|()| random.below(1001) as f32 / 1000.);
            let color = gpui::hsla(h, s, l, 1.);
            let behind = quad(rect(0., 0., 96., 64.), gpui::hsla(l, s, h, 1.));
            let caret = Quad { corner_radii: Corners::default(), ..quad(rect(40., 20., 3., 18.), color) };
            let mut scene = Scene::default();
            scene.insert_primitive(behind);
            scene.finish();
            let without = draw(&mut renderer, &scene, &texture, None);
            let mut scene = Scene::default();
            scene.insert_primitive(behind);
            scene.insert_opacity_cycled_quad(caret, blink);
            scene.finish();
            scene.advance_time_animations();
            let drawn = draw(&mut renderer, &scene, &texture, None);
            assert!(scene.lift_stepped_quads());
            assert!(draw(&mut renderer, &scene, &texture, None) == without, "{color:?} is still drawn");
            let shown = crate::blinking_layers::shown_bytes(scene.lifted_quads()[0].color);
            assert_eq!(drawn.get_pixel(41, 25).0, shown, "{color:?}");
        }
        Ok(())
    }

    /// Wherever a border painted after a caret lets it be lifted, the frame
    /// and the caret's layer together show the bytes drawing both gives.
    #[test]
    fn a_caret_lifted_out_of_a_border_has_the_bytes_drawing_it_gives() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_intermediate_textures(SIZE)?;
        let texture = target(&renderer);
        let blink = OpacityCycle::blink(std::time::Duration::from_secs(3600), std::time::Instant::now());
        let mut random = Random(23);
        let mut lifted = 0;
        for round in 0..600 {
            let half = |value: u32| value as f32 / 2.;
            let [h, s, l] = [(); 3].map(|()| random.below(1001) as f32 / 1000.);
            let area = rect(random.below(90) as f32, random.below(50) as f32, 1. + random.below(4) as f32, 4. + random.below(16) as f32);
            let caret = Quad { corner_radii: Corners::default(), ..quad(area, gpui::hsla(h, s, l, 1.)) };
            let outline = rect(half(random.below(40)), half(random.below(30)), 40. + half(random.below(80)), 30. + half(random.below(60)));
            let mut widths = Edges::all(ScaledPixels(half(random.below(9))));
            if random.below(3) == 0 {
                widths.left = ScaledPixels(half(random.below(9)));
            }
            let mut border = Quad {
                border_widths: widths,
                border_color: gpui::hsla(s, h, l, 0.2 + half(random.below(2))),
                border_style: if random.below(4) == 0 { gpui::BorderStyle::Dashed } else { gpui::BorderStyle::Solid },
                corner_radii: Corners::all(ScaledPixels(half(random.below(28)))),
                ..quad(outline, gpui::hsla(l, s, h, 0.))
            };
            if random.below(5) == 0 {
                let clear = |at| gpui::linear_color_stop(gpui::white().opacity(0.), at);
                border.background = gpui::linear_gradient(90., clear(0.), clear(1.));
            }
            let behind = quad(rect(0., 0., 96., 64.), gpui::hsla(l, s, h, 1.));

            let mut scene = Scene::default();
            scene.insert_primitive(behind);
            scene.insert_opacity_cycled_quad(caret, blink);
            scene.insert_primitive(border);
            scene.finish();
            scene.advance_time_animations();
            let drawn = draw(&mut renderer, &scene, &texture, None);
            if !scene.lift_stepped_quads() {
                continue;
            }
            lifted += 1;
            let beneath = draw(&mut renderer, &scene, &texture, None);
            let shown = crate::blinking_layers::shown_bytes(scene.lifted_quads()[0].color);
            let bounds = scene.lifted_quads()[0].bounds;
            for (x, y, pixel) in drawn.enumerate_pixels() {
                let inside = (bounds.left().0..bounds.right().0).contains(&(x as i32))
                    && (bounds.top().0..bounds.bottom().0).contains(&(y as i32));
                let expected = if inside { shown } else { beneath.get_pixel(x, y).0 };
                assert_eq!(pixel.0, expected, "round {round} at ({x}, {y}), caret {area:?}, border {border:?}");
            }
        }
        assert!((100..550).contains(&lifted), "{lifted} of 600 were lifted");
        Ok(())
    }

    /// Several surfaces taken in any order, each brought up to date from the
    /// frame it was last drawn with, show what a whole frame would.
    #[test]
    fn surfaces_of_any_age_catch_up_to_the_latest_frame() -> anyhow::Result<()> {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_transparency(true);
        renderer.update_intermediate_textures(SIZE)?;
        let mut random = Random(11);
        let reference = target(&renderer);
        let mut surfaces = [(); 3].map(|()| (target(&renderer), None));
        let mut kept = 0;
        for generation in 0..3 {
            let mut scene = Scene::default();
            for index in 0..8 {
                scene.insert_primitive(quad(
                    rect(index as f32 * 12., 0., 12., 64.),
                    gpui::hsla((index + generation) as f32 / 8., 0.7, 0.5, if index % 2 == 0 { 1. } else { 0.6 }),
                ));
            }
            let started_at = std::time::Instant::now();
            for (top, milliseconds) in [(4., 60), (20., 160), (40., 320)] {
                scene.insert_transitioned_quad(
                    Quad {
                        content_mask: ContentMask { bounds: rect(0., 0., 96., 64.) },
                        ..quad(rect(20., top, 24., 8.), gpui::hsla(0., 0., 0.95, 0.8))
                    },
                    gpui::TimeTransition::new(started_at, std::time::Duration::from_millis(milliseconds))
                        .offset(Point { x: gpui::px(16.), y: gpui::px(9.) }, Point::default())
                        .opacity(0.1, 1.0),
                    1.0,
                );
            }
            let cycle = OpacityCycle::new(std::time::Duration::from_millis(210), [(0.0, 0.2), (0.5, 1.0), (0.75, 0.6), (1.0, 0.2)]);
            scene.insert_opacity_cycled_quad(quad(rect(78., 48., 6., 6.), gpui::hsla(0.3, 0.9, 0.5, 1.)), cycle);
            let frosted = rect(64., 30., 28., 28.);
            scene.insert_backdrop_blur(BackdropBlur {
                order: 0, blur_radius: ScaledPixels(3.), saturation: 1.4, opacity: 1., bounds: frosted,
                content_mask: ContentMask { bounds: frosted }, corner_radii: Corners::all(ScaledPixels(6.)),
            });
            scene.finish();
            let mut now = started_at;
            for frame in 0..70 {
                now += std::time::Duration::from_millis(u64::from(random.below(12)));
                scene.advance_time_animations_to(now);
                let index = random.below(3) as usize;
                let held = surfaces[index].1.replace(super::HeldFrame {
                    reuse_generation: None,
                    content_id: scene.content_id(),
                    advanced_at: scene.last_advanced_at(),
                });
                let texture = surfaces[index].0.clone();
                let actual = if renderer.damage_since(held, &scene, SIZE) {
                    kept += 1;
                    draw_kept(&mut renderer, &scene, &texture)
                } else {
                    draw(&mut renderer, &scene, &texture, None)
                };
                let full = draw(&mut renderer, &scene, &reference, None);
                assert!(actual == full, "generation {generation} frame {frame}, damage {:?}", renderer.damage_rects);
            }
        }
        assert!(kept > 100, "only {kept} frames were drawn in part");
        Ok(())
    }

    /// A glyph whose pixels are different for each `id`.
    fn glyph_key(id: u32) -> gpui::AtlasKey {
        gpui::AtlasKey::Glyph(gpui::RenderGlyphParams {
            font_id: gpui::FontId(0), glyph_id: gpui::GlyphId(id), font_size: gpui::px(14.),
            subpixel_variant: Default::default(), scale_factor: 2., is_emoji: false,
            subpixel_rendering: false, dilation: 0,
        })
    }

    fn glyph_of(renderer: &MetalRenderer, id: u32) -> anyhow::Result<gpui::AtlasTile> {
        use gpui::PlatformAtlas as _;
        renderer.sprite_atlas().get_or_insert_with(glyph_key(id), &mut || {
            let mut random = Random(u64::from(id) + 1);
            let bytes = (0..64).map(|_| random.below(256) as u8).collect();
            Ok(Some((gpui::size(DevicePixels(8), DevicePixels(8)), std::borrow::Cow::Owned(bytes))))
        })?.ok_or_else(|| anyhow::anyhow!("missing glyph"))
    }

    /// Text edited at random, drawn into surfaces of random age from what
    /// each still holds, shows what a whole frame would: also when a glyph
    /// is new to the atlas, and when it takes the place of one that left it.
    /// A spinner turns, a caret blinks and something fades in meanwhile, for
    /// some of the edits.
    #[test]
    fn edited_text_drawn_over_older_frames_matches_a_whole_frame() -> anyhow::Result<()> {
        use gpui::PlatformAtlas as _;
        #[derive(Clone, Copy)]
        struct Cell { glyph: u32, x: f32, y: f32, hue: f32 }

        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.update_transparency(true);
        renderer.update_intermediate_textures(SIZE)?;
        renderer.compare_rebuilds = true;
        let reference = target(&renderer);
        let mut surfaces = [(); 3].map(|()| (target(&renderer), None));
        let mut random = Random(29);
        let mut next_glyph = 8;
        let mut cells: Vec<Cell> = (0..24)
            .map(|index| Cell { glyph: index % 8, x: (index % 12) as f32 * 8., y: (index / 12) as f32 * 20. + 4., hue: 0.1 })
            .collect();
        let mut old = Scene::default();
        let (mut partial_after_upload, mut reused, mut partial) = (0, 0, 0);
        let (mut spinner, mut caret, mut arriving) = (None, None, None);
        let (mut partial_spinning, mut partial_blinking, mut partial_fading) = (0, 0, 0);
        for step in 0..600 {
            match random.below(20) {
                0 => spinner = Some((random.below(80) as f32, random.below(50) as f32)),
                1 => caret = Some((random.below(90) as f32, random.below(50) as f32)),
                2 => spinner = None,
                3 => caret = None,
                4 => arriving = Some((random.below(80) as f32, random.below(50) as f32, std::time::Instant::now())),
                5 => arriving = None,
                _ => {}
            }
            let index = random.below(cells.len() as u32) as usize;
            let mut uploads = false;
            match random.below(8) {
                0 => cells[index].x += random.below(5) as f32 - 2.,
                1 => cells[index].hue = random.below(100) as f32 / 100.,
                2 if cells.len() > 12 => { cells.remove(index); }
                3 if cells.len() < 40 => {
                    let copy = cells[index];
                    cells.insert(random.below(cells.len() as u32) as usize, Cell { x: random.below(90) as f32, y: random.below(56) as f32, ..copy });
                }
                4 | 5 => {
                    uploads = true;
                    cells[index].glyph = next_glyph;
                    next_glyph += 1;
                }
                6 => {
                    // The glyph leaves the atlas and another takes its place,
                    // in the text and, once it is free, in the atlas too.
                    let gone = cells[index].glyph;
                    let place = glyph_of(&renderer, gone)?;
                    renderer.sprite_atlas().remove(&glyph_key(gone));
                    for cell in cells.iter_mut().filter(|cell| cell.glyph == gone) {
                        cell.glyph = next_glyph;
                    }
                    let successor = glyph_of(&renderer, next_glyph)?;
                    reused += usize::from((successor.texture_id, successor.bounds) == (place.texture_id, place.bounds));
                    next_glyph += 1;
                }
                _ => (),
            }
            let viewport = rect(0., 0., 96., 64.);
            let mut scene = Scene::default();
            scene.insert_primitive(quad(viewport, gpui::hsla(0.6, 0.4, 0.2, 0.7)));
            for (index, cell) in cells.iter().enumerate() {
                let bounds = rect(cell.x, cell.y, 8., 8.);
                scene.insert_primitive(gpui::MonochromeSprite {
                    tile: glyph_of(&renderer, cell.glyph)?, bounds, content_mask: ContentMask { bounds: viewport },
                    color: gpui::hsla(cell.hue, 0.8, 0.7, 0.9), effect: Default::default(),
                    transformation: gpui::TransformationMatrix::unit(),
                    rounded_clip: 0, clip_padding: 0, order: 0, pad: 0,
                });
                if index % 7 == 0 {
                    scene.insert_primitive(Underline {
                        order: 0, clip_padding: 0, bounds: rect(cell.x, cell.y + 8., 8., 1.),
                        content_mask: ContentMask { bounds: viewport }, color: gpui::white(),
                        thickness: ScaledPixels(1.), wavy: false.into(), rounded_clip: 0, wave_thickness: ScaledPixels(1.),
                    });
                }
            }
            if let Some((x, y, since)) = arriving {
                let fade = gpui::TimeTransition::new(since, std::time::Duration::from_millis(60)).opacity(0., 1.);
                scene.insert_transitioned_quad(quad(rect(x, y, 13., 8.), gpui::green()), fade, 1.);
            }
            // Short enough that no two presents show the same.
            if let Some((x, y)) = spinner {
                scene.insert_turning_sprite(gpui::MonochromeSprite {
                    tile: glyph_of(&renderer, 0)?, bounds: rect(x, y, 9., 7.), content_mask: ContentMask { bounds: viewport },
                    color: gpui::white(), effect: Default::default(),
                    transformation: gpui::TransformationMatrix::unit(),
                    rounded_clip: 0, clip_padding: 0, order: 0, pad: 0,
                }, std::time::Duration::from_millis(37));
            }
            if let Some((x, y)) = caret {
                let interval = std::time::Duration::from_millis(3);
                scene.insert_opacity_cycled_quad(
                    quad(rect(x, y, 2., 9.), gpui::white()),
                    OpacityCycle::blink(interval, std::time::Instant::now()),
                );
            }
            let frosted = rect(60., 40., 30., 20.);
            scene.insert_backdrop_blur(BackdropBlur {
                order: 0, blur_radius: ScaledPixels(2.), saturation: 1.4, opacity: 1., bounds: frosted,
                content_mask: ContentMask { bounds: frosted }, corner_radii: Corners::all(ScaledPixels(4.)),
            });
            scene.finish();
            scene.compare_static_quads(&old, SIZE);
            for present in 0..1 + random.below(3) {
                scene.restore_lifted_quads();
                scene.advance_time_animations();
                if random.below(2) == 0 {
                    scene.lift_stepped_quads();
                }
                let surface = random.below(3) as usize;
                let held = surfaces[surface].1.replace(super::HeldFrame {
                    reuse_generation: Some(renderer.sprite_atlas.reuse_generation()),
                    content_id: scene.content_id(),
                    advanced_at: scene.last_advanced_at(),
                });
                let texture = surfaces[surface].0.clone();
                let rebuilt = held.is_some_and(|held| held.content_id != scene.content_id());
                let actual = if renderer.damage_since(held, &scene, SIZE) {
                    partial += 1;
                    partial_after_upload += usize::from(uploads);
                    partial_spinning += usize::from(rebuilt && spinner.is_some());
                    partial_blinking += usize::from(rebuilt && caret.is_some());
                    partial_fading += usize::from(rebuilt && arriving.is_some());
                    draw_kept(&mut renderer, &scene, &texture)
                } else {
                    draw(&mut renderer, &scene, &texture, None)
                };
                let damage = renderer.damage_rects.clone();
                let full = draw(&mut renderer, &scene, &reference, None);
                assert!(actual == full, "step {step}, present {present}, damage {damage:?}");
            }
            old = scene;
        }
        assert!(partial_spinning > 100, "only {partial_spinning} rebuilt frames were drawn in part around a spinner");
        assert!(partial_blinking > 100, "only {partial_blinking} rebuilt frames were drawn in part around a caret");
        assert!(partial_fading > 100, "only {partial_fading} rebuilt frames were drawn in part around something that fades");
        assert!(partial > 100, "only {partial} frames were drawn in part");
        assert!(partial_after_upload > 20, "only {partial_after_upload} of them after an upload");
        assert!(reused > 20, "only {reused} glyphs took another's place");
        Ok(())
    }

    #[test]
    fn undamaged_rects_tile_the_rest_of_the_viewport() {
        let device_rect = |left: i32, top: i32, right: i32, bottom: i32| Bounds {
            origin: gpui::point(DevicePixels(left), DevicePixels(top)),
            size: gpui::size(DevicePixels(right - left), DevicePixels(bottom - top)),
        };
        for damage in [
            vec![],
            vec![device_rect(0, 0, 96, 64)],
            vec![device_rect(10, 10, 30, 30)],
            vec![device_rect(10, 10, 30, 30), device_rect(40, 5, 50, 55), device_rect(0, 50, 8, 64)],
        ] {
            let undamaged = undamaged_rects(&damage, SIZE);
            for y in 0..SIZE.height.0 {
                for x in 0..SIZE.width.0 {
                    let covers = |rect: &&Bounds<DevicePixels>| {
                        rect.origin.x.0 <= x
                            && x < rect.origin.x.0 + rect.size.width.0
                            && rect.origin.y.0 <= y
                            && y < rect.origin.y.0 + rect.size.height.0
                    };
                    let covered = damage.iter().filter(covers).count()
                        + undamaged.iter().filter(covers).count();
                    assert_eq!(covered, 1, "pixel ({x}, {y}) of {damage:?} covered {covered} times");
                }
            }
        }
    }
}

/// Run with `--ignored --nocapture`; prints the GPU time of a full-screen
/// frame drawn whole and of the same frame presented again for a pulse.
#[cfg(test)]
mod partial_present_timing_tests {
    use objc2_metal::{MTLCommandBuffer as _, MTLCommandQueue as _};
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{
        BackdropBlur, Background, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla,
        OpacityCycle, Point, Quad, ScaledPixels, Scene, Size,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    const TARGET: Size<DevicePixels> = Size {
        width: DevicePixels(3456),
        height: DevicePixels(2168),
    };

    fn quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: ScaledPixels(x),
                y: ScaledPixels(y),
            },
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        };
        Quad {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            border_style: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: Background::from(color),
            border_color: Hsla::transparent_black(),
            corner_radii: Corners::all(ScaledPixels(16.)),
            border_widths: Edges::default(),
        }
    }

    /// A translucent window's worth of stacked translucent panels, a frosted
    /// composer, and the two things that keep a turn's window presenting: a
    /// spinner pulse in the sidebar and one in the transcript.
    fn window_scene() -> Scene {
        let mut scene = Scene::default();
        let (width, height) = (TARGET.width.0 as f32, TARGET.height.0 as f32);
        scene.insert_primitive(quad(0., 0., width, height, gpui::hsla(0.6, 0.1, 0.12, 0.85)));
        for index in 0..12 {
            let inset = index as f32 * 40.;
            scene.insert_primitive(quad(
                inset,
                inset,
                width - inset * 2.,
                height - inset * 2.,
                gpui::hsla(index as f32 / 12., 0.3, 0.3, 0.4),
            ));
        }
        let composer = (900., 1800., 1700., 300.);
        let composer_bounds = Bounds {
            origin: Point {
                x: ScaledPixels(composer.0),
                y: ScaledPixels(composer.1),
            },
            size: gpui::size(ScaledPixels(composer.2), ScaledPixels(composer.3)),
        };
        scene.insert_backdrop_blur(BackdropBlur {
            order: 0,
            blur_radius: ScaledPixels(24.),
            saturation: 1.4,
            opacity: 1.,
            bounds: composer_bounds,
            content_mask: ContentMask {
                bounds: composer_bounds,
            },
            corner_radii: Corners::all(ScaledPixels(24.)),
        });
        scene.insert_primitive(quad(composer.0, composer.1, composer.2, composer.3, gpui::hsla(0., 0., 0.1, 0.8)));
        let cycle = OpacityCycle::new(
            std::time::Duration::from_millis(900),
            [(0.0, 0.2), (0.5, 1.0), (0.75, 0.6), (1.0, 0.2)],
        );
        scene.insert_opacity_cycled_quad(quad(60., 400., 24., 24., gpui::hsla(0.6, 0.8, 0.6, 1.)), cycle);
        scene.insert_opacity_cycled_quad(
            quad(1200., 1200., 36., 36., gpui::hsla(0.1, 0.8, 0.6, 1.)),
            cycle.phase(0.5),
        );
        scene.finish();
        scene
    }

    fn target(renderer: &MetalRenderer) -> super::MetalTexture {
        let descriptor = super::texture_descriptor(
            TARGET.width.0 as usize,
            TARGET.height.0 as usize,
            objc2_metal::MTLPixelFormat::BGRA8Unorm,
            objc2_metal::MTLStorageMode::Private,
            objc2_metal::MTLTextureUsage::RenderTarget | objc2_metal::MTLTextureUsage::ShaderRead,
        );
        super::new_texture(&renderer.device, &descriptor, "test target").expect("allocating a test target")
    }

    fn frame_gpu_milliseconds(
        renderer: &mut MetalRenderer,
        scene: &Scene,
        target: &super::TextureRef,
        previous_frame: Option<&super::TextureRef>,
    ) -> f64 {
        objc2::rc::autoreleasepool(|_| {
            let command_buffer = renderer
                .render_frame(scene, target, TARGET, None, previous_frame.map(super::Undamaged::CopiedFrom))
                .expect("frame encodes");
            command_buffer.commit();
            command_buffer.waitUntilCompleted();
            let (start, end) = (command_buffer.GPUStartTime(), command_buffer.GPUEndTime());
            (end - start) * 1000.
        })
    }

    /// One attribution round renders the frame whole, cleared and without
    /// each kind, and its line names what this scene draws.
    #[test]
    fn an_attribution_round_times_every_kind() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);
        renderer
            .update_intermediate_textures(TARGET)
            .expect("allocating intermediate textures");
        renderer.gpu_attribution = Some(super::GpuAttribution {
            presents_since_round: 0,
            rounds: 0,
            next_round: 0,
            first_round_at_size: 0,
            target: None,
            samples: Arc::default(),
        });
        let mut scene = window_scene();
        scene.advance_time_animations();
        let rounds = 5;
        for _ in 0..super::ATTRIBUTION_PRESENT_STRIDE * rounds {
            renderer.maybe_attribute_gpu_time(&scene, TARGET);
        }
        // Command buffers complete in queue order.
        let fence = renderer
            .command_queue
            .commandBuffer()
            .expect("creating a fence command buffer");
        fence.commit();
        fence.waitUntilCompleted();
        let samples = renderer
            .gpu_attribution
            .as_ref()
            .map(|attribution| attribution.samples.lock().clone())
            .unwrap_or_default();
        assert_eq!(samples.len(), super::ATTRIBUTION_SLOTS * rounds as usize);
        assert_eq!((renderer.full_presents, renderer.attribution_skips, renderer.attributing), (0, 0, false));
        let line = super::gpu_attribution_line(&samples, &scene, TARGET).expect("a full and a clear render");
        println!("{line}");
        assert!(line.contains("blended quads") && line.contains("backdrop blurs"), "{line}");
        assert!(!line.contains("glyphs"), "a scene without text has no glyph entry: {line}");
    }

    /// Only rounds every render of which has reported reach a line; a round
    /// still on the GPU waits for the next one, and rounds from before a
    /// resize or long abandoned are dropped.
    #[test]
    fn attribution_lines_take_only_complete_rounds() {
        let sample = |round: u64, slot: usize| super::AttributionSample {
            round,
            slot,
            skips: 0,
            end: slot as f64,
        };
        let mut samples = vec![sample(3, 0), sample(3, 1), sample(4, 0), sample(5, 0), sample(5, 1), sample(30, 0)];
        let complete = super::take_complete_rounds(&mut samples, 2, 4, 30);
        let rounds = |samples: &[super::AttributionSample]| {
            samples.iter().map(|sample| (sample.round, sample.slot)).collect::<Vec<_>>()
        };
        assert_eq!(rounds(&complete), vec![(5, 0), (5, 1)], "round 3 is from before the resize");
        assert_eq!(rounds(&samples), vec![(30, 0)], "round 4 never completed and is too old to");
    }

    #[test]
    #[ignore = "measurement, prints GPU time of full and partial presents"]
    fn measure_partial_present_gpu_time() {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(
            InstanceBufferPool::default(),
        ))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);
        renderer
            .update_intermediate_textures(TARGET)
            .expect("allocating intermediate textures");
        let mut scene = window_scene();
        let targets = [target(&renderer), target(&renderer)];
        let frames = 60;
        let (mut full, mut partial) = (Vec::with_capacity(frames), Vec::with_capacity(frames));
        scene.advance_time_animations();
        frame_gpu_milliseconds(&mut renderer, &scene, &targets[0], None);
        for frame in 0..frames {
            let (previous, next) = (&targets[frame % 2], &targets[(frame + 1) % 2]);
            let presented_at = scene.last_advanced_at();
            scene.advance_time_animations();
            full.push(frame_gpu_milliseconds(&mut renderer, &scene, next, None));
            assert!(scene.time_animation_damage(TARGET, presented_at, &mut renderer.damage_rects));
            partial.push(frame_gpu_milliseconds(&mut renderer, &scene, next, Some(previous)));
        }
        full.sort_by(f64::total_cmp);
        partial.sort_by(f64::total_cmp);
        println!(
            "{}x{}: full present {:.3} ms, partial present {:.3} ms (median of {frames})",
            TARGET.width.0,
            TARGET.height.0,
            full[frames / 2],
            partial[frames / 2],
        );
    }
}

/// Scenes for the quad and clip shaders: one that exercises every quad
/// branch for exact before/after comparisons, and one shaped like a
/// translucent window for timing them.
#[cfg(test)]
mod quad_shader_tests {
    use objc2_metal::{MTLCommandBuffer as _, MTLCommandQueue as _};
    use super::{InstanceBufferPool, MetalRenderer};
    use gpui::{
        Background, BorderStyle, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, Point, Quad,
        RoundedClipNode, ScaledPixels, Scene, Size,
    };
    use parking_lot::Mutex;
    use std::sync::Arc;

    fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: Point {
                x: ScaledPixels(x),
                y: ScaledPixels(y),
            },
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    fn quad(bounds: Bounds<ScaledPixels>, background: Background) -> Quad {
        Quad {
            rounded_clip: 0,
            clip_padding: 0,
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background,
            border_color: Hsla::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    /// Every quad branch the fragment shader has, over fractional bounds and
    /// through nested rounded clips, on a translucent target.
    fn branch_scene() -> Scene {
        let mut scene = Scene::default();
        let solid = |h: f32, a: f32| Background::from(gpui::hsla(h, 0.6, 0.5, a));
        scene.insert_primitive(quad(rect(0., 0., 1200., 800.), solid(0.6, 0.55)));
        let mut x = 7.3;
        for (index, radius) in [0., 0.5, 3., 12.5, 40., 200.].into_iter().enumerate() {
            for (row, border) in [0., 1., 2.5, 9.].into_iter().enumerate() {
                let mut card = quad(
                    rect(x, 11.7 + row as f32 * 130., 150.4, 117.9),
                    solid(index as f32 / 6., if row % 2 == 0 { 0.4 } else { 1. }),
                );
                card.corner_radii = Corners {
                    top_left: ScaledPixels(radius),
                    top_right: ScaledPixels(radius * 0.5),
                    bottom_right: ScaledPixels(radius),
                    bottom_left: ScaledPixels(radius * 0.25),
                };
                card.border_widths = Edges {
                    top: ScaledPixels(border),
                    right: ScaledPixels(border * 0.5),
                    bottom: ScaledPixels(border),
                    left: ScaledPixels(border * 2.),
                };
                card.border_color = gpui::hsla(0.1, 0.9, 0.5, 0.8);
                if row == 3 && index % 2 == 0 {
                    card.border_style = BorderStyle::Dashed;
                }
                scene.insert_primitive(card);
            }
            x += 160.;
        }
        let gradient = gpui::linear_gradient(
            35.,
            gpui::linear_color_stop(gpui::hsla(0.0, 0.8, 0.5, 0.9), 0.1),
            gpui::linear_color_stop(gpui::hsla(0.7, 0.8, 0.5, 0.3), 0.9),
        );
        let mut gradient_card = quad(rect(980.2, 20.6, 200., 240.), gradient);
        gradient_card.corner_radii = Corners::all(ScaledPixels(18.));
        scene.insert_primitive(gradient_card);
        let mut patterned = quad(rect(980.2, 280.6, 200., 120.), gpui::pattern_slash(gpui::hsla(0.3, 0.8, 0.5, 0.7), 4., 9.));
        patterned.corner_radii = Corners::all(ScaledPixels(10.));
        scene.insert_primitive(patterned);
        scene.insert_primitive(quad(rect(980.2, 420.6, 200., 120.), gpui::checkerboard(gpui::hsla(0.5, 0.8, 0.5, 0.6), 7.)));
        let mut striped = quad(rect(980.2, 560.6, 200., 100.), gpui::pattern_stripe(gpui::hsla(0.9, 0.8, 0.5, 0.7), 5., 11.));
        striped.corner_radii = Corners::all(ScaledPixels(14.));
        scene.insert_primitive(striped);
        let oklab = gpui::linear_gradient(
            120.,
            gpui::linear_color_stop(gpui::hsla(0.15, 0.9, 0.5, 1.), 0.),
            gpui::linear_color_stop(gpui::hsla(0.55, 0.9, 0.5, 0.5), 1.),
        )
        .color_space(gpui::ColorSpace::Oklab);
        scene.insert_primitive(quad(rect(980.2, 680.6, 200., 100.), oklab));
        // A quad far out along x, as a very wide scrolled strip is, whose
        // edges are too coarse for the shortcuts' margins.
        let mut far = quad(rect(-67_108_864., 700., 67_109_064.5, 60.), solid(0.33, 0.6));
        far.corner_radii = Corners::all(ScaledPixels(0.25));
        scene.insert_primitive(far);
        // Cards inside two nested rounded clips, as a rounded card's content is.
        scene.rounded_clips.push(RoundedClipNode {
            bounds: rect(60.5, 540.25, 600., 240.),
            corner_radii: Corners::all(ScaledPixels(24.)),
            parent: 0,
            transition: 0,
            base_origin: Default::default(),
        });
        scene.rounded_clips.push(RoundedClipNode {
            bounds: rect(300.5, 560.25, 300., 200.),
            corner_radii: Corners::all(ScaledPixels(60.)),
            parent: 1,
            transition: 0,
            base_origin: Default::default(),
        });
        for (index, clip) in [1u32, 2, 2].into_iter().enumerate() {
            let mut clipped = quad(
                rect(40. + index as f32 * 210., 520., 260., 280.),
                solid(0.8 - index as f32 * 0.2, if index == 1 { 1. } else { 0.5 }),
            );
            clipped.rounded_clip = clip;
            clipped.corner_radii = Corners::all(ScaledPixels(index as f32 * 6.));
            scene.insert_primitive(clipped);
        }
        // The live window's shape: one opaque card painted again inside
        // three nested rounded clips of its own rectangle, an unrounded
        // opaque quad flush with the clip's corner and one well inside it,
        // and translucent content over them.
        let card = rect(640.5, 20.25, 320., 300.);
        let base = scene.rounded_clips.len() as u32;
        for nesting in 0..3u32 {
            scene.rounded_clips.push(RoundedClipNode {
                bounds: card,
                corner_radii: Corners::all(ScaledPixels(24.)),
                parent: if nesting == 0 { 0 } else { base + nesting },
                transition: 0,
                base_origin: Default::default(),
            });
        }
        for clip in [0, base + 1, base + 2, base + 3] {
            let mut opaque_card = quad(card, solid(0.95, 1.));
            opaque_card.corner_radii = Corners::all(ScaledPixels(24.));
            opaque_card.rounded_clip = clip;
            scene.insert_primitive(opaque_card);
        }
        let mut flush = quad(rect(640.5, 20.25, 90., 300.), solid(0.45, 1.));
        flush.rounded_clip = base + 3;
        scene.insert_primitive(flush);
        let mut inner = quad(rect(760., 100., 120., 120.), solid(0.25, 1.));
        inner.rounded_clip = base + 3;
        scene.insert_primitive(inner);
        let mut over = quad(rect(700., 60., 220., 220.), solid(0.7, 0.45));
        over.corner_radii = Corners::all(ScaledPixels(10.));
        over.rounded_clip = base + 3;
        scene.insert_primitive(over);
        scene.finish();
        scene
    }

    fn headless(size: Size<DevicePixels>) -> MetalRenderer {
        let mut renderer = MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default()))).expect("creating a headless Metal renderer");
        renderer.update_transparency(true);
        renderer
            .update_intermediate_textures(size)
            .expect("allocating intermediate textures");
        renderer
    }

    /// Set `GPUI_QUAD_REFERENCE_OUT` to a path to write the scene's pixels
    /// there, once before and once after a shader change, and compare the
    /// two files: the fast paths must not move a single byte.
    #[test]
    fn branch_scene_renders() {
        let size = gpui::size(DevicePixels(1200), DevicePixels(800));
        let mut renderer = headless(size);
        let image = renderer
            .render_scene_to_image(&branch_scene(), size)
            .expect("headless render succeeds");
        assert!(image.pixels().iter().any(|pixel| pixel[3] > 0));
        if let Ok(path) = std::env::var("GPUI_QUAD_REFERENCE_OUT") {
            std::fs::write(path, image.as_bytes()).expect("reference written");
        }
    }

    /// A translucent window's quads: a translucent backdrop, a sidebar and a
    /// main card over it, a header band, and the cards of a transcript,
    /// rounded and bordered, several of them inside a rounded clip. No
    /// backdrop blur: this times the quad stack alone.
    fn translucent_window(size: Size<DevicePixels>) -> Scene {
        let (width, height) = (size.width.0 as f32, size.height.0 as f32);
        let mut scene = Scene::default();
        let translucent = |l: f32, a: f32| Background::from(gpui::hsla(0.6, 0.05, l, a));
        scene.insert_primitive(quad(rect(0., 0., width, height), translucent(0.1, 0.72)));
        let mut sidebar = quad(rect(0., 0., 620., height), translucent(0.14, 0.55));
        sidebar.border_widths.right = ScaledPixels(2.);
        sidebar.border_color = gpui::hsla(0., 0., 1., 0.08);
        scene.insert_primitive(sidebar);
        let mut main = quad(rect(632., 16., width - 648., height - 32.), translucent(0.12, 0.8));
        main.corner_radii = Corners::all(ScaledPixels(24.));
        main.border_widths = Edges::all(ScaledPixels(2.));
        main.border_color = gpui::hsla(0., 0., 1., 0.1);
        scene.insert_primitive(main);
        scene.insert_primitive(quad(rect(632., 16., width - 648., 96.), translucent(0.16, 0.5)));
        scene.rounded_clips.push(RoundedClipNode {
            bounds: rect(632., 16., width - 648., height - 32.),
            corner_radii: Corners::all(ScaledPixels(24.)),
            parent: 0,
            transition: 0,
            base_origin: Default::default(),
        });
        for index in 0..30 {
            let mut card = quad(
                rect(700. + (index % 3) as f32 * 30., 140. + index as f32 * 64., width - 900., 56.),
                translucent(0.2, 0.35),
            );
            card.corner_radii = Corners::all(ScaledPixels(16.));
            card.border_widths = Edges::all(ScaledPixels(2.));
            card.border_color = gpui::hsla(0., 0., 1., 0.12);
            card.rounded_clip = 1;
            scene.insert_primitive(card);
        }
        for index in 0..18 {
            let mut row = quad(rect(24., 120. + index as f32 * 72., 572., 60.), translucent(0.22, 0.3));
            row.corner_radii = Corners::all(ScaledPixels(12.));
            scene.insert_primitive(row);
        }
        scene.finish();
        scene
    }

    /// The layering a live window's attribution reported: the main card
    /// (opaque, 24 px corners) painted five times over, four of them inside
    /// nested rounded clips of its own rectangle; the sidebar card three
    /// times, two inside a clip; translucent cards over the main card.
    fn nested_cards_window() -> Scene {
        let mut scene = Scene::default();
        let solid = |l: f32, a: f32| Background::from(gpui::hsla(0.6, 0.05, l, a));
        scene.insert_primitive(quad(rect(0., 0., 3456., 2168.), solid(0.08, 0.72)));
        let main_card = rect(741., 88., 2707., 2072.);
        let sidebar = rect(104., 88., 637., 2072.);
        let clip = |scene: &mut Scene, bounds, radius: f32, parent: u32| {
            scene.rounded_clips.push(RoundedClipNode {
                bounds,
                corner_radii: Corners::all(ScaledPixels(radius)),
                parent,
                transition: 0,
                base_origin: Default::default(),
            });
            scene.rounded_clips.len() as u32
        };
        let sidebar_clip = clip(&mut scene, sidebar, 24., 0);
        let mut sidebar_card = quad(sidebar, solid(0.12, 1.));
        sidebar_card.corner_radii = Corners::all(ScaledPixels(24.));
        scene.insert_primitive(sidebar_card);
        for _ in 0..2 {
            let mut inner = quad(rect(104., 88., 635., 2072.), solid(0.12, 1.));
            inner.rounded_clip = sidebar_clip;
            scene.insert_primitive(inner);
        }
        let mut parent = 0;
        let mut main_clips = Vec::new();
        for _ in 0..4 {
            parent = clip(&mut scene, main_card, 24., parent);
            main_clips.push(parent);
        }
        for clip in std::iter::once(0).chain(main_clips.iter().copied()) {
            let mut card = quad(main_card, solid(0.1, 1.));
            card.corner_radii = Corners::all(ScaledPixels(24.));
            card.rounded_clip = clip;
            scene.insert_primitive(card);
        }
        for index in 0..30 {
            let mut card = quad(rect(820., 200. + index as f32 * 64., 2400., 56.), solid(0.2, 0.35));
            card.corner_radii = Corners::all(ScaledPixels(16.));
            card.rounded_clip = parent;
            scene.insert_primitive(card);
        }
        scene.finish();
        scene
    }

    fn median_gpu_milliseconds(renderer: &mut MetalRenderer, scene: &Scene, size: Size<DevicePixels>) -> (f64, f64, f64) {
        let descriptor = super::texture_descriptor(
            size.width.0 as usize,
            size.height.0 as usize,
            objc2_metal::MTLPixelFormat::BGRA8Unorm,
            objc2_metal::MTLStorageMode::Private,
            objc2_metal::MTLTextureUsage::RenderTarget | objc2_metal::MTLTextureUsage::ShaderRead,
        );
        let target = super::new_texture(&renderer.device, &descriptor, "test target").expect("allocating a test target");
        let end_time = |buffer: &super::CommandBufferRef| -> f64 { buffer.GPUEndTime() };
        let mut costs = Vec::new();
        for _ in 0..12 {
            objc2::rc::autoreleasepool(|_| {
                let fence = renderer
                    .command_queue
                    .commandBuffer()
                    .expect("creating a fence command buffer");
                let frames: Vec<_> = (0..10)
                    .map(|_| renderer.render_frame(scene, &target, size, None, None).expect("frame encodes"))
                    .collect();
                fence.commit();
                for frame in &frames {
                    frame.commit();
                }
                if let Some(last) = frames.last() {
                    last.waitUntilCompleted();
                }
                let mut previous = end_time(&fence);
                for frame in &frames {
                    let end = end_time(frame);
                    costs.push((end - previous) * 1000.);
                    previous = end;
                }
            });
        }
        costs.sort_by(f64::total_cmp);
        (costs[costs.len() / 2], costs[costs.len() / 10], costs[costs.len() * 9 / 10])
    }

    /// Run with `--ignored --nocapture`: median GPU milliseconds of the
    /// nested opaque cards a live window paints, at 3456x2168.
    #[test]
    #[ignore = "measurement, prints the GPU time of nested opaque cards"]
    fn measure_nested_cards_window_gpu_time() {
        let size = gpui::size(DevicePixels(3456), DevicePixels(2168));
        let mut renderer = headless(size);
        let scene = nested_cards_window();
        let (median, p10, p90) = median_gpu_milliseconds(&mut renderer, &scene, size);
        println!(
            "nested cards window: {median:.3} ms per frame, p10 {p10:.3} p90 {p90:.3}, {} of {} quads in the prepass",
            scene.opaque_quad_indices.len(),
            scene.quads.len(),
        );
    }

    /// Run with `--ignored --nocapture`: median GPU milliseconds of the
    /// translucent window at 3456x2168, drawn back to back so the GPU runs at
    /// the clock a busy frame gets.
    #[test]
    #[ignore = "measurement, prints the GPU time of a translucent window"]
    fn measure_translucent_window_gpu_time() {
        let size = gpui::size(DevicePixels(3456), DevicePixels(2168));
        let mut renderer = headless(size);
        let scene = translucent_window(size);
        let descriptor = super::texture_descriptor(
            size.width.0 as usize,
            size.height.0 as usize,
            objc2_metal::MTLPixelFormat::BGRA8Unorm,
            objc2_metal::MTLStorageMode::Private,
            objc2_metal::MTLTextureUsage::RenderTarget | objc2_metal::MTLTextureUsage::ShaderRead,
        );
        let target = super::new_texture(&renderer.device, &descriptor, "test target").expect("allocating a test target");
        let end_time = |buffer: &super::CommandBufferRef| -> f64 { buffer.GPUEndTime() };
        let mut costs = Vec::new();
        for _ in 0..12 {
            objc2::rc::autoreleasepool(|_| {
                let fence = renderer
                    .command_queue
                    .commandBuffer()
                    .expect("creating a fence command buffer");
                let frames: Vec<_> = (0..10)
                    .map(|_| {
                        renderer
                            .render_frame(&scene, &target, size, None, None)
                            .expect("frame encodes")
                    })
                    .collect();
                fence.commit();
                for frame in &frames {
                    frame.commit();
                }
                if let Some(last) = frames.last() {
                    last.waitUntilCompleted();
                }
                let mut previous = end_time(&fence);
                for frame in &frames {
                    let end = end_time(frame);
                    costs.push((end - previous) * 1000.);
                    previous = end;
                }
            });
        }
        costs.sort_by(f64::total_cmp);
        println!(
            "translucent window {}x{}: {:.3} ms per frame (median of {}), p10 {:.3} p90 {:.3}",
            size.width.0,
            size.height.0,
            costs[costs.len() / 2],
            costs.len(),
            costs[costs.len() / 10],
            costs[costs.len() * 9 / 10],
        );
    }
}

/// What waiting for drawables costs a window: the main-thread stall while the
/// layer gives none back, and the cost of a steady present while it does.
#[cfg(test)]
mod present_wait_timing_tests {
    use super::{
        DRAWABLE_WAIT, InstanceBufferPool, MetalRenderer, stale_texture_healing_tests::solid_quad_scene,
    };
    use std::collections::HashSet;
    use gpui::{DevicePixels, PresentOutcome};
    use parking_lot::Mutex;
    use std::{
        sync::{Arc, atomic::AtomicU32},
        time::{Duration, Instant},
    };

    const REFRESH: Duration = Duration::from_micros(8333);

    fn renderer() -> MetalRenderer {
        let mut renderer =
            MetalRenderer::new_drawable_backed(Arc::new(Mutex::new(InstanceBufferPool::default())), false, false).expect("creating a Metal renderer");
        renderer.update_drawable_size(gpui::size(DevicePixels(64), DevicePixels(64)));
        renderer
    }

    fn process_cpu() -> Duration {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage fills the struct it is handed.
        let usage = unsafe {
            libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
            usage.assume_init()
        };
        let time = |time: libc::timeval| {
            Duration::new(time.tv_sec as u64, time.tv_usec as u32 * 1000)
        };
        time(usage.ru_utime) + time(usage.ru_stime)
    }

    fn median(mut values: Vec<Duration>) -> Duration {
        values.sort();
        values[values.len() / 2]
    }

    /// The layer gives no drawable back for `hold`, as a compositor holding
    /// them does, while the window presents once per 120 Hz refresh until a
    /// present lands. Returns the longest present and when one landed.
    fn held_run(wait: Duration, hold: Duration) -> (Duration, Duration) {
        let mut renderer = renderer();
        assert_eq!(renderer.draw(&solid_quad_scene(32.)).outcome, PresentOutcome::Presented);
        renderer.drawable_wait = wait;
        // A fresh counter: the warm-up present's handler decrements the old
        // one and would otherwise let the held stretch take the synchronous
        // path past the closed gate.
        renderer.drawables_in_flight = Arc::new(AtomicU32::new(1));
        let gate = renderer.drawable_acquirer.as_ref().expect("a layer").gate();
        gate.close();
        // Taken before the opener starts its hold, so a frame cannot land
        // before `hold` has passed since `start`.
        let start = Instant::now();
        let opener = std::thread::spawn(move || {
            std::thread::sleep(hold);
            gate.open();
        });
        let mut longest = Duration::ZERO;
        loop {
            let present_start = Instant::now();
            let outcome = renderer.draw(&solid_quad_scene(32.)).outcome;
            let took = present_start.elapsed();
            longest = longest.max(took);
            if outcome == PresentOutcome::Presented {
                break;
            }
            assert!(start.elapsed() < hold * 10, "a present landed once the hold ended");
            std::thread::sleep(REFRESH.saturating_sub(took));
        }
        let landed = start.elapsed();
        opener.join().expect("the opener finished");
        assert!(landed >= hold, "a present landed before the hold ended: {landed:?}");
        (longest, landed)
    }

    /// Run with `--ignored --nocapture`. "unbounded" waits for the drawable for
    /// as long as it takes, which is what asking `nextDrawable` on the main
    /// thread did.
    #[test]
    #[ignore = "measurement, prints the main-thread stall while the layer holds its drawables"]
    fn measure_present_stall_while_the_layer_holds_its_drawables() {
        let hold = Duration::from_secs(1);
        for (label, wait) in [("unbounded", Duration::from_secs(30)), ("DRAWABLE_WAIT", DRAWABLE_WAIT)] {
            held_run(wait, hold);
            let runs: Vec<_> = (0..5).map(|_| held_run(wait, hold)).collect();
            eprintln!(
                "{label}: longest present {:?}, frame landed after {:?} (median of 5, hold {hold:?})",
                median(runs.iter().map(|run| run.0).collect()),
                median(runs.iter().map(|run| run.1).collect()),
            );
        }
    }

    struct SteadyRun {
        p50: Duration,
        p95: Duration,
        cpu_per_present: Duration,
        distinct_drawables: usize,
        presents_with_drawables_in_flight: usize,
    }

    /// 600 presents at 120 Hz while the layer has drawables to give.
    /// `synchronous` drops the acquirer, so every present asks `nextDrawable`
    /// itself, as before the acquire thread.
    fn steady_run(synchronous: bool) -> SteadyRun {
        let mut renderer = renderer();
        if synchronous {
            renderer.drawable_acquirer = None;
        }
        let scene = solid_quad_scene(32.);
        for _ in 0..30 {
            renderer.draw(&scene);
            std::thread::sleep(REFRESH);
        }
        let mut times = Vec::new();
        let mut drawables = HashSet::new();
        let mut presents_with_drawables_in_flight = 0;
        let cpu_start = process_cpu();
        for _ in 0..600 {
            let start = Instant::now();
            let report = renderer.draw(&scene);
            let took = start.elapsed();
            assert_eq!(report.outcome, PresentOutcome::Presented);
            times.push(took);
            if report.breakdown.drawables_in_flight > 0 || report.breakdown.drawables_in_flight_clamped
            {
                presents_with_drawables_in_flight += 1;
            }
            if let Some(frame) = &renderer.presented_frame {
                drawables.insert(objc2::rc::Retained::as_ptr(&frame.texture) as usize);
            }
            std::thread::sleep(REFRESH.saturating_sub(took));
        }
        let cpu_per_present = (process_cpu() - cpu_start) / 600;
        times.sort();
        SteadyRun {
            p50: times[300],
            p95: times[570],
            cpu_per_present,
            distinct_drawables: drawables.len(),
            presents_with_drawables_in_flight,
        }
    }

    /// Run with `--ignored --nocapture`; six interleaved pairs, alternating
    /// which goes first so drift in machine load splits evenly.
    #[test]
    #[ignore = "measurement, prints what a steady present costs with and without the acquire thread"]
    fn measure_steady_present_cost_with_and_without_the_acquire_thread() {
        steady_run(true);
        steady_run(false);
        let (mut synchronous, mut threaded) = (Vec::new(), Vec::new());
        for pair in 0..6 {
            if pair % 2 == 0 {
                synchronous.push(steady_run(true));
                threaded.push(steady_run(false));
            } else {
                threaded.push(steady_run(false));
                synchronous.push(steady_run(true));
            }
        }
        for (label, runs) in [("synchronous", &synchronous), ("acquire thread", &threaded)] {
            for run in runs {
                eprintln!(
                    "{label} run: p50 {:?} p95 {:?} cpu/present {:?}, {} distinct drawables, \
                     {} of 600 presents with drawables in flight",
                    run.p50, run.p95, run.cpu_per_present, run.distinct_drawables,
                    run.presents_with_drawables_in_flight
                );
            }
            eprintln!(
                "{label} median: p50 {:?} p95 {:?} cpu/present {:?}",
                median(runs.iter().map(|run| run.p50).collect()),
                median(runs.iter().map(|run| run.p95).collect()),
                median(runs.iter().map(|run| run.cpu_per_present).collect()),
            );
        }
    }
}

/// The shared rounded clipping pixel fixtures, drawn by Metal.
#[cfg(test)]
mod rounded_clip_pixel_tests {
    use super::MetalHeadlessRenderer;
    use gpui::{
        NoopTextSystem, PlatformHeadlessRenderer, TestAppContext, TestDispatcher,
        test::rounded_clip_fixtures::check_rounded_clip_fixtures,
    };
    use std::sync::Arc;

    /// Laying out the nested fixtures without optimizations needs more than a
    /// test thread's 2 MiB of stack, so they get the main thread's 8 MiB.
    #[test]
    fn rounded_clip_fixtures_render_on_metal() -> anyhow::Result<()> {
        std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn(|| {
                let mut cx = TestAppContext::build_with_platform(
                    TestDispatcher::new(0),
                    None,
                    Arc::new(NoopTextSystem),
                    Some(Box::new(|| {
                        Ok(Some(
                            Box::new(MetalHeadlessRenderer::new()?) as Box<dyn PlatformHeadlessRenderer>
                        ))
                    })),
                );
                check_rounded_clip_fixtures(&mut cx)
            })?
            .join()
            .map_err(|_| anyhow::anyhow!("the fixtures panicked"))?
            .map(|failures| assert!(failures.is_empty(), "{}", failures.join("\n")))
    }
}
