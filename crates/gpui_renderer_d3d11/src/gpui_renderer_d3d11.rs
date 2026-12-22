#![cfg(target_os = "windows")]
#![doc = include_str!("../README.md")]

mod directx_atlas;
mod directx_devices;
mod directx_renderer;
#[cfg(any(test, feature = "headless-renderer"))]
mod headless;
#[cfg(any(test, feature = "headless-renderer"))]
pub use headless::D3D11HeadlessRenderer;

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use windows::Win32::Foundation::HWND;

pub use directx_atlas::DirectXAtlas;
#[cfg(feature = "test-support")]
pub use directx_atlas::TextureReadback;
pub use directx_devices::{
    DEVICE_REBUILD_FAILED, DirectXDevices, FAST_RECOVERY_ATTEMPTS, FailedRecovery,
    RecoveryAttempts, SLOW_RECOVERY_INTERVAL, try_to_recover_from_device_lost,
};
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
pub use directx_renderer::DirectXHeadlessRenderer;
pub use directx_renderer::{DISABLE_DIRECT_COMPOSITION, DirectXRenderer};

/// Text rendering preferences used by the D3D11 glyph shaders.
#[derive(Clone, Copy)]
pub struct FontRenderingParams {
    pub gamma_ratios: [f32; 4],
    pub grayscale_enhanced_contrast: f32,
    pub subpixel_enhanced_contrast: f32,
    pub is_bgr: bool,
}

#[cfg(any(feature = "headless-renderer", test))]
impl FontRenderingParams {
    /// DirectWrite's default rendering parameters, for renderers that have no
    /// platform to ask (headless rendering).
    pub(crate) fn system() -> Self {
        use std::sync::OnceLock;
        use windows::{Win32::Graphics::DirectWrite::*, core::Interface};

        static PARAMS: OnceLock<FontRenderingParams> = OnceLock::new();
        *PARAMS.get_or_init(|| unsafe {
            let factory: IDWriteFactory5 = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).unwrap();
            let params: IDWriteRenderingParams1 =
                factory.CreateRenderingParams().unwrap().cast().unwrap();
            FontRenderingParams {
                gamma_ratios: gpui::get_gamma_correction_ratios(params.GetGamma()),
                grayscale_enhanced_contrast: params.GetGrayscaleEnhancedContrast(),
                subpixel_enhanced_contrast: params.GetEnhancedContrast(),
                is_bgr: params.GetPixelGeometry() == DWRITE_PIXEL_GEOMETRY_BGR,
            }
        })
    }
}

/// Called after every DXGI `Present` with the window, whether it presents
/// through DirectComposition, and the `Present` HRESULT.
pub type PresentObserver = fn(HWND, bool, i32);

static PRESENTS: AtomicU64 = AtomicU64::new(0);
static PRESENT_OBSERVER: RwLock<Option<PresentObserver>> = RwLock::new(None);

/// DXGI `Present` calls made by every renderer in the process, counting each
/// swap chain of a layered present.
#[doc(hidden)]
pub fn present_count() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// Installs a hook that sees every present, for the platform's native
/// regression tests.
#[doc(hidden)]
pub fn set_present_observer(observer: Option<PresentObserver>) {
    *PRESENT_OBSERVER.write() = observer;
}

fn note_present(hwnd: HWND, direct_composition: bool, status: i32) {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
    if let Some(observer) = *PRESENT_OBSERVER.read() {
        observer(hwnd, direct_composition, status);
    }
}
