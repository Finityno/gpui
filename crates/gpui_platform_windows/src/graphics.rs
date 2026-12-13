//! The D3D11 renderer and the devices it draws with. Native views, the frame
//! clocks and device recovery are all built on them, so unlike upstream this
//! platform has no build without a renderer.

#[cfg(not(feature = "d3d11"))]
compile_error!("gpui_platform_windows draws every window through gpui_renderer_d3d11; enable its `d3d11` feature");

pub(crate) use gpui_renderer_d3d11::{
    DEVICE_REBUILD_FAILED, DISABLE_DIRECT_COMPOSITION, DirectXDevices, DirectXRenderer,
    FAST_RECOVERY_ATTEMPTS, FailedRecovery, RecoveryAttempts, SLOW_RECOVERY_INTERVAL,
    try_to_recover_from_device_lost,
};

#[cfg(test)]
pub(crate) use gpui_renderer_d3d11::DirectXAtlas;
