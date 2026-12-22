#![cfg(any(target_os = "macos", target_os = "ios"))]
//! Metal rendering for GPUI on macOS and iOS.

#[cfg(target_os = "macos")]
mod blinking_layers;
mod drawable_acquirer;
mod metal_atlas;
mod metal_renderer;
#[cfg(target_os = "macos")]
mod presenter;
#[cfg(target_os = "macos")]
mod surface_swapchain;

pub use metal_renderer::*;
