//! Shows a scene's lifted quads (text carets) as small layers above the
//! window's surface, which Core Animation blinks.
//!
//! A window whose caret is drawn has to submit a frame for every blink, and
//! that alone makes the driver keep its command memory. Here the window
//! server switches the layer's opacity, and the app submits nothing until
//! something else changes.

use gpui::{DevicePixels, LiftedQuad, OpacityCycle, Rgba, Size};
use objc2::{rc::Retained, runtime::AnyObject};
use objc2_core_foundation::{CFRetained, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{CGColor, CGColorSpace, kCGColorSpaceDisplayP3, kCGColorSpaceSRGB};
use objc2_foundation::{NSArray, NSNumber, ns_string};
use objc2_quartz_core::{
    CACurrentMediaTime, CAKeyframeAnimation, CALayer, CAMediaTiming, kCAAnimationDiscrete,
};

/// How the layer that quads are shown above maps device pixels, when the
/// frame they were lifted out of was presented.
#[derive(Clone, Copy)]
pub(crate) struct Placement {
    pub(crate) size: Size<DevicePixels>,
    pub(crate) scale: f64,
    pub(crate) flipped: bool,
}

pub(crate) struct BlinkingLayers {
    color_space: Option<CFRetained<CGColorSpace>>,
    shown: Vec<BlinkingLayer>,
}

struct BlinkingLayer {
    layer: Retained<CALayer>,
    quad: LiftedQuad,
}

impl BlinkingLayers {
    /// `use_display_p3` as for the surface beneath, whose bytes the quads'
    /// colors have to match.
    pub(crate) fn new(use_display_p3: bool) -> Self {
        // SAFETY: Both are constants CoreGraphics exports.
        let name = unsafe { if use_display_p3 { kCGColorSpaceDisplayP3 } else { kCGColorSpaceSRGB } };
        Self {
            color_space: CGColorSpace::with_name(Some(name)),
            shown: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn frames(&self) -> Vec<CGRect> {
        self.shown.iter().map(|shown| shown.layer.frame()).collect()
    }

    pub(crate) fn is_available(&self) -> bool {
        self.color_space.is_some()
    }

    /// Makes `quads` what is shown above `parent`, placed by `placement`. To
    /// be called in the transaction that shows the frame they were lifted
    /// out of, with implicit animations off.
    ///
    /// A quad that did not change keeps its layer as it is, so that a frame
    /// for something else does not restart its blinking.
    pub(crate) fn show(&mut self, quads: &[LiftedQuad], parent: &CALayer, placement: Placement) {
        for removed in self.shown.drain(quads.len().min(self.shown.len())..) {
            removed.layer.removeFromSuperlayer();
        }
        for (index, quad) in quads.iter().enumerate() {
            if let Some(shown) = self.shown.get_mut(index) {
                if !looks_same(&shown.quad, quad) {
                    configure(&shown.layer, quad, self.color_space.as_deref());
                }
                // The scale can change under a quad that stays the same.
                place(&shown.layer, quad, placement);
                shown.quad = *quad;
            } else {
                let layer = CALayer::new();
                configure(&layer, quad, self.color_space.as_deref());
                place(&layer, quad, placement);
                parent.addSublayer(&layer);
                self.shown.push(BlinkingLayer { layer, quad: *quad });
            }
        }
    }
}

fn looks_same(one: &LiftedQuad, other: &LiftedQuad) -> bool {
    one.bounds == other.bounds && one.color == other.color && one.cycle == other.cycle
}

fn configure(layer: &CALayer, quad: &LiftedQuad, color_space: Option<&CGColorSpace>) {
    // The bytes the renderer would write, not the exact color: the window
    // server converts both the same way from there.
    let components = shown_bytes(quad.color).map(|byte| f64::from(byte) / 255.0);
    // SAFETY: The four components are what an RGB color space with alpha takes.
    let color = unsafe { CGColor::new(color_space, components.as_ptr()) };
    if color.is_none() {
        log::error!("no color for a blinking layer");
    }
    layer.setBackgroundColor(color.as_deref());
    match blinking(&quad.cycle) {
        Some(animation) => layer.addAnimation_forKey(&animation, Some(ns_string!("blink"))),
        None => layer.removeAnimationForKey(ns_string!("blink")),
    }
}

/// The bytes a renderer writes for `color`, which is opaque.
pub(crate) fn shown_bytes(color: gpui::Hsla) -> [u8; 4] {
    let color = Rgba::from(color);
    [color.r, color.g, color.b, 1.0].map(|part| (part.clamp(0.0, 1.0) * 255.0).round() as u8)
}

fn place(layer: &CALayer, quad: &LiftedQuad, placement: Placement) {
    let Placement { size, scale, flipped } = placement;
    let bounds = quad.bounds;
    let top = if flipped {
        bounds.top().0
    } else {
        size.height.0 - bounds.bottom().0
    };
    let frame = CGRect::new(
        CGPoint::new(f64::from(bounds.left().0) / scale, f64::from(top) / scale),
        CGSize::new(f64::from(bounds.size.width.0) / scale, f64::from(bounds.size.height.0) / scale),
    );
    if layer.frame() != frame {
        layer.setFrame(frame);
    }
}

/// Steps the opacity through `cycle` in time with GPUI's own clock, without a
/// frame in between: discrete keyframes make Core Animation draw only at
/// each step.
fn blinking(cycle: &OpacityCycle) -> Option<Retained<CAKeyframeAnimation>> {
    let steps = cycle.steps()?;
    let values: Vec<Retained<AnyObject>> = steps.iter()
        .map(|&(_, opacity)| NSNumber::new_f32(opacity).into())
        .collect();
    // Discrete keyframes take one more time than values, the end of the last.
    let times: Vec<Retained<NSNumber>> = steps.iter()
        .map(|&(start, _)| start)
        .chain([1.0])
        .map(NSNumber::new_f32)
        .collect();
    let period = cycle.period().as_secs_f64();
    let animation = CAKeyframeAnimation::animationWithKeyPath(Some(ns_string!("opacity")));
    // SAFETY: Numbers are what the `opacity` key path takes, and the mode is a constant
    // QuartzCore exports.
    unsafe {
        animation.setValues(Some(&NSArray::from_retained_slice(&values)));
        animation.setCalculationMode(kCAAnimationDiscrete);
    }
    animation.setKeyTimes(Some(&NSArray::from_retained_slice(&times)));
    animation.setDuration(period);
    animation.setRepeatCount(f32::INFINITY);
    animation.setBeginTime(CACurrentMediaTime() - f64::from(cycle.current_phase()) * period);
    Some(animation)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use anyhow::Context as _;
    use gpui::{Background, Bounds, ContentMask, Quad, ScaledPixels, Scene, point, size};
    use std::time::{Duration, Instant};

    const PLACEMENT: Placement = Placement {
        size: Size { width: DevicePixels(200), height: DevicePixels(120) },
        scale: 2.0,
        flipped: false,
    };

    pub(crate) fn carets(positions: &[(f32, f32)], blink: OpacityCycle) -> Scene {
        let mut scene = Scene::default();
        for &(x, y) in positions {
            let bounds = Bounds::new(point(ScaledPixels(x), ScaledPixels(y)), size(ScaledPixels(3.), ScaledPixels(18.)));
            scene.insert_opacity_cycled_quad(
                Quad {
                    bounds,
                    content_mask: ContentMask { bounds },
                    background: Background::from(gpui::white()),
                    ..Default::default()
                },
                blink,
            );
        }
        scene.finish();
        scene.advance_time_animations();
        assert_eq!(scene.lift_stepped_quads(), !positions.is_empty());
        scene
    }

    fn began(layer: &CALayer) -> anyhow::Result<f64> {
        // SAFETY: The animation is only read, as Core Animation asks of what this returns.
        let animation = unsafe { layer.animationForKey(ns_string!("blink")) }.context("a blinking layer")?;
        Ok(animation.beginTime())
    }

    #[test]
    fn layers_follow_the_lifted_quads() -> anyhow::Result<()> {
        let parent = CALayer::new();
        let mut layers = BlinkingLayers::new(false);
        assert!(layers.is_available());
        let blink = OpacityCycle::blink(Duration::from_millis(500), Instant::now());

        layers.show(carets(&[(10., 20.), (50., 20.)], blink).lifted_quads(), &parent, PLACEMENT);
        assert_eq!(layers.shown.len(), 2);
        let first = layers.shown[0].layer.clone();
        assert!(first.superlayer().is_some());
        // Points, from the bottom: a layer's coordinates grow upwards.
        assert_eq!(first.frame(), CGRect::new(CGPoint::new(5., 41.), CGSize::new(1.5, 9.)));
        let since = began(&first)?;

        layers.show(carets(&[(10., 20.)], blink).lifted_quads(), &parent, PLACEMENT);
        assert_eq!(layers.shown.len(), 1);
        assert_eq!(began(&first)?, since, "a frame for something else does not restart the blink");

        let typed = OpacityCycle::blink(Duration::from_millis(500), Instant::now() + Duration::from_millis(250));
        layers.show(carets(&[(14., 20.)], typed).lifted_quads(), &parent, PLACEMENT);
        assert_eq!(first.frame().origin.x, 7.);
        assert_ne!(began(&first)?, since, "a caret that moved starts again");

        layers.show(&[], &parent, PLACEMENT);
        assert!(first.superlayer().is_none(), "a frame that draws its caret shows no layer");
        Ok(())
    }

    /// Core Animation steps when GPUI's clock does. The period is long, so
    /// that the time this test takes is nothing next to it.
    #[test]
    fn a_layer_blinks_in_time_with_the_cycle() -> anyhow::Result<()> {
        let interval = Duration::from_secs(10_000);
        let visible_since = Instant::now().checked_sub(Duration::from_secs(4_000))
            .unwrap_or_else(Instant::now);
        let blink = OpacityCycle::blink(interval, visible_since);
        let animation = blinking(&blink).context("an animation")?;
        let into = CACurrentMediaTime() - animation.beginTime();
        let expected = visible_since.elapsed().as_secs_f64();
        assert!((into - expected).abs() < 60., "{into} s into the blink, not {expected}");
        assert_eq!(animation.duration(), 20_000.);
        let values = animation.values().context("values")?;
        assert_eq!(values.len(), 2);
        assert_eq!(animation.keyTimes().context("times")?.iter().map(|time| time.as_f32()).collect::<Vec<_>>(), [0., 0.5, 1.]);
        Ok(())
    }
}
