//! What the renderers share to filter less: keys that spell out what a part of a frame draws, the
//! caches of blurred layers and of the blurs under backdrops, and the stacks of backdrops one
//! blur serves. Nothing here draws or knows a graphics API.

use gpui::{Bounds, DrawOrder, LayerEffect, ScaledPixels, Scene, TransformationMatrix, point};
use smallvec::SmallVec;

pub mod backdrops;
pub mod flat;
pub mod kept_backdrops;
pub mod kept_layers;
pub mod layer_clips;
pub mod layers;
pub mod stacks;

/// Finds the innermost layer that holds each of a run of draw orders that only grow, in one sweep
/// over the scene's layers, which are sorted by where they open. `Scene::filtered` answers the
/// same for one order by walking back over every layer before it.
#[derive(Default)]
pub struct Innermost {
    /// The layers open at the last order asked about, outermost first.
    open: SmallVec<[usize; 8]>,
    /// The first layer not opened yet.
    next: usize,
}

impl Innermost {
    /// The innermost layer holding `order`, which is at least the order asked about last.
    pub fn at(&mut self, scene: &Scene, order: DrawOrder) -> Option<usize> {
        while let Some(layer) = scene.effects.get(self.next)
            && layer.start <= order
        {
            while self
                .open
                .last()
                .is_some_and(|open| scene.effects[*open].end <= layer.start)
            {
                self.open.pop();
            }
            self.open.push(self.next);
            self.next += 1;
        }
        while self
            .open
            .last()
            .is_some_and(|open| scene.effects[*open].end <= order)
        {
            self.open.pop();
        }
        self.open.last().copied()
    }

    /// The first order past the one asked about last that another layer may hold.
    pub fn until(&self, scene: &Scene) -> DrawOrder {
        let opens = scene
            .effects
            .get(self.next)
            .map_or(DrawOrder::MAX, |layer| layer.start);
        let closes = self
            .open
            .last()
            .map_or(DrawOrder::MAX, |open| scene.effects[*open].end);
        opens.min(closes)
    }
}

/// Whether a sprite's matrix leaves it where its bounds say.
#[inline]
pub fn unit(matrix: &TransformationMatrix) -> bool {
    let [[a, b], [c, d]] = matrix.rotation_scale;
    let [x, y] = matrix.translation;
    a == 1. && b == 0. && c == 0. && d == 1. && x == 0. && y == 0.
}

/// Appends a value of the scene's plain data to a key as its bytes.
pub fn push<T: Copy>(key: &mut Vec<u8>, value: &T) {
    // SAFETY: the scene's primitives are `repr(C)` plain data that the renderer already uploads
    // byte for byte, and the other values pushed are integers.
    let bytes =
        unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
    key.extend_from_slice(bytes);
}

/// Appends what a layer does to its contents on the way back, its orders left out, with every
/// vertical place less `rise`.
pub fn push_layer_look(key: &mut Vec<u8>, layer: &LayerEffect, rise: f32) {
    for bounds in [
        layer.source_bounds,
        layer.destination_bounds,
        layer.content_mask,
        layer.filter.clip,
    ] {
        push_bounds(
            key,
            Bounds {
                origin: point(bounds.origin.x, ScaledPixels(bounds.origin.y.0 - rise)),
                size: bounds.size,
            },
        );
    }
    let filter = layer.filter;
    for value in [
        layer.transform_origin.x.0,
        layer.transform_origin.y.0 - rise,
        filter.blur,
        filter.fade_top,
        filter.fade_bottom,
        filter.fade_left,
        filter.fade_right,
        filter.scale,
        filter.translate.x.0,
        filter.translate.y.0,
        filter.corners.top_left.0,
        filter.corners.top_right.0,
        filter.corners.bottom_right.0,
        filter.corners.bottom_left.0,
        filter.opacity,
        filter.corner_smoothing,
    ] {
        push(key, &value.to_bits());
    }
}

/// Appends an area to a key.
pub fn push_bounds(key: &mut Vec<u8>, bounds: Bounds<ScaledPixels>) {
    for value in [
        bounds.origin.x.0,
        bounds.origin.y.0,
        bounds.size.width.0,
        bounds.size.height.0,
    ] {
        push(key, &value.to_bits());
    }
}
