//! Writes keys: the bytes a kept blur or layer follows from, equal only for equal pictures.

use crate::{
    AtlasTextureId, Backdrop, Bounds, Corners, DrawOrder, Filter, LayerEffect, MonochromeSprite,
    Point, PolychromeSprite, Quad, ScaledPixels, ShaderQuad, Shadow, SubpixelSprite, Underline,
};
use gpui_util::collections::FxHasher;
use smallvec::SmallVec;
use std::hash::Hasher as _;

/// Data whose bytes say all there is to say of it.
///
/// # Safety
///
/// Every byte of a value has to be initialized, so the type has no padding.
pub(crate) unsafe trait PlainData: Copy {}

macro_rules! plain_data {
    ($($kind:ty),* $(,)?) => {
        // SAFETY: these are numbers and the `repr(C)` instances the renderers upload byte for
        // byte, whose padding is spelled out as fields.
        $(unsafe impl PlainData for $kind {})*
    };
}

plain_data!(
    u8,
    u32,
    u64,
    Backdrop,
    Shadow,
    Quad,
    ShaderQuad,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
);

/// A key being written, kept between frames for its allocation.
#[derive(Default)]
pub(crate) struct KeyWriter {
    bytes: Vec<u8>,
    /// The atlas textures the sprites written so far sample.
    textures: SmallVec<[AtlasTextureId; 4]>,
    /// Taken off every vertical place, so a picture that moved up or down as a whole can have the
    /// key it had before.
    rise: f32,
}

impl KeyWriter {
    /// Starts a key whose vertical places are written less `rise`.
    pub(crate) fn start(&mut self, rise: f32) {
        self.bytes.clear();
        self.textures.clear();
        self.rise = rise;
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn push<T: PlainData>(&mut self, value: &T) {
        // SAFETY: `PlainData` promises that every byte is initialized, and the slice covers the
        // borrowed value and nothing else.
        let bytes =
            unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
        self.bytes.extend_from_slice(bytes);
    }

    fn floats<const N: usize>(&mut self, values: [f32; N]) {
        for value in values {
            self.push(&value.to_bits());
        }
    }

    pub(crate) fn float(&mut self, value: f32) {
        self.floats([value]);
    }

    pub(crate) fn bounds(&mut self, bounds: Bounds<ScaledPixels>) {
        let Bounds { origin, size } = bounds;
        self.point(origin);
        self.floats([size.width.0, size.height.0]);
    }

    fn point(&mut self, at: Point<ScaledPixels>) {
        self.floats([at.x.0, at.y.0 - self.rise]);
    }

    /// Writes where a primitive is drawn and what `mask` leaves of it. A mask that holds all of it
    /// cuts nothing, so it counts the same as any other such mask.
    pub(crate) fn place(&mut self, bounds: Bounds<ScaledPixels>, mask: Bounds<ScaledPixels>) {
        self.bounds(bounds);
        let holds = mask.left() <= bounds.left()
            && mask.top() <= bounds.top()
            && mask.right() >= bounds.right()
            && mask.bottom() >= bounds.bottom();
        self.push(&u32::from(holds));
        if !holds {
            self.bounds(mask);
        }
    }

    /// Notes a texture whose generation has to be the same for the key to hold.
    pub(crate) fn texture(&mut self, id: AtlasTextureId) {
        if !self.textures.contains(&id) {
            self.textures.push(id);
        }
    }

    /// Writes the generation of every texture noted. Returns false when one is gone.
    pub(crate) fn generations(&mut self, of: impl Fn(AtlasTextureId) -> Option<u64>) -> bool {
        let textures = std::mem::take(&mut self.textures);
        textures
            .iter()
            .all(|id| of(*id).map(|generation| self.push(&generation)).is_some())
    }

    /// Writes everything a layer does to its contents on the way back, and the orders it opens and
    /// closes at counted from `start` when there is one.
    pub(crate) fn layer(&mut self, layer: &LayerEffect, start: Option<DrawOrder>) {
        let LayerEffect {
            start: opens,
            end: closes,
            source_bounds,
            transform_origin,
            destination_bounds,
            content_mask,
            filter,
            // The layers around this one are written on their own.
            parent: _,
        } = *layer;
        if let Some(start) = start {
            self.push(&(opens - start));
            self.push(&closes.saturating_sub(start));
        }
        self.bounds(source_bounds);
        self.bounds(destination_bounds);
        self.bounds(content_mask);
        self.point(transform_origin);
        self.filter(filter);
    }

    fn filter(&mut self, filter: Filter) {
        let Filter {
            blur,
            fade_top,
            fade_bottom,
            fade_left,
            fade_right,
            scale,
            translate,
            clip,
            corners:
                Corners {
                    top_left,
                    top_right,
                    bottom_right,
                    bottom_left,
                },
            corner_smoothing,
            opacity,
        } = filter;
        self.bounds(clip);
        self.floats([blur, fade_top, fade_bottom, fade_left, fade_right, scale]);
        self.floats([translate.x.0, translate.y.0]);
        self.floats([top_left.0, top_right.0, bottom_right.0, bottom_left.0]);
        self.floats([corner_smoothing, opacity]);
    }
}

/// The hash of a key. Whatever is looked up by it compares the keys as well.
pub(crate) fn hash(key: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(key);
    hasher.finish()
}
