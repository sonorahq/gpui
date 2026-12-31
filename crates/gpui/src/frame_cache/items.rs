//! What the kept blurs and layers have to know of each kind of primitive a scene holds. Every
//! walk over a scene goes through [`Scene::each_list`], which names every list, so a new one is
//! asked for here.

use super::keys::KeyWriter;
use crate::{
    Backdrop, Bounds, DrawOrder, MonochromeSprite, PaintNativeView, PaintSurface, PaintedPath,
    PolychromeSprite, Quad, ScaledPixels, ShaderQuad, Shadow, SpriteAnimationId, SubpixelSprite,
    TransformationMatrix, Underline,
};

/// The kind of a primitive, as written into a key and sorted among the others by draw order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum ItemKind {
    Shadow,
    Quad,
    Shader,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Backdrop,
    Surface,
    NativeView,
}

/// A primitive of a scene as the kept blurs and layers see it.
pub(crate) trait SceneItem {
    const KIND: ItemKind;

    fn order(&self) -> DrawOrder;

    fn bounds(&self) -> Bounds<ScaledPixels>;

    fn mask(&self) -> Bounds<ScaledPixels>;

    /// The part of its bounds its mask leaves.
    fn drawn(&self) -> Bounds<ScaledPixels> {
        self.bounds().intersect(&self.mask())
    }

    /// Whether a matrix puts it somewhere else than its bounds say.
    fn turned(&self) -> bool {
        false
    }

    /// Whether it looks the same wherever whole pixels up or down take it.
    fn follows(&self) -> bool {
        false
    }

    /// Writes everything it is drawn from but its order. Returns false for one drawn from more
    /// than its own data, which no key can hold.
    fn write(&self, _: &mut KeyWriter) -> bool {
        false
    }
}

/// Sees each list of a scene's primitives, all of them sorted by draw order.
pub(crate) trait ListVisitor {
    fn list<T: SceneItem>(&mut self, items: &[T]);
}

/// The run of `items` drawn in `orders`.
pub(crate) fn within<T: SceneItem>(items: &[T], orders: std::ops::Range<DrawOrder>) -> &[T] {
    let first = items.partition_point(|item| item.order() < orders.start);
    let len = items[first..].partition_point(|item| item.order() < orders.end);
    &items[first..first + len]
}

/// Whether a sprite's matrix leaves it where its bounds say.
#[inline]
fn unit(matrix: &TransformationMatrix) -> bool {
    let [[a, b], [c, d]] = matrix.rotation_scale;
    let [x, y] = matrix.translation;
    a == 1. && b == 0. && c == 0. && d == 1. && x == 0. && y == 0.
}

/// The order, bounds and mask of a primitive that holds them as fields.
macro_rules! placed {
    ($kind:ident) => {
        const KIND: ItemKind = ItemKind::$kind;

        #[inline]
        fn order(&self) -> DrawOrder {
            self.order
        }

        #[inline]
        fn bounds(&self) -> Bounds<ScaledPixels> {
            self.bounds
        }

        #[inline]
        fn mask(&self) -> Bounds<ScaledPixels> {
            self.content_mask.bounds
        }
    };
}

impl SceneItem for Shadow {
    placed!(Shadow);

    fn write(&self, key: &mut KeyWriter) -> bool {
        key.push(&Self {
            order: 0,
            bounds: Bounds::default(),
            content_mask: Default::default(),
            shape_bounds: Bounds::default(),
            element_bounds: Bounds::default(),
            ..*self
        });
        key.place(self.bounds, self.content_mask.bounds);
        key.bounds(self.shape_bounds);
        key.bounds(self.element_bounds);
        true
    }
}

impl SceneItem for Quad {
    placed!(Quad);

    fn follows(&self) -> bool {
        self.background.as_solid().is_some()
    }

    fn write(&self, key: &mut KeyWriter) -> bool {
        key.push(&Self {
            order: 0,
            bounds: Bounds::default(),
            content_mask: Default::default(),
            ..*self
        });
        key.place(self.bounds, self.content_mask.bounds);
        true
    }
}

impl SceneItem for ShaderQuad {
    placed!(Shader);

    fn write(&self, key: &mut KeyWriter) -> bool {
        key.push(&Self { order: 0, ..*self });
        true
    }
}

impl SceneItem for PaintedPath {
    const KIND: ItemKind = ItemKind::Path;

    fn order(&self) -> DrawOrder {
        PaintedPath::order(self)
    }

    fn bounds(&self) -> Bounds<ScaledPixels> {
        PaintedPath::bounds(self)
    }

    fn mask(&self) -> Bounds<ScaledPixels> {
        PaintedPath::bounds(self)
    }
}

impl SceneItem for Underline {
    placed!(Underline);

    fn write(&self, key: &mut KeyWriter) -> bool {
        key.push(&Self {
            order: 0,
            bounds: Bounds::default(),
            content_mask: Default::default(),
            ..*self
        });
        key.place(self.bounds, self.content_mask.bounds);
        true
    }
}

impl SceneItem for MonochromeSprite {
    placed!(MonochromeSprite);

    fn turned(&self) -> bool {
        !unit(&self.transformation)
    }

    fn follows(&self) -> bool {
        !self.turned()
    }

    fn write(&self, key: &mut KeyWriter) -> bool {
        key.push(&Self {
            order: 0,
            // Which animation of the scene moves the sprite says nothing about where it is drawn.
            animation: SpriteAnimationId::NONE,
            bounds: Bounds::default(),
            content_mask: Default::default(),
            ..*self
        });
        key.place(self.bounds, self.content_mask.bounds);
        key.texture(self.tile.texture_id);
        true
    }
}

impl SceneItem for SubpixelSprite {
    placed!(SubpixelSprite);

    fn turned(&self) -> bool {
        !unit(&self.transformation)
    }

    fn follows(&self) -> bool {
        !self.turned()
    }

    fn write(&self, key: &mut KeyWriter) -> bool {
        key.push(&Self {
            order: 0,
            bounds: Bounds::default(),
            content_mask: Default::default(),
            ..*self
        });
        key.place(self.bounds, self.content_mask.bounds);
        key.texture(self.tile.texture_id);
        true
    }
}

impl SceneItem for PolychromeSprite {
    placed!(PolychromeSprite);

    fn write(&self, key: &mut KeyWriter) -> bool {
        key.push(&Self {
            order: 0,
            bounds: Bounds::default(),
            content_mask: Default::default(),
            ..*self
        });
        key.place(self.bounds, self.content_mask.bounds);
        key.texture(self.tile.texture_id);
        true
    }
}

/// A backdrop shows what lies under it as well, so its own data says too little of it. The key of a
/// blur adds the key of the run it belongs to.
impl SceneItem for Backdrop {
    placed!(Backdrop);
}

impl SceneItem for PaintSurface {
    placed!(Surface);
}

impl SceneItem for PaintNativeView {
    placed!(NativeView);
}
