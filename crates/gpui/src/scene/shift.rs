//! Painting the recorded operations of a movable view somewhere other than where it painted them.

use super::*;

/// How a movable record is carried from where it was painted to where it stands. Its operations
/// clip only to masks inside the view, so the move takes them along and the mask around the view
/// is laid over them here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shift {
    /// The move in logical pixels.
    pub(crate) logical: Point<Pixels>,
    /// The same move in device pixels, a whole number of them along each axis, so everything
    /// snapped to the pixel grid stays on it.
    pub(crate) device: Point<ScaledPixels>,
    /// The device mask around the view where it stands now.
    pub(crate) clip: Bounds<ScaledPixels>,
}

impl Shift {
    #[inline]
    pub(crate) fn bounds(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        Bounds::new(bounds.origin + self.device, bounds.size)
    }

    #[inline]
    pub(crate) fn mask(&self, mask: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        self.bounds(mask).intersect(&self.clip)
    }

    #[inline]
    fn content_mask(&self, mask: ContentMask<ScaledPixels>) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.mask(mask.bounds),
        }
    }

    /// A transformation that does to the moved sprite what `matrix` did where it was. It turns
    /// the sprite about the same point of it, so the translation takes up what the rotation and
    /// scale make of the move.
    fn transformation(&self, matrix: TransformationMatrix) -> TransformationMatrix {
        let [[xx, xy], [yx, yy]] = matrix.rotation_scale;
        if [xx, xy, yx, yy] == [1., 0., 0., 1.] {
            return matrix;
        }
        let (x, y) = (self.device.x.0, self.device.y.0);
        TransformationMatrix {
            rotation_scale: matrix.rotation_scale,
            translation: [
                matrix.translation[0] + x - (xx * x + xy * y),
                matrix.translation[1] + y - (yx * x + yy * y),
            ],
        }
    }

    pub(crate) fn sprite(&self, sprite: MonochromeSprite) -> MonochromeSprite {
        MonochromeSprite {
            bounds: self.bounds(sprite.bounds),
            content_mask: self.content_mask(sprite.content_mask),
            transformation: self.transformation(sprite.transformation),
            ..sprite
        }
    }

    pub(crate) fn animation(&self, animation: SpriteAnimation) -> SpriteAnimation {
        SpriteAnimation {
            center: animation.center + self.logical,
            ..animation
        }
    }

    pub(crate) fn filter(&self, filter: StartFilter) -> StartFilter {
        let mut moved = StartFilter {
            source_bounds: self.bounds(filter.source_bounds),
            transform_origin: filter.transform_origin + self.device,
            content_mask: self.mask(filter.content_mask),
            ..filter
        };
        if !moved.filter.clip.is_empty() {
            moved.filter.clip = self.bounds(moved.filter.clip);
        }
        moved
    }

    /// `primitive` where the view stands now. A path, a surface and a native view only take the
    /// mask around the view, since [`Primitive::is_fixed`] keeps a view that holds one from
    /// moving.
    pub(crate) fn primitive(&self, primitive: &Primitive) -> Primitive {
        debug_assert!(
            !primitive.is_fixed() || self.device == Point::default(),
            "a fixed primitive was moved"
        );
        match primitive {
            Primitive::Shadow(shadow) => Primitive::Shadow(Shadow {
                bounds: self.bounds(shadow.bounds),
                content_mask: self.content_mask(shadow.content_mask),
                shape_bounds: self.bounds(shadow.shape_bounds),
                element_bounds: self.bounds(shadow.element_bounds),
                ..*shadow
            }),
            Primitive::Backdrop(backdrop) => Primitive::Backdrop(Backdrop {
                bounds: self.bounds(backdrop.bounds),
                content_mask: self.content_mask(backdrop.content_mask),
                ..*backdrop
            }),
            Primitive::Quad(quad) => Primitive::Quad(Quad {
                bounds: self.bounds(quad.bounds),
                content_mask: self.content_mask(quad.content_mask),
                ..*quad
            }),
            Primitive::Shader(shader) => Primitive::Shader(Box::new(ShaderQuad {
                bounds: self.bounds(shader.bounds),
                content_mask: self.content_mask(shader.content_mask),
                ..**shader
            })),
            Primitive::Underline(underline) => Primitive::Underline(Underline {
                bounds: self.bounds(underline.bounds),
                content_mask: self.content_mask(underline.content_mask),
                ..*underline
            }),
            Primitive::MonochromeSprite(sprite) => {
                Primitive::MonochromeSprite(self.sprite(*sprite))
            }
            Primitive::SubpixelSprite(sprite) => Primitive::SubpixelSprite(SubpixelSprite {
                bounds: self.bounds(sprite.bounds),
                content_mask: self.content_mask(sprite.content_mask),
                transformation: self.transformation(sprite.transformation),
                ..*sprite
            }),
            Primitive::PolychromeSprite(sprite) => Primitive::PolychromeSprite(PolychromeSprite {
                bounds: self.bounds(sprite.bounds),
                content_mask: self.content_mask(sprite.content_mask),
                ..*sprite
            }),
            Primitive::Path(path) => {
                let mut path = path.clone();
                path.paint.content_mask = self.content_mask(path.paint.content_mask);
                Primitive::Path(path)
            }
            Primitive::Surface(surface) => {
                let mut surface = surface.clone();
                surface.content_mask = self.content_mask(surface.content_mask);
                Primitive::Surface(surface)
            }
            Primitive::NativeView(native_view) => Primitive::NativeView(PaintNativeView {
                content_mask: self.content_mask(native_view.content_mask),
                ..*native_view
            }),
        }
    }
}

impl Primitive {
    /// Whether a view that painted this has to paint again where it moves to: a path's curves and
    /// what the platform draws are placed as they are recorded.
    pub(crate) fn is_fixed(&self) -> bool {
        matches!(
            self,
            Primitive::Path(_) | Primitive::Surface(_) | Primitive::NativeView(_)
        )
    }
}

impl Scene {
    /// Paints `operations` as [`Scene::replay_operations`] does, each carried along by `shift`.
    /// What the mask around the view cuts away whole is left out.
    pub(crate) fn replay_shifted<C: Copy>(
        &mut self,
        mut operations: &[PaintOperation<C>],
        shift: &Shift,
        on_child: &mut impl FnMut(&mut Self, C),
    ) {
        while let [operation, rest @ ..] = operations {
            operations = rest;
            match operation {
                PaintOperation::Primitive(primitive) => {
                    self.try_insert_primitive(Cow::Owned(shift.primitive(primitive)));
                }
                PaintOperation::AnimatedSprite(animated) => {
                    let (sprite, animation) = **animated;
                    self.insert_animated_sprite(shift.sprite(sprite), shift.animation(animation));
                }
                PaintOperation::FlatLayer(header)
                    if self.layer_stack.is_empty() && !self.spans.is_open() =>
                {
                    let body_len = header.len as usize;
                    let bounds = shift.mask(header.bounds);
                    if body_len > 0 && !bounds.is_empty() {
                        let order = self.primitive_bounds.insert(
                            bounds,
                            header.max_kind,
                            header.max_shared_kind,
                        );
                        for operation in &rest[..body_len] {
                            if let PaintOperation::Primitive(primitive) = operation {
                                let primitive = shift.primitive(primitive);
                                if !primitive.clipped_bounds().is_empty() {
                                    self.push_primitive(&primitive, order);
                                }
                            }
                        }
                    }
                    // Skip the layer body and its matching trailing EndLayer.
                    operations = &rest[body_len + 1..];
                }
                PaintOperation::FlatLayer(_) | PaintOperation::StartLayer => self.push_layer(),
                PaintOperation::EndLayer => self.pop_layer(),
                PaintOperation::StartFilter(filter) => {
                    let filter = shift.filter(*filter);
                    self.push_filter(
                        filter.source_bounds,
                        filter.transform_origin,
                        filter.content_mask,
                        filter.filter,
                    );
                }
                PaintOperation::EndFilter => self.pop_filter(),
                PaintOperation::StartSpan(id, bounds) => {
                    let bounds = Bounds::new(bounds.origin + shift.logical, bounds.size);
                    self.push_span(*id, bounds);
                }
                PaintOperation::EndSpan => self.pop_span(),
                PaintOperation::Child(child) => on_child(self, *child),
            }
        }
    }
}
