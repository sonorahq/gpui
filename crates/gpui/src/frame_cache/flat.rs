//! Works out which pixels of a layer's composite need none of its mask, so a renderer can draw them
//! with a cheaper shader. Areas are given by their left, top, right and bottom edges.

/// How a layer is drawn elsewhere, larger or smaller than it was made.
#[derive(Clone, Copy, Debug)]
pub struct Move {
    /// The point of the frame the layer is scaled around.
    pub around: [f32; 2],
    pub scale: f32,
    pub translation: [f32; 2],
}

impl Move {
    /// Where an edge of the source lands, kept clear of the texels a bilinear tap past it would
    /// read. `inward` is 1 for a left or top edge and -1 for a right or bottom one.
    fn land(&self, axis: usize, edge: f32, inward: f32) -> f32 {
        let origin = self.around[axis];
        let landed = origin + (edge + inward - origin) * self.scale + self.translation[axis];
        landed + inward
    }
}

/// The pixels of a layer without rounded corners which nothing fades, as they land in the frame.
/// They show source pixels inside both `within` areas, and `fades` says how far the layer fades in
/// from the left, top, right and bottom edges of `fade`. Without a `moved` each shows one texel of
/// the layer, and with one a bilinear tap. `None` when there are no such pixels or the layer shrinks
/// below half its size, where a pixel takes more than one tap.
pub fn flat_part(
    within: [[f32; 4]; 2],
    fade: [f32; 4],
    fades: [f32; 4],
    moved: Option<Move>,
) -> Option<[u32; 4]> {
    if moved.is_some_and(|moved| moved.scale < 0.5) {
        return None;
    }
    let land = |edge: usize, at: f32, inward: f32| match &moved {
        Some(moved) => moved.land(edge % 2, at, inward),
        None => at,
    };
    let [a, b] = within;
    let start = |edge: usize| {
        let clear = match fades[edge] > 0. {
            true => fade[edge] + fades[edge],
            false => 0.,
        };
        let start = a[edge].max(b[edge]).max(clear);
        land(edge, start, 1.).ceil().max(0.) as u32
    };
    let end = |edge: usize| {
        let clear = match fades[edge] > 0. {
            true => fade[edge] - fades[edge],
            false => f32::INFINITY,
        };
        let end = a[edge].min(b[edge]).min(clear);
        land(edge, end, -1.).floor().max(0.) as u32
    };
    let flat = [start(0), start(1), end(2), end(3)];
    (flat[0] < flat[2] && flat[1] < flat[3]).then_some(flat)
}

/// The part of `whole` inside `inner` followed by the four strips around it, some of which can be
/// empty. All are given by their left, top, right and bottom edges.
pub fn split(whole: [u32; 4], inner: Option<[u32; 4]>) -> [[u32; 4]; 5] {
    let [left, top, right, bottom] = whole;
    let inner = inner.map_or([left, top, left, top], |[x0, y0, x1, y1]| {
        let (x0, y0) = (x0.clamp(left, right), y0.clamp(top, bottom));
        [x0, y0, x1.clamp(x0, right), y1.clamp(y0, bottom)]
    });
    let [x0, y0, x1, y1] = match inner[0] < inner[2] && inner[1] < inner[3] {
        true => inner,
        false => return [[left, top, left, top], whole, [0; 4], [0; 4], [0; 4]],
    };
    [
        [x0, y0, x1, y1],
        [left, top, right, y0],
        [left, y1, right, bottom],
        [left, y0, x0, y1],
        [x1, y0, right, y1],
    ]
}
