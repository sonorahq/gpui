//! The fallback families a font was asked for with, each loaded once a character needs it.

use super::*;

/// A face with the name of its family.
type Face = (FontId, SharedString);

/// The fallback families of a font, in the order they were requested.
#[derive(Clone, Default)]
pub(super) struct Fallbacks {
    /// Every face of each family loaded so far, so a character any face covers falls back to its
    /// family. The faces of a family are ordered by how closely they match the font, so a
    /// character several of them cover takes the closest one. `Arc` keeps clone cheap on the
    /// per-run hot path.
    faces: Arc<[Face]>,
    /// The installed families no character needed so far, which go on after `faces`. Loading a
    /// face maps its file, and a color emoji font alone takes 10 MB.
    waiting: SmallVec<[SharedString; 4]>,
    features: FontFeatures,
    /// The weights the faces of a family are sorted by, one after the other.
    weights: SmallVec<[cosmic_text::Weight; 2]>,
}

impl Fallbacks {
    pub(super) fn new(
        families: SmallVec<[SharedString; 4]>,
        features: FontFeatures,
        weight: cosmic_text::Weight,
    ) -> Self {
        Self {
            faces: Arc::default(),
            waiting: families,
            features,
            weights: SmallVec::from_slice(&[weight]),
        }
    }

    pub(super) fn faces(&self) -> &Arc<[Face]> {
        &self.faces
    }

    /// Whether the font has no fallback family, loaded or not.
    pub(super) fn is_empty(&self) -> bool {
        self.faces.is_empty() && self.waiting.is_empty()
    }
}

impl CosmicTextSystemState {
    /// The families `fallbacks` asks for that are installed. The others are dropped, so a typo in
    /// settings still lets the primary family load.
    pub(super) fn installed_fallbacks(
        &self,
        fallbacks: Option<&FontFallbacks>,
    ) -> SmallVec<[SharedString; 4]> {
        fallbacks
            .into_iter()
            .flat_map(|fallbacks| fallbacks.fallback_list())
            .filter(|name| {
                let name = gpui::font_name_with_fallbacks(name, &self.system_font_fallback);
                self.faces()
                    .any(|face| face.families.iter().any(|family| *name == family.0))
            })
            .map(|name| SharedString::from(name.clone()))
            .collect()
    }

    /// The fallbacks of `font_id` for drawing it at `weight`.
    pub(super) fn fallbacks_at(&self, font_id: FontId, weight: cosmic_text::Weight) -> Fallbacks {
        let mut fallbacks = self.loaded_font(font_id).fallbacks.clone();
        fallbacks.weights.push(weight);
        fallbacks.faces = fallbacks
            .faces
            .chunk_by(|(_, family), (_, next_family)| family == next_family)
            .flat_map(|faces| self.closest_first(faces.to_vec(), font_id, weight))
            .collect();
        fallbacks
    }

    /// Loads the fallback families the characters of `text` need, in order, so that each takes
    /// the font it would with every family loaded.
    pub(super) fn load_fallbacks_for(&mut self, text: &str, font_runs: &[FontRun]) {
        let mut start = 0;
        for run in font_runs {
            let run_text = &text[start..start + run.len];
            start += run.len;
            for grapheme in run_text.graphemes(true) {
                if self.loaded_font(run.font_id).fallbacks.waiting.is_empty() {
                    break;
                }
                self.load_fallbacks_for_grapheme(grapheme, run.font_id);
            }
        }
    }

    fn load_fallbacks_for_grapheme(&mut self, grapheme: &str, font_id: FontId) {
        for (ix, ch) in grapheme.chars().enumerate() {
            if charmap_covers(&self.loaded_fonts, font_id, ch) {
                continue;
            }
            // The font of the first character draws the whole grapheme. When it lacks another
            // one, cosmic-text searches every loaded font.
            if ix > 0 {
                self.load_every_fallback(font_id);
                return;
            }
            while !self.fallbacks_cover(font_id, ch) && self.load_next_fallback(font_id) {}
        }
    }

    fn fallbacks_cover(&self, font_id: FontId, ch: char) -> bool {
        let faces = &self.loaded_font(font_id).fallbacks.faces;
        faces
            .iter()
            .any(|(id, _)| charmap_covers(&self.loaded_fonts, *id, ch))
    }

    /// Loads every waiting fallback family of every font when `text` holds a character no loaded
    /// font draws.
    pub(super) fn load_fallbacks_missing_in(&mut self, text: &str) {
        let waits = |font: &LoadedFont| !font.fallbacks.waiting.is_empty();
        let missing = |ch: char| !ch.is_ascii() && !self.any_font_covers(ch);
        if self.loaded_fonts.iter().any(waits) && text.chars().any(missing) {
            for ix in 0..self.loaded_fonts.len() {
                self.load_every_fallback(FontId(ix));
            }
        }
    }

    pub(super) fn load_every_fallback(&mut self, font_id: FontId) {
        while self.load_next_fallback(font_id) {}
    }

    /// Loads the next waiting fallback family of `font_id` and returns whether there was one.
    fn load_next_fallback(&mut self, font_id: FontId) -> bool {
        let fallbacks = &mut self.loaded_fonts[font_id.0].fallbacks;
        if fallbacks.waiting.is_empty() {
            return false;
        }
        let family = fallbacks.waiting.remove(0);
        let (features, weights) = (fallbacks.features.clone(), fallbacks.weights.clone());
        let mut faces = match self.fallback_faces(&family, &features) {
            std::result::Result::Ok(faces) => faces,
            Err(error) => {
                log::warn!("cannot load the fallback font {family:?}: {error:#}");
                return true;
            }
        };
        for weight in weights {
            faces = self.closest_first(faces, font_id, weight);
        }
        let fallbacks = &mut self.loaded_fonts[font_id.0].fallbacks;
        fallbacks.faces = fallbacks.faces.iter().cloned().chain(faces).collect();
        true
    }

    /// Loads the faces of the fallback family called `name`, each under its family's own name.
    fn fallback_faces(
        &mut self,
        name: &SharedString,
        features: &FontFeatures,
    ) -> Result<Vec<Face>> {
        let key = FontKey::new(name.clone(), features.clone(), None);
        let ids = match self.font_ids_by_family_cache.get(&key) {
            Some(cached) => cached.clone(),
            None => {
                let loaded = self.load_family(name, features, None)?;
                self.font_ids_by_family_cache.insert(key, loaded.clone());
                loaded
            }
        };
        let db = self.font_system.db();
        Ok(ids
            .into_iter()
            .filter_map(|id| {
                let face = db.face(self.loaded_fonts[id.0].font.id())?;
                Some((id, SharedString::from(face.families.first()?.0.clone())))
            })
            .collect())
    }

    /// Sorts the `faces` of one family by how closely they match `font_id`: those of its style
    /// first, then those closest to `weight`.
    fn closest_first(
        &self,
        mut faces: Vec<Face>,
        font_id: FontId,
        weight: cosmic_text::Weight,
    ) -> Vec<Face> {
        let db = self.font_system.db();
        let style_of = |id: FontId| {
            db.face(self.loaded_font(id).font.id())
                .map(|face| face.style)
        };
        let style = style_of(font_id);
        faces.sort_by_key(|&(id, _)| {
            let distance = self.loaded_font(id).weight.0.abs_diff(weight.0);
            (style_of(id) != style, distance)
        });
        faces
    }
}
