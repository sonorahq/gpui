use cosmic_text::{
    FontSystem,
    fontdb::{Database, FaceInfo, ID, Source},
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use std::path::Path;

/// The installed fonts, kept out of cosmic-text's database until a family is asked for by name or
/// fontconfig names it for a character. cosmic-text tries every face in its database for a
/// character no listed font has and keeps each one mapped.
pub(crate) struct SystemFonts {
    pub(crate) catalog: Database,
    activated: FxHashSet<ID>,
    looked_up: FxHashSet<char>,
    /// The family fontconfig prefers for the characters a set of fonts has. Its order depends on
    /// a character only through that set, and sorting the fonts takes about a millisecond.
    families: FxHashMap<fontconfig::Coverage, Option<String>>,
}

impl SystemFonts {
    /// A font system with an empty database, and the installed fonts it would have held.
    pub(crate) fn split() -> (FontSystem, Self) {
        let (locale, catalog) = FontSystem::new().into_locale_and_db();
        let font_system = FontSystem::new_with_locale_and_db(locale, Database::new());
        let fonts = Self {
            catalog,
            activated: FxHashSet::default(),
            looked_up: FxHashSet::default(),
            families: FxHashMap::default(),
        };
        (font_system, fonts)
    }

    /// Copies the installed faces of `family` into the font system's database without mapping them.
    pub(crate) fn activate_family(&mut self, family: &str, font_system: &mut FontSystem) {
        for face in self.catalog.faces() {
            if face.families.iter().any(|(name, _)| name == family)
                && self.activated.insert(face.id)
            {
                font_system.db_mut().push_face_info(face.clone());
            }
        }
    }

    /// Activates the font fontconfig prefers for each character of `text` that `loaded_has` says
    /// no loaded font draws.
    pub(crate) fn cover(
        &mut self,
        text: &str,
        font_system: &mut FontSystem,
        loaded_has: impl Fn(char) -> bool,
    ) {
        for ch in text.chars() {
            if ch.is_ascii() || !self.looked_up.insert(ch) || loaded_has(ch) {
                continue;
            }
            let Some(coverage) = fontconfig::coverage(ch) else {
                continue;
            };
            let family = match self.families.get(&coverage) {
                Some(family) => family.clone(),
                None => {
                    let family = self.preferred_family(ch);
                    self.families.insert(coverage, family.clone());
                    family
                }
            };
            if let Some(family) = family {
                self.activate_family(&family, font_system);
            }
        }
    }

    /// The family of the first installed font with `ch` in fontconfig's order of preference.
    fn preferred_family(&self, ch: char) -> Option<String> {
        let mut family = None;
        fontconfig::fonts_with(ch, |path, index| {
            // fontdb files a font reached through a symlink under the link's target
            let face = face_at(&self.catalog, path, index).or_else(|| {
                let target = std::fs::canonicalize(path).ok()?;
                face_at(&self.catalog, &target, index)
            });
            family = face
                .and_then(|face| face.families.first())
                .map(|f| f.0.clone());
            family.is_some()
        });
        family
    }
}

fn face_at<'a>(catalog: &'a Database, path: &Path, index: u32) -> Option<&'a FaceInfo> {
    catalog.faces().find(|face| {
        face.index == index && matches!(&face.source, Source::File(file) if file == path)
    })
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
mod fontconfig {
    use fontconfig_sys::{self as fc, constants::*};
    use std::{ffi::CStr, os::unix::ffi::OsStrExt as _, path::Path, ptr};

    /// Which of the installed fonts have a character, one bit for each.
    pub(super) type Coverage = Vec<u64>;

    /// The fonts that have `ch`, or `None` when there are none.
    pub(super) fn coverage(ch: char) -> Option<Coverage> {
        let mut coverage = Coverage::new();
        let mut position = 0;
        // SAFETY: the reference keeps the configuration alive, which owns both font sets and
        // everything read from them. A null set is skipped.
        unsafe {
            let config = fc::FcConfigReference(ptr::null_mut());
            for kind in [fc::FcSetSystem, fc::FcSetApplication] {
                let set = fc::FcConfigGetFonts(config, kind);
                if set.is_null() {
                    continue;
                }
                for i in 0..usize::try_from((*set).nfont).unwrap_or(0) {
                    if position % 64 == 0 {
                        coverage.push(0);
                    }
                    let font = *(*set).fonts.add(i);
                    let mut charset = ptr::null_mut();
                    if fc::FcPatternGetCharSet(font, FC_CHARSET.as_ptr(), 0, &mut charset)
                        == fc::FcResultMatch
                        && fc::FcCharSetHasChar(charset, ch as u32) != 0
                    {
                        coverage[position / 64] |= 1 << (position % 64);
                    }
                    position += 1;
                }
            }
            fc::FcConfigDestroy(config);
        }
        coverage.iter().any(|word| *word != 0).then_some(coverage)
    }

    /// Calls `pick` with the file and face index of each installed font that has `ch`, in
    /// fontconfig's order of preference, until it returns true.
    pub(super) fn fonts_with(ch: char, mut pick: impl FnMut(&Path, u32) -> bool) {
        // SAFETY: every pointer comes from fontconfig and is released once. Short of running out
        // of memory only the font set can be null, and it is checked.
        unsafe {
            let pattern = fc::FcPatternCreate();
            let charset = fc::FcCharSetCreate();
            fc::FcCharSetAddChar(charset, ch as u32);
            fc::FcPatternAddCharSet(pattern, FC_CHARSET.as_ptr(), charset);
            fc::FcCharSetDestroy(charset);
            fc::FcConfigSubstitute(ptr::null_mut(), pattern, fc::FcMatchPattern);
            fc::FcDefaultSubstitute(pattern);
            let mut result = fc::FcResultNoMatch;
            let set = fc::FcFontSort(ptr::null_mut(), pattern, 0, ptr::null_mut(), &mut result);
            fc::FcPatternDestroy(pattern);
            if set.is_null() {
                return;
            }
            for i in 0..usize::try_from((*set).nfont).unwrap_or(0) {
                let font = *(*set).fonts.add(i);
                let (mut charset, mut file, mut index) = (ptr::null_mut(), ptr::null_mut(), 0);
                if fc::FcPatternGetCharSet(font, FC_CHARSET.as_ptr(), 0, &mut charset)
                    == fc::FcResultMatch
                    && fc::FcCharSetHasChar(charset, ch as u32) != 0
                    && fc::FcPatternGetString(font, FC_FILE.as_ptr(), 0, &mut file)
                        == fc::FcResultMatch
                {
                    fc::FcPatternGetInteger(font, FC_INDEX.as_ptr(), 0, &mut index);
                    let path = std::ffi::OsStr::from_bytes(CStr::from_ptr(file.cast()).to_bytes());
                    // the bits above 16 number a named instance of a variable font
                    if pick(Path::new(path), (index & 0xFFFF) as u32) {
                        break;
                    }
                }
            }
            fc::FcFontSetDestroy(set);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
mod fontconfig {
    pub(super) type Coverage = Vec<u64>;

    pub(super) fn coverage(_: char) -> Option<Coverage> {
        None
    }

    pub(super) fn fonts_with(_: char, _: impl FnMut(&std::path::Path, u32) -> bool) {}
}

#[cfg(all(test, any(target_os = "linux", target_os = "freebsd")))]
mod tests {
    use super::*;

    #[test]
    fn characters_in_the_same_fonts_share_one_font_sort() {
        let (mut font_system, mut fonts) = SystemFonts::split();
        let characters = (0x100..0x600).chain(0x4E00..0x5000);
        let text: String = characters.filter_map(char::from_u32).collect();
        fonts.cover(&text, &mut font_system, |_| false);

        let covered: Vec<_> = text
            .chars()
            .filter_map(|ch| Some((ch, fontconfig::coverage(ch)?)))
            .collect();
        let sets: FxHashSet<_> = covered.iter().map(|(_, coverage)| coverage).collect();
        assert_eq!(fonts.families.len(), sets.len());
        for (ch, coverage) in covered.iter().step_by(7) {
            assert_eq!(
                fonts.families[coverage],
                fonts.preferred_family(*ch),
                "{ch}"
            );
        }
    }
}
