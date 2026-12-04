//! The installed fonts, kept out of cosmic-text's database until something draws with them.
//!
//! cosmic-text maps every face it tries and keeps it for the life of the process. When neither
//! the requested font nor a listed fallback has a character, it tries every face in its database
//! in turn, so one character that no installed font has maps every installed font and shapes the
//! run with each of them. Keeping the installed fonts here and copying a family into the shaping
//! database only when it is asked for by name, or when fontconfig names it as the font for a
//! character no loaded font has, keeps that walk to the fonts the app actually uses.

use collections::{HashMap, HashSet};
use cosmic_text::{
    FontSystem,
    fontdb::{Database, FaceInfo, ID, Source},
};
use smallvec::SmallVec;
use std::path::Path;

/// The installed fonts and which of them the shaping database holds.
pub(crate) struct SystemFonts {
    /// Every installed face as fontdb found them at startup. None of them is mapped.
    catalog: Database,
    /// Catalog faces already copied into the shaping database.
    activated: HashSet<ID>,
    /// Characters looked up so far: true when a face in the shaping database has them, false
    /// when no installed font does.
    resolved: HashMap<char, bool>,
}

impl SystemFonts {
    /// Takes the installed fonts from a database fontdb filled with them.
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "freebsd")),
        allow(dead_code, reason = "only Linux and FreeBSD draw through cosmic-text")
    )]
    pub(crate) fn new(catalog: Database) -> Self {
        Self {
            catalog,
            activated: HashSet::default(),
            resolved: HashMap::default(),
        }
    }

    /// The first family name of every installed face, with repeats.
    pub(crate) fn family_names(&self) -> impl Iterator<Item = &str> {
        self.catalog
            .faces()
            .filter_map(|face| face.families.first().map(|family| family.0.as_str()))
    }

    /// Copies every installed face of `family` into the shaping database. The faces are only
    /// described there, so nothing is mapped before cosmic-text loads one.
    pub(crate) fn activate_family(&mut self, family: &str, font_system: &mut FontSystem) {
        let faces = self
            .catalog
            .faces()
            .filter(|face| {
                !self.activated.contains(&face.id)
                    && face.families.iter().any(|(name, _)| name == family)
            })
            .map(|face| face.id)
            .collect::<SmallVec<[ID; 8]>>();
        if faces.is_empty() {
            return;
        }
        // `db_mut` drops cosmic-text's font match cache, so it is only taken for a change.
        let db = font_system.db_mut();
        for id in faces {
            if let Some(face) = self.catalog.face(id) {
                db.push_face_info(face.clone());
            }
            self.activated.insert(id);
        }
    }

    /// Brings into the shaping database a font for each character of `text` that no loaded
    /// font has, so cosmic-text finds it among the fonts in use rather than by trying every
    /// installed one. `loaded_has` says whether a loaded font draws a character.
    pub(crate) fn cover(
        &mut self,
        text: &str,
        font_system: &mut FontSystem,
        loaded_has: impl Fn(char) -> bool,
    ) {
        if text.is_ascii() {
            return;
        }
        for ch in text.chars() {
            if ch.is_ascii() || draws_nothing(ch) || self.resolved.contains_key(&ch) {
                continue;
            }
            let found = loaded_has(ch) || self.find(ch, font_system);
            self.resolved.insert(ch, found);
        }
    }

    /// Forgets which characters no installed font has, since an added font may have them.
    pub(crate) fn forget_missing(&mut self) {
        self.resolved.retain(|_, found| *found);
    }

    /// Asks fontconfig for the installed font it prefers for `ch` and activates its family.
    /// Fonts fontdb did not take in, such as bitmap ones, are passed over for the next.
    fn find(&mut self, ch: char, font_system: &mut FontSystem) -> bool {
        let mut found = None;
        fontconfig::fonts_with(ch, |path, index| {
            // fontdb files a font it reached through a symlink under the link's target, while
            // fontconfig names the link
            found = face_at(&self.catalog, path, index).or_else(|| {
                std::fs::canonicalize(path)
                    .ok()
                    .and_then(|target| face_at(&self.catalog, &target, index))
            });
            found.is_some()
        });
        let Some(family) = found
            .and_then(|face| face.families.first())
            .map(|family| family.0.clone())
        else {
            log::debug!("no installed font has {ch:?} (U+{:04X})", ch as u32);
            return false;
        };
        log::debug!("drawing {ch:?} (U+{:04X}) in {family}", ch as u32);
        self.activate_family(&family, font_system);
        true
    }
}

/// The catalog face filed for face `index` of the file at `path`.
fn face_at<'a>(catalog: &'a Database, path: &Path, index: u32) -> Option<&'a FaceInfo> {
    catalog.faces().find(|face| {
        face.index == index && matches!(&face.source, Source::File(file) if file == path)
    })
}

/// Whether the shaper draws `ch` without a glyph from any font, so no font needs to have it:
/// controls, the spaces harfrust makes up when a font lacks them, and the default ignorable code
/// points it hides, such as joiners and variation selectors. Both lists follow harfrust's.
fn draws_nothing(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch as u32,
            0x00A0
                | 0x2000..=0x200A
                | 0x202F
                | 0x205F
                | 0x3000
                | 0x00AD
                | 0x034F
                | 0x061C
                | 0x17B4..=0x17B5
                | 0x180B..=0x180E
                | 0x200B..=0x200F
                | 0x202A..=0x202E
                | 0x2060..=0x206F
                | 0xFE00..=0xFE0F
                | 0xFEFF
                | 0xFFF0..=0xFFF8
                | 0x1D173..=0x1D17A
                | 0xE0000..=0xE0FFF
        )
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
mod fontconfig {
    use super::*;
    use fontconfig_sys::{self as fc, constants::*};
    use std::{
        ffi::{CStr, OsStr},
        os::unix::ffi::OsStrExt as _,
        ptr,
    };

    /// Calls `pick` with the file and face index of each installed font that has `ch`, in the
    /// order fontconfig prefers them for the user's language and settings, until it returns true.
    pub(super) fn fonts_with(ch: char, mut pick: impl FnMut(&Path, u32) -> bool) {
        // SAFETY: every pointer comes from fontconfig, is checked for null before use and is
        // released once. A null config makes fontconfig use, and load if needed, its current
        // one, which is safe to share between threads.
        unsafe {
            let pattern = fc::FcPatternCreate();
            if pattern.is_null() {
                return;
            }
            let charset = fc::FcCharSetCreate();
            if !charset.is_null() {
                fc::FcCharSetAddChar(charset, ch as u32);
                // the pattern keeps its own reference
                fc::FcPatternAddCharSet(pattern, FC_CHARSET.as_ptr(), charset);
                fc::FcCharSetDestroy(charset);
            }
            fc::FcConfigSubstitute(ptr::null_mut(), pattern, fc::FcMatchPattern);
            fc::FcDefaultSubstitute(pattern);
            let mut result = fc::FcResultNoMatch;
            let set = fc::FcFontSort(ptr::null_mut(), pattern, 0, ptr::null_mut(), &mut result);
            fc::FcPatternDestroy(pattern);
            if set.is_null() {
                return;
            }
            let count = usize::try_from((*set).nfont).unwrap_or(0);
            let fonts = match (*set).fonts.is_null() {
                true => &[][..],
                false => std::slice::from_raw_parts((*set).fonts, count),
            };
            for &font in fonts {
                let mut charset = ptr::null_mut();
                if fc::FcPatternGetCharSet(font, FC_CHARSET.as_ptr(), 0, &mut charset)
                    != fc::FcResultMatch
                    || fc::FcCharSetHasChar(charset, ch as u32) == 0
                {
                    continue;
                }
                let mut file = ptr::null_mut();
                if fc::FcPatternGetString(font, FC_FILE.as_ptr(), 0, &mut file) != fc::FcResultMatch
                    || file.is_null()
                {
                    continue;
                }
                let mut index = 0;
                fc::FcPatternGetInteger(font, FC_INDEX.as_ptr(), 0, &mut index);
                let path = Path::new(OsStr::from_bytes(CStr::from_ptr(file.cast()).to_bytes()));
                // the bits above the face index number a named instance of a variable font
                if pick(path, (index & 0xFFFF) as u32) {
                    break;
                }
            }
            fc::FcFontSetDestroy(set);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
mod fontconfig {
    use super::*;

    /// Other systems have no fontconfig to ask, so nothing is found.
    pub(super) fn fonts_with(_ch: char, _pick: impl FnMut(&Path, u32) -> bool) {}
}
