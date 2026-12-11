use cosmic_text::{
    FontSystem,
    fontdb::{Database, FaceInfo, ID, Source},
};
use gpui_util::collections::FxHashSet;
use std::path::Path;

/// The installed fonts, kept out of cosmic-text's database until a family is asked for by name or
/// fontconfig names it for a character. cosmic-text tries every face in its database for a
/// character no listed font has and keeps each one mapped.
pub(crate) struct SystemFonts {
    pub(crate) catalog: Database,
    activated: FxHashSet<ID>,
    looked_up: FxHashSet<char>,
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
            if let Some(family) = family {
                self.activate_family(&family, font_system);
            }
        }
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
    pub(super) fn fonts_with(_: char, _: impl FnMut(&std::path::Path, u32) -> bool) {}
}
