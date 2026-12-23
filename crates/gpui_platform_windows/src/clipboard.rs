use std::{os::windows::ffi::OsStrExt as _, path::Path, sync::LazyLock};

use anyhow::Result;
use itertools::Itertools;
use windows::Win32::{
    Foundation::{HANDLE, HGLOBAL, HWND, POINT},
    System::{
        DataExchange::{
            CloseClipboard, CountClipboardFormats, EmptyClipboard, EnumClipboardFormats,
            GetClipboardData, GetClipboardFormatNameW, GetClipboardOwner, OpenClipboard,
            RegisterClipboardFormatW, SetClipboardData,
        },
        Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock},
        Ole::{CF_DIB, CF_HDROP, CF_UNICODETEXT},
    },
    UI::Shell::{DROPFILES, DragQueryFileW, HDROP},
};
use windows::core::{Owned, PCWSTR};

use gpui::{
    ClipboardEntry, ClipboardImagePreferences, ClipboardItem, ClipboardString, ExternalPaths,
    Image, ImageDecodeLimits, ImageFormat,
};

const DRAGDROP_GET_FILES_COUNT: u32 = 0xFFFFFFFF;

static CLIPBOARD_HASH_FORMAT: LazyLock<u32> =
    LazyLock::new(|| register_clipboard_format(windows::core::w!("GPUI internal text hash")));
static CLIPBOARD_METADATA_FORMAT: LazyLock<u32> =
    LazyLock::new(|| register_clipboard_format(windows::core::w!("GPUI internal metadata")));
static CLIPBOARD_PNG_FORMAT: LazyLock<u32> =
    LazyLock::new(|| register_clipboard_format(windows::core::w!("PNG")));

static CLIPBOARD_GIF_FORMAT: LazyLock<u32> =
    LazyLock::new(|| register_clipboard_format(windows::core::w!("GIF")));
static CLIPBOARD_JPEG_FORMAT: LazyLock<u32> =
    LazyLock::new(|| register_clipboard_format(windows::core::w!("JFIF")));

fn image_format_id(format: &ImageFormat) -> Result<u32> {
    match format.mime_type() {
        "image/png" => Ok(*CLIPBOARD_PNG_FORMAT),
        "image/gif" => Ok(*CLIPBOARD_GIF_FORMAT),
        "image/jpeg" => Ok(*CLIPBOARD_JPEG_FORMAT),
        mime => {
            let name = windows::core::HSTRING::from(mime);
            // SAFETY: `name` owns the null-terminated UTF-16 string for the call.
            let id = unsafe { RegisterClipboardFormatW(PCWSTR(name.as_ptr())) };
            anyhow::ensure!(id != 0, "could not register clipboard format {mime}");
            Ok(id)
        }
    }
}

fn image_format(id: u32) -> Option<ImageFormat> {
    if id == CF_DIB.0 as u32 {
        return Some(ImageFormat::BMP);
    }
    if id < 0xc000 {
        return None;
    }
    if id == *CLIPBOARD_PNG_FORMAT {
        return Some(ImageFormat::PNG);
    }
    if id == *CLIPBOARD_GIF_FORMAT {
        return Some(ImageFormat::GIF);
    }
    if id == *CLIPBOARD_JPEG_FORMAT {
        return Some(ImageFormat::JPEG);
    }
    let mut buffer = [0u16; 256];
    // SAFETY: the binding passes the length of the writable buffer.
    let len = unsafe { GetClipboardFormatNameW(id, &mut buffer) };
    let name = String::from_utf16(&buffer[..len as usize]).ok()?;
    ImageFormat::from_mime_type(&name)
}

fn register_clipboard_format(format: PCWSTR) -> u32 {
    let ret = unsafe { RegisterClipboardFormatW(format) };
    if ret == 0 {
        panic!(
            "Error when registering clipboard format: {}",
            std::io::Error::last_os_error()
        );
    }
    log::debug!(
        "Registered clipboard format {} as {}",
        unsafe { format.display() },
        ret
    );
    ret
}

fn get_clipboard_data(format: u32) -> Option<LockedGlobal> {
    let global = HGLOBAL(unsafe { GetClipboardData(format).ok() }?.0);
    LockedGlobal::lock(global)
}

fn png_fallback(item: &ClipboardItem) -> Option<Vec<u8>> {
    if item.entries().iter().any(
        |entry| matches!(entry, ClipboardEntry::Image(image) if image.format == ImageFormat::PNG),
    ) {
        return None;
    }

    item.entries().iter().find_map(|entry| {
        let ClipboardEntry::Image(image) = entry else {
            return None;
        };
        if image.format == ImageFormat::SVG {
            return None;
        }
        crate::wic::convert_to_png(image.bytes(), ImageDecodeLimits::default())
            .map_err(|error| {
                log::debug!(
                    "No clipboard PNG fallback for {:?}: {error:#}",
                    image.format
                )
            })
            .ok()
    })
}

pub(crate) fn write_to_clipboard(owner: HWND, item: ClipboardItem) {
    let result: Result<()> = (|| {
        let formats = prepare_formats(&item)?;
        if formats.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(!owner.is_invalid(), "missing clipboard owner");
        let Some(_clip) = ClipboardGuard::open(Some(owner)) else {
            return Ok(());
        };
        // SAFETY: The guard keeps the clipboard open for the live platform HWND.
        unsafe { EmptyClipboard()? };
        // SAFETY: This only queries the owner assigned by EmptyClipboard.
        anyhow::ensure!(
            unsafe { GetClipboardOwner()? } == owner,
            "lost clipboard ownership"
        );
        publish_formats(formats, |format, global| {
            // SAFETY: The unlocked allocation belongs to us until the call succeeds.
            unsafe { SetClipboardData(format, Some(HANDLE(global.0)))? };
            Ok(())
        })
    })();

    if let Err(e) = result {
        log::error!("Failed to write to clipboard: {e}");
    }
}

fn publish_formats<T>(
    formats: Vec<(u32, T)>,
    mut set: impl FnMut(u32, &T) -> Result<()>,
) -> Result<()> {
    for (format, data) in formats {
        set(format, &data)?;
        // Only a successful SetClipboardData transfers ownership to Windows.
        std::mem::forget(data);
    }
    Ok(())
}

fn prepare_formats(item: &ClipboardItem) -> Result<Vec<(u32, Owned<HGLOBAL>)>> {
    let mut formats = Vec::new();
    let mut paths = DropFiles::default();
    let mut file_index = None;
    for entry in item.entries() {
        match entry {
            ClipboardEntry::String(string) => prepare_string(string, &mut formats)?,
            ClipboardEntry::Image(image) => {
                formats.push((
                    image_format_id(&image.format)?,
                    global_bytes(image.bytes())?,
                ));
            }
            ClipboardEntry::ExternalPaths(files) => {
                for path in files.paths() {
                    file_index.get_or_insert(formats.len());
                    anyhow::ensure!(path.to_str().is_some(), "invalid UTF-16 clipboard path");
                    if path.is_absolute() {
                        paths.push(path)?;
                    } else {
                        paths.push(&std::path::absolute(path)?)?;
                    }
                }
            }
        }
    }
    if let Some(index) = file_index {
        formats.insert(index, (CF_HDROP.0 as u32, paths.into_global()?));
    }
    if let Some(png) = png_fallback(item) {
        formats.push((*CLIPBOARD_PNG_FORMAT, global_bytes(&png)?));
    }
    Ok(formats)
}

pub(crate) fn read_from_clipboard(
    preferences: Option<&ClipboardImagePreferences>,
) -> Option<ClipboardItem> {
    let _clip = ClipboardGuard::open(None)?;

    let mut entries = Vec::new();
    let mut have_text = false;
    let mut images = Vec::new();
    let mut image_index = 0;
    let mut have_files = false;

    let count = unsafe { CountClipboardFormats() };
    let mut format = 0;
    for _ in 0..count {
        format = unsafe { EnumClipboardFormats(format) };

        if !have_text && format == CF_UNICODETEXT.0 as u32 {
            if let Some(entry) = read_string() {
                entries.push(entry);
                have_text = true;
            }
        } else if !have_files && format == CF_HDROP.0 as u32 {
            if let Some(entry) = read_files() {
                entries.push(entry);
                have_files = true;
            }
        } else if let Some(image) = image_format(format) {
            if images.is_empty() {
                image_index = entries.len();
            }
            images.push((format, image));
        }
    }

    order_images(&mut images, preferences);
    if let Some(entry) = images
        .into_iter()
        .find_map(|(id, format)| read_image(id, format))
    {
        entries.insert(image_index, entry);
    }

    if entries.is_empty() {
        log_unsupported_clipboard_formats();
        return None;
    }
    Some(ClipboardItem { entries })
}

fn order_images(
    images: &mut [(u32, ImageFormat)],
    preferences: Option<&ClipboardImagePreferences>,
) {
    if let Some(preferences) = preferences {
        images.sort_by_key(|(_, format)| preferences.rank(format));
    } else {
        static BUILT_INS: LazyLock<ClipboardImagePreferences> =
            LazyLock::new(ClipboardImagePreferences::default);
        images.sort_by_key(|(_, format)| !BUILT_INS.formats().contains(format));
    }
}

pub(crate) fn with_file_names<F>(hdrop: HDROP, mut f: F)
where
    F: FnMut(String),
{
    let file_count = unsafe { DragQueryFileW(hdrop, DRAGDROP_GET_FILES_COUNT, None) };
    for file_index in 0..file_count {
        let filename_length = unsafe { DragQueryFileW(hdrop, file_index, None) } as usize;
        let mut buffer = vec![0u16; filename_length + 1];
        let ret = unsafe { DragQueryFileW(hdrop, file_index, Some(buffer.as_mut_slice())) };
        if ret == 0 {
            log::error!("unable to read file name of dragged file");
            continue;
        }
        match String::from_utf16(&buffer[0..filename_length]) {
            Ok(file_name) => f(file_name),
            Err(e) => log::error!("dragged file name is not UTF-16: {}", e),
        }
    }
}

/// The CF_HDROP file list used by both the clipboard and OLE drag-and-drop.
#[derive(Default)]
pub(crate) struct DropFiles {
    wide: Vec<u16>,
}

impl DropFiles {
    pub(crate) fn push(&mut self, path: &Path) -> Result<()> {
        let start = self.wide.len();
        self.wide.extend(path.as_os_str().encode_wide());
        if self.wide[start..].contains(&0) {
            self.wide.truncate(start);
            anyhow::bail!("file path contains a nul character");
        }
        self.wide.push(0);
        Ok(())
    }

    pub(crate) fn into_global(self) -> Result<Owned<HGLOBAL>> {
        let Self { mut wide } = self;
        anyhow::ensure!(!wide.is_empty(), "empty file list");
        wide.push(0);

        let header_size = std::mem::size_of::<DROPFILES>();
        // SAFETY: The allocation holds the DROPFILES header followed by `wide`. GlobalLock
        // returns aligned memory and the header size keeps the path list u16-aligned.
        unsafe {
            let global = Owned::new(GlobalAlloc(
                GMEM_MOVEABLE,
                header_size + std::mem::size_of_val(wide.as_slice()),
            )?);
            let ptr = GlobalLock(*global);
            anyhow::ensure!(!ptr.is_null(), "GlobalLock returned null");
            ptr.cast::<DROPFILES>().write(DROPFILES {
                pFiles: header_size as u32,
                pt: POINT::default(),
                fNC: false.into(),
                fWide: true.into(),
            });
            std::ptr::copy_nonoverlapping(
                wide.as_ptr(),
                ptr.cast::<u8>().add(header_size).cast::<u16>(),
                wide.len(),
            );
            GlobalUnlock(*global).ok();
            Ok(global)
        }
    }
}

fn global_bytes<T: Copy>(data: &[T]) -> Result<Owned<HGLOBAL>> {
    // SAFETY: The locked allocation has room for the entire slice and does not overlap it.
    unsafe {
        let global = Owned::new(GlobalAlloc(GMEM_MOVEABLE, std::mem::size_of_val(data))?);
        let ptr = GlobalLock(*global);
        anyhow::ensure!(!ptr.is_null(), "GlobalLock returned null");
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as _, data.len());
        GlobalUnlock(*global).ok();
        Ok(global)
    }
}

fn get_clipboard_string(format: u32) -> Option<String> {
    let locked = get_clipboard_data(format)?;
    let bytes = locked.as_bytes();
    let words_len = bytes.len() / std::mem::size_of::<u16>();
    if words_len == 0 {
        return Some(String::new());
    }
    let slice = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, words_len) };
    let actual_len = slice.iter().position(|&c| c == 0).unwrap_or(words_len);
    Some(String::from_utf16_lossy(&slice[..actual_len]))
}

fn prepare_string(item: &ClipboardString, formats: &mut Vec<(u32, Owned<HGLOBAL>)>) -> Result<()> {
    // CF_UNICODETEXT is null-terminated, so replace embedded NUL characters with spaces.
    let text = item.text.replace('\0', " ").replace("\r\n", "\n");
    // Windows applications expect CRLF line endings in CF_UNICODETEXT.
    let wide: Vec<u16> = text
        .replace('\n', "\r\n")
        .encode_utf16()
        .chain(Some(0))
        .collect_vec();
    formats.push((CF_UNICODETEXT.0 as u32, global_bytes(&wide)?));

    if let Some(metadata) = item.metadata.as_ref() {
        let hash_bytes = ClipboardString::text_hash(&text).to_ne_bytes();
        formats.push((*CLIPBOARD_HASH_FORMAT, global_bytes(&hash_bytes)?));

        let wide: Vec<u16> = metadata.encode_utf16().chain(Some(0)).collect_vec();
        formats.push((*CLIPBOARD_METADATA_FORMAT, global_bytes(&wide)?));
    }
    Ok(())
}

fn read_string() -> Option<ClipboardEntry> {
    // Normalize to LF so that apps the same line endings on every platform.
    let text = get_clipboard_string(CF_UNICODETEXT.0 as u32)?.replace("\r\n", "\n");
    let metadata = read_clipboard_metadata(&text);
    Some(ClipboardEntry::String(ClipboardString { text, metadata }))
}

fn read_clipboard_metadata(text: &str) -> Option<String> {
    let locked = get_clipboard_data(*CLIPBOARD_HASH_FORMAT)?;
    let hash_bytes: [u8; 8] = locked.as_bytes().get(..8)?.try_into().ok()?;
    let hash = u64::from_ne_bytes(hash_bytes);
    if hash != ClipboardString::text_hash(text) {
        return None;
    }
    get_clipboard_string(*CLIPBOARD_METADATA_FORMAT)
}

fn read_image(id: u32, format: ImageFormat) -> Option<ClipboardEntry> {
    let locked = get_clipboard_data(id)?;
    if locked.as_bytes().is_empty() {
        return None;
    }
    let bytes = if id == CF_DIB.0 as u32 {
        convert_dib_to_bmp(locked.as_bytes())?
    } else {
        locked.as_bytes().to_vec()
    };
    Some(ClipboardEntry::Image(Image::from_bytes(format, bytes)))
}

fn read_files() -> Option<ClipboardEntry> {
    // SAFETY: The clipboard stays open while DragQueryFileW borrows the HDROP handle.
    let hdrop = HDROP(unsafe { GetClipboardData(CF_HDROP.0 as u32) }.ok()?.0);
    let mut filenames = Vec::new();
    with_file_names(hdrop, |name| filenames.push(std::path::PathBuf::from(name)));
    Some(ClipboardEntry::ExternalPaths(ExternalPaths(
        filenames.into(),
    )))
}

/// DIB is BMP without the 14-byte BITMAPFILEHEADER. Prepend one.
fn convert_dib_to_bmp(dib: &[u8]) -> Option<Vec<u8>> {
    if dib.len() < 40 {
        return None;
    }

    let header_size = u32::from_le_bytes(dib[0..4].try_into().ok()?);
    let bit_count = u16::from_le_bytes(dib[14..16].try_into().ok()?);
    let compression = u32::from_le_bytes(dib[16..20].try_into().ok()?);

    let color_table_size = if bit_count <= 8 {
        let colors_used = u32::from_le_bytes(dib[32..36].try_into().ok()?);
        (if colors_used == 0 {
            1u32 << bit_count
        } else {
            colors_used
        })
        .checked_mul(4)?
    } else if compression == 3 {
        12 // BI_BITFIELDS
    } else {
        0
    };

    let pixel_offset = 14u32
        .checked_add(header_size)?
        .checked_add(color_table_size)?;
    let file_size = 14u32.checked_add(u32::try_from(dib.len()).ok()?)?;

    let mut bmp = Vec::with_capacity(file_size as usize);
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&file_size.to_le_bytes());
    bmp.extend_from_slice(&[0u8; 4]); // reserved
    bmp.extend_from_slice(&pixel_offset.to_le_bytes());
    bmp.extend_from_slice(dib);
    Some(bmp)
}

fn log_unsupported_clipboard_formats() {
    let count = unsafe { CountClipboardFormats() };
    let mut format = 0;
    for _ in 0..count {
        format = unsafe { EnumClipboardFormats(format) };
        let mut buffer = [0u16; 64];
        unsafe { GetClipboardFormatNameW(format, &mut buffer) };
        let format_name = String::from_utf16_lossy(&buffer);
        log::warn!(
            "Try to paste with unsupported clipboard format: {}, {}.",
            format,
            format_name
        );
    }
}

struct ClipboardGuard;

impl ClipboardGuard {
    fn open(owner: Option<HWND>) -> Option<Self> {
        // SAFETY: Writers supply the live platform HWND; readers need no owner.
        match unsafe { OpenClipboard(owner) } {
            Ok(()) => Some(Self),
            Err(e) => {
                log::error!("Failed to open clipboard: {e}");
                None
            }
        }
    }
}

impl Drop for ClipboardGuard {
    fn drop(&mut self) {
        if let Err(e) = unsafe { CloseClipboard() } {
            log::error!("Failed to close clipboard: {e}");
        }
    }
}

struct LockedGlobal {
    global: HGLOBAL,
    ptr: *const u8,
    size: usize,
}

impl LockedGlobal {
    fn lock(global: HGLOBAL) -> Option<Self> {
        let size = unsafe { GlobalSize(global) };
        let ptr = unsafe { GlobalLock(global) };
        if ptr.is_null() {
            return None;
        }
        Some(Self {
            global,
            ptr: ptr as *const u8,
            size,
        })
    }

    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }
}

impl Drop for LockedGlobal {
    fn drop(&mut self) {
        unsafe { GlobalUnlock(self.global).ok() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::ComApartment;
    use windows::Win32::System::Com::COINIT_APARTMENTTHREADED;

    fn files(paths: &[&str]) -> ClipboardEntry {
        ClipboardEntry::ExternalPaths(ExternalPaths(
            paths.iter().copied().map(Into::into).collect(),
        ))
    }

    #[test]
    fn clipboard_prepares_one_file_list_alongside_text_and_images() {
        let mut item = ClipboardItem::new_string_with_json_metadata("copy".into(), vec![5]);
        item.entries.extend([
            files(&[r"C:\Temp\雪.txt"]),
            Image::from_bytes(ImageFormat::PNG, vec![1, 2, 3]).into(),
            files(&[r"C:\Temp\🦀 folder"]),
        ]);
        let formats = prepare_formats(&item).unwrap();
        assert_eq!(
            formats.iter().map(|(id, _)| *id).collect_vec(),
            [
                CF_UNICODETEXT.0 as u32,
                *CLIPBOARD_HASH_FORMAT,
                *CLIPBOARD_METADATA_FORMAT,
                CF_HDROP.0 as u32,
                *CLIPBOARD_PNG_FORMAT,
            ]
        );
        let mut names = Vec::new();
        with_file_names(HDROP(formats[3].1.0), |name| names.push(name));
        assert_eq!(names, [r"C:\Temp\雪.txt", r"C:\Temp\🦀 folder"]);
    }

    #[test]
    fn clipboard_rejects_the_entire_item_if_any_path_is_invalid() {
        use std::{ffi::OsString, os::windows::ffi::OsStringExt as _, path::PathBuf};

        for invalid in [
            PathBuf::new(),
            PathBuf::from("C:\\bad\0name"),
            PathBuf::from(OsString::from_wide(&[0xd800])),
        ] {
            let mut item = ClipboardItem::new_string("copy".into());
            item.entries.extend([
                files(&[r"C:\Temp\valid.txt"]),
                ClipboardEntry::ExternalPaths(ExternalPaths([invalid].into_iter().collect())),
            ]);
            assert!(prepare_formats(&item).is_err());
        }
    }

    #[test]
    fn clipboard_omits_empty_file_lists_without_losing_other_formats() {
        let mut item = ClipboardItem {
            entries: vec![files(&[])],
        };
        assert!(prepare_formats(&item).unwrap().is_empty());
        item.entries
            .extend(ClipboardItem::new_string("copy".into()).entries);
        let formats = prepare_formats(&item).unwrap();
        assert_eq!(formats.len(), 1);
        assert_eq!(formats[0].0, CF_UNICODETEXT.0 as u32);
    }

    #[test]
    fn clipboard_resolves_relative_paths_for_the_receiving_process() {
        let item = ClipboardItem {
            entries: vec![files(&["relative.txt"])],
        };
        let formats = prepare_formats(&item).unwrap();
        let mut names = Vec::new();
        with_file_names(HDROP(formats[0].1.0), |name| {
            names.push(std::path::PathBuf::from(name))
        });
        assert_eq!(names, [std::path::absolute("relative.txt").unwrap()]);
    }

    #[test]
    fn clipboard_releases_failed_and_pending_formats_only() {
        use std::cell::Cell;

        struct Allocation<'a>(&'a Cell<bool>);
        impl Drop for Allocation<'_> {
            fn drop(&mut self) {
                self.0.set(true);
            }
        }

        let freed = [const { Cell::new(false) }; 3];
        let formats = vec![
            (CF_UNICODETEXT.0 as u32, Allocation(&freed[0])),
            (CF_HDROP.0 as u32, Allocation(&freed[1])),
            (*CLIPBOARD_PNG_FORMAT, Allocation(&freed[2])),
        ];
        let mut attempted = Vec::new();
        let result = publish_formats(formats, |format, _| {
            attempted.push(format);
            anyhow::ensure!(format != CF_HDROP.0 as u32, "simulated failure");
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(attempted, [CF_UNICODETEXT.0 as u32, CF_HDROP.0 as u32]);
        assert_eq!(freed.map(Cell::into_inner), [false, true, true]);
    }

    #[test]
    #[ignore = "writes to the disposable GitHub-hosted desktop clipboard"]
    fn isolated_clipboard_round_trips() {
        assert_eq!(
            std::env::var("GPUI_TEST_RUNNER").as_deref(),
            Ok("github-hosted")
        );
        assert_eq!(std::env::var("GITHUB_ACTIONS").as_deref(), Ok("true"));
        let _desktop = crate::WindowsPlatform::lock_desktop_for_test();
        use gpui::Platform as _;
        let platform = crate::WindowsPlatform::new(true).unwrap();
        let write_to_clipboard =
            |item| platform.write_clipboard(gpui::ClipboardKind::Standard, item);
        for (text, native, expected) in [
            ("before\0after", "before after", "before after"),
            ("a\nb\nc", "a\r\nb\r\nc", "a\nb\nc"),
            ("a\r\nb\nc\rd", "a\r\nb\r\nc\rd", "a\nb\nc\rd"),
        ] {
            let item =
                |value: &str| ClipboardItem::new_string_with_json_metadata(value.into(), vec![5]);
            write_to_clipboard(item(text));
            assert_eq!(
                {
                    let _clip = ClipboardGuard::open(None).unwrap();
                    get_clipboard_string(CF_UNICODETEXT.0 as u32)
                }
                .as_deref(),
                Some(native)
            );
            assert_eq!(read_from_clipboard(None), Some(item(expected)));
        }
        let text = "héllo\n世界 🦀";
        for item in [
            ClipboardItem::new_string_with_json_metadata(text.into(), vec![3, 4]),
            // Same text, so a stale metadata hash would still match.
            ClipboardItem::new_string(text.into()),
            ClipboardItem::new_string(String::new()),
            ClipboardItem::new_string("replacement".into()),
        ] {
            write_to_clipboard(item.clone());
            assert_eq!(read_from_clipboard(None), Some(item));
        }
        let image = Image::from_bytes(
            ImageFormat::PNG,
            include_bytes!("../../gpui/examples/image/app-icon.png").to_vec(),
        );
        write_to_clipboard(ClipboardItem::new_string("before".into()));
        write_to_clipboard(ClipboardItem::new_image(&image));
        let result = read_from_clipboard(None).expect("missing clipboard image");
        let [gpui::ClipboardEntry::Image(actual)] = result.entries() else {
            panic!("expected only an image");
        };
        assert_eq!(actual.format, image.format);
        // Win32 global allocations can contain padding after the payload.
        assert!(actual.bytes().starts_with(image.bytes()));
        let paths = files(&[r"C:\Temp\雪.txt", r"C:\Temp\🦀 folder"]);
        let files_only = ClipboardItem {
            entries: vec![paths.clone()],
        };
        write_to_clipboard(files_only.clone());
        assert_eq!(read_from_clipboard(None), Some(files_only.clone()));
        let mut invalid = ClipboardItem::new_string("do not publish".into());
        invalid.entries.push(files(&[r"C:\valid", "C:\\bad\0path"]));
        write_to_clipboard(invalid);
        assert_eq!(read_from_clipboard(None), Some(files_only));
        let mut mixed = ClipboardItem::new_string_with_json_metadata(text.into(), vec![5]);
        mixed.entries.extend([paths, image.clone().into()]);
        write_to_clipboard(mixed.clone());
        let result = read_from_clipboard(None).unwrap();
        assert_eq!(result.entries()[..2], mixed.entries()[..2]);
        let [ClipboardEntry::Image(actual)] = &result.entries()[2..] else {
            panic!("missing image alongside files");
        };
        assert_eq!(actual.format, image.format);
        assert!(actual.bytes().starts_with(image.bytes()));
        let after = ClipboardItem::new_string("after".into());
        write_to_clipboard(after.clone());
        assert_eq!(read_from_clipboard(None), Some(after));
    }

    const GIF: &[u8] = b"GIF89a\x02\0\x02\0\x80\0\0\xff\0\0\0\0\0\
        \x2c\x01\0\x01\0\x01\0\x01\0\0\x02\x02\x44\x01\0\x3b";

    #[test]
    fn clipboard_png_checks_the_logical_canvas_before_encoding() {
        let _com = ComApartment::new(COINIT_APARTMENTTHREADED).unwrap();
        let mut limits = ImageDecodeLimits {
            max_frame_bytes: 16,
            ..ImageDecodeLimits::default()
        };
        crate::wic::convert_to_png(GIF, limits).unwrap();
        limits.max_frame_bytes = 15;
        let error = crate::wic::convert_to_png(GIF, limits).unwrap_err();
        assert!(error.to_string().contains("canvas exceeds"), "{error}");
    }

    #[test]
    fn rejects_overflowing_dib_pixel_offsets() {
        let mut dib = [0u8; 40];
        dib[0..4].copy_from_slice(&40u32.to_le_bytes());
        dib[14..16].copy_from_slice(&8u16.to_le_bytes());
        dib[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(convert_dib_to_bmp(&dib).is_none());

        dib[32..36].copy_from_slice(&1u32.to_le_bytes());
        dib[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(convert_dib_to_bmp(&dib).is_none());
    }

    #[test]
    fn clipboard_png_uses_the_bytes_and_skips_failed_conversions() {
        let _com = ComApartment::new(COINIT_APARTMENTTHREADED).unwrap();
        let bad = Image::from_bytes(ImageFormat::JPEG, b"not an image".to_vec());
        let mut item = ClipboardItem::from(bad.clone());
        assert!(png_fallback(&item).is_none());
        let mut dib = [0u8; 44];
        dib[0..4].copy_from_slice(&40u32.to_le_bytes());
        dib[4..8].copy_from_slice(&1u32.to_le_bytes());
        dib[8..12].copy_from_slice(&1u32.to_le_bytes());
        dib[12..14].copy_from_slice(&1u16.to_le_bytes());
        dib[14..16].copy_from_slice(&24u16.to_le_bytes());
        dib[40..43].copy_from_slice(&[30, 20, 10]);
        let image = Image::from_bytes(
            ImageFormat::from_mime_type("image/x-custom-bitmap").unwrap(),
            convert_dib_to_bmp(&dib).unwrap(),
        );
        item.entries.push(image.into());
        let png = png_fallback(&item).unwrap();
        let pixels = image::load_from_memory_with_format(&png, image::ImageFormat::Png)
            .unwrap()
            .into_rgba8();
        assert_eq!(pixels.as_raw(), &[10, 20, 30, 255]);
        assert_eq!(item.entries[0], ClipboardEntry::Image(bad));
    }

    #[test]
    fn clipboard_png_preserves_gif_canvas_and_offset() {
        let _com = ComApartment::new(COINIT_APARTMENTTHREADED).unwrap();
        let item = ClipboardItem::from(Image::from_bytes(ImageFormat::GIF, GIF.to_vec()));
        let png = png_fallback(&item).expect("expected a PNG representation");
        let pixels = image::load_from_memory_with_format(&png, image::ImageFormat::Png)
            .unwrap()
            .into_rgba8();
        assert_eq!(pixels.dimensions(), (2, 2));
        assert_eq!(pixels.get_pixel(0, 0).0, [0, 0, 0, 0]);
        assert_eq!(pixels.get_pixel(1, 1).0, [255, 0, 0, 255]);
    }

    #[test]
    fn clipboard_png_never_replaces_an_explicit_png() {
        let _com = ComApartment::new(COINIT_APARTMENTTHREADED).unwrap();
        let item = ClipboardItem {
            entries: vec![
                Image::from_bytes(ImageFormat::PNG, vec![1, 2, 3]).into(),
                Image::from_bytes(ImageFormat::GIF, GIF.to_vec()).into(),
            ],
        };
        assert!(png_fallback(&item).is_none());
    }

    #[test]
    fn custom_images_yield_to_native_order_unless_preferred() {
        let jxl = ImageFormat::from_mime_type("image/jxl").unwrap();
        let mut images = [
            (1, jxl.clone()),
            (2, ImageFormat::JPEG),
            (3, ImageFormat::PNG),
        ];
        order_images(&mut images, None);
        assert_eq!(images.each_ref().map(|(id, _)| *id), [2, 3, 1]);
        let preferences = ClipboardImagePreferences::new(&[jxl]);
        order_images(&mut images, Some(&preferences));
        assert_eq!(images[0].0, 1);
    }

    #[test]
    fn image_format_registration_round_trips_native_and_custom_types() {
        let custom = ImageFormat::from_mime_type("image/x-gpui-test").unwrap();
        for format in [
            ImageFormat::PNG,
            ImageFormat::JPEG,
            ImageFormat::GIF,
            custom,
        ] {
            let id = image_format_id(&format).unwrap();
            assert_eq!(image_format(id), Some(format));
        }
        assert_eq!(image_format(CF_DIB.0 as u32), Some(ImageFormat::BMP));
        assert_eq!(image_format(*CLIPBOARD_METADATA_FORMAT), None);
    }
}
