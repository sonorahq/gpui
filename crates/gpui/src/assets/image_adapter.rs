use crate::{
    DefaultImageDecoder, ImageCacheError, ImageDecodeLimits, ImageDecoder, ImageFormat, ImageFrame,
    RenderImage, size,
};
use anyhow::{Context as _, Result};
use image::codecs::{gif::GifDecoder, webp::WebPDecoder};
use image::{DynamicImage, Frame, Rgba, RgbaImage};
use smallvec::SmallVec;
use std::io::Cursor;
use std::sync::LazyLock;
use std::time::Duration;

impl ImageFrame {
    /// Converts an owned RGBA image to BGRA in place. Use `Duration::ZERO` for window icons.
    pub fn from_rgba(buffer: RgbaImage, delay: Duration) -> Result<Self> {
        let (width, height) = buffer.dimensions();
        let mut pixels = buffer.into_raw_bgra();
        pixels.truncate(width as usize * height as usize * 4);
        Self::from_bgra(width, height, pixels, delay)
    }
}

impl RenderImage {
    /// Create an image from `image` frames whose channels are already in BGRA order.
    pub fn new(data: impl Into<SmallVec<[Frame; 1]>>) -> Self {
        Self::from_frames(data.into().into_iter().map(|frame| {
            let delay = frame.delay().into();
            let buffer = frame.into_buffer();
            let (width, height) = buffer.dimensions();
            let mut pixels = buffer.into_raw();
            pixels.truncate(width as usize * height as usize * 4);
            ImageFrame {
                size: size(width.into(), height.into()),
                pixels,
                delay,
            }
        }))
    }

    /// Get the delay in `image` units.
    #[deprecated(since = "0.4.0", note = "use frame_duration instead")]
    pub fn delay(&self, frame_index: usize) -> image::Delay {
        image::Delay::from_saturating_duration(self.frame_duration(frame_index))
    }
}

impl From<image::ImageError> for ImageCacheError {
    fn from(value: image::ImageError) -> Self {
        Self::from(anyhow::Error::new(value))
    }
}

impl ImageDecoder for DefaultImageDecoder {
    fn extensions(&self) -> &'static [&'static str] {
        static EXTENSIONS: LazyLock<Vec<&str>> = LazyLock::new(|| {
            image::ImageFormat::all()
                .filter(image::ImageFormat::reading_enabled)
                .filter(|format| *format != image::ImageFormat::Tga)
                .flat_map(image::ImageFormat::extensions_str)
                .copied()
                .collect()
        });
        &EXTENSIONS
    }

    fn decode(
        &self,
        bytes: &[u8],
        format: Option<ImageFormat>,
        limits: ImageDecodeLimits,
    ) -> Result<Option<RenderImage>> {
        let format = match format {
            None => {
                let Ok(format) = image::guess_format(bytes) else {
                    return Ok(None);
                };
                format
            }
            Some(ImageFormat::Svg) => return Ok(None),
            Some(ImageFormat::Gif) => image::ImageFormat::Gif,
            Some(ImageFormat::Png) => image::ImageFormat::Png,
            Some(ImageFormat::Jpeg) => image::ImageFormat::Jpeg,
            Some(ImageFormat::Webp) => image::ImageFormat::WebP,
            Some(ImageFormat::Bmp) => image::ImageFormat::Bmp,
            Some(ImageFormat::Tiff) => image::ImageFormat::Tiff,
            Some(ImageFormat::Ico) => image::ImageFormat::Ico,
            Some(ImageFormat::Pnm) => image::ImageFormat::Pnm,
        };
        let ImageDecodeLimits {
            max_image_bytes,
            max_frame_bytes,
        } = limits;
        let image = match format {
            image::ImageFormat::Gif => decode_gif_image(bytes, max_frame_bytes)?,
            image::ImageFormat::WebP => {
                let mut decoder = WebPDecoder::new(Cursor::new(bytes))?;
                if decoder.has_animation() {
                    let _ = decoder.set_background_color(Rgba([0, 0, 0, 0]));
                    decode_animated_frames(decoder, "WebP", max_frame_bytes)?
                } else {
                    decode_static_image(decoder, max_image_bytes)?
                }
            }
            format => {
                let decoder = image::ImageReader::with_format(Cursor::new(bytes), format)
                    .into_decoder()
                    .context("creating image decoder")?;
                decode_static_image(decoder, max_image_bytes)?
            }
        };
        Ok(Some(image))
    }
}

fn rgba_bytes(width: u32, height: u32) -> u64 {
    (u64::from(width) * u64::from(height)).saturating_mul(4)
}

fn check_decoded_size(decoder: &impl image::ImageDecoder, max_decoded_bytes: u64) -> Result<()> {
    // `image` only enforces its own limit in `ImageReader::decode`, which we don't use.
    let (width, height) = decoder.dimensions();
    let required_bytes = decoder.total_bytes().max(rgba_bytes(width, height));
    if required_bytes > max_decoded_bytes {
        anyhow::bail!(
            "image of {width}x{height} pixels needs {required_bytes} bytes to decode, \
             which exceeds the limit of {max_decoded_bytes} bytes"
        );
    }
    Ok(())
}

fn decode_static_image(
    mut decoder: impl image::ImageDecoder,
    max_decoded_bytes: u64,
) -> Result<RenderImage> {
    check_decoded_size(&decoder, max_decoded_bytes)?;
    let orientation = decoder
        .orientation()
        .context("reading decoder's orientation")?;
    let mut image = DynamicImage::from_decoder(decoder).context("decoding image")?;
    image.apply_orientation(orientation);

    let frame = ImageFrame::from_rgba(image.into_rgba8(), Duration::ZERO)?;
    Ok(RenderImage::from_frames([frame]))
}

fn decode_animated_frames<'a>(
    decoder: impl image::AnimationDecoder<'a> + image::ImageDecoder,
    format_name: &str,
    max_frame_bytes: u64,
) -> Result<RenderImage> {
    check_decoded_size(&decoder, max_frame_bytes)?;
    let mut frames = SmallVec::new();

    for frame in decoder.into_frames() {
        match frame {
            Ok(frame) => {
                let delay = frame.delay().into();
                frames.push(ImageFrame::from_rgba(frame.into_buffer(), delay)?);
            }
            // Fail the whole image instead of showing an animation with frames missing.
            Err(image::ImageError::Limits(error)) => {
                anyhow::bail!("{format_name} frame exceeds the limit: {error}");
            }
            Err(err) => {
                log::debug!("Skipping {format_name} frame due to decode error: {err}");
            }
        }
    }

    if frames.is_empty() {
        anyhow::bail!("{format_name} could not be decoded: all frames failed");
    }

    Ok(RenderImage::from_frame_data(frames))
}

fn decode_gif_image(bytes: &[u8], max_frame_bytes: u64) -> Result<RenderImage> {
    use image::ImageDecoder as _;

    let mut decoder = GifDecoder::new(Cursor::new(bytes))?;
    // A GIF frame can be larger than the canvas, and the decoder has no limits by default.
    // It holds the frame and up to two canvases at once.
    let (width, height) = decoder.dimensions();
    let canvas_bytes = rgba_bytes(width, height);
    let decoder_budget = canvas_bytes
        .saturating_mul(2)
        .saturating_add(max_frame_bytes);
    let mut limits = image::Limits::no_limits();
    limits.max_alloc = Some(decoder_budget);
    decoder.set_limits(limits)?;
    decode_animated_frames(decoder, "GIF", max_frame_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_extensions_exclude_undetectable_formats() {
        let extensions = DefaultImageDecoder.extensions();
        assert!(extensions.contains(&"png"));
        assert!(!extensions.contains(&"tga"));
    }

    #[test]
    fn image_errors_preserve_the_cause_in_other() {
        let error = image::load_from_memory(b"not an image").unwrap_err();
        let ImageCacheError::Other(error) = ImageCacheError::from(error) else {
            panic!("expected a decoder-independent cache error");
        };
        assert!(error.is::<image::ImageError>());
    }

    #[test]
    fn legacy_frames_are_already_bgra() {
        let buffer = RgbaImage::from_pixel(1, 1, Rgba([1, 2, 3, 255]));
        let image = RenderImage::new([Frame::new(buffer)]);
        assert_eq!(image.as_bytes(0).unwrap(), [1, 2, 3, 255]);
    }

    #[test]
    fn decoded_frames_swap_red_and_blue_in_place() {
        let buffer = RgbaImage::from_raw(1, 1, vec![1, 2, 3, 255, 4, 5, 6, 255]).unwrap();
        let pixels = buffer.as_ptr();
        let frame = ImageFrame::from_rgba(buffer, Duration::ZERO).unwrap();
        assert_eq!(frame.as_bytes().as_ptr(), pixels);
        assert_eq!(frame.as_bytes(), [3, 2, 1, 255]);
    }
}
