//! Core image-processing logic: finding the individual photos in a flatbed scan,
//! straightening them, and cropping them out.
//!
//! The approach:
//!
//! 1. Downscale the scan to a working resolution (≈1200 px on the long side) by
//!    box-averaging. This is fast and also suppresses scanner noise and dust.
//! 2. Estimate the colour of the (white) scanner background from the histogram.
//! 3. Classify every pixel as "background" or "photo" by its colour distance
//!    from the background, then clean the mask up (morphological closing and
//!    hole filling, so photos with large bright areas still become solid blobs).
//! 4. Find connected components; for each component compute its convex hull
//!    and the minimum-area bounding rectangle (rotating calipers). That
//!    rectangle gives the photo's position, size and skew angle.
//! 5. Reject blobs that are too small, too thin or not rectangular (dust, hair,
//!    lid shadows along the edge of the scan, ...).
//! 6. For each photo, resample the *full-resolution* scan inside the rotated
//!    rectangle (bilinear interpolation) to obtain a straightened image, then
//!    trim any thin slivers of background left at the edges.

use std::path::Path;

use image::{DynamicImage, ImageBuffer, ImageReader, Primitive, Rgb};
use num_traits::NumCast;
use rayon::prelude::*;

/// Long-side length (in pixels) of the downscaled image used for detection.
const WORKING_SIZE: u32 = 1200;

/// Brightness steps this fraction of the colour tolerance are treated as
/// photo edges.
const EDGE_TOLERANCE_RATIO: f32 = 0.35;

/// User-tunable detection settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// How far (0–255 scale, per colour channel) a pixel must differ from the
    /// scanner background to be treated as part of a photo. Lower values
    /// detect faint/light photo edges better but are more sensitive to noise.
    pub tolerance: f32,
    /// Smallest photo to keep, as a percentage of the total scan area.
    pub min_area_percent: f32,
    /// Extra amount cut off every edge of each photo, as a percentage of the
    /// photo's width/height. Removes edge shadows and slightly rough borders.
    pub edge_trim_percent: f32,
    /// Look inside each detected photo for several photos that were placed
    /// so close together that they were detected as one, and split them.
    pub auto_split: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            tolerance: 28.0,
            min_area_percent: 0.5,
            edge_trim_percent: 0.4,
            auto_split: true,
        }
    }
}

/// A loaded scan, normalised to either 8-bit or 16-bit RGB so the rest of the
/// code only has to deal with two pixel formats. 16-bit scans keep their full
/// bit depth all the way to the output files (when the output format allows).
pub struct Source {
    image: DynamicImage,
}

impl Source {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut reader = ImageReader::open(path)
            .map_err(|e| format!("Could not open {}: {e}", path.display()))?
            .with_guessed_format()
            .map_err(|e| format!("Could not read {}: {e}", path.display()))?;
        // Flatbed scans can be very large; don't let the default allocation
        // limits reject them.
        reader.no_limits();
        let image = reader
            .decode()
            .map_err(|e| format!("Could not decode {}: {e}", path.display()))?;
        Ok(Self::from_dynamic(image))
    }

    pub fn from_dynamic(image: DynamicImage) -> Self {
        let image = match image {
            DynamicImage::ImageRgb8(_) | DynamicImage::ImageRgb16(_) => image,
            DynamicImage::ImageRgba16(_)
            | DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_) => DynamicImage::ImageRgb16(image.to_rgb16()),
            other => DynamicImage::ImageRgb8(other.to_rgb8()),
        };
        Self { image }
    }

    pub fn width(&self) -> u32 {
        self.image.width()
    }

    pub fn height(&self) -> u32 {
        self.image.height()
    }

    pub fn image(&self) -> &DynamicImage {
        &self.image
    }
}

/// A detected photo: a (possibly rotated) rectangle in full-resolution scan
/// coordinates.
#[derive(Clone, Debug)]
pub struct Region {
    /// Centre of the rectangle, in scan pixels.
    pub center: (f64, f64),
    /// Extent along the rectangle's "horizontal" axis (the one closest to the
    /// scan's x axis).
    pub width: f64,
    /// Extent along the rectangle's "vertical" axis.
    pub height: f64,
    /// Rotation of the rectangle's horizontal axis relative to the scan's x
    /// axis, in radians, within (-45°, 45°]. Positive means clockwise on
    /// screen (image y axis points down).
    pub angle: f64,
    /// Uncertainty of the edges (in scan pixels) caused by detecting at a
    /// reduced resolution. Extraction samples this much extra around the
    /// rectangle and then trims back to the real photo edge.
    pub slack: f64,
}

impl Region {
    /// Unit vectors of the rectangle's horizontal and vertical axes.
    fn axes(&self) -> ((f64, f64), (f64, f64)) {
        let (s, c) = self.angle.sin_cos();
        ((c, s), (-s, c))
    }

    /// The four corners (top-left, top-right, bottom-right, bottom-left).
    pub fn corners(&self) -> [(f64, f64); 4] {
        let (u, v) = self.axes();
        let (hw, hh) = (self.width / 2.0, self.height / 2.0);
        let (cx, cy) = self.center;
        let pt = |a: f64, b: f64| (cx + a * u.0 + b * v.0, cy + a * u.1 + b * v.1);
        [pt(-hw, -hh), pt(hw, -hh), pt(hw, hh), pt(-hw, hh)]
    }

    /// Axis-aligned bounding box: (min_x, min_y, max_x, max_y).
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        let c = self.corners();
        let xs = c.iter().map(|p| p.0);
        let ys = c.iter().map(|p| p.1);
        (
            xs.clone().fold(f64::INFINITY, f64::min),
            ys.clone().fold(f64::INFINITY, f64::min),
            xs.fold(f64::NEG_INFINITY, f64::max),
            ys.fold(f64::NEG_INFINITY, f64::max),
        )
    }

    /// Skew angle in degrees (for display).
    pub fn angle_degrees(&self) -> f64 {
        self.angle.to_degrees()
    }
}

/// Result of running detection on a scan.
pub struct Detection {
    /// Photos, sorted in reading order (top-to-bottom, then left-to-right).
    pub regions: Vec<Region>,
    /// Estimated scanner background colour (0–255 per channel).
    pub background: [f32; 3],
    /// What follow-up searches inside individual photos need to know about
    /// the scan (see [`split_region`]).
    pub context: SearchContext,
}

/// Properties of the whole scan, measured once, that searches inside a
/// single photo's area reuse (that area alone has too little background to
/// measure them reliably).
#[derive(Clone, Copy, Debug)]
pub struct SearchContext {
    background: [f32; 3],
    /// Typical edge strength of plain background at `noise_factor`.
    noise: f32,
    noise_factor: u32,
    min_area: f64,
    min_side: f64,
}

impl SearchContext {
    /// Box-averaging f×f pixels reduces noise roughly in proportion to 1/f,
    /// so estimate the background noise at another downscale factor.
    fn noise_at(&self, factor: u32) -> f32 {
        self.noise * self.noise_factor as f32 / factor as f32
    }
}

/// Parameters for one pass of blob finding.
struct Params {
    tolerance: f32,
    /// Target long-side length of the downscaled working image.
    working_size: u32,
    /// Never downscale by less than this (averaging suppresses noise).
    min_factor: u32,
    /// Radius of the morphological closing that bridges gaps in outlines.
    close_radius: usize,
    min_area: f64,
    min_side: f64,
    /// Use this background colour instead of estimating it.
    background: Option<[f32; 3]>,
    /// Lower bound for the background edge noise (from the whole scan).
    noise_floor: Option<SearchContext>,
}

/// A blob that looks like a photo, with measures of how photo-like it is.
struct Candidate {
    region: Region,
    /// Convex hull area / bounding rectangle area (1.0 = perfect rectangle).
    rectangularity: f64,
    /// Blob pixel area / convex hull area (1.0 = no dents or holes).
    solidity: f64,
}

struct Found {
    candidates: Vec<Candidate>,
    background: [f32; 3],
    noise: f32,
    factor: u32,
}

/// Find all photos on the scan.
pub fn detect(source: &Source, settings: &Settings) -> Detection {
    let (w, h) = (source.width(), source.height());
    let min_area = w as f64 * h as f64 * settings.min_area_percent as f64 / 100.0;
    let min_side = 0.02 * w.min(h) as f64;

    let found = find_candidates(
        source.image(),
        &Params {
            tolerance: settings.tolerance,
            working_size: WORKING_SIZE,
            min_factor: 1,
            close_radius: 2,
            min_area,
            min_side,
            background: None,
            noise_floor: None,
        },
    );
    let context = SearchContext {
        background: found.background,
        noise: found.noise,
        noise_factor: found.factor,
        min_area,
        min_side,
    };

    // Photos placed very close together can be merged into one blob at the
    // coarse working resolution. Look inside every blob again at a finer
    // resolution and split it if it clearly holds several photos.
    let mut regions: Vec<Region> = found
        .candidates
        .into_par_iter()
        .flat_map_iter(|c| {
            settings
                .auto_split
                .then(|| auto_split(source, &c.region, &context, settings))
                .flatten()
                .unwrap_or_else(|| vec![c.region])
        })
        .collect();

    sort_reading_order(&mut regions);
    Detection {
        regions,
        background: found.background,
        context,
    }
}

/// Look for several photos inside one detected photo, for when photos lying
/// close together were detected as one. Searches that area at full detail and,
/// if needed, with progressively higher background tolerance (so that a
/// greyish gap between the photos counts as background).
///
/// Returns the photos found (in reading order), or `None` if the area doesn't
/// split into two or more plausible photos.
pub fn split_region(
    source: &Source,
    region: &Region,
    context: &SearchContext,
    settings: &Settings,
) -> Option<Vec<Region>> {
    // (working size, minimum downscale factor, outline-bridging radius):
    // first a moderately fine pass, then full detail with no bridging at all
    // so even a hairline gap survives.
    for (working_size, min_factor, close_radius) in [(2400, 2, 1), (4000, 1, 0)] {
        for multiplier in [1.0, 1.5, 2.0, 3.0] {
            let tolerance = (settings.tolerance * multiplier).min(120.0);
            let children = search_inside(
                source,
                region,
                context,
                tolerance,
                (working_size, min_factor, close_radius),
            );
            // The user asked for this split, so accept less perfect shapes
            // than the automatic split does.
            if let Some(mut regions) = accept_split(children, region, 0.75, 0.5, 0.5) {
                sort_reading_order(&mut regions);
                return Some(regions);
            }
        }
    }
    None
}

/// The automatic split only accepts very clean results, so that a single
/// photo with a bright band across it isn't cut in two.
fn auto_split(
    source: &Source,
    region: &Region,
    context: &SearchContext,
    settings: &Settings,
) -> Option<Vec<Region>> {
    let children = search_inside(source, region, context, settings.tolerance, (2400, 2, 1));
    accept_split(children, region, 0.9, 0.9, 0.75)
}

fn accept_split(
    children: Vec<Candidate>,
    parent: &Region,
    min_rectangularity: f64,
    min_solidity: f64,
    min_coverage: f64,
) -> Option<Vec<Region>> {
    if children.len() < 2
        || children
            .iter()
            .any(|c| c.rectangularity < min_rectangularity || c.solidity < min_solidity)
    {
        return None;
    }
    let covered: f64 = children
        .iter()
        .map(|c| c.region.width * c.region.height)
        .sum();
    if covered < min_coverage * parent.width * parent.height {
        return None;
    }
    Some(children.into_iter().map(|c| c.region).collect())
}

/// Run blob finding on just the area of `region` (everything outside it is
/// painted as background), returning candidates in scan coordinates.
fn search_inside(
    source: &Source,
    region: &Region,
    context: &SearchContext,
    tolerance: f32,
    (working_size, min_factor, close_radius): (u32, u32, usize),
) -> Vec<Candidate> {
    let (w, h) = (source.width(), source.height());
    let pad = 2.0 * region.slack;
    let (x0, y0, x1, y1) = region.bounds();
    let bx0 = (x0 - pad).floor().clamp(0.0, w as f64) as u32;
    let by0 = (y0 - pad).floor().clamp(0.0, h as f64) as u32;
    let bx1 = (x1 + pad).ceil().clamp(0.0, w as f64) as u32;
    let by1 = (y1 + pad).ceil().clamp(0.0, h as f64) as u32;
    if bx1 < bx0 + 8 || by1 < by0 + 8 {
        return Vec::new();
    }
    let (bw, bh) = (bx1 - bx0, by1 - by0);
    let mut sub = source.image().crop_imm(bx0, by0, bw, bh);
    let origin = (bx0 as f64, by0 as f64);
    match &mut sub {
        DynamicImage::ImageRgb8(b) => {
            paint_outside(b, bw, origin, region, pad, &context.background)
        }
        DynamicImage::ImageRgb16(b) => {
            paint_outside(b, bw, origin, region, pad, &context.background)
        }
        _ => unreachable!("Source is always normalised to RGB8/RGB16"),
    }

    let found = find_candidates(
        &sub,
        &Params {
            tolerance,
            working_size,
            min_factor,
            close_radius,
            min_area: context.min_area,
            min_side: context.min_side,
            background: Some(context.background),
            noise_floor: Some(*context),
        },
    );
    found
        .candidates
        .into_iter()
        .map(|mut c| {
            c.region.center.0 += origin.0;
            c.region.center.1 += origin.1;
            c
        })
        .collect()
}

/// Replace every pixel outside the (padded) region with the background colour.
fn paint_outside<T: Primitive + Send + Sync>(
    raw: &mut [T],
    width: u32,
    origin: (f64, f64),
    region: &Region,
    pad: f64,
    background: &[f32; 3],
) {
    let scale = max_value::<T>() / 255.0;
    let bg: [T; 3] =
        background.map(|c| NumCast::from((c * scale).round()).unwrap_or(T::DEFAULT_MAX_VALUE));
    let (u, v) = region.axes();
    let (hw, hh) = (region.width / 2.0 + pad, region.height / 2.0 + pad);
    raw.par_chunks_mut(width as usize * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let py = origin.1 + y as f64 + 0.5 - region.center.1;
            for (x, px) in row.chunks_exact_mut(3).enumerate() {
                let dx = origin.0 + x as f64 + 0.5 - region.center.0;
                let lu = dx * u.0 + py * u.1;
                let lv = dx * v.0 + py * v.1;
                if lu.abs() > hw || lv.abs() > hh {
                    px.copy_from_slice(&bg);
                }
            }
        });
}

/// Classify pixels as photo/background, clean up the mask, and return every
/// blob that looks like a photo.
fn find_candidates(image: &DynamicImage, p: &Params) -> Found {
    let (w, h) = (image.width(), image.height());
    let factor = w.max(h).div_ceil(p.working_size).max(p.min_factor).max(1);

    let small = match image {
        DynamicImage::ImageRgb8(b) => downsample(b.as_raw(), w, h, factor),
        DynamicImage::ImageRgb16(b) => downsample(b.as_raw(), w, h, factor),
        _ => unreachable!("Source is always normalised to RGB8/RGB16"),
    };

    let background = p
        .background
        .unwrap_or_else(|| estimate_background(&small.pixels));
    let tol = p.tolerance;

    let mut mask: Vec<bool> = small
        .pixels
        .iter()
        .map(|px| !is_background(px, &background, tol))
        .collect();
    let (sw, sh) = (small.width, small.height);

    // Photos whose edges are nearly as bright as the scanner background (white
    // borders, bright skies) don't stand out by colour alone, but their
    // outline is still a sharp step in brightness. Add strong edges to the
    // mask so those outlines get closed and filled in below.
    let grad = gradient_magnitude(&small.pixels, sw, sh);
    let mut noise = background_gradient_noise(&small.pixels, &grad, &background, tol);
    if let Some(ctx) = &p.noise_floor {
        noise = noise.max(ctx.noise_at(factor));
    }
    let edge_threshold = (tol * EDGE_TOLERANCE_RATIO).max(noise * 6.0).max(4.0);
    for (m, g) in mask.iter_mut().zip(&grad) {
        if *g > edge_threshold {
            *m = true;
        }
    }

    // Bridge tiny gaps in photo outlines, then make every blob solid.
    if p.close_radius > 0 {
        close(&mut mask, sw, sh, p.close_radius);
    }
    fill_holes(&mut mask, sw, sh);

    let f = factor as f64;
    let mut candidates = Vec::new();
    for comp in connected_components(&mask, sw, sh) {
        // Collect the outer pixel corners of each row's leftmost/rightmost pixel;
        // that's sufficient to compute the convex hull of the whole blob.
        let mut by_row: std::collections::BTreeMap<u32, (u32, u32)> = Default::default();
        for &idx in &comp {
            let (x, y) = (idx % sw as u32, idx / sw as u32);
            let e = by_row.entry(y).or_insert((x, x));
            e.0 = e.0.min(x);
            e.1 = e.1.max(x);
        }
        let mut points = Vec::with_capacity(by_row.len() * 4);
        for (&y, &(x0, x1)) in &by_row {
            let (y0, y1) = (y as f64, y as f64 + 1.0);
            let (x0, x1) = (x0 as f64, x1 as f64 + 1.0);
            points.extend_from_slice(&[(x0, y0), (x0, y1), (x1, y0), (x1, y1)]);
        }
        let hull = convex_hull(points);
        if hull.len() < 3 {
            continue;
        }
        let hull_area = polygon_area(&hull);
        let Some(rect) = min_area_rect(&hull) else {
            continue;
        };
        let rectangularity = hull_area / (rect.width * rect.height);
        let solidity = comp.len() as f64 / hull_area;

        // Scale to full resolution.
        let region = Region {
            center: (rect.center.0 * f, rect.center.1 * f),
            width: rect.width * f,
            height: rect.height * f,
            angle: rect.angle,
            slack: f,
        };
        let (short, long) = if region.width < region.height {
            (region.width, region.height)
        } else {
            (region.height, region.width)
        };
        if region.width * region.height < p.min_area
            || short < p.min_side
            || long / short > 10.0
            || rectangularity < 0.7
            || solidity < 0.2
        {
            continue;
        }
        candidates.push(Candidate {
            region,
            rectangularity,
            solidity,
        });
    }

    Found {
        candidates,
        background,
        noise,
        factor,
    }
}

/// Cut a single photo out of the scan, straighten it and trim its edges.
pub fn extract(
    source: &Source,
    region: &Region,
    background: &[f32; 3],
    settings: &Settings,
) -> DynamicImage {
    match source.image() {
        DynamicImage::ImageRgb8(b) => {
            let (raw, w, h) = extract_raw(
                b.as_raw(),
                b.width(),
                b.height(),
                region,
                background,
                settings,
            );
            DynamicImage::ImageRgb8(ImageBuffer::from_raw(w, h, raw).expect("buffer size"))
        }
        DynamicImage::ImageRgb16(b) => {
            let (raw, w, h) = extract_raw(
                b.as_raw(),
                b.width(),
                b.height(),
                region,
                background,
                settings,
            );
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(w, h, raw).expect("buffer size"),
            )
        }
        _ => unreachable!("Source is always normalised to RGB8/RGB16"),
    }
}

/// Rotate an image by a number of clockwise quarter turns.
pub fn rotate_quarter_turns(img: &DynamicImage, quarter_turns: u8) -> DynamicImage {
    match quarter_turns % 4 {
        1 => img.rotate90(),
        2 => img.rotate180(),
        3 => img.rotate270(),
        _ => img.clone(),
    }
}

/// Choose the output file extension based on the input file's extension.
pub fn output_extension(input: &Path) -> &'static str {
    let ext = input
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "jpg" | "jpeg" => "jpg",
        "tif" | "tiff" => "tif",
        "bmp" => "bmp",
        _ => "png",
    }
}

/// Build the output path for photo number `index` (1-based):
/// `<output_dir>/<input stem>-split<index>.<ext>`.
pub fn output_path(input: &Path, output_dir: &Path, index: usize) -> std::path::PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "scan".to_string());
    output_dir.join(format!("{stem}-split{index}.{}", output_extension(input)))
}

/// Save a photo, choosing encoder settings appropriate for the file type.
pub fn save_image(img: &DynamicImage, path: &Path) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let err = |e: image::ImageError| format!("Could not save {}: {e}", path.display());
    match ext.as_str() {
        "jpg" | "jpeg" => {
            let file = std::fs::File::create(path)
                .map_err(|e| format!("Could not create {}: {e}", path.display()))?;
            let mut writer = std::io::BufWriter::new(file);
            let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, 95);
            DynamicImage::ImageRgb8(img.to_rgb8())
                .write_with_encoder(encoder)
                .map_err(err)
        }
        "bmp" => DynamicImage::ImageRgb8(img.to_rgb8())
            .save(path)
            .map_err(err),
        _ => img.save(path).map_err(err),
    }
}

// ---------------------------------------------------------------------------
// Detection helpers
// ---------------------------------------------------------------------------

struct SmallImage {
    pixels: Vec<[f32; 3]>,
    width: usize,
    height: usize,
}

fn max_value<T: Primitive>() -> f32 {
    T::DEFAULT_MAX_VALUE.to_f32().unwrap_or(255.0)
}

/// Box-average the image down by an integer factor, returning 0–255 floats.
fn downsample<T: Primitive + Sync>(raw: &[T], w: u32, h: u32, factor: u32) -> SmallImage {
    let (w, h, f) = (w as usize, h as usize, factor as usize);
    let (sw, sh) = (w.div_ceil(f), h.div_ceil(f));
    let scale = 255.0 / max_value::<T>();

    let mut pixels = vec![[0f32; 3]; sw * sh];
    pixels
        .par_chunks_mut(sw)
        .enumerate()
        .for_each(|(sy, out_row)| {
            let y0 = sy * f;
            let y1 = (y0 + f).min(h);
            let mut acc = vec![[0f64; 3]; sw];
            for y in y0..y1 {
                let row = &raw[y * w * 3..(y + 1) * w * 3];
                for x in 0..w {
                    let a = &mut acc[x / f];
                    let p = &row[x * 3..x * 3 + 3];
                    a[0] += p[0].to_f64().unwrap_or(0.0);
                    a[1] += p[1].to_f64().unwrap_or(0.0);
                    a[2] += p[2].to_f64().unwrap_or(0.0);
                }
            }
            for (sx, out) in out_row.iter_mut().enumerate() {
                let x0 = sx * f;
                let x1 = (x0 + f).min(w);
                let n = ((x1 - x0) * (y1 - y0)) as f64;
                for c in 0..3 {
                    out[c] = (acc[sx][c] / n) as f32 * scale;
                }
            }
        });
    SmallImage {
        pixels,
        width: sw,
        height: sh,
    }
}

fn luminance(p: &[f32; 3]) -> f32 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

/// The scanner background is the dominant bright colour in the scan.
fn estimate_background(pixels: &[[f32; 3]]) -> [f32; 3] {
    let mut hist = [0usize; 256];
    for p in pixels {
        hist[luminance(p).round().clamp(0.0, 255.0) as usize] += 1;
    }
    // Look for the most common brightness in the upper half of the range;
    // fall back to the overall most common one for unusually dark scans.
    let mode_in = |lo: usize| (lo..256).max_by_key(|&i| hist[i]).filter(|&i| hist[i] > 0);
    let mode = mode_in(128).or_else(|| mode_in(0)).unwrap_or(255) as f32;

    let mut sum = [0f64; 3];
    let mut n = 0usize;
    for p in pixels {
        if (luminance(p) - mode).abs() <= 4.0 {
            for c in 0..3 {
                sum[c] += p[c] as f64;
            }
            n += 1;
        }
    }
    if n == 0 {
        return [255.0; 3];
    }
    [
        (sum[0] / n as f64) as f32,
        (sum[1] / n as f64) as f32,
        (sum[2] / n as f64) as f32,
    ]
}

/// Per-pixel edge strength: the largest central difference over the three
/// colour channels and both directions.
#[allow(clippy::needless_range_loop)]
fn gradient_magnitude(pixels: &[[f32; 3]], w: usize, h: usize) -> Vec<f32> {
    let mut grad = vec![0f32; w * h];
    if w < 3 || h < 3 {
        return grad;
    }
    grad.par_chunks_mut(w)
        .enumerate()
        .skip(1)
        .take(h - 2)
        .for_each(|(y, row)| {
            for x in 1..w - 1 {
                let i = y * w + x;
                let mut g = 0f32;
                for c in 0..3 {
                    let dx = (pixels[i + 1][c] - pixels[i - 1][c]).abs();
                    let dy = (pixels[i + w][c] - pixels[i - w][c]).abs();
                    g = g.max(dx).max(dy);
                }
                row[x] = g;
            }
        });
    grad
}

/// Typical edge strength of plain background (scanner noise, lid texture), so
/// the edge threshold can stay above it.
fn background_gradient_noise(pixels: &[[f32; 3]], grad: &[f32], bg: &[f32; 3], tol: f32) -> f32 {
    let mut values: Vec<f32> = pixels
        .iter()
        .zip(grad)
        .filter(|(p, g)| **g > 0.0 && is_background(p, bg, tol))
        .map(|(_, g)| *g)
        .collect();
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    let (_, median, _) = values.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *median
}

fn is_background(p: &[f32; 3], bg: &[f32; 3], tol: f32) -> bool {
    (p[0] - bg[0]).abs() <= tol && (p[1] - bg[1]).abs() <= tol && (p[2] - bg[2]).abs() <= tol
}

/// Binary dilation (`grow = true`) or erosion with a square kernel of the given
/// radius, done separably with running counts.
fn morph(mask: &[bool], w: usize, h: usize, r: usize, grow: bool) -> Vec<bool> {
    let pass = |src: &[bool], len: usize, count: usize, stride: usize, step: usize| -> Vec<bool> {
        let mut out = vec![false; src.len()];
        for line in 0..count {
            let base = line * stride;
            let at = |i: usize| src[base + i * step];
            let mut window = 0usize; // number of set pixels in window
            let mut lo = 0usize;
            let mut hi = 0usize; // window is [lo, hi)
            for i in 0..len {
                let want_lo = i.saturating_sub(r);
                let want_hi = (i + r + 1).min(len);
                while hi < want_hi {
                    window += at(hi) as usize;
                    hi += 1;
                }
                while lo < want_lo {
                    window -= at(lo) as usize;
                    lo += 1;
                }
                let size = hi - lo;
                out[base + i * step] = if grow { window > 0 } else { window == size };
            }
        }
        out
    };
    let horiz = pass(mask, w, h, w, 1);
    pass(&horiz, h, w, 1, w)
}

fn close(mask: &mut Vec<bool>, w: usize, h: usize, r: usize) {
    let dilated = morph(mask, w, h, r, true);
    *mask = morph(&dilated, w, h, r, false);
}

/// Any background region that is not connected to the edge of the scan is
/// enclosed by a photo, so it belongs to that photo.
fn fill_holes(mask: &mut [bool], w: usize, h: usize) {
    let mut outside = vec![false; w * h];
    let mut stack = Vec::new();
    let seed = |i: usize, stack: &mut Vec<usize>, outside: &mut Vec<bool>| {
        if !mask[i] && !outside[i] {
            outside[i] = true;
            stack.push(i);
        }
    };
    for x in 0..w {
        seed(x, &mut stack, &mut outside);
        seed((h - 1) * w + x, &mut stack, &mut outside);
    }
    for y in 0..h {
        seed(y * w, &mut stack, &mut outside);
        seed(y * w + w - 1, &mut stack, &mut outside);
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        if x > 0 {
            seed(i - 1, &mut stack, &mut outside);
        }
        if x + 1 < w {
            seed(i + 1, &mut stack, &mut outside);
        }
        if y > 0 {
            seed(i - w, &mut stack, &mut outside);
        }
        if y + 1 < h {
            seed(i + w, &mut stack, &mut outside);
        }
    }
    for (m, o) in mask.iter_mut().zip(outside) {
        *m = !o;
    }
}

/// 8-connected components of the mask; each is returned as a list of pixel indices.
fn connected_components(mask: &[bool], w: usize, h: usize) -> Vec<Vec<u32>> {
    let mut seen = vec![false; w * h];
    let mut comps = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !mask[start] || seen[start] {
            continue;
        }
        let mut comp = Vec::new();
        seen[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            comp.push(i as u32);
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            for dy in -1..=1isize {
                for dx in -1..=1isize {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if mask[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        comps.push(comp);
    }
    comps
}

type Pt = (f64, f64);

fn cross(o: Pt, a: Pt, b: Pt) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

/// Andrew's monotone chain convex hull.
fn convex_hull(mut pts: Vec<Pt>) -> Vec<Pt> {
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let mut lower: Vec<Pt> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Pt> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn polygon_area(poly: &[Pt]) -> f64 {
    let n = poly.len();
    let mut s = 0.0;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        s += a.0 * b.1 - b.0 * a.1;
    }
    s.abs() / 2.0
}

struct Rect {
    center: Pt,
    width: f64,
    height: f64,
    angle: f64,
}

/// Minimum-area enclosing rectangle of a convex polygon (rotating calipers:
/// the optimal rectangle has one side collinear with a hull edge).
fn min_area_rect(hull: &[Pt]) -> Option<Rect> {
    let n = hull.len();
    let mut best: Option<(f64, Rect)> = None;
    for i in 0..n {
        let (p, q) = (hull[i], hull[(i + 1) % n]);
        let (ex, ey) = (q.0 - p.0, q.1 - p.1);
        let len = (ex * ex + ey * ey).sqrt();
        if len < 1e-9 {
            continue;
        }
        let u = (ex / len, ey / len);
        let v = (-u.1, u.0);
        let (mut min_u, mut max_u, mut min_v, mut max_v) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for &pt in hull {
            let du = pt.0 * u.0 + pt.1 * u.1;
            let dv = pt.0 * v.0 + pt.1 * v.1;
            min_u = min_u.min(du);
            max_u = max_u.max(du);
            min_v = min_v.min(dv);
            max_v = max_v.max(dv);
        }
        let area = (max_u - min_u) * (max_v - min_v);
        if best.as_ref().is_none_or(|(a, _)| area < *a) {
            let mu = (min_u + max_u) / 2.0;
            let mv = (min_v + max_v) / 2.0;
            best = Some((
                area,
                Rect {
                    center: (mu * u.0 + mv * v.0, mu * u.1 + mv * v.1),
                    width: max_u - min_u,
                    height: max_v - min_v,
                    angle: u.1.atan2(u.0),
                },
            ));
        }
    }
    let mut rect = best?.1;
    // Normalise so the rectangle's "horizontal" axis is the one closest to the
    // scan's x axis, i.e. straighten by the smallest possible rotation.
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
    while rect.angle > FRAC_PI_4 {
        rect.angle -= FRAC_PI_2;
        std::mem::swap(&mut rect.width, &mut rect.height);
    }
    while rect.angle <= -FRAC_PI_4 {
        rect.angle += FRAC_PI_2;
        std::mem::swap(&mut rect.width, &mut rect.height);
    }
    Some(rect)
}

/// Reading order of the regions (top-to-bottom in rows, left-to-right within a
/// row), as indices into `regions`.
pub fn reading_order(regions: &[Region]) -> Vec<usize> {
    let mut by_top: Vec<usize> = (0..regions.len()).collect();
    by_top.sort_by(|&a, &b| regions[a].bounds().1.total_cmp(&regions[b].bounds().1));
    let mut rows: Vec<(f64, f64, Vec<usize>)> = Vec::new(); // (top, bottom, members)
    for i in by_top {
        let (_, top, _, bottom) = regions[i].bounds();
        let cy = regions[i].center.1;
        match rows.last_mut() {
            Some(row) if cy >= row.0 && cy <= row.1 => {
                row.0 = row.0.min(top);
                row.1 = row.1.max(bottom);
                row.2.push(i);
            }
            _ => rows.push((top, bottom, vec![i])),
        }
    }
    rows.into_iter()
        .flat_map(|(_, _, mut members)| {
            members.sort_by(|&a, &b| regions[a].center.0.total_cmp(&regions[b].center.0));
            members
        })
        .collect()
}

/// Sort regions into reading order (see [`reading_order`]).
fn sort_reading_order(regions: &mut Vec<Region>) {
    let order = reading_order(regions);
    let mut taken: Vec<Option<Region>> = regions.drain(..).map(Some).collect();
    regions.extend(order.into_iter().filter_map(|i| taken[i].take()));
}

// ---------------------------------------------------------------------------
// Extraction helpers
// ---------------------------------------------------------------------------

/// Resample the rotated rectangle (plus slack) into an upright image, then
/// trim background slivers and the configured edge margin.
fn extract_raw<T: Primitive + Send + Sync>(
    raw: &[T],
    w: u32,
    h: u32,
    region: &Region,
    background: &[f32; 3],
    settings: &Settings,
) -> (Vec<T>, u32, u32) {
    let maxv = max_value::<T>();
    let scale = maxv / 255.0;
    let bg_native = [
        background[0] * scale,
        background[1] * scale,
        background[2] * scale,
    ];

    let slack = region.slack.ceil();
    let out_w = (region.width + 2.0 * slack).round().max(1.0) as usize;
    let out_h = (region.height + 2.0 * slack).round().max(1.0) as usize;
    let (u, v) = region.axes();
    let (cx, cy) = region.center;
    let (iw, ih) = (w as usize, h as usize);

    let fetch = |x: isize, y: isize, c: usize| -> f32 {
        if x < 0 || y < 0 || x >= iw as isize || y >= ih as isize {
            bg_native[c]
        } else {
            raw[(y as usize * iw + x as usize) * 3 + c]
                .to_f32()
                .unwrap_or(0.0)
        }
    };

    let mut out: Vec<T> = vec![T::DEFAULT_MIN_VALUE; out_w * out_h * 3];
    out.par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(j, row)| {
            let ly = j as f64 + 0.5 - out_h as f64 / 2.0;
            for i in 0..out_w {
                let lx = i as f64 + 0.5 - out_w as f64 / 2.0;
                // Continuous source position, shifted so integer = pixel centre.
                let sx = cx + lx * u.0 + ly * v.0 - 0.5;
                let sy = cy + lx * u.1 + ly * v.1 - 0.5;
                let (x0, y0) = (sx.floor(), sy.floor());
                let (fx, fy) = ((sx - x0) as f32, (sy - y0) as f32);
                let (x0, y0) = (x0 as isize, y0 as isize);
                for c in 0..3 {
                    let top = fetch(x0, y0, c) * (1.0 - fx) + fetch(x0 + 1, y0, c) * fx;
                    let bot = fetch(x0, y0 + 1, c) * (1.0 - fx) + fetch(x0 + 1, y0 + 1, c) * fx;
                    let val = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, maxv);
                    row[i * 3 + c] = NumCast::from(val).unwrap_or(T::DEFAULT_MIN_VALUE);
                }
            }
        });

    // --- Find the real photo edge on each side -------------------------
    // The sampled area includes some slack around the detected rectangle, so
    // each side may still show a strip of scanner background and the soft
    // shadow some photos cast. Average the outer band of each side into a
    // 1-D profile and cut at the sharp step where the photo itself begins
    // (shadows fade in gradually; the paper edge is a sharp step).
    let max_cut_x = ((3.0 * slack + 0.015 * out_w as f64).ceil() as usize).min(out_w / 4);
    let max_cut_y = ((3.0 * slack + 0.015 * out_h as f64).ceil() as usize).min(out_h / 4);
    let min_step = 4.0 * scale;
    let px = |x: usize, y: usize, c: usize| out[(y * out_w + x) * 3 + c].to_f32().unwrap_or(0.0);
    // Average over the middle 80% of each side, away from the corners.
    let (mx0, mx1) = (out_w / 10, out_w - out_w / 10);
    let (my0, my1) = (out_h / 10, out_h - out_h / 10);
    let row_profile = |rows: &mut dyn Iterator<Item = usize>| -> Vec<[f32; 3]> {
        rows.map(|y| {
            let mut acc = [0f32; 3];
            for x in mx0..mx1 {
                for (c, a) in acc.iter_mut().enumerate() {
                    *a += px(x, y, c);
                }
            }
            acc.map(|a| a / (mx1 - mx0).max(1) as f32)
        })
        .collect()
    };
    let col_profile = |cols: &mut dyn Iterator<Item = usize>| -> Vec<[f32; 3]> {
        cols.map(|x| {
            let mut acc = [0f32; 3];
            for y in my0..my1 {
                for (c, a) in acc.iter_mut().enumerate() {
                    *a += px(x, y, c);
                }
            }
            acc.map(|a| a / (my1 - my0).max(1) as f32)
        })
        .collect()
    };
    let t = edge_cut(&row_profile(&mut (0..max_cut_y)), min_step);
    let bcut = edge_cut(
        &row_profile(&mut (0..max_cut_y).map(|k| out_h - 1 - k)),
        min_step,
    );
    let l = edge_cut(&col_profile(&mut (0..max_cut_x)), min_step);
    let rcut = edge_cut(
        &col_profile(&mut (0..max_cut_x).map(|k| out_w - 1 - k)),
        min_step,
    );
    let (mut l, mut r, mut t, mut b) = (l, out_w - rcut, t, out_h - bcut);

    // --- Fixed inset -----------------------------------------------------
    let inset_x = ((r - l) as f64 * settings.edge_trim_percent as f64 / 100.0).round() as usize;
    let inset_y = ((b - t) as f64 * settings.edge_trim_percent as f64 / 100.0).round() as usize;
    if r - l > 2 * inset_x + 1 && b - t > 2 * inset_y + 1 {
        l += inset_x;
        r -= inset_x;
        t += inset_y;
        b -= inset_y;
    }

    let (cw, ch) = (r - l, b - t);
    let mut cropped = Vec::with_capacity(cw * ch * 3);
    for y in t..b {
        cropped.extend_from_slice(&out[(y * out_w + l) * 3..(y * out_w + r) * 3]);
    }
    (cropped, cw as u32, ch as u32)
}

/// Given an edge profile ordered from the outside inwards, return how many
/// entries to cut so that the result starts at the photo's edge: the outermost
/// sharp step that is at least half as strong as the strongest one.
fn edge_cut(profile: &[[f32; 3]], min_step: f32) -> usize {
    let steps: Vec<f32> = profile
        .windows(2)
        .map(|w| {
            (0..3)
                .map(|c| (w[1][c] - w[0][c]).abs())
                .fold(0.0, f32::max)
        })
        .collect();
    let strongest = steps.iter().copied().fold(0.0, f32::max);
    if strongest < min_step {
        return 0;
    }
    steps
        .iter()
        .position(|&s| s >= strongest * 0.5)
        .map_or(0, |k| k + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    /// Draw a filled, rotated rectangle with a simple gradient pattern.
    fn draw_photo(img: &mut RgbImage, cx: f64, cy: f64, w: f64, h: f64, angle_deg: f64) {
        let a = angle_deg.to_radians();
        let (s, c) = a.sin_cos();
        for y in 0..img.height() {
            for x in 0..img.width() {
                let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                let lx = dx * c + dy * s;
                let ly = -dx * s + dy * c;
                if lx.abs() <= w / 2.0 && ly.abs() <= h / 2.0 {
                    let r = (((lx / w) + 0.5) * 200.0) as u8;
                    let g = (((ly / h) + 0.5) * 200.0) as u8;
                    img.put_pixel(x, y, Rgb([r, g, 90]));
                }
            }
        }
    }

    #[test]
    fn finds_and_straightens_rotated_photos() {
        let mut img = RgbImage::from_pixel(1700, 2300, Rgb([250, 250, 248]));
        draw_photo(&mut img, 450.0, 500.0, 600.0, 400.0, 5.0);
        draw_photo(&mut img, 1250.0, 520.0, 500.0, 700.0, -8.0);
        draw_photo(&mut img, 800.0, 1600.0, 900.0, 600.0, 2.0);
        // Some dust.
        for (x, y) in [(100, 2000), (1600, 100), (1000, 1100)] {
            img.put_pixel(x, y, Rgb([0, 0, 0]));
        }
        let source = Source::from_dynamic(DynamicImage::ImageRgb8(img));
        let settings = Settings::default();
        let det = detect(&source, &settings);
        assert_eq!(det.regions.len(), 3);

        // Reading order.
        assert!(det.regions[0].center.0 < det.regions[1].center.0);
        assert!(det.regions[2].center.1 > det.regions[0].center.1);

        let expected = [
            (600.0, 400.0, 5.0),
            (500.0, 700.0, -8.0),
            (900.0, 600.0, 2.0),
        ];
        for (r, (ew, eh, ea)) in det.regions.iter().zip(expected) {
            assert!(
                (r.angle_degrees() - ea).abs() < 0.5,
                "angle {} vs {ea}",
                r.angle_degrees()
            );
            let out = extract(&source, r, &det.background, &settings);
            let (ow, oh) = (out.width() as f64, out.height() as f64);
            assert!((ow - ew).abs() < ew * 0.03, "width {ow} vs {ew}");
            assert!((oh - eh).abs() < eh * 0.03, "height {oh} vs {eh}");
        }
    }

    #[test]
    fn keeps_16_bit_depth() {
        let mut img = RgbImage::from_pixel(800, 600, Rgb([252, 252, 252]));
        draw_photo(&mut img, 400.0, 300.0, 400.0, 300.0, -3.0);
        let img16 = DynamicImage::ImageRgb8(img).to_rgb16();
        let source = Source::from_dynamic(DynamicImage::ImageRgb16(img16));
        let settings = Settings::default();
        let det = detect(&source, &settings);
        assert_eq!(det.regions.len(), 1);
        let out = extract(&source, &det.regions[0], &det.background, &settings);
        assert!(matches!(out, DynamicImage::ImageRgb16(_)));
        assert!((out.width() as f64 - 400.0).abs() < 12.0);
    }

    /// Two photos stacked with only a `gap`-pixel strip of background between them.
    fn stacked_pair(gap: f64) -> Source {
        let mut img = RgbImage::from_pixel(2400, 3200, Rgb([250, 250, 250]));
        let (w, h) = (2000.0, 1400.0);
        let top = 200.0;
        draw_photo(&mut img, 1200.0, top + h / 2.0, w, h, 0.0);
        draw_photo(&mut img, 1200.0, top + h + gap + h / 2.0, w, h, 0.0);
        Source::from_dynamic(DynamicImage::ImageRgb8(img))
    }

    #[test]
    fn automatically_splits_photos_with_a_narrow_gap() {
        let source = stacked_pair(10.0);
        let mut settings = Settings {
            auto_split: false,
            ..Settings::default()
        };
        // At the coarse working resolution the gap disappears...
        assert_eq!(detect(&source, &settings).regions.len(), 1);
        // ...but the automatic second look finds both photos.
        settings.auto_split = true;
        let det = detect(&source, &settings);
        assert_eq!(det.regions.len(), 2);
        for r in &det.regions {
            let out = extract(&source, r, &det.background, &settings);
            assert!(
                (out.width() as f64 - 2000.0).abs() < 40.0,
                "{}",
                out.width()
            );
            assert!(
                (out.height() as f64 - 1400.0).abs() < 30.0,
                "{}",
                out.height()
            );
        }
        assert!(det.regions[0].center.1 < det.regions[1].center.1);
    }

    #[test]
    fn manual_split_handles_hairline_gaps() {
        let source = stacked_pair(4.0);
        let settings = Settings::default();
        let det = detect(&source, &settings);
        assert_eq!(det.regions.len(), 1);
        let parts =
            split_region(&source, &det.regions[0], &det.context, &settings).expect("should split");
        assert_eq!(parts.len(), 2);
        assert!(parts[0].center.1 < parts[1].center.1);
    }

    #[test]
    fn manual_split_leaves_single_photos_alone() {
        let mut img = RgbImage::from_pixel(1600, 1200, Rgb([250, 250, 250]));
        draw_photo(&mut img, 800.0, 600.0, 1000.0, 700.0, 3.0);
        let source = Source::from_dynamic(DynamicImage::ImageRgb8(img));
        let settings = Settings::default();
        let det = detect(&source, &settings);
        assert_eq!(det.regions.len(), 1);
        assert!(split_region(&source, &det.regions[0], &det.context, &settings).is_none());
    }

    #[test]
    fn output_naming() {
        let p = output_path(Path::new("/scans/album 1.JPG"), Path::new("/out"), 3);
        assert_eq!(p, Path::new("/out/album 1-split3.jpg"));
        let p = output_path(Path::new("scan.tiff"), Path::new("o"), 1);
        assert_eq!(p, Path::new("o/scan-split1.tif"));
    }
}
