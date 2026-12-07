//! Processing a whole folder of scans: finding the scans, and detecting (and
//! optionally saving) the photos on each one. Used by the Batch tab and by
//! the `--batch` command line mode.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;

use image::DynamicImage;
use rayon::prelude::*;

use crate::splitter::{self, Region, Settings, Source};

/// File extensions treated as scans.
pub const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"];

/// Name of the output folder created inside the scans folder by default.
pub const OUTPUT_SUBFOLDER: &str = "splits";

pub fn default_output_dir(folder: &Path) -> PathBuf {
    folder.join(OUTPUT_SUBFOLDER)
}

/// The scans found in a folder.
pub struct ScanList {
    /// Scan files, sorted by name.
    pub scans: Vec<PathBuf>,
    /// Image files skipped because they look like split photos written by
    /// this app (`<name>-split<N>.<ext>`), e.g. when the output folder is the
    /// scans folder itself.
    pub skipped_outputs: usize,
}

/// List the scans directly inside `folder` (subfolders are not searched).
pub fn list_scans(folder: &Path) -> Result<ScanList, String> {
    let entries = std::fs::read_dir(folder)
        .map_err(|e| format!("Could not read folder {}: {e}", folder.display()))?;
    let mut scans = Vec::new();
    let mut skipped_outputs = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || !is_image_file(&path) {
            continue;
        }
        if looks_like_split_output(&path) {
            skipped_outputs += 1;
        } else {
            scans.push(path);
        }
    }
    scans.sort_by_key(|p| {
        p.file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    });
    Ok(ScanList {
        scans,
        skipped_outputs,
    })
}

pub fn is_image_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// True for names like `album-split3.jpg`.
fn looks_like_split_output(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    stem.rsplit_once("-split")
        .is_some_and(|(_, n)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
}

/// For each scan, whether another scan in the list would write output files
/// with the same names (e.g. `album.jpg` and `album.png`).
pub fn name_clashes(scans: &[PathBuf]) -> Vec<bool> {
    let key = |p: &PathBuf| {
        (
            p.file_stem()
                .map(|s| s.to_string_lossy().to_lowercase())
                .unwrap_or_default(),
            splitter::output_extension(p),
        )
    };
    let keys: Vec<_> = scans.iter().map(key).collect();
    keys.iter()
        .map(|k| keys.iter().filter(|other| *other == k).count() > 1)
        .collect()
}

/// What happened to one scan.
pub struct ScanReport {
    /// Size of the full scan in pixels.
    pub scan_size: (u32, u32),
    /// The photos found, in output order.
    pub regions: Vec<Region>,
    /// A small copy of the scan for display.
    pub thumbnail: DynamicImage,
    /// Files written (empty when only previewing).
    pub saved: Vec<PathBuf>,
}

/// Find the photos on a loaded scan and, when `save_to` is given, save them
/// there using the usual `<scan name>-split<N>` names.
pub fn process_scan(
    source: &Source,
    scan_path: &Path,
    settings: &Settings,
    thumbnail_size: u32,
    save_to: Option<&Path>,
) -> Result<ScanReport, String> {
    let detection = splitter::detect(source, settings);
    let thumbnail = source.image().thumbnail(thumbnail_size, thumbnail_size);
    let mut saved = Vec::new();
    if let Some(dir) = save_to
        && !detection.regions.is_empty()
    {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("Could not create folder {}: {e}", dir.display()))?;
        let photos: Vec<DynamicImage> = detection
            .regions
            .par_iter()
            .map(|r| splitter::extract(source, r, &detection.background, settings))
            .collect();
        for (i, photo) in photos.iter().enumerate() {
            let path = splitter::output_path(scan_path, dir, i + 1);
            splitter::save_image(photo, &path)?;
            saved.push(path);
        }
    }
    Ok(ScanReport {
        scan_size: (source.width(), source.height()),
        regions: detection.regions,
        thumbnail,
        saved,
    })
}

/// Load the scans one after another and call `f` with each (in order, with
/// its index in `paths`). Decoding the next scan overlaps with processing the
/// current one, while keeping at most a couple of scans in memory. Stops early
/// once `cancel` is set.
pub fn for_each_scan(
    paths: &[PathBuf],
    cancel: &AtomicBool,
    mut f: impl FnMut(usize, Result<Source, String>),
) {
    let (tx, rx) = sync_channel(1);
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for (i, path) in paths.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if tx.send((i, Source::load(path))).is_err() {
                    break;
                }
            }
        });
        for (i, source) in rx {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            f(i, source);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_split_outputs() {
        assert!(looks_like_split_output(Path::new("album 1-split3.jpg")));
        assert!(looks_like_split_output(Path::new("a-split12.png")));
        assert!(!looks_like_split_output(Path::new("a-split.png")));
        assert!(!looks_like_split_output(Path::new("splits.png")));
        assert!(!looks_like_split_output(Path::new("page 3.jpg")));
    }

    #[test]
    fn finds_name_clashes() {
        let scans: Vec<PathBuf> = ["a.jpg", "A.jpeg", "a.png", "b.jpg"]
            .iter()
            .map(PathBuf::from)
            .collect();
        // a.jpg and A.jpeg both produce "a-splitN.jpg"; a.png produces .png files.
        assert_eq!(name_clashes(&scans), vec![true, true, false, false]);
    }
}
