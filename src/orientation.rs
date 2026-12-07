//! Working out whether a photo is sideways or upside down, from the faces in
//! it.
//!
//! The face detector only finds upright faces, so the photo is searched in all
//! four orientations; the one where faces are found most convincingly is the
//! right one. This is very reliable, and most album photos show people.
//! Photos without (detectable) faces are left as they were placed on the
//! scanner: simpler cues such as "the sky is brighter" turned out to rotate
//! too many upright photos the wrong way.

use std::sync::OnceLock;

use image::{DynamicImage, GrayImage, imageops};

/// The face detection model (SeetaFace frontal face detector, BSD-2-Clause;
/// see assets/seeta_fd_frontal_v1.0.LICENSE).
const FACE_MODEL: &[u8] = include_bytes!("../assets/seeta_fd_frontal_v1.0.bin");

/// Long side (pixels) of the copy of the photo searched for faces. Smaller is
/// faster but misses the small faces in group photos.
const FACE_SEARCH_SIZE: u32 = 800;
/// Smallest face searched for, in pixels of that copy.
const MIN_FACE_SIZE: u32 = 20;
/// Detector score above which a detection counts as a face.
const FACE_SCORE_THRESHOLD: f64 = 2.0;
/// Total face score needed to trust an orientation (one clear face scores
/// roughly 10–25; spurious detections stay below about 3).
const CONVINCING_SCORE: f64 = 6.0;
/// The winning orientation must beat every other one by this factor.
const MARGIN: f64 = 2.0;

/// What the faces in a photo say about its orientation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// Faces are upright as the photo is.
    Upright,
    /// Faces become upright after this many clockwise quarter turns (1–3).
    Rotate(u8),
    /// No convincing faces, or they disagree: leave the photo as it is.
    Unknown,
}

/// Work out which way up the photo is.
pub fn detect(img: &DynamicImage) -> Verdict {
    decide(&face_scores(img))
}

/// Decide from the total face score of each orientation (index = clockwise
/// quarter turns applied to the photo).
pub fn decide(scores: &[f64; 4]) -> Verdict {
    let best = (0..4)
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap_or(0);
    let runner_up = (0..4)
        .filter(|&t| t != best)
        .map(|t| scores[t])
        .fold(0.0, f64::max);
    if scores[best] < CONVINCING_SCORE || scores[best] < MARGIN * runner_up {
        Verdict::Unknown
    } else if best == 0 {
        Verdict::Upright
    } else {
        Verdict::Rotate(best as u8)
    }
}

fn face_model() -> &'static rustface::Model {
    static MODEL: OnceLock<rustface::Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        rustface::read_model(std::io::Cursor::new(FACE_MODEL)).expect("built-in face model")
    })
}

/// Total score of the faces found with the photo turned 0–3 quarter turns
/// clockwise.
pub fn face_scores(img: &DynamicImage) -> [f64; 4] {
    let gray = img.thumbnail(FACE_SEARCH_SIZE, FACE_SEARCH_SIZE).to_luma8();
    let mut detector = rustface::create_detector_with_model(face_model().clone());
    detector.set_min_face_size(MIN_FACE_SIZE);
    detector.set_score_thresh(FACE_SCORE_THRESHOLD);
    detector.set_pyramid_scale_factor(0.8);
    detector.set_slide_window_step(4, 4);
    let mut search = |turns: usize| {
        let rotated = rotate_gray(&gray, turns);
        let data = rustface::ImageData::new(rotated.as_raw(), rotated.width(), rotated.height());
        detector
            .detect(&data)
            .iter()
            .map(|f| f.score())
            .sum::<f64>()
    };

    let mut scores = [0.0; 4];
    scores[0] = search(0);
    // Most photos are placed upright: when they clearly have upright faces,
    // don't spend time on the other orientations.
    if scores[0] >= MARGIN * CONVINCING_SCORE {
        return scores;
    }
    for (turns, score) in scores.iter_mut().enumerate().skip(1) {
        *score = search(turns);
    }
    scores
}

fn rotate_gray(img: &GrayImage, quarter_turns: usize) -> GrayImage {
    match quarter_turns % 4 {
        1 => imageops::rotate90(img),
        2 => imageops::rotate180(img),
        3 => imageops::rotate270(img),
        _ => img.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decisions() {
        assert_eq!(decide(&[22.0, 0.0, 0.0, 0.0]), Verdict::Upright);
        assert_eq!(decide(&[0.0, 0.0, 0.0, 21.0]), Verdict::Rotate(3));
        assert_eq!(decide(&[19.6, 0.0, 2.9, 0.0]), Verdict::Upright);
        // Nothing convincing.
        assert_eq!(decide(&[0.0, 2.0, 0.0, 0.0]), Verdict::Unknown);
        assert_eq!(decide(&[0.0; 4]), Verdict::Unknown);
        // Faces found in two orientations: don't guess.
        assert_eq!(decide(&[10.0, 8.0, 0.0, 0.0]), Verdict::Unknown);
    }

    #[test]
    fn turns_a_portrait_upright_from_any_orientation() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/astronaut.jpg");
        let upright = image::open(path).unwrap();
        for placed in 0..4u8 {
            let img = crate::splitter::rotate_quarter_turns(&upright, placed);
            let expected = match (4 - placed) % 4 {
                0 => Verdict::Upright,
                t => Verdict::Rotate(t),
            };
            assert_eq!(detect(&img), expected, "placed {placed} quarter turns clockwise");
        }
    }

    #[test]
    fn leaves_photos_without_faces_alone() {
        // A smooth gradient: nothing face-like in any orientation.
        let img = image::RgbImage::from_fn(300, 200, |x, y| {
            image::Rgb([(x * 255 / 300) as u8, (y * 255 / 200) as u8, 120])
        });
        assert_eq!(detect(&DynamicImage::ImageRgb8(img)), Verdict::Unknown);
    }

    /// Evaluation harness: `ORIENT_DIR=<folder of upright photos> cargo test
    /// --release orientation_report -- --ignored --nocapture`. Each photo is
    /// tried as if placed on the scanner in all four orientations.
    #[test]
    #[ignore]
    fn orientation_report() {
        let dir = std::env::var("ORIENT_DIR").expect("ORIENT_DIR");
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        files.sort();
        let (mut right, mut wrong, mut unknown) = (0, 0, 0);
        for path in files {
            let upright = image::open(&path).unwrap();
            for placed in 0..4u8 {
                let img = crate::splitter::rotate_quarter_turns(&upright, placed);
                let t0 = std::time::Instant::now();
                let scores = face_scores(&img);
                let elapsed = t0.elapsed();
                let verdict = decide(&scores);
                let want = (4 - placed) % 4;
                let outcome = match verdict {
                    Verdict::Unknown => {
                        unknown += 1;
                        "left alone"
                    }
                    Verdict::Upright if want == 0 => {
                        right += 1;
                        "ok"
                    }
                    Verdict::Rotate(t) if t == want => {
                        right += 1;
                        "ok"
                    }
                    _ => {
                        wrong += 1;
                        "WRONG"
                    }
                };
                println!(
                    "{:22} placed {placed}: {verdict:?} {outcome:10} scores {:?} {elapsed:?}",
                    path.file_name().unwrap().to_string_lossy(),
                    scores.map(|s| (s * 10.0).round() / 10.0),
                );
            }
        }
        println!("right {right}, wrong {wrong}, left alone {unknown}");
    }
}
