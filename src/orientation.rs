//! Working out whether a photo is sideways or upside down, from the faces in
//! it.
//!
//! Face detectors are trained on upright faces, so the photo is searched in
//! all four orientations and each face votes for the orientation in which it
//! looks most like a face. Most album photos show people, so this settles most
//! of them. Photos without (detectable) faces are left as they were placed on
//! the scanner: simpler cues such as "the sky is brighter" turned out to rotate
//! too many upright photos the wrong way.
//!
//! Two detectors are used:
//! - YuNet, a small neural network, finds faces that are small, faded, partly
//!   turned away or tilted. It also gives some (lower) scores to sideways and
//!   upside-down faces, which is why faces are compared across orientations
//!   rather than simply counted.
//! - SeetaFace, an older cascade detector, only fires on upright faces. It
//!   catches some faces YuNet misses, so it's asked when YuNet isn't sure.

use std::sync::{Arc, OnceLock};

use image::{DynamicImage, GrayImage, RgbImage, imageops};
use tract_onnx::prelude::*;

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

impl Verdict {
    fn from_turns(turns: usize) -> Self {
        match turns % 4 {
            0 => Verdict::Upright,
            t => Verdict::Rotate(t as u8),
        }
    }
}

/// The winning orientation must have at least this many times the evidence of
/// any other one.
const MARGIN: f64 = 2.0;

/// Work out which way up the photo is.
pub fn detect(img: &DynamicImage) -> Verdict {
    let votes = yunet_votes(img);
    let verdict = decide(&votes, YUNET_CONVINCING);
    if verdict != Verdict::Unknown {
        return verdict;
    }
    // YuNet found no clear faces: ask SeetaFace, unless YuNet's weak evidence
    // points elsewhere.
    match decide(&seeta_scores(img), SEETA_CONVINCING) {
        Verdict::Unknown => Verdict::Unknown,
        verdict => {
            let turns = match verdict {
                Verdict::Rotate(t) => t as usize,
                _ => 0,
            };
            if (0..4).any(|t| t != turns && votes[t] > votes[turns]) {
                Verdict::Unknown
            } else {
                verdict
            }
        }
    }
}

/// Decide from the evidence for each orientation (index = clockwise quarter
/// turns that make the photo upright).
fn decide(evidence: &[f64; 4], convincing: f64) -> Verdict {
    let best = (0..4)
        .max_by(|&a, &b| evidence[a].total_cmp(&evidence[b]))
        .unwrap_or(0);
    let runner_up = (0..4)
        .filter(|&t| t != best)
        .map(|t| evidence[t])
        .fold(0.0, f64::max);
    if evidence[best] < convincing || evidence[best] < MARGIN * runner_up {
        Verdict::Unknown
    } else {
        Verdict::from_turns(best)
    }
}

// ---------------------------------------------------------------------------
// YuNet

/// The YuNet face detection model (OpenCV Zoo, 2023mar, MIT licence; see
/// assets/face_detection_yunet_2023mar.LICENSE).
const YUNET_MODEL: &[u8] = include_bytes!("../assets/face_detection_yunet_2023mar.onnx");
/// Long side (pixels) of the copy of the photo searched for faces. The model
/// was trained at this size: larger sizes find more false faces, not more
/// real ones.
const YUNET_SIZE: u32 = 640;
/// The model's input sides must be a multiple of this.
const YUNET_STRIDE: u32 = 32;
/// Detections scoring below this are ignored.
const YUNET_SCORE_THRESHOLD: f32 = 0.5;
/// Boxes overlapping a better one by more than this (IoU) are duplicates.
const YUNET_NMS_IOU: f32 = 0.3;
/// A face only votes when it scores at least this in its best orientation.
/// Real faces mostly score 0.85–0.95; false detections (patterned fabric,
/// foliage) stayed below 0.82 in testing.
const YUNET_CLEAR_FACE: f32 = 0.82;
/// Total vote needed to trust an orientation. YuNet also recognises sideways
/// and upside-down faces, just less confidently, so a face's vote is how much
/// better it scores in its best orientation than in its next best: from about
/// 0.05 to 0.95 per face.
const YUNET_CONVINCING: f64 = 0.08;

type Model = Arc<TypedRunnableModel>;

fn yunet() -> Option<&'static Model> {
    static MODEL: OnceLock<Option<Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let load = || -> TractResult<Model> {
                let mut model =
                    tract_onnx::onnx().model_for_read(&mut std::io::Cursor::new(YUNET_MODEL))?;
                // The model is declared for 640×640 input but works at any size
                // (multiple of 32); not padding photos to a square saves time.
                // Forget the 640×640 shapes recorded for the intermediate values.
                let inputs: Vec<usize> = model.inputs.iter().map(|o| o.node).collect();
                for node in model.nodes.iter_mut().filter(|n| !inputs.contains(&n.id)) {
                    for output in node.outputs.iter_mut() {
                        output.fact = InferenceFact::default();
                    }
                }
                let (h, w) = (model.sym("h"), model.sym("w"));
                let shape = tvec![1.to_dim(), 3.to_dim(), h.to_dim(), w.to_dim()];
                model.set_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), shape))?;
                model.into_optimized()?.into_runnable()
            };
            load()
                .map_err(|e| eprintln!("Could not load the face detection model: {e}"))
                .ok()
        })
        .as_ref()
}

/// A face found by YuNet, in the coordinates of the unrotated (scaled) photo.
#[derive(Clone, Copy, Debug)]
struct Face {
    cx: f32,
    cy: f32,
    size: f32,
    score: f32,
}

/// Evidence for each orientation from the faces YuNet finds.
fn yunet_votes(img: &DynamicImage) -> [f64; 4] {
    use rayon::prelude::*;
    let small = img
        .resize(YUNET_SIZE, YUNET_SIZE, imageops::FilterType::Triangle)
        .to_rgb8();
    let found: Vec<(usize, Face)> = (0..4)
        .into_par_iter()
        .flat_map_iter(|turns| {
            let faces = yunet_faces(&rotate_rgb(&small, turns));
            let (w, h) = small.dimensions();
            faces.into_iter().map(move |face| {
                let (cx, cy) = unrotate(face.cx, face.cy, turns, w, h);
                (turns, Face { cx, cy, ..face })
            })
        })
        .collect();
    face_votes(found)
}

/// Group the detections of the same face in different orientations, and let
/// each clear face vote for the orientation it scores best in, by its lead
/// over the next best.
fn face_votes(mut found: Vec<(usize, Face)>) -> [f64; 4] {
    found.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    let mut faces: Vec<(Face, [f32; 4])> = Vec::new();
    for (turns, face) in found {
        let same = faces.iter_mut().find(|(f, _)| {
            (f.cx - face.cx).abs() < 0.5 * f.size
                && (f.cy - face.cy).abs() < 0.5 * f.size
                && face.size < 2.0 * f.size
                && face.size > 0.5 * f.size
        });
        match same {
            Some((_, scores)) => scores[turns] = scores[turns].max(face.score),
            None => {
                let mut scores = [0.0; 4];
                scores[turns] = face.score;
                faces.push((face, scores));
            }
        }
    }
    let mut votes = [0.0; 4];
    for (_, scores) in faces {
        let mut order = [0, 1, 2, 3];
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        if scores[order[0]] >= YUNET_CLEAR_FACE {
            votes[order[0]] += f64::from(scores[order[0]] - scores[order[1]]);
        }
    }
    votes
}

/// Position in the photo of a point found in the photo turned `turns`
/// quarter turns clockwise (`w`×`h` is the size of the unturned photo).
fn unrotate(x: f32, y: f32, turns: usize, w: u32, h: u32) -> (f32, f32) {
    let (w, h) = (w as f32, h as f32);
    match turns % 4 {
        1 => (y, h - x),
        2 => (w - x, h - y),
        3 => (w - y, x),
        _ => (x, y),
    }
}

/// Run YuNet on an image.
fn yunet_faces(img: &RgbImage) -> Vec<Face> {
    let Some(model) = yunet() else {
        return Vec::new();
    };
    let pad = |n: u32| n.div_ceil(YUNET_STRIDE).max(1) as usize * YUNET_STRIDE as usize;
    let (w, h) = (pad(img.width()), pad(img.height()));
    // BGR, 0–255, padded with black at the right and bottom.
    let mut input = tract_ndarray::Array4::<f32>::zeros((1, 3, h, w));
    for (x, y, p) in img.enumerate_pixels() {
        let (x, y) = (x as usize, y as usize);
        input[[0, 0, y, x]] = f32::from(p[2]);
        input[[0, 1, y, x]] = f32::from(p[1]);
        input[[0, 2, y, x]] = f32::from(p[0]);
    }
    let decoded = model
        .run(tvec!(Tensor::from(input).into()))
        .and_then(|outputs| decode_yunet(&outputs, w));
    match decoded {
        Ok(faces) => faces,
        Err(e) => {
            eprintln!("Face detection failed: {e}");
            Vec::new()
        }
    }
}

/// Turn YuNet's outputs (cls, obj, bbox and landmarks for strides 8, 16 and
/// 32, in that order) into faces, as OpenCV's FaceDetectorYN does.
fn decode_yunet(outputs: &[TValue], input_width: usize) -> TractResult<Vec<Face>> {
    let mut faces = Vec::new();
    for (i, stride) in [8usize, 16, 32].into_iter().enumerate() {
        let cls = outputs[i].try_as_plain_ram()?.as_slice::<f32>()?;
        let obj = outputs[i + 3].try_as_plain_ram()?.as_slice::<f32>()?;
        let bbox = outputs[i + 6].try_as_plain_ram()?.as_slice::<f32>()?;
        let cols = input_width / stride;
        for (idx, (&c, &o)) in cls.iter().zip(obj).enumerate() {
            let score = (c.clamp(0.0, 1.0) * o.clamp(0.0, 1.0)).sqrt();
            if score < YUNET_SCORE_THRESHOLD {
                continue;
            }
            let (row, col) = ((idx / cols) as f32, (idx % cols) as f32);
            let s = stride as f32;
            let b = &bbox[idx * 4..idx * 4 + 4];
            let w = b[2].exp() * s;
            let h = b[3].exp() * s;
            faces.push(Face {
                cx: (col + b[0]) * s,
                cy: (row + b[1]) * s,
                size: (w + h) / 2.0,
                score,
            });
        }
    }
    Ok(non_maximum_suppression(faces))
}

fn non_maximum_suppression(mut faces: Vec<Face>) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Face> = Vec::new();
    for face in faces {
        if kept.iter().all(|k| iou(k, &face) <= YUNET_NMS_IOU) {
            kept.push(face);
        }
    }
    kept
}

/// Overlap of two (square-ish) face boxes.
fn iou(a: &Face, b: &Face) -> f32 {
    let overlap = |ac: f32, bc: f32| {
        let lo = (ac - a.size / 2.0).max(bc - b.size / 2.0);
        let hi = (ac + a.size / 2.0).min(bc + b.size / 2.0);
        (hi - lo).max(0.0)
    };
    let inter = overlap(a.cx, b.cx) * overlap(a.cy, b.cy);
    inter / (a.size * a.size + b.size * b.size - inter)
}

fn rotate_rgb(img: &RgbImage, quarter_turns: usize) -> RgbImage {
    match quarter_turns % 4 {
        1 => imageops::rotate90(img),
        2 => imageops::rotate180(img),
        3 => imageops::rotate270(img),
        _ => img.clone(),
    }
}

// ---------------------------------------------------------------------------
// SeetaFace

/// The SeetaFace frontal face detection model (BSD-2-Clause; see
/// assets/seeta_fd_frontal_v1.0.LICENSE).
const SEETA_MODEL: &[u8] = include_bytes!("../assets/seeta_fd_frontal_v1.0.bin");
/// Long side (pixels) of the copy of the photo searched for faces. Smaller is
/// faster but misses the small faces in group photos.
const SEETA_SEARCH_SIZE: u32 = 800;
/// Smallest face searched for, in pixels of that copy.
const SEETA_MIN_FACE_SIZE: u32 = 20;
/// Detector score above which a detection counts as a face.
const SEETA_SCORE_THRESHOLD: f64 = 2.0;
/// Total face score needed to trust an orientation (one clear face scores
/// roughly 10–25; spurious detections stay below about 3).
const SEETA_CONVINCING: f64 = 6.0;

fn seeta_model() -> &'static rustface::Model {
    static MODEL: OnceLock<rustface::Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        rustface::read_model(std::io::Cursor::new(SEETA_MODEL)).expect("built-in face model")
    })
}

/// Total SeetaFace score of the faces found with the photo turned 0–3
/// quarter turns clockwise. All four are always searched: upside-down faces
/// can score too, just much lower.
fn seeta_scores(img: &DynamicImage) -> [f64; 4] {
    let gray = img
        .thumbnail(SEETA_SEARCH_SIZE, SEETA_SEARCH_SIZE)
        .to_luma8();
    let mut detector = rustface::create_detector_with_model(seeta_model().clone());
    detector.set_min_face_size(SEETA_MIN_FACE_SIZE);
    detector.set_score_thresh(SEETA_SCORE_THRESHOLD);
    detector.set_pyramid_scale_factor(0.8);
    detector.set_slide_window_step(4, 4);
    let mut scores = [0.0; 4];
    for (turns, score) in scores.iter_mut().enumerate() {
        let rotated = rotate_gray(&gray, turns);
        let data = rustface::ImageData::new(rotated.as_raw(), rotated.width(), rotated.height());
        *score = detector.detect(&data).iter().map(|f| f.score()).sum();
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
        assert_eq!(decide(&[22.0, 0.0, 0.0, 0.0], 6.0), Verdict::Upright);
        assert_eq!(decide(&[0.0, 0.0, 0.0, 21.0], 6.0), Verdict::Rotate(3));
        assert_eq!(decide(&[19.6, 0.0, 2.9, 0.0], 6.0), Verdict::Upright);
        // Nothing convincing.
        assert_eq!(decide(&[0.0, 2.0, 0.0, 0.0], 6.0), Verdict::Unknown);
        assert_eq!(decide(&[0.0; 4], 6.0), Verdict::Unknown);
        // Faces found in two orientations: don't guess.
        assert_eq!(decide(&[10.0, 8.0, 0.0, 0.0], 6.0), Verdict::Unknown);
    }

    #[test]
    fn faces_vote_for_the_orientation_they_score_best_in() {
        let face = |cx, score| Face { cx, cy: 100.0, size: 40.0, score };
        let votes = face_votes(vec![
            // One face, clearest upright but also found upside down.
            (0, face(100.0, 0.95)),
            (2, face(105.0, 0.85)),
            // Another, only found upright.
            (0, face(300.0, 0.8)),
            // A false detection elsewhere, upside down only.
            (2, face(500.0, 0.6)),
        ]);
        let rounded = votes.map(|v| (v * 100.0).round() / 100.0);
        // The unclear face (0.8) and the false detection (0.6) don't vote.
        assert_eq!(rounded, [0.1, 0.0, 0.0, 0.0]);
        assert_eq!(decide(&votes, YUNET_CONVINCING), Verdict::Upright);
    }

    #[test]
    fn unrotates_points() {
        // A 40×20 photo; the point (30, 5) after each number of turns.
        let (w, h) = (40, 20);
        assert_eq!(unrotate(15.0, 30.0, 1, w, h), (30.0, 5.0));
        assert_eq!(unrotate(10.0, 15.0, 2, w, h), (30.0, 5.0));
        assert_eq!(unrotate(5.0, 10.0, 3, w, h), (30.0, 5.0));
    }

    #[test]
    fn turns_a_portrait_upright_from_any_orientation() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/astronaut.jpg");
        let upright = image::open(path).unwrap();
        for placed in 0..4u8 {
            let img = crate::splitter::rotate_quarter_turns(&upright, placed);
            let expected = Verdict::from_turns(usize::from(4 - placed));
            assert_eq!(detect(&img), expected, "placed {placed} quarter turns clockwise");
            // Both detectors agree on their own.
            assert_eq!(decide(&yunet_votes(&img), YUNET_CONVINCING), expected);
            assert_eq!(decide(&seeta_scores(&img), SEETA_CONVINCING), expected);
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
        let mut total_time = std::time::Duration::ZERO;
        for path in files {
            let upright = image::open(&path).unwrap();
            for placed in 0..4u8 {
                let img = crate::splitter::rotate_quarter_turns(&upright, placed);
                let t0 = std::time::Instant::now();
                let verdict = detect(&img);
                let elapsed = t0.elapsed();
                total_time += elapsed;
                let outcome = if verdict == Verdict::Unknown {
                    unknown += 1;
                    "left alone"
                } else if verdict == Verdict::from_turns(usize::from(4 - placed)) {
                    right += 1;
                    "ok"
                } else {
                    wrong += 1;
                    "WRONG"
                };
                let round = |v: [f64; 4]| v.map(|s| (s * 100.0).round() / 100.0);
                println!(
                    "{:32} placed {placed}: {verdict:?} {outcome:10} yunet {:?} {elapsed:?}",
                    path.file_name().unwrap().to_string_lossy(),
                    round(yunet_votes(&img)),
                );
            }
        }
        let n = right + wrong + unknown;
        println!(
            "right {right}, wrong {wrong}, left alone {unknown}, average {:?}",
            total_time / n.max(1)
        );
    }
}
