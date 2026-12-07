//! The graphical user interface.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};

use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, Rect, Sense, Shape, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use image::DynamicImage;

use crate::batch::IMAGE_EXTENSIONS;
use crate::batch_tab::{BatchAction, BatchTab};
use crate::orientation::{self, Verdict};
use crate::splitter::{self, Region, SearchContext, Settings, Source};

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    SingleScan,
    Batch,
}
const THUMB_SIZE: u32 = 320;
const PREVIEW_SIZE: u32 = 2048;
/// How long (seconds) the photo outlines flash after a detection finishes.
const FLASH_SECONDS: f64 = 1.2;

/// Default output folder for a scan: a `<scan name>-split` folder next to it.
pub fn default_output_dir(input: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "scan".into());
    input
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{stem}-split"))
}

/// One photo found on the scan, ready to be saved.
struct Photo {
    /// Identifies the photo while background work on it is in progress.
    id: u64,
    region: Region,
    /// Straightened, cropped full-resolution image.
    image: Arc<DynamicImage>,
    /// Small copy (unrotated) used to rebuild the thumbnail texture.
    thumb: DynamicImage,
    texture: TextureHandle,
    /// Extra clockwise rotation in quarter turns (automatic or by the user).
    quarter_turns: u8,
    /// The user rotated this photo by hand, so auto-rotation leaves it alone.
    turned_by_user: bool,
    orientation: OrientationCheck,
    include: bool,
    /// Highlight this photo in the next outline flash (newly found photos).
    flash: bool,
}

impl Photo {
    fn set_quarter_turns(&mut self, ctx: &egui::Context, quarter_turns: u8) {
        if self.quarter_turns == quarter_turns % 4 {
            return;
        }
        self.quarter_turns = quarter_turns % 4;
        let rotated = splitter::rotate_quarter_turns(&self.thumb, self.quarter_turns);
        self.texture = ctx.load_texture("photo", to_color_image(&rotated), TextureOptions::LINEAR);
    }

    /// The rotation auto-rotation would choose for this photo.
    fn automatic_turns(&self) -> u8 {
        match self.orientation {
            OrientationCheck::Done(Verdict::Rotate(t)) => t,
            _ => 0,
        }
    }
}

/// Progress of the check for sideways/upside-down photos.
#[derive(Clone, Copy, PartialEq)]
enum OrientationCheck {
    NotChecked,
    Checking,
    Done(Verdict),
}

/// Messages sent back from background work.
enum JobResult {
    Loaded {
        path: PathBuf,
        source: Arc<Source>,
        preview: ColorImage,
        detection: DetectionResult,
    },
    Detected(DetectionResult),
    /// Result of trying to split the photo at `index` into several photos.
    Split {
        index: usize,
        parts: Option<Vec<FoundPhoto>>,
    },
    /// Orientation verdicts, by photo id.
    Oriented(Vec<(u64, Verdict)>),
    Saved(Result<(usize, PathBuf), String>),
    Failed(String),
}

/// A detected photo: its region, the full-resolution crop and a thumbnail.
type FoundPhoto = (Region, DynamicImage, DynamicImage);

struct DetectionResult {
    photos: Vec<FoundPhoto>,
    settings: Settings,
    background: [f32; 3],
    context: SearchContext,
}

pub struct PhotoSplitterApp {
    tab: Tab,
    batch: BatchTab,
    input: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    output_dir_chosen_by_user: bool,
    settings: Settings,
    /// Settings that the current photos were detected with.
    detected_with: Option<Settings>,

    source: Option<Arc<Source>>,
    scan_texture: Option<TextureHandle>,
    photos: Vec<Photo>,
    /// Scanner background colour and scan properties from the last detection,
    /// needed to split individual photos later.
    background: [f32; 3],
    search_context: Option<SearchContext>,

    job: Option<Receiver<JobResult>>,
    busy_message: String,
    status: String,
    status_is_error: bool,
    /// Time (egui clock) when the latest detection result arrived; used to
    /// briefly flash the outlines so a re-detection is noticeable.
    flash_start: Option<f64>,
    /// Turn sideways/upside-down photos the right way up automatically.
    auto_rotate: bool,
    next_photo_id: u64,
}

impl PhotoSplitterApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        let mut app = Self {
            tab: Tab::SingleScan,
            batch: BatchTab::default(),
            input: None,
            output_dir: None,
            output_dir_chosen_by_user: false,
            settings: Settings::default(),
            detected_with: None,
            source: None,
            scan_texture: None,
            photos: Vec::new(),
            background: [255.0; 3],
            search_context: None,
            job: None,
            busy_message: String::new(),
            status: "Choose a scanned image to get started (or drop one onto this window).".into(),
            status_is_error: false,
            flash_start: None,
            auto_rotate: true,
            next_photo_id: 0,
        };
        if let Some(path) = initial_path {
            if path.is_dir() {
                app.tab = Tab::Batch;
                app.batch.set_folder(&cc.egui_ctx, path, &app.settings);
            } else {
                app.open_scan(&cc.egui_ctx, path);
            }
        }
        app
    }

    fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn set_status(&mut self, msg: impl Into<String>, error: bool) {
        self.status = msg.into();
        self.status_is_error = error;
    }

    fn start_job(
        &mut self,
        ctx: &egui::Context,
        message: &str,
        work: impl FnOnce() -> JobResult + Send + 'static,
    ) {
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = work();
            let _ = tx.send(result);
            ctx.request_repaint();
        });
        self.job = Some(rx);
        self.busy_message = message.into();
    }

    fn open_scan(&mut self, ctx: &egui::Context, path: PathBuf) {
        if self.busy() {
            return;
        }
        let path = std::fs::canonicalize(&path).unwrap_or(path);
        if !self.output_dir_chosen_by_user {
            self.output_dir = Some(default_output_dir(&path));
        }
        let settings = self.settings;
        let name = file_name(&path);
        self.start_job(
            ctx,
            &format!("Loading and analysing {name}…"),
            move || {
                let source = match Source::load(&path) {
                    Ok(s) => Arc::new(s),
                    Err(e) => return JobResult::Failed(e),
                };
                let thumb = source.image().thumbnail(PREVIEW_SIZE, PREVIEW_SIZE);
                let preview = to_color_image(&thumb);
                let detection = run_detection(&source, settings);
                JobResult::Loaded {
                    path,
                    source,
                    preview,
                    detection,
                }
            },
        );
    }

    fn redetect(&mut self, ctx: &egui::Context) {
        let Some(source) = self.source.clone() else {
            return;
        };
        if self.busy() {
            return;
        }
        let settings = self.settings;
        self.start_job(ctx, "Detecting photos…", move || {
            JobResult::Detected(run_detection(&source, settings))
        });
    }

    fn make_photo(&mut self, ctx: &egui::Context, (region, image, thumb): FoundPhoto) -> Photo {
        let texture = ctx.load_texture("photo", to_color_image(&thumb), TextureOptions::LINEAR);
        self.next_photo_id += 1;
        Photo {
            id: self.next_photo_id,
            region,
            image: Arc::new(image),
            thumb,
            texture,
            quarter_turns: 0,
            turned_by_user: false,
            orientation: OrientationCheck::NotChecked,
            include: true,
            flash: true,
        }
    }

    /// Check the orientation of every photo not checked yet (in the
    /// background), if auto-rotation is on.
    fn check_orientation(&mut self, ctx: &egui::Context) {
        if !self.auto_rotate || self.busy() {
            return;
        }
        let todo: Vec<(u64, Arc<DynamicImage>)> = self
            .photos
            .iter_mut()
            .filter(|p| p.orientation == OrientationCheck::NotChecked)
            .map(|p| {
                p.orientation = OrientationCheck::Checking;
                (p.id, p.image.clone())
            })
            .collect();
        if todo.is_empty() {
            return;
        }
        self.start_job(
            ctx,
            "Checking which photos are sideways or upside down…",
            move || {
                use rayon::prelude::*;
                JobResult::Oriented(
                    todo.into_par_iter()
                        .map(|(id, image)| (id, orientation::detect(&image)))
                        .collect(),
                )
            },
        );
    }

    fn apply_orientation(&mut self, ctx: &egui::Context, verdicts: Vec<(u64, Verdict)>) {
        let (mut turned, mut unknown) = (0, 0);
        for (id, verdict) in verdicts {
            let Some(photo) = self.photos.iter_mut().find(|p| p.id == id) else {
                continue;
            };
            photo.orientation = OrientationCheck::Done(verdict);
            match verdict {
                Verdict::Rotate(_) => turned += 1,
                Verdict::Unknown => unknown += 1,
                Verdict::Upright => {}
            }
            if self.auto_rotate && !photo.turned_by_user {
                let turns = photo.automatic_turns();
                photo.set_quarter_turns(ctx, turns);
            }
        }
        if !self.auto_rotate {
            return;
        }
        let mut msg = match turned {
            0 => "Orientation checked: no photos needed turning.".to_string(),
            1 => "Orientation checked: turned 1 photo so its faces are upright.".to_string(),
            n => format!("Orientation checked: turned {n} photos so their faces are upright."),
        };
        if unknown > 0 {
            msg.push_str(&format!(
                " {unknown} photo{} without faces could not be checked; rotate {} by hand if \
                 needed.",
                if unknown == 1 { "" } else { "s" },
                if unknown == 1 { "it" } else { "them" }
            ));
        }
        self.set_status(msg, false);
    }

    fn set_auto_rotate(&mut self, ctx: &egui::Context, on: bool) {
        self.auto_rotate = on;
        for photo in &mut self.photos {
            if !photo.turned_by_user {
                let turns = if on { photo.automatic_turns() } else { 0 };
                photo.set_quarter_turns(ctx, turns);
            }
        }
        if on {
            self.check_orientation(ctx);
        }
    }

    /// Look for several photos inside the photo at `index`.
    fn split_photo(&mut self, ctx: &egui::Context, index: usize) {
        let (Some(source), Some(context)) = (self.source.clone(), self.search_context) else {
            return;
        };
        if self.busy() || index >= self.photos.len() {
            return;
        }
        let region = self.photos[index].region.clone();
        let background = self.background;
        let settings = self.settings;
        let label = self.photo_label(index);
        self.start_job(
            ctx,
            &format!("Looking for separate photos inside {label}…"),
            move || {
                use rayon::prelude::*;
                let parts =
                    splitter::split_region(&source, &region, &context, &settings).map(|regions| {
                        regions
                            .into_par_iter()
                            .map(|r| extract_photo(&source, r, &background, &settings))
                            .collect()
                    });
                JobResult::Split { index, parts }
            },
        );
    }

    /// Replace the photo at `index` with the photos it was split into, and
    /// renumber everything in reading order.
    fn apply_split(&mut self, ctx: &egui::Context, index: usize, parts: Option<Vec<FoundPhoto>>) {
        let label = self.photo_label(index);
        let Some(parts) = parts else {
            self.set_status(
                format!(
                    "Couldn't find separate photos inside {label}; it looks like a single photo."
                ),
                true,
            );
            return;
        };
        if index >= self.photos.len() {
            return;
        }
        let n = parts.len();
        for photo in &mut self.photos {
            photo.flash = false;
        }
        let new_photos: Vec<Photo> = parts.into_iter().map(|f| self.make_photo(ctx, f)).collect();
        self.photos.splice(index..=index, new_photos);

        let regions: Vec<Region> = self.photos.iter().map(|p| p.region.clone()).collect();
        let mut slots: Vec<Option<Photo>> = self.photos.drain(..).map(Some).collect();
        self.photos = splitter::reading_order(&regions)
            .into_iter()
            .filter_map(|i| slots[i].take())
            .collect();

        self.flash_start = Some(ctx.input(|i| i.time));
        self.set_status(
            format!("Split {label} into {n} photos. The photos have been renumbered."),
            false,
        );
    }

    /// "photo #3" (its output number), or "skipped photo" if it is excluded.
    fn photo_label(&self, index: usize) -> String {
        match self.photos.get(index) {
            Some(p) if p.include => {
                let n = self.photos[..=index].iter().filter(|p| p.include).count();
                format!("photo #{n}")
            }
            _ => "the skipped photo".into(),
        }
    }

    fn save(&mut self, ctx: &egui::Context) {
        let (Some(input), Some(out_dir)) = (self.input.clone(), self.output_dir.clone()) else {
            return;
        };
        let jobs: Vec<(Arc<DynamicImage>, u8)> = self
            .photos
            .iter()
            .filter(|p| p.include)
            .map(|p| (p.image.clone(), p.quarter_turns))
            .collect();
        if jobs.is_empty() {
            self.set_status("No photos are selected for saving.", true);
            return;
        }
        let n = jobs.len();
        self.start_job(ctx, &format!("Saving {n} photos…"), move || {
            let result = (|| {
                std::fs::create_dir_all(&out_dir)
                    .map_err(|e| format!("Could not create folder {}: {e}", out_dir.display()))?;
                for (i, (img, turns)) in jobs.iter().enumerate() {
                    let path = splitter::output_path(&input, &out_dir, i + 1);
                    let rotated = splitter::rotate_quarter_turns(img, *turns);
                    splitter::save_image(&rotated, &path)?;
                }
                Ok((jobs.len(), out_dir))
            })();
            JobResult::Saved(result)
        });
    }

    fn apply_detection(&mut self, ctx: &egui::Context, result: DetectionResult, redetect: bool) {
        // Remember the previous result so a re-detection can report what changed.
        let previous_sizes: Vec<(u32, u32)> = self
            .photos
            .iter()
            .map(|p| (p.image.width(), p.image.height()))
            .collect();
        let had_adjustments = self.photos.iter().any(|p| p.turned_by_user || !p.include);

        self.photos = result
            .photos
            .into_iter()
            .map(|found| self.make_photo(ctx, found))
            .collect();
        self.background = result.background;
        self.search_context = Some(result.context);
        self.detected_with = Some(result.settings);
        self.flash_start = Some(ctx.input(|i| i.time));
        let n = self.photos.len();
        let plural = |n: usize| if n == 1 { "" } else { "s" };

        if redetect {
            let sizes: Vec<(u32, u32)> = self
                .photos
                .iter()
                .map(|p| (p.image.width(), p.image.height()))
                .collect();
            let prev = previous_sizes.len();
            let outcome = if n != prev {
                format!("found {n} photo{} (was {prev})", plural(n))
            } else if sizes != previous_sizes {
                format!("found {n} photo{}, crops updated", plural(n))
            } else {
                format!("found {n} photo{}, no change", plural(n))
            };
            let reset_note = if had_adjustments {
                " Rotations and skipped photos were reset."
            } else {
                ""
            };
            self.set_status(
                format!("Re-detected with new settings: {outcome}.{reset_note}"),
                n == 0,
            );
            return;
        }

        if n == 0 {
            self.set_status(
                "No photos found. Try lowering the background tolerance or the minimum size.",
                true,
            );
        } else {
            self.set_status(
                format!(
                    "Found {n} photo{}. Rotate any that are sideways, then press Save.",
                    if n == 1 { "" } else { "s" }
                ),
                false,
            );
        }
    }

    fn poll_job(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.job else { return };
        let Ok(result) = rx.try_recv() else { return };
        self.job = None;
        match result {
            JobResult::Loaded {
                path,
                source,
                preview,
                detection,
            } => {
                self.scan_texture = Some(ctx.load_texture("scan", preview, TextureOptions::LINEAR));
                self.source = Some(source);
                self.input = Some(path);
                self.apply_detection(ctx, detection, false);
            }
            JobResult::Detected(detection) => self.apply_detection(ctx, detection, true),
            JobResult::Split { index, parts } => self.apply_split(ctx, index, parts),
            JobResult::Oriented(verdicts) => self.apply_orientation(ctx, verdicts),
            JobResult::Saved(Ok((n, dir))) => self.set_status(
                format!(
                    "Saved {n} photo{} to {}",
                    if n == 1 { "" } else { "s" },
                    dir.display()
                ),
                false,
            ),
            JobResult::Saved(Err(e)) | JobResult::Failed(e) => self.set_status(e, true),
        }
        // If settings were changed while we were busy, detect again.
        if self.source.is_some() && self.detected_with != Some(self.settings) {
            self.redetect(ctx);
        }
        // Then check the orientation of any new photos.
        self.check_orientation(ctx);
    }

    fn pick_scan(&mut self, ctx: &egui::Context) {
        let mut dialog = rfd::FileDialog::new()
            .set_title("Choose a flatbed scan")
            .add_filter("Images", IMAGE_EXTENSIONS)
            .add_filter("All files", &["*"]);
        if let Some(dir) = self.input.as_ref().and_then(|p| p.parent()) {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.open_scan(ctx, path);
        }
    }

    fn pick_output_dir(&mut self) {
        let mut dialog = rfd::FileDialog::new().set_title("Choose an output folder");
        if let Some(dir) = self
            .output_dir
            .as_ref()
            .filter(|d| d.is_dir())
            .or_else(|| self.input.as_ref().and_then(|p| p.parent().map(|_| p)))
        {
            let dir = if dir.is_dir() {
                dir.clone()
            } else {
                dir.parent().map(Path::to_path_buf).unwrap_or_default()
            };
            dialog = dialog.set_directory(dir);
        }
        if let Some(dir) = dialog.pick_folder() {
            self.output_dir = Some(dir);
            self.output_dir_chosen_by_user = true;
        }
    }

    // ---- UI sections -------------------------------------------------------

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.add_space(6.0);
        egui::Grid::new("paths")
            .num_columns(3)
            .spacing([10.0, 8.0])
            .show(ui, |ui| {
                ui.strong("Scan image:");
                if ui
                    .add_enabled(!self.busy(), egui::Button::new("Choose scan…"))
                    .clicked()
                {
                    self.pick_scan(&ctx);
                }
                ui.label(
                    self.input
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "(none selected)".into()),
                );
                ui.end_row();

                ui.strong("Output folder:");
                if ui
                    .add_enabled(!self.busy(), egui::Button::new("Choose folder…"))
                    .clicked()
                {
                    self.pick_output_dir();
                }
                ui.label(
                    self.output_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "(none selected)".into()),
                );
                ui.end_row();
            });

        ui.add_space(4.0);
        if settings_editor(ui, &mut self.settings) && self.detected_with != Some(self.settings) {
            self.redetect(&ctx);
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let selected = self.photos.iter().filter(|p| p.include).count();
            let can_save = !self.busy() && selected > 0 && self.output_dir.is_some();
            let label = format!(
                "💾 Save {selected} photo{}",
                if selected == 1 { "" } else { "s" }
            );
            if ui
                .add_enabled(
                    can_save,
                    egui::Button::new(egui::RichText::new(label).strong()),
                )
                .clicked()
            {
                self.save(&ctx);
            }
            if let (Some(input), Some(out)) = (&self.input, &self.output_dir)
                && selected > 0
            {
                let first = splitter::output_path(input, out, 1);
                ui.weak(format!(
                    "as {}{}",
                    file_name(&first),
                    if selected > 1 { ", …" } else { "" }
                ));
            }
            ui.add_space(16.0);
            let mut auto_rotate = self.auto_rotate;
            if ui
                .checkbox(&mut auto_rotate, "Auto-rotate sideways photos")
                .on_hover_text(
                    "Turn photos that are sideways or upside down the right way up, using \
                     the faces in them. Photos without faces are left as they are. \
                     Photos you rotate by hand are never changed.",
                )
                .changed()
            {
                self.set_auto_rotate(&ctx, auto_rotate);
            }
        });
        ui.add_space(6.0);
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if self.busy() {
                ui.spinner();
                ui.label(&self.busy_message);
            } else if self.status_is_error {
                ui.colored_label(ui.visuals().error_fg_color, &self.status);
            } else {
                ui.label(&self.status);
            }
        });
    }

    fn photo_list(&mut self, ui: &mut egui::Ui) {
        ui.heading("Photos");
        if self.photos.is_empty() {
            ui.weak("Detected photos will appear here.");
            return;
        }
        ui.weak(
            "Rotate photos that are sideways or upside down. If one card holds several \
             photos, use Split.",
        );
        ui.add_space(4.0);
        let ctx = ui.ctx().clone();
        let busy = self.busy();
        let mut split_request = None;
        let input = self.input.clone();
        let output_dir = self.output_dir.clone();
        let auto_rotate = self.auto_rotate;
        let mut number = 0;
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (i, photo) in self.photos.iter_mut().enumerate() {
                    if photo.include {
                        number += 1;
                    }
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut photo.include, "")
                                .on_hover_text("Untick to skip this photo when saving.");
                            if photo.include {
                                ui.strong(format!("#{number}"));
                                // The file name Save will use for this photo.
                                if let Some(input) = &input {
                                    let dir = output_dir.clone().unwrap_or_default();
                                    let path = splitter::output_path(input, &dir, number);
                                    let mut tip = format!("Will be saved as\n{}", path.display());
                                    if path.exists() {
                                        tip.push_str("\n(a file with this name already exists and will be replaced)");
                                    }
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(file_name(&path)).strong(),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(tip);
                                }
                            } else {
                                ui.weak("Skipped (won't be saved)");
                            }
                        });
                        ui.weak(format!(
                            "{}×{} px, straightened {:+.1}°",
                            photo.image.width(),
                            photo.image.height(),
                            -photo.region.angle_degrees()
                        ));
                        if auto_rotate {
                            orientation_note(ui, photo);
                        }
                        let max = Vec2::new(ui.available_width(), THUMB_SIZE as f32);
                        let tint = if photo.include {
                            Color32::WHITE
                        } else {
                            Color32::from_gray(90)
                        };
                        ui.add(
                            egui::Image::from_texture(egui::load::SizedTexture::from_handle(
                                &photo.texture,
                            ))
                            .max_size(max)
                            .tint(tint),
                        );
                        ui.horizontal(|ui| {
                            if ui.button("⟲ Rotate left").clicked() {
                                photo.turned_by_user = true;
                                photo.set_quarter_turns(&ctx, photo.quarter_turns + 3);
                            }
                            if ui.button("Rotate right ⟳").clicked() {
                                photo.turned_by_user = true;
                                photo.set_quarter_turns(&ctx, photo.quarter_turns + 1);
                            }
                            if ui
                                .add_enabled(!busy, egui::Button::new("✂ Split"))
                                .on_hover_text(
                                    "This is really several photos? Look for separate photos \
                                     inside it, searching in more detail and with a higher \
                                     background tolerance.",
                                )
                                .clicked()
                            {
                                split_request = Some(i);
                            }
                        });
                    });
                    ui.add_space(4.0);
                }
            });
        if let Some(index) = split_request {
            self.split_photo(&ctx, index);
        }
    }

    fn scan_view(&mut self, ui: &mut egui::Ui) {
        let Some(texture) = &self.scan_texture else {
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new(
                        "No scan loaded.\n\nClick \"Choose scan…\" or drag an image file here.",
                    )
                    .size(18.0)
                    .weak(),
                );
            });
            return;
        };
        let Some(source) = &self.source else { return };

        let avail = ui.available_size();
        let tex_size = texture.resolution_vec2();
        let scale = (avail.x / tex_size.x).min(avail.y / tex_size.y);
        let size = tex_size * scale;
        let (response, painter) = ui.allocate_painter(avail, Sense::hover());
        let rect = Rect::from_center_size(response.rect.center(), size);
        painter.image(
            texture.id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        // Map scan pixel coordinates to screen coordinates.
        let sx = size.x / source.width() as f32;
        let sy = size.y / source.height() as f32;
        let to_screen =
            |(x, y): (f64, f64)| Pos2::new(rect.min.x + x as f32 * sx, rect.min.y + y as f32 * sy);

        // Fade a highlight over the photos right after a detection finishes.
        let flash = self.flash_start.map_or(0.0, |start| {
            let elapsed = ui.ctx().input(|i| i.time) - start;
            (1.0 - elapsed / FLASH_SECONDS).clamp(0.0, 1.0) as f32
        });
        if flash > 0.0 {
            ui.ctx().request_repaint();
        } else {
            self.flash_start = None;
        }

        let mut number = 0;
        for photo in &self.photos {
            let color = if photo.include {
                number += 1;
                OUTLINE_COLOR
            } else {
                Color32::from_gray(140)
            };
            let pts: Vec<Pos2> = photo.region.corners().into_iter().map(to_screen).collect();
            if flash > 0.0 && photo.flash {
                let fill = Color32::from_rgba_unmultiplied(255, 220, 60, (flash * 140.0) as u8);
                painter.add(Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
            }
            painter.add(Shape::closed_line(
                pts,
                Stroke::new(2.5 + 3.0 * flash, color),
            ));
            let center = to_screen(photo.region.center);
            let label = if photo.include {
                number.to_string()
            } else {
                "–".into()
            };
            draw_badge(&painter, center, label, color, 22.0);
        }
    }
}

impl eframe::App for PhotoSplitterApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_job(&ctx);
        self.batch.poll(&ctx);

        // Drag-and-drop: a folder goes to the Batch tab, a file to Single Scan.
        let dropped: Option<PathBuf> = ctx.input(|i| {
            i.raw.dropped_files.iter().find_map(|f| {
                let p = f.path();
                (!p.as_os_str().is_empty()).then(|| p.to_path_buf())
            })
        });
        if let Some(path) = dropped {
            if path.is_dir() {
                self.tab = Tab::Batch;
                self.batch.set_folder(&ctx, path, &self.settings);
            } else {
                self.tab = Tab::SingleScan;
                self.open_scan(&ctx, path);
            }
        }

        egui::Panel::top("tabs").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let previous = self.tab;
                for (tab, label) in [(Tab::SingleScan, "Single Scan"), (Tab::Batch, "Batch")] {
                    ui.selectable_value(
                        &mut self.tab,
                        tab,
                        egui::RichText::new(label).size(16.0).strong(),
                    );
                }
                if self.batch.busy() && self.tab != Tab::Batch {
                    ui.add_space(12.0);
                    ui.spinner();
                    ui.weak("Batch running…");
                }
                // Settings are shared: catch up with changes made in the other tab.
                if previous != self.tab
                    && self.tab == Tab::SingleScan
                    && self.detected_with.is_some_and(|d| d != self.settings)
                {
                    self.redetect(&ctx);
                }
            });
            ui.add_space(2.0);
        });

        match self.tab {
            Tab::SingleScan => self.single_scan_ui(ui),
            Tab::Batch => {
                if let Some(action) = self.batch.ui(ui, &mut self.settings) {
                    self.handle_batch_action(&ctx, action);
                }
            }
        }
    }
}

impl PhotoSplitterApp {
    fn single_scan_ui(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.add_space(3.0);
            self.status_bar(ui);
            ui.add_space(3.0);
        });
        egui::Panel::right("photos")
            .resizable(true)
            .default_size(340.0)
            .min_size(220.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                self.photo_list(ui);
            });
        egui::CentralPanel::default().show(ui, |ui| self.scan_view(ui));
    }

    fn handle_batch_action(&mut self, ctx: &egui::Context, action: BatchAction) {
        match action {
            BatchAction::OpenInSingleScan { scan, output_dir } => {
                if self.busy() {
                    self.set_status("Please wait for the current operation to finish.", true);
                    self.tab = Tab::SingleScan;
                    return;
                }
                // Save to the batch's output folder so fixed-up photos end up
                // alongside the rest, with the same names.
                self.output_dir = Some(output_dir);
                self.output_dir_chosen_by_user = true;
                self.tab = Tab::SingleScan;
                self.open_scan(ctx, scan);
            }
        }
    }
}

/// The "Detection settings" section, shared by both tabs. Returns true when a
/// change has been committed (a slider released, a box ticked, Reset clicked).
pub(crate) fn settings_editor(ui: &mut egui::Ui, settings: &mut Settings) -> bool {
    egui::CollapsingHeader::new("Detection settings")
        .default_open(false)
        .show(ui, |ui| {
            let mut commit = false;
            ui.horizontal_wrapped(|ui| {
                let r = ui
                    .add(
                        egui::Slider::new(&mut settings.tolerance, 5.0..=80.0)
                            .text("Background tolerance"),
                    )
                    .on_hover_text(
                        "How different from the white scanner background a pixel must be \
                             to count as part of a photo. Lower it if light-coloured photos \
                             are missed; raise it if background noise is picked up.",
                    );
                commit |= slider_committed(&r);
                ui.add_space(12.0);
                let r = ui
                    .add(
                        egui::Slider::new(&mut settings.min_area_percent, 0.05..=10.0)
                            .logarithmic(true)
                            .suffix("%")
                            .text("Minimum photo size"),
                    )
                    .on_hover_text("Ignore anything smaller than this share of the scan.");
                commit |= slider_committed(&r);
                ui.add_space(12.0);
                let r = ui
                    .add(
                        egui::Slider::new(&mut settings.edge_trim_percent, 0.0..=5.0)
                            .suffix("%")
                            .text("Extra edge crop"),
                    )
                    .on_hover_text(
                        "Shave this much off every edge of each photo to remove edge \
                             shadows or ragged borders.",
                    );
                commit |= slider_committed(&r);
                ui.add_space(12.0);
                commit |= ui
                    .checkbox(
                        &mut settings.auto_split,
                        "Split photos lying close together",
                    )
                    .on_hover_text(
                        "Take a closer look at every photo found and split it if it is \
                             really several photos with only a thin gap between them.",
                    )
                    .changed();
                ui.add_space(12.0);
                if ui.button("Reset").clicked() {
                    *settings = Settings::default();
                    commit = true;
                }
            });
            commit
        })
        .body_returned
        .unwrap_or(false)
}

/// Colour of the outlines drawn around detected photos.
pub(crate) const OUTLINE_COLOR: Color32 = Color32::from_rgb(230, 40, 60);

/// A photo's number in a filled rounded box centred on `center`.
pub(crate) fn draw_badge(
    painter: &egui::Painter,
    center: Pos2,
    label: String,
    color: Color32,
    font_size: f32,
) {
    let font = FontId::proportional(font_size);
    let galley = painter.layout_no_wrap(label.clone(), font.clone(), Color32::WHITE);
    let bg = Rect::from_center_size(center, galley.size() + Vec2::splat(font_size * 0.55));
    painter.rect_filled(bg, font_size * 0.27, color);
    painter.text(center, Align2::CENTER_CENTER, label, font, Color32::WHITE);
}

fn slider_committed(r: &egui::Response) -> bool {
    r.drag_stopped() || (r.changed() && !r.dragged())
}

fn run_detection(source: &Source, settings: Settings) -> DetectionResult {
    use rayon::prelude::*;
    let detection = splitter::detect(source, &settings);
    let photos = detection
        .regions
        .into_par_iter()
        .map(|region| extract_photo(source, region, &detection.background, &settings))
        .collect();
    DetectionResult {
        photos,
        settings,
        background: detection.background,
        context: detection.context,
    }
}

fn extract_photo(
    source: &Source,
    region: Region,
    background: &[f32; 3],
    settings: &Settings,
) -> FoundPhoto {
    let image = splitter::extract(source, &region, background, settings);
    let thumb = image.thumbnail(THUMB_SIZE, THUMB_SIZE);
    (region, image, thumb)
}

/// One line on a photo's card saying what auto-rotation did.
fn orientation_note(ui: &mut egui::Ui, photo: &Photo) {
    match photo.orientation {
        OrientationCheck::NotChecked => {}
        OrientationCheck::Checking => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak("Checking orientation…");
            });
        }
        OrientationCheck::Done(_) if photo.turned_by_user => {
            ui.weak("Rotated by hand.");
        }
        OrientationCheck::Done(Verdict::Rotate(t)) => {
            let (how, why) = match t {
                1 => ("90° clockwise", "sideways"),
                2 => ("180°", "upside down"),
                _ => ("90° counterclockwise", "sideways"),
            };
            ui.colored_label(
                Color32::from_rgb(80, 200, 120),
                format!("↻ Auto-rotated {how}"),
            )
            .on_hover_text(format!(
                "The faces in this photo were {why}. Use the rotate buttons if this is wrong."
            ));
        }
        OrientationCheck::Done(Verdict::Upright) => {
            ui.weak("✔ Faces are upright");
        }
        OrientationCheck::Done(Verdict::Unknown) => {
            ui.weak("No faces to check orientation by")
                .on_hover_text("Check this photo yourself and rotate it if needed.");
        }
    }
}

pub(crate) fn to_color_image(img: &DynamicImage) -> ColorImage {
    let rgba = img.to_rgba8();
    ColorImage::from_rgba_unmultiplied([rgba.width() as usize, rgba.height() as usize], &rgba)
}

pub(crate) fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}
