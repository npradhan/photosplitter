//! The graphical user interface.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};

use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, Rect, Sense, Shape, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use image::DynamicImage;

use crate::splitter::{self, Region, Settings, Source};

const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"];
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
    region: Region,
    /// Straightened, cropped full-resolution image.
    image: Arc<DynamicImage>,
    /// Small copy (unrotated) used to rebuild the thumbnail texture.
    thumb: DynamicImage,
    texture: TextureHandle,
    /// Extra clockwise rotation in quarter turns, chosen by the user.
    quarter_turns: u8,
    include: bool,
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
    Saved(Result<(usize, PathBuf), String>),
    Failed(String),
}

struct DetectionResult {
    photos: Vec<(Region, DynamicImage, DynamicImage)>, // region, full image, thumbnail
    settings: Settings,
}

pub struct PhotoSplitterApp {
    input: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    output_dir_chosen_by_user: bool,
    settings: Settings,
    /// Settings that the current photos were detected with.
    detected_with: Option<Settings>,

    source: Option<Arc<Source>>,
    scan_texture: Option<TextureHandle>,
    photos: Vec<Photo>,

    job: Option<Receiver<JobResult>>,
    busy_message: String,
    status: String,
    status_is_error: bool,
    /// Time (egui clock) when the latest detection result arrived; used to
    /// briefly flash the outlines so a re-detection is noticeable.
    flash_start: Option<f64>,
}

impl PhotoSplitterApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_scan: Option<PathBuf>) -> Self {
        let mut app = Self {
            input: None,
            output_dir: None,
            output_dir_chosen_by_user: false,
            settings: Settings::default(),
            detected_with: None,
            source: None,
            scan_texture: None,
            photos: Vec::new(),
            job: None,
            busy_message: String::new(),
            status: "Choose a scanned image to get started (or drop one onto this window).".into(),
            status_is_error: false,
            flash_start: None,
        };
        if let Some(path) = initial_scan {
            app.open_scan(&cc.egui_ctx, path);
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
        let had_adjustments = self
            .photos
            .iter()
            .any(|p| p.quarter_turns != 0 || !p.include);

        self.photos = result
            .photos
            .into_iter()
            .enumerate()
            .map(|(i, (region, image, thumb))| {
                let texture = ctx.load_texture(
                    format!("photo-{i}"),
                    to_color_image(&thumb),
                    TextureOptions::LINEAR,
                );
                Photo {
                    region,
                    image: Arc::new(image),
                    thumb,
                    texture,
                    quarter_turns: 0,
                    include: true,
                }
            })
            .collect();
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
        egui::CollapsingHeader::new("Detection settings")
            .default_open(false)
            .show(ui, |ui| {
                let mut commit = false;
                ui.horizontal_wrapped(|ui| {
                    let r = ui
                        .add(
                            egui::Slider::new(&mut self.settings.tolerance, 5.0..=80.0)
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
                            egui::Slider::new(&mut self.settings.min_area_percent, 0.05..=10.0)
                                .logarithmic(true)
                                .suffix("%")
                                .text("Minimum photo size"),
                        )
                        .on_hover_text("Ignore anything smaller than this share of the scan.");
                    commit |= slider_committed(&r);
                    ui.add_space(12.0);
                    let r = ui
                        .add(
                            egui::Slider::new(&mut self.settings.edge_trim_percent, 0.0..=5.0)
                                .suffix("%")
                                .text("Extra edge crop"),
                        )
                        .on_hover_text(
                            "Shave this much off every edge of each photo to remove edge \
                             shadows or ragged borders.",
                        );
                    commit |= slider_committed(&r);
                    ui.add_space(12.0);
                    if ui.button("Reset").clicked() {
                        self.settings = Settings::default();
                        commit = true;
                    }
                });
                if commit && self.detected_with != Some(self.settings) {
                    self.redetect(&ctx);
                }
            });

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
        ui.weak("Use the rotate buttons for photos that are sideways or upside down.");
        ui.add_space(4.0);
        let ctx = ui.ctx().clone();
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
                            ui.checkbox(&mut photo.include, "");
                            if photo.include {
                                ui.strong(format!("#{number}"));
                            } else {
                                ui.weak("skipped");
                            }
                            ui.weak(format!(
                                "{}×{} px, straightened {:+.1}°",
                                photo.image.width(),
                                photo.image.height(),
                                -photo.region.angle_degrees()
                            ));
                        });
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
                            let mut turned = false;
                            if ui.button("⟲ Rotate left").clicked() {
                                photo.quarter_turns = (photo.quarter_turns + 3) % 4;
                                turned = true;
                            }
                            if ui.button("Rotate right ⟳").clicked() {
                                photo.quarter_turns = (photo.quarter_turns + 1) % 4;
                                turned = true;
                            }
                            if turned {
                                let rotated = splitter::rotate_quarter_turns(
                                    &photo.thumb,
                                    photo.quarter_turns,
                                );
                                photo.texture = ctx.load_texture(
                                    format!("photo-{i}"),
                                    to_color_image(&rotated),
                                    TextureOptions::LINEAR,
                                );
                            }
                        });
                    });
                    ui.add_space(4.0);
                }
            });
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
                Color32::from_rgb(230, 40, 60)
            } else {
                Color32::from_gray(140)
            };
            let pts: Vec<Pos2> = photo.region.corners().into_iter().map(to_screen).collect();
            if flash > 0.0 {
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
            let font = FontId::proportional(22.0);
            let galley = painter.layout_no_wrap(label.clone(), font.clone(), Color32::WHITE);
            let bg = Rect::from_center_size(center, galley.size() + Vec2::splat(12.0));
            painter.rect_filled(bg, 6.0, color);
            painter.text(center, Align2::CENTER_CENTER, label, font, Color32::WHITE);
        }
    }
}

impl eframe::App for PhotoSplitterApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_job(&ctx);

        // Drag-and-drop a scan onto the window.
        let dropped: Option<PathBuf> = ctx.input(|i| {
            i.raw.dropped_files.iter().find_map(|f| {
                let p = f.path();
                (!p.as_os_str().is_empty()).then(|| p.to_path_buf())
            })
        });
        if let Some(path) = dropped {
            self.open_scan(&ctx, path);
        }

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
        .map(|region| {
            let image = splitter::extract(source, &region, &detection.background, &settings);
            let thumb = image.thumbnail(THUMB_SIZE, THUMB_SIZE);
            (region, image, thumb)
        })
        .collect();
    DetectionResult { photos, settings }
}

fn to_color_image(img: &DynamicImage) -> ColorImage {
    let rgba = img.to_rgba8();
    ColorImage::from_rgba_unmultiplied([rgba.width() as usize, rgba.height() as usize], &rgba)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}
