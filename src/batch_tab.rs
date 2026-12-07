//! The "Batch" tab: split every scan in a folder, with a visual preview of
//! the results before anything is written.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};

use eframe::egui::{
    self, Color32, Pos2, Rect, Sense, Shape, Stroke, TextureHandle, TextureOptions, Vec2,
};

use crate::app::{OUTLINE_COLOR, draw_badge, file_name, settings_editor, to_color_image};
use crate::batch::{self, ScanReport};
use crate::splitter::{self, Region, Settings};

/// Resolution of the scan thumbnails kept for the preview.
const THUMBNAIL_SIZE: u32 = 480;
const CARD_WIDTH: f32 = 240.0;
const CARD_IMAGE_HEIGHT: f32 = 220.0;
/// Inner margin of a card's frame.
const CARD_FRAME_MARGIN: f32 = 8.0;
/// Size of the enlarged preview shown when hovering over a card.
const HOVER_IMAGE_SIZE: f32 = 460.0;

/// Something the Batch tab asks the rest of the app to do.
pub enum BatchAction {
    /// Show this scan in the Single Scan tab, saving to `output_dir`.
    OpenInSingleScan { scan: PathBuf, output_dir: PathBuf },
}

struct ScanEntry {
    path: PathBuf,
    /// Whether the scan takes part in the batch.
    include: bool,
    /// Another scan would write files with the same names.
    name_clash: bool,
    analysis: Analysis,
    /// Result of the last batch run: number of photos saved, or an error.
    outcome: Option<Result<usize, String>>,
}

enum Analysis {
    NotYet,
    Queued,
    Done(Preview),
    Failed(String),
}

/// What detection found on a scan.
struct Preview {
    texture: TextureHandle,
    scan_size: (u32, u32),
    regions: Vec<Region>,
    /// Settings the preview was made with.
    settings: Settings,
    /// How many of this scan's output files already exist.
    existing: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum TaskKind {
    Preview,
    Run,
}

/// A preview or batch run in progress on a background thread.
struct Task {
    kind: TaskKind,
    /// Detection settings the task runs with.
    settings: Settings,
    rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
    total: usize,
    done: usize,
    photos_saved: usize,
    failed: usize,
}

enum Msg {
    Report {
        index: usize,
        result: Result<ScanReport, String>,
    },
    Finished,
}

pub struct BatchTab {
    folder: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    output_dir_chosen_by_user: bool,
    scans: Vec<ScanEntry>,
    /// Files in the folder skipped because they look like split photos.
    skipped_outputs: usize,
    task: Option<Task>,
    status: String,
    status_is_error: bool,
}

impl Default for BatchTab {
    fn default() -> Self {
        Self {
            folder: None,
            output_dir: None,
            output_dir_chosen_by_user: false,
            scans: Vec::new(),
            skipped_outputs: 0,
            task: None,
            status: "Choose a folder of scans (or drop one onto this window).".into(),
            status_is_error: false,
        }
    }
}

impl BatchTab {
    pub fn busy(&self) -> bool {
        self.task.is_some()
    }

    fn set_status(&mut self, msg: impl Into<String>, error: bool) {
        self.status = msg.into();
        self.status_is_error = error;
    }

    /// Use `folder` as the scans folder and preview its scans.
    pub fn set_folder(&mut self, ctx: &egui::Context, folder: PathBuf, settings: &Settings) {
        if self.busy() {
            return;
        }
        let folder = std::fs::canonicalize(&folder).unwrap_or(folder);
        if !self.output_dir_chosen_by_user {
            self.output_dir = Some(batch::default_output_dir(&folder));
        }
        self.folder = Some(folder);
        self.reload(ctx, settings);
    }

    /// List the folder's scans again (keeping which ones are included) and
    /// preview them.
    fn reload(&mut self, ctx: &egui::Context, settings: &Settings) {
        let Some(folder) = &self.folder else { return };
        match batch::list_scans(folder) {
            Ok(list) => {
                let previous: HashMap<PathBuf, bool> =
                    self.scans.drain(..).map(|s| (s.path, s.include)).collect();
                let clashes = batch::name_clashes(&list.scans);
                self.scans = list
                    .scans
                    .into_iter()
                    .zip(clashes)
                    .map(|(path, name_clash)| ScanEntry {
                        include: previous.get(&path).copied().unwrap_or(true),
                        path,
                        name_clash,
                        analysis: Analysis::NotYet,
                        outcome: None,
                    })
                    .collect();
                self.skipped_outputs = list.skipped_outputs;
                if self.scans.is_empty() {
                    self.set_status("No scans (image files) were found in this folder.", true);
                } else {
                    self.start(ctx, TaskKind::Preview, settings);
                }
            }
            Err(e) => {
                self.scans.clear();
                self.set_status(e, true);
            }
        }
    }

    /// Start previewing all scans, or splitting the included ones.
    fn start(&mut self, ctx: &egui::Context, kind: TaskKind, settings: &Settings) {
        if self.busy() {
            return;
        }
        let save_to = match kind {
            TaskKind::Preview => None,
            TaskKind::Run => match &self.output_dir {
                Some(dir) => Some(dir.clone()),
                None => return,
            },
        };
        let targets: Vec<usize> = (0..self.scans.len())
            .filter(|&i| kind == TaskKind::Preview || self.scans[i].include)
            .collect();
        if targets.is_empty() {
            return;
        }
        for &i in &targets {
            let entry = &mut self.scans[i];
            entry.outcome = None;
            // A run keeps showing the existing preview until it is replaced.
            if kind == TaskKind::Preview || !matches!(entry.analysis, Analysis::Done(_)) {
                entry.analysis = Analysis::Queued;
            }
        }

        let paths: Vec<PathBuf> = targets
            .iter()
            .map(|&i| self.scans[i].path.clone())
            .collect();
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let thread_cancel = cancel.clone();
        let settings = *settings;
        let thread_ctx = ctx.clone();
        let thread_targets = targets.clone();
        std::thread::spawn(move || {
            batch::for_each_scan(&paths, &thread_cancel, |k, source| {
                let result = source.and_then(|source| {
                    batch::process_scan(
                        &source,
                        &paths[k],
                        &settings,
                        THUMBNAIL_SIZE,
                        save_to.as_deref(),
                    )
                });
                let _ = tx.send(Msg::Report {
                    index: thread_targets[k],
                    result,
                });
                thread_ctx.request_repaint();
            });
            let _ = tx.send(Msg::Finished);
            thread_ctx.request_repaint();
        });

        self.task = Some(Task {
            kind,
            settings,
            rx,
            cancel,
            total: targets.len(),
            done: 0,
            photos_saved: 0,
            failed: 0,
        });
        let n = targets.len();
        self.set_status(
            match kind {
                TaskKind::Preview => format!("Previewing {n} scan{}…", plural(n)),
                TaskKind::Run => format!("Splitting {n} scan{}…", plural(n)),
            },
            false,
        );
    }

    /// Take in results from the background thread. Call every frame.
    pub fn poll(&mut self, ctx: &egui::Context) {
        let Some(task) = &mut self.task else { return };
        let mut finished = false;
        for msg in task.rx.try_iter() {
            let (index, result) = match msg {
                Msg::Report { index, result } => (index, result),
                Msg::Finished => {
                    finished = true;
                    continue;
                }
            };
            task.done += 1;
            let Some(entry) = self.scans.get_mut(index) else {
                continue;
            };
            match result {
                Ok(report) => {
                    let texture = ctx.load_texture(
                        "batch-scan",
                        to_color_image(&report.thumbnail),
                        TextureOptions::LINEAR,
                    );
                    let n = report.regions.len();
                    let existing = match task.kind {
                        TaskKind::Preview => {
                            count_existing(&entry.path, self.output_dir.as_deref(), n)
                        }
                        TaskKind::Run => 0,
                    };
                    if task.kind == TaskKind::Run {
                        task.photos_saved += report.saved.len();
                        entry.outcome = Some(Ok(report.saved.len()));
                    }
                    entry.analysis = Analysis::Done(Preview {
                        texture,
                        scan_size: report.scan_size,
                        regions: report.regions,
                        settings: task.settings,
                        existing,
                    });
                }
                Err(e) => {
                    task.failed += 1;
                    if task.kind == TaskKind::Run {
                        entry.outcome = Some(Err(e.clone()));
                    }
                    if !matches!(entry.analysis, Analysis::Done(_))
                        || task.kind == TaskKind::Preview
                    {
                        entry.analysis = Analysis::Failed(e);
                    }
                }
            }
        }
        if !finished {
            return;
        }

        let task = self.task.take().expect("task is running");
        let cancelled = task.cancel.load(Ordering::Relaxed);
        // Anything still queued was cancelled.
        for entry in &mut self.scans {
            if matches!(entry.analysis, Analysis::Queued) {
                entry.analysis = Analysis::NotYet;
            }
        }
        let failed = if task.failed > 0 {
            format!(
                " {} scan{} could not be processed.",
                task.failed,
                plural(task.failed)
            )
        } else {
            String::new()
        };
        let status = match (task.kind, cancelled) {
            (TaskKind::Preview, true) => {
                format!(
                    "Preview cancelled after {} of {} scans.",
                    task.done, task.total
                )
            }
            (TaskKind::Preview, false) => {
                let photos = self.planned_photo_count();
                format!(
                    "Preview ready: {photos} photo{} will be saved. Check the scans below, \
                     then click Split.{failed}",
                    plural(photos)
                )
            }
            (TaskKind::Run, true) => format!(
                "Cancelled after {} of {} scans; {} photo{} saved.{failed}",
                task.done,
                task.total,
                task.photos_saved,
                plural(task.photos_saved)
            ),
            (TaskKind::Run, false) => format!(
                "Done: saved {} photo{} from {} scan{} to {}.{failed}",
                task.photos_saved,
                plural(task.photos_saved),
                task.total,
                plural(task.total),
                self.output_dir
                    .as_ref()
                    .map(|d| d.display().to_string())
                    .unwrap_or_default()
            ),
        };
        self.set_status(status, task.failed > 0);
    }

    /// Photos that a run would save, according to the current preview.
    fn planned_photo_count(&self) -> usize {
        self.scans
            .iter()
            .filter(|s| s.include)
            .filter_map(|s| match &s.analysis {
                Analysis::Done(p) => Some(p.regions.len()),
                _ => None,
            })
            .sum()
    }

    /// Included scans with something worth checking before a run.
    fn problem_count(&self) -> usize {
        self.scans
            .iter()
            .filter(|s| s.include)
            .filter(|s| {
                s.name_clash
                    || matches!(&s.analysis, Analysis::Failed(_))
                    || matches!(&s.analysis, Analysis::Done(p) if p.regions.is_empty())
            })
            .count()
    }

    fn preview_is_stale(&self, settings: &Settings) -> bool {
        self.scans
            .iter()
            .any(|s| matches!(&s.analysis, Analysis::Done(p) if p.settings != *settings))
    }

    fn refresh_existing(&mut self) {
        let out = self.output_dir.clone();
        for entry in &mut self.scans {
            if let Analysis::Done(p) = &mut entry.analysis {
                p.existing = count_existing(&entry.path, out.as_deref(), p.regions.len());
            }
        }
    }

    // ---- UI ------------------------------------------------------------------

    pub fn ui(&mut self, ui: &mut egui::Ui, settings: &mut Settings) -> Option<BatchAction> {
        egui::Panel::top("batch_top").show(ui, |ui| self.top_bar(ui, settings));
        egui::Panel::bottom("batch_status").show(ui, |ui| {
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                if self.busy() {
                    ui.spinner();
                }
                if self.status_is_error {
                    ui.colored_label(ui.visuals().error_fg_color, &self.status);
                } else {
                    ui.label(&self.status);
                }
            });
            ui.add_space(3.0);
        });
        egui::CentralPanel::default()
            .show(ui, |ui| self.results(ui, settings))
            .inner
    }

    fn top_bar(&mut self, ui: &mut egui::Ui, settings: &mut Settings) {
        let ctx = ui.ctx().clone();
        let busy = self.busy();
        ui.add_space(6.0);
        egui::Grid::new("batch_paths")
            .num_columns(3)
            .spacing([10.0, 8.0])
            .show(ui, |ui| {
                ui.strong("Scans folder:");
                if ui
                    .add_enabled(!busy, egui::Button::new("Choose folder…"))
                    .clicked()
                {
                    let mut dialog =
                        rfd::FileDialog::new().set_title("Choose a folder of flatbed scans");
                    if let Some(dir) = &self.folder {
                        dialog = dialog.set_directory(dir);
                    }
                    if let Some(folder) = dialog.pick_folder() {
                        self.set_folder(&ctx, folder, settings);
                    }
                }
                ui.horizontal(|ui| {
                    ui.label(
                        self.folder
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "(none selected)".into()),
                    );
                    if self.folder.is_some()
                        && ui
                            .add_enabled(!busy, egui::Button::new("↻ Reload").small())
                            .on_hover_text("Look for scans added to or removed from the folder.")
                            .clicked()
                    {
                        self.reload(&ctx, settings);
                    }
                });
                ui.end_row();

                ui.strong("Output folder:");
                if ui
                    .add_enabled(!busy, egui::Button::new("Choose folder…"))
                    .clicked()
                {
                    let mut dialog = rfd::FileDialog::new().set_title("Choose an output folder");
                    if let Some(dir) = self
                        .output_dir
                        .as_ref()
                        .filter(|d| d.is_dir())
                        .or(self.folder.as_ref())
                    {
                        dialog = dialog.set_directory(dir);
                    }
                    if let Some(dir) = dialog.pick_folder() {
                        self.output_dir = Some(dir);
                        self.output_dir_chosen_by_user = true;
                        self.refresh_existing();
                    }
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
        // Settings are shared with the Single Scan tab. A batch preview is not
        // redone on every change (it can take a while); see the notice below.
        settings_editor(ui, settings);

        ui.add_space(4.0);
        let stale = self.preview_is_stale(settings);
        ui.horizontal(|ui| {
            let selected = self.scans.iter().filter(|s| s.include).count();
            let can_run = !busy && selected > 0 && self.output_dir.is_some();
            if ui
                .add_enabled(
                    can_run,
                    egui::Button::new(
                        egui::RichText::new(format!("▶ Split {selected} scan{}", plural(selected)))
                            .strong(),
                    ),
                )
                .on_hover_text(
                    "Find the photos on every selected scan and save them to the output folder.",
                )
                .clicked()
            {
                self.start(&ctx, TaskKind::Run, settings);
            }

            let has_preview = self
                .scans
                .iter()
                .any(|s| matches!(s.analysis, Analysis::Done(_)));
            let mut button = egui::Button::new(if has_preview {
                "🔍 Refresh preview"
            } else {
                "🔍 Preview results"
            });
            if stale {
                button = button.fill(ui.visuals().selection.bg_fill);
            }
            if ui
                .add_enabled(!busy && !self.scans.is_empty(), button)
                .on_hover_text(
                    "Find the photos on every scan without saving anything, so you can check \
                     the results first.",
                )
                .clicked()
            {
                self.start(&ctx, TaskKind::Preview, settings);
            }

            if let Some(task) = &self.task {
                ui.add_space(8.0);
                let verb = match task.kind {
                    TaskKind::Preview => "Previewing",
                    TaskKind::Run => "Splitting",
                };
                ui.add(
                    egui::ProgressBar::new(task.done as f32 / task.total.max(1) as f32)
                        .desired_width(240.0)
                        .text(format!("{verb} {}/{}", task.done, task.total)),
                );
                if ui.button("Cancel").clicked() {
                    task.cancel.store(true, Ordering::Relaxed);
                }
            }
        });
        if stale && !busy {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                "Detection settings changed since the preview: click Refresh preview to see \
                 their effect.",
            );
        }
        ui.add_space(6.0);
    }

    fn results(&mut self, ui: &mut egui::Ui, settings: &Settings) -> Option<BatchAction> {
        if self.scans.is_empty() {
            ui.centered_and_justified(|ui| {
                let text = if self.folder.is_none() {
                    "Choose a folder containing your flatbed scans.\n\nThe photos from each \
                     scan are saved to a \"splits\" folder inside it,\nnamed like \
                     <scan name>-split1.jpg, <scan name>-split2.jpg, …"
                } else {
                    "No scans were found in this folder."
                };
                ui.label(egui::RichText::new(text).size(16.0).weak());
            });
            return None;
        }

        // Summary of what a run would do.
        let total = self.scans.len();
        let included = self.scans.iter().filter(|s| s.include).count();
        let analysed = self
            .scans
            .iter()
            .filter(|s| s.include && matches!(s.analysis, Analysis::Done(_) | Analysis::Failed(_)))
            .count();
        let photos = self.planned_photo_count();
        let problems = self.problem_count();
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("{total} scan{}", plural(total)));
            if included < total {
                ui.label(format!("({included} selected)"));
            }
            ui.label("·");
            if analysed == included {
                ui.strong(format!("{photos} photo{} will be saved", plural(photos)));
            } else {
                ui.label(format!(
                    "{photos} photo{} found so far ({analysed} of {included} scans previewed)",
                    plural(photos)
                ));
            }
            if let Some(dir) = &self.output_dir {
                ui.weak(format!("to {}", dir.display()));
            }
            if problems > 0 {
                ui.label("·");
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    format!("⚠ {problems} scan{} to check", plural(problems)),
                );
            }
            if self.skipped_outputs > 0 {
                ui.label("·");
                ui.weak(format!(
                    "{} split photo file{} ignored",
                    self.skipped_outputs,
                    plural(self.skipped_outputs)
                ))
                .on_hover_text(
                    "Files named like <name>-split<N> look like photos already split out by \
                     this app, so they are not treated as scans.",
                );
            }
        });
        ui.weak("Hover over a scan to see it larger. Untick scans to leave them out.");
        ui.separator();

        let output_dir = self.output_dir.clone();
        let task_kind = self.task.as_ref().map(|t| t.kind);
        let mut action = None;
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // Lay the cards out in as many columns as fit. (Frames only know
                // their size after being drawn, so egui can't wrap them itself.)
                let gap = 10.0;
                let card_outer = CARD_WIDTH + 2.0 * CARD_FRAME_MARGIN;
                let columns = ((ui.available_width() + gap) / (card_outer + gap))
                    .floor()
                    .max(1.0) as usize;
                ui.spacing_mut().item_spacing = Vec2::splat(gap);
                for row in self.scans.chunks_mut(columns) {
                    ui.horizontal_top(|ui| {
                        for entry in row {
                            if let Some(a) =
                                scan_card(ui, entry, output_dir.as_deref(), settings, task_kind)
                            {
                                action = Some(a);
                            }
                        }
                    });
                }
            });
        action
    }
}

/// One scan in the preview grid.
fn scan_card(
    ui: &mut egui::Ui,
    entry: &mut ScanEntry,
    output_dir: Option<&Path>,
    settings: &Settings,
    task: Option<TaskKind>,
) -> Option<BatchAction> {
    let mut action = None;
    let warn = ui.visuals().warn_fg_color;
    let error = ui.visuals().error_fg_color;
    egui::Frame::group(ui.style())
        .inner_margin(CARD_FRAME_MARGIN)
        .show(ui, |ui| {
            ui.set_width(CARD_WIDTH);
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.add_enabled(
                        task.is_none(),
                        egui::Checkbox::without_text(&mut entry.include),
                    )
                    .on_hover_text("Include this scan in the batch.");
                    ui.add(
                        egui::Label::new(egui::RichText::new(file_name(&entry.path)).strong())
                            .truncate(),
                    )
                    .on_hover_text(entry.path.display().to_string());
                });

                // The scan with the photos that were found outlined and numbered.
                let (rect, response) = ui
                    .allocate_exact_size(Vec2::new(CARD_WIDTH, CARD_IMAGE_HEIGHT), Sense::hover());
                let painter = ui.painter_at(rect);
                match &entry.analysis {
                    Analysis::Done(preview) => {
                        paint_preview(&painter, rect, preview, entry.include, 13.0);
                        response.on_hover_ui(|ui| {
                            let (r, _) = ui
                                .allocate_exact_size(Vec2::splat(HOVER_IMAGE_SIZE), Sense::hover());
                            paint_preview(ui.painter(), r, preview, entry.include, 20.0);
                        });
                    }
                    other => {
                        painter.rect_filled(rect, 4.0, ui.visuals().extreme_bg_color);
                        let (text, color) = match other {
                            Analysis::Queued => {
                                ("Waiting…".to_string(), ui.visuals().weak_text_color())
                            }
                            Analysis::Failed(_) => ("Could not read this scan".into(), error),
                            _ => ("Not previewed yet".into(), ui.visuals().weak_text_color()),
                        };
                        painter.text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            text,
                            egui::FontId::proportional(14.0),
                            color,
                        );
                    }
                }

                // What will happen to this scan.
                if !entry.include {
                    ui.weak("Left out of the batch.");
                }
                match &entry.analysis {
                    Analysis::Done(p) => {
                        let n = p.regions.len();
                        if n == 0 {
                            ui.colored_label(warn, "⚠ No photos found").on_hover_text(
                                "Try lowering the background tolerance, or open the scan in \
                                 the Single Scan tab.",
                            );
                        } else if let Some(dir) = output_dir {
                            let first = file_name(&splitter::output_path(&entry.path, dir, 1));
                            let text = if n == 1 {
                                format!("1 photo → {first}")
                            } else {
                                let last = file_name(&splitter::output_path(&entry.path, dir, n));
                                format!("{n} photos → {first} … {last}")
                            };
                            let all: Vec<String> = (1..=n)
                                .map(|k| file_name(&splitter::output_path(&entry.path, dir, k)))
                                .collect();
                            ui.add(egui::Label::new(text).truncate())
                                .on_hover_text(all.join("\n"));
                        }
                        if p.settings != *settings {
                            ui.weak("(preview made with different settings)");
                        }
                        if p.existing > 0 && entry.outcome.is_none() {
                            ui.colored_label(
                                warn,
                                format!(
                                    "⚠ Replaces {} existing file{}",
                                    p.existing,
                                    plural(p.existing)
                                ),
                            );
                        }
                    }
                    Analysis::Failed(e) => {
                        ui.colored_label(error, e);
                    }
                    _ => {}
                }
                if entry.name_clash {
                    ui.colored_label(warn, "⚠ Same name as another scan")
                        .on_hover_text(
                            "Another scan in this folder has the same name (with a different \
                         extension), so their photos would overwrite each other. Rename one \
                         of them.",
                        );
                }
                match &entry.outcome {
                    Some(Ok(k)) => {
                        ui.colored_label(
                            Color32::from_rgb(80, 200, 120),
                            format!("✔ Saved {k} photo{}", plural(*k)),
                        );
                    }
                    Some(Err(e)) => {
                        ui.colored_label(error, format!("✖ {e}"));
                    }
                    None if task == Some(TaskKind::Run) && entry.include => {
                        ui.weak("Waiting to be split…");
                    }
                    None => {}
                }

                if ui
                    .add_enabled(task.is_none(), egui::Button::new("Open in Single Scan"))
                    .on_hover_text(
                        "Fine-tune this scan (rotate, split or skip photos) in the Single Scan \
                     tab. Its photos are saved to the same output folder.",
                    )
                    .clicked()
                {
                    let output_dir = output_dir.map(Path::to_path_buf).unwrap_or_else(|| {
                        batch::default_output_dir(entry.path.parent().unwrap_or(Path::new(".")))
                    });
                    action = Some(BatchAction::OpenInSingleScan {
                        scan: entry.path.clone(),
                        output_dir,
                    });
                }
            });
        });
    action
}

/// Draw a scan thumbnail fitted into `rect`, with its photos outlined.
fn paint_preview(
    painter: &egui::Painter,
    rect: Rect,
    preview: &Preview,
    include: bool,
    font_size: f32,
) {
    let tex = preview.texture.resolution_vec2();
    let scale = (rect.width() / tex.x).min(rect.height() / tex.y);
    let image_rect = Rect::from_center_size(rect.center(), tex * scale);
    let tint = if include {
        Color32::WHITE
    } else {
        Color32::from_gray(90)
    };
    painter.image(
        preview.texture.id(),
        image_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        tint,
    );
    let sx = image_rect.width() / preview.scan_size.0 as f32;
    let sy = image_rect.height() / preview.scan_size.1 as f32;
    let to_screen = |(x, y): (f64, f64)| {
        Pos2::new(
            image_rect.min.x + x as f32 * sx,
            image_rect.min.y + y as f32 * sy,
        )
    };
    let color = if include {
        OUTLINE_COLOR
    } else {
        Color32::from_gray(140)
    };
    for (k, region) in preview.regions.iter().enumerate() {
        let pts: Vec<Pos2> = region.corners().into_iter().map(to_screen).collect();
        painter.add(Shape::closed_line(pts, Stroke::new(2.0, color)));
        draw_badge(
            painter,
            to_screen(region.center),
            (k + 1).to_string(),
            color,
            font_size,
        );
    }
}

/// How many of a scan's `n` output files already exist in `output_dir`.
fn count_existing(scan: &Path, output_dir: Option<&Path>, n: usize) -> usize {
    output_dir.map_or(0, |dir| {
        (1..=n)
            .filter(|&k| splitter::output_path(scan, dir, k).exists())
            .count()
    })
}

fn plural(n: usize) -> &'static str {
    if n == 1 { "" } else { "s" }
}
