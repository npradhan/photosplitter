// Hide the console window on Windows release builds (it's a GUI app).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod batch;
mod batch_tab;
mod orientation;
mod splitter;

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--batch") => return run_cli(&args[1..]),
        Some("-h" | "--help") => {
            print_usage();
            return Ok(());
        }
        _ => {}
    }
    // `photosplitter <scan>` (e.g. "Open with…" or dropping a file on the app
    // icon) opens the GUI with that scan already loaded.
    let initial_scan = args.first().map(PathBuf::from);

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Photo Splitter")
            .with_inner_size([1200.0, 800.0])
            .with_min_inner_size([700.0, 450.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "Photo Splitter",
        options,
        Box::new(|cc| Ok(Box::new(app::PhotoSplitterApp::new(cc, initial_scan)))),
    )?;
    Ok(())
}

/// Headless mode: `photosplitter --batch [options] <scan image> [output folder]`.
fn run_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut settings = splitter::Settings::default();
    let mut positional = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let mut value = |name: &str| -> Result<f32, Box<dyn std::error::Error>> {
            let v = iter.next().ok_or_else(|| format!("{name} needs a value"))?;
            Ok(v.parse()
                .map_err(|_| format!("Invalid value for {name}: {v}"))?)
        };
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--tolerance" => settings.tolerance = value(arg)?,
            "--min-size" => settings.min_area_percent = value(arg)?,
            "--edge-crop" => settings.edge_trim_percent = value(arg)?,
            "--no-auto-split" => settings.auto_split = false,
            a if a.starts_with("--") => return Err(format!("Unknown option {a}").into()),
            _ => positional.push(arg.clone()),
        }
    }
    if positional.is_empty() || positional.len() > 2 {
        print_usage();
        return Err("Expected a scan image and optionally an output folder.".into());
    }
    let input = PathBuf::from(&positional[0]);
    if input.is_dir() {
        return run_cli_folder(&input, positional.get(1).map(PathBuf::from), &settings);
    }
    let output_dir = positional
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| app::default_output_dir(&input));

    let source = splitter::Source::load(&input)?;
    let detection = splitter::detect(&source, &settings);
    if detection.regions.is_empty() {
        return Err("No photos found in the scan.".into());
    }
    std::fs::create_dir_all(&output_dir)?;
    for (i, region) in detection.regions.iter().enumerate() {
        let photo = splitter::extract(&source, region, &detection.background, &settings);
        let path = splitter::output_path(&input, &output_dir, i + 1);
        splitter::save_image(&photo, &path)?;
        println!(
            "{}  ({}x{}, straightened {:+.2}°)",
            path.display(),
            photo.width(),
            photo.height(),
            -region.angle_degrees()
        );
    }
    Ok(())
}

/// Headless batch: split every scan in `folder`.
fn run_cli_folder(
    folder: &std::path::Path,
    output_dir: Option<PathBuf>,
    settings: &splitter::Settings,
) -> Result<(), Box<dyn std::error::Error>> {
    let output_dir = output_dir.unwrap_or_else(|| batch::default_output_dir(folder));
    let list = batch::list_scans(folder)?;
    if list.scans.is_empty() {
        return Err(format!("No scans found in {}", folder.display()).into());
    }
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let (mut photos, mut failures) = (0, 0);
    batch::for_each_scan(&list.scans, &cancel, |i, source| {
        let scan = &list.scans[i];
        let result = source
            .and_then(|source| batch::process_scan(&source, scan, settings, 64, Some(&output_dir)));
        match result {
            Ok(report) if report.saved.is_empty() => {
                failures += 1;
                eprintln!("{}: no photos found", scan.display());
            }
            Ok(report) => {
                photos += report.saved.len();
                let n = report.saved.len();
                println!(
                    "{}: {n} photo{}",
                    scan.display(),
                    if n == 1 { "" } else { "s" }
                );
            }
            Err(e) => {
                failures += 1;
                eprintln!("{}: {e}", scan.display());
            }
        }
    });
    println!(
        "Saved {photos} photos from {} scans to {}",
        list.scans.len() - failures,
        output_dir.display()
    );
    if failures > 0 {
        return Err(format!("{failures} scan(s) had problems").into());
    }
    Ok(())
}

fn print_usage() {
    let d = splitter::Settings::default();
    println!(
        "Usage:\n  \
           photosplitter [SCAN_IMAGE | FOLDER]\n      \
               Open the graphical interface (optionally with a scan, or a folder\n      \
               of scans in the Batch tab, loaded).\n  \
           photosplitter --batch [OPTIONS] SCAN_IMAGE [OUTPUT_FOLDER]\n      \
               Split a scan without the GUI. The output folder defaults to a\n      \
               '<scan name>-split' folder next to the scan.\n  \
           photosplitter --batch [OPTIONS] FOLDER [OUTPUT_FOLDER]\n      \
               Split every scan in a folder without the GUI. The output folder\n      \
               defaults to a 'splits' folder inside it.\n\n\
         Options:\n  \
           --tolerance N   background colour tolerance, 0-255 (default {})\n  \
           --min-size N    minimum photo size, % of the scan area (default {})\n  \
           --edge-crop N   extra crop on each edge, % of photo size (default {})\n  \
           --no-auto-split don't look for photos lying very close together",
        d.tolerance, d.min_area_percent, d.edge_trim_percent
    );
}
