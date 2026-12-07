# Photo Splitter

Digitise old photo albums quickly: lay several photos on a flatbed scanner, scan
the whole bed in one go, and Photo Splitter cuts the scan into individual photos.
Each photo is automatically **found**, **straightened** (deskewed) and
**cropped**, then saved into a folder of your choice.

## Usage

```bash
cargo run --release
```

The app has two tabs: **Single Scan** for one scan at a time, with full control over
each photo, and **Batch** for a whole folder of scans.

### Single Scan

1. Click **Choose scan…** (or drag an image onto the window) and pick the full-bed scan.
2. The detected photos are outlined and numbered on the scan preview, and listed on
   the right.
3. Photos that are sideways or upside down are turned the right way up automatically
   when they show faces (see below). Rotate any others with **Rotate left/right**,
   or untick photos you don't want. If a card shows two or more photos that were
   detected as one, click **✂ Split** on it (see below).
4. **Output folder** defaults to a `<scan name>-split` folder next to the scan;
   click **Choose folder…** to pick another one.
5. Click **Save**. Photos are written as `<scan name>-split1.jpg`,
   `<scan name>-split2.jpg`, … in reading order (top to bottom, left to right).

### Batch

1. Click **Choose folder…** (or drag a folder onto the window) and pick a folder of
   scans. Scans directly in that folder are used; subfolders are not searched.
2. **Output folder** defaults to a `splits` folder inside it. Photos get the same
   names as in Single Scan: `<scan name>-split1.jpg`, `<scan name>-split2.jpg`, …
3. A **preview** of every scan is made automatically, without saving anything. Each
   scan shows as a card with the photos found outlined and numbered (hover over a card
   for a larger view), and the files it will produce. A summary line totals the photos
   that will be saved and the scans that need checking. Problems are flagged on the
   cards:
   - no photos found, or a file that can't be read,
   - two scans with the same name (e.g. `page1.jpg` and `page1.jpeg`), whose photos
     would overwrite each other,
   - existing files in the output folder that will be replaced.
4. Untick scans to leave them out. To adjust a scan by hand (rotate, split or skip
   photos), click **Open in Single Scan**: it opens in the other tab, saving to the
   same output folder.
5. Click **▶ Split N scans** to process them all. A progress bar shows how far it
   has got, and **Cancel** stops after the current scan.

Detection settings are shared by both tabs. In the Batch tab, changing them doesn't
redo the preview automatically; click **Refresh preview** to see their effect.

The Batch tab doesn't auto-rotate photos yet, so check the results; scans with
sideways photos can be redone in Single Scan.

### Output format

The output format matches the input (JPEG at quality 95, PNG, TIFF or BMP; other
formats are saved as PNG). 16-bit scans stay 16-bit when saved as PNG or TIFF.

### Tips for scanning

- Leave a gap (about 1 cm / ½ inch is plenty) between photos so white background shows between them.
- Keep the scanner lid closed so the background is uniformly white.
- Photos don't need to be placed straight; the skew is corrected automatically.
- Photos can be placed sideways or upside down: in the Single Scan tab those with
  faces are turned upright automatically; turn the others with the rotate buttons.

### Auto-rotation (Single Scan tab)

With **Auto-rotate sideways photos** on (the default), each photo is searched for faces
in all four orientations after it is found. Face detectors recognise upright faces best,
so each face votes for the orientation in which it looks most like a face. Each photo's
card says what happened:

- **↻ Auto-rotated 90° clockwise / 180° / 90° counterclockwise:** it was turned.
- **✔ Faces are upright:** it was already the right way up.
- **No faces to check orientation by:** landscapes, objects, or faces too small, dark
  or turned away. These are left as placed, so check them yourself.

A photo is only turned when the evidence is clear. Turning an upright photo the
wrong way would be worse than leaving a sideways one for you to fix. Photos you rotate
by hand are never changed, and unticking the option puts every other photo back the
way it was placed. Checking takes well under a second per photo and happens in the
background after the photos appear.

Two face detectors are used. [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet),
a small neural network ([MIT](assets/face_detection_yunet_2023mar.LICENSE)), run with the
[`tract`](https://github.com/sonos/tract) inference engine, finds small, faded and
partly turned faces. When it finds nothing clear, the older SeetaFace frontal detector
([BSD 2-Clause](assets/seeta_fd_frontal_v1.0.LICENSE), via the `rustface` crate) is asked
too. On a test set of 111 scanned family snapshots, each placed all four ways, 91 photos
were turned upright from every placement and none were turned the wrong way; the rest
had no faces or only tiny or turned-away ones.

### Photos lying very close together

Photos with only a hairline of background between them can be detected as one.
Photo Splitter handles this in two ways:

- **Automatically:** every detected photo is examined again at a much higher
  resolution, and split when it clearly consists of separate rectangular photos.
  At 600 dpi this separates photos with gaps down to about 20 px (≈1 mm). It can be
  turned off with the **Split photos lying close together** setting.
- **Manually:** **✂ Split** on a photo's card searches that photo alone at full
  detail and, if needed, with progressively higher background tolerance, so even
  very thin or greyish gaps are found. The new photos are numbered in reading
  order with the rest. If nothing is found, the photo is left unchanged.

### Detection settings

If a photo is missed or the crop isn't right, open **Detection settings**. Photos are
re-detected as soon as you release a slider: the outlines on the scan flash, and the
status bar says what changed (more or fewer photos, updated crops, or no change).
Re-detecting resets any rotations and skipped photos.

| Setting | What it does |
|---|---|
| Background tolerance | How different from the white bed a pixel must be to count as photo. Lower it if light photos are missed; raise it if background specks are picked up. |
| Minimum photo size | Ignore blobs smaller than this percentage of the scan (dust, hair). |
| Extra edge crop | Shave this percentage off every edge to remove edge shadows or ragged borders. |
| Split photos lying close together | Look inside each detected photo for several photos separated by only a thin gap (on by default). |

## Command line

```bash
photosplitter scan.jpg                            # open the GUI with the scan loaded
photosplitter scans/                              # open the GUI on the Batch tab
photosplitter --batch scan.jpg [output-folder]    # split one scan without the GUI
photosplitter --batch scans/ [output-folder]      # split a folder (default: scans/splits)
photosplitter --batch --tolerance 20 --edge-crop 1 scan.jpg
```

## How it works

1. The scan is box-averaged down to ~1200 px for fast, noise-free detection.
2. The background colour is estimated from the brightness histogram.
3. Pixels that differ from the background in colour, or that sit on a sharp
   brightness edge (so white-bordered prints and bright skies are still outlined),
   are marked as photo. The mask is cleaned with a morphological closing and
   enclosed holes are filled.
4. Each connected blob's convex hull gives a minimum-area rotated rectangle
   (rotating calipers): its position, size and skew. Blobs that are too small,
   too thin or not rectangular (dust, lid shadows) are discarded.
5. Each photo's area is searched again at a finer resolution with less gap
   bridging; if it breaks into several clean rectangles that cover it, those
   replace it.
6. Each photo is resampled from the full-resolution scan with bilinear
   interpolation into an upright image. Each edge is then refined to the sharp
   paper edge, which drops leftover background and soft shadows, and the optional extra crop is applied.

## Building

Requires a recent stable Rust toolchain (edition 2024). On Linux the GUI needs the
usual desktop libraries (X11/Wayland, `libxkbcommon`, EGL/Vulkan drivers), and the
file dialogs use the XDG desktop portal.

```bash
cargo build --release
cargo test --release
```
