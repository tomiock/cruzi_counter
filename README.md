# Cruzi Counter

A lightweight, CPU-only desktop application for **counting *Trypanosoma cruzi* infections in COLO-680N host cells** from fluorescence microscopy images.

It automates the tedious counting step (nuclei, individual amastigotes even in dense 24 hpi clusters, and flagellated trypomastigotes) and provides a **fast visual verification interface** so a biologist can confirm tricky infection calls in seconds and export directly to a formatted Excel workbook.

---

## Features

- **Automatic Nuclei Counting (`CH1`):** Corrects microscope lens vignetting (recovering dim corner nuclei), splits touching nuclei, and automatically excludes cells partially cut off at the image borders.
- **Automatic Parasite Counting & Flagellum Detection (`CH2`):** Separates compact round **amastigotes** from flagellated **trypomastigotes**, splits dense 24 hpi intracellular clusters into individual parasites, and works regardless of fluorophore color (green GFP/FITC or red mCherry/RFP).
- **Conservative Infection Assignment:** Links amastigotes to their nearest interior host nucleus while avoiding false-positive "over-infections" and flagging borderline parasites with a dashed white ring for quick visual review.
- **Interactive Verification GUI:** Zoom/pan, toggle `CH1`/`CH2`/`CH4` views, boost channel brightness, click once to flip a parasite's classification, add/delete missed cells or parasites, undo (`Ctrl+Z`), and save/resume work anytime.
- **Formatted Excel Export (`.xlsx`):** Produces one sheet per experimental condition (`Nº amas`, `Nº tripos`, `Total`, `Uninfected`, `With 1 ama`, `With 2 or more ama`, `Total Cells`, `% Infected`, `Amas / Inf. Cell`, live Excel formulas, and optional side-by-side `Foto original` + `Conteo` images) plus a cross-condition `Summary` sheet.
- **Runs on a Standard Windows Laptop:** Pure traditional computer vision on CPU (~1 second per image; no GPU required).

---

## 1. How to Organize Your Microscopy Images

Place your exported microscope `.tif` images in a folder (subfolders for experimental conditions are supported automatically).

Each field of view needs at least **`CH1`** and **`CH2`** (`CH4` merged image is optional — if absent, the app merges `CH1` + `CH2` automatically):
- **`*_CH1.tif`** — Host cell nuclei (e.g., DAPI / Hoechst)
- **`*_CH2.tif`** — *Trypanosoma cruzi* parasites
- **`*_CH4.tif`** — Merged composite image *(optional)*

### Recommended Folder Structure
```text
my_experiment/
├── MOI10/
│   ├── New/
│   │   ├── 4hpi_1_CH1.tif
│   │   ├── 4hpi_1_CH2.tif
│   │   ├── 4hpi_1_CH4.tif
│   │   ├── 4hpi_2_CH1.tif
│   │   ├── ...
│   │   └── 24hpi_1_CH1.tif
│   └── Old/
│       └── ...
└── MOI20/
    ├── New/
    └── Old/
```
Each unique `Folder + Timepoint` (for example `MOI10-New-4hpi`, `MOI10-Old-24hpi`) automatically becomes its own tab in the exported Excel workbook, with columns `N1, N2, ..., Nk`.

---

## 2. Installation & Launching

### Option A — Windows Standalone App (`.exe`, Easiest for Biologists)
If you received the **`CruziCounter-Windows.zip`** bundle (built via `scripts\build_windows.bat` or GitHub Actions):
1. Right-click `CruziCounter-Windows.zip` → **Extract All...** to a folder on your PC (e.g., `Desktop\CruziCounter`).
2. Open the extracted `CruziCounter` folder and double-click **`CruziCounter.exe`**.
   > **Note (Windows SmartScreen):** Because this is an internal lab tool without a commercial code-signing certificate, Windows may show *"Windows protected your PC"*. Click **More info** → **Run anyway**.

### Option B — Running from Source (Windows / Linux / macOS)
Requires **Python 3.11, 3.12, or 3.13** (we recommend [uv](https://docs.astral.sh/uv/getting-started/installation/) for one-command setup).

#### Using `uv` (recommended)
```bash
git clone <REPO_URL>
cd cruzi-counter
uv sync --python 3.12
```
Launch the desktop app:
```bash
# Windows (PowerShell / Command Prompt)
.venv\Scripts\cruzi-counter.exe

# Linux / macOS
.venv/bin/cruzi-counter
```

#### Using standard `pip` (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\pip install -e .
.venv\Scripts\cruzi-counter.exe
```

### Building the Windows `.exe` Yourself
On a Windows machine with Python 3.12 (or `uv`) installed, double-click or run:
```bat
scripts\build_windows.bat
```
When finished, share the entire **`dist\CruziCounter\`** folder (zipped) with the biologist.

---

## 3. Step-by-Step Guide (Inside the App)

### Step 1 — Load & Auto-Count a Folder
1. Click **Open Folder & Auto-Count** in the top toolbar.
2. Select the top-level experiment folder (e.g., `my_experiment/`).
3. Wait for the progress bar to finish (~1–2 seconds per image on a normal CPU laptop).

### Step 2 — Visually Verify & Correct Infections
Select any image in the left-hand list to inspect it in the center viewer.

#### Color Legend on the Image
| Visual Marker | Meaning |
|---|---|
| **Blue ring** | Uninfected host cell nucleus |
| **Red ring** | Infected cell with **1 amastigote** |
| **Magenta ring** | Infected cell with **2 or more amastigotes** |
| **Red dot + red line** | **Amastigote** linked to its host nucleus |
| **Yellow `X` (`T1`, `T2`, ...)** | **Trypomastigote** (flagellated — not counted as infection) |
| **Orange circle** | Extracellular / floating parasite, or parasite near a border-excluded cell |
| **Dashed white ring** | **Borderline parasite** — flagged for quick human verification |

#### Editing Tools & Shortcuts
| Action | Shortcut / Mouse |
|---|---|
| **Verify / Move** *(default tool)* | Press `V`: **Left-Click** a parasite to cycle (`Amastigote` → `Trypomastigote` → `Extracellular`), or **Left-Click & Drag** any parasite or nucleus to move it |
| **Re-link Parasite to a Different Cell** | Press `L`, then **Click-and-Drag** (or **Click** parasite, then **Click** target nucleus); press `Esc` to cancel |
| **Resize Any Nucleus Radius** | Hover over the nucleus and use **`Ctrl + Scroll Wheel`** (or press **`[`** to shrink / **`]`** to grow) |
| **Add missed Nucleus** | Press `N`, then **Click-and-Drag** outward to draw its exact radius (or single-click for default size) |
| **Add missed Amastigote** | Press `A`, then **Left-Click** on the parasite |
| **Add missed Trypomastigote** | Press `T`, then **Left-Click** on the parasite |
| **Delete** any false-positive parasite or nucleus | **Right-Click** on it (or press `X` and Left-Click) |
| **Undo last edit** | `Ctrl + Z` |
| **Zoom in / out** | Mouse scroll wheel |
| **Pan image** | Hold `Shift` + Left-Drag (or Middle-Click Drag) |
| **Fit image to window** | `F` |
| **Switch channels / boost dim signal** | Use the **View** dropdown (`Merged CH4` / `Nuclei CH1` / `Parasites CH2`) and **CH1 / CH2 Gain** sliders at the bottom |
| **Mark image Reviewed & jump to next** | `Space` (or use `←` / `→` arrow keys to browse) |

> **Tip:** Remember that cells partially cut off by the image borders are automatically excluded (along with their surrounding parasites) so `% Infected` stays unbiased.

### Step 3 — Auto-Save & Manual Save Anytime
- **Automatic backup:** The app **auto-saves every 10 minutes** (and on window close) whenever you have unsaved edits—writing a sidecar `<session>.autosave.json` file when working from a named session (never overwriting the named session file), or `cruzi_autosave.json` in your application data folder when no session file is named.
- Press **`Ctrl + S`** (or click **Save Session**) anytime to save a named `.json` session file containing all counts and manual corrections.
- Later, click **Load Session** to resume exactly where you left off.

### Step 4 — Export Results to Excel
1. Press **`Ctrl + E`** (or click **Export Excel (.xlsx)**).
2. Choose a filename (e.g., `experiment_results.xlsx`).
3. Choose whether to embed side-by-side **Original + Annotated (`Conteo`)** images inside the Excel sheets:
   - **Yes:** Full visual report (larger file, takes ~20–60s for 100+ images).
   - **No:** Fast, lightweight tables-only workbook (instant).

---

## 4. Adjusting Detection Parameters (New Microscopes / Stains)

If a future experiment has noticeably dimmer or brighter fluorescence:
1. Open the **Parameters** tab on the right-hand panel.
2. Adjust thresholds (for example, lower **SNR threshold** to catch dimmer nuclei, or adjust **Min peak intensity** / **Flagellum tail len** for parasites).
3. Click **Apply Parameters to Current Image** to preview immediately.
4. Click **Save Config** to store a reusable `.json` preset for that protocol.

---

## 5. Command-Line Batch Mode (Optional, for Power Users)

You can also auto-count an entire folder headlessly, save annotated overlay PNGs, save a `.json` session for later GUI review, and export to Excel in one command:

```bash
.venv/bin/cruzi-batch data/ -o results.xlsx --session session.json --overlays-dir visualizations/overlays
```
Add `--no-images` to skip embedding images inside the Excel file.

---

## 6. Troubleshooting

- **"No matched CH1/CH2 TIFF pairs found":** Make sure filenames end with `_CH1.tif` and `_CH2.tif` (matching prefixes, e.g., `4hpi_1_CH1.tif` and `4hpi_1_CH2.tif`).
- **Dim nuclei near the corners aren't detected:** Boost **CH1 Gain** to inspect them, then slightly lower **Nuclei → SNR threshold** in the **Parameters** tab and click **Apply Parameters to Current Image**.
- **Excel file is very large:** Choose **No** when asked to embed images in Excel, or use the CLI `--overlays-dir` option to keep overlay PNGs in a separate folder.
- **Running automated tests (developers):**
  ```bash
  QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v
  ```
