# Biocounter

A lightweight, CPU-only desktop application for **counting *Trypanosoma cruzi* infections in COLO-680N host cells** from fluorescence microscopy images.

It automates the tedious counting step (nuclei, individual amastigotes even in dense 24 hpi clusters, and flagellated trypomastigotes) and provides a **fast visual verification interface** so a biologist can confirm tricky infection calls in seconds and export directly to a formatted Excel workbook.

---

## Features

- **Automatic Nuclei Counting (`CH1`):** Corrects microscope lens vignetting (recovering dim corner nuclei), splits touching nuclei, and automatically excludes cells partially cut off at the image borders.
- **Automatic Parasite Counting & Flagellum Detection (`CH2`):** Separates compact round **amastigotes** from flagellated **trypomastigotes**, splits dense 24 hpi intracellular clusters into individual parasites, and works regardless of fluorophore color (green GFP/FITC or red mCherry/RFP).
- **Conservative Infection Assignment:** Links amastigotes to their nearest interior host nucleus while avoiding false-positive "over-infections" and flagging borderline parasites with a dashed white ring for quick visual review.
- **Interactive Verification GUI:** Zoom/pan, toggle `CH1`/`CH2`/`CH4` views, boost channel brightness, right-click radial actions to reclassify, exclude, discard, lock or delete marks, undo (`Ctrl+Z`), and save/resume work anytime.
- **Formatted Excel Export (`.xlsx`):** Produces one sheet per experimental condition (`Nº amas`, `Nº tripos`, `Total`, `Uninfected`, `With 1 ama`, `With 2 or more ama`, `Total Cells`, `% Infected`, `Amas / Inf. Cell`, live Excel formulas, and optional side-by-side `Foto original` + `Conteo` images) plus a cross-condition `Summary` sheet.
- **Runs on a Standard Windows Laptop:** Pure traditional computer vision on CPU (~1 second per image; no GPU required).

---

## 1. How to Organize Your Microscopy Images

Place your exported microscope `.tif` images in a folder (subfolders for experimental conditions are supported automatically).

Each field of view needs at least **`CH1`** and **`CH2`** as separate TIFF channels (`CH4` merged image is optional and visualization-only — if absent, the app merges `CH1` + `CH2` automatically for display):
- **`*_CH1.tif`** — Host cell nuclei (e.g., DAPI / Hoechst) — **quantitative**
- **`*_CH2.tif`** — *Trypanosoma cruzi* parasites — **quantitative**
- **`*_CH4.tif`** — Merged composite image *(optional; visualization only, never used for counting)*

Fused or composite RGB images (a single JPG/PNG/RGB image containing all channels) are **not currently accepted as quantitative input**: acquire `CH1` and `CH2` separately. The planned policy is an explicit opt-in experimental importer with heuristic channel separation and an uncertainty warning; it will not replace separate-channel acquisition or be treated as first-class input.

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
Download **`Biocounter.exe`** from GitHub Releases (or build it via `just build windows` / `scripts\build_windows.bat`) and double-click it directly — no extraction or Python installation required.
> **Note (Windows SmartScreen):** Because this is an internal lab tool without a commercial code-signing certificate, Windows may show *"Windows protected your PC"*. Click **More info** → **Run anyway**.

### Option B — Running from Source (Windows / Linux / macOS)
Requires **Python 3.11, 3.12, or 3.13** (we recommend [uv](https://docs.astral.sh/uv/getting-started/installation/) for one-command setup).

#### Using `uv` (recommended)
```bash
git clone <REPO_URL>
cd biocounter
uv sync --python 3.12 --extra gui
```
Launch the desktop app:
```bash
# Windows (PowerShell / Command Prompt)
.venv\Scripts\biocounter.exe

# Linux / macOS
.venv/bin/biocounter
```

#### Using standard `pip` (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[gui]"
.venv\Scripts\biocounter.exe
```

### Building the Windows `.exe` Yourself
On a Windows machine with [just](https://github.com/casey/just) and Python 3.11–3.13 (or `uv`) installed:
```bash
just build windows           # fast incremental build (reuses .venv-build cache)
just build windows --clean   # clean rebuild from scratch
```
This builds a single standalone executable at `dist/Biocounter.exe` using `packaging/Biocounter.spec` and a dedicated lean `uv` build environment (`.venv-build`).
You can also double-click or run `scripts\build_windows.bat` directly.

To validate and publish a GitHub release (clean tree, pushed commits, new version, tests, Windows build):
```bash
just release-check       # preflight checks only
just release --dry-run   # preflight + tests + build without publishing
just release             # tag, push tag, and publish GitHub release
```

---

## 3. Step-by-Step Guide (Inside the App)

### Step 1 — Load & Auto-Count a Folder
1. Click **Open Folder & Auto-Count** in the top toolbar.
2. Select the top-level experiment folder (e.g., `my_experiment/`).
3. Wait for the progress bar to finish (~1–2 seconds per image on a normal CPU laptop).

### Step 2 — Visually Verify & Correct Infections
Select any image in the left-hand list to inspect it in the center viewer. The **Review** and **Counts** panels stay in sync with that field; counts refresh after recalculation.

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

#### Radial Actions & Shortcuts
Right-click a nucleus, parasite, empty image area or overlap to open the radial actions menu. **Left-click** an action to choose it; the chosen action stays **armed** (the cursor shows its icon) until you press **`Esc`** or choose another action. Apply an armed action with a **Left-click** on its target.

| Action | Shortcut / Mouse |
|---|---|
| **Review / select** *(default mode)* | `Shift+R`; **Left-click** selects a nucleus or parasite and opens its radial actions on **Right-click** |
| **Lasso-select marks** | Hold **left Shift** and drag with the **left mouse button**. Release the mouse button to select marks whose centers are inside the loop, then **Right-click** to open actions for the whole selection. `Esc` clears the selection. |
| **Nuclei contour tool** | `N`: **Left-click** inside an active nucleus to edit its contour, outside active nuclei to draw a new contour, or on an active contour edge to insert a vertex; **drag** a vertex to move it, drag between two nuclei to merge; **Enter** or click the start point closes a contour; **`Esc`** cancels |
| **Draw or edit an estimated territory** | In CH1 or Combined, right-click an interior nucleus and choose **Territory** to draw, or **Edit territory** to edit. Click an edge to insert a vertex, drag to move it, or press `X` to remove it. Choose **Delete territory** to remove only the territory. |
| **Move a parasite** | Choose **Move** from its radial menu, then **Left-click** its new center (or drag it when the move tool is active) |
| **Switch parasite class** | Right-click it and choose **Switch to amastigote / trypomastigote / extracellular** |
| **Add a parasite** | Right-click empty image area and choose **Add amastigote / trypomastigote / extracellular here**, or press `4` / `5` / `6` and click the image |
| **Assign / unassign amastigotes** | In Combined view (`3`), choose **Assign** (`A`) then click the target nucleus, or choose **Unassign** (`Shift+A`). Both also work from the lasso menu; one `Ctrl+Z` undoes a group action. |
| **Exclude a nucleus** | Choose **Exclude** (`E`) or press `E` then click the nucleus; repeat to remove the exclusion |
| **Discard / restore a detection** | Choose **Discard** (`D`) then click the nucleus or parasite; discarded marks stay visible and can be restored by repeating **D** |
| **Lock / unlock a mark** | Choose **Lock** (`K`); in the CH1 nuclei view `K` locks nucleus geometry, in the combined view it locks the nucleus and its owned parasites |
| **Delete an added mark** | Choose **Delete** (`Del`) or press `Del` then click a nucleus or parasite you added manually; detector marks are discarded, not deleted |
| **Undo last edit** | `Ctrl+Z` (or the **Undo** button; undo is per field) |
| **Recalculate counts** | `R` or the **Recalculate** button; **Auto recalculate** runs after 8 edits or 1.5 s and pauses during gestures/menus |
| **Zoom in / out** | Mouse scroll wheel (anchored at the cursor) |
| **Pan image** | Hold **Space** + Left-Drag, or Middle-Click Drag |
| **Fit image to window / actual size** | `F` fits; `Shift+F` shows 1:1 pixels |
| **Marks visibility / loupe** | Tap `V` to hide or show overlays; hold `V` for a magnifier lens without marks |
| **Switch channels** | View dropdown or `1` CH1 nuclei, `2` CH2 parasites, `3` CH4 combined |
| **Boost dim signal** | **CH1 Gain** and **CH2 Gain** sliders (50–350%, default 100%; display-only, does not alter image data) |
| **Overlays** | `L` toggles parasite-to-nucleus links; `S` toggles the segmented border of the selected nucleus |
| **Mark Reviewed & jump to next** | Click **Mark Reviewed & Next** or press `Ctrl+Enter`; use `←` / `→` to browse fields |
| **Save / Export / Close** | `Ctrl+S` saves the session; `Ctrl+E` exports Excel; `Esc` cancels the active gesture/menu or an active batch; closing prompts for unsaved changes |

**Recalculate links** updates automatic associations for selected parasites, using
the whole field to find possible hosts. `R` still recalculates the entire field.
**Redetect area** runs detection for the displayed channel (both channels in
Combined) and updates marks inside the lasso, even if it encloses no marks yet.
Both read the current Parameters panel values without applying channel settings
to the whole field. They record the association settings for later recalculations,
preserve locks and manual edits and take one `Ctrl+Z` to undo.

If your loop also contains a nucleus, select the parasites in CH2 first and
switch to Combined to assign them.

If two nuclei were detected as one, discard the merged detection, then use `N`
to draw two separate contours in its place. To restore the original, first
remove or discard any replacements that overlap it.

A nucleus can have one estimated territory or none. It must enclose the entire
nucleus without covering any other active nucleus. A territory affects automatic
assignment when you recalculate; it does not change the nuclear contour.
Discarding a nucleus suspends its territory until the nucleus is restored.
Older territories that break these rules are kept for editing but do not affect
recalculation until repaired.

> **Tip:** Remember that cells partially cut off by the image borders are automatically excluded (along with their surrounding parasites) so `% Infected` stays unbiased.

### Step 3 — Auto-Save & Manual Save Anytime
- **Automatic backup:** The app **auto-saves every 10 minutes** (and on window close) whenever you have unsaved edits—writing a sidecar `<session>.autosave.json` file when working from a named session (never overwriting the named session file), or `biocounter_autosave.json` in your application data folder when no session file is named.
- Press **`Ctrl + S`** (or click **Save Session**) anytime to save a named `.json` session file containing all counts, manual corrections and review decisions.
- Later, click **Load Session** to resume exactly where you left off.

### Step 4 — Export Results to Excel
1. Press **`Ctrl + E`** (or click **Export Excel (.xlsx)**). Pending review edits are resolved before the export snapshot is taken.
2. Choose a filename (e.g., `experiment_results.xlsx`).
3. Choose whether to embed side-by-side **Original + Annotated (`Conteo`)** images inside the Excel sheets:
   - **Yes:** Full visual report (larger file, takes ~20–60s for 100+ images).
   - **No:** Fast, lightweight tables-only workbook (instant).

---

## 4. Adjusting Detection Parameters (New Microscopes / Stains)

If a future experiment has noticeably dimmer or brighter fluorescence:
1. Open the **Parameters** tab on the right-hand panel.
2. Adjust thresholds (for example, lower **SNR threshold** to catch dimmer nuclei, or adjust **Min peak intensity** / **Flagellum tail len** for parasites).
3. Click **Apply Parameters to Current Image** to rerun only the affected detection channels and recalculate associations. **Re-run Auto-Detect** reruns both detection channels. Both actions preserve locks and manual edits, and **Ctrl+Z** undoes the change on the current image.
4. Click **Save Config** to store a reusable `.json` preset for that protocol.

---

## 5. Command-Line Batch Mode (Optional, for Power Users)

You can also auto-count an entire folder headlessly (emitting compact JSON to stdout), save annotated overlay PNGs, save a `.json` session for later GUI review, and export to Excel in one command:

```bash
.venv/bin/biocounter-engine analyze data/ --output results.json --session session.json --excel results.xlsx --overlays-dir visualizations/overlays
```

---

## 6. Architecture (Developers)

Biocounter keeps the headless engine independent of the Qt desktop layer:

- **`biocounter.core`** — generic detection, association, geometry/raster, configuration, storage, evaluation, data-layer codecs and the public API (`biocounter.core.api`). No Qt or profile-specific imports.
- **`biocounter.review`** — review state, merge/recompute service, session v4 storage and generic Excel/overlay export (`biocounter.review.api`).
- **`biocounter.ui`** — PySide6 widgets, canvas and radial editor built over the public core/review APIs. Qt lives only in this package and `biocounter.composition.gui`.
- **`biocounter.profiles.tcruzi`** — the T. cruzi profile: configuration schema/defaults, channel discovery, detection/classification/association strategies, review policy, UI labels/icons/palette, Excel layout hooks and legacy session/data adapters.
- **`biocounter.composition`** — the only layer that wires concrete profiles: `registry.py` (static registry), `engine.py` (headless `biocounter-engine` CLI) and `gui.py` (desktop entrypoint).

`pip install .` installs the headless engine; install the desktop extra with `pip install ".[gui]"`. Import direction and profile isolation are enforced by `tests/test_architecture.py`. The exported Excel workbook and numeric results remain identical to the previous release.

---

## 7. Troubleshooting

- **"No matched CH1/CH2 TIFF pairs found":** Make sure filenames end with `_CH1.tif` and `_CH2.tif` (matching prefixes, e.g., `4hpi_1_CH1.tif` and `4hpi_1_CH2.tif`).
- **Dim nuclei near the corners aren't detected:** Boost **CH1 Gain** to inspect them, then slightly lower **Nuclei → SNR threshold** in the **Parameters** tab and click **Apply Parameters to Current Image**.
- **Excel file is very large:** Choose **No** when asked to embed images in Excel, or use the CLI `--overlays-dir` option to keep overlay PNGs in a separate folder.
- **Running automated tests (developers):**
  ```bash
  QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v
  ```
- **Checking numeric and Excel parity before/after a refactor:**
  ```bash
  python scripts/check_parity.py
  ```
  See `tests/parity/README.md` for the optional real-data suite (`--real-data PATH`), intentional exclusions, and `--update-baseline` workflow.
