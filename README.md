# Biocounter

A lightweight, CPU-only desktop application for **counting *Trypanosoma cruzi* infections in COLO-680N host cells** from fluorescence microscopy images.

It automates the tedious counting step (nuclei, individual amastigotes even in dense 24 hpi clusters, and flagellated trypomastigotes) and provides a **fast visual verification interface** so a biologist can confirm tricky infection calls in seconds and export directly to a formatted Excel workbook.

---

## Features

- **Automatic Nuclei Counting (`CH1`):** Corrects microscope lens vignetting (recovering dim corner nuclei), splits touching nuclei, uses the parasite channel (`CH2`) so that parasite DNA and glow are not counted as part of a nucleus or as a nucleus of their own, and automatically excludes cells partially cut off at the image borders. The safe illumination-floor range for uneven fields is configurable (`nuclei_illum_floor`, 0.10–0.50; default 0.22).
- **Automatic Parasite Counting & Flagellum Detection (`CH2`):** Separates compact round **amastigotes** from flagellated **trypomastigotes**, groups spatial clusters, splits dense 24 hpi infections into individual parasites, and works regardless of fluorophore color (green GFP/FITC or red mCherry/RFP). Optional multiplicative illumination compensation is available as an opt-in configuration (`parasite_illumination_compensation`, default off).
- **Cluster-Aware Infection Assignment:** Builds spatial clusters of free amastigotes, assigns a whole cluster to its single nearest valid host nucleus (splitting close ties deterministically), lets you split/merge clusters manually (`S` / `Shift+S`), and flags borderline parasites with a dashed white ring for quick visual review.
- **Interactive Verification GUI:** Per-field remembered zoom/pan, three fixed views (Nuclei `CH1`, Parasites `CH2`, derived `Combined`), per-channel display adjustments (gain, black point, contrast/gamma, sharpening, illumination) in two bottom-left popovers, radial actions to reclassify/exclude/discard/lock/delete marks, cluster contours/links, optional channel tinting, per-photo exclusion, non-destructive `Guardar` / `Guardar como` / autosave, and undo (`Ctrl+Z`).
- **Formatted Excel Export (`.xlsx`):** Produces one sheet per experimental condition (`No. amas`, `No. tripos`, `Total`, `Uninfected`, `With 1 ama` … `With 14 ama`, `With 15+ ama`, `Total Cells`, `% Infected`, `Amas / Inf. Cell`, live Excel formulas, and optional side-by-side `Foto original` + `Conteo` images) plus a cross-condition `Summary` sheet. Photos excluded from analysis are omitted from export.
- **Runs on a Standard Windows Laptop:** Pure traditional computer vision on CPU (~1 second per image; no GPU required).

---

## 1. How to Organize Your Microscopy Images

Place your exported microscope `.tif` images in a folder (subfolders for experimental conditions are supported automatically).

Each field of view needs a **host** channel and a **target** channel as separate TIFF files. Default filenames are **`CH1`** and **`CH2`** (profile aliases such as `CH<n>`, color/fluorophore tokens and configured host/target aliases are also resolved by the T. cruzi profile; ambiguous or duplicate channels are reported instead of guessed). The `Combined` view is derived automatically as the max of host and target; any `*_CH4.tif` files found on disk are ignored. Optional `*_contar.tif` reference files are used only for human ground-truth panels and never enter detection or counts:
- **`*_CH1.tif`** — Host cell nuclei (e.g., DAPI / Hoechst) — **quantitative**
- **`*_CH2.tif`** — *Trypanosoma cruzi* parasites — **quantitative**

Fused or composite RGB images (a single JPG/PNG/RGB image containing all channels) are **not currently accepted as quantitative input**: acquire `CH1` and `CH2` separately. The planned policy is an explicit opt-in experimental importer with heuristic channel separation and an uncertainty warning; it will not replace separate-channel acquisition or be treated as first-class input.

### Recommended Folder Structure
```text
my_experiment/
├── MOI10/
│   ├── New/
│   │   ├── 4hpi_1_CH1.tif
│   │   ├── 4hpi_1_CH2.tif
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
1. Open **File ▾ → Open folder…** in the top bar.
2. Select the top-level experiment folder (e.g., `my_experiment/`).
3. Wait for the progress bar to finish (~1–2 seconds per image on a normal CPU laptop).

### Step 2 — Visually Verify & Correct Infections
Select any image in the left-hand list to inspect it in the center viewer. The **Review** and **Counts** panels stay in sync with that field; counts refresh after recalculation.

#### Color Legend on the Image
| Visual Marker | Meaning |
|---|---|
| **Blue ring** | Uninfected host cell nucleus |
| **Red thick ring** | Infected host cell nucleus (one consistent style for any positive count) |
| **Red centroid-to-host line** | Assignment link: one per spatial cluster, tie sub-cluster, manual split part or assigned singleton; starts at the unweighted member-centroid and ends at the host nucleus center; subdued gray for discarded/excluded host, dashed for border-out, none for unassigned/extracellular groups |
| **Faint green outline** | Spatial cluster (or tie sub-cluster) of non-flagellated amastigotes, including ones you added, moved or assigned; follows the cluster live and hides with overlays |
| **Red dot** | **Amastigote** (round, non-flagellated) |
| **Yellow `X` (`T1`, `T2`, ...)** | **Trypomastigote** (flagellated amastigote — not counted as infection) |
| **Orange circle** | Extracellular / floating amastigote (no valid host nucleus) |
| **Dashed white ring** | **Borderline parasite** — flagged for quick human verification |

#### Radial Actions & Shortcuts
Right-click a nucleus, parasite, empty image area or overlap to open the radial actions menu. **Left-click** an action to choose it; the chosen action stays **armed** (the cursor shows its icon) until you press **`Esc`** or choose another action. Apply an armed action with a **Left-click** on its target. When marks overlap, `←` / `→` switch the target while the menu is open. With a lasso group, `G`, `Shift+G`, `E`, `D`, `K` and `Del` act on the whole group.

The keys below are the defaults. **Settings ▾ → Controls…** rebinds them (primary and alternative key per action, saved for your user): left-click a key and press the new one, right-click to clear it. A key already in use moves to the new action. `Esc`, the radial arrows and mouse buttons are fixed.

| Action | Shortcut / Mouse |
|---|---|
| **Review / select** *(default mode)* | `Shift+R`; **Left-click** selects a nucleus or parasite and opens its radial actions on **Right-click** |
| **Lasso-select marks** | Hold **left Shift** and drag with the **left mouse button**. Release the mouse button to select marks whose centers are inside the loop, then **Right-click** to open actions for the whole selection. `Esc` clears the selection. |
| **Nuclei tool** | `N`: **press** on empty image at the nucleus center, **drag** until the outline fits and release (a plain click creates a typical-size nucleus; **`Esc`** or **Right-click** cancels). Radial **Draw nucleus here** does the same from that point: move to size, click to confirm. **Left-click** a nucleus to edit its contour: **drag** a vertex to move it, click an edge to insert one, drag between two nuclei to merge |
| **Draw or edit an estimated territory** | In CH1 or Combined, right-click an interior nucleus and choose **Territory** to draw, or **Edit territory** to edit. Click an edge to insert a vertex, drag to move it, or press `X` to remove it. Choose **Delete territory** to remove only the territory. |
| **Move a parasite** | Choose **Move** from its radial menu, then **Left-click** its new center (or drag it when the move tool is active) |
| **Switch parasite class** | Right-click it and choose **Switch to amastigote (no flagellum) / trypomastigote (flagellated)**. Extracellular is derived automatically from an unassigned amastigote; there is no separate extracellular class. |
| **Add a parasite** | Right-click empty image area and choose **Add amastigote / trypomastigote here**, or press `A` (amastigote) / `T` (trypomastigote) and click the image |
| **Assign / unassign amastigotes** | In Combined view (`3`), choose **Assign** (`G`) then click the target nucleus, or choose **Unassign** (`Shift+G`) to release it from its host. Assigning one member assigns the whole cluster (manual split parts stay atomic) and parasites added next to it later take the same nucleus. Unassign acts only on the selection: one parasite leaves its cluster alone, and releasing locked members requires selecting the whole cluster. Both also work from the lasso menu; one `Ctrl+Z` undoes a group action. |
| **Split / join clusters** | **Split** (`S`): select some, not all, parasites inside one cluster outline (click or lasso) to split them into their own part; each part keeps its nucleus until you reassign it. **Join** (`Shift+S`): lasso loose parasites or several clusters to make them one cluster, however far apart; selecting one member brings its whole cluster. The joined cluster takes the nucleus that already has most of them, or the nearest one if none is assigned, and from then on behaves like any cluster (assign, add next to it; unassigning one member takes only that one out). One `Ctrl+Z` undoes either. |
| **Exclude a nucleus** | Choose **Exclude** (`E`) or press `E` then click the nucleus; repeat to remove the exclusion |
| **Discard / restore a detection** | Choose **Discard** (`D`) then click the nucleus or parasite; discarded marks stay visible and can be restored by repeating **D** |
| **Lock / unlock a mark** | Choose **Lock** (`K`); in the CH1 nuclei view `K` locks nucleus geometry, in the combined view it locks the nucleus and its owned parasites |
| **Delete an added mark** | Choose **Delete** (`Del`) or press `Del` then click a nucleus or parasite you added manually; detector marks are discarded, not deleted |
| **Undo last edit** | `Ctrl+Z` (or the **Undo** button; undo is per field) |
| **Recalculate counts** | `R` or **Settings ▾ → Recalculate**; **Settings ▾ → Auto recalculate** (on by default) runs after every edit and pauses during gestures/menus |
| **Zoom in / out** | Mouse scroll wheel (anchored at the cursor); each field remembers its zoom/pan view in memory and in the saved session |
| **Pan image** | Hold **Space** + Left-Drag, or Middle-Click Drag |
| **Fit image to window / actual size** | `F` fits the current field centered; `Shift+F` shows 1:1 pixels preserving the visible center |
| **Marks visibility / loupe** | Tap `V` to hide or show overlays (including cluster contours and links); hold `V` for a magnifier lens without marks |
| **Switch channels** | View buttons above the image or `1` Nuclei (`CH1`), `2` Parasites (`CH2`), `3` `Combined` (derived max of host+target; no stored CH4 file). |
| **Display adjustments** | Two bottom-left icons (host / target) open popovers: Gain 50–350%, Black point 0–64, Contrast/gamma 0.5–2.0, Sharpening 0–100%, Illumination 0–100%. Hover previews, pin keeps open; Reset restores defaults. Display-only (does not alter images/detection/export) and persisted per session (`display_settings`). |
| **Overlays** | `L` toggles assignment links; cluster contours follow overlays (`V`); segmented border of the selected nucleus is available from the radial or the **Borders** button (no `S` shortcut, since `S` splits clusters). |
| **Excluded photos** | **Exclude photo** / **Restore photo** in the top bar, or right-click a row in the image list. Excluding a photo with edits asks for confirmation; the row shows a closed-eye indicator and strikethrough, navigation skips it, and opening it shows a read-only `Photo excluded` banner with restore. Excluded photos are omitted from Excel export. |
| **Mark Reviewed & jump to next** | Click **✓ Reviewed & next** in the top bar or press `Ctrl+Enter`; use `←` / `→` to browse fields (skips excluded photos) |
| **Save / Export / Close** | Visible **Save** button or `Ctrl+S` (saves directly to the current path, or opens Save As if unnamed); `Ctrl+Shift+S` **Save as…** and `Ctrl+E` export to Excel are also under **File ▾**; `Esc` cancels the active gesture/menu or an active batch; closing prompts only for unsaved data edits |

**Recalculate links** updates automatic associations for selected parasites, using
the whole field to find possible hosts. `R` still recalculates the entire field.
**Redetect area** runs detection for the displayed channel (both channels in
Combined) and updates marks inside the lasso, even if it encloses no marks yet.
Both read the current Parameters panel values without applying channel settings
to the whole field. They record the association settings for later recalculations,
preserve locks and manual edits and take one `Ctrl+Z` to undo.

Group actions apply to the eligible marks inside the loop: Assign, Unassign,
and Switch to-kind affect only the selected unlocked parasites (Assign on
amastigotes in Combined), and Exclude affects only the selected unlocked
nuclei. A loop that also encloses a nucleus can therefore assign its amastigotes
directly in Combined. You can still lasso parasites in CH2 and switch to
Combined to pick them without enclosing a nucleus. While a lasso selection is
active, the action shortcuts (`G`, `Shift+G`, `E`, `D`, `K`, `Del`) act on that
eligible group instead of a single mark.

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
- **Quick save:** Click the visible **Save** button or press **`Ctrl + S`**. If the session already has a path it saves immediately (no dialog); otherwise it opens Save As. Use **`Ctrl + Shift + S`** / **Save as…** to always choose a new path.
- **What is saved:** Counts, manual corrections, review decisions, split families, per-photo exclusions, per-field zoom/pan views and display adjustments, and the channel session manifest. Save takes an immediate snapshot of the current state without waiting for a pending auto-recalculation.
- **Dirty indicator:** Data edits and exclude/restore actions mark the session dirty in the title/button; zoom, pan and visual display adjustments alone do not mark it dirty or trigger a close prompt. They are still saved with the next real save or any manual save.
- **Automatic backup:** The app auto-saves every 10 minutes while there are unsaved data edits, writing an atomic sidecar `<session>.autosave.json` for named sessions (never overwriting the named session) or `biocounter_autosave.json` in the application data folder for unnamed sessions. A successful manual save marks the session clean and cleans up stale sidecars; Save As redirects autosave; save failures show a modal error and leave your work dirty and intact.
- Later, use **File ▾ → Load session…** to resume exactly where you left off (per-field views and excluded photos included). Autosave sidecars are safety copies and are not opened automatically on startup.

### Step 4 — Export Results to Excel
1. Press **`Ctrl + E`** (or **File ▾ → Export Excel (.xlsx)…**). Pending review edits are resolved before the export snapshot is taken; photos marked as excluded are omitted. If every photo is excluded, the app informs you and does not create an empty export.
2. Choose a filename (e.g., `experiment_results.xlsx`).
3. Choose whether to embed side-by-side **Original + Annotated (`Conteo`)** images inside the Excel sheets:
   - **Yes:** Full visual report (larger file, takes ~20–60s for 100+ images).
   - **No:** Fast, lightweight tables-only workbook (instant).

Each condition sheet includes the per-cell distribution `With 1 ama` … `With 14 ama` and `With 15+ ama`; the `Summary` sheet mirrors those bins alongside totals, `% Infected` and parasites per infected cell.

---

## 4. Adjusting Detection Parameters (New Microscopes / Stains)

If a future experiment has noticeably dimmer or brighter fluorescence:
1. Open the **Parameters** tab on the right-hand panel.
2. Adjust thresholds (for example, lower **SNR threshold** to catch dimmer nuclei, or adjust **Min peak intensity** / **Flagellum tail len** for parasites).
3. For uneven illumination, the **host** detector exposes `nuclei_illum_floor` in its safe calibrated range (`0.10–0.50`, default `0.22`). For **targets**, multiplicative illumination compensation is opt-in and off by default: enable `parasite_illumination_compensation` and, if needed, tune `parasite_illum_floor` (default `0.50`). Enabling it changes detection counts — re-baseline comparisons before mixing results; leaving it off preserves the historical behavior and parity.
4. Click **Apply Parameters to Current Image** to rerun only the affected detection channels and recalculate associations. **Re-run Auto-Detect** reruns both detection channels. Both actions preserve locks and manual edits, and **Ctrl+Z** undoes the change on the current image.
5. Click **Save Config** to store a reusable `.json` preset for that protocol.

Display adjustments (bottom-left host/target popovers) are visual only and never modify detection thresholds or exported quantitative data.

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
- **`biocounter.review`** — review state, cluster/split review operations, merge/recompute service, session **v6** storage (exclusions, per-field views, display settings and channel manifest; legacy v4–v6 migration) and generic Excel/overlay export (`biocounter.review.api`).
- **`biocounter.ui`** — PySide6 widgets, canvas, channel-scope helpers, display-adjustment popovers, and radial editor built over the public core/review APIs. Qt lives only in this package and `biocounter.composition.gui`.
- **`biocounter.profiles.tcruzi`** — the T. cruzi profile: configuration schema/defaults, alias-based channel discovery, detection/classification/cluster-association strategies, review policy, channel UI labels/colors/tooltips, cluster contour/link styling, Excel layout hooks and legacy session/data adapters.
- **`biocounter.composition`** — the only layer that wires concrete profiles: `registry.py` (static registry), `engine.py` (headless `biocounter-engine` CLI) and `gui.py` (desktop entrypoint).

`pip install .` installs the headless engine; install the desktop extra with `pip install ".[gui]"`. Import direction and profile isolation are enforced by `tests/test_architecture.py`. Default detection/count behavior is checked by controlled and real-data parity goldens; intentional golden updates from review/overlay/channel changes are documented in `tests/parity/README.md`.

---

## 7. Troubleshooting

- **"No matched CH1/CH2 TIFF pairs found" / channel discovery warnings:** Each field needs one recognizable host and one target TIFF sharing the same folder/prefix, normally `_CH1.tif` and `_CH2.tif` (e.g., `4hpi_1_CH1.tif` and `4hpi_1_CH2.tif`). Configured/profile aliases are also accepted; ambiguous or duplicate channel matches are reported and skipped rather than guessed, and `CH4`/extra channels are ignored with a diagnostic warning.
- **Dim nuclei near the corners aren't detected:** Use the bottom-left host display adjustments (Illumination/Gain) to inspect the field visually; for detection, tune `nuclei_illum_floor` inside its safe range or slightly lower **Nuclei → SNR threshold** in the **Parameters** tab and click **Apply Parameters to Current Image**. Enabling target illumination compensation (`parasite_illumination_compensation`) changes counts and should be re-baselined.
- **Excel file is very large:** Choose **No** when asked to embed images in Excel, or use the CLI `--overlays-dir` option to keep overlay PNGs in a separate folder.
- **Excluded a photo by mistake:** Use **Restore photo** from the toolbar or the row's context menu, or select the photo and use the banner action; its counts and Excel inclusion are restored.
- **Running automated tests (developers):**
  ```bash
  QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v
  ```
- **Checking numeric and Excel parity before/after a refactor:**
  ```bash
  python scripts/check_parity.py
  ```
  See `tests/parity/README.md` for the optional real-data suite (`--real-data PATH`), intentional exclusions, and `--update-baseline` workflow.
