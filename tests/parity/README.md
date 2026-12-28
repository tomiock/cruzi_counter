# Deterministic parity harness

`scripts/check_parity.py` freezes semantic outputs of the current baseline so
later modularization refactors can be checked for exact parity.

Run from the repository root with the project Python (for example
`.venv/Scripts/python.exe` on Windows or the active `uv` environment):

```bash
python scripts/check_parity.py
python scripts/check_parity.py --goldens-dir tests/parity/goldens
python scripts/check_parity.py --help
```

The default run compares the controlled suite against
`tests/parity/goldens/controlled.json` and never writes baselines. Exit codes:

- `0` exact match
- `1` mismatch (prints deterministic mismatch paths with expected vs actual)
- `2` usage or input/baseline error

Run the harness tests with:

```bash
python -m pytest tests/test_parity_harness.py
```

## Controlled coverage

Synthetic fixtures are generated deterministically in temporary directories
(no RNG, no dependency on lab data):

1. `sparse_default` - 2 interior nuclei with one amastigote and one
   trypomastigote.
2. `sparse_ch1_config` - same image with a changed CH1 threshold
   (`nuclei_min_area`).
3. `sparse_ch2_config` - same image with CH2 flagellum classification thresholds
   changed.
4. `dense_border_default` - clipped border nucleus, interior nucleus, 2+
   amastigotes on one cell, border-owned amastigote, and a trypomastigote.
5. `dense_border_policy` - same image with border exclusion disabled.
6. `empty_ch4_edge` - tiny pixel-drawn synthetic CH4 with no nuclei/parasites.
7. `review_state` - human edits (exclude, discard, add, assign, lock) applied
   through the public `ReviewState` API and recalculated.

Each numeric snapshot captures metadata, full nuclei/border nuclei/parasite
dataclass fields, full raw `ImageStats` (including unrounded infection fields and
`per_cell_ama_counts`), association/border diagnostics, applied config, optional
review state, and a SHA-256 digest of the int32 rasterized nuclei label array
(not the base64 label payload). Case descriptors store fixture identity,
config overrides, edits, and metadata alongside the outputs.

The controlled Excel session exports 3 fields across 2 conditions, including a
reviewed field with discard/exclude/parasite-edit state, with embedded CH1/CH2
renders and overlays. Its semantic workbook snapshot covers sheet names/order,
used dimensions, cell values/formulas/data types/quote prefixes/number formats
and full font/fill/border/alignment/protection styles, merged ranges, column
widths/flags, row heights/flags, and anchored images (count, anchor cell,
offsets, display extents, decoded pixel dimensions and RGB pixel SHA-256).

## Real dataset suite

```bash
python scripts/check_parity.py \
  --real-data C:/Users/victo/Documents/GitHub/cruzi_counter/data/standardized/images/keyence_moi
```

`--real-data PATH` accepts the `keyence_moi` image root or its parent
`.../standardized` directory. It compares the fixed fields
`MOI10/Old/4hpi/4hpi_1`, `MOI10/Old/4hpi/4hpi_2`, and
`MOI20/Old/24hpi/24hpi_1` against `goldens/real_keyence_moi.json`, including a
semantic Excel snapshot for their 3-field session with embedded overlays.
Missing data or a missing real baseline fails clearly with exit code `2`. The
real test in `tests/test_parity_harness.py` skips cleanly when the sibling
dataset is absent and honors `BIOCOUNTER_PARITY_REAL_DATA` when set.

## Updating baselines

Use `--update-baseline` only when an intentional behavior change is accepted:

```bash
# Rewrite controlled.json atomically
python scripts/check_parity.py --update-baseline

# Rewrite real_keyence_moi.json atomically (requires the real dataset)
python scripts/check_parity.py --real-data <PATH> --update-baseline
```

Baselines are written to a sibling `.tmp` file and replaced atomically; normal
runs never write them. Review golden diffs carefully before committing.

## Exclusions

Intentional exclusions from the snapshots:

- Input file paths (`ch1_path`/`ch2_path`/`ch4_path`) and temp directory paths.
- `pack_label_map` base64/zlib blobs; only the int32 label SHA-256 and shape are
  frozen.
- Nondeterministic XLSX container metadata: zip entry timestamps/order,
  `docProps` created/modified/creator timestamps, openpyxl version, drawing/image
  relationship IDs and media filenames, `calcChain`, and raw PNG/zlib bytes.
  Embedded images are compared by decoded pixel SHA-256 and dimensions against
  their semantic anchor metadata.
- Timing fields, runtime diagnostics that are not result semantics, and
  memory/Python object addresses.

All numeric and string comparisons are exact (no tolerance).
