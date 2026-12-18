# DFT organizer

This is a command-line tool to manage the data from DFT (density functional theory) calculations using [CRYSTAL](https://www.crystal.unito.it) and [FLEUR](https://www.flapw.de) engines.

It automates:
- archiving calculation directories with 7z compression
- parsing output files to generate detailed error reports and CSV summaries
- cleaning up original calculation directories after archiving

It also supports unpacking 7z archives and restoring archived calculation directories recursively, with optional AiiDA UUID tracking.


## Installation

Requires Python ≥ 3.9 and `7z` command-line tool.

Install the base package with `pip install .`. This works without Bitbucket access.

For ABACUS file reports, use Python 3.10+ and run `pip install '.[abacus]'`. This extra installs `aiida-abacus` from the private Bitbucket repository via SSH. You need a key with read access.

For AiiDA database reports and exports, run `pip install '.[aiida]'`. File reports do not require AiiDA.

For `dft-report-phonons`, use Python 3.11+ and install both extras with `pip install /path/to/ab_initio_calculations '.[aiida,phonons]'`. Replace the path with your local checkout of `ab_initio_calculations`, which is unavailable on PyPI. Reading Phonopy `qpoints.yaml` files with `dft-report` does not require these extras.

Without a compatible parser, explicitly requesting `--engine abacus` fails with installation instructions. Other scans warn once, skip ABACUS logs and leave q-points in affected groups unattributed to avoid assigning them to the wrong engine.


## Command-line Interface

### Archive a directory and generate a report

dft-pack archive --path <directory_path> [--report|--no-report] [--aiida|--no-aiida] [--skip-errors|--no-skip-errors]

- `--path`         Path to the calculation directory
- `--report`       Generate error report and summary (default)
- `--no-report`    Skip report generation
- `--aiida`        Extract UUID from AiiDA directory structure
- `--no-aiida`     Do not extract UUID
- `--skip-errors`  Exclude failed or unknown statuses from CSV and retain diagnostics in JSON

Creates:

- `<directory_name>.7z`
- `report_crystal_<timestamp>.txt` and/or `report_fleur_<timestamp>.txt`
- `summary_<timestamp>.csv`


### Unpack an archive and generate reports

dft-unpack --path <archive_or_directory_path> [--report|--no-report] [--aiida|--no-aiida] [--skip-errors|--no-skip-errors]

- `--path`         Path to a .7z archive or directory with archives
- `--report`       Generate summary and error reports after extraction (default)
- `--no-report`    Skip report generation
- `--aiida`        Extract UUID from AiiDA directory structure
- `--no-aiida`     Do not extract UUID
- `--skip-errors`  Exclude failed or unknown statuses from CSV and retain diagnostics in JSON

Creates under parent directory:
- `summary_<timestamp>.csv`
- `report_crystal_<timestamp>.txt`
- `report_fleur_<timestamp>.txt`
- `report_abacus_<timestamp>.txt`

Example:
`dft-report --path /data/aiida_data --aiida --skip-errors`


### Generate reports without archiving

dft-report --path <directory_path> [--aiida|--no-aiida] [--skip-errors|--no-skip-errors] [--calc-type TYPE] [--engine ENGINE] [--no-strict-filter] [--require-scf-convergence] [--output-dir DIR]

- `--path`         Root directory containing calculations
- `--aiida`        Extract UUID from AiiDA directory structure
- `--no-aiida`     Do not extract UUID
- `--skip-errors`  Exclude failed or unknown statuses from CSV and retain diagnostics in JSON
- `--calc-type`    Filter by calculation type: `scf`, `optimise`, `phonon`, `transport`, `elastic`, `electron`, `properties`, or `all` (default). For CRYSTAL, `phonon`/`transport`/`elastic`/`electron` are detected from sibling files (`SEEBECK.DAT`, `PHONON.DAT`/`FREQ.DAT`, `ELASTIC.DAT`, `BAND.DAT`/`DOSS.DAT`) or keywords in the OUTPUT file.
- `--no-strict-filter`  Disable the strict CSV filter (by default, rows with `exit_status != 0` or no `chemical_formula` are dropped from the CSV; the JSON keeps everything).
- `--engine`            Only include calculations of this engine: `crystal`, `fleur` or `abacus`. All engines are read by default.
- `--require-scf-convergence`  Keep only `scf` and `optimise` rows with confirmed electronic SCF convergence (`scf_converged = true`) in the CSV. Stages that do not run an SCF of their own (properties, frequency calculations, Phonopy q-points) are unaffected. The JSON keeps everything.

Creates under parent directory:
- `summary_<timestamp>.csv`
- `report_crystal_<timestamp>.txt`
- `report_fleur_<timestamp>.txt`


### ABACUS reports from files

dft-report --path <directory_path> --engine abacus [--skip-errors] [--calc-type TYPE] [--no-strict-filter] [--output-dir DIR]

ABACUS calculations are read from their files, so no AiiDA profile is needed. Extract archives first with `dft-extract ARCHIVE_DIRECTORY --output-dir EXTRACTED`.

- Calculations are recognized by the ABACUS version banner in `running_scf.log`, `running_relax.log` and `running_cell-relax.log`. The log may lie next to the other files of the calculation or in the `OUT.<suffix>` directory. Other calculation types, such as `md` and `nscf`, are not read.
- For an SCF run the structure is taken from the input file named by `stru_file` in `INPUT` (`STRU` by default). For a relaxation it is taken from `STRU_FINAL` or `STRU_ION_D`, the names written by ABACUS 3.11 and 3.10.
- A calculation whose structure file is missing or cannot be read keeps its energy, has no `chemical_formula` and is listed in `report_abacus_<timestamp>.txt`. Note that the retrieved files of an SCF run do not always contain the input structure file: aiida-abacus does not retrieve `STRU` for ABACUS 3.11, so such rows have no formula in the file-based report until the database provides the input structure.
- The JSON also keeps the cell, atomic positions, forces, stress and the calculations that failed.

The ABACUS logs and structure files are parsed by the `aiida-abacus` package, version 0.3.3 or newer. It is installed from a private Bitbucket repository and needs an SSH key for Bitbucket.


### CRYSTAL and FLEUR reports from files

CRYSTAL and FLEUR calculations are read from their `OUTPUT` / `out.xml` files, so no AiiDA profile is needed. Alongside the geometry and the band gap, the reports now carry the same physics fields as the ABACUS ones:

- `total_energy` (eV). CRYSTAL: pycrystal, which converts the Hartree `TOTAL ENERGY(DFT)(AU)` of the last SCF cycle. FLEUR: `energy` of `out.xml`, converted from `energy_hartree` when absent.
- `fermi_energy` (eV). CRYSTAL: the last `FERMI ENERGY: ... Ha` line of the OUTPUT (printed by the band analysis of conductors; empty otherwise). FLEUR: `fermi_energy` of `out.xml` (Hartree, converted).
- `scf_converged`, `scf_residual`, `scf_iterations_total`, `scf_iterations_last`, `ionic_steps`. CRYSTAL: the LAST `SCF ENDED` block of the OUTPUT (an early converged step cannot mask a later failure), the per-step SCF cycle counts of `ncycles`; `ionic_steps` is filled for geometry optimizations only. FLEUR: `scf_residual` holds the actual density residual of the last iteration, compared with the `minDistance` threshold of the run - read from the neighboring `inp.xml` or, when the archive has none, from the input embedded in the `<scfLoop>` header of `out.xml`. With `minDistance=0` or no threshold at all the convergence stays undetermined. `scf_iterations_last` is `numberForCurrentRun` of the last full iteration (steps of the current run), `scf_iterations_total` is its `overallNumber` (cumulative - it may include the previous runs of a restart chain); the database report fills the same fields and keeps `n_iterations` as a transition alias.
- `exit_status` / `exit_message`: `0` when the SCF ended with convergence and the requested result is present — geometry convergence for optimizations, real frequency data for FREQCALC (an empty `PHONON.DAT`/`FREQ.DAT` does not count), transport/band/elastic data for properties runs; otherwise `1` with a message (the ABACUS semantics). FLEUR reports use `exit_status=null` when the program finished but the SCF residual or a positive threshold is unavailable. This includes text-only output. Such rows remain in the audit JSON, cannot identify Phonopy results and are excluded from CSV by `--skip-errors`. Non-finite numeric values are written as JSON `null`.

A damaged `OUTPUT` or `out.xml` no longer fails the whole report: a truncated `out.xml` is still recognized as FLEUR, and the row becomes a placeholder with the parse error in `exit_message`. FLEUR rows also consult the neighboring `out.error`: the LAST terminal message decides, so a fatal marker (`MPI_ABORT`, `juDFT`) after a success marker still confirms an interruption, and a negative walltime is treated as unusable. The same check applies to the text `out` fallback. A syntactically complete `out.xml` still counts as unfinished when it lacks the `endDateAndTime` completion marker (and `out.error` does not report a successful run). A text-only FLEUR run (`out` instead of `out.xml`) is reported from the `total energy=` and `Total execution time` lines it prints.

#### Phonopy files without AiiDA

Install the optional file reader and scan the directory containing the Phonopy jobs.

```bash
pip install '.[phonopy]'
dft-report --no-aiida --path /path/to/phonopy/jobs --calc-type phonon --skip-errors --output-dir ./reports
```

When a directory contains both `phonopy.yaml` and `force_constants.hdf5`, the shared scanner for `dft-report` and `dft-pack archive` reconstructs the frequencies in memory. An explicit `qpoints.yaml` takes precedence even if incomplete, so a failed run remains visible. The HDF5 reader accepts full matrices and compact matrices with a matching `p2s_map`. It expects lengths in angstrom and force constants in eV/angstrom².

The summary includes the 8×8×8 mesh statistics, up to 12 optical Γ frequencies in cm⁻¹, zero-point energy and thermodynamic properties at 300 K. The frequency CSV contains one row per irreducible q-point and branch in THz. As in the custom WorkChain integration, irreducible points have equal weight and imaginary frequencies enter the thermal calculation by magnitude. Inspect `n_imaginary` (below −1.67 cm⁻¹) before interpreting thermal results. No non-analytical correction is applied. The reader keeps the original fractional coordinates to preserve the indexing of the stored force constants.

The timestamp is the HDF5 modification time. The directory UUID identifies the Phonopy job. For placeholder symbols such as H and He in GaAs, the reader requires a matching FLEUR input or ABACUS structure in the scan. It compares supercell vectors and periodic sites, allowing one displaced atom up to 0.05 Å. Masses serve as a consistency check. If the formula is ambiguous or missing, the JSON records an error. A unique match gives `formula_source=matched_dft_structure`. Engine filters require an identified engine. Geometry alone cannot verify the optimization history, so `provenance_status` remains `unverified`.

#### Combined reports

Run either command to produce a summary containing electronic calculations, optimizations and phonons. Install the optional parsers for the engines in your archive, including `.[abacus,phonopy]` for the file example.

```bash
dft-report --combined --aiida --from-date 2026-12-01 --to-date 2026-12-18 --skip-errors --output-dir ./db
dft-report --combined --no-aiida --path /data/aiida --phonon-path /root/aiida_run --from-date 2026-12-01 --to-date 2026-12-18 --skip-errors --allow-zero-min-distance --output-dir ./files
```

Both dates are inclusive. File scans use modification time, while AiiDA uses creation time. Omit `--phonon-path` when all files share a root. The database command also supports `dft-report-aiida --combined`. It enriches the WorkChain row and removes its linked Phonopy child from the summary. Compare the two sources by `match_uuid` when UUIDs are available. Both readers calculate phonon symmetry with spglib at 0.001 Å tolerance and preserve the original group separately when available.

With `--skip-errors`, the file option `--allow-zero-min-distance` includes completed FLEUR runs with a zero threshold, usable energy and duration, and unknown status. The CSV leaves `scf_converged` and `exit_status` blank. Explicit failures remain excluded. `--require-scf-convergence` still requires positive evidence of convergence.

#### Transport and other file properties

```bash
dft-report --no-aiida --combined --path /data/aiida --calc-type transport \
  --seebeck-temperature 298 --doping-cm3 5e18 --carrier-type hole \
  --skip-errors --output-dir ./transport
```

Omit `--calc-type transport` to include all stages. The summary contains one row per stage. The JSON preserves the tensors and diagnostic messages. A separate `transport_*.csv` contains every valid CRYSTAL and phono3py tensor point for the selected stages, including off-diagonal components and the trace divided by three. FLEUR DOS results are scalars in the summary.

**FLEUR.** The offline implementation follows the thermodynamic Seebeck model in mpds-aiida. Place `Local.1`, the second spin channel `Local.2` when applicable, and `inp.xml` next to `out.xml`. A completed DOS-only step can succeed without a new SCF energy. DOS grids must agree. The reported parameters describe the calculation actually performed. A DOS file alone cannot identify the original temperature or doping.

FLEUR exports store parameters in `TRANSPORT/<uuid>/seebeck.json` when available. For other file trees, an optional `seebeck.json` in the DOS directory can specify any of these defaults.

```json
{"temperature_k": 5.0, "carrier_type": "hole", "doping_cm3": 5e18, "fermi_energy_ev": 0.0}
```

Command options override the JSON, which overrides defaults. The `seebeck_parameters_source` column records the source per parameter. Use `--fermi-energy-ev` for the initial chemical potential estimate. The DOS energy reference is zero. These settings apply only to FLEUR. File reports generated by `dft-pack archive` use the same sidecar and defaults.

**CRYSTAL.** The summary uses the first valid Seebeck point or the first available transport point. Other coefficients must match its temperature and chemical potential. Separate Alpha and Beta channels are retained. The summary also sums paired channels for conductivity and sigma times Seebeck. Power factors and Seebeck coefficients remain channel-specific when spin resolved.

| File | Property | Report units |
|---|---|---|
| SEEBECK.DAT | Seebeck coefficient | µV/K |
| KAPPA.DAT | Electronic thermal conductivity | W/(m K) |
| SIGMA.DAT | Electrical conductivity | S/m |
| SIGMAS.DAT | Conductivity times Seebeck | A/(m K) |
| POWER.DAT | Power factor | W/(m K²) |
| TDF.DAT | Transport distribution versus energy | Native CRYSTAL units, energy in eV |

The JSON also retains numeric `BAND.DAT`, `DOSS.DAT`, `ELASTIC.DAT` tables and BAND/DOSS blocks in `fort.25` in their native units. Where pycrystal supplies them, the report includes elastic moduli, optical data, Born charges, IR and Raman activity, thermodynamic tables and zero-point energy. Check `crystal_properties` and `crystal_spectra` in the JSON for nested data.

**Lattice thermal conductivity.** Install `.[phonopy]` for HDF5 support. The scanner accepts [phono3py kappa files](https://github.com/phonopy/phono3py/blob/main/doc/input-output-files.md) named `kappa*.hdf5` containing `temperature` and `kappa` of shape (N, 6). It reports the isotropic mean at 300 K when present, otherwise the first finite tensor with its actual temperature. Use an adjacent `phono3py.yaml` or `phono3py_params.yaml` with unit-cell symbols for formula assignment. With no formula use `--no-strict-filter` to include the row. These rows have no verified DFT engine. Harmonic force constants alone do not provide phonon lifetimes. Electronic and lattice results stay separate.

#### How q-points are linked to an optimization

The reader requires positive integer `nqpoint` and `natom`, exactly `nqpoint` entries and exactly `3 × natom` finite frequencies at each q-point. Invalid files produce a diagnostic and no frequency rows. Both `dft-pack archive` and `dft-report` apply the same summary and frequency CSV filters.

The reader groups neighboring calculations before applying the engine filter. It checks for whole multiples of the primitive volume (1% relative tolerance), rejects competing engines and compares every successful optimization in the compatible group against the archived `phonopy.yaml`. A unique matching structure takes precedence over the calculation date. Multiple matching optimizations without identifying metadata leave the row unattributed. When no structure matches, a tentative candidate may still be listed by status, date and path.

| Report field | Meaning |
| --- | --- |
| `geometry_matched` | Cell shape only. Length ratios agree within 1% and angles within 0.5°. A conventional cell may differ in shape from the primitive cell. |
| `structure_matched` | Agreement of lattice, species and atomic sites. Null when the comparison is unavailable or no individual candidate was selected. |
| `optimise_link_confirmed` | A single successful optimization matches the archived structure and any supplied constraints. This preserves the geometry-based meaning of the existing flag. |
| `provenance_status` | `partial` for a confirmed structural link, `mismatch` for a conflicting structure or metadata, and `unverified` for insufficient evidence. |
| `provenance_confirmed` | True when an explicit optimization UUID also matches. False when the supplied constraints cannot be verified against a matching structure. Null when origin is unknown. |
| `linked_output_path` | Selected output stage, including tentative selections. Null for ambiguous or unattributed rows. |
| `link_reason` | Machine-readable outcome such as `matched`, `missing_phonopy_yaml`, `positions_mismatch`, `ambiguous_candidates` or `unverified_provenance`. The Phonopy report includes unresolved links. |

The primitive lattice in `phonopy.yaml` must agree with the reciprocal lattice from `qpoints.yaml`. Both structures are reduced without idealization using spglib with a 0.005 Å symmetry tolerance. The reduced cells must agree within 0.1% in length and 0.1° in angle. The site check allows a common origin shift, periodic translations and atom reordering. Every copy in the original relaxed cell must match a site of the same element within 0.005 Å.

**Limit of file-based verification.** Even when `provenance_confirmed=true`, the UUID identifies only the optimization. A file report cannot prove that all displaced force calculations used the same engine, pseudopotentials and basis as the optimization. Verify those inputs independently against workflow records and archived input files before using the results for scientific comparisons. File reports never assign a fully verified status.

Standard Phonopy files do not establish which run supplied the geometry. Archives can optionally add a top-level `provenance` mapping to `phonopy.yaml` with `optimization_uuid`, `engine`, `pseudo_set` or `basis_set`. Each supplied value must match the candidate metadata. A missing candidate value prevents verification. The file readers do not infer a basis or pseudopotential set from the formula. When comparing calculations across different basis sets, check the archived metadata as well as the geometry.

FLEUR requires a successful run and the final `Structural relaxation: Done` message in `out.error`, `out` or `stdout`. A stop after generating new displacements is intermediate. The reader prefers `struct-relax.xsf` and otherwise uses the relaxed positions from the displacement section embedded in `out.xml`. Without this evidence it leaves the link unconfirmed. Full cell vectors and Cartesian coordinates in Å and atomic numbers are kept in JSON and omitted from CSV.

The report assigns q-points using candidates from all engines before applying `--engine`. Ambiguous or unattributed q-points remain available in the JSON and the Phonopy diagnostics. The frequency CSV follows the same date, status and formula filters as the summary CSV, using the path of the specific output stage. CRYSTAL reads the first usable phonon data from `PHONON.DAT`, `FREQ.DAT` or the stage output. The JSON and engine diagnostics retain rows that were excluded from the CSV by the strict filter, `--skip-errors` or `--require-scf-convergence`.

`total_energy` and `fermi_energy` keep their full precision in the CSV and JSON; the remaining floats are rounded to 0.01, while the forces keep their printed precision. Forces come from the primary files when they are printed: CRYSTAL reports the last `CARTESIAN FORCES IN HARTREE/BOHR` block of the OUTPUT (one record per atom of the cell), FLEUR reports the `force_atoms` of `out.xml` - the forces of the symmetry-representative atoms in Htr/bohr, present only when the input requested them (`l_f=T`). Both are kept in `final_forces` with an explicit `force_unit`. Stresses are not printed by CRYSTAL/FLEUR and stay empty; `magnetic_moment` is filled for spin-polarized FLEUR runs only.


### Phonopy q-points from files

A Phonopy `qpoints.yaml` file found under `--path` is reported as a `phonon` row for every engine. The `phonon_summary_<timestamp>.csv` table follows the summary filters: frequencies stay bound to their calculation row (`output_path`, `uuid`), and they leave the table together with a row dropped by the date filter, `--calc-type` or `--skip-errors`. The file holds the frequencies at explicit q-points, but neither a formula nor an engine, so the row takes them from the calculations stored next to it whose cell is a whole multiple of the primitive cell of the q-points. When no successful calculation matches, or the matching calculations differ, the row is kept without a formula and listed in `report_phonopy_<timestamp>.txt`. `phonon_summary_<timestamp>.csv` lists the frequency of every mode of the identified files.

The check does not show that the geometry was optimized with the same engine and basis as the phonon run. The AiiDA database holds that information.


### Generate reports from AiiDA database (no archiving)

dft-report-aiida [--label LABEL] [--from-date YYYY-MM-DD] [--to-date YYYY-MM-DD] [--calc-type TYPE] [--skip-errors] [--engine ENGINE] [--max-duration HOURS] [--skip-displacement] [--no-strict-filter] [--provider PROVIDER] [--machine-type PLAN] [--output-dir DIR]

- `--label`             Filter by calculation label (exact match)
- `--from-date`         Only include calculations created on or after this date
- `--to-date`           Only include calculations created on or before this date
- `--calc-type`         Only include calculations of this type, e.g. `phonon`, `transport`, `elastic`, `electron`, `optimise`, `scf`, `struct`, `hform`. Filtering is applied after enrichment (so `scf` rows reclassified to `transport` via `SEEBECK.DAT` are kept by `--calc-type transport`).
- `--skip-errors`       Skip calculations with exit_status != 0
- `--engine`            Only include calculations of this engine (`crystal`, `fleur` or `abacus`). Use `crystal` for crystal-only reports (much faster — skips FLEUR enrichment).
- `--max-duration`      Drop calculations with wall-clock duration above this threshold in hours (filters out stalled calcs with inflated `mtime - ctime`). Default 200h; set to 0 to disable.
- `--skip-displacement` Debug/preview only. Skip the slow pg8000 FLEUR displacement enrichment (`calc_type` stays `scf` instead of `optimise`). Off by default; production keeps it on. A follow-up will make enrichment fast enough to always run.
- `--no-strict-filter`  Disable the strict CSV filter (by default, rows with `exit_status != 0` or no `chemical_formula` are dropped from the CSV; the JSON keeps everything).
- `--provider`          Override cloud provider for cost calculation: `hetzner` or `vultr` (default: auto-detect from the AiiDA computer name, or read from `/etc/yascheduler/yascheduler.conf`).
- `--machine-type`      Override machine type (cloud plan, e.g. `vbm-24c-256gb-amd`) for cost calculation. Default: read from `/etc/yascheduler/yascheduler.conf`.
- `--output-dir`        Directory to save reports (default `/tmp`)

Creates:
- `summary_<timestamp>.csv`
- `summary_<timestamp>.json`
- `report_crystal_<timestamp>.txt` / `report_fleur_<timestamp>.txt` / `report_abacus_<timestamp>.txt` (only if errors found)


### FLEUR reports from AiiDA database

FLEUR calculations in the AiiDA database include SCF runs (`scf: fleur run N`) and Seebeck-DOS runs (`<material> : Seebeck coefficient calculation from DOS (Fleur) - DOS`). Input-generator calculations (`fleur.inpgen`) are automatically excluded — they have no results.

By default, FLEUR displacement enrichment runs and reclassifies `scf` → `optimise` for geometry-optimization runs (it compares initial and final structures via a `pg8000` direct-DB query). `--skip-displacement` is a debug/preview shortcut that skips this slow query — all FLEUR rows then stay `scf`. Production reports keep displacement on; a follow-up PR will migrate the query to QueryBuilder so it is fast enough to always run.

**All FLEUR calculations (production default, with displacement):**
```bash
dft-report-aiida --engine fleur --skip-errors --from-date 2026-04-01 --output-dir ./reports/aiida_db
```

**Only Seebeck / transport calculations:**
```bash
dft-report-aiida --engine fleur --skip-errors --calc-type transport --from-date 2026-04-30 --to-date 2026-06-26 --output-dir ./reports/aiida_db
```

**Only SCF calculations (with bandgap, total energy, magnetic moment):**
```bash
dft-report-aiida --engine fleur --skip-errors --calc-type scf --from-date 2026-04-01 --output-dir ./reports/aiida_db
```

**Debug/preview — skip slow displacement (all FLEUR rows stay `scf`):**
```bash
dft-report-aiida --engine fleur --skip-errors --skip-displacement --from-date 2026-04-01 --output-dir ./reports/aiida_db
```

**Include stalled calcs (no duration filter):**
```bash
dft-report-aiida --engine fleur --skip-errors --max-duration 0 --from-date 2026-04-01 --output-dir ./reports/aiida_db
```

FLEUR Seebeck-DOS calculations have labels like `AlAs : Seebeck coefficient calculation from DOS (Fleur) - DOS` and were run between 2026-04-30 and 2026-06-26 (92 calculations). The `output_parameters` port provides `bandgap`, `total_energy`, `fermi_energy`, `magnetic_moment`, and `n_iterations` for all successful `fleur.fleur` calcs. Seebeck data (`seebeck_coefficient_uvk`, `mu_ev`, `temperature_k`) is populated only for Seebeck-DOS calcs.


### CRYSTAL reports from AiiDA database

CRYSTAL calculations in the AiiDA database include SCF runs, geometry optimizations (`<material>: Geometry optimization [N]`), phonon calculations (`<material>: Phonon frequencies [N]`), elastic constants, and transport/Seebeck runs. The `--engine crystal` flag queries only CRYSTAL CalcJobNodes — no `pg8000` displacement is needed, so `--skip-displacement` is not required.

**All CRYSTAL calculations (fast):**
```bash
dft-report-aiida --engine crystal --skip-errors --from-date 2026-06-01 --output-dir ./reports/aiida_db
```

**Only phonon calculations (with frequencies parsed from OUTPUT):**
```bash
dft-report-aiida --engine crystal --skip-errors --calc-type phonon --from-date 2026-06-01 --output-dir ./reports/aiida_db
```

**Only transport / Seebeck calculations:**
```bash
dft-report-aiida --engine crystal --skip-errors --calc-type transport --from-date 2026-06-01 --output-dir ./reports/aiida_db
```

**Only geometry optimization:**
```bash
dft-report-aiida --engine crystal --skip-errors --calc-type optimise --from-date 2026-06-01 --output-dir ./reports/aiida_db
```

**All CRYSTAL including stalled calcs (no duration filter):**
```bash
dft-report-aiida --engine crystal --skip-errors --max-duration 0 --from-date 2025-10-01 --output-dir ./reports/aiida_db
```

The `--max-duration 200` (default) filters out stalled phonon calculations with inflated `mtime - ctime` (some show durations of 6000+ hours / 250+ days, which is a measurement artifact, not real compute time). Set `--max-duration 0` to include them.

Phonon frequencies are parsed from the `MODES ... FREQUENCIES (CM**-1) (THZ)` block in the retrieved `OUTPUT` file. Seebeck data is parsed from `SEEBECK.DAT` in the retrieved repository. Transport results with no usable data in any supported file are dropped. A valid conductivity tensor is retained even if the Seebeck file is missing or empty.


### ABACUS reports from AiiDA database

dft-report-aiida --engine abacus [--from-date YYYY-MM-DD] [--to-date YYYY-MM-DD] [--skip-errors] [--calc-type TYPE] [--no-strict-filter] [--output-dir DIR]

Install both extras with `pip install '.[aiida,abacus]'` to read calculations from AiiDA and parse their retrieved ABACUS logs.

- The structure comes from the relaxed structure stored as output of a relaxation, and from the input structure of an SCF run.
- The energy, forces and stress come from the results stored with the calculation when it was parsed.
- The band gap, Fermi level (for ABACUS 3.11), number of SCF steps and the convergence flags are read from the log kept with the calculation, with the parser of the file-based report, so both reports give the same numbers.

Failed ABACUS calculations are listed in `report_abacus_<timestamp>.txt`.


## Python API

### Archive a directory and generate an error report, skip errors

```
from pathlib import Path
from dft_organizer.core import archive_and_save

archive_and_save(
	Path("./my_calc_dir"),
	engine="crystal",
	make_report=True,
	aiida=True,
	skip_errors=True
)
```

### Restore archived .7z files and generate reports, without errors omission

```
from pathlib import Path
from dft_organizer.core import restore_archives_iterative

restore_archives_iterative(
	Path("./archive_dir.7z"),
	engine="crystal",
	generate_reports=True,
	aiida=True,
	skip_errors=False
)
```

### Generate summary for all calculations, skip errors

```
from dft_organizer.core import generate_reports_only
from pathlib import Path

generate_reports_only(Path("/data/aiida"), aiida=True, skip_errors=True)

```


## Example Report Command by AIIDA UUID

Generate report for a specific calculation UUID:

```
dft-pack report \
--path aiida_playground_data \
--uuid 0ea8a6be-7199-4c3e-9263-fae76e8d081e \
--engine crystal
```

Output files:
- `summary_uuid_<uuid>_<timestamp>.csv`
- `errors_uuid_<uuid>_<timestamp>.txt`


## CSV Summary Fields

- `total_energy`        Total energy in eV (from CRYSTAL `energy`; for FLEUR, from `output_parameters.energy`).
- `energy_hartree`      Total energy converted to Hartree (`total_energy / 27.2114`).
- `bandgap`             Band gap value in eV. For CRYSTAL, from the last conduction entry; for FLEUR, from `output_parameters` (AiiDA-DB mode); for ABACUS, from the last `E_gap(k)` line of the log (empty for spin-polarized runs, see `bandgap_up` and `bandgap_dw`).
- `duration`            Calculation wall-clock time in hours (if reported by CRYSTAL; for FLEUR/AiiDA-DB, computed as `mtime - ctime`; for ABACUS, from the total time printed at the end of the log).
- `a`, `b`, `c`         Lattice parameters in Å for the final structure.
- `alpha`, `beta`, `gamma`  Lattice angles in degrees for the final structure.
- `chemical_formula`    Reduced chemical formula of the final structure (from ASE).
- `sum_sq_disp`         Sum of squared atomic displacements between first and last structure.
- `rmsd_disp`           Root-mean-square displacement between first and last structure.
- `output_path`         Full path to the main OUTPUT file for this calculation.
- `uuid`                Calculation UUID (only in AiiDA mode, extracted from directory layout).
- `calc_type`           Calculation type: `scf`, `optimise`, `phonon`, `transport`, `electron`, `elastic`, `struct`, `hform`. In AiiDA-DB mode, `scf` rows whose retrieved repository contains `SEEBECK.DAT` are reclassified as `transport`.
- `has_phonons`         True when phonon frequencies were parsed: CRYSTAL frequencies (AiiDA-DB mode, `calc_type == 'phonon'`) or a Phonopy `qpoints.yaml` file (reports from files).
- `phonon_freq_min`     Minimum phonon frequency in THz across all q-points.
- `phonon_freq_max`     Maximum phonon frequency in THz across all q-points.
- `phonon_n_imag`       Number of imaginary (unstable) phonon modes (THz < -1e-3).
- `phonon_modes_count`  Number of modes at the first q-point.
- `fermi_energy`        Fermi energy in eV. For FLEUR (AiiDA-DB mode), converted from Hartree (`*27.2114`); for ABACUS, from the log.
- `scf_iterations_total`  Number of SCF iterations summed over all ionic steps (ABACUS).
- `ionic_steps`         Number of ionic steps of the calculation (ABACUS).
- `scf_iterations_last`  SCF iterations of the last ionic step, for diagnostics (ABACUS).
- `scf_converged`       Whether the electronic SCF loop of the last step converged (ABACUS).
- `relaxation_converged`  Whether the geometry relaxation converged (ABACUS).
- `bandgap_up`, `bandgap_dw`  Band gaps in eV for the two spin channels of a spin-polarized ABACUS run.
- `force_unit`, `stress_unit`  Units of the forces and stress kept in the JSON (ABACUS).
- `magnetic_moment`     Magnetic moment in μB. For FLEUR (AiiDA-DB mode), computed from `spin_dependent_charge_total` (difference between spin-up and spin-down charges).
- `n_iterations`        Number of SCF iterations. For FLEUR (AiiDA-DB mode), from `output_parameters.number_of_iterations_total`.
- `seebeck_coefficient_uvk`  Average Seebeck coefficient in µV/K. For CRYSTAL, parsed from `SEEBECK.DAT` (transport calcs); for FLEUR, calculated from Local.X files or read from the WorkChain.
- `mu_ev`               Chemical potential in eV. The CRYSTAL parser expects the `Mu(eV)` format.
- `temperature_k`       Temperature in Kelvin at which Seebeck was computed.
- `cloud_rate`          Cloud hourly rate used for cost calculation (AiiDA-DB mode). `None` when the provider/plan is unknown or cross-provider mismatched.
- `cost`                Estimated cost = `cloud_rate * duration`. Omitted from the CSV when no rate can be determined.
- `currency`            Currency of `cloud_rate`/`cost`: `EUR` (Hetzner) or `USD` (Vultr).


## License

MIT

&copy; [Alina Zhidkovskaya](https://orcid.org/0009-0003-9305-0030) and [Evgeny Blokhin](https://orcid.org/0000-0002-5333-3947), Materials Platform for Data Science OÜ
