# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

MUSIQ (Multimodal Unified Segmentation & Image Quantification) is an end-to-end pipeline for processing PET/CT and MRI scans pulled from a PACS. It converts DICOM → NIfTI, runs several segmentation models, and extracts radiomics / tumor quantification metrics. Python 3.12+, packaged with setuptools (`src/` layout, package = `musiq`).

## Commands

```bash
# Lint / format (config in pyproject.toml: line-length 120, target py312)
ruff check src/
ruff format src/

# Pre-commit (note: metrics.py is excluded from both ruff hooks)
pre-commit install
pre-commit run --all-files

# Run the full pipeline (installed as the `musiq` console script)
musiq --input-dirpath /data/raw --output-dirpath /data/processed \
  --tasks series_selection radiomics autopet totalsegmentator muscle_fat tumor moose cads --cads-tasks 556 558
```

Each task is also exposed as its own console script (see `[project.scripts]` in `pyproject.toml`): `musiq_autopet_inference`, `musiq_autopet_postprocess`, `musiq_cads_preprocess`, `musiq_cads_inference`, `musiq_cads_restore`, `musiq_boa_inference`, `musiq_lion_inference`, `musiq_moose_inference`, `musiq_plot_summary`, `musiq_radiomics`, `musiq_series_selection`, `musiq_totalsegmentator_inference`, `musiq_totalsegmentator_muscle_fat`, `musiq_sul`, `musiq_tumor_info_extraction`, `musiq_cohort_info`.

**Tests:** live in `test/` (`test/unit/` and `test/integration/`, currently covering `series_selection` and `utils`). `pyproject.toml` configures pytest (`testpaths = ["test"]`, coverage on, `filterwarnings = ["error"]`, so any warning fails a test). Install the test deps with `pip install -e .[testing]`, then:

```bash
pytest                 # all tests
pytest test/unit -q    # unit tests only
```

## Environment setup (critical for running anything)

The pipeline depends on two external repos/checkpoints cloned into the repo root at runtime — they are **not** vendored and not in git:
- `autopet-3-submission/` — cloned from `mic-dkfz/autopet-3-submission`, installed editable via `requirements.txt`.
- `autopet-3-model/` — AutoPET3 nnU-Net checkpoint unzipped from Zenodo. `workflow.py` hardcodes the path `autopet-3-model/Dataset222_AutoPETIII_2024/autoPET3_Trainer__nnUNetResEncUNetLPlansMultiTalent__3d_fullres_bs3`.
- `CADS/` — cloned from `murong-xu/CADS`; `cads_inference.py` does `sys.path.insert` on `../../CADS` and imports `cads.utils.*`. Model weights are downloaded on first inference. CADS is split into three entrypoints in the same file: `musiq_cads_preprocess` (CPU preprocessing), `musiq_cads_inference` (GPU inference), `musiq_cads_restore` (restores results into the output tree).

Moose and LION have conflicting dependencies, so each needs its own environment next to the main one:
- `.venv` — main environment (`pip install -r requirements.txt`).
- Moose env — `pip install -r requirements_moose.txt` + `moosez --no-deps`, either as venv `.venv_moose` or as a conda env (default name `musiq_moose`). `requirements_moose.txt` installs `musiq` editable into it.
- LION env — `pip install -r requirements_lion.txt` (`lionz` + editable `musiq`), as venv (`.venv_lion`) or conda env (e.g. `musiq_lion`).

`workflow.py` runs Moose as a subprocess with that env's interpreter (`python -m musiq.moose_inference`, a module run so the relative imports resolve). Moose and LION select their env the same way: by default the venv `.venv_moose` / `.venv_lion` (relative to the cwd; `--moose-venv` / `--lion-venv`), or a conda env via `--moose-conda-env` / `--lion-conda-env`, which takes precedence (a name resolves to `~/.conda/envs/<name>`, a path is used as is). Moose runs that env's `python`, LION its `musiq_lion_inference`.

`moose` is not in the default task list. BOA defaults to `--boa-runtime docker`; on HPC BOA runs via Apptainer (see `docs/cluster.md`); its image's PyTorch has no kernels for Blackwell GPUs, so request a supported GPU type. The TotalSegmentator muscle/fat stage needs a TS license set via `totalseg_set_license`.

See `README.md` for the exact clone/curl/unzip sequence and the Docker path.

## Architecture

The pipeline is a sequence of independent **task stages**, orchestrated by `Workflow` in `src/musiq/workflow.py`. Each stage is selected by name via `--tasks`; valid names are
`series_selection, radiomics, autopet, postprocessing, totalsegmentator, muscle_fat, sul, tumor, plot, moose, cads, boa, lion`.
The default order when `--tasks` is omitted is fixed in `Workflow.__init__`:
`series_selection, radiomics, autopet, postprocessing, totalsegmentator, tumor, plot, moose, muscle_fat, sul, cads, boa`.
`lion` is **not** in the default set — it must be passed explicitly via `--tasks`.

Every stage follows the same module pattern (`<stage>_inference.py` / `<stage>_extraction.py`):
- A class (e.g. `AutopetInference`, `CadsInference`, `RadiomicsExtractor`) constructed with `input_dirpath_processed` and stage-specific args, with a `run()` method.
- A `*_entrypoint()` function that builds a logger via `utils.create_logger`, parses argparse args, and instantiates the class — this is the console-script entry point.
- `run()` walks the processed output tree, finds the relevant NIfTI files, does the work, and **writes results back into `patient_info.json`** (it imports the class lazily inside `Workflow.run()` to keep heavy deps out of the import path of unused stages).

### The data model is the filesystem + `patient_info.json`

There is no database. State flows through files on disk:
- **Input tree:** `raw/<patient_id>/<study_id>/<series_id>/` of DICOMs.
- **Output tree:** `processed/<patient_id>/<study_date>/` containing the NIfTI artifacts (`CT.nii.gz`, `PET.nii.gz`, `SUV.nii.gz`, `SUL.nii.gz`, segmentation masks like `CTseg.nii.gz`, `CTcads.nii.gz`, `PETseg.nii.gz`, etc.).
- **`patient_info.json`** lives at `processed/<patient_id>/` and is the shared accumulator. Each stage reads it, adds its outputs/metrics, and writes it back. The nested structure is `patient_info["Studies"][study_date]["Modalities"][<CT|PT|MR>][series_index][series_name] = {...}` — stages locate their slot with `next(iter(...))` on that path, so they assume a single series per modality per study.
- **`cohort_info.json`** at the `processed/` root is rebuilt near the end of `Workflow.run()` by walking the tree and merging every `patient_info.json`, keyed by `PatientID`.

Because stages key off file existence, they **skip work when the output file already exists** (idempotent re-runs). Stages that need an upstream artifact (e.g. AutoPET needs `SUL.nii.gz`, which is produced by the `sul` stage from the `muscle_fat` stage's `LBM_in_kg`) will warn/skip if it is missing — task ordering matters.

### PET metrics: SUV vs SUL

Most quantification runs for one or both of `SUV` and `SUL` (`--pet-metric`, default both). The metric name drives file names and JSON keys (e.g. `PETseg.nii.gz`/`PETsegPath` for SUV vs `PETsegSUL.nii.gz`/`PETsegSULPath` for SUL). `SUL.nii.gz` (lean-body-mass-corrected SUV) is generated by the `sul` stage (`sul_computation.py`), which reads `LBM_in_kg` produced by the `muscle_fat` stage (`totalsegmentator_muscle_fat.py`); `muscle_fat` itself produces the tissue segmentation, body-composition stats and LBM.

### Shared helpers

- `utils.py` — DICOM→NIfTI conversion (`run_dcm2niix`), DICOM file listing (`list_dicom_files`, use it instead of `os.listdir()[0]`), SUV factor computation, resampling (`resample_image`), connected components, PET metric computation, `make_json_safe` (DICOM/NumPy → JSON), keyword setup, and `create_logger` (logs to `./logger/` and stdout).
- `mask_sources.py` — dependency-free constants for `--mask-source` (`MASK_SOURCES`, `SUL_CAPABLE_SOURCES`) and the `_postprocessed` file suffixes. Used by the workflow, radiomics, tumor and postprocessing stages; add new mask sources here, not as string literals.
- `metrics.py` — radiomics math (TMTV with multiple thresholds, TLG, Dmax/SDmax, SUVpeak, surface area). **Excluded from ruff** — do not expect it to follow the lint rules and avoid reformatting it.
- `config.yaml` — default `SERIES_KEYWORDS` (PRIMARY/SECONDARY/EXCLUSION per CT/PT/MR modality) used by `series_selection` to auto-pick which DICOM series to convert when no keyword CLI args are passed.
