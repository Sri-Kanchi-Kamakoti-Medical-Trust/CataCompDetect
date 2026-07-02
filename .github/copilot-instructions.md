# CataCompDetect — Copilot instructions

A unified pipeline that detects complications in cataract surgery videos.
Supported complications: `pcr` (Posterior Capsule Rupture), `vitreous-loss`,
`iris-prolapse`. Every complication runs the same four stages:
**crop → track → risk_score → vlm**.

## Running the pipeline

```bash
# Full run (all 4 stages) for one complication on the val split:
python main.py --complications pcr --split val

# Resume / re-run a subset of stages:
python main.py --complications pcr --split val --steps risk_score vlm

# Multiple complications at once:
python main.py --complications pcr vitreous-loss --split val
```

Choices: `--complications {pcr,vitreous-loss,iris-prolapse}`,
`--steps {crop,track,risk_score,vlm}`, `--split {train,val}`.
Extra flags: `--downscale <float>` (crop stage), `--visualize` (track/risk_score).

Convenience shell wrappers: `run_pcr.sh`, `run_vitreous.sh`,
`run_iris_prolapse.sh` (each sets `CUDA_VISIBLE_DEVICES` and calls `main.py`).

## Setup

- Python deps: `pip install -r requirements.txt` (installs SAM2 from
  `facebookresearch/sam2`). Requires `ffmpeg` on `PATH` for `utils/video_utils.py`.
- Auth: exports `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_SCOPE`
  (see `sample.env`); `utils/llm_utils.py` uses `ChainedTokenCredential`
  (Azure CLI → Managed Identity), so run `az login` locally.
- Model weights go in `checkpoints/` (not tracked): `iris.pth`, `pupil.pth`,
  `sam2.1_hiera_large.pt`. Paths are configured under
  `tracking.unet.*` and `iris-prolapse.sam2_checkpoint` in `config.yaml`.
- `config.yaml` is **gitignored** — copy `sample_config.yaml` and edit
  `home_dir` + `data.raw_data_dir` for your machine.

## Analysis scripts (no test suite exists)

There are no unit tests. The `scratch/` scripts are the primary way to
validate changes to the risk-scoring or VLM stages:

```bash
# Descriptive stats on risk-scoring output (per complication + split):
python scratch/analyze_risk_scoring.py --complication pcr --split val

# Metrics (accuracy / precision / recall / F1 / specificity) for a VLM run:
python scratch/analyze_pred.py \
    --results-file experiment-data/results/pcr/<run>.json \
    --data-file data/complication_data_val.csv \
    --complication pcr
```

## Architecture (the "big picture")

- `main.py` is a thin dispatcher: it loads YAML config, lazy-imports the
  requested pipeline class, and calls `.run(steps=…)`.
- Every pipeline subclasses **`complications/base.py::ComplicationPipeline`**
  and implements four abstract stages (`crop_or_extract`, `track`,
  `risk_score`, `vlm_classify`). The base class's `run()` invokes them in
  the fixed order defined by `STAGES = ["crop", "track", "risk_score", "vlm"]`.
- **Stages hand off via files on disk** under `experiment-data/`, not
  in-memory. Each stage reads the previous stage's output from a
  well-known location (see `data.*` keys in `sample_config.yaml`), so you
  can resume from any step with `--steps`:
  - `crop` → `experiment-data/cropped/<comp>/<split>/*.mp4` (via `ffmpeg`)
  - `track` → `experiment-data/masks/<comp>/<split>/<video>_segments.npz`
    (UNet for `pcr`/`vitreous-loss` via `tracking/track_using_unet.py`;
    SAM2 keypoint tracking for `iris-prolapse` via `tracking/track_using_kp.py`)
  - `risk_score` → `<video>_edge_stats.pkl` (raw signal, debugging) plus
    `<video>_occurrences.json` (top-k windows consumed by VLM)
  - `vlm` → `experiment-data/results/<comp>/<comp>_<model>_<method>_<frames_mode>_<timestamp>.json`
- The `vlm` stage reads the occurrences JSON, extracts key frames (using
  the stored iris masks to bound-box crop), and calls Azure OpenAI via
  `utils/llm_utils.py::call_azure_openai_vision_model_sdk_few_shot` with a
  few-shot prompt loaded from `data/<comp>/few_shot_prompt.yaml`.

## Conventions specific to this codebase

- **Complication keys are hyphenated in the CLI, but not everywhere in code.**
  `main.py` accepts `pcr`, `vitreous-loss`, `iris-prolapse`; the same
  strings are the top-level keys of `sample_config.yaml`. But directory
  names use underscores (`complications/iris_prolapse/`, `complications/vitreous/`)
  and some internal `COMP_KEY` constants differ (e.g. PCR pipeline uses
  `'pcr'`). When threading a new complication through, grep for both spellings.
- **VLM config is read per-complication**, e.g. `config['pcr']['vlm']`,
  `config['vitreous-loss']['vlm']`, `config['iris-prolapse']['vlm']`. Any
  top-level `vlm:` block in a config file is dead — no code reads
  `config['vlm']`.
- **`frames_to_pass`** (in each `vlm` config block) accepts `single`,
  `all`, `uniform-<k>`, or `stack-<k>` — parsed inline in
  `complications/*/vlm_classify.py::get_frames_from_choice`.
- **PCR `risk_scoring` `adaptive_sliding_window_threshold`**: config
  `threshold` maps to `min_threshold`; the multiplicative `factor=1.5` is
  hardcoded in `complications/pcr/risk_scoring.py` and suppresses videos
  with high baseline noise. Change with care.
- **PCR also supports `smoothed_peak_detection`** (scipy `find_peaks` on a
  moving-average signal) — the `threshold` key then maps to peak height,
  with optional `prominence`, `smoothing_window`, `peak_distance` keys.
- **`analyze_pred.py` label mapping**: VLM outputs `Yes` / `Unsure` / `No`,
  and both `Yes` and `Unsure` are treated as **Positive** for metrics.
  "Unsure" carries almost all recall and is non-discriminative; prompt
  edits that eliminate `Unsure` collapse F1. Don't try to fix classifier
  performance by making the prompt "stricter".
- **Test split** (`--split test`) reads masks from
  `data.mask_output_dir_pred` instead of `data.mask_output_dir` — see the
  `mask_key` branch in each `vlm_classify.py`.
- **Style**: keep comments sparse (only where non-obvious). Use lazy
  imports inside pipeline methods (see `main.py::get_pipeline` and each
  `vlm_classify.py`) so a run that skips a stage doesn't pull in its
  heavy deps (torch, SAM2, Azure SDK).
