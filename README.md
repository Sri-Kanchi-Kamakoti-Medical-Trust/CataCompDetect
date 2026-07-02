# CataCompDetect

A unified pipeline for detecting complications in cataract surgery videos.
Each complication runs four stages: **crop → track → risk_score → vlm**.
Complications and stages are fully selectable at runtime.

**Supported complications:** `pcr` (Posterior Capsule Rupture) · `vitreous-loss` (Vitreous Loss) · `iris_prolapse`

---

## Repository layout

```
CataCompDetect/
├── main.py                          # unified entry point
├── config.yaml                      # all settings (paths, models, thresholds)
├── run.sh                           # example invocation
├── complications/
│   ├── base.py                      # abstract ComplicationPipeline
│   └── pcr/
│       ├── pipeline.py              # wires the four PCR stages
│       ├── crop.py
│       ├── risk_scoring.py          # edge-based per-frame signal → top-k JSON
│       └── vlm_classify.py         # few-shot VLM classification
├── tracking/
│   ├── track_using_unet.py          # UNet iris/pupil mask extraction (PCR, vitreous)
│   └── track_using_kp.py            # SAM2 keypoint tracking (iris_prolapse)
├── utils/
│   ├── llm_utils.py                 # Azure OpenAI + Qwen VLM helpers
│   ├── video_utils.py               # shared crop/clip utility
│   ├── data.py                      # CSV helpers, frame extraction
│   ├── mask_utils.py
│   └── model.py                     # TernausNet11 / UNet definition
├── data/
│   ├── complication_data_train.csv
│   ├── complication_data_val.csv
│   └── pcr/
│       ├── few_shot_prompt.yaml     # system prompt + few-shot examples
│       └── few_shot_images/         # in-context example images
├── checkpoints/                     # model weights (not tracked in git)
├── experiment-data/                 # all intermediate outputs (auto-created)
│   ├── cropped/
│   ├── masks/
│   ├── risk-scoring/
│   └── temp_*/
├── results/                         # final VLM experiment JSON files
└── scratch/
    ├── analyze_risk_scoring.py      # descriptive stats on risk-scoring output
    └── analyze_pred.py              # VLM prediction metrics vs ground truth
```

---

## Setup

### 1. Environment variables (Azure OpenAI)

```bash
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
export AZURE_OPENAI_SCOPE="https://cognitiveservices.azure.com/.default"
```

Authentication uses `ChainedTokenCredential` (Azure CLI → Managed Identity),
so run `az login` if working locally.

### 2. Checkpoints

Place model weights in `checkpoints/`:

| File | Used by |
|------|---------|
| `iris.pth` | UNet iris segmentation (PCR, Iris Prolapse) |
| `pupil.pth` | UNet pupil segmentation (PCR, Vitreous Loss) |
| `sam2.1_hiera_large.pt` | SAM2 tracking (Iris Prolapse) |
---

## Running the pipeline

```bash
# All four stages for PCR, val split
python main.py --complications pcr --split val

# Specific stages only
python main.py --complications pcr --split val --steps crop track
python main.py --complications pcr --split val --steps risk_score vlm

# Multiple complications at once
python main.py --complications pcr vitreous-loss --split val

# Downscale video during crop (speeds up tracking)
python main.py --complications pcr --split val --steps crop --downscale 0.5

# Save visualisation outputs during tracking / risk scoring
python main.py --complications pcr --split val --steps track --visualize
```

**Stage descriptions:**

| Stage | What it does | Key outputs |
|-------|-------------|-------------|
| `crop` | Clips raw video to the relevant surgical phase at target FPS | `experiment-data/cropped/<comp>/<split>/` |
| `track` | Runs UNet (or SAM2) per frame to produce iris/pupil masks | `experiment-data/masks/<comp>/<split>/` |
| `risk_score` | Computes edge-based risk signal; selects top-k windows | `experiment-data/risk-scoring/<comp>/<split>/` |
| `vlm` | Sends key frames to VLM with few-shot prompt; writes results | `results/<comp>/` |

Pipeline stages depend on prior stages — run them in order, or use `--steps` to resume from any point.

---

## Checking results

### Risk scoring output

Each processed video produces two files in `experiment-data/risk-scoring/<comp>/<split>/`:

- `<video_id>_edge_stats.pkl` — raw per-frame edge statistics (debugging)
- `<video_id>_occurrences.json` — top-k risk windows consumed by the VLM stage:

```json
[
  {"window_start": 48, "window_end": 68, "key_frame": 64, "score": 0.546},
  ...
]
```

**Descriptive stats (normal vs positive videos):**

```bash
# From the project root:
python scratch/analyze_risk_scoring.py --complication pcr --split val

# Options:
#   --gt-col pcr          ground-truth column (default: complication key)
#   --video-suffix _pcr   strip before looking up JSON files
#   --config config.yaml
```

Output includes:
- Number of risk windows: mean / median / std for positive vs normal videos
- Fraction of videos with ≥1 window detected
- Max / mean / sum score distributions
- Window count histogram per group
- Per-video table (printed when ≤50 videos)

### VLM prediction results

VLM results are saved as `.json` files in `results/<comp>/` named:
`<comp>_<model>_<method>_<frames_mode>_<timestamp>.json`

**Metrics vs ground truth:**

```bash
python scratch/analyze_pred.py \
    --results-file results/pcr/pcr_gpt-5_2025-08-07_adaptive_sliding_window_threshold_single_20260401_120000.json \
    --data-file data/complication_data_val.csv \
    --complication pcr \
```

Prints accuracy, precision, recall, F1, and specificity for both the VLM label and an occurrence-only baseline.

---
