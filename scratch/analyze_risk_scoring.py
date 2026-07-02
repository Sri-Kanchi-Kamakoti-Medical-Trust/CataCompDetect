import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description='Descriptive stats on risk-scoring occurrences vs ground truth.')
parser.add_argument('--complication', default='pcr',
                    help='Complication key (must match config section, default: pcr).')
parser.add_argument('--split', default='val',
                    help='Dataset split (default: val).')
parser.add_argument('--gt-col', default=None,
                    help='Ground-truth column in CSV. '
                         'Defaults to the complication key if not set.')
parser.add_argument('--config', default='config.yaml',
                    help='Path to config.yaml (default: config.yaml).')
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

with open(args.config) as f:
    config = yaml.safe_load(f)

home_dir     = config['home_dir']
comp_key     = args.complication
gt_col       = args.gt_col or comp_key
split        = args.split

# Build the directory that holds <video_id>_occurrences.json files
rs_dir = os.path.join(home_dir,
                      config['data']['risk_scoring_output_dir'],
                      comp_key,
                      split)

# Video suffix: strip .mp4 extension if present so we match the JSON stem
raw_suffix = config[comp_key]['crop'].get('video_suffix', '')
video_suffix_stem = raw_suffix.replace('.mp4', '')

# ---------------------------------------------------------------------------
# Load ground-truth CSV
# ---------------------------------------------------------------------------

csv_path = os.path.join(home_dir,
                        config['data']['csv_file_path'].format(split=split))
df = pd.read_csv(csv_path)
df['video_id'] = df['video_id'].astype(str)

if gt_col not in df.columns:
    sys.exit(f"ERROR: column '{gt_col}' not found in {csv_path}.\n"
             f"Available columns: {list(df.columns)}")

# ---------------------------------------------------------------------------
# Load occurrence counts from JSON files
# ---------------------------------------------------------------------------

records = []
missing = []

for _, row in df.iterrows():
    vid = str(row['video_id'])
    json_path = os.path.join(rs_dir,
                             f"{vid}{video_suffix_stem}_occurrences.json")
    if not os.path.exists(json_path):
        missing.append(vid)
        continue

    with open(json_path) as fh:
        data = json.load(fh)

    num_occ = len(data)
    scores  = [o['score'] for o in data] if data else []

    records.append({
        'video_id':    vid,
        'gt':          bool(row[gt_col]),
        'num_occ':     num_occ,
        'max_score':   max(scores)  if scores else 0.0,
        'mean_score':  float(np.mean(scores))  if scores else 0.0,
        'sum_score':   float(np.sum(scores))   if scores else 0.0,
    })

if missing:
    print(f"WARNING: {len(missing)} video(s) had no occurrences JSON "
          f"(looked in {rs_dir}):")
    for v in missing[:10]:
        print(f"  {v}")
    if len(missing) > 10:
        print(f"  ... and {len(missing)-10} more")

if not records:
    sys.exit("No matching JSON files found. Check --complication, --split, "
             "--video-suffix and paths in config.yaml.")

results = pd.DataFrame(records)

# ---------------------------------------------------------------------------
# Descriptive stats
# ---------------------------------------------------------------------------

pos_mask = results['gt']
neg_mask = ~results['gt']

n_pos = pos_mask.sum()
n_neg = neg_mask.sum()
n_total = len(results)

def desc(series, label):
    """Return a formatted stats string for a numeric series."""
    if len(series) == 0:
        return f"  {label:<30}  n=0  (no data)"
    return (
        f"  {label:<30}  "
        f"n={len(series):>4}  "
        f"mean={series.mean():.3f}  "
        f"median={series.median():.3f}  "
        f"std={series.std():.3f}  "
        f"min={series.min():.3f}  "
        f"max={series.max():.3f}"
    )

sep = '=' * 78

print(f"\n{sep}")
print(f"  Risk Scoring Analysis  |  complication={comp_key.upper()}  |  split={split}")
print(sep)
print(f"  Videos evaluated : {n_total}  "
      f"(positive={n_pos}, negative={n_neg}, "
      f"missing_json={len(missing)})")
print()

# ---- Number of occurrences ------------------------------------------------
print("  ── Number of risk windows (occurrences) ──────────────────────────")
print(desc(results.loc[pos_mask, 'num_occ'],  f'{gt_col}=True  (Complication)'))
print(desc(results.loc[neg_mask, 'num_occ'],  f'{gt_col}=False (Normal)'))
print()

# ---- Videos with ≥1 occurrence -------------------------------------------
has_occ_pos = (results.loc[pos_mask, 'num_occ'] > 0).sum()
has_occ_neg = (results.loc[neg_mask, 'num_occ'] > 0).sum()
print("  ── Videos with ≥1 occurrence ─────────────────────────────────────")
if n_pos:
    print(f"  {gt_col}=True   : {has_occ_pos}/{n_pos} "
          f"({100*has_occ_pos/n_pos:.1f}%)")
if n_neg:
    print(f"  {gt_col}=False  : {has_occ_neg}/{n_neg} "
          f"({100*has_occ_neg/n_neg:.1f}%)")
print()

# ---- Occurrence count distribution ---------------------------------------
print("  ── Occurrence count distribution ─────────────────────────────────")
for group_label, mask in [(f'{gt_col}=True  (positive)', pos_mask),
                           (f'{gt_col}=False (normal)',   neg_mask)]:
    counts = results.loc[mask, 'num_occ'].value_counts().sort_index()
    bars   = '  '.join(f"{k}→{v}" for k, v in counts.items())
    print(f"  {group_label:30s}  {bars}")