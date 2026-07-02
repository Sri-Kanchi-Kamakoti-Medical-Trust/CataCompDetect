"""Dataset duration statistics, grouped by complication.

Reads the per-split data CSVs and the raw videos (located via config) and
prints a table of #Videos and average raw-video duration (mean ± std) for each
complication category, for the training and validation splits side by side.

Categories (a video may belong to several at once):
    None           -- no complication (all flags False)
    Iris Prolapse  -- iris-prolapse == True
    PCR            -- pcr == True
    Vitreous Loss  -- vitreous-loss == True
    Total          -- every video in the split

Durations are read from the *raw* videos at
    <data.raw_data_dir>/<split>/<video_id>.mp4
using ffprobe (ffmpeg must be on PATH).

Run from the repo root:
    python scratch/dataset_stats.py
    python scratch/dataset_stats.py --splits train val --config config.yaml
"""

import argparse
import os
import subprocess

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description='Per-complication video-duration statistics (mean +/- std).')
parser.add_argument('--config', default='config.yaml',
                    help='Path to config.yaml (default: config.yaml).')
parser.add_argument('--splits', nargs='+', default=['train', 'val'],
                    help='Dataset splits to report (default: train val).')
parser.add_argument('--csv-template', default='data/complication_data_{split}.csv',
                    help='CSV path template relative to home_dir; '
                         '{split} is substituted (default: '
                         'data/complication_data_{split}.csv).')
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

with open(args.config) as f:
    config = yaml.safe_load(f)

home_dir = config['home_dir']
raw_data_dir = config['data']['raw_data_dir']

# Complication categories: label -> CSV boolean column (None for "no complication").
CATEGORIES = [
    ('None', None),
    ('Iris Prolapse', 'iris-prolapse'),
    ('PCR', 'pcr'),
    ('Vitreous Loss', 'vitreous-loss'),
    ('Total', '__all__'),
]
COMP_COLS = ['pcr', 'vitreous-loss', 'iris-prolapse']


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def video_duration_seconds(video_path: str) -> float | None:
    """Return the duration of a video in seconds via ffprobe, or None on error."""
    try:
        out = subprocess.check_output(
            ['ffprobe', '-v', 'error',
             '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1',
             video_path],
            stderr=subprocess.DEVNULL,
        )
        return float(out.strip())
    except (subprocess.CalledProcessError, ValueError):
        return None


def fmt_duration(seconds: float) -> str:
    """Format a duration in seconds as 'MMm SSs' (zero-padded)."""
    total = int(round(seconds))
    return f"{total // 60:02d}m {total % 60:02d}s"


def as_bool(series: pd.Series) -> pd.Series:
    """Coerce a CSV column of True/False (bool or string) to a boolean mask."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().eq('true')


def collect_durations(split: str) -> pd.DataFrame:
    """Load the split CSV and attach each video's raw duration (in seconds)."""
    csv_path = os.path.join(home_dir, args.csv_template.format(split=split))
    df = pd.read_csv(csv_path)
    for col in COMP_COLS:
        df[col] = as_bool(df[col])

    durations = []
    for video_id in df['video_id'].astype(str):
        video_path = os.path.join(raw_data_dir, split, video_id + '.mp4')
        if not os.path.exists(video_path):
            print(f"  [warn] missing video, skipping: {video_path}")
            durations.append(np.nan)
            continue
        dur = video_duration_seconds(video_path)
        if dur is None:
            print(f"  [warn] ffprobe failed, skipping: {video_path}")
        durations.append(np.nan if dur is None else dur)
    df['duration_s'] = durations
    return df


def category_mask(df: pd.DataFrame, col: str | None) -> pd.Series:
    """Boolean row mask for a category column (None => no complication)."""
    if col == '__all__':
        return pd.Series(True, index=df.index)
    if col is None:  # "None" category: no complication flags set
        return ~df[COMP_COLS].any(axis=1)
    return df[col]


def category_stats(df: pd.DataFrame, col: str | None) -> tuple[int, str]:
    """Return (#videos, 'mean +/- std') for a category, ignoring missing durations."""
    mask = category_mask(df, col)
    n_videos = int(mask.sum())
    durs = df.loc[mask, 'duration_s'].dropna().to_numpy()
    if durs.size == 0:
        return n_videos, '--'
    mean = fmt_duration(durs.mean())
    std = fmt_duration(durs.std(ddof=1)) if durs.size > 1 else fmt_duration(0)
    return n_videos, f"{mean} \u00b1 {std}"


# ---------------------------------------------------------------------------
# Compute & print
# ---------------------------------------------------------------------------

def main() -> None:
    split_dfs = {split: collect_durations(split) for split in args.splits}

    # Column headers like "Training Set" / "Validation Set".
    pretty = {'train': 'Training Set', 'val': 'Validation Set', 'test': 'Test Set'}
    headers = [pretty.get(s, s.capitalize() + ' Set') for s in args.splits]

    label_w = max(len(name) for name, _ in CATEGORIES)
    label_w = max(label_w, len('Complication'))
    dur_w = 20  # width of the "mean +/- std" column

    # Header rows.
    top = f"{'Complication':<{label_w}}"
    sub = f"{'':<{label_w}}"
    for head in headers:
        top += f"  {head:<{6 + 2 + dur_w}}"
        sub += f"  {'#Videos':<6}  {'Avg. Duration':<{dur_w}}"
    print(top.rstrip())
    print(sub.rstrip())

    # Data rows.
    for name, col in CATEGORIES:
        line = f"{name:<{label_w}}"
        for split in args.splits:
            n_videos, dur = category_stats(split_dfs[split], col)
            line += f"  {n_videos:<6}  {dur:<{dur_w}}"
        print(line.rstrip())


if __name__ == '__main__':
    main()
