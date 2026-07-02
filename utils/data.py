import os
import pandas as pd
import json


def get_csv_path(config: dict, split: str) -> str:
    """Return the absolute path to the split-specific CSV file."""
    template = config['data']['csv_file_path']  # e.g. data/complication_data_{split}.csv
    return os.path.join(config['home_dir'], template.format(split=split))


def extract_frames(video_path, num_frames, temp_folder):
    if os.path.exists(temp_folder):
        os.system(f'rm -rf {temp_folder}/*')

    os.makedirs(temp_folder, exist_ok=True)
    os.system(f'ffmpeg -hide_banner -loglevel error -i {video_path} -q:v 2 -start_number 0 -vframes {num_frames} {temp_folder}/%06d.jpg')
    return

def load_df_with_kp(config, suffix):
    df = pd.read_csv(config['data']['csv_file_path'])
    df['video_id'] = df['video_id'].apply(lambda x: x if x.endswith(suffix) else x + suffix)
    return df


def get_exp_path(config: dict, key: str, complication_key: str,
                split: str | None = None) -> str:
    """
    Build a complication-scoped experiment path.

    Returns  <home_dir>/<data[key]>/<complication_key>[/<split>]
    """
    base = os.path.join(config['home_dir'], config['data'][key], complication_key)
    return os.path.join(base, split) if split else base


def save_vlm_frames(config: dict, complication_key: str, split: str,
                    video_id: str, occ_idx: int, key_frame: int,
                    frames: list, frame_indices: list, tag: str = '') -> None:
    """
    Persist the exact frames sent to the VLM for inspection/debugging.

    Layout:
        <home_dir>/<data['vis_output_dir']>/<complication_key>/<split>/<stem>[__tag]/
            occ<occ_idx>_kf<key_frame>_f<frame_idx>.jpg

    These images are write-only debugging artefacts — the pipeline never reads
    them back. `vis_output_dir` defaults to 'experiment-data/vis/' when absent
    from config so existing configs keep working. `tag` (e.g. 'random') is
    appended to the per-video folder so ablation runs don't overwrite the
    frames saved by the normal risk-scoring run.
    """
    vis_dir = config['data'].get('vis_output_dir', 'experiment-data/vis/')
    stem    = video_id.replace('.mp4', '')
    if tag:
        stem = f"{stem}__{tag}"
    out_dir = os.path.join(config['home_dir'], vis_dir,
                           complication_key, split, stem)
    os.makedirs(out_dir, exist_ok=True)
    for img, fidx in zip(frames, frame_indices):
        fname = f"occ{occ_idx:02d}_kf{int(key_frame):06d}_f{int(fidx):06d}.jpg"
        img.save(os.path.join(out_dir, fname))