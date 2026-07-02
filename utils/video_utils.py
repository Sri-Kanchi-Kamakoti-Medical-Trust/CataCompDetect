import os
import pandas as pd


def convert_ts_to_seconds(ts) -> int | None:
    """Convert HH:MM:SS or MM:SS or SS timestamp string to seconds."""
    if ts is None or (isinstance(ts, float) and pd.isna(ts)):
        return None
    parts = str(ts).strip().split(':')
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    return int(parts[0])


def clip_video(video_path: str, output_path: str, fps: int,
               start_seconds: int | None = None,
               end_seconds: int | None = None,
               downscale: float = 1.0):
    """
    Extract a (optionally trimmed) clip from *video_path* at *fps*.

    Parameters
    ----------
    video_path    : path to source video
    output_path   : destination .mp4 path
    fps           : output frame rate
    start_seconds : clip start in seconds (None = beginning of video)
    end_seconds   : clip end   in seconds (None = end of video)
    downscale     : spatial scale factor, e.g. 0.5 halves both dimensions
    """
    trim = (start_seconds is not None) and (end_seconds is not None)
    trim_flags = f'-ss {start_seconds} -to {end_seconds} ' if trim else ''
    scale_filter = (f'scale=iw*{downscale}:ih*{downscale}'
                    if downscale != 1.0 else '')
    vf = f'-vf "{scale_filter}"' if scale_filter else ''

    cmd = (
        f'ffmpeg -hide_banner -loglevel error -y -i "{video_path}" {trim_flags}'
        f'-r {fps} {vf} -c:v libx264 -crf 23 -preset medium -an "{output_path}"'
    )
    ret = os.system(cmd)
    if ret != 0:
        print(f"  [video_utils] ffmpeg returned {ret} for {video_path}")


def run_crop(config: dict, split: str, complication_key: str,
             downscale: float = 1.0):
    """
    Crop / extract videos for *complication_key* using its crop config.

    Parameters
    ----------
    config           : full parsed config.yaml dict
    split            : 'train' | 'val' | 'test'
    complication_key : key in config, e.g. 'pcr', 'vitreous', 'iris_prolapse'
    downscale        : spatial downscale factor (1.0 = no change)
    """
    home_dir = config['home_dir']
    crop_cfg = config[complication_key]['crop']

    fps = crop_cfg['fps']
    video_suffix = crop_cfg['video_suffix']
    start_col = crop_cfg.get('start_col')   # None → full video
    end_col = crop_cfg.get('end_col')       # None → full video

    raw_data_dir = config['data']['raw_data_dir']
    cropped_dir = os.path.join(home_dir, config['data']['cropped_data_dir'],
                               complication_key)
    from utils.data import get_csv_path
    csv_path = get_csv_path(config, split)

    os.makedirs(os.path.join(cropped_dir, split), exist_ok=True)

    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        video_name = str(row['video_id'])
        video_path = os.path.join(raw_data_dir, split, video_name + '.mp4')

        if not os.path.exists(video_path):
            print(f"  [crop/{complication_key}] Not found: {video_path} — skipping.")
            continue

        output_path = os.path.join(cropped_dir, split, video_name + video_suffix)
        if os.path.exists(output_path):
            print(f"  [crop/{complication_key}] Already exists: {output_path} — skipping.")
            continue

        # Resolve optional start / end timestamps
        start_seconds = None
        end_seconds = None
        if start_col and end_col:
            start_seconds = convert_ts_to_seconds(row.get(start_col))
            end_seconds = convert_ts_to_seconds(row.get(end_col))
            if start_seconds is None or end_seconds is None:
                print(f"  [crop/{complication_key}] Missing timestamps for "
                      f"{video_name} — skipping.")
                continue

        clip_video(video_path, output_path, fps,
                   start_seconds, end_seconds, downscale)
        print(f"  [crop/{complication_key}] Saved → {output_path}")

    print(f"[crop/{complication_key}] Done — {split}")
