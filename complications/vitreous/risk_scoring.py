"""
Vitreous Loss – risk scoring stage.

Algorithm per frame
-------------------
1. Load the pupil mask from the .npz tracking output.
2. Compute a polar radius profile of the pupil contour (convex hull).
3. Average the radius across each angular interval over time.
4. Flag frames where any interval's sliding-window average radius exceeds
   `threshold × global_mean_radius` (spontaneous pupil peaking).
5. Merge adjacent flagged frames per interval into windows, sort by
   radius_ratio descending, keep top-k.

Outputs (per video)
-------------------
<risk_scoring_output_dir>/vitreous-loss/<split>/<video_id>_occurrences.json
  [{
      "window_start":   int,
      "window_end":     int,
      "key_frame":      int,
      "interval":       [start_deg, end_deg],
      "average_radius": float,
      "score":          float,
      "max_ratio":      float
  }, ...]
"""

import json
import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from tqdm import trange


# ---------------------------------------------------------------------------
# Pupil shape analysis (matches notebook plot_pupil_teardrop_profile)
# ---------------------------------------------------------------------------

def plot_pupil_teardrop_profile(mask, smooth_sigma=3, peak_prom=0.05):
    """
    Analyse pupil shape for tear-drop detection.

    Args:
        mask (ndarray): Binary pupil mask (0/255 or bool).
        smooth_sigma (float): Gaussian smoothing sigma for radius signal.
        peak_prom (float): Peak prominence threshold.

    Returns:
        dict with keys: center, points, angles, radii, peaks, valleys, tear_score
    """
    _empty = {
        'center': (),
        'points': np.array([]),
        'angles': np.array([]),
        'radii':  np.array([]),
        'peaks':  np.array([]),
        'valleys': np.array([]),
        'tear_score': 0,
    }

    if mask is None:
        return _empty

    mask = (mask > 127).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return _empty

    cnt    = max(contours, key=cv2.contourArea)
    cnt    = cv2.convexHull(cnt)
    points = cnt.squeeze()

    (xc, yc), radius = cv2.minEnclosingCircle(cnt)
    center      = np.array([xc, yc])
    mask_area   = cv2.contourArea(cnt)
    circle_area = np.pi * (radius ** 2)

    if mask_area < 0.6 * circle_area:
        return {**_empty, 'center': (xc, yc)}

    radii  = np.linalg.norm(points - center, axis=1)
    angles = np.arctan2(points[:, 1] - yc, points[:, 0] - xc)
    order  = np.argsort(angles)
    angles, radii = angles[order], radii[order]

    r_smooth = gaussian_filter1d(radii, sigma=smooth_sigma)
    r_norm   = (r_smooth - np.mean(r_smooth)) / np.mean(r_smooth)

    peaks,   props   = find_peaks(r_smooth,  prominence=peak_prom)
    valleys, props_v = find_peaks(-r_smooth, prominence=peak_prom)

    strongest_peak = np.max(props['prominences']) if len(peaks) > 0 else 0
    global_std     = np.std(r_norm)
    tear_score     = strongest_peak / (global_std + 1e-6)

    return {
        'center':     (xc, yc),
        'points':     points,
        'angles':     angles,
        'radii':      r_smooth,
        'peaks':      peaks,
        'valleys':    valleys,
        'tear_score': tear_score,
    }


# ---------------------------------------------------------------------------
# Interval-wise radius over time (matches notebook)
# ---------------------------------------------------------------------------

def calc_interval_wise_radius_over_time(all_results, intervals):
    """
    Compute average radius per angular interval across frames.

    Args:
        all_results (list): Per-frame dicts from plot_pupil_teardrop_profile.
        intervals   (list): List of (start_deg, end_deg) tuples.

    Returns:
        global_radius_mean (list), interval_avg_radii (dict)
    """

    def _smooth_with_nans(arr, sigma=2):
        arr    = np.asarray(arr, dtype=float)
        result = np.copy(arr)
        isnan  = np.isnan(arr)
        idx    = 0
        while idx < len(arr):
            if isnan[idx]:
                idx += 1
                continue
            start = idx
            while idx < len(arr) and not isnan[idx]:
                idx += 1
            end = idx
            if end - start > 1:
                result[start:end] = gaussian_filter1d(arr[start:end], sigma=sigma)
        return result

    interval_avg_radii = {interval: [] for interval in intervals}
    global_radius_mean = []

    for result in all_results:
        points = result['points']
        angles = result['angles']
        radii  = result['radii']

        radii = _smooth_with_nans(radii, sigma=2)

        for interval in intervals:
            start_angle, end_angle = interval
            if start_angle < end_angle:
                idx  = np.where((np.degrees(angles) >= start_angle) &
                                (np.degrees(angles) <  end_angle))[0]
                mask = (np.degrees(angles) >= start_angle) & \
                       (np.degrees(angles) <  end_angle)
            else:
                idx  = np.where((np.degrees(angles) >= start_angle) |
                                (np.degrees(angles) <  end_angle))[0]
                mask = (np.degrees(angles) >= start_angle) | \
                       (np.degrees(angles) <  end_angle)

            avg_radius = float(np.mean(radii[mask])) if np.any(mask) else None
            interval_avg_radii[interval].append(avg_radius)

        global_radius_mean.append(float(np.mean(radii)) if len(radii) > 0
                                  else float('nan'))

    return global_radius_mean, interval_avg_radii


# ---------------------------------------------------------------------------
# High-risk segment detection (matches notebook)
# ---------------------------------------------------------------------------

def detect_high_risk_segments_by_adjacent_intv(rs_cfg, global_radius_mean,
                                               interval_avg_radii, intervals):
    window_size    = rs_cfg['window_size']
    threshold      = rs_cfg['threshold']
    window         = []
    high_risk_segs = []

    for frame_idx in range(len(global_radius_mean)):
        window.append({
            'global_radius_mean': global_radius_mean[frame_idx],
            'interval_avg_radii': {
                intv: interval_avg_radii[intv][frame_idx] for intv in intervals
            },
        })
        if len(window) > window_size:
            window.pop(0)

        for idx, interval in enumerate(intervals):
            interval_radii = [
                e['interval_avg_radii'][interval] for e in window
                if e['interval_avg_radii'][interval] is not None
            ]
            if len(interval_radii) == 0:
                continue
            avg_interval_radius = np.mean(interval_radii)

            prev_intv = intervals[idx - 1 if idx > 0 else len(intervals) - 1]
            next_intv = intervals[idx + 1 if idx < len(intervals) - 1 else 0]

            prev_radii = [e['interval_avg_radii'][prev_intv] for e in window
                          if e['interval_avg_radii'][prev_intv] is not None]
            next_radii = [e['interval_avg_radii'][next_intv] for e in window
                          if e['interval_avg_radii'][next_intv] is not None]

            avg_prev_radius = np.mean(prev_radii) if prev_radii else None
            avg_next_radius = np.mean(next_radii) if next_radii else None

            if avg_prev_radius is None or avg_next_radius is None:
                continue

            global_radii = [e['global_radius_mean'] for e in window
                            if e['global_radius_mean'] is not None]
            if len(global_radii) == 0:
                continue
            avg_global_radius = np.mean(global_radii)

            if avg_interval_radius >= threshold * avg_global_radius:
                high_risk_segs.append((
                    frame_idx, interval,
                    avg_interval_radius,
                    avg_interval_radius / avg_global_radius,
                ))

    # dedup: keep highest-ratio interval per frame
    high_risk_segs.sort(key=lambda x: (x[0], -x[3]))
    filtered = []
    for seg in high_risk_segs:
        if not filtered or seg[0] != filtered[-1][0]:
            filtered.append(seg)

    # merge consecutive frames within each interval
    merged = []
    for intv in intervals:
        segs = sorted([s for s in filtered if s[1] == intv])
        if not segs:
            continue

        st = segs[0][0];  en = st;  max_frame = st
        max_ratio         = segs[0][3]
        avg_radius_list   = [segs[0][2]]
        radius_ratio_list = [segs[0][3]]

        for j in range(1, len(segs)):
            if segs[j][0] == en + 1:
                en = segs[j][0]
                if segs[j][3] > max_ratio:
                    max_ratio  = segs[j][3]
                    max_frame  = segs[j][0]
                avg_radius_list.append(segs[j][2])
                radius_ratio_list.append(segs[j][3])
            else:
                merged.append({
                    'window_start':   int(st),
                    'window_end':     int(en),
                    'key_frame':      int(max_frame),
                    'interval':       list(intv),
                    'average_radius': float(np.mean(avg_radius_list)),
                    'score':          float(np.mean(radius_ratio_list)),
                    'max_ratio':      float(max_ratio),
                })
                st = segs[j][0];  en = st;  max_frame = st
                max_ratio         = segs[j][3]
                avg_radius_list   = [segs[j][2]]
                radius_ratio_list = [segs[j][3]]

        merged.append({
            'window_start':   int(st),
            'window_end':     int(en),
            'key_frame':      int(max_frame),
            'interval':       list(intv),
            'average_radius': float(np.mean(avg_radius_list)),
            'score':          float(np.mean(radius_ratio_list)),
            'max_ratio':      float(max_ratio),
        })

    return merged


# ---------------------------------------------------------------------------
# Per-video scoring
# ---------------------------------------------------------------------------

def score_video(config, split, video_id, video_path, output_dir):
    from utils.data import extract_frames

    rs_cfg   = config['vitreous-loss']['risk_scoring']
    max_k    = rs_cfg['max_occurrences']
    num_intv = rs_cfg['num_intervals']
    PUPIL_ID = config['tracking']['PUPIL_OBJ_ID']
    home_dir = config['home_dir']

    # angular intervals
    intv_size = 360 / num_intv
    intervals = [
        (i, i + intv_size)
        for i in range(-180, 180, int(360 / num_intv))
    ]

    # load pupil masks
    mask_key = 'mask_output_dir_pred' if split == 'test' else 'mask_output_dir'
    mask_dir = os.path.join(home_dir, config['data'][mask_key], 'vitreous-loss')
    npz_path = os.path.join(mask_dir, split,
                            video_id.replace('.mp4', '_segments.npz'))
    if not os.path.exists(npz_path):
        print(f"  [risk/vitreous] Mask file not found: {npz_path} — skipping.")
        return

    pupil_segs = np.load(npz_path, allow_pickle=True)['pupil'].item()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [risk/vitreous] Cannot open: {video_path} — skipping.")
        return
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    temp_folder = os.path.join(home_dir,
                               config['data']['temp_folder_risk_scoring'],
                               'vitreous-loss')
    extract_frames(video_path, num_frames, temp_folder)

    # per-frame teardrop profiling
    all_results = []
    for frame_idx in trange(num_frames, desc=f"  [risk/vitreous] {video_id}",
                            leave=False):
        mask_raw = pupil_segs.get(frame_idx, {}).get(PUPIL_ID, None)
        mask_u8  = mask_raw.astype(np.uint8).squeeze() * 255 \
                   if mask_raw is not None else None
        result = plot_pupil_teardrop_profile(mask_u8, smooth_sigma=2,
                                             peak_prom=0.03)
        all_results.append(result)

    # interval-wise radius over time
    global_radius_mean, interval_avg_radii = \
        calc_interval_wise_radius_over_time(all_results, intervals)

    # detect and merge high-risk segments
    merged = detect_high_risk_segments_by_adjacent_intv(
        rs_cfg, global_radius_mean, interval_avg_radii, intervals)

    # top-k by radius_ratio
    merged.sort(key=lambda x: x['score'], reverse=True)
    occurrences = merged[:max_k]

    os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    out_json = os.path.join(output_dir, split,
                            video_id.replace('.mp4', '_occurrences.json'))
    with open(out_json, 'w') as f:
        json.dump(occurrences, f, indent=2)

    print(f"  [risk/vitreous] {video_id}: {num_frames} frames → "
          f"{len(merged)} segments → top {len(occurrences)} → {out_json}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_risk_scoring(config: dict, split: str, visualize: bool = False):
    """Run vitreous risk scoring for every video in the CSV."""
    import pandas as pd
    from utils.data import get_csv_path

    home_dir     = config['home_dir']
    video_suffix = config['vitreous-loss']['crop']['video_suffix']

    csv_path = get_csv_path(config, split)
    df = pd.read_csv(csv_path)
    df['video_id'] = df['video_id'].apply(
        lambda x: x if x.endswith(video_suffix) else x + video_suffix
    )

    video_folder = os.path.join(home_dir, config['data']['cropped_data_dir'],
                                'vitreous-loss')
    output_dir   = os.path.join(home_dir,
                                config['data']['risk_scoring_output_dir'],
                                'vitreous-loss')

    print(f"[risk/vitreous] vitreous-loss | {split} | {len(df)} videos")

    for _, row in df.iterrows():
        video_id   = row['video_id']
        video_path = os.path.join(video_folder, split, video_id)
        score_video(config, split, video_id, video_path, output_dir)

    print(f"[risk/vitreous] Done — vitreous-loss / {split}")
