"""
PCR – risk scoring stage (first stage).

For each cropped video, computes a per-frame edge-based risk signal inside the
iris region.  The core idea: after PCR the lens capsule ruptures, causing edges
inside the dilated pupil to appear in the iris ROI.

Algorithm per frame
-------------------
1. Load iris and pupil masks from the .npz tracking output.
2. Crop to the iris bounding box.
3. Sharpen + CLAHE-enhance the crop.
4. Canny edge detection.
5. Mask edges to the (eroded) pupil region.
6. Keep the largest connected component; record its diagonal length.

Outputs (per video)
-------------------
<risk_scoring_output_dir>/pcr/<split>/<video_id>_edge_stats.pkl
  Raw per-frame list for debugging/visualisation.

<risk_scoring_output_dir>/pcr/<split>/<video_id>_occurrences.json
  Top-k risk windows ready for VLM consumption:
  [{"window_start": int, "window_end": int, "key_frame": int, "score": float}, ...]
"""

import os
import json
import cv2
import numpy as np
import pickle
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Window-selection helpers
# ---------------------------------------------------------------------------

def sliding_window_threshold(signal, window_size=10, threshold=0.65):
    """Return windows where ≥ half of frames exceed the threshold."""
    occurrences = []
    for i in range(len(signal) - window_size + 1):
        window = signal[i:i + window_size]
        if np.sum(np.array(window) >= threshold) >= window_size / 2:
            if not occurrences or (i - occurrences[-1][1]) > window_size:
                j = int(np.argmax(window)) + i
                occurrences.append((i, i + window_size,
                                    float(np.mean(window)), j))
    return occurrences


def adaptive_sliding_window_threshold(signal, window_size=10,
                                       factor=1.5, min_threshold=0.45):
    occurrences = []
    for i in range(len(signal) - window_size + 1):
        window = signal[i:i + window_size]
        past = signal[max(0, i - window_size * 20):i]
        mean = float(np.mean(past)) if len(past) > 0 else 0.0
        threshold = max(mean * factor, min_threshold)
        if np.sum(np.array(window) >= threshold) >= window_size / 2:
            if not occurrences or (i - occurrences[-1][1]) >= window_size:
                j = int(np.argmax(window)) + i
                occurrences.append((i, i + window_size,
                                    float(np.mean(window)), j))
    return occurrences


def smoothed_peak_detection(signal, window_size=20, height=0.4,
                            prominence=0.1, smoothing_window=21,
                            distance=None):
    """Detect risk events as prominent *peaks* of a smoothed signal.

    Unlike the sliding-window methods, this does not require a sustained
    fraction of frames above a threshold, so brief-but-sharp PCR events
    (only a few frames long) are still detected.  Moving-average smoothing
    suppresses single-frame noise spikes, ``height`` enforces sustained
    elevation, and ``prominence`` enforces local salience.

    Each detected peak is expanded into a ``window_size``-frame window
    centred on the peak and returned in the same
    ``(start, end, score, key_frame)`` format as the other methods, so the
    downstream merge / top-k / frame-extraction logic is unchanged.  The
    score is the peak prominence (local salience), used for top-k ranking.
    """
    from scipy.signal import find_peaks

    sig = np.asarray(signal, dtype=float)
    if sig.size == 0:
        return []

    if smoothing_window and smoothing_window > 1 and sig.size >= smoothing_window:
        kernel = np.ones(smoothing_window) / smoothing_window
        smoothed = np.convolve(sig, kernel, mode='same')
    else:
        smoothed = sig

    if distance is None:
        distance = window_size

    peaks, props = find_peaks(smoothed, height=height, prominence=prominence,
                              distance=max(1, int(distance)))

    half = window_size // 2
    occurrences = []
    for idx, peak in enumerate(peaks):
        peak = int(peak)
        start = max(0, peak - half)
        end = min(sig.size, peak + half)
        score = float(props['prominences'][idx])
        occurrences.append((start, end, score, peak))
    return occurrences


def uniform_sampling(num_frames, window_size=10, k=5):
    if k >= num_frames:
        starts = list(range(num_frames - window_size + 1))
    else:
        step = (num_frames - window_size) / max(k - 1, 1)
        starts = [int(i * step) for i in range(k)]
    return [(st, st + window_size, 0.0, st + window_size // 2)
            for st in starts]


def select_top_k_windows(largest_edge_stats, pupil_segs, config):
    """
    Normalise the per-frame edge signal, run the configured window-selection
    method, merge overlapping windows, and return the top-k occurrences.

    Returns
    -------
    list of dict  [{window_start, window_end, key_frame, score}, ...]
    """
    rs_cfg = config['pcr']['risk_scoring']
    method = rs_cfg['method']
    window_size = rs_cfg['window_size']
    threshold = rs_cfg['threshold']
    k = rs_cfg['max_occurrences']
    PUPIL_ID = config['tracking']['PUPIL_OBJ_ID']

    edge_data = [
        (s['stats'][0][2]
         if s['stats'] and len(s['stats'][0]) > 2 and s['stats'][0][2] > 0
         else 0.0)
        for s in largest_edge_stats
    ]
    pupil_areas = [
        float(np.sum(pupil_segs.get(int(s['frame_idx']), {}).get(
            PUPIL_ID, np.zeros((1, 1)))))
        for s in largest_edge_stats
    ]
    normalized = [
        p / (a ** 0.5) if a > 0 else 0.0
        for p, a in zip(edge_data, pupil_areas)
    ]

    if method == 'sliding_window_threshold':
        raw = sliding_window_threshold(normalized, window_size, threshold)
    elif method == 'adaptive_sliding_window_threshold':
        raw = adaptive_sliding_window_threshold(normalized, window_size,
                                                min_threshold=threshold)
    elif method == 'smoothed_peak_detection':
        raw = smoothed_peak_detection(
            normalized, window_size,
            height=threshold,
            prominence=rs_cfg.get('prominence', 0.1),
            smoothing_window=rs_cfg.get('smoothing_window', 21),
            distance=rs_cfg.get('peak_distance', window_size),
        )
    elif method.startswith('uniform-'):
        k_uniform = int(method.split('-')[1])
        raw = uniform_sampling(len(normalized), window_size, k_uniform)
    else:
        raise ValueError(f"Unknown risk scoring method: {method}")

    # Merge overlapping windows
    merged = []
    if raw:
        st, en = raw[0][0], raw[0][1]
        avgs, key_frame = [raw[0][2]], raw[0][3]
        for i in range(1, len(raw)):
            st2, en2 = raw[i][0], raw[i][1]
            if st2 <= en and (en2 - st) <= window_size * 3:
                en = max(en, en2)
                avgs.append(raw[i][2])
                if raw[i][2] == max(avgs):
                    key_frame = raw[i][3]
            else:
                merged.append((st, en, sum(avgs) / len(avgs), key_frame))
                st, en, avgs, key_frame = st2, en2, [raw[i][2]], raw[i][3]
        merged.append((st, en, sum(avgs) / len(avgs), key_frame))

    merged = sorted(merged, key=lambda x: x[2], reverse=True)[:k]

    return [
        {
            'window_start': int(occ[0]),
            'window_end':   int(occ[1]),
            'key_frame':    int(occ[3]),
            'score':        round(occ[2], 6),
        }
        for occ in merged
    ]


# ---------------------------------------------------------------------------
# Per-video scoring
# ---------------------------------------------------------------------------

def score_video(config, split, video_id, video_path, output_dir,
                mask_dir, temp_folder, visualize=False):
    """Compute edge-perimeter risk scores for one PCR video."""
    from utils.mask_utils import get_bounding_box_numpy
    from utils.data import extract_frames

    # ---- open video -------------------------------------------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [risk/pcr] Cannot open {video_path} — skipping.")
        return

    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"  [risk/pcr] {video_id}: {w}x{h}, {fps:.1f} fps, "
          f"{num_frames} frames")

    # ---- extract frames ---------------------------------------------------
    extract_frames(video_path, num_frames, temp_folder)

    # ---- load masks -------------------------------------------------------
    npz_path = os.path.join(mask_dir, split,
                            video_id.replace('.mp4', '_segments.npz'))
    if not os.path.exists(npz_path):
        print(f"  [risk/pcr] Mask file not found: {npz_path} — skipping.")
        return

    detected = np.load(npz_path, allow_pickle=True)
    iris_segs = detected['iris'].item()
    pupil_segs = detected['pupil'].item()

    IRIS_ID = config['tracking']['IRIS_OBJ_ID']
    PUPIL_ID = config['tracking']['PUPIL_OBJ_ID']

    largest_edge_stats = []

    if visualize:
        out_path = os.path.join(output_dir, split,
                                video_id.replace('.mp4', '_edge_map.avi'))
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        vis_writer = cv2.VideoWriter(out_path, fourcc, fps, (w * 3, h))

    # ---- per-frame scoring ------------------------------------------------
    for frame_idx in tqdm(range(num_frames),
                          desc=f"  scoring {video_id}"):
        frame_path = os.path.join(temp_folder, f"{frame_idx:06d}.jpg")
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

        iris_mask = iris_segs.get(frame_idx, {}).get(IRIS_ID, None)
        pupil_mask = pupil_segs.get(frame_idx, {}).get(PUPIL_ID, None)
        if iris_mask is None or pupil_mask is None:
            continue

        iris_mask = iris_mask.astype(np.uint8).squeeze() * 255
        pupil_mask = pupil_mask.astype(np.uint8).squeeze() * 255

        bbox = get_bounding_box_numpy(iris_mask)
        if bbox is None:
            continue
        min_x, min_y, max_x, max_y = bbox
        if min_x >= max_x or min_y >= max_y:
            continue

        iris_roi = frame[min_y:max_y, min_x:max_x, :]
        pupil_roi = pupil_mask[min_y:max_y, min_x:max_x]

        # sharpen + CLAHE
        blur = cv2.GaussianBlur(iris_roi, (9, 9), 10.0)
        iris_roi = cv2.addWeighted(iris_roi, 1.5, blur, -0.5, 0)
        clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(cv2.cvtColor(iris_roi, cv2.COLOR_BGR2GRAY))
        edges = cv2.Canny(enhanced, 60, 80)

        pupil_roi = cv2.erode(pupil_roi,
                              np.ones((15, 15), np.uint8), iterations=1)
        edges = cv2.bitwise_and(edges, pupil_roi)

        num_comp, components, stats, _ = cv2.connectedComponentsWithStats(edges)

        top_k_stats = []
        if num_comp > 1:
            comp_sizes = []
            for i in range(1, num_comp):
                comp_mask = np.zeros_like(edges)
                comp_mask[components == i] = 255
                cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                bx, by, bw, bh = cv2.boundingRect(cnts[0])
                diag = np.sqrt(bw ** 2 + bh ** 2)
                comp_sizes.append((i, int(stats[i, cv2.CC_STAT_AREA]), diag))

            comp_sizes.sort(key=lambda x: x[2], reverse=True)
            top_k_stats = [(c[0], c[1], c[2]) for c in comp_sizes[:1]]

        largest_edge_stats.append({
            'frame_idx': frame_idx,
            'stats': top_k_stats,
        })

        if visualize:
            edge_frame = np.zeros_like(frame)
            edge_frame[min_y:max_y, min_x:max_x, :] = np.stack(
                [edges, edges, edges], axis=-1)
            vis_writer.write(np.hstack((frame, edge_frame, edge_frame)))

    # ---- save raw per-frame stats (pkl) -----------------------------------
    os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    out_pkl = os.path.join(output_dir, split,
                           video_id.replace('.mp4', '_edge_stats.pkl'))
    with open(out_pkl, 'wb') as f:
        pickle.dump(largest_edge_stats, f)

    # ---- select top-k windows and save JSON --------------------------------
    occurrences = select_top_k_windows(largest_edge_stats, pupil_segs, config)
    out_json = os.path.join(output_dir, split,
                            video_id.replace('.mp4', '_occurrences.json'))
    with open(out_json, 'w') as f:
        json.dump(occurrences, f, indent=2)

    print(f"  [risk/pcr] {len(largest_edge_stats)} frames scored, "
          f"{len(occurrences)} windows → {out_json}")

    if visualize:
        vis_writer.release()
        avi = os.path.join(output_dir, split,
                           video_id.replace('.mp4', '_edge_map.avi'))
        mp4 = avi.replace('.avi', '.mp4')
        os.system(f'ffmpeg -y -i "{avi}" -c:v libx264 -crf 23 '
                  f'-preset medium "{mp4}"')
        os.remove(avi)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_risk_scoring(config: dict, split: str, visualize: bool = False):
    """
    Run edge-perimeter risk scoring for every PCR video.

    Parameters
    ----------
    config : dict
        Full parsed config.yaml.
    split : str
        'train' | 'val' | 'test'
    visualize : bool
        Save edge-map overlay videos alongside the pkl files.
    """
    import pandas as pd

    home_dir = config['home_dir']
    pcr_cfg = config['pcr']
    video_suffix = pcr_cfg['crop']['video_suffix']

    from utils.data import get_csv_path
    csv_path = get_csv_path(config, split)
    df = pd.read_csv(csv_path)
    df['video_id'] = df['video_id'].apply(
        lambda x: x if x.endswith(video_suffix) else x + video_suffix
    )

    video_folder = os.path.join(home_dir, config['data']['cropped_data_dir'],
                                'pcr')
    output_dir = os.path.join(home_dir,
                              config['data']['risk_scoring_output_dir'], 'pcr')
    mask_key = 'mask_output_dir_pred' if split == 'test' else 'mask_output_dir'
    mask_dir = os.path.join(home_dir, config['data'][mask_key], 'pcr')
    temp_folder = os.path.join(home_dir,
                               config['data']['temp_folder_risk_scoring'], 'pcr')

    for _, row in df.iterrows():
        video_id = row['video_id']
        video_path = os.path.join(video_folder, split, video_id)
        score_video(config, split, video_id, video_path, output_dir,
                    mask_dir, temp_folder, visualize)

    print(f"[risk_scoring/pcr] Done — {split}")
