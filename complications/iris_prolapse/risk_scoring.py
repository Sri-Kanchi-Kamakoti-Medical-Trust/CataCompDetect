"""
Iris Prolapse – risk scoring stage (pre-phase2 + phase2).

This is the SAM-enhanced algorithm ported from the original
``cataract-surgery-anomaly-detection`` repository
(scripts ``prePhase2.py`` and ``phase2sam.py``).

Pre-phase2 (per-frame SAM-enhanced prolapse-tissue detection)
------------------------------------------------------------
For every frame:
  1.  Load the iris mask produced by the tracking stage and fit its
      minimum-enclosing circle.  Build a ring of ``ring_width`` pixels
      just outside that circle.
  2.  Run SAM2 ``AutomaticMaskGenerator`` on the original frame to obtain
      segmentation masks of every object in the scene.  These SAM object
      masks are cached per video under ``sam_cache_dir`` so subsequent
      reruns skip this expensive step.
  3.  Keep only object masks with
      ``(pixels_inside_ring / total_pixels) * 100 >= ring_overlap_threshold``
      — i.e. blobs that sit mostly in the ring around the iris.
  4.  Apply a 5-stage RGB color filter to each surviving mask to validate
      that the pixels look like iris tissue (dark, brownish-red,
      spatially coherent).
  5.  Sum the surviving pixel counts → ``prolapse_area`` for the frame.

Phase2 (event detection & top-k selection)
------------------------------------------
  1.  Keep only frames with ``prolapse_area > 0`` as the event timeline.
  2.  Walk the timeline and collect runs of *consecutive* frames whose
      ``min_area_threshold <= prolapse_area <= max_area_threshold``.
  3.  Drop events shorter than ``min_consecutive_frames``.
  4.  Merge events whose peaks are within ``event_merge_gap`` frames.
  5.  Sort the remaining events by peak ``prolapse_area`` (descending)
      and keep the top ``max_occurrences`` as the final occurrences.

Outputs (per video)
-------------------
``<risk_scoring_output_dir>/iris_prolapse/<split>/<video_id>_occurrences.json``::

    [{
        "window_start": int,   # event start frame_idx
        "window_end":   int,   # event end frame_idx
        "key_frame":    int,   # peak-area frame_idx
        "score":        float, # mean prolapse_area across the event
        "peak_area":    int,   # max prolapse_area in the event
        "duration":     int,   # #frames in the event
    }, ...]

A per-video frame-level cache is also written next to the occurrences::

    <risk_scoring_output_dir>/iris_prolapse/<split>/<video_id>_frame_cache.json

Per-video SAM2 auto-mask cache (expensive to rebuild)::

    <sam_cache_dir>/iris_prolapse/<split>/<video_id_stem>/sam_object_masks.npz
"""

import gc
import json
import os
import torch
import cv2
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# SAM2 automatic mask generator (pre-phase2) — lazy-loaded
# ---------------------------------------------------------------------------

def _build_sam2_auto_mask_generator(config):
    """Build and return a SAM2 ``AutomaticMaskGenerator``."""
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    home_dir = config['home_dir']
    ip_cfg = config['iris-prolapse']
    sam_cfg = ip_cfg['risk_scoring'].get('sam2_auto', {})

    checkpoint = os.path.join(home_dir, ip_cfg['sam2_checkpoint'])
    model_cfg = ip_cfg['sam2_config']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  [risk/iris] Loading SAM2 from {checkpoint} (device={device})")
    sam2_model = build_sam2(model_cfg, checkpoint, device=device)

    return SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=sam_cfg.get('points_per_side', 16),
        pred_iou_thresh=sam_cfg.get('pred_iou_thresh', 0.75),
        stability_score_thresh=sam_cfg.get('stability_score_thresh', 0.85),
        crop_n_layers=sam_cfg.get('crop_n_layers', 0),
        crop_n_points_downscale_factor=sam_cfg.get(
            'crop_n_points_downscale_factor', 1),
        min_mask_region_area=sam_cfg.get('min_mask_region_area', 100),
    )


class _LazySam2:
    """Defer SAM2 construction until the first call to ``.get()``.

    If every video already has a valid cache, the model is never loaded.
    """

    def __init__(self, config):
        self._config = config
        self._gen = None

    def get(self):
        if self._gen is None:
            self._gen = _build_sam2_auto_mask_generator(self._config)
        return self._gen


# ---------------------------------------------------------------------------
# SAM object-mask cache (per video)
# ---------------------------------------------------------------------------

def _sam_cache_path_for(config, split, video_id):
    home_dir = config['home_dir']
    rs_cfg = config['iris-prolapse']['risk_scoring']
    cache_root = rs_cfg.get('sam_cache_dir',
                            'experiment-data/sam_object_masks/')
    stem = video_id.replace('.mp4', '')
    return os.path.join(home_dir, cache_root, 'iris-prolapse', split, stem,
                        'sam_object_masks.npz')


class _LazySamCache:
    """Lazily read per-frame SAM masks from the on-disk NPZ cache.

    Only one frame's masks are materialised at a time. The previous
    implementation loaded *every* frame's SAM masks into a single in-memory
    dict, which on long videos (dozens of full-resolution boolean masks per
    frame × thousands of frames) exhausted RAM and crashed the machine.

    An ``.npz`` is just a zip of ``.npy`` members, and ``np.load`` reads each
    member only when it is indexed — so we keep the handle open and decode the
    masks for a frame on demand via :meth:`get`.
    """

    def __init__(self, cache_path: str):
        self._data = np.load(cache_path)
        self._files = set(self._data.files)
        # Index frame_idx -> (frame_key, num_objects) using only the tiny
        # ``_metadata`` arrays; the large mask arrays stay on disk until read.
        self._index = {}
        for key in self._files:
            if not key.endswith('_metadata'):
                continue
            frame_key = key[: -len('_metadata')]
            try:
                frame_idx = int(frame_key.split('_')[1])
            except (IndexError, ValueError):
                continue
            self._index[frame_idx] = (frame_key, int(self._data[key][0]))

    def get(self, frame_idx, default=None):
        """Return the list of boolean masks for ``frame_idx`` (loaded on demand)."""
        if frame_idx not in self._index:
            return [] if default is None else default
        frame_key, num_objects = self._index[frame_idx]
        masks = []
        for i in range(num_objects):
            obj_key = f"{frame_key}_obj_{i}"
            if obj_key in self._files:
                masks.append(self._data[obj_key].astype(bool))
        return masks

    def close(self):
        try:
            self._data.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _build_sam_cache_for_video(video_frames_dir: str,
                               num_frames: int,
                               frame_interval: int,
                               mask_generator,
                               cache_path: str,
                               video_id: str) -> "_LazySamCache":
    """Run SAM2 auto-mask generation on every frame and persist to disk.

    Masks are streamed straight into the compressed NPZ one frame at a time so
    the full set of masks is never held in memory simultaneously. The output
    layout mirrors the original prePhase2.py format::

        frame_{idx:06d}_obj_{i}      → boolean mask
        frame_{idx:06d}_metadata     → np.array([num_objects], int32)

    Returns a :class:`_LazySamCache` over the freshly written cache.
    """
    import zipfile
    from numpy.lib.format import write_array

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    num_frames_written = 0
    with zipfile.ZipFile(cache_path, 'w', zipfile.ZIP_DEFLATED,
                         allowZip64=True) as zf:
        for frame_idx in tqdm(range(0, num_frames, frame_interval),
                              desc=f"  [risk/iris/sam] {video_id}", leave=False):
            frame_path = os.path.join(video_frames_dir, f"{frame_idx:06d}.jpg")
            if not os.path.exists(frame_path):
                continue
            frame_bgr = cv2.imread(frame_path)
            if frame_bgr is None:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            try:
                masks_meta = mask_generator.generate(frame_rgb)
            except Exception as e:
                print(f"    SAM2 error on frame {frame_idx}: {e}")
                masks_meta = []

            key = f"frame_{frame_idx:06d}"
            with zf.open(f"{key}_metadata.npy", 'w') as fh:
                write_array(fh, np.array([len(masks_meta)], dtype=np.int32))
            for i, m in enumerate(masks_meta):
                with zf.open(f"{key}_obj_{i}.npy", 'w') as fh:
                    write_array(fh, m['segmentation'].astype(bool))
            num_frames_written += 1

            # Release this frame's masks before moving to the next one.
            del masks_meta, frame_bgr, frame_rgb
            if torch.cuda.is_available() and (frame_idx % 25 == 0):
                torch.cuda.empty_cache()
                gc.collect()

    print(f"  [risk/iris/sam] cache saved → {cache_path} "
          f"({num_frames_written} frames)")
    return _LazySamCache(cache_path)


# ---------------------------------------------------------------------------
# Ring / circle helpers
# ---------------------------------------------------------------------------

def _get_best_fitting_circle(iris_mask_bool: np.ndarray):
    """Fit a min-enclosing circle to the largest iris contour.

    Returns ``(center, radius)`` or ``(None, None)`` if no contour found.
    """
    if iris_mask_bool is None or not np.any(iris_mask_bool):
        return None, None

    mask_u8 = (iris_mask_bool.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    cnt = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(cnt)
    return (int(x), int(y)), int(radius)


def _create_ring_mask(shape, center, inner_radius, ring_width):
    """Build a boolean ring mask: pixels in ``[R, R+ring_width]`` from ``center``."""
    if center is None or inner_radius is None:
        return None
    mask = np.zeros(shape[:2], dtype=np.uint8)
    outer_radius = inner_radius + ring_width
    cv2.circle(mask, center, outer_radius, 255, -1)
    cv2.circle(mask, center, inner_radius, 0, -1)
    return mask > 0


def _calculate_ring_overlap(sam_mask: np.ndarray, ring_mask: np.ndarray) -> float:
    """Return the % of ``sam_mask`` pixels that fall inside ``ring_mask``."""
    total_sam_pixels = int(np.sum(sam_mask))
    if total_sam_pixels == 0:
        return 0.0
    overlap_pixels = int(np.sum(sam_mask & ring_mask))
    return (overlap_pixels / total_sam_pixels) * 100.0


# ---------------------------------------------------------------------------
# 5-stage RGB tissue filter
# ---------------------------------------------------------------------------

def _apply_color_filter_to_mask(original_bgr: np.ndarray,
                                sam_mask: np.ndarray,
                                min_component_area: int = 50) -> int:
    """Return the number of "iris-tissue" pixels inside ``sam_mask``.

    Original 5-stage filter from ``phase2sam.apply_color_filter_to_mask``:
      1. Darkness:            gray < 100
      2. Not camera edges:    r|g|b > 30
      3. Tissue RGB sum:      90 < r+g+b < 600
      4. Brownish-red tissue: r > g, r > b, 30 <= r <= 120,
                              r/(g+1) >= 1.2, r/(b+1) >= 1.2
      5. Spatial coherence:   keep only connected components with area
                              >= ``min_component_area``.
    """
    if not np.any(sam_mask):
        return 0

    mask_pixels = original_bgr[sam_mask]
    if len(mask_pixels) == 0:
        return 0

    b_vals = mask_pixels[:, 0]
    g_vals = mask_pixels[:, 1]
    r_vals = mask_pixels[:, 2]
    gray_vals = 0.299 * r_vals + 0.587 * g_vals + 0.114 * b_vals

    candidates = np.ones(len(gray_vals), dtype=bool)

    # stage 1: darkness
    candidates &= (gray_vals < 100)
    # stage 2: not camera edges
    candidates &= (r_vals > 30) | (g_vals > 30) | (b_vals > 30)
    # stage 3: plausible tissue brightness
    rgb_sum = r_vals.astype(np.int32) + g_vals.astype(np.int32) + b_vals.astype(np.int32)
    candidates &= (rgb_sum > 90) & (rgb_sum < 600)
    # stage 4: brownish-red dominance
    candidates &= (r_vals > g_vals) & (r_vals > b_vals)
    candidates &= (r_vals >= 30) & (r_vals <= 120)
    eps = 1e-6
    r_to_g = r_vals.astype(np.float32) / (g_vals.astype(np.float32) + 1.0 + eps)
    r_to_b = r_vals.astype(np.float32) / (b_vals.astype(np.float32) + 1.0 + eps)
    candidates &= (r_to_g >= 1.2) & (r_to_b >= 1.2)

    # stage 5: spatial coherence
    full_mask = np.zeros(original_bgr.shape[:2], dtype=bool)
    full_mask[sam_mask] = candidates

    mask_u8 = (full_mask.astype(np.uint8)) * 255
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8)

    final_area = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_component_area:
            final_area += int(area)
    return final_area


# ---------------------------------------------------------------------------
# Pre-phase2: per-frame prolapse_area
# ---------------------------------------------------------------------------

def _process_frame_with_sam(frame_bgr, iris_mask_bool, sam_masks,
                            ring_width, ring_overlap_threshold,
                            min_component_area):
    """Compute ``prolapse_area`` for a single frame given pre-computed SAM masks.

    Returns a dict with diagnostics or ``None`` when the frame cannot be
    processed (missing iris mask / contour / no SAM objects / no tissue).
    """
    if iris_mask_bool is None:
        return None

    center, radius = _get_best_fitting_circle(iris_mask_bool)
    if center is None:
        return None

    ring_mask = _create_ring_mask(frame_bgr.shape, center, radius, ring_width)
    if ring_mask is None:
        return None

    if not sam_masks:
        return None

    candidates = [
        m for m in sam_masks
        if _calculate_ring_overlap(m, ring_mask) >= ring_overlap_threshold
    ]

    total_prolapse_area = 0
    for cm in candidates:
        total_prolapse_area += _apply_color_filter_to_mask(
            frame_bgr, cm, min_component_area=min_component_area)

    return {
        'prolapse_area':        int(total_prolapse_area),
        'total_ring_pixels':    int(np.sum(ring_mask)),
        'sam_objects_total':    int(len(sam_masks)),
        'sam_objects_in_ring':  int(len(candidates)),
    }


# ---------------------------------------------------------------------------
# Phase2: event detection, merging, top-k selection
# ---------------------------------------------------------------------------

def _detect_prolapse_events(frame_data: list[dict],
                            window_size: int,
                            min_area: int,
                            max_area: int,
                            min_consecutive: int) -> list[dict]:
    """Sliding-window consecutive-frame event detection.

    ``frame_data`` must be sorted by ``frame_idx`` ascending and should
    only contain frames with ``prolapse_area > 0``.
    """
    if len(frame_data) < window_size:
        return []

    events = []
    i = 0
    n = len(frame_data)
    while i < n - min_consecutive + 1:
        start_idx = i
        consecutive_count = 0
        peak_area = 0
        peak_idx = i

        for j in range(i + 1, n):
            fr = frame_data[j]
            prev_fr = frame_data[j - 1]
            if (min_area <= fr['prolapse_area'] <= max_area
                    and fr['frame_idx'] == prev_fr['frame_idx'] + 1):
                consecutive_count += 1
                if fr['prolapse_area'] > peak_area:
                    peak_area = fr['prolapse_area']
                    peak_idx = j
            else:
                break

        if consecutive_count >= min_consecutive:
            end_idx = start_idx + consecutive_count - 1
            areas = [frame_data[k]['prolapse_area']
                     for k in range(start_idx, start_idx + consecutive_count)]
            events.append({
                'start_idx':      start_idx,
                'end_idx':        end_idx,
                'peak_idx':       peak_idx,
                'start_frame_idx': frame_data[start_idx]['frame_idx'],
                'end_frame_idx':   frame_data[end_idx]['frame_idx'],
                'peak_frame_idx': frame_data[peak_idx]['frame_idx'],
                'duration':       consecutive_count,
                'peak_area':      int(peak_area),
                'avg_area':       float(sum(areas) / len(areas)),
                'areas':          areas,
            })
            i = start_idx + consecutive_count
        else:
            i += 1

    return events


def _merge_nearby_events(events: list[dict], merge_gap: int) -> list[dict]:
    """Merge events whose peak frames are within ``merge_gap`` frames."""
    if len(events) <= 1:
        return events

    merged = []
    current = dict(events[0])

    for nxt in events[1:]:
        gap = nxt['peak_frame_idx'] - current['peak_frame_idx']
        if gap <= merge_gap:
            current['end_idx'] = nxt['end_idx']
            current['end_frame_idx'] = nxt['end_frame_idx']
            current['duration'] = (current['end_idx']
                                   - current['start_idx'] + 1)
            current['areas'] = current['areas'] + nxt['areas']
            if nxt['peak_area'] > current['peak_area']:
                current['peak_idx'] = nxt['peak_idx']
                current['peak_area'] = nxt['peak_area']
                current['peak_frame_idx'] = nxt['peak_frame_idx']
            current['avg_area'] = (float(sum(current['areas']))
                                   / len(current['areas']))
        else:
            merged.append(current)
            current = dict(nxt)
    merged.append(current)
    return merged


def _enforce_temporal_gap(events: list[dict], min_gap: int) -> list[dict]:
    """Drop later events whose peak is within ``min_gap`` of an earlier kept one."""
    kept = []
    for ev in events:
        if all(abs(ev['peak_frame_idx'] - k['peak_frame_idx']) >= min_gap
               for k in kept):
            kept.append(ev)
    return kept


def _events_to_occurrences(events: list[dict],
                           max_occurrences: int) -> list[dict]:
    """Sort events by peak area desc, take top-k, emit occurrence schema."""
    events = sorted(events, key=lambda e: e['peak_area'], reverse=True)
    events = events[:max_occurrences]
    occurrences = []
    for ev in events:
        occurrences.append({
            'window_start': int(ev['start_frame_idx']),
            'window_end':   int(ev['end_frame_idx']),
            'key_frame':    int(ev['peak_frame_idx']),
            'score':        round(float(ev['avg_area']), 4),
            'peak_area':    int(ev['peak_area']),
            'duration':     int(ev['duration']),
        })
    return occurrences


# ---------------------------------------------------------------------------
# Per-video scoring
# ---------------------------------------------------------------------------

def _score_video(config, split, video_id, video_path, output_dir,
                 lazy_sam, frames_root):
    """Run pre-phase2 + phase2 for a single iris-prolapse video."""
    from utils.data import extract_frames

    ip_cfg = config['iris-prolapse']
    rs_cfg = ip_cfg['risk_scoring']
    IRIS_ID = config['tracking']['IRIS_OBJ_ID']
    home_dir = config['home_dir']

    ring_width             = rs_cfg['ring_width']
    ring_overlap_threshold = rs_cfg['ring_overlap_threshold']
    min_component_area     = rs_cfg.get('min_component_area', 50)
    frame_interval         = rs_cfg.get('frame_interval', 1)
    window_size            = rs_cfg.get('window_size', 10)
    min_area               = rs_cfg['min_area_threshold']
    max_area               = rs_cfg['max_area_threshold']
    min_consecutive        = rs_cfg['min_consecutive_frames']
    event_merge_gap        = rs_cfg['event_merge_gap']
    min_temporal_gap       = rs_cfg['min_temporal_gap']
    max_occurrences        = rs_cfg['max_occurrences']
    force_recompute        = bool(rs_cfg.get('force_recompute_sam_cache', False))

    # --- load iris masks (from tracking stage) ---------------------------
    mask_key = 'mask_output_dir_pred' if split == 'test' else 'mask_output_dir'
    mask_dir = os.path.join(home_dir, config['data'][mask_key], 'iris-prolapse')
    npz_path = os.path.join(mask_dir, split,
                            video_id.replace('.mp4', '_segments.npz'))
    if not os.path.exists(npz_path):
        print(f"  [risk/iris] Mask file not found: {npz_path} — skipping.")
        return

    iris_segs = np.load(npz_path, allow_pickle=True)['iris'].item()

    # --- open video ------------------------------------------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [risk/iris] Cannot open: {video_path} — skipping.")
        return
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # --- SAM2 cache: load existing or generate fresh ---------------------
    sam_cache_path = _sam_cache_path_for(config, split, video_id)
    cache_hit = (not force_recompute) and os.path.exists(sam_cache_path)

    if cache_hit:
        print(f"  [risk/iris/sam] cache hit → {sam_cache_path}")
        per_frame_sam_masks = _LazySamCache(sam_cache_path)
    else:
        # Need SAM2 inference → we must have frames on disk.
        video_frames_dir = os.path.join(frames_root,
                                        video_id.replace('.mp4', ''))
        extract_frames(video_path, num_frames, video_frames_dir)
        per_frame_sam_masks = _build_sam_cache_for_video(
            video_frames_dir=video_frames_dir,
            num_frames=num_frames,
            frame_interval=frame_interval,
            mask_generator=lazy_sam.get(),
            cache_path=sam_cache_path,
            video_id=video_id,
        )

    # --- ensure frames are on disk for the RGB color filter --------------
    video_frames_dir = os.path.join(frames_root,
                                    video_id.replace('.mp4', ''))
    have_any_frame = os.path.isdir(video_frames_dir) and any(
        f.endswith('.jpg') for f in os.listdir(video_frames_dir))
    if not have_any_frame:
        extract_frames(video_path, num_frames, video_frames_dir)

    # --- pre-phase2 scoring loop (fast: uses cached SAM masks) -----------
    frame_data = []
    for frame_idx in tqdm(range(0, num_frames, frame_interval),
                          desc=f"  [risk/iris] {video_id}", leave=False):
        frame_path = os.path.join(video_frames_dir, f"{frame_idx:06d}.jpg")
        if not os.path.exists(frame_path):
            continue
        frame_bgr = cv2.imread(frame_path)
        if frame_bgr is None:
            continue

        iris_mask_raw = iris_segs.get(frame_idx, {}).get(IRIS_ID, None)
        if iris_mask_raw is None:
            frame_data.append({'frame_idx': frame_idx, 'prolapse_area': 0,
                               'total_ring_pixels': 0,
                               'sam_objects_total': 0,
                               'sam_objects_in_ring': 0})
            continue
        iris_mask_bool = np.asarray(iris_mask_raw).astype(bool).squeeze()

        sam_masks = per_frame_sam_masks.get(frame_idx, [])

        result = _process_frame_with_sam(
            frame_bgr, iris_mask_bool, sam_masks,
            ring_width=ring_width,
            ring_overlap_threshold=ring_overlap_threshold,
            min_component_area=min_component_area,
        )
        if result is None:
            frame_data.append({'frame_idx': frame_idx, 'prolapse_area': 0,
                               'total_ring_pixels': 0,
                               'sam_objects_total': 0,
                               'sam_objects_in_ring': 0})
        else:
            frame_data.append({'frame_idx': frame_idx, **result})

    # Done reading SAM masks — release the cache handle.
    per_frame_sam_masks.close()

    # --- save frame-level cache (non-zero frames only) -------------------
    split_out_dir = os.path.join(output_dir, split)
    os.makedirs(split_out_dir, exist_ok=True)

    non_zero_frames = [f for f in frame_data if f['prolapse_area'] > 0]

    cache_path = os.path.join(
        split_out_dir, video_id.replace('.mp4', '_frame_cache.json'))
    with open(cache_path, 'w') as f:
        json.dump({
            'video_id':        video_id,
            'total_frames':    num_frames,
            'analyzed_frames': len(non_zero_frames),
            'frames':          non_zero_frames,
        }, f, indent=2)

    # --- phase2: events → top-k occurrences ------------------------------
    events = _detect_prolapse_events(
        non_zero_frames,
        window_size=window_size,
        min_area=min_area,
        max_area=max_area,
        min_consecutive=min_consecutive,
    )
    events = _merge_nearby_events(events, event_merge_gap)
    events = _enforce_temporal_gap(events, min_temporal_gap)
    occurrences = _events_to_occurrences(events, max_occurrences)

    out_json = os.path.join(
        split_out_dir, video_id.replace('.mp4', '_occurrences.json'))
    with open(out_json, 'w') as f:
        json.dump(occurrences, f, indent=2)

    print(f"  [risk/iris] {video_id}: {num_frames} frames, "
          f"{len(non_zero_frames)} non-zero, "
          f"{len(events)} events → {len(occurrences)} occurrences → {out_json}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_risk_scoring(config: dict, split: str, visualize: bool = False):
    """Run iris prolapse risk scoring (pre-phase2 + phase2) for all videos."""
    import pandas as pd
    from utils.data import get_csv_path

    home_dir     = config['home_dir']
    video_suffix = config['iris-prolapse']['crop']['video_suffix']

    csv_path = get_csv_path(config, split)
    df = pd.read_csv(csv_path)
    df['video_id'] = df['video_id'].apply(
        lambda x: x if x.endswith(video_suffix) else x + video_suffix
    )

    video_folder = os.path.join(home_dir, config['data']['cropped_data_dir'],
                                'iris-prolapse')
    output_dir = os.path.join(home_dir,
                              config['data']['risk_scoring_output_dir'],
                              'iris-prolapse')
    frames_root = os.path.join(home_dir,
                               config['data']['temp_folder_risk_scoring'],
                               'iris-prolapse', split)
    os.makedirs(frames_root, exist_ok=True)

    print(f"[risk/iris] iris_prolapse | {split} | {len(df)} videos")

    lazy_sam = _LazySam2(config)

    for _, row in df.iterrows():
        video_id   = row['video_id']
        video_path = os.path.join(video_folder, split, video_id)
        _score_video(config, split, video_id, video_path, output_dir,
                     lazy_sam, frames_root)

    print(f"[risk/iris] Done — iris_prolapse / {split}")
