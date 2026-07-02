"""
Iris Prolapse – VLM classification stage (second stage).

Loads the top-k occurrence windows written by risk_scoring.py
(<video_id>_occurrences.json), extracts the key frame for each window,
and sends it to a VLM (Azure OpenAI GPT) for binary iris-prolapse
classification.

Output
------
<result_dir>/iris-prolapse/<stem>.json  (experiment_info dict)
{
    'name': 'Iris Prolapse Detection',
    'timestamp': ...,
    'risk_scoring': {...},
    'vlm': {'model': ..., 'prompt': ..., ...},
    'data': {'total_videos': ..., 'split': ...},
    'results': {
        '<video_id>': {
            'occurrences': [
                {'video_id': ..., 'window_start': ..., 'window_end': ...,
                 'key_frame': ..., 'score': ..., 'response': <json str>},
                ...
            ]
        },
        ...
    }
}
"""

import json
import os
import cv2
import numpy as np
import yaml
from PIL import Image
from datetime import datetime


# ---------------------------------------------------------------------------
# Frame extraction for VLM input
# ---------------------------------------------------------------------------

def get_frames_from_choice(config, video_path, iris_video_segments,
                            occurrence, temp_folder, choice="single"):
    """
    Extract PIL images for a risk window, cropped to the iris bounding box
    expanded by a configurable margin.

    The iris bbox is grown by ``config['iris-prolapse']['vlm']['bbox_margin']``
    (fraction of the box's width/height, default 0.5 → +50% in each dimension,
    clamped to the frame) so that prolapsed iris tissue herniating *beyond* the
    iris margin / through the wound stays in view.

    occurrence : dict with keys window_start, window_end, key_frame
    choice     : 'single' | 'all' | 'uniform-k' | 'stack-k'
    """
    from utils.mask_utils import get_bounding_box_numpy

    IRIS_ID = config['tracking']['IRIS_OBJ_ID']
    margin  = config['iris-prolapse']['vlm'].get('bbox_margin', 0.5)
    start = occurrence['window_start']
    end   = occurrence['window_end']
    key   = occurrence['key_frame']

    if choice == 'single':
        frames_to_extract = [key]
    elif choice == 'all':
        frames_to_extract = list(range(start, end + 1))
    elif choice.startswith('uniform-'):
        k     = int(choice.split('-')[1])
        total = end - start + 1
        if k >= total:
            frames_to_extract = list(range(start, end + 1))
        else:
            step = total / k
            frames_to_extract = [start + int(i * step) for i in range(k)]
    elif choice.startswith('stack-'):
        k      = int(choice.split('-')[1])
        half_k = k // 2
        s      = max(start, key - half_k * 5)
        e      = min(end,   key + half_k * 5)
        span   = max(1, (e - s) // k)
        frames_to_extract = list(range(s, e + 1, span))[:k]
    else:
        raise ValueError(f"Unknown frames_to_pass choice: {choice}")

    frames = []
    used_indices = []
    for frame_idx in frames_to_extract:
        frame_path = os.path.join(temp_folder, f"{frame_idx:06d}.jpg")
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        iris_mask = iris_video_segments.get(frame_idx, {}).get(IRIS_ID, None)
        if iris_mask is not None:
            iris_mask = iris_mask.astype(np.uint8).squeeze() * 255
            bbox = get_bounding_box_numpy(iris_mask)
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                # Grow the iris bbox by `margin` (split evenly across both
                # sides) so wound-side / external prolapsed tissue is retained.
                H, W = frame.shape[:2]
                pad_x = int(round((x2 - x1) * margin / 2))
                pad_y = int(round((y2 - y1) * margin / 2))
                x1 = max(0, x1 - pad_x)
                y1 = max(0, y1 - pad_y)
                x2 = min(W, x2 + pad_x)
                y2 = min(H, y2 + pad_y)
                frame = frame[y1:y2, x1:x2].copy()
        frames.append(Image.fromarray(frame))
        used_indices.append(frame_idx)

    return frames, used_indices


# ---------------------------------------------------------------------------
# Per-video VLM classification
# ---------------------------------------------------------------------------

def classify_video(config, split, video_id, video_path, prompt):
    """Run VLM classification for one iris-prolapse video."""
    from utils.llm_utils import call_azure_openai_vision_model_sdk_few_shot
    from utils.data import extract_frames

    ip_cfg   = config['iris-prolapse']
    vlm_cfg  = ip_cfg['vlm']
    home_dir = config['home_dir']

    # load pre-computed top-k windows
    rs_dir    = os.path.join(home_dir, config['data']['risk_scoring_output_dir'],
                             'iris-prolapse')
    json_path = os.path.join(rs_dir, split,
                             video_id.replace('.mp4', '_occurrences.json'))
    if not os.path.exists(json_path):
        print(f"  [vlm/iris] Occurrences JSON not found: {json_path} — skipping.")
        return None

    with open(json_path) as f:
        occurrences = json.load(f)

    if not occurrences:
        print(f"  [vlm/iris] {video_id}: no risk windows — skipping VLM.")
        return {'occurrences': []}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [vlm/iris] Cannot open {video_path} — skipping.")
        return None
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    temp_folder = os.path.join(home_dir,
                               config['data']['temp_folder_final_stage'],
                               'iris-prolapse')
    extract_frames(video_path, num_frames, temp_folder)

    # load iris masks (for crop)
    mask_key = 'mask_output_dir_pred' if split == 'test' else 'mask_output_dir'
    mask_dir  = os.path.join(home_dir, config['data'][mask_key], 'iris-prolapse')
    npz_path  = os.path.join(mask_dir, split,
                             video_id.replace('.mp4', '_segments.npz'))
    iris_segs = {}
    if os.path.exists(npz_path):
        iris_segs = np.load(npz_path, allow_pickle=True)['iris'].item()

    video_occurrences = []
    for occ_idx, occurrence in enumerate(occurrences):
        frames, frame_indices = get_frames_from_choice(
            config, video_path, iris_segs, occurrence, temp_folder,
            choice=vlm_cfg['frames_to_pass'])
        if not frames:
            continue

        from utils.data import save_vlm_frames
        save_vlm_frames(config, 'iris-prolapse', split, video_id,
                        occ_idx, occurrence['key_frame'], frames, frame_indices)

        response = call_azure_openai_vision_model_sdk_few_shot(
            prompt=prompt,
            image_input=frames,
            model=vlm_cfg['model'],
            azure_openai_api_version=vlm_cfg.get(
                'azure_openai_api_version', '2024-12-01-preview'),
            temperature=1,
        )

        video_occurrences.append({
            'video_id':     video_id,
            'window_start': occurrence['window_start'],
            'window_end':   occurrence['window_end'],
            'key_frame':    occurrence['key_frame'],
            'score':        occurrence['score'],
            'response':     response,
        })

    return {'occurrences': video_occurrences}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_vlm_classification(config: dict, split: str) -> dict:
    """
    Run VLM classification for all iris-prolapse videos.

    Returns the full experiment_info dict and saves it as a JSON file.
    """
    import pandas as pd
    from utils.data import get_csv_path

    home_dir     = config['home_dir']
    ip_cfg       = config['iris-prolapse']
    video_suffix = ip_cfg['crop']['video_suffix']
    vlm_cfg      = ip_cfg['vlm']

    csv_path = get_csv_path(config, split)
    df = pd.read_csv(csv_path)
    df['video_id'] = df['video_id'].apply(
        lambda x: x if x.endswith(video_suffix) else x + video_suffix
    )

    prompt_path = os.path.join(home_dir, vlm_cfg['prompt_file'])
    with open(prompt_path, 'r') as f:
        prompt = yaml.safe_load(f)

    # Resolve image paths to absolute so llm_utils can open them
    for ex in (prompt or {}).get('few_shot', []):
        if 'image_path' in ex:
            ex['image_path'] = os.path.join(home_dir, ex['image_path'])

    # Frame-selection mode: 'risk_score' (default) or 'random' (ablation)
    frame_selection = vlm_cfg.get('frame_selection', 'risk_score')
    is_random       = frame_selection == 'random'
    seed            = int(vlm_cfg.get('random_seed', 0))
    rng             = np.random.default_rng(seed) if is_random else None

    experiment_info = {
        'name':         'Iris Prolapse Detection',
        'timestamp':    datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'risk_scoring': ip_cfg['risk_scoring'],
        'vlm': {
            'model':           vlm_cfg['model'],
            'frames_to_pass':  vlm_cfg['frames_to_pass'],
            'frame_selection': frame_selection,
            'prompt':          (prompt or {}).get('query', ''),
        },
        'data':    {'total_videos': len(df), 'split': split},
        'results': {},
    }
    if is_random:
        experiment_info['vlm']['num_random_frames'] = int(
            vlm_cfg.get('num_random_frames', 5))
        experiment_info['vlm']['random_seed'] = seed
        experiment_info['vlm']['frame_source'] = 'raw_video'

    # Random ablation segments raw frames on the fly with the iris UNet,
    # cropping to the same margin-expanded iris bbox as the normal pipeline.
    seg_model = seg_device = None
    margin = vlm_cfg.get('bbox_margin', 0.5)
    if is_random:
        from complications.vlm_random import load_seg_model, classify_video_random
        seg_model, seg_device = load_seg_model(config, 'iris')

    video_folder = os.path.join(home_dir, config['data']['cropped_data_dir'],
                                'iris-prolapse')
    result_dir = os.path.join(home_dir, config['data']['result_dir'],
                              'iris-prolapse')
    os.makedirs(result_dir, exist_ok=True)

    for _, row in df.iterrows():
        video_id   = row['video_id']
        video_path = os.path.join(video_folder, split, video_id)
        print(f"[vlm/iris] Processing {video_id}")
        if is_random:
            res = classify_video_random(
                config, split, video_id, prompt, rng, seg_model, seg_device,
                comp_key='iris-prolapse', video_suffix=video_suffix,
                margin=margin, log_tag='iris')
        else:
            res = classify_video(config, split, video_id, video_path, prompt)
        experiment_info['results'][video_id] = res

    # persist
    ts         = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_tag  = vlm_cfg['model'].replace('/', '_')
    frames_tag = vlm_cfg['frames_to_pass']
    sel_tag    = 'random' if is_random else 'risk'
    stem       = f"iris-prolapse_{model_tag}_{frames_tag}_{sel_tag}_{ts}"
    out_json   = os.path.join(result_dir, f"{stem}.json")

    serialisable = json.loads(json.dumps(experiment_info, default=_json_default))
    with open(out_json, 'w') as f:
        json.dump(serialisable, f, indent=2)
    print(f"[vlm/iris] Results saved → {out_json}")

    return experiment_info


def _json_default(obj):
    """Fallback serialiser: parse JSON strings, handle numpy types."""
    if isinstance(obj, str):
        try:
            return json.loads(obj)
        except (json.JSONDecodeError, ValueError):
            return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")
