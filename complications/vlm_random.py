"""
Random-frame VLM ablation (shared across all complications).

Instead of classifying the risk-scoring windows, this samples N random frames
from the ORIGINAL (raw) surgery video, segments each frame on the fly with the
complication's UNet (iris or pupil), crops to the (optionally margin-expanded)
mask bbox, and runs the same few-shot VLM prompt.

It is an ablation against the risk-scoring frame-selection stage: "how well does
the VLM do on random raw frames vs. risk-scored windows?".  Because the raw
video was never tracked, masks are produced here at inference time rather than
loaded from experiment-data/masks/.

The heavy deps (torch via the tracking module, cv2) are imported lazily so the
normal risk-score path and the CLI stay light.
"""

import os
import cv2
import numpy as np
from PIL import Image


def load_seg_model(config, obj_name):
    """Lazily load the UNet ('iris' | 'pupil') used to segment raw frames."""
    from tracking.track_using_unet import load_single_unet
    return load_single_unet(config, obj_name)


def sample_and_segment_raw_frames(raw_video_path, n_frames, rng,
                                  seg_model, device, margin=0.0):
    """
    Sample ``n_frames`` random frames (without replacement) from a raw video,
    segment each with ``seg_model``, crop to the (margin-expanded) mask bbox,
    and return ``(pil_images, frame_indices)``.

    Frames whose segmentation is empty are passed through full (uncropped).
    ``margin`` grows the bbox by that fraction of its width/height (split evenly
    across both sides) and is clamped to the frame — matching the iris-prolapse
    crop behaviour.
    """
    from utils.mask_utils import get_bounding_box_numpy
    from tracking.track_using_unet import segment_frame_bgr

    cap = cv2.VideoCapture(raw_video_path)
    if not cap.isOpened():
        return [], []
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if num_frames <= 0:
        cap.release()
        return [], []

    k = min(n_frames, num_frames)
    sampled = sorted(rng.choice(num_frames, size=k, replace=False).tolist())

    images, indices = [], []
    for fidx in sampled:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue

        mask = segment_frame_bgr(seg_model, frame_bgr, device)  # (1, H, W) bool
        rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        m = mask.astype(np.uint8).squeeze() * 255
        bbox = get_bounding_box_numpy(m)
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            H, W = rgb.shape[:2]
            pad_x = int(round((x2 - x1) * margin / 2))
            pad_y = int(round((y2 - y1) * margin / 2))
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(W, x2 + pad_x)
            y2 = min(H, y2 + pad_y)
            crop = rgb[y1:y2, x1:x2]
            # A degenerate/tiny on-the-fly mask can yield a zero-size crop
            # (max coords are inclusive but the slice is exclusive); fall back
            # to the full frame rather than crashing on an empty image.
            if crop.size > 0:
                rgb = crop.copy()

        images.append(Image.fromarray(rgb))
        indices.append(int(fidx))

    cap.release()
    return images, indices


def classify_video_random(config, split, video_id, prompt, rng,
                          seg_model, device, *, comp_key, video_suffix,
                          margin, log_tag):
    """
    Random-frame VLM classification for one video, reading the ORIGINAL raw
    video (``raw_data_dir/<split>/<bare_id>.mp4``) rather than the cropped clip.
    """
    from utils.llm_utils import call_azure_openai_vision_model_sdk_few_shot
    from utils.data import save_vlm_frames

    vlm_cfg  = config[comp_key]['vlm']
    n_frames = int(vlm_cfg.get('num_random_frames', 5))

    # Raw video is named by the bare video_id (no complication suffix).
    if video_id.endswith(video_suffix):
        bare_id = video_id[:-len(video_suffix)]
    else:
        bare_id = video_id.replace('.mp4', '')
    raw_path = os.path.join(config['data']['raw_data_dir'], split,
                            bare_id + '.mp4')
    if not os.path.exists(raw_path):
        print(f"  [vlm/{log_tag}/random] Raw video not found: {raw_path} "
              f"— skipping.")
        return None

    frames, indices = sample_and_segment_raw_frames(
        raw_path, n_frames, rng, seg_model, device, margin=margin)
    if not frames:
        print(f"  [vlm/{log_tag}/random] {video_id}: no frames sampled "
              f"— skipping.")
        return {'occurrences': []}

    video_occurrences = []
    for occ_idx, (img, fidx) in enumerate(zip(frames, indices)):
        save_vlm_frames(config, comp_key, split, video_id,
                        occ_idx, fidx, [img], [fidx], tag='random')

        response = call_azure_openai_vision_model_sdk_few_shot(
            prompt=prompt,
            image_input=[img],
            model=vlm_cfg['model'],
            azure_openai_api_version=vlm_cfg.get(
                'azure_openai_api_version', '2024-12-01-preview'),
            temperature=1,
        )

        video_occurrences.append({
            'video_id':     video_id,
            'window_start': fidx,
            'window_end':   fidx,
            'key_frame':    fidx,
            'score':        None,
            'random':       True,
            'response':     response,
        })

    return {'occurrences': video_occurrences}
