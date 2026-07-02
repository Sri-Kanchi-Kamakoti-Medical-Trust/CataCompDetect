"""
UNet-based per-frame iris and pupil mask generation.
Two TernausNet11 models (one for iris, one for pupil) run independently on every frame .
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


def process_and_clean_mask(output, retain_area_threshold=0.03):
    """
    Binarise, morphologically close, and remove small noise components.

    Parameters
    ----------
    output : np.ndarray   shape (H, W), float logit or 0/255 uint8
    retain_area_threshold : float
        Components smaller than this fraction of total image area are removed
        (unless they are the single largest component).

    Returns
    -------
    np.ndarray  shape (1, H, W), dtype bool
    """
    output = (output > 0).astype(np.uint8)
    kernel = np.ones((10, 10), np.uint8)
    output = cv2.morphologyEx(
        output, cv2.MORPH_CLOSE, kernel
    ).reshape(output.shape[0], output.shape[1], -1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        output[:, :, 0], connectivity=8
    )
    total_area = output.shape[0] * output.shape[1]
    largest_idx = (np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
                   if num_labels > 1 else 1)
    for j in range(1, num_labels):
        area = stats[j, cv2.CC_STAT_AREA]
        if area < retain_area_threshold * total_area and j != largest_idx:
            output[labels == j] = 0

    # Return as (1, H, W) bool to match SAM2 output convention
    output = (output * 255).astype(np.uint8).transpose(2, 0, 1)
    return output.astype(np.bool_)


def _load_unet(checkpoint_path, device):
    """Load a TernausNet11 checkpoint and return it in eval mode."""
    from utils.model import TernausNet11
    model = TernausNet11(num_classes=2, num_filters=32, pretrained=False)
    model = nn.DataParallel(model)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model


def load_single_unet(config, obj_name, device=None):
    """
    Load one TernausNet11 UNet ('iris' or 'pupil') for on-the-fly segmentation.

    Returns (model, device). Used by the random-frame VLM ablation, which must
    segment raw-video frames that were never tracked by the normal pipeline.
    """
    home_dir = config['home_dir']
    unet_cfg = config['tracking']['unet']
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = os.path.join(home_dir, unet_cfg[f'{obj_name}_checkpoint'])
    return _load_unet(ckpt, device), device


def segment_frame_bgr(model, frame_bgr, device):
    """
    Run a single UNet on one BGR frame and return a (1, H, W) bool mask.

    Mirrors the per-frame inference in extract_and_save_masks so the random
    ablation produces masks identical in format to the tracked ones.
    """
    frame_tensor = (torch.from_numpy(frame_bgr.transpose(2, 0, 1))
                    .float().unsqueeze(0).to(device))
    with torch.no_grad():
        out = model(frame_tensor)
    raw = (torch.argmax(out, dim=1).squeeze().cpu().numpy() == 1
           ).astype(np.uint8) * 255
    return process_and_clean_mask(raw)


def visualize_masks(config, split, video_id, video_meta, temp_folder,
                    iris_segs, pupil_segs, output_dir):
    from utils.mask_utils import overlay_mask

    h, w = video_meta['height'], video_meta['width']
    fps = video_meta['fps']
    num_frames = video_meta['num_frames']

    avi_path = os.path.join(output_dir, split,
                            video_id.replace('.mp4', '_tracked.avi'))
    os.makedirs(os.path.dirname(avi_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(avi_path, fourcc, fps=fps, frameSize=(w * 2, h))

    IRIS_ID = config['tracking']['IRIS_OBJ_ID']
    PUPIL_ID = config['tracking']['PUPIL_OBJ_ID']

    for frame_idx in tqdm(range(num_frames),
                          desc=f"Visualising {video_id}"):
        frame_path = os.path.join(temp_folder, f"{frame_idx:06d}.jpg")
        frame = cv2.imread(frame_path)
        if frame is None:
            break

        fi = frame.copy()
        fp = frame.copy()

        iris_mask = iris_segs.get(frame_idx, {}).get(IRIS_ID, None)
        if iris_mask is not None:
            fi = overlay_mask(fi, iris_mask, IRIS_ID, alpha=0.5)

        pupil_mask = pupil_segs.get(frame_idx, {}).get(PUPIL_ID, None)
        if pupil_mask is not None:
            fp = overlay_mask(fp, pupil_mask, PUPIL_ID, alpha=0.5)

        out.write(np.hstack((fi, fp)))

    out.release()
    mp4 = avi_path.replace('.avi', '.mp4')
    os.system(f'ffmpeg -y -i "{avi_path}" -c:v libx264 -crf 23 '
              f'-preset medium "{mp4}"')
    os.remove(avi_path)


def extract_and_save_masks(config, split, video_id, video_path,
                            unet_models, output_dir, temp_folder,
                            visualize=False):
    """Run UNet on every frame of one video and save the .npz mask file.

    unet_models may contain 'iris', 'pupil', or both keys.
    Only the models present are run; absent channels are stored as empty dicts.
    """
    from utils.data import extract_frames

    if not os.path.exists(video_path):
        print(f"  [track/unet] Video not found: {video_path} — skipping.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [track/unet] Cannot open: {video_path} — skipping.")
        return

    npz_path = os.path.join(output_dir, split, video_id.replace('.mp4', '_segments.npz'))
    if config['tracking'].get('overwrite_existing_masks', False) is False and os.path.exists(npz_path):
        print(f"  [track/unet] Masks already exist: {npz_path} — skipping.")
        return


    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"  [track/unet] {video_id}: {w}x{h}, {fps:.1f} fps, "
          f"{num_frames} frames")

    extract_frames(video_path, num_frames, temp_folder)

    IRIS_ID = config['tracking']['IRIS_OBJ_ID']
    PUPIL_ID = config['tracking']['PUPIL_OBJ_ID']

    iris_segs = {}
    pupil_segs = {}

    run_iris  = 'iris'  in unet_models
    run_pupil = 'pupil' in unet_models

    device = next(iter(unet_models.values())).parameters().__next__().device if False else \
             next(next(iter(unet_models.values())).parameters()).device

    for frame_idx in tqdm(range(num_frames),
                          desc=f"  segmenting {video_id}"):
        frame_path = os.path.join(temp_folder, f"{frame_idx:06d}.jpg")
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

        # BGR -> (C, H, W) float tensor
        frame_tensor = (torch.from_numpy(frame.transpose(2, 0, 1))
                        .float().unsqueeze(0).to(device))

        with torch.no_grad():
            if run_iris:
                iris_out = unet_models['iris'](frame_tensor)
            if run_pupil:
                pupil_out = unet_models['pupil'](frame_tensor)

        if run_iris:
            iris_raw = (torch.argmax(iris_out, dim=1)
                        .squeeze().cpu().numpy() == 1).astype(np.uint8) * 255
            iris_segs[frame_idx] = {IRIS_ID: process_and_clean_mask(iris_raw)}

        if run_pupil:
            pupil_raw = (torch.argmax(pupil_out, dim=1)
                         .squeeze().cpu().numpy() == 1).astype(np.uint8) * 255
            pupil_segs[frame_idx] = {PUPIL_ID: process_and_clean_mask(pupil_raw)}

    os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    npz_path = os.path.join(output_dir, split,
                            video_id.replace('.mp4', '_segments.npz'))
    np.savez_compressed(npz_path, iris=iris_segs, pupil=pupil_segs)
    print(f"  [track/unet] Masks saved → {npz_path}")

    if visualize:
        video_meta = {'height': h, 'width': w, 'fps': fps,
                      'num_frames': num_frames}
        visualize_masks(config, split, video_id, video_meta, temp_folder,
                        iris_segs, pupil_segs, output_dir)

    del iris_segs, pupil_segs


def run_unet_tracking(config: dict, split: str, complication_key: str,
                      visualize: bool = False):
    """
    Run UNet-based mask generation for every video in the dataframe.

    Parameters
    ----------
    config : dict
        Full parsed config.yaml.
    split : str
        'train' | 'val' | 'test'
    complication_key : str
        Top-level key inside config for the complication (e.g. 'pcr').
        The shared tracking.unet section must have 'iris_checkpoint' and/or
        'pupil_checkpoint'.  A complication can override which models are
        loaded by setting 'unet_models' to a list, e.g. ['pupil'].
    visualize : bool
        Also render overlay videos for visual inspection.
    """
    import pandas as pd

    home_dir = config['home_dir']
    comp_cfg = config[complication_key]
    unet_cfg = config['tracking']['unet']
    video_suffix = comp_cfg['crop']['video_suffix']

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[track/unet] Using device: {device}")

    # Determine which models to load (default: both iris and pupil)
    models_to_load = comp_cfg.get('track', ['iris', 'pupil'])

    unet_models = {}
    if 'iris' in models_to_load and 'iris_checkpoint' in unet_cfg:
        iris_ckpt = os.path.join(home_dir, unet_cfg['iris_checkpoint'])
        unet_models['iris'] = _load_unet(iris_ckpt, device)
        print(f"[track/unet] Loaded iris model: {iris_ckpt}")
    if 'pupil' in models_to_load and 'pupil_checkpoint' in unet_cfg:
        pupil_ckpt = os.path.join(home_dir, unet_cfg['pupil_checkpoint'])
        unet_models['pupil'] = _load_unet(pupil_ckpt, device)
        print(f"[track/unet] Loaded pupil model: {pupil_ckpt}")

    if not unet_models:
        raise ValueError(f"No UNet models loaded for '{complication_key}'. "
                         f"Check tracking.unet checkpoints in config.")

    from utils.data import get_csv_path
    csv_path = get_csv_path(config, split)
    df = pd.read_csv(csv_path)
    df['video_id'] = df['video_id'].apply(
        lambda x: x if x.endswith(video_suffix) else x + video_suffix
    )

    # Use pred dir for test split (matches risk_scoring convention)
    mask_key = ('mask_output_dir_pred' if split == 'test'
                else 'mask_output_dir')
    output_dir = os.path.join(home_dir, config['data'][mask_key],
                              complication_key)
    temp_folder = os.path.join(home_dir,
                               config['data']['temp_folder_mask_extraction'],
                               complication_key)
    video_folder = os.path.join(home_dir, config['data']['cropped_data_dir'],
                                complication_key)

    print(f"[track/unet] {complication_key} | {split} | "
          f"{len(df)} videos")

    for _, row in df.iterrows():
        video_id = row['video_id']
        video_path = os.path.join(video_folder, split, video_id)
        extract_and_save_masks(
            config=config,
            split=split,
            video_id=video_id,
            video_path=video_path,
            unet_models=unet_models,
            output_dir=output_dir,
            temp_folder=temp_folder,
            visualize=visualize,
        )

    print(f"[track/unet] Done — {complication_key} / {split}")
