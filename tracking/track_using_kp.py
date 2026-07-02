"""
SAM2-based iris and pupil tracking from keypoint annotations.

Used by: PCR, Vitreous.

Each video has one annotated keyframe whose iris / pupil click-points live in
`data/<complication>/iris_pupil_kp.json`.  SAM2 propagates those masks forward
and backward across every frame of the cropped clip and saves the result as a
compressed .npz alongside the mask directory.
"""

import os
import cv2
import numpy as np
import pickle
import yaml
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def visualize_masks(config, split, video_id, video_meta, temp_folder,
                    iris_video_segments, pupil_video_segments, output_dir):
    from utils.mask_utils import overlay_mask

    h, w = video_meta['height'], video_meta['width']
    fps = video_meta['fps']
    num_frames = video_meta['num_frames']

    output_video_path = os.path.join(output_dir, split,
                                     video_id.replace('.mp4', '_tracked.avi'))
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_video_path, fourcc, fps=fps,
                          frameSize=(w * 2, h))

    for frame_idx in tqdm(range(num_frames),
                          desc=f"Visualising masks for {video_id}"):
        frame_path = os.path.join(temp_folder, f"{frame_idx:06d}.jpg")
        frame = cv2.imread(frame_path)
        if frame is None:
            break

        frame_iris = frame.copy()
        frame_pupil = frame.copy()

        iris_mask = (iris_video_segments
                     .get(frame_idx, {})
                     .get(config['tracking']['IRIS_OBJ_ID'], None))
        if iris_mask is not None:
            frame_iris = overlay_mask(frame_iris, iris_mask,
                                      config['tracking']['IRIS_OBJ_ID'],
                                      alpha=0.5)

        pupil_mask = (pupil_video_segments
                      .get(frame_idx, {})
                      .get(config['tracking']['PUPIL_OBJ_ID'], None))
        if pupil_mask is not None:
            frame_pupil = overlay_mask(frame_pupil, pupil_mask,
                                       config['tracking']['PUPIL_OBJ_ID'],
                                       alpha=0.5)

        out.write(np.hstack((frame_iris, frame_pupil)))

    out.release()
    avi = output_video_path
    mp4 = avi.replace('.avi', '.mp4')
    os.system(f'ffmpeg -y -i "{avi}" -c:v libx264 -crf 23 -preset medium "{mp4}"')
    os.remove(avi)


def extract_and_save_masks(config, split, video_id, video_path, keypoints,
                            output_dir, iris_localizer, visualize=False):
    """Run SAM2 tracking for one video and persist the .npz mask file."""
    from utils.data import extract_frames

    if not os.path.exists(video_path):
        print(f"Video {video_path} not found. Skipping.")
        return

    cap = cv2.VideoCapture(video_path)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"  {video_id}: {w}x{h}, {fps:.1f} fps, {num_frames} frames")

    temp_folder = config['data']['temp_folder_mask_extraction']
    extract_frames(video_path, num_frames, temp_folder)

    iris_localizer.set_new_video(temp_folder)

    # Unnormalise keypoint coords to pixel space
    for key in ('iris_kp', 'pupil_kp'):
        keypoints[key]['coords'] = (
            np.array(keypoints[key]['coords']) * np.array([w, h])
        ).astype(int)
        keypoints[key]['label'] = np.array(keypoints[key]['label'])

    iris_video_segments = iris_localizer.track_object_from_key_frame(
        key_frame=keypoints['iris_kp']['key_frame_idx'],
        key_prompts={
            'points': keypoints['iris_kp']['coords'],
            'labels': keypoints['iris_kp']['label'],
        },
        obj_id=config['tracking']['IRIS_OBJ_ID'],
    )

    pupil_video_segments = iris_localizer.track_object_from_key_frame(
        key_frame=keypoints['pupil_kp']['key_frame_idx'],
        key_prompts={
            'points': keypoints['pupil_kp']['coords'],
            'labels': keypoints['pupil_kp']['label'],
        },
        obj_id=config['tracking']['PUPIL_OBJ_ID'],
    )

    os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    npz_path = os.path.join(output_dir, split,
                            video_id.replace('.mp4', '_segments.npz'))
    np.savez_compressed(npz_path,
                        iris=iris_video_segments,
                        pupil=pupil_video_segments)
    print(f"  Saved masks → {npz_path}")

    if visualize:
        video_meta = {'height': h, 'width': w, 'fps': fps,
                      'num_frames': num_frames}
        visualize_masks(config, split, video_id, video_meta, temp_folder,
                        iris_video_segments, pupil_video_segments, output_dir)

    del iris_video_segments, pupil_video_segments
    del iris_localizer.inference_state


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_tracking(config, split, complication_key, visualize=False):
    """
    Track iris and pupil for every video in the dataframe.

    Parameters
    ----------
    config : dict
        Full parsed config.yaml.
    split : str
        'train' | 'val' | 'test'
    complication_key : str
        Key inside config for the complication, e.g. 'pcr' or 'vitreous'.
        Must have a 'kp_file_path' entry and a 'crop.suffix' or similar to
        reconstruct the cropped video filename.
    visualize : bool
        Whether to also render overlay videos.
    """
    import json
    import pandas as pd
    from utils.iris_localizer_video import IrisLocalizerVideo

    from utils.data import get_csv_path
    home_dir = config['home_dir']
    df = pd.read_csv(get_csv_path(config, split))
    comp_cfg = config[complication_key]
    kp_path = os.path.join(home_dir, comp_cfg['kp_file_path'])
    with open(kp_path, 'r') as f:
        keypoints_data = json.load(f)

    video_suffix = comp_cfg['crop']['video_suffix']
    df['video_id'] = df['video_id'].apply(
        lambda x: x if x.endswith(video_suffix) else x + video_suffix
    )

    video_to_kp = {
        kp['videoName']: {'iris': kp['iris'], 'pupil': kp['pupil']}
        for kp in keypoints_data
    }
    df['iris_kp'] = df['video_id'].map(
        lambda x: video_to_kp.get(x, {}).get('iris', None)
    )
    df['pupil_kp'] = df['video_id'].map(
        lambda x: video_to_kp.get(x, {}).get('pupil', None)
    )

    subdf = df[df['iris_kp'].notnull() & df['pupil_kp'].notnull()]
    print(f"[tracking] {complication_key} | {split} | {len(subdf)} videos with keypoints")

    # --- Load SAM2 ---------------------------------------------------------
    checkpoint = os.path.join(home_dir, comp_cfg.get(
        'sam2_checkpoint', 'checkpoints/sam2.1_hiera_large.pt'))
    model_cfg = os.path.join(home_dir, comp_cfg.get(
        'sam2_config', 'configs/sam2.1/sam2.1_hiera_l.yaml'))
    iris_localizer = IrisLocalizerVideo(checkpoint, model_cfg)

    video_folder = os.path.join(home_dir, config['data']['cropped_data_dir'],
                                complication_key)
    output_dir = os.path.join(home_dir, config['data']['mask_output_dir'],
                              complication_key)

    for _, row in subdf.iterrows():
        video_id = row['video_id']
        video_path = os.path.join(video_folder, split, video_id)
        extract_and_save_masks(
            config=config,
            split=split,
            video_id=video_id,
            video_path=video_path,
            keypoints={'iris_kp': row['iris_kp'], 'pupil_kp': row['pupil_kp']},
            output_dir=output_dir,
            iris_localizer=iris_localizer,
            visualize=visualize,
        )

    print(f"[tracking] Done — {complication_key} / {split}")
