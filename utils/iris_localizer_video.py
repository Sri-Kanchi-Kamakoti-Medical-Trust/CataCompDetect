from sam2.build_sam import build_sam2_video_predictor
from sam2.build_sam import build_sam2

IRIS_OBJ_ID = 1  # Assuming the iris is labeled with obj_id 1
PUPIL_OBJ_ID = 2  # Assuming the pupil is labeled with obj_id 2


class IrisLocalizerVideo:
    def __init__(self, sam2_checkpoint="./checkpoints/sam2.1_hiera_large.pt", config="./configs/sam2.1_hiera_l.yaml", device='cuda'):
        self.sam2 = build_sam2(
            config,
            sam2_checkpoint,
            device
        )
        self.sam2_video_predictor =  build_sam2_video_predictor(
            config,
            sam2_checkpoint,
            device
        )
        
    def prompt_key_frame(self, key_frame_idx, points, labels, obj_id=IRIS_OBJ_ID):
        _, out_obj_ids, out_mask_logits = self.sam2_video_predictor.add_new_points_or_box(
                    inference_state=self.inference_state,
                    frame_idx=key_frame_idx,
                    obj_id=obj_id,
                    points=points,
                    labels=labels,
                )
        
        return out_obj_ids, out_mask_logits

    def set_new_video(self, video_dir):
        self.inference_state = self.sam2_video_predictor.init_state(video_path=video_dir, offload_video_to_cpu=True)
        self.sam2_video_predictor.reset_state(self.inference_state)

    def reset_inference_state(self):
        self.sam2_video_predictor.reset_state(self.inference_state)

    def track_object_from_key_frame(self,
                            key_frame,
                            key_prompts,
                            obj_id=IRIS_OBJ_ID):
        
        self.sam2_video_predictor.reset_state(self.inference_state)
        self.prompt_key_frame(
            key_frame_idx=key_frame,
            points=key_prompts['points'],
            labels=key_prompts['labels'],
            obj_id=obj_id
        )

        #propagate the mask to the next frame
        video_segments = {}  # video_segments contains the per-frame segmentation results
        for out_frame_idx, out_obj_ids, out_mask_logits in self.sam2_video_predictor.propagate_in_video(self.inference_state):
            video_segments[out_frame_idx] = {
                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                for i, out_obj_id in enumerate(out_obj_ids)
            }
        # propagate the mask to the previous frame
        for out_frame_idx, out_obj_ids, out_mask_logits in self.sam2_video_predictor.propagate_in_video(self.inference_state, reverse=True):
            video_segments[out_frame_idx] = {
                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                for i, out_obj_id in enumerate(out_obj_ids)
            }

        return video_segments

    def track_object_from_multiple_key_frames(self,
                            key_frames,
                            key_prompts,
                            obj_id=IRIS_OBJ_ID):
        self.sam2_video_predictor.reset_state(self.inference_state)
        for i in range(len(key_frames)):
            self.prompt_key_frame(
                key_frame_idx=key_frames[i],
                points=key_prompts['points'][i],
                labels=key_prompts['labels'][i],
                obj_id=obj_id
            )

        # propagate the mask to the next frame
        video_segments = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in self.sam2_video_predictor.propagate_in_video(self.inference_state):
            video_segments[out_frame_idx] = {
                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                for i, out_obj_id in enumerate(out_obj_ids)
            }
        # propagate the mask to the previous frame
        for out_frame_idx, out_obj_ids, out_mask_logits in self.sam2_video_predictor.propagate_in_video(self.inference_state, reverse=True):
            video_segments[out_frame_idx] = {
                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                for i, out_obj_id in enumerate(out_obj_ids)
            }
        return video_segments
