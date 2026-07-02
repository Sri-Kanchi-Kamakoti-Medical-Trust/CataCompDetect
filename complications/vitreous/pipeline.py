"""
Vitreous-Loss complication pipeline — wires the four stages together.

Config key : vitreous-loss
"""

from complications.base import ComplicationPipeline
from utils.video_utils import run_crop
from tracking.track_using_unet import run_unet_tracking

COMP_KEY = 'vitreous-loss'


class VitreousPipeline(ComplicationPipeline):
    """End-to-end pipeline for Vitreous Loss detection."""

    def crop_or_extract(self, downscale: float = 1.0, **kwargs):
        """Crop raw videos to the cortical-wash → IOL-insertion phase at 5 fps."""
        run_crop(self.config, self.split, COMP_KEY, downscale=downscale)

    def track(self, visualize: bool = False, **kwargs):
        """Run UNet pupil segmentation (pupil-only for vitreous)."""
        run_unet_tracking(self.config, self.split,
                          complication_key=COMP_KEY, visualize=visualize)

    def risk_score(self, visualize: bool = False, **kwargs):
        from complications.vitreous.risk_scoring import run_risk_scoring
        run_risk_scoring(self.config, self.split, visualize=visualize)

    def vlm_classify(self, **kwargs):
        from complications.vitreous.vlm_classify import run_vlm_classification
        run_vlm_classification(self.config, self.split)
