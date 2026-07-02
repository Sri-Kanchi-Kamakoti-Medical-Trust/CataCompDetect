"""
PCR complication pipeline — wires the four stages together.
"""

import os
from complications.base import ComplicationPipeline
from utils.video_utils import run_crop
from complications.pcr.risk_scoring import run_risk_scoring
from complications.pcr.vlm_classify import run_vlm_classification
from tracking.track_using_unet import run_unet_tracking

COMP_KEY = 'pcr'

class PCRPipeline(ComplicationPipeline):
    """End-to-end pipeline for Posterior Capsule Rupture detection."""

    # ------------------------------------------------------------------
    # Stage implementations
    # ------------------------------------------------------------------

    def crop_or_extract(self, downscale: float = 1.0, **kwargs):
        """Crop raw videos to the cortical-wash phase at 5 fps."""
        run_crop(self.config, self.split, COMP_KEY, downscale=downscale)

    def track(self, visualize: bool = False, **kwargs):
        """Run UNet-based per-frame iris+pupil segmentation."""
        run_unet_tracking(self.config, self.split,
                          complication_key=COMP_KEY, visualize=visualize)

    def risk_score(self, visualize: bool = False, **kwargs):
        """Compute edge-perimeter risk scores."""
        run_risk_scoring(self.config, self.split, visualize=visualize)

    def vlm_classify(self, **kwargs) -> dict:
        """Run VLM classification on the top-k risky windows."""
        return run_vlm_classification(self.config, self.split)
