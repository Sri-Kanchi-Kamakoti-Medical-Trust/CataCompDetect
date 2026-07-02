"""
Iris Prolapse complication pipeline — wires the four stages together.

Config key : iris_prolapse
"""

from complications.base import ComplicationPipeline
from utils.video_utils import run_crop
from tracking.track_using_unet import run_unet_tracking

COMP_KEY = 'iris-prolapse'


class IrisProlapsePipeline(ComplicationPipeline):
    """End-to-end pipeline for Iris Prolapse detection."""

    def crop_or_extract(self, downscale: float = 1.0, **kwargs):
        """Extract full videos at 1 fps (no phase trimming for iris prolapse)."""
        run_crop(self.config, self.split, COMP_KEY, downscale=downscale)

    def track(self, visualize: bool = False, **kwargs):
        """Run SAM2 iris segmentation using annotated keypoints."""
        run_unet_tracking(self.config, self.split,
                     complication_key=COMP_KEY, visualize=visualize)

    def risk_score(self, visualize: bool = False, **kwargs):
        """Ring-overlap detection (pre-phase2) + event merging (phase2)."""
        from complications.iris_prolapse.risk_scoring import run_risk_scoring
        run_risk_scoring(self.config, self.split, visualize=visualize)

    def vlm_classify(self, **kwargs):
        from complications.iris_prolapse.vlm_classify import run_vlm_classification
        run_vlm_classification(self.config, self.split)
