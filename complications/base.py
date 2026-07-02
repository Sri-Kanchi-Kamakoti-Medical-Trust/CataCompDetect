from abc import ABC, abstractmethod


class ComplicationPipeline(ABC):
    """
    Abstract base class for a single-complication detection pipeline.

    Every complication (PCR, vitreous, iris-prolapse) subclasses this and
    implements the four stage methods.  The `run()` orchestrator calls them in
    order so you can also run individual stages selectively.

    Stages
    ------
    crop_or_extract  : trim raw video to the relevant surgical phase
    track            : generate iris / pupil masks (UNet or SAM2)
    risk_score       : compute a per-frame risk signal
    vlm_classify     : pass top-k risky segments to a VLM for final call
    """

    STAGES = ["crop", "track", "risk_score", "vlm"]

    def __init__(self, config: dict, split: str):
        self.config = config
        self.split = split

    @abstractmethod
    def crop_or_extract(self, **kwargs):
        """Crop raw videos to the complication-relevant time window."""

    @abstractmethod
    def track(self, **kwargs):
        """Generate per-frame iris / pupil segmentation masks."""

    @abstractmethod
    def risk_score(self, **kwargs):
        """Score each frame / window and persist results."""

    @abstractmethod
    def vlm_classify(self, **kwargs):
        """Run VLM on top-k risky segments and return experiment dict."""

    def run(self, steps: list | None = None, **kwargs) -> dict | None:
        """
        Run the pipeline end-to-end or a subset of stages.

        Parameters
        ----------
        steps : list of str, optional
            Subset of STAGES to run.  Defaults to all four stages.

        Returns
        -------
        dict or None
            The result dict produced by `vlm_classify` when it is included in
            the requested steps, otherwise None.
        """
        steps = steps or self.STAGES
        result = None
        if "crop" in steps:
            self.crop_or_extract(**kwargs)
        if "track" in steps:
            self.track(**kwargs)
        if "risk_score" in steps:
            self.risk_score(**kwargs)
        if "vlm" in steps:
            result = self.vlm_classify(**kwargs)
        return result