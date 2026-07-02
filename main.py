"""
CataCompDetect — unified entry point.

Usage examples
--------------
# Run all four stages for PCR on the val split:
    python main.py --complications pcr --split val

# Run only crop + track for PCR and vitreous-loss:
    python main.py --complications pcr vitreous-loss --split val --steps crop track

# Run risk scoring + VLM on an already-tracked test set:
    python main.py --complications pcr --split test --steps risk_score vlm

Supported complications : pcr | vitreous-loss | iris-prolapse
Supported steps         : crop | track | risk_score | vlm
"""

import argparse
import os
import sys
import yaml


# Add project root to sys path
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


COMPLICATION_MAP = {
    'pcr': None,
    'vitreous-loss': None,
    'iris-prolapse': None,
}


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_pipeline(name: str, config: dict, split: str):
    """Instantiate the pipeline for *name* (lazy import)."""
    if name == 'pcr':
        from complications.pcr.pipeline import PCRPipeline
        return PCRPipeline(config, split)
    elif name == 'vitreous-loss':
        from complications.vitreous.pipeline import VitreousPipeline
        return VitreousPipeline(config, split)
    elif name == 'iris-prolapse':
        from complications.iris_prolapse.pipeline import IrisProlapsePipeline  # noqa: added in iris-prolapse milestone
        return IrisProlapsePipeline(config, split)
    else:
        raise ValueError(f"Unknown complication: '{name}'. "
                         f"Choose from: {list(COMPLICATION_MAP)}")


def parse_args():
    parser = argparse.ArgumentParser(
        description='CataCompDetect — multi-complication surgical video pipeline'
    )
    parser.add_argument(
        '--complications', nargs='+', required=True,
        choices=list(COMPLICATION_MAP),
        help='One or more complications to process.',
    )
    parser.add_argument(
        '--split', default='val',
        choices=['train', 'val'],
        help='Dataset split to run on (default: val).',
    )
    parser.add_argument(
        '--steps', nargs='+',
        choices=['crop', 'track', 'risk_score', 'vlm'],
        default=None,
        help='Subset of pipeline stages to run (default: all four).',
    )
    parser.add_argument(
        '--config', default='config.yaml',
        help='Path to config.yaml (default: config.yaml).',
    )
    parser.add_argument(
        '--downscale', type=float, default=1.0,
        help='Spatial downscale factor for the crop stage (default: 1.0).',
    )
    parser.add_argument(
        '--visualize', action='store_true',
        help='Save visualisation videos for tracking/risk_scoring stages.',
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config_path = os.path.join(ROOT, args.config)
    config = load_config(config_path)

    for complication in args.complications:
        print(f"\n{'='*60}")
        print(f"  Complication : {complication}")
        print(f"  Split        : {args.split}")
        print(f"  Steps        : {args.steps or 'all'}")
        print(f"{'='*60}")
        
        pipeline = get_pipeline(complication, config, args.split)
        pipeline.run(
            steps=args.steps,
            downscale=args.downscale,
            visualize=args.visualize,
        )

    print("\nAll done.")


if __name__ == '__main__':
    main()
