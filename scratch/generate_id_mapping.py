"""
Generate `data/id_mapping.json` — a bidirectional map from the internal
video_id values in `data/complication_data_{train,val}.csv` to public,
open-source-friendly IDs of the form `catacomp-<split>-NNN`.

Numbering rule: 1-based, zero-padded to 3 digits, in the order videos
appear in each split's CSV (so re-running with the same CSVs is stable).

Usage
-----
    python scratch/generate_id_mapping.py

Downstream scripts can consume the JSON like:

    import json
    m = json.load(open('data/id_mapping.json'))
    new_id  = m['original_to_new']['train']['845854']     # -> catacomp-train-034
    old_id  = m['new_to_original']['catacomp-val-001']    # -> 131
"""

import csv
import json
import os
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ('train', 'val')
OUTPUT_PATH = os.path.join(ROOT, 'data', 'id_mapping.json')
PREFIX = 'catacomp'


def load_video_ids(split: str) -> list[str]:
    csv_path = os.path.join(ROOT, 'data', f'complication_data_{split}.csv')
    with open(csv_path, newline='') as f:
        return [row['video_id'] for row in csv.DictReader(f)]


def build_mapping() -> dict:
    splits_out: dict[str, list[dict]] = {}
    original_to_new: dict[str, dict[str, str]] = {}
    new_to_original: dict[str, str] = {}

    for split in SPLITS:
        ids = load_video_ids(split)
        entries: list[dict] = []
        o2n: dict[str, str] = {}

        for idx, original in enumerate(ids, start=1):
            new_id = f'{PREFIX}-{split}-{idx:03d}'
            if original in o2n:
                raise ValueError(
                    f"Duplicate video_id in {split} CSV: {original!r}")
            if new_id in new_to_original:
                raise ValueError(f"Generated ID collision: {new_id!r}")
            entries.append({'new_id': new_id, 'original_id': original})
            o2n[original] = new_id
            new_to_original[new_id] = original

        splits_out[split] = entries
        original_to_new[split] = o2n

    return {
        'schema_version': 1,
        'generated_at': datetime.now(timezone.utc).isoformat(
            timespec='seconds'),
        'description': (
            'Bidirectional mapping between internal video_id values and '
            'public open-source IDs (catacomp-<split>-NNN). '
            'IDs are assigned 1-based in CSV order, zero-padded to 3 digits.'
        ),
        'prefix': PREFIX,
        'splits': splits_out,
        'original_to_new': original_to_new,
        'new_to_original': new_to_original,
    }


def main() -> None:
    mapping = build_mapping()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)
        f.write('\n')
    for split, entries in mapping['splits'].items():
        print(f'  {split:<5s}: {len(entries):3d} videos '
              f'({entries[0]["new_id"]} … {entries[-1]["new_id"]})')
    print(f'Wrote {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
