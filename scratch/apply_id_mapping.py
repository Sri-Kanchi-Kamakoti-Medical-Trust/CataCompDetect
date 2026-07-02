"""
Apply `data/id_mapping.json` across the repository.

Rewrites:
  1. `data/complication_data_{train,val}.csv`
       - `video_id` column replaced with the mapped `catacomp-<split>-NNN`.
  2. `data/{pcr,vitreous,iris_prolapse}/few_shot_images/*.jpg`
       - Files renamed `<orig_id>_<frame>.jpg` -> `<new_id>_<frame>.jpg`.
       - Old filenames referenced anywhere inside the corresponding
         `few_shot_prompt.yaml` (including commented lines) are rewritten.
  3. `experiment-data/results/<comp>/*.json`
       - Keys under `results` and each occurrence's `video_id`
         (`<orig>_<suffix>.mp4`) rewritten to the new ID.

The script is idempotent: files that already contain new IDs are skipped.
Pass `--dry-run` to preview without touching anything.

Usage
-----
    python scratch/apply_id_mapping.py           # apply
    python scratch/apply_id_mapping.py --dry-run # preview
"""

import argparse
import csv
import io
import json
import os
import re
import sys
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPPING_PATH = os.path.join(ROOT, 'data', 'id_mapping.json')

CSV_FILES = {
    'train': os.path.join(ROOT, 'data', 'complication_data_train.csv'),
    'val':   os.path.join(ROOT, 'data', 'complication_data_val.csv'),
}

# (complication key, few_shot_images dir, prompt yaml)
FEW_SHOT_DIRS = [
    ('pcr',           os.path.join(ROOT, 'data', 'pcr',           'few_shot_images'),
                       os.path.join(ROOT, 'data', 'pcr',           'few_shot_prompt.yaml')),
    ('vitreous',      os.path.join(ROOT, 'data', 'vitreous',      'few_shot_images'),
                       os.path.join(ROOT, 'data', 'vitreous',      'few_shot_prompt.yaml')),
    ('iris_prolapse', os.path.join(ROOT, 'data', 'iris_prolapse', 'few_shot_images'),
                       os.path.join(ROOT, 'data', 'iris_prolapse', 'few_shot_prompt.yaml')),
]

# Load complication video_suffix from sample_config.yaml so we stay in sync.
def load_video_suffixes() -> dict[str, str]:
    with open(os.path.join(ROOT, 'sample_config.yaml')) as f:
        cfg = yaml.safe_load(f)
    return {
        'pcr':           cfg['pcr']['crop']['video_suffix'],
        'vitreous-loss': cfg['vitreous-loss']['crop']['video_suffix'],
        'iris-prolapse': cfg['iris-prolapse']['crop']['video_suffix'],
    }


def load_mapping() -> dict:
    with open(MAPPING_PATH) as f:
        return json.load(f)


def lookup_new_id(mapping: dict, original: str,
                  split_hint: str | None = None) -> str:
    """Find catacomp-<split>-NNN for original ID. Errors if ambiguous."""
    o2n = mapping['original_to_new']
    if split_hint is not None:
        if original in o2n.get(split_hint, {}):
            return o2n[split_hint][original]
        raise KeyError(f"{original!r} not in {split_hint} mapping")
    hits = [(split, ids[original]) for split, ids in o2n.items()
            if original in ids]
    if not hits:
        raise KeyError(f"{original!r} not found in any split mapping")
    if len(hits) > 1:
        raise KeyError(
            f"{original!r} is ambiguous across splits: "
            f"{[s for s, _ in hits]} — pass split_hint")
    return hits[0][1]


def is_already_new(original: str) -> bool:
    return original.startswith('catacomp-')


# --------------------------------------------------------------------------
# 1. CSVs
# --------------------------------------------------------------------------

def rewrite_csvs(mapping: dict, dry_run: bool) -> None:
    for split, path in CSV_FILES.items():
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)

        changed = 0
        for row in rows:
            orig = row['video_id']
            if is_already_new(orig):
                continue
            row['video_id'] = lookup_new_id(mapping, orig, split_hint=split)
            changed += 1

        print(f'  [csv] {path}: {changed}/{len(rows)} rows renamed')
        if changed == 0 or dry_run:
            continue

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        with open(path, 'w', newline='') as f:
            f.write(buf.getvalue())


# --------------------------------------------------------------------------
# 2. Few-shot images + prompt YAMLs
# --------------------------------------------------------------------------

FEW_SHOT_NAME_RE = re.compile(r'^(?P<orig>.+?)_(?P<frame>\d+)\.jpg$')


def rewrite_few_shot(mapping: dict, dry_run: bool) -> None:
    for comp, img_dir, prompt_path in FEW_SHOT_DIRS:
        if not os.path.isdir(img_dir):
            print(f'  [few_shot/{comp}] skipping (no dir): {img_dir}')
            continue

        renames: list[tuple[str, str]] = []
        for name in sorted(os.listdir(img_dir)):
            if not name.lower().endswith('.jpg'):
                continue
            m = FEW_SHOT_NAME_RE.match(name)
            if not m:
                print(f'  [few_shot/{comp}] WARN: cannot parse {name}, '
                      f'expected <orig>_<frame>.jpg')
                continue
            orig, frame = m['orig'], m['frame']
            if is_already_new(orig):
                continue
            new_id = lookup_new_id(mapping, orig)
            new_name = f'{new_id}_{frame}.jpg'
            renames.append((name, new_name))

        print(f'  [few_shot/{comp}] {len(renames)} image(s) to rename')
        for old, new in renames:
            print(f'      {old}  ->  {new}')
            if not dry_run:
                os.rename(os.path.join(img_dir, old),
                          os.path.join(img_dir, new))

        # Update the prompt YAML (raw text replace so commented lines are hit).
        if os.path.exists(prompt_path) and renames:
            with open(prompt_path) as f:
                text = f.read()
            new_text = text
            for old, new in renames:
                new_text = new_text.replace(old, new)
            if new_text != text:
                print(f'  [few_shot/{comp}] updating {prompt_path}')
                if not dry_run:
                    with open(prompt_path, 'w') as f:
                        f.write(new_text)


# --------------------------------------------------------------------------
# 3. Result JSONs
# --------------------------------------------------------------------------

RESULTS_ROOT = os.path.join(ROOT, 'experiment-data', 'results')


def rewrite_result_files(mapping: dict, suffixes: dict[str, str],
                         dry_run: bool) -> None:
    if not os.path.isdir(RESULTS_ROOT):
        print(f'  [results] skipping (no dir): {RESULTS_ROOT}')
        return

    for comp in sorted(os.listdir(RESULTS_ROOT)):
        comp_dir = os.path.join(RESULTS_ROOT, comp)
        if not os.path.isdir(comp_dir):
            continue
        suffix = suffixes.get(comp)
        if suffix is None:
            print(f'  [results/{comp}] WARN: no video_suffix in config, '
                  f'skipping')
            continue

        for fname in sorted(os.listdir(comp_dir)):
            if not fname.endswith('.json'):
                continue
            path = os.path.join(comp_dir, fname)
            with open(path) as f:
                data = json.load(f)

            split = data.get('data', {}).get('split')
            if split not in ('train', 'val'):
                print(f'  [results/{comp}] WARN: unknown split in {fname}, '
                      f'skipping')
                continue

            results = data.get('results', {})
            new_results: dict[str, dict] = {}
            changed = 0
            for key, value in results.items():
                if not key.endswith(suffix):
                    print(f'  [results/{comp}] WARN: {key!r} missing '
                          f'suffix {suffix!r}')
                    new_results[key] = value
                    continue
                orig = key[:-len(suffix)]
                if is_already_new(orig):
                    new_results[key] = value
                    continue
                new_id = lookup_new_id(mapping, orig, split_hint=split)
                new_key = f'{new_id}{suffix}'

                # Rewrite occurrence['video_id'] fields too.
                for occ in value.get('occurrences', []):
                    if occ.get('video_id') == key:
                        occ['video_id'] = new_key
                new_results[new_key] = value
                changed += 1

            print(f'  [results/{comp}/{fname}] {changed}/{len(results)} '
                  f'video keys renamed')
            if changed == 0 or dry_run:
                continue
            data['results'] = new_results
            with open(path, 'w') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.write('\n')


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run', action='store_true',
                    help='Preview changes without writing.')
    args = ap.parse_args()

    if args.dry_run:
        print('*** DRY RUN — no files will be modified ***')

    mapping = load_mapping()
    suffixes = load_video_suffixes()

    print('\n== CSVs ==')
    rewrite_csvs(mapping, args.dry_run)

    print('\n== Few-shot images + prompts ==')
    rewrite_few_shot(mapping, args.dry_run)

    print('\n== Result JSONs ==')
    rewrite_result_files(mapping, suffixes, args.dry_run)

    print('\nDone.' + ('  (dry run)' if args.dry_run else ''))


if __name__ == '__main__':
    main()
