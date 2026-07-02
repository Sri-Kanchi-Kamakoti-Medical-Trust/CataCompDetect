import argparse
import json
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description='Analyse VLM complication detection results.')
parser.add_argument('--results-file', required=True,
                    help='Path to the experiment .pkl file.')
parser.add_argument('--data-file', default='data/complication_data_val.csv',
                    help='Path to the ground-truth CSV.')
parser.add_argument('--complication', default='pcr',
                    help='Complication key, used for display (default: pcr).')
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

POSITIVE_LABEL = 'Yes'
UNCLEAR_LABEL  = 'Unsure'
NEGATIVE_LABEL = 'No'

CONFIDENCE_MAP = {'High': 3, 'Medium': 2, 'Low': 1}

def metrics(gt, pred, label):
        acc  = accuracy_score(gt, pred)
        prec = precision_score(gt, pred, zero_division=0)
        rec  = recall_score(gt, pred, zero_division=0)
        f1   = f1_score(gt, pred, zero_division=0)
        spec = ((~gt) & (~pred)).sum() / max((~gt).sum(), 1)
        tn, fp, fn, tp = confusion_matrix(gt, pred, labels=[False, True]).ravel()
        print(f"  {label}")
        print(f"    Accuracy  {acc:.4f}  |  Precision  {prec:.4f}  |  "
              f"Recall  {rec:.4f}  |  F1  {f1:.4f}  |  Specificity  {spec:.4f}")
        print(f"    Confusion matrix  (rows=GT, cols=Pred):")
        print(f"               Pred-Neg  Pred-Pos")
        print(f"    GT-Neg  :   {tn:>6}    {fp:>6}")
        print(f"    GT-Pos  :   {fn:>6}    {tp:>6}")


def extract_video_labels(experiment_info):
    video_labels = {}
    for video_id, info in experiment_info['results'].items():
        if info is None:
            continue

        video_labels[video_id] = {
            'num_occurrences': len(info['occurrences']),
            'labels': [],
            'confidence': [],
        }

        if video_labels[video_id]['num_occurrences'] == 0:
            video_labels[video_id]['final_label'] = 'Negative'
            continue

        for occ in info['occurrences']:
            resp = json.loads(occ['response']) if isinstance(
                occ['response'], str) else occ['response']
            label_str = resp.get('label', '').strip().strip('"').lower()
            confidence = resp.get('confidence', 'Low').strip().strip('"')

            if label_str.startswith(POSITIVE_LABEL.lower()):
                label = 'Positive'
            elif label_str.startswith(UNCLEAR_LABEL.lower()):
                label = 'Unclear'
            elif label_str.startswith(NEGATIVE_LABEL.lower()):
                label = 'Negative'
            else:
                print(f"  WARNING: unknown label '{label_str}' — treating as Unclear")
                label = 'Unclear'

            video_labels[video_id]['labels'].append(label)
            video_labels[video_id]['confidence'].append(confidence)

        labels = video_labels[video_id]['labels']
        final = 'Positive' if 'Positive' in labels else 'Unclear' if 'Unclear' in labels else 'Negative'
        video_labels[video_id]['final_label'] = final

    return video_labels


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

with open(args.results_file) as f:
    experiment_info = json.load(f)

video_labels = extract_video_labels(experiment_info)

data_df = pd.read_csv(args.data_file)
suffix = f"_{args.complication}.mp4".replace('-', '_')
gt_col = args.complication

LABEL_MAP = {'Positive': True, 'Unclear': False, 'Negative': False}

data_df['pred'] = data_df['video_id'].map(
    lambda x: LABEL_MAP.get(
        video_labels.get(f"{x}{suffix}", {}).get('final_label', 'Negative'),
        None,
    )
)
data_df['pred_occ_only'] = data_df['video_id'].map(
    lambda x: video_labels.get(f"{x}{suffix}", {}).get('num_occurrences', 0) > 0
)

valid = data_df[data_df['pred'].notnull() & data_df[gt_col].notnull()].copy()

if len(valid) == 0:
    print("No matching video IDs found between results and CSV.")
    raise ValueError("No matching video IDs found between results and CSV.")

gt   = valid[gt_col].astype(bool)
pred = valid['pred'].astype(bool)
pred_occ = valid['pred_occ_only'].astype(bool)

sep = '=' * 60
print(f"\n{sep}")
print(f"  {args.complication.upper()}  |  {experiment_info['data']['split']}  "
        f"|  {experiment_info['vlm']['model']}  "
        f"|  n={len(valid)}")
print(sep)

metrics(gt, pred,     "VLM label (Yes/Unsure→Positive, No→Negative)")
print()

# ---------------------------------------------------------------------------
# Risk scoring stage (num_occurrences == 0 => filtered out by risk scoring)
# ---------------------------------------------------------------------------
print("Risk scoring stage  (videos with >0 occurrences passed risk scoring):")

pos_mask = gt
neg_mask = ~gt

n_pos = int(pos_mask.sum())
n_neg = int(neg_mask.sum())

pos_passed = int((pos_mask & pred_occ).sum())
neg_passed = int((neg_mask & pred_occ).sum())

pos_frac = pos_passed / n_pos if n_pos else 0.0
neg_frac = neg_passed / n_neg if n_neg else 0.0

print(f"  Positive class :  {pos_passed}/{n_pos}  ({pos_frac:.4f}) passed risk scoring")
print(f"  Normal   class :  {neg_passed}/{n_neg}  ({neg_frac:.4f}) passed risk scoring")
print()

#print false positive and false negative examples
fp = valid[(~gt) & pred]
fn = valid[gt & (~pred)]

print(f"False Positives ({len(fp)}):")
for _, row in fp.iterrows():
    vid = f"{row['video_id']}{suffix}"
    n_occ = video_labels.get(vid, {}).get('num_occurrences', 0)
    print(f"  {row['video_id']}  |  GT={row[gt_col]}  |  Pred={row['pred']}  |  Occurrences={n_occ}")

print(f"\nFalse Negatives ({len(fn)}):")
for _, row in fn.iterrows():
    vid = f"{row['video_id']}{suffix}"
    n_occ = video_labels.get(vid, {}).get('num_occurrences', 0)
    print(f"  {row['video_id']}  |  GT={row[gt_col]}  |  Pred={row['pred']}  |  Occurrences={n_occ}")
