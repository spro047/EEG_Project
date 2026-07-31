"""
split_data.py - Subject-wise 80/10/10 split + GroupKFold indices

Usage:
    .\venv\Scripts\python scripts/split_data.py --features_dir features --labels_csv derivatives/labels.csv --out_dir results

Output:
    results/split_indices.json  - TRAIN/VALIDATION/HELD-OUT subject lists
    results/groupkfold_indices.json  - 5-fold GroupKFold indices on TRAIN subjects
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def main():
    parser = argparse.ArgumentParser(description="Subject-wise data split")
    parser.add_argument("--features_dir", required=True, help="Path to features/ with .npz files")
    parser.add_argument("--labels_csv", required=True, help="Path to labels.csv")
    parser.add_argument("--out_dir", default="results", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    labels_df = pd.read_csv(args.labels_csv, sep="\t")
    all_subjects = sorted(labels_df["subject"].tolist())
    print(f"Total subjects in labels: {len(all_subjects)}")

    available = set()
    for f in os.listdir(args.features_dir):
        if f.endswith(".npz"):
            available.add(f.replace(".npz", ""))
    all_subjects = [s for s in all_subjects if s in available]
    print(f"Subjects with features available: {len(all_subjects)}")

    rng = np.random.RandomState(42)
    perm = rng.permutation(len(all_subjects))
    shuffled = [all_subjects[i] for i in perm]

    n_total = len(shuffled)
    n_train = int(round(n_total * 0.8))
    n_val = int(round(n_total * 0.1))

    train_subjects = sorted(shuffled[:n_train])
    val_subjects = sorted(shuffled[n_train:n_train + n_val])
    test_subjects = sorted(shuffled[n_train + n_val:])

    print(f"\nSplit: {len(train_subjects)} TRAIN, {len(val_subjects)} VALIDATION, {len(test_subjects)} HELD-OUT")
    print(f"TRAIN: {train_subjects}")
    print(f"VALIDATION: {val_subjects}")
    print(f"HELD-OUT: {test_subjects}")

    split_data = {
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
        "seed": 42,
        "n_total": n_total,
        "n_train": len(train_subjects),
        "n_val": len(val_subjects),
        "n_test": len(test_subjects),
    }
    with open(os.path.join(args.out_dir, "split_indices.json"), "w") as f:
        json.dump(split_data, f, indent=2)
    print(f"\nSaved split_indices.json to {args.out_dir}/")

    train_label_map = {}
    for _, row in labels_df.iterrows():
        sid = str(row["subject"]).strip()
        lab = str(row["label"]).strip().upper()
        train_label_map[sid] = 1 if lab == "A" else 0

    train_y = np.array([train_label_map[s] for s in train_subjects])
    train_groups = np.arange(len(train_subjects))
    n_ad = (train_y == 1).sum()
    n_cn = (train_y == 0).sum()
    print(f"\nTRAIN class distribution: AD={n_ad}, CN={n_cn}, ratio={n_ad/n_cn:.2f}")

    gkf = GroupKFold(n_splits=5)
    fold_indices = []
    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_subjects, train_y, groups=train_groups)):
        fold_indices.append({
            "fold": fold,
            "train_indices": train_idx.tolist(),
            "val_indices": val_idx.tolist(),
            "train_subjects": [train_subjects[i] for i in train_idx],
            "val_subjects": [train_subjects[i] for i in val_idx],
        })
        print(f"  Fold {fold}: train={len(train_idx)} subjects, val={len(val_idx)} subjects")

    gkf_data = {
        "n_splits": 5,
        "folds": fold_indices,
        "train_subjects_ordered": train_subjects,
    }
    with open(os.path.join(args.out_dir, "groupkfold_indices.json"), "w") as f:
        json.dump(gkf_data, f, indent=2)
    print(f"\nSaved groupkfold_indices.json to {args.out_dir}/")


if __name__ == "__main__":
    main()
