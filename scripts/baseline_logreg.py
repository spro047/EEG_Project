"""
baseline_logreg.py - Logistic Regression baseline using PSD band means

Input: PSD band means (95 features: 19 channels x 5 bands)
CV: GroupKFold 5-fold (subject-wise)
Scaler: StandardScaler fit on train fold only
"""
import argparse, json, os, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")


def load_features_by_subject(subjects, features_dir):
    subject_data = {}
    X_list, y_list = [], []
    for s in subjects:
        d = np.load(os.path.join(features_dir, f"{s}.npz"), allow_pickle=True)
        subject_data[s] = (d["X"], d["y"])
        X_list.append(d["X"])
        y_list.append(d["y"])
    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    return subject_data, X_all, y_all


def reduce_to_band_means(X_full):
    n_windows = X_full.shape[0]
    X_reduced = np.zeros((n_windows, 95))
    for ch in range(19):
        base = ch * 20
        for b in range(5):
            idx = base + b * 4
            X_reduced[:, ch * 5 + b] = X_full[:, idx]
    return X_reduced


def get_window_indices(subject_data, subject_list):
    ranges = {}
    start = 0
    for s in subject_list:
        n_wins = subject_data[s][0].shape[0]
        ranges[s] = (start, start + n_wins)
        start += n_wins
    return ranges, start


def main():
    parser = argparse.ArgumentParser(description="Logistic Regression baseline")
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--split_json", required=True)
    parser.add_argument("--gkf_json", required=True)
    parser.add_argument("--out_dir", default="results/logreg")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.split_json) as f:
        split_data = json.load(f)
    with open(args.gkf_json) as f:
        gkf_data = json.load(f)

    train_subjects = split_data["train_subjects"]
    print(f"Loading features for {len(train_subjects)} train subjects ...")
    subject_data, X_all, y_all = load_features_by_subject(train_subjects, args.features_dir)
    subj_ranges, total_wins = get_window_indices(subject_data, train_subjects)
    X_all = reduce_to_band_means(X_all)
    print(f"  Feature matrix: {X_all.shape}, labels: {y_all.shape}")

    fold_aucs = []
    for fold_info in gkf_data["folds"]:
        fold = fold_info["fold"]
        train_win_idx = []
        for s in fold_info["train_subjects"]:
            start, end = subj_ranges[s]
            train_win_idx.extend(range(start, end))
        val_win_idx = []
        for s in fold_info["val_subjects"]:
            start, end = subj_ranges[s]
            val_win_idx.extend(range(start, end))

        X_tr = X_all[train_win_idx]
        y_tr = y_all[train_win_idx]
        X_val = X_all[val_win_idx]
        y_val = y_all[val_win_idx]

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_val_scaled = scaler.transform(X_val)

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42, class_weight="balanced")
        clf.fit(X_tr_scaled, y_tr)

        y_prob = clf.predict_proba(X_val_scaled)[:, 1]
        auc = roc_auc_score(y_val, y_prob)
        fold_aucs.append(auc)
        print(f"  Fold {fold}: AUC = {auc:.4f}")

    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    print(f"\nLogistic Regression: Mean AUC = {mean_auc:.4f} +/- {std_auc:.4f}")

    results = {
        "model": "Logistic Regression",
        "input": "PSD band means (95)",
        "fold_aucs": [float(a) for a in fold_aucs],
        "mean_auc": float(mean_auc),
        "std_auc": float(std_auc),
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
