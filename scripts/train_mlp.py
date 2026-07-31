"""
train_mlp.py - Hyperparameter search + final MLP training

1. Random search over hyperparams on TRAIN (51 subjects, 5-fold GroupKFold)
2. Train best model on ALL TRAIN subjects
3. Evaluate on VALIDATION subjects (once)
4. Evaluate on HELD-OUT subjects (once, final)
"""
import argparse, json, os, random, warnings
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.use_deterministic_algorithms(True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class MLP(nn.Module):
    def __init__(self, input_dim=380, hidden1=256, hidden2=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        return self.net(x)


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


def get_window_indices(subject_data, subject_list):
    ranges = {}
    start = 0
    for s in subject_list:
        n_wins = subject_data[s][0].shape[0]
        ranges[s] = (start, start + n_wins)
        start += n_wins
    return ranges, start


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch).squeeze(-1)
        loss = criterion(logits, y_batch.float())
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    logits = model(torch.FloatTensor(X).to(device)).squeeze(-1).cpu().numpy()
    return roc_auc_score(y, logits)


@torch.no_grad()
def evaluate_full(model, X, y):
    model.eval()
    logits = model(torch.FloatTensor(X).to(device)).squeeze(-1).cpu().numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)
    auc = roc_auc_score(y, logits)
    acc = accuracy_score(y, preds)
    cm = confusion_matrix(y, preds).tolist()
    report = classification_report(y, preds, target_names=["CN", "AD"], output_dict=True)
    return auc, acc, cm, report, probs


HPARAM_GRID = {
    "hidden1": [128, 256, 512],
    "hidden2": [64, 128, 256],
    "dropout": [0.2, 0.3, 0.4, 0.5],
    "lr": [1e-4, 3e-4, 1e-3],
    "weight_decay": [0, 1e-5, 1e-4],
    "batch_size": [32, 64],
}


def sample_hparams(rng):
    return {
        "hidden1": rng.choice(HPARAM_GRID["hidden1"]).item(),
        "hidden2": rng.choice(HPARAM_GRID["hidden2"]).item(),
        "dropout": rng.choice(HPARAM_GRID["dropout"]).item(),
        "lr": rng.choice(HPARAM_GRID["lr"]).item(),
        "weight_decay": rng.choice(HPARAM_GRID["weight_decay"]).item(),
        "batch_size": rng.choice(HPARAM_GRID["batch_size"]).item(),
    }


def crossval_score(hparams, subject_data, subj_ranges, X_all, y_all, gkf_data):
    fold_aucs = []
    for fold_info in gkf_data["folds"]:
        train_win_idx = []
        for s in fold_info["train_subjects"]:
            start, end = subj_ranges[s]
            train_win_idx.extend(range(start, end))
        val_win_idx = []
        for s in fold_info["val_subjects"]:
            start, end = subj_ranges[s]
            val_win_idx.extend(range(start, end))

        X_tr, y_tr = X_all[train_win_idx], y_all[train_win_idx]
        X_val, y_val = X_all[val_win_idx], y_all[val_win_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

        model = MLP(input_dim=380, hidden1=hparams["hidden1"],
                    hidden2=hparams["hidden2"], dropout=hparams["dropout"]).to(device)

        neg_count = (y_tr == 0).sum()
        pos_count = (y_tr == 1).sum()
        pos_weight = torch.FloatTensor([neg_count / pos_count]).to(device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=hparams["lr"],
                                     weight_decay=hparams["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_tr_s), torch.FloatTensor(y_tr)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=hparams["batch_size"], shuffle=True)

        best_val_auc = 0
        patience_counter = 0
        for epoch in range(80):
            train_loss = train_epoch(model, loader, optimizer, criterion)
            val_auc = evaluate(model, X_val_s, y_val)
            scheduler.step(val_auc)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= 12:
                break

        fold_aucs.append(best_val_auc)
    return np.mean(fold_aucs), np.std(fold_aucs), fold_aucs


def main():
    parser = argparse.ArgumentParser(description="MLP hyperparameter search + final training")
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--split_json", required=True)
    parser.add_argument("--gkf_json", required=True)
    parser.add_argument("--out_dir", default="results/tuned_mlp")
    parser.add_argument("--n_trials", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.split_json) as f:
        split_data = json.load(f)
    with open(args.gkf_json) as f:
        gkf_data = json.load(f)

    train_subjects = split_data["train_subjects"]
    print(f"Loading features for {len(train_subjects)} train subjects ...")
    subject_data, X_train_all, y_train_all = load_features_by_subject(train_subjects, args.features_dir)
    subj_ranges, total_wins = get_window_indices(subject_data, train_subjects)
    print(f"  Train matrix: {X_train_all.shape}")

    # Phase 4.1: Random search
    print(f"\n{'='*60}")
    print(f"Phase 4.1: Random search ({args.n_trials} trials)")
    print(f"{'='*60}")
    rng = np.random.RandomState(SEED)
    search_results = []

    for trial in range(args.n_trials):
        hparams = sample_hparams(rng)
        mean_auc, std_auc, fold_aucs = crossval_score(hparams, subject_data, subj_ranges,
                                                       X_train_all, y_train_all, gkf_data)
        search_results.append({
            "trial": trial,
            "hparams": hparams,
            "mean_auc": float(mean_auc),
            "std_auc": float(std_auc),
            "fold_aucs": [float(a) for a in fold_aucs],
        })
        print(f"  Trial {trial:2d}: {hparams} -> CV AUC = {mean_auc:.4f} +/- {std_auc:.4f}")

    search_results.sort(key=lambda x: x["mean_auc"], reverse=True)
    best_hparams = search_results[0]["hparams"]
    print(f"\nBest hyperparameters: {best_hparams}")
    print(f"Best CV AUC: {search_results[0]['mean_auc']:.4f}")

    hp_data = {
        "n_trials": args.n_trials,
        "grid": HPARAM_GRID,
        "results": search_results,
        "best_hparams": best_hparams,
    }
    with open(os.path.join(args.out_dir, "hparam_search.json"), "w") as f:
        json.dump(hp_data, f, indent=2)

    # Phase 4.2: Train best model on ALL train subjects
    print(f"\n{'='*60}")
    print(f"Phase 4.2: Train best model on all {len(train_subjects)} train subjects")
    print(f"{'='*60}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_all)

    final_model = MLP(input_dim=380, hidden1=best_hparams["hidden1"],
                      hidden2=best_hparams["hidden2"], dropout=best_hparams["dropout"]).to(device)
    neg_count = (y_train_all == 0).sum()
    pos_count = (y_train_all == 1).sum()
    pos_weight = torch.FloatTensor([neg_count / pos_count]).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(final_model.parameters(), lr=best_hparams["lr"],
                                 weight_decay=best_hparams["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train_scaled), torch.FloatTensor(y_train_all)
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=best_hparams["batch_size"], shuffle=True)

    best_train_auc = 0
    patience_counter = 0
    for epoch in range(80):
        train_loss = train_epoch(final_model, loader, optimizer, criterion)
        train_auc = evaluate(final_model, X_train_scaled, y_train_all)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:2d}: loss={train_loss:.4f}, train_auc={train_auc:.4f}")
        if train_auc > best_train_auc:
            best_train_auc = train_auc
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= 12:
            print(f"    Early stopping at epoch {epoch+1}")
            break

    model_path = os.path.join(args.out_dir, "best_model.pt")
    torch.save(final_model.state_dict(), model_path)
    print(f"  Model saved to {model_path}")

    scaler_path = os.path.join(args.out_dir, "scaler.pkl")
    import joblib
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler saved to {scaler_path}")

    # Phase 4.3: Validation evaluation
    print(f"\n{'='*60}")
    print(f"Phase 4.3: Validation evaluation")
    print(f"{'='*60}")
    val_subjects = split_data["val_subjects"]
    _, X_val, y_val = load_features_by_subject(val_subjects, args.features_dir)
    X_val_scaled = scaler.transform(X_val)
    val_auc, val_acc, val_cm, val_report, _ = evaluate_full(final_model, X_val_scaled, y_val)
    print(f"  Validation AUC = {val_auc:.4f}")
    print(f"  Validation Accuracy = {val_acc:.4f}")
    print(f"  Confusion matrix:\n{np.array(val_cm)}")
    print(f"  CN: prec={val_report['CN']['precision']:.3f} rec={val_report['CN']['recall']:.3f} f1={val_report['CN']['f1-score']:.3f}")
    print(f"  AD: prec={val_report['AD']['precision']:.3f} rec={val_report['AD']['recall']:.3f} f1={val_report['AD']['f1-score']:.3f}")

    cv_auc = search_results[0]["mean_auc"]
    if abs(val_auc - cv_auc) > 0.03:
        print(f"  WARNING: Val AUC ({val_auc:.4f}) differs from CV estimate ({cv_auc:.4f}) by > 0.03")

    # Phase 4.4: Held-out test
    print(f"\n{'='*60}")
    print(f"Phase 4.4: Held-out test evaluation (FINAL - ONE TIME ONLY)")
    print(f"{'='*60}")
    test_subjects = split_data["test_subjects"]
    _, X_test, y_test = load_features_by_subject(test_subjects, args.features_dir)
    X_test_scaled = scaler.transform(X_test)
    test_auc, test_acc, test_cm, test_report, _ = evaluate_full(final_model, X_test_scaled, y_test)
    print(f"  Test AUC = {test_auc:.4f}")
    print(f"  Test Accuracy = {test_acc:.4f}")
    print(f"  Confusion matrix:\n{np.array(test_cm)}")
    print(f"  CN: prec={test_report['CN']['precision']:.3f} rec={test_report['CN']['recall']:.3f} f1={test_report['CN']['f1-score']:.3f}")
    print(f"  AD: prec={test_report['AD']['precision']:.3f} rec={test_report['AD']['recall']:.3f} f1={test_report['AD']['f1-score']:.3f}")

    final_results = {
        "model": "MLP (tuned)",
        "input": "Full filter-bank features (380)",
        "best_hparams": best_hparams,
        "cv_auc_mean": search_results[0]["mean_auc"],
        "cv_auc_std": search_results[0]["std_auc"],
        "validation": {
            "n_subjects": len(val_subjects),
            "subjects": val_subjects,
            "auc": float(val_auc),
            "accuracy": float(val_acc),
            "confusion_matrix": val_cm,
            "report": val_report,
        },
        "heldout_test": {
            "n_subjects": len(test_subjects),
            "subjects": test_subjects,
            "auc": float(test_auc),
            "accuracy": float(test_acc),
            "confusion_matrix": test_cm,
            "report": test_report,
        },
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(final_results, f, indent=2)
    print(f"\nResults saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
