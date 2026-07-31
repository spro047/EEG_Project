"""
baseline_mlp.py - Default MLP baseline using full filter-bank features

Architecture:
    Input (380) -> Linear(380->256) -> ReLU -> Dropout(0.3)
              -> Linear(256->128) -> ReLU -> Dropout(0.3)
              -> Linear(128->1) -> Sigmoid

CV: GroupKFold 5-fold (subject-wise)
Scaler: StandardScaler fit on train fold only
"""
import argparse, json, os, warnings
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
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
        logits = model(X_batch).squeeze()
        loss = criterion(logits, y_batch.float())
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(X).to(device)).squeeze().cpu().numpy()
    return roc_auc_score(y, logits)


def main():
    parser = argparse.ArgumentParser(description="MLP baseline")
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--split_json", required=True)
    parser.add_argument("--gkf_json", required=True)
    parser.add_argument("--out_dir", default="results/mlp")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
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
    print(f"  Feature matrix: {X_all.shape}")

    neg_count = (y_all == 0).sum()
    pos_count = (y_all == 1).sum()
    pos_weight = torch.FloatTensor([neg_count / pos_count]).to(device)
    print(f"  pos_weight = {pos_weight.item():.2f}")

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

        X_tr, y_tr = X_all[train_win_idx], y_all[train_win_idx]
        X_val, y_val = X_all[val_win_idx], y_all[val_win_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

        model = MLP().to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_tr_s), torch.FloatTensor(y_tr)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

        best_val_auc = 0
        patience_counter = 0

        for epoch in range(args.epochs):
            train_loss = train_epoch(model, loader, optimizer, criterion)
            val_auc = evaluate(model, X_val_s, y_val)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
            else:
                patience_counter += 1
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"  Fold {fold}, epoch {epoch+1:2d}: loss={train_loss:.4f}, val_auc={val_auc:.4f}")
            if patience_counter >= 10:
                print(f"    Early stopping at epoch {epoch+1}")
                break

        fold_aucs.append(best_val_auc)
        print(f"  >> Fold {fold}: Best val AUC = {best_val_auc:.4f}")

    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    print(f"\nMLP (default): Mean AUC = {mean_auc:.4f} +/- {std_auc:.4f}")

    results = {
        "model": "MLP (default)",
        "input": "Full filter-bank features (380)",
        "architecture": {"hidden1": 256, "hidden2": 128, "dropout": 0.3},
        "hyperparams": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr},
        "fold_aucs": [float(a) for a in fold_aucs],
        "mean_auc": float(mean_auc),
        "std_auc": float(std_auc),
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
