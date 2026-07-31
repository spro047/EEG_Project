"""
evaluate_all.py - Run all models and produce comparison table

Usage:
    .\venv\Scripts\python scripts/evaluate_all.py --features_dir features --split_json results/split_indices.json --gkf_json results/groupkfold_indices.json --out_dir results/final_comparison

Runs in order:
    1. Logistic Regression
    2. SVM (RBF)
    3. MLP (default)
    4. MLP (tuned) -- hyperparameter search + final training

Then produces a comparison table saved to results/final_comparison/comparison_table.json
"""
import argparse, json, os, subprocess, sys, warnings
import numpy as np

warnings.filterwarnings("ignore")


SCRIPTS = [
    ("Logistic Regression", "baseline_logreg.py", "results/logreg"),
    ("SVM (RBF)", "baseline_svm.py", "results/svm"),
    ("MLP (default)", "baseline_mlp.py", "results/mlp"),
    ("MLP (tuned)", "train_mlp.py", "results/tuned_mlp"),
]


def run_script(script_name, args_list):
    cmd = [sys.executable, os.path.join("scripts", script_name)] + args_list
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f"ERROR ({script_name}):")
        print(result.stderr)
    return result.returncode


def load_results(result_dir):
    results_path = os.path.join(result_dir, "results.json")
    if os.path.exists(results_path):
        with open(results_path) as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser(description="Run all models and compare")
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--split_json", required=True)
    parser.add_argument("--gkf_json", required=True)
    parser.add_argument("--out_dir", default="results/final_comparison")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    base_args = [
        "--features_dir", args.features_dir,
        "--split_json", args.split_json,
        "--gkf_json", args.gkf_json,
    ]

    all_results = {}

    for name, script, out_dir in SCRIPTS:
        script_args = base_args + ["--out_dir", out_dir]
        ret = run_script(script, script_args)
        if ret == 0:
            res = load_results(out_dir)
            all_results[name] = res
        else:
            all_results[name] = {"error": f"Script failed with code {ret}"}

    # Build comparison table
    print(f"\n{'='*60}")
    print("FINAL COMPARISON TABLE")
    print(f"{'='*60}")
    print(f"{'Model':<25} {'Val AUC (mean)':<18} {'Test AUC':<12}")
    print("-" * 55)

    comparison = {
        "models": {},
        "old_bilstm_leaky_auc": 0.981,
        "old_bilstm_note": "Old BiLSTM with data leakage (window-wise CV) - for reference only",
    }

    for name, res in all_results.items():
        if "error" in res:
            print(f"{name:<25} {'ERROR':<18}")
            continue

        if name == "Logistic Regression":
            mean_auc = res.get("mean_auc", "N/A")
            std_auc = res.get("std_auc", "N/A")
            print(f"{name:<25} {mean_auc:.4f} +/- {std_auc:.4f}")
            comparison["models"][name] = {"val_auc_mean": mean_auc, "val_auc_std": std_auc}

        elif name == "SVM (RBF)":
            mean_auc = res.get("mean_auc", "N/A")
            std_auc = res.get("std_auc", "N/A")
            print(f"{name:<25} {mean_auc:.4f} +/- {std_auc:.4f}")
            comparison["models"][name] = {"val_auc_mean": mean_auc, "val_auc_std": std_auc}

        elif name == "MLP (default)":
            mean_auc = res.get("mean_auc", "N/A")
            std_auc = res.get("std_auc", "N/A")
            print(f"{name:<25} {mean_auc:.4f} +/- {std_auc:.4f}")
            comparison["models"][name] = {"val_auc_mean": mean_auc, "val_auc_std": std_auc}

        elif name == "MLP (tuned)":
            cv_mean = res.get("cv_auc_mean", "N/A")
            cv_std = res.get("cv_auc_std", "N/A")
            val_info = res.get("validation", {})
            test_info = res.get("heldout_test", {})

            test_auc = test_info.get("auc", "N/A")
            test_acc = test_info.get("accuracy", "N/A")

            val_auc = val_info.get("auc", "N/A")
            val_acc = val_info.get("accuracy", "N/A")

            print(f"{name:<25} {cv_mean:.4f} +/- {cv_std:.4f} (CV)  |  Val={val_auc:.4f}  |  Test={test_auc:.4f}")

            comparison["models"][name] = {
                "cv_auc_mean": cv_mean,
                "cv_auc_std": cv_std,
                "validation_auc": val_auc,
                "validation_accuracy": val_acc,
                "test_auc": test_auc,
                "test_accuracy": test_acc,
                "test_confusion_matrix": test_info.get("confusion_matrix", "N/A"),
                "test_classification_report": test_info.get("report", "N/A"),
            }

    # Determine best model
    best_model = None
    best_auc = -1
    for name, res in all_results.items():
        if "error" in res:
            continue
        if name == "MLP (tuned)":
            test_auc = res.get("heldout_test", {}).get("auc", -1)
        elif name == "MLP (default)":
            test_auc = res.get("mean_auc", -1)
        else:
            test_auc = res.get("mean_auc", -1)

        if isinstance(test_auc, (int, float)) and test_auc > best_auc:
            best_auc = test_auc
            best_model = name

    comparison["best_model"] = best_model
    comparison["best_model_test_auc"] = best_auc if best_auc > 0 else "N/A"
    print(f"\nBest model: {best_model} (Test AUC = {best_auc if best_auc > 0 else 'N/A'})")

    with open(os.path.join(args.out_dir, "comparison_table.json"), "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nComparison table saved to {args.out_dir}/comparison_table.json")
    print("Done.")


if __name__ == "__main__":
    main()
