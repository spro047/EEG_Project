#!/usr/bin/env python3
"""
Build final comparison table from individual model results.
"""
import json
import os

results_dir = "results"
models = {
    "Logistic Regression": "logreg",
    "SVM (RBF)": "svm",
    "MLP (default)": "mlp",
    "MLP (tuned)": "tuned_mlp",
}

comparison = []
for name, folder in models.items():
    path = os.path.join(results_dir, folder, "results.json")
    with open(path) as f:
        r = json.load(f)
    
    row = {"Model": name}
    
    if name == "MLP (tuned)":
        row["CV AUC"] = f"{r['cv_auc_mean']:.4f} +/- {r['cv_auc_std']:.4f}"
        row["Val AUC"] = f"{r['validation']['auc']:.4f}"
        row["Test AUC"] = f"{r['heldout_test']['auc']:.4f}"
        row["Test Acc"] = f"{r['heldout_test']['accuracy']:.4f}"
    else:
        row["CV AUC"] = f"{r['mean_auc']:.4f} +/- {r['std_auc']:.4f}"
        row["Val AUC"] = "N/A (CV only)"
        row["Test AUC"] = "N/A"
        row["Test Acc"] = "N/A"
    
    comparison.append(row)

# Add old BiLSTM for reference
comparison.append({
    "Model": "BiLSTM (old, leaky)",
    "CV AUC": "0.981 (window-wise, leaking)",
    "Val AUC": "N/A",
    "Test AUC": "N/A",
    "Test Acc": "N/A",
})

# Print table
print("\n" + "="*80)
print("FINAL MODEL COMPARISON")
print("="*80)
print(f"{'Model':<25} {'CV AUC':<30} {'Val AUC':<12} {'Test AUC':<12} {'Test Acc':<10}")
print("-"*89)
for row in comparison:
    print(f"{row['Model']:<25} {row['CV AUC']:<30} {row['Val AUC']:<12} {row['Test AUC']:<12} {row['Test Acc']:<10}")

print("\n" + "="*80)
print("KEY FINDINGS")
print("="*80)
print("- Old BiLSTM AUC=0.981 was inflated due to window-wise CV (data leakage)")
print("- Best honest CV: MLP (default) AUC=0.8919 +/- 0.0388")
print("- Held-out test: MLP (tuned) AUC=0.8098, Accuracy=80.3%")
print("- The ~0.10 AUC drop from CV to test suggests some overfitting")
print("="*80)

# Save comparison
os.makedirs("results/final_comparison", exist_ok=True)
with open("results/final_comparison/comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)
print("\nComparison saved to results/final_comparison/comparison.json")
