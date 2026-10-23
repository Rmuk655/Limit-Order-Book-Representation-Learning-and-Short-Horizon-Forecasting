"""Example cell/script for running the Q2 pairwise stock-transfer matrix.

Run this in the upstream DeepLOB notebook after constructing instrument-specific
DataLoaders. This example assumes the model's forward() returns raw logits.
See README.md for the required model and data setup.
"""

import torch
from pairwise_transfer import run_pairwise_transfer

# Prerequisite: create a dict with stock-specific chronological splits.
# Each loader yields x=[B,1,T,40], y in {0,1,2}; the loader dataset must not
# contain windows crossing instrument or time-split boundaries.
#
# stock_loaders = {
#   "stock_0": {"train": train_loader_0, "val": val_loader_0, "test": test_loader_0},
#   "stock_1": {"train": train_loader_1, "val": val_loader_1, "test": test_loader_1},
#   "stock_2": {"train": train_loader_2, "val": val_loader_2, "test": test_loader_2},
#   "stock_3": {"train": train_loader_3, "val": val_loader_3, "test": test_loader_3},
#   "stock_4": {"train": train_loader_4, "val": val_loader_4, "test": test_loader_4},
# }
#
# In deeplob.forward(), end with:
#     x = self.fc1(x)
#     return x  # logits; no softmax here
# Then use CrossEntropyLoss-compatible training below.

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# results = run_pairwise_transfer(
#     stock_loaders=stock_loaders,
#     model_factory=lambda: deeplob(y_len=3),
#     out_dir="pairwise_transfer_results",
#     device=device,
#     epochs=30,
#     patience=5,
#     learning_rate=1e-4,
#     outputs_are_probabilities=False,
# )
#
# print("Balanced accuracy: rows=train stock, columns=test stock")
# print(results["matrices"]["balanced_accuracy"].round(4))
# print("Macro-F1:")
# print(results["matrices"]["macro_f1"].round(4))
# print("Accuracy:")
# print(results["matrices"]["accuracy"].round(4))
# print("NLL:")
# print(results["matrices"]["nll"].round(4))
# print(results["pairwise"].to_string(index=False))
