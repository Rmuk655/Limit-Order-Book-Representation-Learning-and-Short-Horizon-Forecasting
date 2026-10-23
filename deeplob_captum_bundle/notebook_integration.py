"""Copy/paste reference cell for the DeepLOB notebook; not a standalone runner."""

import torch
from captum_wrapper import run_captum_report

# Prerequisites from upstream run_train_pytorch.ipynb:
#   model: trained deeplob instance
#   test_loader: chronological, non-shuffled test DataLoader
#   device: torch.device

model = model.to(device).eval()
results = run_captum_report(
    model=model,
    test_loader=test_loader,
    out_dir="captum_results",
    max_examples=256,
    outputs_are_probabilities=True,  # reference model returns softmax probabilities
)

print(results["level_attributions"].to_string(index=False))
print(results["feature_attributions"].head(20).to_string(index=False))
print(results["history_window_ablation"].to_string(index=False))
