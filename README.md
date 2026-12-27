# MIA-DP Benchmark: Membership Inference Attacks & DP-SGD in PyTorch

A from-scratch PyTorch benchmark evaluating **Membership Inference Attack (MIA)** privacy leakage against standard SGD and **Differentially Private SGD (DP-SGD)** with per-sample gradient clipping and Gaussian noise injection.

## Key Features
- **From-Scratch DP-SGD:** Custom PyTorch training loop implementing per-sample L2 gradient clipping and calibrated Gaussian noise.
- **Membership Inference Attack:** Loss-based adversary evaluated with ROC-AUC (0.50 = random guessing / strong privacy).
- **Privacy-Utility Tradeoff:** Compares test accuracy against MIA leakage across increasing noise multipliers.

## Results
<!-- Paste the Markdown table from main.py output here -->

![Privacy-Utility Tradeoff](results/privacy_utility_tradeoff.png)

## Quickstart
    pip install -r requirements.txt
    python main.py
"@
