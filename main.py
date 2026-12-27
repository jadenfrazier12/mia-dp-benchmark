import matplotlib.pyplot as plt
import torch

from src.data import load_privacy_data
from src.dp_sgd import train_dp_sgd, train_standard
from src.mia import evaluate_mia
from src.model import PrivacyMLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def main():
    torch.manual_seed(42)
    train_loader, test_loader, input_dim, num_classes = load_privacy_data()

    noise_levels = [0.0, 0.5, 1.0, 2.0, 4.0]
    test_accs, mia_aucs = [], []

    print("\n| Training Method | Noise (sigma) | Train Acc | Test Acc | MIA ROC-AUC |")
    print("|---|---|---|---|---|")

    # 1. Standard non-private baseline
    std_model = PrivacyMLP(input_dim, num_classes).to(DEVICE)
    std_model = train_standard(std_model, train_loader, epochs=30, lr=0.02, device=DEVICE)
    std_tr = accuracy(std_model, train_loader)
    std_te = accuracy(std_model, test_loader)
    std_auc = evaluate_mia(std_model, train_loader, test_loader, device=DEVICE)
    print(f"| Standard SGD | N/A | {std_tr:.2f}% | {std_te:.2f}% | {std_auc:.4f} |")

    # 2. DP-SGD across noise multipliers
    for sigma in noise_levels:
        torch.manual_seed(42)
        dp_model = PrivacyMLP(input_dim, num_classes).to(DEVICE)
        dp_model = train_dp_sgd(
            dp_model,
            train_loader,
            epochs=25,
            lr=0.1,
            max_grad_norm=1.0,
            noise_multiplier=sigma,
            device=DEVICE,
        )
        tr_acc = accuracy(dp_model, train_loader)
        te_acc = accuracy(dp_model, test_loader)
        auc = evaluate_mia(dp_model, train_loader, test_loader, device=DEVICE)
        test_accs.append(te_acc)
        mia_aucs.append(auc)
        print(f"| DP-SGD | {sigma:.1f} | {tr_acc:.2f}% | {te_acc:.2f}% | {auc:.4f} |")

    # Plot Privacy-Utility Tradeoff
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.set_xlabel("DP-SGD Noise Multiplier (sigma)")
    ax1.set_ylabel("Test Accuracy (%)", color="tab:blue")
    ax1.plot(noise_levels, test_accs, marker="o", color="tab:blue", label="Test Accuracy (%)")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_ylim(0, 100)

    ax2 = ax1.twinx()
    ax2.set_ylabel("MIA ROC-AUC (0.5 = Random)", color="tab:red")
    ax2.plot(noise_levels, mia_aucs, marker="s", linestyle="--", color="tab:red", label="MIA ROC-AUC")
    ax2.axhline(0.5, color="gray", linestyle=":", alpha=0.7)
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.set_ylim(0.4, 1.0)

    plt.title("Privacy-Utility Tradeoff: DP-SGD vs. Membership Inference")
    fig.tight_layout()
    plt.savefig("results/privacy_utility_tradeoff.png", dpi=150)
    print("\nSaved plot to results/privacy_utility_tradeoff.png")


if __name__ == "__main__":
    main()
