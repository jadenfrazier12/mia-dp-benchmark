import torch
import torch.nn as nn


def train_standard(model, train_loader, epochs=25, lr=1e-2, device="cpu"):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    model.train()

    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    return model


def train_dp_sgd(
    model,
    train_loader,
    epochs=25,
    lr=0.05,
    max_grad_norm=1.0,
    noise_multiplier=1.0,
    device="cpu",
):
    """From-scratch DP-SGD: per-sample gradient clipping + Gaussian noise."""
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()

    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            batch_size = x.size(0)
            accum_grads = [torch.zeros_like(p) for p in model.parameters()]

            for i in range(batch_size):
                optimizer.zero_grad()
                loss = criterion(model(x[i : i + 1]), y[i : i + 1])
                loss.backward()

                # Compute per-sample L2 gradient norm
                total_norm = torch.sqrt(
                    sum(p.grad.detach().norm(2) ** 2 for p in model.parameters())
                )
                clip_coef = min(1.0, max_grad_norm / (total_norm.item() + 1e-6))

                for acc, p in zip(accum_grads, model.parameters()):
                    acc.add_(p.grad.detach() * clip_coef)

            # Add Gaussian noise and average over the batch
            optimizer.zero_grad()
            for acc, p in zip(accum_grads, model.parameters()):
                noise = torch.randn_like(acc) * (noise_multiplier * max_grad_norm)
                p.grad = (acc + noise) / batch_size

            optimizer.step()
    return model
