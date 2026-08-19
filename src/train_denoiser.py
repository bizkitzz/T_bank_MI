# src/day2_train.py (v2: больше эпох + early stopping + график)
import os, json, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt

DEVICE = "cuda"
MAX_EPOCHS = 30           # потолок
PATIENCE = 3              # столько эпох без улучшения val_loss -> стоп
CKPT_DIR = "../checkpoints"
HISTORY_FILE = os.path.join(CKPT_DIR, "training_history.json")
CURVE_FILE = os.path.join(CKPT_DIR, "training_curve.png")

class Denoiser(nn.Module):
    def __init__(self, d=768, h=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, d),
        )
    def forward(self, x):
        return x + self.net(x)

if __name__ == "__main__":
    os.makedirs(CKPT_DIR, exist_ok=True)

    acts = torch.load("../data/acts_l7.pt").float()
    std = acts.std(dim=0, keepdim=True)
    print("loaded", acts.shape, "| mean per-dim std:", std.mean().item())

    # фиксированное разбиение + сиды для воспроизводимости
    g = torch.Generator().manual_seed(0)
    n = acts.shape[0]
    perm = torch.randperm(n, generator=g)
    val, train = acts[perm[:50_000]], acts[perm[50_000:]]

    den = Denoiser().to(DEVICE)
    opt = torch.optim.AdamW(den.parameters(), lr=1e-3)

    B = 8192
    history = {"train_loss": [], "val_loss": []}
    best = float("inf")
    epochs_no_improve = 0

    for epoch in range(MAX_EPOCHS):
        # === TRAIN ===
        den.train()
        idx = torch.randperm(train.shape[0], generator=g)
        running = 0.0
        n_batches = 0
        for s in range(0, train.shape[0] - B, B):
            h = train[idx[s:s+B]].to(DEVICE)
            mult = torch.rand(h.shape[0], 1, device=DEVICE) * 2.7 + 0.3
            x = h + torch.randn_like(h) * (mult * std.to(DEVICE))
            loss = F.mse_loss(den(x), h)
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item()
            n_batches += 1
        train_loss = running / n_batches

        # === VAL (фиксированный шум ×1 std) ===
        den.eval()
        with torch.no_grad():
            hv = val.to(DEVICE)
            xv = hv + torch.randn_like(hv) * std.to(DEVICE)
            vloss = F.mse_loss(den(xv), hv).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(vloss)
        print(f"epoch {epoch:2d}: train_loss={train_loss:.4f}  val_loss={vloss:.4f}"
              f"  {'*BEST*' if vloss < best else ''}")

        # === early stopping + сохранение лучшего ===
        if vloss < best:
            best = vloss
            torch.save(den.state_dict(), os.path.join(CKPT_DIR, "denoiser_best.pt"))
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    # финальный последний чекпоинт — на всякий случай
    torch.save(den.state_dict(), os.path.join(CKPT_DIR, "denoiser_last.pt"))

    # сохраняем историю для отчёта
    json.dump(history, open(HISTORY_FILE, "w", encoding="utf-8"))

    # === график кривых обучения ===
    epochs_r = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_r, history["train_loss"], marker="o", label="train loss")
    plt.plot(epochs_r, history["val_loss"],   marker="s", label="val loss")
    best_ep = history["val_loss"].index(min(history["val_loss"])) + 1
    plt.axvline(best_ep, color="red", linestyle=":", alpha=.6, label=f"best epoch = {best_ep}")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.title("Denoiser training curves")
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(CURVE_FILE, dpi=150, bbox_inches="tight")
    print(f"best val_loss: {best:.4f} @ epoch {best_ep}")
    print(f"history -> {HISTORY_FILE}")
    print(f"curve   -> {CURVE_FILE}")