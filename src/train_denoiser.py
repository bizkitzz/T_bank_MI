# src/train_denoiser_norm.py
import os, json, torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from denoiser_model import Denoiser

DEVICE = "cuda"
HOOK = "blocks.7.hook_resid_pre"
MAX_EPOCHS = 20
PATIENCE = 5
CKPT_DIR = "../checkpoints"
B = 8192
SIGMA = 1.0

if __name__ == "__main__":
    os.makedirs(CKPT_DIR, exist_ok=True)

    acts = torch.load("../data/acts_l7.pt").float()
    mean = acts.mean(dim=0, keepdim=True)
    std = acts.std(dim=0, keepdim=True) + 1e-6
    acts_norm = (acts - mean) / std

    torch.save({"mean": mean, "std": std}, f"{CKPT_DIR}/scaler.pt")
    print(f"Acts: {acts.shape} | Normalized: mean={acts_norm.mean():.3f}, std={acts_norm.std():.3f}")

    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(acts_norm.shape[0], generator=g)
    val, train = acts_norm[perm[:50_000]], acts_norm[perm[50_000:]]

    den = Denoiser(d=768, h=512).to(DEVICE)
    opt = torch.optim.AdamW(den.parameters(), lr=3e-4, weight_decay=1e-2)

    history = {"train_loss": [], "val_loss": []}
    best_val, no_imp = float("inf"), 0

    for epoch in range(MAX_EPOCHS):
        den.train()
        idx = torch.randperm(train.shape[0], generator=g)
        epoch_losses = []

        for s in range(0, train.shape[0] - B, B):
            h = train[idx[s:s + B]].to(DEVICE)
            eps = torch.randn_like(h) * SIGMA
            loss = F.mse_loss(den(h + eps), h)
            opt.zero_grad();
            loss.backward();
            opt.step()
            epoch_losses.append(loss.item())

        den.eval()
        with torch.no_grad():
            hv = val[:20_000].to(DEVICE)
            eps = torch.randn_like(hv) * SIGMA
            val_loss = F.mse_loss(den(hv + eps), hv).item()

        history["train_loss"].append(sum(epoch_losses) / len(epoch_losses))
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch:2d} | train={history['train_loss'][-1]:.4f} val={val_loss:.4f}"
              f" {'*BEST*' if val_loss < best_val else ''}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(den.state_dict(), f"{CKPT_DIR}/denoiser_norm.pt")
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                print("Early stopping");
                break

    json.dump(history, open(f"{CKPT_DIR}/history_norm.json", "w"))
    plt.figure(figsize=(7, 4))
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.legend();
    plt.grid(alpha=.3)
    plt.savefig(f"{CKPT_DIR}/curve_norm.png", dpi=150)
    print(f"\nDone. Best val={best_val:.4f}")
    print(f"Checkpoint: {CKPT_DIR}/denoiser_norm.pt")