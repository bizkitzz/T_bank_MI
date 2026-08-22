import os, json, torch
from transformer_lens import HookedTransformer
from transformer_lens.utils import tokenize_and_concatenate
from sae_lens import SAE
from datasets import load_dataset

DEVICE = "cuda"
HOOK = "blocks.7.hook_resid_pre"
VALID = {16873, 20115}      # валидационные фичи — НЕ трогаем (честность)
N_J = 20                    # сколько «чужих» фич взять для аугментации
THR = 2.0                   # порог: SAE-активация выше = «концепт присутствует естественно»

if __name__ == "__main__":
    os.makedirs("../data", exist_ok=True)
    model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
    sae = SAE.from_pretrained("gpt2-small-res-jb", HOOK, device=DEVICE)

    g = torch.Generator().manual_seed(0)
    cand = torch.randperm(24576, generator=g)[:300].tolist()
    J = [j for j in cand if j not in VALID][:N_J]

    W_enc_J = sae.W_enc[:, J].to(DEVICE)     # [768, 20] — дешёвый подсчёт только наших фич
    b_enc_J = sae.b_enc[J].to(DEVICE)
    b_dec = sae.b_dec.to(DEVICE)

    ds = load_dataset("NeelNanda/pile-10k", split="train")
    tds = tokenize_and_concatenate(dataset=ds, tokenizer=model.tokenizer,
                                   max_length=128, add_bos_token=True)
    loader = torch.utils.data.DataLoader(tds, batch_size=32, shuffle=True, generator=g)

    chunks, natural = [], {}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            _, cache = model.run_with_cache(batch["tokens"].to(DEVICE),
                                            stop_at_layer=8, names_filter=[HOOK])
            h = cache[HOOK]                                   # [B,128,768]
            chunks.append(h.flatten(0, 1).cpu().half())
            f = torch.relu((h - b_dec) @ W_enc_J + b_enc_J)   # [B,128,20]
            for k, j in enumerate(J):
                mask = f[..., k] > THR
                if mask.any():
                    natural.setdefault(j, []).append(h[mask].cpu().half())
            if (i + 1) % 50 == 0: print("batch", i + 1)
            if i >= 250: break

    acts = torch.cat(chunks)
    torch.save(acts, "../data/acts_l7.pt")
    nat = {j: torch.cat(v) for j, v in natural.items() if len(v)}
    torch.save(nat, "../data/natural_J.pt")
    torch.save({j: t.float().max().item() for j, t in nat.items()}, "../data/max_act_J.pt")
    print("acts:", acts.shape, "| natural per feature:", {j: t.shape[0] for j, t in nat.items()})