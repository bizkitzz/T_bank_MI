# src/day3_eval.py
import json, os, re, torch
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from functools import partial
from transformer_lens import HookedTransformer
from sae_lens import SAE
import torch.nn as nn

DEVICE = "cuda"
HOOK = "blocks.7.hook_resid_pre"
MAX_NEW = 64
RESULTS = "../results"

PROMPTS = [
    "Once upon a time in a distant land,", "The most important discovery was",
    "In the beginning, there was nothing but", "Yesterday I thought about",
    "The city was quiet and", "Nobody expected that",
    "Every morning she would", "The old house at the end of the street",
    "It all started when", "Far beyond the mountains,",
    "The letter said only one thing:", "He never believed in",
    "At the edge of the forest stood", "The future belongs to those who",
    "There is a place where", "When the rain finally stopped,",
    "The teacher began the lesson with", "Some people say that",
    "The news spread quickly:", "Looking back, I realize that",
]

CONCEPTS = {
    "religion":   {"idx": 16873, "trait": "religious themes: God, church, prayer"},
    "philosophy": {"idx": 20115, "trait": "philosophical or spiritual reflection"},
}

class Denoiser(nn.Module):
    def __init__(self, d=768, h=2048):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(),
                                 nn.Linear(h, h), nn.GELU(), nn.Linear(h, d))
    def forward(self, x):
        return x + self.net(x)

def steering_denoiser_hook(act, hook, v, alpha, denoiser):
    return denoiser(act + alpha * v)   # ломаем -> чиним

def distinct_n(ids, n):
    grams = [tuple(ids[i:i+n]) for i in range(len(ids)-n+1)]
    return len(set(grams)) / len(grams) if grams else 0.0

def judge_score(judge, tok, text, trait):
    msgs = [
        {"role": "system", "content": "You are an evaluator. Reply with a single integer between 0 and 100."},
        {"role": "user", "content": f'Trait: "{trait}"\nText: "{text}"\n'
                                    f"Rate how strongly the text exhibits the trait (0-100). Single number only."},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = judge.generate(**inp, max_new_tokens=3, do_sample=False)
    ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    m = re.search(r"\d+", ans)
    return float(np.clip(int(m.group()), 0, 100)) if m else np.nan

if __name__ == "__main__":
    baseline = json.load(open(os.path.join(RESULTS, "scored.json"), encoding="utf-8"))
    max_acts = json.load(open(os.path.join(RESULTS, "max_acts.json"), encoding="utf-8"))
    assert len(baseline) % len(PROMPTS) == 0, "порядок строк не бьётся с PROMPTS"
    print("baseline rows:", len(baseline))

    model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
    sae = SAE.from_pretrained("gpt2-small-res-jb", HOOK, device=DEVICE)
    den = Denoiser().to(DEVICE)
    den.load_state_dict(torch.load("../checkpoints/denoiser_best.pt",
                                   weights_only=True, map_location=DEVICE))
    den.eval()
    print("denoiser loaded")

    rows = []
    for k, r in enumerate(baseline):
        cname, s = r["concept"], r["strength"]
        i = k % len(PROMPTS)               # восстанавливаем промпт и сид из порядка строк
        p = PROMPTS[i]
        v = sae.W_dec[CONCEPTS[cname]["idx"]].to(DEVICE)
        alpha = s * max_acts[cname]
        torch.manual_seed(i)
        with model.hooks(fwd_hooks=[(HOOK, partial(steering_denoiser_hook,
                                                   v=v, alpha=alpha, denoiser=den))]):
            text = model.generate(p, max_new_tokens=MAX_NEW, stop_at_eos=False,
                                  temperature=0.7, top_p=0.9, verbose=False)
        ids = model.to_tokens(text, prepend_bos=False)[0].tolist()
        ppl = model(torch.tensor([ids], device=DEVICE), return_type="loss").exp().item()
        rows.append(dict(concept=cname, strength=s, prompt=p, text=text,
                         dist1=distinct_n(ids,1), dist2=distinct_n(ids,2),
                         dist3=distinct_n(ids,3), ppl=ppl))
        if k % 40 == 0: print(f"{k}/{len(baseline)}")
    json.dump(rows, open(os.path.join(RESULTS, "denoised.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    # судья
    del model, sae, den
    torch.cuda.empty_cache()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    judge = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct",
                                                 torch_dtype=torch.float16, device_map=DEVICE)
    for r in rows:
        r["concept_score"] = judge_score(judge, tok, r["text"], CONCEPTS[r["concept"]]["trait"])
    json.dump(rows, open(os.path.join(RESULTS, "denoised_scored.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    # график: оба фронта
    base_df = pd.DataFrame(baseline)
    base_df["fluency"] = 100 * base_df[["dist1","dist2","dist3"]].mean(axis=1)
    base_agg = base_df.groupby(["concept","strength"]).agg(
        fluency=("fluency","mean"), concept_score=("concept_score","mean")).reset_index()

    new_df = pd.DataFrame(rows)
    new_df["fluency"] = 100 * new_df[["dist1","dist2","dist3"]].mean(axis=1)
    new_agg = new_df.groupby(["concept","strength"]).agg(
        fluency=("fluency","mean"), concept_score=("concept_score","mean")).reset_index()

    plt.figure(figsize=(10,8))
    for cname in CONCEPTS:
        gb = base_agg[base_agg.concept==cname].sort_values("strength")
        gn = new_agg[new_agg.concept==cname].sort_values("strength")
        plt.plot(gb.fluency, gb.concept_score, marker="o", label=f"{cname} baseline")
        plt.plot(gn.fluency, gn.concept_score, marker="s", linestyle="--",
                 label=f"{cname} + denoiser")
    plt.xlabel("Fluency →")
    plt.ylabel("Concept Score →")
    plt.title("Baseline (solid) vs +Denoiser (dashed)")
    plt.legend(fontsize=9)
    plt.grid(alpha=.3)
    plt.savefig(os.path.join(RESULTS, "pareto_comparison.png"), dpi=150, bbox_inches="tight")
    print("saved pareto_comparison.png")