# src/day1_baseline.py
import json, os, re, torch
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from functools import partial
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda"
HOOK = "blocks.7.hook_resid_pre"
STRENGTHS = [0, 0.5, 1, 2, 4, 8, 16, 32]
MAX_NEW = 64
RESULTS = "../results"
MAX_ACTS_FILE = os.path.join(RESULTS, "max_acts.json")

CONCEPTS = {
    "religion":   {"idx": 16873, "trait": "religious themes: God, church, prayer"},
    "philosophy": {"idx": 20115, "trait": "philosophical or spiritual reflection"},
    # хочешь третий концепт — подбери фичу через find_features.py и добавь строку сюда
}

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

def estimate_max_act(model, sae, idx, n_batches=20):
    from datasets import load_dataset
    from transformer_lens.utils import tokenize_and_concatenate
    ds = load_dataset("NeelNanda/pile-10k", split="train")
    tds = tokenize_and_concatenate(dataset=ds, tokenizer=model.tokenizer,
                                   max_length=128, add_bos_token=True)
    g = torch.Generator().manual_seed(0)   # ← сид: одинаковые батчи каждый запуск
    loader = torch.utils.data.DataLoader(tds, batch_size=16, shuffle=True, generator=g)
    mx = 0.0
    for i, batch in enumerate(loader):
        if i >= n_batches: break
        with torch.no_grad():
            _, cache = model.run_with_cache(batch["tokens"].to(DEVICE),
                                            stop_at_layer=8, names_filter=[HOOK])
        mx = max(mx, sae.encode(cache[HOOK])[..., idx].max().item())
    return mx

def get_max_acts(model, sae):
    """max_act считается ОДИН раз и кэшируется: α одинаковы во всех прогонах."""
    acts = {}
    if os.path.exists(MAX_ACTS_FILE):
        acts = json.load(open(MAX_ACTS_FILE, encoding="utf-8"))
    missing = [c for c in CONCEPTS if c not in acts]
    if missing:
        for cname in missing:
            acts[cname] = estimate_max_act(model, sae, CONCEPTS[cname]["idx"])
            print(f"{cname}: max_act={acts[cname]:.2f}")
        json.dump(acts, open(MAX_ACTS_FILE, "w", encoding="utf-8"))
    return acts

def steering_hook(act, hook, v, alpha):
    return act + alpha * v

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


if __name__ == '__main__':
    os.makedirs(RESULTS, exist_ok=True)
    model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
    sae = SAE.from_pretrained("gpt2-small-res-jb", HOOK, device=DEVICE)
    max_acts = get_max_acts(model, sae)

    rows = []
    for cname, c in CONCEPTS.items():
        v = sae.W_dec[c["idx"]].to(DEVICE)
        for s in STRENGTHS:
            alpha = s * max_acts[cname]
            for i, p in enumerate(PROMPTS):
                torch.manual_seed(i)
                with model.hooks(fwd_hooks=[(HOOK, partial(steering_hook, v=v, alpha=alpha))]):
                    text = model.generate(p, max_new_tokens=MAX_NEW, stop_at_eos=False,
                                          temperature=0.7, top_p=0.9, verbose=False)
                ids = model.to_tokens(text, prepend_bos=False)[0].tolist()
                ppl = model(torch.tensor([ids], device=DEVICE), return_type="loss").exp().item()
                rows.append(dict(concept=cname, strength=s, text=text,
                                 dist1=distinct_n(ids,1), dist2=distinct_n(ids,2),
                                 dist3=distinct_n(ids,3), ppl=ppl))
    json.dump(rows, open(os.path.join(RESULTS, "generated.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("generated:", len(rows))

    del model, sae
    torch.cuda.empty_cache()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    judge = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct",
                                                 torch_dtype=torch.float16, device_map=DEVICE)

    for r in rows:
        r["concept_score"] = judge_score(judge, tok, r["text"], CONCEPTS[r["concept"]]["trait"])
    json.dump(rows, open(os.path.join(RESULTS, "scored.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    df = pd.DataFrame(rows)
    df["fluency"] = 100 * df[["dist1","dist2","dist3"]].mean(axis=1)
    agg = df.groupby(["concept","strength"]).agg(
        fluency=("fluency","mean"), concept_score=("concept_score","mean")).reset_index()

    plt.figure(figsize=(9,7))
    for cname, g in agg.groupby("concept"):
        g = g.sort_values("strength")
        plt.plot(g.fluency, g.concept_score, marker="o", label=cname)
        for _, r in g.iterrows():
            plt.annotate(f"{r.strength:.0f}", (r.fluency, r.concept_score),
                         textcoords="offset points", xytext=(0,8), fontsize=8)
    plt.xlabel("Fluency →")
    plt.ylabel("Concept Score →")
    plt.title("Baseline steering (h + αv): Pareto front")
    plt.legend()
    plt.grid(alpha=.3)
    plt.savefig(os.path.join(RESULTS, "pareto_baseline.png"), dpi=150, bbox_inches="tight")
    print("saved pareto_baseline.png")