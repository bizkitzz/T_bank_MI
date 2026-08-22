# src/baseline_v2_multi.py
import json, os, re, torch
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from functools import partial
from transformer_lens import HookedTransformer
from sae_lens import SAE
import torch.nn.functional as F

DEVICE = "cuda"
HOOK = "blocks.7.hook_resid_pre"
MAX_NEW = 64
N_SAMPLES = 5
RESULTS = "../results"

STRENGTHS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16]

CONCEPTS = {
    "religion": {"idx": 16873, "trait": "religious themes: God, church, prayer"},
    "philosophy": {"idx": 20115, "trait": "spiritual and existential themes: love, heaven, birth"},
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


def steering_hook(act, hook, v, alpha):
    return act + alpha * v


def distinct_n(ids, n):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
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
    max_acts = json.load(open(os.path.join(RESULTS, "max_acts.json"), encoding="utf-8"))

    all_rows = {cname: [] for cname in CONCEPTS}

    for cname, c in CONCEPTS.items():
        v = sae.W_dec[c["idx"]].to(DEVICE)
        max_act = max_acts[cname]
        for s in STRENGTHS:
            alpha = s * max_act
            for i, p in enumerate(PROMPTS):
                samples = []
                for sample_idx in range(N_SAMPLES):
                    seed = i + sample_idx * 1000
                    torch.manual_seed(seed)
                    with model.hooks(fwd_hooks=[(HOOK, partial(steering_hook, v=v, alpha=alpha))]):
                        text = model.generate(p, max_new_tokens=MAX_NEW,
                                              do_sample=True, temperature=0.7, top_p=0.9,
                                              stop_at_eos=True, verbose=False)

                    prompt_ids = model.to_tokens(p, prepend_bos=False)[0].tolist()
                    full_ids = model.to_tokens(text, prepend_bos=False)[0].tolist()
                    gen_ids = full_ids[len(prompt_ids):]

                    fluency = 100 * (distinct_n(gen_ids, 1) + distinct_n(gen_ids, 2) + distinct_n(gen_ids, 3)) / 3
                    samples.append(dict(text=text, fluency=fluency))

                all_rows[cname].append(dict(concept=cname, strength=s, prompt=p,
                                            samples=samples,
                                            text=samples[0]["text"],
                                            fluency=float(np.median([x["fluency"] for x in samples])),
                                            fluency_std=float(np.std([x["fluency"] for x in samples]))))
            print(f"  {cname}  s={s:4.1f}  done")

    # Судья
    del model, sae
    torch.cuda.empty_cache()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    judge = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct",
                                                 torch_dtype=torch.float16, device_map=DEVICE)
    print("Judge loaded, scoring...")
    for cname in CONCEPTS:
        for r in all_rows[cname]:
            js = [judge_score(judge, tok, s["text"], CONCEPTS[r["concept"]]["trait"]) for s in r["samples"]]
            r["concept_score"] = float(np.median(js))
            r["concept_score_std"] = float(np.std(js))
        json.dump(all_rows[cname], open(os.path.join(RESULTS, f"baseline_{cname}_v2.json"), "w", encoding="utf-8"),
                  ensure_ascii=False)

    # === ОТДЕЛЬНЫЕ ГРАФИКИ ДЛЯ КАЖДОГО КОНЦЕПТА ===
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (cname, c) in zip(axes, CONCEPTS.items()):
        df = pd.DataFrame(all_rows[cname])
        agg = df.groupby("strength").agg(
            fluency=("fluency", "mean"),
            concept_score=("concept_score", "mean"),
            concept_std=("concept_score_std", "mean"),
        ).reset_index().sort_values("strength")

        ax.plot(agg.fluency, agg.concept_score, "o-", color="#8E44AD",
                lw=2.5, markersize=8, label="Baseline", zorder=3)
        ax.fill_between(agg.fluency,
                        agg.concept_score - agg.concept_std,
                        agg.concept_score + agg.concept_std,
                        color="#8E44AD", alpha=0.15)

        ax.set_xlabel("Fluency Score →", fontsize=12)
        ax.set_ylabel("Concept Score →", fontsize=12)
        ax.set_title(f"Concept: {cname.capitalize()}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10, loc="lower left")
        ax.grid(alpha=0.2)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 105)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "baseline_both_concepts.png"), dpi=150, bbox_inches="tight")
    print("Saved baseline_both_concepts.png")