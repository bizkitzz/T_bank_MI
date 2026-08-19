# src/day2_collect.py
import os, torch
from transformer_lens import HookedTransformer
from transformer_lens.utils import tokenize_and_concatenate
from datasets import load_dataset

DEVICE = "cuda"
HOOK = "blocks.7.hook_resid_pre"   # тот же хук, что и в стиринге!

if __name__ == "__main__":
    os.makedirs("../data", exist_ok=True)

    # 1. Грузим GPT-2 (SAE и судья тут НЕ нужны — собираем просто чистые активации)
    model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)

    # 2. Нейтральный корпус, склеенный в куски по 128 токенов
    ds = load_dataset("NeelNanda/pile-10k", split="train")
    tds = tokenize_and_concatenate(dataset=ds, tokenizer=model.tokenizer,
                                   max_length=128, add_bos_token=True)
    g = torch.Generator().manual_seed(0)
    loader = torch.utils.data.DataLoader(tds, batch_size=32, shuffle=True, generator=g)

    # 3. Прогоняем батчи и снимаем активации нашего слоя на КАЖДОМ токене
    chunks = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            # stop_at_layer=8: считаем только слои 0-7, дальше не тратим время
            _, cache = model.run_with_cache(batch["tokens"].to(DEVICE),
                                            stop_at_layer=8, names_filter=[HOOK])
            # [B, 128, 768] -> [B*128, 768], храним в fp16 (вдвое меньше места)
            chunks.append(cache[HOOK].flatten(0, 1).cpu().half())
            if (i + 1) % 50 == 0:
                print(f"batch {i+1}, vectors so far: {sum(c.shape[0] for c in chunks)}")
            if i >= 250: break    # ~250*32*128 ≈ 1M векторов

    acts = torch.cat(chunks)
    torch.save(acts, "../data/acts_l7.pt")
    print("saved", acts.shape)