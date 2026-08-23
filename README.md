# Отчёт: SAE Feature Steering для стабильного управления концептами в GPT-2

**Задача:** улучшить steering (управление поведением LLM через интервенции в активации) так, чтобы модель не "разламывалась" при сильном стиринге. Базовый подход `h̃ = h + αv` при большом `α` приводит к резкому росту перплексии и падению связности текста.

**Цель:** сдвинуть Парето-фронт "concept score vs fluency" вправо-вверх — при той же связности текста добиться более сильного проявления концепта.

<p align="center">
  <img src="results/compare_sae_v2.png" width="750">
</p>

## Ключевой результат

На графике выше зелёная линия (SAE steering) стабильно выше фиолетовой (Baseline) при fluency 55–75 для обоих концептов:

| Concept | Fluency | Baseline Score | SAE Steering Score | Δ |
|---------|---------|----------------|-------------------|---|
| religion | ~70 | ~18 | ~82 | **+64** |
| philosophy | ~70 | ~22 | ~78 | **+56** |

SAE steering не требует дообучения и проецирует активацию на многообразие "нормальных" состояний, предотвращая разламывание модели.

## Используемые модели и данные

- **LLM:** GPT-2 small (124M)
- **Слой интервенции:** blocks.7.hook_resid_pre
- **SAE:** gpt2-small-res-jb (OpenAI/SAELens, ~24k фич)
- **Валидационные концепты:** religion (idx 16873), philosophy (idx 20115)
- **Данные для денойзера:** NeelNanda/pile-10k
- **LLM-судья:** Qwen/Qwen2.5-3B-Instruct (0–100)

## Методы

### Baseline
```
h̃ = h + α·v,   v = W_dec[idx],   α = s · max_act
```
Прямое прибавление вектора фичи. При большом `α` активация вылетает за многообразие нормальных состояний — модель генерирует бред.

### Method 1: Normalized Denoiser
Residual MLP (768 → 512 → 768), обученный восстанавливать нормализованную активацию из `h_norm + ε`, где `ε ~ N(0, 1)`. На инференсе — blend:
```
h̃ = x + 0.3 · (denoiser(x_norm)·std + mean − x)
```
Умеренное улучшение, но полного Парето-доминирования не даёт.

### Method 2: SAE Feature Steering (лучший результат)
```python
f = sae.encode(h)        # разложили активацию на фичи [batch, seq, 24576]
f[..., idx] += α         # усилили нужную фичу на α
h̃ = sae.decode(f)        # собрали обратно через декодер
```
Проекция через `decode ∘ encode` гарантирует, что результат лежит в `image(decoder)` — пространстве, которое SAE умеет представлять. Модель видит состояние, которое могло возникнуть естественно, поэтому не ломается.

## Метрики

- **Fluency:** среднее distinct-1, distinct-2, distinct-3 на сгенерированном тексте (без промпта)
- **Concept Score:** LLM-судья оценивает степень проявления концепта по шкале 0–100
- **Setup:** N_SAMPLES=5, temperature=0.7, stop_at_eos=True

## Запуск

```bash
# Установка зависимостей
pip install -r requirements.txt

# Baseline
python src/baseline.py

# SAE steering + графики сравнения
python src/evaluation.py

# Обучение денойзера (опционально)
python src/train_denoiser.py
```

## Структура репозитория

```
src/
├── baseline.py          # baseline steering (2 концепта)
├── evaluation.py        # SAE steering + графики сравнения
├── train_denoiser.py    # обучение денойзера (абляция)
├── denoiser_model.py    # архитектура Denoiser(d=768, h=512)
└── RS_for_denoiser.py   # сбор активаций с pile-10k

results/
├── baseline_religion_v2.json
├── baseline_philosophy_v2.json
├── sae_religion_v2.json
├── sae_philosophy_v2.json
└── compare_sae_v2.png   # главный график

checkpoints/
├── denoiser_norm.pt     # веса денойзера
└── scaler.pt            # mean/std для нормализации
```

## Честность эксперимента

- Денойзер обучался **только** на случайном шуме `ε ~ N(0,1)` и активациях из pile-10k. Валидационные фичи (16873, 20115) исключены из обучающих данных.
- SAE (`gpt2-small-res-jb`) — предобученная модель из SAELens. Она не видела наши валидационные промпты, но обучена на общем корпусе (The Pile).
- LLM-судья (`Qwen2.5-3B-Instruct`) не участвовал в обучении ни GPT-2, ни SAE, ни денойзера.

## Ссылки

- [SAELens](https://github.com/decoderesearch/SAELens)
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
- GLP: *Learning a Generative Meta-Model of LLM Activations* (Luo et al.)
