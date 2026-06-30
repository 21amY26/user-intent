# User Intent Classification — CLINC150 Benchmarking Study



Fine-tuned transformer models for **multi-class user intent detection** in conversational AI systems (virtual assistants, IVR, chatbots). This project trains three encoder architectures on the IBM CLINC150-SUR corpus, evaluates them on a curated business test set, and benchmarks accuracy, latency, memory, and edge-deployment characteristics on CPU.

---

## Business Context

**User intent classification** is the routing layer of any conversational product. When a customer says *"transfer five hundred dollars to my savings"*, the system must classify that utterance as `transfer` (not `balance`, `pay_bill`, or `report_fraud`) before invoking the correct backend workflow.

Getting this wrong has direct business impact:

| Failure mode | Business consequence |
|---|---|
| Misrouted banking intent | Wrong account action, compliance risk, customer churn |
| Confused travel vs. dining intents | Broken booking flows, support escalations |
| Low confidence on edge cases | Fallback loops, poor NPS, abandoned sessions |
| Slow inference on device | Unusable voice UX, timeout in IVR |

This study answers a practical deployment question: **which model gives the best trade-off between intent accuracy and CPU inference cost** for a 150-intent assistant spanning banking, travel, media, utilities, and general chit-chat?

---

## Dataset Overview

### Source: IBM CLINC150-SUR (`ibm-research/clinic150-sur`)

CLINC150 is a widely used benchmark for **task-oriented dialogue**. The SUR (Synthetic Utterance Rewriting) variant extends the original CLINC150 corpus with paraphrased and rewritten utterances, improving robustness to natural language variation.

| Attribute | Value |
|---|---|
| Total records | 600,000 |
| Intent classes | 150 |
| Fields | `intent`, `user_utterance`, `origin` |
| Origin values | `original` (canonical phrasing) and rewritten/synthetic variants |

The 150 intents span domains that mirror real assistant products:

- **Banking & finance** — `balance`, `transfer`, `card_declined`, `freeze_account`, `exchange_rate`, `improve_credit_score`, `report_lost_card`
- **Travel & mobility** — `book_flight`, `book_hotel`, `lost_luggage`, `directions`, `traffic`, `car_rental`
- **Media & entertainment** — `play_music`, `next_song`, `tell_joke`, `what_song`
- **Productivity & utilities** — `alarm`, `timer`, `reminder`, `calendar`, `weather`, `time`
- **Dining & reservations** — `restaurant_reservation`, `cancel_reservation`, `accept_reservations`
- **Meta / chit-chat** — `are_you_a_bot`, `what_is_your_name`, `meaning_of_life`, `greeting`, `goodbye`

### Data Analysis Insights

1. **High class cardinality (150 intents)** — Macro-F1 is the right metric here. A model can score well on frequent intents while failing on long-tail classes; macro-F1 treats all intents equally, which aligns with business SLAs where every routing path matters.

2. **Synthetic augmentation (`origin` field)** — The SUR rewrites teach models to handle paraphrase ("book me a flight" vs. "I need a ticket to NYC Friday"). This is critical for production, where users rarely match training templates verbatim.

3. **Intent adjacency / confusion risk** — Several intent pairs are semantically close and frequently confused by models (see [Error Analysis](#error-analysis)):
   - `reminder` vs. `reminder_update`
   - `restaurant_reservation` vs. `accept_reservations`
   - `report_lost_card` vs. `damaged_card`
   - `schedule_maintenance` vs. `schedule_meeting` (relevant for out-of-domain queries)

4. **No explicit out-of-scope (OOS) class in this fine-tune** — CLINC150 includes OOS handling in its full benchmark, but these models classify every utterance into one of 150 in-domain intents. Utterances outside the taxonomy (e.g., *"schedule an appointment with a dermatologist"*) get forced into the nearest intent, which is a known production risk.

### Training Subset (Notebook)

For Colab training efficiency, a stratified random sample was drawn from the 90/10 split:

| Split | Full split | Used for training |
|---|---|---|
| Train | 540,000 | **5,000** |
| Validation | 60,000 | **500** |

This is ~0.9% of available training data — sufficient for a comparative benchmark but **not** for production-grade accuracy. Expect higher validation error during training than on the curated test set below.

### Evaluation Set: `test_data.csv`

A **30-utterance curated holdout** representing diverse, business-realistic queries across 30 distinct intents. Each row is a `(user_utterance, intent)` pair designed to test clear routing decisions:

```
"how much money is in my checking account" → balance
"book me a flight to new york next friday"  → book_flight
"freeze my account immediately"            → freeze_account
```

Unlike the random 500-sample validation slice, this set uses unambiguous, template-adjacent phrasing — closer to golden-path QA utterances than open-domain user noise.

---

## Models & Training

Training is defined in `train (3).ipynb` (Google Colab). Three encoder backbones were fine-tuned with Hugging Face `Trainer`:

| Key | Base model | Params | Batch size |
|---|---|---|---|
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` | 22.8M | 32 |
| `distilbert` | `distilbert-base-uncased` | 67.1M | 32 |
| `modernbert` | `answerdotai/ModernBERT-base` | 149.7M | 16 |

### Training configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 5 |
| Learning rate | 2e-5 |
| Optimizer | AdamW (Trainer default) |
| Eval strategy | End of each epoch |
| Max sequence length | 128 tokens |
| Label encoding | Alphabetically sorted 150-class `label2id` mapping |
| Random seed | 42 |

### Validation results (500-sample holdout, during training)

Results on the **random 500-sample validation slice** after fine-tuning:

| Model | Accuracy | Macro-F1 | Train time |
|---|---|---|---|
| MiniLM | 29.0% | 0.124 | 14.7 min |
| DistilBERT | 60.6% | 0.372 | 48.8 min |
| ModernBERT | 89.8% | 0.835 | 126.8 min |

ModernBERT dominates on the validation set; MiniLM struggles with 150-way classification on limited data. The large gap between validation and test-set performance (below) reflects both sample size effects and the curated nature of `test_data.csv`.

### Artifacts

Fine-tuned weights are saved under:

```
models/
├── minilm/
├── distilbert/
└── modernbert/
```

Each directory contains `config.json` (with full 150-class `id2label` / `label2id`), tokenizer files, and model weights.

---

## Benchmarking (`benchmark.py`)

`benchmark.py` loads the three fine-tuned models and runs a comprehensive CPU evaluation, writing results to `metrics.json`.

### Metrics collected

| Category | Metrics |
|---|---|
| **Quality** | Accuracy, macro-F1 on `test_data.csv` |
| **Static footprint** | Parameter count (M), on-disk size (MB) |
| **Cold start** | Model load time (s), first inference (ms) |
| **Latency** | Forward-pass and end-to-end (tokenize → predict) with p50/p95/p99 |
| **Edge constraints** | Latency at 1/2/4 CPU threads; latency vs. sequence length (8–128 tokens) |
| **Memory** | Peak process RSS (MB) during inference burst |
| **Throughput** | Samples/sec |
| **Quantization** | Estimated INT8 size, accuracy impact, latency after dynamic quantization |

Run locally:

```bash
pip install torch transformers scikit-learn numpy psutil
python benchmark.py
```

---

## Results Summary

### Intent accuracy on `test_data.csv` (30 utterances)

| Model | Accuracy | Macro-F1 | Size (MB) | E2E p95 (ms) | Peak RSS (MB) | Throughput (/s) |
|---|---|---|---|---|---|---|
| **MiniLM** | 90.0% | 0.818 | 87.6 | 8.0 | 437 | 185 |
| **DistilBERT** | 93.3% | 0.875 | 256.6 | 21.8 | 691 | 74 |
| **ModernBERT** | 93.3% | 0.875 | 574.6 | 55.0 | 1,040 | 27 |

### Key findings

**1. Accuracy vs. speed is not linear**

ModernBERT and DistilBERT tie on the curated test set (28/30 correct), but ModernBERT is **~2.5× slower** end-to-end and uses **~1.5× more memory** than DistilBERT. MiniLM is fastest (p95 ~8 ms) but misses 3 utterances DistilBERT gets right.

**2. Edge thread count matters**

Under single-thread CPU (typical for embedded/IoT):

| Model | p95 @ 4 threads | p95 @ 1 thread | Slowdown |
|---|---|---|---|
| MiniLM | 7.1 ms | 12.4 ms | 1.7× |
| DistilBERT | 20.2 ms | 34.8 ms | 1.7× |
| ModernBERT | 63.0 ms | 101.6 ms | 1.6× |

**3. Sequence length drives latency**

Forward-pass p95 at max length (128 tokens) vs. short (8 tokens):

| Model | 8 tokens | 128 tokens | Ratio |
|---|---|---|---|
| MiniLM | 7.7 ms | 19.0 ms | 2.5× |
| DistilBERT | 22.5 ms | 57.0 ms | 2.5× |
| ModernBERT | 80.5 ms | 157.6 ms | 2.0× |

Voice and chat utterances are typically short (<32 tokens); budget latency accordingly.

**4. INT8 quantization trade-offs**

| Model | FP32 accuracy | INT8 accuracy | INT8 size (est.) | Latency impact |
|---|---|---|---|---|
| MiniLM | 90.0% | 90.0% | 56 MB | +83% slower |
| DistilBERT | 93.3% | **96.7%** | 132 MB | +34% slower |
| ModernBERT | 93.3% | 93.3% | 254 MB | +49% slower |

DistilBERT INT8 is a notable outlier — accuracy *improved* on this small test set (likely noise at n=30), with meaningful size reduction (257 → 132 MB). MiniLM quantization saves space but hurts latency on CPU without dedicated INT8 kernels.

---

## Error Analysis

All three models share **2 consistent misclassifications** on the 30-utterance test set:

| Utterance | True intent | Predicted | Root cause |
|---|---|---|---|
| *"remind me to call my mom tonight"* | `reminder` | `reminder_update` | Adjacent intent pair — create vs. modify |
| *"make a reservation at an italian restaurant"* | `restaurant_reservation` | `accept_reservations` | Symmetric booking vocabulary overlap |

MiniLM additionally misclassifies:

| Utterance | True intent | Predicted |
|---|---|---|
| *"i need to report my card as lost"* | `report_lost_card` | `damaged_card` |

These are **business-critical banking intents** where confusion could route a customer to the wrong card workflow. Production mitigations:

- Intent hierarchy or slot-filling confirmation for adjacent pairs
- Confidence thresholding with clarification prompts ("Did you want to report a lost or damaged card?")
- Per-domain intent grouping before fine-grained classification

### Out-of-domain generalization (`colab_inf_test.json`)

A single out-of-sample utterance was tested post-training:

> *"I need to schedule an appointment with a dermatologist"*

| Model | Predicted intent | Confidence |
|---|---|---|
| MiniLM | `alarm` | 19.6% |
| DistilBERT | `schedule_maintenance` | 80.4% |
| ModernBERT | `schedule_maintenance` | 99.8% |

None of the models have a healthcare/scheduling intent. ModernBERT assigns high confidence to the **wrong** intent — the most dangerous failure mode in production. This underscores the need for:

- An explicit **OOS / fallback intent** or confidence gate
- Domain-specific fine-tuning beyond CLINC150's generic assistant taxonomy
- Human-in-the-loop escalation for low-confidence predictions

---

## Recommended Model Selection

| Deployment scenario | Recommended model | Rationale |
|---|---|---|
| **Edge / mobile / voice (latency-critical)** | MiniLM | Sub-10 ms p95, smallest footprint; accept ~90% accuracy |
| **Server-side chatbot (balanced)** | DistilBERT | Best accuracy-to-latency ratio; 93.3% acc at ~22 ms p95 |
| **Batch / cloud API (accuracy-first)** | ModernBERT | Ties DistilBERT on test set but slower; only worth it if validation-scale data is used |
| **Memory-constrained (<500 MB RSS)** | MiniLM or INT8 DistilBERT | Peak RSS 437 MB vs. 691–1,040 MB for larger models |

For this project's **5K-sample training budget**, DistilBERT is the pragmatic production choice: it closes most of the accuracy gap to ModernBERT while running **2.5× faster** with **half the memory**.

Retraining on the full 540K training split would likely widen ModernBERT's validation advantage and is the highest-leverage next step before any production deployment.

---

## Project Structure

```
benchmarking_results/
├── train (3).ipynb       # Colab training notebook
├── benchmark.py          # CPU benchmarking script
├── test_data.csv         # 30-utterance curated evaluation set
├── metrics.json          # Full benchmark output (all models)
├── colab_inf_test.json   # Ad-hoc out-of-domain inference probe
├── models/
│   ├── minilm/
│   ├── distilbert/
│   └── modernbert/
└── README.md
```

---

## Dependencies

```
torch
transformers
datasets
scikit-learn
numpy
psutil        # optional, for memory metrics
```

Training additionally requires Google Colab (or GPU machine) with Hugging Face `datasets` access to `ibm-research/clinic150-sur`.

---

## References

- [CLINC150: An Evaluation Benchmark for Intent Classification](https://arxiv.org/abs/1909.05355) — Larson et al., 2019
- [IBM CLINC150-SUR Dataset](https://huggingface.co/datasets/ibm-research/clinic150-sur) — Synthetic utterance rewriting extension
- Base models: [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [DistilBERT](https://huggingface.co/distilbert-base-uncased), [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)