# Laboratory 9 Report — Abstractive Text Summarisation with Seq2Seq LSTMs

## 1. Corpus Preparation and Experimental Setup

- **Source dataset:** Amazon Fine Food Reviews (`Reviews.csv`, first `30,000` rows loaded).
- **After deduplication (`Text`) and removing missing/empty entries:** `28,652` review–summary pairs.
- **After length filtering (`max_text_len = 35`, `max_summary_len = 8`):** `17,540` pairs (`14,032` train / `3,508` validation, 80/20 split with `random_state=0`).
- **Vocabulary construction (training split only):**
  - Source rare words (`count < 4`): `9,780 / 14,907` (`65.61%` of unique types, `4.94%` of token occurrences) → **`X_voc = 5,128`**.
  - Target rare words (`count < 6`): `4,024 / 4,980` (`80.80%` of unique types, `9.11%` of token occurrences) → **`y_voc = 957`**.
- **After removing degenerate rows** (summaries containing only `sostok` and `eostok`): **`13,414` training samples** and **`3,358` validation samples**.
- **Architecture & training hyperparameters:** `latent_dim = 256`, `embedding_dim = 256`, 3-layer stacked LSTM encoder (`dropout=0.4`, `recurrent_dropout=0.4`), 1-layer LSTM decoder (`dropout=0.4`, `recurrent_dropout=0.2`), vectorised Bahdanau global attention, `rmsprop`, `sparse_categorical_crossentropy`, `batch_size = 64`, `15` epochs (`EarlyStopping` patience 2, best validation loss at epoch 15).

> **Methodological Note on BLEU Evaluation:** In the original starter notebook, `sentence_bleu(reference, candidate)` was accidentally placed *outside* the evaluation loop (scoring only the 1,000th sample) and passed raw strings instead of token lists (causing NLTK to score character 4-grams rather than word 4-grams, producing the artificial `0.8800` figure). In this implementation, all BLEU metrics are computed properly over **word-tokenised** summaries across the full evaluation slice using `corpus_bleu` and smoothed `sentence_bleu` (`SmoothingFunction().method1`).

---

## 2. Main Model Performance (3-Layer Stacked LSTM + Bahdanau Attention)

- **Total parameters:** `4,281,277` (`16.33 MB`)
- **Training time (15 epochs, CPU):** `598.3 s`
- **Final loss / accuracy:** Train loss `1.5516` (`71.48%` token accuracy), Validation loss `1.6314` (`71.32%` token accuracy).

![Training and validation loss curve](figures/loss_curve.png)

![Training and validation token accuracy curve](figures/accuracy_curve.png)

### Word-Level BLEU Scores (1,000 Samples Each, Greedy Decoding)

| Partition (n = 1,000) | Corpus BLEU-1 | Corpus BLEU-2 | Corpus BLEU-3 | Corpus BLEU-4 | Mean Sent BLEU-1 | Mean Sent BLEU-4 (Smoothed) |
|---|---|---|---|---|---|---|
| **Training Set** | 0.1066 | 0.0481 | 0.0191 | 0.0083 | 0.0947 | 0.0281 |
| **Validation Set** | 0.0785 | 0.0238 | 0.0071 | 0.0000 (`2.7e-79`) | 0.0722 | 0.0207 |

Training BLEU exceeds validation BLEU (`0.1066` vs `0.0785` BLEU-1; `0.0281` vs `0.0207` Mean Sentence BLEU-4), reflecting mild generalisation gap even though token-level cross-entropy loss curves track closely (`1.55` vs `1.63`). Exact corpus 4-gram matches on short 2–5 word reference headlines are rare under greedy decoding (`2.7e-79` unsmoothed corpus BLEU-4 on 1,000 validation reviews), which is why smoothed sentence BLEU and lower-order n-grams (BLEU-1/2) alongside qualitative inspection are essential.

---

## 3. In-Lab Exercises

### Exercise 1 — Length Distribution and Truncation Analysis

![Cleaned review and summary length distributions](figures/length_distribution.png)

From the empirical length histograms over the `28,652` cleaned pairs:
- **Cleaned review length (`Text`):** Mean `37.93` words, median `27.0` words, 90th percentile `75.0` words, with a long right tail beyond 100 words. Setting **`max_text_len = 35`** captures the dense central mode around 10–35 words and covers **`63.08%`** of reviews; **`36.92%`** of reviews exceed 35 words and are truncated/excluded.
- **Cleaned summary length (`Summary`):** Mean `3.98` words, median `3.0` words, 90th percentile `7.0` words. Setting **`max_summary_len = 8`** covers **`94.37%`** of all summaries, truncating/excluding only **`5.63%`**.
- **Combined effect:** **`61.22%`** (`17,540 / 28,652`) of review–summary pairs satisfy both thresholds simultaneously, keeping sequence padding compact for RNN training while retaining nearly all headline lengths.

---

### Exercise 2 — Ablation: Removing the Attention Layer

Both models were trained for the exact same **15 epochs** (`batch_size = 64`) and evaluated on the **same 200 validation reviews** using greedy decoding:

| Model Variant | Parameters | Train Time (15 ep) | Final Val Loss | Final Val Acc | Corpus BLEU-1 | Corpus BLEU-2 | Mean Sent BLEU-4 |
|---|---|---|---|---|---|---|---|
| **3L Encoder + Bahdanau Attention** | 4,281,277 | 598.3 s | 1.6314 | 71.32% | **0.0754** | **0.0243** | **0.0214** |
| **3L Encoder (No Attention)** | 3,904,957 | 555.2 s | 1.6674 | 71.04% | 0.0494 | 0.0113 | 0.0177 |

#### Five Sample Outputs: With Attention vs. Without Attention

| # | Cleaned Review (truncated) | Reference Summary | With Attention | Without Attention |
|---|---|---|---|---|
| 1 | `really care much flavor say lack flavor bought case bar also much taste` | `pop chips chili lime flavor` | `not good` | `great product` |
| 2 | `cannot keep enough treats house glad discovered dog` | `dog loves chicken` | `my dogs love these` | `great product` |
| 3 | `product good really pleased usual amazon arrived good timely fashion thank` | `organic brown rice` | `great product` | `great product` |
| 4 | `ordered popcorn machine fundraiser use packets great tasting easy takes much ingredient add worked save order` | `great taste` | `great popcorn` | `great product` |
| 5 | `almost blow pops less cents great children trip memory` | `who could say no to pop` | `great product` | `great product` |

**Finding:** Removing attention drops Corpus BLEU-1 by **34.5%** (`0.0754` → `0.0494`) and Corpus BLEU-2 by **53.5%** (`0.0243` → `0.0113`). More importantly, without attention to condition on specific input tokens (such as `lack flavor`, `dog`, or `popcorn`), the decoder suffers severe **mode collapse**, emitting `"great product"` on all five examples—even on negative reviews (#1).

---

### Exercise 3 — Ablation: 1-Layer Encoder vs. 3-Layer Encoder (With Attention)

| Encoder Depth | Parameters | Δ Params | Train Time (15 ep) | Δ Time | Final Val Loss | Corpus BLEU-1 (200) | Corpus BLEU-2 (200) | Mean Sent BLEU-4 (200) |
|---|---|---|---|---|---|---|---|---|
| **3-Layer Stacked LSTM** | 4,281,277 | — | 598.3 s | — | 1.6314 | 0.0754 | 0.0243 | 0.0214 |
| **1-Layer LSTM** | 3,230,653 | **−1,050,624 (−24.54%)** | 275.8 s | **−322.5 s (−53.9%, 2.17× faster)** | **1.6280** | **0.0856** | **0.0328** | **0.0260** |

**Finding:** Reducing the encoder from 3 stacked LSTM layers to 1 eliminates `1,050,624` parameters (`-24.54%`) and cuts training time more than in half (`598.3 s` → `275.8 s`). On this `13,414`-sample subset trained for 15 epochs without residual connections between stacked layers, the shallower 1-layer encoder optimises more cleanly and achieves higher BLEU (`+0.0102` Corpus BLEU-1, `+0.0046` Mean Sentence BLEU-4) because Bahdanau attention directly reads every encoder timestep without passing gradients through three recurrent layers.

---

### Exercise 4 — Qualitative Inspection: High BLEU vs. Factually Wrong Summary

From `lab09/generated_summaries.csv` on the validation set:

- **Example A (Val Index 34 — Smoothed Sent BLEU-4 = `0.1495`, 1 shared token):**
  - **Review:** `never tasted cajun coffee must taste like coffee beyond strong like shots espresso dark roast smells whole house like perfect ground taste bitter strong`
  - **Reference Summary:** `coffee`
  - **Predicted Summary (Greedy):** `great coffee`
  - **Why it is factually misleading:** The reviewer complains that the taste is `"bitter"` and overly strong (`"beyond strong"`), while the model predicts `"great coffee"`. Because `"coffee"` appears in the 1-word reference `"coffee"`, the prediction receives a `0.1495` smoothed BLEU-4 score despite inventing positive praise (`"great"`).
- **Example B (Val Index 24 in `generated_summaries.csv`):**
  - **Review:** `highly disappointed popcorn maker could wait get popcorn theatre popcorn taste first time popping liquid runny second time solid time work directions said would finally start pop burns highly disappointed sorry bought packs`
  - **Reference:** `disappointing` | **Predicted:** `great popcorn` (`BLEU-4 = 0.0`). Here the model latches onto the frequent bigram `"great popcorn"` from positive popcorn reviews while completely missing `"highly disappointed"` and `"burns"`.
- **Example C (Val Index 167 — Smoothed Sent BLEU-4 = `0.0907`):**
  - **Review:** `product purchased soggy greasy like sun awhile also tasted like rotten meat product use best date package know old either recommend product`
  - **Reference:** `nasty can not` | **Predicted:** `not good` (correctly negative, yet rewarded purely for overlapping the token `"not"` rather than capturing the spoilage issue `"rotten meat"`).

**What this shows about BLEU:** BLEU measures surface *n*-gram precision against a short reference string. On 1–4 word product headlines, matching a single generic noun (`"coffee"`) or function word (`"not"`) inflates BLEU even when the model hallucinates sentiment (`"great"`) or contradicts the factual content of the review. Quantitative BLEU must therefore always be paired with qualitative inspection.

---

## 4. Home Assignment — Beam Search Comparison and Greedy Decoding Analysis

### Decoding Strategy Comparison (Same 200 Validation Reviews)

![Architecture ablations and decoding strategy BLEU comparison](figures/ablation_and_beam_bleu.png)

| Decoding Strategy | Corpus BLEU-1 | Corpus BLEU-2 | Corpus BLEU-3 | Corpus BLEU-4 | Mean Sent BLEU-4 | Runtime (200 reviews) | Relative Runtime |
|---|---|---|---|---|---|---|---|
| **Greedy (`k = 1`)** | 0.0754 | 0.0243 | 0.0121 | 0.0000 (`4.0e-79`) | 0.0214 | **6.18 s** | 1.00× |
| **Beam Search (`k = 3`)** | 0.0813 | **0.0472** | **0.0308** | **0.0183** | **0.0276** | 6.70 s | 1.08× |
| **Beam Search (`k = 5`)** | **0.0823** | 0.0465 | 0.0301 | 0.0178 | 0.0270 | 7.88 s | 1.28× |

**Runtime & quality discussion:**
- **Greedy (`6.18 s`):** Evaluates only 1 decoder hypothesis per timestep (`O(T)` decoder steps per review). It is the fastest method (`30.9 ms/review`), but fails to find full multi-word phrases matching reference n-grams (`Corpus BLEU-4 ≈ 0`).
- **Beam Search (`k = 3`, `6.70 s`):** Expands up to 3 active hypotheses per step (`O(k·T)` decoder calls, though `@tf.function` caching keeps wall-clock overhead to just `+0.52 s` or `+8.3%` over greedy). It achieves the best multi-gram precision across BLEU-2 (`0.0472`), BLEU-3 (`0.0308`), Corpus BLEU-4 (`0.0183`), and Mean Sentence BLEU-4 (`0.0276`, **+28.9%** over greedy).
- **Beam Search (`k = 5`, `7.88 s`):** Increases runtime by `+27.5%` over greedy (`39.4 ms/review`) and slightly improves Corpus BLEU-1 (`0.0823`), but slightly trails `k = 3` on BLEU-2/3/4 (`0.0178` vs `0.0183`) because wider beams on small Seq2Seq models tend to favour safe, high-frequency generic sequences (`"great product"`, `"delicious"`).

### Why Greedy Decoding Can Produce a Locally Optimal but Globally Poor Summary

Greedy decoding commits irreversibly at every step $t$ to the single token $\hat{y}_t = \arg\max_y P(y \mid y_{<t}, x)$ without looking ahead at how that choice shapes future conditional probabilities. Because sequence likelihood is a product of conditional probabilities $\prod_t P(y_t \mid y_{<t}, x)$, a slightly lower-probability starting word (for example `"my"` or `"best"` instead of the globally frequent `"great"`) can unlock a sequence of very high-probability follow-up tokens (`"my dogs love these"` or `"best coffee ever"`) whose joint sequence probability far exceeds the dead-end path triggered by greedily picking `"great"` at step 1 (which forces generic completions like `"great product"` or premature `eostok`). Once greedy decoding steps onto a suboptimal branch, it cannot backtrack, yielding a locally optimal first choice that ends in a less informative, globally inferior summary.
