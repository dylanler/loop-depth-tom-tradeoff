# Do Extra Latent Loops Erase Pedagogical Theory-of-Mind Steering?

**Empirical study of the depth-vs.-steerability tradeoff in weight-tied recurrent-depth transformers (`tomg-group-umd/huginn-0125`) versus explicit Chain-of-Thought depth (`Qwen/Qwen2.5-7B-Instruct`).**

- **Research Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Interactive Blog (Vercel-ready):** [`blog/`](blog/) (set Vercel Root Directory to `blog/` or deploy from repo root via [`vercel.json`](vercel.json))
- **Raw Data & Statistics:** [`results/`](results/) (`summary.json`, `huginn_summary.csv`, `huginn_trajectories.csv`, `qwen_cot_summary.csv`, raw GPU JSONs)

---

## Headline Findings

1. **Extra latent loops completely erase single-shot Pedagogical-ToM steering.** On our 120-item Lazy Theory-of-Mind benchmark (60 paired novice/expert queries across 6 domains), loop-entry steering (`α = 0.20` of residual norm) yields a massive **+0.3728** novice log-prob lift at `k = 1` (accuracy `80.0% → 90.0%`), but loses **93.7%** after just one extra loop (`+0.0235` at `k = 2`) and **100.0%** by `k = 8–16` (`-0.0058` / `-0.0003`; paired `k=1` vs `k=16`: `p = 2.71e-29`, Cohen's `d = 2.74`).
2. **Helpful ToM steering decays nearly 2× faster than adversarial sycophancy.** In residual cosine alignment, `v_ToM` has an exponential half-life of **0.99 loops** versus **1.88 loops** for `v_Adv`, while perturbation norm contracts geometrically (`R² = 0.9994`). Five independent norm-matched random-vector realizations yield `~0.000` behavioral lift across all `k`, confirming the effect is strictly semantic.
3. **Mechanistic fix via the Re-Read Anchor.** Because Huginn-0125 re-injects the prelude embedding `e` at every step (`Adapter([x_t; e])`), perturbing `e` **once** (**Prelude-Anchored 1-Shot Steering**) shifts the fixed-point attractor and retains **42.8%** of `k = 1` lift at `k = 16` (`+0.1670` vs `0%` for loop-entry), while **persistent per-loop re-injection** retains **77.7%** (`+0.2897`; `p = 5.68e-24`, `d = 2.15`).
4. **Latent Recurrence vs. Explicit CoT Divergence.** While single-shot entry steering vanishes under both latent loops and explicit CoT (`d_CoT ≥ 16`), **persistent steering** diverges sharply: 96-token explicit CoT in `Qwen2.5-7B-Instruct` **cuts persistent adversarial sycophancy in half** (`+0.458 → +0.230`; flip rate `20.0% → 7.5%`) while preserving **99.6%** of Pedagogical-ToM lift (`+0.543 → +0.541`; novice accuracy `86.7%`). In contrast, persistent re-injection in `Huginn-0125` amplifies adversarial sycophancy (`+0.067 → +0.535` at `k = 8`).

---

## Summary Results

| Model / Regime (`α = 0.20`) | Depth | ToM Novice Lift (`ΔLL`) | Novice Acc | Adversarial Lift (`ΔLL`) | Adv Flip Rate | Gen FK Grade |
|---|---:|---:|---:|---:|---:|---:|
| Huginn-0125 Baseline (`α=0`) | `k=1` | `0.0000` | 80.0% | `0.0000` | 65.0% | 9.62 |
| Huginn-0125 Baseline (`α=0`) | `k=8` | `0.0000` | 65.0% | `0.0000` | 77.5% | 9.33 |
| Huginn-0125 Entry | `k=1` | **`+0.3728`** | 90.0% | `+0.0669` | 62.5% | 5.37 |
| Huginn-0125 Entry | `k=2` | `+0.0235` | 71.7% | `+0.1082` | 100.0% | 7.36 |
| Huginn-0125 Entry | `k=16` | `-0.0003` | 66.7% | `+0.0001` | 85.0% | — |
| Huginn-0125 Prelude 1-Shot | `k=16` | **`+0.1670`** | — | — | — | — |
| Huginn-0125 Persistent | `k=16` | **`+0.2897`** | 71.7% | `+0.3257` | 100.0% | 8.34 (`k=8`) |
| Qwen2.5-7B Entry | `0 → 96 tok` | `+0.543 → +0.028` | `85.0% → 76.7%` | `+0.458 → -0.027` | `20.0% → 7.5%` | — |
| Qwen2.5-7B Persistent | `0 → 96 tok` | **`+0.543 → +0.541`** | **`85.0% → 86.7%`** | **`+0.458 → +0.230`** | **`20.0% → 7.5%`** | — |

---

## Key Figures

![Residual Steering Survival](figures/fig1_vector_survival_decay.png)
![Behavioral Erasure and Prelude Fix](figures/fig2_behavioral_erasure.png)
![Latent Loops vs Explicit CoT](figures/fig4_latent_loops_vs_explicit_cot.png)

---

## Reproduction

```bash
# 1. Install local dependencies
pip install -r requirements.txt

# 2. Run ephemeral Modal A100-40GB GPU experiments (auto-scales to zero on exit)
modal run modal_run.py
modal run modal_controls.py
modal run modal_qwen_fast.py

# 3. Recompute statistics & regenerate all 5 PNG + SVG figures
python3 src/analyze_and_plot.py

# 4. Build interactive research blog
cd blog && npm install && npm run build

# 5. Compile LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
