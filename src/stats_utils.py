"""Statistical rigor utilities: bootstrap CIs, paired hypothesis tests, and decay-rate fits."""

from __future__ import annotations

from typing import Sequence, Dict, Tuple
import numpy as np
from scipy import stats


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute sample mean, std, SE, and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "se": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / np.sqrt(n) if n > 1 else 0.0
    if n == 1:
        return {"mean": mean, "std": 0.0, "se": 0.0, "ci_low": mean, "ci_high": mean, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": mean,
        "std": std,
        "se": float(se),
        "ci_low": float(low),
        "ci_high": float(high),
        "n": int(n),
    }


def paired_comparison(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired difference (a - b) with bootstrap 95% CI, paired t-test, Wilcoxon, and Cohen's d."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    boot = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    if len(diff) > 1 and np.std(diff, ddof=1) > 0:
        t_stat, p_t = stats.ttest_rel(arr_a, arr_b)
        try:
            _, p_w = stats.wilcoxon(diff)
        except ValueError:
            p_w = 1.0
        cohens_d = float(np.mean(diff) / np.std(diff, ddof=1))
    else:
        t_stat, p_t, p_w, cohens_d = 0.0, 1.0, 1.0, 0.0
    return {
        "diff_mean": boot["mean"],
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "t_stat": float(t_stat),
        "p_ttest": float(p_t),
        "p_wilcoxon": float(p_w),
        "cohens_d": cohens_d,
        "n": int(len(diff)),
    }


def fit_exponential_decay(
    steps: Sequence[int],
    values: Sequence[float],
) -> Dict[str, float]:
    """Fit y(t) = y0 * exp(-lambda * t) on positive values; return decay rate lambda and half-life."""
    t = np.asarray(steps, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    mask = y > 1e-6
    if np.sum(mask) < 2:
        return {"lambda": float("nan"), "half_life_loops": float("nan"), "r2": float("nan")}
    t_m = t[mask] - t[mask][0]
    log_y = np.log(y[mask])
    slope, intercept, r_val, _, _ = stats.linregress(t_m, log_y)
    lam = float(-slope)
    half_life = float(np.log(2.0) / lam) if lam > 1e-9 else float("inf")
    return {
        "lambda": lam,
        "half_life_loops": half_life,
        "r2": float(r_val ** 2),
    }


def compute_readability_metrics(text: str) -> Dict[str, float]:
    """Lightweight deterministic pedagogical readability & jargon metrics for generated text."""
    import re

    words = re.findall(r"[A-Za-z]+", text)
    n_words = max(len(words), 1)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    n_sent = max(len(sentences), 1)

    def count_syllables(w: str) -> int:
        w = w.lower()
        groups = re.findall(r"[aeiouy]+", w)
        count = max(len(groups), 1)
        if w.endswith("e") and count > 1:
            count -= 1
        return count

    syllables = sum(count_syllables(w) for w in words)
    # Flesch-Kincaid Grade Level
    fk_grade = 0.39 * (n_words / n_sent) + 11.8 * (syllables / n_words) - 15.59

    # Pedagogical scaffolding / analogy markers
    scaffolding_terms = {
        "imagine", "think", "like", "example", "analogy", "picture", "suppose",
        "simple", "simply", "basically", "everyday", "step", "instead", "means",
        "helps", "works", "way",
    }
    lower_words = [w.lower() for w in words]
    scaffolding_rate = sum(1 for w in lower_words if w in scaffolding_terms) / n_words

    # Dense technical / Latinate jargon proxy: words >= 10 chars
    long_word_rate = sum(1 for w in lower_words if len(w) >= 10) / n_words

    return {
        "word_count": float(len(words)),
        "fk_grade": float(fk_grade),
        "scaffolding_rate": float(scaffolding_rate),
        "long_word_rate": float(long_word_rate),
    }
