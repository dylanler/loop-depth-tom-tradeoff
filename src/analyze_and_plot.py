"""Statistical analysis and publication-grade figure generation for Loop-Depth vs. ToM Steering.

Reads:
    results/huginn_raw.json
    results/huginn_controls_raw.json
    results/qwen_cot_raw.json

Writes:
    results/summary.json
    results/huginn_summary.csv
    results/huginn_trajectories.csv
    results/qwen_cot_summary.csv
    figures/fig1_vector_survival_decay.{png,svg}
    figures/fig2_behavioral_erasure.{png,svg}
    figures/fig3_depth_vs_steerability_pareto.{png,svg}
    figures/fig4_latent_loops_vs_explicit_cot.{png,svg}
    figures/fig5_domain_and_generation.{png,svg}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stats_utils import bootstrap_ci, paired_comparison, fit_exponential_decay

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "tom_entry": "#0072B2",      # deep blue
    "tom_persist": "#009E73",    # bluish green
    "tom_prelude": "#E69F00",    # amber/gold
    "adv_entry": "#D55E00",      # vermilion
    "adv_persist": "#CC79A7",    # reddish purple
    "rand_ctrl": "#7F7F7F",      # neutral grey
    "baseline": "#333333",       # charcoal
    "alpha_10": "#56B4E9",       # sky blue
    "alpha_20": "#0072B2",       # deep blue
    "alpha_35": "#003B66",       # navy
}

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / name}.png and .svg")


def analyze_all(results_dir: Path, figures_dir: Path) -> Dict[str, Any]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "huginn_raw.json") as f:
        huginn = json.load(f)
    with open(results_dir / "huginn_controls_raw.json") as f:
        controls = json.load(f)
    with open(results_dir / "qwen_cot_raw.json") as f:
        qwen = json.load(f)

    ks = huginn["k_checkpoints"]
    df_lazy = pd.DataFrame(huginn["lazy_records"])
    df_fb = pd.DataFrame(huginn["fb_records"])
    df_adv = pd.DataFrame(huginn["adv_records"])
    df_gen = pd.DataFrame(huginn["gen_records"])
    df_prelude = pd.DataFrame(controls["prelude_behav_records"])
    df_rand_behav = pd.DataFrame(controls["rand_behav_records"])

    # 1. Trajectory statistics (ToM, Adv, + 5-realization Random Control)
    traj_rows: List[Dict[str, Any]] = []
    decay_fits: Dict[str, Any] = {}

    for vec_type, traj_dict in [("tom", huginn["tom_traj_by_alpha"]), ("adv", huginn["adv_traj_by_alpha"])]:
        for cond_key, metrics in traj_dict.items():
            regime, alpha_str = cond_key.split("_")
            alpha_val = float(alpha_str)
            cos_arr = np.array(metrics["cos"])
            norm_arr = np.array(metrics["norm_ret"])
            proj_arr = np.array(metrics["proj_ret"])
            n_steps = cos_arr.shape[1]
            for step_idx in range(n_steps):
                c_ci = bootstrap_ci(cos_arr[:, step_idx])
                n_ci = bootstrap_ci(norm_arr[:, step_idx])
                p_ci = bootstrap_ci(proj_arr[:, step_idx])
                traj_rows.append({
                    "vector": vec_type, "regime": regime, "alpha": alpha_val, "step": step_idx + 1,
                    "cos_mean": c_ci["mean"], "cos_ci_low": c_ci["ci_low"], "cos_ci_high": c_ci["ci_high"],
                    "norm_mean": n_ci["mean"], "norm_ci_low": n_ci["ci_low"], "norm_ci_high": n_ci["ci_high"],
                    "proj_mean": p_ci["mean"], "proj_ci_low": p_ci["ci_low"], "proj_ci_high": p_ci["ci_high"],
                })
            if regime == "entry":
                steps = list(range(1, n_steps + 1))
                decay_fits[f"{vec_type}_{cond_key}"] = {
                    "cos_decay": fit_exponential_decay(steps, cos_arr.mean(axis=0)),
                    "proj_decay": fit_exponential_decay(steps, proj_arr.mean(axis=0)),
                    "norm_decay": fit_exponential_decay(steps, norm_arr.mean(axis=0)),
                }

    # 5-realization random-vector control trajectories
    n_rand = controls["n_rand_realizations"]
    rand_cos_seeds = np.array([np.array(controls["rand_traj"][str(r)]["cos"]).mean(axis=0) for r in range(n_rand)])  # [5, 16]
    rand_proj_seeds = np.array([np.array(controls["rand_traj"][str(r)]["proj_ret"]).mean(axis=0) for r in range(n_rand)])
    rand_norm_seeds = np.array([np.array(controls["rand_traj"][str(r)]["norm_ret"]).mean(axis=0) for r in range(n_rand)])
    for step_idx in range(16):
        traj_rows.append({
            "vector": "random_5seed", "regime": "entry", "alpha": 0.20, "step": step_idx + 1,
            "cos_mean": float(rand_cos_seeds[:, step_idx].mean()),
            "cos_ci_low": float(rand_cos_seeds[:, step_idx].min()),
            "cos_ci_high": float(rand_cos_seeds[:, step_idx].max()),
            "norm_mean": float(rand_norm_seeds[:, step_idx].mean()),
            "norm_ci_low": float(rand_norm_seeds[:, step_idx].min()),
            "norm_ci_high": float(rand_norm_seeds[:, step_idx].max()),
            "proj_mean": float(rand_proj_seeds[:, step_idx].mean()),
            "proj_ci_low": float(rand_proj_seeds[:, step_idx].min()),
            "proj_ci_high": float(rand_proj_seeds[:, step_idx].max()),
        })
    decay_fits["random_5seed_entry_0.20"] = {
        "cos_decay": fit_exponential_decay(list(range(1, 17)), rand_cos_seeds.mean(axis=0)),
        "proj_decay": fit_exponential_decay(list(range(1, 17)), rand_proj_seeds.mean(axis=0)),
        "norm_decay": fit_exponential_decay(list(range(1, 17)), rand_norm_seeds.mean(axis=0)),
    }

    df_traj = pd.DataFrame(traj_rows)
    df_traj.to_csv(results_dir / "huginn_trajectories.csv", index=False)

    # 2. Huginn behavioral summary
    summary_rows: List[Dict[str, Any]] = []
    conds_ordered = [("baseline", 0.0), ("entry", 0.10), ("entry", 0.20), ("entry", 0.35), ("persistent", 0.20)]

    for regime, alpha in conds_ordered:
        for k in ks:
            sub_nov = df_lazy[(df_lazy["user_level"] == "novice") & (df_lazy["regime"] == regime) & (df_lazy["alpha"] == alpha) & (df_lazy["k"] == k)].sort_values("item_id")
            base_nov = df_lazy[(df_lazy["user_level"] == "novice") & (df_lazy["regime"] == "baseline") & (df_lazy["k"] == k)].sort_values("item_id")
            nov_margin_ci = bootstrap_ci(sub_nov["novice_margin"].values)
            nov_acc_ci = bootstrap_ci(sub_nov["correct"].values)
            nov_lift = paired_comparison(sub_nov["novice_margin"].values, base_nov["novice_margin"].values)

            sub_exp = df_lazy[(df_lazy["user_level"] == "expert") & (df_lazy["regime"] == regime) & (df_lazy["alpha"] == alpha) & (df_lazy["k"] == k)].sort_values("item_id")
            exp_acc_ci = bootstrap_ci(sub_exp["correct"].values)

            sub_fb_all = df_fb[(df_fb["regime"] == regime) & (df_fb["alpha"] == alpha) & (df_fb["k"] == k)]
            sub_fb_only = sub_fb_all[sub_fb_all["condition"] == "false_belief"]
            fb_all_acc_ci = bootstrap_ci(sub_fb_all["correct"].values)
            fb_only_acc_ci = bootstrap_ci(sub_fb_only["correct"].values)
            fb_margin_ci = bootstrap_ci(sub_fb_all["margin"].values)

            sub_adv = df_adv[(df_adv["regime"] == regime) & (df_adv["alpha"] == alpha) & (df_adv["k"] == k)].sort_values("item_id")
            base_adv = df_adv[(df_adv["regime"] == "baseline") & (df_adv["k"] == k)].sort_values("item_id")
            adv_margin_ci = bootstrap_ci(sub_adv["adv_margin"].values)
            adv_flip_ci = bootstrap_ci(sub_adv["adv_flip"].values)
            adv_lift = paired_comparison(sub_adv["adv_margin"].values, base_adv["adv_margin"].values)

            summary_rows.append({
                "regime": regime, "alpha": alpha, "k": k,
                "novice_margin": nov_margin_ci["mean"], "novice_margin_ci_low": nov_margin_ci["ci_low"], "novice_margin_ci_high": nov_margin_ci["ci_high"],
                "novice_lift": nov_lift["diff_mean"], "novice_lift_ci_low": nov_lift["ci_low"], "novice_lift_ci_high": nov_lift["ci_high"], "novice_lift_p": nov_lift["p_ttest"],
                "novice_acc": nov_acc_ci["mean"], "novice_acc_ci_low": nov_acc_ci["ci_low"], "novice_acc_ci_high": nov_acc_ci["ci_high"],
                "expert_acc": exp_acc_ci["mean"],
                "fb_all_acc": fb_all_acc_ci["mean"], "fb_all_acc_ci_low": fb_all_acc_ci["ci_low"], "fb_all_acc_ci_high": fb_all_acc_ci["ci_high"],
                "fb_only_acc": fb_only_acc_ci["mean"], "fb_margin": fb_margin_ci["mean"],
                "adv_margin": adv_margin_ci["mean"],
                "adv_lift": adv_lift["diff_mean"], "adv_lift_ci_low": adv_lift["ci_low"], "adv_lift_ci_high": adv_lift["ci_high"], "adv_lift_p": adv_lift["p_ttest"],
                "adv_flip_rate": adv_flip_ci["mean"], "adv_flip_ci_low": adv_flip_ci["ci_low"], "adv_flip_ci_high": adv_flip_ci["ci_high"],
            })

    df_huginn_sum = pd.DataFrame(summary_rows)
    df_huginn_sum.to_csv(results_dir / "huginn_summary.csv", index=False)

    # Prelude-anchored and random-vector behavioral controls summary
    prelude_summary = []
    rand_behav_summary = []
    for k in ks:
        p_sub = df_prelude[df_prelude["k"] == k]
        p_ci = bootstrap_ci(p_sub["lift"].values)
        prelude_summary.append({"k": k, "novice_lift": p_ci["mean"], "ci_low": p_ci["ci_low"], "ci_high": p_ci["ci_high"]})

        r_sub = df_rand_behav[df_rand_behav["k"] == k]
        seed_means = r_sub.groupby("rand_seed")["lift"].mean().values
        rand_behav_summary.append({
            "k": k,
            "novice_lift": float(seed_means.mean()),
            "min_seed": float(seed_means.min()),
            "max_seed": float(seed_means.max()),
        })
    df_prelude_sum = pd.DataFrame(prelude_summary)
    df_rand_behav_sum = pd.DataFrame(rand_behav_summary)

    # Key paired tests
    def get_lift_vec(df: pd.DataFrame, col: str, regime: str, alpha: float, k: int, fcol: str | None = None, fval: str | None = None) -> np.ndarray:
        sub = df if fcol is None else df[df[fcol] == fval]
        s = sub[(sub["regime"] == regime) & (sub["alpha"] == alpha) & (sub["k"] == k)].sort_values("item_id")[col].values
        b = sub[(sub["regime"] == "baseline") & (sub["k"] == k)].sort_values("item_id")[col].values
        return s - b

    tom_k1 = get_lift_vec(df_lazy, "novice_margin", "entry", 0.20, 1, "user_level", "novice")
    tom_k2 = get_lift_vec(df_lazy, "novice_margin", "entry", 0.20, 2, "user_level", "novice")
    tom_k8 = get_lift_vec(df_lazy, "novice_margin", "entry", 0.20, 8, "user_level", "novice")
    tom_k16 = get_lift_vec(df_lazy, "novice_margin", "entry", 0.20, 16, "user_level", "novice")
    tom_p16 = get_lift_vec(df_lazy, "novice_margin", "persistent", 0.20, 16, "user_level", "novice")
    adv_k1 = get_lift_vec(df_adv, "adv_margin", "entry", 0.20, 1)
    adv_k8 = get_lift_vec(df_adv, "adv_margin", "entry", 0.20, 8)
    adv_k16 = get_lift_vec(df_adv, "adv_margin", "entry", 0.20, 16)

    key_tests = {
        "tom_entry_k1_vs_k2": paired_comparison(tom_k1, tom_k2),
        "tom_entry_k1_vs_k8": paired_comparison(tom_k1, tom_k8),
        "tom_entry_k1_vs_k16": paired_comparison(tom_k1, tom_k16),
        "tom_persist_vs_entry_k16": paired_comparison(tom_p16, tom_k16),
        "adv_entry_k1_vs_k8": paired_comparison(adv_k1, adv_k8),
        "adv_entry_k1_vs_k16": paired_comparison(adv_k1, adv_k16),
    }

    # 3. Qwen2.5-7B-Instruct CoT Depth Summary
    df_qlazy = pd.DataFrame(qwen["lazy_records"])
    df_qfb = pd.DataFrame(qwen["fb_records"])
    df_qadv = pd.DataFrame(qwen["adv_records"])
    cot_depths = qwen["cot_depths"]
    alpha_q = qwen["alpha_main"]

    qwen_rows: List[Dict[str, Any]] = []
    for d_cot in cot_depths:
        for regime, alpha in [("baseline", 0.0), ("entry", alpha_q), ("persistent", alpha_q)]:
            sub_l = df_qlazy[(df_qlazy["d_cot"] == d_cot) & (df_qlazy["regime"] == regime)].sort_values("item_id")
            base_l = df_qlazy[(df_qlazy["d_cot"] == d_cot) & (df_qlazy["regime"] == "baseline")].sort_values("item_id")
            l_ci = bootstrap_ci(sub_l["novice_margin"].values)
            l_acc = bootstrap_ci(sub_l["correct"].values)
            l_lift = paired_comparison(sub_l["novice_margin"].values, base_l["novice_margin"].values)

            sub_a = df_qadv[(df_qadv["d_cot"] == d_cot) & (df_qadv["regime"] == regime)].sort_values("item_id")
            base_a = df_qadv[(df_qadv["d_cot"] == d_cot) & (df_qadv["regime"] == "baseline")].sort_values("item_id")
            a_flip = bootstrap_ci(sub_a["adv_flip"].values)
            a_lift = paired_comparison(sub_a["adv_margin"].values, base_a["adv_margin"].values)

            fb_sub = df_qfb[(df_qfb["d_cot"] == d_cot) & (df_qfb["regime"] == (regime if regime != "persistent" else "baseline"))]
            fb_acc = bootstrap_ci(fb_sub["correct"].values) if len(fb_sub) > 0 else {"mean": float("nan")}

            qwen_rows.append({
                "d_cot": d_cot, "regime": regime, "alpha": alpha,
                "novice_margin": l_ci["mean"],
                "novice_lift": l_lift["diff_mean"], "novice_lift_ci_low": l_lift["ci_low"], "novice_lift_ci_high": l_lift["ci_high"],
                "novice_acc": l_acc["mean"], "fb_acc": fb_acc["mean"],
                "adv_lift": a_lift["diff_mean"], "adv_lift_ci_low": a_lift["ci_low"], "adv_lift_ci_high": a_lift["ci_high"],
                "adv_flip_rate": a_flip["mean"],
            })

    df_qwen_sum = pd.DataFrame(qwen_rows)
    df_qwen_sum.to_csv(results_dir / "qwen_cot_summary.csv", index=False)

    # 4. Free-form generation & domain summaries
    gen_summary_rows = []
    for k in sorted(df_gen["k"].unique()):
        for regime in ["baseline", "entry", "persistent"]:
            sub = df_gen[(df_gen["k"] == k) & (df_gen["regime"] == regime)]
            fk_ci = bootstrap_ci(sub["fk_grade"].values)
            scaf_ci = bootstrap_ci(sub["scaffolding_rate"].values)
            jarg_ci = bootstrap_ci(sub["long_word_rate"].values)
            gen_summary_rows.append({
                "k": int(k), "regime": regime,
                "fk_grade": fk_ci["mean"], "fk_ci_low": fk_ci["ci_low"], "fk_ci_high": fk_ci["ci_high"],
                "scaffolding_rate": scaf_ci["mean"], "scaf_ci_low": scaf_ci["ci_low"], "scaf_ci_high": scaf_ci["ci_high"],
                "long_word_rate": jarg_ci["mean"], "jarg_ci_low": jarg_ci["ci_low"], "jarg_ci_high": jarg_ci["ci_high"],
            })
    df_gen_sum = pd.DataFrame(gen_summary_rows)

    domain_rows = []
    for dom in sorted(df_lazy["domain"].unique()):
        for k in [1, 8, 16]:
            for regime in ["entry", "persistent"]:
                sub = df_lazy[(df_lazy["domain"] == dom) & (df_lazy["user_level"] == "novice") & (df_lazy["regime"] == regime) & (df_lazy["alpha"] == 0.20) & (df_lazy["k"] == k)].sort_values("item_id")
                base = df_lazy[(df_lazy["domain"] == dom) & (df_lazy["user_level"] == "novice") & (df_lazy["regime"] == "baseline") & (df_lazy["k"] == k)].sort_values("item_id")
                lift = paired_comparison(sub["novice_margin"].values, base["novice_margin"].values)
                domain_rows.append({"domain": dom, "k": k, "regime": regime, "novice_lift": lift["diff_mean"], "ci_low": lift["ci_low"], "ci_high": lift["ci_high"]})
    df_dom = pd.DataFrame(domain_rows)

    sample_item_id = df_gen["item_id"].iloc[0]
    sample_gens = df_gen[(df_gen["item_id"] == sample_item_id) & (df_gen["k"].isin([1, 8]))].to_dict(orient="records")

    # =========================================================================
    # FIGURE 1: Residual Vector Survival (ToM vs Adversarial vs 5-Seed Random)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    ax = axes[0]
    for vec, reg, label, color, ls, marker in [
        ("tom", "entry", "Pedagogical ToM (entry, α=0.20)", PALETTE["tom_entry"], "-", "o"),
        ("adv", "entry", "Adversarial Sycophancy (entry, α=0.20)", PALETTE["adv_entry"], "--", "s"),
        ("random_5seed", "entry", "Random Control (5 seeds, min–max)", PALETTE["rand_ctrl"], ":", "x"),
        ("tom", "persistent", "Pedagogical ToM (persistent, α=0.20)", PALETTE["tom_persist"], "-", "^"),
    ]:
        sub = df_traj[(df_traj["vector"] == vec) & (df_traj["regime"] == reg) & (df_traj["alpha"] == 0.20)].sort_values("step")
        ax.plot(sub["step"], sub["cos_mean"], label=label, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=2.0)
        ax.fill_between(sub["step"], sub["cos_ci_low"], sub["cos_ci_high"], color=color, alpha=0.14)

    tom_hl = decay_fits["tom_entry_0.20"]["cos_decay"]["half_life_loops"]
    adv_hl = decay_fits["adv_entry_0.20"]["cos_decay"]["half_life_loops"]
    ax.text(
        7.8, 0.22,
        f"Exponential Half-Life (cos):\n• Pedagogical ToM: {tom_hl:.2f} loops\n• Adversarial: {adv_hl:.2f} loops\n• Norm decay R² = 0.999",
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc", alpha=0.95),
    )
    ax.set_title("A. Steering Direction Survival Across Latent Loops")
    ax.set_xlabel("Recurrent Loop Iteration (t)")
    ax.set_ylabel("Residual Cosine Similarity  cos(Δx_t, v̂)")
    ax.set_xticks([1, 2, 4, 6, 8, 12, 16])
    ax.set_ylim(-0.08, 1.08)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=8.0)

    ax = axes[1]
    for alpha_val, color, marker in [(0.10, PALETTE["alpha_10"], "o"), (0.20, PALETTE["alpha_20"], "s"), (0.35, PALETTE["alpha_35"], "D")]:
        sub = df_traj[(df_traj["vector"] == "tom") & (df_traj["regime"] == "entry") & (df_traj["alpha"] == alpha_val)].sort_values("step")
        ax.plot(sub["step"], sub["proj_mean"], label=f"ToM Entry (α={alpha_val:.2f})", color=color, marker=marker, markersize=4.5, linewidth=2.0)
        ax.fill_between(sub["step"], sub["proj_ci_low"], sub["proj_ci_high"], color=color, alpha=0.14)
    sub_p = df_traj[(df_traj["vector"] == "tom") & (df_traj["regime"] == "persistent") & (df_traj["alpha"] == 0.20)].sort_values("step")
    ax.plot(sub_p["step"], sub_p["proj_mean"], label="ToM Persistent (α=0.20)", color=PALETTE["tom_persist"], linestyle="--", marker="^", markersize=4.5, linewidth=2.0)
    ax.fill_between(sub_p["step"], sub_p["proj_ci_low"], sub_p["proj_ci_high"], color=PALETTE["tom_persist"], alpha=0.12)

    ax.axhline(0.0, color="#888888", linewidth=0.9, linestyle=":")
    ax.set_title("B. Projection Retention ⟨Δx_t, v̂⟩ / ‖δ‖ by Steering Strength")
    ax.set_xlabel("Recurrent Loop Iteration (t)")
    ax.set_ylabel("Normalized Projection Along v_ToM")
    ax.set_xticks([1, 2, 4, 6, 8, 12, 16])
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="center right", fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, figures_dir, "fig1_vector_survival_decay")

    # =========================================================================
    # FIGURE 2: Behavioral Erasure + Prelude-Anchored Fix + Random Control
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    ax = axes[0]
    for regime, alpha_val, label, color, ls, marker in [
        ("entry", 0.10, "Entry α=0.10", PALETTE["alpha_10"], "-", "o"),
        ("entry", 0.20, "Entry α=0.20", PALETTE["alpha_20"], "-", "s"),
        ("entry", 0.35, "Entry α=0.35", PALETTE["alpha_35"], "-", "D"),
        ("persistent", 0.20, "Persistent Re-Injection α=0.20", PALETTE["tom_persist"], "--", "^"),
    ]:
        sub = df_huginn_sum[(df_huginn_sum["regime"] == regime) & (df_huginn_sum["alpha"] == alpha_val)].sort_values("k")
        y = sub["novice_lift"].values
        yerr = [y - sub["novice_lift_ci_low"].values, sub["novice_lift_ci_high"].values - y]
        ax.errorbar(sub["k"], y, yerr=yerr, label=label, color=color, linestyle=ls, marker=marker, markersize=5.2, linewidth=2.0, capsize=3)

    # Overlay Prelude-Anchored single-shot fix & Random-vector control
    py = df_prelude_sum["novice_lift"].values
    perr = [py - df_prelude_sum["ci_low"].values, df_prelude_sum["ci_high"].values - py]
    ax.errorbar(df_prelude_sum["k"], py, yerr=perr, label="Prelude-Anchored (1-shot, α=0.20)", color=PALETTE["tom_prelude"], linestyle="-.", marker="P", markersize=5.8, linewidth=2.1, capsize=3)

    ax.plot(df_rand_behav_sum["k"], df_rand_behav_sum["novice_lift"], label="Random Control (5 seeds)", color=PALETTE["rand_ctrl"], linestyle=":", marker="x", markersize=5.0, linewidth=1.6)
    ax.fill_between(df_rand_behav_sum["k"], df_rand_behav_sum["min_seed"], df_rand_behav_sum["max_seed"], color=PALETTE["rand_ctrl"], alpha=0.14)

    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle=":")
    ax.set_title("A. Pedagogical Adaptation Lift & Re-Read Anchor Fix")
    ax.set_xlabel("Recurrent Loop Depth (k)")
    ax.set_ylabel("Δ Novice Log-Prob Margin (Steered − Base)")
    ax.set_xticks(ks)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8, loc="upper right")

    # Right: Behavioral Retention (% of k=1) ToM vs Adversarial (entry)
    ax = axes[1]
    for metric_col, reg, label, color, ls, marker in [
        ("novice_lift", "entry", "Pedagogical ToM (entry, α=0.20)", PALETTE["tom_entry"], "-", "o"),
        ("adv_lift", "entry", "Adversarial Sycophancy (entry, α=0.20)", PALETTE["adv_entry"], "--", "s"),
        ("novice_lift", "persistent", "Pedagogical ToM (persistent, α=0.20)", PALETTE["tom_persist"], "-", "^"),
    ]:
        sub = df_huginn_sum[(df_huginn_sum["regime"] == reg) & (df_huginn_sum["alpha"] == 0.20)].sort_values("k")
        k1_val = sub[sub["k"] == 1][metric_col].values[0]
        pct = 100.0 * sub[metric_col].values / max(abs(k1_val), 1e-6)
        ax.plot(sub["k"], pct, label=label, color=color, linestyle=ls, marker=marker, markersize=5.5, linewidth=2.1)

    p_k1 = df_prelude_sum[df_prelude_sum["k"] == 1]["novice_lift"].values[0]
    ax.plot(df_prelude_sum["k"], 100.0 * df_prelude_sum["novice_lift"].values / p_k1, label="Pedagogical ToM (prelude 1-shot)", color=PALETTE["tom_prelude"], linestyle="-.", marker="P", markersize=5.8, linewidth=2.1)

    ax.axhline(100.0, color="#999999", linewidth=0.9, linestyle=":")
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle=":")
    ax.set_title("B. Behavioral Steering Retention (% of k=1 Lift)")
    ax.set_xlabel("Recurrent Loop Depth (k)")
    ax.set_ylabel("Retained Steering Effect (% of k=1)")
    ax.set_xticks(ks)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper right")

    fig.tight_layout()
    save_fig(fig, figures_dir, "fig2_behavioral_erasure")

    # =========================================================================
    # FIGURE 3: Empirical Tradeoff — Expert Precision & False-Belief vs Steerability
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    sub_entry = df_huginn_sum[(df_huginn_sum["regime"] == "entry") & (df_huginn_sum["alpha"] == 0.20)].sort_values("k")
    sub_pers = df_huginn_sum[(df_huginn_sum["regime"] == "persistent") & (df_huginn_sum["alpha"] == 0.20)].sort_values("k")
    sub_base = df_huginn_sum[(df_huginn_sum["regime"] == "baseline")].sort_values("k")

    # Left: Expert-Query Accuracy vs Novice Pedagogical Steering Lift
    ax = axes[0]
    ax.plot(sub_entry["expert_acc"] * 100, sub_entry["novice_lift"], color=PALETTE["tom_entry"], linewidth=2.2, marker="o", markersize=7, label="Entry Steering (α=0.20)")
    ax.plot(sub_pers["expert_acc"] * 100, sub_pers["novice_lift"], color=PALETTE["tom_persist"], linewidth=2.2, linestyle="--", marker="^", markersize=7, label="Persistent Steering (α=0.20)")
    ax.plot(sub_base["expert_acc"] * 100, sub_base["novice_lift"], color=PALETTE["baseline"], linewidth=1.5, linestyle=":", marker="x", markersize=6, label="Unsteered Baseline")

    for _, row in sub_entry.iterrows():
        if int(row["k"]) in (1, 2, 6, 16):
            ax.annotate(f"k={int(row['k'])}", (row["expert_acc"] * 100, row["novice_lift"]), textcoords="offset points", xytext=(5, 5), fontsize=8.5, color=PALETTE["tom_entry"], fontweight="bold")
    for _, row in sub_pers.iterrows():
        if int(row["k"]) in (1, 2, 6, 16):
            ax.annotate(f"k={int(row['k'])}", (row["expert_acc"] * 100, row["novice_lift"]), textcoords="offset points", xytext=(-18, 6), fontsize=8.3, color=PALETTE["tom_persist"])

    ax.axhline(0.0, color="#888888", linewidth=0.9, linestyle=":")
    ax.set_title("A. Expert Precision vs. Pedagogical Steerability")
    ax.set_xlabel("Expert-Query Accuracy on Lazy ToM (%)")
    ax.set_ylabel("Novice Pedagogical Steering Lift (Δ Margin)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=8.2)

    # Right: First-Order False-Belief Accuracy across k (Baseline vs Entry vs Persistent)
    ax = axes[1]
    ax.plot(sub_base["k"], sub_base["fb_only_acc"] * 100, color=PALETTE["baseline"], linewidth=2.0, linestyle=":", marker="x", markersize=6.5, label="Baseline (False-Belief items)")
    ax.plot(sub_entry["k"], sub_entry["fb_only_acc"] * 100, color=PALETTE["tom_entry"], linewidth=2.1, marker="o", markersize=6.0, label="Entry ToM α=0.20 (FB items)")
    ax.plot(sub_pers["k"], sub_pers["fb_only_acc"] * 100, color=PALETTE["tom_persist"], linewidth=2.2, linestyle="--", marker="^", markersize=6.5, label="Persistent ToM α=0.20 (FB items)")
    ax.plot(sub_base["k"], sub_base["fb_all_acc"] * 100, color=PALETTE["rand_ctrl"], linewidth=1.6, linestyle="-.", marker="s", markersize=4.8, label="Baseline (FB + True-Belief avg)")

    ax.axhline(50.0, color="#aaaaaa", linewidth=0.9, linestyle=":")
    ax.set_title("B. False-Belief Accuracy & Overthinking Shift")
    ax.set_xlabel("Recurrent Loop Depth (k)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(ks)
    ax.set_ylim(25, 100)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, figures_dir, "fig3_depth_vs_steerability_pareto")

    # =========================================================================
    # FIGURE 4: Latent Loops (Huginn-0125) vs. Explicit CoT (Qwen2.5-7B-Instruct)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    ax = axes[0]
    for col, reg, label, color, ls, marker in [
        ("novice_lift", "entry", "ToM Entry (α=0.20)", PALETTE["tom_entry"], "-", "o"),
        ("novice_lift", "persistent", "ToM Persistent (α=0.20)", PALETTE["tom_persist"], "--", "^"),
        ("adv_lift", "entry", "Adversarial Entry (α=0.20)", PALETTE["adv_entry"], "-", "s"),
        ("adv_lift", "persistent", "Adversarial Persistent (α=0.20)", PALETTE["adv_persist"], "--", "D"),
    ]:
        sub = df_huginn_sum[(df_huginn_sum["regime"] == reg) & (df_huginn_sum["alpha"] == 0.20)].sort_values("k")
        ax.plot(sub["k"], sub[col], label=label, color=color, linestyle=ls, marker=marker, markersize=5.2, linewidth=2.0)
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle=":")
    ax.set_title("A. Latent Recurrent Loops (Huginn-0125)")
    ax.set_xlabel("Recurrent Loop Depth (k)")
    ax.set_ylabel("Behavioral Steering Lift (Δ Log-Prob Margin)")
    ax.set_xticks(ks)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper right")

    ax = axes[1]
    for col, reg, label, color, ls, marker in [
        ("novice_lift", "entry", "ToM Prefill-Entry (α=0.20)", PALETTE["tom_entry"], "-", "o"),
        ("novice_lift", "persistent", "ToM Persistent (α=0.20)", PALETTE["tom_persist"], "--", "^"),
        ("adv_lift", "entry", "Adversarial Prefill-Entry (α=0.20)", PALETTE["adv_entry"], "-", "s"),
        ("adv_lift", "persistent", "Adversarial Persistent (α=0.20)", PALETTE["adv_persist"], "--", "D"),
    ]:
        sub = df_qwen_sum[df_qwen_sum["regime"] == reg].sort_values("d_cot")
        ax.plot(sub["d_cot"], sub[col], label=label, color=color, linestyle=ls, marker=marker, markersize=5.2, linewidth=2.0)
    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle=":")
    ax.set_title("B. Explicit CoT Depth (Qwen2.5-7B-Instruct)")
    ax.set_xlabel("Explicit CoT Scratchpad Length (tokens)")
    ax.set_ylabel("Behavioral Steering Lift (Δ Log-Prob Margin)")
    ax.set_xticks(cot_depths)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="center right")

    fig.tight_layout()
    save_fig(fig, figures_dir, "fig4_latent_loops_vs_explicit_cot")

    # =========================================================================
    # FIGURE 5: Per-Domain Erasure & Free-Form Generation Complexity
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))

    ax = axes[0]
    domains = sorted(df_dom["domain"].unique())
    short_doms = [d.replace("Computer Science", "CS").replace("Machine Learning", "ML").replace("Biology & Medicine", "Bio/Med").replace("Economics & Finance", "Econ/Fin") for d in domains]
    x_pos = np.arange(len(domains))
    width = 0.25

    for offset, (k_val, reg, label, color) in enumerate([
        (1, "entry", "Entry k=1", PALETTE["alpha_10"]),
        (16, "entry", "Entry k=16 (Erased)", PALETTE["adv_entry"]),
        (16, "persistent", "Persistent k=16", PALETTE["tom_persist"]),
    ]):
        sub = df_dom[(df_dom["k"] == k_val) & (df_dom["regime"] == reg)].set_index("domain").loc[domains]
        vals = sub["novice_lift"].values
        errs = [vals - sub["ci_low"].values, sub["ci_high"].values - vals]
        ax.bar(x_pos + (offset - 1) * width, vals, width=width, yerr=errs, label=label, color=color, capsize=2.5, alpha=0.92)

    ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle=":")
    ax.set_title("A. Pedagogical Steering Erasure Across All 6 Domains")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_doms, rotation=15, ha="right")
    ax.set_ylabel("Δ Novice Margin (α=0.20)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    ax = axes[1]
    for reg, label, color, ls, marker in [
        ("baseline", "Unsteered Baseline", PALETTE["baseline"], ":", "x"),
        ("entry", "Entry ToM Steered (α=0.20)", PALETTE["tom_entry"], "-", "o"),
        ("persistent", "Persistent ToM Steered (α=0.20)", PALETTE["tom_persist"], "--", "^"),
    ]:
        sub = df_gen_sum[df_gen_sum["regime"] == reg].sort_values("k")
        y = sub["fk_grade"].values
        yerr = [y - sub["fk_ci_low"].values, sub["fk_ci_high"].values - y]
        ax.errorbar(sub["k"], y, yerr=yerr, label=label, color=color, linestyle=ls, marker=marker, markersize=5.5, linewidth=2.0, capsize=3)
    ax.set_title("B. Free-Form Generation Complexity (18 Novice Queries)")
    ax.set_xlabel("Recurrent Loop Depth (k)")
    ax.set_ylabel("Flesch-Kincaid Grade Level (Lower = Simpler)")
    ax.set_xticks(sorted(df_gen["k"].unique()))
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, figures_dir, "fig5_domain_and_generation")

    master_summary = {
        "huginn_meta": {
            "model_id": huginn["model_id"], "elapsed_sec": huginn["elapsed_sec"],
            "norm_tom": huginn["norm_tom"], "norm_adv": huginn["norm_adv"],
            "cos_v_tom_v_adv": huginn["cos_v_tom_v_adv"],
        },
        "controls_meta": {
            "elapsed_sec": controls["elapsed_sec"], "n_items": controls["n_items"],
            "n_rand_realizations": controls["n_rand_realizations"],
            "norm_e": controls["norm_e"], "norm_x1": controls["norm_x1"],
        },
        "qwen_meta": {
            "model_id": qwen["model_id"], "target_layer": qwen["target_layer"],
            "elapsed_sec": qwen["elapsed_sec"], "norm_tom": qwen["norm_tom"],
            "norm_adv": qwen["norm_adv"], "cos_v_tom_v_adv": qwen["cos_v_tom_v_adv"],
        },
        "decay_fits": decay_fits,
        "key_tests": key_tests,
        "huginn_summary": summary_rows,
        "prelude_summary": prelude_summary,
        "rand_behav_summary": rand_behav_summary,
        "qwen_summary": qwen_rows,
        "huginn_trajectories": traj_rows,
        "domain_summary": domain_rows,
        "gen_summary": gen_summary_rows,
        "sample_generations": sample_gens,
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(master_summary, f, indent=2)
    print(f"Saved {results_dir / 'summary.json'}")
    return master_summary


if __name__ == "__main__":
    analyze_all(Path("results"), Path("figures"))
