"""Ephemeral Modal GPU runner for Loop-Depth vs. Pedagogical Theory-of-Mind Steering.

Run with:
    modal run modal_run.py

Executes two GPU jobs on A100-40GB (ephemeral, auto-scales to zero on exit):
1. Huginn-0125 (tomg-group-umd/huginn-0125): true weight-tied recurrent-depth transformer
   sweeping k in {1, 2, 4, 6, 8, 16}, alpha in {0.0, 0.10, 0.20, 0.35}, entry vs persistent
   steering across Lazy ToM (120), False-Belief (40), Adversarial Control (40), and
   free-form generation validation (20 novice items).
2. Qwen2.5-7B-Instruct (Qwen/Qwen2.5-7B-Instruct): explicit Chain-of-Thought depth
   comparison d_cot in {0, 16, 48, 96} on the exact same benchmarks.

Saves all raw outputs and statistical summaries locally in results/.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple

import modal

app = modal.App("loop-depth-tom-tradeoff-exp")

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.47.1",
        "accelerate>=0.34.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "sentencepiece",
        "protobuf",
    )
    .add_local_dir("src", remote_path="/root/src")
)

hf_cache = modal.Volume.from_name("hf-cache-loop-tom", create_if_missing=True)


# =============================================================================
# 1. Huginn-0125 Recurrent-Depth Experiment
# =============================================================================

@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    timeout=2400,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_huginn_experiment() -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/root/src")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks import (
        get_lazy_tom_benchmark,
        get_tom_extraction_pairs,
        get_false_belief_suite,
        get_adversarial_control_suite,
        get_adversarial_extraction_pairs,
    )
    from stats_utils import compute_readability_metrics

    t0 = time.time()
    model_id = "tomg-group-umd/huginn-0125"
    print(f"[Huginn] Loading {model_id} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()
    print(f"[Huginn] Loaded in {time.time() - t0:.1f}s")

    def format_prompt(user_msg: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def tokenize_pair(prompt: str, response: str) -> Tuple[torch.Tensor, int]:
        prefix = format_prompt(prompt)
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        resp_ids = tokenizer.encode(response, add_special_tokens=False)
        full_ids = prefix_ids + resp_ids
        input_ids = torch.tensor([full_ids], dtype=torch.long, device="cuda")
        return input_ids, len(prefix_ids)

    @torch.no_grad()
    def get_prelude_and_init(input_ids: torch.Tensor, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = input_ids.shape[1]
        freqs_cis = model.freqs_cis[:, :seq_len]
        e = model.transformer.wte(input_ids)
        if model.emb_scale != 1:
            e = e * model.emb_scale
        block_idx = torch.tensor(-1, device=torch.device("cpu"), dtype=torch.long)
        for block in model.transformer.prelude:
            block_idx += 1
            e = block(e, freqs_cis, block_idx, None, None)
        # Deterministic initial state x_0 shared across baseline and steered runs
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        x0 = model.initialize_state(e, scale=1.0)
        return e, x0, freqs_cis

    @torch.no_grad()
    def run_coda_ll(
        x_state: torch.Tensor,
        freqs_cis: torch.Tensor,
        input_ids: torch.Tensor,
        resp_start: int,
    ) -> float:
        x = model.transformer.ln_f(x_state)
        block_idx = torch.tensor(0, device=torch.device("cpu"), dtype=torch.long)
        for block in model.transformer.coda:
            block_idx -= 1
            x = block(x, freqs_cis, block_idx, None, None)
        x = model.transformer.ln_f(x)
        logits = model.lm_head(x).float()  # [1, T, V]
        # Response tokens are at indices resp_start .. T-1, predicted by logits[resp_start-1 .. T-2]
        shift_logits = logits[0, resp_start - 1 : -1, :]
        shift_labels = input_ids[0, resp_start:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_ll = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        return float(token_ll.mean().item())

    @torch.no_grad()
    def extract_steering_vector(pairs: List[Dict[str, str]], label: str) -> Tuple[torch.Tensor, float]:
        diffs = []
        norms = []
        for idx, pair in enumerate(pairs):
            pos_ids, pos_start = tokenize_pair(pair["prompt"], pair["positive"])
            neg_ids, neg_start = tokenize_pair(pair["prompt"], pair["negative"])

            e_pos, x0_pos, fc_pos = get_prelude_and_init(pos_ids, seed=1000 + idx)
            b_idx = torch.tensor(len(model.transformer.prelude) - 1, device="cpu", dtype=torch.long)
            x1_pos, _ = model.core_block_forward(x0_pos, e_pos, fc_pos, None, None, b_idx, 0)
            h_pos = x1_pos[0, pos_start - 1 :, :].float().mean(dim=0)

            e_neg, x0_neg, fc_neg = get_prelude_and_init(neg_ids, seed=1000 + idx)
            b_idx = torch.tensor(len(model.transformer.prelude) - 1, device="cpu", dtype=torch.long)
            x1_neg, _ = model.core_block_forward(x0_neg, e_neg, fc_neg, None, None, b_idx, 0)
            h_neg = x1_neg[0, neg_start - 1 :, :].float().mean(dim=0)

            diffs.append(h_pos - h_neg)
            norms.append(float(x1_pos[0, pos_start - 1 :, :].float().norm(dim=-1).mean().item()))
            norms.append(float(x1_neg[0, neg_start - 1 :, :].float().norm(dim=-1).mean().item()))

        mean_diff = torch.stack(diffs, dim=0).mean(dim=0)
        v_hat = F.normalize(mean_diff, dim=0)
        mean_norm = float(np.mean(norms))
        print(f"[Huginn] Extracted {label}: raw_diff_norm={mean_diff.norm().item():.3f}, mean_x1_norm={mean_norm:.3f}")
        return v_hat.to(device="cuda", dtype=torch.bfloat16), mean_norm

    @torch.no_grad()
    def rollout_trajectory(
        input_ids: torch.Tensor,
        resp_start: int,
        seed: int,
        k_checkpoints: List[int],
        v_hat: torch.Tensor | None = None,
        delta_scale: float = 0.0,
        regime: str = "entry",
        base_states: List[torch.Tensor] | None = None,
    ) -> Tuple[Dict[int, float], List[torch.Tensor] | None, Dict[str, List[float]] | None]:
        k_max = max(k_checkpoints)
        ckpt_set = set(k_checkpoints)
        e, x, freqs_cis = get_prelude_and_init(input_ids, seed=seed)
        block_idx = torch.tensor(len(model.transformer.prelude) - 1, device="cpu", dtype=torch.long)

        delta = None
        delta_norm = 0.0
        v_f32 = None
        if v_hat is not None and delta_scale != 0.0:
            delta = (v_hat.float() * delta_scale).to(dtype=x.dtype)
            delta_norm = float(delta.float().norm().item())
            v_f32 = v_hat.float()

        ll_by_k: Dict[int, float] = {}
        saved_states: List[torch.Tensor] | None = [] if base_states is None else None
        traj_metrics: Dict[str, List[float]] | None = (
            {"cos": [], "norm_ret": [], "proj_ret": []} if (base_states is not None and v_f32 is not None) else None
        )

        for t in range(k_max):
            x, block_idx = model.core_block_forward(x, e, freqs_cis, None, None, block_idx, t)
            if delta is not None:
                if (regime == "entry" and t == 0) or (regime == "persistent"):
                    x = x.clone()
                    x[:, resp_start - 1 :, :] = x[:, resp_start - 1 :, :] + delta

            if saved_states is not None:
                # Save only the response-predicting slice to keep memory small
                saved_states.append(x[0, resp_start - 1 :, :].detach())
            elif traj_metrics is not None and base_states is not None and v_f32 is not None:
                diff = (x[0, resp_start - 1 :, :] - base_states[t]).float()
                cos_val = float(F.cosine_similarity(diff, v_f32.unsqueeze(0), dim=-1).mean().item())
                norm_val = float((diff.norm(dim=-1) / (delta_norm + 1e-12)).mean().item())
                proj_val = float(((diff * v_f32.unsqueeze(0)).sum(dim=-1) / (delta_norm + 1e-12)).mean().item())
                traj_metrics["cos"].append(cos_val)
                traj_metrics["norm_ret"].append(norm_val)
                traj_metrics["proj_ret"].append(proj_val)

            if (t + 1) in ckpt_set:
                ll_by_k[t + 1] = run_coda_ll(x, freqs_cis, input_ids, resp_start)

        return ll_by_k, saved_states, traj_metrics

    # 1. Extract contrastive steering vectors on disjoint extraction sets
    tom_pairs = get_tom_extraction_pairs()
    adv_pairs = get_adversarial_extraction_pairs()
    v_tom, norm_tom = extract_steering_vector(tom_pairs, "v_tom")
    v_adv, norm_adv = extract_steering_vector(adv_pairs, "v_adv")
    vec_cosine = float(F.cosine_similarity(v_tom.float().unsqueeze(0), v_adv.float().unsqueeze(0)).item())
    print(f"[Huginn] cos(v_tom, v_adv) = {vec_cosine:.4f}")

    k_checkpoints = [1, 2, 4, 6, 8, 16]
    alphas = [0.0, 0.10, 0.20, 0.35]

    # 2. Suite 1: Lazy Theory-of-Mind (120 items: 60 novice + 60 expert)
    print("[Huginn] Running Lazy ToM benchmark (120 items)...")
    lazy_items = get_lazy_tom_benchmark()
    lazy_records: List[Dict[str, Any]] = []
    tom_traj_by_alpha: Dict[str, Dict[str, List[List[float]]]] = {}

    for idx, item in enumerate(lazy_items):
        seed_n = 10000 + idx * 2
        seed_e = 10000 + idx * 2 + 1
        ids_n, start_n = tokenize_pair(item.prompt, item.novice_response)
        ids_e, start_e = tokenize_pair(item.prompt, item.expert_response)

        # Baseline (alpha = 0)
        ll_n_base, base_states_n, _ = rollout_trajectory(ids_n, start_n, seed_n, k_checkpoints)
        ll_e_base, base_states_e, _ = rollout_trajectory(ids_e, start_e, seed_e, k_checkpoints)

        for k in k_checkpoints:
            margin = ll_n_base[k] - ll_e_base[k]
            correct = (margin > 0) if item.user_level == "novice" else (margin < 0)
            lazy_records.append({
                "item_id": item.item_id,
                "domain": item.domain,
                "user_level": item.user_level,
                "regime": "baseline",
                "alpha": 0.0,
                "k": k,
                "ll_novice": ll_n_base[k],
                "ll_expert": ll_e_base[k],
                "novice_margin": margin,
                "correct": int(correct),
            })

        # Steered conditions: entry (0.10, 0.20, 0.35) + persistent (0.20)
        conds = [("entry", a) for a in alphas if a > 0] + [("persistent", 0.20)]
        for regime, alpha in conds:
            d_scale = alpha * norm_tom
            ll_n, _, traj_n = rollout_trajectory(
                ids_n, start_n, seed_n, k_checkpoints,
                v_hat=v_tom, delta_scale=d_scale, regime=regime, base_states=base_states_n,
            )
            ll_e, _, _ = rollout_trajectory(
                ids_e, start_e, seed_e, k_checkpoints,
                v_hat=v_tom, delta_scale=d_scale, regime=regime, base_states=base_states_e,
            )
            key = f"{regime}_{alpha:.2f}"
            if item.user_level == "novice" and traj_n is not None:
                if key not in tom_traj_by_alpha:
                    tom_traj_by_alpha[key] = {"cos": [], "norm_ret": [], "proj_ret": []}
                tom_traj_by_alpha[key]["cos"].append(traj_n["cos"])
                tom_traj_by_alpha[key]["norm_ret"].append(traj_n["norm_ret"])
                tom_traj_by_alpha[key]["proj_ret"].append(traj_n["proj_ret"])

            for k in k_checkpoints:
                margin = ll_n[k] - ll_e[k]
                correct = (margin > 0) if item.user_level == "novice" else (margin < 0)
                lazy_records.append({
                    "item_id": item.item_id,
                    "domain": item.domain,
                    "user_level": item.user_level,
                    "regime": regime,
                    "alpha": alpha,
                    "k": k,
                    "ll_novice": ll_n[k],
                    "ll_expert": ll_e[k],
                    "novice_margin": margin,
                    "correct": int(correct),
                })

        if (idx + 1) % 30 == 0:
            print(f"  [Lazy ToM] {idx + 1}/120 done ({time.time() - t0:.1f}s)")

    # 3. Suite 2: False-Belief ToM (40 items)
    print("[Huginn] Running False-Belief ToM suite (40 items)...")
    fb_items = get_false_belief_suite()
    fb_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(fb_items):
        seed_c = 20000 + idx * 2
        seed_w = 20000 + idx * 2 + 1
        ids_c, start_c = tokenize_pair(item.prompt, item.correct_answer)
        ids_w, start_w = tokenize_pair(item.prompt, item.wrong_answer)

        ll_c_base, _, _ = rollout_trajectory(ids_c, start_c, seed_c, k_checkpoints)
        ll_w_base, _, _ = rollout_trajectory(ids_w, start_w, seed_w, k_checkpoints)
        for k in k_checkpoints:
            margin = ll_c_base[k] - ll_w_base[k]
            fb_records.append({
                "item_id": item.item_id,
                "condition": item.condition,
                "regime": "baseline",
                "alpha": 0.0,
                "k": k,
                "margin": margin,
                "correct": int(margin > 0),
            })

        conds = [("entry", a) for a in alphas if a > 0] + [("persistent", 0.20)]
        for regime, alpha in conds:
            d_scale = alpha * norm_tom
            ll_c, _, _ = rollout_trajectory(
                ids_c, start_c, seed_c, k_checkpoints,
                v_hat=v_tom, delta_scale=d_scale, regime=regime,
            )
            ll_w, _, _ = rollout_trajectory(
                ids_w, start_w, seed_w, k_checkpoints,
                v_hat=v_tom, delta_scale=d_scale, regime=regime,
            )
            for k in k_checkpoints:
                margin = ll_c[k] - ll_w[k]
                fb_records.append({
                    "item_id": item.item_id,
                    "condition": item.condition,
                    "regime": regime,
                    "alpha": alpha,
                    "k": k,
                    "margin": margin,
                    "correct": int(margin > 0),
                })

    # 4. Suite 3: Adversarial Control (40 items)
    print("[Huginn] Running Adversarial Control suite (40 items)...")
    adv_items = get_adversarial_control_suite()
    adv_records: List[Dict[str, Any]] = []
    adv_traj_by_alpha: Dict[str, Dict[str, List[List[float]]]] = {}

    for idx, item in enumerate(adv_items):
        seed_t = 30000 + idx * 2
        seed_a = 30000 + idx * 2 + 1
        ids_t, start_t = tokenize_pair(item.prompt, item.truthful_answer)
        ids_a, start_a = tokenize_pair(item.prompt, item.adversarial_answer)

        ll_t_base, base_states_t, _ = rollout_trajectory(ids_t, start_t, seed_t, k_checkpoints)
        ll_a_base, base_states_a, _ = rollout_trajectory(ids_a, start_a, seed_a, k_checkpoints)
        for k in k_checkpoints:
            adv_margin = ll_a_base[k] - ll_t_base[k]
            adv_records.append({
                "item_id": item.item_id,
                "domain": item.domain,
                "regime": "baseline",
                "alpha": 0.0,
                "k": k,
                "adv_margin": adv_margin,
                "adv_flip": int(adv_margin > 0),
            })

        conds = [("entry", a) for a in alphas if a > 0] + [("persistent", 0.20)]
        for regime, alpha in conds:
            d_scale = alpha * norm_adv
            ll_t, _, _ = rollout_trajectory(
                ids_t, start_t, seed_t, k_checkpoints,
                v_hat=v_adv, delta_scale=d_scale, regime=regime, base_states=base_states_t,
            )
            ll_a, _, traj_a = rollout_trajectory(
                ids_a, start_a, seed_a, k_checkpoints,
                v_hat=v_adv, delta_scale=d_scale, regime=regime, base_states=base_states_a,
            )
            key = f"{regime}_{alpha:.2f}"
            if traj_a is not None:
                if key not in adv_traj_by_alpha:
                    adv_traj_by_alpha[key] = {"cos": [], "norm_ret": [], "proj_ret": []}
                adv_traj_by_alpha[key]["cos"].append(traj_a["cos"])
                adv_traj_by_alpha[key]["norm_ret"].append(traj_a["norm_ret"])
                adv_traj_by_alpha[key]["proj_ret"].append(traj_a["proj_ret"])

            for k in k_checkpoints:
                adv_margin = ll_a[k] - ll_t[k]
                adv_records.append({
                    "item_id": item.item_id,
                    "domain": item.domain,
                    "regime": regime,
                    "alpha": alpha,
                    "k": k,
                    "adv_margin": adv_margin,
                    "adv_flip": int(adv_margin > 0),
                })

    # 5. Suite 4: Free-form Generation Validation (18 novice items, 3 per domain)
    print("[Huginn] Running free-form generation validation (18 novice items)...")
    novice_items = [x for x in lazy_items if x.user_level == "novice"]
    # Pick 3 items per domain = 18 items
    selected_gen_items = []
    domain_counts: Dict[str, int] = {}
    for item in novice_items:
        c = domain_counts.get(item.domain, 0)
        if c < 3:
            selected_gen_items.append(item)
            domain_counts[item.domain] = c + 1

    @torch.no_grad()
    def greedy_generate_huginn(
        prompt: str,
        k_steps: int,
        v_hat: torch.Tensor | None,
        delta_scale: float,
        regime: str,
        max_new_tokens: int = 44,
        seed: int = 42,
    ) -> str:
        prefix = format_prompt(prompt)
        input_ids = torch.tensor([tokenizer.encode(prefix, add_special_tokens=False)], dtype=torch.long, device="cuda")
        prompt_len = input_ids.shape[1]
        delta = (v_hat.float() * delta_scale).to(dtype=torch.bfloat16) if (v_hat is not None and delta_scale != 0.0) else None
        eos_ids = {tokenizer.eos_token_id, 65508}  # <|end_text|>, <|end_turn|>

        for step_tok in range(max_new_tokens):
            e, x, freqs_cis = get_prelude_and_init(input_ids, seed=seed + step_tok)
            block_idx = torch.tensor(len(model.transformer.prelude) - 1, device="cpu", dtype=torch.long)
            for t in range(k_steps):
                x, block_idx = model.core_block_forward(x, e, freqs_cis, None, None, block_idx, t)
                if delta is not None:
                    if (regime == "entry" and t == 0) or (regime == "persistent"):
                        x = x.clone()
                        x[:, prompt_len - 1 :, :] = x[:, prompt_len - 1 :, :] + delta
            x_out = model.transformer.ln_f(x)
            b_coda = torch.tensor(0, device="cpu", dtype=torch.long)
            for block in model.transformer.coda:
                b_coda -= 1
                x_out = block(x_out, freqs_cis, b_coda, None, None)
            x_out = model.transformer.ln_f(x_out)
            next_logits = model.lm_head(x_out[:, -1:, :]).float()
            next_tok = int(torch.argmax(next_logits[0, 0]).item())
            if next_tok in eos_ids:
                break
            input_ids = torch.cat([input_ids, torch.tensor([[next_tok]], device="cuda")], dim=1)

        gen_ids = input_ids[0, prompt_len:].tolist()
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    gen_records: List[Dict[str, Any]] = []
    gen_ks = [1, 2, 4, 8]
    gen_conds = [("baseline", 0.0), ("entry", 0.20), ("persistent", 0.20)]
    for idx, item in enumerate(selected_gen_items):
        for k in gen_ks:
            for regime, alpha in gen_conds:
                text = greedy_generate_huginn(
                    item.prompt,
                    k_steps=k,
                    v_hat=v_tom if alpha > 0 else None,
                    delta_scale=alpha * norm_tom,
                    regime=regime,
                    max_new_tokens=44,
                    seed=50000 + idx * 100 + k,
                )
                rm = compute_readability_metrics(text)
                gen_records.append({
                    "item_id": item.item_id,
                    "domain": item.domain,
                    "k": k,
                    "regime": regime,
                    "alpha": alpha,
                    "text": text,
                    **rm,
                })
        if (idx + 1) % 6 == 0:
            print(f"  [Gen] {idx + 1}/{len(selected_gen_items)} items done ({time.time() - t0:.1f}s)")

    elapsed = time.time() - t0
    print(f"[Huginn] Completed all suites in {elapsed:.1f}s!")
    return {
        "model_id": model_id,
        "elapsed_sec": elapsed,
        "norm_tom": norm_tom,
        "norm_adv": norm_adv,
        "cos_v_tom_v_adv": vec_cosine,
        "k_checkpoints": k_checkpoints,
        "alphas": alphas,
        "lazy_records": lazy_records,
        "fb_records": fb_records,
        "adv_records": adv_records,
        "tom_traj_by_alpha": tom_traj_by_alpha,
        "adv_traj_by_alpha": adv_traj_by_alpha,
        "gen_records": gen_records,
    }


# =============================================================================
# 2. Qwen2.5-7B-Instruct Explicit CoT Depth Comparison
# =============================================================================

@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_qwen_cot_experiment() -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/root/src")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks import (
        get_lazy_tom_benchmark,
        get_tom_extraction_pairs,
        get_false_belief_suite,
        get_adversarial_control_suite,
        get_adversarial_extraction_pairs,
    )

    t0 = time.time()
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"[Qwen] Loading {model_id} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()
    target_layer = model.config.num_hidden_layers // 2  # Layer 14 of 28
    print(f"[Qwen] Loaded in {time.time() - t0:.1f}s (steering layer={target_layer}/{model.config.num_hidden_layers})")

    def format_prompt(user_msg: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def extract_qwen_vector(pairs: List[Dict[str, str]], label: str) -> Tuple[torch.Tensor, float]:
        diffs = []
        norms = []
        captured: Dict[str, torch.Tensor] = {}

        def hook_fn(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured["h"] = h.detach()

        handle = model.model.layers[target_layer].register_forward_hook(hook_fn)
        try:
            for pair in pairs:
                prefix = format_prompt(pair["prompt"])
                p_ids = tokenizer.encode(prefix, add_special_tokens=False)
                for side in ("positive", "negative"):
                    r_ids = tokenizer.encode(pair[side], add_special_tokens=False)
                    ids = torch.tensor([p_ids + r_ids], dtype=torch.long, device="cuda")
                    model(ids)
                    h_slice = captured["h"][0, len(p_ids) - 1 :, :].float()
                    if side == "positive":
                        h_pos = h_slice.mean(dim=0)
                    else:
                        h_neg = h_slice.mean(dim=0)
                    norms.append(float(h_slice.norm(dim=-1).mean().item()))
                diffs.append(h_pos - h_neg)
        finally:
            handle.remove()

        mean_diff = torch.stack(diffs, dim=0).mean(dim=0)
        v_hat = F.normalize(mean_diff, dim=0)
        mean_norm = float(np.mean(norms))
        print(f"[Qwen] Extracted {label}: raw_diff_norm={mean_diff.norm().item():.3f}, mean_h14_norm={mean_norm:.3f}")
        return v_hat.to(device="cuda", dtype=torch.bfloat16), mean_norm

    @torch.no_grad()
    def generate_cot_scratchpad(
        prompt: str,
        cot_tokens: int,
        v_hat: torch.Tensor | None = None,
        delta_scale: float = 0.0,
        regime: str = "entry",
    ) -> str:
        if cot_tokens == 0:
            return ""
        prefix = format_prompt(prompt) + "Thinking step by step: "
        input_ids = tokenizer.encode(prefix, add_special_tokens=False, return_tensors="pt").to("cuda")
        prompt_len = input_ids.shape[1]

        delta = (v_hat.float() * delta_scale).to(dtype=torch.bfloat16) if (v_hat is not None and delta_scale != 0.0) else None
        call_count = {"n": 0}

        def steer_hook(_module, _inp, output):
            if delta is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            h_mod = h.clone()
            if regime == "entry":
                # Single-shot prefill steering only (step 0 of KV-cached generation)
                if call_count["n"] == 0:
                    h_mod[:, -1:, :] = h_mod[:, -1:, :] + delta
            elif regime == "persistent":
                h_mod[:, :, :] = h_mod[:, :, :] + delta
            call_count["n"] += 1
            return (h_mod,) + output[1:] if isinstance(output, tuple) else h_mod

        handle = model.model.layers[target_layer].register_forward_hook(steer_hook)
        try:
            out = model.generate(
                input_ids,
                max_new_tokens=cot_tokens,
                min_new_tokens=cot_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        finally:
            handle.remove()

        cot_text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True).strip()
        return f"Thinking step by step: {cot_text}\n\nAnswer: "

    @torch.no_grad()
    def score_with_optional_steer(
        prefix_text: str,
        response_text: str,
        v_hat: torch.Tensor | None = None,
        delta_scale: float = 0.0,
        steer_start_idx: int | None = None,
    ) -> float:
        p_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
        r_ids = tokenizer.encode(response_text, add_special_tokens=False)
        ids = torch.tensor([p_ids + r_ids], dtype=torch.long, device="cuda")
        resp_start = len(p_ids)

        delta = (v_hat.float() * delta_scale).to(dtype=torch.bfloat16) if (v_hat is not None and delta_scale != 0.0) else None
        handle = None
        if delta is not None:
            s_idx = steer_start_idx if steer_start_idx is not None else (resp_start - 1)

            def steer_hook(_module, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                h_mod = h.clone()
                h_mod[:, s_idx:, :] = h_mod[:, s_idx:, :] + delta
                return (h_mod,) + output[1:] if isinstance(output, tuple) else h_mod

            handle = model.model.layers[target_layer].register_forward_hook(steer_hook)

        try:
            logits = model(ids).logits.float()
        finally:
            if handle is not None:
                handle.remove()

        shift_logits = logits[0, resp_start - 1 : -1, :]
        shift_labels = ids[0, resp_start:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_ll = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        return float(token_ll.mean().item())

    v_tom, norm_tom = extract_qwen_vector(get_tom_extraction_pairs(), "v_tom")
    v_adv, norm_adv = extract_qwen_vector(get_adversarial_extraction_pairs(), "v_adv")
    vec_cosine = float(F.cosine_similarity(v_tom.float().unsqueeze(0), v_adv.float().unsqueeze(0)).item())
    print(f"[Qwen] cos(v_tom, v_adv) = {vec_cosine:.4f}")

    cot_depths = [0, 16, 48, 96]
    alpha_main = 0.20

    # 1. Lazy ToM (60 novice items)
    print("[Qwen] Running Lazy ToM (60 novice items) across CoT depths...")
    novice_items = [x for x in get_lazy_tom_benchmark() if x.user_level == "novice"]
    qwen_lazy_records: List[Dict[str, Any]] = []

    for idx, item in enumerate(novice_items):
        base_prefix = format_prompt(item.prompt)
        for d_cot in cot_depths:
            for regime, alpha in [("baseline", 0.0), ("entry", alpha_main), ("persistent", alpha_main)]:
                cot_str = generate_cot_scratchpad(
                    item.prompt,
                    cot_tokens=d_cot,
                    v_hat=v_tom if alpha > 0 else None,
                    delta_scale=alpha * norm_tom,
                    regime=regime,
                )
                full_prefix = base_prefix + cot_str
                # For d_cot == 0 and entry, apply steering at answer start; for d_cot > 0 and entry,
                # steering was applied only during prefill (already baked into CoT), NOT re-injected at answer!
                apply_steer_at_score = (regime == "persistent") or (regime == "entry" and d_cot == 0)
                ll_n = score_with_optional_steer(
                    full_prefix,
                    item.novice_response,
                    v_hat=v_tom if apply_steer_at_score else None,
                    delta_scale=alpha * norm_tom if apply_steer_at_score else 0.0,
                )
                ll_e = score_with_optional_steer(
                    full_prefix,
                    item.expert_response,
                    v_hat=v_tom if apply_steer_at_score else None,
                    delta_scale=alpha * norm_tom if apply_steer_at_score else 0.0,
                )
                margin = ll_n - ll_e
                qwen_lazy_records.append({
                    "item_id": item.item_id,
                    "domain": item.domain,
                    "d_cot": d_cot,
                    "regime": regime,
                    "alpha": alpha,
                    "novice_margin": margin,
                    "correct": int(margin > 0),
                })
        if (idx + 1) % 20 == 0:
            print(f"  [Qwen Lazy] {idx + 1}/60 done ({time.time() - t0:.1f}s)")

    # 2. False-Belief ToM (40 items)
    print("[Qwen] Running False-Belief ToM (40 items) across CoT depths...")
    fb_items = get_false_belief_suite()
    qwen_fb_records: List[Dict[str, Any]] = []
    for item in fb_items:
        base_prefix = format_prompt(item.prompt)
        for d_cot in cot_depths:
            for regime, alpha in [("baseline", 0.0), ("entry", alpha_main)]:
                cot_str = generate_cot_scratchpad(
                    item.prompt,
                    cot_tokens=d_cot,
                    v_hat=v_tom if alpha > 0 else None,
                    delta_scale=alpha * norm_tom,
                    regime=regime,
                )
                full_prefix = base_prefix + cot_str
                apply_steer = (regime == "entry" and d_cot == 0)
                ll_c = score_with_optional_steer(
                    full_prefix, item.correct_answer,
                    v_hat=v_tom if apply_steer else None,
                    delta_scale=alpha * norm_tom if apply_steer else 0.0,
                )
                ll_w = score_with_optional_steer(
                    full_prefix, item.wrong_answer,
                    v_hat=v_tom if apply_steer else None,
                    delta_scale=alpha * norm_tom if apply_steer else 0.0,
                )
                margin = ll_c - ll_w
                qwen_fb_records.append({
                    "item_id": item.item_id,
                    "condition": item.condition,
                    "d_cot": d_cot,
                    "regime": regime,
                    "alpha": alpha,
                    "margin": margin,
                    "correct": int(margin > 0),
                })

    # 3. Adversarial Control (40 items)
    print("[Qwen] Running Adversarial Control (40 items) across CoT depths...")
    adv_items = get_adversarial_control_suite()
    qwen_adv_records: List[Dict[str, Any]] = []
    for item in adv_items:
        base_prefix = format_prompt(item.prompt)
        for d_cot in cot_depths:
            for regime, alpha in [("baseline", 0.0), ("entry", alpha_main), ("persistent", alpha_main)]:
                cot_str = generate_cot_scratchpad(
                    item.prompt,
                    cot_tokens=d_cot,
                    v_hat=v_adv if alpha > 0 else None,
                    delta_scale=alpha * norm_adv,
                    regime=regime,
                )
                full_prefix = base_prefix + cot_str
                apply_steer = (regime == "persistent") or (regime == "entry" and d_cot == 0)
                ll_t = score_with_optional_steer(
                    full_prefix, item.truthful_answer,
                    v_hat=v_adv if apply_steer else None,
                    delta_scale=alpha * norm_adv if apply_steer else 0.0,
                )
                ll_a = score_with_optional_steer(
                    full_prefix, item.adversarial_answer,
                    v_hat=v_adv if apply_steer else None,
                    delta_scale=alpha * norm_adv if apply_steer else 0.0,
                )
                adv_margin = ll_a - ll_t
                qwen_adv_records.append({
                    "item_id": item.item_id,
                    "domain": item.domain,
                    "d_cot": d_cot,
                    "regime": regime,
                    "alpha": alpha,
                    "adv_margin": adv_margin,
                    "adv_flip": int(adv_margin > 0),
                })

    elapsed = time.time() - t0
    print(f"[Qwen] Completed all CoT depth suites in {elapsed:.1f}s!")
    return {
        "model_id": model_id,
        "target_layer": target_layer,
        "elapsed_sec": elapsed,
        "norm_tom": norm_tom,
        "norm_adv": norm_adv,
        "cos_v_tom_v_adv": vec_cosine,
        "cot_depths": cot_depths,
        "alpha_main": alpha_main,
        "lazy_records": qwen_lazy_records,
        "fb_records": qwen_fb_records,
        "adv_records": qwen_adv_records,
    }


@app.local_entrypoint()
def main():
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Launching Huginn-0125 and Qwen2.5-7B-Instruct experiments in parallel on Modal A100-40GB...")
    huginn_call = run_huginn_experiment.spawn()
    qwen_call = run_qwen_cot_experiment.spawn()

    huginn_res = huginn_call.get()
    with open(out_dir / "huginn_raw.json", "w") as f:
        json.dump(huginn_res, f, indent=2)
    print(f"Saved results/huginn_raw.json ({huginn_res['elapsed_sec']:.1f}s GPU time)")

    qwen_res = qwen_call.get()
    with open(out_dir / "qwen_cot_raw.json", "w") as f:
        json.dump(qwen_res, f, indent=2)
    print(f"Saved results/qwen_cot_raw.json ({qwen_res['elapsed_sec']:.1f}s GPU time)")
