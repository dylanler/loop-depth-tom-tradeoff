"""Fast batched Modal GPU runner for Qwen2.5-7B-Instruct explicit CoT depth comparison.

Uses left-padded batched generation (batch_size=20) and exact prefix truncation
for d_cot in {0, 16, 48, 96} tokens (generating 96 tokens once per item/regime),
completing in ~2-3 minutes on A100-40GB.

Run with:
    modal run modal_qwen_fast.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("loop-depth-tom-qwen-cot")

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


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    timeout=1200,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_qwen_cot_fast() -> Dict[str, Any]:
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
    print(f"[Qwen-Fast] Loading {model_id} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.eval()
    target_layer = model.config.num_hidden_layers // 2  # Layer 14 of 28
    print(f"[Qwen-Fast] Loaded in {time.time() - t0:.1f}s (layer={target_layer})")

    def format_prompt(user_msg: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def extract_qwen_vector(pairs: List[Dict[str, str]], label: str) -> Tuple[torch.Tensor, float]:
        diffs, norms = [], []
        captured: Dict[str, torch.Tensor] = {}

        def hook_fn(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured["h"] = h.detach()

        handle = model.model.layers[target_layer].register_forward_hook(hook_fn)
        try:
            for pair in pairs:
                p_ids = tokenizer.encode(format_prompt(pair["prompt"]), add_special_tokens=False)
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

        mean_diff = torch.stack(diffs).mean(0)
        v_hat = F.normalize(mean_diff, dim=0)
        mean_norm = float(np.mean(norms))
        print(f"[Qwen-Fast] Extracted {label}: raw_diff_norm={mean_diff.norm().item():.3f}, mean_h14_norm={mean_norm:.3f}")
        return v_hat.to(device="cuda", dtype=torch.bfloat16), mean_norm

    @torch.no_grad()
    def batch_generate_cot_ids(
        prompts: List[str],
        max_cot_tokens: int,
        v_hat: torch.Tensor | None,
        delta_scale: float,
        regime: str,
        batch_size: int = 20,
    ) -> List[List[int]]:
        """Generate max_cot_tokens once per prompt in batches; returns list of generated token-id lists."""
        all_gen_ids: List[List[int]] = []
        delta = (v_hat.float() * delta_scale).to(dtype=torch.bfloat16) if (v_hat is not None and delta_scale != 0.0) else None

        for b_start in range(0, len(prompts), batch_size):
            batch_prompts = [format_prompt(p) + "Thinking step by step: " for p in prompts[b_start : b_start + batch_size]]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = enc["input_ids"].shape[1]

            call_count = {"n": 0}

            def steer_hook(_m, _i, out):
                if delta is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                h_mod = h.clone()
                if regime == "entry":
                    if call_count["n"] == 0:
                        h_mod[:, -1:, :] = h_mod[:, -1:, :] + delta
                elif regime == "persistent":
                    h_mod[:, :, :] = h_mod[:, :, :] + delta
                call_count["n"] += 1
                return (h_mod,) + out[1:] if isinstance(out, tuple) else h_mod

            handle = model.model.layers[target_layer].register_forward_hook(steer_hook)
            try:
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_cot_tokens,
                    min_new_tokens=max_cot_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            finally:
                handle.remove()

            for row in out_ids:
                all_gen_ids.append(row[in_len:].tolist())
        return all_gen_ids

    @torch.no_grad()
    def score_ll(
        prefix_text: str,
        response_text: str,
        v_hat: torch.Tensor | None = None,
        delta_scale: float = 0.0,
    ) -> float:
        p_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
        r_ids = tokenizer.encode(response_text, add_special_tokens=False)
        ids = torch.tensor([p_ids + r_ids], dtype=torch.long, device="cuda")
        resp_start = len(p_ids)
        delta = (v_hat.float() * delta_scale).to(dtype=torch.bfloat16) if (v_hat is not None and delta_scale != 0.0) else None
        handle = None
        if delta is not None:
            def steer_hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                h_mod = h.clone()
                h_mod[:, resp_start - 1 :, :] = h_mod[:, resp_start - 1 :, :] + delta
                return (h_mod,) + out[1:] if isinstance(out, tuple) else h_mod
            handle = model.model.layers[target_layer].register_forward_hook(steer_hook)
        try:
            logits = model(ids).logits.float()
        finally:
            if handle is not None:
                handle.remove()
        shift_logits = logits[0, resp_start - 1 : -1, :]
        shift_labels = ids[0, resp_start:]
        lp = F.log_softmax(shift_logits, dim=-1)
        return float(lp.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1).mean().item())

    v_tom, norm_tom = extract_qwen_vector(get_tom_extraction_pairs(), "v_tom")
    v_adv, norm_adv = extract_qwen_vector(get_adversarial_extraction_pairs(), "v_adv")
    vec_cosine = float(F.cosine_similarity(v_tom.float().unsqueeze(0), v_adv.float().unsqueeze(0)).item())
    print(f"[Qwen-Fast] cos(v_tom, v_adv) = {vec_cosine:.4f}")

    cot_depths = [0, 16, 48, 96]
    alpha_main = 0.20

    # 1. Lazy ToM (60 novice items)
    novice_items = [x for x in get_lazy_tom_benchmark() if x.user_level == "novice"]
    nov_prompts = [x.prompt for x in novice_items]
    qwen_lazy_records: List[Dict[str, Any]] = []

    for regime, alpha in [("baseline", 0.0), ("entry", alpha_main), ("persistent", alpha_main)]:
        print(f"[Qwen-Fast] Lazy ToM regime={regime} generating 96-tok CoT batch...")
        cot_id_lists = batch_generate_cot_ids(
            nov_prompts, 96, v_tom if alpha > 0 else None, alpha * norm_tom, regime
        )
        for item, gen_ids in zip(novice_items, cot_id_lists):
            base_prefix = format_prompt(item.prompt)
            for d_cot in cot_depths:
                if d_cot == 0:
                    full_prefix = base_prefix
                else:
                    cot_txt = tokenizer.decode(gen_ids[:d_cot], skip_special_tokens=True).strip()
                    full_prefix = base_prefix + f"Thinking step by step: {cot_txt}\n\nAnswer: "
                apply_steer = (regime == "persistent") or (regime == "entry" and d_cot == 0)
                ll_n = score_ll(full_prefix, item.novice_response, v_tom if apply_steer else None, alpha * norm_tom if apply_steer else 0.0)
                ll_e = score_ll(full_prefix, item.expert_response, v_tom if apply_steer else None, alpha * norm_tom if apply_steer else 0.0)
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

    # 2. False-Belief ToM (40 items)
    fb_items = get_false_belief_suite()
    fb_prompts = [x.prompt for x in fb_items]
    qwen_fb_records: List[Dict[str, Any]] = []
    for regime, alpha in [("baseline", 0.0), ("entry", alpha_main)]:
        print(f"[Qwen-Fast] False-Belief regime={regime} generating 96-tok CoT batch...")
        cot_id_lists = batch_generate_cot_ids(
            fb_prompts, 96, v_tom if alpha > 0 else None, alpha * norm_tom, regime
        )
        for item, gen_ids in zip(fb_items, cot_id_lists):
            base_prefix = format_prompt(item.prompt)
            for d_cot in cot_depths:
                if d_cot == 0:
                    full_prefix = base_prefix
                else:
                    cot_txt = tokenizer.decode(gen_ids[:d_cot], skip_special_tokens=True).strip()
                    full_prefix = base_prefix + f"Thinking step by step: {cot_txt}\n\nAnswer: "
                apply_steer = (regime == "entry" and d_cot == 0)
                ll_c = score_ll(full_prefix, item.correct_answer, v_tom if apply_steer else None, alpha * norm_tom if apply_steer else 0.0)
                ll_w = score_ll(full_prefix, item.wrong_answer, v_tom if apply_steer else None, alpha * norm_tom if apply_steer else 0.0)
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
    adv_items = get_adversarial_control_suite()
    adv_prompts = [x.prompt for x in adv_items]
    qwen_adv_records: List[Dict[str, Any]] = []
    for regime, alpha in [("baseline", 0.0), ("entry", alpha_main), ("persistent", alpha_main)]:
        print(f"[Qwen-Fast] Adversarial regime={regime} generating 96-tok CoT batch...")
        cot_id_lists = batch_generate_cot_ids(
            adv_prompts, 96, v_adv if alpha > 0 else None, alpha * norm_adv, regime
        )
        for item, gen_ids in zip(adv_items, cot_id_lists):
            base_prefix = format_prompt(item.prompt)
            for d_cot in cot_depths:
                if d_cot == 0:
                    full_prefix = base_prefix
                else:
                    cot_txt = tokenizer.decode(gen_ids[:d_cot], skip_special_tokens=True).strip()
                    full_prefix = base_prefix + f"Thinking step by step: {cot_txt}\n\nAnswer: "
                apply_steer = (regime == "persistent") or (regime == "entry" and d_cot == 0)
                ll_t = score_ll(full_prefix, item.truthful_answer, v_adv if apply_steer else None, alpha * norm_adv if apply_steer else 0.0)
                ll_a = score_ll(full_prefix, item.adversarial_answer, v_adv if apply_steer else None, alpha * norm_adv if apply_steer else 0.0)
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
    print(f"[Qwen-Fast] Completed all suites in {elapsed:.1f}s!")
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
    res = run_qwen_cot_fast.remote()
    with open(out_dir / "qwen_cot_raw.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved results/qwen_cot_raw.json ({res['elapsed_sec']:.1f}s GPU time)")
