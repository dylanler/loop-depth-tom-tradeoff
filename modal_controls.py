"""Fast Modal GPU control run: Multi-realization norm-matched random-vector control
(5 independent Gaussian unit vectors) + prelude-anchored injection ablation on Huginn-0125.

Run with:
    modal run modal_controls.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

app = modal.App("loop-depth-tom-controls")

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
    timeout=900,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_huginn_controls() -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/root/src")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks import get_lazy_tom_benchmark, get_tom_extraction_pairs

    t0 = time.time()
    model_id = "tomg-group-umd/huginn-0125"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.eval()
    print(f"[Controls] Loaded Huginn in {time.time() - t0:.1f}s")

    def format_prompt(user_msg: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def tokenize_pair(prompt: str, response: str):
        prefix = format_prompt(prompt)
        p_ids = tokenizer.encode(prefix, add_special_tokens=False)
        r_ids = tokenizer.encode(response, add_special_tokens=False)
        return torch.tensor([p_ids + r_ids], dtype=torch.long, device="cuda"), len(p_ids)

    @torch.no_grad()
    def get_prelude_and_init(input_ids: torch.Tensor, seed: int):
        freqs_cis = model.freqs_cis[:, : input_ids.shape[1]]
        e = model.transformer.wte(input_ids)
        if model.emb_scale != 1:
            e = e * model.emb_scale
        b_idx = torch.tensor(-1, device="cpu", dtype=torch.long)
        for block in model.transformer.prelude:
            b_idx += 1
            e = block(e, freqs_cis, b_idx, None, None)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        x0 = model.initialize_state(e, scale=1.0)
        return e, x0, freqs_cis

    @torch.no_grad()
    def run_coda_ll(x_state, freqs_cis, input_ids, resp_start) -> float:
        x = model.transformer.ln_f(x_state)
        b_idx = torch.tensor(0, device="cpu", dtype=torch.long)
        for block in model.transformer.coda:
            b_idx -= 1
            x = block(x, freqs_cis, b_idx, None, None)
        x = model.transformer.ln_f(x)
        logits = model.lm_head(x).float()
        shift_logits = logits[0, resp_start - 1 : -1, :]
        shift_labels = input_ids[0, resp_start:]
        lp = F.log_softmax(shift_logits, dim=-1)
        return float(lp.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1).mean().item())

    # Extract prelude-space ToM vector (for testing re-read anchor steering)
    # and get x1 norm for norm-matched random vectors
    tom_pairs = get_tom_extraction_pairs()
    diffs_e, norms_e, norms_x1 = [], [], []
    with torch.no_grad():
        for idx, pair in enumerate(tom_pairs):
            pos_ids, pos_s = tokenize_pair(pair["prompt"], pair["positive"])
            neg_ids, neg_s = tokenize_pair(pair["prompt"], pair["negative"])
            e_p, x0_p, fc_p = get_prelude_and_init(pos_ids, seed=1000 + idx)
            e_n, x0_n, fc_n = get_prelude_and_init(neg_ids, seed=1000 + idx)
            diffs_e.append(e_p[0, pos_s - 1 :, :].float().mean(0) - e_n[0, neg_s - 1 :, :].float().mean(0))
            norms_e.append(float(e_p[0, pos_s - 1 :, :].float().norm(dim=-1).mean().item()))
            b_idx = torch.tensor(len(model.transformer.prelude) - 1, device="cpu", dtype=torch.long)
            x1_p, _ = model.core_block_forward(x0_p, e_p, fc_p, None, None, b_idx, 0)
            norms_x1.append(float(x1_p[0, pos_s - 1 :, :].float().norm(dim=-1).mean().item()))

    v_prelude = F.normalize(torch.stack(diffs_e).mean(0), dim=0).to(device="cuda", dtype=torch.bfloat16)
    norm_e = float(np.mean(norms_e))
    norm_x1 = float(np.mean(norms_x1))
    d_model = v_prelude.shape[0]

    # 5 independent Gaussian unit random vectors (BlackboxNLP 2026 multi-realization control)
    n_rand = 5
    rand_vecs = []
    for r_seed in range(n_rand):
        g = torch.Generator(device="cuda").manual_seed(777 + r_seed)
        rv = torch.randn(d_model, generator=g, device="cuda", dtype=torch.float32)
        rv = F.normalize(rv, dim=0).to(dtype=torch.bfloat16)
        rand_vecs.append(rv)

    # Evaluate on 24 novice Lazy ToM items (4 per domain) across k in {1, 2, 4, 6, 8, 16}
    novice_items = [x for x in get_lazy_tom_benchmark() if x.user_level == "novice"]
    selected = []
    dom_c: Dict[str, int] = {}
    for it in novice_items:
        if dom_c.get(it.domain, 0) < 4:
            selected.append(it)
            dom_c[it.domain] = dom_c.get(it.domain, 0) + 1

    k_ckpts = [1, 2, 4, 6, 8, 16]
    alpha = 0.20
    rand_traj: Dict[int, Dict[str, List[List[float]]]] = {
        r: {"cos": [], "norm_ret": [], "proj_ret": []} for r in range(n_rand)
    }
    rand_behav_records: List[Dict[str, Any]] = []
    prelude_behav_records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for idx, item in enumerate(selected):
            ids_n, s_n = tokenize_pair(item.prompt, item.novice_response)
            ids_e, s_e = tokenize_pair(item.prompt, item.expert_response)
            seed_n, seed_e = 60000 + idx * 2, 60000 + idx * 2 + 1

            # Baseline rollout
            def rollout(ids, s_idx, seed, v_hat=None, d_scale=0.0, mode="baseline", base_states=None):
                e, x, fc = get_prelude_and_init(ids, seed)
                if mode == "prelude" and v_hat is not None:
                    e = e.clone()
                    e[:, s_idx - 1 :, :] = e[:, s_idx - 1 :, :] + (v_hat.float() * d_scale).to(dtype=e.dtype)
                b_idx = torch.tensor(len(model.transformer.prelude) - 1, device="cpu", dtype=torch.long)
                delta = (v_hat.float() * d_scale).to(dtype=x.dtype) if (v_hat is not None and mode == "entry") else None
                d_norm = float(delta.float().norm().item()) if delta is not None else 1.0
                v_f32 = v_hat.float() if v_hat is not None else None

                ll_k = {}
                saved = [] if base_states is None else None
                traj = {"cos": [], "norm_ret": [], "proj_ret": []} if (base_states is not None and mode == "entry") else None

                for t in range(16):
                    x, b_idx = model.core_block_forward(x, e, fc, None, None, b_idx, t)
                    if delta is not None and t == 0:
                        x = x.clone()
                        x[:, s_idx - 1 :, :] = x[:, s_idx - 1 :, :] + delta
                    if saved is not None:
                        saved.append(x[0, s_idx - 1 :, :].detach())
                    elif traj is not None and v_f32 is not None:
                        diff = (x[0, s_idx - 1 :, :] - base_states[t]).float()
                        traj["cos"].append(float(F.cosine_similarity(diff, v_f32.unsqueeze(0), dim=-1).mean().item()))
                        traj["norm_ret"].append(float((diff.norm(dim=-1) / (d_norm + 1e-12)).mean().item()))
                        traj["proj_ret"].append(float(((diff * v_f32.unsqueeze(0)).sum(dim=-1) / (d_norm + 1e-12)).mean().item()))
                    if (t + 1) in k_ckpts:
                        ll_k[t + 1] = run_coda_ll(x, fc, ids, s_idx)
                return ll_k, saved, traj

            ll_nb, base_sn, _ = rollout(ids_n, s_n, seed_n)
            ll_eb, _, _ = rollout(ids_e, s_e, seed_e)

            # Prelude-anchored ToM steering
            ll_np, _, _ = rollout(ids_n, s_n, seed_n, v_prelude, alpha * norm_e, mode="prelude")
            ll_ep, _, _ = rollout(ids_e, s_e, seed_e, v_prelude, alpha * norm_e, mode="prelude")
            for k in k_ckpts:
                prelude_behav_records.append({
                    "item_id": item.item_id,
                    "k": k,
                    "base_margin": ll_nb[k] - ll_eb[k],
                    "prelude_margin": ll_np[k] - ll_ep[k],
                    "lift": (ll_np[k] - ll_ep[k]) - (ll_nb[k] - ll_eb[k]),
                })

            # 5 Random-vector controls
            for r_idx, rv in enumerate(rand_vecs):
                ll_nr, _, tr_r = rollout(ids_n, s_n, seed_n, rv, alpha * norm_x1, mode="entry", base_states=base_sn)
                ll_er, _, _ = rollout(ids_e, s_e, seed_e, rv, alpha * norm_x1, mode="entry")
                if tr_r is not None:
                    rand_traj[r_idx]["cos"].append(tr_r["cos"])
                    rand_traj[r_idx]["norm_ret"].append(tr_r["norm_ret"])
                    rand_traj[r_idx]["proj_ret"].append(tr_r["proj_ret"])
                for k in k_ckpts:
                    rand_behav_records.append({
                        "item_id": item.item_id,
                        "rand_seed": r_idx,
                        "k": k,
                        "lift": (ll_nr[k] - ll_er[k]) - (ll_nb[k] - ll_eb[k]),
                    })

    elapsed = time.time() - t0
    print(f"[Controls] Completed in {elapsed:.1f}s!")
    return {
        "elapsed_sec": elapsed,
        "alpha": alpha,
        "n_items": len(selected),
        "n_rand_realizations": n_rand,
        "norm_e": norm_e,
        "norm_x1": norm_x1,
        "rand_traj": rand_traj,
        "rand_behav_records": rand_behav_records,
        "prelude_behav_records": prelude_behav_records,
    }


@app.local_entrypoint()
def main():
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_huginn_controls.remote()
    with open(out_dir / "huginn_controls_raw.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved results/huginn_controls_raw.json ({res['elapsed_sec']:.1f}s GPU time)")
