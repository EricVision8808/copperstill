"""Resumable single-A100 High-RAM Colab pipeline runner for Phases 1-4."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab.server_utils import (
    ensure_bf16_gguf,
    ensure_teacher_gguf,
    start_gguf_server,
    start_teacher_server,
    stop_server,
)
from data.curate_prompts import curate_domain
from data.generate_teacher import generate_for_domain
from data.rejection_sample import filter_trajectories
from eval.dedup import Deduplicator
from eval.lock_benchmarks import lock_benchmarks
from eval.run_eval import run_eval
from quantize.merge_and_quantize import convert_and_quantize
from train.iterate_controller import (
    append_round_history,
    check_budget_remaining,
    identify_weakest_domains,
    should_promote_checkpoint,
)
from train.rl_posttrain import (
    generate_rollouts_via_server,
    run_grpo,
    run_grpo_offline,
    select_grpo_prompts,
)
from train.sft_train import run_sft


def _load_cfg(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _render_benchmark_table(results_dir: Path, out_path: Path) -> None:
    models = [
        ("Qwen4-35B-A3B (teacher)", results_dir / "eval_teacher" / "summary.json"),
        ("Qwen3.5-4B (student base)", results_dir / "eval_student_base" / "summary.json"),
        ("copperstill (best BF16)", results_dir / "eval_best_bf16" / "summary.json"),
        ("copperstill (Q4_K_M GGUF)", results_dir / "eval_q4_k_m" / "summary.json"),
    ]
    benches = ["humaneval_plus", "mbpp_plus", "math500", "gsm8k", "tool_eval_50"]
    header = "| Model | HumanEval+ | MBPP+ | MATH-500 | GSM8K | tool_eval_50 | Macro Avg |"
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]

    for label, spath in models:
        if not spath.exists():
            lines.append(f"| {label} | — | — | — | — | — | — |")
            continue
        with open(spath, "r", encoding="utf-8") as f:
            s = json.load(f)
        vals = []
        for b in benches:
            info = s.get("benchmarks", {}).get(b)
            vals.append(f"{info['score_pct']:.1f}%" if info else "—")
        macro = f"{s['macro_avg_pct']:.1f}%" if "macro_avg_pct" in s else "—"
        lines.append(f"| {label} | " + " | ".join(vals) + f" | {macro} |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[pipeline] Benchmark table saved to {out_path}")


def _eval_bf16_via_server(
    cfg: Dict[str, Any],
    model_or_dir: str | Path,
    llama_dir: Path,
    out_gguf_path: Path,
    output_dir: Path,
    label: str,
    max_tokens: int,
    limit: Optional[int],
    parallel: Optional[int] = None,
    ctx_size: Optional[int] = None,
) -> Dict[str, Any]:
    s_par = int(parallel if parallel is not None else cfg["server"].get("student_parallel", 48))
    s_ctx = int(ctx_size if ctx_size is not None else cfg["server"].get("student_ctx_size", 196608))
    gguf_path = ensure_bf16_gguf(
        hf_model_or_dir=model_or_dir,
        llama_cpp_dir=llama_dir,
        out_gguf_path=out_gguf_path,
        cache_dir=out_gguf_path.parent / "hf_downloads",
    )
    proc = start_gguf_server(
        llama_cpp_dir=llama_dir,
        model_path=gguf_path,
        port=cfg["server"]["port"],
        ctx_size=s_ctx,
        parallel=s_par,
        gpu_layers=cfg["server"]["gpu_layers"],
        log_path=output_dir.parent.parent / "logs" / f"{output_dir.name}.log",
        backend_sampling=bool(cfg["server"].get("backend_sampling", False)),
    )
    try:
        return run_eval(
            benchmarks=cfg["eval"]["benchmarks"],
            output_dir=output_dir,
            base_url=f"http://{cfg['server']['host']}:{cfg['server']['port']}/v1",
            model_name=label,
            temperature=cfg["eval"]["student_sampling"]["temperature"],
            top_p=cfg["eval"]["student_sampling"]["top_p"],
            top_k=cfg["eval"]["student_sampling"].get("top_k", 20),
            max_tokens=max_tokens,
            concurrency=s_par,
            limit=limit,
        )
    finally:
        stop_server(proc)


def run_phase1(cfg: Dict[str, Any], work_dir: Path, llama_dir: Path, smoke: bool) -> None:
    print("\n================ PHASE 1: LOCK & BASELINES ================")
    eval_cfg = cfg["eval"]
    limit = 10 if smoke else None
    manifest_path = ROOT / eval_cfg["manifest_path"]
    fp_path = ROOT / eval_cfg["fingerprints_path"]

    if not fp_path.exists():
        lock_benchmarks(
            tool_eval_path=ROOT / eval_cfg["tool_eval_path"],
            manifest_path=manifest_path,
            fingerprints_path=fp_path,
            ngram_size=cfg["distillation"]["dedup"]["ngram_size"],
            max_containment=cfg["distillation"]["dedup"]["max_containment"],
            max_consecutive_ngram_hits=cfg["distillation"]["dedup"]["max_consecutive_ngram_hits"],
        )

    results_dir = work_dir / "results"
    teacher_summary_path = results_dir / "eval_teacher" / "summary.json"
    if not teacher_summary_path.exists():
        shard1 = ensure_teacher_gguf(
            cfg["models"]["teacher_gguf_repo"],
            cfg["models"]["teacher_gguf_quant"],
            work_dir / "teacher_gguf",
        )
        proc = start_teacher_server(
            llama_cpp_dir=llama_dir,
            model_path=shard1,
            port=cfg["server"]["port"],
            ctx_size=cfg["server"]["ctx_size"],
            parallel=cfg["server"]["parallel"],
            gpu_layers=cfg["server"]["gpu_layers"],
            log_path=work_dir / "logs" / "teacher_eval.log",
            backend_sampling=bool(cfg["server"].get("backend_sampling", False)),
        )
        try:
            run_eval(
                benchmarks=eval_cfg["benchmarks"],
                output_dir=results_dir / "eval_teacher",
                base_url=f"http://{cfg['server']['host']}:{cfg['server']['port']}/v1",
                model_name=cfg["models"]["teacher_model"],
                temperature=eval_cfg["teacher_sampling"]["temperature"],
                top_p=eval_cfg["teacher_sampling"]["top_p"],
                top_k=eval_cfg["teacher_sampling"].get("top_k", 20),
                max_tokens=eval_cfg["max_tokens"],
                concurrency=eval_cfg["concurrency"],
                limit=limit,
            )
        finally:
            stop_server(proc)

    base_summary_path = results_dir / "eval_student_base" / "summary.json"
    if not base_summary_path.exists():
        _eval_bf16_via_server(
            cfg=cfg,
            model_or_dir=cfg["models"]["student_model"],
            llama_dir=llama_dir,
            out_gguf_path=work_dir / "gguf" / "student_base_BF16.gguf",
            output_dir=results_dir / "eval_student_base",
            label=cfg["models"]["student_model"],
            max_tokens=eval_cfg["max_tokens"],
            limit=limit,
        )

    _render_benchmark_table(results_dir, results_dir / "benchmark_table.md")


def run_phase2(cfg: Dict[str, Any], work_dir: Path, llama_dir: Path, smoke: bool, round_idx: int = 1, domains: Optional[List[str]] = None) -> Path:
    print(f"\n================ PHASE 2: DISTILLATION DATA (Round {round_idx}) ================")
    fp_path = ROOT / cfg["eval"]["fingerprints_path"]
    dedup = Deduplicator.load(fp_path)

    counts = cfg["distillation"]["smoke_prompt_counts" if smoke else "prompt_counts"]
    target_domains = domains or ["coding", "math", "tool_use"]
    prompts_dir = work_dir / "data" / "prompts"
    traj_dir = work_dir / "data" / "trajectories"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    audit_path = work_dir / "data" / "dedup_audit.json"
    audit_data: Dict[str, Any] = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {"domains": {}}
    for dom in target_domains:
        pfile = prompts_dir / f"{dom}.jsonl"
        if not pfile.exists():
            audit_data["domains"][dom] = curate_domain(dom, int(counts[dom]), dedup, pfile)
    audit_path.write_text(json.dumps(audit_data, indent=2), encoding="utf-8")

    shard1 = ensure_teacher_gguf(
        cfg["models"]["teacher_gguf_repo"],
        cfg["models"]["teacher_gguf_quant"],
        work_dir / "teacher_gguf",
    )
    proc = start_teacher_server(
        llama_cpp_dir=llama_dir,
        model_path=shard1,
        port=cfg["server"]["port"],
        ctx_size=cfg["server"]["ctx_size"],
        parallel=cfg["server"]["parallel"],
        gpu_layers=cfg["server"]["gpu_layers"],
        log_path=work_dir / "logs" / f"teacher_gen_r{round_idx}.log",
        backend_sampling=bool(cfg["server"].get("backend_sampling", False)),
    )
    try:
        for dom in target_domains:
            generate_for_domain(
                prompt_file=prompts_dir / f"{dom}.jsonl",
                output_file=traj_dir / f"{dom}.jsonl",
                base_url=f"http://{cfg['server']['host']}:{cfg['server']['port']}/v1",
                model=cfg["models"]["teacher_model"],
                api_key="EMPTY",
                temperature=cfg["eval"]["teacher_sampling"]["temperature"],
                top_p=cfg["eval"]["teacher_sampling"]["top_p"],
                top_k=cfg["eval"]["teacher_sampling"].get("top_k", 20),
                max_tokens=cfg["distillation"]["teacher_max_tokens"],
                concurrency=cfg["server"]["parallel"],
            )
    finally:
        stop_server(proc)

    sft_path = work_dir / "data" / f"sft_round{round_idx}.jsonl"
    filter_trajectories(
        trajectories_dir=traj_dir,
        domains=["coding", "math", "tool_use"],
        output_sft=sft_path,
        output_failed=work_dir / "data" / f"failed_prompts_round{round_idx}.jsonl",
        output_stats=work_dir / "data" / f"rejection_stats_round{round_idx}.json",
    )
    return sft_path


def run_phase3(
    cfg: Dict[str, Any],
    work_dir: Path,
    llama_dir: Path,
    smoke: bool,
    start_time_s: float,
    start_round: int = 1,
    max_rounds_override: Optional[int] = None,
    skip_sft: bool = False,
) -> Path:
    import shutil

    print("\n================ PHASE 3: ITERATIVE TRAINING ================")
    results_dir = work_dir / "results"
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    limit = 10 if smoke else None
    max_rounds = 1 if smoke else int(max_rounds_override if max_rounds_override is not None else cfg["iteration"]["max_rounds"])

    best_summary_path = results_dir / "eval_best_bf16" / "summary.json"
    if not best_summary_path.exists():
        best_summary_path = results_dir / "eval_student_base" / "summary.json"
    best_summary = json.loads(best_summary_path.read_text(encoding="utf-8")) if best_summary_path.exists() else {"macro_avg_pct": 0.0, "benchmarks": {}}

    best_ptr = ckpt_dir / "best_model_path.txt"
    if best_ptr.exists() and best_ptr.read_text(encoding="utf-8").strip():
        best_model_path = Path(best_ptr.read_text(encoding="utf-8").strip())
    else:
        best_model_path = Path(cfg["models"]["student_model"])

    for r in range(start_round, max_rounds + 1):
        ok_budget, elapsed_h = check_budget_remaining(
            start_time_s,
            max_gpu_hours=cfg["budget"]["max_gpu_hours"],
            early_stop_fraction=cfg["budget"]["early_stop_fraction"],
        )
        if not ok_budget:
            print(f"[iter] Stopping early at {elapsed_h:.2f}h (80% compute cap reached).")
            break

        if skip_sft:
            print(f"[iter] --skip-sft set: skipping round{r}_sft and eval_r{r}_sft (starting GRPO from {best_model_path}).", flush=True)
        else:
            sft_data = work_dir / "data" / f"sft_round{r}.jsonl"
            if not sft_data.exists():
                sft_data = work_dir / "data" / "sft_round1.jsonl"

            sft_out = ckpt_dir / f"round{r}_sft"
            sft_metrics_path = sft_out / "train_metrics.json"
            if sft_metrics_path.exists():
                print(f"[iter] Skipping round{r}_sft training (found {sft_metrics_path}).", flush=True)
            else:
                sft_cfg = cfg["sft"]
                run_sft(
                    data_path=sft_data,
                    output_dir=sft_out,
                    model_name=str(best_model_path),
                    use_base=bool(sft_cfg["use_base"]),
                    use_lora=bool(sft_cfg["use_lora"]),
                    lora_r=int(sft_cfg["lora_r"]),
                    lora_alpha=int(sft_cfg["lora_alpha"]),
                    learning_rate=float(sft_cfg["lora_learning_rate"] if sft_cfg["use_lora"] else sft_cfg["learning_rate"]),
                    num_epochs=1.0 if smoke else float(sft_cfg["num_epochs"]),
                    batch_size=int(sft_cfg["per_device_batch_size"]),
                    grad_accum=2 if smoke else int(sft_cfg["gradient_accumulation_steps"]),
                    max_seq_len=1024 if smoke else int(sft_cfg["max_seq_len"]),
                    max_steps=3 if smoke else -1,
                    optimizer=str(sft_cfg["optimizer"]),
                )

            sft_eval_dir = results_dir / f"eval_r{r}_sft"
            sft_eval_summary_path = sft_eval_dir / "summary.json"
            if sft_eval_summary_path.exists():
                print(f"[iter] Reusing cached {sft_eval_summary_path}.", flush=True)
                sft_eval = json.loads(sft_eval_summary_path.read_text(encoding="utf-8"))
            else:
                sft_eval = _eval_bf16_via_server(
                    cfg=cfg,
                    model_or_dir=sft_out,
                    llama_dir=llama_dir,
                    out_gguf_path=work_dir / "gguf" / f"round{r}_sft_BF16.gguf",
                    output_dir=sft_eval_dir,
                    label=f"round{r}_sft",
                    max_tokens=1024 if smoke else cfg["eval"]["max_tokens"],
                    limit=limit,
                )
                promote, reason = should_promote_checkpoint(sft_eval, best_summary, cfg["iteration"]["max_regression_pts"])
                append_round_history(results_dir / "rounds_history.json", {"round": r, "stage": "sft", "promoted": promote, "reason": reason, "macro_avg_pct": sft_eval["macro_avg_pct"]})
                if promote:
                    best_summary = sft_eval
                    best_model_path = sft_out
                    (results_dir / "eval_best_bf16").mkdir(parents=True, exist_ok=True)
                    (results_dir / "eval_best_bf16" / "summary.json").write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
                    best_ptr.write_text(str(best_model_path), encoding="utf-8")
            if sft_eval_summary_path.exists():
                promote, reason = should_promote_checkpoint(sft_eval, best_summary, cfg["iteration"]["max_regression_pts"])
                if promote and str(best_model_path) != str(sft_out):
                    best_summary = sft_eval
                    best_model_path = sft_out
                    (results_dir / "eval_best_bf16").mkdir(parents=True, exist_ok=True)
                    (results_dir / "eval_best_bf16" / "summary.json").write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
                    best_ptr.write_text(str(best_model_path), encoding="utf-8")

        # Stage B: Verifiable GRPO on combined coding + math + tool_use prompts
        ok_budget, elapsed_h = check_budget_remaining(start_time_s, cfg["budget"]["max_gpu_hours"], cfg["budget"]["early_stop_fraction"])
        if not ok_budget:
            print(f"[iter] Stopping before GRPO at {elapsed_h:.2f}h (80% compute cap reached).")
            break

        grpo_prompts = work_dir / "data" / "grpo_prompts.jsonl"
        with open(grpo_prompts, "w", encoding="utf-8") as fout:
            for dom in ("coding", "math", "tool_use"):
                p = work_dir / "data" / "prompts" / f"{dom}.jsonl"
                if p.exists():
                    fout.write(p.read_text(encoding="utf-8"))

        rl_out = ckpt_dir / f"round{r}_grpo"
        rl_metrics_path = rl_out / "rl_metrics.json"
        if rl_metrics_path.exists():
            print(f"[iter] Skipping round{r}_grpo training (found {rl_metrics_path}).", flush=True)
        else:
            rl_cfg = cfg["rl"]
            rollout_backend = str(rl_cfg.get("rollout_backend", "server"))
            if rollout_backend == "server":
                p_counts = (
                    {"coding": 4, "math": 4, "tool_use": 4}
                    if smoke
                    else dict(rl_cfg.get("prompt_counts", {"coding": 180, "math": 126, "tool_use": 54}))
                )
                rollouts_path = work_dir / "data" / f"grpo_rollouts_r{r}.jsonl"
                seed_rollouts = rl_cfg.get("seed_rollouts_path")
                if seed_rollouts and Path(seed_rollouts).exists() and not rollouts_path.exists():
                    rollouts_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(Path(seed_rollouts), rollouts_path)
                    print(f"[iter] Seeded {rollouts_path} from {seed_rollouts}.", flush=True)

                existing_ids = set()
                if rollouts_path.exists():
                    for ln in rollouts_path.read_text(encoding="utf-8").splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            existing_ids.add(str(json.loads(ln)["id"]))
                        except Exception:
                            continue

                selected_prompts = select_grpo_prompts(
                    work_dir / "data" / "prompts",
                    domain_counts=p_counts,
                    seed=42 + r,
                    exclude_ids=existing_ids if seed_rollouts else None,
                    math_openr1_ratio=float(rl_cfg.get("math_openr1_ratio", 0.70)),
                )
                if any(str(p["id"]) not in existing_ids for p in selected_prompts):
                    rollout_gguf = ensure_bf16_gguf(
                        best_model_path,
                        llama_dir,
                        work_dir / "gguf" / f"{Path(best_model_path).name}_BF16.gguf",
                        cache_dir=work_dir / "hf_cache",
                    )
                    s_par = int(cfg["server"].get("student_parallel", 48))
                    s_ctx = int(cfg["server"].get("student_ctx_size", 196608))
                    proc = start_gguf_server(
                        llama_cpp_dir=llama_dir,
                        model_path=rollout_gguf,
                        host=cfg["server"]["host"],
                        port=cfg["server"]["port"],
                        ctx_size=s_ctx,
                        parallel=s_par,
                        gpu_layers=cfg["server"]["gpu_layers"],
                        log_path=work_dir / "logs" / f"grpo_rollout_r{r}_server.log",
                        backend_sampling=bool(cfg["server"].get("backend_sampling", False)),
                    )
                    try:
                        rewards_cfg = rl_cfg.get("rewards", {})
                        generate_rollouts_via_server(
                            prompts=selected_prompts,
                            model_path=str(best_model_path),
                            output_path=rollouts_path,
                            server_base_url=f"http://{cfg['server']['host']}:{cfg['server']['port']}",
                            group_size=2 if smoke else int(rl_cfg["group_size"]),
                            max_new_tokens=512 if smoke else int(rl_cfg["max_new_tokens"]),
                            temperature=float(rl_cfg.get("temperature", 0.8)),
                            top_p=float(rl_cfg.get("top_p", 0.95)),
                            top_k=int(rl_cfg.get("top_k", 20)),
                            concurrency=s_par,
                            concise_think_tokens=int(rl_cfg.get("concise_think_tokens", 500)),
                            domain_concise_tokens=rl_cfg.get("domain_concise_tokens"),
                            concise_bonus=float(rewards_cfg.get("concise_bonus", 0.15)),
                            loop_penalty=float(rewards_cfg.get("loop_penalty", -0.5)),
                        )
                    finally:
                        stop_server(proc)
                else:
                    print(f"[iter] Reusing complete rollouts file {rollouts_path} ({len(existing_ids)} prompts).", flush=True)

                run_grpo_offline(
                    rollouts_path=rollouts_path,
                    model_path=str(best_model_path),
                    output_dir=rl_out,
                    lora_r=int(rl_cfg["lora_r"]),
                    lora_alpha=int(rl_cfg["lora_alpha"]),
                    learning_rate=float(rl_cfg["learning_rate"]),
                    kl_coef=float(rl_cfg["kl_coef"]),
                    clip_eps=float(rl_cfg.get("clip_eps", 0.2)),
                    max_train_groups=4 if smoke else int(rl_cfg.get("max_train_groups", 128)),
                    grad_accum=2 if smoke else int(rl_cfg["grad_accum_steps"]),
                    chunk_size=int(rl_cfg["logprob_chunk_size"]),
                    max_total_tokens=int(rl_cfg.get("max_total_tokens", 3072)),
                )
            else:
                run_grpo(
                    prompts_path=grpo_prompts,
                    model_path=str(best_model_path),
                    output_dir=rl_out,
                    lora_r=int(rl_cfg["lora_r"]),
                    lora_alpha=int(rl_cfg["lora_alpha"]),
                    learning_rate=float(rl_cfg["learning_rate"]),
                    group_size=2 if smoke else int(rl_cfg["group_size"]),
                    kl_coef=float(rl_cfg["kl_coef"]),
                    max_new_tokens=512 if smoke else int(rl_cfg["max_new_tokens"]),
                    max_steps=4 if smoke else int(rl_cfg["max_steps"]),
                    grad_accum=2 if smoke else int(rl_cfg["grad_accum_steps"]),
                    chunk_size=int(rl_cfg["logprob_chunk_size"]),
                    concise_think_tokens=int(rl_cfg["concise_think_tokens"]),
                )

        rl_eval_dir = results_dir / f"eval_r{r}_grpo"
        rl_eval_summary_path = rl_eval_dir / "summary.json"
        if rl_eval_summary_path.exists():
            print(f"[iter] Reusing cached {rl_eval_summary_path}.", flush=True)
            rl_eval = json.loads(rl_eval_summary_path.read_text(encoding="utf-8"))
        else:
            rl_eval = _eval_bf16_via_server(
                cfg=cfg,
                model_or_dir=rl_out,
                llama_dir=llama_dir,
                out_gguf_path=work_dir / "gguf" / f"round{r}_grpo_BF16.gguf",
                output_dir=rl_eval_dir,
                label=f"round{r}_grpo",
                max_tokens=1024 if smoke else cfg["eval"]["max_tokens"],
                limit=limit,
            )
            promote, reason = should_promote_checkpoint(rl_eval, best_summary, cfg["iteration"]["max_regression_pts"])
            append_round_history(results_dir / "rounds_history.json", {"round": r, "stage": "grpo", "promoted": promote, "reason": reason, "macro_avg_pct": rl_eval["macro_avg_pct"]})
            if promote:
                best_summary = rl_eval
                best_model_path = rl_out
                (results_dir / "eval_best_bf16").mkdir(parents=True, exist_ok=True)
                (results_dir / "eval_best_bf16" / "summary.json").write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
                best_ptr.write_text(str(best_model_path), encoding="utf-8")
        if rl_eval_summary_path.exists():
            promote, reason = should_promote_checkpoint(rl_eval, best_summary, cfg["iteration"]["max_regression_pts"])
            if promote and str(best_model_path) != str(rl_out):
                best_summary = rl_eval
                best_model_path = rl_out
                (results_dir / "eval_best_bf16").mkdir(parents=True, exist_ok=True)
                (results_dir / "eval_best_bf16" / "summary.json").write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
                best_ptr.write_text(str(best_model_path), encoding="utf-8")

        weak = identify_weakest_domains(best_summary)
        print(f"[iter] Round {r} complete. Best={best_model_path} ({best_summary.get('macro_avg_pct', 0):.2f}%). Weakest domains={weak}")

    best_ptr.write_text(str(best_model_path), encoding="utf-8")
    _render_benchmark_table(results_dir, results_dir / "benchmark_table.md")
    return best_model_path


def run_phase4(cfg: Dict[str, Any], work_dir: Path, llama_dir: Path, smoke: bool, best_model_path: Optional[Path] = None) -> None:
    print("\n================ PHASE 4: GGUF QUANTIZATION & LAPTOP CHECK ================")
    ckpt_ptr = work_dir / "checkpoints" / "best_model_path.txt"
    if best_model_path is None:
        if ckpt_ptr.exists():
            best_model_path = Path(ckpt_ptr.read_text(encoding="utf-8").strip())
        else:
            best_model_path = Path(cfg["models"]["student_model"])

    gguf_dir = work_dir / "gguf"
    qcfg = cfg["quantize"]
    report = convert_and_quantize(
        bf16_dir=best_model_path,
        llama_cpp_dir=llama_dir,
        output_dir=gguf_dir,
        formats=list(qcfg["formats"]),
        max_q4_gb=float(qcfg["max_q4_gb"]),
    )

    q4_path = Path(report["quants"]["Q4_K_M"]["path"])
    results_dir = work_dir / "results"
    s_par = int(cfg["server"].get("student_parallel", 48))
    s_ctx = int(cfg["server"].get("student_ctx_size", 196608))
    proc = start_gguf_server(
        llama_cpp_dir=llama_dir,
        model_path=q4_path,
        port=cfg["server"]["port"],
        ctx_size=s_ctx,
        parallel=s_par,
        gpu_layers=cfg["server"]["gpu_layers"],
        log_path=results_dir.parent / "logs" / "eval_q4_k_m.log",
        backend_sampling=bool(cfg["server"].get("backend_sampling", False)),
    )
    try:
        q4_summary = run_eval(
            benchmarks=cfg["eval"]["benchmarks"],
            output_dir=results_dir / "eval_q4_k_m",
            base_url=f"http://{cfg['server']['host']}:{cfg['server']['port']}/v1",
            model_name="copperstill-Q4_K_M",
            temperature=cfg["eval"]["student_sampling"]["temperature"],
            top_p=cfg["eval"]["student_sampling"]["top_p"],
            top_k=cfg["eval"]["student_sampling"].get("top_k", 20),
            max_tokens=1024 if smoke else cfg["eval"]["max_tokens"],
            concurrency=s_par,
            limit=10 if smoke else (None if int(qcfg["sanity_eval_limit"]) <= 0 else int(qcfg["sanity_eval_limit"])),
        )
        report["q4_sanity_eval"] = q4_summary
    finally:
        stop_server(proc)

    bf16_summary_path = results_dir / "eval_best_bf16" / "summary.json"
    if bf16_summary_path.exists():
        bf16_s = json.loads(bf16_summary_path.read_text(encoding="utf-8"))
        report["quant_drop_macro_pts"] = round(float(q4_summary["macro_avg_pct"]) - float(bf16_s.get("macro_avg_pct", 0.0)), 2)

    (results_dir / "quantization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _render_benchmark_table(results_dir, results_dir / "benchmark_table.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run copperstill distillation pipeline on a single Colab A100 High-RAM GPU.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/copperstill.yaml")
    parser.add_argument("--phase", choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/copperstill_work"))
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    parser.add_argument("--skip-hf", action="store_true", default=True)
    parser.add_argument("--smoke", action="store_true", help="Run tiny fast end-to-end smoke validation.")
    parser.add_argument("--budget-hours", type=float, default=None)
    parser.add_argument("--round", type=int, default=1, help="Distillation round index for --phase 2.")
    parser.add_argument("--domains", nargs="+", default=None, help="Target domains for --phase 2.")
    parser.add_argument("--start-round", type=int, default=1, help="Starting round for --phase 3.")
    parser.add_argument("--max-rounds", type=int, default=None, help="Override max rounds for --phase 3.")
    parser.add_argument("--skip-sft", action="store_true", default=False, help="Skip SFT and its eval in --phase 3.")
    args = parser.parse_args()

    cfg = _load_cfg(args.config)
    if args.budget_hours is not None:
        cfg["budget"]["max_gpu_hours"] = args.budget_hours
    cfg["publishing"]["skip_hf"] = bool(args.skip_hf)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "logs").mkdir(parents=True, exist_ok=True)
    start_time_s = time.time()

    if args.phase in ("1", "all"):
        run_phase1(cfg, args.work_dir, args.llama_cpp_dir, args.smoke)
    if args.phase in ("2", "all"):
        run_phase2(cfg, args.work_dir, args.llama_cpp_dir, args.smoke, round_idx=args.round, domains=args.domains)
    best_model = None
    if args.phase in ("3", "all"):
        best_model = run_phase3(
            cfg,
            args.work_dir,
            args.llama_cpp_dir,
            args.smoke,
            start_time_s,
            start_round=args.start_round,
            max_rounds_override=args.max_rounds,
            skip_sft=args.skip_sft,
        )
    if args.phase in ("4", "all"):
        run_phase4(cfg, args.work_dir, args.llama_cpp_dir, args.smoke, best_model_path=best_model)

    print("\n[pipeline] Requested phase(s) finished cleanly. (skip_hf=" + str(cfg["publishing"]["skip_hf"]) + ")")


if __name__ == "__main__":
    main()
