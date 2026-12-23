"""WiSE-FT linear weight interpolation between base Qwen3.5-4B and distilled SFT checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.model_utils import save_qwen35_checkpoint


def merge_wise_ft(base_model_path: str, sft_model_path: str, alpha: float, output_dir: Path) -> dict:
    """Compute W(alpha) = (1 - alpha) * W_base + alpha * W_sft on CPU in BF16."""
    import torch
    from transformers import AutoTokenizer

    try:
        from transformers import Qwen3_5ForConditionalGeneration as ModelCls
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelCls

    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    t0 = time.time()
    print(f"[wise-ft] Loading base={base_model_path} and sft={sft_model_path} on CPU (alpha={alpha:.2f})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path, trust_remote_code=False)
    base_model = ModelCls.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=False,
    )
    sft_model = ModelCls.from_pretrained(
        sft_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=False,
    )

    n_total = 0
    n_blended = 0
    one_minus = 1.0 - alpha
    with torch.no_grad():
        base_params = list(base_model.named_parameters())
        sft_params = list(sft_model.named_parameters())
        assert len(base_params) == len(sft_params), f"Param count mismatch: {len(base_params)} vs {len(sft_params)}"
        for (bn, bp), (sn, sp) in zip(base_params, sft_params):
            assert bn == sn, f"Param name mismatch: {bn} vs {sn}"
            assert bp.shape == sp.shape, f"Shape mismatch for {bn}: {bp.shape} vs {sp.shape}"
            n_total += 1
            if "visual" in bn or "vision_tower" in bn or "multi_modal_projector" in bn:
                continue
            merged = (one_minus * bp.data.float() + alpha * sp.data.float()).to(torch.bfloat16)
            bp.data.copy_(merged)
            n_blended += 1

    del sft_model
    output_dir.mkdir(parents=True, exist_ok=True)
    save_qwen35_checkpoint(base_model, tokenizer, str(output_dir))
    elapsed = round(time.time() - t0, 1)

    meta = {
        "base_model": base_model_path,
        "sft_model": sft_model_path,
        "alpha": alpha,
        "params_total": n_total,
        "params_blended": n_blended,
        "wall_time_s": elapsed,
    }
    (output_dir / "merge_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[wise-ft] Saved merged checkpoint (alpha={alpha:.2f}, blended={n_blended}/{n_total}) to {output_dir} in {elapsed:.1f}s", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="WiSE-FT merge between base and SFT Qwen3.5-4B checkpoints.")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--sft-model", type=str, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    merge_wise_ft(args.base_model, args.sft_model, args.alpha, args.output_dir)


if __name__ == "__main__":
    main()
