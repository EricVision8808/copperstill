"""Merge PEFT adapter (optional), convert BF16->GGUF, quantize Q4_K_M/Q6_K/Q8_0, and verify <3.5 GB."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab.server_utils import start_gguf_server, stop_server
from eval.run_eval import run_eval


def merge_if_adapter(model_path: str, adapter_path: Optional[str], out_bf16_dir: Path) -> Path:
    if not adapter_path:
        return Path(model_path)

    from peft import PeftModel
    from train.model_utils import load_qwen35_model_and_tokenizer, save_qwen35_checkpoint

    print(f"[quant] Merging adapter {adapter_path} into {model_path}...")
    base_model, tokenizer = load_qwen35_model_and_tokenizer(model_path, for_training=False)
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    merged = peft_model.merge_and_unload()
    save_qwen35_checkpoint(merged, tokenizer, str(out_bf16_dir))
    print(f"[quant] Merged BF16 checkpoint written to {out_bf16_dir}")
    return out_bf16_dir


def convert_and_quantize(
    bf16_dir: Path,
    llama_cpp_dir: Path,
    output_dir: Path,
    formats: List[str],
    max_q4_gb: float = 3.5,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantizer = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not converter.exists():
        raise FileNotFoundError(f"llama.cpp converter not found: {converter}")
    if not quantizer.exists():
        raise FileNotFoundError(f"llama-quantize binary not found: {quantizer}")

    bf16_gguf = output_dir / "copperstill-BF16.gguf"
    if not bf16_gguf.exists():
        print(f"[quant] Converting {bf16_dir} -> {bf16_gguf}...")
        subprocess.run(
            [sys.executable, str(converter), str(bf16_dir), "--outtype", "bf16", "--outfile", str(bf16_gguf)],
            check=True,
        )

    report: Dict[str, Any] = {
        "bf16_dir": str(bf16_dir),
        "bf16_gguf_gb": round(bf16_gguf.stat().st_size / 1e9, 3),
        "quants": {},
    }

    for fmt in formats:
        out_file = output_dir / f"copperstill-{fmt}.gguf"
        print(f"[quant] Quantizing {bf16_gguf.name} -> {out_file.name} ({fmt})...")
        subprocess.run([str(quantizer), str(bf16_gguf), str(out_file), fmt], check=True)
        size_gb = out_file.stat().st_size / 1e9
        report["quants"][fmt] = {"path": str(out_file), "size_gb": round(size_gb, 3)}
        print(f"[quant] Created {out_file.name}: {size_gb:.3f} GB")

    # Hard assertion: Q4_K_M must comfortably fit on a 16 GB laptop (< 3.5 GB)
    if "Q4_K_M" in report["quants"]:
        q4_gb = float(report["quants"]["Q4_K_M"]["size_gb"])
        if q4_gb >= max_q4_gb:
            raise AssertionError(f"Q4_K_M size {q4_gb:.3f} GB exceeds limit of {max_q4_gb:.2f} GB!")
        report["q4_fits_16gb_laptop"] = True
        print(f"[quant] PASS: Q4_K_M is {q4_gb:.3f} GB (< {max_q4_gb:.2f} GB target).")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge, convert to GGUF, quantize, and sanity-eval Q4_K_M.")
    parser.add_argument("--model", type=str, required=True, help="BF16 HF checkpoint directory.")
    parser.add_argument("--adapter", type=str, default=None, help="Optional LoRA adapter directory to merge first.")
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", default=["Q4_K_M", "Q6_K", "Q8_0"])
    parser.add_argument("--max-q4-gb", type=float, default=3.5)
    parser.add_argument("--bf16-eval-summary", type=Path, default=None)
    parser.add_argument("--sanity-eval-limit", type=int, default=50)
    parser.add_argument("--skip-sanity-eval", action="store_true")
    parser.add_argument("--report-path", type=Path, default=Path("results/quantization_report.json"))
    args = parser.parse_args()

    merged_dir = merge_if_adapter(args.model, args.adapter, args.output_dir / "merged_bf16")
    report = convert_and_quantize(
        bf16_dir=merged_dir,
        llama_cpp_dir=args.llama_cpp_dir,
        output_dir=args.output_dir,
        formats=args.formats,
        max_q4_gb=args.max_q4_gb,
    )

    if not args.skip_sanity_eval and "Q4_K_M" in report["quants"]:
        q4_path = Path(report["quants"]["Q4_K_M"]["path"])
        proc = None
        try:
            proc = start_gguf_server(llama_cpp_dir=args.llama_cpp_dir, model_path=q4_path, port=8000)
            q4_summary = run_eval(
                benchmarks=["humaneval_plus", "mbpp_plus", "math500", "gsm8k", "tool_eval_50"],
                output_dir=args.report_path.parent / "eval_q4_k_m",
                base_url="http://127.0.0.1:8000/v1",
                model_name="copperstill-Q4_K_M",
                temperature=0.6,
                max_tokens=4096,
                concurrency=4,
                limit=args.sanity_eval_limit,
            )
            report["q4_sanity_eval"] = q4_summary

            if args.bf16_eval_summary and args.bf16_eval_summary.exists():
                with open(args.bf16_eval_summary, "r", encoding="utf-8") as f:
                    bf16_summary = json.load(f)
                report["quant_drop_macro_pts"] = round(
                    float(q4_summary["macro_avg_pct"]) - float(bf16_summary.get("macro_avg_pct", 0.0)),
                    2,
                )
        finally:
            if proc is not None:
                stop_server(proc)

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[quant] Report saved to {args.report_path}")


if __name__ == "__main__":
    main()
