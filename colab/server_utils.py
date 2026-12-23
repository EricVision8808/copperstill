"""Lifecycle helpers for running Qwen4-35B-A3B teacher and BF16/quantized student via llama-server."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple


def _wait_for_health(host: str, port: int, timeout_s: int = 300, proc: Optional[subprocess.Popen] = None) -> None:
    url = f"http://{host}:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    print(f"[server] Ready at http://{host}:{port}")
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionResetError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s at {url}")


def _get_server_help(binary: Path) -> str:
    try:
        proc = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=15)
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def _flash_attn_args(help_text: str) -> List[str]:
    if "-fa" in help_text or "--flash-attn" in help_text:
        return ["-fa", "on"]
    return []


def ensure_teacher_gguf(
    repo_id: str,
    quant: str,
    cache_dir: Path,
) -> Path:
    """Download split GGUF shards for Qwen4-35B-A3B and return path to shard 1."""
    from huggingface_hub import snapshot_download

    target_dir = cache_dir / repo_id.replace("/", "__")
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[server] Ensuring {repo_id}:{quant} is downloaded to {target_dir}...")
    snapshot_download(
        repo_id=repo_id,
        allow_patterns=[f"{quant}/*"],
        local_dir=str(target_dir),
    )
    shards = sorted((target_dir / quant).glob("*.gguf"))
    if not shards:
        raise FileNotFoundError(f"No GGUF files found in {target_dir / quant}")
    print(f"[server] Found {len(shards)} shard(s); primary={shards[0].name}")
    return shards[0]


def ensure_bf16_gguf(
    hf_model_or_dir: str | Path,
    llama_cpp_dir: Path,
    out_gguf_path: Path,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Ensure a lossless BF16 GGUF exists for a HF repo ID or local checkpoint directory."""
    if out_gguf_path.exists() and out_gguf_path.stat().st_size > 1_000_000_000:
        print(f"[server] Reusing existing BF16 GGUF: {out_gguf_path} ({out_gguf_path.stat().st_size/1e9:.2f} GB)")
        return out_gguf_path

    model_str = str(hf_model_or_dir)
    local_dir = Path(model_str)
    if not local_dir.exists():
        from huggingface_hub import snapshot_download

        dl_base = cache_dir or (out_gguf_path.parent / "hf_downloads")
        local_dir = dl_base / model_str.replace("/", "__")
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"[server] Downloading {model_str} to {local_dir}...")
        snapshot_download(repo_id=model_str, local_dir=str(local_dir))

    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not converter.exists():
        raise FileNotFoundError(f"llama.cpp converter not found: {converter}")

    out_gguf_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[server] Converting {local_dir} -> {out_gguf_path} (lossless BF16)...")
    subprocess.run(
        [sys.executable, str(converter), str(local_dir), "--outtype", "bf16", "--outfile", str(out_gguf_path)],
        check=True,
    )
    print(f"[server] Created BF16 GGUF: {out_gguf_path} ({out_gguf_path.stat().st_size/1e9:.2f} GB)")
    return out_gguf_path


def start_teacher_server(
    llama_cpp_dir: Path,
    model_path: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    ctx_size: int = 32768,
    parallel: int = 8,
    gpu_layers: int = 99,
    log_path: Optional[Path] = None,
    timeout_s: int = 420,
    backend_sampling: bool = False,
) -> subprocess.Popen:
    """Launch llama-server for Qwen4-35B-A3B with CPU-RAM engram offload and Flash Attention."""
    binary = llama_cpp_dir / "build" / "bin" / "llama-server"
    if not binary.exists():
        raise FileNotFoundError(f"llama-server not found at {binary}")

    help_text = _get_server_help(binary)
    cmd: List[str] = [
        str(binary),
        "--model",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        str(gpu_layers),
        "-np",
        str(parallel),
        "-c",
        str(ctx_size),
    ]
    cmd.extend(_flash_attn_args(help_text))

    if "--load-mode" in help_text:
        cmd.extend(["--load-mode", "mmap"])
    if "--lazy-mode" in help_text:
        cmd.extend(["--lazy-mode", "on"])
    if backend_sampling and ("--backend-sampling" in help_text or "-bs" in help_text):
        cmd.append("--backend-sampling")

    cmd.extend([
        "-ot",
        "per_layer_token_embd=CPU",
        "--jinja",
        "--temp",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        "0.0",
    ])
    print(f"[server] Starting teacher llama-server: {' '.join(cmd)}")
    log_file = open(log_path, "w", encoding="utf-8") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_for_health(host, port, timeout_s=timeout_s, proc=proc)
    except Exception:
        stop_server(proc)
        raise
    return proc


def start_gguf_server(
    llama_cpp_dir: Path,
    model_path: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    ctx_size: int = 65536,
    parallel: int = 16,
    gpu_layers: int = 99,
    log_path: Optional[Path] = None,
    timeout_s: int = 240,
    backend_sampling: bool = False,
) -> subprocess.Popen:
    """Launch llama-server for fast parallel student/quantized GGUF evaluation."""
    binary = llama_cpp_dir / "build" / "bin" / "llama-server"
    if not binary.exists():
        raise FileNotFoundError(f"llama-server not found at {binary}")

    help_text = _get_server_help(binary)
    cmd: List[str] = [
        str(binary),
        "--model",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        str(gpu_layers),
        "-np",
        str(parallel),
        "-c",
        str(ctx_size),
    ]
    cmd.extend(_flash_attn_args(help_text))
    if backend_sampling and ("--backend-sampling" in help_text or "-bs" in help_text):
        cmd.append("--backend-sampling")
    cmd.append("--jinja")

    print(f"[server] Starting GGUF llama-server: {' '.join(cmd)}")
    log_file = open(log_path, "w", encoding="utf-8") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_for_health(host, port, timeout_s=timeout_s, proc=proc)
    except Exception:
        stop_server(proc)
        raise
    return proc


def stop_server(proc: subprocess.Popen, wait_s: int = 15) -> None:
    """Cleanly terminate llama-server process group so GPU VRAM is freed immediately."""
    if proc.poll() is not None:
        return
    print(f"[server] Stopping llama-server (pid={proc.pid})...")
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        proc.terminate()

    try:
        proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=5)
    time.sleep(2.0)
    print("[server] llama-server stopped and VRAM released.")
