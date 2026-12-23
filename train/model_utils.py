"""Safe Qwen3.5-4B model loading, vision-tower freezing, and hybrid DeltaNet LoRA discovery."""

from __future__ import annotations

from typing import List, Tuple

# Default fallback list covering both Gated DeltaNet linear attention and full attention + MLP.
DEFAULT_QWEN35_LINEAR_TARGETS = [
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_qwen35_model_and_tokenizer(
    model_name_or_path: str,
    for_training: bool = True,
    gradient_checkpointing: bool = True,
) -> Tuple[object, object]:
    """Load Qwen3.5-4B using ``Qwen3_5ForConditionalGeneration`` (NEVER AutoModelForCausalLM).

    Preserving the multimodal wrapper keeps checkpoint keys at
    ``model.language_model.layers.*`` + ``model.visual.*``, ensuring full
    compatibility with vLLM and llama.cpp's ``convert_hf_to_gguf.py``.
    """
    import torch
    from transformers import AutoTokenizer

    try:
        from transformers import Qwen3_5ForConditionalGeneration as ModelCls
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelCls

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = ModelCls.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto" if not for_training else None,
        trust_remote_code=False,
    )

    if for_training:
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
        freeze_vision_tower(model)
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    return model, tokenizer


def freeze_vision_tower(model: object) -> int:
    """Freeze all vision encoder parameters for text-only distillation."""
    frozen = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision_tower" in name or "multi_modal_projector" in name:
            param.requires_grad = False
            frozen += param.numel()
    return frozen


def get_qwen35_lora_target_modules(model: object) -> List[str]:
    """Discover all ``nn.Linear`` leaf names inside ``model.language_model``.

    Explicitly includes Gated DeltaNet linear-attention projections
    (``in_proj_qkv``, ``in_proj_z``, ``in_proj_b``, ``in_proj_a``, ``out_proj``)
    alongside standard attention and MLP projections.
    """
    import torch.nn as nn

    found = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if "visual" in name or "vision_tower" in name or "lm_head" in name:
            continue
        if "language_model" in name or "layers." in name:
            leaf = name.split(".")[-1]
            found.add(leaf)

    if not found:
        return list(DEFAULT_QWEN35_LINEAR_TARGETS)
    return sorted(found)


def save_qwen35_checkpoint(model: object, tokenizer: object, output_dir: str) -> None:
    """Save clean BF16 ``Qwen3_5ForConditionalGeneration`` weights and tokenizer."""
    from pathlib import Path

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))
