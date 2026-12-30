from pathlib import Path

import torch
from reasoning_from_scratch.qwen3 import (
    QWEN_CONFIG_06_B,
    Qwen3Model,
    Qwen3Tokenizer,
    download_qwen3_small,
)

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "qwen3"


def load_model_and_tokenizer(
    which_model: str,
    device: torch.device,
    use_compile: bool = False,
    model_dir: Path = MODEL_DIR,
) -> tuple[torch.nn.Module, Qwen3Tokenizer]:
    if which_model == "base":
        download_qwen3_small(kind="base", tokenizer_only=False, out_dir=model_dir)
        tokenizer_path = model_dir / "tokenizer-base.json"
        model_path = model_dir / "qwen3-0.6B-base.pth"
        tokenizer = Qwen3Tokenizer(tokenizer_file_path=tokenizer_path)
    elif which_model == "reasoning":
        download_qwen3_small(kind="reasoning", tokenizer_only=False, out_dir=model_dir)
        tokenizer_path = model_dir / "tokenizer-reasoning.json"
        model_path = model_dir / "qwen3-0.6B-reasoning.pth"
        tokenizer = Qwen3Tokenizer(
            tokenizer_file_path=tokenizer_path,
            apply_chat_template=True,
            add_generation_prompt=True,
            add_thinking=True,
        )
    else:
        raise ValueError(f"Unknown model kind: {which_model}")

    model = Qwen3Model(QWEN_CONFIG_06_B)
    model.load_state_dict(torch.load(model_path))
    model.to(device)

    if use_compile:
        torch._dynamo.config.allow_unspec_int_on_nn_module = True
        model = torch.compile(model)

    return model, tokenizer


def load_reasoning_tokenizer(
    model_dir: Path = MODEL_DIR,
) -> Qwen3Tokenizer:
    download_qwen3_small(kind="reasoning", tokenizer_only=True, out_dir=model_dir)
    tokenizer_path = model_dir / "tokenizer-reasoning.json"
    tokenizer = Qwen3Tokenizer(
        tokenizer_file_path=tokenizer_path,
        apply_chat_template=True,
        add_generation_prompt=True,
        add_thinking=True,
    )

    return tokenizer

