from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def get_hf_token(required: bool = False) -> str | None:
    """
    Reads Hugging Face token from .env or environment.

    Supported keys:
      HF_TOKEN
      HUGGINGFACE_TOKEN
      HUGGING_FACE_HUB_TOKEN

    Example .env:
      HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
    """
    env_path = Path(".env")

    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()

    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_TOKEN")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
    )

    if required and not token:
        raise RuntimeError(
            "Hugging Face token not found. Add one of these to your .env file:\n"
            "HF_TOKEN=your_token_here\n"
            "HUGGINGFACE_TOKEN=your_token_here\n"
            "HUGGING_FACE_HUB_TOKEN=your_token_here"
        )

    return token


def print_hf_token_status() -> None:
    token = get_hf_token(required=False)

    if token:
        print("Hugging Face token found in .env/environment.")
    else:
        print(
            "Hugging Face token not found. Public datasets may still work, "
            "but gated/private datasets can fail."
        )