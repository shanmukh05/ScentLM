"""Environment loader that safely maps .env.local keys for HF, Modal, and W&B."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def load_project_env(env_file: str | Path | None = None) -> dict[str, str]:
    """Load .env.local and normalize Modal/HF/W&B environment variables."""
    root = find_project_root()
    path = Path(env_file) if env_file else root / ".env.local"
    if path.exists():
        load_dotenv(path, override=False)

    # Map TUNELM_MODAL_KEY / TUNELM_MODAL_SECRET -> standard Modal CLI env vars ONLY if ak-/as- CLI format
    # (wk-/ws- are Modal Proxy Auth keys; standard CLI auth falls back to ~/.modal.toml)
    if (
        not os.environ.get("MODAL_TOKEN_ID")
        and os.environ.get("TUNELM_MODAL_KEY", "").startswith("ak-")
    ):
        os.environ["MODAL_TOKEN_ID"] = os.environ["TUNELM_MODAL_KEY"]
    if (
        not os.environ.get("MODAL_TOKEN_SECRET")
        and os.environ.get("TUNELM_MODAL_SECRET", "").startswith("as-")
    ):
        os.environ["MODAL_TOKEN_SECRET"] = os.environ["TUNELM_MODAL_SECRET"]

    # Map HF_TOKEN -> HUGGING_FACE_HUB_TOKEN as well for older libs
    if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

    if not os.environ.get("WANDB_PROJECT"):
        os.environ["WANDB_PROJECT"] = "scentlm"

    return {
        "has_hf_token": str(bool(os.environ.get("HF_TOKEN"))),
        "has_modal_token": str(
            bool(os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"))
        ),
        "has_wandb_key": str(bool(os.environ.get("WANDB_API_KEY"))),
        "wandb_project": os.environ.get("WANDB_PROJECT", "scentlm"),
    }
