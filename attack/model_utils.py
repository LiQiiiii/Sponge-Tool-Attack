import importlib.util
from typing import Tuple

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def _ensure_accelerate_available() -> None:
    if importlib.util.find_spec("accelerate") is not None:
        return

    raise RuntimeError(
        "Loading Qwen3-VL with device_map='auto' requires the `accelerate` package. "
        "Install it with `pip install accelerate` or rerun `pip install -r requirements.txt`."
    )


def load_qwen3_vl_model_and_processor(
    model_name: str,
) -> Tuple[Qwen3VLForConditionalGeneration, AutoProcessor]:
    _ensure_accelerate_available()

    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
        processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Qwen3-VL model `{model_name}`. "
            "Please check that the model path is reachable, the installed "
            "Transformers version supports Qwen3-VL, and the machine has enough "
            "CPU/GPU memory for the requested model."
        ) from exc

    return model, processor
