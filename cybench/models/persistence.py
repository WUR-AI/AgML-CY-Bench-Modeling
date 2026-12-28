"""Symmetric pickle save/load helpers for tabular CY-Bench models."""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any


def pickle_path(model_path: str | Path, name: str) -> Path:
    """Resolve the pickle file path for save/load.

    A path ending in ``.pkl`` is treated as a file. Otherwise ``model_path`` is
    treated as a directory and ``{name}.pkl`` is appended.
    """
    path = Path(model_path)
    if path.suffix == ".pkl":
        return path
    return path / f"{name}.pkl"


def save_pickle(obj: Any, model_path: str | Path, name: str) -> None:
    path = pickle_path(model_path, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


class _CpuTorchUnpickler(pickle.Unpickler):
    """Reload pickled CUDA tensors onto CPU when this machine has no GPU."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch.storage" and name == "_load_from_bytes":
            import torch

            def _load_cpu(raw: bytes) -> Any:
                return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)

            return _load_cpu
        return super().find_class(module, name)


def _cuda_is_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _remap_cuda_argument(value: Any, original_device: Any) -> Any:
    if isinstance(value, str) and value.startswith("cuda"):
        return "cpu"
    if isinstance(value, original_device) and value.type == "cuda":
        return original_device("cpu")
    return value


def load_pickle(model_path: str | Path, name: str) -> Any:
    with open(pickle_path(model_path, name), "rb") as handle:
        if _cuda_is_available():
            return pickle.load(handle)
        # TabICL restores ``device="cuda"`` and then calls ``model.to(device)``
        # inside ``__setstate__``, before we can rewrite the loaded object.
        # Import it first: its config records ``torch.device`` as a type, and
        # that check breaks if the name is already a function.
        try:
            import tabicl._model.inference_config  # noqa: F401
            import tabicl._sklearn.base  # noqa: F401
        except ImportError:
            pass
        import torch

        original_device = torch.device
        original_to = torch.nn.Module.to

        def device_on_cpu(*args: Any, **kwargs: Any) -> Any:
            resolved = original_device(*args, **kwargs)
            if getattr(resolved, "type", None) == "cuda":
                return original_device("cpu")
            return resolved

        def module_to_cpu(module: Any, *args: Any, **kwargs: Any) -> Any:
            if args:
                args = (_remap_cuda_argument(args[0], original_device), *args[1:])
            if "device" in kwargs:
                kwargs["device"] = _remap_cuda_argument(kwargs["device"], original_device)
            return original_to(module, *args, **kwargs)

        torch.device = device_on_cpu  # type: ignore[misc]
        torch.nn.Module.to = module_to_cpu  # type: ignore[method-assign]
        try:
            return _CpuTorchUnpickler(handle).load()
        finally:
            torch.device = original_device  # type: ignore[misc]
            torch.nn.Module.to = original_to  # type: ignore[method-assign]
