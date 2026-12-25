"""探测当前 Python 运行时、MLX 以及 PyTorch GPU 后端的包版本与可用状态。

性能约束：先通过 importlib.metadata 检查包元数据；未安装 torch 时绝不执行 import torch，
确保 macOS MLX 环境探测保持毫秒级响应。
"""

from importlib import metadata
import json
import platform
import sys
from typing import Any, Dict, List


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ""


def probe_torch_backend() -> Dict[str, Any]:
    """探测 torch / CUDA / XPU / ROCm / DirectML 可用状态与设备名称。"""
    result: Dict[str, Any] = {
        "cuda_available": False,
        "xpu_available": False,
        "dml_available": False,
        "rocm_version": "",
        "device_name": "",
        "backend_error": "",
    }
    errors: List[str] = []

    try:
        import torch  # type: ignore
    except Exception as exc:
        result["backend_error"] = f"{type(exc).__name__}: {exc}"
        return result

    try:
        version_obj = getattr(torch, "version", None)
        hip_ver = getattr(version_obj, "hip", None) if version_obj is not None else None
        result["rocm_version"] = str(hip_ver) if hip_ver else ""
    except Exception as exc:
        errors.append(f"rocm_version: {type(exc).__name__}: {exc}")

    try:
        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and bool(cuda_mod.is_available()):
            result["cuda_available"] = True
            try:
                result["device_name"] = str(cuda_mod.get_device_name(0) or "")
            except Exception as exc:
                errors.append(f"cuda_device_name: {type(exc).__name__}: {exc}")
    except Exception as exc:
        errors.append(f"cuda: {type(exc).__name__}: {exc}")

    try:
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and bool(xpu_mod.is_available()):
            result["xpu_available"] = True
            if not result["device_name"]:
                try:
                    result["device_name"] = str(xpu_mod.get_device_name(0) or "")
                except Exception as exc:
                    errors.append(f"xpu_device_name: {type(exc).__name__}: {exc}")
    except Exception as exc:
        errors.append(f"xpu: {type(exc).__name__}: {exc}")

    if _pkg_version("torch-directml"):
        try:
            import torch_directml  # type: ignore

            if bool(torch_directml.is_available()):
                result["dml_available"] = True
                if not result["device_name"]:
                    try:
                        if hasattr(torch_directml, "device_name"):
                            result["device_name"] = str(torch_directml.device_name(0) or "")
                        else:
                            result["device_name"] = "DirectML"
                    except Exception as exc:
                        result["device_name"] = "DirectML"
                        errors.append(f"dml_device_name: {type(exc).__name__}: {exc}")
        except Exception as exc:
            errors.append(f"directml: {type(exc).__name__}: {exc}")

    if errors:
        result["backend_error"] = "; ".join(errors)
    return result


def main() -> None:
    torch_version = _pkg_version("torch")
    payload: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "arch": platform.machine(),
        "mlx_version": _pkg_version("mlx"),
        "mlx_lm_version": _pkg_version("mlx-lm"),
        "hf_hub_version": _pkg_version("huggingface-hub"),
        "transformers_version": _pkg_version("transformers"),
        "torch_version": torch_version,
        "cuda_available": False,
        "xpu_available": False,
        "dml_available": False,
        "rocm_version": "",
        "bitsandbytes_version": _pkg_version("bitsandbytes"),
        "peft_version": _pkg_version("peft"),
        "trl_version": _pkg_version("trl"),
        "gguf_version": _pkg_version("gguf"),
        "device_name": "",
        "backend_error": "",
    }
    # 仅在元数据确认已安装 torch 时才执行导入，避免 macOS 探测变慢或误加载。
    if torch_version:
        payload.update(probe_torch_backend())

    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
