"""Probe the current Python runtime and installed MLX package versions."""

from importlib import metadata
import json
import platform
import sys


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ""


def main() -> None:
    payload = {
        "python_version": platform.python_version(),
        "arch": platform.machine(),
        "mlx_version": _pkg_version("mlx"),
        "mlx_lm_version": _pkg_version("mlx-lm"),
        "hf_hub_version": _pkg_version("huggingface-hub"),
        "transformers_version": _pkg_version("transformers"),
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
