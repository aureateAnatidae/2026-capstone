"""Where generated files go: an `artifacts/` directory next to the code that generates them."""

from pathlib import Path


def artifact_dir(module_file: str, *parts: str) -> Path:
    """`<directory of module_file>/artifacts/<parts>`; pass `__file__`. Created on first write."""
    return Path(module_file).resolve().parent.joinpath("artifacts", *parts)
