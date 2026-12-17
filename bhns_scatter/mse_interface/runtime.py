"""Explicit MSE wrapper/library selection without modifying Python's search path."""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class MSERuntime:
    variant: str
    directory: str
    wrapper_sha256: str
    library_sha256: str

    def __post_init__(self):
        if self.variant not in ("hpreece", "hammers"):
            raise ValueError("MSE variant must be 'hpreece' or 'hammers'")
        if not Path(self.directory).is_absolute():
            raise ValueError("Resolved MSE runtime directory must be absolute")

    @classmethod
    def inspect(cls, variant: str, directory: Path) -> "MSERuntime":
        directory = directory.resolve()
        wrapper, library = directory / "mse.py", directory / "libmse.so"
        if not wrapper.is_file() or not library.is_file():
            raise FileNotFoundError(
                f"MSE runtime requires mse.py and prebuilt libmse.so in {directory}. "
                "Use python -m bhns_scatter.mse_interface.prepare to build an isolated "
                "runtime, then select its directory; workers never compile or fall back."
            )
        runtime = cls(variant, str(directory), file_digest(wrapper), file_digest(library))
        runtime.load()
        return runtime

    def verify(self) -> None:
        for name, expected in (("mse.py", self.wrapper_sha256), ("libmse.so", self.library_sha256)):
            path = Path(self.directory) / name
            if not path.is_file() or file_digest(path) != expected:
                raise ValueError(f"MSE runtime changed: {path}; regenerate the workload")

    def load(self):
        self.verify()
        module = _load_wrapper(self.directory, self.wrapper_sha256)
        if not all(hasattr(module, name) for name in ("MSE", "Particle", "Tools")):
            raise ImportError(f"Not an MSE stellar-evolution wrapper: {self.directory}")
        for name in ("add_particles", "evolve_model", "reset", "log"):
            if not hasattr(module.MSE, name):
                raise ImportError(f"Selected MSE lacks required MSE.{name}")
        if not hasattr(module.Tools, "create_fully_nested_multiple"):
            raise ImportError("Selected MSE lacks nested-multiple construction")
        return module


@lru_cache(maxsize=None)
def _load_wrapper(directory: str, digest: str):
    path = Path(directory) / "mse.py"
    spec = importlib.util.spec_from_file_location(f"_bhns_mse_{digest}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MSE wrapper {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_active_library: tuple[str, str] | None = None


def activate_library(path: Path) -> None:
    """Native MSE has process-global state; never mix implementations in a worker."""
    global _active_library
    identity = (str(path.resolve()), file_digest(path))
    if _active_library is not None and _active_library != identity:
        raise RuntimeError("A different MSE library was used in this process; start a fresh worker")
    _active_library = identity
