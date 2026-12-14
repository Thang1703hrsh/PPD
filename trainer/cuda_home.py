"""Lets DeepSpeed be imported on a machine without the CUDA toolkit.

DeepSpeed asks nvcc for its version when it is imported, and fails when there is none. Transformers, PEFT and
Accelerate import DeepSpeed as soon as it is installed, so every run would fail. Nothing here is compiled, so a script
that answers the question is enough. Import this module before those libraries. A machine with nvcc is left alone.
"""
import os
import shutil
from pathlib import Path


def find():
    """The folder that torch takes for the toolkit, see _find_cuda_home in torch.utils.cpp_extension."""
    home, compiler = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"), shutil.which("nvcc")
    return Path(home or (Path(compiler).parents[1] if compiler else "/usr/local/cuda"))


if not os.access(find() / "bin/nvcc", os.X_OK):
    own = Path(__file__).resolve().parent / "cuda"
    script = own / "bin/nvcc"
    if not os.access(script, os.X_OK):  # the repository was copied without permissions
        script.chmod(0o755)
    os.environ["CUDA_HOME"] = str(own)
