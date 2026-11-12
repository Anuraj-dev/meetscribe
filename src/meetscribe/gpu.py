"""Make pip-installed cuBLAS/cuDNN visible to CTranslate2 (faster-whisper).

CTranslate2 dlopens libcublas.so.12 / libcudnn*.so.9 by soname. The pip wheels put them
inside site-packages, which the loader doesn't search, so preload them RTLD_GLOBAL.
Call `preload_cuda_libs()` before the first `faster_whisper` import.
"""

from __future__ import annotations

import ctypes
import glob
import os

_done = False


def preload_cuda_libs() -> None:
    global _done
    if _done:
        return
    _done = True
    try:
        import nvidia.cublas
        import nvidia.cudnn
    except ImportError:
        return
    for mod in (nvidia.cublas, nvidia.cudnn):
        libdir = os.path.join(list(mod.__path__)[0], "lib")
        for path in sorted(glob.glob(os.path.join(libdir, "lib*.so*"))):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
