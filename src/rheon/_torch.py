"""What this package uses of CuPy, for machines on which only Torch is installed.

Arrays live in tensors, so Torch owns all memory. The same kernels are compiled by NVRTC, which every CUDA build of Torch brings along, and started through the
driver on the current stream of Torch. `device.cuda_array` returns this module in the place of CuPy.
"""
from __future__ import annotations

from contextlib import nullcontext
import ctypes
from functools import lru_cache
from glob import glob
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

# How numbers are stored. Torch has few operations on unsigned ones, so they are kept in signed ones of the same size.
STORED = {np.dtype(kind): stored for kind, stored in (
    ("f8", torch.float64), ("f4", torch.float32), ("i8", torch.int64), ("u8", torch.int64), ("i4", torch.int32), ("u4", torch.int32), ("i2", torch.int16),
    ("u2", torch.int16), ("i1", torch.int8), ("u1", torch.uint8), ("?", torch.bool))}
int16, int32, int64, uint8, uint32, uint64, float32, float64 = np.int16, np.int32, np.int64, np.uint8, np.uint32, np.uint64, np.float32, np.float64


# ---- the compiler and the driver

def _library(names, folders=()):
    load = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
    found = [path for folder in folders for name in names for path in sorted(glob(os.path.join(folder, name))) if "builtins" not in path]
    for name in (*found, *(name.replace("*", "") for name in names)):
        try:
            return load(name)
        except OSError:
            pass
    raise ImportError(f"{names[0]} not found")


@lru_cache(None)
def _nvrtc():
    version, windows = torch.version.cuda.split(".")[0], sys.platform == "win32"
    home = os.path.dirname(os.path.dirname(torch.__file__))
    folders = os.path.join(home, "torch", "lib"), os.path.join(home, "nvidia", "*", "bin" if windows else "lib")
    return _library((f"nvrtc64_{version}*.dll",) if windows else (f"libnvrtc*.so.{version}*", "libnvrtc.so"), folders)


@lru_cache(None)
def _driver():
    return _library(("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so"))


def _checked(code):
    if code:
        text = ctypes.c_char_p()
        _driver().cuGetErrorString(code, ctypes.byref(text))
        raise (torch.cuda.OutOfMemoryError if code == 2 else RuntimeError)((text.value or b"").decode() or f"CUDA error {code}")


@lru_cache(None)
def _context(device):
    """The context in which Torch works on a device."""
    torch.cuda.init()
    handle, context = ctypes.c_int(), ctypes.c_void_p()
    _checked(_driver().cuDeviceGet(ctypes.byref(handle), device))
    _checked(_driver().cuDevicePrimaryCtxRetain(ctypes.byref(context), handle))
    return context


def _compiled(code, options):
    """A program for the present device."""
    lib, handle = _nvrtc(), ctypes.c_void_p()
    if lib.nvrtcCreateProgram(ctypes.byref(handle), code.encode(), b"kernels.cu", 0, None, None):
        raise RuntimeError("The CUDA compiler does not start")
    try:
        options = [o.encode() for o in (*options, f"--gpu-architecture=sm_{Device().compute_capability}", "-ftz=true")]
        failed, size = lib.nvrtcCompileProgram(handle, len(options), (ctypes.c_char_p * len(options))(*options)), ctypes.c_size_t()
        if failed:
            lib.nvrtcGetProgramLogSize(handle, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(handle, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        lib.nvrtcGetCUBINSize(handle, ctypes.byref(size))
        image = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetCUBIN(handle, image)
        return image
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(handle))


class RawModule:
    def __init__(self, *, code, options=()):
        self.image, self.device, self.handle = _compiled(code, options), torch.cuda.current_device(), ctypes.c_void_p()
        _checked(_driver().cuCtxSetCurrent(_context(self.device)))
        _checked(_driver().cuModuleLoadData(ctypes.byref(self.handle), self.image))

    def compile(self):
        """It is."""

    def get_function(self, name):
        return _Kernel(self, name)


class _Kernel:
    def __init__(self, module, name):
        self.module, self.handle = module, ctypes.c_void_p()
        _checked(_driver().cuModuleGetFunction(ctypes.byref(self.handle), module.handle, name.encode()))

    def __call__(self, grid, block, args):
        values = (ctypes.c_uint64 * len(args))()
        start = ctypes.addressof(values)
        for i, a in enumerate(args):
            if isinstance(a, ndarray):
                values[i] = a.t.data_ptr()
            else:
                data = np.asarray(a).tobytes()
                ctypes.memmove(start + 8 * i, data, len(data))
        places = (ctypes.c_void_p * len(args))(*range(start, start + 8 * len(args), 8))
        shape = [ctypes.c_uint(int(size)) for size in (*grid, *(1,) * (3 - len(grid)), *block, *(1,) * (3 - len(block)))]
        _checked(_driver().cuCtxSetCurrent(_context(self.module.device)))
        _checked(_driver().cuLaunchKernel(self.handle, *shape, 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), places, None))


# ---- arrays

class ndarray:
    """A tensor that behaves like an array, as far as this package asks for it."""

    __slots__ = ("t", "dtype")

    def __init__(self, t, dtype):
        self.t, self.dtype = t, np.dtype(dtype)

    shape = property(lambda self: tuple(self.t.shape))
    ndim = property(lambda self: self.t.ndim)
    size = property(lambda self: self.t.numel())
    itemsize = property(lambda self: self.t.element_size())
    nbytes = property(lambda self: self.size * self.itemsize)
    strides = property(lambda self: tuple(s * self.itemsize for s in self.t.stride()))
    flags = property(lambda self: SimpleNamespace(c_contiguous=self.t.is_contiguous()))
    data = property(lambda self: SimpleNamespace(ptr=self.t.data_ptr()))
    __cuda_array_interface__ = property(lambda self: dict(shape=self.shape, typestr=self.dtype.str, data=(self.t.data_ptr(), False), strides=self.strides, version=3))

    def __len__(self):
        return self.t.shape[0]

    def __iter__(self):
        return (ndarray(row, self.dtype) for row in self.t)

    def __getitem__(self, key):
        return ndarray(self.t[key], self.dtype)

    def get(self):
        return self.t.cpu().numpy().view(self.dtype)

    def set(self, source, stream=None):
        """Both are contiguous. The source stays as it is until the stream has been waited for."""
        _checked(_driver().cuCtxSetCurrent(_context(self.t.get_device())))
        _checked(_driver().cuMemcpyHtoDAsync_v2(ctypes.c_uint64(self.t.data_ptr()), ctypes.c_void_p(source.ctypes.data), ctypes.c_size_t(source.nbytes),
                                                ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)))

    def fill(self, value):
        self.t.fill_(value)

    def copy(self):
        return ndarray(self.t.clone(memory_format=torch.contiguous_format), self.dtype)

    def reshape(self, *shape):
        return ndarray(self.t.reshape(*shape), self.dtype)

    def sort(self):
        self.t.copy_(sort(self).t)


def empty(shape, dtype=float64):
    return ndarray(torch.empty(shape, dtype=STORED[np.dtype(dtype)], device="cuda"), dtype)


def zeros(shape, dtype=float64):
    return ndarray(torch.zeros(shape, dtype=STORED[np.dtype(dtype)], device="cuda"), dtype)


def empty_like(a):
    return empty(a.shape, a.dtype)


def ascontiguousarray(a, dtype):
    return ndarray(a.t.to(STORED[np.dtype(dtype)]).contiguous(), dtype)


def _turned(a):
    """Unsigned numbers are stored in signed ones. With the first bit turned these are in the right order."""
    return a.t ^ torch.iinfo(a.t.dtype).min if a.dtype.kind == "u" and a.t.dtype.is_signed else a.t


def sort(a):
    return ndarray(_turned(ndarray(torch.sort(_turned(a)).values, a.dtype)), a.dtype)


def argsort(a):
    return ndarray(torch.argsort(_turned(a), stable=True), int64)


def add_product(out, scale, a, c):
    """out := scale out + a c"""
    torch.addmm(out.t, a.t, c.t, beta=scale, out=out.t)


def triangle(work):
    """R of the QR factorization of a table that has a row for every column."""
    return np.triu(torch.geqrf(work.t.T)[0][:len(work)].cpu().numpy())


# ---- the device

def is_available():
    try:
        return torch.cuda.is_available() and torch.version.cuda is not None and bool(_nvrtc()) and bool(_driver())
    except ImportError:
        return False


class Device:
    def __init__(self, number=None):
        self.id = torch.cuda.current_device() if number is None else number

    @property
    def compute_capability(self):
        return "%d%d" % torch.cuda.get_device_capability(self.id)

    def __enter__(self):
        self.within = torch.cuda.device(self.id)
        self.within.__enter__()
        return self

    def __exit__(self, *error):
        self.within.__exit__(*error)


class MemoryPool:
    """Torch keeps what was freed and hands it out again."""

    malloc = None

    def free_all_blocks(self):
        """Not now."""

    def used_bytes(self):
        return 0


cuda = SimpleNamespace(
    Device=Device, MemoryPool=MemoryPool, using_allocator=lambda malloc: nullcontext(), get_current_stream=lambda: torch.cuda.current_stream(),
    memory=SimpleNamespace(OutOfMemoryError=torch.cuda.OutOfMemoryError),
    runtime=SimpleNamespace(is_hip=False))
