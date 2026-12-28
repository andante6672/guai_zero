"""Logical CPU discovery and affinity for Linux and single-group 64-bit Windows."""
from contextlib import contextmanager, suppress
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import struct
import sys

PERF_DEVICES = Path("/sys/bus/event_source/devices")
_CPU_SET_HEADER = struct.Struct("<II")
_CPU_SET_FIELDS = struct.Struct("<IIIH6B")


def parse_cpu_list(text: str) -> frozenset[int]:
    """Parse Linux-style CPU lists such as 0-3,8,10-11."""
    cpus = set()
    for part in text.strip().split(","):
        first, dash, last = part.strip().partition("-")
        low = int(first)
        high = int(last) if dash else low
        if not 0 <= low <= high:
            raise ValueError("Invalid CPU range")
        cpus.update(range(low, high + 1))
    return frozenset(cpus)


def _windows_cpu_classes(data: bytes) -> dict[int, int]:
    classes = {}
    offset = 0
    while offset < len(data):
        if len(data) - offset < _CPU_SET_HEADER.size:
            raise OSError("Truncated Windows CPU Set header")
        size, kind = _CPU_SET_HEADER.unpack_from(data, offset)
        if size < _CPU_SET_HEADER.size or offset + size > len(data):
            raise OSError("Invalid Windows CPU Set record")
        if kind == 0:  # CpuSetInformation
            if size < _CPU_SET_FIELDS.size:
                raise OSError("Truncated Windows CPU Set record")
            _, _, _, group, cpu, _, _, _, efficiency, flags = _CPU_SET_FIELDS.unpack_from(data, offset)
            allocated_elsewhere = flags & 0b010 and not flags & 0b100
            if group == 0 and not allocated_elsewhere:
                classes[cpu] = efficiency
        offset += size
    return classes


class _WindowsAffinity:
    def __init__(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        group_count = kernel.GetActiveProcessorGroupCount
        group_count.argtypes = []
        group_count.restype = wintypes.WORD
        if ctypes.sizeof(ctypes.c_size_t) != 8 or group_count() != 1:
            raise OSError("Hybrid affinity requires 64-bit Windows with one processor group")
        current_process = kernel.GetCurrentProcess
        current_process.argtypes = []
        current_process.restype = wintypes.HANDLE
        self.process = current_process()
        mask_pointer = ctypes.POINTER(ctypes.c_size_t)
        self.get_mask = kernel.GetProcessAffinityMask
        self.get_mask.argtypes = [wintypes.HANDLE, mask_pointer, mask_pointer]
        self.get_mask.restype = wintypes.BOOL
        self.set_mask = kernel.SetProcessAffinityMask
        self.set_mask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        self.set_mask.restype = wintypes.BOOL
        self.get_sets = kernel.GetSystemCpuSetInformation
        self.get_sets.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG),
                                  wintypes.HANDLE, wintypes.ULONG]
        self.get_sets.restype = wintypes.BOOL

    def affinity(self) -> frozenset[int]:
        process = ctypes.c_size_t()
        system = ctypes.c_size_t()
        if not self.get_mask(self.process, ctypes.byref(process), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        return frozenset(cpu for cpu in range(process.value.bit_length()) if process.value & (1 << cpu))

    def set_affinity(self, cpus: frozenset[int]) -> None:
        if not self.set_mask(self.process, sum(1 << cpu for cpu in cpus)):
            raise ctypes.WinError(ctypes.get_last_error())

    def classes(self) -> dict[int, int]:
        length = wintypes.ULONG()
        if not self.get_sets(None, 0, ctypes.byref(length), self.process, 0):
            error = ctypes.get_last_error()
            if error != 122:  # ERROR_INSUFFICIENT_BUFFER
                raise ctypes.WinError(error)
        if not length.value:
            return {}
        data = ctypes.create_string_buffer(length.value)
        if not self.get_sets(data, len(data), ctypes.byref(length), self.process, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        return _windows_cpu_classes(data.raw[:length.value])


def available_cpus() -> frozenset[int]:
    if sys.platform == "linux":
        return frozenset(os.sched_getaffinity(0))
    if sys.platform == "win32":
        return _WindowsAffinity().affinity()
    raise OSError("Explicit P/E affinity is unavailable on this platform")


def detect_cpu_pools(available: frozenset[int]) -> tuple[frozenset[int], frozenset[int]]:
    if sys.platform == "linux":
        p_cpus = parse_cpu_list((PERF_DEVICES / "cpu_core" / "cpus").read_text()) & available
        e_cpus = parse_cpu_list((PERF_DEVICES / "cpu_atom" / "cpus").read_text()) & available
        return p_cpus, e_cpus
    if sys.platform == "win32":
        classes = _WindowsAffinity().classes()
        eligible = {cpu: classes[cpu] for cpu in available if cpu in classes}
        if not eligible:
            return frozenset(), frozenset()
        highest = max(eligible.values())
        return (frozenset(cpu for cpu, level in eligible.items() if level == highest),
                frozenset(cpu for cpu, level in eligible.items() if level < highest))
    raise OSError("P/E topology is unavailable on this platform")


def _linux_other_threads() -> list[int]:
    return [int(task.name) for task in Path("/proc/self/task").iterdir()
            if int(task.name) != os.getpid()]


def pin_process(cpus: frozenset[int]) -> None:
    if sys.platform == "win32":
        _WindowsAffinity().set_affinity(cpus)
    elif sys.platform == "linux":
        os.sched_setaffinity(0, cpus)
        for tid in _linux_other_threads():
            with suppress(ProcessLookupError):
                os.sched_setaffinity(tid, cpus)
        if os.sched_getaffinity(0) != cpus:
            raise OSError("The operating system did not grant the requested CPU pool")
    else:
        raise OSError("Explicit P/E affinity is unavailable on this platform")


@contextmanager
def bind_cpus(cpus: frozenset[int]):
    """Restrict the search process and restore its previous affinity on exit."""
    if sys.platform == "win32":
        windows = _WindowsAffinity()
        before = windows.affinity()
        windows.set_affinity(cpus)
        try:
            yield
        finally:
            windows.set_affinity(before)
    elif sys.platform == "linux":
        before = os.sched_getaffinity(0)
        saved = {}
        for tid in _linux_other_threads():
            with suppress(ProcessLookupError):
                saved[tid] = os.sched_getaffinity(tid)
        try:
            pin_process(cpus)
            yield
        finally:
            try:
                for tid in _linux_other_threads():
                    with suppress(ProcessLookupError):
                        os.sched_setaffinity(tid, saved.get(tid, before))
            finally:
                os.sched_setaffinity(0, before)
    else:
        raise OSError("Explicit P/E affinity is unavailable on this platform")
