from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from guai_zero.mcts import cpu_affinity


class CPUAffinityTests(unittest.TestCase):
    def test_parse_logical_cpu_list(self):
        self.assertEqual(cpu_affinity.parse_cpu_list("0-2,6,8-9\n"), {0, 1, 2, 6, 8, 9})
        for invalid in ("", "2-1", "2,,3", "-1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cpu_affinity.parse_cpu_list(invalid)

    def test_linux_detection_intersects_pmu_groups_with_allowed_cpus(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for device, cpus in (("cpu_core", "0-3"), ("cpu_atom", "4-9")):
                (root / device).mkdir()
                (root / device / "cpus").write_text(cpus)
            with patch.object(cpu_affinity.sys, "platform", "linux"), patch.object(cpu_affinity, "PERF_DEVICES", root):
                p_cpus, e_cpus = cpu_affinity.detect_cpu_pools(frozenset({1, 2, 5, 6}))
        self.assertEqual((p_cpus, e_cpus), ({1, 2}, {5, 6}))

    def test_windows_cpu_set_records_skip_unknown_and_exclusive_entries(self):
        def record(cpu, efficiency, flags=0):
            return struct.pack("<IIIH6B12x", 32, 0, cpu + 256, 0, cpu, cpu, 0, 0, efficiency, flags)

        records = (record(0, 8) + struct.pack("<II", 8, 2) + record(1, 8, 0b010)
                   + record(2, 0) + record(3, 0, 0b110))
        self.assertEqual(cpu_affinity._windows_cpu_classes(records), {0: 8, 2: 0, 3: 0})
        with self.assertRaises(OSError):
            cpu_affinity._windows_cpu_classes(records[:-1])

    def test_windows_highest_efficiency_class_is_the_performance_pool(self):
        with patch.object(cpu_affinity.sys, "platform", "win32"), patch.object(cpu_affinity, "_WindowsAffinity") as api:
            api.return_value.classes.return_value = {0: 8, 1: 8, 2: 4, 3: 0}
            actual = cpu_affinity.detect_cpu_pools(frozenset({1, 2, 3}))
        self.assertEqual(actual, ({1}, {2, 3}))

    def test_linux_scoped_binding_restores_thread_masks_on_failure(self):
        masks = {0: {0, 1, 2}, 42: {1, 2}}

        def set_mask(tid, cpus):
            masks[tid] = set(cpus)

        with (patch.object(cpu_affinity.sys, "platform", "linux"),
              patch.object(cpu_affinity, "_linux_other_threads", return_value=[42]),
              patch.object(cpu_affinity.os, "sched_getaffinity", side_effect=lambda tid: masks[tid], create=True),
              patch.object(cpu_affinity.os, "sched_setaffinity", side_effect=set_mask, create=True)):
            with self.assertRaisesRegex(RuntimeError, "search failed"):
                with cpu_affinity.bind_cpus(frozenset({1})):
                    self.assertEqual(masks, {0: {1}, 42: {1}})
                    raise RuntimeError("search failed")
        self.assertEqual(masks, {0: {0, 1, 2}, 42: {1, 2}})
