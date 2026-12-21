import os
import threading
import unittest
from unittest import mock

from lodger import gpu, host
from lodger.gpu import intel
from lodger.neighbors import UNSEEN, Neighbors
from tests.support import machine, write

GiB = 1 << 30


class XeIdleResidencyTest(unittest.TestCase):
    def setUp(self):
        intel._idle.clear()

    def tearDown(self):
        intel._idle.clear()

    def test_has_busy_and_busy_from_xe_gtidle(self):
        with machine("desktop-arc", writable=True) as root:
            d = gpu.choose("03:00.0")
            self.assertFalse(d.has_busy())
            self.assertIsNone(d.busy())

            p = "/sys/bus/pci/devices/0000:03:00.0/tile0/gt0/gtidle/idle_residency_ms"
            write(root, p, "1000\n")
            self.assertTrue(d.has_busy())

            clock = [100.0]
            with mock.patch("lodger.gpu.intel.time.monotonic", side_effect=lambda: clock[0]):
                self.assertIsNone(d.busy())  # first reading establishes baseline
                clock[0] += 1.0
                write(root, p, "1250\n")     # 250 ms idle out of 1000 ms -> 75% busy
                self.assertAlmostEqual(d.busy(), 0.75, places=3)

                clock[0] += 1.0
                write(root, p, "100\n")      # counter reset/wrap
                self.assertIsNone(d.busy())

                write(root, "/sys/bus/pci/devices/0000:03:00.0/power/runtime_status", "suspended\n")
                with mock.patch("lodger.host.read", wraps=host.read) as rd:
                    self.assertIsNone(intel.busy(d))
                self.assertFalse([c for c in rd.call_args_list if "idle_residency_ms" in c.args[0]])

    def test_neighbors_unseen_uses_xe_gtidle_busy(self):
        with machine("desktop-arc", writable=True) as root:
            p = "/sys/bus/pci/devices/0000:03:00.0/tile0/gt0/gtidle/idle_residency_ms"
            write(root, p, "1000\n")
            d = gpu.choose("03:00.0")
            nb = Neighbors(d)
            clock = [1000.0]
            idle_ms = [1000]
            with mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: clock[0]), \
                    mock.patch("lodger.gpu.intel.time.monotonic", side_effect=lambda: clock[0]), \
                    mock.patch("lodger.sysmem.pids", return_value=[]):
                reason = None
                for _ in range(20):
                    write(root, p, f"{idle_ms[0]}\n")
                    reason = nb.update() or reason
                    clock[0] += 0.25
                    idle_ms[0] += 50         # 20% idle -> 80% busy
            self.assertIn(UNSEEN, reason or "")

    def test_short_window_polls_return_cached_value_without_stealing_delta(self):
        with machine("desktop-arc", writable=True) as root:
            p = "/sys/bus/pci/devices/0000:03:00.0/tile0/gt0/gtidle/idle_residency_ms"
            write(root, p, "1000\n")
            d = gpu.choose("03:00.0")
            clock = [100.0]
            with mock.patch("lodger.gpu.intel.time.monotonic", side_effect=lambda: clock[0]):
                self.assertIsNone(d.busy())                     # baseline at t=100.0, idle=1000
                clock[0] = 100.001
                self.assertIsNone(d.busy())                     # 1 ms later: must not steal baseline!
                clock[0] = 100.500
                write(root, p, "1200\n")                        # 200 ms idle / 500 ms -> 60% busy
                self.assertAlmostEqual(d.busy(), 0.60, places=3)

                # Rapid 1 ms polls while idle_residency_ms hasn't ticked yet must return cached 0.60, not 1.0
                for step in (100.501, 100.510, 100.600, 100.740):
                    clock[0] = step
                    self.assertAlmostEqual(d.busy(), 0.60, places=3)

                # Once >= 0.25 s elapsed from 100.500, computes fresh delta
                clock[0] = 100.750
                write(root, p, "1300\n")                        # 100 ms idle / 250 ms -> 60% busy
                self.assertAlmostEqual(d.busy(), 0.60, places=3)

    def test_concurrent_busy_reads_are_thread_safe_and_spike_free(self):
        with machine("desktop-arc", writable=True) as root:
            p = "/sys/bus/pci/devices/0000:03:00.0/tile0/gt0/gtidle/idle_residency_ms"
            write(root, p, "1000\n")
            d = gpu.choose("03:00.0")
            state_lock = threading.Lock()
            clock = [100.0]
            results = []
            errors = []

            def now_fn():
                with state_lock:
                    return clock[0]

            orig_read = host.read

            def read_fn(path, default=None):
                if path.endswith("idle_residency_ms"):
                    with state_lock:
                        # Exact 40% idle -> 60% busy (integer ms truncation like real kernel counter)
                        return f"{1000 + int((clock[0] - 100.0) * 400)}\n"
                return orig_read(path, default)

            with mock.patch("lodger.gpu.intel.time.monotonic", side_effect=now_fn), \
                    mock.patch("lodger.gpu.intel.host.read", side_effect=read_fn):
                self.assertIsNone(d.busy())
                with state_lock:
                    clock[0] = 100.50
                self.assertAlmostEqual(d.busy(), 0.60, places=2)

                def worker():
                    try:
                        for _ in range(40):
                            with state_lock:
                                clock[0] += 0.01                # 10 ms jittered concurrent polls
                            v = d.busy()
                            if v is not None:
                                results.append(v)
                    except Exception as ex:
                        errors.append(ex)

                threads = [threading.Thread(target=worker) for _ in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

            self.assertEqual(errors, [])
            self.assertTrue(results)
            for v in results:
                self.assertGreaterEqual(v, 0.55, f"quantized low spike: {v}")
                self.assertLessEqual(v, 0.65, f"quantized high spike: {v}")

    def test_xe_wake_from_sleep_clears_stale_baseline_without_spike(self):
        with machine("desktop-arc", writable=True) as root:
            p = "/sys/bus/pci/devices/0000:03:00.0/tile0/gt0/gtidle/idle_residency_ms"
            rt = "/sys/bus/pci/devices/0000:03:00.0/power/runtime_status"
            write(root, p, "1000\n")
            d = gpu.choose("03:00.0")
            clock = [100.0]
            with mock.patch("lodger.gpu.intel.time.monotonic", side_effect=lambda: clock[0]):
                self.assertIsNone(d.busy())                     # baseline at t=100, idle=1000
                clock[0] = 101.0
                write(root, p, "2000\n")                        # 100% idle -> 0% busy
                self.assertAlmostEqual(d.busy(), 0.0, places=3)

                # Card suspends for 60 s: idle_residency_ms stops incrementing
                write(root, rt, "suspended\n")
                clock[0] = 102.0
                self.assertIsNone(intel.busy(d))
                self.assertNotIn((host.ROOT, d.pci), intel._idle)

                # Card wakes at t=162 with idle_residency_ms still at 2000: must establish fresh baseline (None), NOT 1.0!
                write(root, rt, "active\n")
                clock[0] = 162.0
                self.assertIsNone(d.busy())
                clock[0] = 163.0
                write(root, p, "3000\n")                        # 1000 ms idle in 1000 ms -> 0% busy
                self.assertAlmostEqual(d.busy(), 0.0, places=3)

    def test_i915_rc6_residency_fallback_when_xe_gtidle_absent(self):
        with machine("laptop-nvidia", writable=True) as root:
            d = gpu.Device("0000:00:02.0")
            self.assertFalse(d.has_busy())
            p = "/sys/bus/pci/devices/0000:00:02.0/gt/gt0/rc6_residency_ms"
            write(root, p, "5000\n")
            self.assertTrue(d.has_busy())
            clock = [200.0]
            with mock.patch("lodger.gpu.intel.time.monotonic", side_effect=lambda: clock[0]):
                self.assertIsNone(d.busy())
                clock[0] += 1.0
                write(root, p, "5400\n")                        # 400 ms RC6 idle / 1000 ms -> 60% busy
                self.assertAlmostEqual(d.busy(), 0.60, places=3)

    def test_intel_igpu_gtt_cap_ttm_pages_limit_and_memtotal_half(self):
        with machine("laptop-nvidia", writable=True) as root:
            d = gpu.Device("0000:00:02.0")
            # Default: 50% of 16 GiB MemTotal = 8 GiB (< 9 GiB MemAvailable)
            m = d.memory()
            self.assertEqual(m["gtt_total"], 8 * GiB)
            self.assertEqual(m["gtt_used"], 0)
            self.assertEqual(d.total(), 8 * GiB)
            self.assertEqual(d.free(), 8 * GiB)

            # Explicit /sys/module/ttm/parameters/pages_limit overrides default
            page = intel._page_size()
            write(root, "/sys/module/ttm/parameters/pages_limit", f"{(4 * GiB) // page}\n")
            self.assertEqual(d.total(), 4 * GiB)
            self.assertEqual(d.free(), 4 * GiB)

            # pages_limit == 0 means kernel default -> 50% of MemTotal
            write(root, "/sys/module/ttm/parameters/pages_limit", "0\n")
            self.assertEqual(d.total(), 8 * GiB)


class VfioFilterTest(unittest.TestCase):
    def test_skips_vfio_pci_bound_device_and_bridge(self):
        with machine("desktop-arc", writable=True) as root:
            # Direct vfio-pci binding on 0000:03:00.0
            drv_target = os.path.join(root, "sys/bus/pci/drivers/vfio-pci")
            os.makedirs(drv_target, exist_ok=True)
            dev_drv = os.path.join(root, "sys/bus/pci/devices/0000:03:00.0/driver")
            os.remove(dev_drv)
            os.symlink(drv_target, dev_drv)
            self.assertEqual(gpu.devices(), [])

        with machine("desktop-arc", writable=True) as root:
            # Device bound to xe, but behind a PCIe bridge bound to vfio-pci
            drv_vfio = os.path.join(root, "sys/bus/pci/drivers/vfio-pci")
            os.makedirs(drv_vfio, exist_ok=True)
            bridge = os.path.join(root, "sys/devices/pci0000:00/0000:00:01.0")
            real_dev = os.path.join(bridge, "0000:03:00.0")
            os.makedirs(bridge, exist_ok=True)
            os.symlink(drv_vfio, os.path.join(bridge, "driver"))
            bus_dev = os.path.join(root, "sys/bus/pci/devices/0000:03:00.0")
            os.rename(bus_dev, real_dev)
            os.symlink(real_dev, bus_dev)
            self.assertEqual(gpu.devices(), [])


if __name__ == "__main__":
    unittest.main()
