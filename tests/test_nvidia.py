import ctypes
import threading
import time
import unittest
from unittest import mock

from lodger import fence, gpu
from lodger.gpu import nvidia
from lodger.neighbors import Neighbors
from tests.support import FakeNVML, machine, write

GiB = 1 << 30


class MultiGpuSessionTest(unittest.TestCase):
    def test_closer_does_not_shutdown_while_other_gpu_is_on_or_held(self):
        class Real(nvidia.NVML):
            def __init__(self):
                self.handles, self.closed = {}, False

            def shutdown(self):
                self.closed = True

            def memory(self, pci):
                return 8 * GiB, 6 * GiB, 2 * GiB

        with machine("laptop-nvidia", writable=True) as root, mock.patch.object(nvidia, "LINGER", 0.05):
            import os
            dev_a = "/sys/bus/pci/devices/0000:01:00.0"
            dev_b_dir = "/sys/bus/pci/devices/0000:02:00.0"
            write(root, f"{dev_a}/power/runtime_status", "active\n")
            write(root, f"{dev_a}/power/control", "auto\n")
            write(root, f"{dev_b_dir}/vendor", "0x10de\n")
            write(root, f"{dev_b_dir}/device", "0x2684\n")
            write(root, f"{dev_b_dir}/class", "0x030000\n")
            nv_drv = os.path.join(root, "sys/bus/pci/drivers/nvidia")
            os.makedirs(nv_drv, exist_ok=True)
            os.symlink(nv_drv, os.path.join(root, dev_b_dir.lstrip("/"), "driver"))
            write(root, f"{dev_b_dir}/power/runtime_status", "active\n")
            write(root, f"{dev_b_dir}/power/control", "on\n")
            write(root, "/proc/driver/nvidia/gpus/0000:02:00.0/information", "Device Minor:\t1\n")

            a = gpu.Device("0000:01:00.0")
            b = gpu.Device("0000:02:00.0")
            s = nvidia._nvml = Real()

            # Querying GPU B ("on") then GPU A ("auto") must keep session alive because B is used with control=on
            self.assertEqual(b.free(), 6 * GiB)
            self.assertEqual(a.free(), 6 * GiB)
            time.sleep(0.15)
            self.assertFalse(s.closed)
            self.assertIsNotNone(nvidia._nvml)

            # Even if B is also "auto", holding /dev/nvidia1 in our_pids keeps NVML open
            write(root, f"{dev_b_dir}/power/control", "auto\n")
            fd_dir = f"{root}/proc/500/fd"
            import os
            os.makedirs(fd_dir, exist_ok=True)
            os.symlink("/dev/nvidia1", f"{fd_dir}/9")
            with mock.patch.object(fence, "our_pids", return_value={500}):
                self.assertEqual(a.free(), 6 * GiB)
                time.sleep(0.15)
                self.assertFalse(s.closed)

            # Once unheld and both cards may sleep, session closes after LINGER
            with mock.patch.object(fence, "our_pids", return_value=set()):
                self.assertEqual(a.free(), 6 * GiB)
                time.sleep(0.15)
                self.assertTrue(s.closed)
                self.assertIsNone(nvidia._nvml)

    def test_close_skips_when_borrowed_or_stale_epoch(self):
        class Real(nvidia.NVML):
            def __init__(self):
                self.handles, self.closed = {}, False

            def shutdown(self):
                self.closed = True

        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            d = gpu.Device("0000:01:00.0")
            s = nvidia._nvml = Real()
            borrowed = nvidia._borrow(d)
            epoch = nvidia._epoch
            nvidia._close(s, epoch)     # in_use > 0 -> must not close
            self.assertFalse(s.closed)
            nvidia._release(d)
            nvidia._close(s, epoch - 1) # stale epoch -> must not close
            self.assertFalse(s.closed)
            nvidia._close(s, nvidia._epoch)
            self.assertTrue(s.closed)
            self.assertIsNone(nvidia._nvml)
            self.assertIs(borrowed, s)

    def test_concurrent_handles_access(self):
        lib = mock.MagicMock()
        lib.nvmlInit_v2.return_value = nvidia.NVML_SUCCESS
        lib.nvmlDeviceGetHandleByPciBusId_v2.side_effect = lambda pci, ptr: (setattr(ptr._obj, "value", 42), 0)[1]
        n = nvidia.NVML.__new__(nvidia.NVML)
        n.lib, n.handles, n.events = lib, {}, {}
        errs = []

        def worker():
            try:
                for i in range(50):
                    n._handle(f"0000:0{i % 4}:00.0")
            except Exception as ex:
                errs.append(ex)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errs, [])

    def test_handle_gpu_lost_concurrent_with_close_does_not_deadlock(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            d = gpu.Device("0000:01:00.0")
            lib = mock.MagicMock()
            in_handle = threading.Event()

            def get_handle(pci, ptr):
                in_handle.set()
                time.sleep(0.05)
                return nvidia.NVML_ERROR_GPU_IS_LOST

            lib.nvmlDeviceGetHandleByPciBusId_v2.side_effect = get_handle
            lib.nvmlShutdown.return_value = nvidia.NVML_SUCCESS
            n = nvidia.NVML.__new__(nvidia.NVML)
            n.lib, n.handles, n.events = lib, {}, {}
            nvidia._nvml = n
            caught = []
            errs = []

            def t_handle():
                try:
                    n._handle("0000:01:00.0")
                except OSError as ex:
                    caught.append(ex)
                except Exception as ex:
                    errs.append(ex)

            def t_close():
                try:
                    in_handle.wait(timeout=2.0)
                    nvidia._close()
                except Exception as ex:
                    errs.append(ex)

            t1 = threading.Thread(target=t_handle)
            t2 = threading.Thread(target=t_close)
            t1.start()
            t2.start()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)
            self.assertFalse(t1.is_alive(), "t_handle deadlocked")
            self.assertFalse(t2.is_alive(), "t_close deadlocked")
            self.assertEqual(errs, [])
            self.assertEqual(len(caught), 1)
            self.assertIsNone(nvidia._nvml)
            self.assertTrue(nvidia.crash_report(d))


class NvmlCallsTest(unittest.TestCase):
    def _make_nvml(self, lib):
        n = nvidia.NVML.__new__(nvidia.NVML)
        n.lib, n.handles, n.events = lib, {"0000:01:00.0": ctypes.c_void_p(1)}, {}
        return n

    def test_utilization_retry_on_insufficient_size_and_error_when_zero(self):
        lib = mock.MagicMock()
        calls = [0]

        def util(handle, buf, n_ptr, since):
            calls[0] += 1
            if buf is None:
                n_ptr._obj.value = 1
                return nvidia.NVML_ERROR_INSUFFICIENT_SIZE
            if calls[0] == 2:
                n_ptr._obj.value = 30
                return nvidia.NVML_ERROR_INSUFFICIENT_SIZE
            buf[0].pid, buf[0].timeStamp, buf[0].smUtil = 500, 123456, 75
            n_ptr._obj.value = 1
            return nvidia.NVML_SUCCESS

        lib.nvmlDeviceGetProcessUtilization.side_effect = util
        n = self._make_nvml(lib)
        self.assertEqual(n.utilization("0000:01:00.0", 0), [(500, 123456, 75)])

        # Error (NOT_SUPPORTED) with n.value == 0 must raise OSError, not return []
        lib.nvmlDeviceGetProcessUtilization.side_effect = lambda h, b, np, s: nvidia.NVML_ERROR_NOT_SUPPORTED
        with self.assertRaises(OSError):
            n.utilization("0000:01:00.0", 0)

    def test_dual_context_takes_max_vram_not_sum(self):
        lib = mock.MagicMock()

        def fill(vram):
            def fn(h, n_ptr, buf):
                if buf is None:
                    n_ptr._obj.value = 1
                    return nvidia.NVML_ERROR_INSUFFICIENT_SIZE
                buf[0].pid, buf[0].usedGpuMemory = 500, vram
                n_ptr._obj.value = 1
                return nvidia.NVML_SUCCESS
            return fn

        lib.nvmlDeviceGetComputeRunningProcesses_v3.side_effect = fill(2 * GiB)
        lib.nvmlDeviceGetGraphicsRunningProcesses_v3.side_effect = fill(2 * GiB)
        n = self._make_nvml(lib)
        self.assertEqual(n.processes("0000:01:00.0"), {500: 2 * GiB})

    def test_usage_keeps_vram_when_utilization_errors(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            fake = FakeNVML(procs={500: 2 * GiB})
            fake.utilization = mock.Mock(side_effect=OSError("NVML GetProcessUtilization failed (error 3)"))
            nvidia._nvml = fake
            d = gpu.choose()
            u = d.usage([500])
            self.assertEqual(u[500]["vram"], 2 * GiB)
            self.assertEqual(u[500]["busy_ns"], 0)


class BusyPruneAndHidepidTest(unittest.TestCase):
    def test_busy_retains_live_prunes_exited_resets_reused_and_expires_hidden(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            t = 10_000_000_000_000_000
            write(root, "/proc/500/stat", "500 (app) S 1 500 500 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 11111 0 0\n")
            write(root, "/proc/501/stat", "501 (other) S 1 501 501 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 22222 0 0\n")
            fake = FakeNVML(procs={500: GiB, 501: GiB, 900: GiB},
                            samples=[(500, t, 60), (501, t, 60), (900, t, 60)])
            nvidia._nvml = fake
            d = gpu.choose()
            mono = [100.0]
            with mock.patch("time.time", return_value=t / 1e6), \
                    mock.patch("lodger.gpu.nvidia.time.monotonic", side_effect=lambda: mono[0]):
                u = d.usage([500, 501, 900])
                self.assertEqual(set(u), {500, 501, 900})
                ns_501 = u[501]["busy_ns"]
                self.assertGreater(ns_501, 0)

                # Call usage([500]) (like Watchdog.note) while 501 is still alive -> 501 stays in _busy
                fake.procs = {500: GiB}
                fake.samples = []
                d.usage([500])
                self.assertIn(501, nvidia._busy[d.pci]["ns"])
                self.assertIn(900, nvidia._busy[d.pci]["ns"])

                # 501 exits (/proc/501/stat gone) -> pruned immediately on next usage([500])
                import os
                os.remove(os.path.join(root, "proc/501/stat"))
                d.usage([500])
                self.assertNotIn(501, nvidia._busy[d.pci]["ns"])

                # 500 is reused with new starttime -> busy_ns resets
                write(root, "/proc/500/stat", "500 (new) S 1 500 500 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 99999 0 0\n")
                u500 = d.usage([500])
                self.assertEqual(u500[500]["busy_ns"], 0)

                # Hidden PID 900 (no /proc/900/stat) survives within PID_TTL, pruned after PID_TTL
                mono[0] += nvidia.PID_TTL + 1.0
                d.usage([500])
                self.assertNotIn(900, nvidia._busy[d.pci]["ns"])

    def test_neighbors_sees_hidden_nvidia_pid_via_extra_pids(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            t = 10_000_000_000_000_000
            fake = FakeNVML(procs={900: 2 * GiB}, samples=[(900, t, 80)])
            nvidia._nvml = fake
            d = gpu.choose()
            self.assertEqual(d.extra_pids(), [900])
            nb = Neighbors(d)
            mono = [1000.0]
            wall = [t / 1e6]
            with mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: mono[0]), \
                    mock.patch("time.time", side_effect=lambda: wall[0]), \
                    mock.patch("lodger.sysmem.pids", return_value=[]):
                reason = None
                for _ in range(20):
                    wall[0] += 0.25
                    mono[0] += 0.25
                    fake.samples.append((900, int(wall[0] * 1e6), 80))
                    reason = nb.update() or reason
            self.assertIn("system is keeping the graphics card busy", reason or "")

    def test_neighbors_extra_pids_does_not_leak_exited_pid_past_ttl(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            t = 10_000_000_000_000_000
            fake = FakeNVML(procs={999: GiB}, samples=[(999, t, 90)])
            nvidia._nvml = fake
            d = gpu.choose()
            nb = Neighbors(d)
            mono = [1000.0]
            wall = [t / 1e6]
            with mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: mono[0]), \
                    mock.patch("lodger.gpu.nvidia.time.monotonic", side_effect=lambda: mono[0]), \
                    mock.patch("time.time", side_effect=lambda: wall[0]), \
                    mock.patch("lodger.sysmem.pids", return_value=[]):
                nb.update()
                self.assertIn(999, nvidia.pids(d))
                self.assertIn(999, nb.gpu_pids)

                # Hidden PID 999 exits and monotonic time passes PID_TTL
                fake.procs = {}
                fake.samples = []
                mono[0] += nvidia.PID_TTL + 1.0
                wall[0] += nvidia.PID_TTL + 1.0
                nb.scanned = 0
                nb.update()
                nb.scanned = 0
                nb.update()
                self.assertNotIn(999, nvidia.pids(d))
                self.assertNotIn(999, nb.gpu_pids)
                self.assertNotIn(999, nvidia._busy.get(d.pci, {}).get("ns", {}))


class HeatAndXidTest(unittest.TestCase):
    def test_nvml_heat_and_too_hot_without_waking_sleeping_card(self):
        with machine("laptop-nvidia", writable=True) as root:
            d = gpu.choose("01:00.0")
            self.assertEqual(d.heat(), [])

            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            lib = mock.MagicMock()
            lib.nvmlDeviceGetHandleByPciBusId_v2.side_effect = lambda p, ptr: (setattr(ptr._obj, "value", 1), 0)[1]
            lib.nvmlDeviceGetTemperature.side_effect = lambda h, s, ptr: (setattr(ptr._obj, "value", 92), 0)[1]

            def thresh(h, kind, ptr):
                ptr._obj.value = 98 if kind == nvidia.NVML_TEMPERATURE_THRESHOLD_SHUTDOWN else 87
                return nvidia.NVML_SUCCESS

            lib.nvmlDeviceGetTemperatureThreshold.side_effect = thresh
            n = nvidia.NVML.__new__(nvidia.NVML)
            n.lib, n.handles, n.events = lib, {}, {}
            nvidia._nvml = n

            self.assertEqual(d.heat(), [("gpu", 92.0, 87.0, 98.0)])
            self.assertIsNone(d.too_hot())                  # halfway between 87 and 98 is 92.5
            self.assertIn("gpu 92", d.too_hot(starting=True))

    def test_nvml_xid_and_gpu_lost_crash_report(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            d = gpu.Device("0000:01:00.0")
            lib = mock.MagicMock()
            lib.nvmlDeviceGetHandleByPciBusId_v2.side_effect = lambda p, ptr: (setattr(ptr._obj, "value", 1), 0)[1]
            lib.nvmlEventSetCreate.side_effect = lambda ptr: (setattr(ptr._obj, "value", 9), 0)[1]
            lib.nvmlDeviceRegisterEvents.return_value = nvidia.NVML_SUCCESS

            events = [(nvidia.NVML_SUCCESS, nvidia.NVML_EVENT_TYPE_XID_CRITICAL_ERROR)]
            wait_timeouts = []

            def wait_ev(es, ptr, ms):
                wait_timeouts.append(ms)
                if events:
                    rc, et = events.pop(0)
                    ptr._obj.eventType = et
                    return rc
                return nvidia.NVML_ERROR_TIMEOUT

            lib.nvmlEventSetWait_v2.side_effect = wait_ev
            n = nvidia.NVML.__new__(nvidia.NVML)
            n.lib, n.handles, n.events = lib, {}, {}
            nvidia._nvml = n

            self.assertTrue(d.crash_report())
            self.assertTrue(wait_timeouts and all(ms == 1 for ms in wait_timeouts))
            # Persists across subsequent calls even when asleep
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "suspended\n")
            self.assertTrue(d.crash_report())

        # New machine() context cleanly resets _faults
        with machine("laptop-nvidia"):
            self.assertFalse(gpu.Device("0000:01:00.0").crash_report())

        # NVML_ERROR_GPU_IS_LOST also flags crash_report
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            d = gpu.Device("0000:01:00.0")
            lib = mock.MagicMock()
            lib.nvmlDeviceGetHandleByPciBusId_v2.side_effect = lambda p, ptr: (setattr(ptr._obj, "value", 1), 0)[1]
            lib.nvmlDeviceGetMemoryInfo.return_value = nvidia.NVML_ERROR_GPU_IS_LOST
            n = nvidia.NVML.__new__(nvidia.NVML)
            n.lib, n.handles, n.events = lib, {}, {}
            nvidia._nvml = n
            self.assertIsNone(d.memory())
            self.assertTrue(d.crash_report())

    def test_nvml_heat_does_not_swallow_gpu_lost_on_threshold(self):
        for fail_kind in (
            nvidia.NVML_TEMPERATURE_THRESHOLD_SLOWDOWN,
            nvidia.NVML_TEMPERATURE_THRESHOLD_GPU_MAX,
            nvidia.NVML_TEMPERATURE_THRESHOLD_SHUTDOWN,
        ):
            with machine("laptop-nvidia", writable=True) as root:
                write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
                d = gpu.Device("0000:01:00.0")
                lib = mock.MagicMock()
                lib.nvmlDeviceGetHandleByPciBusId_v2.side_effect = lambda p, ptr: (setattr(ptr._obj, "value", 1), 0)[1]
                lib.nvmlDeviceGetTemperature.side_effect = lambda h, s, ptr: (setattr(ptr._obj, "value", 55), 0)[1]

                def thresh(h, kind, ptr, fk=fail_kind):
                    if kind == fk:
                        return nvidia.NVML_ERROR_GPU_IS_LOST
                    if kind == nvidia.NVML_TEMPERATURE_THRESHOLD_SLOWDOWN and fk != kind:
                        if fk == nvidia.NVML_TEMPERATURE_THRESHOLD_GPU_MAX:
                            return nvidia.NVML_ERROR_NOT_SUPPORTED
                        ptr._obj.value = 87
                        return nvidia.NVML_SUCCESS
                    return nvidia.NVML_ERROR_NOT_SUPPORTED

                lib.nvmlDeviceGetTemperatureThreshold.side_effect = thresh
                n = nvidia.NVML.__new__(nvidia.NVML)
                n.lib, n.handles, n.events = lib, {}, {}
                nvidia._nvml = n

                with self.assertRaises(OSError):
                    n.heat(d.pci)
                self.assertTrue(nvidia.crash_report(d))


class NVMLWrapperErrorAndLifecycleTest(unittest.TestCase):
    def _lib_with_handle(self):
        lib = mock.MagicMock()
        lib.nvmlInit_v2.return_value = nvidia.NVML_SUCCESS
        lib.nvmlShutdown.return_value = nvidia.NVML_SUCCESS
        lib.nvmlDeviceGetHandleByPciBusId_v2.side_effect = lambda p, ptr: (setattr(ptr._obj, "value", 1), 0)[1]
        return lib

    def test_init_and_shutdown_frees_non_null_events_and_clears_state(self):
        lib = self._lib_with_handle()
        with mock.patch("lodger.gpu.nvidia.ctypes.CDLL", return_value=lib):
            n = nvidia.NVML("libnvidia-ml.so.1")
        n.handles["0000:01:00.0"] = ctypes.c_void_p(1)
        n.events["0000:01:00.0"] = ctypes.c_void_p(42)
        n.events["0000:02:00.0"] = None
        n.shutdown()
        lib.nvmlEventSetFree.assert_called_once()
        self.assertEqual(lib.nvmlEventSetFree.call_args[0][0].value, 42)
        lib.nvmlShutdown.assert_called_once()
        self.assertEqual(n.events, {})
        self.assertEqual(n.handles, {})

    def test_processes_and_utilization_fail_after_three_insufficient_size_retries(self):
        lib = self._lib_with_handle()
        lib.nvmlDeviceGetComputeRunningProcesses_v3.side_effect = (
            lambda h, ptr, buf: (setattr(ptr._obj, "value", 2), nvidia.NVML_ERROR_INSUFFICIENT_SIZE)[1]
        )
        lib.nvmlDeviceGetProcessUtilization.side_effect = (
            lambda h, buf, ptr, since: (setattr(ptr._obj, "value", 2), nvidia.NVML_ERROR_INSUFFICIENT_SIZE)[1]
        )
        with mock.patch("lodger.gpu.nvidia.ctypes.CDLL", return_value=lib):
            n = nvidia.NVML()
        with self.assertRaises(OSError) as proc_ex:
            n.processes("0000:01:00.0")
        self.assertIn("nvmlDeviceGetComputeRunningProcesses_v3", str(proc_ex.exception))
        self.assertEqual(lib.nvmlDeviceGetComputeRunningProcesses_v3.call_count, 4)

        with self.assertRaises(OSError) as util_ex:
            n.utilization("0000:01:00.0", 0)
        self.assertIn("GetProcessUtilization", str(util_ex.exception))
        self.assertEqual(lib.nvmlDeviceGetProcessUtilization.call_count, 4)

    def test_xid_not_supported_caches_none_and_register_error_frees_eventset(self):
        lib = self._lib_with_handle()
        lib.nvmlEventSetCreate.return_value = nvidia.NVML_ERROR_NOT_SUPPORTED
        with mock.patch("lodger.gpu.nvidia.ctypes.CDLL", return_value=lib):
            n = nvidia.NVML()
        self.assertFalse(n.xid_error("0000:01:00.0"))
        self.assertIsNone(n.events["0000:01:00.0"])
        self.assertFalse(n.xid_error("0000:01:00.0"))
        self.assertEqual(lib.nvmlEventSetCreate.call_count, 1)

        lib2 = self._lib_with_handle()
        lib2.nvmlEventSetCreate.side_effect = lambda ptr: (setattr(ptr._obj, "value", 77), 0)[1]
        lib2.nvmlDeviceRegisterEvents.return_value = nvidia.NVML_ERROR_NOT_SUPPORTED
        with mock.patch("lodger.gpu.nvidia.ctypes.CDLL", return_value=lib2):
            n2 = nvidia.NVML()
        self.assertFalse(n2.xid_error("0000:01:00.0"))
        self.assertIsNone(n2.events["0000:01:00.0"])
        lib2.nvmlEventSetFree.assert_called_once()

        lib3 = self._lib_with_handle()
        lib3.nvmlEventSetCreate.side_effect = lambda ptr: (setattr(ptr._obj, "value", 88), 0)[1]
        lib3.nvmlDeviceRegisterEvents.return_value = 999
        with mock.patch("lodger.gpu.nvidia.ctypes.CDLL", return_value=lib3):
            n3 = nvidia.NVML()
        with self.assertRaises(OSError) as reg_ex:
            n3.xid_error("0000:01:00.0")
        self.assertIn("DeviceRegisterEvents", str(reg_ex.exception))
        lib3.nvmlEventSetFree.assert_called_once()
        self.assertNotIn("0000:01:00.0", n3.events)

        lib4 = self._lib_with_handle()
        lib4.nvmlEventSetCreate.side_effect = lambda ptr: (setattr(ptr._obj, "value", 99), 0)[1]
        lib4.nvmlDeviceRegisterEvents.return_value = nvidia.NVML_SUCCESS
        lib4.nvmlEventSetWait_v2.return_value = 999
        with mock.patch("lodger.gpu.nvidia.ctypes.CDLL", return_value=lib4):
            n4 = nvidia.NVML()
        with self.assertRaises(OSError) as wait_ex:
            n4.xid_error("0000:01:00.0")
        self.assertIn("EventSetWait_v2", str(wait_ex.exception))


class NvidiaWrongCardWatchdogTest(unittest.TestCase):
    def test_watchdog_catches_wrong_nvidia_card_via_nvml_and_never_wakes_sleeping_gpu(self):
        import contextlib
        import io
        import os
        import signal
        import tempfile
        from lodger import config, launch

        class MiniFence:
            def __init__(self, pids):
                self._pids = pids
                self.signals = []
                self.cap = None

            def pids(self):
                return self._pids

            def kill(self, sig):
                self.signals.append(sig)

            def gone(self):
                return True

            def over_cap(self):
                return False

            def memory(self):
                return 0, 0

        config.use(config.load(os.devnull))
        self.addCleanup(config.use, None)
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Sleeping NVIDIA card must never be queried / woken by check_device()
            with machine("laptop-nvidia", writable=True) as root:
                write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "suspended\n")
                nv = gpu.Device("0000:01:00.0")
                nv.usage = mock.Mock(side_effect=AssertionError("sleeping NVIDIA GPU was woken"))
                f = MiniFence([500])
                w = launch.Watchdog(f, False, tmp, other_devs=[nv])
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertFalse(w.check_device())
                self.assertIsNone(w.reason)
                self.assertEqual(f.signals, [])
                nv.usage.assert_not_called()

            # 2. Awake NVIDIA card holding model VRAM on a CPU-only run -> immediate SIGKILL
            with machine("laptop-nvidia", writable=True) as root:
                write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
                nvidia._nvml = FakeNVML(procs={500: 2 * GiB})
                f = MiniFence([500])
                w = launch.Watchdog(f, False, tmp)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertTrue(w.check_device())
                self.assertIn("0000:01:00.0", w.reason or "")
                self.assertIn("processor only", w.reason or "")
                self.assertEqual(f.signals, [signal.SIGKILL])
                self.assertEqual(w.evict_kind, "emergency_device")

            # 3. Model planned for iGPU (0000:00:02.0) leaks onto awake NVIDIA dGPU (0000:01:00.0) -> SIGKILL
            with machine("laptop-nvidia", writable=True) as root:
                write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
                nvidia._nvml = FakeNVML(procs={500: 1 * GiB})
                igpu = gpu.Device("0000:00:02.0")
                f = MiniFence([500])
                w = launch.Watchdog(f, True, tmp, card=igpu)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertTrue(w.check_device())
                self.assertIn("0000:01:00.0", w.reason or "")
                self.assertIn("0000:00:02.0", w.reason or "")
                self.assertEqual(f.signals, [signal.SIGKILL])

            # 4. Model planned for NVIDIA card running on that same NVIDIA card -> allowed
            with machine("laptop-nvidia", writable=True) as root:
                write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
                nvidia._nvml = FakeNVML(procs={500: 2 * GiB})
                nv = gpu.Device("0000:01:00.0")
                f = MiniFence([500])
                w = launch.Watchdog(f, True, tmp, card=nv)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertFalse(w.check_device())
                self.assertIsNone(w.reason)
                self.assertEqual(f.signals, [])


class NvidiaHardeningFixesTest(unittest.TestCase):
    def test_proc_stat_not_read_for_non_nvml_pids(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            write(root, "/proc/500/stat", "500 (app) S 1 500 500 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 11111 0 0\n")
            nvidia._nvml = FakeNVML(procs={500: GiB}, samples=[])
            d = gpu.choose("01:00.0")
            queried = []
            orig = nvidia._proc_start

            def spy(pid):
                queried.append(pid)
                return orig(pid)

            with mock.patch("lodger.gpu.nvidia._proc_start", side_effect=spy):
                u = d.usage(list(range(1, 505)))
            self.assertEqual(set(u), {500})
            self.assertEqual(queried, [500])
            self.assertEqual(set(nvidia._busy[d.pci]["start"]), {500})
            self.assertEqual(set(nvidia._busy[d.pci]["alive"]), {500})

    def test_utilization_caps_sparse_gap_and_ignores_invalid_sm(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            t = 10_000_000_000_000_000
            fake = FakeNVML(procs={500: GiB}, samples=[(500, t, 50)])
            nvidia._nvml = fake
            d = gpu.choose("01:00.0")
            with mock.patch("time.time", return_value=t / 1e6):
                b0 = d.usage([500])[500]["busy_ns"]
            # Sparse sample 5 s later at 100%: capped to MAX_SAMPLE_GAP (250_000 µs -> 250 ms), NOT 1 s!
            fake.samples.append((500, t + 5_000_000, 100))
            with mock.patch("time.time", return_value=(t + 5_000_000) / 1e6):
                b1 = d.usage([500])[500]["busy_ns"]
            self.assertEqual(b1 - b0, nvidia.MAX_SAMPLE_GAP * 1000)

            # Invalid sm values (>100 / NVML_VALUE_NOT_AVAILABLE) are ignored while since_us advances
            fake.samples.append((500, t + 5_200_000, 0xFFFFFFFF))
            fake.samples.append((500, t + 5_400_000, 150))
            with mock.patch("time.time", return_value=(t + 5_400_000) / 1e6):
                b2 = d.usage([500])[500]["busy_ns"]
            self.assertEqual(b2, b1)
            self.assertEqual(nvidia._busy[d.pci]["since_us"], t + 5_400_000)

    def test_processes_v2_fallback_and_memory_used_clamped(self):
        class LibV2Only:
            def nvmlDeviceGetHandleByPciBusId_v2(self, pci, ptr):
                ptr._obj.value = 1
                return nvidia.NVML_SUCCESS

            def nvmlDeviceGetComputeRunningProcesses_v2(self, h, n_ptr, buf):
                if buf is None:
                    n_ptr._obj.value = 1
                    return nvidia.NVML_ERROR_INSUFFICIENT_SIZE
                buf[0].pid = 700
                buf[0].usedGpuMemory = 2 * GiB
                n_ptr._obj.value = 1
                return nvidia.NVML_SUCCESS

            def nvmlDeviceGetGraphicsRunningProcesses_v2(self, h, n_ptr, buf):
                return nvidia.NVML_SUCCESS

        n = nvidia.NVML.__new__(nvidia.NVML)
        n.lib, n.handles, n.events = LibV2Only(), {}, {}
        self.assertEqual(n.processes("0000:01:00.0"), {700: 2 * GiB})

        # memory() clamps used = max(0, total - free)
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            fake = FakeNVML(total=8 * GiB, used=0)
            fake.memory = lambda pci: (8 * GiB, 9 * GiB, 0)
            nvidia._nvml = fake
            self.assertEqual(nvidia.memory(gpu.Device("0000:01:00.0"))["used"], 0)

    def test_why_unknown_releases_session_and_idle_may_sleep_skips_nvml_poll(self):
        class Real(nvidia.NVML):
            def __init__(self):
                self.handles, self.closed = {}, False
                self.proc_calls = 0

            def shutdown(self):
                self.closed = True

            def memory(self, pci):
                return 8 * GiB, 6 * GiB, 2 * GiB

            def processes(self, pci):
                self.proc_calls += 1
                return {}

            def utilization(self, pci, since_us):
                return []

        with machine("laptop-nvidia", writable=True) as root, mock.patch.object(nvidia, "LINGER", 0.05):
            dev_dir = "/sys/bus/pci/devices/0000:01:00.0"
            write(root, f"{dev_dir}/power/runtime_status", "active\n")
            write(root, f"{dev_dir}/power/control", "auto\n")
            d = gpu.Device("0000:01:00.0")
            s = nvidia._nvml = Real()

            nvidia._idle_probe.clear()
            # why_unknown() uses _borrow/_release so session closes after LINGER
            self.assertIsNone(nvidia.why_unknown(d))
            # First idle poll confirms zero NVML processes (including any hidepid ones), then subsequent polls
            # skip NVML during the LINGER window so _closer shuts down NVML and lets RTD3 sleep engage.
            self.assertEqual(d.usage([500]), {})
            self.assertEqual(s.proc_calls, 1)
            self.assertEqual(d.usage([500]), {})
            self.assertEqual(d.extra_pids(), [])
            self.assertEqual(s.proc_calls, 1)
            time.sleep(0.15)
            self.assertTrue(s.closed)
            self.assertIsNone(nvidia._nvml)

            # Once a process actually holds /dev/nvidia0, usage() immediately clears the idle gate and queries NVML
            import os
            fd_dir = f"{root}/proc/500/fd"
            os.makedirs(fd_dir, exist_ok=True)
            os.symlink("/dev/nvidia0", f"{fd_dir}/9")
            s2 = nvidia._nvml = Real()
            d.usage([500])
            self.assertEqual(s2.proc_calls, 1)


if __name__ == "__main__":
    unittest.main()
