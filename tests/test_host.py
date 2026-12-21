import os
import unittest
from unittest import mock

from lodger import fence, host, sysmem
from tests.support import machine, write

GiB = 1 << 30
SLICE = "/user.slice/user-1000.slice"
OWN = SLICE + "/user@1000.service/app.slice/lodger.service"


class CgroupLimitReclaimableAndSafetyTest(unittest.TestCase):
    def setUp(self):
        fence._mode = None

    def tearDown(self):
        fence._mode = None

    def test_v2_excludes_active_file_and_subtracts_file_dirty(self):
        with machine("desktop-amd", writable=True) as root, \
                mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")):
            write(root, "/proc/self/cgroup", "0::" + OWN + "\n")
            write(root, "/sys/fs/cgroup" + SLICE + "/memory.max", str(8 * GiB) + "\n")
            write(root, "/sys/fs/cgroup" + SLICE + "/memory.current", str(6 * GiB) + "\n")
            # active_file is NOT counted as 100% reclaimable; only clean inactive_file - file_dirty counts
            write(root, "/sys/fs/cgroup" + SLICE + "/memory.stat",
                  f"anon {3 * GiB}\ninactive_file {GiB}\nactive_file {GiB}\nfile_dirty {GiB // 4}\n")
            self.assertEqual(host.cgroup_limit(), (8 * GiB, 2 * GiB + 3 * (GiB // 4)))
            self.assertEqual(sysmem.meminfo()["MemAvailable"], 2 * GiB + 3 * (GiB // 4))

            # dirty >= inactive_file clamps reclaimable to 0 (never negative)
            write(root, "/sys/fs/cgroup" + SLICE + "/memory.stat",
                  f"anon {3 * GiB}\ninactive_file {GiB // 2}\nfile_dirty {GiB}\nactive_file {2 * GiB}\n")
            self.assertEqual(host.cgroup_limit(), (8 * GiB, 2 * GiB))

    def test_v2_active_file_only_does_not_inflate_room_and_clamps_to_cap(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/proc/self/cgroup", "0::/\n")
            write(root, "/sys/fs/cgroup/memory.max", str(4 * GiB) + "\n")
            write(root, "/sys/fs/cgroup/memory.current", str(2 * GiB) + "\n")
            write(root, "/sys/fs/cgroup/memory.stat", f"active_file {3 * GiB}\n")
            self.assertEqual(host.cgroup_limit(), (4 * GiB, 2 * GiB))

            # Clean inactive_file still clamps room to cap
            write(root, "/sys/fs/cgroup/memory.stat", f"inactive_file {3 * GiB}\n")
            self.assertEqual(host.cgroup_limit(), (4 * GiB, 4 * GiB))

    def test_v2_unreadable_memory_current_fails_closed(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/proc/self/cgroup", "0::/\n")
            write(root, "/sys/fs/cgroup/memory.max", str(4 * GiB) + "\n")
            # No memory.current file -> fail closed with 0 room (never default cur=0 -> 4 GiB free)
            self.assertEqual(host.cgroup_limit(), (4 * GiB, 0))
            write(root, "/sys/fs/cgroup/memory.current", "corrupt\n")
            self.assertEqual(host.cgroup_limit(), (4 * GiB, 0))

    def test_levels_aligns_with_actual_fence_mode_not_only_env(self):
        with machine("desktop-amd", writable=True) as root, \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LODGER_FENCE", None)
            write(root, "/proc/self/cgroup", "0::" + OWN + "\n")
            write(root, "/sys/fs/cgroup" + OWN + "/memory.max", str(3 * GiB) + "\n")
            write(root, "/sys/fs/cgroup" + OWN + "/memory.current", str(GiB) + "\n")

            # In systemd mode, model runs in a sibling unit under app.slice -> own unit cap ignored
            with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")):
                self.assertIsNone(host.cgroup_limit())

            # When fence.mode() fell back to 'none' or 'cgroup' (even without LODGER_FENCE env),
            # model runs inside lodger's own cgroup -> own unit cap MUST apply
            for kind in ("none", "cgroup"):
                with mock.patch("lodger.fence.mode", return_value=(kind, "fallback")):
                    self.assertEqual(host.cgroup_limit(), (3 * GiB, 2 * GiB), kind)

    def test_v1_prefers_total_fields_and_subtracts_dirty(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/proc/self/cgroup", "12:memory:/docker/abc\n")
            write(root, "/sys/fs/cgroup/memory/memory.limit_in_bytes", str(8 * GiB) + "\n")
            write(root, "/sys/fs/cgroup/memory/memory.usage_in_bytes", str(5 * GiB) + "\n")
            write(root, "/sys/fs/cgroup/memory/memory.stat",
                  f"total_inactive_file {GiB}\ninactive_file {GiB // 2}\ntotal_active_file {GiB}\ntotal_dirty {GiB // 4}\n")
            self.assertEqual(host.cgroup_limit(), (8 * GiB, 3 * GiB + 3 * (GiB // 4)))

            write(root, "/sys/fs/cgroup/memory/memory.stat",
                  f"inactive_file {GiB // 2}\nactive_file {GiB // 2}\ndirty {GiB // 4}\n")
            self.assertEqual(host.cgroup_limit(), (8 * GiB, 3 * GiB + GiB // 4))


if __name__ == "__main__":
    unittest.main()
