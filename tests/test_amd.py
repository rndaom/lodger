import os
import unittest

from lodger import gpu, sysmem
from lodger.gpu import amd
from tests.support import machine, write

GiB, MiB = 1 << 30, 1 << 20


class AmdApuCarveoutTest(unittest.TestCase):
    def test_zero_vram_with_gtt_is_readable_and_in_cards(self):
        with machine("laptop-apu", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:c4:00.0/mem_info_vram_total", "0\n")
            write(root, "/sys/bus/pci/devices/0000:c4:00.0/mem_info_vram_used", "0\n")
            d = gpu.choose()
            self.assertIsNotNone(d)
            self.assertEqual(d.memory()["gtt_total"], 14 * GiB)
            self.assertEqual(d.carveout(), {"total": 0, "used": 0, "free": 0})
            self.assertEqual(d.free(), 12 * GiB)
            self.assertEqual(len(sysmem.cards()), 1)

    def test_large_uma_carveout_included_in_free_total_and_carveout(self):
        with machine("laptop-apu", writable=True) as root:
            dev = "/sys/bus/pci/devices/0000:c4:00.0"
            write(root, "/proc/sys/kernel/osrelease", "6.12.0-1-amd64\n")
            write(root, f"{dev}/mem_info_vram_total", str(64 * GiB) + "\n")
            write(root, f"{dev}/mem_info_vram_used", str(4 * GiB) + "\n")
            write(root, f"{dev}/mem_info_gtt_total", str(32 * GiB) + "\n")
            write(root, f"{dev}/mem_info_gtt_used", str(2 * GiB) + "\n")
            d = gpu.Device("0000:c4:00.0")
            self.assertTrue(d.integrated)
            self.assertEqual(d.carveout(), {"total": 64 * GiB, "used": 4 * GiB, "free": 60 * GiB})
            # MemAvailable in laptop-apu is 18 GiB, GTT free is 30 GiB -> min(18, 30) + 60 = 78 GiB
            self.assertEqual(d.free(), 78 * GiB)
            self.assertEqual(d.total(), 96 * GiB)

    def test_small_carveout_preserved_and_negative_clamped(self):
        with machine("laptop-apu", writable=True) as root:
            d = gpu.choose()
            self.assertEqual(d.carveout(), {"total": 512 * MiB, "used": 300 * MiB, "free": 212 * MiB})
            self.assertEqual(d.free(), 12 * GiB)
            self.assertEqual(d.total(), 14 * GiB)
            write(root, "/sys/bus/pci/devices/0000:c4:00.0/mem_info_gtt_used", str(16 * GiB) + "\n")
            self.assertEqual(d.free(), 0)


class KfdIndexTest(unittest.TestCase):
    def test_malformed_pci_and_kfd_nodes_skipped_safely(self):
        with machine("desktop-amd", writable=True) as root:
            bad_dev = gpu.Device("0000:03:00.0")
            bad_dev.pci = "not-a-pci"
            self.assertIsNone(amd.kfd_index(bad_dev))

            # Insert a non-compute KFD node (simd_count 0) and a malformed node before node 1 (7800 XT)
            nodes = "/sys/class/kfd/kfd/topology/nodes"
            write(root, f"{nodes}/0/gpu_id", "999\n")
            write(root, f"{nodes}/0/properties", "simd_count 0\nlocation_id 768\ndomain 0\n")
            os.makedirs(os.path.join(root, f"{nodes}/99".lstrip("/")), exist_ok=True)
            write(root, f"{nodes}/99/gpu_id", "1234\n")
            write(root, f"{nodes}/99/properties", "simd_count 16\nlocation_id not_an_int\ndomain 0\n")

            card, igpu = gpu.devices()
            self.assertEqual(amd.kfd_index(card), 0)
            self.assertEqual(amd.kfd_index(igpu), 1)


if __name__ == "__main__":
    unittest.main()
