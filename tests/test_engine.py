"""How the engine is pointed at one card, on recorded machines (no llama.cpp, no card used)."""
import os
import shutil
import struct
import tempfile
import unittest
from unittest import mock

from lodger import engine, gpu
from tests.support import machine, write

LAYER = "/usr/share/vulkan/implicit_layer.d/VkLayer_MESA_device_select.json"


class EnvTest(unittest.TestCase):
    def test_this_pc_unchanged(self):
        with machine("desktop-amd"):
            card, igpu = gpu.devices()
            self.assertEqual(engine.for_device(card, have={"rocm"}),
                             {"backend": "rocm", "name": "ROCm0", "env": {"HIP_VISIBLE_DEVICES": "0"}})
            v = engine.for_device(card, have={"vulkan"})["env"]
            self.assertEqual(v, {"GGML_VK_VISIBLE_DEVICES": "0", "DRI_PRIME": "pci-0000_03_00_0",
                                 "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE": "1", "MESA_VK_DEVICE_SELECT": "1002:747e!"})

    def test_child_env(self):
        environ = {"PATH": "/usr/bin", "ROCR_VISIBLE_DEVICES": "1", "GPU_DEVICE_ORDINAL": "1", "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
                   "RADV_PERFTEST": "sam", "LD_LIBRARY_PATH": "/opt/rocm/lib", "LLAMA_ARG_CTX_SIZE": "99", "LLAMA_API_KEY": "k"}
        put, drop = engine.child_env({"HIP_VISIBLE_DEVICES": "0"}, environ)
        self.assertEqual(put, {"HSA_OVERRIDE_GFX_VERSION": "11.0.0", "RADV_PERFTEST": "sam",
                               "LD_LIBRARY_PATH": "/opt/rocm/lib", "HIP_VISIBLE_DEVICES": "0"})
        self.assertNotIn("PATH", put)                         # not a runtime setting: each fence keeps its own
        for v in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES", "LLAMA_ARG_CTX_SIZE", "LLAMA_API_KEY"):
            self.assertIn(v, drop)
        self.assertNotIn("HIP_VISIBLE_DEVICES", drop)


class UnknownDriverTest(unittest.TestCase):
    def test_nouveau_is_not_used(self):
        with machine("laptop-nvidia", writable=True) as root:
            os.remove(os.path.join(root, "sys/bus/pci/devices/0000:01:00.0/driver"))
            os.symlink("../../../../bus/pci/drivers/nouveau", os.path.join(root, "sys/bus/pci/devices/0000:01:00.0/driver"))
            card = gpu.choose("01:00.0")                       # an explicit gpu = <pci> still finds it
            t = engine.for_device(card, have={"cuda", "vulkan"})
            self.assertIn("nouveau", t["why"])
            self.assertNotIn("env", t)

    def test_cuda_without_an_index(self):
        with machine("laptop-nvidia"):
            card = gpu.choose("01:00.0")
            self.assertIn("CUDA doesn't list", engine.for_device(card, devices=[], have={"cuda"})["why"])


class VulkanLayerTest(unittest.TestCase):
    def test_layer_found_in_the_recording(self):
        with machine("desktop-amd"):
            self.assertTrue(engine.vulkan_layer().endswith("VkLayer_MESA_device_select.json"))

    def test_without_the_layer_two_cards_are_ambiguous(self):
        with machine("desktop-amd", writable=True) as root:
            os.remove(os.path.join(root, LAYER.lstrip("/")))
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/nonexistent", "XDG_CONFIG_HOME": "/nonexistent"}):
                self.assertIsNone(engine.vulkan_layer())
                card = gpu.choose()
                self.assertIn("device-select layer", engine.for_device(card, have={"vulkan"})["why"])
                self.assertEqual(engine.for_device(card, have={"rocm", "vulkan"})["backend"], "rocm")

    def test_without_the_layer_one_card_is_fine_unless_lavapipe(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            card = gpu.Device("0000:01:00.0")
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/nonexistent", "XDG_CONFIG_HOME": "/nonexistent"}), \
                    mock.patch("lodger.engine.vulkan_layer", return_value=None):
                self.assertIn("why", engine.for_device(card, have={"vulkan"}))          # the Intel graphics is listed too
                self.assertIsNone(engine.vulkan_ambiguous(card, [card]))
                write(root, "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json", "{}")
                self.assertIsNotNone(engine.vulkan_ambiguous(card, [card]))

    def test_nvidia_kept_off_for_another_card(self):
        with machine("laptop-nvidia"), mock.patch("lodger.engine.vulkan_layer", return_value=None):
            devs = gpu.devices()
            igpu = devs[0]
            self.assertIsNone(engine.vulkan_ambiguous(igpu, devs))   # NVIDIA's driver is disabled for it
            self.assertEqual(engine.vulkan_env(igpu, devs)["VK_LOADER_DRIVERS_DISABLE"], "*nvidia*")


class CudaDriverTest(unittest.TestCase):
    def test_driver_too_old_for_the_build_falls_back_to_vulkan(self):
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            devs = gpu.devices()
            card = devs[1]
            with mock.patch("lodger.engine.cuda_major", return_value=13), \
                    mock.patch("lodger.engine.vulkan_layer", return_value="/x"):
                t = engine.for_device(card, devs, have={"cuda", "vulkan"})
                self.assertEqual(t["backend"], "vulkan")
                self.assertIn("580", engine.for_device(card, devs, have={"cuda"})["why"])
            with mock.patch("lodger.engine.cuda_major", return_value=12):
                self.assertEqual(engine.for_device(card, devs, have={"cuda"})["env"],
                                 {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"})


def _write_elf64(path, needed=(), payload=b""):
    strtab = bytearray(b"\x00")
    dyn = bytearray()
    for lib in needed:
        off = len(strtab)
        strtab.extend(lib.encode() + b"\x00")
        dyn.extend(struct.pack("<QQ", 1, off))  # DT_NEEDED
    dyn.extend(struct.pack("<QQ", 0, 0))        # DT_NULL
    ehdr_sz = 64
    sh_sz = 64
    str_off = ehdr_sz
    dyn_off = str_off + len(strtab)
    pay_off = dyn_off + len(dyn)
    shoff = pay_off + len(payload)
    ehdr = bytearray(ehdr_sz)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4], ehdr[5], ehdr[6] = 2, 1, 1         # ELFCLASS64, ELFDATA2LSB, EV_CURRENT
    struct.pack_into("<HHI", ehdr, 16, 2, 62, 1)
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHHHHH", ehdr, 52, ehdr_sz, 0, 0, sh_sz, 3, 0)
    sh0 = b"\x00" * sh_sz
    sh1 = bytearray(sh_sz)
    struct.pack_into("<IIQQQQIIQQ", sh1, 0, 0, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0)   # SHT_STRTAB
    sh2 = bytearray(sh_sz)
    struct.pack_into("<IIQQQQIIQQ", sh2, 0, 0, 6, 0, 0, dyn_off, len(dyn), 1, 0, 8, 16)     # SHT_DYNAMIC -> sh_link=1
    with open(path, "wb") as f:
        f.write(ehdr + bytes(strtab) + bytes(dyn) + payload + sh0 + bytes(sh1) + bytes(sh2))


def _write_elf64_sections(path, sections):
    """Write a minimal valid ELF64 with named SHT_PROGBITS sections: list of (name_bytes, data_bytes)."""
    shstr = bytearray(b"\x00")
    entries = []
    ehdr_sz = 64
    sh_sz = 64
    cur = ehdr_sz
    body = bytearray()
    for name, data in sections:
        name_off = len(shstr)
        shstr.extend(name + b"\x00")
        entries.append((name_off, 1, cur, len(data)))  # SHT_PROGBITS
        body.extend(data)
        cur += len(data)
    shstr_name_off = len(shstr)
    shstr.extend(b".shstrtab\x00")
    shstr_off = cur
    body.extend(shstr)
    cur += len(shstr)
    shoff = cur
    n_sh = 1 + len(entries) + 1
    ehdr = bytearray(ehdr_sz)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4], ehdr[5], ehdr[6] = 2, 1, 1
    struct.pack_into("<HHI", ehdr, 16, 2, 62, 1)
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHHHHH", ehdr, 52, ehdr_sz, 0, 0, sh_sz, n_sh, n_sh - 1)
    shdrs = bytearray(b"\x00" * sh_sz)
    for name_off, sh_type, s_off, s_sz in entries:
        sh = bytearray(sh_sz)
        struct.pack_into("<IIQQQQIIQQ", sh, 0, name_off, sh_type, 2, 0, s_off, s_sz, 0, 0, 1, 0)
        shdrs.extend(sh)
    sh_str = bytearray(sh_sz)
    struct.pack_into("<IIQQQQIIQQ", sh_str, 0, shstr_name_off, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)
    shdrs.extend(sh_str)
    with open(path, "wb") as f:
        f.write(bytes(ehdr) + bytes(body) + bytes(shdrs))


class VulkanIcdDisambiguationTest(unittest.TestCase):
    def test_amd_radv_vs_amdvlk_sets_driver_files(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/usr/share/vulkan/icd.d/amd_icd64.json", '{"ICD": {"library_path": "amdvlk64.so"}}')
            card, igpu = gpu.devices()
            radv = "/usr/share/vulkan/icd.d/radeon_icd.json"
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/nonexistent", "XDG_CONFIG_HOME": "/nonexistent",
                                              "XDG_DATA_DIRS": "/usr/share"}):
                env = engine.vulkan_env(card, [card, igpu])
                self.assertEqual(env["VK_DRIVER_FILES"], radv)
                self.assertEqual(env["VK_ICD_FILENAMES"], radv)
                with mock.patch("lodger.engine.vulkan_layer", return_value=None):
                    self.assertIsNone(engine.vulkan_ambiguous(card, [card]))
                    self.assertIsNotNone(engine.vulkan_ambiguous(card, [card, igpu]))

    def test_nvidia_vs_nvk_and_32bit_filtering(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/usr/share/vulkan/icd.d/radeon_icd.i686.json", "{}")
            write(root, "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json", "{}")
            write(root, "/usr/share/vulkan/icd.d/amd_icd64.json", "{}")
            card, _ = gpu.devices()
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/nonexistent", "XDG_CONFIG_HOME": "/nonexistent",
                                              "XDG_DATA_DIRS": "/usr/share"}):
                env = engine.vulkan_env(card, [card])
                self.assertEqual(env["VK_DRIVER_FILES"],
                                 "/usr/share/vulkan/icd.d/radeon_icd.json:/usr/share/vulkan/icd.d/radeon_icd.x86_64.json")
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/usr/share/vulkan/icd.d/nvidia_icd.json", "{}")
            write(root, "/usr/share/vulkan/icd.d/nouveau_icd.x86_64.json", "{}")
            nv = gpu.Device("0000:01:00.0")
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/nonexistent", "XDG_CONFIG_HOME": "/nonexistent",
                                              "XDG_DATA_DIRS": "/usr/share"}):
                env = engine.vulkan_env(nv, [nv])
                self.assertEqual(env["VK_DRIVER_FILES"], "/usr/share/vulkan/icd.d/nvidia_icd.json")
                self.assertEqual(env["VK_ICD_FILENAMES"], "/usr/share/vulkan/icd.d/nvidia_icd.json")

    def test_custom_named_lib32_icd_is_filtered_out(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/usr/share/vulkan/icd.d/01_custom_radv.json",
                  '{"ICD": {"library_path": "/usr/lib/libvulkan_radeon.so"}}')
            write(root, "/usr/share/vulkan/icd.d/03_custom_amd.json",
                  '{"ICD": {"library_path": "/usr/lib/amdvlk64.so"}}')
            write(root, "/usr/share/vulkan/icd.d/04_custom_radv_alt.json",
                  '{"ICD": {"library_path": "/usr/lib32/libvulkan_radeon.so"}}')
            self.assertEqual(engine._classify_icd("/usr/share/vulkan/icd.d/01_custom_radv.json"), ("radv", False))
            self.assertEqual(engine._classify_icd("/usr/share/vulkan/icd.d/04_custom_radv_alt.json"), ("radv", True))
            card, _ = gpu.devices()
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/nonexistent", "XDG_CONFIG_HOME": "/nonexistent",
                                              "XDG_DATA_DIRS": "/usr/share"}):
                env = engine.vulkan_env(card, [card])
            files = env["VK_DRIVER_FILES"].split(":")
            self.assertIn("/usr/share/vulkan/icd.d/01_custom_radv.json", files)
            self.assertNotIn("/usr/share/vulkan/icd.d/04_custom_radv_alt.json", files)


class StaticBuildAndDescribeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="lodger-static-")
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_zero_byte_placeholders_stay_cpu_only(self):
        for n in ("llama-server", "llama-fit-params", "llama-cli"):
            open(os.path.join(self.tmp, n), "wb").close()
        self.assertEqual(engine.backends(self.tmp), set())
        self.assertIsNone(engine.cuda_major(self.tmp))

    def test_static_elf_needed_and_markers(self):
        srv = os.path.join(self.tmp, "llama-server")
        _write_elf64(srv, needed=("libvulkan.so.1",))
        self.assertEqual(engine.backends(self.tmp), {"vulkan"})
        _write_elf64(srv, needed=("libamdhip64.so.6",))
        self.assertEqual(engine.backends(self.tmp), {"rocm"})
        _write_elf64(srv, needed=("libcudart.so.13",))
        self.assertEqual(engine.backends(self.tmp), {"cuda"})
        self.assertEqual(engine.cuda_major(self.tmp), 13)
        # ggml_backend_cuda_reg is also embedded in ggml-hip; must not trigger cuda
        _write_elf64(srv, payload=b"ggml_backend_cuda_reg\x00hipGetDeviceCount\x00")
        self.assertEqual(engine.backends(self.tmp), {"rocm"})
        _write_elf64(srv, payload=b"cudaGetDeviceCount\x00")
        self.assertEqual(engine.backends(self.tmp), {"cuda"})

    def test_describe_includes_llama_cli(self):
        for n in ("llama-server", "llama-fit-params"):
            open(os.path.join(self.tmp, n), "wb").close()
        with mock.patch.dict(os.environ, {"LODGER_LLAMA_CPP": self.tmp}):
            d = engine.describe()
            self.assertFalse(d["llama-cli"])
            open(os.path.join(self.tmp, "llama-cli"), "wb").close()
            self.assertTrue(engine.describe()["llama-cli"])

    def test_device_args_includes_n_cpu_ffn(self):
        with machine("desktop-amd"), mock.patch("lodger.engine.backends", return_value={"vulkan"}):
            card = gpu.choose()
            args, _ = engine.device_args(41, card, n_cpu_moe=0, moe_cache_mib=0, n_cpu_ffn=5)
            self.assertIn("--n-cpu-ffn", args)
            self.assertEqual(args[args.index("--n-cpu-ffn") + 1], "5")
            args0, _ = engine.device_args(41, card, n_cpu_moe=0, moe_cache_mib=0, n_cpu_ffn=0)
            self.assertNotIn("--n-cpu-ffn", args0)
            cpu_args, _ = engine.device_args(0, None, n_cpu_ffn=5)
            self.assertEqual(cpu_args, ["--device", "none", "-ngl", "0"])

    def test_device_args_moe_cache_cpu_share(self):
        with machine("desktop-amd"), mock.patch("lodger.engine.backends", return_value={"vulkan"}):
            card = gpu.choose()
            # Default 0.0: unchanged output
            args_def, _ = engine.device_args(41, card, n_cpu_moe=10, moe_cache_mib=2048)
            self.assertNotIn("--moe-cache-cpu-share", args_def)
            # Positive share with n_cpu_moe > 0 emits flag (with auto cache or user-set cache)
            args_share, _ = engine.device_args(41, card, n_cpu_moe=10, moe_cache_mib=2048, moe_cache_cpu_share=0.25)
            self.assertEqual(args_share[args_share.index("--moe-cache-cpu-share") + 1], "0.25")
            args_user_cache, _ = engine.device_args(41, card, n_cpu_moe=10, moe_cache_mib=0, moe_cache_cpu_share=0.25)
            self.assertEqual(args_user_cache[args_user_cache.index("--moe-cache-cpu-share") + 1], "0.25")
            # No offload or CPU-only never emits it
            args_full, _ = engine.device_args(41, card, n_cpu_moe=0, moe_cache_mib=0, moe_cache_cpu_share=0.25)
            self.assertNotIn("--moe-cache-cpu-share", args_full)
            cpu_args, _ = engine.device_args(0, None, n_cpu_moe=10, moe_cache_cpu_share=0.25)
            self.assertEqual(cpu_args, ["--device", "none", "-ngl", "0"])

    def test_supports_flag_probing_and_caching(self):
        import subprocess
        bin_sub = os.path.join(self.tmp, "build", "bin")
        os.makedirs(bin_sub, exist_ok=True)
        srv = os.path.join(bin_sub, "llama-server")
        with open(srv, "wb") as f:
            f.write(b"#!/bin/sh\nexec /nix/store/xyz/bin/.llama-server-wrapped \"$@\"\n")
        os.chmod(srv, 0o755)
        engine._flag_cache.clear()
        help_text = (
            "-fa, --flash-attn [on|off|auto]  flash attention\n"
            "--moe-cache-cpu-share F          share of MoE misses\n"
            "--cache-reuse N                  reuse kv via shift\n"
        )
        cp = subprocess.CompletedProcess([srv, "--help"], 0, stdout=help_text, stderr="")
        with mock.patch("lodger.engine.subprocess.run", return_value=cp) as run_m:
            # Works with root dir or bin dir, with or without leading --, even without --help in script text
            self.assertTrue(engine.supports_flag(self.tmp, "--moe-cache-cpu-share"))
            self.assertTrue(engine.supports_flag(bin_sub, "cache-reuse"))
            self.assertTrue(engine.supports_flag(self.tmp, "-fa"))
            self.assertFalse(engine.supports_flag(self.tmp, "--nonexistent-flag"))
            # Cached: subprocess.run called only once, with GPU-safe env
            self.assertEqual(run_m.call_count, 1)
            env = run_m.call_args.kwargs["env"]
            self.assertEqual(env["HIP_VISIBLE_DEVICES"], "-1")
            self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "-1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(env["GGML_VK_VISIBLE_DEVICES"], "")
            self.assertEqual(env["VK_LOADER_DRIVERS_DISABLE"], "*nvidia*")
            self.assertEqual(env["GGML_NO_BACKTRACE"], "1")
            # Re-probes if wrapper script file changes
            with open(srv, "wb") as f:
                f.write(b"#!/bin/sh\nexec /nix/store/v2/bin/.llama-server-wrapped \"$@\"\n")
            os.chmod(srv, 0o755)
            self.assertTrue(engine.supports_flag(self.tmp, "--cache-reuse"))
            self.assertEqual(run_m.call_count, 2)
        # Missing binary or subprocess error returns False cleanly
        self.assertFalse(engine.supports_flag(os.path.join(self.tmp, "missing"), "--cache-reuse"))
        with open(srv, "wb") as f:
            f.write(b"#!/bin/sh\nexec /nix/store/v3/bin/llama-server \"$@\"\n")
        os.chmod(srv, 0o755)
        with mock.patch("lodger.engine.subprocess.run", side_effect=OSError("exec failed")):
            self.assertFalse(engine.supports_flag(self.tmp, "--cache-reuse"))

    def test_supports_flag_non_elf_empty_or_non_executable_skips_subprocess(self):
        bin_sub = os.path.join(self.tmp, "bin")
        os.makedirs(bin_sub, exist_ok=True)
        srv = os.path.join(bin_sub, "llama-server")
        for body, mode in (
            (b"", 0o755),
            (b"#!/bin/sh\necho running\n", 0o644),
            (b'#!/usr/bin/env python3\nhost = parsed.get("--host", "127.0.0.1")\n', 0o644),
        ):
            with open(srv, "wb") as f:
                f.write(body)
            os.chmod(srv, mode)
            engine._flag_cache.clear()
            with mock.patch("lodger.engine.subprocess.run", side_effect=AssertionError("must not spawn")):
                self.assertFalse(engine.supports_flag(self.tmp, "--cache-reuse"), (body, oct(mode)))
                self.assertFalse(engine.supports_flag(self.tmp, "--moe-cache-cpu-share"), (body, oct(mode)))

    def test_supports_flag_elf_zero_subprocess_bounded_and_siblings(self):
        real_dir = os.path.join(self.tmp, "b9999")
        os.makedirs(real_dir, exist_ok=True)
        cur_link = os.path.join(self.tmp, "current")
        os.symlink(real_dir, cur_link)
        srv = os.path.join(real_dir, "llama-server")
        # 1) Direct ELF without .rodata (full-file fallback) + bounded matching
        _write_elf64(srv, payload=b"\x00--cache-reuse-foo\x00-ext-factor\x00beta-fast\x00--direct-flag\x00")
        engine._flag_cache.clear()
        with mock.patch("lodger.engine.subprocess.run", side_effect=AssertionError("must not spawn")):
            self.assertTrue(engine.supports_flag(cur_link, "--direct-flag"))
            self.assertTrue(engine.supports_flag(cur_link, "direct-flag"))
            self.assertTrue(engine.supports_flag(cur_link, "--cache-reuse-foo"))
            self.assertFalse(engine.supports_flag(cur_link, "--cache-reuse"))
            self.assertFalse(engine.supports_flag(cur_link, "-fa"))
            self.assertFalse(engine.supports_flag(cur_link, "--not-a-real-flag"))
            self.assertFalse(engine.supports_flag(cur_link, "--caf\u00e9"))
            self.assertFalse(engine.supports_flag(cur_link, ""))
            self.assertFalse(engine.supports_flag(cur_link, None))

        # 2) Thin ELF with .rodata + sibling common/server .so libraries + symlink deduplication
        _write_elf64_sections(srv, [(b".text", b"ASCII--in-text-only"), (b".rodata", b"--at-rodata-start\x00")])
        lib_common = os.path.join(real_dir, "libllama-common.so.1.1.1")
        _write_elf64_sections(
            lib_common,
            [(b".rodata", b"\x00-fa\x00--cache-reuse\x00--moe-cache-cpu-share\x00--cache-reuse-extra\x00")],
        )
        os.symlink("libllama-common.so.1.1.1", os.path.join(real_dir, "libllama-common.so.1"))
        os.symlink("libllama-common.so.1", os.path.join(real_dir, "libllama-common.so"))
        lib_server = os.path.join(real_dir, "libllama-server-impl.so")
        _write_elf64_sections(lib_server, [(b".rodata", b"\x00--server-only-flag\x00")])
        lib_other = os.path.join(real_dir, "libggml-vulkan.so")
        _write_elf64_sections(lib_other, [(b".rodata", b"\x00--unrelated-lib-flag\x00")])

        targets = engine._elf_flag_targets(os.path.realpath(srv))
        self.assertEqual(targets, [os.path.realpath(srv), os.path.realpath(lib_common), os.path.realpath(lib_server)])

        engine._flag_cache.clear()
        with mock.patch("lodger.engine.subprocess.run", side_effect=AssertionError("must not spawn")):
            self.assertTrue(engine.supports_flag(cur_link, "--at-rodata-start"))
            self.assertFalse(engine.supports_flag(cur_link, "--in-text-only"))
            self.assertTrue(engine.supports_flag(cur_link, "--cache-reuse"))
            self.assertTrue(engine.supports_flag(cur_link, "--moe-cache-cpu-share"))
            self.assertTrue(engine.supports_flag(cur_link, "-fa"))
            self.assertTrue(engine.supports_flag(cur_link, "--server-only-flag"))
            self.assertFalse(engine.supports_flag(cur_link, "--unrelated-lib-flag"))
            self.assertFalse(engine.supports_flag(cur_link, "--not-a-real-flag"))
            # Cached hits do not re-scan files
            with mock.patch("lodger.engine._elf_file_has_flag", side_effect=AssertionError("should be cached")):
                self.assertTrue(engine.supports_flag(cur_link, "--cache-reuse"))
                self.assertFalse(engine.supports_flag(cur_link, "--not-a-real-flag"))
            # Binary change invalidates cache
            _write_elf64_sections(srv, [(b".rodata", b"\x00--brand-new-flag\x00")])
            self.assertTrue(engine.supports_flag(cur_link, "--brand-new-flag"))

            # Companion .so rebuild invalidates cache without relinking llama-server
            self.assertFalse(engine.supports_flag(cur_link, "--so-new-flag"))
            _write_elf64_sections(
                lib_common,
                [(b".rodata", b"\x00-fa\x00--cache-reuse\x00--moe-cache-cpu-share\x00--so-new-flag\x00")],
            )
            self.assertTrue(engine.supports_flag(cur_link, "--so-new-flag"))

            # llama-cli excludes lib*server*.so* and known server-only flags from libllama-common.so
            cli_bin = os.path.join(real_dir, "llama-cli")
            _write_elf64_sections(cli_bin, [(b".rodata", b"\x00--cli-own-flag\x00")])
            cli_targets = engine._elf_flag_targets(os.path.realpath(cli_bin), binary="llama-cli")
            self.assertEqual(cli_targets, [os.path.realpath(cli_bin), os.path.realpath(lib_common)])
            self.assertTrue(engine.supports_flag(cur_link, "--cli-own-flag", binary="llama-cli"))
            self.assertTrue(engine.supports_flag(cur_link, "--moe-cache-cpu-share", binary="llama-cli"))
            self.assertFalse(engine.supports_flag(cur_link, "--server-only-flag", binary="llama-cli"))
            self.assertFalse(engine.supports_flag(cur_link, "--cache-reuse", binary="llama-cli"))
            self.assertTrue(engine.supports_flag(cur_link, "--cache-reuse", binary="llama-server"))

        # 3) ../lib/libcommon.so discovery when binary lives in bin/
        inst_dir = os.path.join(self.tmp, "installed")
        os.makedirs(os.path.join(inst_dir, "bin"), exist_ok=True)
        os.makedirs(os.path.join(inst_dir, "lib"), exist_ok=True)
        srv2 = os.path.join(inst_dir, "bin", "llama-server")
        _write_elf64_sections(srv2, [(b".rodata", b"\x00--srv-only\x00")])
        libcommon = os.path.join(inst_dir, "lib", "libcommon.so.0")
        _write_elf64_sections(libcommon, [(b".rodata", b"\x00--load-mode\x00--n-cpu-ffn\x00")])
        engine._flag_cache.clear()
        with mock.patch("lodger.engine.subprocess.run", side_effect=AssertionError("must not spawn")):
            self.assertTrue(engine.supports_flag(inst_dir, "--load-mode"))
            self.assertTrue(engine.supports_flag(inst_dir, "--n-cpu-ffn"))

    def test_explicit_backend_override_in_for_device_and_device_args(self):
        with machine("desktop-amd"):
            card, _ = gpu.devices()
            # Default / auto follows PREFER (rocm over vulkan on AMD)
            self.assertEqual(engine.for_device(card, have={"rocm", "vulkan"})["backend"], "rocm")
            self.assertEqual(engine.for_device(card, have={"rocm", "vulkan"}, backend="auto")["backend"], "rocm")
            # Explicit vulkan overrides PREFER when supported by build
            vk = engine.for_device(card, have={"rocm", "vulkan"}, backend="vulkan")
            self.assertEqual(vk["backend"], "vulkan")
            self.assertEqual(vk["name"], "Vulkan0")
            # Missing backend, incompatible vendor, and cpu return why
            self.assertIn("not in this llama.cpp build",
                          engine.for_device(card, have={"vulkan"}, backend="rocm")["why"])
            self.assertIn("can't drive a AMD card",
                          engine.for_device(card, have={"cuda", "vulkan"}, backend="cuda")["why"])
            self.assertIn("cpu", engine.for_device(card, have={"rocm"}, backend="cpu")["why"])
            # device_args forwards backend=
            with mock.patch("lodger.engine.backends", return_value={"rocm", "vulkan"}):
                args_def, _ = engine.device_args(41, card)
                args_vk, _ = engine.device_args(41, card, backend="vulkan")
            self.assertEqual(args_def[:2], ["--device", "ROCm0"])
            self.assertEqual(args_vk[:2], ["--device", "Vulkan0"])


def _write_elf_phdr(path, *, ei_class=2, endian="<", needed=(), ph_truncate=False, no_dyn=False,
                    strsz_override=None, strtab_outside=False):
    strtab = bytearray(b"\x00")
    dyn_entries = []
    for lib in needed:
        off = len(strtab)
        strtab.extend(lib.encode() + b"\x00")
        dyn_entries.append((1, off))  # DT_NEEDED
    ehdr_sz = 64 if ei_class == 2 else 52
    ph_sz = 56 if ei_class == 2 else 32
    n_ph = 1 if no_dyn else 2
    phoff = ehdr_sz
    str_off = phoff + n_ph * ph_sz
    str_sz = len(strtab) if strsz_override is None else strsz_override
    base_va = 0x400000
    str_va = (base_va + 0x100000) if strtab_outside else (base_va + str_off)
    dyn_entries.extend([(5, str_va), (10, str_sz), (0, 0)])  # DT_STRTAB, DT_STRSZ, DT_NULL
    dyn_fmt = endian + ("QQ" if ei_class == 2 else "II")
    dyn = b"".join(struct.pack(dyn_fmt, tag, val) for tag, val in dyn_entries)
    dyn_off = str_off + len(strtab)
    total_sz = dyn_off + len(dyn)
    ehdr = bytearray(ehdr_sz)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4], ehdr[5], ehdr[6] = ei_class, 1 if endian == "<" else 2, 1
    struct.pack_into(endian + "HHI", ehdr, 16, 2, 62 if ei_class == 2 else 3, 1)
    if ei_class == 2:
        struct.pack_into(endian + "QQ", ehdr, 32, phoff, 0)
        struct.pack_into(endian + "HHHHHH", ehdr, 52, ehdr_sz, ph_sz, n_ph, 64, 0, 0)
        ph_load = struct.pack(endian + "IIQQQQQQ", 1, 5, 0, base_va, base_va, total_sz, total_sz, 0x1000)
        ph_dyn = struct.pack(endian + "IIQQQQQQ", 2, 6, dyn_off, base_va + dyn_off,
                             base_va + dyn_off, len(dyn), len(dyn), 8)
    else:
        struct.pack_into(endian + "II", ehdr, 28, phoff, 0)
        struct.pack_into(endian + "HHHHHH", ehdr, 40, ehdr_sz, ph_sz, n_ph, 40, 0, 0)
        ph_load = struct.pack(endian + "IIIIIIII", 1, 0, base_va, base_va, total_sz, total_sz, 5, 0x1000)
        ph_dyn = struct.pack(endian + "IIIIIIII", 2, dyn_off, base_va + dyn_off,
                             base_va + dyn_off, len(dyn), len(dyn), 6, 4)
    data = bytes(ehdr) + ph_load + (b"" if no_dyn else ph_dyn) + bytes(strtab) + dyn
    if ph_truncate:
        data = data[:phoff + ph_sz - 4]
    with open(path, "wb") as f:
        f.write(data)


class ElfPhdrFallbackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="lodger-elf-phdr-")
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_phdr_only_elf64_le_and_elf32_be(self):
        p64 = os.path.join(self.tmp, "elf64")
        _write_elf_phdr(p64, ei_class=2, endian="<", needed=("libvulkan.so.1",))
        self.assertEqual(engine._elf_needed(p64), ["libvulkan.so.1"])

        p32 = os.path.join(self.tmp, "elf32be")
        _write_elf_phdr(p32, ei_class=1, endian=">", needed=("libcudart.so.12",))
        self.assertEqual(engine._elf_needed(p32), ["libcudart.so.12"])

    def test_phdr_corrupt_and_missing_cases(self):
        for name, kw in (
            ("trunc", {"ph_truncate": True}),
            ("nodyn", {"no_dyn": True}),
            ("bigstr", {"strsz_override": (32 << 20) + 1}),
            ("outside", {"strtab_outside": True}),
        ):
            p = os.path.join(self.tmp, name)
            _write_elf_phdr(p, needed=("libvulkan.so.1",), **kw)
            self.assertEqual(engine._elf_needed(p), [], name)
        self.assertIsNone(engine._elf_needed(os.path.join(self.tmp, "missing")))


if __name__ == "__main__":
    unittest.main()
