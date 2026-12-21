"""Apps lodger can't look into (another user's game, a root compositor, a system container): the kernel hides
their fdinfo, so they are found from the whole card's numbers minus every app lodger can see."""
import threading
import unittest
from unittest import mock

from lodger import gpu, neighbors
from lodger.gpu import fdinfo
from lodger.neighbors import UNSEEN, Neighbors
from tests.support import machine, read, write

MiB, GiB = 1 << 20, 1 << 30
DEAD = 4194305                  # above any pid_max: a pid no process has


class Card:
    """A card where the test sets each app's busy share and memory, and what the whole card shows."""
    pci = "0000:03:00.0"
    integrated = False

    def __init__(self):
        self.t = 1000.0
        self.apps = {}          # pid -> [busy share, vram, gtt, busy ns so far]
        self.hidden_busy = 0.0  # what apps lodger can't see add to the whole card
        self.hidden_vram = 0
        self.lag = 0            # memory an app freed that the card still shows
        self.base = 300 * MiB   # the kernel's own

    def advance(self, dt):
        self.t += dt
        for a in self.apps.values():
            a[3] += int(a[0] * dt * 1e9)

    def usage(self, pids):
        return {p: {"vram": a[1], "gtt": a[2], "busy_ns": a[3], "cycles": {}} for p, a in self.apps.items() if p in pids}

    def whole(self):
        busy = min(1.0, sum(a[0] for a in self.apps.values()) + self.hidden_busy)
        return {"busy": busy, "used": self.base + self.lag + self.hidden_vram + sum(a[1] for a in self.apps.values())}


class Run:
    def __init__(self, card, ours=(), names=None):
        self.card, self.names = card, names or {}
        self.nb = Neighbors(card, ours=lambda: list(ours))

    def __enter__(self):
        c = self.card
        self.patches = [mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: c.t),
                        mock.patch("lodger.sysmem.pids", side_effect=lambda: sorted(c.apps)),
                        mock.patch("lodger.sysmem.app_name", side_effect=lambda p: self.names.get(p, f"app{p}"))]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()

    def run(self, seconds, step=0.25, during=None):
        """Sample every `step` s; the first reason, or None."""
        n = int(seconds / step)
        for i in range(n):
            if during:
                during(i * step)
            r = self.nb.update()
            if r:
                return r
            self.card.advance(step)
        return None


class UnseenBusyTest(unittest.TestCase):
    def test_another_users_game_keeping_the_card_busy_is_seen(self):
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0]}      # the compositor
        c.hidden_busy = 0.6
        with Run(c) as r:
            why = r.run(6)
        self.assertIn(UNSEEN, why or "")
        self.assertIn("busy (60%)", why)

    def test_apps_lodger_sees_dont_leave_a_remainder(self):
        c = Card()
        c.apps = {10: [0.20, 300 * MiB, 0, 0], 11: [0.10, 200 * MiB, 0, 0]}
        c.hidden_busy = 0.03                         # what the card's own average adds on top (seen here: ~3%)
        with Run(c) as r:
            self.assertIsNone(r.run(10))

    def test_lodgers_own_busy_model_isnt_compared(self):
        # the card's average and the model's counters aren't measured alike: only judged while the model rests
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0], DEAD: [0.70, 8 * GiB, 0, 0]}
        c.hidden_busy = 0.3
        with Run(c, ours=[DEAD]) as r:
            self.assertIsNone(r.run(10))

    def test_lodgers_resting_model_and_a_hidden_game(self):
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0], DEAD: [0.0, 8 * GiB, 0, 0]}
        c.hidden_busy = 0.5
        with Run(c, ours=[DEAD]) as r:
            self.assertIn(UNSEEN, r.run(6) or "")

    def test_lodgers_own_rocm_model_isnt_a_stranger(self):
        # ROCm's compute queues bypass the kernel's per-app busy counters: the model's work shows only card-wide
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0], DEAD: [0.0, 8 * GiB, 0, 0]}
        c.hidden_busy = 0.9
        with Run(c, ours=[DEAD]) as r, mock.patch.object(fdinfo, "holds", side_effect=lambda pid, path: path == "/dev/kfd"):
            self.assertIsNone(r.run(10))

    def test_another_lodgers_rocm_model_isnt_a_stranger(self):
        # another lodger's model, in its lodger-* unit: grouped with lodger's own, and judged the same way
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0], 30: [0.0, 8 * GiB, 0, 0]}
        c.hidden_busy = 0.9
        with Run(c, names={30: neighbors.OURS}) as r, \
                mock.patch.object(fdinfo, "holds", side_effect=lambda pid, path: pid == 30 and path == "/dev/kfd"):
            self.assertIsNone(r.run(10))

    def test_another_lodgers_unfenced_rocm_model_isnt_a_stranger(self):
        # a 'none' fence: the model shares that lodger's cgroup, and only its LODGER_FENCE_NAME tells it apart
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0], 30: [0.0, 8 * GiB, 0, 0]}
        c.hidden_busy = 0.9
        with Run(c, names={30: "lodger"}) as r, \
                mock.patch.object(fdinfo, "holds", side_effect=lambda pid, path: pid == 30 and path == "/dev/kfd"), \
                mock.patch("lodger.fence.fence_name", side_effect=lambda pid: "lodger-4242-1" if int(pid) == 30 else None):
            self.assertIsNone(r.run(10))
            self.assertNotIn("lodger", r.nb._sample())

    def test_a_rocm_app_lodger_can_see_counts_through_the_whole_card(self):
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0], 20: [0.0, 2 * GiB, 0, 0]}     # its compute shows nowhere per app
        c.hidden_busy = 0.8
        with Run(c, names={20: "blender"}) as r:
            self.assertIn(UNSEEN, r.run(6) or "")

    def test_a_kernel_without_usage_stats_never_counts_lodgers_own_work(self):
        # lodger's model holds the card, but its fdinfo shows nothing: the whole card's numbers can't be split
        c = Card()
        c.hidden_busy = 0.9
        with Run(c, ours=[DEAD]) as r, mock.patch.object(fdinfo, "drm_fds", return_value=["5"]):
            self.assertIsNone(r.run(10))

    def test_a_new_app_lodger_can_see_is_named_not_called_unseen(self):
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0]}

        def start(t):
            if t == 0.5:                             # starts between two full scans
                c.apps[20] = [0.6, 900 * MiB, 0, 0]
        with Run(c, names={20: "game"}) as r:
            why = r.run(8, during=start)
        self.assertTrue(why and why.startswith("game "), why)


class UnseenMemoryTest(unittest.TestCase):
    def test_a_hidden_app_loading_is_seen(self):
        c = Card()
        c.apps = {10: [0.0, 300 * MiB, 0, 0]}

        def load(t):
            c.hidden_vram = min(GiB, int(t * 400 * MiB))
        with Run(c) as r:
            why = r.run(8, during=load)
        self.assertIn(UNSEEN, why or "")
        self.assertIn("MiB of graphics memory", why)

    def test_memory_freed_a_moment_late_isnt_a_stranger(self):
        c = Card()
        c.apps = {10: [0.0, 300 * MiB, 0, 0], 11: [0.0, 4 * GiB, 0, 0]}

        def close(t):
            if t == 3.0:                             # the game exits: its fdinfo goes at once...
                del c.apps[11]
                c.lag = 4 * GiB
            elif t == 3.5:                           # ...its memory half a second later
                c.lag = 0
        with Run(c) as r:
            self.assertIsNone(r.run(10, during=close))


class BuiltInGraphicsTest(unittest.TestCase):
    def test_an_app_loading_into_shared_memory_needs_the_card(self):
        c = Card()
        c.integrated = True
        c.apps = {10: [0.0, 64 * MiB, 200 * MiB, 0]}

        def load(t):
            c.apps[10][2] = 200 * MiB + min(GiB, int(t * 400 * MiB))
        with Run(c, names={10: "game"}) as r:
            why = r.run(6, during=load)
        self.assertIn("game took", why or "")


class CardNumbersTest(unittest.TestCase):
    def test_amd_whole_card(self):
        with machine("desktop-amd"):
            d = gpu.choose()
            self.assertTrue(d.has_busy())
            self.assertEqual(d.whole()["busy"], 0.23)
            self.assertEqual(d.whole()["used"], d.memory()["used"])
            sees, words = neighbors.coverage(d)
            self.assertFalse(sees)
            self.assertIn("how busy the whole card is", words)

    def test_asleep_card_isnt_asked(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:03:00.0/power/runtime_status", "suspended\n")
            self.assertIsNone(gpu.choose("03:00.0").busy())

    def test_nvidia_lists_everyone(self):
        with machine("laptop-nvidia"):
            d = gpu.choose("01:00.0")
            self.assertIsNone(d.whole())
            self.assertTrue(neighbors.coverage(d)[0])

    def test_intel_says_what_it_cant_see(self):
        with machine("desktop-arc"):
            sees, words = neighbors.coverage(gpu.choose("03:00.0"))
        self.assertFalse(sees)
        self.assertIn("not at all", words)


class PerEngineAndPruningTest(unittest.TestCase):
    def test_multi_engine_compute_climb_detected_despite_high_static_gfx(self):
        with machine("desktop-amd", writable=True) as root:
            d = gpu.choose("03:00.0")
            nb = Neighbors(d)
            fds = ("/proc/100/fdinfo/38", "/proc/100/fdinfo/39")
            texts = {fd: read(root, fd) for fd in fds}
            # Freeze card-wide busy low and focus on per-app compute counter climbing while gfx is static at 368s
            write(root, "/sys/bus/pci/devices/0000:03:00.0/gpu_busy_percent", "60\n")
            clock = [1000.0]
            compute = 41004882
            with mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: clock[0]), \
                    mock.patch("lodger.sysmem.app_name", return_value="blender"):
                reason = None
                for _ in range(20):
                    for fd, text in texts.items():
                        write(root, fd, text.replace("drm-engine-compute:\t41004882 ns", f"drm-engine-compute:\t{compute} ns"))
                    reason = nb.update() or reason
                    clock[0] += 0.25
                    compute += int(0.6 * 0.25 * 1e9)
            self.assertIn("blender is keeping the graphics card busy (60%)", reason or "")

    def test_multi_engine_ours_not_misattributed_to_unseen(self):
        with machine("desktop-amd", writable=True) as root:
            d = gpu.choose("03:00.0")
            nb = Neighbors(d, ours=lambda: [100])
            fds = ("/proc/100/fdinfo/38", "/proc/100/fdinfo/39")
            texts = {fd: read(root, fd) for fd in fds}
            write(root, "/sys/bus/pci/devices/0000:03:00.0/gpu_busy_percent", "60\n")
            clock = [1000.0]
            compute = 41004882
            with mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: clock[0]):
                reason = None
                for _ in range(20):
                    for fd, text in texts.items():
                        write(root, fd, text.replace("drm-engine-compute:\t41004882 ns", f"drm-engine-compute:\t{compute} ns"))
                    reason = nb.update() or reason
                    clock[0] += 0.25
                    compute += int(0.6 * 0.25 * 1e9)
            self.assertIsNone(reason)

    def test_engine_capacity_does_not_dilute_busy_app(self):
        with machine("desktop-arc", writable=True) as root:
            d = gpu.choose("03:00.0")
            nb = Neighbors(d)
            fd = "/proc/700/fdinfo/5"
            text = read(root, fd)
            clock = [1000.0]
            tot, ccs = 7655183225, 0
            with mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: clock[0]), \
                    mock.patch("lodger.sysmem.app_name", return_value="computeapp"):
                reason = None
                for _ in range(20):
                    write(root, fd, text.replace("drm-cycles-ccs:\t0", f"drm-cycles-ccs:\t{ccs}")
                          .replace("drm-total-cycles-ccs:\t7655183225", f"drm-total-cycles-ccs:\t{tot}"))
                    reason = nb.update() or reason
                    clock[0] += 0.25
                    tot += 250_000_000
                    ccs += 200_000_000             # 80% on 1 of 4 ccs engines (capacity=4 must not dilute to 20%)
            self.assertIn("computeapp is keeping the graphics card busy (80%)", reason or "")

    def test_exited_app_pruned_from_busy_since(self):
        c = Card()
        c.apps = {10: [0.6, 100 * MiB, 0, 0]}
        with Run(c, names={10: "game"}) as r:
            r.run(2.0)                               # busy for 2s (< BUSY_SECONDS=3s)
            self.assertIn("game", r.nb.busy_since)
            del c.apps[10]                           # game exits
            r.run(0.5)
            self.assertNotIn("game", r.nb.busy_since)
            c.apps[11] = [0.6, 100 * MiB, 0, 0]      # game restarts later: needs full 3s again
            self.assertIsNone(r.run(1.5))

    def test_multi_pid_exit_negative_delta_clamped_for_app_and_ours(self):
        c = Card()
        c.apps = {10: [0.0, 100 * MiB, 0, 5_000_000_000],
                  11: [0.0, 100 * MiB, 0, 5_000_000_000],
                  20: [0.0, 100 * MiB, 0, 5_000_000_000],
                  21: [0.0, 100 * MiB, 0, 5_000_000_000]}
        c.hidden_busy = 0.6
        with Run(c, ours=[20, 21], names={10: "game", 11: "game"}) as r:
            r.run(1.5)
            # Both a seen app PID and an OURS PID exit, dropping cumulative counters
            del c.apps[11]
            del c.apps[21]
            r.run(1.5)
            # Even after counter drop, UNSEEN still reflects hidden_busy (ours clamped to 0, not negative)
            why = r.run(4.0)
            self.assertIn(UNSEEN, why or "")

    def test_transient_seen_mismatch_does_not_reset_unseen_clock(self):
        c = Card()
        c.apps = {10: [0.05, 300 * MiB, 0, 0]}
        c.hidden_busy = 0.6

        def blip(t):
            if 2.0 <= t < 2.5:
                c.apps[20] = [0.0, 10 * MiB, 0, 0]
            else:
                c.apps.pop(20, None)

        with Run(c, names={10: "comp", 20: "short"}) as r:
            # Without preserving busy_since[UNSEEN], the blip at t=2.0..2.5s would reset the 3s clock past 4.5s
            why = r.run(4.5, during=blip)
        self.assertIn(UNSEEN, why or "")


class SizedCard(Card):
    """A card that reports total and free memory, for testing card-scaled growth thresholds."""

    def __init__(self, total_bytes, free_bytes):
        super().__init__()
        self._total = total_bytes
        self._free = free_bytes

    def memory(self):
        return {"total": self._total, "used": max(0, self._total - self._free), "gtt_total": 0, "gtt_used": 0}

    def total(self, mem=None):
        return (mem or self.memory())["total"]

    def free(self, mem=None):
        m = mem or self.memory()
        return max(0, m["total"] - m["used"])


class ScaledGrowthTest(unittest.TestCase):
    def test_growth_limit_scales_with_card_size_when_headroom_is_plenty(self):
        cases = [
            (8 * GiB, 4 * GiB, 512 * MiB),
            (16 * GiB, 8 * GiB, 1024 * MiB),
            (24 * GiB, 10 * GiB, 1536 * MiB),
            (32 * GiB, 4 * GiB, 2048 * MiB),
            (128 * GiB, 64 * GiB, 2048 * MiB),          # capped at GROWTH_MAX
        ]
        for total_b, free_b, expected in cases:
            with self.subTest(total_gib=total_b // GiB):
                nb = Neighbors(SizedCard(total_b, free_b), keep=2 * GiB)
                self.assertEqual(nb._growth_limit(), expected)

    def test_32gb_card_ignores_desktop_blip_with_headroom_and_triggers_when_tight_or_large(self):
        # 3.5 GiB free (> keep 2.0 GiB + 512 MiB): a 1200 MiB spike stays below the 2 GiB card-scaled limit
        c = SizedCard(32 * GiB, int(3.5 * GiB))
        c.apps = {10: [0.0, 200 * MiB, 0, 0]}

        def spike(t):
            if t >= 1.0:
                c.apps[10][1] = 1400 * MiB              # +1200 MiB
        with Run(c, names={10: "desktop-app"}) as r:
            r.nb.keep = 2 * GiB
            self.assertIsNone(r.run(5, during=spike))

        # Same 32 GiB card, but free VRAM drops to 2.2 GiB (< keep 2.0 GiB + 512 MiB): tight headroom -> 512 MiB
        c_tight = SizedCard(32 * GiB, int(2.2 * GiB))
        c_tight.apps = {10: [0.0, 200 * MiB, 0, 0]}

        def tight_spike(t):
            if t >= 1.0:
                c_tight.apps[10][1] = 800 * MiB         # +600 MiB
        with Run(c_tight, names={10: "game"}) as r:
            r.nb.keep = 2 * GiB
            why = r.run(5, during=tight_spike)
        self.assertIn("game took 600 MiB", why or "")

        # Plenty of headroom, but a real 2.1 GiB jump still triggers
        c_big = SizedCard(32 * GiB, 10 * GiB)
        c_big.apps = {10: [0.0, 200 * MiB, 0, 0]}

        def big_spike(t):
            if t >= 1.0:
                c_big.apps[10][1] = 2300 * MiB          # +2100 MiB
        with Run(c_big, names={10: "game"}) as r:
            r.nb.keep = 2 * GiB
            why = r.run(5, during=big_spike)
        self.assertIn("game took 2100 MiB", why or "")

    def test_growth_limit_falls_back_to_512mib_when_memory_unknown(self):
        c = SizedCard(32 * GiB, 10 * GiB)
        c.memory = lambda: None                         # asleep / unreadable: refuse to raise the threshold
        nb = Neighbors(c, keep=2 * GiB)
        self.assertEqual(nb._growth_limit(), neighbors.GROWTH)

    def test_unseen_growth_uses_scaled_limit(self):
        c = SizedCard(32 * GiB, 10 * GiB)
        c.apps = {10: [0.0, 300 * MiB, 0, 0]}

        def mild_hidden(t):
            c.hidden_vram = min(1000 * MiB, int(t * 400 * MiB))
        with Run(c) as r:
            r.nb.keep = 2 * GiB
            self.assertIsNone(r.run(6, during=mild_hidden))

        c2 = SizedCard(32 * GiB, 10 * GiB)
        c2.apps = {10: [0.0, 300 * MiB, 0, 0]}

        def big_hidden(t):
            c2.hidden_vram = min(2200 * MiB, int(t * 800 * MiB))
        with Run(c2) as r:
            r.nb.keep = 2 * GiB
            why = r.run(6, during=big_hidden)
        self.assertIn(UNSEEN, why or "")

    def test_unseen_growth_uses_lowest_earlier_baseline_after_seen_app_appears(self):
        # At t=0 the model's 512 MiB fdinfo isn't visible yet (unseen rest=1500 MiB). At t=2.25 the full scan
        # picks it up (rest drops to 988 MiB), then at t=2.5 an unseen app grabs +1100 MiB (rest=2088 MiB).
        # On a 16 GiB card (limit=1024 MiB), comparing against the lowest earlier baseline (988) still catches +1100.
        c = SizedCard(16 * GiB, 14 * GiB)
        c.hidden_vram = 1500 * MiB

        def timeline(t):
            if t >= 1.0 and 10 not in c.apps:
                c.apps[10] = [0.0, 512 * MiB, 0, 0]
                c.hidden_vram = 988 * MiB
            if t >= 2.5:
                c.hidden_vram = 2088 * MiB
        with Run(c, names={10: neighbors.OURS}) as r:
            r.nb.keep = 2 * GiB
            why = r.run(7, during=timeline)
        self.assertIn(UNSEEN, why or "")
        self.assertIn("1100 MiB", why or "")


class ContentionClassificationTest(unittest.TestCase):
    def test_sustained_app_busy_classifies_as_compute_with_pids_and_resets(self):
        c = Card()
        c.apps = {10: [0.6, 200 * MiB, 0, 0], 11: [0.1, 100 * MiB, 0, 0]}
        with Run(c, names={10: "game", 11: "game"}) as r:
            why = r.run(6)
            ev = r.nb.last_event
            self.assertIsNotNone(why)
            self.assertIsNotNone(ev)
            self.assertEqual(ev.kind, "compute")
            self.assertEqual(ev.app, "game")
            self.assertEqual(ev.bytes, 0)
            self.assertGreaterEqual(ev.busy, 0.59)
            self.assertEqual(ev.pids, (10, 11))
            self.assertEqual(ev.reason, why)

            # Once game goes quiet, next update resets last_event to None
            c.apps[10][0] = 0.0
            c.apps[11][0] = 0.0
            c.advance(2.0)
            self.assertIsNone(r.nb.update())
            self.assertIsNone(r.nb.last_event)

    def test_per_app_vram_burst_classifies_memory_when_idle_and_compute_when_busy(self):
        c_idle = Card()
        c_idle.apps = {20: [0.02, 200 * MiB, 0, 0]}

        def idle_burst(t):
            if t >= 1.0:
                c_idle.apps[20][1] = 900 * MiB       # +700 MiB while quiet

        with Run(c_idle, names={20: "browser"}) as r:
            why = r.run(5, during=idle_burst)
            ev = r.nb.last_event
        self.assertIn("browser took 700 MiB", why or "")
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "memory")
        self.assertEqual(ev.app, "browser")
        self.assertEqual(ev.bytes, 700 * MiB)
        self.assertLess(ev.busy, neighbors.BUSY_FRAC)
        self.assertEqual(ev.pids, (20,))

        c_busy = Card()
        c_busy.apps = {30: [0.7, 200 * MiB, 0, 0]}

        def busy_burst(t):
            if t >= 1.0:
                c_busy.apps[30][1] = 900 * MiB       # +700 MiB while hammering 3D/compute

        with Run(c_busy, names={30: "game"}) as r:
            why = r.run(5, during=busy_burst)
            ev = r.nb.last_event
        self.assertIn("game took 700 MiB", why or "")
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "compute")
        self.assertEqual(ev.app, "game")
        self.assertEqual(ev.bytes, 700 * MiB)
        self.assertGreaterEqual(ev.busy, neighbors.BUSY_FRAC)
        self.assertEqual(ev.pids, (30,))

    def test_unseen_busy_and_memory_burst_classification(self):
        c1 = Card()
        c1.apps = {10: [0.05, 200 * MiB, 0, 0]}
        c1.hidden_busy = 0.6
        with Run(c1) as r:
            why = r.run(6)
            ev1 = r.nb.last_event
        self.assertIn(UNSEEN, why or "")
        self.assertEqual(ev1.kind, "compute")
        self.assertEqual(ev1.app, UNSEEN)
        self.assertEqual(ev1.bytes, 0)
        self.assertEqual(ev1.pids, ())

        c2 = Card()
        c2.apps = {10: [0.0, 200 * MiB, 0, 0]}

        def hidden_load(t):
            c2.hidden_vram = min(GiB, int(t * 400 * MiB))

        with Run(c2) as r:
            why = r.run(8, during=hidden_load)
            ev2 = r.nb.last_event
        self.assertIn(UNSEEN, why or "")
        self.assertEqual(ev2.kind, "memory")
        self.assertEqual(ev2.app, UNSEEN)
        self.assertGreaterEqual(ev2.bytes, 512 * MiB)
        self.assertEqual(ev2.pids, ())

        c3 = Card()
        c3.apps = {10: [0.0, 200 * MiB, 0, 0]}
        c3.hidden_busy = 0.5

        def hidden_busy_load(t):
            c3.hidden_vram = min(GiB, int(t * 400 * MiB))

        with Run(c3) as r:
            why = r.run(8, during=hidden_busy_load)
            ev3 = r.nb.last_event
        self.assertIn(UNSEEN, why or "")
        self.assertEqual(ev3.kind, "compute")
        self.assertEqual(ev3.app, UNSEEN)


class SlowCreepAndThresholdTest(unittest.TestCase):
    def test_growth_limit_avoids_false_positive_above_keep_plus_256mib(self):
        # Large model leaves 2.35 GiB free (> keep 2.0 GiB + 256 MiB): 32 GiB card keeps 2 GiB burst limit
        c = SizedCard(32 * GiB, int(2.35 * GiB))
        c.apps = {10: [0.0, 200 * MiB, 0, 0]}

        def electron_blip(t):
            if t >= 1.0:
                c.apps[10][1] = 850 * MiB            # +650 MiB (< 2048 MiB)

        with Run(c, names={10: "electron"}) as r:
            r.nb.keep = 2 * GiB
            self.assertEqual(r.nb._growth_limit(), 2048 * MiB)
            self.assertIsNone(r.run(5, during=electron_blip))

    def test_slow_creep_fires_after_creep_seconds_and_picks_top_grower(self):
        keep = 2 * GiB
        kill_vram = int(1.5 * GiB)
        c = SizedCard(32 * GiB, 2100 * MiB)          # yellow zone [1536 MiB, 2304 MiB)
        c.apps = {
            10: [0.0, 900 * MiB, 0, 0],              # static larger app
            20: [0.02, 200 * MiB, 0, 0],             # slowly growing app (+30 MiB/s -> below 512 MiB burst!)
        }
        with Run(c, names={10: "compositor", 20: "browser"}) as r:
            why = None
            for i in range(12):                      # up to 3.0 s
                c.apps[20][1] = 200 * MiB + i * 8 * MiB
                why = r.nb.update(free=2100 * MiB, keep=keep, kill_vram=kill_vram)
                if why:
                    break
                c.advance(0.25)
            ev = r.nb.last_event
        self.assertIsNotNone(why)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "memory")
        self.assertEqual(ev.app, "browser")          # top grower beats static larger app
        self.assertEqual(ev.pids, (20,))
        self.assertEqual(ev.bytes, 512 * MiB)        # max(512 MiB, 2304 - 2100 = 204 MiB)

    def test_slow_creep_static_desktop_never_fires_and_equal_growth_breaks_tie_by_size(self):
        keep = 2 * GiB
        kill_vram = int(1.5 * GiB)
        free = 1600 * MiB                            # (2048 + 256) - 1600 = 704 MiB > 512 MiB
        # Static desktop apps in the yellow zone with zero growth must NOT trigger slow-creep
        c_static = SizedCard(32 * GiB, free)
        c_static.apps = {
            10: [0.0, 300 * MiB, 0, 0],
            20: [0.0, 700 * MiB, 0, 0],
        }
        with Run(c_static, names={10: "small", 20: "big"}) as r:
            for _ in range(16):
                self.assertIsNone(r.nb.update(free=free, keep=keep, kill_vram=kill_vram))
                c_static.advance(0.25)

        # When both apps grow equally, tie-breaker picks the larger app and excess = (keep + CREEP_MARGIN) - free
        c = SizedCard(32 * GiB, free)
        c.apps = {
            10: [0.0, 300 * MiB, 0, 0],
            20: [0.0, 700 * MiB, 0, 0],
        }
        with Run(c, names={10: "small", 20: "big"}) as r:
            why = None
            for i in range(12):
                c.apps[10][1] = 300 * MiB + i * 8 * MiB
                c.apps[20][1] = 700 * MiB + i * 8 * MiB
                why = r.nb.update(free=free, keep=keep, kill_vram=kill_vram)
                if why:
                    break
                c.advance(0.25)
            ev = r.nb.last_event
        self.assertIsNotNone(why)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "memory")
        self.assertEqual(ev.app, "big")
        self.assertEqual(ev.bytes, (keep + 256 * MiB) - free)
        self.assertEqual(ev.pids, (20,))

    def test_slow_creep_unseen_leak_blames_unseen_not_static_compositor_and_ignores_noise(self):
        keep = 2 * GiB
        kill_vram = int(1.5 * GiB)
        free = 2100 * MiB

        # Unseen noise below 64 MiB floor does NOT fire slow-creep
        c_noise = SizedCard(32 * GiB, free)
        c_noise.apps = {10: [0.0, 900 * MiB, 0, 0]}  # static compositor
        with Run(c_noise, names={10: "compositor"}) as r:
            for i in range(28):                      # 7.0 s
                if i >= 4:
                    c_noise.hidden_vram = 32 * MiB   # < 64 MiB floor
                self.assertIsNone(r.nb.update(free=free, keep=keep, kill_vram=kill_vram))
                c_noise.advance(0.25)

        # Unseen growth >= 64 MiB settled + full scan blames UNSEEN, NOT the static compositor
        c = SizedCard(32 * GiB, free)
        c.apps = {10: [0.0, 900 * MiB, 0, 0]}        # static larger compositor
        with Run(c, names={10: "compositor"}) as r:
            why = None
            for i in range(32):                      # up to 8.0 s
                if i >= 2:
                    c.hidden_vram = 128 * MiB        # >= 64 MiB floor, below 512 MiB burst
                why = r.nb.update(free=free, keep=keep, kill_vram=kill_vram)
                if why:
                    break
                c.advance(0.25)
            ev = r.nb.last_event
        self.assertIsNotNone(why)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "memory")
        self.assertEqual(ev.app, UNSEEN)
        self.assertEqual(ev.pids, ())

    def test_oscillating_compute_and_vram_creep_cannot_defeat_both_detectors(self):
        keep = 2 * GiB
        kill_vram = int(1.5 * GiB)
        free = 2100 * MiB
        c = SizedCard(32 * GiB, free)
        c.apps = {10: [0.6, 200 * MiB, 0, 0]}
        with Run(c, names={10: "oscillator"}) as r:
            why = None
            for i in range(32):                      # 8.0 s total
                # Oscillate: 1.5 s busy (0.60, < BUSY_SECONDS=3.0), 1.0 s idle (0.0), while creeping +8 MiB/tick
                cycle = (i * 0.25) % 2.5
                c.apps[10][0] = 0.6 if cycle < 1.5 else 0.0
                c.apps[10][1] = 200 * MiB + i * 8 * MiB
                why = r.nb.update(free=free, keep=keep, kill_vram=kill_vram)
                if why:
                    break
                c.advance(0.25)
            ev = r.nb.last_event
        self.assertIsNotNone(why)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.app, "oscillator")

    def test_slow_creep_guards_free_none_no_neighbors_busy_compute_and_recovery(self):
        keep = 2 * GiB
        kill_vram = int(1.5 * GiB)

        # 1. free is None -> never fires
        c = SizedCard(32 * GiB, 2000 * MiB)
        c.apps = {10: [0.0, 400 * MiB, 0, 0]}
        with Run(c, names={10: "app"}) as r:
            self.assertIsNone(r.run(4))

        # 2. non-lodger VRAM == 0 (only OURS present) -> never fires
        c2 = SizedCard(32 * GiB, 2000 * MiB)
        c2.apps = {DEAD: [0.0, 12 * GiB, 0, 0]}
        with Run(c2, ours=[DEAD]) as r:
            for _ in range(12):
                self.assertIsNone(r.nb.update(free=2000 * MiB, keep=keep, kill_vram=kill_vram))
                c2.advance(0.25)

        # 3. free >= keep + 256 MiB or free < kill_vram -> never fires slow-creep
        c3 = SizedCard(32 * GiB, 2400 * MiB)
        c3.apps = {10: [0.0, 400 * MiB, 0, 0]}
        with Run(c3, names={10: "app"}) as r:
            for _ in range(12):
                self.assertIsNone(r.nb.update(free=2400 * MiB, keep=keep, kill_vram=kill_vram))
                c3.advance(0.25)
            for _ in range(12):
                self.assertIsNone(r.nb.update(free=1400 * MiB, keep=keep, kill_vram=kill_vram))
                c3.advance(0.25)

        # 4. non-lodger compute busy >= BUSY_FRAC suppresses slow-creep (lets compute classify it)
        c4 = SizedCard(32 * GiB, 2000 * MiB)
        c4.apps = {10: [0.6, 400 * MiB, 0, 0]}
        with Run(c4, names={10: "game"}) as r:
            # Run 2.0 s (< BUSY_SECONDS=3.0, > CREEP_SECONDS=1.5): neither compute nor slow-creep fires
            for _ in range(8):
                self.assertIsNone(r.nb.update(free=2000 * MiB, keep=keep, kill_vram=kill_vram))
                c4.advance(0.25)


class BlockerAliveAndSnapshotTest(unittest.TestCase):
    def test_blocker_alive_tracks_gpu_holders_and_ignores_ours(self):
        c = Card()
        c.apps = {10: [0.5, 400 * MiB, 0, 0], 11: [0.1, 200 * MiB, 0, 0], DEAD: [0.0, 8 * GiB, 0, 0]}
        with Run(c, ours=[DEAD], names={10: "game", 11: "game"}) as r:
            self.assertFalse(r.nb.blocker_alive(()))
            self.assertFalse(r.nb.blocker_alive([]))
            r.nb.update()
            self.assertTrue(r.nb.blocker_alive((10,)))
            self.assertTrue(r.nb.blocker_alive((10, 11)))
            self.assertFalse(r.nb.blocker_alive((DEAD,)))      # our own model is not a blocker

            # One PID exits, other still holds GPU
            del c.apps[10]
            c.advance(0.25)
            r.nb.update()
            self.assertFalse(r.nb.blocker_alive((10,)))
            self.assertTrue(r.nb.blocker_alive((10, 11)))

            # Second PID exits -> no longer alive on GPU
            del c.apps[11]
            c.advance(0.25)
            r.nb.update()
            self.assertFalse(r.nb.blocker_alive((10, 11)))

    def test_blocker_alive_live_proc_fallback_before_full_scan(self):
        with machine("desktop-amd", writable=True) as root:
            c = Card()
            c.apps = {10: [0.05, 300 * MiB, 0, 0]}
            c.asleep = lambda: False
            with Run(c, ours=[50], names={10: "comp", 20: "game", 21: "busyapp", 22: "idleapp", 50: neighbors.OURS}) as r:
                r.nb.update()                                # sets nb.scanned = 1000.0
                c.advance(0.5)                               # within 2 s partial-scan window
                # New game PID 20 launches on GPU before nb completes a 2 s full scan
                write(root, "/proc/20/comm", "game\n")
                c.apps[20] = [0.0, 900 * MiB, 0, 0]
                r.nb.update()                                # partial scan: 20 not in _last_pids yet
                self.assertNotIn(20, r.nb._last_pids)
                self.assertTrue(r.nb.blocker_alive((20,)))

                # Stale cumulative counter only (vram=0, gtt=0, busy rate=0, busy_ns>0) is NOT an active blocker
                write(root, "/proc/21/comm", "busyapp\n")
                c.apps[21] = [0.0, 0, 0, 500_000_000]
                self.assertFalse(r.nb.blocker_alive((21,)))

                # Recent non-zero busy rate IS an active blocker even with vram=0, gtt=0
                with r.nb._lock:
                    r.nb._last_busy["busyapp"] = 0.40
                self.assertTrue(r.nb.blocker_alive((21,)))
                with r.nb._lock:
                    r.nb._last_busy.pop("busyapp", None)

                # Live /proc PID 22 holding neither VRAM nor busy is not a blocker
                write(root, "/proc/22/comm", "idleapp\n")
                c.apps[22] = [0.0, 0, 0, 0]
                self.assertFalse(r.nb.blocker_alive((22,)))

                # Dead PID not in /proc -> returns False without calling card.usage()
                with mock.patch.object(c, "usage", side_effect=AssertionError("usage called for dead pid")):
                    self.assertFalse(r.nb.blocker_alive((99999,)))

                # Sleeping card -> never wakes / queries card.usage()
                c.asleep = lambda: True
                with mock.patch.object(c, "usage", side_effect=AssertionError("sleeping card woken")):
                    self.assertFalse(r.nb.blocker_alive((20,)))

                # Our own model PID alive in /proc is ignored
                c.asleep = lambda: False
                write(root, "/proc/50/comm", "llama-server\n")
                c.apps[50] = [0.0, 4 * GiB, 0, 0]
                self.assertFalse(r.nb.blocker_alive((50,)))

    def test_snapshot_sorted_by_vram_desc_and_excludes_ours(self):
        c = Card()
        c.apps = {
            10: [0.10, 300 * MiB, 50 * MiB, 0],
            20: [0.50, 900 * MiB, 100 * MiB, 0],
            21: [0.00, 100 * MiB, 20 * MiB, 0],
            30: [0.00, 50 * MiB, 10 * MiB, 0],
            DEAD: [0.80, 8 * GiB, 0, 0],
        }
        with Run(c, ours=[DEAD], names={10: "browser", 20: "game", 21: "game", 30: "chat"}) as r:
            r.run(1.5)
            snap = r.nb.snapshot(limit=2)
        self.assertEqual(len(snap), 2)
        self.assertEqual([row["app"] for row in snap], ["game", "browser"])
        self.assertEqual(snap[0]["vram_mib"], 1000)
        self.assertEqual(snap[0]["gtt_mib"], 120)
        self.assertEqual(snap[0]["busy_pct"], 50)
        self.assertEqual(snap[0]["pids"], [20, 21])
        self.assertEqual(snap[1]["vram_mib"], 300)
        self.assertEqual(snap[1]["gtt_mib"], 50)
        self.assertEqual(snap[1]["busy_pct"], 10)
        self.assertEqual(snap[1]["pids"], [10])


class NeighborsHardeningTest(unittest.TestCase):
    def test_blocker_alive_rejects_idle_drm_fd_and_pid_reuse_and_supports_hidepid(self):
        with machine("desktop-amd", writable=True) as root:
            c = Card()
            write(root, "/proc/20/stat", "20 (game) S 1 20 20 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 11111 0 0\n")
            c.apps = {20: [0.0, 500 * MiB, 0, 1_000_000_000]}
            with Run(c, names={20: "game"}) as r:
                r.nb.update()
                self.assertTrue(r.nb.blocker_alive((20,)))

                # Game drops VRAM to 0 and stops rendering while keeping DRM fd open (stale busy_ns remains)
                c.apps[20] = [0.0, 0, 0, 1_000_000_000]
                c.advance(1.25)
                r.nb.update()
                self.assertFalse(r.nb.blocker_alive((20,)))

                # Restore VRAM so PID 20 is active, then simulate PID reuse (different starttime in /proc/20/stat)
                c.apps[20] = [0.0, 500 * MiB, 0, 1_000_000_000]
                c.advance(0.25)
                r.nb.update()
                self.assertTrue(r.nb.blocker_alive((20,)))
                write(root, "/proc/20/stat", "20 (other) S 1 20 20 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 99999 0 0\n")
                c.advance(0.25)
                r.nb.update()
                self.assertFalse(r.nb.blocker_alive((20,)))

        # Hidepid NVML card: /proc/999 absent, but NVML extra_pids() + usage() reports VRAM -> alive
        with machine("desktop-amd"):
            c_nv = Card()
            c_nv.sees_every_app = True
            c_nv.extra_pids = lambda: [999]
            c_nv.apps = {999: [0.0, 2 * GiB, 0, 0]}
            with Run(c_nv, names={999: "system"}) as r:
                r.nb.update()
                self.assertTrue(r.nb.blocker_alive((999,)))
                # Even on a fresh Neighbors before full scan, hidepid fallback checks extra_pids()
                nb2 = Neighbors(c_nv, ours=lambda: ())
                self.assertTrue(nb2.blocker_alive((999,)))

    def test_busy_since_not_backdated_by_pause_or_ref_window(self):
        c = Card()
        c.apps = {10: [0.0, 100 * MiB, 0, 0]}
        with Run(c, names={10: "game"}) as r:
            r.nb.update()
            # 4 s pause (within hist retention) during which game becomes busy:
            # old setdefault(app, t_prev) backdated busy_since by 4 s and fired immediately!
            c.apps[10][0] = 0.8
            c.advance(4.0)
            self.assertIsNone(r.nb.update())
            self.assertGreaterEqual(r.nb.busy_since.get("game"), c.t - 1.0)
            # Still requires sustained busy across samples (at least 2.0 s more) before firing
            c.advance(0.25)
            self.assertIsNone(r.run(1.5))
            why = r.run(1.0)
            self.assertIn("game is keeping the graphics card busy", why or "")

    def test_visible_vram_spike_requires_persistence_across_two_samples(self):
        c = Card()
        c.apps = {10: [0.0, 200 * MiB, 0, 0]}

        def transient_blip(t):
            # Single 0.25 s spike (+800 MiB) at t=1.25 then immediately freed
            c.apps[10][1] = 1000 * MiB if t == 1.25 else 200 * MiB

        with Run(c, names={10: "electron"}) as r:
            self.assertIsNone(r.run(4.0, during=transient_blip))

        # Sustained 2-tick grab (+800 MiB at t=1.25 and t=1.50) triggers promptly
        c2 = Card()
        c2.apps = {10: [0.0, 200 * MiB, 0, 0]}

        def sustained_grab(t):
            if t >= 1.25:
                c2.apps[10][1] = 1000 * MiB

        with Run(c2, names={10: "game"}) as r:
            why = r.run(3.0, during=sustained_grab)
        self.assertIn("game took 800 MiB", why or "")

    def test_loading_model_toctou_and_exiting_ours_pid_do_not_self_evict(self):
        # 1. Model allocates +1 GiB between card.usage() and card.whole() on every tick -> no bogus UNSEEN eviction
        class RacingCard(Card):
            def __init__(self):
                super().__init__()
                self.in_scan = False

            def usage(self, pids):
                res = super().usage(pids)
                if 50 in res and not self.in_scan:
                    # Simulate model allocating +1 GiB right after usage(pids) before whole() runs
                    self.apps[50][1] += GiB
                    self.in_scan = True
                return res

            def whole(self):
                self.in_scan = False
                return super().whole()

        c = RacingCard()
        c.apps = {10: [0.0, 300 * MiB, 0, 0], 50: [0.0, GiB, 0, 0]}
        with Run(c, ours=[50], names={10: "comp", 50: "llama-server"}) as r:
            self.assertIsNone(r.run(6.0))

        # 2. Model PID exits during card.usage(pids) -> captured from ours_before, NOT misattributed to "system"
        ours_list = [50]

        class ExitingCard(Card):
            def usage(self, pids):
                res = super().usage(pids)
                ours_list.clear()                    # model exits before post-usage self.ours() call
                return res

        c2 = ExitingCard()
        c2.apps = {50: [0.0, 4 * GiB, 0, 0]}
        nb = Neighbors(c2, ours=lambda: list(ours_list))
        with mock.patch("lodger.neighbors.time.monotonic", return_value=1000.0), \
                mock.patch("lodger.sysmem.pids", return_value=[50]), \
                mock.patch("lodger.sysmem.app_name", return_value="system"):
            got = nb._sample()
        self.assertEqual(got, {})
        self.assertEqual(nb.snapshot(), [])

    def test_compute_beats_memory_regardless_of_dict_order(self):
        c = Card()
        # "aaa_browser" comes first in dict (memory burst), "zzz_game" comes second (sustained compute)
        c.apps = {
            10: [0.0, 200 * MiB, 0, 0],
            20: [0.7, 200 * MiB, 0, 0],
        }
        with Run(c, names={10: "aaa_browser", 20: "zzz_game"}) as r:
            # Run 2.75 s so zzz_game is 1 tick away from BUSY_SECONDS (fires at t=3.0)
            self.assertIsNone(r.run(2.75))
            # At t=2.75 aaa_browser jumps +800 MiB (1st sample of spike), at t=3.0 BOTH fire on the same tick!
            c.apps[10][1] = 1000 * MiB
            self.assertIsNone(r.nb.update())         # t=2.75: 1st tick of memory spike, 2.75 s of compute
            c.advance(0.25)                          # t=3.00: 2nd tick of memory spike AND 3.00 s of compute
            why = r.nb.update()
            ev = r.nb.last_event
        self.assertIsNotNone(why)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "compute")
        self.assertEqual(ev.app, "zzz_game")

    def test_concurrent_update_snapshot_and_blocker_alive_are_thread_safe(self):
        c = Card()
        c.apps = {10: [0.1, 300 * MiB, 0, 0], 20: [0.2, 500 * MiB, 0, 0]}
        nb = Neighbors(c, ours=lambda: ())
        errors = []
        stop = threading.Event()

        def updater():
            try:
                for i in range(100):
                    c.apps[10][1] = (300 + (i % 5) * 10) * MiB
                    c.advance(0.05)
                    nb.update()
            except BaseException as ex:
                errors.append(ex)
            finally:
                stop.set()

        def reader():
            try:
                while not stop.is_set():
                    snap = nb.snapshot()
                    self.assertIsInstance(snap, list)
                    nb.blocker_alive((10, 20))
                    _ = nb.last_event
            except BaseException as ex:
                errors.append(ex)

        with mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: c.t), \
                mock.patch("lodger.sysmem.pids", side_effect=lambda: sorted(c.apps)), \
                mock.patch("lodger.sysmem.app_name", side_effect=lambda p: f"app{p}"):
            t_up = threading.Thread(target=updater)
            readers = [threading.Thread(target=reader) for _ in range(3)]
            t_up.start()
            for t in readers:
                t.start()
            t_up.join(10)
            for t in readers:
                t.join(10)
        self.assertEqual(errors, [])

    def test_shared_client_pid_handoff_keeps_secondary_pid_in_gpu_pids(self):
        with machine("desktop-amd", writable=True) as root:
            import shutil
            d = gpu.choose("03:00.0")
            nb = Neighbors(d)
            clock = [1000.0]
            with mock.patch("lodger.neighbors.time.monotonic", side_effect=lambda: clock[0]):
                s1 = nb._sample()                    # full scan sees PID 100 and secondary PID 200
                self.assertIn(100, nb.gpu_pids)
                self.assertIn(200, nb.gpu_pids)
                vram1 = s1["hyprland"][1]
                self.assertGreater(vram1, 300 * MiB)

                # Primary PID 100 exits before next 2 s full scan; partial scan still checks PID 200
                shutil.rmtree(f"{root}/proc/100")
                clock[0] += 0.25
                s2 = nb._sample()                    # partial scan!
                self.assertNotIn(100, nb.gpu_pids)
                self.assertIn(200, nb.gpu_pids)
                self.assertEqual(s2["hyprland"][1], vram1)


if __name__ == "__main__":
    unittest.main()
