"""The desktop reserve learned from notes (reserve.py): a damaged notes file must never make it absurd."""
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

from lodger import config, reserve

MiB, GiB = 1 << 20, 1 << 30


class ReserveNotesTest(unittest.TestCase):
    def setUp(self):
        runs = tempfile.mkdtemp(prefix="lodger-runs-")
        self.addCleanup(shutil.rmtree, runs)
        cfg = config.load("/nonexistent")
        cfg["runs_dir"] = runs
        config.use(cfg)
        self.addCleanup(config.use, None)
        reserve._notes.clear()
        reserve._mtimes.clear()
        self.addCleanup(reserve._notes.clear)
        self.addCleanup(reserve._mtimes.clear)

    def test_infinite_or_nan_notes_count_as_no_notes(self):
        # Python's json reads Infinity and NaN: an infinite reserve would keep the model off the card for good,
        # and kill_line(inf) would stop every model on the card at once
        for i, bad in enumerate(["Infinity", "NaN", "1e400"]):
            pci = f"0000:0{i}:00.0"
            with open(reserve._path(pci), "w") as f:
                f.write("{" + ", ".join(f'"{m}": [0, {bad if m == 5 else 1}]' for m in range(90)) + "}")
            self.assertEqual(reserve._load(pci), {}, bad)
            self.assertEqual(reserve.reserve(pci, 16 * GiB), (2 * GiB, None))

    def test_never_under_the_floor(self):
        notes = reserve._load("0000:09:00.0")
        for m in range(120):
            notes[m] = [GiB, GiB]
        self.assertEqual(reserve.reserve("0000:09:00.0", 16 * GiB), (2 * GiB, None))


    def test_learned_part_is_at_most_a_quarter_of_the_card(self):
        # an idle game or a test's memory grabber noted as "desktop" (seen on the project's PC: 5.8 GiB learned on
        # a 16 GiB card whose desktop uses ~1 GiB) must not take the card away for a week
        notes = reserve._load("0000:09:00.0")
        for m in range(120):
            notes[m] = [GiB, GiB] if m % 20 < 10 else [GiB, 12 * GiB]
        keep, why = reserve.reserve("0000:09:00.0", 16 * GiB)
        self.assertEqual(keep, 4 * GiB)
        self.assertIn("4.0 GiB", why)

    def test_a_small_learned_rise_is_kept(self):
        notes = reserve._load("0000:09:00.0")
        for m in range(120):
            notes[m] = [GiB, GiB] if m % 20 < 10 else [GiB, 3 * GiB]
        self.assertEqual(reserve.reserve("0000:09:00.0", 16 * GiB)[0], 2 * GiB + reserve.HEADROOM)

    def test_report_for_doctor(self):
        notes = reserve._load("0000:09:00.0")
        for m in range(120):
            notes[m] = [GiB, GiB] if m % 20 < 10 else [GiB, 12 * GiB]
        r = reserve.report("0000:09:00.0", 16 * GiB)
        self.assertEqual((r["floor"], r["keep"], r["notes"]), (2 * GiB, 4 * GiB, 120))
        self.assertEqual(r["measured"], 11 * GiB + reserve.HEADROOM)
        self.assertTrue(r["capped"])
        self.assertIn("lodger's own model", r["warning"])
        quiet = reserve.report("0000:08:00.0", 16 * GiB)
        self.assertEqual((quiet["keep"], quiet["measured"], quiet["warning"]), (2 * GiB, None, None))

    def test_single_brief_spike_does_not_hijack_disjoint_windows(self):
        notes = reserve._load("0000:09:00.0")
        for m in range(120):
            notes[m] = [GiB, 9 * GiB if m in (25, 26) else GiB]
        self.assertEqual(reserve.rise(notes), 0)
        self.assertEqual(reserve.reserve("0000:09:00.0", 16 * GiB), (2 * GiB, None))
        # spikes in two separate 10-minute windows exceed the 95% share (10 of 12)
        notes[55] = [GiB, 9 * GiB]
        self.assertEqual(reserve.rise(notes), 8 * GiB)

    def test_memory_drop_within_a_window_is_zero_rise(self):
        notes = {m: [10 * GiB if m < 3 else 3 * GiB, 10 * GiB if m < 3 else 3 * GiB] for m in range(90)}
        self.assertEqual(reserve.rise(notes), 0)

    def test_intra_minute_drop_not_counted_as_rise_and_chronological_rise_exact(self):
        pci = "0000:0a:00.0"
        t0 = 1_000_000 * 60
        # Pure drop within minute 0 (10 GiB -> 2 GiB), then steady 2 GiB for 89 minutes
        reserve.note(pci, 10 * GiB, now=t0)
        reserve.note(pci, 2 * GiB, now=t0 + 20)
        for m in range(1, 90):
            reserve.note(pci, 2 * GiB, now=t0 + m * 60)
        loaded = reserve._load(pci)
        self.assertEqual(loaded[1_000_000], [2 * GiB, 10 * GiB, 0])
        self.assertEqual(reserve.rise(loaded), 0)

        # Within-minute drop then partial rise (10 -> 2 -> 5) records exact 3 GiB intra_rise, not 8 GiB
        pci2 = "0000:0b:00.0"
        reserve.note(pci2, 10 * GiB, now=t0)
        reserve.note(pci2, 2 * GiB, now=t0 + 10)
        reserve.note(pci2, 5 * GiB, now=t0 + 20)
        self.assertEqual(reserve._load(pci2)[1_000_000], [2 * GiB, 10 * GiB, 3 * GiB])

        # Within-minute rise then deeper drop (4 -> 7 -> 1) records exact 3 GiB, not 6 GiB
        pci3 = "0000:0c:00.0"
        reserve.note(pci3, 4 * GiB, now=t0)
        reserve.note(pci3, 7 * GiB, now=t0 + 10)
        reserve.note(pci3, 1 * GiB, now=t0 + 20)
        self.assertEqual(reserve._load(pci3)[1_000_000], [1 * GiB, 7 * GiB, 3 * GiB])

    def test_disjoint_windows_resist_single_window_burst_and_keep_repeated_rises(self):
        # One 10-minute burst in 80 minutes occupies 1 of 8 disjoint windows -> filtered out by p95.
        notes = {m: [GiB, GiB, 0] for m in range(80)}
        for m in range(20, 30):
            notes[m] = [GiB, 4 * GiB, 3 * GiB]
        self.assertEqual(reserve.rise(notes), 0)
        # Repeated 3 GiB rises across multiple disjoint windows are captured accurately.
        for m in range(50, 60):
            notes[m] = [GiB, 4 * GiB, 3 * GiB]
        self.assertEqual(reserve.rise(notes), 3 * GiB)

    def test_backward_compatible_with_legacy_two_element_json_on_disk(self):
        pci = "0000:0d:00.0"
        path = reserve._path(pci)
        with open(path, "w") as f:
            json.dump({str(m): [GiB, 3 * GiB if m % 20 == 5 else GiB] for m in range(120)}, f)
        loaded = reserve._load(pci)
        self.assertEqual(len(loaded), 120)
        self.assertEqual(reserve.rise(loaded), 2 * GiB)
        # Updating a legacy minute upgrades it cleanly to 3-element format
        reserve.note(pci, 4 * GiB, now=5 * 60)
        self.assertEqual(reserve._load(pci)[5], [GiB, 4 * GiB, 3 * GiB])

    def test_deleting_or_modifying_notes_file_invalidates_cache(self):
        pci = "0000:03:00.0"
        t0 = 1_000_000 * 60
        for m in range(120):
            used = GiB + (3 * GiB if m % 20 == 5 else 0)
            reserve.note(pci, used, now=t0 + m * 60)
        self.assertEqual(reserve.reserve(pci, 16 * GiB)[0], 3 * GiB + reserve.HEADROOM)
        path = reserve._path(pci)
        os.remove(path)
        self.assertEqual(reserve._load(pci), {})
        self.assertEqual(reserve.reserve(pci, 16 * GiB), (2 * GiB, None))
        # subsequent note starts fresh instead of reviving deleted history
        reserve.note(pci, GiB, now=t0 + 200 * 60)
        self.assertEqual(len(reserve._load(pci)), 1)
        # external modification reloads
        with open(path, "w") as f:
            json.dump({str(m): [GiB, 4 * GiB if m % 20 == 0 else GiB] for m in range(120)}, f)
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        self.assertEqual(reserve.reserve(pci, 16 * GiB)[0], 3 * GiB + reserve.HEADROOM)

    def test_cap_zero_or_none_total_and_invalid_note_inputs(self):
        f = reserve.floor(0)
        self.assertEqual(f, GiB)
        self.assertEqual(reserve.cap(0, f), f)
        self.assertEqual(reserve.cap(None, f), f)
        self.assertEqual(reserve.reserve("0000:09:00.0", 0), (f, None))
        self.assertEqual(reserve.reserve("0000:09:00.0", None), (f, None))
        pci = "0000:04:00.0"
        for bad in (None, -1, True, float("nan"), float("inf")):
            reserve.note(pci, bad, now=120)
        self.assertEqual(reserve._load(pci), {})
        reserve.note(pci, 100 * MiB, now=0)
        self.assertEqual(reserve._load(pci), {0: [100 * MiB, 100 * MiB, 0]})

    def test_tmp_file_is_pid_scoped_and_cleaned_on_replace_error(self):
        pci = "0000:05:00.0"
        reserve.note(pci, 500 * MiB, now=600)
        runs = os.path.dirname(reserve._path(pci))
        self.assertEqual([n for n in os.listdir(runs) if n.endswith(".tmp")], [])
        with mock.patch("os.replace", side_effect=OSError("boom")):
            reserve.note(pci, 600 * MiB, now=660)
        self.assertEqual([n for n in os.listdir(runs) if n.endswith(".tmp")], [])

    def test_tmp_file_cleaned_and_reraises_on_non_oserror(self):
        pci = "0000:05:00.0"
        runs = os.path.dirname(reserve._path(pci))
        with mock.patch("json.dump", side_effect=RuntimeError("unexpected")):
            with self.assertRaises(RuntimeError):
                reserve.note(pci, 600 * MiB, now=660)
        self.assertEqual([n for n in os.listdir(runs) if n.endswith(".tmp")], [])

    def test_concurrent_notes_reserve_and_report_are_thread_safe(self):
        pci = "0000:03:00.0"
        reserve._notes[pci] = {1_000_000 + i: [GiB, GiB + (i % 4) * GiB] for i in range(10_000)}
        reserve._mtimes[pci] = None
        runs = os.path.dirname(reserve._path(pci))
        n_writers = 8
        n_reserve_readers = 2
        n_report_readers = 2
        barrier = threading.Barrier(n_writers + n_reserve_readers + n_report_readers)
        errors = []
        err_lock = threading.Lock()

        def record(exc):
            with err_lock:
                errors.append(repr(exc))

        def writer(tid):
            try:
                barrier.wait(5)
                for step in range(40):
                    reserve.note(pci, GiB + (step % 3) * GiB, now=(1_010_000 + tid * 100 + step) * 60)
            except BaseException as exc:
                record(exc)

        def read_reserve():
            try:
                barrier.wait(5)
                for _ in range(40):
                    keep, _ = reserve.reserve(pci, 32 * GiB)
                    if keep < 2 * GiB:
                        raise AssertionError(f"unexpected keep={keep}")
            except BaseException as exc:
                record(exc)

        def read_report():
            try:
                barrier.wait(5)
                for _ in range(40):
                    rep = reserve.report(pci, 32 * GiB)
                    if rep["keep"] < rep["floor"] or rep["notes"] <= 0:
                        raise AssertionError(f"unexpected report={rep}")
            except BaseException as exc:
                record(exc)

        threads = (
            [threading.Thread(target=writer, args=(i,)) for i in range(n_writers)]
            + [threading.Thread(target=read_reserve) for _ in range(n_reserve_readers)]
            + [threading.Thread(target=read_report) for _ in range(n_report_readers)]
        )
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)

        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(errors, [])
        self.assertEqual([n for n in os.listdir(runs) if n.endswith(".tmp")], [])
        with open(reserve._path(pci)) as f:
            saved = json.load(f)
        self.assertGreater(len(saved), 0)
        self.assertGreater(len(reserve._load(pci)), 0)


if __name__ == "__main__":
    unittest.main()
