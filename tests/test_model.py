"""The model file reader: sizes of every piece from the header alone, the layers llama.cpp skips, what each layer
keeps for the context."""
import os
import struct
import tempfile
import tracemalloc
import unittest

from lodger import model

MiB = 1 << 20


def _s(t):
    b = t.encode()
    return struct.pack("<Q", len(b)) + b


def _value(v):
    if isinstance(v, bool):
        return struct.pack("<I", 7) + struct.pack("<?", v)
    if isinstance(v, int):
        return struct.pack("<I", 4) + struct.pack("<I", v)
    if isinstance(v, float):
        return struct.pack("<I", 6) + struct.pack("<f", v)
    if isinstance(v, str):
        return struct.pack("<I", 8) + _s(v)
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_s(x) for x in v)
    if isinstance(v, list) and all(isinstance(x, bool) for x in v):
        return struct.pack("<IIQ", 9, 7, len(v)) + b"".join(struct.pack("<?", x) for x in v)
    return struct.pack("<IIQ", 9, 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)


def write_gguf(path, kv, tensors, align=32):
    """A GGUF file: settings `kv`, then `tensors` as (name, ggml type, shape, bytes it takes in the file), each
    padded to `align`. The data is zeros (a sparse file), like a header stub."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1)
    head += _s("general.alignment") + _value(align)
    for k, v in kv.items():
        head += _s(k) + _value(v)
    offset = 0
    for name, kind, shape, size in tensors:
        head += _s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        head += struct.pack("<IQ", kind, offset)
        offset += (size + align - 1) // align * align
    head += b"\0" * ((-len(head)) % align)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(len(head) + offset)
    return path


def q4_0(rows, cols):
    """(ggml type, shape, bytes) of a Q4_0 matrix: 18 bytes per 32 numbers."""
    return 2, [cols, rows], rows * cols // 32 * 18


def f32(*shape):
    n = 1
    for d in shape:
        n *= d
    return 0, list(shape), n * 4


def layer(i, kind="attn", cols=256, rows=256, experts=0):
    """The tensors of one layer: attention or recurrent (ssm), an FFN, and `experts` experts."""
    out = []
    if kind == "attn":
        out += [(f"blk.{i}.attn_q.weight", *q4_0(rows, cols)), (f"blk.{i}.attn_k.weight", *q4_0(rows, cols))]
    else:
        out += [(f"blk.{i}.attn_qkv.weight", *q4_0(rows, cols)), (f"blk.{i}.ssm_out.weight", *q4_0(rows, cols))]
    out += [(f"blk.{i}.attn_norm.weight", *f32(cols)), (f"blk.{i}.ffn_up.weight", *q4_0(rows, cols))]
    if experts:
        out += [(f"blk.{i}.ffn_up_exps.weight", 2, [cols, rows, experts], rows * cols // 32 * 18 * experts),
                (f"blk.{i}.ffn_gate_inp.weight", *f32(cols, experts)),
                (f"blk.{i}.ffn_norm_exps.weight", *f32(cols, experts))]
    return out


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="lodger-model-")
        self.addCleanup(lambda: [os.remove(os.path.join(self.dir, n)) for n in os.listdir(self.dir)]
                        and os.rmdir(self.dir))

    def file(self, kv, tensors, name="m.gguf", **kw):
        kv = {"general.architecture": "toy", "general.name": "Toy", **kv}
        return write_gguf(os.path.join(self.dir, name), kv, tensors, **kw)


class ReaderTest(Base):
    def test_sizes_come_from_type_and_shape(self):
        t = [("token_embd.weight", *q4_0(1000, 256)), ("blk.0.attn_norm.weight", *f32(256)),
             ("blk.0.attn_q.weight", 12, [256, 64], 64 * 144), ("output.weight", 14, [256, 1000], 1000 * 210)]
        kv, tensors = model.read_gguf(self.file({}, t))
        self.assertEqual([(n, b) for n, b, _, _ in tensors], [(n, b) for n, _, _, b in t])

    def test_a_type_lodger_doesnt_know_takes_the_room_to_the_next_tensor(self):
        t = [("blk.0.attn_q.weight", 142, [256, 64], 5000), ("blk.0.attn_k.weight", *q4_0(64, 256))]
        _, tensors = model.read_gguf(self.file({}, t))
        self.assertEqual(tensors[0][1], 5024)                     # 5000, padded to 32
        self.assertEqual(tensors[1][1], q4_0(64, 256)[2])

    def test_settings_short_lists_kept_long_ones_skipped(self):
        kv = {"toy.block_count": 2, "toy.attention.sliding_window_pattern": [True, False],
              "tokenizer.ggml.tokens": [f"t{i}" for i in range(5000)], "toy.rope.freq_base": 1e6}
        kv_read, _ = model.read_gguf(self.file(kv, [("blk.0.attn_q.weight", *q4_0(32, 32))]))
        self.assertEqual(kv_read["toy.block_count"], 2)
        self.assertEqual(kv_read["toy.attention.sliding_window_pattern"], [True, False])
        self.assertNotIn("tokenizer.ggml.tokens", kv_read)
        self.assertEqual(kv_read["general.architecture"], "toy")

    def test_not_gguf_is_a_plain_error(self):
        p = os.path.join(self.dir, "x.gguf")
        with open(p, "wb") as f:
            f.write(b"<html>" * 10)
        with self.assertRaises(ValueError):
            model.read_gguf(p)
        with open(p, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + _s("general.name"))     # cut short
        with self.assertRaises(ValueError):
            model.read_gguf(p)


class ModelTest(Base):
    def test_pieces_are_grouped_for_the_planner(self):
        t = [("token_embd.weight", *q4_0(1000, 256)), ("output_norm.weight", *f32(256)),
             ("output.weight", *q4_0(1000, 256)), ("rope_freqs.weight", *f32(64))]
        t += layer(0, experts=4) + layer(1, experts=4)
        m = model.Model(self.file({"toy.block_count": 2, "toy.context_length": 4096}, t))
        self.assertEqual(m.n_layer, 2)
        self.assertEqual(m.token_embd, q4_0(1000, 256)[2])
        self.assertEqual(m.output, q4_0(1000, 256)[2] + 1024)
        self.assertEqual(m.other, 256)
        self.assertEqual(m.layers[0]["experts"], 256 * 256 // 32 * 18 * 4)
        # only up/down/gate experts are what --n-cpu-moe moves (llama.cpp's LLM_FFN_EXPS_REGEX); the experts' norm stays
        self.assertEqual(m.layers[0]["dense"], 3 * q4_0(256, 256)[2] + 1024 + 2 * 256 * 4 * 4)
        self.assertFalse(m.tied)
        self.assertEqual(m.meta["ctx_train"], 4096)
        self.assertTrue(m.is_moe)

    def test_tied_output_is_a_copy_of_the_embeddings(self):
        t = [("token_embd.weight", *q4_0(1000, 256))] + layer(0)
        m = model.Model(self.file({"toy.block_count": 1}, t))
        self.assertTrue(m.tied)
        self.assertEqual(m.output, m.token_embd)
        self.assertEqual(m.repacked({2: 8}, set(), set(), True), (m.token_embd, m.token_embd))

    def test_multi_token_prediction_layers_are_not_loaded(self):
        # llama.cpp skips the nextn layers (TENSOR_SKIP) unless asked to load them for MTP drafting; they still
        # count in -ngl's layer numbers
        t = layer(0) + layer(1) + layer(2) + [("blk.2.nextn.eh_proj.weight", *q4_0(256, 512))]
        m = model.Model(self.file({"toy.block_count": 3, "toy.nextn_predict_layers": 1}, t))
        self.assertEqual(m.n_layer, 3)
        self.assertEqual(m.layers[2], {"dense": 0, "experts": 0, "ffn": 0})
        self.assertGreater(m.mtp[2]["dense"], 0)
        self.assertIsNone(m.kinds[2])
        self.assertEqual(m.repacked({2: 8}, {0, 1, 2}, set(), False)[0], 2 * 3 * q4_0(256, 256)[2])

    def test_mtp_drafting_loads_the_mtp_layers(self):
        t = layer(0) + layer(1) + layer(2) + [("blk.2.nextn.eh_proj.weight", *q4_0(256, 512))]
        m = model.Model(self.file({"toy.block_count": 3, "toy.nextn_predict_layers": 1}, t))
        d = m.with_mtp()
        self.assertEqual(d.layers[2], m.mtp[2])
        self.assertEqual(d.total, m.total + m.mtp[2]["dense"])
        self.assertEqual(m.layers[2], {"dense": 0, "experts": 0, "ffn": 0})          # the model itself is unchanged
        self.assertEqual(d.repacked({2: 8}, {0, 1, 2}, set(), False)[0], 3 * 3 * q4_0(256, 256)[2] + q4_0(256, 512)[2])
        self.assertEqual((d.mtp, d.kinds[2]), (m.mtp, None))

    def test_layer_count_is_llamas_even_without_the_last_layers_tensors(self):
        # a trunk-only file of a model with an MTP layer: llama.cpp still counts block_count layers
        m = model.Model(self.file({"toy.block_count": 3, "toy.nextn_predict_layers": 1}, layer(0) + layer(1)))
        self.assertEqual(m.n_layer, 3)

    def test_what_each_layer_keeps_for_the_context(self):
        t = layer(0, "recr") + layer(1, "recr") + layer(2) + layer(3)
        m = model.Model(self.file({"toy.block_count": 4}, t))
        self.assertEqual([m.kinds[i] for i in range(4)], ["recr", "recr", "attn", "attn"])
        kv = {"toy.block_count": 4, "toy.attention.sliding_window": 512}
        m = model.Model(self.file({**kv, "toy.attention.sliding_window_pattern": [True, True, False, True]},
                                  layer(0) + layer(1) + layer(2) + layer(3), name="swa.gguf"))
        self.assertEqual([m.kinds[i] for i in range(4)], ["swa", "swa", "attn", "swa"])
        m = model.Model(self.file({**kv, "toy.attention.sliding_window_pattern": 2},
                                  layer(0) + layer(1) + layer(2) + layer(3), name="swa2.gguf"))
        self.assertEqual([m.kinds[i] for i in range(4)], ["swa", "attn", "swa", "attn"])
        # a sliding window, but not which layers: every attention layer counts the same (as before)
        m = model.Model(self.file(kv, layer(0) + layer(1), name="swa3.gguf"))
        self.assertEqual([m.kinds[i] for i in range(2)], ["attn", "attn"])

    def test_repacked_weights(self):
        t = [("token_embd.weight", *q4_0(1000, 256)), ("output.weight", *q4_0(1000, 256))]
        t += layer(0, experts=4) + layer(1, experts=4) + [("blk.1.attn_v.weight", *q4_0(12, 256))]  # 12 rows: not 8n
        m = model.Model(self.file({"toy.block_count": 2}, t))
        one = q4_0(256, 256)[2]
        self.assertEqual(m.repacked({}, {0, 1}, {0, 1}, True), (0, 0))
        self.assertEqual(m.repacked({2: 8}, {0}, set(), False), (3 * one, 0))
        self.assertEqual(m.repacked({2: 8}, set(), {1}, False), (4 * one, 0))
        self.assertEqual(m.repacked({2: 4}, {1}, set(), True), (3 * one + q4_0(12, 256)[2] + q4_0(1000, 256)[2],
                                                                q4_0(1000, 256)[2]))

    def test_read_once_per_change(self):
        p = self.file({"toy.block_count": 1}, layer(0))
        a = model.load(p)
        self.assertIs(model.load(p), a)
        self.file({"toy.block_count": 2}, layer(0) + layer(1))
        os.utime(p, ns=(1, 1))
        b = model.load(p)
        self.assertIsNot(b, a)
        self.assertEqual(b.n_layer, 2)


class SlidingWindowTest(Base):
    """Which layers slide: the file's list or period, else llama.cpp's own layout for the design (src/models)."""

    def kinds(self, arch, kv, n=8):
        kv = {"general.architecture": arch, f"{arch}.block_count": n, **{f"{arch}.{k}": v for k, v in kv.items()}}
        p = write_gguf(os.path.join(self.dir, f"{arch}-{len(os.listdir(self.dir))}.gguf"), kv,
                       [x for i in range(n) for x in layer(i)])
        m = model.Model(p)
        return [m.kinds[i] for i in range(n)], m.window

    def test_designs_whose_file_gives_only_the_window(self):
        # gpt-oss: load_swa_pattern(ml, 2): every second layer sees everything
        self.assertEqual(self.kinds("gpt-oss", {"attention.sliding_window": 128}, 4),
                         (["swa", "attn", "swa", "attn"], 128))
        # gemma3: one in six
        self.assertEqual(self.kinds("gemma3", {"attention.sliding_window": 1024}, 6)[0], ["swa"] * 5 + ["attn"])
        # deepseek4: set_swa_pattern(0): every layer
        self.assertEqual(self.kinds("deepseek4", {"attention.sliding_window": 128}, 3)[0], ["swa"] * 3)
        # gemma2 has a window even when the file leaves it out
        self.assertEqual(self.kinds("gemma2", {}, 2), (["swa", "attn"], 4096))
        # phi3's window is ignored by llama.cpp
        self.assertEqual(self.kinds("phi3", {"attention.sliding_window": 2048}, 2), (["attn", "attn"], None))

    def test_period_with_the_full_layer_first(self):
        # cohere2moe / laguna / smallthinker: load_swa_pattern(ml, 4, dense_first=true): layer 0 sees everything
        k, _ = self.kinds("cohere2moe", {"attention.sliding_window": 4096, "attention.sliding_window_pattern": 4})
        self.assertEqual(k, ["attn", "swa", "swa", "swa"] * 2)
        k, _ = self.kinds("cohere2", {"attention.sliding_window": 4096, "attention.sliding_window_pattern": 4})
        self.assertEqual(k, ["swa", "swa", "swa", "attn"] * 2)
        k, _ = self.kinds("gemma3", {"attention.sliding_window": 1024, "attention.sliding_window_pattern": 0}, 3)
        self.assertEqual(k, ["swa"] * 3)                                   # period 0: every layer


class HostileFileTest(Base):
    """A damaged or hostile file is a plain ValueError, never a big allocation or a RecursionError."""

    def head(self, n_tensors, n_kv):
        return b"GGUF" + struct.pack("<IQQ", 3, n_tensors, n_kv)

    def peak(self, path):
        tracemalloc.start()
        try:
            with self.assertRaises(ValueError):
                model.read_gguf(path)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    def test_a_huge_name_is_not_read_into_memory(self):
        p = os.path.join(self.dir, "big-key.gguf")
        with open(p, "wb") as f:
            f.write(self.head(0, 1) + struct.pack("<Q", 256 * MiB))
            f.truncate(24 + 8 + 256 * MiB + 64)
        self.assertLess(self.peak(p), 16 * MiB)

    def test_too_many_dimensions_are_refused(self):
        p = os.path.join(self.dir, "dims.gguf")
        with open(p, "wb") as f:
            f.write(self.head(1, 0) + _s("x") + struct.pack("<I", 0xFFFFFFFF) + b"\xff" * 8_000_000)
        self.assertLess(self.peak(p), 8 * MiB)

    def test_counts_that_cant_fit_in_the_file_are_refused(self):
        p = os.path.join(self.dir, "counts.gguf")
        with open(p, "wb") as f:
            f.write(self.head(1 << 40, 1 << 40) + b"\0" * 64)
        self.assertLess(self.peak(p), 1 * MiB)

    def test_lists_of_lists_are_refused_plainly(self):
        p = os.path.join(self.dir, "nest.gguf")
        with open(p, "wb") as f:
            f.write(self.head(0, 1) + _s("k") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 5000)
        with self.assertRaises(ValueError):
            model.read_gguf(p)

    def test_a_long_text_setting_is_skipped_not_kept(self):
        kv, _ = model.read_gguf(self.file({"toy.chat": "x" * (model.LONG_TEXT + 1), "toy.block_count": 1}, layer(0)))
        self.assertNotIn("toy.chat", kv)
        self.assertEqual(kv["toy.block_count"], 1)

    def test_ngl_for_standard_and_looped_models(self):
        tensors = sum((layer(i) for i in range(24)), [])
        std = model.Model(self.file({"toy.block_count": 24}, tensors))
        self.assertEqual(std.ngl_for(24, True), 25)
        self.assertEqual(std.ngl_for(24, False), 24)
        self.assertEqual(std.ngl_for(10, True), 11)
        looped = model.Model(self.file({
            "general.architecture": "inkling2_loop",
            "inkling2_loop.block_count": 24,
            "inkling2_loop.loop.start": 6,
            "inkling2_loop.loop.end": 18,
            "inkling2_loop.loop.count": 3,
        }, tensors, name="loop.gguf"))
        self.assertEqual(looped.ngl_for(24, True), 49)
        self.assertEqual(looped.ngl_for(24, False), 48)
        self.assertEqual(looped.ngl_for(6, True), 7)
        self.assertEqual(looped.ngl_for(12, True), 25)
        self.assertEqual(looped.ngl_for(30, True), 49)


class M3ModelArchitectureTest(Base):
    def test_dense_ffn_bytes_and_repacked_ffn_layers(self):
        t = (layer(0) + [("blk.0.ffn_down.weight", *q4_0(256, 256)),
                         ("blk.0.ffn_norm.weight", *f32(256)),
                         ("blk.0.ffn_gate_inp.weight", *f32(256))]
             + layer(1))
        m = model.Model(self.file({"toy.block_count": 2}, t))
        one = q4_0(256, 256)[2]
        self.assertEqual(m.ffn([0]), 2 * one)
        self.assertEqual(m.ffn([1]), one)
        self.assertEqual(m.ffn(), 3 * one)
        # ffn is subset of dense
        self.assertEqual(m.layers[0]["dense"], 4 * one + 1024 + 1024 + 1024)
        # repacked with explicit ffn_layers counts attention of dense_layers + ffn of ffn_layers
        self.assertEqual(m.repacked({2: 8}, set(), set(), False, ffn_layers={0}), (2 * one, 0))
        self.assertEqual(m.repacked({2: 8}, {1}, set(), False, ffn_layers={0, 1}), (5 * one, 0))

    def test_per_layer_token_embd_excluded_from_other_and_tied_output(self):
        t = [("token_embd.weight", *q4_0(100, 64)),
             ("per_layer_token_embd.weight", *q4_0(200, 64))] + layer(0)
        m = model.Model(self.file({"toy.block_count": 1}, t))
        self.assertTrue(m.tied)
        self.assertEqual(m.per_layer_embd, q4_0(200, 64)[2])
        self.assertEqual(m.output, m.token_embd)
        self.assertEqual(m.other, 0)
        self.assertEqual(m.total, m.dense() + m.token_embd + m.per_layer_embd + m.output)

    def test_nextn_requires_nextn_tensors(self):
        t = layer(0) + layer(1) + layer(2)  # no blk.2.nextn.* tensors
        m = model.Model(self.file({"toy.block_count": 3, "toy.nextn_predict_layers": 1}, t))
        self.assertEqual(m.mtp, {})
        self.assertGreater(m.layers[2]["dense"], 0)
        self.assertEqual(m.kinds[2], "attn")

    def test_gemma4_shared_kv_and_asymmetric_kv_weights_and_loop_mult(self):
        t = sum((layer(i) for i in range(6)), [])
        kv = {
            "general.architecture": "gemma4",
            "gemma4.block_count": 6,
            "gemma4.attention.sliding_window": 1024,
            "gemma4.attention.sliding_window_pattern": 3,
            "gemma4.attention.shared_kv_layers": 2,
            "gemma4.attention.head_count_kv": [8, 8, 2, 8, 8, 2],
            "gemma4.attention.key_length": 512,
            "gemma4.attention.value_length": 512,
            "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.value_length_swa": 256,
        }
        m = model.Model(self.file(kv, t, name="g4.gguf"))
        self.assertEqual([m.kinds[i] for i in range(6)], ["swa", "swa", "attn", "swa", None, None])
        self.assertEqual(m.kv_weight(0), 8 * 512)
        self.assertEqual(m.kv_weight(2), 2 * 1024)
        self.assertEqual(m.kv_weight(4), 0.0)
        self.assertEqual(m.kv_weight(5), 0.0)

        looped = model.Model(self.file({
            "general.architecture": "inkling2_loop",
            "inkling2_loop.block_count": 6,
            "inkling2_loop.loop.start": 1,
            "inkling2_loop.loop.end": 4,
            "inkling2_loop.loop.count": 3,
        }, t, name="looped.gguf"))
        self.assertEqual([looped.loop_mult(i) for i in range(6)], [1, 3, 3, 3, 1, 1])
        self.assertEqual(looped.kv_weight(1), 3 * looped.kv_weight(0))

    def test_is_adapter_and_concurrent_load(self):
        import concurrent.futures
        p_lora = self.file({"general.type": "adapter", "general.adapter.type": "lora", "adapter.lora.alpha": 16.0},
                           [("blk.0.attn_q.weight.lora_a", *f32(16, 16))], name="lora.gguf")
        self.assertTrue(model.is_adapter(p_lora))
        p_model = self.file({"toy.block_count": 1}, layer(0), name="base.gguf")
        self.assertFalse(model.is_adapter(p_model))
        model._cache.clear()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            loaded = list(pool.map(lambda _: model.load(p_model), range(16)))
        self.assertTrue(all(x is loaded[0] for x in loaded))

    def test_reasoning_efforts_and_clamping(self):
        qwen4_tpl = "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('bad') }}{%- endif -%}"
        inkling_tpl = (
            '{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, '
            '"high": 0.9, "xhigh": 0.99, "max": 0.99} -%}{%- set eff = reasoning_effort -%}'
        )
        gemma_tpl = "{%- set enable_thinking = enable_thinking | default(false) -%}"
        self.assertEqual(model.reasoning_efforts(qwen4_tpl), ("low", "high", "xhigh"))
        self.assertEqual(model.reasoning_efforts(inkling_tpl), ("minimal", "low", "medium", "high", "xhigh", "max"))
        self.assertIsNone(model.reasoning_efforts(gemma_tpl))
        self.assertEqual(model.clamp_reasoning_effort("medium", ("low", "high", "xhigh")), "high")
        self.assertEqual(model.clamp_reasoning_effort("minimal", ("low", "high", "xhigh")), "low")
        self.assertEqual(model.clamp_reasoning_effort("max", ("low", "high", "xhigh")), "xhigh")
        self.assertEqual(model.clamp_reasoning_effort("none", ("low", "high", "xhigh")), "none")
        self.assertEqual(model.clamp_reasoning_effort("low", ("low", "high", "xhigh")), "low")
        p_qwen = self.file({"toy.block_count": 1, "tokenizer.chat_template": qwen4_tpl}, layer(0), name="q4.gguf")
        self.assertEqual(model.Model(p_qwen).reasoning_efforts, ("low", "high", "xhigh"))

    def test_list_valued_sliding_window(self):
        t = sum((layer(i) for i in range(4)), [])
        m = model.Model(self.file({
            "toy.block_count": 4,
            "toy.attention.sliding_window": [512, 1024, 0, 1024],
        }, t, name="list-swa.gguf"))
        self.assertEqual(m.window, 1024)
        self.assertEqual([m.kinds[i] for i in range(4)], ["swa", "swa", "attn", "swa"])
        m_zero = model.Model(self.file({
            "toy.block_count": 2,
            "toy.attention.sliding_window": [0, 0],
        }, layer(0) + layer(1), name="zero-swa.gguf"))
        self.assertIsNone(m_zero.window)
        self.assertEqual([m_zero.kinds[i] for i in range(2)], ["attn", "attn"])

    def test_header_bounds_corrupt_arrays_and_reads_past_64_keys(self):
        # 1) Adapter metadata past key 64 is still seen by header() / is_adapter()
        kv = {f"meta.pad_{i:03d}": i for i in range(70)}
        kv["adapter.lora.alpha"] = 8.0
        kv["general.architecture"] = "llama"
        p_many = write_gguf(os.path.join(self.dir, "many-keys.gguf"), kv, [])
        h = model.header(p_many)
        self.assertEqual(h.get("general.architecture"), "llama")
        self.assertEqual(h.get("adapter.lora.alpha"), 8.0)
        self.assertTrue(model.is_adapter(p_many))

        # 2) Corrupt string array with huge length and nested arrays return quickly without spinning
        p_corrupt_str = os.path.join(self.dir, "corrupt-str-arr.gguf")
        with open(p_corrupt_str, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
                    + _s("bad.arr") + struct.pack("<IIQ", 9, 8, 1 << 50)
                    + _s("general.architecture") + _value("llama"))
        self.assertEqual(model.header(p_corrupt_str), {})

        p_nested = os.path.join(self.dir, "nested-hdr.gguf")
        with open(p_nested, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
                    + _s("bad.nest") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 50)
        self.assertEqual(model.header(p_nested), {})

    def test_encoder_embedding_models_do_not_double_count_tied_output(self):
        t = [("token_embd.weight", *q4_0(1000, 256))] + layer(0)
        for arch in ("bert", "nomic-bert", "jina-bert-v2", "modern-bert", "t5encoder", "gemma-embedding"):
            m = model.Model(write_gguf(
                os.path.join(self.dir, f"{arch}.gguf"),
                {"general.architecture": arch, f"{arch}.block_count": 1},
                t,
            ))
            self.assertFalse(m.tied, arch)
            self.assertEqual(m.output, 0, arch)
            self.assertEqual(m.repacked({2: 8}, set(), set(), True), (0, 0), arch)

        # Generic arch with pooling_type > 0 also treated as encoder/embedding
        m_pool = model.Model(self.file({"toy.block_count": 1, "toy.pooling_type": 1}, t, name="pool.gguf"))
        self.assertFalse(m_pool.tied)
        self.assertEqual(m_pool.output, 0)


if __name__ == "__main__":
    unittest.main()
