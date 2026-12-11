"""Exercise dense GGUF conversion and source verification through the CLI."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402


class Qwen35GgufTest(unittest.TestCase):
    def run_convert(self, source, *args):
        return subprocess.run([sys.executable, "-B", str(HERE / "convert.py"), "--gguf", str(source), *map(str, args)],
                              capture_output=True, text=True)

    def test_plain_dflash_uses_per_layer_windows_and_keeps_target_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            gguf = GGUFWriter()
            for key, value in {
                "general.architecture": "qwen35", "qwen35.block_count": 2, "qwen35.full_attention_interval": 1,
                "qwen35.embedding_length": 256, "qwen35.feed_forward_length": 512,
                "qwen35.attention.head_count": 2, "qwen35.attention.head_count_kv": 1, "qwen35.attention.key_length": 128,
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b", "ab"],
                "tokenizer.ggml.merges": ["a b"],
            }.items():
                gguf.add(key, value)
            source_matrices = {"token_embd.weight": ("Q4_K", bytes(range(144)) * 3),
                               "output.weight": ("Q6_K", bytes(range(210)) * 3)}
            for name, (kind, raw) in source_matrices.items():
                gguf.add_raw(name, [256, 3], kind, raw)
            for name in ("output_norm.weight", "blk.0.attn_norm.weight", "blk.1.attn_norm.weight"):
                gguf.add_raw(name, [256], "F32", struct.pack("<f", 1.0) * 256)
            source = gguf.write(path / "small.gguf")
            pack = path / "small.basalt"
            config = {
                "architectures": ["DFlashDraftModel"], "vocab_size": 3, "hidden_size": 256, "intermediate_size": 512,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "num_hidden_layers": 2,
                "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 32, "hidden_act": "silu",
                "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000000},
                "dflash_config": {"block_size": 16, "mask_token_id": 2, "target_layer_ids": [0, 1]},
            }
            (path / "config.json").write_text(json.dumps(config))
            shapes = {"fc.weight": [256, 512], "hidden_norm.weight": [256], "norm.weight": [256]}
            for layer in range(2):
                shapes.update({f"layers.{layer}.{name}.weight": shape for name, shape in {
                    "input_layernorm": [256], "post_attention_layernorm": [256],
                    "self_attn.q_norm": [128], "self_attn.k_norm": [128],
                    "self_attn.q_proj": [256, 256], "self_attn.k_proj": [128, 256],
                    "self_attn.v_proj": [128, 256], "self_attn.o_proj": [256, 256],
                    "mlp.gate_proj": [512, 256], "mlp.up_proj": [512, 256], "mlp.down_proj": [256, 512],
                }.items()})
            tensors = {}
            for name, shape in shapes.items():
                raw = struct.pack("<H", 0x3F80) * (shape[0] if len(shape) == 1 else shape[0] * shape[1])
                tensors[name] = ("BF16", shape, raw)
            write_safetensors(path / "model.safetensors", tensors)
            result = self.run_convert(source, "--drafter", path, "--out", pack, "--workers", 2)
            self.assertEqual(result.returncode, 0, result.stderr)
            model = ModelFile(str(pack))
            meta = json.loads(model.read("meta"))
            self.assertEqual(meta["gguf_kv"]["qwen35.dflash.attention.windows"], [32, 0])
            self.assertEqual(meta["tensors"]["dflash.fc.1.weight"]["shape"], [256, 256])
            self.assertEqual(meta["tensors"]["dflash.blk.1.attn_v.weight"]["type"], "Q8_0")
            gguf_bytes = model.read("gguf")
            for n, (kind, raw) in source_matrices.items():
                t = meta["tensors"][n]
                self.assertEqual(t["type"], kind)
                self.assertEqual(gguf_bytes[t["offset"]:t["offset"] + t["bytes"]], raw)
            verify = self.run_convert(source, "--verify", pack, "--drafter", path, "--workers", 2)
            self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)
            del tensors["layers.1.self_attn.k_norm.weight"]
            write_safetensors(path / "model.safetensors", tensors)
            fail = self.run_convert(source, "--drafter", path, "--out", path / "bad.basalt")
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("layers.1.self_attn.k_norm.weight", fail.stderr)

    def test_plain_dflash_accepts_wider_attention_and_q6k_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            gguf = GGUFWriter()
            for key, value in {
                "general.architecture": "qwen35", "qwen35.block_count": 2, "qwen35.full_attention_interval": 1,
                "qwen35.embedding_length": 256, "qwen35.feed_forward_length": 512,
                "qwen35.attention.head_count": 2, "qwen35.attention.head_count_kv": 2, "qwen35.attention.key_length": 128,
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b", "ab"],
                "tokenizer.ggml.merges": ["a b"],
            }.items():
                gguf.add(key, value)
            raw = bytes(range(210)) * 3
            gguf.add_raw("token_embd.weight", [256, 3], "Q6_K", raw)
            for name in ("output_norm.weight", "blk.0.attn_norm.weight", "blk.1.attn_norm.weight"):
                gguf.add_raw(name, [256], "F32", struct.pack("<f", 1.0) * 256)
            source = gguf.write(path / "tied.gguf")
            pack = path / "tied.basalt"
            config = {
                "architectures": ["DFlashDraftModel"], "vocab_size": 3, "hidden_size": 256, "intermediate_size": 512,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128, "num_hidden_layers": 2,
                "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 32, "hidden_act": "silu",
                "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000000},
                "dflash_config": {"block_size": 16, "mask_token_id": 2, "target_layer_ids": [0, 1]},
            }
            (path / "config.json").write_text(json.dumps(config))
            shapes = {"fc.weight": [256, 512], "hidden_norm.weight": [256], "norm.weight": [256]}
            for layer in range(2):
                shapes.update({f"layers.{layer}.{name}.weight": shape for name, shape in {
                    "input_layernorm": [256], "post_attention_layernorm": [256],
                    "self_attn.q_norm": [128], "self_attn.k_norm": [128],
                    "self_attn.q_proj": [512, 256], "self_attn.k_proj": [256, 256],
                    "self_attn.v_proj": [256, 256], "self_attn.o_proj": [256, 512],
                    "mlp.gate_proj": [512, 256], "mlp.up_proj": [512, 256], "mlp.down_proj": [256, 512],
                }.items()})
            tensors = {name: ("BF16", shape, struct.pack("<H", 0x3F80) * (shape[0] if len(shape) == 1 else shape[0] * shape[1]))
                       for name, shape in shapes.items()}
            write_safetensors(path / "model.safetensors", tensors)
            result = self.run_convert(source, "--drafter", path, "--out", pack, "--workers", 2)
            self.assertEqual(result.returncode, 0, result.stderr)
            meta = json.loads(ModelFile(str(pack)).read("meta"))
            self.assertEqual(meta["tensors"]["dflash.blk.0.attn_q.weight"]["shape"], [256, 512])
            self.assertEqual(meta["tensors"]["dflash.blk.0.attn_output.weight"]["shape"], [512, 256])
            self.assertEqual(meta["tensors"]["token_embd.weight"]["type"], "Q6_K")
            self.assertEqual(meta["tensors"]["output.weight"]["type"], "Q6_K")
            gguf_bytes = ModelFile(str(pack)).read("gguf")
            for name in ("token_embd.weight", "output.weight"):
                t = meta["tensors"][name]
                self.assertEqual(gguf_bytes[t["offset"]:t["offset"] + t["bytes"]], raw)

    def test_keep_mtp_validates_and_preserves_quantized_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            gguf = GGUFWriter()
            for key, value in {
                "general.architecture": "qwen35", "qwen35.block_count": 1, "qwen35.full_attention_interval": 1,
                "qwen35.embedding_length": 256, "qwen35.feed_forward_length": 512,
                "qwen35.attention.head_count": 2, "qwen35.attention.head_count_kv": 1, "qwen35.attention.key_length": 128,
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b", "ab"],
                "tokenizer.ggml.merges": ["a b"],
            }.items():
                gguf.add(key, value)
            for name in ("token_embd.weight", "output.weight", "output_norm.weight", "blk.0.attn_norm.weight"):
                gguf.add_raw(name, [256], "F32", struct.pack("<256f", *([1.0] * 256)))
            source = path / "small.gguf"
            pack = path / "small.basalt"
            gguf.write(source)
            failed = self.run_convert(source, "--keep-mtp", "--out", pack)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("expected one named MTP layer", failed.stderr)
            matrices = {
                "mtp.fc": [512, 256], "mtp.layers.0.attn_q": [256, 512], "mtp.layers.0.attn_k": [256, 128],
                "mtp.layers.0.attn_v": [256, 128], "mtp.layers.0.attn_output": [256, 256],
                "mtp.layers.0.ffn_gate": [256, 512], "mtp.layers.0.ffn_up": [256, 512],
                "mtp.layers.0.ffn_down": [512, 256],
            }
            expected = {}
            for i, (name, shape) in enumerate(matrices.items()):
                kind, block = ("Q6_K", 210) if i % 2 else ("Q4_K", 144)
                raw = bytes(range(block)) * (shape[0] * shape[1] // 256)
                gguf.add_raw(name + ".weight", shape, kind, raw)
                expected[name.replace(".layers.0", "") + ".weight"] = raw
            for name, count in {
                "mtp.norm": 256, "mtp.pre_fc_norm_embedding": 256, "mtp.pre_fc_norm_hidden": 256,
                "mtp.layers.0.attn_norm": 256, "mtp.layers.0.post_attention_norm": 256,
                "mtp.layers.0.attn_q_norm": 128, "mtp.layers.0.attn_k_norm": 128,
            }.items():
                gguf.add_raw(name + ".weight", [count], "F32", struct.pack("<f", -0.25) * count)
                expected[name.replace(".layers.0", "") + ".weight"] = struct.pack("<f", -0.25 if ".layers." in name else 0.75) * count
            gguf.write(source)
            result = self.run_convert(source, "--keep-mtp", "--out", pack)
            self.assertEqual(result.returncode, 0, result.stderr)
            model = ModelFile(str(pack))
            meta = json.loads(model.read("meta"))
            self.assertEqual(meta["gguf_kv"]["qwen35.block_count"], 1)
            self.assertEqual(meta["gguf_kv"]["qwen35.nextn_predict_layers"], 1)
            raw = model.read("gguf")
            for name, data in expected.items():
                entry = meta["tensors"][name]
                self.assertEqual(raw[entry["offset"]:entry["offset"] + entry["bytes"]], data, name)
            verify = self.run_convert(source, "--verify", pack)
            self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)

    def test_keep_mtp_promotes_trailing_nextn_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            gguf = GGUFWriter()
            for key, value in {
                "general.architecture": "qwen35", "qwen35.block_count": 2, "qwen35.nextn_predict_layers": 1,
                "qwen35.full_attention_interval": 1, "qwen35.embedding_length": 256, "qwen35.feed_forward_length": 512,
                "qwen35.attention.head_count": 2, "qwen35.attention.head_count_kv": 1, "qwen35.attention.key_length": 128,
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b", "ab"],
                "tokenizer.ggml.merges": ["a b"],
            }.items():
                gguf.add(key, value)
            for name in ("token_embd.weight", "output_norm.weight", "blk.0.attn_norm.weight"):
                gguf.add_raw(name, [256], "F32", struct.pack("<256f", *([1.0] * 256)))
            matrices = {
                "blk.1.nextn.eh_proj": ("Q8_0", [512, 256], 34),
                "blk.1.attn_q": ("Q4_K", [256, 512], 144), "blk.1.attn_k": ("Q4_K", [256, 128], 144),
                "blk.1.attn_v": ("Q6_K", [256, 128], 210), "blk.1.attn_output": ("Q4_K", [256, 256], 144),
                "blk.1.ffn_gate": ("Q4_K", [256, 512], 144), "blk.1.ffn_up": ("Q4_K", [256, 512], 144),
                "blk.1.ffn_down": ("Q6_K", [512, 256], 210),
            }
            expected = {}
            for name, (kind, shape, block) in matrices.items():
                if kind == "Q8_0":
                    raw = bytes(range(block)) * (shape[0] * shape[1] // 32)
                else:
                    raw = bytes(range(block)) * (shape[0] * shape[1] // 256)
                gguf.add_raw(name + ".weight", shape, kind, raw)
                pack_name = {
                    "blk.1.nextn.eh_proj": "mtp.fc",
                    "blk.1.attn_q": "mtp.attn_q", "blk.1.attn_k": "mtp.attn_k", "blk.1.attn_v": "mtp.attn_v",
                    "blk.1.attn_output": "mtp.attn_output", "blk.1.ffn_gate": "mtp.ffn_gate",
                    "blk.1.ffn_up": "mtp.ffn_up", "blk.1.ffn_down": "mtp.ffn_down",
                }[name] + ".weight"
                expected[pack_name] = raw
            for src_name, pack_name, count in (
                ("blk.1.nextn.shared_head_norm", "mtp.norm", 256),
                ("blk.1.nextn.enorm", "mtp.pre_fc_norm_embedding", 256),
                ("blk.1.nextn.hnorm", "mtp.pre_fc_norm_hidden", 256),
                ("blk.1.attn_norm", "mtp.attn_norm", 256),
                ("blk.1.post_attention_norm", "mtp.post_attention_norm", 256),
                ("blk.1.attn_q_norm", "mtp.attn_q_norm", 128),
                ("blk.1.attn_k_norm", "mtp.attn_k_norm", 128),
            ):
                gguf.add_raw(src_name + ".weight", [count], "F32", struct.pack("<f", -0.25) * count)
                folded = src_name.startswith("blk.1.nextn.")
                expected[pack_name + ".weight"] = struct.pack("<f", 0.75 if folded else -0.25) * count
            source = gguf.write(path / "nextn.gguf")
            pack = path / "nextn.basalt"
            result = self.run_convert(source, "--keep-mtp", "--out", pack)
            self.assertEqual(result.returncode, 0, result.stderr)
            model = ModelFile(str(pack))
            meta = json.loads(model.read("meta"))
            self.assertEqual(meta["gguf_kv"]["qwen35.block_count"], 1)
            self.assertEqual(meta["gguf_kv"]["qwen35.nextn_predict_layers"], 1)
            self.assertEqual(meta["tensors"]["mtp.fc.weight"]["type"], "Q8_0")
            self.assertEqual(meta["tensors"]["output.weight"]["type"], "F32")
            self.assertEqual(meta["tensors"]["output.weight"]["shape"], meta["tensors"]["token_embd.weight"]["shape"])
            raw = model.read("gguf")
            for name, data in expected.items():
                entry = meta["tensors"][name]
                self.assertEqual(raw[entry["offset"]:entry["offset"] + entry["bytes"]], data, name)
            embd = meta["tensors"]["token_embd.weight"]
            out = meta["tensors"]["output.weight"]
            self.assertEqual(raw[embd["offset"]:embd["offset"] + embd["bytes"]],
                             raw[out["offset"]:out["offset"] + out["bytes"]])
            verify = self.run_convert(source, "--verify", pack)
            self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)

    def test_text_pack_preserves_source_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            gguf = GGUFWriter()
            for key, value in {
                "general.architecture": "qwen35", "qwen35.block_count": 3, "qwen35.nextn_predict_layers": 1,
                "qwen35.full_attention_interval": 2, "qwen35.attention.head_count_kv": [0, 2, 2],
                "qwen35.ssm.v_head_reordered": True, "qwen35.embedding_length": 256,
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b", "ab"],
                "tokenizer.ggml.merges": ["a b"], "tokenizer.chat_template": "{{ messages }}",
            }.items():
                gguf.add(key, value)

            tensors = {
                "token_embd.weight": ([256, 3], "Q4_K", bytes(range(144)) * 3),
                "output.weight": ([256, 3], "Q6_K", bytes(range(210)) * 3),
                "output_norm.weight": ([256], "F32", struct.pack("<256f", *([1.0] * 256))),
                "blk.0.ssm_a": ([1], "F32", struct.pack("<f", -0.5)),
                "blk.0.ssm_dt": ([1], "F32", struct.pack("<f", 0.125)),
                "blk.1.attn_q.weight": ([256, 1], "Q4_K", bytes(range(143, -1, -1))),
            }
            for name, (shape, kind, payload) in tensors.items():
                gguf.add_raw(name, shape, kind, payload)
            gguf.add_raw("v.proj.weight", [1], "F32", b"\0" * 4)
            gguf.add_raw("blk.2.nextn.proj.weight", [1], "F32", b"\0" * 4)
            source = gguf.write(path / "small.gguf")
            pack = path / "small.basalt"

            dry = self.run_convert(source, "--out", pack, "--dry-run")
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertFalse(pack.exists())
            result = self.run_convert(source, "--out", pack)
            self.assertEqual(result.returncode, 0, result.stderr)
            model = ModelFile(str(pack))
            self.assertEqual(set(model.names()), {"gguf", "meta", "tokenizer/chat_template.jinja", "tokenizer/merges.txt",
                                                  "tokenizer/token_type.json", "tokenizer/tokenizer.json", "tokenizer/vocab.json"})
            meta = json.loads(model.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(kv["qwen35.block_count"], 2)
            self.assertEqual(kv["qwen35.nextn_predict_layers"], 0)
            self.assertEqual(kv["qwen35.attention.head_count_kv"], 2)
            self.assertEqual(kv["qwen35.attention.recurrent_layers"], [True, False])
            self.assertTrue(kv["qwen35.ssm.v_head_reordered"])
            raw = model.read("gguf")
            self.assertEqual(len(meta["tensors"]), len(tensors))
            for name, (shape, kind, payload) in tensors.items():
                entry = meta["tensors"][name + ".bias" if name == "blk.0.ssm_dt" else name]
                self.assertEqual((entry["shape"], entry["type"], entry["bytes"]), (shape, kind, len(payload)))
                self.assertEqual(raw[entry["offset"]:entry["offset"] + entry["bytes"]], payload)

            checked = self.run_convert(source, "--verify", pack)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            bad_pack = path / "bad.basalt"
            writer = ModelWriter(str(bad_pack))
            for section in model.names():
                data = model.read(section)
                writer.add_bytes(section, bytes([data[0] ^ 1]) + data[1:] if section == "gguf" else data)
            writer.close()
            self.assertTrue(ModelFile(str(bad_pack)).verify("gguf"))
            checked = self.run_convert(source, "--verify", bad_pack)
            self.assertEqual(checked.returncode, 1, checked.stdout + checked.stderr)
            self.assertIn("1 differ", checked.stdout)

    def test_tied_embedding_aliases_output_and_preserves_bytes(self):
        """Qwen3.5-4B-class GGUFs omit output.weight; the pack materializes it from token_embd."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            gguf = GGUFWriter()
            for key, value in {
                "general.architecture": "qwen35", "qwen35.block_count": 1, "qwen35.full_attention_interval": 1,
                "qwen35.embedding_length": 256, "qwen35.feed_forward_length": 512,
                "qwen35.attention.head_count": 2, "qwen35.attention.head_count_kv": 1, "qwen35.attention.key_length": 128,
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b", "ab"],
                "tokenizer.ggml.merges": ["a b"],
            }.items():
                gguf.add(key, value)
            embd = bytes(range(210)) * 3
            gguf.add_raw("token_embd.weight", [256, 3], "Q6_K", embd)
            for name in ("output_norm.weight", "blk.0.attn_norm.weight"):
                gguf.add_raw(name, [256], "F32", struct.pack("<f", 1.0) * 256)
            source = gguf.write(path / "tied.gguf")
            pack = path / "tied.basalt"
            result = self.run_convert(source, "--out", pack)
            self.assertEqual(result.returncode, 0, result.stderr)
            model = ModelFile(str(pack))
            meta = json.loads(model.read("meta"))
            self.assertEqual(meta["tensors"]["token_embd.weight"]["type"], "Q6_K")
            self.assertEqual(meta["tensors"]["output.weight"]["type"], "Q6_K")
            self.assertEqual(meta["tensors"]["output.weight"]["shape"], [256, 3])
            raw = model.read("gguf")
            for name in ("token_embd.weight", "output.weight"):
                entry = meta["tensors"][name]
                self.assertEqual(raw[entry["offset"]:entry["offset"] + entry["bytes"]], embd, name)
            self.assertNotEqual(meta["tensors"]["token_embd.weight"]["offset"],
                                meta["tensors"]["output.weight"]["offset"])
            verify = self.run_convert(source, "--verify", pack)
            self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)


if __name__ == "__main__":
    unittest.main()
