"""Normalize a dense qwen35 GGUF for a text-only pack."""

import re
import struct

from model_sections import ConvertError, SourceModel, is_expert

ARCH = "qwen35"
PREFIX = ARCH + "."
LAYER = re.compile(r"blk\.(\d+)\.(.+)")
MTP_OFFSET_NORMS = frozenset({
    "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
})


MTP_LAYER_ROLES = (
    "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
    "attn_norm", "post_attention_norm", "attn_q_norm", "attn_k_norm",
)


def nextn_mtp_rename(total: int, nextn: int) -> dict:
    """Map a trailing llama.cpp/Unsloth nextn block onto the named mtp.* layout."""
    if nextn != 1:
        raise ConvertError("qwen35: --keep-mtp needs nextn_predict_layers == 1 for a blk.* drafter")
    layer = total - nextn
    prefix = f"blk.{layer}."
    rename = {
        f"{prefix}nextn.eh_proj.weight": "mtp.fc.weight",
        f"{prefix}nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
        f"{prefix}nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
        f"{prefix}nextn.shared_head_norm.weight": "mtp.norm.weight",
    }
    for role in MTP_LAYER_ROLES:
        rename[f"{prefix}{role}.weight"] = f"mtp.layers.0.{role}.weight"
    return rename


def promote_nextn_mtp(src: SourceModel, total: int, nextn: int) -> None:
    """Rename the trailing nextn block to mtp.* so --keep-mtp can validate one layout."""
    rename = nextn_mtp_rename(total, nextn)
    eh = f"blk.{total - nextn}.nextn.eh_proj.weight"
    if eh not in src.where:
        raise ConvertError("qwen35: --keep-mtp needs named mtp.* tensors or a trailing nextn block")
    missing = sorted(n for n in rename if n not in src.where)
    if missing:
        raise ConvertError(f"qwen35: trailing nextn MTP incomplete, missing {missing}")
    prefix = f"blk.{total - nextn}."
    leftover = sorted(n for n in src.where if n.startswith(prefix) and n not in rename)
    if leftover:
        raise ConvertError(f"qwen35: unexpected tensors in the nextn block: {leftover}")
    src.where = {rename.get(n, n): entry for n, entry in src.where.items()}


def mtp_names(src: SourceModel, kv: dict, kv_heads: int) -> dict:
    """Validate the named single-layer MTP layout and return its pack tensor names."""
    h, ff, heads, dim = (kv.get(PREFIX + k) for k in (
        "embedding_length", "feed_forward_length", "attention.head_count", "attention.key_length"))
    if any(type(n) is not int or n <= 0 for n in (h, ff, heads, dim)):
        raise ConvertError("qwen35: missing or invalid MTP geometry")
    attn, kv_width = heads * dim, kv_heads * dim
    expected = {"mtp.fc.weight": ("mtp.fc.weight", [2 * h, h])}
    expected.update({n: (n, [h]) for n in MTP_OFFSET_NORMS})
    for role, shape in {
        "attn_q": [h, 2 * attn], "attn_k": [h, kv_width], "attn_v": [h, kv_width],
        "attn_output": [attn, h], "ffn_gate": [h, ff], "ffn_up": [h, ff], "ffn_down": [ff, h],
        "attn_norm": [h], "post_attention_norm": [h], "attn_q_norm": [dim], "attn_k_norm": [dim],
    }.items():
        expected[f"mtp.layers.0.{role}.weight"] = (f"mtp.{role}.weight", shape)
    found = {n for n in src.where if n.startswith("mtp.")}
    if found != expected.keys():
        raise ConvertError(f"qwen35: expected one named MTP layer, missing {sorted(expected.keys() - found)}, "
                           f"unexpected {sorted(found - expected.keys())}")
    names = {}
    for source_name, (name, shape) in expected.items():
        tensor = src.where[source_name][1]
        kinds = ("F32",) if len(shape) == 1 else ("Q4_K", "Q6_K", "Q8_0")
        bad_k_row = len(shape) == 2 and tensor.type_name in ("Q4_K", "Q6_K") and shape[0] % 256
        if tensor.shape != shape or tensor.type_name not in kinds or bad_k_row:
            raise ConvertError(f"qwen35: {source_name} is {tensor.type_name} {tensor.shape}, expected {kinds} {shape}")
        names[source_name] = name
    return names


def fold_mtp_norm(raw: bytes) -> bytes:
    return b"".join(struct.pack("<f", value + 1.0) for (value,) in struct.iter_unpack("<f", raw))


def text_source(src: SourceModel, keep_mtp: bool = False) -> dict:
    """Return the pack metadata and index the source's remaining tensors by their pack names."""
    kv = dict(src.files[0].metadata)
    if kv.get("general.architecture") != ARCH:
        raise ConvertError(f"expected a {ARCH} GGUF")
    total = kv.get(PREFIX + "block_count")
    nextn = kv.get(PREFIX + "nextn_predict_layers", 0)
    interval = kv.get(PREFIX + "full_attention_interval")
    if type(total) is not int or type(nextn) is not int or not 0 <= nextn < total:
        raise ConvertError("qwen35: invalid block_count or nextn_predict_layers")
    if type(interval) is not int or interval <= 0:
        raise ConvertError("qwen35: expected a positive full_attention_interval")

    # Named mtp.* live outside block_count. llama.cpp/Unsloth put the drafter in the trailing blk.*.
    had_named_mtp = any(n.startswith("mtp.") for n in src.where)
    if keep_mtp and not had_named_mtp and nextn > 0:
        promote_nextn_mtp(src, total, nextn)
    layers = total if had_named_mtp else total - nextn
    recurrent_key = PREFIX + "attention.recurrent_layers"
    kv_key = PREFIX + "attention.head_count_kv"
    heads = kv.get(kv_key)
    recurrent = kv.get(recurrent_key)
    if recurrent is not None:
        if not isinstance(recurrent, list) or len(recurrent) not in (layers, total) or any(v not in (0, 1) for v in recurrent):
            raise ConvertError("qwen35: invalid attention.recurrent_layers mask")
        recurrent = [bool(v) for v in recurrent[:layers]]

    if isinstance(heads, list):
        if len(heads) not in (layers, total) or any(type(v) is not int or v < 0 for v in heads):
            raise ConvertError("qwen35: invalid per-layer attention.head_count_kv")
        heads = heads[:layers]
        if recurrent is None:
            recurrent = [v == 0 for v in heads]
        attention_heads = {v for v, rec in zip(heads, recurrent) if not rec}
        if len(attention_heads) != 1 or 0 in attention_heads:
            raise ConvertError("qwen35: full attention layers must share a positive KV head count")
        heads = attention_heads.pop()
    if type(heads) is not int or heads <= 0:
        raise ConvertError("qwen35: expected a positive attention.head_count_kv")
    if recurrent is None:
        recurrent = [(i + 1) % interval != 0 for i in range(layers)]

    mtp = mtp_names(src, kv, heads) if keep_mtp else {}
    # GGUF already contains the GDN head layout and ssm_a values. Copy those tensors as stored.
    text = {}
    seen_layers = set()
    for name, entry in src.where.items():
        if name.startswith(("v.", "mm.")):
            continue
        if name.startswith("mtp."):
            if name not in mtp:
                continue
            name = mtp[name]
        if match := LAYER.fullmatch(name):
            layer = int(match[1])
            if layer >= total:
                raise ConvertError(f"qwen35: {name} is outside block_count {total}")
            if layer >= layers:
                continue
            seen_layers.add(layer)
            if match[2] == "ssm_dt":
                name += ".bias"
        if is_expert(name):
            raise ConvertError(f"qwen35: unexpected expert tensor {name}")
        if name in text:
            raise ConvertError(f"qwen35: two source tensors map to {name}")
        text[name] = entry
    for name in ("token_embd.weight", "output_norm.weight"):
        if name not in text:
            raise ConvertError(f"qwen35: source lacks {name}")
    # 4B (and smaller) GGUFs tie the output head to the token embedding; the pack still needs output.weight.
    if "output.weight" not in text:
        text["output.weight"] = text["token_embd.weight"]
    if len(seen_layers) != layers:
        raise ConvertError(f"qwen35: found tensors for {len(seen_layers)} of {layers} text blocks")
    src.where = text

    kv = {k: v for k, v in kv.items() if not k.startswith(("split.", PREFIX + "vision."))}
    kv.update({"general.type": "model", PREFIX + "block_count": layers, PREFIX + "nextn_predict_layers": int(keep_mtp),
               kv_key: heads, recurrent_key: recurrent})
    return kv
