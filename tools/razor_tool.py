#!/usr/bin/env python3
"""Offline RAZOR telemetry & pruning toolkit for Basalt-Ada.

Subcommands:
  merge    Additively merge multiple RAZOR stats JSON shards (Algorithm 1, line 20).
  profile  Build a Basalt .prof VRAM placement profile from RAZOR stats JSON.
  mask     Build an --expert-mask JSON at a target retained count or fraction.
  prune    Physically prune a Mistral 5 .basalt pack using an --expert-mask JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_file as mf


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: dict) -> None:
    p = Path(path)
    if p.parent and str(p.parent) != ".":
        p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _recompute_scores(counts: list[list[int]], sqsums: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for c_row, q_row in zip(counts, sqsums):
        out.append([math.sqrt(max(0.0, q / c)) if c > 0 else 0.0 for c, q in zip(c_row, q_row)])
    return out


def cmd_merge(args: argparse.Namespace) -> int:
    if not args.inputs:
        raise SystemExit("merge: at least one input JSON is required")
    base = _load_json(args.inputs[0])
    n_layers = int(base["n_layers"])
    n_experts = int(base["n_experts"])
    n_used = int(base["n_experts_used"])
    counts = [[int(x) for x in row] for row in base["activation_counts"]]
    wsums = [[float(x) for x in row] for row in base["routing_weight_sums"]]
    sqsums = [[float(x) for x in row] for row in base["razor_damage_sq_sums"]]
    prefill_tokens = int(base.get("prefill_tokens", 0))
    completed = int(base.get("completed_requests", 0))

    for p in args.inputs[1:]:
        d = _load_json(p)
        if int(d["n_layers"]) != n_layers or int(d["n_experts"]) != n_experts or int(d["n_experts_used"]) != n_used:
            raise SystemExit(f"merge: geometry mismatch in {p}")
        prefill_tokens += int(d.get("prefill_tokens", 0))
        completed += int(d.get("completed_requests", 0))
        for l in range(n_layers):
            for e in range(n_experts):
                counts[l][e] += int(d["activation_counts"][l][e])
                wsums[l][e] += float(d["routing_weight_sums"][l][e])
                sqsums[l][e] += float(d["razor_damage_sq_sums"][l][e])

    merged = dict(base)
    merged["reason"] = f"merged({len(args.inputs)})"
    merged["completed_requests"] = completed
    merged["prefill_tokens"] = prefill_tokens
    merged["activation_counts"] = counts
    merged["routing_weight_sums"] = wsums
    merged["razor_damage_sq_sums"] = sqsums
    merged["razor_scores"] = _recompute_scores(counts, sqsums)
    _write_json(args.output, merged)
    print(f"merged {len(args.inputs)} shards -> {args.output} ({n_layers}x{n_experts}, prefill_tokens={prefill_tokens})")
    return 0


def write_prof(path: str, n_layers: int, n_experts: int, ranked: list[tuple[int, int]]) -> None:
    if n_layers <= 0 or n_experts <= 0 or n_layers > 65535 or n_experts > 65535:
        raise ValueError("profile dimensions out of range")
    table = [-1] * (n_layers * n_experts)
    pairs = bytearray()
    for rank, (l, e) in enumerate(ranked):
        idx = l * n_experts + e
        if table[idx] >= 0:
            raise ValueError(f"duplicate pair ({l}, {e})")
        table[idx] = rank
        pairs += struct.pack("<HH", l, e)
    hdr = struct.pack("<5I", 1, n_layers, n_experts, len(ranked), len(ranked))
    body = struct.pack(f"<{len(table)}i", *table)
    p = Path(path)
    if p.parent and str(p.parent) != ".":
        p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(pairs)
        f.write(body)
    os.replace(tmp, path)


def cmd_profile(args: argparse.Namespace) -> int:
    d = _load_json(args.stats)
    n_layers = int(d["n_layers"])
    n_experts = int(d["n_experts"])
    key = "routing_weight_sums" if args.by == "weight" else "activation_counts"
    mat = d[key]
    total_layers = max(n_layers, args.pad_layers)
    scored: list[tuple[float, int, int]] = []
    for l in range(total_layers):
        for e in range(n_experts):
            val = float(mat[l][e]) if l < n_layers else -1.0
            scored.append((val, l, e))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    ranked = [(l, e) for _, l, e in scored]
    write_prof(args.output, total_layers, n_experts, ranked)
    print(f"wrote .prof {args.output}: {total_layers}x{n_experts} ({len(ranked)} pairs, ranked by {args.by})")
    return 0


def cmd_mask(args: argparse.Namespace) -> int:
    d = _load_json(args.stats)
    n_layers = int(d["n_layers"])
    n_experts = int(d["n_experts"])
    n_used = int(d["n_experts_used"])
    if args.retain is not None:
        keep = int(args.retain)
    elif args.prune_fraction is not None:
        keep = int(round(n_experts * (1.0 - args.prune_fraction)))
    else:
        raise SystemExit("mask: specify --retain N or --prune-fraction F")
    if keep < n_used or keep > n_experts:
        raise SystemExit(f"mask: retained_per_layer={keep} must be in [{n_used}, {n_experts}]")

    if args.by == "razor":
        scores = d["razor_scores"]
    elif args.by == "count":
        scores = d["activation_counts"]
    else:
        scores = d["routing_weight_sums"]

    experts: list[list[int]] = []
    for l in range(n_layers):
        order = sorted(range(n_experts), key=lambda e: (-float(scores[l][e]), e))
        experts.append(sorted(order[:keep]))

    mask_obj = {
        "schema_version": 1,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "retained_per_layer": keep,
        "experts": experts,
    }
    _write_json(args.output, mask_obj)
    pct = 100.0 * (1.0 - keep / n_experts)
    print(f"wrote mask {args.output}: {n_layers} layers x {keep}/{n_experts} retained ({pct:.1f}% pruned, by {args.by})")
    return 0


def _mistral5_moe_blocks(pattern: str) -> list[int]:
    """Return sublayer indices (`b.layer`) that have routed MoE experts, in layer order 0..n_moe-1."""
    out: list[int] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch in ("M", "*"):
            if i + 1 < len(pattern) and pattern[i + 1] == "E":
                out.append(i)
                i += 1
        elif ch != "-":
            raise ValueError(f"unexpected mistral5 layer_pattern char {ch!r} at {i}")
        i += 1
    return out


def cmd_prune(args: argparse.Namespace) -> int:
    mask = _load_json(args.mask)
    if int(mask.get("schema_version", -1)) != 1:
        raise SystemExit("prune: expert-mask schema_version must be 1")
    keep_rows: list[list[int]] = [[int(e) for e in row] for row in mask["experts"]]
    retained = int(mask["retained_per_layer"])

    src = mf.ModelFile(args.input)
    meta = json.loads(src.read("meta").decode("utf-8"))
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture")
    if arch != "mistral5":
        raise SystemExit(f"prune: physical .basalt pruning currently supports 'mistral5' (got {arch!r})")

    n_expert = int(kv["mistral5.expert_count"])
    n_used = int(kv["mistral5.expert_used_count"])
    n_embd = int(kv["mistral5.embedding_length"])
    mtp_layers = int(kv.get("mistral5.mtp_layers", 0))
    moe_blocks = _mistral5_moe_blocks(str(kv["mistral5.layer_pattern"]))
    n_moe = len(moe_blocks)

    if int(mask["n_experts"]) != n_expert or retained < n_used or retained > n_expert:
        raise SystemExit(f"prune: mask geometry ({mask['n_layers']}x{mask['n_experts']}, keep={retained}) incompatible with pack ({n_moe}x{n_expert}, top_k={n_used})")
    if len(keep_rows) not in (n_moe, n_moe + (1 if mtp_layers > 0 else 0)):
        raise SystemExit(f"prune: mask has {len(keep_rows)} layers, expected {n_moe}" + (f" or {n_moe + 1}" if mtp_layers > 0 else ""))
    for l, row in enumerate(keep_rows):
        if len(row) != retained or len(set(row)) != retained or any(e < 0 or e >= n_expert for e in row):
            raise SystemExit(f"prune: invalid expert list at layer {l}")

    tensors: dict = meta["tensors"]
    gguf_file, gguf_base, _ = src.at("gguf")
    exp_file, exp_base, _ = src.at("experts")

    # Determine kept indices for every expert layer (including MTP if present).
    layer_keep: list[list[int]] = list(keep_rows[:n_moe])
    if mtp_layers > 0:
        if len(keep_rows) == n_moe + 1:
            layer_keep.append(keep_rows[n_moe])
        else:
            # No explicit MTP row in mask: keep top `retained` MTP experts by router bias descending.
            bt = tensors.get("mtp.moe_router_bias")
            if bt is None:
                layer_keep.append(list(range(retained)))
            else:
                with open(gguf_file, "rb") as gf:
                    gf.seek(gguf_base + int(bt["offset"]))
                    biases = struct.unpack(f"<{n_expert}f", gf.read(n_expert * 4))
                order = sorted(range(n_expert), key=lambda e: (-biases[e], e))
                layer_keep.append(sorted(order[:retained]))

    # Map tensor names that must be row-sliced to (keep_list, row_bytes, new_shape).
    slice_map: dict[str, tuple[list[int], int, list[int]]] = {}
    for l, bi in enumerate(moe_blocks):
        slice_map[f"blk.{bi}.moe_router"] = (layer_keep[l], n_embd * 2, [retained, n_embd])
        slice_map[f"blk.{bi}.moe_router_bias"] = (layer_keep[l], 4, [retained])
    if mtp_layers > 0:
        if "mtp.moe_router" in tensors:
            slice_map["mtp.moe_router"] = (layer_keep[n_moe], n_embd * 2, [retained, n_embd])
        if "mtp.moe_router_bias" in tensors:
            slice_map["mtp.moe_router_bias"] = (layer_keep[n_moe], 4, [retained])

    # Parse experts.layout lines.
    raw_layout = src.read("experts.layout").decode("utf-8").splitlines()
    header_lines = [ln for ln in raw_layout if ln.startswith("#")]
    layout_rows: list[tuple[int, int, int, int, int]] = []
    for ln in raw_layout:
        if not ln.strip() or ln.startswith("#"):
            continue
        parts = [int(x) for x in ln.split()]
        if len(parts) != 5:
            raise SystemExit(f"prune: unsupported experts.layout line: {ln!r}")
        layout_rows.append((parts[0], parts[1], parts[2], parts[3], parts[4]))
    layout_rows.sort(key=lambda r: r[0])
    if len(layout_rows) != len(layer_keep):
        raise SystemExit(f"prune: experts.layout has {len(layout_rows)} layers, expected {len(layer_keep)}")

    # Build new experts.layout text and new meta JSON.
    new_layout_lines = list(header_lines)
    new_exp_off = 0
    for l, gu, dt, _off, blob_b in layout_rows:
        new_layout_lines.append(f"{l} {gu} {dt} {new_exp_off} {blob_b}")
        new_exp_off += blob_b * retained
    new_layout_bytes = ("\n".join(new_layout_lines) + "\n").encode("utf-8")

    # Compute new gguf tensor offsets (aligned to mf.TENSOR_ALIGN).
    ordered_tensors = sorted(tensors.items(), key=lambda item: int(item[1]["offset"]))
    new_tensors: dict = {}
    gguf_off = 0
    for name, info in ordered_tensors:
        t_new = dict(info)
        if name in slice_map:
            keep, row_b, new_shape = slice_map[name]
            t_bytes = len(keep) * row_b
            t_new["shape"] = new_shape
            t_new["bytes"] = t_bytes
        else:
            t_bytes = int(info["bytes"])
        t_new["offset"] = gguf_off
        new_tensors[name] = t_new
        gguf_off = (gguf_off + t_bytes + mf.TENSOR_ALIGN - 1) // mf.TENSOR_ALIGN * mf.TENSOR_ALIGN

    new_meta = dict(meta)
    new_kv = dict(kv)
    new_kv["mistral5.expert_count"] = retained
    new_meta["gguf_kv"] = new_kv
    new_meta["tensors"] = new_tensors
    new_meta_bytes = json.dumps(new_meta, indent=2).encode("utf-8")

    def gguf_chunks():
        with open(gguf_file, "rb") as gf:
            cur = 0
            for name, info in ordered_tensors:
                target = int(new_tensors[name]["offset"])
                if target > cur:
                    yield b"\0" * (target - cur)
                    cur = target
                gf.seek(gguf_base + int(info["offset"]))
                if name in slice_map:
                    keep, row_b, _ = slice_map[name]
                    raw = gf.read(int(info["bytes"]))
                    for e in keep:
                        yield raw[e * row_b : (e + 1) * row_b]
                    cur += len(keep) * row_b
                else:
                    left = int(info["bytes"])
                    while left > 0:
                        chunk = gf.read(min(left, mf.COPY_CHUNK))
                        if not chunk:
                            raise RuntimeError(f"unexpected EOF reading tensor {name}")
                        yield chunk
                        left -= len(chunk)
                        cur += len(chunk)
            if gguf_off > cur:
                yield b"\0" * (gguf_off - cur)

    def experts_chunks():
        with open(exp_file, "rb") as ef:
            for l, _gu, _dt, old_off, blob_b in layout_rows:
                for e in layer_keep[l]:
                    ef.seek(exp_base + old_off + e * blob_b)
                    data = ef.read(blob_b)
                    if len(data) != blob_b:
                        raise RuntimeError(f"unexpected EOF reading expert ({l}, {e})")
                    yield data

    out_path = Path(args.output)
    if out_path.parent and str(out_path.parent) != ".":
        out_path.parent.mkdir(parents=True, exist_ok=True)
    w = mf.ModelWriter(str(out_path))
    for sec in src.names():
        if sec == "meta":
            w.add_bytes("meta", new_meta_bytes)
        elif sec == "gguf":
            w.add_chunks("gguf", gguf_chunks())
        elif sec == "experts.layout":
            w.add_bytes("experts.layout", new_layout_bytes)
        elif sec == "experts":
            w.add_chunks("experts", experts_chunks())
        else:
            sfile, soff, sbytes = src.at(sec)
            def _copy(sf=sfile, so=soff, sb=sbytes):
                with open(sf, "rb") as f:
                    f.seek(so)
                    left = sb
                    while left > 0:
                        c = f.read(min(left, mf.COPY_CHUNK))
                        if not c:
                            raise RuntimeError(f"unexpected EOF copying section {sec}")
                        yield c
                        left -= len(c)
            w.add_chunks(sec, _copy())
    w.close()
    print(f"pruned {args.input} -> {args.output}: {n_expert} -> {retained} experts/layer ({len(layer_keep)} expert layers)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="RAZOR telemetry, placement profile, mask, and pack pruning tool.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("merge", help="Additively merge RAZOR stats JSON shards.")
    pm.add_argument("inputs", nargs="+", help="Input RAZOR stats JSON files.")
    pm.add_argument("-o", "--output", required=True, help="Output merged JSON path.")
    pm.set_defaults(fn=cmd_merge)

    pp = sub.add_parser("profile", help="Generate a Basalt .prof placement profile from RAZOR stats JSON.")
    pp.add_argument("stats", help="Input RAZOR stats JSON.")
    pp.add_argument("-o", "--output", required=True, help="Output .prof path.")
    pp.add_argument("--by", choices=("count", "weight"), default="count", help="Ranking metric (default: count).")
    pp.add_argument("--pad-layers", type=int, default=0, help="Pad to at least N layers (e.g. 29 for mistral5 with MTP).")
    pp.set_defaults(fn=cmd_profile)

    pk = sub.add_parser("mask", help="Generate an --expert-mask JSON from RAZOR stats JSON.")
    pk.add_argument("stats", help="Input RAZOR stats JSON.")
    pk.add_argument("-o", "--output", required=True, help="Output mask JSON path.")
    pk.add_argument("--retain", type=int, default=None, help="Number of experts to retain per layer.")
    pk.add_argument("--prune-fraction", type=float, default=None, help="Fraction of experts to prune (e.g. 0.25 or 0.5).")
    pk.add_argument("--by", choices=("razor", "count", "weight"), default="razor", help="Scoring metric (default: razor).")
    pk.set_defaults(fn=cmd_mask)

    pr = sub.add_parser("prune", help="Physically prune a Mistral 5 .basalt pack using an --expert-mask JSON.")
    pr.add_argument("input", help="Input .basalt pack.")
    pr.add_argument("--mask", required=True, help="Input --expert-mask JSON.")
    pr.add_argument("-o", "--output", required=True, help="Output pruned .basalt pack.")
    pr.set_defaults(fn=cmd_prune)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
