"""Check a dense Qwen3.5 text pack (built from a GGUF) against that GGUF.

Basalt-Ada's converter adds a dense Qwen3.5 path: a text GGUF (with an optional DFlash 2 drafter) becomes a pack
whose tensors live in its `gguf` section.  Upstream's verify_pack.py reads the packs built from checkpoints, so this
module checks ours: the sections, the normalized GGUF metadata, every tensor's bytes against the source (the MTP
norms folded as the converter folded them) and the DFlash 2 drafter's tensors.  It is called from verify_pack.verify().
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile  # noqa: E402

from verify_pack import CMP_CHUNK, EXPERT, ROLES, _Reader, _bytes_equal, _bytes_equal_2d, parse_index, parse_layout, sha  # noqa: E402


def verify_qwen35_text(pack: str, first_gguf, workers: int = 16, drafter_dir=None) -> bool:
    t0 = time.time()
    w = max(1, int(workers))
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    if isinstance(first_gguf, (str, Path)):
        paths = S.expand_shards(Path(first_gguf))
    else:
        ggufs = [Path(p) for p in first_gguf]
        paths = S.expand_shards(ggufs[0]) if len(ggufs) == 1 else ggufs
    # The arch read from the first shard's own metadata ahead of the SourceModel: the own-section row geometry below
    # sizes its tensors, so this cannot wait for src.
    source_arch = S.GGUFFile(paths[0]).metadata.get("general.architecture")
    if source_arch != "qwen35":
        raise S.ConvertError(f"this verifier reads a dense qwen35 GGUF; the source is {source_arch}")
    text_qwen35 = True
    arch = A.Arch()
    # A pack built with --sections-from may carry an own-section tensor whose source shard stops after its header;
    # that absence is described, and those tensors' bytes are reported rather than compared. Only the sections the
    # build recorded as copied may be short: without that record (a build that did not use --sections-from) a short
    # own section is truncation.
    copied = frozenset(meta.get("sections_from", {}).get("copied", ()))
    own = frozenset(name for name, section in arch.own_sections.items() if section in copied)
    src = S.SourceModel(paths, own, size_of=lambda name, t: arch.own_section_bytes(name, t))
    drafter = None
    if drafter_dir and not text_qwen35:
        raise S.ConvertError("--verify --drafter requires a dense qwen35 GGUF")
    if text_qwen35:
        from convert import json_safe
        from gguf_qwen35 import MTP_OFFSET_NORMS, fold_mtp_norm, text_source

        keep_mtp = any(n.startswith("mtp.") for n in meta["tensors"])
        source_kv = text_source(src, keep_mtp)
        if meta.get("gguf_kv", {}).get("qwen35.dflash.block_count"):
            if not drafter_dir:
                raise S.ConvertError("verifying a DFlash 2 pack requires --drafter DIR")
            from checkpoint_qwen35 import Drafter

            drafter = Drafter(drafter_dir, target_kv=source_kv)
            source_kv.update(drafter.kv())
        elif drafter_dir:
            raise S.ConvertError("the pack has no DFlash 2 drafter")
        sections = {"meta", "gguf", "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                    "tokenizer/tokenizer.json"}
        if source_kv.get("tokenizer.chat_template"):
            sections.add("tokenizer/chat_template.jinja")
        if set(m.names()) != sections:
            bad(f"qwen35 text pack sections: missing {sorted(sections - set(m.names()))}, "
                f"unexpected {sorted(set(m.names()) - sections)}")
            return False
        kv = meta.get("gguf_kv", {})
        if meta.get("arch") != source_arch or kv.get("general.name") != meta.get("name") or \
                {k: v for k, v in kv.items() if k != "general.name"} != \
                {k: json_safe(v) for k, v in source_kv.items() if k != "general.name"}:
            bad("qwen35 text metadata differs from the normalized GGUF metadata")
    else:
        # The pack names tensors as the converter saw them, after the arch split any the GGUF writes fused.
        arch.split_source(src, {k: v for g in src.files for k, v in g.metadata.items()})
    conv = meta.get("conversions") or {}
    compat_bf16 = bool(conv.get("compat_bf16", False))
    converted = {r["name"]: r for r in conv.get("tensors", []) if isinstance(r, dict) and "name" in r}
    file_maps = {q: np.asarray(np.memmap(q, dtype=np.uint8, mode="r")) for q in m.parts}
    print(f"{pack}: {len(m.names())} sections in {len(m.parts)} file(s), {m.total_bytes} bytes; source {len(paths)} GGUFs, {len(src.where)} tensors")

    # sections: alignment and checksums
    print("sections:")
    with ThreadPoolExecutor(max(1, min(len(m.names()), w))) as ex:
        sums = dict(zip(m.names(), ex.map(lambda n: m.verify(n, CMP_CHUNK), m.names())))
    for name in m.names():
        off, size = m.section(name)
        ok = sums[name] and off % SECTION_ALIGN == 0
        print(f"  {name:<24} {off:>16} {size:>16}  {'sha256 ok' if sums[name] else 'sha256 MISMATCH'}")
        if not ok:
            bad(f"section {name}: " + ("checksum differs" if not sums[name] else "not 2 MiB aligned"))

    section_views = {n: file_maps[q][off:off + size] for n in m.sections for q, off, size in [m.at(n)]}

    def section_view(name):
        return section_views[name]

    # where each source tensor is: name -> (kind, args)
    # (the `gguf` section holds every tensor outside the experts and the own sections, so a float tensor is there and
    # in the dense pool; any other second place is an error)
    where: dict[str, list] = {}

    def place(name, loc):
        if name not in src.where:
            bad(f"{loc[0]} holds {name}, which the source does not have")
            return
        have = where.setdefault(name, [])
        if have and {have[0][0], loc[0]} not in ({"dense", "gguf"}, {"mtp/dense", "gguf"}):
            bad(f"{name} is stored twice ({have[0][0]} and {loc[0]})")
        else:
            have.append(loc)

    for pre in ("", "mtp/"):
        if pre + "experts.layout" in m.sections:
            layers, n_exp, total = parse_layout(m.read(pre + "experts.layout"))
            if total != m.section(pre + "experts")[1]:
                bad(f"{pre}experts.layout totals {total} bytes, the section is {m.section(pre + 'experts')[1]}")
            for l, (gt, ut, dt, off, blob) in layers.items():
                names = [f"blk.{l}.ffn_{r}_exps.weight" for r in ROLES]
                if any(n not in src.where for n in names):
                    bad(f"{pre}experts layer {l}: the source lacks {names}")
                    continue
                ts = [src.where[n][1] for n in names]
                per = [t.expected_bytes() // n_exp for t in ts]
                if sum(per) != blob or (ts[0].type_id, ts[1].type_id, ts[2].type_id) != (gt, ut, dt) \
                        or off < 0 or off + blob * n_exp > total:
                    bad(f"{pre}experts layer {l}: layout {gt}/{ut}/{dt}/{blob} does not match the source tensors")
                role_off = [0, per[0], per[0] + per[1]]
                for n, ro, p in zip(names, role_off, per):
                    place(n, (pre + "experts", off, blob, n_exp, ro, p))
            n_in = sum(1 for n in src.where if EXPERT.match(n) and int(EXPERT.match(n).group(1)) in
                       {l for l in layers})
            if n_in != 3 * len(layers):
                bad(f"{pre}experts: {len(layers)} layers listed, {n_in} source expert tensors of those layers")
    for pre in ("", "mtp/"):
        if pre + "dense.index" in m.sections:
            raw_idx = m.read(pre + "dense.index")
            if pre == "mtp/" and not raw_idx.startswith(b"# dense index "):
                # 6-column external MTP drafter index (`short kind rows cols off len`), not sourced from --gguf
                sec_size = m.section("mtp/dense")[1] if "mtp/dense" in m.sections else -1
                for line in raw_idx.decode("utf-8").splitlines():
                    if not line.strip() or line.startswith("#"):
                        continue
                    r = line.split()
                    if len(r) != 6:
                        bad(f"mtp/dense.index: malformed row {line!r}")
                        continue
                    off, ln = int(r[4]), int(r[5])
                    if off < 0 or ln < 0 or off + ln > sec_size:
                        bad(f"mtp/dense.index: {r[0]} ({off}+{ln}) lies outside mtp/dense ({sec_size} bytes)")
                continue
            for name, r in parse_index(raw_idx).items():
                if r[2] == "0" and r[4] == "0":
                    continue           # served from `gguf`; meta.tensors places it
                place(name, (pre + "dense", int(r[3]), int(r[4]), r[2]))
    for name, e in meta["tensors"].items():
        if text_qwen35 and (e.get("section", "gguf") != "gguf" or e["offset"] < 0 or e["bytes"] <= 0 or
                            e["offset"] + e["bytes"] > m.section("gguf")[1]):
            bad(f"{name}: tensor range is outside the gguf section")
            continue
        if drafter and name in drafter.tensors:
            continue
        place(name, (e.get("section", "gguf"), e["offset"], e["bytes"], e))
    missing = [n for n in src.where if n not in where]
    if missing:
        bad(f"{len(missing)} source tensors are nowhere in the pack: {missing[:6]}")

    # type, shape, size against the source
    kind = {v: k for k, v in S.KIND.items()}
    kind["3"] = "F32"                  # stored as F32 in dense; the loader narrows to F16
    for name, loc in ((n, l) for n, ls in where.items() for l in ls):
        g, t, p = src.where[name]
        nb = arch.own_section_bytes(name, t)
        if loc[0] in ("dense", "mtp/dense"):
            _, off, ln, k = loc
            if name in converted:
                rec = converted[name]
                dst = rec.get("dst_type")
                exp_k = "3" if (dst == "F16" and t.type_name == "F32") else S.KIND.get(dst)
                elem_bytes = {"F32": 4, "F16": 2, "BF16": 2}.get(kind.get(exp_k, ""))
                if rec.get("src_type") not in (None, t.type_name) or k != exp_k \
                        or elem_bytes is None or ln != t.elements * elem_bytes:
                    bad(f"{name}: converted dense entry kind {k} of {ln} bytes disagrees with {rec}")
            elif ln != nb or kind.get(k) != t.type_name:
                bad(f"{name}: the dense index has kind {k} of {ln} bytes, the source {t.type_name} of {nb}")
        elif loc[0] in ("experts", "mtp/experts"):
            pass
        else:
            e = loc[3]
            if loc[0] == "gguf" and name in converted and converted[name].get("dst_type") == "Q8_0":
                q8_nb = (t.elements // 32) * 34
                if e["type"] != "Q8_0" or e["type_id"] != 8 or [int(x) for x in e["shape"]] != [int(x) for x in t.shape] or e["bytes"] != q8_nb:
                    bad(f"{name}: meta.tensors says {e['type']} {e['shape']} {e['bytes']} bytes, expected Q8_0 {list(t.shape)} {q8_nb}")
            elif (e["bytes"] != nb or e["type_id"] != t.type_id or [int(x) for x in e["shape"]] != [int(x) for x in t.shape]
                    or (text_qwen35 and e["type"] != t.type_name)):
                bad(f"{name}: meta.tensors says {e['type']} {e['shape']} {e['bytes']} bytes, the source {t.type_name} {list(t.shape)} {nb}")
            if loc[0] == "gguf" and loc[1] % TENSOR_ALIGN:
                bad(f"{name}: offset {loc[1]} in gguf is not 4096 aligned")

    # bytes: one task per tensor
    def pack_bytes_equal(raw: np.ndarray, loc) -> bool:
        sec = section_view(loc[0])
        if loc[0] in ("experts", "mtp/experts"):
            _, off, blob, n_exp, ro, per = loc
            if off < 0 or blob < 0 or n_exp < 0 or ro < 0 or per < 0 or raw.size != n_exp * per:
                return False
            if n_exp == 0 or per == 0:
                return True
            raw_2d = raw.reshape(n_exp, per)
            if ro + per <= blob and off + n_exp * blob <= sec.size:
                pack_2d = sec[off:off + n_exp * blob].reshape(n_exp, blob)[:, ro:ro + per]
                return _bytes_equal_2d(raw_2d, pack_2d)
            for e in range(n_exp):
                a = off + e * blob + ro
                if a + per > sec.size or not _bytes_equal(raw_2d[e], sec[a:a + per]):
                    return False
            return True
        off, n = loc[1], loc[2]
        if off < 0 or n < 0 or raw.size != n or off + n > sec.size:
            return False
        return _bytes_equal(raw, sec[off:off + n])

    # The source bytes come from upstream's reader (one file handle per thread, no mapping kept), as the
    # verify_pack.py read path does: SourceModel's own handles are shared between the workers.
    reader = _Reader()

    def one(name):
        if name in src.short:    # the shard stops after its header: the section was copied from --sections-from
            return name, None
        shard, at, n = src.abs_range(name)   # size_of's row geometry applies, so an own-section tensor reads whole rows
        raw = reader.read(shard, at, n)
        if raw.size != n:
            raise S.ConvertError(f"{shard}: {name} holds {raw.size} of {n} bytes")
        if text_qwen35 and name in MTP_OFFSET_NORMS:
            raw = fold_mtp_norm(raw)
        raw = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray)) \
            else np.asarray(raw, dtype=np.uint8).reshape(-1)
        t = src.where[name][1]
        conv_res = None
        raw_sha = None
        for loc in where[name]:
            if loc[0] in ("dense", "mtp/dense") and name in converted:
                if conv_res is None:
                    got = S.convert_tensor(name, t.type_name, raw, compat_bf16, arch)
                    if isinstance(got, str):
                        return name, False
                    conv_res = (got[0], len(got[1]), np.frombuffer(got[1], dtype=np.uint8))
                exp_k, exp_len, exp_bytes = conv_res
                if loc[3] != exp_k or loc[2] != exp_len or not pack_bytes_equal(exp_bytes, loc):
                    return name, False
                src_sha = converted[name].get("source_sha256")
                if src_sha is not None:
                    if raw_sha is None:
                        raw_sha = sha(raw)
                    if src_sha != raw_sha:
                        return name, False
            elif loc[0] == "gguf" and name in converted and converted[name].get("dst_type") == "Q8_0":
                q8_bytes, rec = S.q8_0_tensor(raw, t.type_name)
                src_sha = converted[name].get("source_sha256")
                if not pack_bytes_equal(np.frombuffer(q8_bytes, dtype=np.uint8), loc) or (
                        src_sha is not None and src_sha != rec["source_sha256"]):
                    return name, False
            elif not pack_bytes_equal(raw, loc):
                return name, False
        return name, True

    todo = [n for n in where if n in src.where]
    done = 0
    mism, skipped = [], []
    with ThreadPoolExecutor(w) as ex:
        for name, ok in ex.map(one, todo):
            done += 1
            if ok is None:
                skipped.append(name)
                print(f"  {name}: copied from --sections-from; bytes not compared", flush=True)
            elif not ok:
                mism.append(name)
                bad(f"{name}: bytes differ from the source")
            if done % 200 == 0:
                print(f"  {done}/{len(todo)} tensors checked", flush=True)
    reader.close()
    print(f"tensors: {len(todo)} checked, {len(mism)} differ, {len(skipped)} copied from --sections-from")
    if drafter:
        from multiprocessing import Pool

        with Pool(w) as pool:
            checked = 0
            for name, t in drafter.tensors.items():
                e = meta["tensors"].get(name, {})
                size = t.expected_bytes()
                off = e.get("offset", -1)
                if (e.get("type") != t.type_name or e.get("type_id") != t.type_id or e.get("shape") != t.ne or
                        e.get("bytes") != size or e.get("section", "gguf") != "gguf" or off < 0 or
                        off % TENSOR_ALIGN or off + size > m.section("gguf")[1]):
                    bad(f"{name}: missing or invalid drafter tensor")
                    continue
                digest = hashlib.sha256()
                parts = drafter.chunks(name, pool) if t.type_name == "Q8_0" else (drafter.float_bytes(name),)
                for part in parts:
                    digest.update(part)
                if digest.hexdigest() != sha(section_view("gguf")[off:off + size]):
                    bad(f"{name}: bytes differ from the converted drafter source")
                else:
                    checked += 1
        print(f"DFlash 2: {checked}/{len(drafter.tensors)} tensors match the converted checkpoint")

    # summary by role
    role = defaultdict(lambda: [0, 0])
    for name, locs in where.items():
        t = src.where[name][1]
        for loc in locs:
            key = loc[0] + (" (bf16/f32 pool)" if loc[0].endswith("dense") else "")
            if loc[0] == "gguf":
                key = "gguf (" + loc[3]["type"] + ")"
                role[key][0] += 1
                role[key][1] += loc[3]["bytes"]
            else:
                role[key][0] += 1
                role[key][1] += arch.own_section_bytes(name, t)
    print("by section:")
    for k, (n, b) in sorted(role.items()):
        print(f"  {k:<28} {n:>5} tensors {b / (1 << 30):>10.3f} GiB")
    print(f"  source: {len(src.where)} tensors, "
          f"{sum(arch.own_section_bytes(name, t) for name, (_, t, _) in src.where.items()) / (1 << 30):.3f} GiB;"
          f" located {len(where)}" + ("" if text_qwen35 else " (float tensors are in the dense pool and in gguf)"))

    # what the engine reads from the metadata and the tokenizer
    kv = meta.get("gguf_kv", {})
    toks = kv.get("tokenizer.ggml.tokens") or []
    if len(toks) != int(kv.get("hy_v4_flash.vocab_size", len(toks))):
        bad(f"vocabulary of {len(toks)} tokens, vocab_size {kv.get('hy_v4_flash.vocab_size')}")
    required = ["tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json", "meta"]
    if not text_qwen35 or kv.get("tokenizer.chat_template"):
        required.append("tokenizer/chat_template.jinja")
    for f in required:
        if f not in m.sections:
            bad(f"no {f} section")
    if "tokenizer/vocab.json" in m.sections:
        vocab = json.loads(m.read("tokenizer/vocab.json"))
        if len(vocab) != len(toks):
            bad(f"tokenizer/vocab.json has {len(vocab)} entries, the GGUF {len(toks)}")
    if "tokenizer/chat_template.jinja" in m.sections and \
            m.read("tokenizer/chat_template.jinja").decode("utf-8") != kv.get("tokenizer.chat_template"):
        bad("tokenizer/chat_template.jinja differs from the GGUF's template")
    if text_qwen35:
        if meta.get("license", {}).get("name") != (source_kv.get("general.license") or None):
            bad("meta.license differs from the source GGUF")
    elif not meta.get("license", {}).get("text"):
        bad("meta.license has no text")
    eng = meta.get("engram")
    if eng and eng["bytes"] != m.section(eng["section"])[1]:
        bad(f"meta.engram says {eng['bytes']} bytes, section {eng['section']} is {m.section(eng['section'])[1]}")

    print(f"verify: {'OK' if not problems else str(len(problems)) + ' problems'} in {time.time() - t0:.0f} s")
    return not problems
