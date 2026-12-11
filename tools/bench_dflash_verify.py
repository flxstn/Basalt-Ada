"""Measure the DFlash conversation fixture in four fresh Basalt serve processes per pass.

The default prints the exact experiment plan without starting a process. With --run,
the engine protocol, draft log, stderr, per-run JSON and token IDs are kept in --out.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/bench/conv.ids"
CONTEXT = 4608
WIDTH = 16
CELLS = {
    "sampled-adaptive": (0.6, False),
    "sampled-fixed": (0.6, True),
    "greedy-adaptive": (0, False),
    "greedy-fixed": (0, True),
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def plan(args):
    fixture = FIXTURE.read_bytes()
    ids = [int(token) for token in fixture.decode().strip().split(",")]
    engine = [
        str(args.engine.resolve()), "--serve", "--model", str(args.model.resolve()),
        "--gpu", "0", "--spec", str(WIDTH), "--max-context", str(CONTEXT),
        "--kv", "fp16", "--suffix-draft", "0",
    ]
    order = list(CELLS)
    runs = []
    for pass_no, cells in enumerate((order, reversed(order)), start=1):
        for cell in cells:
            temperature, fixed = CELLS[cell]
            directory = args.out.resolve() / f"{pass_no}-{cell}"
            request = f"GEN 1200 temperature={temperature} top_p=0.95 top_k=20 seed={args.seed} verify_full={int(fixed)}"
            runs.append({
                "cell": cell, "pass": pass_no, "verify_full": fixed, "temperature": temperature,
                "directory": str(directory), "engine": engine + ["--draft-log", str(directory / "draft.log")],
                "request": request + " " + ",".join(map(str, ids)),
            })
    return {
        "fixture": str(FIXTURE), "fixture_sha256": hashlib.sha256(fixture).hexdigest(),
        "prompt_token_ids": ids, "thinking": False, "max_new": 1200,
        "max_context": CONTEXT, "spec": WIDTH, "seed": args.seed, "gpu_uuid": args.gpu_uuid,
        "timing": {
            "draft_ms": "draft_begin through draft_end, including work overlapped by the serving loop",
            "verify_ms": "target verification phase from the W log",
            "total_window_ms": "engine decode duration divided by verification windows",
        },
        "runs": runs,
    }


def run_engine(run, gpu_uuid, timeout):
    directory = Path(run["directory"])
    directory.mkdir()
    with (directory / "engine.stderr").open("w", encoding="utf-8") as stderr:
        with subprocess.Popen(
            run["engine"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True,
        ) as process:
            lines = Queue()

            def read_stdout():
                try:
                    with (directory / "engine.stdout").open("w", encoding="utf-8") as output:
                        for line in process.stdout:
                            output.write(line)
                            output.flush()
                            lines.put(line.rstrip("\r\n"))
                finally:
                    lines.put(None)

            reader = Thread(target=read_stdout, daemon=True)
            reader.start()
            deadline = monotonic() + timeout

            def receive():
                try:
                    line = lines.get(timeout=max(0.0, deadline - monotonic()))
                except Empty as exc:
                    raise RuntimeError(f"engine deadline exceeded in {directory}") from exc
                if line is None or line.startswith("ERR"):
                    raise RuntimeError(f"{line or 'engine closed stdout'} in {directory}")
                return line

            try:
                line = receive()
                while not line.startswith("READY "):
                    line = receive()
                if line.split()[1] != str(CONTEXT):
                    raise RuntimeError(f"unexpected engine context in {directory}: {line}")
                process.stdin.write(run["request"] + "\n")
                process.stdin.flush()
                line = receive()
                while not line.startswith("DONE "):
                    line = receive()
                process.stdin.write("QUIT\n")
                process.stdin.flush()
                if process.wait(timeout=15):
                    raise RuntimeError(f"engine exited with {process.returncode} in {directory}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                reader.join()


def results(run, prompt_length):
    directory = Path(run["directory"])
    stdout = (directory / "engine.stdout").read_text(encoding="utf-8").splitlines()
    done, = (line.split() for line in stdout if line.startswith("DONE "))
    tokens = [int(line.split()[1]) for line in stdout if line.startswith("T ")]
    emitted, prompt = map(int, done[1:3])
    accepted, submitted, reused = map(int, done[6:9])
    windows = int(done[16])
    if len(tokens) != emitted or prompt != prompt_length or reused or done[5] not in ("stop", "length"):
        raise ValueError(f"{directory}: unexpected DONE counters: {' '.join(done)}")

    headers, verify, drafts = [], [], []
    for line in (directory / "draft.log").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if line.startswith("R "):
            headers.append(dict(field.split("=", 1) for field in fields[1:]))
        elif line.startswith("W "):
            width, kept, suffix = map(int, fields[1:4])
            before_ms, verify_ms, after_ms = map(float, fields[4:7])
            verify.append({
                "width": width, "accepted": kept, "suffix": suffix,
                "before_ms": before_ms, "verify_ms": verify_ms, "after_ms": after_ms,
                "draft_confidences": [float(x) for x in fields[7:]],
            })
        elif line.startswith("DRAFT_MS "):
            drafts.append({"proposed": int(fields[1]), "draft_ms": float(fields[2])})

    header, = headers
    if (header["S"] != str(WIDTH) or int(header["verify_full"]) != run["verify_full"] or
            float(header["temp"]) != run["temperature"]):
        raise ValueError(f"{directory}: unexpected experiment settings: {header}")
    if (not verify or verify[0]["width"] != 1 or len(verify) != windows or len(drafts) != windows - 1 or
            sum(row["accepted"] for row in verify) != accepted or
            sum(row["width"] - 1 for row in verify) != submitted or any(row["suffix"] for row in verify)):
        raise ValueError(f"{directory}: draft log counters disagree with DONE")
    for row, draft in zip(verify[1:], drafts):
        width = row["width"]
        proposed = draft["proposed"]
        if not (proposed == WIDTH - 1 and len(row["draft_confidences"]) == proposed and
                0 <= row["accepted"] < width <= proposed + 1):
            raise ValueError(f"{directory}: invalid DFlash proposal or verification count")
        if run["verify_full"] and width != WIDTH:
            raise ValueError(f"{directory}: fixed verification used {width} rows after the initial anchor")

    decode_ms = float(done[4])
    proposed = sum(draft["proposed"] for draft in drafts)
    rejected_first = sum(row["accepted"] < row["width"] - 1 for row in verify)
    return {
        "cell": run["cell"], "pass": run["pass"], "done": " ".join(done),
        "emitted": emitted, "windows": windows, "proposed": proposed, "submitted": submitted, "accepted": accepted,
        "pruned_before_verification": proposed - submitted, "first_mismatches": rejected_first,
        "submitted_after_mismatch": submitted - accepted - rejected_first,
        "width_histogram": dict(sorted(Counter(row["width"] for row in verify).items())),
        "accepted_prefix_histogram": dict(sorted(Counter(row["accepted"] for row in verify).items())),
        "prompt_ms": float(done[3]), "decode_ms": decode_ms, "tok_s": 1000 * emitted / decode_ms,
        "emitted_per_window": emitted / windows, "credited_per_window": (accepted + windows) / windows,
        "acceptance_rate": accepted / submitted if submitted else None,
        "mean_draft_ms": sum(draft["draft_ms"] for draft in drafts) / len(drafts) if drafts else None,
        "mean_verify_ms": sum(row["verify_ms"] for row in verify) / windows,
        "mean_total_window_ms": decode_ms / windows,
        "token_ids": tokens, "draft_calls": drafts, "verification_windows": verify,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen3.5-9B-Q4_K_M-DFlash.basalt")
    parser.add_argument("--engine", type=Path, default=ROOT / "bin/basalt")
    parser.add_argument("--out", type=Path, default=ROOT / "logs/dflash-verify-2x2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=180, help="engine deadline per run, including load, in seconds")
    parser.add_argument("--gpu-uuid", help="physical GPU UUID to expose as device 0")
    parser.add_argument("--run", action="store_true", help="execute on the GPU. Omit to print the plan only")
    args = parser.parse_args()
    if args.seed < 1 or args.timeout < 1:
        parser.error("--seed and --timeout must be positive")
    experiment = plan(args)
    if not args.run:
        print(json.dumps(experiment, indent=2))
        return 0
    if not args.gpu_uuid or not args.gpu_uuid.startswith("GPU-"):
        parser.error("--run requires --gpu-uuid GPU-…")
    if not args.engine.is_file() or not args.model.is_file():
        parser.error("--engine and --model must point to existing files")
    args.out.mkdir(parents=True)
    write_json(args.out / "plan.json", experiment)
    outputs = {}
    for run in experiment["runs"]:
        print(f"Pass {run['pass']} {run['cell']}", flush=True)
        run_engine(run, args.gpu_uuid, args.timeout)
        result = results(run, len(experiment["prompt_token_ids"]))
        write_json(Path(run["directory"]) / "result.json", result)
        outputs[(run["pass"], run["cell"])] = result
    matches = {
        f"{pass_no}-{mode}": outputs[(pass_no, f"{mode}-adaptive")]["token_ids"] ==
        outputs[(pass_no, f"{mode}-fixed")]["token_ids"]
        for pass_no in (1, 2) for mode in ("sampled", "greedy")
    }
    summary_fields = ("cell", "pass", "tok_s", "windows", "proposed", "submitted", "accepted",
                      "emitted_per_window", "mean_draft_ms", "mean_verify_ms", "mean_total_window_ms")
    write_json(args.out / "summary.json", {
        "adaptive_fixed_token_ids_match": matches,
        "runs": [
            {**{field: outputs[(run["pass"], run["cell"])][field] for field in summary_fields},
             "result": str(Path(run["directory"]) / "result.json")}
            for run in experiment["runs"]
        ],
    })
    print(json.dumps(matches, indent=2))
    return 0 if all(matches.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
