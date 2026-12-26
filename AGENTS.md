# AGENTS.md

This is the local `ada-extended` fork of `KurrynDev13/Basalt-Ada`, running on NVIDIA Ada Lovelace (`sm_89`, RTX 4070).
Build with `-DCMAKE_CUDA_ARCHITECTURES=89`.

The C++/CUDA engine is in `src/` and `include/`, with each model under `src/models/<model>`.
The Python server is in `serve/`, and converters are in `tools/convert/`.

## Scope of CONTRIBUTING.md

`CONTRIBUTING.md` is upstream's guide for authoring new kernels, changing model code, or opening PRs against
`KurrynDev13/Basalt-Ada`. **Do not follow `CONTRIBUTING.md`** when merging/installing upstream releases, doing
local fork maintenance, or running the router. Upstream releases are already validated by the maintainer.

## Rules

- **Upstream release updates.** Follow `~/.codex/skills/basalt-merge/SKILL.md` and run its pinned
  `scripts/validate.py`. Do not configure `-DBUILD_TESTING=ON`, do not run `ctest`, do not run upstream
  `serve/tests`, do not run ABBA/KLD/parity/microbench pipelines, and do not invent ad-hoc validation scripts.
- **Preserve the fork's extensions.** Keep `--expert-mask`, `--expert-stats-save`, `--razor-stats-save`,
  `GEN 1 readout=`, the dense Qwen3.5 GGUF converter path, and this `AGENTS.md` when merging upstream.
- **Keep `main` mirroring upstream.** Local `main` tracks `upstream/main`; fork work lives on `ada-extended`.
- **Never push or publish** (GitHub, HF, any remote) without the user's explicit approval.
- **Do not restart the live router** unless explicitly asked.
- **No amends, no force-pushes.** Always make new commits.
- **Read before answering.** Check the code before stating facts about Basalt.
- **Don't write tools nobody asked for.**
