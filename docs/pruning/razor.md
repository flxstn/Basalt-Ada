# RAZOR Expert Profiling & Pruning in Basalt-Ada

Basalt-Ada includes a shared, training-free implementation of **RAZOR** (*RAZOR: Pruning Replaceable Experts in LLMs*, Song & Zheng, `docs/pruning/arXiv-2410.14254v1/2609.30465v4.pdf`) for collecting prefill expert telemetry, building workload-specific VRAM placement profiles (`.prof`), testing runtime expert cuts (`--expert-mask`), and physically pruning `.basalt` packs.

## Concepts: Placement vs. Pruning

A single RAZOR telemetry run records both routing heat and single-deletion damage for every `(layer, expert)` pair:

- **VRAM placement (`.prof`)** is lossless: it keeps the **most frequently routed** experts (`activation_counts` or `routing_weight_sums`) in VRAM so decode hits RAM/CPU less often.
- **Expert pruning (`--expert-mask` / `prune`)** removes the **most replaceable** experts—those with the lowest **RAZOR score** (conditional RMS of refill deletion damage).

For each prefill token \(x\) routed to top-\(k\) set \(S(x)\) with normalized unbiased weights \(w_i\) (\(\sum_{i \in S} w_i = 1\)) and rank-\((k+1)\) promoted expert \(r\) with unbiased pseudo-weight \(w_r = s_r / \sum_{j \in S} s_j\):

\[
c = \sum_{j \in S} w_j f_j, \qquad
\delta_i = \frac{\| w_i (f_i - c) - w_r (f_r - c) \|_2}{\max(1 - w_i + w_r,\, 10^{-6})}, \qquad
\text{score}_{\ell i} = \sqrt{\frac{\sum \delta_i^2}{\max(n_{\ell i}, 1)}}
\]

Any common routed output scale \(\lambda\) (`expert_weights_scale`) cancels out of within-layer rankings. Disjoint runs/shards are **additively mergeable** by summing `activation_counts`, `routing_weight_sums`, and `razor_damage_sq_sums` before taking the square root.

## Supported Models & Requirements

| Model | `--razor-stats-save` | `--expert-mask` | Physical `prune` | Expert output space |
| :--- | :---: | :---: | :---: | :--- |
| `qwen4exp` | Yes | Yes | Not yet | Hidden (`n_embd`) |
| `mistral5` (MXFP4 & IQ) | Yes | Yes | Yes | Latent (`n_latent = 768`) |

### Constraints
- **Single-GPU only** (multi-GPU split/peer/tensor modes are refused).
- **Unmasked & unskipped routing** during collection: `--razor-stats-save` cannot be combined with `--expert-mask` or `--route-tail-skip`.
- **Prefill-only scope**: RAZOR scores are accumulated during prompt prefill (`rows > kRows` chunks on `mistral5`; prefill chunks on `qwen4exp`).
- **Constant memory**: counters are fixed-size `[n_layers * n_experts]` arrays on the GPU (`uint64_t` counts + two `double` sums). For Mistral 5 (`28 x 512`), this is **344 KiB total**, regardless of how many hours or tokens the run processes.
- **Save timing & checkpoints**: stats are written atomically (`<path>.tmp` → rename) after the first prefill, every **5 minutes** when new prefill tokens have arrived, and on clean `QUIT` / process exit.

## How Much Data Is Sufficient?

Sufficiency is measured in **scored `prefill_tokens`** (check the `prefill_tokens` field in the JSON), not wall-clock hours—a batch calibration script can feed 500K tokens in minutes, while interactive chat may take days.

From Appendix D.1 of `2609.30465v4.pdf` (calibration budget & selection stability):

| `prefill_tokens` | Avg activations / expert (`mistral5`, 512 exp, top-10) | Expected stability & recommended use |
| :--- | :--- | :--- |
| **~65K** | ~1,270 | Minimum usable: ~92.8% selection agreement at 25% removal (~85.7% at 50%). Good for a quick `.prof` placement profile or early smoke test. |
| **~250K – 500K** | ~5,000 – 10,000 | Solid sweet spot for **domain-specialized** cuts (e.g., Blender, coding) and workload `.prof` profiles. |
| **~750K – 1.0M** | ~15,000 – 20,000 | Matches the paper's full RAZORCAL plateau (~96.6% agreement at 25% removal, ~93.4% at 50%; doubling beyond 1M moves agreement by <0.1%). Best for **general-purpose** 25–50% physical pruning. |

**Tips:**
- Match your calibration prompts to your target workload (or mix domains if you want a general-purpose cut).
- Use `tools/razor_tool.py merge` to combine multiple shorter runs rather than trying to collect everything in one uninterrupted session.

## Cross-Quantization Transfer

Profiles and RAZOR stats collected on one quantization of a checkpoint transfer well to other quantizations of the **same base checkpoint**, though they are not bit-for-bit identical:

- **Why they align:** Routers (`moe_router` in BF16, `moe_router_bias` in F32) are kept unquantized across packs, and expert IDs `0..n_experts-1` share the same ordering across all quantizations converted from the same base checkpoint.
- **Where small drift comes from:** Quantization error in earlier layers slightly perturbs the hidden state `x` fed into deeper routers, and quantization noise in expert weights perturbs the RAZOR refill distance \(\|f_i - f_r\|\).
  - **`.prof` placement profiles** depend only on routing heat and transfer almost losslessly across quantizations.
  - **RAZOR pruning masks** transfer reliably for conservative cuts (e.g. 10–25%) or when moving *down* in precision (e.g. `MXFP4` → `UD-IQ3_XXS`).
  - **Moving *up* in precision** (e.g. collecting on `UD-IQ3_XXS` to prune `MXFP4`) is fine for baseline exploration and early `--expert-mask` tests, but at higher pruning ratios (30–50%+) aggressive 3-bit noise can shift borderline expert rankings.
- **Recommended workflow:** Before permanently pruning a higher-precision pack (like `MXFP4`) with `tools/razor_tool.py prune`, run one **prefill-only** calibration pass on that target pack over your curated corpus. Since `--razor-stats-save` only needs prefill (no decode), re-collecting exact stats on the target quant is fast and eliminates quantization-mismatch risk.
- **Do not reuse** stats or masks across different base checkpoints, fine-tunes, or already-pruned `.basalt` packs (where expert IDs have been reindexed).

## Engine Flags

- `--razor-stats-save PATH`
  Enables prefill RAZOR refill measurement and writes the telemetry JSON to `PATH` on exit.
- `--expert-mask PATH`
  Restricts top-\(k\) routing (both prefill and decode) to the retained experts listed in `PATH`.

## End-to-End Workflow

### 1. Collect Telemetry
Run `basalt` on your calibration or target workload (e.g. Blender, coding, or mixed chat prompts) and shut it down cleanly with `QUIT` when finished:

```bash
./bin/basalt --model /path/to/Mistral-5-Nano.basalt --serve \
  --razor-stats-save runs/mistral5_run1.json
```

### 2. Merge Multiple Runs (Optional)
Combine disjoint sessions or calibration shards without losing exact pooled RMS:

```bash
python3 tools/razor_tool.py merge runs/mistral5_run1.json runs/mistral5_run2.json \
  -o runs/mistral5_merged.json
```

### 3. Build a Workload `.prof` Placement Profile (Lossless)
Generate a VRAM placement profile ranked by routing frequency (`--by count`, default) or weight (`--by weight`):

```bash
# Pad to 29 layers for Mistral 5 packs that include an MTP block (28 MoE + 1 MTP)
python3 tools/razor_tool.py profile runs/mistral5_merged.json \
  --pad-layers 29 -o data/profiles/mistral5-custom.prof
```

Use it with `--expert-profile data/profiles/mistral5-custom.prof`.

### 4. Generate and Validate an `--expert-mask`
Select the top experts per layer by RAZOR score (e.g., pruning 25% of 512 experts → 384 retained):

```bash
python3 tools/razor_tool.py mask runs/mistral5_merged.json \
  --prune-fraction 0.25 -o masks/mistral5_384.json
# Or specify an exact count: --retain 384
```

Evaluate quality before rewriting any pack:

```bash
./bin/basalt --model /path/to/Mistral-5-Nano.basalt --serve \
  --expert-mask masks/mistral5_384.json
```

### 5. Physically Prune a Mistral 5 `.basalt` Pack
Once a mask is validated, slice out the pruned experts and router rows into a smaller standalone `.basalt` pack (Appendix A.4.4 of the paper):

```bash
python3 tools/razor_tool.py prune /path/to/Mistral-5-Nano.basalt \
  --mask masks/mistral5_384.json \
  -o /path/to/Mistral-5-Nano-384.basalt
```

What `prune` updates:
- `experts` & `experts.layout`: keeps only the retained expert blobs per layer and compacts offsets.
- `gguf`: row-slices `blk.<i>.moe_router` (`BF16`) and `blk.<i>.moe_router_bias` (`F32`), plus `mtp.moe_router` / `mtp.moe_router_bias` if MTP is present (if the mask has 28 rows for the main MoE layers, MTP retains its top `retained` experts by `mtp.moe_router_bias`).
- `meta`: updates `mistral5.expert_count` and tensor shapes/offsets/sizes.
- All other sections (`tokenizer/*`, `vision/*`, dense weights) are copied byte-identically.

## File Formats

### RAZOR Telemetry JSON (`schema_version = 1`)
```json
{
  "schema_version": 1,
  "criterion": "refill",
  "aggregation": "conditional_rms",
  "scope": "prefill_only",
  "arch": "mistral5",
  "n_layers": 28,
  "n_experts": 512,
  "n_experts_used": 10,
  "prefill_tokens": 123456,
  "activation_counts": [[...]],
  "routing_weight_sums": [[...]],
  "razor_damage_sq_sums": [[...]],
  "razor_scores": [[...]]
}
```

### Expert Mask JSON (`schema_version = 1`)
```json
{
  "schema_version": 1,
  "n_layers": 28,
  "n_experts": 512,
  "retained_per_layer": 384,
  "experts": [[0, 2, 5, ...], ...]
}
```

## Implementation Map

- **Shared JSON & mask parser:** `include/basalt/core/razor_stats.hpp`, `src/core/razor_stats.cpp`
- **Shared CUDA router mask, refill pick, and split-output RAZOR accumulator:** `include/basalt/kernels/router.hpp`, `src/kernels/cuda/router.cu`
- **Mistral 5 integration:** `src/models/mistral5/{adapter.cpp,model.hpp,model.cpp,prompt.hpp,prompt.cpp,prompt_routed.cpp,prompt_iq.cpp,session_internal.hpp,session_forward.cpp}`
- **Qwen4 integration:** `src/models/qwen4exp/{prefill/kernels.cu,serve/expert_mask.cpp,serve/tier_profile.cpp}`
- **Offline CLI:** `tools/razor_tool.py`
