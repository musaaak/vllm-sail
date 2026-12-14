# Adding a Light Perf model

Light Perf measures the target model's forward latency on a fixed synthetic
batch. Use it to detect changes in model execution and communication. It
does not measure queueing, HTTP streaming or end-to-end generation.

Start with the [DeepSeek-V4.1-Flash recipe](recipes/deepseek-ai/DeepSeek-V4.1-Flash.yaml),
its [policy](policy/models/deepseek-v4.1-flash.yaml) and the
[generated commands](README.md#lightweight-performance-presets-light_perf).
The recipe owns the engine configuration and the exact shapes. The policy
selects an ordered list of flat presets in `tiers.light_perf.presets`.
Scheduled runs discover eligible M890 policies when Recipe CI is enabled.
Each preset gets one job, one `torchrun` and one baseline. At most two jobs
run concurrently. A failure in one job leaves the others eligible to run.

## Design the cases

Use `--case NAME=SHAPE` with comma-separated requests. In `[N*]Q[@K][c][:D]`,
`N` is the number of requests on one DP rank, `Q` the query length for this
step, `K` the total KV length **after** the step and `D` the draft count.
Omitting `K` gives a fresh prompt. History is `K - Q`. A 32K history means
32,768 tokens, so one decode token gives `1@32769`.

| Scenario | Example from TP8 | What changes in this step |
| --- | --- | --- |
| `prefill_only` | `4096` | Process a fresh prompt without history. |
| `decode_only` | `8*1@32769` | Eight requests each decode one token after 32K history. |
| `mixed` | `2048,8*1@32769` | Add one fresh 2,048-token prompt to those eight decodes in the same forward pass. The name counts decodes only. |
| `cached` | `1024@33792` | Process a suffix after a synthetic prefix hit. Bounded sliding-window attention (SWA) replays the last window when enabled. |
| `chunked` | `1024@33792c` | Continue an existing prompt with the same suffix and history. The earlier chunks already computed the SWA state. |
| `verify` | `8*6@32774:5` | Run target verification of five draft tokens plus one query token per request. |

For this MXFP4 reference the two topologies share eight M890 devices.
For TP8 the ranks work on the same requests. For DP8+EP (`DEP`), multiply
the per-rank count by eight when naming a case. For example,
`decode_bs128_ctx32k=16*1@32769` means 128 requests across the node.

| Workload | TP8 | DP8+EP |
| --- | --- | --- |
| Fresh prefill | One request of 4K, 16K, 64K or 100K | 1 × 1,024, 2 × 512 or 4 × 256 per rank, always 8,192 tokens per node |
| Decode, mixed decodes and verify | BS 1, 8, 32 | BS 1, 4, 16 per rank, or 8, 32, 128 per node |
| Extra prompt in mixed | 2,048 tokens | 512 tokens per rank |
| Cached and chunked | One 1,024-token suffix | One 512-token suffix per rank |

## Configure and check the recipe

1. Choose supported scenarios for the model. Use `TP_` for pure tensor
   parallelism and `DEP_` for one device per DP rank with expert parallelism
   and `deepep_low_latency`. Remove any inherited TP setting for DEP.
   Check the model's own tokenizer, quantization, expert backend and speculative
   mode. V4.1 uses DSpark only in verify. Disable chat and reasoning parsers.
2. Set `--max-model-len` for the longest total KV length and model-specific
   headroom. V4.1 starts at 132,224 for presets with 128K history.
   Set `--max-num-seqs` for the maximum concurrent requests per rank,
   including the fresh prompt in mixed. Size `--max-num-batched-tokens`
   for scheduled queries plus replay. DEP starts at 256 for decode/verify and
   1,024 otherwise. Historical KV does not add to this step's query budget.
3. Keep dummy weights, Zipf routing, seed zero, zero KV jitter, 20 iterations
   and five samples. Use `--exclude-sampler`, add `--exclude-drafter` for
   verify and write `--output-json forward.json`. For another model with
   bounded replay, teach the runner's checkpoint check to return its replay
   window and test the reported scheduled token count.
4. Register the presets in one policy. Keep serving tiers and accuracy
   goldens unchanged. Preview commands, regenerate the matrix and inspect
   the diff before requesting hardware time.

```bash
python3 scripts/ci/ppu_recipe.py validate --all
python3 scripts/ci/ppu_recipe.py resolve \
  --recipe tests/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash.yaml \
  --policy tests/ppu/policy/models/deepseek-v4.1-flash.yaml \
  --tier light_perf --preset DEP_mixed
python3 scripts/ci/ppu_e2e_select.py --recipes deepseek-v4.1-flash light_perf
python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/README.md
python3 scripts/ci/ppu_recipe.py render-matrix --check
python3 scripts/ci/ppu_recipe.py diff --base-ref origin/main
```

## Measure capacity and promote baselines

Manually dispatch **PPU accuracy nightly** on the same-repository development
branch. Select `models=light_perf:deepseek-v4.1-flash`, leave `target_ref`
blank, keep `skip_wheel_build=false` and set `capture_baseline=true`.
The workflow uses that commit's wheels. There is only one case list.

Forward writes its JSON after all cases finish. Capture therefore groups
fresh and shorter cases by preset and isolates each case with at least
128K history. The initial V4.1 plan has 29 base cases in 12 jobs followed
by 22 individual candidates, ordered by increasing per-rank batch size.
Review low concurrency and cached/chunked first, then medium and high
concurrency. These are candidate counts until device validation completes.

1. Check that each successful job reports `captured`. In private retention,
   open `<run>-<attempt>/light_perf/<job-key>/`. Match the SHA in `index.json`,
   command, image, checkpoint and devices. Compare `measurement.json` with
   the raw `forward.json`. Each case needs the requested shape, eight finite
   rank results, `target_only`, 100 rank-max timing samples and CV ≤ 0.15.
   Use the exact case `median_us`. The samples in JSON are rounded.
2. Diagnose failures in `forward.log` and `launcher.log`. A device OOM or
   an explicit “needs … KV blocks, but only … exist” error can justify
   dropping that individual 128K case during qualification. Record its
   preset, case, run link and evidence in the PR. Keep smaller passing
   batches. If no long cases survive in a preset, reduce its model length
   and repeat the measurement. Investigate 32K failures, timeouts, bad
   outputs, unstable timings, kernel and communication failures separately.
3. Combine the reviewed medians for exactly the retained cases **within
   each preset**. Use schema version 1 and a `metrics` mapping keyed by case
   name, with one `median_us` field per entry. Follow the
   [TP prefill baseline](../e2e/perf/baselines/890p/deepseek-v4.1-flash-tp-prefill-only-light-perf.json).
   Convert the preset to lowercase with hyphens and use
   `tests/e2e/perf/baselines/890p/<policy>-<preset>-light-perf.json`.
   Stage reviewed files explicitly with `git add -f`. Keep private traces
   and paths out of the repository.
4. Dispatch the same policy with capture disabled. Each complete preset
   must pass in one invocation before promotion. A missing baseline, a
   case mismatch, OOM, timeout, CV over 15% or median more than 5% above
   baseline fails the gate. Ordinary Nightly never drops cases automatically.
