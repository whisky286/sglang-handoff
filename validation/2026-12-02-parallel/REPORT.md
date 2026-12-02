# Parallel capacity recovery — NPU validation 2026-12-02

## Verdict

- **Recovery (4→3→4) itself: SUCCESS.** `recover.json` `success=true`, `recovered_ranks=[1]`, `membership_epoch=2`, all four ranks healthy, recovered rank actually generated.
- **"Preparation overlaps with serving" evidence: INCONCLUSIVE.** The driver reported `STOP: 重叠或跨切换请求证据不足`, `overlap_pass=false`. This is **not** a recovery failure; it is caused by admission probes being starved in the scheduler queue (analysis below).
- **External agent: please judge whether this is (a) a test-configuration artifact, (b) an admission/scheduling bug during prepare, or (c) expected behavior under `max_running_requests=8`.**

## Code under test

- Branch: `parallel-capacity-recovery`
- HEAD: `bf10e41d65589058e95220dbd143ec1209191f1d`
- Key implementation commit: `44fb6ed55 Prepare NPU capacity recovery while survivors continue serving`
- Driver: `test/manual/ep/run_npu_ft_bench.sh parallel`
- Doc: `test/manual/ep/README_parallel_capacity_recovery.md`

## Environment

- Host `sg144` (`node73-144`), CANN 9.0.0, driver 26.1.1.
- Python `/home/hww/miniconda3/envs/sglang-ft/bin/python` (3.11), `torch_npu 2.10.0.post2`.
- Devices: `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3` (default 12–15 were occupied by other users).
- Model: `/mnt/share/weights/DeepSeek-V2-Lite-Chat`.
- Server args: TP=DP=EP=4, `--enable-npu-ft-recovery`, `--fault-tolerance-on-error-strategy pause`, `--disable-cuda-graph --disable-overlap-schedule`, `--max-running-requests 8`, `--max-total-tokens 4096`, `--context-length 2048`, `--mem-fraction-static 0.5`.

## Run 1 — failed at warmup (environment cap), not a code result

Command as documented (`README_parallel_capacity_recovery.md` §6), with `env.sh` defaults.

- Output: `artifacts/npu_ft/parallel-check-20261202-192216`
- Failure: server warmup request (256 input tokens) hit DeepEP:
  `RuntimeError: Trying to create tensor with negative dimension -128: [-128, 2048]`
  at `deep_ep/strategies/low_latency_strategy.py:237`
  (`padding_size = num_max_dispatch_tokens_per_rank - x.size(0)`).
- Root cause: `env.sh` exports `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128`, but the driver's fixed input is **256 tokens** and a single request is dispatched to one DP rank (256 > 128 → padding −128).
- This is a **driver/environment mismatch**: the documented environment cap is below the driver's own warmup/input size. Not a fault-injection result.

## Run 2 — recovery succeeded, overlap evidence insufficient

Command (only change: dispatch cap raised to cover the driver's 256-token input):

```bash
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
FT_PORT=31000 FT_LOAD_RATE=0.2 FT_REQUEST_TIMEOUT=900 FT_DRAIN_TOKENS=256 \
bash test/manual/ep/run_npu_ft_bench.sh parallel --rounds 1 --window 600 \
  --output artifacts/npu_ft/parallel-check-20261202-192657
```

Output: `artifacts/npu_ft/parallel-check-20261202-192657`.

### Recovery result (success)

```json
{"ranks":[...all healthy...],"success":true,
 "message":"fault_tolerance_recover_committed","recovered_ranks":[1],
 "membership_epoch":2,
 "recovery_timings":{"prepare_sec":30.281,"switch_sec":4.601,"total_sec":34.883}}
```

- scale_down: `success=true`, `removed_ranks=[1]`.
- Long request: 1536 output tokens, `outcome=normal`, `finish=length`, `long_spans_switch=true`.
- `output_tokens_during_prepare=834` → real generation continued during prepare.
- `prepare_load`: 7 requests sent in the prepare window, 7 normal, success_rate 1.0.
- Switch boundary log: `running=2 waiting=0` on ranks 2/3; **`running=2 waiting=14` on rank 0**.

### Why `overlap_pass=false`

`overlap_pass = (new_requests_completed_during_prepare > 0 and output_tokens_during_prepare > 0)`.

- `output_tokens_during_prepare=834` (OK).
- `new_requests_completed_during_prepare=0` (FAIL). This counts **admission probes** (1-token requests sent every second) with `sent >= prepare_start`, `ended < switch_start`, `outcome == normal`.
- All probes sent after prepare started got **HTTP 200 but 0 output tokens and timed out after 10 s** (`curl_exit=28`).
- Probe timeline (uptime seconds):
  - `156697.41 → 156697.71 normal` (sent just *before* prepare start `156697.42`)
  - `156698.41 … 156727.46` → all timeout, 0 tokens
  - `156728.47 … 156731.49` → HTTP 503 rejected (admission closed during switch)
  - `156732.48 …` (after commit `156732.30`) → still timeout, 0 tokens
- Server log at switch: rank 0 `running=2 waiting=14`; per-rank running cap is `max_running_requests(8)/dp_size(4)=2`, FCFS.
- Interpretation: 256-token load requests (~40 s each) fill the 2 per-rank slots and the queue; 1-token probes wait behind 14 requests and cannot finish within the 10 s probe timeout. The probes are accepted by the frontend (HTTP 200) but never scheduled before timeout.

## Questions for external agent

1. Is probe starvation under `max_running_requests=8` + `FT_LOAD_RATE=0.2` expected? Should the driver's overlap criterion account for queue depth instead of requiring a probe to complete during prepare?
2. Should the driver use a smaller `FT_LOAD_RATE`, larger `FT_MAX_RUNNING_REQUESTS`/`FT_MAX_TOTAL_TOKENS`, or priority scheduling for probes to obtain conclusive overlap evidence?
3. Is the documented environment expected to have `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK >= 256`? The driver's fixed 256-token input cannot run with `env.sh`'s 128.
4. Does the post-commit probe timeout (after `recovery_committed`) indicate a residual scheduling/admission issue, or is it still queue backlog from the long stream + load?

## Log index (`logs/`)

- `run1-console.log`, `run1-server.log.gz` — warmup negative-dimension failure.
- `run2-console.log` — driver output (`STOP: ...证据不足`).
- `run2-recover.json`, `run2-scale-down.json`, `run2-events.jsonl` — recovery succeeded.
- `run2-summary-scalars.json` — compact overlap metrics.
- `run2-admission.json` — all 38 probe results (the starvation evidence).
- `run2-key-lines.txt` — prepare/switch/commit and boundary lines.
- `run2-server.log.gz` — full server log.
- `run2-manifest.json`, `run2-launch-command.txt`, `run2-runtime-env.txt`, `run2-npu-smi.txt`, `run2-commit.txt` — provenance.
- `run2-failure.json` — driver failure marker.

## State / caveats

- The driver intentionally retained its server after failure: PID `473164`, still listening on `127.0.0.1:31000`, holding NPU 0–3. It must be stopped before any rerun.
- Only one round was attempted; no serial-baseline comparison was run.
- No GPU validation.
