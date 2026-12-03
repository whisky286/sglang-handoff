# NPU parallel recovery reliability — fix validation PASS (2026-12-03)

## Verdict

**PASS.** The `survivor-fault` failure reported in
`validation/2026-12-02-reliability` is fixed by `e0035fc79`.

- `survivor-fault --rounds 2`: **2/2 PASS**, both rounds.
- Full `--case all --repeat-cycles 3 --rounds 1`: **6/6 PASS**.
- New unit test `test_ft_worker_delivery.py`: **7 passed**.

## Code under test

- Branch: `parallel-capacity-recovery`
- HEAD: `e0035fc79e51c952e682325db912ddfeeba9e5f2`
  (`Avoid blocking FT control delivery to disconnected schedulers`)
- Previous validated point: `a3313f28a` (5/6; survivor-fault failed twice).
- Fix summary: DPC delivers FT control messages with a failure receipt and continues to
  the remaining targets instead of blocking on a disconnected scheduler; prepare cleanup
  skips members already confirmed exited; adds control-message send/receive/complete and
  device-recovery progress logging.

## Environment

- Host `sg144` (`node73-144`), CANN 9.0.0, driver 26.1.1.
- Python `/home/hww/miniconda3/envs/sglang-ft/bin/python` (3.11), `torch_npu 2.10.0.post2`.
- Devices: `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7` (chips 4–7; chips 0–3 were occupied by vLLM).
- Model: `/mnt/share/weights/DeepSeek-V2-Lite-Chat`.
- `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512`.

## Commands

```bash
# 1) two independent survivor-fault runs
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case survivor-fault --repeat-cycles 3 --rounds 2 \
  --output artifacts/npu_ft/reliability-survivor-fix-20261203-180338

# 2) full regression
... bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case all --repeat-cycles 3 --rounds 1 \
  --output artifacts/npu_ft/reliability-all-fix2-20261203-184441
```

## survivor-fault: before vs after

| | `a3313f28a` (previous) | `e0035fc79` (this run) |
|---|---|---|
| old recover | 503 (expected) | 503 (expected) |
| `scale_down ranks=[2]` | HTTP `000`, curl 28 after 620 s | **HTTP 200 in ~0.3 s** |
| survivors | rank 0/3 stream sync timeout 507046 → pause 600 s → server exit | rank 0/3 healthy, continue serving |
| final state | server crashed | rank0/3 healthy, rank1/2 dead, epoch=3 |

Both rounds (`--rounds 2`) produced:

```
survivor_killed rank=2
attempt (recover)       -> 503
second-scale-down [2]   -> 200
final: rank0/3 healthy, rank1/2 dead, epoch=3
```

## Full regression (6/6 PASS)

| Scenario | Result |
|---|---|
| normal | PASS — `overlap_pass=true`, 27 new requests / 521 output tokens during prepare, prepare 30.542 s / switch 4.822 s, 1536-token long request spans switch |
| repeat | PASS — 3 cycles on one server, epochs 2/4/6; `retired_objects` +16 on ranks 0/2/3; allocated/reserved growth 0 |
| joiner-exit | PASS — recover 503, cleanup, same server re-adds rank 1 |
| timeout | PASS — recover 408, no switch, cleanup, re-add rank 1 |
| cancel | PASS — cancel 200 / original recover 409, final epoch 3 |
| survivor-fault | PASS — recover 503 / second-scale-down 200 |

## Startup flake observed once

The first full-suite attempt (`reliability-all-fix-20261203-180924`) failed **before**
reaching survivor-fault: the `cancel` server's warmup hit an MC2 MLP-sync collective
timeout (`507046`), FT entered `paused`, and warmup returned `503 fault_tolerance_paused`.

- `cancel` rerun alone: **1/1 PASS** (`reliability-cancel-retry-20261203-183909`).
- Second full suite: **6/6 PASS**.

This is treated as a startup/restart flake, not a regression from `e0035fc79`. Evidence is
kept under `logs/first-attempt-cancel-flake/`.

## Caveats

- One model/device configuration; survivor-fault fault rank fixed at 2.
- The startup flake above means a single full-suite invocation can fail at server warmup;
  rerun or run the scenario alone to distinguish it from a logic failure.
- No GPU baseline.

## Log index (`logs/`)

- `survivor-fix/summary.json`, `survivor-fix/round-{1,2}/` — summary, events,
  `attempt.http/json`, `second-scale-down.http/stderr`, `server.log.gz`.
- `all-fix2/summary-key.json` (full in `summary.json.gz`), `normal-summary-key.json`
  (full in `normal-summary.json.gz`), `repeat-summary.json`,
  `repeat-cycle-{1,2,3}-summary.json`, `{joiner-exit,timeout,cancel,survivor-fault}-summary.json`,
  matching `*-events.jsonl`.
- `cancel-retry/summary.json` — standalone cancel pass.
- `first-attempt-cancel-flake/` — events and `server.log.gz` for the warmup flake.
- `manifest.json`, `commit.txt`, `runtime-env.txt`, `npu-smi.txt` — provenance.
