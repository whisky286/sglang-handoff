# Parallel capacity recovery — NPU validation SUCCESS 2026-12-02

## Verdict

**PASS.** `overlap_pass=true`, `long_spans_switch=true`, recovery `success=true`, no failure marker.

This is the re-validation of the probe fix commit `7994851d4` on the same NPU setup as the earlier inconclusive run (`validation/2026-12-02-parallel`).

## Code under test

- Branch: `parallel-capacity-recovery`
- HEAD: `7994851d489ddbee3624ebf5e407a085fcad8180`
- `7994851d4 fix(npu): avoid queued probes in parallel recovery validation` (on top of the implementation commit `44fb6ed55`).
- Driver: `test/manual/ep/run_npu_ft_bench.sh parallel`

## Fixes exercised by this run

- Probes use normal routing (not pinned to rank 0).
- `FT_PROBE_TIMEOUT=30` (was hard-coded 10 s).
- `parallel` default load rate lowered to 0.05 req/s.
- "New requests completed during prepare" counts both probes and main load.
- Dispatch cap validated before startup; `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512` for 256-token inputs.

## Environment

- Host `sg144` (`node73-144`), CANN 9.0.0, driver 26.1.1.
- Python `/home/hww/miniconda3/envs/sglang-ft/bin/python` (3.11), `torch_npu 2.10.0.post2`.
- Devices: `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`.
- Model: `/mnt/share/weights/DeepSeek-V2-Lite-Chat`.

## Command

```bash
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_DRAIN_TOKENS=256 \
bash test/manual/ep/run_npu_ft_bench.sh parallel --rounds 1 --window 600 \
  --output artifacts/npu_ft/parallel-check-20261202-195919
```

Artifact dir: `artifacts/npu_ft/parallel-check-20261202-195919`.

## Results

| Metric | Value |
|---|---|
| `overlap_pass` | **true** |
| `new_requests_completed_during_prepare` | **27** |
| `output_tokens_during_prepare` | 502 |
| `output_tokens_per_second_during_prepare` | 16.49 |
| `long_spans_switch` | true |
| prepare / switch / total | **30.439 s / 4.783 s / 35.222 s** |
| recovery | `success=true`, `recovered_ranks=[1]`, `membership_epoch=2`, 4 ranks healthy |
| long request | 1536 tokens, `normal` / `length`, max output gap 4.80 s |
| probes | 31 normal / 5 rejected (503 during switch) / 3 timeout |

### Timeline (uptime seconds)

```
158530.90 server_started
158590.40 server_ready
158593.87 fault_injected rank=1 (observed 3 output tokens)
158603.95 status_incident: rank1 dead, 0/2/3 unhealthy
158604.44 scale_down returned 200
158604.47 status_three: 0/2/3 healthy
158640.12 recover_started
158675.36 recover returned 200
158675.39 status_four: all healthy
158678.24 recovered_rank_generated
```

### Switch boundary

```
NPU FT prepare started epoch=2 survivors=[0, 2, 3]; admission open
NPU FT switch started epoch=2 prepare_sec=30.439; admission closed
rank=0 requests and KV retained; running=2 waiting=3
rank=2 requests and KV retained; running=1 waiting=0
rank=3 requests and KV retained; running=0 waiting=0
NPU FT recovery committed epoch=2
```

Compare with the earlier inconclusive run: rank 0 was `running=2 waiting=14` and zero probes completed during prepare. With the fix, queue depth dropped to 3 and 27 new requests completed inside the prepare window.

## Caveats

- Single round (`--rounds 1`), one fault rank (rank 1), one model/device configuration.
- The 5 probe 503s occur during the switch window, consistent with admission being intentionally closed.
- No serial-baseline comparison and no GPU validation.
- Script shut down its own server on success; port 31000 free, no leftover processes.

## Log index (`logs/`)

- `console.log` — driver output (`Completed.`).
- `summary-scalars.json` — overlap metrics.
- `recover.json`, `scale-down.json`, `events.jsonl` — recovery transaction.
- `admission.json` — all probe results (31 normal / 5 rejected / 3 timeout).
- `key-lines.txt` — prepare/switch/commit and switch-boundary lines.
- `server.log.gz` — full server log.
- `manifest.json`, `launch-command.txt`, `runtime-env.txt`, `npu-smi.txt`, `commit.txt` — provenance.
