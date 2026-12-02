# NPU parallel recovery reliability — 5/6 PASS, survivor-fault FAIL (2026-12-02/03)

## Verdict

**5 of 6 scenarios PASS. `survivor-fault` FAILS deterministically (reproduced twice).**

The second real fault (kill rank 2 during prepare) correctly invalidates the old recovery
(`503 recover_prepare_failed: membership fault invalidated NPU preparation`), but the
surviving ranks 0 and 3 then hit an NPU stream synchronize timeout (507046), enter the
`pause` strategy, and never serve again. The follow-up `scale_down ranks=[2]` gets no
response for 620 s (HTTP `000`, curl 28) and the server exits after the 600 s pause.

## Code under test

- Branch: `parallel-capacity-recovery`
- HEAD: `a3313f28aa32868fbf996808b6aaef4d9a13a2d1`
  (`Add NPU parallel recovery reliability acceptance scenarios`)
- Driver: `test/manual/ep/run_npu_ft_bench.sh reliability --case all --repeat-cycles 3 --rounds 1`

## Environment

- Host `sg144` (`node73-144`), CANN 9.0.0, driver 26.1.1.
- Python `/home/hww/miniconda3/envs/sglang-ft/bin/python` (3.11), `torch_npu 2.10.0.post2`.
- Devices: `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`.
- Model: `/mnt/share/weights/DeepSeek-V2-Lite-Chat`.
- `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512` (256-token inputs).

## Command

```bash
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case all --repeat-cycles 3 --rounds 1 \
  --output artifacts/npu_ft/reliability-20261203-002318
```

Artifact dirs:

- Full suite: `artifacts/npu_ft/reliability-20261203-002318`
- survivor-fault rerun: `artifacts/npu_ft/reliability-survivor-20261203-005905`

## Results

| Scenario | Result | Evidence |
|---|---|---|
| normal | PASS | `overlap_pass=true`; 25 new requests / 472 output tokens during prepare; 1536-token long request spans switch (`max_output_gap` 4.80 s); prepare 29.272 s / switch 4.808 s |
| repeat | PASS | 3 consecutive 4→3→4 cycles on one server; recovered ranks `[1]`, epochs 2/4/6; long request completes each cycle; `retired_objects` +16 on ranks 0/2/3, allocated/reserved growth 0 |
| joiner-exit | PASS | old recover `503`; cleanup `200`; same server re-adds rank 1 successfully |
| timeout | PASS | old recover `408`; no switch; cleanup `200`; same server re-adds rank 1 |
| cancel | PASS | `cancel_recover=200`; original recover `409`; cleanup `200`; final 4 ranks healthy, epoch 3 |
| survivor-fault | **FAIL** | old recover `503` (correct), then `scale_down ranks=[2]` → HTTP `000` after 620 s; server crashes |

### normal (reliability-1-normal)

```
overlap_pass=true
new_requests_completed_during_prepare=25
new_requests_started_during_prepare=27
output_tokens_during_prepare=472
prepare_sec=29.272  switch_sec=4.808  total_sec=34.080
long_request: outcome=normal, output_tokens=1536, max_output_gap=4.80
```

### repeat (3 cycles, one server)

```
cycle 1: recover success, recovered_ranks=[1], epoch=2
cycle 2: recover success, recovered_ranks=[1], epoch=4
cycle 3: recover success, recovered_ranks=[1], epoch=6
resource_growth: rank0/2/3 retired_objects +16, allocated/reserved +0
```

## survivor-fault failure

### Observed sequence (both runs)

```
prepare started epoch=2 survivors=[0, 2, 3]
survivor_killed rank=2
attempt (recover)        -> 503  "membership fault invalidated NPU preparation"
second-scale-down [2]    -> 000  curl: (28) timed out after 620000 ms
```

### server.log (first run, artifact 20261203-002318)

```
00:45:41 NPU FT prepare started epoch=2 survivors=[0, 2, 3]; admission open
00:46:00 NPU FT candidate cleanup incomplete epoch=2
00:46:00 NPU FT prepare aborted epoch=2 elapsed=19.177 reason=membership fault invalidated NPU preparation
00:46:04 FT observed scheduler exception on rank 3: ... AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 507046
00:46:05 FT observed scheduler exception on rank 0: ... AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 507046
00:56:04 Fault tolerance pause unattended: timeout_sec=600.0 dp_rank=3
00:56:05 Fault tolerance pause unattended: timeout_sec=600.0 dp_rank=0
00:57:11 kill_process_tree called: parent_pid=3617056, include_parent=True
```

### server.log (rerun, artifact 20261203-005905)

```
01:00:42 NPU FT prepare aborted epoch=2 elapsed=19.200 reason=membership fault invalidated NPU preparation
01:00:46 FT observed scheduler exception on rank 3: ... 507046
01:00:46 FT observed scheduler exception on rank 0: ... 507046
01:10:46 Fault tolerance pause unattended: timeout_sec=600.0 dp_rank=3 / dp_rank=0
01:11:52 kill_process_tree called: parent_pid=107001, include_parent=True
```

### Interpretation

- The membership-fault invalidation path itself works: the old prepare aborts and the
  recover request returns `503` with the expected message.
- The failure is in the survivor path: killing rank 2 while candidate groups / collectives
  are active leaves the NPU streams on ranks 0 and 3 in a 10 s synchronize timeout
  (`507046`). The FT layer treats this as a scheduler exception and applies the configured
  `pause` strategy, so the two survivors do not continue serving new requests.
- Because the survivors are paused, the subsequent `scale_down ranks=[2]` cannot be
  processed; it times out and the server is torn down after the 600 s pause window.
- This contradicts the README acceptance criterion for `survivor-fault`: old prepare
  invalidated, then ranks 0/3 serve on two cards.

## Caveats

- One model/device configuration; single fault rank (2) for survivor-fault.
- survivor-fault was run twice and failed at the same point both times; this is treated as
  deterministic, not a one-off flake.
- The README already states that the second real fault may interrupt in-flight requests;
  this run additionally shows the survivors themselves stall, which is beyond that caveat.
- No GPU baseline.

## Log index (`logs/`)

- `normal-summary-key.json` — key normal metrics (full summary in `normal-summary.json.gz`).
- `repeat-summary.json`, `repeat-cycle-{1,2,3}-summary.json` — repeat cycles and resource growth.
- `joiner-exit-summary.json`, `timeout-summary.json`, `cancel-summary.json`.
- `survivor-fault/` — first-run `events.jsonl`, `attempt.http/json`,
  `second-scale-down-request.json`, `second-scale-down.http`, `second-scale-down.stderr`,
  `server.log.gz`.
- `survivor-fault-rerun/` — rerun evidence, same layout.
- `manifest.json`, `commit.txt`, `runtime-env.txt`, `npu-smi.txt` — provenance.
