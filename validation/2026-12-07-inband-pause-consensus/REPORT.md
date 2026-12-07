# NPU in-band pause consensus regression on 05830c267 (2026-12-07)

## Verdict

**FAIL / regression.** On `05830c267` the `reliability --case normal` scenario
never reaches pause consensus. All three survivors receive `recover_pause` and
log `pause requested`, but `pause consensus reached` never appears; the recover
request times out after 630 s (HTTP `000`) and the harness kills the server.

The same scenario on the previously validated commit `e0035fc79` **PASSES** on
the same host, same devices, same environment. This isolates the failure to the
new in-band pause implementation, not the NPU environment.

## Code under test

- Repo: `/home/hww/projects/sglang`
- Branch: `parallel-capacity-recovery`
- HEAD: `05830c2672d64e78683d406f747661cd55314319`
  (`复用 MLP 同步实现全员暂停和恢复屏障`)
- A/B baseline: `/home/hww/projects/sglang-e0035fc79`
  `e0035fc79e51c952e682325db912ddfeeba9e5f2`
  (`Avoid blocking FT control delivery to disconnected schedulers`)

## Environment

- Host `sg144` (`node73-144`), kernel 5.10.0-216, CANN 9.0.0.
- Python `/home/hww/miniconda3/envs/sglang-ft/bin/python` (3.11),
  torch 2.10.0+cpu, torch_npu 2.10.0.post2.
- Devices: `ASCEND_RT_VISIBLE_DEVICES=8,9,10,11`.
- `HCCL_SOCKET_IFNAME=GLOO_SOCKET_IFNAME=enp209s0f3`
  (loopback HCCL was broken by an earlier driver reload; see below).
- Model: `/mnt/share/weights/DeepSeek-V2-Lite-Chat`.
- `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512`.

## Commands

```bash
# failing run (05830c267)
cd /home/hww/projects/sglang
. /home/hww/env.sh
export PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11
export HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512
export FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
  FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 FT_REQUEST_TIMEOUT=900 \
  FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630
bash test/manual/ep/run_npu_ft_bench.sh reliability --case normal --rounds 1 \
  --output artifacts/npu_ft/chips891011-normal-20261207-1745

# A/B baseline (e0035fc79), same env
cd /home/hww/projects/sglang-e0035fc79
bash test/manual/ep/run_npu_ft_bench.sh reliability --case normal --rounds 1 \
  --output artifacts/npu_ft/ab-e0035fc79-chips891011-20261207-1810
```

## Failure timeline (05830c267)

| time | event |
|---|---|
| 17:42:32 | server starts |
| 17:43:46 | rank 1 killed; scale_down epoch=1 completes, survivors [0,2,3] healthy |
| 17:44:22 | `recover_prepare` epoch=2 sent to [0,2,3], ACKed |
| 17:44:51 | joiner rank 1 loaded model, reuses launcher seed |
| 17:44:52 | `NPU FT switch started epoch=2 prepare_sec=29.342; admission open` |
| 17:44:52 | `recover_pause` sent to [0,2,3] |
| 17:44:52 | rank 0/2/3 each log `NPU FT pause requested epoch=2` |
| … | **no `pause consensus reached` for 630 s** |
| 17:54:52 | `fault tolerance apply recover failed:` (empty message); recover HTTP `000` |
| 17:54:52 | harness `kill_process_tree` |

`events.jsonl`: `recover_started` at 145163.30, `recover_returned` at 145792.88
(629.58 s, `http=000`, `curl_exit=52`).

## Root cause (high confidence)

`python/sglang/srt/managers/scheduler_components/dp_attn.py`:

```python
196  num_ranks_in_tp_info = tp_info.shape[0]
...
201  if tp_active_ranks.shape[0] < num_ranks_in_tp_info:
202      tp_active_ranks = torch.ones(
203          num_ranks_in_tp_info, ...
207  tp_info[tp_active_ranks[:num_ranks_in_tp_info] == 0] = fallback_tensor
...
210  recovery_values = tp_info[:, 7:9]
211  self.recovery_epochs = tuple(recovery_values.max(dim=0).values.tolist())
212  pause_epoch = self.recovery_epochs[1]
213  active = tp_active_ranks[:num_ranks_in_tp_info] != 0
214  self.recovery_pause_consensus = bool(
215      pause_epoch
216      and torch.all(recovery_values[active, 1] == pause_epoch).item()
217  )
```

With this launch `dp_size=4, tp_size=4, cp_size=1`, so
`num_ranks_in_tp_info = 16`. `get_tp_group().active_ranks_cpu` has only 4
entries, so line 201 replaces it with `torch.ones(16)`.

Only `active_original_ranks=(0,2,3)` are filled by the survivor all-gather; the
other 13 slots stay at the fallback value `(prepare=0, pause=0)`. Because
`active` is all-16-true, the consensus predicate requires **all 16 rows** to
carry `pause_epoch=2`, which can never happen. The pause ACK is therefore never
sent, and `manager` waits until its control timeout.

The unit test `test/registered/unit/fault_tolerance/test_inband_capacity_recovery.py`
mocks `active_ranks_cpu=torch.tensor([1, 0, 1, 1])`, i.e. a 4-row tensor that
matches `num_ranks_in_tp_info` in the test, so the 16-slot mismatch is not
covered.

### Suggested fix direction

Compute the consensus mask from the current membership, not from the
possibly-shorter TP-group mask. For example restrict to
`npu_ft_comm.active_original_ranks`, or only count rows that were actually
written by the survivor all-gather, and add a unit test with
`dp_size*tp_size > len(active_ranks_cpu)` (e.g. 16 slots, 3 active).

## A/B baseline (e0035fc79)

`reliability --case normal --rounds 1` on chips 8-11: **1/1 PASS**.
`summary.json` is in `ab/summary.json.gz`; `server.log.gz` is in `ab/server/`.
This baseline uses the old `recover_install` / `recover_validate` /
`recover_commit` boundary, not the new in-band pause.

## Environment note (not the cause)

Earlier on 2026-12-04 chips 4-7 failed at warmup with
`aclnnMoeDistributeDispatchV4 561000` + `Communication_Error_Get_Socket(EI0006)`.
That was a host-side `pcivnic` netdev registration failure after a driver
reload, and `e0035fc79` failed identically there. On 2026-12-07 chips 8-11 both
the minimal 4-rank HCCL all-reduce and the `e0035fc79` server work, so the
current failure is not that environment issue.

## Evidence index

- `failure/events.jsonl` — recover started/returned, 629.58 s timeout.
- `failure/failure.json`, `failure/recover.http`, `failure/recover.stderr`.
- `failure/pause-window.log` — switch start, three `pause requested`, and the
  timeout lines.
- `failure/server-tail-at-failure.log` — last 45 KB before kill.
- `failure/server/server.log.gz` — full server log.
- `failure/server/launch-command.txt`.
- `ab/summary.json.gz`, `ab/events.jsonl`, `ab/recover.json`,
  `ab/server/server.log.gz`, `ab/server/launch-command.txt`.
- `provenance/commit.txt`, `provenance/runtime-env.txt`,
  `provenance/npu-smi.txt`.

## Caveats

- One model/device configuration; one failing run plus one passing A/B run.
- The failure is a silent hang (no exception before the control timeout), so the
  root cause above is from code reading, not from an in-process stack trace.
- `FT_CLEANUP_TIMEOUT=630` bounds the observed wait; a longer timeout would just
  extend the hang.
