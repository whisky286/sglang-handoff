# SGLang NPU FT request-recovery — 2026-12-02 re-validation

## Verdict

`--case all` → **5/5 PASS**, `result.json` `success=true`.

| case | result |
| --- | --- |
| nonstream | PASS |
| stream | PASS |
| before-first | PASS |
| cancel | PASS |
| repeat | PASS |

## Code under test

- Branch: `npu-0908-request-continuity`
- HEAD: `0123bd55ad146b7c6a083d1693c190bf5883c5dc`
- This is the remote tip fetched on 2026-12-02. It is a **docs-only** commit on top of the previously accepted `1046dba983` (`docs(ft): record five-case NPU request recovery acceptance`, only the two `README_ft_request_recovery*.md` files changed). No runtime code changed since the 2026-11-30 5/5 run; this run re-confirms that acceptance on the current tip.

## Environment

- Host: `sg144` (`node73-144`), CANN 9.0.0, driver 26.1.1.
- Python: `/home/hww/miniconda3/envs/sglang-ft/bin/python` (3.11), `torch_npu 2.10.0.post2` (`set_op_timeout_ms` present, `device_count=4`).
- Devices: **`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`**. The `env.sh` default `12,13,14,15` was busy with another user's training jobs (`train.py` / `train_rank.py`, root `s00938103`), so the four idle chips 0–3 were used after explicit confirmation.
- Model: `/mnt/share/weights/DeepSeek-V2-Lite-Chat`.
- Command: `bash test/manual/ep/run_ft_request_recovery.sh --device npu --case all --port 31000`.
- Artifact dir: `artifacts/ft_request_recovery/run-20261202-183550-3087314/`.

## Timeline (console log)

```
18:35:51 nonstream:    starting npu server
18:39:05 nonstream:    PASS
18:39:19 stream:       starting npu server
18:41:55 stream:       PASS
18:42:11 before-first: starting npu server
18:44:46 before-first: PASS
18:44:57 cancel:       starting npu server
18:47:32 cancel:       PASS
18:47:44 repeat:       starting npu server
18:50:37 repeat:       PASS
18:50:46 PASS: result.json
```

Total ~15 minutes.

## Key evidence

### cancel

- `POST /abort_request` returned **HTTP 200** (`cancel.json.http`).
- Scale-down committed: `removed_ranks=[1]`, `membership_epoch=1`, `success=true`.
- Final status: ranks 0/2/3 healthy, rank 1 dead; `request_recovery`: `active_requests=0`, `reserved_tokens=0`, `paused_requests=0`, `resumed_requests=3`, `recomputed_tokens=133`, `stale_messages_dropped=3`.
- All four original HTTP clients exited 0; the cancelled request was not replayed.

### repeat (two consecutive scale-downs)

- Round 1: `removed_ranks=[1]`, `membership_epoch=1`.
- Round 2: `removed_ranks=[2]`, `membership_epoch=2`.
- Final status: ranks 0/3 healthy, ranks 1/2 dead; `request_recovery`: `active_requests=0`, `reserved_tokens=0`, `paused_requests=0`, `resumed_requests=8`, `recomputed_tokens=384`, `stale_messages_dropped=5`.

Both cases end with recovery records and reserved tokens back to zero, confirming the fan-out re-sync on repeated route-mask changes.

## Logs

- `logs/console.log` — full test-script console output.
- `logs/result.json` — suite result.
- `logs/commit.txt`, `logs/devices.txt`, `logs/runtime-env.txt` — provenance.
- `logs/<case>-final-status.json` — per-case final scheduler status.
- `logs/cancel-scale-down-1.json`, `logs/repeat-scale-down-1.json`, `logs/repeat-scale-down-2.json` — scale-down commits.
- `logs/cancel.json.http` — abort HTTP status.
- `logs/<case>-server.log.gz` — gzipped server logs for the two fault-injection-heavy cases (cancel, repeat).

## Notes / caveats

- GPU acceptance still not performed.
- The remote tip is docs-only relative to the previously accepted code commit, so this run is a regression re-confirmation rather than a new-code validation.
- Device allocation on `sg144` changes daily; chips 12–15 were occupied at run time and chips 0–3 were used instead.
