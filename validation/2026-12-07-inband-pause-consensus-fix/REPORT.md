# 2026-12-07 两阶段暂停共识修复复验（12/12 PASS）

## 结论

**PASS**。外部修复后，`parallel-capacity-recovery` 在 chip 8–11 上 reliability 全场景
`--case all --repeat-cycles 3 --rounds 2` 跑出 **12/12 PASS**（root `summary.json`:
`success=true, passed=12, expected=12`）。此前 2026-12-07 上一轮 `05830c267` 的 normal
确定性失败（`recover_pause` 后 630s 无 `pause consensus reached`，recover HTTP 000）已消除。

## 被测代码

- 分支 `parallel-capacity-recovery`，HEAD `12740d8aa`
  （补充旧 mask 漏掉未暂停成员的回归检查）
- 关键修复 `0e9e7ea89` 按实际通信成员判断 NPU 恢复暂停共识
- 对照基线（上一轮失败）：`05830c267`；A/B 通过基线：`e0035fc79`
- 修复要点：`dp_attn.py` 在 `npu_ft_comm` 非空时改用本轮 all-gather 的 `gathered[:, 7:9]`
  统计恢复投票，只覆盖实际参加通信的成员；不再用含预留槽位（fallback 0）的 `tp_info`
  全 16 行做 `torch.all(... == pause_epoch)`。`npu_recovery.py` 增加 pause 请求诊断日志。
- 单测：`test/registered/unit/fault_tolerance/test_inband_capacity_recovery.py` 新增
  `(1, [1,0,1,0])` 场景（隐藏未申请暂停成员），本地 **23 passed**。

## 环境

- sg144 / node73-144，kernel 5.10.0-216，CANN 9.0.0
- 设备 `ASCEND_RT_VISIBLE_DEVICES=8,9,10,11`（4 卡空闲）
- Python `/home/hww/miniconda3/envs/sglang-ft/bin/python`（3.11，torch 2.10.0+cpu，torch_npu 2.10.0.post2）
- 模型 `/mnt/share/weights/DeepSeek-V2-Lite-Chat`
- `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512`，端口 31000

## 复现命令

```bash
source /home/hww/env.sh
export PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512
export FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 FT_MAX_RUNNING_REQUESTS=8 \
       FT_MAX_TOTAL_TOKENS=4096 FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630
bash test/manual/ep/run_npu_ft_bench.sh reliability --case all --repeat-cycles 3 --rounds 2
```

产物：`artifacts/npu_ft/bench-20261207-185344-1871694/`

## 结果

| 场景 | Round 1 | Round 2 | 关键指标 |
|---|---|---|---|
| normal | PASS | PASS | overlap_pass=true；准备期 26 新请求 / 496 token；prepare 29.6–30.6s / switch 4.3–4.8s |
| repeat (3 cycles) | PASS | PASS | epoch 2/4/6；pause_coord 0.126–0.142s；prepare≈30–31s / switch≈4.4–4.9s |
| joiner-exit | PASS | PASS | aborted_epoch=2，四卡 healthy，epoch=3 |
| timeout | PASS | PASS | aborted_epoch=2，四卡 healthy，epoch=3 |
| cancel | PASS | PASS | aborted_epoch=2，四卡 healthy，epoch=3 |
| survivor-fault | PASS | PASS | rank0/3 healthy、rank1/2 dead，epoch=3，candidate cleaned |

**核心证据**：所有恢复的 `pause_coord_sec` 均约 **0.13s**，而失败版本此处为 630s 超时。
说明暂停共识现在在存活成员（3 个）上正确达成并快速返回。

repeat 资源增量：rank0/2/3 `retired_objects` 各 +16（2 轮各 +8），
`allocated/reserved` 增长 0（见 `summaries/reliability-*-repeat.json`）。

## 证据索引

- `summary.json`：根汇总（success/passed/expected）
- `summaries/*.json`：12 个 case 的 summary（normal 仅保留关键字段以控制体积）
- `provenance/commit.txt`、`runtime-env.txt`、`npu-smi.txt`

## Caveats

- 本轮为修复后首次完整复验，`--rounds 2` 共 12 次 case 运行，全部通过，未出现启动期
  MC2 collective 偶发失败。
- 未覆盖 `parallel`/`capacity` 等其他模式；如需可另行补跑。
