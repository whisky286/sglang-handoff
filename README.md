# sglang-handoff

SGLang NPU 故障容错（FT）验证交接仓库。

## 记录
- [2026-11-30 FT request-recovery 验证](validation/2026-11-30/REPORT.md)
  - 最终代码: npu-0908-request-continuity @ 1046dba98
  - 最终结果: 5/5 PASS（nonstream/stream/before-first/cancel/repeat）
  - 日志: validation/2026-11-30/logs/（第一轮）、logs/repeat/、logs/cancel-v2/、logs/round3/
- [2026-12-02 FT request-recovery 复验](validation/2026-12-02/REPORT.md)
  - 代码: npu-0908-request-continuity @ 0123bd55a（docs-only，基于已验收的 1046dba98）
  - 结果: 5/5 PASS（nonstream/stream/before-first/cancel/repeat）
  - 设备: NPU 0,1,2,3（默认 12–15 被其他训练任务占用）
  - 日志: validation/2026-12-02/logs/
- [2026-12-02 扩容并行准备 NPU 验证（不可结论）](validation/2026-12-02-parallel/REPORT.md)
  - 代码: parallel-capacity-recovery @ bf10e41d6（关键提交 44fb6ed55）
  - 恢复: 4→3→4 成功，prepare 30.3s / switch 4.6s，四卡 healthy
  - 判定: overlap_pass=false，接入探针被队列饿死（rank0 waiting=14，每 rank running=2）；待外部 agent 分析
  - 日志: validation/2026-12-02-parallel/logs/
- [2026-12-02 扩容并行准备 NPU 复验（PASS）](validation/2026-12-02-parallel-success/REPORT.md)
  - 代码: parallel-capacity-recovery @ 7994851d4（探针修正提交）
  - 结果: overlap_pass=true，准备期间 27 个新请求完成，prepare 30.4s / switch 4.8s，四卡 healthy
  - 对比: 上一轮 validation/2026-12-02-parallel 为探针排队不可结论
  - 日志: validation/2026-12-02-parallel-success/logs/
- [2026-12-02 扩容并行准备可靠性验收（5/6 PASS）](validation/2026-12-02-reliability/REPORT.md)
  - 代码: parallel-capacity-recovery @ a3313f28a（reliability 六场景）
  - 结果: normal/repeat/joiner-exit/timeout/cancel PASS；survivor-fault FAIL（两次复现）
  - 失败: 准备中杀 rank2 后 rank0/3 出现 stream 同步超时 507046 → pause 600s → scale_down ranks=[2] 无响应（HTTP 000）
  - 日志: validation/2026-12-02-reliability/logs/
- [2026-12-03 扩容并行准备可靠性修复复验（PASS）](validation/2026-12-03-reliability-fix/REPORT.md)
  - 代码: parallel-capacity-recovery @ e0035fc79（避免向失联成员阻塞发送 FT 控制消息）
  - 结果: survivor-fault 2/2 PASS（second-scale-down 200，约 0.3s；rank0/3 继续服务）；全场景 6/6 PASS
  - 对比: validation/2026-12-02-reliability 中 survivor-fault 连续两次失败（scale_down 620s 超时）
  - 备注: 首轮全场景在 cancel 启动 warmup 遇 MC2 collective 超时偶发失败，单独重跑 cancel 1/1 PASS，第二轮 6/6
  - 日志: validation/2026-12-03-reliability-fix/logs/
- [2026-12-07 两阶段暂停共识回归（FAIL，待修）](validation/2026-12-07-inband-pause-consensus/REPORT.md)
  - 代码: parallel-capacity-recovery @ 05830c267（复用 MLP 同步实现全员暂停/恢复屏障）
  - 结果: normal FAIL——recover_pause 发到存活成员且均打印 pause requested，但 630s 内无 pause consensus reached，recover HTTP 000 超时
  - A/B: 同机同卡 e0035fc79 normal 1/1 PASS，确认 05830c267 回归
  - 根因: dp_attn.py recovery_pause_consensus 用 16 槽 tp_info 但 active mask 仅 4 项，fallback ones(16) 使 torch.all(...==pause_epoch) 永假；单测仅覆盖 4 行 mask
  - 证据: validation/2026-12-07-inband-pause-consensus/{failure,ab,provenance}/
- [2026-12-07 两阶段暂停共识修复复验（PASS，12/12）](validation/2026-12-07-inband-pause-consensus-fix/REPORT.md)
  - 代码: parallel-capacity-recovery @ 12740d8aa（关键修复 0e9e7ea89 按实际通信成员判断暂停共识）
  - 结果: reliability --case all --repeat-cycles 3 --rounds 2 → 12/12 PASS（root summary success=true）
  - 核心证据: 所有恢复 pause_coord_sec≈0.13s（失败版本为 630s 超时）；normal overlap_pass=true；survivor-fault rank0/3 healthy、rank1/2 dead
  - 对比: validation/2026-12-07-inband-pause-consensus 中 05830c267 normal 确定性失败
  - 证据: validation/2026-12-07-inband-pause-consensus-fix/{REPORT.md,summary.json,summaries,provenance}/

- [2026-12-08 通信资源回收 survivor-fault 回归（FAIL，A/B 已定位）](validation/2026-12-08-resource-cleanup-survivor-fault/REPORT.md)
  - 代码: parallel-capacity-recovery @ 3a701cd52（销毁退休 Gloo 组、释放 DeepEP buffer）
  - 结果: normal/repeat/joiner-exit/timeout/cancel PASS 且 repeat 资源断言通过；survivor-fault 在 epoch-3 第二次缩容确定性 FAIL
  - 错误: torch_npu.npu.stop_device 遍历 _pg_map 时 RuntimeError: dictionary changed size during iteration
  - A/B: 同机同卡 ae3a577c3 survivor-fault 2/2 PASS，确认由 3a701cd52 的 dist.destroy_process_group 路径引入
  - 证据: validation/2026-12-08-resource-cleanup-survivor-fault/{REPORT.md,logs/}

- [2026-12-09 通信组建销/设备恢复串行化修复（PASS）](validation/2026-12-09-resource-cleanup-lock-fix/REPORT.md)
  - 代码: parallel-capacity-recovery @ 2c9c328d0（进程内 RLock 保护建组/销毁组/stop/restart/reinit）
  - 结果: 单测 217 passed；survivor-fault 专项 2/2 PASS；全场景两轮按场景 12/12（round2 cancel 首跑端口 EADDRINUSE，单独重跑 PASS）
  - 关键: 所有 survivor-fault 日志不再出现 dictionary changed size during iteration；锁等待最大 46 微秒
  - 资源: repeat 恢复后 retired Gloo/Buffer=0、HCCL 保留；process HBM 已可读，rank2/3 约 +12.9GB，未宣称物理显存零增长
  - 证据: validation/2026-12-09-resource-cleanup-lock-fix/{REPORT.md,logs/}

- [2026-12-09 旧 HCCL 保留／销毁对照（repeat 三轮）](validation/2026-12-09-hccl-retain-destroy-compare/REPORT.md)
  - 代码: parallel-capacity-recovery @ 0405deed9（docs-only，代码同 2c9c328d0）
  - 结果: 保留组与销毁组各 1/1 PASS，epoch 2/4/6，四卡全 healthy；请求均 200/512 token
  - 显存: 保留组存活 rank2/3 逐轮 27.3→34.6→41.1→最终 47.6 GB；销毁组 27.3→30.4→24.2→最终 17.7 GB
  - 退休 HCCL: 保留 retained=4/8/12；销毁 destroyed=4/8/12、retained=0、无清理错误
  - 限制: 每组单轮观测；销毁组低于初始基线的精确记账未解释；销毁仍为试验性，默认保留
  - 证据: validation/2026-12-09-hccl-retain-destroy-compare/{REPORT.md,summary-hccl-*.json,logs/hccl_compare.tgz.*.part（cat 还原）}

- [2026-12-09 销毁路径完整故障回归（六场景 × 2 轮）](validation/2026-12-09-hccl-destroy-all/REPORT.md)
  - 代码: parallel-capacity-recovery @ 6f46754d3（docs-only，业务代码同 2c9c328d0）
  - 结果: SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1，reliability --case all --repeat-cycles 3 --rounds 2 → 12/12 PASS
  - 场景: normal/repeat/joiner-exit/timeout/cancel/survivor-fault 各两轮；survivor-fault 终态 rank0/3 healthy、rank1/2 dead
  - 资源: 所有快照 retired_hccl=0、无清理错误；12 份 server.log 无 HcclCommDestroy/清理失败
  - 显存: repeat 两轮整卡 HBM 首末仅 +137–138MiB（进程列约 17.7GB 与整卡约 33.4GiB 口径不同，不能互换）
  - 限制: 单次观测；销毁仍为试验性，默认未改
  - 证据: validation/2026-12-09-hccl-destroy-all/{REPORT.md,root-summary.json,logs/hccl_destroy_all.tgz.*.part（cat 还原）}
