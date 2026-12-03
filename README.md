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
