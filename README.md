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
