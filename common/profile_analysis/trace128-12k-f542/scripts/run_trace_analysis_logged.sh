#!/usr/bin/env bash
set -u
cd /dockerdata/vllm-unified-memory-pool || exit 1
start=$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S')
record_id="trace-analysis-${start// /_}-$$"
{
  printf '\n================================================================================\n## %s | 四卡性能记录分析\n' "$start"
  printf -- '- 执行时间: %s (Asia/Shanghai)\n- 执行目录: /dockerdata/vllm-unified-memory-pool\n' "$start"
  printf -- '- 记录编号: %s\n' "$record_id"
  printf -- '- 执行环境: 仓库 .venv Python；仅使用主机处理器，不使用显卡。\n- 任务目的: 定位第三步跨卡求和耗时 66 毫秒的晚到进程及其上游原因。\n- 作用说明: 读取原始性能记录，分析结果写入 /tmp/trace128-12k-f542-analysis，原始记录保持不变。\n- 完整命令:\n```bash\n'
  printf 'cd /dockerdata/vllm-unified-memory-pool\n'
  printf '%q ' "$@"
  printf '\n```\n- 关键参数: 输入路径指向用户指定的四卡性能记录；输出路径保存分析结果；--framework vllm 指定服务框架；--input 指定要分析的记录。\n- 关联脚本: /tmp/inspect_four_traces.py；本条完整命令中指定的脚本。\n'
} >> history_command
"$@"
result=$?
end=$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S')
printf -- '- 执行结果 [%s]: 退出码 %s；结束时间 %s (Asia/Shanghai)。\n================================================================================\n' "$record_id" "$result" "$end" >> history_command
exit "$result"
