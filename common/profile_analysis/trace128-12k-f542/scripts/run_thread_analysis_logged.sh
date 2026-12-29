#!/usr/bin/env bash
set -u
cd /dockerdata/vllm-unified-memory-pool || exit 1
started=$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S')
record="thread-analysis-${started// /_}-$$"
{
    printf '\n================================================================================\n## %s (Asia/Shanghai) | 后台线程职责与临时缓存释放等待分析\n' "$started"
    printf -- '- 记录编号: %s\n- 开始时间: %s (Asia/Shanghai)\n' "$record" "$started"
    printf -- '- 执行目录: /dockerdata/vllm-unified-memory-pool\n- 执行环境: .venv Python；仅使用主机处理器。\n'
    printf -- '- 任务目的: 识别用户指出的后台线程 1504、1712，并判断主机等待释放临时缓存时，究竟在等什么工作完成。\n'
    printf -- '- 作用说明: 读取先前解析的四卡记录，保存线程统计、等待区间和对应显卡事件；不改变服务、显卡工作负载或原始记录。\n- 完整命令:\n```bash\ncd /dockerdata/vllm-unified-memory-pool\n'
    printf '%q ' "$@"
    printf '\n```\n- 关键参数: 脚本读取 /tmp/trace128-12k-f542-analysis/rank0.json 至 rank3.json，它们是先前从用户提供的四份记录解析出的副本；结果保存到 profile_analysis/trace128-12k-f542/。\n'
} >> history_command
"$@"
result=$?
finished=$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S')
printf -- '- 执行结果 [%s]: 退出码 %s；结束时间 %s (Asia/Shanghai)。\n================================================================================\n' "$record" "$result" "$finished" >> history_command
exit "$result"
