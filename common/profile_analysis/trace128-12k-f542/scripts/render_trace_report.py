import json
import shutil
from pathlib import Path

workspace = Path('/dockerdata/vllm-unified-memory-pool')
dest = workspace / 'profile_analysis/trace128-12k-f542'
dest.mkdir(parents=True, exist_ok=True)
(dest / 'scripts').mkdir(exist_ok=True)
for name in ['inspect_four_traces.py', 'focus_trace.py', 'explain_stall.py',
             'stall_metrics.py', 'render_trace_report.py',
             'run_trace_analysis_logged.sh']:
    shutil.copy(Path('/tmp') / name, dest / 'scripts' / name)
metrics = json.loads(Path('/tmp/trace128-12k-f542-analysis/metrics.json').read_text())
trace_root = Path('/dockerdata/ukv-reap-20260921/trace128-12k-f542/engines/profile')
report = ['# 四卡第三步跨卡求和异常分析', '',
    '**确定的直接原因：第 1 号进程在提交本步显卡计算前，主机端创建缓存写回描述对象的一次调用停留了 65.565 毫秒。其他三张卡已进入求和，在等它。停顿底层原因仍需额外记录。**', '',
    '## 分析范围', '',
    f'- 原始记录目录：{trace_root}',
    '- 框架：vLLM，代表本次模型服务使用的推理框架。',
    '- 硬件：四张 NVIDIA H20-3e，记录中的实际设备号为 4、5、6、7，分别对应第 0、1、2、3 号进程。',
    '- 模型代码路径属于 DeepSeek-V4；原目录没有完整模型名称和启动参数，不能从目录名称补猜。',
    '- 工作负载：逐词生成；主机标注为 125 个请求、125 个词，部分显卡计算补齐至 128。',
    '- 主机记录包含四步，编号为 8、9、10、11；用户所指第三步对应编号 10。',
    '- 分析方式：每张卡的单份记录分别运行技能分析，再按共同时间坐标交叉核对。没有“关闭计算图用于定位代码、开启计算图用于测量性能”的两次采集。',
    '- 四份记录的时间基准相同；以下统一以第 0 号进程第三步主机标记开始为零点，单位均为毫秒。未把各进程各自步开始时间强行对齐。', '',
    '## 直接证据', '',
    '| 进程号 | 写回准备开始 | 写回准备耗时 | 提交本步计算 | 第一次求和开始 | 求和耗时 | 求和结束 |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for r in metrics:
    report.append('| ' + ' | '.join([str(r['rank'])]+[f'{r[k]:.3f}' for k in ['prepare_start_ms','prepare_dur_ms','graph_start_ms','reduce_start_ms','reduce_dur_ms','reduce_end_ms']]) + ' |')
report += ['',
    '第 1 号进程直到 84.598 毫秒才进入求和，四张卡在约 84.678 毫秒一起结束。第 0 号卡的 66.228 毫秒可以分成：等第 1 号卡到达的 66.148 毫秒，加上最后约 0.080 毫秒的共同完成区间。这里最后 0.080 毫秒仍包含同步开销，不能直接当成纯数据传输时间。', '',
    '## 停顿具体发生在哪', '',
    '提交模型计算之前，主机先准备各层的缓存写回资料，随后把这些资料装进逐层描述对象。本次长停顿发生在装进描述对象的过程中。', '',
    '代码对应关系：', '',
    '- [模型执行入口](../../vllm/v1/worker/gpu_model_runner.py#L5404)：先完成写回准备，随后才提交模型计算。',
    '- [写回准备函数](../../vllm/v1/unified_kv/worker_placement.py#L616)：`prepare_unified_kv_writeback_step` 代表逐步准备各层缓存写回描述资料。',
    '- [逐层对象创建位置](../../vllm/v1/unified_kv/worker_placement.py#L742)：`_PreparedWritebackLayer` 代表把缓存、后台工作线程、会话、页表资料等引用放在一起的描述对象。',
    '- [描述对象定义](../../vllm/v1/unified_kv/worker_placement.py#L520)：它是带字段名的元组，并不在构造时执行显卡计算。', '',
    '记录中的 `<string>(1): <lambda>` 代表 Python 自动生成的这种元组构造函数。通过记录中的父子调用编号可确认，它直接属于写回准备函数。四张卡第三步都构造了 21 个这类对象。第 1 号进程第 15 次构造从 18.581 毫秒持续到 84.147 毫秒，共 65.565 毫秒；剩下 20 次合计约 0.014 毫秒。', '',
    '更细的核对结果：', '',
    '- 原生写回资料准备调用在 17.025 到 18.525 毫秒运行，仅耗时 1.500 毫秒，在长停顿前已经返回。',
    '- 长构造调用内部唯一可见的基础对象创建调用仅耗时 0.2 微秒，在 18.582 毫秒前已返回。后面约 65.565 毫秒没有更细的可见子调用。',
    '- 该停顿区间，第 1 号卡没有任何计算核、拷贝或清零事件。',
    '- 第 1 号进程其余三步的写回准备分别耗时 3.379、3.348、3.614 毫秒；异常第三步为 69.485 毫秒。',
    '- 第 0、3 号进程第三步同一序号的对象构造也有约 0.201、0.225 毫秒的小停顿，第 2 号没有同样的大停顿。这个现象提示检查运行时或采集行为，但不能据此确认对象回收。', '',
    '因此，可以确定“哪个进程、提交计算前哪段主机工作、哪次对象构造覆盖了停顿”。现有记录没有线程调度、对象回收起止和主机原生调用栈，无法证明究竟是对象回收、性能采集回调开销还是操作系统调度暂停。调用的经过时间也不等于该调用一直占着处理器计算。', '',
    '## 为什么会记到跨卡求和里', '',
    '跨卡求和必须等各卡都到达，并确认对端数据已经可读。先到的卡会在显卡程序内部持续检查对端是否就绪，因此等待也算进这个显卡程序的执行时长。', '',
    '[跨卡求和实现](../../csrc/custom_all_reduce.cuh#L323)中的 `cross_device_reduce_2stage` 代表先分段求和、再收集结果的显卡程序；[开头的等待实现](../../csrc/custom_all_reduce.cuh#L200)会一直检查其他卡是否已进入。第三步的时间关系与这里的等待机制吻合，不能把 66 毫秒当成显卡之间传输数据本身需要的时间。', '',
    '第 0 号进程稍后在约 31.898 毫秒开始等待旧写回任务释放输入；这个等待开始晚于第一处求和，因此不能用它解释第 1 号进程尚未提交本步计算的前置停顿。', '',
    '## 显卡计算耗时表', '',
    '下表来自技能原始统计。每格为“累计毫秒（占比）”，占比的分母是本卡采集窗口内计算、拷贝、清零事件耗时之和，不是整段实际经过时间。各卡采集边界包含的计算数量略有不同，因此不要把累计总量的细小差异理解为完全相同工作量下的速度差异。', '',
    '| 工作内容 | 第 0 号卡 | 第 1 号卡 | 第 2 号卡 | 第 3 号卡 |',
    '| --- | ---: | ---: | ---: | ---: |',
    '| 混合专家计算 | 106.75（31.1%） | 105.72（36.0%） | 109.97（31.7%） | 108.17（31.0%） |',
    '| 跨卡求和，含等待 | 100.44（29.3%） | 52.91（18.0%） | 100.65（29.0%） | 106.94（30.7%） |',
    '| 分块低精度矩阵乘法 | 30.19（8.8%） | 29.61（10.1%） | 29.53（8.5%） | 29.18（8.4%） |',
    '| 稀疏注意力主要计算 | 19.08（5.6%） | 19.01（6.5%） | 19.43（5.6%） | 19.17（5.5%） |',
    '| 等远端缓存取回 | 17.47（5.1%） | 17.22（5.9%） | 16.98（4.9%） | 15.64（4.5%） |',
    '| 归一化准备中的矩阵计算 | 9.08（2.6%） | 9.02（3.1%） | 9.12（2.6%） | 9.07（2.6%） |',
    '| 注意力调度资料准备 | 5.06（1.5%） | 5.11（1.7%） | 5.17（1.5%） | 5.07（1.5%） |',
    '| 逐词分组量化 | 3.67（1.1%） | 3.65（1.2%） | 3.69（1.1%） | 3.68（1.1%） |',
    '| 激活与量化合并计算 | 隐藏，低于 1% | 3.40（1.2%） | 3.55（1.0%） | 3.53（1.0%） |',
    '| 注意力投影矩阵计算 | 隐藏，低于 1% | 3.34（1.1%） | 隐藏，低于 1% | 隐藏，低于 1% |', '',
    '四张卡都以专家计算和包含等待的跨卡求和为主要耗时。此次异常单独占第 0 号卡全部跨卡求和累计耗时的约 65.9%。', '',
    '## 并行执行机会表', '',
    '| 检查项 | 结果 | 对本次问题的含义 |',
    '| --- | --- | --- |',
    '| 四份单卡自动分析 | 都没有达到 1% 展示门槛的可靠建议 | 不据此声称不存在并行机会；更强的自动归因需要另一次可读代码路径的采集 |',
    '| 第三步第一处求和 | 等待第 1 号进程的主机前置准备 | 首先查清主机长停顿；直接调整显卡上的计算重叠不能使尚未提交的本步计算提前到达 |', '',
    '## 合并计算模式表', '',
    '| 自动目录线索 | 第 0 号卡关联计算占比 | 证据边界 |',
    '| --- | ---: | --- |',
    '| 把查询和键的归一化、位置编码、缓存写入及量化合并 | 12.1% | 自动工具按目录规则命中相关注意力和量化程序；这不是对本模型适用性的确认，也不能解释主机上的 65.565 毫秒停顿 |', '',
    '四份未经修改的自动三表报告另存为 `triage-rank0.txt` 至 `triage-rank3.txt`，其中包含精确显卡程序名称和映射位置。目录中关于外部改动是否仍开放的状态来自技能历史资料，本次没有重新验证，不作为现在状态的结论。', '',
    '## 下次采集如何补齐底层原因', '',
    '1. 在四个工作进程记录对象回收开始和结束。`gc.callbacks` 代表回收器的起止通知列表；只记时间、进程和回收代数，待采集结束再输出，检查是否覆盖 18.581 到 84.147 毫秒的区间。[Python 官方说明](https://docs.python.org/3.12/library/gc.html#gc.callbacks)',
    '2. 同时记录这段构造循环的实际经过时间和本线程占用处理器的时间。`time.thread_time_ns` 代表本线程实际消耗的处理器时间；若经过时间暴涨而线程处理器时间几乎不涨，需要继续看系统调度和阻塞等待，不能直接断定是哪一种。[Python 官方说明](https://docs.python.org/3.12/library/time.html#time.thread_time_ns)',
    '3. 相同负载交替采集开启、关闭调用栈记录的版本，判断是否是采集过程引入或放大停顿。`with_stack` 代表记录函数调用栈；本次四份记录均开启。官方说明调用栈和输入形状采集会带来额外开销。[PyTorch 官方说明](https://docs.pytorch.org/docs/2.14/profiler.html)', '',
    '这几项尚未在服务上执行；本次只分析已有记录，没有改动服务或模型实现。', '',
    '## 文件', '',
    '- `timeline.html`：可放大、悬停查看的四卡时间线。',
    '- `metrics.json`：精确的对齐时间和耗时。',
    '- `evidence.txt`：四卡主机调用与显卡时间核对结果。',
    '- `triage-rank0.txt` 至 `triage-rank3.txt`：原始技能三表报告。',
    '- 分析命令和完成状态追加在仓库根目录 `history_command`，它代表实际执行记录。', '']
(dest/'report.md').write_text('\n'.join(report))
(dest/'metrics.json').write_text(json.dumps(metrics,indent=2))
shutil.copy('/tmp/trace128-metrics.txt',dest/'evidence.txt')
for rank in range(4):
    shutil.copy(f'/tmp/trace128-triage-rank{rank}.txt',dest/f'triage-rank{rank}.txt')
html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>四卡第三步时间线</title>
<style>body{font:16px system-ui;margin:28px;color:#202d40}main{max-width:1300px;margin:auto}svg{width:100%;border:1px solid #ddd;background:#fafbfd}button,input{margin:8px}#details{min-height:40px}p{line-height:1.7}.key{display:inline-block;padding:8px;margin:3px;border-radius:4px}</style>
<main><h1>第 1 号进程提交计算前停顿，其他三张卡在求和里等它</h1>
<p>统一以第 0 号进程第三步开始为零点。橙色是主机写回准备，红色是其中一次对象构造覆盖的长停顿，蓝色是显卡求和（含等待）。四张卡几乎同时在 84.678 毫秒结束求和。</p>
<label>放大倍数 <input id="zoom" type="range" min="1" max="8" value="1" step="0.1"></label><label>查看起点（毫秒） <input id="start" type="range" min="0" max="85" value="0" step="0.1"></label><button id="reset">还原</button>
<svg id="chart" viewBox="0 0 1200 600"></svg><p id="details">悬停或点击色条可查看精确时间。</p>
<p>构造调用内基础对象创建只记录到 0.2 微秒；65.565 毫秒内没有更细子调用。尚不能由此确定对象回收、采集开销或调度暂停。</p><p><a href="report.md">完整报告</a></p>
<script>const rows=METRICS;const svg=document.getElementById('chart');const ns='http://www.w3.org/2000/svg';
function el(tag,attrs,text){const n=document.createElementNS(ns,tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;svg.appendChild(n);return n}
function draw(){svg.replaceChildren();const z=+document.getElementById('zoom').value,s=+document.getElementById('start').value,w=100/z;const x=t=>150+(t-s)/w*1020;
for(let i=0;i<=10;i++){const t=s+w*i/10;el('line',{x1:x(t),x2:x(t),y1:35,y2:570,stroke:'#dee4ed'});el('text',{x:x(t),y:22,'text-anchor':'middle','font-size':13},t.toFixed(1)+' 毫秒')}
rows.forEach((r,i)=>{const y=65+i*125;el('text',{x:12,y:y+12},'第 '+r.rank+' 号进程');el('text',{x:20,y:y+41,'font-size':13},'主机准备');el('text',{x:20,y:y+86,'font-size':13},'显卡求和');
function bar(a,d,yy,color,label){const left=Math.max(150,x(a)),right=Math.min(1170,x(a+d));if(right<150||left>1170||right<=left)return;const n=el('rect',{x:left,y:yy,width:Math.max(2,right-left),height:29,fill:color,rx:3,tabindex:0});const detail='第 '+r.rank+' 号进程，'+label+'：'+a.toFixed(6)+' → '+(a+d).toFixed(6)+' 毫秒，持续 '+d.toFixed(6)+' 毫秒';n.addEventListener('mouseenter',()=>document.getElementById('details').textContent=detail);n.addEventListener('click',()=>document.getElementById('details').textContent=detail);n.addEventListener('focus',()=>document.getElementById('details').textContent=detail);const title=document.createElementNS(ns,'title');title.textContent=detail;n.appendChild(title)}
bar(r.prepare_start_ms,r.prepare_dur_ms,y+20,'#eca650','主机写回准备');if(r.stall_start_ms!==undefined)bar(r.stall_start_ms,r.stall_dur_ms,y+20,'#d6555f','对象构造中的长停顿');bar(r.reduce_start_ms,r.reduce_dur_ms,y+65,'#3d80ca','跨卡求和，包含等待');});}
document.getElementById('zoom').oninput=draw;document.getElementById('start').oninput=draw;document.getElementById('reset').onclick=()=>{document.getElementById('zoom').value=1;document.getElementById('start').value=0;draw()};draw();</script></main></html>'''
(dest/'timeline.html').write_text(html.replace('METRICS',json.dumps(metrics)))
print(dest/'report.md')
