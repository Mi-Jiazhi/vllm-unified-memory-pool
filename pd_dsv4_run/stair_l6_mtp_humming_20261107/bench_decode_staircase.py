"""Staircase decode benchmark: D's output throughput and ITL at every decode batch size of a PD deployment.

Every request is one long prompt: a shared prefix (``--shared-prefix-tokens``, a multiple of the 16384-token prefix
retention interval so P keeps a sliding-window checkpoint on its edge) plus a short unique suffix. After the warm-up P
serves the prefix from its cache and computes only the suffix, while the KV of the whole prompt still travels P -> D.
D must run without a prefix cache (``D_NO_PREFIX_CACHE=1``) so every request holds its own copy of that KV.

Requests enter D one group at a time (``--group-size``, default one per D engine, i.e. 1 for TP8 and the DP size for
attention DP). The next group is sent only after the current plateau was measured: once every request of the group
streams its first token, the driver skips ``--skip-steps`` decode steps, measures the next ``--measure-steps`` steps
of the group, and sends the next group only if it is predicted to keep every D engine at or below
``--kv-threshold``. All requests use ``ignore_eos`` and a ``max_tokens`` far beyond the run, so the batch only grows;
at the end every stream is closed (D aborts them) and the driver waits for D to drain.

The run is valid only if neither D nor P preempted a request between the baseline taken before the warm-up and the
drain (exit code 3 otherwise).

Outputs in ``--out``: ``warmup.json`` (prefix-hit checks), ``plateaus.jsonl`` (window edges and D / P metric
snapshots per plateau), ``requests.jsonl`` (per-request chunk times and cumulative token counts), ``run.json``, and
``summary.json`` / ``curve.csv`` from ``analyze_decode_staircase.py`` (run it alone with ``--plot`` for ``curve.png``).
"""

import argparse
import asyncio
import json
import math
import re
import signal
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

import aiohttp
import numpy as np
from analyze_decode_staircase import analyze

TOKEN_LOW, TOKEN_HIGH = 1000, 91000
WARMUP_INDEX = 1_000_000
WARMUP_MAX_TOKENS = 8
POLL_S = 0.02
EXIT_INVALID = 3
EXIT_INTERRUPTED = 130
RUNNING = 'vllm:num_requests_running'
WAITING = 'vllm:num_requests_waiting'
KV_USAGE = 'vllm:kv_cache_usage_perc'
GENERATED = 'vllm:generation_tokens_total'
PREEMPTIONS = 'vllm:num_preemptions_total'
BY_SOURCE = 'vllm:prompt_tokens_by_source_total'
SOURCES = ('local_compute', 'local_cache_hit', 'external_kv_transfer')
SPEC_DECODE = 'vllm:spec_decode'
SERIES = (RUNNING, WAITING, KV_USAGE, GENERATED, PREEMPTIONS, BY_SOURCE, SPEC_DECODE)
ENGINE_LABEL = re.compile(r'engine="([^"]*)"')
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class RunStop(Exception):
    """Ends the staircase early; the message becomes ``stop_reason``."""


def scrape(url: str, timeout: float = 5.0) -> Dict[str, float]:
    try:
        with OPENER.open(url, timeout=timeout) as response:
            body = response.read().decode('utf-8', 'replace')
    except (urllib.error.URLError, TimeoutError, OSError):
        return {}
    sample: Dict[str, float] = {}
    for line in body.splitlines():
        if not line.startswith(SERIES):
            continue
        name, _, value = line.rpartition(' ')
        try:
            sample[name.strip()] = float(value)
        except ValueError:
            continue
    return sample


def total(sample: Dict[str, float], name: str, **labels: str) -> Optional[float]:
    """Sum of every series of ``name`` whose labels include ``labels`` (None when absent)."""
    found: Optional[float] = None
    for key, value in sample.items():
        base, _, rest = key.partition('{')
        if base == name and all(f'{label}="{want}"' in rest for label, want in labels.items()):
            found = (found or 0.0) + value
    return found


def by_engine(sample: Dict[str, float], name: str) -> Dict[str, float]:
    """``name`` per vLLM engine label (one engine for TP, one per rank for attention DP)."""
    out: Dict[str, float] = {}
    for key, value in sample.items():
        base, _, rest = key.partition('{')
        if base != name:
            continue
        match = ENGINE_LABEL.search(rest)
        engine = match.group(1) if match else '0'
        out[engine] = out.get(engine, 0.0) + value
    return out


def _delta(after: Dict[str, float], before: Dict[str, float], name: str, **labels: str) -> Optional[float]:
    a, b = total(before, name, **labels), total(after, name, **labels)
    return None if a is None or b is None else b - a


async def snapshot(url: Optional[str]) -> Dict[str, Any]:
    """Metrics of ``url`` stamped with the midpoint of the scrape (scraped off the event loop)."""
    if not url:
        return {'sample': {}, 'mono': time.monotonic()}
    start = time.monotonic()
    sample = await asyncio.to_thread(scrape, url)
    return {'sample': sample, 'mono': (start + time.monotonic()) / 2}


async def wait_idle(url: str, timeout: float) -> bool:
    """True once D reports no running or waiting request; False on timeout or when D stops answering."""
    deadline = time.monotonic() + timeout
    failures = 0
    while time.monotonic() < deadline:
        sample = await asyncio.to_thread(scrape, url)
        if not sample:
            failures += 1
            if failures >= 5:
                return False
        elif (total(sample, RUNNING) or 0.0) + (total(sample, WAITING) or 0.0) == 0:
            return True
        await asyncio.sleep(1.0)
    return False


class Prompts:
    """Token-id prompts: one shared prefix plus a per-request suffix from ``default_rng([seed, index])``."""

    def __init__(self, args: argparse.Namespace) -> None:
        if args.text_file:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
            ids = tokenizer(Path(args.text_file).read_text(encoding='utf-8'), add_special_tokens=False).input_ids
            if not ids:
                raise SystemExit(f'{args.text_file} tokenizes to nothing')
            prefix = (ids * -(-args.shared_prefix_tokens // len(ids)))[: args.shared_prefix_tokens]
        else:
            rng = np.random.default_rng(args.seed)
            prefix = rng.integers(TOKEN_LOW, TOKEN_HIGH, size=args.shared_prefix_tokens).tolist()
        self.prefix_json = json.dumps(prefix, separators=(',', ':')).encode()
        self.seed = args.seed
        self.suffix_tokens = args.unique_suffix_tokens
        self.model = json.dumps(args.model).encode()
        self.prompt_tokens = args.shared_prefix_tokens + args.unique_suffix_tokens

    def body(self, index: int, max_tokens: int) -> bytes:
        rng = np.random.default_rng([self.seed, index])
        suffix = json.dumps(
            rng.integers(TOKEN_LOW, TOKEN_HIGH, size=self.suffix_tokens).tolist(), separators=(',', ':')
        )
        return (
            b'{"model":'
            + self.model
            + b',"prompt":'
            + self.prefix_json[:-1]
            + b','
            + suffix[1:].encode()
            + b',"max_tokens":'
            + str(max_tokens).encode()
            + b',"ignore_eos":true,"temperature":0,"stream":true,'
            + b'"stream_options":{"include_usage":true,"continuous_usage_stats":true}}'
        )


class Stream:
    """One streaming request: the monotonic time of every content chunk and the cumulative tokens it brought."""

    def __init__(self, index: int, group: int) -> None:
        self.index = index
        self.group = group
        self.t_send: Optional[float] = None
        self.times: List[float] = []
        self.tokens: List[int] = []
        self.prompt_tokens: Optional[int] = None
        self.finish_reason: Optional[str] = None
        self.error: Optional[str] = None
        self.ended = False
        self.cancelled = False

    @property
    def generated(self) -> int:
        return self.tokens[-1] if self.tokens else 0

    def record(self, mono0: float) -> Dict[str, Any]:
        return {
            'index': self.index,
            'group': self.group,
            't_send': None if self.t_send is None else round(self.t_send - mono0, 4),
            'prompt_tokens': self.prompt_tokens,
            'times': [round(t - mono0, 4) for t in self.times],
            'tokens': self.tokens,
            'finish_reason': self.finish_reason,
            'error': self.error,
            'cancelled': self.cancelled,
        }


async def _sse_lines(content: aiohttp.StreamReader) -> AsyncIterator[bytes]:
    # Unbounded, unlike StreamReader.readline: for a few random-token prompts the detokenizer emits a ~1 MB chunk.
    buffer = b''
    async for data in content.iter_any():
        buffer += data
        if b'\n' not in data:
            continue
        *lines, buffer = buffer.split(b'\n')
        for line in lines:
            yield line.rstrip(b'\r')
    if buffer:
        yield buffer


async def run_stream(session: aiohttp.ClientSession, url: str, body: bytes, stream: Stream) -> None:
    stream.t_send = time.monotonic()
    try:
        async with session.post(url, data=body, headers={'Content-Type': 'application/json'}) as response:
            if response.status != 200:
                stream.error = f'HTTP {response.status}: {(await response.text())[:300]}'
                return
            async for line in _sse_lines(response.content):
                if not line.startswith(b'data: ') or line.startswith(b'data: [DONE]'):
                    continue
                now = time.monotonic()
                data = json.loads(line[6:])
                usage = data.get('usage') or {}
                if usage.get('prompt_tokens') is not None:
                    stream.prompt_tokens = usage['prompt_tokens']
                choices = data.get('choices') or []
                if not choices:
                    continue
                if choices[0].get('finish_reason'):
                    stream.finish_reason = choices[0]['finish_reason']
                count = usage.get('completion_tokens')
                if count is None:
                    count = stream.generated + 1
                if count > stream.generated:
                    stream.times.append(now)
                    stream.tokens.append(count)
    except asyncio.CancelledError:
        stream.cancelled = True
        raise
    except Exception as exc:  # recorded on the stream; the staircase loop turns it into the stop reason
        stream.error = f'{type(exc).__name__}: {str(exc)[:300]}'
    finally:
        stream.ended = not stream.cancelled


def _check(streams: List[Stream]) -> None:
    for stream in streams:
        if stream.error:
            raise RunStop(f'request {stream.index} failed: {stream.error}')
        if stream.ended:
            raise RunStop(
                f'request {stream.index} ended on its own after {stream.generated} tokens '
                f'(finish_reason={stream.finish_reason}); raise --max-tokens'
            )


async def wait_until(pred: Callable[[], bool], streams: List[Stream], timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while True:
        _check(streams)
        if pred():
            return
        if time.monotonic() > deadline:
            raise RunStop(f'timed out after {timeout:.0f} s waiting for {what}')
        await asyncio.sleep(POLL_S)


def _by_source(after: Dict[str, float], before: Dict[str, float]) -> Dict[str, Optional[float]]:
    return {source: _delta(after, before, BY_SOURCE, source=source) for source in SOURCES}


async def warmup(
    session: aiohttp.ClientSession, args: argparse.Namespace, prompts: Prompts, url: str
) -> Dict[str, Any]:
    """Prefill the shared prefix on P once, then check that a second prompt only computes its suffix on P and has
    no local prefix hit on D."""
    result: Dict[str, Any] = {}
    for offset, label in enumerate(('cold', 'hit_check')):
        d0, p0 = await asyncio.gather(snapshot(args.decode_metrics), snapshot(args.prefill_metrics))
        stream = Stream(WARMUP_INDEX + offset, group=0)
        await run_stream(session, url, prompts.body(stream.index, WARMUP_MAX_TOKENS), stream)
        if stream.error or not stream.tokens:
            raise RunStop(f'warm-up request {label} failed: {stream.error or "no tokens"}')
        # Counters reach /metrics from the frontend's stats loop shortly after the request finishes.
        await asyncio.sleep(2.0)
        d1, p1 = await asyncio.gather(snapshot(args.decode_metrics), snapshot(args.prefill_metrics))
        result[label] = {
            'ttft_s': stream.times[0] - stream.t_send,
            'latency_s': stream.times[-1] - stream.t_send,
            'prompt_tokens': stream.prompt_tokens,
            'completion_tokens': stream.generated,
            'prefill_tokens_by_source': _by_source(p1['sample'], p0['sample']),
            'decode_tokens_by_source': _by_source(d1['sample'], d0['sample']),
        }
    hit = result['hit_check']
    p_compute = hit['prefill_tokens_by_source']['local_compute']
    d_local = hit['decode_tokens_by_source']['local_cache_hit']
    result['checks'] = {
        'p_local_compute_tokens': p_compute,
        'p_prefix_hit_ok': p_compute is not None and p_compute <= args.unique_suffix_tokens + args.p_compute_slack,
        'd_local_cache_hit_tokens': d_local,
        'd_no_local_hit_ok': d_local == 0,
        'd_external_kv_tokens': hit['decode_tokens_by_source']['external_kv_transfer'],
    }
    return result


def predict_next(
    pre: Dict[str, float], admitted: Dict[str, float], now: Dict[str, float], group_size: int
) -> Optional[float]:
    """Busiest engine's KV usage after one more group, from the per-request usage step the last group caused."""
    usage_pre, usage_admitted, usage_now = (
        by_engine(pre, KV_USAGE),
        by_engine(admitted, KV_USAGE),
        by_engine(now, KV_USAGE),
    )
    running_pre, running_admitted = by_engine(pre, RUNNING), by_engine(admitted, RUNNING)
    steps = []
    for engine, usage in usage_admitted.items():
        joined = running_admitted.get(engine, 0.0) - running_pre.get(engine, 0.0)
        if joined > 0:
            steps.append((usage - usage_pre.get(engine, 0.0)) / joined)
    if not steps or not usage_now:
        return None
    return max(usage_now.values()) + max(steps) * math.ceil(group_size / len(usage_now))


async def staircase(
    session: aiohttp.ClientSession,
    args: argparse.Namespace,
    prompts: Prompts,
    url: str,
    streams: List[Stream],
    tasks: List[asyncio.Task],
    run: Dict[str, Any],
    mono0: float,
) -> str:
    """Grow D's batch one group per plateau; return why it stopped."""
    baseline = run['baseline_samples']
    started = time.monotonic()
    plateau = 0
    with (Path(args.out) / 'plateaus.jsonl').open('w', encoding='utf-8') as sink:
        while True:
            group_size = run['group_size']
            if len(streams) + group_size > args.max_running:
                return f'max_running {args.max_running} reached'
            if time.monotonic() - started > args.max_seconds:
                return f'max_seconds {args.max_seconds:.0f} reached'
            plateau += 1
            pre = await snapshot(args.decode_metrics)
            group = [Stream(len(streams) + offset, plateau) for offset in range(group_size)]
            dispatch = time.monotonic()
            for stream in group:
                streams.append(stream)
                body = prompts.body(stream.index, args.max_tokens)
                task = asyncio.create_task(run_stream(session, url, body, stream))
                task._staircase_stream = stream  # type: ignore[attr-defined]
                tasks.append(task)
            # A single hung PD transfer must not stall the whole staircase: keep
            # streams that already produced tokens, cancel/resubmit the rest.
            admit_deadline = time.monotonic() + args.admit_timeout
            soft_timeout = min(60.0, args.admit_timeout)
            while not all(s.tokens for s in group):
                _check(streams)
                if time.monotonic() > admit_deadline:
                    raise RunStop(f'timed out after {args.admit_timeout:.0f} s waiting for plateau {plateau} to be admitted')
                stuck = [s for s in group if not s.tokens]
                peers_ok = any(s.tokens for s in group)
                oldest_stuck = min((s.t_send for s in stuck if s.t_send is not None), default=None)
                if peers_ok and oldest_stuck is not None and time.monotonic() - oldest_stuck >= soft_timeout:
                    for stream in stuck:
                        for task in list(tasks):
                            if not task.done() and getattr(task, '_staircase_stream', None) is stream:
                                task.cancel()
                        streams.remove(stream)
                        group.remove(stream)
                        replacement = Stream(stream.index, plateau)
                        group.append(replacement)
                        streams.append(replacement)
                        body = prompts.body(replacement.index, args.max_tokens)
                        task = asyncio.create_task(run_stream(session, url, body, replacement))
                        task._staircase_stream = replacement  # type: ignore[attr-defined]
                        tasks.append(task)
                        print(
                            f'plateau {plateau}: resubmitting stuck request {stream.index} after {soft_timeout:.0f}s',
                            flush=True,
                        )
                    soft_timeout = min(soft_timeout * 1.5, args.admit_timeout)
                await asyncio.sleep(POLL_S)
            admitted = time.monotonic()
            await wait_until(
                lambda: min(s.generated for s in group) >= args.skip_steps,
                streams,
                args.plateau_timeout,
                f'plateau {plateau} to pass {args.skip_steps} steps',
            )
            d0, p0 = await asyncio.gather(snapshot(args.decode_metrics), snapshot(args.prefill_metrics))
            target = min(s.generated for s in group) + args.measure_steps
            await wait_until(
                lambda: min(s.generated for s in group) >= target,
                streams,
                args.plateau_timeout,
                f'plateau {plateau} to measure {args.measure_steps} steps',
            )
            d1, p1 = await asyncio.gather(snapshot(args.decode_metrics), snapshot(args.prefill_metrics))
            d_preempted = _delta(d1['sample'], baseline['decode'], PREEMPTIONS)
            p_preempted = _delta(p1['sample'], baseline['prefill'], PREEMPTIONS) if args.prefill_metrics else 0.0
            predicted = predict_next(pre['sample'], d0['sample'], d1['sample'], group_size)
            usage_now = by_engine(d1['sample'], KV_USAGE)
            record = {
                'plateau': plateau,
                'group_size': group_size,
                'requests': len(streams),
                'dispatch': dispatch - mono0,
                'admitted': admitted - mono0,
                'window': [d0['mono'] - mono0, d1['mono'] - mono0],
                'server': {
                    'span_s': d1['mono'] - d0['mono'],
                    'generation_tokens_delta': _delta(d1['sample'], d0['sample'], GENERATED),
                    'running_by_engine': by_engine(d1['sample'], RUNNING),
                    'kv_usage_by_engine': usage_now,
                    'kv_usage_before_dispatch_by_engine': by_engine(pre['sample'], KV_USAGE),
                    'kv_usage_after_admit_by_engine': by_engine(d0['sample'], KV_USAGE),
                    'waiting': total(d1['sample'], WAITING),
                    'd_preemptions_since_baseline': d_preempted,
                    'p_preemptions_since_baseline': p_preempted,
                    'p_local_compute_in_window': _delta(p1['sample'], p0['sample'], BY_SOURCE, source='local_compute'),
                },
                'next_group_predicted_kv_max': predicted,
            }
            sink.write(json.dumps(record) + '\n')
            sink.flush()
            server = record['server']
            span = server['span_s']
            rate = server['generation_tokens_delta'] / span if server['generation_tokens_delta'] and span > 0 else 0.0
            running = sum(server['running_by_engine'].values())
            print(
                f'plateau {plateau}: batch {len(streams)} (D running {running:.0f}, busiest engine '
                f'{max(server["running_by_engine"].values(), default=0):.0f}) kv max {max(usage_now.values(), default=0):.3f} '
                f'rate {rate:.0f} tok/s step {running / rate * 1000 if rate else 0:.1f} ms '
                f'admit {admitted - dispatch:.2f} s next kv {predicted if predicted is not None else float("nan"):.3f}',
                flush=True,
            )
            if (d_preempted or 0) > 0 or (p_preempted or 0) > 0:
                return f'preemption (decode +{d_preempted or 0:.0f}, prefill +{p_preempted or 0:.0f})'
            if len(streams) in args.profile_at:
                await profile_decode(session, args, streams)
            if usage_now and max(usage_now.values()) >= args.kv_threshold:
                return f'kv_threshold: busiest engine at {max(usage_now.values()):.3f}'
            if predicted is not None and predicted > args.kv_threshold:
                return f'kv_threshold: next group would take the busiest engine to {predicted:.3f}'


async def profile_decode(session: aiohttp.ClientSession, args: argparse.Namespace, streams: List[Stream]) -> None:
    """Trigger D's torch profiler at the current batch and hold the batch while it records and dumps the trace.

    The profiler stops itself after max_iterations but stays active until /stop_profile, which a later
    /start_profile needs.
    """
    base = args.decode_metrics.rsplit('/metrics', 1)[0]
    async with session.post(f'{base}/start_profile') as response:
        if response.status != 200:
            raise RunStop(f'POST {base}/start_profile failed: HTTP {response.status}')
    print(f'profile: started on D at batch {len(streams)}; holding {args.profile_hold:.0f} s', flush=True)
    deadline = time.monotonic() + args.profile_hold
    while time.monotonic() < deadline:
        _check(streams)
        await asyncio.sleep(POLL_S)
    async with session.post(f'{base}/stop_profile') as response:
        if response.status != 200:
            raise RunStop(f'POST {base}/stop_profile failed: HTTP {response.status}')


async def main_async(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists():
        raise SystemExit(f'{out} already holds a run')
    url = f'{args.url.rstrip("/")}/v1/completions'
    prompts = Prompts(args)
    mono0, wall0 = time.monotonic(), time.time()
    run: Dict[str, Any] = {'args': vars(args), 'wall0': wall0, 'prompt_tokens': prompts.prompt_tokens}
    streams: List[Stream] = []
    tasks: List[asyncio.Task] = []
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=3600)
    try:
        if not await wait_idle(args.decode_metrics, 300):
            raise SystemExit('D did not report an idle engine (running + waiting = 0) within 300 s')
        d_base, p_base = await asyncio.gather(snapshot(args.decode_metrics), snapshot(args.prefill_metrics))
        run['baseline_samples'] = {'decode': d_base['sample'], 'prefill': p_base['sample']}
        engines = sorted(by_engine(d_base['sample'], KV_USAGE)) or ['0']
        run['engines'] = engines
        run['group_size'] = args.group_size or len(engines)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout, trust_env=False) as session:
            try:
                warm = await warmup(session, args, prompts, url)
                (out / 'warmup.json').write_text(json.dumps(warm, indent=2), encoding='utf-8')
                print(f'warm-up checks: {json.dumps(warm["checks"])}', flush=True)
                if args.require_prefix_checks and not (
                    warm['checks']['p_prefix_hit_ok'] and warm['checks']['d_no_local_hit_ok']
                ):
                    raise RunStop('prefix checks failed (see warmup.json)')
                run['stop_reason'] = await staircase(session, args, prompts, url, streams, tasks, run, mono0)
            except RunStop as stop:
                run['stop_reason'] = str(stop)
            except asyncio.CancelledError:
                run['stop_reason'] = 'interrupted'
            finally:
                run['stop_mono'] = time.monotonic() - mono0
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        with (out / 'requests.jsonl').open('w', encoding='utf-8') as sink:
            for stream in streams:
                sink.write(json.dumps(stream.record(mono0)) + '\n')
        if 'baseline_samples' in run:
            run['drained'] = await wait_idle(args.decode_metrics, args.drain_timeout)
            d_end, p_end = await asyncio.gather(snapshot(args.decode_metrics), snapshot(args.prefill_metrics))
            base = run.pop('baseline_samples')
            run['preemptions'] = {
                'decode': _delta(d_end['sample'], base['decode'], PREEMPTIONS),
                'prefill': _delta(p_end['sample'], base['prefill'], PREEMPTIONS) if args.prefill_metrics else 0.0,
            }
            run['d_local_cache_hit_tokens'] = _delta(
                d_end['sample'], base['decode'], BY_SOURCE, source='local_cache_hit'
            )
        (out / 'run.json').write_text(json.dumps(run, indent=2), encoding='utf-8')
    summary = analyze(out)
    if not summary['valid']:
        (out / 'INVALID').write_text('\n'.join(summary['invalid_reasons']) + '\n', encoding='utf-8')
        return EXIT_INVALID
    return EXIT_INTERRUPTED if run.get('stop_reason') == 'interrupted' else 0


async def _main_with_signals(args: argparse.Namespace) -> int:
    # The orchestrator tears down with SIGTERM to the whole process group: finish the run's bookkeeping instead.
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, task.cancel)
    try:
        return await main_async(args)
    except asyncio.CancelledError:
        return EXIT_INTERRUPTED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default='http://127.0.0.1:8192', help='PD proxy base URL')
    parser.add_argument('--model', default='dsv4-pro', help='served model name')
    parser.add_argument('--decode-metrics', required=True, help='D /metrics URL')
    parser.add_argument('--prefill-metrics', help='P /metrics URL (prefix-hit and preemption checks)')
    parser.add_argument('--shared-prefix-tokens', type=int, default=81920)
    parser.add_argument('--unique-suffix-tokens', type=int, default=128)
    parser.add_argument('--text-file', help='tokenize this text (repeated) as the shared prefix instead of random ids')
    parser.add_argument('--tokenizer', help='tokenizer path for --text-file')
    parser.add_argument('--seed', type=int, default=20261027)
    parser.add_argument('--group-size', type=int, default=0, help='requests per plateau step; 0 = one per D engine')
    parser.add_argument('--kv-threshold', type=float, default=0.9, help='max KV usage of any D engine')
    parser.add_argument('--skip-steps', type=int, default=16, help='decode steps skipped after a group is admitted')
    parser.add_argument('--measure-steps', type=int, default=128, help='decode steps measured per plateau')
    parser.add_argument('--max-tokens', type=int, default=32768, help="must exceed every request's run length")
    parser.add_argument('--max-running', type=int, default=256, help='stop before exceeding this many requests')
    parser.add_argument('--max-seconds', type=float, default=3600.0, help='stop adding groups after this long')
    parser.add_argument('--admit-timeout', type=float, default=900.0)
    parser.add_argument('--plateau-timeout', type=float, default=900.0)
    parser.add_argument('--drain-timeout', type=float, default=300.0)
    parser.add_argument(
        '--p-compute-slack', type=int, default=4096, help='P may compute this many tokens beyond the unique suffix'
    )
    parser.add_argument('--require-prefix-checks', action='store_true', help='stop when a warm-up check fails')
    parser.add_argument(
        '--profile-at',
        type=lambda s: sorted({int(x) for x in s.split(',') if x}),
        default=[],
        help='comma-separated batch sizes at which to POST /start_profile to D (needs D_PROFILER_DIR on D)',
    )
    parser.add_argument('--profile-hold', type=float, default=90.0, help='seconds to hold the batch per profile')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.shared_prefix_tokens < 1 or args.unique_suffix_tokens < 1:
        parser.error('--shared-prefix-tokens and --unique-suffix-tokens must be positive')
    if args.text_file and not args.tokenizer:
        parser.error('--text-file needs --tokenizer')
    sys.exit(asyncio.run(_main_with_signals(args)))


if __name__ == '__main__':
    main()
