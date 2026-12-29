"""Diagnostics only: shrink persistent GEMM grids around SMCUT_RESERVE
resident CTAs (one SM each).

Per vLLM GPU worker, after its device is bound:
- DeepGEMM num_sms = (SMs - reserve) rounded down to even (DeepGEMM asserts
  an even count).
- cuBLAS SM target = SMs - SMCUT_CUBLAS_FACTOR * reserve (default factor 2:
  nvjet kernels launch 2-CTA clusters, and each occupied SM also strands its
  cluster partner). Applied to the cuBLAS handle of every thread that runs
  the model, and to cublasLt through torch's SM carveout.
- The DSA indexer sizes DeepGEMM's paged-MQA schedule metadata from the SM
  count, which DeepGEMM checks against its own num_sms, so the indexer
  module's num_compute_units reports DeepGEMM's num_sms.
Marlin MoE is handled by smcut_shim.so (LD_PRELOAD, SMCUT_MARLIN_RESERVE).
"""
import ctypes
import importlib.abc
import importlib.machinery
import os
import sys
import threading

# The resident peer-fetch CTAs live on the producer's GPUs only.
_RESERVE = (0 if os.environ.get('UNIFIED_KV_ROLE') == 'consumer'
            else int(os.environ.get('SMCUT_RESERVE', '0') or 0))
_CUBLAS_FACTOR = int(os.environ.get('SMCUT_CUBLAS_FACTOR', '2') or 0)
_WORKER = 'vllm.v1.worker.gpu_worker'
_INDEXER = 'vllm.v1.attention.backends.mla.indexer'
_threads = set()
_cublas = None


def _log(msg):
    print(f'[smcut] pid={os.getpid()} {msg}', file=sys.stderr, flush=True)


def _cublas_lib():
    global _cublas
    if _cublas is None:
        with open('/proc/self/maps') as maps:
            paths = {line.split()[-1] for line in maps if 'libcublas.so' in line}
        path = next(p for p in sorted(paths) if 'libcublasLt' not in p)
        _cublas = ctypes.CDLL(path)
    return _cublas


def _cublas_target(total):
    return total - _CUBLAS_FACTOR * _RESERVE if _CUBLAS_FACTOR > 0 else 0


def _set_thread_cublas(total):
    ident = threading.get_ident()
    if ident in _threads or _CUBLAS_FACTOR <= 0:
        return
    import torch
    handle = ctypes.c_void_p(torch.cuda.current_blas_handle())
    rc = _cublas_lib().cublasSetSmCountTarget(handle, ctypes.c_int(_cublas_target(total)))
    _threads.add(ident)
    _log(f'thread={ident} cublasSetSmCountTarget({_cublas_target(total)}) rc={rc}')


def _apply():
    import torch
    device = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(device).multi_processor_count
    parts = [f'device={device} total_sms={total} reserve={_RESERVE}']
    if _CUBLAS_FACTOR > 0:
        torch._C._set_sm_carveout_experimental(total - _cublas_target(total))
        parts.append(f'cublaslt_carveout={total - _cublas_target(total)}')
    if os.environ.get('SMCUT_DEEP_GEMM', '1') == '1':
        try:
            from vllm.utils import deep_gemm
            if deep_gemm.has_deep_gemm():
                deep_gemm.set_num_sms((total - _RESERVE) & ~1)
                parts.append(f'deep_gemm_num_sms={deep_gemm.get_num_sms()}')
        except Exception as e:  # noqa: BLE001
            parts.append(f'deep_gemm_error={e!r}')
    _log(' '.join(parts))
    _set_thread_cublas(total)
    return total


def _patch_indexer(module):
    original = module.num_compute_units

    def num_compute_units(device_id=0):
        from vllm.utils import deep_gemm
        if os.environ.get('SMCUT_DEEP_GEMM', '1') == '1' and deep_gemm.has_deep_gemm():
            sms = deep_gemm.get_num_sms()
            _log(f'indexer num_compute_units -> deep_gemm num_sms {sms}')
            return sms
        return original(device_id)

    module.num_compute_units = num_compute_units


def _patch_worker(module):
    worker_cls = module.Worker
    init_device = worker_cls.init_device
    execute_model = worker_cls.execute_model
    state = {}

    def patched_init_device(self, *args, **kwargs):
        result = init_device(self, *args, **kwargs)
        state['total'] = _apply()
        return result

    def patched_execute_model(self, *args, **kwargs):
        if 'total' in state:
            _set_thread_cublas(state['total'])
        return execute_model(self, *args, **kwargs)

    worker_cls.init_device = patched_init_device
    worker_cls.execute_model = patched_execute_model


class _Finder(importlib.abc.MetaPathFinder):
    _patches = {_WORKER: _patch_worker, _INDEXER: _patch_indexer}

    def find_spec(self, name, path, target=None):
        patch = self._patches.get(name)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def patched_exec(module, _exec=exec_module, _patch=patch):
            _exec(module)
            _patch(module)

        spec.loader.exec_module = patched_exec
        return spec


if _RESERVE > 0:
    sys.meta_path.insert(0, _Finder())
