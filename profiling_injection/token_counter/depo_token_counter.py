"""Generated-token counter for DEPO (``DEPO --perf-counter tokens``).

vLLM's front end (``LLM`` / ``LLMEngine`` offline, ``AsyncLLM`` for ``vllm serve``) passes every engine
step's output through ``vllm.v1.engine.output_processor.OutputProcessor.process_outputs``. Each
``EngineCoreOutput`` in that call carries the token ids generated for one request in that step. This
module wraps that method, adds ``len(new_token_ids)`` to a per-process counter and lets a background
thread write the total to ``<DEPO_COUNTER_DIR>/tokens_count.<pid>`` every ``DEPO_TOKEN_FLUSH_MS`` ms
(default 50), atomically through ``.tmp`` + ``rename``. DEPO sums those files, the same way it sums the
CUPTI injection's ``kernels_count.<pid>`` files.

The patch is applied lazily, only when a process imports the output processor, so other Python
processes (vLLM's EngineCore workers, helper scripts) pay nothing beyond loading this file.

Use it through ``sitecustomize.py`` next to this file (DEPO puts this directory on ``PYTHONPATH`` and
sets ``DEPO_TOKEN_COUNTER=1``), or call ``install()`` from your own launcher.
"""

import atexit
import importlib.abc
import importlib.util
import os
import sys
import threading
import time

TARGET_MODULE = "vllm.v1.engine.output_processor"

_count = 0
_lock = threading.Lock()
_writer_started = False
_patched = False
_counter_dir = None
_flush_s = 0.05


def generated_tokens():
    """Tokens counted so far in this process."""
    return _count


def _write_atomic(path, value):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            f.write(str(value))
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _counter_path():
    return os.path.join(_counter_dir, "tokens_count.%d" % os.getpid())


def _flush():
    _write_atomic(_counter_path(), _count)


def _writer_loop():
    last = -1
    while True:
        time.sleep(_flush_s)
        value = _count
        if value != last:
            _write_atomic(_counter_path(), value)
            last = value


def _start_writer():
    global _writer_started
    with _lock:
        if _writer_started:
            return
        _writer_started = True
    threading.Thread(target=_writer_loop, name="depo-token-counter", daemon=True).start()
    atexit.register(_flush)


def _patch(module):
    global _patched
    cls = getattr(module, "OutputProcessor", None)
    if _patched or cls is None or not hasattr(cls, "process_outputs"):
        if cls is None:
            sys.stderr.write("[depo_token_counter] %s has no OutputProcessor; tokens are not counted\n" % TARGET_MODULE)
        return
    original = cls.process_outputs

    def process_outputs(self, engine_core_outputs, *args, **kwargs):
        global _count
        n = 0
        for out in engine_core_outputs:
            ids = out.new_token_ids
            if ids:
                n += len(ids)
        if n:
            # Only the thread running the engine loop calls this, so a plain += is enough;
            # the writer thread only reads the int.
            _count += n
            if not _writer_started:
                _start_writer()
        return original(self, engine_core_outputs, *args, **kwargs)

    process_outputs.__wrapped__ = original
    cls.process_outputs = process_outputs
    _patched = True
    sys.stderr.write("[depo_token_counter] counting generated tokens in pid %d -> %s\n" % (os.getpid(), _counter_path()))


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET_MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader)
                return spec
        return None


def install(counter_dir=None, flush_ms=None):
    """Count generated tokens in this process once vLLM's output processor is imported."""
    global _counter_dir, _flush_s
    _counter_dir = counter_dir or os.environ.get("DEPO_COUNTER_DIR") or os.getcwd()
    ms = flush_ms if flush_ms is not None else os.environ.get("DEPO_TOKEN_FLUSH_MS", "50")
    try:
        _flush_s = max(float(ms), 1.0) / 1000.0
    except ValueError:
        _flush_s = 0.05
    module = sys.modules.get(TARGET_MODULE)
    if module is not None:
        _patch(module)
        return
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
