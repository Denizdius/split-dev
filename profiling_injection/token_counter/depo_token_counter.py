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

With ``DEPO_PROMPT_STATE=1`` (DEPO's decode-only windows) it also writes ``prompt_state.<pid>``:
"<prompt tokens of requests that produced their first token> <requests in flight> <prefill seconds>
<prompt tokens> <generated tokens of finished requests>". DEPO uses it to tell prefill (requests in flight,
no new tokens) from idle time (no requests) and to measure prefill speed. Prefill seconds are the engine
steps that end with a first token, from the previous step with tokens, or from when the first request was
added if the engine was idle.

With ``DEPO_DECODE_STEPS=1`` as well (DEPO's load-corrected speed) it writes ``decode_steps.<pid>``: one
line "<running requests> <steps> <seconds>" per number of running requests, cumulative. Only steps that
purely decoded count: a step in which a request got its first token and the steps right before and after
it are left out. Step times are differences of the engine's own timestamps.

With ``DEPO_PHASE_STEPS=1`` (DEPO's ``--phase-aware``) vLLM's engine process also writes ``phase_steps.<pid>``:
"<prefill seconds> <prompt tokens> <decode seconds> <decode steps> <running requests summed over the decode
steps>", cumulative. It wraps vLLM's
``Scheduler``, which knows what every step contains, so a long prompt split over several steps, or mixed
with requests that already generate, is recognised as prefill.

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
import weakref

TARGET_MODULE = "vllm.v1.engine.output_processor"
SCHEDULER_MODULE = "vllm.v1.core.sched.scheduler"
PREFILL_SHARE = 0.1  # a step with more than this share of prompt tokens is a prefill step
NO_PHASES = (0.0, 0, 0.0, 0, 0)

_count = 0
_lock = threading.Lock()
_writer_started = False
_patched = False
_counter_dir = None
_flush_s = 0.05
_prompt_state = False
_prefill = (0, 0.0)  # prompt tokens and engine seconds of completed prefills
_finished = (0, 0)  # prompt and generated tokens of finished requests
_request_tokens = {}  # request id -> tokens so far
_busy_since = 0.0  # when the first request arrived after the engine was idle
_step = (0.0, 0.0, False)  # engine step in progress: timestamp, start, already counted as prefill
_processors = weakref.WeakSet()
_decode_steps = False
_steps = {}  # running requests -> (steps, seconds)
_phase_steps = False
_phases = NO_PHASES  # prefill seconds, prompt tokens, decode seconds, decode steps, their running requests
_step_start = None  # when the engine step in progress started; None = idle
_recent = []  # last two engine steps: [timestamp, running requests, had a first token]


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


def _prompt_state_text():
    in_flight = sum(len(p.request_states) for p in list(_processors))
    return "%d %d %.6f %d %d" % (_prefill[0], in_flight, _prefill[1], *_finished)


def _flush():
    _write_atomic(_counter_path(), _count)


def _writer_loop():
    last = -1
    last_state = None
    last_steps = ""
    last_phases = NO_PHASES
    while True:
        time.sleep(_flush_s)
        value = _count
        if _prompt_state:
            # Read after and written before the token count, so whoever sees new tokens
            # also sees the prompt tokens that led to them.
            state = _prompt_state_text()
            if state != last_state:
                _write_atomic(os.path.join(_counter_dir, "prompt_state.%d" % os.getpid()), state)
                last_state = state
        if _decode_steps and value != last:
            steps = _steps_text()
            if steps != last_steps:
                _write_atomic(os.path.join(_counter_dir, "decode_steps.%d" % os.getpid()), steps)
                last_steps = steps
        phases = _phases
        if phases != last_phases:
            _write_atomic(os.path.join(_counter_dir, "phase_steps.%d" % os.getpid()), "%.6f %d %.6f %d %d" % phases)
            last_phases = phases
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


def _record_step(timestamp, running, had_first_token):
    if _recent and _recent[-1][0] == timestamp:
        # AsyncLLM passes a large step on in several chunks with the same timestamp.
        _recent[-1][1] += running
        _recent[-1][2] |= had_first_token
        return
    # The new step completes the neighbourhood of the one before it.
    if len(_recent) == 2:
        (before_ts, _, before_first), (ts, count, first) = _recent
        if not (before_first or first or had_first_token) and ts > before_ts:
            n, seconds = _steps.get(count, (0, 0.0))
            _steps[count] = (n + 1, seconds + ts - before_ts)
        del _recent[0]
    _recent.append([timestamp, running, had_first_token])


def _steps_text():
    return "".join("%d %d %.6f\n" % (r, n, t) for r, (n, t) in sorted(list(_steps.items())))


def _count_finished_prefills(processor, outputs, timestamp):
    """Adds the prompts that just got their first token; returns whether there were any."""
    global _prefill, _step
    last_ts, start, counted = _step
    if timestamp != last_ts:  # else another chunk of the same step
        start = max(last_ts, _busy_since)
        counted = False
    tokens = 0
    found = False
    for out in outputs:
        ids = out.new_token_ids
        if ids:
            state = processor.request_states.get(out.request_id)
            if state is None:
                continue
            _request_tokens[out.request_id] = _request_tokens.get(out.request_id, 0) + len(ids)
            if state.is_prefilling:
                tokens += state.prompt_len
                found = True
    if found:
        seconds = 0.0 if counted else max(timestamp - start, 0.0)
        _prefill = (_prefill[0] + tokens, _prefill[1] + seconds)
    _step = (timestamp, start, counted or found)
    return found


def _count_finished_requests(table, before):
    """before: prompt length of each request in the step; those no longer in vLLM's table are finished."""
    global _finished
    for request_id, prompt_len in before.items():
        if request_id not in table:
            _finished = (_finished[0] + prompt_len, _finished[1] + _request_tokens.pop(request_id, 0))
    if not table:
        _request_tokens.clear()  # aborted requests never show up as finished


def _track_prompts(cls):
    """Follow every OutputProcessor from its creation, so requests are seen before the first token."""
    original_init = cls.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if hasattr(self, "request_states"):
            _processors.add(self)
            _start_writer()
        else:
            sys.stderr.write("[depo_token_counter] OutputProcessor has no request_states; prefill is not timed\n")

    __init__.__wrapped__ = original_init
    cls.__init__ = __init__

    original_add = cls.add_request

    def add_request(self, *args, **kwargs):
        global _busy_since
        if self in _processors and not self.request_states:
            _busy_since = time.monotonic()
        return original_add(self, *args, **kwargs)

    add_request.__wrapped__ = original_add
    cls.add_request = add_request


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
        running = 0
        for out in engine_core_outputs:
            ids = out.new_token_ids
            if ids:
                n += len(ids)
                running += 1
        if n and self in _processors:
            timestamp = args[0] if args else kwargs.get("engine_core_timestamp")
            if timestamp is None:
                timestamp = time.monotonic()
            had_first_token = _count_finished_prefills(self, engine_core_outputs, timestamp)
            if _decode_steps:
                _record_step(timestamp, running, had_first_token)
        if n:
            # Only the thread running the engine loop calls this, so a plain += is enough;
            # the writer thread only reads the int.
            _count += n
            if not _writer_started:
                _start_writer()
        if not (_prompt_state and self in _processors):
            return original(self, engine_core_outputs, *args, **kwargs)
        table = self.request_states
        before = {out.request_id: table[out.request_id].prompt_len for out in engine_core_outputs if out.request_id in table}
        result = original(self, engine_core_outputs, *args, **kwargs)
        _count_finished_requests(table, before)
        return result

    process_outputs.__wrapped__ = original
    cls.process_outputs = process_outputs
    if _prompt_state:
        _track_prompts(cls)
    _patched = True
    sys.stderr.write("[depo_token_counter] counting generated tokens in pid %d -> %s\n" % (os.getpid(), _counter_path()))


def _count_phase_step(scheduled_tokens):
    """scheduled_tokens: request id -> tokens in the step that just finished. A generating request has 1."""
    global _phases, _step_start
    total = sum(scheduled_tokens.values())
    if not total or _step_start is None:
        return
    now = time.monotonic()
    seconds = now - _step_start
    _step_start = now  # steps follow each other without a gap while there are requests
    prompt = sum(n for n in scheduled_tokens.values() if n > 1)
    prefill_s, prompt_tokens, decode_s, decode_steps, decode_requests = _phases
    if prompt > PREFILL_SHARE * total:
        _phases = (prefill_s + seconds, prompt_tokens + prompt, decode_s, decode_steps, decode_requests)
    else:
        _phases = (prefill_s, prompt_tokens, decode_s + seconds, decode_steps + 1,
                   decode_requests + len(scheduled_tokens))


def _start_over_after_fork():
    """An engine process forked from this one needs its own writer thread and counts its own steps."""
    global _writer_started, _phases, _step_start
    _writer_started = False
    _phases = NO_PHASES
    _step_start = None


def _patch_scheduler(module):
    cls = getattr(module, "Scheduler", None)
    if cls is None:
        sys.stderr.write("[depo_token_counter] %s has no Scheduler; phases are not timed\n" % SCHEDULER_MODULE)
        return
    original_schedule, original_update = cls.schedule, cls.update_from_output

    def schedule(self, *args, **kwargs):
        global _step_start
        if _step_start is None:
            _step_start = time.monotonic()
        return original_schedule(self, *args, **kwargs)

    def update_from_output(self, scheduler_output, *args, **kwargs):
        global _step_start
        _count_phase_step(scheduler_output.num_scheduled_tokens)
        result = original_update(self, scheduler_output, *args, **kwargs)
        if self.get_num_unfinished_requests() == 0:
            _step_start = None
        _start_writer()
        return result

    os.register_at_fork(after_in_child=_start_over_after_fork)
    cls.schedule = schedule
    cls.update_from_output = update_from_output
    sys.stderr.write("[depo_token_counter] timing prefill and decode steps in pid %d\n" % os.getpid())


def _targets():
    """Modules to patch once they are imported."""
    return {TARGET_MODULE: _patch, SCHEDULER_MODULE: _patch_scheduler} if _phase_steps else {TARGET_MODULE: _patch}


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader, patch):
        self._loader = loader
        self._patch = patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        patch = _targets().get(fullname)
        if patch is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader, patch)
                return spec
        return None


def install(counter_dir=None, flush_ms=None):
    """Count generated tokens in this process once vLLM's output processor is imported."""
    global _counter_dir, _flush_s, _prompt_state, _decode_steps, _phase_steps
    _phase_steps = os.environ.get("DEPO_PHASE_STEPS") == "1"
    _prompt_state = os.environ.get("DEPO_PROMPT_STATE") == "1"
    _decode_steps = _prompt_state and os.environ.get("DEPO_DECODE_STEPS") == "1"
    _counter_dir = counter_dir or os.environ.get("DEPO_COUNTER_DIR") or os.getcwd()
    ms = flush_ms if flush_ms is not None else os.environ.get("DEPO_TOKEN_FLUSH_MS", "50")
    try:
        _flush_s = max(float(ms), 1.0) / 1000.0
    except ValueError:
        _flush_s = 0.05
    for name, patch in _targets().items():
        if name in sys.modules:
            patch(sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
