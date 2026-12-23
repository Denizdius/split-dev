"""Checks profiling_injection/token_counter without vLLM: a fake vllm.v1.engine.output_processor is
imported through sitecustomize the way DEPO --perf-counter tokens sets it up."""
import os
import subprocess
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COUNTER_DIR = os.path.join(ROOT, "profiling_injection", "token_counter")

FAKE = {
    "vllm/__init__.py": "",
    "vllm/v1/__init__.py": "",
    "vllm/v1/engine/__init__.py": "",
    "vllm/v1/engine/output_processor.py": textwrap.dedent(
        """
        class OutputProcessor:
            def process_outputs(self, engine_core_outputs, engine_core_timestamp=None, iteration_stats=None):
                return len(engine_core_outputs)
        """
    ),
}

APP = textwrap.dedent(
    """
    import os, time
    from types import SimpleNamespace as O
    from vllm.v1.engine.output_processor import OutputProcessor
    p = OutputProcessor()
    assert p.process_outputs([O(new_token_ids=[1, 2]), O(new_token_ids=[3])], 0.0) == 2
    for _ in range(10):
        p.process_outputs([O(new_token_ids=[7])] * 8, iteration_stats=None)
    p.process_outputs([O(new_token_ids=[])])
    time.sleep(0.3)
    print(open("tokens_count.%d" % os.getpid()).read())
    """
)


# RequestState and request_states mimic vLLM's OutputProcessor (same names from v0.10.0 to main).
PHASES_PROCESSOR = textwrap.dedent(
    """
    from types import SimpleNamespace

    class OutputProcessor:
        def __init__(self, tokenizer=None, *, log_stats=False):
            self.request_states = {}

        def get_num_unfinished_requests(self):
            return len(self.request_states)

        def add_request(self, request_id, prompt_len):
            self.request_states[request_id] = SimpleNamespace(is_prefilling=True, prompt_len=prompt_len)

        def process_outputs(self, engine_core_outputs, engine_core_timestamp=None, iteration_stats=None):
            for out in engine_core_outputs:
                state = self.request_states.get(out.request_id)
                if state is None or not out.new_token_ids:
                    continue
                state.is_prefilling = False
                if out.finished:
                    del self.request_states[out.request_id]
    """
)

PHASES_APP = textwrap.dedent(
    """
    import os, time
    from types import SimpleNamespace as O
    from vllm.v1.engine.output_processor import OutputProcessor

    def expect(prompt, in_flight, seconds, done_prompt, done_tokens):
        time.sleep(0.15)
        got = open("prompt_state.%d" % os.getpid()).read().split()
        assert [got[0], got[1], got[3], got[4]] == [str(v) for v in (prompt, in_flight, done_prompt, done_tokens)], got
        assert abs(float(got[2]) - seconds) < 0.05, got

    p = OutputProcessor(None, log_stats=False)
    expect(0, 0, 0.0, 0, 0)
    p.add_request("a", 100)
    p.add_request("b", 50)
    expect(0, 2, 0.0, 0, 0)          # both prefilling, nothing generated yet
    p.process_outputs([O(request_id="a", new_token_ids=[1], finished=False)])
    expect(100, 2, 0.15, 0, 0)       # a's prefill took the time since it was added
    p.process_outputs([O(request_id="a", new_token_ids=[2], finished=True),
                       O(request_id="b", new_token_ids=[], finished=False),
                       O(request_id="gone", new_token_ids=[], finished=False)])
    expect(100, 1, 0.15, 100, 2)     # no token for b yet; unknown requests are ignored
    p.process_outputs([O(request_id="b", new_token_ids=[3], finished=True)])
    expect(150, 0, 0.30, 150, 3)     # b's prefill took the time since the step before; now idle
    time.sleep(0.3)
    p.add_request("c", 10)
    expect(150, 1, 0.30, 150, 3)
    ts = time.monotonic()            # one step in two chunks: its time counts once
    p.add_request("d", 10)
    p.process_outputs([O(request_id="c", new_token_ids=[4], finished=False)], ts)
    p.process_outputs([O(request_id="d", new_token_ids=[4], finished=False)], ts)
    expect(170, 2, 0.45, 150, 3)     # idle time before c is not prefill
    print(open("tokens_count.%d" % os.getpid()).read())
    """
)


def run_app(app, extra_files=None, **extra_env):
    """Run app with the fake vLLM and the token counter; returns the process and the files it left."""
    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "pkgs")
        for rel, text in dict(FAKE, **{"vllm/v1/engine/output_processor.py": PHASES_PROCESSOR}, **(extra_files or {})).items():
            path = os.path.join(pkg, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
        out_dir = os.path.join(tmp, "run")
        os.makedirs(out_dir)
        env = dict(os.environ, PYTHONPATH=COUNTER_DIR + os.pathsep + pkg, DEPO_TOKEN_COUNTER="1",
                   DEPO_COUNTER_DIR=out_dir, DEPO_TOKEN_FLUSH_MS="20", DEPO_PROMPT_STATE="1", **extra_env)
        res = subprocess.run([sys.executable, "-c", app], cwd=out_dir, env=env, capture_output=True, text=True)
        return res, os.listdir(out_dir)


def check_phases():
    res, _ = run_app(PHASES_APP)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "5", (res.stdout, res.stderr)


STEPS_APP = textwrap.dedent(
    """
    import os, time
    from types import SimpleNamespace as O
    from vllm.v1.engine.output_processor import OutputProcessor

    p = OutputProcessor()
    def step(ts, ids, finished=()):
        p.process_outputs([O(request_id=i, new_token_ids=[1], finished=i in finished) for i in ids], ts)

    for i in "abc":
        p.add_request(i, 100)
    step(10.0, "ab")                       # first tokens: prefill
    step(10.5, "ab")                       # next to a prefill
    step(10.6, "ab")
    step(10.7, "ab")
    step(10.9, "ab")                       # next to c's prefill
    step(12.0, "abc")                      # c's first token
    step(13.0, "abc")                      # next to a prefill
    step(13.2, "ab"); step(13.2, "c")      # one step passed on in two chunks (AsyncLLM)
    step(13.4, "abc", finished="a")
    step(13.5, "bc")
    step(13.6, "bc")                       # last step so far: its neighbour is unknown
    time.sleep(0.2)
    print(open("decode_steps.%d" % os.getpid()).read())
    """
)


def check_steps():
    res, _ = run_app(STEPS_APP, DEPO_DECODE_STEPS="1")
    assert res.returncode == 0, res.stderr
    steps = {int(r): (int(n), round(float(t), 6)) for r, n, t in (l.split() for l in res.stdout.split("\n") if l)}
    assert steps == {2: (3, 0.3), 3: (2, 0.4)}, steps

    # Off by default.
    res, files = run_app(STEPS_APP)
    assert "FileNotFoundError" in res.stderr and not any(f.startswith("decode_steps") for f in files), files


# schedule, update_from_output and get_num_unfinished_requests as in vLLM's Scheduler (v0.17 to main).
SCHEDULER = textwrap.dedent(
    """
    class Scheduler:
        unfinished = 0

        def schedule(self, throttle_prefills=False):
            return "output"

        def update_from_output(self, scheduler_output, model_runner_output):
            return "result"

        def get_num_unfinished_requests(self):
            return self.unfinished
    """
)

PHASE_STEPS_APP = textwrap.dedent(
    """
    import os, time
    from types import SimpleNamespace as O
    from vllm.v1.core.sched.scheduler import Scheduler

    s = Scheduler()
    def step(seconds, tokens, unfinished=2):
        assert s.schedule() == "output"
        time.sleep(seconds)
        s.unfinished = unfinished
        assert s.update_from_output(O(num_scheduled_tokens=tokens), None) == "result"

    step(0.1, {"a": 8192})
    step(0.1, {"a": 1, "b": 8191})       # b's prompt in chunks while a already generates: prefill
    step(0.1, {"a": 1, "b": 500})
    step(0.05, {"a": 1, "b": 1})
    step(0.05, {"a": 1, "b": 1})
    step(0.05, {"a": 1, "b": 1}, unfinished=0)
    time.sleep(0.3)                      # idle: belongs to no phase
    step(0.05, {"c": 1})
    step(0.0, {})                        # nothing scheduled
    time.sleep(0.2)
    print(open("phase_steps.%d" % os.getpid()).read())
    """
)


def check_phase_steps():
    package = {"vllm/v1/core/__init__.py": "", "vllm/v1/core/sched/__init__.py": "",
               "vllm/v1/core/sched/scheduler.py": SCHEDULER}
    res, _ = run_app(PHASE_STEPS_APP, package, DEPO_PHASE_STEPS="1")
    assert res.returncode == 0, res.stderr
    prefill_s, prompt, decode_s, steps, requests = (float(v) for v in res.stdout.split())
    assert (prompt, steps, requests) == (8192 + 8191 + 500, 4, 7), res.stdout
    assert abs(prefill_s - 0.3) < 0.05 and abs(decode_s - 0.2) < 0.05, res.stdout

    # An engine process forked after this one already ran an engine still writes its own file.
    res, files = run_app(PHASE_STEPS_APP + "\npid = os.fork()\nif pid == 0:\n    step(0.05, {'a': 1})\n"
                         "    time.sleep(0.2)\n    os._exit(0)\nos.waitpid(pid, 0)\n", package, DEPO_PHASE_STEPS="1")
    assert res.returncode == 0 and sum(f.startswith("phase_steps.") for f in files) == 2, (res.stderr, files)

    # Off by default.
    res, files = run_app(PHASE_STEPS_APP, package)
    assert "FileNotFoundError" in res.stderr and not any(f.startswith("phase_steps") for f in files), files


def main():
    check_phases()
    check_steps()
    check_phase_steps()
    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "pkgs")
        for rel, text in FAKE.items():
            path = os.path.join(pkg, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
        out_dir = os.path.join(tmp, "run")
        os.makedirs(out_dir)
        env = dict(os.environ, PYTHONPATH=COUNTER_DIR + os.pathsep + pkg, DEPO_TOKEN_COUNTER="1",
                   DEPO_COUNTER_DIR=out_dir, DEPO_TOKEN_FLUSH_MS="20")
        res = subprocess.run([sys.executable, "-c", APP], cwd=out_dir, env=env, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        # 3 tokens + 10 steps x 8 requests x 1 token
        assert res.stdout.strip() == "83", (res.stdout, res.stderr)
        files = [f for f in os.listdir(out_dir) if f.startswith("tokens_count.")]
        assert len(files) == 1 and not files[0].endswith(".tmp"), files
        with open(os.path.join(out_dir, files[0])) as f:
            assert f.read() == "83"

        # Without DEPO_TOKEN_COUNTER=1 nothing is patched or written.
        env.pop("DEPO_TOKEN_COUNTER")
        for f in files:
            os.remove(os.path.join(out_dir, f))
        res = subprocess.run([sys.executable, "-c", APP], cwd=out_dir, env=env, capture_output=True, text=True)
        assert res.returncode != 0 and "FileNotFoundError" in res.stderr, res.stderr
        assert not os.listdir(out_dir)
    print("test_token_counter: OK")


if __name__ == "__main__":
    main()
