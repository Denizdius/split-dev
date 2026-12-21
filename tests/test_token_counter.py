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

    def state():
        time.sleep(0.15)
        return open("prompt_state.%d" % os.getpid()).read().split()

    p = OutputProcessor(None, log_stats=False)
    assert state() == ["0", "0"], state()
    p.add_request("a", 100)
    p.add_request("b", 50)
    assert state() == ["0", "2"], state()       # both prefilling, nothing generated yet
    p.process_outputs([O(request_id="a", new_token_ids=[1], finished=False)])
    assert state() == ["100", "2"], state()     # a's prefill is done
    p.process_outputs([O(request_id="a", new_token_ids=[2], finished=True),
                       O(request_id="b", new_token_ids=[], finished=False),
                       O(request_id="gone", new_token_ids=[], finished=False)])
    assert state() == ["100", "1"], state()     # no token for b yet; unknown requests are ignored
    p.process_outputs([O(request_id="b", new_token_ids=[3], finished=True)])
    assert state() == ["150", "0"], state()     # idle
    print(open("tokens_count.%d" % os.getpid()).read())
    """
)


def check_phases():
    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "pkgs")
        for rel, text in dict(FAKE, **{"vllm/v1/engine/output_processor.py": PHASES_PROCESSOR}).items():
            path = os.path.join(pkg, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
        out_dir = os.path.join(tmp, "run")
        os.makedirs(out_dir)
        env = dict(os.environ, PYTHONPATH=COUNTER_DIR + os.pathsep + pkg, DEPO_TOKEN_COUNTER="1",
                   DEPO_COUNTER_DIR=out_dir, DEPO_TOKEN_FLUSH_MS="20", DEPO_PROMPT_STATE="1")
        res = subprocess.run([sys.executable, "-c", PHASES_APP], cwd=out_dir, env=env, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert res.stdout.strip() == "3", (res.stdout, res.stderr)


def main():
    check_phases()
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
