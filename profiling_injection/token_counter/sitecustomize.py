"""Loaded automatically by Python when this directory is on PYTHONPATH (DEPO --perf-counter tokens).

Installs the vLLM generated-token counter when DEPO_TOKEN_COUNTER=1, then runs the sitecustomize
module that this one shadows, if the environment has one.
"""
import os
import sys

if os.environ.get("DEPO_TOKEN_COUNTER") == "1":
    try:
        import depo_token_counter

        depo_token_counter.install()
    except Exception as exc:  # never break the workload
        sys.stderr.write("[depo_token_counter] not installed: %r\n" % (exc,))


def _chain_next_sitecustomize():
    import importlib.machinery
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.origin is None or os.path.abspath(spec.origin) == os.path.abspath(__file__):
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


try:
    _chain_next_sitecustomize()
except Exception as exc:
    sys.stderr.write("[depo_token_counter] could not run the next sitecustomize: %r\n" % (exc,))
