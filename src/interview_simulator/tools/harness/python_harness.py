"""Runs inside a temp dir next to solution.py and tests.json. Do not import app code here.

Prints one line per test:  @@RESULT {"i": 0, "output": <json>, "error": null, "ms": 1.2}
"""

import json
import os
import signal
import sys
import threading
import time
import traceback


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


# SIGALRM / setitimer do not exist on Windows; there each test runs in a worker thread.
HAS_ALARM = hasattr(signal, "SIGALRM")


def _call_with_timeout(fn, args, timeout):
    """Windows fallback: raises _Timeout if fn does not finish within timeout seconds."""
    box = {}

    def target():
        try:
            box["result"] = fn(*args)
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise _Timeout()
    if "exc" in box:
        raise box["exc"]
    return box["result"]


def _emit(payload):
    sys.stdout.flush()
    print("\n@@RESULT " + payload, flush=True)


def _to_jsonable(value):
    if isinstance(value, (tuple, set, frozenset)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    return value


def main():
    with open("tests.json", encoding="utf-8") as fh:
        spec = json.load(fh)
    if HAS_ALARM:
        signal.signal(signal.SIGALRM, _on_alarm)
    sys.path.insert(0, os.getcwd())  # -I drops the script dir from sys.path
    try:
        import solution
        cls = solution.Solution
    except SyntaxError as exc:
        msg = "".join(traceback.format_exception_only(type(exc), exc)).replace(os.getcwd() + os.sep, "").replace(os.getcwd() + "/", "")
        print("@@COMPILE_ERROR " + json.dumps(msg))
        return
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, AttributeError):
            msg = "Your code must define `class Solution` with the required method."
        print("@@COMPILE_ERROR " + json.dumps(msg))
        return
    for i, args_json in enumerate(spec["tests"]):
        args = json.loads(args_json)
        positional = [args[name] for name in spec["params"]]
        out, err = None, None
        t0 = time.perf_counter()
        if HAS_ALARM:
            signal.setitimer(signal.ITIMER_REAL, spec["timeout_sec"])
        try:
            method = getattr(cls(), spec["function_name"])
            if HAS_ALARM:
                result = method(*positional)
            else:
                result = _call_with_timeout(method, positional, spec["timeout_sec"])
            out = _to_jsonable(result)
        except _Timeout:
            err = "Time limit exceeded"
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        finally:
            if HAS_ALARM:
                signal.setitimer(signal.ITIMER_REAL, 0)
        if err == "Time limit exceeded" and not HAS_ALARM:
            # A thread cannot be killed, and the runaway one would slow every later test.
            # Report this and the remaining tests as timed out, then stop the process.
            for j in range(i, len(spec["tests"])):
                _emit(json.dumps({"i": j, "output": None, "error": err, "ms": spec["timeout_sec"] * 1000}))
            sys.stdout.flush()
            os._exit(0)
        ms = (time.perf_counter() - t0) * 1000
        try:
            payload = json.dumps({"i": i, "output": out, "error": err, "ms": ms})
        except (TypeError, ValueError):
            payload = json.dumps({"i": i, "output": None, "error": f"Unserializable return value: {out!r}"[:300], "ms": ms})
        _emit(payload)


if __name__ == "__main__":
    main()
