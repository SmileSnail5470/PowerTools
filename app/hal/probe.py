import json
import logging
import multiprocessing
import os
import queue as queue_mod
import threading
import time
import traceback
from app.hal import state as state_mod
from app.hal.bootstrap import ENV_BACKEND, ENV_PROBE
from app.hal.paths import AccelLayout, probe_model_path


logger = logging.getLogger("hal.probe")


SPAWN_ENV_LOCK = threading.Lock()  # 防止常规的任务子进程继承当前自检进程更新的环境变量.
DEFAULT_TIMEOUT = 120


def _random_inputs(session, np, dims):
    rng = np.random.default_rng(1234)
    feeds = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else dims.get(str(d), 1) for d in inp.shape]
        if "float16" in inp.type:
            feeds[inp.name] = rng.standard_normal(shape).astype(np.float16)
        elif "float" in inp.type:
            feeds[inp.name] = rng.standard_normal(shape).astype(np.float32)
        elif "int64" in inp.type:
            feeds[inp.name] = rng.integers(0, 4, size=shape, dtype=np.int64)
        elif "int32" in inp.type:
            feeds[inp.name] = rng.integers(0, 4, size=shape, dtype=np.int32)
        elif "bool" in inp.type:
            feeds[inp.name] = rng.integers(0, 2, size=shape).astype(bool)
        else:
            raise RuntimeError(f"unsupported probe input type {inp.type}")
    return feeds


def _child(card, version, spec, result_queue):
    result = {"ok": False, "card": card, "version": version}
    try:
        from app.hal.bootstrap import bootstrap
        info = bootstrap()
        import numpy as np
        import onnxruntime as ort
        from app.hal.hardware import detect
        from app.hal.runtime import get_runtime

        result["ort_version"] = ort.__version__
        result["fingerprint"] = detect().fingerprint()
        runtime = get_runtime()
        backend = runtime.backend
        if runtime.fallback_reason:
            raise RuntimeError(runtime.fallback_reason)
        if (info.get("record") or {}).get("card") != card or backend.card_id != card:
            raise RuntimeError(f"bootstrap selected {backend.card_id} instead of {card}")
        model = probe_model_path()
        if not model:
            raise RuntimeError("probe model fusion.onnx not found")
        dims = {"batch_time": 1, "height": 32, "width": 32}
        dims.update(spec.get("dims", {}))

        so = ort.SessionOptions()
        so.log_severity_level = 3
        providers, options = runtime.provider_list()
        providers, options = runtime.prepare_session(model, so, providers, options)
        session = ort.InferenceSession(model, sess_options=so, providers=providers, provider_options=options)
        used = session.get_providers()
        result["providers"] = used
        if not used or used[0] != backend.ep_name:
            raise RuntimeError(f"{backend.ep_name} not used by the session (providers: {used})")

        feeds = _random_inputs(session, np, dims)
        session.run(None, feeds)  # warm-up
        start = time.perf_counter()
        runs = 3
        for _ in range(runs):
            outputs = session.run(None, feeds)
        result["ms"] = (time.perf_counter() - start) * 1000 / runs

        reference = ort.InferenceSession(model, providers=["CPUExecutionProvider"]).run(None, feeds)
        max_diff = max(float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32)))) for a, b in zip(outputs, reference))
        result["max_diff"] = max_diff
        # GPU EPs may compute in FP16 (OpenVINO GPU does by default), so the error grows with the output
        # magnitude; scale the tolerance by the reference range instead of using a fixed absolute bound.
        ref_scale = max(1.0, max(float(np.max(np.abs(b.astype(np.float32)))) for b in reference))
        atol = float(spec.get("atol", 1e-2)) * ref_scale
        if not np.isfinite(max_diff) or max_diff > atol:
            raise RuntimeError(f"output differs from CPU by {max_diff:.4g} (> {atol:.4g})")
        result["device"] = backend.device_name()
        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    result_queue.put(result)


def run_probe(card, version, spec=None, timeout=DEFAULT_TIMEOUT, layout=None, record_result=True):
    layout = layout or AccelLayout()
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    process = ctx.Process(target=_child, args=(card, version, spec or {}, result_queue), daemon=True)
    with SPAWN_ENV_LOCK:
        saved = {key: os.environ.get(key) for key in (ENV_PROBE, ENV_BACKEND)}
        os.environ[ENV_PROBE] = json.dumps({"card": card, "version": version})
        os.environ.pop(ENV_BACKEND, None)
        try:
            process.start()
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    try:
        result = result_queue.get(timeout=timeout)
    except queue_mod.Empty:
        result = {"ok": False, "card": card, "version": version, "error": f"自检超时或进程异常退出（exit code {process.exitcode}）"}
    finally:
        process.join(5)
        if process.is_alive():
            process.terminate()
    result.setdefault("time", time.time())
    if not result.get("ok"):
        logger.warning(f"Probe failed for {card} {version}: {result.get('error')}\n{result.get('traceback', '')}")
    if record_result:
        stored = {k: v for k, v in result.items() if k != "traceback"}
        state_mod.update_state(lambda s: state_mod.set_probe_result(s, card, version, stored), layout)
    return result
