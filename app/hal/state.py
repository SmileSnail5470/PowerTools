import contextlib
import copy
import os
import time
from app.hal.paths import AccelLayout, read_json, write_json_atomic


SCHEMA = 1

_DEFAULT_STATE = {
    "schema": SCHEMA,
    "active": None,
    "installed": {},
    "last_good": {},
    "probe": {},
    "hw_fingerprint": None,
    "dismissed": [],
}


def _normalise(data):
    state = copy.deepcopy(_DEFAULT_STATE)
    if isinstance(data, dict):
        for key in state:
            if key in data and isinstance(data[key], type(state[key])) or (key == "active" and key in data):
                state[key] = data[key]
    return state


def load_state(layout=None):
    layout = layout or AccelLayout()
    return _normalise(read_json(layout.state_file, None))


def save_state(state, layout=None):
    layout = layout or AccelLayout()
    write_json_atomic(layout.state_file, state)


@contextlib.contextmanager
def _locked(layout):
    os.makedirs(layout.root, exist_ok=True)
    try:
        from filelock import FileLock
    except Exception:  # filelock is a hard requirement, but never block on it
        yield
        return
    with FileLock(layout.state_file + ".lock", timeout=30):
        yield


def update_state(mutator, layout=None):
    layout = layout or AccelLayout()
    with _locked(layout):
        state = load_state(layout)
        mutator(state)
        save_state(state, layout)
        return state


def probe_key(card_id, version):
    return f"{card_id}@{version}"


def get_record(state, card_id, version=None):
    versions = state.get("installed", {}).get(card_id) or {}
    if not versions:
        return None
    if version is None:
        version = sorted(versions, key=lambda v: versions[v].get("installed_at", 0))[-1]
    record = versions.get(version)
    return copy.deepcopy(record) if record else None


def active_record(state):
    active = state.get("active") or None
    if not active:
        return None
    return get_record(state, active.get("card"), active.get("version"))


def probe_result(state, card_id, version):
    return state.get("probe", {}).get(probe_key(card_id, version))


def set_probe_result(state, card_id, version, result):
    result = dict(result)
    result.setdefault("time", time.time())
    state.setdefault("probe", {})[probe_key(card_id, version)] = result


def installed_versions(state, card_id):
    return sorted((state.get("installed", {}).get(card_id) or {}).keys())
