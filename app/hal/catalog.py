import base64
import copy
import json
import logging
import os
import requests
from app.hal.paths import (
    AccelLayout, HF_ACCEL_REPO_ID, HF_ENDPOINT, HF_MIRROR_ENDPOINT, app_version, builtin_catalog_path, 
    catalog_public_key_path, platform_tag, python_abi, read_json,
)


logger = logging.getLogger("hal.catalog")

SCHEMA = 1
HAL_API = 1


class CatalogError(Exception):
    pass


def _version_tuple(text):
    parts = []
    for piece in str(text).replace("-", ".").split("."):
        parts.append(int(piece) if piece.isdigit() else 0)
    return tuple(parts)


def version_ge(a, b):
    return _version_tuple(a) >= _version_tuple(b)


class Catalog:
    def __init__(self, data, source):
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise CatalogError(f"Unsupported catalog schema: {data.get('schema') if isinstance(data, dict) else data!r}")
        self.data = data
        self.source = source

    @property
    def version(self):
        return str(self.data.get("catalog_version", "0"))

    @property
    def components(self):
        return self.data.get("components", {})

    @property
    def backends(self):
        return self.data.get("backends", [])

    def component(self, component_id):
        comp = self.components.get(component_id)
        if comp is None:
            raise CatalogError(f"Unknown component: {component_id}")
        return comp

    def backend(self, card_id):
        for backend in self.backends:
            if backend.get("id") == card_id:
                return backend
        return None

    def backends_for_host(self, platform=None, abi=None, app=None):
        platform = platform or platform_tag()
        abi = abi or python_abi()
        app = app or app_version()
        result = []
        for backend in self.backends:
            platforms = backend.get("platform", "any")
            platforms = [platforms] if isinstance(platforms, str) else platforms
            if "any" not in platforms and platform not in platforms:
                continue
            backend_abi = backend.get("python_abi")
            if backend_abi and backend_abi != abi:
                continue
            if backend.get("hal_api", HAL_API) > HAL_API:
                continue
            if not version_ge(app, backend.get("min_app_version", "0")):
                continue
            result.append(backend)
        return result

    def component_downloadable(self, component_id):
        comp = self.components.get(component_id) or {}
        return bool(comp.get("sha256")) and bool(comp.get("sources")) and int(comp.get("size") or 0) > 0


def _load_public_key():
    path = catalog_public_key_path()
    if not os.path.exists(path):
        return None
    from cryptography.hazmat.primitives import serialization
    with open(path, "rb") as fp:
        return serialization.load_pem_public_key(fp.read())


def verify_signature(payload: bytes, signature_b64: bytes, public_key=None) -> bool:
    from cryptography.exceptions import InvalidSignature
    key = public_key if public_key is not None else _load_public_key()
    if key is None:
        logger.warning("No catalog public key bundled; remote catalogs are rejected.")
        return False
    try:
        key.verify(base64.b64decode(signature_b64.strip()), payload)
        return True
    except (InvalidSignature, ValueError):
        return False


def parse_signed(payload: bytes, signature: bytes, source, public_key=None):
    if not verify_signature(payload, signature, public_key):
        raise CatalogError(f"Catalog signature verification failed ({source})")
    return Catalog(json.loads(payload.decode("utf-8")), source)


def load_builtin():
    data = read_json(builtin_catalog_path(), None)
    if data is None:
        raise CatalogError("Built-in catalog snapshot missing")
    return Catalog(data, "builtin")


def load_cached(layout=None, public_key=None):
    layout = layout or AccelLayout()
    payload_path = os.path.join(layout.catalog_dir, "catalog.json")
    sig_path = payload_path + ".sig"
    if not (os.path.exists(payload_path) and os.path.exists(sig_path)):
        return None
    try:
        with open(payload_path, "rb") as fp:
            payload = fp.read()
        with open(sig_path, "rb") as fp:
            sig = fp.read()
        return parse_signed(payload, sig, "cache", public_key)
    except Exception as exc:
        logger.warning(f"Cached catalog rejected: {exc}")
        return None


def remote_urls(path, use_mirror=True, repo_id=HF_ACCEL_REPO_ID):
    endpoints = [HF_MIRROR_ENDPOINT, HF_ENDPOINT] if use_mirror else [HF_ENDPOINT, HF_MIRROR_ENDPOINT]
    return [f"{endpoint}/{repo_id}/resolve/main/{path}" for endpoint in endpoints]


def fetch_remote(layout=None, channel="stable", use_mirror=True, timeout=10, public_key=None):
    layout = layout or AccelLayout()
    path = f"catalog/{channel}/catalog.json"
    errors = []
    for url in remote_urls(path, use_mirror):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            sig = requests.get(url + ".sig", timeout=timeout)
            sig.raise_for_status()
            catalog = parse_signed(resp.content, sig.content, url, public_key)
            os.makedirs(layout.catalog_dir, exist_ok=True)
            with open(os.path.join(layout.catalog_dir, "catalog.json"), "wb") as fp:
                fp.write(resp.content)
            with open(os.path.join(layout.catalog_dir, "catalog.json.sig"), "wb") as fp:
                fp.write(sig.content)
            return catalog
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    logger.info("Remote catalog unavailable: " + "; ".join(errors))
    return None


def get_catalog(layout=None, refresh=False, use_mirror=True, channel="stable"):
    layout = layout or AccelLayout()
    candidates = []
    if refresh:
        remote = fetch_remote(layout, channel=channel, use_mirror=use_mirror)
        if remote is not None:
            candidates.append(remote)
    if not candidates:
        cached = load_cached(layout)
        if cached is not None:
            candidates.append(cached)
    try:
        candidates.append(load_builtin())
    except CatalogError as exc:
        logger.error(str(exc))
    if not candidates:
        raise CatalogError("No catalog available")
    return max(candidates, key=lambda c: _version_tuple(c.version))


def resolve_components(backend, facts):
    from app.hal.rules import eval_condition

    result = []
    for entry in backend.get("components", []):
        if isinstance(entry, str):
            chosen = entry
        elif isinstance(entry, dict) and "select" in entry:
            chosen = None
            for option in entry["select"]:
                if "else" in option:
                    chosen = option["else"]
                    break
                if eval_condition(option.get("when", {}), facts):
                    chosen = option["use"]
                    break
        else:
            raise CatalogError(f"Invalid component entry: {entry!r}")
        if chosen:
            result.append(chosen)
    return result


def core_component(backend):
    core = backend.get("core") or {}
    return copy.deepcopy(core)
