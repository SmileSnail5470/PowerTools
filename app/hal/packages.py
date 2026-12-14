import hashlib
import json
import logging
import os
import requests
import shutil
import time
import zipfile
from app.hal import state as state_mod
from app.hal.catalog import remote_urls, resolve_components
from app.hal.core import core_satisfied_by_builtin
from app.hal.paths import AccelLayout, read_json, write_json_atomic


logger = logging.getLogger("hal.packages")

COMPLETE_MARKER = ".complete"
MANIFEST_NAME = "component.json"
CHUNK = 1024 * 1024


class InstallError(Exception):
    pass


class Cancelled(Exception):
    pass


def _noop_progress(*_args, **_kwargs):
    pass


def _check_cancel(cancel):
    if cancel and cancel():
        raise Cancelled("已取消")


def is_component_installed(layout, component_id):
    return os.path.exists(os.path.join(layout.component(component_id), COMPLETE_MARKER))


def component_manifest(layout, component_id):
    return read_json(os.path.join(layout.component(component_id), MANIFEST_NAME), {}) or {}


def sha256_file(path, cancel=None):
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            _check_cancel(cancel)
            block = fp.read(CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _source_urls(source, use_mirror):
    if source.startswith("hf://"):
        repo_and_path = source[len("hf://"):]
        owner, name, path = repo_and_path.split("/", 2)
        return remote_urls(path, use_mirror, repo_id=f"{owner}/{name}")
    return [source]


def download_file(urls, dest, size, progress=_noop_progress, cancel=None, label="", timeout=30):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    errors = []
    for url in urls:
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if size and have > size:
                os.remove(part)
                have = 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as resp:
                if have and resp.status_code == 200:
                    have = 0
                elif resp.status_code not in (200, 206):
                    raise InstallError(f"HTTP {resp.status_code}")
                mode = "ab" if have else "wb"
                total = size or (have + int(resp.headers.get("Content-Length") or 0))
                done = have
                last = 0.0
                with open(part, mode) as fp:
                    for block in resp.iter_content(CHUNK):
                        _check_cancel(cancel)
                        if not block:
                            continue
                        fp.write(block)
                        done += len(block)
                        now = time.monotonic()
                        if now - last > 0.2:
                            progress("download", label, done, total)
                            last = now
                progress("download", label, done, total)
            if size and os.path.getsize(part) != size:
                raise InstallError(f"大小不符：{os.path.getsize(part)} != {size}")
            os.replace(part, dest)
            return dest
        except Cancelled:
            raise
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            logger.warning(f"Download failed from {url}: {exc}")
    raise InstallError("下载失败：\n" + "\n".join(errors))


def _safe_members(zf, dest):
    dest_abs = os.path.abspath(dest)
    for info in zf.infolist():
        name = info.filename
        if name.startswith(("/", "\\")) or ":" in name.split("/")[0]:
            raise InstallError(f"非法路径：{name}")
        target = os.path.abspath(os.path.join(dest_abs, name))
        if os.path.commonpath([dest_abs, target]) != dest_abs:
            raise InstallError(f"非法路径：{name}")
        yield info


def extract_component(layout, component_id, archive, sha256, cancel=None):
    final = layout.component(component_id)
    staging = final + ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as zf:
            for info in _safe_members(zf, staging):
                _check_cancel(cancel)
                zf.extract(info, staging)
        manifest = read_json(os.path.join(staging, MANIFEST_NAME), None)
        if not isinstance(manifest, dict) or manifest.get("id") != component_id:
            raise InstallError(f"组件 {component_id} 缺少有效的 {MANIFEST_NAME}")
        with open(os.path.join(staging, COMPLETE_MARKER), "w", encoding="utf-8") as fp:
            fp.write(sha256)
        if os.path.exists(final):
            shutil.rmtree(final, ignore_errors=True)
        os.replace(staging, final)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final


def install_component(layout, catalog, component_id, progress=_noop_progress, cancel=None, use_mirror=True):
    if is_component_installed(layout, component_id):
        return layout.component(component_id)
    comp = catalog.component(component_id)
    sha = comp.get("sha256")
    size = int(comp.get("size") or 0)
    if not sha or not comp.get("sources"):
        raise InstallError(f"组件 {component_id} 尚未发布")
    archive = os.path.join(layout.downloads, f"{component_id}.zip")
    if not (os.path.exists(archive) and os.path.getsize(archive) == size):
        urls = []
        for source in comp["sources"]:
            urls.extend(_source_urls(source, use_mirror))
        download_file(urls, archive, size, progress=progress, cancel=cancel, label=component_id)
    progress("verify", component_id, 0, 0)
    actual = sha256_file(archive, cancel)
    if actual != sha:
        os.remove(archive)
        raise InstallError(f"组件 {component_id} 校验失败（sha256 不一致），已删除，请重试")
    progress("extract", component_id, 0, 0)
    path = extract_component(layout, component_id, archive, sha, cancel)
    try:
        os.remove(archive)
    except OSError:
        pass
    return path


def plan_components(catalog, backend, facts, local_runtime=False):
    """参数 local_runtime=True 时，排除 native_libs 组件，因为希望复用自己电脑上已配置的 CUDA/CuDNN 等原生运行库.
    """
    ids = []
    core = backend.get("core") or {}
    if core.get("component") and not core_satisfied_by_builtin(core):
        ids.append(core["component"])
    if backend.get("plugin"):
        ids.append(backend["plugin"])
    for cid in resolve_components(backend, facts):
        comp = catalog.components.get(cid, {})
        if local_runtime and comp.get("kind") == "native_libs":
            continue
        ids.append(cid)
    seen = []
    for cid in ids:
        if cid not in seen:
            seen.append(cid)
    return seen


def make_record(catalog, backend, facts, component_ids, local_runtime=False):
    core = dict(backend.get("core") or {})
    core["use_builtin"] = core_satisfied_by_builtin(core)
    return {
        "card": backend["id"],
        "version": str(backend.get("version")),
        "impl": backend.get("impl"),
        "catalog_version": catalog.version,
        "core": core,
        "plugin": backend.get("plugin"),
        "components": component_ids,
        "local_runtime": bool(local_runtime),
        "model_variant": backend.get("model_variant", "cpu"),
        "device": {k: facts.get(k) for k in ("vendor", "name", "cc", "index", "vendor_id", "device_id", "nvml_index", "dedicated_mb")},
        "options": backend.get("options", {}),
        "model_policy": backend.get("model_policy", {}),
        "installed_at": time.time(),
    }


def install_backend(layout, catalog, backend, facts, progress=_noop_progress, cancel=None, use_mirror=True, local_runtime=False):
    layout = layout or AccelLayout()
    ids = plan_components(catalog, backend, facts, local_runtime)
    for i, cid in enumerate(ids, 1):
        _check_cancel(cancel)
        progress("component", f"[{i}/{len(ids)}] {cid}", i - 1, len(ids))
        install_component(layout, catalog, cid, progress=progress, cancel=cancel, use_mirror=use_mirror)
    record = make_record(catalog, backend, facts, ids, local_runtime)
    write_json_atomic(layout.backend_record(record["card"], record["version"]), record)

    def mutate(state):
        state["installed"].setdefault(record["card"], {})[record["version"]] = record

    state_mod.update_state(mutate, layout)
    return record


def referenced_components(state):
    refs = set()
    for versions in state.get("installed", {}).values():
        for record in versions.values():
            refs.update(record.get("components", []))
    return refs


def gc_components(layout, state=None):
    state = state if state is not None else state_mod.load_state(layout)
    refs = referenced_components(state)
    removed = []
    if not os.path.isdir(layout.store):
        return removed
    for name in os.listdir(layout.store):
        path = os.path.join(layout.store, name)
        if not os.path.isdir(path):
            continue
        base = name[: -len(".staging")] if name.endswith(".staging") else name
        if base in refs and not name.endswith(".staging"):
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(name)
    return removed


def uninstall_backend(layout, card_id, version=None):
    layout = layout or AccelLayout()

    def mutate(state):
        versions = state["installed"].get(card_id, {})
        targets = [version] if version else list(versions)
        for v in targets:
            versions.pop(v, None)
            state["probe"].pop(state_mod.probe_key(card_id, v), None)
            shutil.rmtree(os.path.dirname(layout.backend_record(card_id, v)), ignore_errors=True)
        if not versions:
            state["installed"].pop(card_id, None)
            state["last_good"].pop(card_id, None)
        active = state.get("active") or {}
        if active.get("card") == card_id and (version is None or active.get("version") == version):
            fallback = state["last_good"].get(card_id)
            state["active"] = {"card": card_id, "version": fallback} if fallback in versions else None

    new_state = state_mod.update_state(mutate, layout)
    gc_components(layout, new_state)
    return new_state


def activate_backend(layout, card_id, version):
    def mutate(state):
        if version not in state["installed"].get(card_id, {}):
            raise InstallError(f"{card_id} {version} 未安装")
        previous = state.get("active") or {}
        if previous.get("card") == card_id and previous.get("version") and previous.get("version") != version:
            state["last_good"][card_id] = previous["version"]
        state["active"] = {"card": card_id, "version": version}
        state["last_good"].setdefault(card_id, version)

    return state_mod.update_state(mutate, layout)


def deactivate(layout):
    return state_mod.update_state(lambda s: s.update(active=None), layout)


def rollback(layout, card_id):
    def mutate(state):
        good = state["last_good"].get(card_id)
        active = state.get("active") or {}
        if good and good in state["installed"].get(card_id, {}) and active.get("version") != good:
            state["active"] = {"card": card_id, "version": good}
        elif active.get("card") == card_id:
            state["active"] = None

    return state_mod.update_state(mutate, layout)


BUNDLE_MANIFEST = "bundle.json"


def import_bundle(layout, catalog, bundle_path, facts, progress=_noop_progress, cancel=None):
    layout = layout or AccelLayout()
    with zipfile.ZipFile(bundle_path) as bundle:
        try:
            meta = json.loads(bundle.read(BUNDLE_MANIFEST).decode("utf-8"))
        except KeyError as exc:
            raise InstallError(f"离线包缺少 {BUNDLE_MANIFEST}") from exc
        backend = catalog.backend(meta.get("card"))
        if backend is None:
            raise InstallError(f"目录中不存在卡片 {meta.get('card')}，请先刷新目录")
        if str(backend.get("version")) != str(meta.get("version")):
            raise InstallError(f"离线包版本 {meta.get('version')} 与目录版本 {backend.get('version')} 不一致")
        files = meta.get("components", {})
        needed = plan_components(catalog, backend, facts)
        for i, cid in enumerate(needed, 1):
            _check_cancel(cancel)
            progress("component", f"[{i}/{len(needed)}] {cid}", i - 1, len(needed))
            if is_component_installed(layout, cid):
                continue
            if cid not in files:
                raise InstallError(f"离线包缺少组件 {cid}")
            comp = catalog.component(cid)
            os.makedirs(layout.downloads, exist_ok=True)
            archive = os.path.join(layout.downloads, f"{cid}.zip")
            with bundle.open(files[cid]) as src, open(archive, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            actual = sha256_file(archive, cancel)
            if actual != comp.get("sha256"):
                os.remove(archive)
                raise InstallError(f"组件 {cid} 校验失败")
            extract_component(layout, cid, archive, actual, cancel)
            os.remove(archive)
    record = make_record(catalog, backend, facts, needed)
    write_json_atomic(layout.backend_record(record["card"], record["version"]), record)
    state_mod.update_state(lambda s: s["installed"].setdefault(record["card"], {}).__setitem__(record["version"], record), layout)
    return record

