#!/usr/bin/env python3
"""Build, sign and publish PowerTools acceleration components (used by GitHub Actions).

Sub-commands::

    component  Build trimmed component zips from accel/components/*.yaml
    catalog    Generate catalog.json from accel/backends/*.yaml (+ component metadata)
    sign       Ed25519-sign catalog.json -> catalog.json.sig
    keygen     Create a signing key pair (private key stays outside the repo)
    bundle     Build an offline bundle (for the cloud drive) for one card
    upload     Upload components / catalog to the HF repo

Every component zip contains ``component.json`` (id, kind and runtime manifest) and is
described in the catalog by size + sha256; the client refuses anything that does not match.
"""
import argparse
import base64
import datetime as dt
import fnmatch
import glob
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ACCEL = os.path.join(ROOT, "accel")
COMPONENTS_DIR = os.path.join(ACCEL, "components")
BACKENDS_DIR = os.path.join(ACCEL, "backends")
BUILTIN_CATALOG = os.path.join(ROOT, "app", "hal", "catalog_builtin.json")
HF_REPO = os.environ.get("HF_ACCEL_REPO", "SmailSnail/PowerToolsAccel")
ZIP_DATE = (2026, 1, 1, 0, 0, 0)
BACKEND_ORDER = ["cpu", "nvidia-cuda13", "nvidia-cuda12", "intel-gpu", "amd-gpu"]


def log(msg):
    print(msg, flush=True)


def load_yaml_dir(path):
    items = {}
    for file in sorted(glob.glob(os.path.join(path, "*.yaml"))):
        with open(file, "r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp)
        items[data["id"]] = data
    return items


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "powertools-accel-build"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return resp.read()


def _download(url, cache_dir, expected_sha):
    os.makedirs(cache_dir, exist_ok=True)
    name = os.path.basename(url.split("?")[0]).replace("%2F", "_")
    path = os.path.join(cache_dir, name)
    cached = os.path.exists(path) and (not expected_sha or sha256_file(path) == expected_sha)
    if not cached:
        log(f"  downloading {url}")
        tmp = path + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "powertools-accel-build"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as fp:
            shutil.copyfileobj(resp, fp, 1 << 20)
        os.replace(tmp, path)
    actual = sha256_file(path)
    if expected_sha and actual != expected_sha:
        raise SystemExit(f"sha256 mismatch for {url}: {actual} != {expected_sha}")
    return path, actual


def _github_asset_digest(asset):
    headers = {"User-Agent": "powertools-accel-build", "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    tag = urllib.request.quote(asset["tag"], safe="")
    data = json.loads(_get(f"https://api.github.com/repos/{asset['repo']}/releases/tags/{tag}", headers))
    for item in data.get("assets", []):
        if item.get("name") == asset["name"]:
            digest = item.get("digest") or ""
            return digest.split(":", 1)[1] if digest.startswith("sha256:") else ""
    raise SystemExit(f"asset {asset['name']} not found in {asset['repo']}@{asset['tag']}")


def _fetch_source(src, cache_dir, allow_unpinned):
    kind = src["type"]
    if kind == "pypi":
        meta = json.loads(_get(f"https://pypi.org/pypi/{src['package']}/{src['version']}/json"))
        files = [f for f in meta["urls"] if f["filename"].endswith(".whl") and src.get("file_match", "") in f["filename"]]
        if not files:
            raise SystemExit(f"no wheel matching {src.get('file_match')} for {src['package']}=={src['version']}")
        wheel = files[0]
        path, sha = _download(wheel["url"], cache_dir, wheel["digests"]["sha256"])
        return zipfile.ZipFile(path), {"pypi": f"{src['package']}=={src['version']}", "file": wheel["filename"], "sha256": sha}
    if kind == "url":
        sha = src.get("sha256") or ""
        if not sha and src.get("github_asset"):
            try:
                sha = _github_asset_digest(src["github_asset"])
            except Exception as exc:
                if not allow_unpinned:
                    raise
                log(f"  warning: could not read the release digest ({exc}); continuing unpinned")
        if not sha and not allow_unpinned:
            raise SystemExit(f"no sha256 for {src['url']} (set sha256 or use --allow-unpinned)")
        path, sha = _download(src["url"], cache_dir, sha)
        return zipfile.ZipFile(path), {"url": src["url"], "sha256": sha}
    if kind == "local":
        base = os.path.join(ROOT, src["path"])
        if not os.path.isdir(base):
            raise SystemExit(f"local source {base} does not exist (run the build workflow first)")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for dirpath, _dirs, files in os.walk(base):
                for name in files:
                    full = os.path.join(dirpath, name)
                    zf.write(full, os.path.relpath(full, base).replace(os.sep, "/"))
        buf.seek(0)
        return zipfile.ZipFile(buf), {"local": src["path"]}
    raise SystemExit(f"unknown source type {kind}")


def _selected(name, src):
    includes = src.get("include") or ["*"]
    excludes = src.get("exclude") or []
    if name.endswith("/"):
        return False
    return any(fnmatch.fnmatch(name, p) for p in includes) and not any(fnmatch.fnmatch(name, p) for p in excludes)


def build_component(spec, out_dir, cache_dir, allow_unpinned=False):
    cid = spec["id"]
    log(f"[component] {cid}")
    files = {}
    upstream = []
    for src in spec["sources"]:
        reader, info = _fetch_source(src, cache_dir, allow_unpinned)
        upstream.append(info)
        strip = src.get("strip", "")
        dest = src.get("dest", "")
        with reader:
            for name in reader.namelist():
                if not _selected(name, src):
                    continue
                target = name[len(strip):] if strip and name.startswith(strip) else name
                target = dest + target
                if not target or target.startswith("/") or ".." in target.split("/"):
                    raise SystemExit(f"bad member path {name}")
                files[target] = reader.read(name)
    if not files:
        raise SystemExit(f"{cid}: no files selected")
    manifest = {"id": cid, "kind": spec["kind"], "platform": spec.get("platform")}
    manifest.update(spec.get("manifest") or {})
    for rel in [manifest.get("entry")] + list(manifest.get("preload", [])):
        if rel and rel not in files:
            raise SystemExit(f"{cid}: manifest references missing file {rel}")
    files["component.json"] = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, f"{cid}.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, files[name])
    meta = {
        "id": cid,
        "kind": spec["kind"],
        "size": os.path.getsize(zip_path),
        "sha256": sha256_file(zip_path),
        "unpacked_size": sum(len(v) for v in files.values()),
        "upstream": upstream,
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    with open(os.path.join(out_dir, f"{cid}.meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
    log(f"  -> {zip_path} ({meta['size'] / 1048576:.1f} MB, sha256 {meta['sha256'][:12]}…)")
    return meta


def referenced_components(backend):
    ids = []
    core = backend.get("core") or {}
    if core.get("component"):
        ids.append(core["component"])
    if backend.get("plugin"):
        ids.append(backend["plugin"])
    for entry in backend.get("components") or []:
        if isinstance(entry, str):
            ids.append(entry)
        else:
            for option in entry.get("select", []):
                ids.append(option.get("use") or option.get("else"))
    return [i for i in ids if i]


def _hf_meta(cid):
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HF_REPO, f"components/{cid}/{cid}.meta.json", token=os.environ.get("HF_TOKEN"))
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception as exc:
        log(f"  no published metadata for {cid}: {exc}")
        return None


def generate_catalog(meta_dirs, catalog_version, min_app_version="0", channel="stable", hf_metas=False):
    components = load_yaml_dir(COMPONENTS_DIR)
    backends = load_yaml_dir(BACKENDS_DIR)
    metas = {}
    for directory in meta_dirs:
        for file in glob.glob(os.path.join(directory, "*.meta.json")):
            with open(file, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
            metas[meta["id"]] = meta
    if hf_metas:
        for backend in backends.values():
            for cid in referenced_components(backend):
                if cid not in metas:
                    meta = _hf_meta(cid)
                    if meta:
                        metas[cid] = meta
    catalog_components = {}
    ordered = sorted(backends.values(), key=lambda b: (BACKEND_ORDER.index(b["id"]) if b["id"] in BACKEND_ORDER else 99, b["id"]))
    for backend in ordered:
        for cid in referenced_components(backend):
            if cid not in components:
                raise SystemExit(f"backend {backend['id']} references unknown component {cid}")
            spec = components[cid]
            meta = metas.get(cid, {})
            entry = {
                "kind": spec["kind"],
                "platform": spec.get("platform"),
                "size": int(meta.get("size") or 0),
                "unpacked_size": int(meta.get("unpacked_size") or 0),
                "sha256": meta.get("sha256", ""),
                "sources": [f"hf://{HF_REPO}/components/{cid}/{cid}.zip"] if meta.get("sha256") else [],
                "license": spec.get("license", ""),
            }
            if spec.get("python_abi"):
                entry["python_abi"] = spec["python_abi"]
            catalog_components[cid] = entry
    catalog = {
        "schema": 1,
        "catalog_version": catalog_version,
        "channel": channel,
        "min_app_version": min_app_version,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "components": catalog_components,
        "backends": [{k: v for k, v in b.items()} for b in ordered],
    }
    return catalog


def _load_private_key(path=None):
    from cryptography.hazmat.primitives import serialization
    data = os.environ.get("CATALOG_SIGN_KEY", "").encode() if not path else open(path, "rb").read()
    if not data:
        raise SystemExit("signing key missing: set CATALOG_SIGN_KEY or pass --key")
    if b"\n" not in data:
        data = data.replace(b"\\r\\n", b"\n").replace(b"\\n", b"\n").replace(b"\\r", b"\n")
    try:
        return serialization.load_pem_private_key(data, password=None)
    except ValueError as exc:
        raise SystemExit(
            "invalid CATALOG_SIGN_KEY: expected the complete, unencrypted PEM private key "
            "generated by `accel_build.py keygen`; store the PEM contents as a multiline "
            "GitHub Environment secret (do not base64-encode or quote it)"
        ) from exc


def sign_file(path, key_path=None):
    key = _load_private_key(key_path)
    with open(path, "rb") as fp:
        payload = fp.read()
    signature = base64.b64encode(key.sign(payload))
    with open(path + ".sig", "wb") as fp:
        fp.write(signature + b"\n")
    log(f"signed {path}")


def keygen(private_out):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    if os.path.abspath(private_out).startswith(ROOT + os.sep):
        raise SystemExit("refusing to write the private key inside the repository")
    key = Ed25519PrivateKey.generate()
    private_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    public_pem = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    os.makedirs(os.path.dirname(os.path.abspath(private_out)), exist_ok=True)
    with open(private_out, "wb") as fp:
        fp.write(private_pem)
    os.chmod(private_out, 0o600)
    for path in (os.path.join(ROOT, "app", "hal", "catalog_pub.pem"), os.path.join(ACCEL, "keys", "catalog_pub.pem")):
        with open(path, "wb") as fp:
            fp.write(public_pem)
    log(f"private key: {private_out}  (store it as the GitHub secret CATALOG_SIGN_KEY)")
    log("public key written to app/hal/catalog_pub.pem and accel/keys/catalog_pub.pem")


def build_bundle(card_id, dist_dir, out_dir):
    backends = load_yaml_dir(BACKENDS_DIR)
    backend = backends[card_id]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"powertools-accel-{card_id}-{backend['version']}.zip")
    names = {}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for cid in referenced_components(backend):
            src = os.path.join(dist_dir, f"{cid}.zip")
            if not os.path.exists(src):
                log(f"  skip {cid} (not built)")
                continue
            zf.write(src, f"components/{cid}.zip")
            names[cid] = f"components/{cid}.zip"
        zf.writestr("bundle.json", json.dumps({"card": card_id, "version": str(backend["version"]), "components": names}, indent=2))
    log(f"bundle: {path}")


def upload(paths_in_repo, token=None):
    from huggingface_hub import HfApi
    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    for local, remote in paths_in_repo:
        log(f"upload {local} -> {HF_REPO}/{remote}")
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=HF_REPO, repo_type="model")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("component")
    p.add_argument("ids", nargs="*", help="component ids (default: all)")
    p.add_argument("--platform", default="win_amd64")
    p.add_argument("--out", default=os.path.join(ROOT, "build", "accel"))
    p.add_argument("--cache", default=os.path.join(ROOT, "build", "accel-cache"))
    p.add_argument("--skip-local", action="store_true", help="skip components built by other workflows")
    p.add_argument("--allow-unpinned", action="store_true")

    p = sub.add_parser("catalog")
    p.add_argument("--meta", action="append", default=[], help="directory with *.meta.json (repeatable)")
    p.add_argument("--version", default=dt.datetime.now(dt.timezone.utc).strftime("%Y.%m.%d.%H%M"))
    p.add_argument("--min-app-version", default="0")
    p.add_argument("--channel", default="stable")
    p.add_argument("--out", default=os.path.join(ROOT, "build", "catalog", "catalog.json"))
    p.add_argument("--builtin", action="store_true", help=f"also write {os.path.relpath(BUILTIN_CATALOG, ROOT)}")
    p.add_argument("--hf-metas", action="store_true", help="fill missing component metadata from the HF repo")

    p = sub.add_parser("sign")
    p.add_argument("file")
    p.add_argument("--key", help="private key PEM (default: $CATALOG_SIGN_KEY)")

    p = sub.add_parser("keygen")
    p.add_argument("private_out")

    p = sub.add_parser("bundle")
    p.add_argument("card")
    p.add_argument("--dist", default=os.path.join(ROOT, "build", "accel"))
    p.add_argument("--out", default=os.path.join(ROOT, "build", "bundles"))

    p = sub.add_parser("upload")
    p.add_argument("--components", help="directory with component zips")
    p.add_argument("--catalog", help="directory with catalog.json(.sig)")
    p.add_argument("--channel", default="stable")

    args = parser.parse_args()
    if args.cmd == "component":
        specs = load_yaml_dir(COMPONENTS_DIR)
        ids = args.ids or [cid for cid, s in specs.items() if s.get("platform") in (args.platform, "any")]
        for cid in ids:
            spec = specs[cid]
            if args.skip_local and any(s["type"] == "local" for s in spec["sources"]):
                log(f"[component] {cid}: skipped (local source)")
                continue
            build_component(spec, args.out, args.cache, args.allow_unpinned)
    elif args.cmd == "catalog":
        catalog = generate_catalog(args.meta, args.version, args.min_app_version, args.channel, args.hf_metas)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(catalog, fp, indent=2, ensure_ascii=False)
        log(f"catalog {catalog['catalog_version']} -> {args.out}")
        if args.builtin:
            shutil.copyfile(args.out, BUILTIN_CATALOG)
            log(f"builtin snapshot -> {BUILTIN_CATALOG}")
    elif args.cmd == "sign":
        sign_file(args.file, args.key)
    elif args.cmd == "keygen":
        keygen(args.private_out)
    elif args.cmd == "bundle":
        build_bundle(args.card, args.dist, args.out)
    elif args.cmd == "upload":
        pairs = []
        if args.components:
            for zip_path in sorted(glob.glob(os.path.join(args.components, "*.zip"))):
                cid = os.path.basename(zip_path)[:-4]
                pairs.append((zip_path, f"components/{cid}/{cid}.zip"))
                meta = zip_path[:-4] + ".meta.json"
                if os.path.exists(meta):
                    pairs.append((meta, f"components/{cid}/{cid}.meta.json"))
        if args.catalog:
            for name in ("catalog.json", "catalog.json.sig"):
                pairs.append((os.path.join(args.catalog, name), f"catalog/{args.channel}/{name}"))
        upload(pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
