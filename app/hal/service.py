import logging
from app.hal import packages, state as state_mod
from app.hal.catalog import get_catalog
from app.hal.hardware import detect
from app.hal.paths import AccelLayout, use_hf_mirror
from app.hal.probe import run_probe
from app.hal.rules import card_statuses, device_facts, evaluate_backend


logger = logging.getLogger("hal.service")


class AccelService:
    def __init__(self, root=None):
        self.layout = AccelLayout(root)
        self._catalog = None

    def catalog(self, refresh=False):
        if self._catalog is None or refresh:
            self._catalog = get_catalog(self.layout, refresh=refresh, use_mirror=use_hf_mirror())
        return self._catalog

    @staticmethod
    def hardware(refresh=False):
        return detect(refresh=refresh)

    def state(self):
        return state_mod.load_state(self.layout)

    def cards(self, refresh_catalog=False, refresh_hardware=False):
        hw = self.hardware(refresh_hardware)
        catalog = self.catalog(refresh_catalog)
        return hw, catalog, card_statuses(catalog, hw, self.state())

    def _facts(self, backend):
        hw = self.hardware()
        evaluation = evaluate_backend(backend, hw)
        if not evaluation.compatible:
            raise packages.InstallError("；".join(evaluation.reasons))
        return evaluation.facts or device_facts(hw)

    def install(self, card_id, progress=None, cancel=None, local_runtime=False):
        progress = progress or (lambda *a: None)
        catalog = self.catalog()
        backend = catalog.backend(card_id)
        if backend is None:
            raise packages.InstallError(f"目录中没有 {card_id}")
        facts = self._facts(backend)
        record = packages.install_backend(
            self.layout, 
            catalog, 
            backend, 
            facts, 
            progress=progress, 
            cancel=cancel, 
            use_mirror=use_hf_mirror(), 
            local_runtime=local_runtime
        )
        return record, self._probe_and_activate(record, backend, progress)

    def import_bundle(self, path, progress=None, cancel=None):
        progress = progress or (lambda *a: None)
        catalog = self.catalog()
        import json
        import zipfile
        with zipfile.ZipFile(path) as zf:
            card_id = json.loads(zf.read(packages.BUNDLE_MANIFEST).decode("utf-8")).get("card")
        backend = catalog.backend(card_id)
        if backend is None:
            raise packages.InstallError(f"目录中没有 {card_id}，请先刷新目录")
        facts = self._facts(backend)
        record = packages.import_bundle(self.layout, catalog, path, facts, progress=progress, cancel=cancel)
        return record, self._probe_and_activate(record, backend, progress)

    def _probe_and_activate(self, record, backend, progress):
        progress("probe", "正在自检…", 0, 0)
        result = run_probe(record["card"], record["version"], spec=backend.get("probe"), layout=self.layout)
        state = self.state()
        active = state.get("active") or {}
        if result.get("ok"):
            if not active or active.get("card") == record["card"]:
                packages.activate_backend(self.layout, record["card"], record["version"])
        return result

    def reprobe(self, card_id, version=None):
        state = self.state()
        version = version or (state_mod.installed_versions(state, card_id) or [None])[-1]
        if version is None:
            raise packages.InstallError(f"{card_id} 未安装")
        backend = self.catalog().backend(card_id) or {}
        return run_probe(card_id, version, spec=backend.get("probe"), layout=self.layout)

    def set_active(self, card_id):
        if card_id == "cpu":
            return packages.deactivate(self.layout)
        state = self.state()
        versions = state_mod.installed_versions(state, card_id)
        good = [v for v in versions if (state_mod.probe_result(state, card_id, v) or {}).get("ok")]
        if not good:
            raise packages.InstallError("该加速组件尚未通过自检")
        return packages.activate_backend(self.layout, card_id, good[-1])

    def uninstall(self, card_id):
        return packages.uninstall_backend(self.layout, card_id)

    def dismiss(self, card_id):
        def mutate(state):
            if card_id not in state["dismissed"]:
                state["dismissed"].append(card_id)
        state_mod.update_state(mutate, self.layout)

    def active_needs_reprobe(self):
        state = self.state()
        record = state_mod.active_record(state)
        if not record:
            return None
        probe = state_mod.probe_result(state, record["card"], record["version"]) or {}
        if probe.get("fingerprint") and probe["fingerprint"] != self.hardware().fingerprint():
            return record
        return None
