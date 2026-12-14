from dataclasses import dataclass, field
from app.hal import state as state_mod
from app.hal.core import core_satisfied_by_builtin


def _cc_tuple(cc):
    if not cc:
        return None
    try:
        major, minor = str(cc).split(".")
        return int(major), int(minor)
    except ValueError:
        return None


def arch_supported(cc, sass_archs):
    dev = _cc_tuple(cc)
    if dev is None:
        return False
    for arch in sass_archs or []:
        built = _cc_tuple(arch)
        if built and built[0] == dev[0] and built[1] <= dev[1]:
            return True
    return False


def device_facts(hw, gpu=None):
    facts = {
        "platform": hw.platform,
        "os_build": hw.os_build,
        "driver_cuda": hw.cuda_driver_version or 0,
        "nvidia_driver": hw.nvidia_driver,
        "vendor": None,
        "cc": None,
        "discrete": False,
        "dedicated_mb": 0,
        "name": hw.cpu_name or "CPU",
        "index": None,
        "vendor_id": None,
        "device_id": None,
    }
    if gpu is not None:
        facts.update({
            "vendor": gpu.vendor,
            "cc": gpu.compute_capability,
            "discrete": gpu.discrete,
            "dedicated_mb": gpu.memory_mb,
            "name": gpu.name,
            "index": gpu.index,
            "vendor_id": gpu.vendor_id,
            "device_id": gpu.device_id,
            "nvml_index": gpu.nvml_index,
        })
    return facts


def eval_condition(cond, facts):
    if not cond:
        return True
    for key, expected in cond.items():
        if key == "any":
            if not any(eval_condition(c, facts) for c in expected):
                return False
        elif key == "all":
            if not all(eval_condition(c, facts) for c in expected):
                return False
        elif key == "not":
            if eval_condition(expected, facts):
                return False
        elif key == "vendor":
            allowed = [expected] if isinstance(expected, str) else list(expected)
            if facts.get("vendor") not in allowed:
                return False
        elif key in ("cc_lt", "cc_ge"):
            dev = _cc_tuple(facts.get("cc"))
            ref = _cc_tuple(expected)
            if dev is None or ref is None:
                return False
            if key == "cc_lt" and not dev < ref:
                return False
            if key == "cc_ge" and not dev >= ref:
                return False
        elif key == "driver_cuda_ge":
            if int(facts.get("driver_cuda") or 0) < int(expected):
                return False
        elif key == "os_build_ge":
            if int(facts.get("os_build") or 0) < int(expected):
                return False
        elif key == "discrete":
            if bool(facts.get("discrete")) != bool(expected):
                return False
        elif key == "min_dedicated_mb":
            if int(facts.get("dedicated_mb") or 0) < int(expected):
                return False
        elif key == "platform":
            allowed = [expected] if isinstance(expected, str) else list(expected)
            if facts.get("platform") not in allowed:
                return False
        else:
            return False
    return True


def _cuda_text(version):
    return f"{version // 1000}.{(version % 1000) // 10}"


@dataclass
class Evaluation:
    compatible: bool
    reasons: list = field(default_factory=list)
    score: int = 0
    facts: dict = field(default_factory=dict)


def _check_device(requires, facts):
    reasons = []
    vendor = requires.get("vendor")
    if vendor:
        allowed = [vendor] if isinstance(vendor, str) else list(vendor)
        if "any_gpu" in allowed:
            if facts.get("vendor") is None:
                reasons.append("未检测到可用的显卡")
        elif facts.get("vendor") not in allowed:
            names = "/".join(a.upper() if a in ("amd",) else a.capitalize() for a in allowed)
            reasons.append(f"未检测到 {names} 显卡")
    if reasons:
        return reasons
    archs = requires.get("sass_archs")
    if archs:
        if not facts.get("cc"):
            reasons.append("无法读取显卡计算能力，请安装或更新 NVIDIA 驱动")
        elif not arch_supported(facts["cc"], archs):
            reasons.append(f"{facts.get('name')} 的计算能力为 {facts['cc']}，该组件不支持此显卡架构")
    min_driver = requires.get("min_driver_cuda")
    if min_driver and not reasons:
        current = int(facts.get("driver_cuda") or 0)
        if current < int(min_driver):
            have = f"驱动支持的最高 CUDA 版本为 {_cuda_text(current)}" if current else "未检测到 NVIDIA 驱动"
            reasons.append(f"{have}，需要 {_cuda_text(int(min_driver))} 或更新，请升级显卡驱动")
    min_build = requires.get("min_os_build")
    if min_build and int(facts.get("os_build") or 0) < int(min_build):
        reasons.append(f"需要 Windows build {min_build} 或更新")
    extra = requires.get("when")
    if extra and not eval_condition(extra, facts):
        reasons.append(requires.get("when_reason", "当前硬件不满足要求"))
    return reasons


def evaluate_backend(backend, hw):
    requires = backend.get("requires") or {}
    score_spec = backend.get("score") or {}
    if requires.get("vendor"):
        candidates = [device_facts(hw, gpu) for gpu in hw.hardware_gpus()]
    else:
        candidates = [device_facts(hw)]  # CPU-only backends
    best = None
    first_reasons = None
    vendor_reasons = None
    for facts in candidates:
        reasons = _check_device(requires, facts)
        if reasons:
            if first_reasons is None:
                first_reasons = reasons
            if vendor_reasons is None and not reasons[0].startswith("未检测到"):
                vendor_reasons = reasons
            continue
        score = int(score_spec.get("base", 0))
        for rule in score_spec.get("rules", []):
            if eval_condition(rule.get("when", {}), facts):
                score += int(rule.get("add", 0))
        key = (score, facts.get("dedicated_mb") or 0)
        if best is None or key > best[0]:
            best = (key, Evaluation(True, [], score, facts))
    if best is not None:
        return best[1]
    if not candidates:
        first_reasons = ["未检测到可用的显卡"]
    return Evaluation(False, vendor_reasons or first_reasons or ["当前硬件不满足要求"], 0, {})


@dataclass
class CardStatus:
    id: str
    name: str
    description: str
    impl: str
    version: str
    channel: str
    size: int
    compatible: bool
    reasons: list
    score: int
    downloadable: bool
    builtin: bool = False
    recommended: bool = False
    installed_version: str | None = None
    active: bool = False
    update_available: bool = False
    probe: dict | None = None
    device_name: str = ""
    supports_local_runtime: bool = False
    local_runtime: bool = False
    facts: dict = field(default_factory=dict)

    @property
    def installed(self):
        return self.builtin or self.installed_version is not None

    @property
    def probe_ok(self):
        return self.builtin or bool(self.probe and self.probe.get("ok"))


def backend_size(catalog, backend, facts, local_runtime=False):
    from app.hal.catalog import resolve_components

    total = 0
    ids = resolve_components(backend, facts)
    core = backend.get("core") or {}
    if core.get("component") and not core_satisfied_by_builtin(core):
        ids.append(core["component"])
    if backend.get("plugin"):
        ids.append(backend["plugin"])
    for cid in ids:
        comp = catalog.components.get(cid, {})
        if local_runtime and comp.get("kind") == "native_libs":
            continue
        total += int(comp.get("size") or 0)
    return total


def card_statuses(catalog, hw, state):
    from app.hal.catalog import resolve_components

    cards = []
    active = state.get("active") or {}
    for backend in catalog.backends_for_host():
        card_id = backend["id"]
        builtin = backend.get("impl") == "cpu"
        evaluation = evaluate_backend(backend, hw)
        facts = evaluation.facts or device_facts(hw)
        ids = resolve_components(backend, facts) if evaluation.compatible else []
        if backend.get("plugin"):
            ids.append(backend["plugin"])
        core = backend.get("core") or {}
        if core.get("component") and not core_satisfied_by_builtin(core):
            ids.append(core["component"])
        downloadable = builtin or (evaluation.compatible and all(catalog.component_downloadable(c) for c in ids))
        installed = state_mod.installed_versions(state, card_id)
        installed_version = installed[-1] if installed else None
        record = state_mod.get_record(state, card_id, installed_version) if installed_version else None
        status = CardStatus(
            id=card_id,
            name=backend.get("name", card_id),
            description=backend.get("description", ""),
            impl=backend.get("impl", ""),
            version=str(backend.get("version", "")),
            channel=backend.get("channel", "stable"),
            size=0 if builtin else backend_size(catalog, backend, facts),
            compatible=evaluation.compatible,
            reasons=list(evaluation.reasons),
            score=evaluation.score,
            downloadable=downloadable,
            builtin=builtin,
            installed_version=installed_version,
            active=(builtin and not active) or (active.get("card") == card_id),
            update_available=bool(installed_version and installed_version != str(backend.get("version"))),
            probe=state_mod.probe_result(state, card_id, installed_version) if installed_version else None,
            device_name=facts.get("name", "") if evaluation.compatible else "",
            supports_local_runtime=bool(backend.get("supports_local_runtime")),
            local_runtime=bool(record and record.get("local_runtime")),
            facts=facts,
        )
        if evaluation.compatible and not downloadable and not builtin:
            status.reasons.append("组件尚未发布，请稍后刷新")
        cards.append(status)
    stable = [c for c in cards if c.compatible and c.channel == "stable"]
    if stable:
        best = max(stable, key=lambda c: c.score)
        best.recommended = True
    return cards


def recommended_card(cards):
    return next((c for c in cards if c.recommended), None)

