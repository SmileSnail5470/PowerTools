import logging
import os
import re
import threading


logger = logging.getLogger("hal.graph_compat")


UINT8, INT8, UINT16, INT16, INT32, BOOL = 2, 3, 4, 5, 6, 9
WIDENABLE = frozenset({BOOL, UINT8, INT8, UINT16, INT16})
DTYPE_NAMES = {"bool": BOOL, "uint8": UINT8, "int8": INT8, "uint16": UINT16, "int16": INT16}
DATA_INPUTS = {
    "Concat": None,
    "Expand": (0,),
    "Flatten": (0,),
    "Gather": (0,),
    "GatherElements": (0,),
    "GatherND": (0,),
    "Identity": (0,),
    "Pad": (0, 2),
    "Reshape": (0,),
    "ScatterElements": (0, 2),
    "ScatterND": (0, 2),
    "Slice": (0,),
    "Split": (0,),
    "Squeeze": (0,),
    "Tile": (0,),
    "Transpose": (0,),
    "Unsqueeze": (0,),
    "Where": (1, 2),
}

# OpenVINO reports bool tensors as u8 on the GPU plugin.
_OV_DTYPES = {"u8": {BOOL, UINT8}, "boolean": {BOOL}, "i8": {INT8}, "u16": {UINT16}, "i16": {INT16}}
_OV_NO_LAYOUT = re.compile(r"No layout format available for (\w+):(\S+?), impl_type: .*?data_type: (\w+)\)")
_LOWER_OPS = {name.lower(): name for name in DATA_INPUTS}


def _import_onnx():
    try:
        import onnx
        return onnx
    except ImportError:
        return None


def _model_bytes(model):
    if isinstance(model, (bytes, bytearray)):
        return bytes(model)
    if isinstance(model, memoryview):
        return model.tobytes()
    if isinstance(model, (str, os.PathLike)) and os.path.isfile(model):
        with open(model, "rb") as f:
            return f.read()
    return None


def _collect_types(graph, types):
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        elem = value.type.tensor_type.elem_type
        if elem:
            types[value.name] = elem
    for init in graph.initializer:
        types[init.name] = init.data_type
    for node in graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to":
                    types[node.output[0]] = attr.i
        elif node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    types[node.output[0]] = attr.t.data_type
    return types


def _constant_values(graph):
    values = {init.name: init for init in graph.initializer if init.data_location != 1}  # 1 = EXTERNAL
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    values[node.output[0]] = attr.t
    return values


def _fix_reshape_allowzero(onnx, graph):
    """Switch Reshape(allowzero=1) to allowzero=0.

    The DirectML plugin ignores the target shape of allowzero=1 nodes (the output keeps the
    input shape), which makes later ops read out of bounds and resets the GPU
    (DXGI_ERROR_DEVICE_REMOVED). Both modes agree unless the shape tensor holds a 0 at runtime;
    constant shapes containing 0 are left alone. Shapes computed at runtime (PyTorch exports
    allowzero=1 everywhere) only hold a 0 for empty tensors, where allowzero=0 at worst raises a
    shape error instead of returning an empty tensor.
    """
    consts = _constant_values(graph)
    count = 0
    for node in graph.node:
        if node.op_type != "Reshape" or len(node.input) < 2:
            continue
        attr = next((a for a in node.attribute if a.name == "allowzero"), None)
        if attr is None or attr.i == 0:
            continue
        if node.input[1] in consts and (onnx.numpy_helper.to_array(consts[node.input[1]]) == 0).any():
            continue
        attr.i = 0
        count += 1
    return count


FIXES = {
    "reshape_allowzero": (b"allowzero", _fix_reshape_allowzero),
}


class GraphCompat:
    def __init__(self, rules=(), fixes=(), max_retries=4):
        self._rules = {}
        self._lock = threading.Lock()
        self.max_retries = max_retries
        self.fixes = tuple(name for name in fixes if name in FIXES)
        for op_type, dtypes in rules:
            self.add(op_type, dtypes)

    @classmethod
    def from_options(cls, entries, defaults=(), fixes=()):
        """catalog list like: "options": { "graph_compat": [{"op": "GatherND", "dtypes": ["bool", "uint8"]}] }"""
        rules = list(defaults)
        for entry in entries or []:
            try:
                rules.append((entry["op"], [DTYPE_NAMES[d] for d in entry["dtypes"]]))
            except (KeyError, TypeError):
                logger.warning(f"Ignoring invalid graph_compat entry: {entry!r}")
        return cls(rules, fixes)

    @property
    def rules(self):
        with self._lock:
            return {op: set(dtypes) for op, dtypes in self._rules.items()}

    def add(self, op_type, dtypes):
        if op_type not in DATA_INPUTS:
            logger.warning(f"graph_compat: {op_type} is not a pure data-movement op, rule ignored")
            return False
        dtypes = set(dtypes) & WIDENABLE
        with self._lock:
            current = self._rules.setdefault(op_type, set())
            added = not dtypes <= current
            current |= dtypes
        return added

    def rewrite(self, model):
        rules = self.rules
        if not rules and not self.fixes:
            return model, 0
        data = _model_bytes(model)
        if data is None:
            return model, 0
        rules = {op: dtypes for op, dtypes in rules.items() if op.encode() in data}
        fixes = [FIXES[name][1] for name in self.fixes if FIXES[name][0] in data]
        if not rules and not fixes:
            return model, 0
        onnx = _import_onnx()
        if onnx is None:
            logger.warning("onnx package not installed, graph compatibility rewrites are disabled")
            return model, 0
        try:
            proto = onnx.load_model_from_string(data)
            count = self._patch(onnx, proto, rules) if rules else 0
            count += sum(fix(onnx, proto.graph) for fix in fixes)
            if not count:
                return model, 0
            return proto.SerializeToString(), count
        except Exception as exc:
            logger.warning(f"graph_compat rewrite skipped: {exc}")
            return model, 0

    def learn(self, error_text, model=None):
        match = _OV_NO_LAYOUT.search(str(error_text))
        if not match:
            return False
        ov_op, node_ref, ov_dtype = match.groups()
        dtypes = _OV_DTYPES.get(ov_dtype)
        if not dtypes:
            return False
        op_type = self._find_op_type(model, node_ref) or _LOWER_OPS.get(ov_op.lower())
        if op_type is None or op_type not in DATA_INPUTS:
            return False
        added = self.add(op_type, dtypes)
        if added:
            names = sorted(k for k, v in DTYPE_NAMES.items() if v in dtypes)
            logger.warning(
                f"graph_compat: device has no {ov_dtype} kernel for {op_type} (node {node_ref}); "
                f"widening to int32 from now on. Add {{\"op\": \"{op_type}\", \"dtypes\": {names}}} "
                f"to the backend's options.graph_compat to skip this retry."
            )
        return added

    @staticmethod
    def _find_op_type(model, node_ref):
        onnx = _import_onnx()
        data = _model_bytes(model) if model is not None else None
        if onnx is None or data is None or node_ref.encode() not in data:
            return None
        try:
            graph = onnx.load_model_from_string(data).graph
        except Exception:
            return None
        for node in graph.node:
            if node.name == node_ref or node_ref in node.output:
                return node.op_type
        return None

    @staticmethod
    def _data_indices(node):
        indices = DATA_INPUTS[node.op_type]
        if indices is None:
            indices = range(len(node.input))
        return [i for i in indices if i < len(node.input) and node.input[i]]

    def _patch(self, onnx, model, rules):
        graph = model.graph
        candidates = [n for n in graph.node if n.op_type in rules]
        if not candidates:
            return 0
        types = _collect_types(graph, {})
        if any(node.input[i] not in types for node in candidates for i in self._data_indices(node)):
            try:
                inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
                _collect_types(inferred.graph, types)
            except Exception as exc:
                logger.debug(f"shape inference failed: {exc}")

        make_node = onnx.helper.make_node
        nodes, count = [], 0
        for node in graph.node:
            widen = rules.get(node.op_type)
            indices = self._data_indices(node) if widen else []
            src_types = {types.get(node.input[i]) for i in indices}
            if not indices or len(src_types) != 1 or next(iter(src_types)) not in widen:
                nodes.append(node)
                continue
            src_type = next(iter(src_types))
            tag = node.name or node.output[0]
            for i in indices:
                wide = f"{node.input[i]}__compat_i32__{tag}__{i}"
                nodes.append(make_node("Cast", [node.input[i]], [wide], to=INT32, name=f"{tag}__compat_in{i}"))
                node.input[i] = wide
            back = []
            for k, out in enumerate(node.output):
                if not out:
                    continue
                wide = f"{out}__compat_i32"
                node.output[k] = wide
                back.append(make_node("Cast", [wide], [out], to=src_type, name=f"{tag}__compat_out{k}"))
            nodes.append(node)
            nodes.extend(back)
            count += 1
        if count:
            del graph.node[:]
            graph.node.extend(nodes)
        return count
