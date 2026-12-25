"""onnxruntime session management for the ProPainter sub-models (no torch dependency)."""
import gc
import json
import os

import numpy as np
import onnxruntime as ort

MODEL_NAMES = (
    "raft_encoder", "raft_corr", "raft_step", "raft_upsample",
    "fc_encoder", "fc_backward_step", "fc_forward_step", "fc_decoder",
    "pp_img_prop_step", "pp_encoder", "pp_backward_step", "pp_forward_step", "pp_transformer",
)

STAGES = {
    "raft": ("raft_encoder", "raft_corr", "raft_step", "raft_upsample"),
    "flow_completion": ("fc_encoder", "fc_backward_step", "fc_forward_step", "fc_decoder"),
    "img_propagation": ("pp_img_prop_step",),
    "inpaint": ("pp_encoder", "pp_backward_step", "pp_forward_step", "pp_transformer"),
}


def default_providers():
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def default_session_options(intra_op_num_threads=0, low_memory=False):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    if intra_op_num_threads > 0:
        so.intra_op_num_threads = intra_op_num_threads
    so.log_severity_level = 3
    if low_memory:
        # input shapes change between calls (clip / window sizes) -> memory patterns are of little use
        so.enable_mem_pattern = False
    return so


class OrtBackend:
    """Lazily creates one InferenceSession per sub-model.

    model_dir layout: <model_dir>/<precision>/<name>.onnx with precision in {"fp32", "fp16"}.
    `precision` may also be a dict {model_name: precision} for mixed setups.

    run(name, feeds) returns numpy arrays. On CUDA, `run(..., device_out=True)` keeps outputs on the
    GPU (OrtValue) so recurrent loops do not copy tensors back and forth; `to_numpy` converts.
    """

    def __init__(self, model_dir, precision="fp32", providers=None, provider_options=None,
                 session_options=None, intra_op_num_threads=0, low_memory=False, session_factory=None,
                 enable_cpu_mem_arena=None):
        self.model_dir = model_dir
        if precision == "fp16":
            # same as ProPainter --fp16: RAFT stays fp32 (flow accuracy), the rest runs in fp16
            precision = {name: ("fp32" if name.startswith("raft_") else "fp16") for name in MODEL_NAMES}
        self.precision = precision
        self.providers = providers or default_providers()
        self.provider_options = provider_options
        self.low_memory = low_memory
        self.session_factory = session_factory
        self._sessions = {}
        self.use_cuda = self.providers[0] == "CUDAExecutionProvider" if self.providers else False
        if session_options is None:
            session_options = default_session_options(intra_op_num_threads, low_memory)
            # dynamic NonZero/attention sizes make the CPU arena grow to several GB; disabling it
            # cuts peak RAM roughly in half with identical outputs (~10% CPU time trade-off).
            if enable_cpu_mem_arena is None and low_memory and not self.use_cuda:
                session_options.enable_cpu_mem_arena = False
            elif enable_cpu_mem_arena is not None:
                session_options.enable_cpu_mem_arena = bool(enable_cpu_mem_arena)
        self.session_options = session_options
        self._run_options = ort.RunOptions()
        self._shrink_options = ort.RunOptions()
        self._shrink_options.add_run_config_entry(
            "memory.enable_memory_arena_shrinkage", "gpu:0" if self.use_cuda else "cpu:0")
        manifest = os.path.join(model_dir, "manifest.json")
        self.manifest = json.load(open(manifest)) if os.path.exists(manifest) else {}

    # ------------------------------------------------------------------ sessions
    def model_path(self, name):
        prec = self.precision.get(name, "fp32") if isinstance(self.precision, dict) else self.precision
        path = os.path.join(self.model_dir, prec, name + ".onnx")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path

    def session(self, name):
        sess = self._sessions.get(name)
        if sess is None:
            path = self.model_path(name)
            if self.session_factory is not None:
                sess = self.session_factory(path, self.session_options, self.providers, self.provider_options)
            else:
                sess = ort.InferenceSession(path, sess_options=self.session_options, providers=self.providers,
                                            provider_options=self.provider_options)
            self._sessions[name] = sess
        return sess

    def release(self, names=None):
        names = list(self._sessions) if names is None else names
        for n in names:
            self._sessions.pop(n, None)
        gc.collect()

    def release_stage(self, stage):
        if self.low_memory:
            self.release(STAGES[stage])

    # ------------------------------------------------------------------ running
    def run(self, name, feeds, device_out=False, shrink=False):
        sess = self.session(name)
        # arena shrinkage requires a registered arena-based allocator for the device
        can_shrink = shrink and (self.use_cuda or getattr(self.session_options, "enable_cpu_mem_arena", True))
        run_options = self._shrink_options if can_shrink else self._run_options
        if not (self.use_cuda and (device_out or any(isinstance(v, ort.OrtValue) for v in feeds.values()))):
            feeds = {k: (v.numpy() if isinstance(v, ort.OrtValue) else v) for k, v in feeds.items()}
            return sess.run(None, feeds, run_options=run_options)
        binding = sess.io_binding()
        for k, v in feeds.items():
            if isinstance(v, ort.OrtValue):
                binding.bind_ortvalue_input(k, v)
            else:
                binding.bind_cpu_input(k, np.ascontiguousarray(v))
        for o in sess.get_outputs():
            binding.bind_output(o.name, "cuda", 0)
        sess.run_with_iobinding(binding, run_options=run_options)
        outs = binding.get_outputs()
        if device_out:
            return outs
        return [o.numpy() for o in outs]

    @staticmethod
    def to_numpy(v):
        return v.numpy() if isinstance(v, ort.OrtValue) else v

    def to_device(self, arr):
        if self.use_cuda:
            return ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr), "cuda", 0)
        return arr
