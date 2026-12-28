import gc
import json
import os
import time
import numpy as np
import onnxruntime as ort
from collections import defaultdict
from app.algorithms import (
    ORTEnvironment,
    evict_session_cache,
    general_inference_session,
    general_provider,
    general_session,
    is_cuda_device,
)


MODEL_NAMES = (
    "raft_encoder", "raft_corr", "raft_step", "raft_upsample", "fc_encoder", "fc_backward_step", "fc_forward_step", "fc_decoder",
    "pp_img_prop_step", "pp_encoder", "pp_backward_step", "pp_forward_step", "pp_transformer",
)
STAGES = {
    "raft": ("raft_encoder", "raft_corr", "raft_step", "raft_upsample"),
    "flow_completion": ("fc_encoder", "fc_backward_step", "fc_forward_step", "fc_decoder"),
    "img_propagation": ("pp_img_prop_step",),
    "inpaint": ("pp_encoder", "pp_backward_step", "pp_forward_step", "pp_transformer"),
}
WEIGHT_SUFFIXES = (".encmodel", ".onnx")


def resolve_model_dir(onnx_paths):
    path = os.fspath(onnx_paths)
    return path if os.path.isdir(path) else os.path.dirname(path)


def _is_cupy_array(value):
    return type(value).__module__.split(".")[0] == "cupy"


_ORT_TO_NP_DTYPE = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


class OrtBackend:
    def __init__(
            self, 
            model_dir, 
            intra_op_num_threads=0, 
            low_memory=True,
            enable_cpu_mem_arena=None, 
        ):
        ORTEnvironment.initialize()
        self.model_dir = resolve_model_dir(model_dir)
        self.providers, self.provider_options = general_provider()
        self.providers = list(self.providers)
        self._use_cuda = is_cuda_device()
        self.low_memory = low_memory
        self.intra_op_num_threads = intra_op_num_threads
        self.enable_cpu_mem_arena = enable_cpu_mem_arena
        self._cpu_arena_enabled = (not low_memory) if enable_cpu_mem_arena is None else bool(enable_cpu_mem_arena)
        self.use_cuda = self._use_cuda
        self.arena_shrink_key = "gpu:0" if self.use_cuda else "cpu"
        self.cpu_models = frozenset(self._auto_cpu_models())
        self.profile_stats = defaultdict(lambda: [0, 0.0]) if os.environ.get("POWERTOOLS_PPT_NEW_PROFILE") else None
        self.use_cupy = False
        if self.use_cuda:
            try:
                import cupy  # type: ignore
                self.use_cupy = True
            except Exception:
                self.use_cupy = False
        self._sessions = {}
        self._paths = {}
        self._run_options = ort.RunOptions()
        self._shrink_options = ort.RunOptions()
        self._shrink_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", self.arena_shrink_key)
        manifest = os.path.join(self.model_dir, "manifest.json")
        self.manifest = json.load(open(manifest, encoding="utf-8")) if os.path.exists(manifest) else {}

    @property
    def _provider0(self):
        return self.providers[0] if self.providers else "CPUExecutionProvider"

    def _auto_cpu_models(self):
        prov0 = self._provider0
        if prov0 == "DmlExecutionProvider":
            return ("pp_transformer",)
        return ()

    @staticmethod
    def _find_in(base_dir, name):
        dirs = [base_dir]
        for d in dirs:
            for suffix in WEIGHT_SUFFIXES:
                path = os.path.join(d, name + suffix)
                if os.path.exists(path):
                    return path
        return None

    def model_path(self, name):
        cached = self._paths.get(name)
        if cached is not None:
            return cached
        path = self._find_in(self.model_dir, name)
        if path is None:
            raise FileNotFoundError(f"model '{name}' not found under {self.model_dir} (and {self.cpu_model_dir})")
        self._paths[name] = path
        return path

    def _providers_for(self, name):
        if name in self.cpu_models:
            providers, provider_options = general_provider(use_cpu=True)
            return list(providers), provider_options
        return self.providers, self.provider_options

    def _session_options_for(self, name):
        prov0 = self._provider0
        is_cpu = name in self.cpu_models or prov0 == "CPUExecutionProvider"
        if is_cpu:
            arena = self._cpu_arena_enabled
            use_env_allocators = bool(arena and not self.low_memory)
        elif prov0 == "CUDAExecutionProvider":
            arena = True
            use_env_allocators = True
        else:
            arena = True if self.enable_cpu_mem_arena is None else bool(self.enable_cpu_mem_arena)
            use_env_allocators = False
        if self.enable_cpu_mem_arena is not None and not is_cpu:
            arena = bool(self.enable_cpu_mem_arena)
        return general_session(
            intra_op_num_threads=self.intra_op_num_threads or None,
            graph_optimization_level="all",
            enable_cpu_mem_arena=arena,
            enable_mem_pattern=False,
            log_severity_level=3,
            use_env_allocators=use_env_allocators,
        )

    def session(self, name):
        sess = self._sessions.get(name)
        if sess is None:
            sess = self._create_session(name, self.model_path(name))
            self._sessions[name] = sess
        return sess

    def _create_session(self, name, path):
        so = self._session_options_for(name)
        provs, popts = self._providers_for(name)
        return general_inference_session(
            model_path=path,
            sess_options=so,
            providers=provs,
            provider_options=popts,
        )

    def release(self, names=None):
        names = list(self._sessions) if names is None else [n for n in names if n in self._sessions]
        paths = []
        for name in names:
            sess = self._sessions.pop(name, None)
            if sess is not None and hasattr(sess, "clear_persistent_inputs"):
                try:
                    sess.clear_persistent_inputs()
                except Exception:
                    pass
            path = self._paths.get(name)
            if path:
                paths.append(path)
        if paths:
            evict_session_cache(paths)
        gc.collect()

    def release_stage(self, stage):
        if self.low_memory:
            self.release(STAGES[stage])
            if self.use_cuda:
                self.trim_device_memory()

    def release_all(self):
        self.release()
        if self.use_cuda:
            self.trim_device_memory()

    @staticmethod
    def trim_device_memory():
        try:
            import cupy as cp  # type: ignore
            cp.cuda.get_current_stream().synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _is_cuda_session(self, sess):
        flag = getattr(sess, "use_cuda", None)
        if flag is not None:
            return bool(flag)
        try:
            return sess.get_providers()[0] == "CUDAExecutionProvider"
        except Exception:
            return self.use_cuda

    def run(self, name, feeds, device_out=False, shrink=False):
        sess = self.session(name)
        on_cuda = self._is_cuda_session(sess)
        use_shrink = False
        if shrink:
            provs = sess.get_providers()
            on_cpu = bool(provs and provs[0] == "CPUExecutionProvider")
            if on_cuda:
                use_shrink = True
            elif on_cpu:
                use_shrink = self._cpu_arena_enabled
            else:
                use_shrink = self.enable_cpu_mem_arena is not False
        run_options = self._shrink_options if use_shrink else self._run_options
        t0 = time.perf_counter() if self.profile_stats is not None else 0.0
        if on_cuda:
            if type(sess) is ort.InferenceSession or not hasattr(sess, "run_with_iobinding"):
                outs = self._run_bound(sess, feeds, run_options)
            else:
                outs = sess.run_with_iobinding(feeds, run_options=run_options)
            if device_out:
                result = list(outs)
            else:
                result = [self.to_numpy(o) for o in outs]
        else:
            feeds_np = {k: (self.to_numpy(v) if isinstance(v, ort.OrtValue) else self._as_numpy(v)) for k, v in feeds.items()}
            result = sess.run(None, feeds_np, run_options=run_options)
        if self.profile_stats is not None:
            stat = self.profile_stats[name]
            stat[0] += 1
            stat[1] += time.perf_counter() - t0
        return result

    def dump_profile(self):
        if not self.profile_stats:
            return {}
        return {k: (v[0], round(v[1], 3)) for k, v in sorted(self.profile_stats.items(), key=lambda kv: -kv[1][1])}

    @staticmethod
    def _as_numpy(value):
        if _is_cupy_array(value):
            return value.get()
        return value if isinstance(value, np.ndarray) and value.flags.c_contiguous else np.ascontiguousarray(value)

    @staticmethod
    def _run_bound(sess, feeds, run_options):
        binding = sess.io_binding()
        for key, value in feeds.items():
            if isinstance(value, ort.OrtValue):
                binding.bind_ortvalue_input(key, value)
            elif _is_cupy_array(value):
                binding.bind_ortvalue_input(key, ort.OrtValue.from_dlpack(value.toDlpack()))
            else:
                binding.bind_cpu_input(key, np.ascontiguousarray(value))
        for output in sess.get_outputs():
            binding.bind_output(output.name, "cuda", 0)
        sess.run_with_iobinding(binding, run_options)
        return binding.get_outputs()

    @staticmethod
    def to_numpy(value):
        if isinstance(value, ort.OrtValue):
            return value.numpy()
        if _is_cupy_array(value):
            return value.get()
        return value

    def to_cupy(self, value):
        if _is_cupy_array(value):
            return value
        import cupy as cp  # type: ignore
        if isinstance(value, ort.OrtValue):
            try:
                return cp.from_dlpack(value)
            except Exception:
                shape = tuple(value.shape())
                dtype = np.dtype(_ORT_TO_NP_DTYPE.get(value.data_type(), np.float32))
                size = int(np.prod(shape)) * dtype.itemsize
                mem = cp.cuda.UnownedMemory(value.data_ptr(), size, value)
                memptr = cp.cuda.MemoryPointer(mem, 0)
                return cp.ndarray(shape, dtype=dtype, memptr=memptr)
        return cp.asarray(value)

    def to_device(self, arr):
        if isinstance(arr, ort.OrtValue):
            return arr
        if self.use_cuda:
            if _is_cupy_array(arr):
                try:
                    return ort.OrtValue.from_dlpack(arr)
                except Exception:
                    try:
                        return ort.OrtValue.from_dlpack(arr.toDlpack())
                    except Exception:
                        return ort.OrtValue.ortvalue_from_numpy(
                            np.ascontiguousarray(arr.get()), "cuda", 0)
            return ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr), "cuda", 0)
        return arr
