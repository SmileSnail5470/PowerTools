from app.ui.common.utils import get_file_type


def _resolve_hardware_variant() -> str:
    from app.hal.runtime import get_runtime
    return get_runtime().model_variant()


class _PicklableParams:
    def __init__(self, params):
        self.params = params


def _make_picklable(obj):
    if hasattr(obj, "snapshot") and hasattr(obj, "param_changed"):
        return _PicklableParams(obj.snapshot())
    return obj


def _worker_task_func(worker, *args, progress_cb=None, cancel_requested=None, **kwargs):
    if cancel_requested and cancel_requested():
        raise InterruptedError("Task was cancelled before start")

    result = worker.run_algorithm(progress_cb, cancel_requested, *args, **kwargs)

    if cancel_requested and cancel_requested():
        raise InterruptedError("Task was cancelled after execution")
    return result


class BaseWorker():
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def run_algorithm(self, progress_cb, cancel_requested, *args, **kwargs):
        raise NotImplementedError("Subclasses must implement this method")

    def to_worker(self):
        self.args = tuple(_make_picklable(a) for a in self.args)
        self.kwargs = {k: _make_picklable(v) for k, v in self.kwargs.items()}
        return _worker_task_func, (self, *self.args), self.kwargs

    def file_type(self, input_file):
        return get_file_type(input_file=input_file)