"""PowerTools hardware abstraction layer (HAL).

Keep this package import-light: ``app.hal.bootstrap`` must be importable before
ONNX Runtime and Qt. Import ``app.hal.runtime`` (which loads ONNX Runtime) only
after ``bootstrap()`` has run.
"""
