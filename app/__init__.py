"""PowerTools application package initialization."""

from app.hal.bootstrap import bootstrap as _hal_bootstrap

_hal_bootstrap()

from app.utils.image_io import install_unicode_opencv_io  # noqa: E402


install_unicode_opencv_io()
