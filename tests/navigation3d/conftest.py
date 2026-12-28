"""Keep the opt-in USD suite out of base-only LegoScene installations."""

from importlib.util import find_spec
import sys

import pytest


if sys.platform != "linux" or any(find_spec(dep) is None for dep in ("pxr", "scipy", "PIL")):
    pytest.skip("3-D capture requires Linux and the assets extra", allow_module_level=True)
