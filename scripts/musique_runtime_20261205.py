"""Exclude an incomplete temporary optional-vision package from text-only inference."""
import importlib
import sys


def repair_optional_dependency_path():
    old='/private/tmp/activerank-wide-eval-deps-20261124'
    sys.path[:]=[p for p in sys.path if p!=old]
    importlib.invalidate_caches()
    from transformers.utils import import_utils
    import_utils.is_torchvision_available.cache_clear()
    import_utils.is_torchvision_v2_available.cache_clear()
    # No vision model is used. Availability is recomputed normally, not stubbed.
    assert not import_utils.is_torchvision_available()
