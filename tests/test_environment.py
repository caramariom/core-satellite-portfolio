"""Smoke tests: the package imports and the pinned libraries are the ones we expect."""

import importlib

import pytest

import coresat

PINNED = {
    "numpy": "2.4.",
    "pandas": "3.0.",
    "scipy": "1.17.",
    "sklearn": "1.9.",
    "statsmodels": "0.14.",
    "skfolio": "0.20.1",
}


def test_package_imports():
    assert coresat.__version__


@pytest.mark.parametrize(("module", "prefix"), PINNED.items())
def test_pinned_versions(module, prefix):
    mod = importlib.import_module(module)
    assert mod.__version__.startswith(prefix), f"{module} {mod.__version__} does not match {prefix}*"
