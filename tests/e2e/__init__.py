"""Opaque-box E2E test package.

Set ``LODGER_SKIP_E2E=1`` to skip E2E tests during ``unittest discover``.
"""
import os


def load_tests(loader, standard_tests, pattern):
    if os.environ.get("LODGER_SKIP_E2E") == "1":
        return loader.suiteClass()
    pkg_dir = os.path.dirname(__file__)
    standard_tests.addTests(loader.discover(start_dir=pkg_dir, pattern=pattern or "test*.py"))
    return standard_tests
