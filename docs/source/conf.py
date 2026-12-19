"""Sphinx configuration for ``bmel`` documentation."""

from __future__ import annotations

import importlib.util
import os
import sys

# Ensure the in-tree package is importable even before pip install
sys.path.insert(0, os.path.abspath("../../src"))

import bmel  # noqa: E402

# -- Project information -----------------------------------------------------

project = "bmel"
author = "Qiyun Zhu"
copyright = "2026, Qiyun Zhu"
version = bmel.__version__
release = bmel.__version__

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "none"

numpydoc_show_class_members = False
numpydoc_xref_param_type = False
numpydoc_validation_checks = set()

# -- Options for HTML output -------------------------------------------------

if importlib.util.find_spec("sphinx_rtd_theme") is not None:
    html_theme = "sphinx_rtd_theme"
    html_theme_options = {
        "navigation_depth": 3,
        "collapse_navigation": False,
        "sticky_navigation": True,
        "prev_next_buttons_location": "bottom",
    }
else:
    html_theme = "alabaster"

html_title = f"bmel {release}"
html_show_sourcelink = False
html_static_path = []

# GitHub Pages compatibility (future hosting at https://bmel.github.io)
html_baseurl = "https://bmel.github.io/"
