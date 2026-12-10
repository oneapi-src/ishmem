# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# http://www.sphinx-doc.org/en/master/config

# -- Packages ----------------------------------------------------------------

import datetime
import os
import sys

# -- Project information -----------------------------------------------------

project = u'Intel® SHMEM'
copyright = u'2025-2026 Intel Corporation licensed under Creative Commons BY 4.0'
author = u'Intel Corporation'
release = u'1.6.1'
version = release

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
sys.path.insert(0, os.path.abspath("../../ishmem4py/python"))

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

autosummary_generate = False
autodoc_member_order = "bysource"

# Show annotations both in the signature and alongside the parameter
# descriptions, so a reader gets the types without having to read the
# signature twice.
autodoc_typehints = "both"
autodoc_typehints_description_target = "documented_params"

autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}

napoleon_google_docstring = True
napoleon_numpy_docstring = False

# The ishmem4py tables used to render as plain text because the objects they
# named were never declared anywhere, and an unresolved Python cross-reference
# is silent unless the build is nitpicky. Treat them as errors instead.
#
# intersphinx is deliberately not enabled: resolving builtins against
# docs.python.org would make every documentation build depend on network access
# to an external host. The cost is having to ignore the names below by hand.
nitpicky = True
nitpick_ignore_regex = [
    # The C and C++ API chapters are hand-written signatures rather than
    # declarations parsed from the headers, so every type they name is an
    # unresolved identifier. Nitpicking is meant for the Python domain here.
    (r"cpp:.*", r".*"),
    (r"c:.*", r".*"),
    # Builtins and typing constructs.
    (
        r"py:.*",
        r"^(None|bool|bytes|bytearray|complex|dict|float|frozenset|int|list"
        r"|memoryview|object|set|str|tuple|type)$",
    ),
    (r"py:.*", r"^(Any|Callable|Iterable|Mapping|Optional|Sequence|Union)$"),
    # Third-party and stdlib types named in signatures and docstrings.
    (r"py:.*", r"^(torch|_torch|ctypes|enum|numpy)(\..*)?$"),
]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['build', '_themes', '**.ipynb_checkpoints']

# If your documentation needs a minimal Sphinx version, state it here.
#needs_sphinx = '1.0'

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.

source_suffix = '.rst'

# The master toctree document.
master_doc = 'index'

# Set depth of Figures; Set to 0 to use simple numbers, without decimals
numfig_secnum_depth = (0)

language = 'en'

text_sectionchars = '*=-^'

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = 'sphinx'

# -- HTML configuration ------------------------------------------------------

html_theme = 'sphinx_book_theme'

html_baseurl = 'oneapi-src.github.io/ishmem'

html_theme_options = {
    'navigation_depth': 3,
    'collapse_navigation': False,
}

html_context = {
    'author': 'Intel Corporation',
    'date': datetime.date.today().strftime('%d/%m/%y'),
}

html_title = "Intel SHMEM Programming Guide and API Reference"

html_logo = 'img/logo-classicblue-400px.png'

html_favicon = 'img/favicon.ico'

# If false, no module index is generated.
html_domain_indices = False

# If false, no index is generated.
html_use_index = True

# If true, "(C) Copyright ..." is shown in the HTML footer. Default is True.
html_show_copyright = True
