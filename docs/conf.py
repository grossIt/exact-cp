"""Configuration of the documentation site (Sphinx), built by Read the Docs.

    uv run --group docs sphinx-build docs docs/_build

The guide pages take their text from the README and the reference takes it from the docstrings, so neither is written twice.
"""
import exact_cp

project = "exact-cp"
author = "Tommaso Grossi, Andrea Chiocca, Michele Sgamma"
copyright = f"2026, {author}"
version = release = exact_cp.__version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
exclude_patterns = ["_build"]

# `name` in a docstring is a link to that object
default_role = "py:obj"
# a reference to an object that does not exist is a warning; the words of the types ("array_like", "optional") are not
nitpicky = True
nitpick_ignore_regex = [("py:class", ".*")]
# the NumPy docstrings give the types, in words that say more than the annotations
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autosummary_generate = False
napoleon_google_docstring = False
napoleon_use_rtype = False
napoleon_use_ivar = True
toc_object_entries_show_parents = "hide"
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {"navigation_depth": 3}
html_title = f"exact-cp {release}"
html_context = {
    "display_github": True,
    "github_user": "grossIt",
    "github_repo": "exact-cp",
    "github_version": "main",
    "conf_py_path": "/docs/",
}
