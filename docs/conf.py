from importlib.metadata import version, PackageNotFoundError

try:
    foreshore_version = version("foreshore")
except PackageNotFoundError:
    foreshore_version = "0.0.0.dev0"

html_title = foreshore_version


project = "Foreshore"
copyright = "2026-present, SynSense"
author = "Karla Burelo, Vanessa Leite"

root_doc = "index"

extensions = [
    "myst_nb",
    "pbr.sphinxext",
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.graphviz",
    "sphinx_gallery.gen_gallery",
]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
]

autodoc_typehints = "both"

sphinx_gallery_conf = {
    "examples_dirs": "gallery/",  # path to your example scripts
    "gallery_dirs": "auto_examples",  # path to where to save gallery generated output
    # "backreferences_dir": "gen_modules/backreferences",
    "doc_module": ("foreshore",),
    "download_all_examples": False,
}

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True

# MyST settings
suppress_warnings = ["myst.header"]
nb_execution_timeout = 300
templates_path = ["_templates"]

exclude_patterns = ["_build", "**.ipynb_checkpoints"]

html_theme = "sphinx_rtd_theme"
html_logo = "_static/sinabs-logo-lowercase-whitebg.png"
html_show_sourcelink = True
html_sourcelink_suffix = ""

html_static_path = ["_static"]

html_theme_options = {
    "repository_url": "https://github.com/synsense/foreshore",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "repository_branch": "develop",
    "path_to_docs": "docs",
    "use_fullscreen_button": True,
}
