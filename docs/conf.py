from importlib.metadata import version, PackageNotFoundError

try:
    foreshore_version = version("foreshore")
except PackageNotFoundError:
    foreshore_version = "0.0.0.dev0"

release = foreshore_version
version = ".".join(release.split(".")[:2])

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
]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
]
# MyST settings
suppress_warnings = ["myst.header"]
nb_execution_timeout = 300

# Execute every notebook on every documentation build
nb_execution_mode = "force"
nb_execution_timeout = 300

autodoc_typehints = "both"

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True

exclude_patterns = [
    "_build",
    "**/.ipynb_checkpoints",
    "templates/config/xyloA2_templates",
    "templates/config/xyloA3_templates",
    "tutorial_rare_sound/experiments/trained_checkpoints",
    "tutorial_rare_sound/experiments/validated_results",
]

nb_execution_excludepatterns = [
    "tutorial_rare_sound/train_rare_sound.ipynb",
    "debugging/AFE_chirp_test.ipynb",
]
html_theme = "sphinx_rtd_theme"
html_show_sourcelink = True
html_sourcelink_suffix = ""

html_theme_options = {
    "repository_url": "https://github.com/synsense/foreshore",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "repository_branch": "develop",
    "path_to_docs": "docs",
    "use_fullscreen_button": True,
}
