"""Graded projects, one per notebook from 18 on."""
from .core import PROJECTS, grade, start  # noqa: F401
from . import p18, p19, p20, p21, p22, p23  # noqa: F401,E402

PROJECTS = dict(sorted(PROJECTS.items()))
