"""Graded projects, one per analysis notebook."""
from .core import PROJECTS, grade, start  # noqa: F401
from . import p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11, p12, p13, p14, p15, p16, p17  # noqa: F401,E402
from . import p18, p19, p20, p21, p22, p23, p24, p25, p26, p27, p28, p29, p30, p31, p32, p33, p34, p35, p36, p37, p38, p39, p40, p41, p42, p43, p44, p45, p46, p47, p48  # noqa: F401,E402

from . import a01, a02, a03, a04, a05, a06, a07, a08, a09, a10, a11  # noqa: F401,E402  (the algorithm track)

_ordered = dict(sorted(PROJECTS.items())); PROJECTS.clear(); PROJECTS.update(_ordered)
