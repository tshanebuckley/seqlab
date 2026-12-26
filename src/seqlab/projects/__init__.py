"""Graded projects, one per analysis notebook."""
from .core import PROJECTS, grade, start  # noqa: F401
from . import p01, p02, p06, p07, p10, p15, p16, p17, p18, p22, p23, p24, p25, p19, p20, p42, p14  # noqa: F401,E402
from . import p04, p08, p28, p35, p39, p43, p03, p11, p09, p29, p21, p36, p40, p05, p12, p30, p37, p31, p41, p32, p33, p34, p26, p49, p54, p44, p27, p13, p50, p51, p55, p56, p53, p52, p45, p46, p47, p48, p38  # noqa: F401,E402

from . import a01, a02, a03, a04, a05, a06, a07, a08, a09, a10, a11  # noqa: F401,E402  (the algorithm track)

_ordered = dict(sorted(PROJECTS.items())); PROJECTS.clear(); PROJECTS.update(_ordered)
