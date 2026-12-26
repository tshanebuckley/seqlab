"""Graded projects, one per analysis notebook."""
from .core import PROJECTS, grade, start  # noqa: F401
from . import p01, p02, p06, p07, p10, p16, p17, p18, p19, p23, p24, p25, p26, p20, p21, p43, p15  # noqa: F401,E402
from . import p04, p08, p29, p36, p40, p44, p03, p11, p09, p30, p22, p37, p41, p05, p12, p31, p38, p32, p42, p33, p34, p35, p27, p50, p55, p45, p28, p13, p51, p52, p56, p57, p14, p54, p53, p46, p47, p48, p49, p39  # noqa: F401,E402

from . import a01, a02, a03, a04, a05, a06, a07, a08, a09, a10, a11  # noqa: F401,E402  (the algorithm track)

_ordered = dict(sorted(PROJECTS.items())); PROJECTS.clear(); PROJECTS.update(_ordered)
