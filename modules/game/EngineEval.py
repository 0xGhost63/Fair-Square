from default_imports import *

from modules.game.Colour import Colour

from math import exp

class EngineEval(NamedTuple('EngineEval', [
        ('cp', Opt[Number]),
        ('mate', Opt[int])
    ])):
    @staticmethod
    def fromDict(d: Dict):
        return EngineEval(d.get('cp', None), d.get('mate', None))

    def asdict(self) -> Dict:
        return {'cp': self.cp} if self.cp is not None else {'mate': self.mate}

    def inverse(self):
        return EngineEval(-self.cp if self.cp is not None else None,
            -self.mate if self.mate is not None else None)