from default_imports import *

from modules.game.EngineEval import EngineEval

from modules.game.Game import Emt
from functools import lru_cache
from math import exp
import numpy as np

# For moves that have been analysed by stockfish

UCI = NewType('UCI', str)

MoveNumber = NewType('MoveNumber', int)

Analysis = NamedTuple('Analysis', [
    ('uci', 'UCI'),
    ('engineEval', 'EngineEval')
])

Rank = NewType('Rank', int)
TrueRank = NewType('TrueRank', Opt[Rank])

class AnalysedMove(NamedTuple('AnalysedMove', [
        ('uci', UCI),
        ('move', MoveNumber),
        ('emt', Emt),
        ('engineEval', EngineEval),
        ('analyses', List[Analysis])
    ])):
    def tensor(self, timeAvg: Number, wclAvg: Number) -> List[Number]:
        analyses = self.analyses
        adv = winningChances(self.engineEval)
        top_eval = analyses[0].engineEval
        top_wc = winningChances(top_eval)
        wcl = max(0, top_wc - adv)

        tr = None
        ambiguity = 0
        pv_loss_sum = 0.0
        for idx, am in enumerate(analyses):
            if tr is None and am.uci == self.uci:
                tr = idx + 1
            wc = winningChances(am.engineEval)
            if abs(top_wc - wc) < 0.05:
                ambiguity += 1
            pv_loss_sum += top_wc - wc

        if tr is not None:
            rank_val = min(15, tr)
            if tr != 1:
                dif_next_best = winningChances(analyses[tr - 2].engineEval) - adv
            else:
                dif_next_best = 0
            if tr <= len(analyses) - 1:
                dif_next_worst = winningChances(analyses[tr].engineEval) - adv
            else:
                dif_next_worst = 0
        else:
            rank_val = min(15, self.projectedRank() + 1)
            dif_next_best = winningChances(analyses[-1].engineEval) - adv
            dif_next_worst = 0

        avg_pv_wcl = pv_loss_sum / len(analyses) if analyses else 0.0
        denom = timeAvg + 1e-8

        return [
            rank_val + 1,
            ambiguity + 1,
            adv,
            self.emt / denom, # elapsed move time / average
            abs(self.emt - timeAvg) / denom, # variance from average
            dif_next_best,
            dif_next_worst,
            wcl, # loss of advantage
            wcl - wclAvg, # loss in comparison to average
            avg_pv_wcl
        ]

    @staticmethod
    def nullTensor() -> List[int]:
        return 10*[0]

    def top(self) -> Opt[Analysis]:
        return next(iter(self.analyses or []), None)

    def difToNextBest(self) -> Number:
        tr = self.trueRank()
        if tr is not None and tr != 1:
            return winningChances(self.analyses[tr-2].engineEval) - self.advantage()
        elif tr == 1:
            return 0
        else:
            return winningChances(self.analyses[-1].engineEval) - self.advantage()

    def difToNextWorst(self) -> Number:
        tr = self.trueRank()
        if tr is not None and tr <= len(self.analyses)-1:
            return winningChances(self.analyses[tr].engineEval) - self.advantage()
        return 0

    def PVsWinningChancesLoss(self) -> Number:
        return [winningChances(self.top().engineEval) - winningChances(a.engineEval) for a in self.analyses]

    def averageWinningChancesLoss(self) -> Number:
        losses = self.PVsWinningChancesLoss()
        return sum(losses) / len(losses) if losses else 0.0

    def winningChancesLoss(self, usePV: bool = False) -> Number:
        adv = self.advantage()
        if usePV:
            r = self.trueRank()
            if r is not None:
                adv = winningChances(self.analyses[r-1].engineEval)
                
        return max(0, winningChances(self.top().engineEval) - adv)

    def advantage(self) -> Number:
        return winningChances(self.engineEval)

    def ambiguity(self) -> int: # 1 = only one top move, 5 = all moves good
        return sum(int(abs(winningChances(self.top().engineEval) - winningChances(analysis.engineEval)) < 0.05) for analysis in self.analyses)

    def trueRank(self) -> TrueRank:
        return next((x+1 for x, am in enumerate(self.analyses) if am.uci == self.uci), None)

    def rank(self) -> Rank:
        return min(15, next((x for x, am in enumerate(self.analyses) if am.uci == self.uci), self.projectedRank()) + 1)

    def projectedRank(self) -> Number:
        if len(self.analyses) == 1:
            return 10
        else: # rise over run prediction of move rank given the difference between the winning chances in the bottom two analysed moves
            try:
                return len(self.analyses) + int(len(self.analyses)*abs(winningChances(self.analyses[-1].engineEval) - winningChances(self.engineEval)) / abs(winningChances(self.analyses[0].engineEval) - winningChances(self.analyses[-2].engineEval)))
            except ZeroDivisionError:
                return 10

@lru_cache(maxsize=16384)
def winningChances(engineEval: EngineEval) -> Number:
    if engineEval.mate is not None:
        return 1 if engineEval.mate > 0 else 0
    else:
        return 1 / (1 + exp(-0.004 * engineEval.cp))
