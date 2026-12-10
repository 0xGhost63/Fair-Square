from default_imports import *

import numpy as np

from modules.game.Game import Game, GameID, Emt
from modules.game.Colour import Colour
from modules.game.Player import PlayerID
from modules.game.AnalysedMove import AnalysedMove, EngineEval, Analysis, Rank, TrueRank

AnalysedGameID = NewType('AnalysedGameID', str) # <GameID>/<white|black>

AnalysedGameTensor = NewType('AnalysedGameTensor', np.ndarray)

class AnalysedGame(NamedTuple('AnalysedGame', [
        ('id', AnalysedGameID),
        ('playerId', PlayerID),
        ('gameId', GameID),
        ('analysedMoves', List[AnalysedMove])
    ])):
    """
    An analysed game is a game that has been deeply analysed from a single
    player's perspective.
    """
    @staticmethod
    def new(gameId: GameID, colour: Colour, playerId: PlayerID, analysedMoves: List[AnalysedMove]):
        return AnalysedGame(
            id=AnalysedGame.makeId(gameId, colour),
            playerId=playerId,
            gameId=gameId,
            analysedMoves=analysedMoves)

    @staticmethod
    def makeId(gameId: GameID, colour: Colour) -> AnalysedGameID:
        return gameId + '/' + ('white' if colour else 'black')

    def tensor(self, length: int = 60) -> AnalysedGameTensor:
        emtAvg = self.emtAverage()
        wclAvg = self.wclAverage()
        ts = [ma.tensor(emtAvg, wclAvg) for ma in self.analysedMoves]
        ts = ts[:length]
        ts = ts + (length-len(ts))*[AnalysedMove.nullTensor()]
        return ts

    def emtAverage(self) -> Number:
        moves = self.analysedMoves
        return sum(m.emt for m in moves) / len(moves) if moves else 0.0

    def wclAverage(self) -> Number:
        moves = self.analysedMoves
        return sum(m.winningChancesLoss() for m in moves) / len(moves) if moves else 0.0

    def gameLength(self) -> int:
        return len(self.analysedMoves)

    def length(self) -> int:
        return len(self.analysedMoves)


class GameAnalysedGame(NamedTuple('GameAnalysedGame', [
        ('analysedGame', AnalysedGame),
        ('game', Game)
    ])):
    """
    Merger of Game and Analysed Game for a merged tensor
    """
    def length(self):
        return self.analysedGame.length()

    def tensor(self):
        try:
            gt = self.game.boardTensorsByPlayerId(self.analysedGame.playerId, safe = False)
            if gt is None:
                return None
            at = self.analysedGame.tensor()
            return [
                [_1 + _2 for _1, _2 in zip(gt[0], at)],
                gt[1]
            ]
        except Exception as e:
            # Handle any parsing errors (illegal moves, empty games, etc.)
            logging.debug(f"Failed to generate tensor for game {self.game.id}: {e}")
            return None