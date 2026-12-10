from default_imports import *

from modules.game.Player import PlayerID
from modules.game.EngineEval import EngineEval

import chess
from chess.pgn import read_game
import numpy as np

GameID = NewType('GameID', str)
Emt = NewType('Emt', int)
Analysis = NewType('Analysis', Opt[List[EngineEval]])

MoveTensor = NewType('MoveTensor', List[Number])
GameTensor = NewType('GameTensor', List[MoveTensor])

class Game(NamedTuple('Game', [
        ('id', GameID),
        ('white', PlayerID),
        ('black', PlayerID),
        ('pgn', List[str]),
        ('emts', Opt[List[Emt]]),
        ('analysis', Analysis)
    ])):
    """A chess game with moves and timing data"""

    def playable(self):
        try:
            from StringIO import StringIO
        except ImportError:
            from io import StringIO

        return read_game(StringIO(" ".join(self.pgn)))

    def boardTensors(self, colour):
        # Replay the game directly on a chess.Board without PGN string re-parsing.
        pgn = self.pgn
        if not pgn or len(pgn) < 2:
            return

        board = chess.Board()
        parse_san = board.parse_san
        push = board.push
        pseudo_legal_moves = board.pseudo_legal_moves
        is_capture = board.is_capture
        piece_at = board.piece_at
        last_idx = len(pgn) - 1

        for i, san in enumerate(pgn):
            try:
                move = parse_san(san)
            except (chess.IllegalMoveError, chess.InvalidMoveError, chess.AmbiguousMoveError, ValueError):
                return
            push(move)
            if i < last_idx and board.turn == colour:
                to_sq = move.to_square
                rank = chess.square_rank(to_sq)
                yield (
                    [
                        rank if colour else (7 - rank),
                        pseudo_legal_moves.count(),
                        int(is_capture(move)),
                    ],
                    piece_at(to_sq).piece_type,
                )

    def boardTensorsByPlayerId(self, playerId: PlayerID, length: int = 60, safe: bool = True):
        if safe and self.white != playerId and self.black != playerId:
            logging.warning(f'{playerId} is not a player in game {self.id} - ({self.white}, {self.black})')
            return None

        colour = (self.white == playerId)
        tensors = list(self.boardTensors(colour))
        remaining = max(0, length-len(tensors))
        output = [
            [remaining*[Game.nullBoardTensor()] + [t[0] for t in tensors]][0][:length],
            [remaining*[[0]] + [[t[1]] for t in tensors]][0][:length]
        ]

        return output

    @staticmethod
    def nullBoardTensor():
        return [0, 0, 0]
