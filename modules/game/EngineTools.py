from default_imports import *

from modules.game.Game import Game
from modules.game.Colour import Colour
from modules.game.AnalysedGame import AnalysedGame
from modules.game.EngineEval import EngineEval
from modules.game.AnalysedMove import AnalysedMove, Analysis

import chess
import chess.engine

_INFO_PV = chess.engine.INFO_BASIC | chess.engine.INFO_PV | chess.engine.INFO_SCORE
_INFO_SCORE = chess.engine.INFO_BASIC | chess.engine.INFO_SCORE


class EngineTools(NamedTuple('EngineTools', [
        ('engine', chess.engine.SimpleEngine)
    ])):
    def analyseGame(self, game: Game, colour: Colour, nodes: int, progress_callback=None):
        gameLen = len(game.pgn)
        if gameLen < 10 or gameLen > 240:
            logging.warning(f'game too long/short to analyse ({gameLen} plys)')
            return None, None
        elif game.emts is None:
            logging.warning('game has no emts')
            return None, None
        elif len(game.emts) < gameLen:
            logging.warning(f"Not enough emts. len(emts): {len(game.emts)} vs len(pgn): {gameLen}")
            return None, None

        board = chess.Board()
        parse_san = board.parse_san
        push = board.push
        analyse = self.engine.analyse
        limit = chess.engine.Limit(nodes=nodes)
        emts = game.emts
        game_id = game.id

        analysedMoves = []
        depths = []

        for ply_idx, san in enumerate(game.pgn):
            if progress_callback:
                progress_callback(ply_idx + 1, gameLen)
            try:
                move = parse_san(san)
            except (chess.IllegalMoveError, chess.InvalidMoveError, chess.AmbiguousMoveError, ValueError):
                return None, None

            if colour == board.turn:
                moveNumber = board.fullmove_number
                infos = analyse(board, limit, multipv=5, game=game_id, info=_INFO_PV)

                if infos and 'depth' in infos[0]:
                    depths.append(infos[0]['depth'])

                analyses = []
                for info in infos:
                    pv = info.get('pv')
                    score = info.get('score')
                    if pv and score:
                        rel = score.relative
                        analyses.append(Analysis(
                            pv[0].uci(),
                            EngineEval(rel.score(mate_score=10000), rel.mate())
                        ))

                push(move)

                next_info = analyse(board, limit, game=game_id, info=_INFO_SCORE)
                next_score = next_info.get('score')
                if next_score:
                    rel = next_score.relative
                    engineEval = EngineEval(rel.score(mate_score=10000), rel.mate()).inverse()
                else:
                    engineEval = EngineEval(0, None)

                analysedMoves.append(AnalysedMove(
                    uci=move.uci(),
                    move=moveNumber,
                    emt=emts[ply_idx],
                    engineEval=engineEval,
                    analyses=analyses,
                ))
            else:
                push(move)

        playerId = game.white if colour else game.black

        depth_stats = None
        if depths:
            depth_stats = {
                'min': min(depths),
                'max': max(depths),
                'avg': round(sum(depths) / len(depths), 1),
            }

        return AnalysedGame.new(game_id, colour, playerId, analysedMoves), depth_stats

    @staticmethod
    def ply(moveNumber, colour: Colour) -> int:
        return (2*(moveNumber-1)) + (0 if colour else 1)
