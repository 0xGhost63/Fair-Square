from default_imports import *

from modules.auth.Auth import AuthID

from modules.game.Player import Player
from modules.game.AnalysedGame import GameAnalysedGame

from modules.fairplay.PlayerReport import PlayerReport
from modules.fairplay.AnalysedGameModel import AnalysedGameModel

from modules.fairplay.Env import Env

class FairPlayEngine:
    """
    FairPlayEngine(env: Env)

    The main thinking and evaluation engine of the application.
    Inference-only mode - uses pre-trained models.
    """
    def __init__(self, env: Env, newmodel: bool = False):
        logging.debug('creating fair-play engine instance')
        self.env = env
        self.analysedGameModel = AnalysedGameModel(env.config)

    def createReport(self, player: Player, gameAnalysedGames: List[GameAnalysedGame], owner: AuthID = 'test'):
        predictions = self.analysedGameModel.predict(gameAnalysedGames)
        playerReport = PlayerReport.new(player, [(ag, p) for ag, p in zip(gameAnalysedGames, predictions) if p is not None], owner)

        return playerReport