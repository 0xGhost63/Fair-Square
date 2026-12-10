from default_imports import *

from typing import NewType

PlayerID = NewType('PlayerID', str)

class Player(NamedTuple('Player', [
    ('id', 'PlayerID'),
    ('titled', bool),
    ('engine', bool),
    ('gamesPlayed', int)])):
    """A chess player with basic metadata"""
    pass