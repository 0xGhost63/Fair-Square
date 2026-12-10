from default_imports import *

from conf.ConfigWrapper import ConfigWrapper


class Env:
    """Fair-play environment for inference-only mode (no database required)"""
    def __init__(self, config: ConfigWrapper):
        self.config = config