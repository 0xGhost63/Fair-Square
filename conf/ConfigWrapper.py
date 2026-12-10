from default_imports import *

import json
import tomllib
import os

class ConfigWrapper:
    """
    Used for loading and accessing values from a TOML or JSON config file.
    Prefers TOML (config.toml) but falls back to JSON (config.json).
    """
    def __init__(self, d: Dict):
        self.d = d

    @staticmethod
    def new(filename: str):
        """Load config from TOML (preferred) or JSON (fallback)"""
        # Try TOML first
        toml_path = filename.replace('.json', '.toml')
        if os.path.exists(toml_path):
            with open(toml_path, 'rb') as f:
                return ConfigWrapper(tomllib.load(f))
        
        # Fall back to JSON
        if os.path.exists(filename):
            with open(filename) as confFile:
                return ConfigWrapper(json.load(confFile))
        
        raise FileNotFoundError(f"No config file found. Expected {toml_path} or {filename}")

    def __getitem__(self, key: str):
        """
        allows for accessing like, conf["index items like this"]
        """
        try:
            head, tail = key.split(' ', 1)
            return self.__getattr__(head)[tail]
        except ValueError:
            return self.__getattr__(key)

    def __getattr__(self, key: str):
        """
        allows for accessing like, conf.index.like.this
        """
        r = self.d.get(key)
        if isinstance(r, dict):
            return ConfigWrapper(r)
        return r

    def get(self, key: str, default=None):
        """Get a value with optional default"""
        result = self.d.get(key, default)
        if isinstance(result, dict):
            return ConfigWrapper(result)
        return result

    def asdict(self) -> Dict:
        return self.d

    def __repr__(self):
        return "ConfigWrapper({})"