## Typing and enforcing of types
from typing import NamedTuple, TypeVar, NewType, List, Dict, Tuple, Optional, Iterable
from typing import Optional as Opt

from numpy import float64

Number = TypeVar('Number', int, float, float64)

## Logging
import logging