"""
Chess.com API Adapter for Fair Square
Fetches games from chess.com and converts them to Game format
"""

from default_imports import *
import os
import re
import json
import requests
from requests.adapters import HTTPAdapter
import chess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from modules.game.Game import Game, GameID
from modules.game.Player import Player, PlayerID

# Cache directory & file for fetched games
CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"
CACHE_FILE = str(CACHE_DIR / "chesscom_games_cache.json")

_CLK_EXTRACT_RE = re.compile(r'\{\[%clk ([^\]]+)\]\}')
_CLK_PARSE_RE = re.compile(r'(\d+):(\d+):(\d+)(?:\.(\d+))?')
_COMMENT_RE = re.compile(r'\{[^}]*\}')
_MOVE_NUM_RE = re.compile(r'\d+\.+')
_RESULT_RE = re.compile(r'(?:1-0|0-1|1/2-1/2|\*)')
_ARCHIVE_YM_RE = re.compile(r'/(\d{4})/(\d{2})/?$')
_STANDARD_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'

class ChesscomConfig(NamedTuple('ChesscomConfig', [
    ('player', str),
    ('start_date', str),
    ('end_date', str),
    ('time_control', Optional[str]),
    ('max_games', Optional[int])
])):
    pass


class ChesscomAdapter:
    """Adapter to fetch and convert chess.com games to Fair Square Game format"""
    
    BASE_URL = "https://api.chess.com/pub"
    
    def __init__(self, config: Optional[ChesscomConfig] = None):
        self.config = config or ChesscomConfig(
            player='',
            start_date='',
            end_date='',
            time_control=None,
            max_games=None,
        )
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        self.session.mount('https://', adapter)
        self.session.mount('http://', adapter)
        self.session.headers.update({
            'User-Agent': 'Fair Square Chess Analysis Bot'
        })

    def fetch_archive_urls(self, username: str) -> Optional[List[str]]:
        """Fetch the list of available monthly archive URLs for a player in one request."""
        url = f"{self.BASE_URL}/player/{username.lower()}/games/archives"
        try:
            response = self.session.get(url, timeout=15)
            if response.status_code == 404:
                return []
            response.raise_for_status()
            return response.json().get('archives', [])
        except requests.exceptions.RequestException as e:
            logging.debug(f"Failed to fetch archives list for {username}: {e}")
            return None

    def fetch_games_from_url(self, archive_url: str) -> List[Dict]:
        """Fetch games from a single Chess.com archive URL."""
        try:
            response = self.session.get(archive_url, timeout=20)
            if response.status_code == 404:
                return []
            response.raise_for_status()
            return response.json().get('games', [])
        except requests.exceptions.RequestException as e:
            logging.error(f"Failed to fetch archive {archive_url}: {e}")
            return []

    def fetch_games_from_urls_concurrent(self, urls: List[str]) -> List[Dict]:
        """Fetch multiple monthly archive URLs concurrently while preserving chronological URL order."""
        if not urls:
            return []
        if len(urls) == 1:
            return self.fetch_games_from_url(urls[0])
        workers = min(6, len(urls))
        games: List[Dict] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for month_games in pool.map(self.fetch_games_from_url, urls):
                if month_games:
                    games.extend(month_games)
        return games

    def fetch_games_for_month(self, username: str, year: int, month: int) -> List[Dict]:
        """Fetch all games for a player in a specific month"""
        url = f"{self.BASE_URL}/player/{username.lower()}/games/{year}/{month:02d}"
        return self.fetch_games_from_url(url)

    def fetch_games_in_range(self) -> List[Dict]:
        """Fetch all games within the configured date range"""
        start_ym = tuple(map(int, self.config.start_date.split('/')))
        end_ym = tuple(map(int, self.config.end_date.split('/')))

        archive_urls = self.fetch_archive_urls(self.config.player)
        if archive_urls is not None:
            target_urls: List[str] = []
            for u in archive_urls:
                m = _ARCHIVE_YM_RE.search(u)
                if m:
                    ym = (int(m.group(1)), int(m.group(2)))
                    if start_ym <= ym <= end_ym:
                        target_urls.append(u)
            games = self.fetch_games_from_urls_concurrent(target_urls)
        else:
            # Fallback to month-by-month concurrent URL construction
            target_urls = []
            year, month = start_ym
            while (year, month) <= end_ym:
                target_urls.append(
                    f"{self.BASE_URL}/player/{self.config.player.lower()}/games/{year}/{month:02d}"
                )
                month += 1
                if month > 12:
                    month = 1
                    year += 1
            games = self.fetch_games_from_urls_concurrent(target_urls)

        # Filter by time control if specified
        if self.config.time_control:
            games = [g for g in games if self.config.time_control in g.get('time_class', '')]

        # Limit number of games if specified. Keep the MOST RECENT games:
        # cheat detection is about recent play, and the oldest games in a
        # range may predate any cheating.
        if self.config.max_games:
            games = sorted(games, key=lambda g: g.get('end_time', 0))[-self.config.max_games:]

        logging.info(f"Fetched {len(games)} games total")

        # Cache games to file
        self._save_to_cache(games)

        return games
    
    def _get_cache_path(self) -> str:
        """Get cache file path including player name"""
        return str(CACHE_DIR / f"chesscom_games_cache_{self.config.player.lower()}.json")
    
    def _save_to_cache(self, games: List[Dict]):
        """Save fetched games to cache file"""
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = self._get_cache_path()
        try:
            with open(cache_path, 'w') as f:
                json.dump(games, f)
            logging.info(f"Cached {len(games)} games to {cache_path}")
        except Exception as e:
            logging.warning(f"Failed to cache games: {e}")
    
    def load_from_cache(self) -> Optional[List[Dict]]:
        """Load games from cache file if it exists"""
        cache_path = self._get_cache_path()
        if not os.path.exists(cache_path):
            legacy_path = f"chesscom_games_cache_{self.config.player.lower()}.json"
            if os.path.exists(legacy_path):
                cache_path = legacy_path
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r') as f:
                    games = json.load(f)
                logging.info(f"Loaded {len(games)} games from cache ({cache_path})")
                return games
            except Exception as e:
                logging.warning(f"Failed to load cache: {e}")
        return None
    
    def fetch_games_in_range_cached(self) -> List[Dict]:
        """Fetch games from cache if available, otherwise fetch from API"""
        cached = self.load_from_cache()
        if cached is not None:
            return cached
        return self.fetch_games_in_range()
    
    def fetch_new_games_since_cache(self) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """
        Fetch only games newer than the latest cached game.
        
        Returns:
            Tuple of (all_games, cached_games, new_games)
            - all_games: merged list of cached + new games
            - cached_games: games from cache
            - new_games: newly fetched games not in cache
        """
        cached_games = self.load_from_cache() or []
        
        if not cached_games:
            # No cache, fetch everything
            new_games = self.fetch_games_in_range()
            return new_games, [], new_games
        
        # Find the latest game timestamp in cache
        latest_timestamp = max(g.get('end_time', 0) for g in cached_games)
        cached_urls = {g.get('url') for g in cached_games}
        
        logging.info(f"Cache has {len(cached_games)} games, latest at {datetime.fromtimestamp(latest_timestamp)}")
        
        # Fetch games from the month of the latest cached game to now concurrently
        latest_date = datetime.fromtimestamp(latest_timestamp)
        now = datetime.now()
        min_ym = (latest_date.year, latest_date.month)
        max_ym = (now.year, now.month)

        archive_urls = self.fetch_archive_urls(self.config.player)
        if archive_urls is not None:
            target_urls = []
            for u in archive_urls:
                m = _ARCHIVE_YM_RE.search(u)
                if m:
                    ym = (int(m.group(1)), int(m.group(2)))
                    if min_ym <= ym <= max_ym:
                        target_urls.append(u)
        else:
            target_urls = []
            year, month = min_ym
            while (year, month) <= max_ym:
                target_urls.append(
                    f"{self.BASE_URL}/player/{self.config.player.lower()}/games/{year}/{month:02d}"
                )
                month += 1
                if month > 12:
                    month = 1
                    year += 1

        fetched_games = self.fetch_games_from_urls_concurrent(target_urls)
        new_games = [
            g for g in fetched_games
            if g.get('url') not in cached_urls and g.get('end_time', 0) > latest_timestamp
        ]
        
        # Filter by time control if specified
        if self.config.time_control:
            new_games = [g for g in new_games if self.config.time_control in g.get('time_class', '')]
        
        if new_games:
            # Merge and save to cache
            all_games = cached_games + new_games
            self._save_to_cache(all_games)
            logging.info(f"Found {len(new_games)} new games, total now {len(all_games)}")
        else:
            all_games = cached_games
            logging.info("No new games found")
        
        return all_games, cached_games, new_games
    
    @staticmethod
    def parse_clock_to_centiseconds(clock_str: str) -> int:
        """
        Convert chess.com clock format [%clk H:MM:SS] or [%clk H:MM:SS.S] to centiseconds
        Returns elapsed move time (time spent on this move)
        """
        match = _CLK_PARSE_RE.match(clock_str)
        if not match:
            return 0

        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = int(match.group(3))
        tenths = int(match.group(4)) if match.group(4) else 0

        return (hours * 3600 + minutes * 60 + seconds) * 100 + tenths * 10

    @staticmethod
    def extract_moves_and_clocks(pgn: str) -> Tuple[List[str], List[int]]:
        """
        Extract moves and calculate elapsed move times from chess.com PGN
        
        Chess.com PGN format: 1. e4 {[%clk 0:09:58.4]} e5 {[%clk 0:09:57.2]} 2. Nf3 ...
        
        Returns:
            - List of moves in UCI-like notation (SAN format)
            - List of elapsed move times in centiseconds
        """
        # Skip PGN header lines without allocating intermediate lists of header strings
        move_lines = [line for line in pgn.splitlines() if line and line[0] != '[']
        move_text = ' '.join(move_lines)
        if not move_text:
            return [], []

        clock_matches = _CLK_EXTRACT_RE.findall(move_text)
        emts: List[int] = []

        if clock_matches:
            parse_clk = ChesscomAdapter.parse_clock_to_centiseconds
            clocks = [parse_clk(cs) for cs in clock_matches]
            prev_white = clocks[0]
            prev_black = clocks[1] if len(clocks) > 1 else 0

            for i, clock in enumerate(clocks):
                if (i & 1) == 0:
                    emt = 0 if i == 0 else (prev_white - clock)
                    prev_white = clock
                else:
                    emt = 0 if i == 1 else (prev_black - clock)
                    prev_black = clock
                emts.append(emt if emt > 0 else 0)

        # Comments regex strips both {[%clk ...]} and any other PGN comments in one pass
        clean_pgn = _COMMENT_RE.sub('', move_text)
        clean_pgn = _MOVE_NUM_RE.sub('', clean_pgn)
        clean_pgn = _RESULT_RE.sub('', clean_pgn)

        moves = clean_pgn.split()
        return moves, emts

    def _validate_moves(self, moves: List[str], game_id: str) -> bool:
        """Validate that moves are legal in standard chess
        
        This catches corrupted PGNs and mislabeled variant games (e.g., Chess960
        games that claim to be standard chess but have impossible moves).
        
        Returns True if all moves are valid, False otherwise.
        """
        board = chess.Board()
        parse_san = board.parse_san
        push = board.push
        for i, move_san in enumerate(moves):
            try:
                push(parse_san(move_san))
            except (chess.IllegalMoveError, chess.InvalidMoveError, chess.AmbiguousMoveError) as e:
                logging.debug(f"Game {game_id}: Invalid move '{move_san}' at position {i+1}: {e}")
                return False
        return True

    def convert_to_game(self, chesscom_game: Dict) -> Optional[Game]:
        """Convert a chess.com game dict to Game format"""
        try:
            # Skip non-standard variants (Chess960, Bughouse, etc.)
            rules = chesscom_game.get('rules', 'chess')
            if rules != 'chess':
                logging.debug(f"Skipping game with rules '{rules}' (not standard chess)")
                return None

            # Skip games with non-standard starting positions (Chess960)
            initial_setup = chesscom_game.get('initial_setup', '')
            if initial_setup and initial_setup != _STANDARD_FEN:
                logging.debug("Skipping game with non-standard starting position")
                return None

            # Extract game URL as ID
            game_url = chesscom_game.get('url', '')
            game_id = game_url.split('/')[-1] if game_url else str(chesscom_game.get('end_time', ''))

            # Get player usernames
            white_player = chesscom_game.get('white', {})
            black_player = chesscom_game.get('black', {})
            white_username = white_player.get('username', 'unknown').lower()
            black_username = black_player.get('username', 'unknown').lower()

            # Get PGN and extract moves/times
            pgn = chesscom_game.get('pgn', '')
            if not pgn:
                logging.warning(f"Game {game_id} has no PGN")
                return None

            moves, emts = self.extract_moves_and_clocks(pgn)

            if not moves:
                logging.warning(f"Game {game_id} has no moves")
                return None

            # Validate that moves are legal in standard chess
            if not self._validate_moves(moves, game_id):
                return None

            return Game(
                id=GameID(f"chesscom_{game_id}"),
                white=PlayerID(white_username),
                black=PlayerID(black_username),
                pgn=moves,
                emts=emts if emts else None,
                analysis=[]
            )

        except Exception as e:
            logging.error(f"Failed to convert game: {e}")
            return None
    
    def fetch_and_convert_games(self) -> Tuple[List[Game], Dict[str, int]]:
        """Fetch games from chess.com and convert to Game format
        
        Returns:
            Tuple of (list of games, dict mapping game_id to end_time timestamp)
        """
        chesscom_games = self.fetch_games_in_range()
        return self.convert_all_games(chesscom_games)
    
    def convert_all_games(self, chesscom_games: List[Dict]) -> Tuple[List[Game], Dict[str, Dict]]:
        """Convert a list of chess.com game dictionaries to Game format
        
        Returns:
            Tuple of (list of games, dict mapping game_id to metadata dict with end_time, time_class)
        """
        # Sort games chronologically by end_time before converting
        sorted_games = sorted(chesscom_games, key=lambda g: g.get('end_time', 0))
        
        parsed_games = []
        game_metadata = {}  # game_id -> {end_time, time_class}
        
        for cg in sorted_games:
            game = self.convert_to_game(cg)
            if game:
                parsed_games.append(game)
                # Store metadata for this game
                game_metadata[game.id] = {
                    'end_time': cg.get('end_time', 0),
                    'time_class': cg.get('time_class', 'unknown')
                }
        
        logging.info(f"Converted {len(parsed_games)} games (sorted chronologically)")
        return parsed_games, game_metadata
    
    def create_player(self) -> Player:
        """Create a Player object for the configured chess.com user"""
        return Player(
            id=PlayerID(self.config.player.lower()),
            titled=False,  # Would need additional API call to determine
            engine=False,  # Unknown - this is what we're testing
            gamesPlayed=0  # Will be updated after fetching games
        )
