from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil

import chess
import chess.engine


@dataclass(frozen=True)
class TrackingState:
    status: str
    fen: str
    ready: bool
    synced: bool
    revision: int
    last_move: str | None
    turn: str = 'white'
    last_mover: str | None = None


@dataclass(frozen=True)
class Recommendation:
    fen: str
    uci: str
    san: str
    from_square: str
    to_square: str
    promotion: str | None
    score_cp: int | None
    mate: int | None

    @property
    def highlight(self):
        return self.from_square, self.to_square


class StateTracker:
    def __init__(self, fen=chess.STARTING_FEN, stable_frames=3, min_confidence=0.5, start_from_detection=False):
        if isinstance(stable_frames, bool) or not isinstance(stable_frames, int) or stable_frames < 1:
            raise ValueError('stable_frames must be a positive integer')
        if not 0 <= min_confidence <= 1:
            raise ValueError('min_confidence must be between 0 and 1')
        self.board = chess.Board(fen)
        if not self.board.is_valid():
            raise ValueError('Initial FEN is not a valid chess position')
        self.stable_frames = stable_frames
        self.min_confidence = min_confidence
        self.ready = False
        self.revision = 0
        self.last_move = None
        self._candidate = None
        self._count = 0
        self.start_from_detection = start_from_detection
        self._turn_assumed = False
        self.last_mover = None

    @staticmethod
    def placement(board):
        return {chess.square_name(square): piece.symbol() for square, piece in board.piece_map().items()}

    def _state(self, status, synced=False):
        return TrackingState(status, self.board.fen(), self.ready, synced, self.revision, self.last_move,
                             'white' if self.board.turn else 'black', self.last_mover)

    def _observation(self, result):
        if not result.get('board_found') or result.get('conflicts'):
            return None
        if any(d.get('square') is None for d in result.get('detections', [])):
            return None
        observed = {}
        for square, detection in result.get('squares', {}).items():
            symbol = detection if isinstance(detection, str) else detection.get('piece')
            score = 1.0 if isinstance(detection, str) else detection.get('score', 0.0)
            if not isinstance(square, str) or square not in chess.SQUARE_NAMES:
                return None
            if not isinstance(symbol, str) or symbol not in 'bknpqrBKNPQR' or len(symbol) != 1:
                return None
            if not isinstance(score, (int, float)) or not math.isfinite(score) or score < self.min_confidence:
                return None
            observed[square] = symbol
        return observed

    def observe(self, result):
        observed = self._observation(result)
        if observed is None:
            self._candidate, self._count = None, 0
            return self._state('unreliable_detection')
        key = tuple(sorted(observed.items()))
        self._count = self._count + 1 if key == self._candidate else 1
        self._candidate = key
        if self._count < self.stable_frames:
            return self._state('stabilizing')
        if not self.ready and self.start_from_detection:
            board = chess.Board(None)
            for square, symbol in observed.items():
                board.set_piece_at(chess.parse_square(square), chess.Piece.from_symbol(symbol))
            board.turn = chess.WHITE
            if not board.is_valid():
                return self._state('invalid_detected_position')
            self.board = board
            self.ready = True
            self._turn_assumed = True
            return self._state('detected_position_initialized', synced=True)
        if observed == self.placement(self.board):
            self.ready = True
            return self._state('game_over' if self.board.is_game_over() else 'synced', synced=True)
        if not self.ready:
            return self._state('waiting_for_initial_position')
        if self.board.is_game_over() and not self._turn_assumed:
            return self._state('game_over_position_changed')
        matches = []
        turns = (self.board.turn, not self.board.turn) if self._turn_assumed else (self.board.turn,)
        for turn in turns:
            candidate = self.board.copy(stack=True)
            candidate.turn = turn
            if not candidate.is_valid():
                continue
            for move in list(candidate.legal_moves):
                candidate.push(move)
                try:
                    if observed == self.placement(candidate):
                        matches.append((turn, move))
                finally:
                    candidate.pop()
        if len(matches) != 1:
            return self._state('no_legal_match' if not matches else 'ambiguous_move')
        turn, move = matches[0]
        corrected = turn != self.board.turn
        self.board.turn = turn
        self.board.push(move)
        self.last_mover = 'white' if turn else 'black'
        self._turn_assumed = False
        self.last_move = move.uci()
        self.revision += 1
        return self._state('turn_corrected' if corrected else 'move_confirmed', synced=True)


def resolve_stockfish(path=None):
    explicit = path or os.environ.get('STOCKFISH_PATH')
    command = explicit or 'stockfish'
    found = shutil.which(str(command))
    if found:
        return found
    candidate = Path(command).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if not explicit:
        cache = Path.home() / '.cache' / 'specula' / 'stockfish'
        name = 'stockfish-windows-x86-64-universal.exe' if os.name == 'nt' else 'stockfish'
        cached = cache / name
        if cached.is_file():
            return str(cached.resolve())
    raise FileNotFoundError('Stockfish executable missing. Set --stockfish PATH or STOCKFISH_PATH. Download: https://stockfishchess.org/download/')


class ChessBrain:
    def __init__(self, stockfish=None, think_time=0.05, player='default', stable_frames=3,
                 min_confidence=0.5, fen=chess.STARTING_FEN, threads=1, hash_mb=64, engine=None,
                 start_from_detection=False):
        if not math.isfinite(think_time) or think_time <= 0:
            raise ValueError('think_time must be positive and finite')
        if player not in ('white', 'black', 'both', 'default'):
            raise ValueError('player must be white, black, both or default')
        if threads < 1 or hash_mb < 1:
            raise ValueError('threads and hash_mb must be positive')
        self.tracker = StateTracker(fen, stable_frames, min_confidence, start_from_detection)
        self.think_time = think_time
        self.player = player
        self.engine = engine if engine is not None else chess.engine.SimpleEngine.popen_uci(resolve_stockfish(stockfish))
        try:
            self.engine.configure({'Threads': threads, 'Hash': hash_mb})
        except Exception:
            self.engine.quit()
            raise
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='stockfish')
        self._future = None
        self._pending_revision = None
        self._result = None
        self._result_revision = None
        self._closed = False
        self.state = self.tracker._state('waiting_for_detected_position' if start_from_detection else 'waiting_for_initial_position')

    def _search(self, board, time_limit):
        result = self.engine.play(board, chess.engine.Limit(time=time_limit), info=chess.engine.INFO_SCORE)
        move = result.move
        if move is None or move not in board.legal_moves:
            raise RuntimeError('Engine did not return a legal move')
        score = result.info.get('score')
        relative = score.pov(board.turn) if score is not None else None
        return Recommendation(
            board.fen(), move.uci(), board.san(move), chess.square_name(move.from_square),
            chess.square_name(move.to_square), chess.piece_symbol(move.promotion) if move.promotion else None,
            relative.score() if relative is not None else None, relative.mate() if relative is not None else None,
        )

    def update(self, result, time_limit=None):
        if self._closed:
            raise RuntimeError('Brain is closed')
        if not result.get('orientation_ready', True):
            self.tracker._candidate, self.tracker._count = None, 0
            self.state = self.tracker._state('waiting_for_orientation')
            return self.state, None
        if self.player == 'default':
            player = result.get('near_player')
            if player not in ('white', 'black'):
                self.state = self.tracker._state('waiting_for_player')
                return self.state, None
            self.player = player
        self.state = self.tracker.observe(result)
        return self.poll(time_limit)

    def poll(self, time_limit=None):
        if self._closed:
            raise RuntimeError('Brain is closed')
        state = self.state
        if self._future is not None and self._future.done():
            recommendation = self._future.result()
            if self._pending_revision == state.revision:
                self._result = recommendation
                self._result_revision = state.revision
            self._future = None
        board = self.tracker.board
        own_turn = self.player == 'both' or self.player in ('white', 'black') and board.turn == (self.player == 'white')
        if not state.synced or not own_turn or board.is_game_over():
            return state, None
        if self._result_revision == state.revision:
            return state, self._result
        if self._future is None:
            self._pending_revision = state.revision
            budget = self.think_time if time_limit is None else min(self.think_time, time_limit)
            if budget > 0:
                self._future = self._executor.submit(self._search, board.copy(stack=True), budget)
        return state, None

    def wait(self, timeout, time_limit=None):
        if self._future is not None:
            try:
                self._future.result(timeout=None if timeout is None else max(0, timeout))
            except TimeoutError:
                pass
        return self.poll(time_limit)

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._executor.shutdown(wait=True, cancel_futures=True)
            finally:
                self.engine.quit()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
