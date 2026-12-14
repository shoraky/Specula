from concurrent.futures import TimeoutError
import os
from threading import Event
import unittest

import chess
import chess.engine

from brain import ChessBrain, StateTracker


def observation(board):
    squares = {
        chess.square_name(square): dict(piece=piece.symbol(), score=0.99, square=chess.square_name(square))
        for square, piece in board.piece_map().items()
    }
    return dict(board_found=True, conflicts=[], squares=squares, detections=list(squares.values()), near_player='white', orientation_ready=True)


def stabilize(tracker, board):
    for _ in range(tracker.stable_frames):
        state = tracker.observe(observation(board))
    return state


class FakeEngine:
    def __init__(self, blocked=False):
        self.calls = []
        self.released = Event()
        self.started = Event()
        self.closed = False
        if not blocked:
            self.released.set()

    def configure(self, options):
        self.options = options

    def play(self, board, limit, info):
        self.calls.append((board.copy(stack=True), limit.time))
        self.started.set()
        if not self.released.wait(5):
            raise TimeoutError('Test engine was not released')
        move = next(iter(board.legal_moves))
        return chess.engine.PlayResult(move, None, info={'score': chess.engine.PovScore(chess.engine.Cp(35), board.turn)})

    def quit(self):
        self.closed = True


class TrackerTests(unittest.TestCase):
    def test_detected_start_accepts_stable_midgame_position_and_assumes_white(self):
        position = chess.Board()
        position.push_uci('e2e4')
        position.push_uci('d7d5')
        tracker = StateTracker(stable_frames=3, start_from_detection=True)
        self.assertEqual(tracker.observe(observation(position)).status, 'stabilizing')
        self.assertFalse(tracker.ready)
        state = stabilize(tracker, position)
        self.assertEqual(state.status, 'synced')
        self.assertTrue(state.ready)
        self.assertTrue(state.synced)
        self.assertEqual(state.turn, 'white')
        self.assertEqual(tracker.placement(tracker.board), tracker.placement(position))
        self.assertEqual(tracker.board.castling_rights, 0)
        self.assertIsNone(tracker.board.ep_square)
        self.assertEqual(len(tracker.board.move_stack), 0)

    def test_first_observed_black_move_corrects_initial_turn_assumption(self):
        tracker = StateTracker(stable_frames=1, start_from_detection=True)
        position = chess.Board()
        position.push_uci('e2e4')
        position.push_uci('d7d5')
        self.assertEqual(stabilize(tracker, position).status, 'detected_position_initialized')
        moved = tracker.board.copy()
        moved.turn = chess.BLACK
        moved.push_uci('e7e6')
        state = stabilize(tracker, moved)
        self.assertEqual(state.status, 'turn_corrected')
        self.assertEqual(state.last_move, 'e7e6')
        self.assertEqual(state.last_mover, 'black')
        self.assertEqual(state.turn, 'white')
        self.assertEqual(state.revision, 1)
        self.assertEqual(tracker.board.fen(), moved.fen())
        moved.push_uci('e4d5')
        state = stabilize(tracker, moved)
        self.assertEqual(state.last_mover, 'white')
        self.assertEqual(state.turn, 'black')
        self.assertEqual(len(tracker.board.move_stack), 2)

    def test_first_observed_white_move_confirms_turn_and_then_enforces_alternation(self):
        tracker = StateTracker(stable_frames=1, start_from_detection=True)
        stabilize(tracker, chess.Board())
        moved = tracker.board.copy()
        moved.push_uci('e2e4')
        state = stabilize(tracker, moved)
        self.assertEqual(state.status, 'move_confirmed')
        self.assertEqual(state.last_mover, 'white')
        self.assertEqual(state.turn, 'black')
        impossible = moved.copy()
        impossible.turn = chess.WHITE
        impossible.push_uci('d2d4')
        self.assertEqual(stabilize(tracker, impossible).status, 'no_legal_match')
        self.assertEqual(tracker.board.fen(), moved.fen())

    def test_detected_start_rejects_invalid_and_unreliable_positions(self):
        tracker = StateTracker(stable_frames=1, start_from_detection=True)
        position = chess.Board()
        position.remove_piece_at(chess.E8)
        self.assertEqual(stabilize(tracker, position).status, 'invalid_detected_position')
        self.assertFalse(tracker.ready)
        bad = observation(chess.Board())
        bad['squares']['e1']['score'] = 0.1
        self.assertEqual(tracker.observe(bad).status, 'unreliable_detection')
        self.assertFalse(tracker.ready)

    def test_detected_start_does_not_reinitialize_after_an_unmatched_change(self):
        tracker = StateTracker(stable_frames=1, start_from_detection=True)
        stabilize(tracker, chess.Board())
        original = tracker.board.fen()
        changed = chess.Board()
        changed.remove_piece_at(chess.A2)
        self.assertEqual(stabilize(tracker, changed).status, 'no_legal_match')
        self.assertEqual(tracker.board.fen(), original)

    def test_requires_exact_stable_initial_position(self):
        tracker = StateTracker(stable_frames=3)
        board = chess.Board()
        self.assertEqual(tracker.observe(observation(board)).status, 'stabilizing')
        changed = board.copy()
        changed.push_uci('e2e4')
        self.assertEqual(stabilize(tracker, changed).status, 'waiting_for_initial_position')
        self.assertFalse(tracker.ready)
        self.assertEqual(tracker.board.fen(), chess.STARTING_FEN)
        self.assertTrue(stabilize(tracker, board).synced)

    def test_tracks_turn_history_and_capture(self):
        tracker = StateTracker(stable_frames=2)
        board = chess.Board()
        stabilize(tracker, board)
        for revision, uci in enumerate(('e2e4', 'd7d5', 'e4d5'), 1):
            board.push_uci(uci)
            self.assertEqual(tracker.observe(observation(board)).status, 'stabilizing')
            state = tracker.observe(observation(board))
            self.assertEqual(state.status, 'move_confirmed')
            self.assertEqual(state.revision, revision)
            self.assertEqual(state.last_move, uci)
            self.assertEqual(tracker.board.fen(), board.fen())
        self.assertEqual(len(tracker.board.move_stack), 3)
        self.assertEqual(tracker.board.turn, chess.BLACK)

    def test_invalid_observation_never_mutates_state_and_resets_streak(self):
        tracker = StateTracker(stable_frames=2)
        board = chess.Board()
        stabilize(tracker, board)
        board.push_uci('e2e4')
        tracker.observe(observation(board))
        bad = observation(board)
        bad['squares']['e4']['score'] = 0.1
        state = tracker.observe(bad)
        self.assertFalse(state.synced)
        self.assertEqual(tracker.board.fen(), chess.STARTING_FEN)
        self.assertEqual(tracker.observe(observation(board)).status, 'stabilizing')
        self.assertEqual(tracker.observe(observation(board)).status, 'move_confirmed')

    def test_rejects_board_loss_conflicts_and_unmapped_pieces(self):
        tracker = StateTracker(stable_frames=1)
        board = chess.Board()
        stabilize(tracker, board)
        for field, value in [('board_found', False), ('conflicts', ['e1']), ('detections', [{'square': None}])]:
            bad = observation(board)
            bad[field] = value
            self.assertEqual(tracker.observe(bad).status, 'unreliable_detection')
            self.assertEqual(tracker.revision, 0)

    def test_illegal_position_and_skipped_moves_are_not_committed(self):
        tracker = StateTracker(stable_frames=1)
        board = chess.Board()
        stabilize(tracker, board)
        illegal = board.copy()
        illegal.remove_piece_at(chess.E2)
        illegal.set_piece_at(chess.E5, chess.Piece.from_symbol('P'))
        self.assertEqual(stabilize(tracker, illegal).status, 'no_legal_match')
        board.push_uci('e2e4')
        board.push_uci('e7e5')
        self.assertEqual(stabilize(tracker, board).status, 'no_legal_match')
        self.assertEqual(tracker.board.fen(), chess.STARTING_FEN)

    def test_castling_en_passant_and_promotion(self):
        examples = [
            ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1g1'),
            ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2', 'e5d6'),
            ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8q'),
            ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8n'),
        ]
        for fen, uci in examples:
            with self.subTest(move=uci):
                tracker = StateTracker(fen, stable_frames=1)
                board = chess.Board(fen)
                stabilize(tracker, board)
                board.push_uci(uci)
                state = stabilize(tracker, board)
                self.assertEqual(state.status, 'move_confirmed')
                self.assertEqual(tracker.board.fen(), board.fen())
                self.assertEqual(state.last_move, uci)

    def test_repetition_history_is_preserved(self):
        tracker = StateTracker(stable_frames=1)
        board = chess.Board()
        stabilize(tracker, board)
        for uci in ['g1f3', 'g8f6', 'f3g1', 'f6g8'] * 2:
            board.push_uci(uci)
            self.assertTrue(stabilize(tracker, board).synced)
        self.assertTrue(tracker.board.is_repetition(3))

    def test_invalid_initial_configuration(self):
        for kwargs in [dict(fen='8/8/8/8/8/8/8/8 w - - 0 1'), dict(stable_frames=0), dict(min_confidence=1.1)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                StateTracker(**kwargs)


class BrainTests(unittest.TestCase):
    def test_default_player_waits_for_camera_identity_and_orientation(self):
        with ChessBrain(engine=FakeEngine(), stable_frames=1) as brain:
            result = observation(chess.Board())
            result['orientation_ready'] = False
            state, recommendation = brain.update(result)
            self.assertEqual(state.status, 'waiting_for_orientation')
            self.assertFalse(brain.tracker.ready)
            result['orientation_ready'] = True
            result['near_player'] = None
            state, recommendation = brain.update(result)
            self.assertEqual(state.status, 'waiting_for_player')
            self.assertIsNone(brain._future)

    def test_default_player_selects_black_and_only_recommends_on_black_turn(self):
        engine = FakeEngine()
        with ChessBrain(engine=engine, stable_frames=1) as brain:
            board = chess.Board()
            result = observation(board)
            result['near_player'] = 'black'
            state, recommendation = brain.update(result)
            self.assertEqual(brain.player, 'black')
            self.assertIsNone(brain._future)
            board.push_uci('e2e4')
            result = observation(board)
            result['near_player'] = 'white'
            brain.update(result)
            state, recommendation = brain.wait(timeout=None, time_limit=0)
            self.assertEqual(brain.player, 'black')
            self.assertIsNotNone(recommendation)
            self.assertEqual(chess.Board(recommendation.fen).turn, chess.BLACK)

    def test_explicit_player_choice_overrides_camera_identity(self):
        with ChessBrain(engine=FakeEngine(), stable_frames=1, player='white') as brain:
            result = observation(chess.Board())
            result['near_player'] = 'black'
            brain.update(result)
            state, recommendation = brain.wait(timeout=None, time_limit=0)
            self.assertEqual(brain.player, 'white')
            self.assertIsNotNone(recommendation)

    def test_detected_start_recommends_white_and_reanalyses_after_black_turn_correction(self):
        engine = FakeEngine()
        position = chess.Board()
        position.push_uci('e2e4')
        position.push_uci('d7d5')
        with ChessBrain(engine=engine, stable_frames=1, start_from_detection=True) as brain:
            state, _ = brain.update(observation(position))
            self.assertEqual(state.status, 'detected_position_initialized')
            state, first = brain.wait(timeout=None, time_limit=0)
            self.assertIsNotNone(first)
            self.assertEqual(chess.Board(first.fen).turn, chess.WHITE)
            moved = brain.tracker.board.copy()
            moved.turn = chess.BLACK
            moved.push_uci('e7e6')
            state, result = brain.update(observation(moved))
            self.assertEqual(state.status, 'turn_corrected')
            state, result = brain.wait(timeout=None, time_limit=0)
            self.assertIsNotNone(result)
            self.assertEqual(result.fen, moved.fen())
            self.assertEqual(len(engine.calls), 2)
            self.assertTrue(all(board.turn == chess.WHITE for board, _ in engine.calls))

    def test_polling_does_not_count_as_another_vision_observation(self):
        with ChessBrain(engine=FakeEngine(), stable_frames=3) as brain:
            brain.update(observation(chess.Board()))
            for _ in range(10):
                state, result = brain.poll()
                self.assertEqual(state.status, 'stabilizing')
                self.assertIsNone(result)
            self.assertEqual(brain.tracker._count, 1)
            self.assertIsNone(brain._future)

    def test_search_is_background_cached_and_hidden_when_unreliable(self):
        engine = FakeEngine(blocked=True)
        with ChessBrain(engine=engine, stable_frames=1) as brain:
            board = chess.Board()
            _, result = brain.update(observation(board))
            self.assertIsNone(result)
            self.assertTrue(engine.started.wait(2))
            engine.released.set()
            brain._future.result(timeout=2)
            _, result = brain.update(observation(board))
            self.assertIn(chess.Move.from_uci(result.uci), board.legal_moves)
            self.assertEqual(result.score_cp, 35)
            for _ in range(5):
                self.assertEqual(brain.update(observation(board))[1], result)
            self.assertEqual(len(engine.calls), 1)
            self.assertEqual(engine.calls[0][1], 0.05)
            self.assertIsNone(brain.update(dict(board_found=False))[1])
            self.assertEqual(brain.update(observation(board))[1], result)
        self.assertTrue(engine.closed)

    def test_stale_search_result_is_discarded(self):
        engine = FakeEngine(blocked=True)
        with ChessBrain(engine=engine, stable_frames=1, player='both') as brain:
            board = chess.Board()
            brain.update(observation(board))
            self.assertTrue(engine.started.wait(2))
            board.push_uci('e2e4')
            state, result = brain.update(observation(board))
            self.assertEqual(state.revision, 1)
            self.assertIsNone(result)
            engine.released.set()
            brain._future.result(timeout=2)
            self.assertIsNone(brain.update(observation(board))[1])
            brain._future.result(timeout=2)
            _, result = brain.update(observation(board))
            self.assertEqual(result.fen, board.fen())
            self.assertEqual(len(engine.calls), 2)
            self.assertEqual(len(engine.calls[1][0].move_stack), 1)

    def test_only_analyzes_player_turn(self):
        engine = FakeEngine()
        with ChessBrain(engine=engine, stable_frames=1, player='black') as brain:
            board = chess.Board()
            self.assertIsNone(brain.update(observation(board))[1])
            self.assertIsNone(brain._future)
            board.push_uci('e2e4')
            brain.update(observation(board))
            brain._future.result(timeout=2)
            self.assertIsNotNone(brain.update(observation(board))[1])

    def test_game_over_never_starts_search(self):
        board = chess.Board()
        for uci in ['f2f3', 'e7e5', 'g2g4', 'd8h4']:
            board.push_uci(uci)
        with ChessBrain(engine=FakeEngine(), fen=board.fen(), stable_frames=1, player='both') as brain:
            state, result = brain.update(observation(board))
            self.assertEqual(state.status, 'game_over')
            self.assertIsNone(result)
            self.assertIsNone(brain._future)

    def test_promotion_recommendation_retains_piece(self):
        class PromotionEngine(FakeEngine):
            def play(self, board, limit, info):
                return chess.engine.PlayResult(chess.Move.from_uci('a7a8q'), None)

        board = chess.Board('4k3/P7/8/8/8/8/8/4K3 w - - 0 1')
        with ChessBrain(engine=PromotionEngine(), fen=board.fen(), stable_frames=1) as brain:
            brain.update(observation(board))
            brain._future.result(timeout=2)
            _, result = brain.update(observation(board))
            self.assertEqual(result.promotion, 'q')
            self.assertEqual(result.highlight, ('a7', 'a8'))

    @unittest.skipUnless(os.environ.get('STOCKFISH_PATH'), 'Set STOCKFISH_PATH for real Stockfish integration')
    def test_real_stockfish_returns_legal_move(self):
        board = chess.Board()
        with ChessBrain(stable_frames=1, think_time=0.05) as brain:
            brain.update(observation(board))
            brain._future.result(timeout=10)
            state, result = brain.update(observation(board))
            self.assertTrue(state.synced)
            self.assertIn(chess.Move.from_uci(result.uci), board.legal_moves)


if __name__ == '__main__':
    unittest.main()
