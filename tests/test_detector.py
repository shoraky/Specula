import unittest
from unittest.mock import Mock, patch

import numpy as np

from detector import BoardDetector, Detector, PlayerDetector, create_session, flip_piece_squares


def board_geometry():
    grid = np.stack(np.meshgrid(np.arange(9), np.arange(9)), axis=-1).astype(np.float32)
    geometry = (np.eye(3), grid, BoardDetector._squares(grid))
    return dict(board=geometry, original=geometry)


def camera_pieces(near='white'):
    detections = []
    for color, symbols in [('white', 'RKNP'), ('black', 'rknp')]:
        ys = [6.5, 7.0, 7.3, 7.8] if color == near else [0.5, 1.0, 1.5, 2.0]
        for index, (symbol, y) in enumerate(zip(symbols, ys)):
            square = f"{'abcd'[index]}{8 - int(y)}"
            detections.append(dict(piece=symbol, score=0.99, square=square, anchor=np.float32([index + 0.5, y])))
    return dict(board_found=True, detections=detections, squares={d['square']: d for d in detections}, conflicts=[])


class PlayerDetectionTests(unittest.TestCase):
    def test_selects_color_nearest_bottom_after_consistent_samples(self):
        for color in ('white', 'black'):
            with self.subTest(color=color):
                selector = PlayerDetector()
                for _ in range(2):
                    self.assertIsNone(selector.update(camera_pieces(color), board_geometry()))
                self.assertEqual(selector.update(camera_pieces(color), board_geometry()), color)
                opposite = 'black' if color == 'white' else 'white'
                self.assertEqual(selector.update(camera_pieces(opposite), board_geometry()), color)

    def test_conflicts_or_low_confidence_do_not_identify_player(self):
        for failure in ('conflicts', 'low-confidence', 'few-pieces'):
            with self.subTest(failure=failure):
                selector = PlayerDetector(stable_frames=1)
                pieces = camera_pieces()
                if failure == 'conflicts':
                    pieces['conflicts'] = ['a1']
                elif failure == 'low-confidence':
                    for detection in pieces['detections']:
                        detection['score'] = 0.1
                else:
                    pieces['detections'] = pieces['detections'][:2]
                self.assertIsNone(selector.update(pieces, board_geometry()))

    def test_ambiguous_distribution_waits_for_a_clear_view(self):
        selector = PlayerDetector(stable_frames=1)
        pieces = camera_pieces()
        for i, detection in enumerate(pieces['detections']):
            detection['anchor'][1] = 4 + i * 0.01
        self.assertIsNone(selector.update(pieces, board_geometry()))

    def test_auto_black_orientation_remaps_squares_once_without_second_inference(self):
        detector = Detector.__new__(Detector)
        detector.board = Mock()
        detector.board.detect.side_effect = lambda *args, **kwargs: board_geometry()
        detector.pieces = Mock()

        def detect(frame, board):
            raw = camera_pieces('black')
            return flip_piece_squares(raw) if board['white_side'] == 'top' else raw

        detector.pieces.detect.side_effect = detect
        detector.refine = True
        detector.white_side = 'auto'
        detector.player_detector = PlayerDetector()
        detector._auto_white_side = None
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        for _ in range(2):
            board, pieces = detector.detect(frame)
            self.assertFalse(pieces['orientation_ready'])
            self.assertIsNone(pieces['near_player'])
        board, pieces = detector.detect(frame)
        self.assertEqual(pieces['near_player'], 'black')
        self.assertTrue(pieces['orientation_ready'])
        self.assertEqual(board['white_side'], 'top')
        expected = flip_piece_squares(camera_pieces('black'))
        self.assertEqual(set(pieces['squares']), set(expected['squares']))
        self.assertTrue(np.array_equal(board['board'][1][8, 0], [8, 0]))
        again_board, again = detector.detect(frame)
        self.assertEqual(set(again['squares']), set(expected['squares']))
        self.assertEqual(detector.pieces.detect.call_count, 4)

    def test_square_flip_preserves_input_and_image_coordinates(self):
        original = camera_pieces('black')
        squares = set(original['squares'])
        flipped = flip_piece_squares(original)
        restored = flip_piece_squares(flipped)
        self.assertEqual(set(restored['squares']), squares)
        self.assertEqual(set(original['squares']), squares)
        for before, after in zip(original['detections'], flipped['detections']):
            self.assertTrue(np.array_equal(before['anchor'], after['anchor']))


class ProviderTests(unittest.TestCase):
    @patch('detector.ort.InferenceSession')
    @patch('detector.ort.get_available_providers', return_value=['CPUExecutionProvider'])
    def test_auto_without_cuda_uses_cpu(self, available, create):
        self.assertIs(create_session('model.onnx'), create.return_value)
        create.assert_called_once_with('model.onnx', providers=['CPUExecutionProvider'])

    @patch('detector.ort.InferenceSession')
    @patch('detector.ort.get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    def test_auto_prefers_working_cuda(self, available, create):
        create.return_value.get_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.assertIs(create_session('model.onnx'), create.return_value)
        create.assert_called_once_with('model.onnx', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])

    @patch('detector.ort.InferenceSession')
    @patch('detector.ort.get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    def test_auto_retries_cpu_after_cuda_initialization_error(self, available, create):
        cpu_session = Mock()
        create.side_effect = [RuntimeError('Missing CUDA DLL'), cpu_session]
        with self.assertWarnsRegex(RuntimeWarning, 'using CPU'):
            self.assertIs(create_session('model.onnx'), cpu_session)
        self.assertEqual(create.call_count, 2)
        self.assertEqual(create.call_args.kwargs['providers'], ['CPUExecutionProvider'])

    @patch('detector.ort.InferenceSession')
    @patch('detector.ort.get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    def test_auto_reports_runtime_cpu_fallback(self, available, create):
        create.return_value.get_providers.return_value = ['CPUExecutionProvider']
        with self.assertWarnsRegex(RuntimeWarning, 'using CPU'):
            self.assertIs(create_session('model.onnx'), create.return_value)

    @patch('detector.ort.InferenceSession')
    @patch('detector.ort.get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    def test_forced_cpu_does_not_try_cuda(self, available, create):
        create_session('model.onnx', 'cpu')
        create.assert_called_once_with('model.onnx', providers=['CPUExecutionProvider'])

    @patch('detector.ort.InferenceSession')
    @patch('detector.ort.get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    def test_forced_cuda_rejects_silent_cpu_fallback(self, available, create):
        create.return_value.get_providers.return_value = ['CPUExecutionProvider']
        with self.assertRaisesRegex(RuntimeError, 'without CUDA'):
            create_session('model.onnx', 'cuda')

    @patch('detector.ort.InferenceSession')
    @patch('detector.ort.get_available_providers', return_value=['CPUExecutionProvider'])
    def test_forced_cuda_rejects_absent_provider(self, available, create):
        with self.assertRaisesRegex(RuntimeError, 'CUDA provider unavailable'):
            create_session('model.onnx', 'cuda')
        create.assert_not_called()


if __name__ == '__main__':
    unittest.main()
