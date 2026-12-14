from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

import chess
import cv2
import numpy as np

from brain import ChessBrain
from detector import BoardDetector, orient_board
import main
from test_brain import FakeEngine, observation
from visualizer import ChessOverlay


def geometry():
    grid = np.stack(np.meshgrid(np.linspace(10, 230, 9), np.linspace(10, 230, 9)), axis=-1).astype(np.float32)
    return dict(board=(None, grid, None))


class PipelineTests(unittest.TestCase):
    def test_orientation_keeps_square_polygons_and_projection_consistent(self):
        grid = np.stack(np.meshgrid(np.arange(9), np.arange(9)), axis=-1).astype(np.float32)
        raw = dict(board=(np.eye(3), grid, BoardDetector._squares(grid)), original=None)
        expected_a1 = {'bottom': [0, 8], 'left': [0, 0], 'top': [8, 0], 'right': [8, 8]}
        for side, corner in expected_a1.items():
            result = orient_board(raw, side)
            matrix, oriented, cells = result['board']
            self.assertTrue(np.array_equal(oriented[8, 0], corner))
            for row, col in [(0, 0), (0, 8), (8, 0), (8, 8)]:
                point = np.r_[oriented[row, col], 1]
                projected = matrix @ point
                self.assertTrue(np.allclose(projected[:2] / projected[2], [col, row]))
            self.assertTrue(np.array_equal(result['squares']['a1'], cells[56]))
        self.assertTrue(np.array_equal(raw['board'][1], grid))

    def test_overlay_highlight_and_reset_leave_input_intact(self):
        frame = np.full((240, 320, 3), 160, dtype=np.uint8)
        original = frame.copy()
        result = dict(detections=[dict(piece='N', bbox=np.float32([100, 100, 125, 145]))])
        visualizer = ChessOverlay()
        default = visualizer.render(frame, result, geometry())
        highlighted = visualizer.render(frame, result, geometry(), ('f3', 'e5'))
        self.assertTrue(np.array_equal(frame, original))
        self.assertTrue(np.any(default != highlighted))
        self.assertTrue(np.array_equal(default, visualizer.render(frame, result, geometry(), None)))

    def test_video_loop_preserves_order_and_writes_output_and_log(self):
        initial = chess.Board()
        after_white = initial.copy()
        after_white.push_uci('e2e4')
        after_black = after_white.copy()
        after_black.push_uci('e7e5')
        positions = [initial, after_white, after_black]

        class FakeDetector:
            def __init__(self, *args):
                self.index = 0

            def detect(self, frame):
                value = int(frame.mean())
                position = positions[0 if value < 114 else 1 if value < 131 else 2]
                pieces = observation(position)
                self.index += 1
                for detection in pieces['detections']:
                    detection['bbox'] = np.float32([100, 100, 120, 140])
                return geometry(), pieces

        engine = FakeEngine()
        rendered_frames = []

        class RecordingVisualizer(ChessOverlay):
            def render(self, frame, *args, **kwargs):
                rendered_frames.append(int(frame.mean()))
                return super().render(frame, *args, **kwargs)

        def make_brain(**kwargs):
            return ChessBrain(engine=engine, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input.mp4'
            output = Path(directory) / 'annotated.mp4'
            log = Path(directory) / 'game.jsonl'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 10, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(55):
                    writer.write(np.full((240, 320, 3), 100 + i, dtype=np.uint8))
            finally:
                writer.release()
            with patch.object(main, 'Detector', FakeDetector), patch.object(main, 'ChessBrain', make_brain), patch.object(main, 'ChessOverlay', RecordingVisualizer):
                state = main.run(str(source), display=False, output=str(output), log=str(log), player='both', start_mode='standard')
            self.assertEqual(state.fen, after_black.fen())
            self.assertEqual(state.revision, 2)
            self.assertEqual(len(rendered_frames), 55)
            self.assertGreater(len(set(rendered_frames)), 20)
            records = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([record['frame'] for record in records], list(range(55)))
            self.assertIsNone(records[0]['state'])
            self.assertEqual(records[-1]['submitted'], 55)
            self.assertTrue(all(record['source_frame'] == record['frame'] for record in records))
            self.assertTrue(all(record['brain_submitted'] <= int(record['elapsed_seconds'] * 2) + 1 for record in records))
            self.assertEqual(len(engine.calls), 3)
            applied = [record for record in records if record['applied_frame'] == record['frame']]
            self.assertTrue(applied)
            self.assertTrue(all(0 <= record['frame'] - record['source_frame'] <= 5 for record in applied))
            capture = cv2.VideoCapture(str(output))
            try:
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 55)
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()
            self.assertTrue(engine.closed)

    def test_output_cannot_overwrite_source(self):
        with self.assertRaises(ValueError):
            main.run('same.mp4', output='same.mp4')


class ManualExecutor:
    def __init__(self):
        self.tasks = []

    def submit(self, function, *args):
        future = Future()
        self.tasks.append((future, function, args))
        return future

    def complete_next(self):
        future, function, args = self.tasks.pop(0)
        try:
            future.set_result(function(*args))
        except Exception as error:
            future.set_exception(error)
        return future.result()

    def shutdown(self, **kwargs):
        for future, _, _ in self.tasks:
            future.cancel()


class WindowTests(unittest.TestCase):
    @patch('main.cv2.getWindowProperty', return_value=1)
    @patch('main.cv2.imshow')
    @patch('main.cv2.resizeWindow')
    @patch('main.cv2.namedWindow')
    def test_frame_is_held_for_four_seconds_with_responsive_event_polling(self, named, resize, show, visible):
        elapsed = [0.0]
        delays = []

        def wait(delay):
            delays.append(delay)
            elapsed[0] += delay / 1000
            return -1

        with patch('main.time.perf_counter', side_effect=lambda: elapsed[0]), patch('main.cv2.waitKey', side_effect=wait):
            window = main.VideoWindow((960, 640))
            self.assertTrue(window.show(np.zeros((240, 320, 3), dtype=np.uint8), 4.0))
        self.assertGreaterEqual(elapsed[0], 4)
        self.assertLess(elapsed[0], 4.03)
        self.assertLessEqual(max(delays), 20)
        resize.assert_called_once_with('Specula', 960, 640)

    @patch('main.cv2.getWindowProperty', return_value=1)
    @patch('main.cv2.setWindowProperty')
    @patch('main.cv2.resizeWindow')
    @patch('main.cv2.namedWindow')
    def test_fullscreen_can_be_toggled_and_quit_is_immediate(self, named, resize, set_property, visible):
        window = main.VideoWindow((960, 640))
        with patch('main.cv2.waitKey', side_effect=[ord('f'), ord('f'), 27]):
            self.assertTrue(window.poll())
            self.assertTrue(window.fullscreen)
            self.assertTrue(window.poll())
            self.assertFalse(window.fullscreen)
            self.assertFalse(window.poll())
        self.assertEqual(set_property.call_count, 2)


class WorkerTests(unittest.TestCase):
    def make_worker(self, detector=None):
        if detector is None:
            detector = Mock()
            detector.detect.return_value = geometry(), observation(chess.Board())
        brain = Mock()
        brain.update.return_value = ('confirmed-state', 'recommendation')
        worker = main.ProcessingWorker(detector, brain, fps=30)
        self.addCleanup(worker.close)
        worker.brain_executor.shutdown()
        worker.brain_executor = ManualExecutor()
        return worker, brain

    def test_detection_runs_every_frame_while_brain_checks_twice_per_second(self):
        worker, brain = self.make_worker()
        with patch('main.time.perf_counter') as clock:
            for index in range(60):
                clock.return_value = index / 30
                frame = np.full((240, 320, 3), index, dtype=np.uint8)
                result = worker.tick(frame, index)
                self.assertEqual(result.source_frame, index)
                self.assertEqual(worker.applied_frame, index)
                if worker.brain_executor.tasks:
                    worker.brain_executor.complete_next()
        self.assertEqual(worker.detector.detect.call_count, 60)
        self.assertEqual(worker.accepted, 60)
        self.assertEqual(brain.update.call_count, 4)
        self.assertEqual(worker.brain_submitted, 4)
        self.assertTrue(all(int(call.args[0][0, 0, 0]) == i for i, call in enumerate(worker.detector.detect.call_args_list)))

    def test_current_frame_cannot_finish_until_its_detection_finishes(self):
        entered, release = Event(), Event()

        def detect(frame):
            entered.set()
            if not release.wait(2):
                raise RuntimeError('Test did not release detector')
            return geometry(), observation(chess.Board())

        worker, brain = self.make_worker(Mock(detect=detect))
        with ThreadPoolExecutor(max_workers=1) as caller:
            result = caller.submit(worker.tick, np.zeros((240, 320, 3), dtype=np.uint8), 0)
            try:
                self.assertTrue(entered.wait(1))
                self.assertFalse(result.done())
                self.assertEqual(worker.accepted, 0)
            finally:
                release.set()
            packet = result.result(timeout=2)
            self.assertEqual(packet.source_frame, 0)
            self.assertEqual(worker.accepted, 1)

    def test_slow_detection_is_displayed_without_wall_clock_expiry(self):
        worker, brain = self.make_worker()
        with patch('main.time.perf_counter') as clock:
            clock.return_value = 0

            def detect(frame):
                clock.return_value = 10
                return geometry(), observation(chess.Board())

            worker.detector.detect.side_effect = detect
            result = worker.tick(np.zeros((240, 320, 3), dtype=np.uint8), 0)
            self.assertEqual(result.sampled_at, 0)
            self.assertEqual(result.source_frame, 0)
            self.assertEqual(worker.accepted, 1)
            self.assertEqual(worker.brain_submitted, 1)

    def test_fifth_frame_waits_until_pending_brain_result_is_received(self):
        worker, brain = self.make_worker()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        waiting = Event()
        with patch('main.time.perf_counter', return_value=0):
            worker.tick(frame, 0)
            pending = worker.brain_future
            for index in range(1, 5):
                self.assertIsNone(worker.tick(frame, index).recommendation)
            self.assertFalse(pending.done())
            self.assertEqual(worker.brain_waits, 0)

            def on_wait():
                waiting.set()
                return True

            with ThreadPoolExecutor(max_workers=1) as caller:
                fifth = caller.submit(worker.tick, frame, 5, on_wait)
                try:
                    self.assertTrue(waiting.wait(1))
                    self.assertFalse(fifth.done())
                    self.assertEqual(worker.accepted, 6)
                finally:
                    worker.brain_executor.complete_next()
                result = fifth.result(timeout=2)
            self.assertEqual(result.source_frame, 5)
            self.assertEqual(result.recommendation, 'recommendation')
            self.assertEqual(worker.latest_brain.source_frame, 0)
            self.assertEqual(worker.brain_applied_frame, 5)
            self.assertEqual(worker.brain_waits, 1)
            self.assertEqual(brain.update.call_count, 1)

    def test_result_ready_early_is_applied_without_waiting_five_frames(self):
        worker, brain = self.make_worker()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with patch('main.time.perf_counter', return_value=0):
            worker.tick(frame, 0)
            worker.brain_executor.complete_next()
            result = worker.tick(frame, 1)
        self.assertEqual(result.recommendation, 'recommendation')
        self.assertEqual(worker.brain_applied_frame, 1)
        self.assertEqual(worker.brain_waits, 0)

    def test_user_can_stop_while_waiting_at_the_barrier(self):
        worker, brain = self.make_worker()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with patch('main.time.perf_counter', return_value=0):
            worker.tick(frame, 0)
            on_wait = Mock(return_value=False)
            worker.tick(frame, 5, on_wait=on_wait)
        self.assertTrue(worker.stopped)
        self.assertFalse(worker.brain_future.done())
        on_wait.assert_called_once()

    def test_changed_detection_clears_highlight_before_next_brain_check(self):
        initial = chess.Board()
        changed = initial.copy()
        changed.push_uci('e2e4')
        worker, brain = self.make_worker()
        worker.detector.detect.side_effect = [(geometry(), observation(initial)), (geometry(), observation(changed))]
        worker.latest_brain = main.FrameResult(0, 0, geometry(), observation(initial), tuple(sorted(main.StateTracker.placement(initial).items())), 'confirmed', 'old-move')
        with patch('main.time.perf_counter') as clock:
            clock.return_value = 0
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            self.assertEqual(worker.tick(frame, 0).recommendation, 'old-move')
            clock.return_value = 1 / 30
            self.assertIsNone(worker.tick(frame, 1).recommendation)
        self.assertEqual(worker.brain_submitted, 1)
        brain.update.assert_not_called()


if __name__ == '__main__':
    unittest.main()
