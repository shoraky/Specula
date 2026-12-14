import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import time

import chess
import cv2

from brain import ChessBrain, Recommendation, StateTracker, TrackingState
from detector import Detector
from visualizer import ChessOverlay


class VideoWindow:
    def __init__(self, size=(1280, 800), fullscreen=False):
        self.name = 'Specula'
        self.size = tuple(size)
        self.fullscreen = fullscreen
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self.name, *self.size)
        if fullscreen:
            cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def poll(self, delay=1):
        key = cv2.waitKey(delay) & 0xFF
        if key in (ord('q'), 27):
            return False
        if key in (ord('f'), ord('F')):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            if not self.fullscreen:
                cv2.resizeWindow(self.name, *self.size)
        return cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) >= 1

    def show(self, frame, duration):
        cv2.imshow(self.name, frame)
        until = time.perf_counter() + duration
        while True:
            remaining = until - time.perf_counter()
            if not self.poll(max(1, min(20, math.ceil(1000 * max(0, remaining))))):
                return False
            if time.perf_counter() >= until:
                return True


@dataclass(frozen=True)
class FrameResult:
    source_frame: int
    sampled_at: float
    board: dict
    pieces: dict
    position: tuple | None = None
    state: TrackingState | None = None
    recommendation: Recommendation | None = None


class ProcessingWorker:
    def __init__(self, detector, brain, fps, brain_fps=2, max_result_age=5, min_confidence=0.5):
        if not math.isfinite(brain_fps) or brain_fps <= 0:
            raise ValueError('brain_fps must be positive and finite')
        if isinstance(max_result_age, bool) or not isinstance(max_result_age, int) or max_result_age < 1:
            raise ValueError('max_result_age must be a positive integer')
        self.detector, self.brain = detector, brain
        self.validator = StateTracker(min_confidence=min_confidence)
        self.interval = 1 / brain_fps
        self.max_result_age = max_result_age
        self.next_brain = None
        self.brain_future = None
        self.pending_source = None
        self.latest_brain = None
        self.applied_frame = self.brain_applied_frame = None
        self.submitted = self.accepted = 0
        self.brain_submitted = self.brain_skipped = self.brain_waits = 0
        self.stopped = False
        self.brain_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='state')

    def _think(self, result):
        state, recommendation = self.brain.update(result.pieces)
        if isinstance(state, TrackingState):
            if state.synced:
                verdict = 'valid'
                reason = 'unchanged' if state.status == 'synced' else state.status.replace('_', ' ')
            elif state.status == 'stabilizing' or state.status.startswith('waiting_for_'):
                verdict = 'pending'
                reason = state.status.replace('_', ' ')
            else:
                verdict = 'invalid'
                reason = {
                    'unreliable_detection': 'unreliable detection (possible occlusion)',
                    'no_legal_match': 'no legal match (possible occlusion or missed move)',
                    'invalid_detected_position': 'invalid board position',
                    'ambiguous_move': 'ambiguous move',
                }.get(state.status, state.status.replace('_', ' '))
            print(f'State: {verdict} | {reason}', flush=True)
        if recommendation is None:
            state, recommendation = self.brain.wait(timeout=None, time_limit=0)
        return replace(result, state=state, recommendation=recommendation)

    def _collect(self, index, on_wait=None):
        if self.brain_future is None:
            return
        if not self.brain_future.done():
            if index - self.pending_source < self.max_result_age:
                return
            self.brain_waits += 1
            print(f'Waiting for brain | frame: {index}', flush=True)
            while not self.brain_future.done():
                if on_wait is not None and not on_wait():
                    self.stopped = True
                    return
                try:
                    self.brain_future.result(timeout=0.01)
                except TimeoutError:
                    pass
        self.latest_brain = self.brain_future.result()
        self.brain_future = None
        self.pending_source = None
        self.brain_applied_frame = index

    def tick(self, frame, index, on_wait=None):
        sampled_at = time.perf_counter()
        board, pieces = self.detector.detect(frame)
        self.submitted += 1
        self.accepted += 1
        self.applied_frame = index
        observed = self.validator._observation(pieces)
        position = tuple(sorted(observed.items())) if observed is not None else None
        result = FrameResult(index, sampled_at, board, pieces, position)
        self._collect(index, on_wait)
        if self.stopped:
            return result
        now = time.perf_counter()
        if self.next_brain is None:
            self.next_brain = now
        if now >= self.next_brain:
            self.next_brain += (math.floor((now - self.next_brain) / self.interval) + 1) * self.interval
            if self.brain_future is None:
                self.brain_future = self.brain_executor.submit(self._think, result)
                self.pending_source = index
                self.brain_submitted += 1
            else:
                self.brain_skipped += 1
        state = self.latest_brain.state if self.latest_brain else None
        recommendation = None
        if (self.latest_brain is not None and position is not None
                and position == self.latest_brain.position):
            recommendation = self.latest_brain.recommendation
        return replace(result, state=state, recommendation=recommendation)

    def close(self):
        self.brain_executor.shutdown(wait=True, cancel_futures=True)


def run(source, stockfish=None, think_time=0.05, player='default', stable_frames=3,
        confidence=0.3, tracking_confidence=0.5, fen=None, model_dir=None,
        device='auto', refine=True, max_width=1200, display=True, output=None,
        log=None, max_frames=None, threads=1, hash_mb=64, white_side='auto',
        brain_fps=2, max_result_age=5, start_mode='detected', show_confidence=False,
        frame_delay=0.0, window_size=(1280, 800), fullscreen=False):
    if not math.isfinite(frame_delay) or frame_delay < 0:
        raise ValueError('frame_delay must be finite and nonnegative')
    if len(window_size) != 2 or any(not isinstance(value, int) or value < 64 for value in window_size):
        raise ValueError('window_size must contain width and height of at least 64 pixels')
    if start_mode not in ('detected', 'standard'):
        raise ValueError('start_mode must be detected or standard')
    start_from_detection = start_mode == 'detected' and fen is None
    if not math.isfinite(brain_fps) or brain_fps <= 0:
        raise ValueError('brain_fps must be positive and finite')
    if isinstance(max_result_age, bool) or not isinstance(max_result_age, int) or max_result_age < 1:
        raise ValueError('max_result_age must be a positive integer')
    if max_frames is not None and max_frames < 1:
        raise ValueError('max_frames must be positive')
    if max_width < 64:
        raise ValueError('max_width must be at least 64')
    if not display and output is None and log is None:
        raise ValueError('Headless mode requires --output or --log')
    if isinstance(source, str) and source.isdecimal():
        source = int(source)
    if isinstance(source, str):
        source = str(Path(source).expanduser())
        for destination in (output, log):
            if destination and Path(source).resolve() == Path(destination).expanduser().resolve():
                raise ValueError('Output and log must not overwrite the source video')
    if output and log and Path(output).expanduser().resolve() == Path(log).expanduser().resolve():
        raise ValueError('Output video and log must use different paths')
    with ExitStack() as resources:
        capture = cv2.VideoCapture(source)
        resources.callback(capture.release)
        if not capture.isOpened():
            raise FileNotFoundError(f'Cannot open video source: {source}')
        if isinstance(source, int):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if 0 < fps < 1000 else 30.0
        print(f'Video: {fps:.1f} FPS | brain: {brain_fps:g} Hz | max lag: {max_result_age} frames', flush=True)
        brain = resources.enter_context(ChessBrain(
            stockfish=stockfish, think_time=think_time, player=player, stable_frames=stable_frames,
            min_confidence=tracking_confidence, fen=fen if fen is not None else chess.STARTING_FEN,
            threads=threads, hash_mb=hash_mb, start_from_detection=start_from_detection,
        ))
        initial_turn = 'white' if brain.tracker.board.turn else 'black'
        suffix = ' (assumed)' if start_from_detection else ''
        print(f'Turn: {initial_turn}{suffix}', flush=True)
        detector = Detector(model_dir, device, confidence, refine, white_side)
        visualizer = ChessOverlay(max_width=max_width, show_confidence=show_confidence)
        log_file = None
        if log:
            log_path = Path(log).expanduser()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = resources.enter_context(log_path.open('w', encoding='utf-8'))
        window = None
        if display:
            resources.callback(cv2.destroyAllWindows)
            window = VideoWindow(window_size, fullscreen)
        writer = None
        index = 0
        last_logged_advice = None
        last_state = None
        last_logged_revision = None
        player_logged = player != 'default'
        worker = ProcessingWorker(detector, brain, fps, brain_fps, max_result_age, tracking_confidence)
        resources.callback(worker.close)
        playback_started = time.perf_counter()
        while max_frames is None or index < max_frames:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            result = worker.tick(frame, index, on_wait=window.poll if window else None)
            if worker.stopped:
                break
            if not player_logged and brain.player in ('white', 'black'):
                print(f'Player: {brain.player} (auto)', flush=True)
                player_logged = True
            state = result.state if result else None
            recommendation = result.recommendation if result else None
            board = result.board if result else None
            pieces = result.pieces if result else {}
            view = visualizer.render(frame, pieces, board, move=recommendation.highlight if recommendation else None)
            if output and writer is None:
                output_path = Path(output).expanduser()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (view.shape[1], view.shape[0]))
                resources.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError(f'Cannot write output video: {output}')
            if writer is not None:
                writer.write(view)
            if state is not None and state.ready and state.revision != last_logged_revision:
                if state.last_move is not None:
                    suffix = ' (corrected)' if state.status == 'turn_corrected' else ''
                    print(f'{state.last_mover.capitalize()}: {state.last_move} | turn: {state.turn}{suffix}', flush=True)
                last_logged_revision = state.revision
            if recommendation is not None:
                advice = (recommendation.fen, recommendation.uci)
                if advice != last_logged_advice:
                    print(f'Best: {recommendation.uci}', flush=True)
                    last_logged_advice = advice
            if log_file:
                log_file.write(json.dumps(dict(
                    frame=index, source_frame=result.source_frame if result else None,
                    elapsed_seconds=time.perf_counter() - playback_started,
                    applied_frame=worker.applied_frame, state=asdict(state) if state else None,
                    recommendation=asdict(recommendation) if recommendation else None,
                    submitted=worker.submitted, accepted=worker.accepted,
                    brain_source_frame=worker.latest_brain.source_frame if worker.latest_brain else None,
                    brain_applied_frame=worker.brain_applied_frame, brain_submitted=worker.brain_submitted,
                    brain_skipped=worker.brain_skipped, brain_waits=worker.brain_waits,
                    player=brain.player, white_side=board.get('white_side') if board else None,
                )) + '\n')
            last_state = state
            index += 1
            if display:
                duration = max(frame_delay, 1 / fps - (time.perf_counter() - frame_started), 0)
                if not window.show(view, duration):
                    break
            else:
                delay = 1 / fps - (time.perf_counter() - frame_started)
                if delay > 0:
                    time.sleep(delay)
        if not index:
            raise ValueError('Source contains no readable frames')
        print(f'Done: {index} frames', flush=True)
        if last_state is not None and not last_state.ready:
            if start_from_detection:
                print('No stable valid detected position was confirmed. Check detection confidence, board orientation and visibility of both kings.', flush=True)
            else:
                print('Initial position not confirmed. Start from the standard arrangement, or supply the correct full --fen for the video starting position.', flush=True)
        return last_state


def parse_args():
    parser = argparse.ArgumentParser(description='Specula: detect the near-side player and board orientation, assume white to move, then infer the actual turn from the first observed move.')
    parser.add_argument('source', help='Video path or camera index, e.g. 0')
    parser.add_argument('--stockfish', help='Stockfish executable path; defaults to STOCKFISH_PATH or PATH')
    parser.add_argument('--think-time', type=float, default=0.05, help='Stockfish search budget in seconds (default: 0.05)')
    parser.add_argument('--player', choices=['white', 'black', 'both', 'default'], default='default', help='default selects the color nearest the bottom of the image')
    parser.add_argument('--white-side', choices=['auto', 'bottom', 'left', 'top', 'right'], default='auto', help='auto infers whether white is at the top or bottom; use an explicit side for other views')
    parser.add_argument('--stable-frames', type=int, default=3, help='Consecutive brain observations required to confirm a position (default: 3)')
    parser.add_argument('--confidence', type=float, default=0.3, help='Piece detection threshold')
    parser.add_argument('--tracking-confidence', type=float, default=0.5)
    parser.add_argument('--start-mode', choices=['detected', 'standard'], default='detected', help='Initialize from detected pieces or require the standard starting arrangement (default: detected)')
    parser.add_argument('--fen', help='Require this exact full initial FEN; overrides detected initialization')
    parser.add_argument('--model-dir', help='Model cache directory; defaults to ~/.cache/specula/models')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--no-refine', dest='refine', action='store_false')
    parser.add_argument('--max-width', type=int, default=1200)
    parser.add_argument('--show-conf', dest='show_confidence', action='store_true', help='Show piece and detected-intersection confidence labels for debugging')
    parser.add_argument('--no-conf', dest='show_confidence', action='store_false', default=False, help='Hide confidence labels (default)')
    parser.add_argument('--frame-delay', type=float, default=0.0, help='Extra seconds to hold each displayed frame (default: 0)')
    parser.add_argument('--window-size', nargs=2, type=int, default=(1280, 800), metavar=('WIDTH', 'HEIGHT'), help='Initial resizable window dimensions (default: 1280 800)')
    parser.add_argument('--fullscreen', action='store_true', help='Start fullscreen; F toggles fullscreen, Q/Escape stops playback')
    parser.add_argument('--headless', dest='display', action='store_false')
    parser.add_argument('--output', help='Save annotated video, e.g. output.mp4')
    parser.add_argument('--log', help='Save per-frame state and recommendations as JSONL')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--hash-mb', type=int, default=64)
    parser.add_argument('--brain-fps', '--processing-fps', dest='brain_fps', type=float, default=2, help='Brain state checks per second; every frame is detected synchronously (default: 2)')
    parser.add_argument('--max-result-age', type=int, default=5, help='Wait for a pending brain result before displaying this many frames after its source (default: 5)')
    return parser.parse_args()


if __name__ == '__main__':
    try:
        run(**vars(parse_args()))
    except (OSError, ValueError, RuntimeError, chess.engine.EngineError, cv2.error) as error:
        raise SystemExit(str(error)) from error
