import hashlib
from pathlib import Path
import tempfile
import time
import urllib.request
import warnings

import cv2
import numpy as np
import onnxruntime as ort
from scipy.spatial import Delaunay, QhullError
from scipy.spatial.distance import cdist


MODEL_BASE = 'https://raw.githubusercontent.com/ghassenSW/Chessboard-Recognition-from-Images/639dbf19c68afbcd94670d717508e53e3ec8a687/models/'
MODELS = {
    'board': ('480L_leyolo_xcorners.onnx', 'ca02560b18d8321b485e97cbd7137eccde2f20822073cf8974a417f493540a5a'),
    'pieces': ('480M_leyolo_pieces.onnx', 'ec3397bbe535781c093d75e9643ebdda0f39216665d6d985af845cbd1a919cb6'),
}


def load_session(kind, model_dir=None, device='auto'):
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('device must be auto, cpu or cuda')
    directory = Path(model_dir) if model_dir else Path.home() / '.cache' / 'specula' / 'models'
    directory.mkdir(parents=True, exist_ok=True)
    name, digest = MODELS[kind]
    path = directory / name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        with urllib.request.urlopen(MODEL_BASE + name, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Model checksum mismatch: {name}')
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temporary:
            temporary.write(data)
            temporary_path = Path(temporary.name)
        try:
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    session = create_session(path, device)
    print(f'{kind} ONNX providers: {session.get_providers()}', flush=True)
    return session


def create_session(path, device='auto'):
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('device must be auto, cpu or cuda')
    available = ort.get_available_providers()
    if device == 'cuda' and 'CUDAExecutionProvider' not in available:
        raise RuntimeError('CUDA provider unavailable; install onnxruntime-gpu and its CUDA dependencies')
    if device == 'cpu' or 'CUDAExecutionProvider' not in available:
        return ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    try:
        session = ort.InferenceSession(str(path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    except Exception as error:
        if device == 'cuda':
            raise RuntimeError('CUDA session initialization failed') from error
        warnings.warn(f'CUDA initialization failed; using CPU: {error}', RuntimeWarning, stacklevel=2)
        return ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    if 'CUDAExecutionProvider' not in session.get_providers():
        if device == 'cuda':
            raise RuntimeError('CUDA requested but ONNX Runtime initialized without CUDA; check CUDA/cuDNN dependencies')
        warnings.warn('CUDA unavailable for this session; using CPU', RuntimeWarning, stacklevel=2)
    return session


class PlayerDetector:
    def __init__(self, stable_frames=3, confidence=0.5):
        self.stable_frames = stable_frames
        self.confidence = confidence
        self.player = None
        self._candidate = None
        self._count = 0

    def update(self, pieces, board):
        if self.player is not None:
            return self.player
        geometry = board.get('board')
        candidate = None
        if geometry is not None and not pieces.get('conflicts'):
            groups = {'white': [], 'black': []}
            for detection in pieces.get('detections', []):
                if detection.get('square') is None or detection.get('score', 0) < self.confidence:
                    continue
                anchor = detection.get('anchor')
                if anchor is None or not np.isfinite(anchor).all():
                    continue
                color = 'white' if detection['piece'].isupper() else 'black'
                groups[color].append(float(anchor[1]))
            if min(map(len, groups.values())) >= 3:
                white, black = (float(np.median(groups[color])) for color in ('white', 'black'))
                height = float(np.ptp(geometry[1][..., 1]))
                if height > 0 and abs(white - black) >= 0.15 * height:
                    near = 'white' if white > black else 'black'
                    closest = sorted(((y, color) for color, ys in groups.items() for y in ys), reverse=True)[:4]
                    if sum(color == near for _, color in closest) >= 3:
                        candidate = near
        self._count = self._count + 1 if candidate is not None and candidate == self._candidate else int(candidate is not None)
        self._candidate = candidate
        if self._count >= self.stable_frames:
            self.player = candidate
        return self.player


def flip_piece_squares(result):
    def flip(square):
        return f"{'hgfedcba'[ord(square[0]) - ord('a')]}{9 - int(square[1])}" if square else None

    return dict(result,
                detections=[dict(d, square=flip(d['square'])) for d in result['detections']],
                squares={flip(square): dict(d, square=flip(square)) for square, d in result['squares'].items()},
                conflicts=sorted(flip(square) for square in result['conflicts']))


class Detector:
    def __init__(self, model_dir=None, device='auto', confidence=0.3, refine=True, white_side='auto'):
        if white_side not in ('auto', 'bottom', 'left', 'top', 'right'):
            raise ValueError('white_side must be auto, bottom, left, top or right')
        self.board = BoardDetector(load_session('board', model_dir, device))
        self.pieces = PieceDetector(load_session('pieces', model_dir, device), confidence=confidence)
        self.refine = refine
        self.white_side = white_side
        self.player_detector = PlayerDetector(confidence=max(0.5, confidence))
        self._auto_white_side = None

    def detect(self, frame):
        raw_board = self.board.detect(frame, refine=self.refine)
        side = self.white_side if self.white_side != 'auto' else self._auto_white_side or 'bottom'
        board = orient_board(raw_board, side)
        pieces = self.pieces.detect(frame, board)
        player = self.player_detector.update(pieces, board)
        if self.white_side == 'auto' and self._auto_white_side is None and player is not None:
            self._auto_white_side = 'bottom' if player == 'white' else 'top'
            if self._auto_white_side != side:
                board = orient_board(raw_board, self._auto_white_side)
                pieces = flip_piece_squares(pieces)
        ready = self.white_side != 'auto' or self._auto_white_side is not None
        if not ready:
            board['white_side'] = 'unknown'
        pieces.update(near_player=player, orientation_ready=ready)
        return board, pieces


def orient_board(result, white_side='bottom'):
    turns = ('bottom', 'left', 'top', 'right').index(white_side)
    transforms = (
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 8], [0, 0, 1]],
        [[-1, 0, 8], [0, -1, 8], [0, 0, 1]],
        [[0, -1, 8], [1, 0, 0], [0, 0, 1]],
    )
    result = dict(result, white_side=white_side)
    for key in ('original', 'board'):
        geometry = result.get(key)
        if geometry is not None and turns:
            matrix, grid, _ = geometry
            grid = np.ascontiguousarray(np.rot90(grid, turns))
            result[key] = (np.float64(transforms[turns]) @ matrix, grid, BoardDetector._squares(grid))
    result['squares'] = dict(zip(
        (f'{file}{rank}' for rank in range(8, 0, -1) for file in 'abcdefgh'),
        result['board'][2] if result.get('board') is not None else (),
    ))
    return result


class BoardDetector:

    def __init__(self, session):
        self.session = session
        spec = session.get_inputs()[0]
        self.input_name = spec.name
        self.dtype = np.float16 if spec.type == 'tensor(float16)' else np.float32
        self.lattice = np.indices((7, 7)).reshape(2, -1).T[:, ::-1].astype(np.float32)
        self.inner = self.lattice + 1
        self.shifts = np.indices((8, 8)).reshape(2, -1).T.astype(np.float32) - 6
        candidates = (self.lattice[None] + self.shifts[:, None]).reshape(-1, 2)
        (self.fit_grid, self.fit_lookup) = np.unique(candidates, axis=0, return_inverse=True)
        self.board_grid = np.indices((9, 9)).reshape(2, -1).T[:, ::-1].astype(np.float32)
        self.homogeneous_grid = np.c_[self.board_grid, np.ones(81)]
        self.unit_quad = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        self.outer = self.unit_quad * 8
        self.square_names = tuple(f'{file}{rank}' for rank in range(8, 0, -1) for file in 'abcdefgh')

    def detect(self, frame, refine=True):
        started = time.perf_counter()
        (height, width) = frame.shape[:2]
        scale = min(480 / width, 288 / height)
        (rw, rh) = (max(1, round(width * scale)), max(1, round(height * scale)))
        (left, top) = ((480 - rw + 1) // 2, (288 - rh + 1) // 2)
        image = cv2.copyMakeBorder(cv2.resize(frame, (rw, rh)), top, 288 - rh - top, left, 480 - rw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=self.dtype)
        tensor /= self.dtype(255)
        predictions = self.session.run(None, {self.input_name: tensor})[0][0].T.astype(np.float32, copy=False)
        predictions = predictions[(predictions[:, 4] > 0.1) & np.isfinite(predictions).all(axis=1) & (predictions[:, 2:4] > 0).all(axis=1)]
        original = None
        corner_detections = []
        if len(predictions):
            boxes = np.column_stack([predictions[:, :2] - predictions[:, 2:4] / 2, predictions[:, 2:4]])
            keep = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), predictions[:, 4].tolist(), 0.1, 0.3)).reshape(-1).astype(int)
            points = (predictions[keep, :2] - [left, top]) * [width / rw, height / rh]
            valid = ((points >= 0) & (points < [width, height])).all(axis=1)
            corner_detections = [dict(point=point.astype(np.float32), score=float(score))
                                 for point, score in zip(points[valid], predictions[keep, 4][valid])]
            original = self._fit(points[valid].astype(np.float32))
        detected = time.perf_counter()
        try:
            (board, info) = self.refine(frame, original) if refine else (original, dict(status='model only', matches=0, inliers=0))
        except (cv2.error, np.linalg.LinAlgError) as error:
            (board, info) = (original, dict(status='model retained', matches=0, inliers=0, error=str(error)))
        info.update(model_ms=1000 * (detected - started), refine_ms=1000 * (time.perf_counter() - detected))
        squares = dict(zip(self.square_names, board[2])) if board is not None else {}
        return dict(original=original, board=board, squares=squares, white_side='bottom',
                    corner_detections=corner_detections, **info)

    @staticmethod
    def _squares(grid):
        return np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=2).reshape(64, 4, 2)

    @staticmethod
    def _project(points, matrix):
        return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix).reshape(-1, 2)

    def _fit(self, points):
        if len(points) < 12:
            return None
        try:
            mesh = Delaunay(points)
        except QhullError:
            return None
        (best, seen) = (None, set())
        for (triangle, neighbors) in zip(mesh.simplices, mesh.neighbors):
            for neighbor in neighbors:
                if neighbor < 0:
                    continue
                ids = tuple(sorted(set(triangle) | set(mesh.simplices[neighbor])))
                if len(ids) != 4 or ids in seen:
                    continue
                seen.add(ids)
                quad = cv2.convexHull(points[list(ids)]).reshape(-1, 2)
                if len(quad) != 4 or cv2.contourArea(quad) < 4:
                    continue
                center = quad.mean(axis=0)
                quad = quad[np.argsort(np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0]))]
                matrix = cv2.getPerspectiveTransform(quad, self.unit_quad)
                warped = self._project(points, matrix)
                if not np.isfinite(warped).all():
                    continue
                costs = cdist(self.fit_grid, warped).min(axis=1)[self.fit_lookup].reshape(-1, 49).mean(axis=1)
                index = costs.argmin()
                if best is None or costs[index] < best[0]:
                    best = (costs[index], matrix, self.shifts[index])
        if best is None or best[0] > 0.6:
            return None
        (_, matrix, shift) = best
        warped = self._project(points, matrix) - shift + 1
        target = np.rint(warped)
        valid = (np.linalg.norm(warped - target, axis=1) < 0.25) & ((target >= 1) & (target <= 7)).all(axis=1)
        (source, target) = (points[valid], target[valid])
        (_, unique) = np.unique(target, axis=0, return_index=True)
        if len(unique) < 12:
            return None
        (matrix, inliers) = cv2.findHomography(source[unique], target[unique], cv2.RANSAC, 0.15)
        if matrix is None or inliers.sum() < 12 or np.ptp(target[unique][inliers.ravel().astype(bool)], axis=0).min() < 4:
            return None
        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
            return None
        grid = self._project(self.board_grid, np.linalg.inv(matrix)).reshape(9, 9, 2)
        if not np.isfinite(grid).all() or np.abs(grid).max() > 1000000.0:
            return None
        corners = grid[[0, 0, 8, 8], [0, 8, 8, 0]]
        order = np.argsort(corners[:, 1])
        top, bottom = order[:2], order[2:]
        order = np.r_[top[np.argsort(corners[top, 0])], bottom[np.argsort(corners[bottom, 0])[::-1]]]
        matrix = cv2.getPerspectiveTransform(self.outer[order], self.outer) @ matrix
        grid = self._project(self.board_grid, np.linalg.inv(matrix)).reshape(9, 9, 2)
        squares = self._squares(grid)
        return (matrix, grid, squares)

    def refine(self, frame, board):
        info = dict(status='model not found', matches=0, inliers=0)
        if board is None:
            return (None, info)
        info['status'] = 'model retained'
        (_, grid, _) = board
        (height, width) = frame.shape[:2]
        scale = min(1.0, 1000 / max(height, width))
        gray = cv2.cvtColor(cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale)))), cv2.COLOR_BGR2GRAY)
        factor = np.float32([gray.shape[1] / width, gray.shape[0] / height])
        predicted = (grid[1:8, 1:8] * factor).reshape(-1, 2)
        step_x = np.linalg.norm((grid[1:8, 2:9] - grid[1:8, :7]) * factor, axis=2) / 2
        step_y = np.linalg.norm((grid[2:9, 1:8] - grid[:7, 1:8]) * factor, axis=2) / 2
        spacing = np.minimum(step_x, step_y).ravel()
        (candidates, ids, radii) = ([], [], [])
        for (index, (point, step)) in enumerate(zip(predicted, spacing)):
            radius = int(np.clip(step * 0.18, 3, 14))
            (x, y) = np.rint(point).astype(int)
            if x - radius < 4 or y - radius < 4 or x + radius >= gray.shape[1] - 4 or (y + radius >= gray.shape[0] - 4):
                continue
            patch = gray[y - radius:y + radius + 1, x - radius:x + radius + 1]
            corners = cv2.goodFeaturesToTrack(patch, 4, 0.08, 3, blockSize=3)
            if corners is not None:
                corners = corners.reshape(-1, 2) + [x - radius, y - radius]
                candidates.append(corners[np.linalg.norm(corners - point, axis=1).argmin()])
                ids.append(index)
                radii.append(radius)
        if len(ids) < 12:
            return (board, info)
        corners = np.float32(candidates).reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.02))
        (corners, ids) = (corners[:, 0], np.asarray(ids))
        keep = np.isfinite(corners).all(axis=1)
        keep &= np.linalg.norm(corners - predicted[ids], axis=1) <= np.minimum(radii, spacing[ids] * 0.2)
        (ids, corners) = (ids[keep], corners[keep])
        info['matches'] = len(ids)
        if len(ids) < 12:
            return (board, info)
        (canonical, target) = (self.lattice[ids] + 1, corners / factor)
        tolerance = max(1.5, float(np.median(spacing)) * 0.045) / factor.min()
        (fitted, mask) = cv2.findHomography(canonical, target, cv2.RANSAC, float(tolerance), maxIters=600, confidence=0.995)
        if fitted is None or mask is None:
            return (board, info)
        keep = mask.ravel().astype(bool)
        info['inliers'] = int(keep.sum())
        if keep.sum() < 12 or keep.mean() < 0.65 or np.ptp(canonical[keep], axis=0).min() < 4:
            return (board, info)
        if len(np.unique((canonical[keep] >= 4).astype(int), axis=0)) < 3:
            return (board, info)
        before = np.median(np.linalg.norm(grid[1:8, 1:8].reshape(-1, 2)[ids][keep] - target[keep], axis=1))
        after = np.median(np.linalg.norm(self._project(canonical[keep], fitted) - target[keep], axis=1))
        if after >= before * 0.9:
            return (board, info)
        denominator = self.homogeneous_grid @ fitted[2]
        if np.min(np.abs(denominator)) < 1e-07 or np.any(denominator * denominator[0] <= 0):
            return (board, info)
        refined = self._project(self.board_grid, fitted).reshape(9, 9, 2)
        if not np.isfinite(refined).all() or np.max(np.linalg.norm((refined - grid) * factor, axis=2)) > 0.25 * np.median(spacing):
            return (board, info)
        outline = np.float32([refined[0, 0], refined[0, 8], refined[8, 8], refined[8, 0]])
        if not cv2.isContourConvex(outline):
            return (board, info)
        squares = self._squares(refined)
        info.update(status='local refinement accepted', correction_px=float(np.median(np.linalg.norm(refined - grid, axis=2))))
        return ((np.linalg.inv(fitted), refined, squares), info)


class PieceDetector:
    symbols = 'bknpqrBKNPQR'
    names = ('bishop', 'king', 'knight', 'pawn', 'queen', 'rook')

    def __init__(self, session, confidence=0.3, iou=0.45, base_ratio=0.9):
        self.session = session
        spec = session.get_inputs()[0]
        self.input_name = spec.name
        self.width, self.height = spec.shape[3], spec.shape[2]
        self.dtype = np.float16 if spec.type == 'tensor(float16)' else np.float32
        self.confidence, self.iou, self.base_ratio = confidence, iou, base_ratio
        if not (0 <= confidence <= 1 and 0 <= iou <= 1 and 0 <= base_ratio <= 1):
            raise ValueError('confidence, iou and base_ratio must be between 0 and 1')

    def detect(self, frame, board=None):
        started = time.perf_counter()
        height, width = frame.shape[:2]
        geometry = board.get('board') if board is not None else None
        x0, y0, x1, y1 = 0, 0, width, height
        if geometry is not None:
            points = geometry[1].reshape(-1, 2)
            low, high = points.min(axis=0), points.max(axis=0)
            bw, bh = high - low
            x0, y0 = np.maximum(0, np.floor(low - [0.1*bw, max(0.25*bw, 0.15*bh)])).astype(int)
            x1, y1 = np.minimum([width, height], np.ceil(high + [0.1*bw, 0.1*bh])).astype(int)
            if x1 <= x0 or y1 <= y0:
                x0, y0, x1, y1 = 0, 0, width, height
        crop = frame[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        scale = min(self.width / cw, self.height / ch)
        rw, rh = max(1, round(cw*scale)), max(1, round(ch*scale))
        left, top = (self.width-rw+1)//2, (self.height-rh+1)//2
        image = cv2.copyMakeBorder(cv2.resize(crop, (rw, rh)), top, self.height-rh-top, left, self.width-rw-left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=self.dtype)
        tensor /= self.dtype(255)
        predictions = self.session.run(None, {self.input_name: tensor})[0][0].T.astype(np.float32, copy=False)
        valid = np.isfinite(predictions).all(axis=1) & (predictions[:, 2:4] > 0).all(axis=1)
        predictions = predictions[valid]
        detections, occupied, conflicts = [], {}, set()
        if len(predictions):
            classes = predictions[:, 4:].argmax(axis=1)
            scores = predictions[np.arange(len(predictions)), classes+4]
            valid = scores > self.confidence
            predictions, classes, scores = predictions[valid], classes[valid], scores[valid]
            if len(predictions):
                boxes = np.column_stack([predictions[:, :2]-predictions[:, 2:4]/2, predictions[:, 2:4]])
                keep = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.confidence, self.iou)).reshape(-1).astype(int)
                boxes = boxes[keep]
                boxes[:, 2:4] += boxes[:, :2]
                boxes = (boxes-[left, top, left, top]) * [cw/rw, ch/rh, cw/rw, ch/rh] + [x0, y0, x0, y0]
                anchors = np.column_stack([(boxes[:, 0]+boxes[:, 2])/2, boxes[:, 1]+self.base_ratio*(boxes[:, 3]-boxes[:, 1])]).astype(np.float32)
                coordinates = None
                if geometry is not None and geometry[0] is not None and len(anchors):
                    coordinates = cv2.perspectiveTransform(anchors.reshape(-1, 1, 2), geometry[0]).reshape(-1, 2)
                for index, (box, anchor, cls, score) in enumerate(zip(boxes, anchors, classes[keep], scores[keep])):
                    square = None
                    if coordinates is not None:
                        point = coordinates[index]
                        if np.isfinite(point).all() and ((point >= 0) & (point < 8)).all():
                            col, row = np.floor(point).astype(int)
                            square = f"{'abcdefgh'[col]}{8-row}"
                    symbol = self.symbols[int(cls)]
                    detection = dict(piece=symbol, name=('white-' if symbol.isupper() else 'black-')+self.names[int(cls)%6], score=float(score), bbox=box.astype(np.float32), anchor=anchor, square=square)
                    detections.append(detection)
                    if square is not None:
                        if square in occupied:
                            conflicts.add(square)
                        if square not in occupied or score > occupied[square]['score']:
                            occupied[square] = detection
        return dict(detections=detections, squares=occupied, conflicts=sorted(conflicts), board_found=geometry is not None, milliseconds=1000*(time.perf_counter()-started))
