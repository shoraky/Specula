# Specula

Physical chessboard detection, legal move tracking, and Stockfish recommendations.

- `detector.py`: board geometry and piece detection using the existing ONNX models.
- `visualizer.py`: teal piece tags, subtle green grid, and emerald green move highlights at 52% opacity.
- `brain.py`: stable observations, legal move matching with python-chess, and background Stockfish searches.
- `main.py`: video/camera display, synchronous detection on every frame and background brain checks, optional video output and JSONL logs.

## Run

```powershell
python -m pip install -r requirements.txt
python main.py chess.mp4 --stockfish "C:\Tools\stockfish\stockfish.exe"
python main.py chess.mp4 --player default --brain-fps 2 --max-result-age 5
python main.py chess.mp4 --start-mode standard
python main.py chess.mp4 --fen "FULL FEN"
python main.py 0 --stockfish "C:\Tools\stockfish\stockfish.exe" --player black --think-time 0.1
python main.py chess.mp4 --stockfish "C:\Tools\stockfish\stockfish.exe" --headless --output annotated.mp4 --log game.jsonl
```

Download the Stockfish executable separately from https://stockfishchess.org/download/. Alternatively, set `STOCKFISH_PATH` or put `stockfish` on `PATH`. Stockfish runs locally on the CPU; its executable is separate from the Python dependencies.

An existing `~/.cache/specula/stockfish/stockfish-windows-x86-64-universal.exe` (Windows) or `~/.cache/specula/stockfish/stockfish` (other systems) is also detected automatically. An explicit path always takes precedence.

The application runs locally with an OpenCV display window. The ONNX models download on first use into `~/.cache/specula/models`, with SHA-256 verification. `--model-dir` overrides that location. Requirements pin `onnxruntime-gpu==1.27.0`. The Python import remains `import onnxruntime`.

Default `--device auto` prefers CUDA when its provider can initialize, and otherwise uses CPU. Each model prints its actual session providers at startup. CUDA initialization failures in auto mode produce a warning and fall back to CPU. `--device cpu` forces CPU; `--device cuda` requires CUDA and fails explicitly if it cannot initialize. CUDA execution requires compatible NVIDIA drivers and CUDA/cuDNN libraries.

If the CPU package `onnxruntime` is already installed, uninstall it before installing the requirements to avoid overlapping packages. Restart the Python process after replacing an imported runtime:

```bash
python -m pip uninstall -y onnxruntime onnxruntime-gpu
python -m pip install -r requirements.txt
```

GPU execution has not been verified on local CUDA hardware; provider selection and fallback are covered by tests.

## Display controls

The default overlay shows teal piece tags, a subtle green grid, and emerald green move highlights at 52% opacity. Confidence labels are hidden and there is no extra frame delay.

The window is resizable, keeps the image aspect ratio, and starts at 1280 x 800. Press F to toggle fullscreen, or Q/Escape to stop. These controls apply to both video files and a camera index.

```powershell
python main.py chess.mp4 --fullscreen
python main.py 0 --window-size 1600 900
```

Optional diagnostics remain available with `--show-conf` and `--frame-delay 0.5`. Confidence labels describe pieces and detected model intersections, not independent confidence values for the four extrapolated board corners. Extra delay applies only to the display; headless runs and saved video timestamps are not stretched.

## Tracking

`--player default` is the default: infer the player's color from the pieces nearest the bottom of the camera image. Confident on-board piece anchors are grouped by color; the color with a lower median image position and a majority among the four nearest pieces is selected after three agreeing detection frames. The decision is locked for the session so normal piece movement cannot switch the player. Ambiguous or sparse views wait for a clearer observation instead of selecting a color. The heuristic requires at least three confident pieces of each color and a clear vertical separation; it assumes filming from one player's end of the board.

Choices are `--player white`, `black`, `both`, and `default`. Explicit choices override automatic player selection; `both` advises whichever side is to move. A minimal `Player: white (auto)` or `Player: black (auto)` message reports the detected identity once. Player identity and the side to move are independent: selecting black does not change the initial white-to-move assumption.

Board orientation also defaults to `--white-side auto`: white near the bottom gives the usual a1 at bottom left; black near the bottom rotates square naming and highlight geometry by 180 degrees. Orientation and player identity are selected together and then held fixed. For side-on views or a known setup, set `--white-side bottom`, `top`, `left`, or `right` explicitly, and choose an explicit player if the near-side color is ambiguous. Board recognition and piece tags can render while automatic identity/orientation is pending; the brain waits before initializing its state or making recommendations.

Default `--start-mode detected` initializes the game from the first valid detected placement repeated across three brain observations, even if the video starts in the middle of a game. It initially assumes white to move and can immediately request a white recommendation. Both kings and a legal position under that white-to-move assumption are required. Unreliable or invalid detections do not initialize the game. At two brain checks per second, three matching observations span about one second, plus processing time.

For the first subsequent stable board change, the tracker tries legal moves for both colors. If exactly one legal move produces the observed placement, its piece color identifies the actual mover. A first black move corrects the initial turn assumption and makes white next; a first white move confirms it and makes black next. After that, normal alternation and legal move matching apply. Unknown or ambiguous changes do not silently replace the confirmed game state. Logs include `turn`, `last_mover`, and `turn_corrected` when the initial assumption is corrected.

Castling rights, en passant, and earlier move history cannot be recovered from piece placement alone. Detected initialization starts with no castling rights, no en passant target, and fresh move counters/history. Castling is consequently unavailable in that mode. En passant rights can be established from subsequently tracked double pawn moves. Use a full `--fen "FULL FEN"` when known historical rights matter; an explicit FEN takes precedence over detected mode, including its known turn. `--start-mode standard` instead requires the normal starting arrangement and preserves initial castling rights. In standard/FEN mode, turns are tracked strictly from the supplied state.

The tracker checks the latest detected position twice per second and commits only a stable observation that exactly matches one legal move from its last confirmed position. Captures, castling, en passant, and promotions use python-chess rules. Missing pieces, conflicting squares, unmapped detections, and low confidence suppress recommendations without changing the confirmed state. Default detection confidence is 0.3; tracking requires every mapped piece to have confidence at least 0.5. Use `--stable-frames` and `--tracking-confidence` to tune acceptance.

The engine searches only confirmed positions, once per position revision, and only for the selected player's turn by default. `--player default` selects that color from the camera; use `white`, `black`, or `both` to override it. Unchanged positions reuse the cached recommendation. The search budget is 50 ms by default and is configurable with `--think-time`. It is independent of video FPS and detection duration. Scores in JSONL are from the side-to-move perspective; positive values favor that side. Promotions retain their piece in the UCI result, while the overlay highlights source and destination.

## Display and processing

Every readable source frame is processed in order: read frame, detect board and pieces, draw that frame's geometry and tags, display/write it, then read the next frame. No frames are skipped by the application, and detection results are not discarded because inference took too long. Playback is limited by inference speed; a slow CPU makes the video play more slowly. Processing faster than the input FPS is paced to the input FPS without a catch-up burst after a stall. There is no extra display delay by default.

The brain runs independently in the background. `--brain-fps 2` checks the current detected position approximately every 500 ms of wall-clock time, as new processed frames become available. `--processing-fps` remains an alias for the brain rate. Checks do not queue up while a prior check is running. Stockfish searches only a new confirmed position; unchanged positions reuse its cached recommendation. Search polling does not add vision observations. A changed, uncertain, or conflicting current detection hides advice for an older position immediately.

`--max-result-age 5` is a frame barrier for pending brain work, not a timeout or a discard rule. If a check started on frame N, its result is applied as soon as it is available. Before displaying frame N+5, the application waits for the pending check to finish; it cannot display or read frame N+6 first. During this wait, the preceding displayed frame remains visible and OpenCV events are pumped so Q/Escape can stop playback. The result is drawn on the current processed frame, with its current geometry, provided the detected piece placement still matches the evaluated position. An unreliable or unsynchronized position may produce a status without a move; the application waits for the check to complete, not for a recommendation that may not exist.

There is no wall-clock expiry for slow detection or brain results. Already completed advice persists only while the reliable current detected placement matches the placement it was calculated for. Saved video contains every processed frame at the input FPS, so its normal playback speed may be faster than the processing session on a slow machine.

JSONL records elapsed wall time, each frame's matching detection source/application indices, brain source/application indices, the number of checks, and frame-barrier waits. Press Q or Escape to stop. No automatic catch-up is attempted after moves missed between brain checks: restore the last confirmed position or restart with a known full FEN if synchronization is lost. Fast moves can still be missed between twice-per-second brain observations, especially while waiting for stable samples. Repetition history is available only for moves tracked during this run.

## Verify

```powershell
python -m unittest discover -s tests -v
```

Tests cover state transitions and engine scheduling without model downloads. Set `STOCKFISH_PATH` to include the real-engine integration test.
