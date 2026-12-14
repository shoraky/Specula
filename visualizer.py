import cv2
import numpy as np


class ChessOverlay:

    def __init__(self, max_width=1200, grid_alpha=0.24, highlight_alpha=0.52, show_confidence=False):
        self.max_width = max_width
        self.grid_alpha = grid_alpha
        self.highlight_alpha = highlight_alpha
        self.show_confidence = show_confidence
        self.green = (150, 205, 130)
        self.move_color = (90, 184, 34)

    @staticmethod
    def square_index(square):
        if not isinstance(square, str) or len(square) != 2 or square[0] not in 'abcdefgh' or square[1] not in '12345678':
            raise ValueError('Squares must use algebraic notation, e.g. e2 or e4')
        return (8 - int(square[1])) * 8 + ord(square[0]) - ord('a')

    @staticmethod
    def _rounded(image, rect, color, thickness=-1):
        x, y, w, h = rect
        r = min(9, h // 2, w // 2)
        if thickness < 0:
            cv2.rectangle(image, (x+r, y), (x+w-r, y+h), color, -1)
            cv2.rectangle(image, (x, y+r), (x+w, y+h-r), color, -1)
            for cx, cy in ((x+r,y+r), (x+w-r,y+r), (x+r,y+h-r), (x+w-r,y+h-r)):
                cv2.circle(image, (cx,cy), r, color, -1, cv2.LINE_AA)
        else:
            cv2.line(image, (x+r,y), (x+w-r,y), color, thickness, cv2.LINE_AA)
            cv2.line(image, (x+r,y+h), (x+w-r,y+h), color, thickness, cv2.LINE_AA)
            cv2.line(image, (x,y+r), (x,y+h-r), color, thickness, cv2.LINE_AA)
            cv2.line(image, (x+w,y+r), (x+w,y+h-r), color, thickness, cv2.LINE_AA)
            for cx, cy, start in ((x+r,y+r,180), (x+w-r,y+r,270), (x+w-r,y+h-r,0), (x+r,y+h-r,90)):
                cv2.ellipse(image, (cx,cy), (r,r), 0, start, start+90, color, thickness, cv2.LINE_AA)

    def render(self, frame, result, board=None, move=None):
        indices = None
        if move is not None:
            if not isinstance(move, (tuple, list)) or len(move) != 2:
                raise ValueError('move must be (from_square, to_square) or None')
            indices = [self.square_index(s) for s in move]
            if indices[0] == indices[1]:
                raise ValueError('Move source and destination must differ')
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_width / width)
        vw, vh = max(1, round(width*scale)), max(1, round(height*scale))
        factor = np.float32([vw/width, vh/height])
        view = cv2.resize(frame, (vw, vh))
        geometry = board.get('board') if board is not None else None
        if geometry is not None:
            grid = geometry[1] * factor
            cells = np.stack([grid[:-1,:-1], grid[:-1,1:], grid[1:,1:], grid[1:,:-1]], axis=2).reshape(64,4,2)

            layer = view.copy()
            lines = [np.ascontiguousarray(np.rint(line), dtype=np.int32) for line in [*grid, *grid.transpose(1,0,2)]]
            cv2.polylines(layer, lines, False, self.green, 1, cv2.LINE_AA)
            cv2.addWeighted(layer, self.grid_alpha, view, 1-self.grid_alpha, 0, view)
            outline = np.rint(grid[[0,0,8,8],[0,8,8,0]]).astype(np.int32)
            layer = view.copy()
            cv2.polylines(layer, [outline], True, self.green, 1, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.55, view, 0.45, 0, view)
            if indices is not None:

                layer = view.copy()
                polygons = [np.rint(cells[i]).astype(np.int32) for i in indices]
                for polygon in polygons:
                    cv2.fillConvexPoly(layer, polygon, self.move_color, cv2.LINE_AA)
                cv2.addWeighted(layer, self.highlight_alpha, view, 1-self.highlight_alpha, 0, view)
                for polygon, thickness in zip(polygons, (1,2)):
                    cv2.polylines(view, [polygon], True, self.move_color, thickness, cv2.LINE_AA)

        if self.show_confidence and board is not None:
            for corner in board.get('corner_detections', []):
                point = np.rint(np.asarray(corner['point']) * factor).astype(int)
                x, y = int(point[0]), int(point[1])
                text = f"{corner['score']:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
                origin = (max(0, min(vw-tw-1, x+4)), max(th+1, min(vh-2, y-4)))
                cv2.circle(view, (x,y), 2, (255,215,70), -1, cv2.LINE_AA)
                cv2.putText(view, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(view, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255,215,70), 1, cv2.LINE_AA)

        detections = result.get('detections', [])
        boxes = []
        for detection in detections:
            x1,y1,x2,y2 = np.asarray(detection['bbox']) * np.tile(factor,2)
            boxes.append((float(x1),float(y1),float(x2-x1),float(y2-y1)))
        font, font_scale = cv2.FONT_HERSHEY_SIMPLEX, 0.43
        for detection, box in zip(detections, boxes):
            x,y,w,h = box
            text = detection['piece'].upper()
            if self.show_confidence and 'score' in detection:
                text += f" {detection['score']:.2f}"
            (tw,th), baseline = cv2.getTextSize(text, font, font_scale, 1)
            tag_w, tag_h = max(28, tw+16), 22
            anchor = np.float32([x+w/2, max(1,y+3)])

            tx = int(np.clip(round(anchor[0]-tag_w/2),2,max(2,vw-tag_w-3)))
            ty = int(np.clip(round(y-tag_h-15),2,max(2,vh-tag_h-3)))
            rect = (tx,ty,tag_w,tag_h)
            tx,ty,tag_w,tag_h = rect
            point = tuple(np.rint(np.clip(anchor,[0,0],[vw-1,vh-1])).astype(int))
            end = (point[0],ty+tag_h)
            ink = (195,225,125)
            cv2.line(view, point, end, ink, 1, cv2.LINE_AA)
            cv2.circle(view, point, 2, ink, -1, cv2.LINE_AA)

            rx, ry = max(0,tx-2), max(0,ty-2)
            region = view[ry:min(vh,ty+tag_h+3), rx:min(vw,tx+tag_w+3)]
            layer = region.copy()
            tag_color = (125,140,15) if detection['piece'].isupper() else (103,108,10)
            self._rounded(layer, (tx-rx,ty-ry,tag_w,tag_h), tag_color)
            cv2.addWeighted(layer, 0.94, region, 0.06, 0, region)
            self._rounded(view, rect, (190,225,110), 1)

            dot = (240,242,238) if detection['piece'].isupper() else (65,72,66)
            cv2.circle(view, (tx+7,ty+tag_h//2), 2, (195,204,195), -1, cv2.LINE_AA)
            cv2.circle(view, (tx+7,ty+tag_h//2), 1, dot, -1, cv2.LINE_AA)
            cv2.putText(view, text, (tx+13,ty+(tag_h+th)//2), font, font_scale, (240,244,239), 1, cv2.LINE_AA)
        return view
