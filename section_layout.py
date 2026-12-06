"""Find table grids and separated cross sections in a drawing's page layout."""

import cv2
import numpy as np


def _preview(image, limit=1100):
    height, width = image.shape[:2]
    ratio = min(1., limit / max(height, width))
    if ratio < 1:
        image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), ratio


def _tables(gray):
    """Look for rectangular cells stacked in rows, sharing both column edges."""
    ink = np.uint8(gray < 225)
    horizontal = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 1), np.uint8)),
                                  cv2.MORPH_OPEN, np.ones((1, 18), np.uint8))
    vertical = cv2.morphologyEx(cv2.dilate(ink, np.ones((1, 3), np.uint8)),
                                cv2.MORPH_OPEN, np.ones((12, 1), np.uint8))
    contours, hierarchy = cv2.findContours(horizontal | vertical, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    parents = []
    for contour, family in zip(contours, hierarchy[0] if hierarchy is not None else ()):
        x, y, w, h = cv2.boundingRect(contour)
        if family[3] < 0 or w < 13 or h < 7 or cv2.contourArea(contour) < .75 * w * h:
            continue
        right, bottom = x + w - 1, y + h - 1
        xs, ys = slice(x + 3, right - 2), slice(y + 2, bottom - 1)
        edges = [horizontal[max(0, v-2):v+3, xs].max(axis=0) for v in (y, bottom)]
        edges.extend(vertical[ys, max(0, v-2):v+3].max(axis=1) for v in (x, right))
        if all(edge.mean() > .78 for edge in edges):
            cells.append((x, y, right, bottom))
            parents.append(family[3])
    # A geological horizon crossing several stems can form a horizontal row of
    # rectangles too. Table evidence requires the same column over successive rows.
    neighbors = [[] for _ in cells]
    stacked = set()
    for i, (x, y, r, b) in enumerate(cells):
        for j in range(i):
            l, t, u, v = cells[j]
            row_neighbors = min(abs(y-v), abs(b-t)) <= 5 and min(r,u)-max(x,l) >= 10
            column_neighbors = min(abs(x-u), abs(r-l)) <= 5 and min(b,v)-max(y,t) >= 5
            if row_neighbors or column_neighbors:
                neighbors[i].append(j)
                neighbors[j].append(i)
            if row_neighbors and abs(x-l) <= 5 and abs(r-u) <= 5:
                stacked.update((i,j))
    tables = []
    while stacked:
        group = set()
        queue = [stacked.pop()]
        while queue:
            i = queue.pop()
            if i not in group:
                group.add(i)
                queue.extend(neighbors[i])
        stacked.difference_update(group)
        boxes = [cells[i] for i in group]
        top, bottom = min(c[1] for c in boxes), max(c[3] for c in boxes)
        # Two wells passing through several horizontal contacts can enclose cells.
        # In a table the columns actually end at a common outer rule.
        def closed(at_top):
            edge = top if at_top else bottom
            ys = slice(max(0, edge-11), max(0, edge-4)) if at_top else slice(edge+5, edge+12)
            columns = {x for c in boxes if abs(c[1 if at_top else 3]-edge) <= 4 for x in (c[0], c[2])}
            if not vertical[ys].size:
                return True
            ended = [vertical[ys, max(0,x-3):x+4].max(axis=1).mean() < .4 for x in columns]
            return sum(ended) > len(ended) / 2
        if closed(True) or closed(False):
            left, right = min(c[0] for c in boxes), max(c[2] for c in boxes)
            parent_ids = {parents[i] for i in group}
            if len(parent_ids) == 1:
                # Dense digits can obscure individual cells. Recover the rest
                # of the same connected grid, excluding a surrounding page frame.
                x, y, w, h = cv2.boundingRect(contours[parent_ids.pop()])
                if w <= 1.4*(right-left) and h <= 10*(bottom-top):
                    left, top, right, bottom = x, y, x+w, y+h
            tables.append((left-3, top-3, right+4, bottom+4))
    return tables


def _raster_box(box, ratio, image):
    height, width = image.shape[:2]
    x, y, right, bottom = (round(value / ratio) for value in box)
    return [max(0, x), max(0, y), min(width, right), min(height, bottom)]


def _neutral_table(image, bounds):
    x, y, right, bottom = bounds
    sample = image[y:bottom:3, x:right:3]
    return sample.size and (np.ptp(sample, axis=2) > 10).mean() < .02


def without_tables(image):
    """Suppress only confirmed grid regions in the copy used to find well candidates."""
    gray, ratio = _preview(image)
    boxes = [_raster_box(box, ratio, image) for box in _tables(gray)]
    if max(image.shape[:2]) > 1400:
        # A scale at which page stamps are clear compresses rows in small ore
        # tables to 2–3 pixels. Verify those grids at the source resolution.
        fine, fine_ratio = _preview(image, 4500)
        # A long shallow grid appearing only in the thumbnail may be strata
        # whose sloping contacts merged into straight lines while downsampling.
        boxes = [box for box in boxes if box[2]-box[0] < .35*image.shape[1]
                 or box[2]-box[0] < 6*(box[3]-box[1])]
        boxes.extend(_raster_box(box, fine_ratio, image) for box in _tables(fine))
    # Section contacts and neighboring stems sometimes form rectangular cells
    # too. Preserve geological fill crossing those rectangles.
    confirmed = [box for box in boxes if _neutral_table(image, box)]
    if not confirmed:
        return image
    result = image.copy()
    for x, y, right, bottom in confirmed:
        result[y:bottom, x:right] = 255
    return result


def profile_regions(image):
    """Partition clearly separated broad, textured drawings along their blank gutters.

    An unsplit page returns [None], preserving the ordinary full-raster path. A
    split covers the page including labels outside the textured lithology blocks.
    """
    gray, ratio = _preview(image)
    height, width = gray.shape
    ink = np.uint8(gray < 242)
    for box in _tables(gray):
        if not _neutral_table(image, _raster_box(box, ratio, image)):
            continue
        x, y, right, bottom = _raster_box(box, 1, gray)
        ink[y:bottom, x:right] = 0
    # The outer frame can otherwise connect disjoint drawings and the title block.
    margin = max(3, round(min(height, width) * .009))
    ink[:margin] = ink[-margin:] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    joined = cv2.dilate(ink, np.ones((4, 7), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    blocks = [(x,y,x+w,y+h) for x,y,w,h,area in stats[1:]
              if w >= max(55, .22*width) and h >= max(26, .045*height)
              and area >= .13*w*h and (gray[y:y+h, x:x+w] < 65).mean() < .55]
    if len(blocks) < 2:
        return [None]

    def partition(parts, bounds):
        for axis in (1, 0):
            ordered = sorted(parts, key=lambda p:p[axis])
            end = ordered[0][axis+2]
            gaps = []
            for index in range(1, len(ordered)):
                start = ordered[index][axis]
                if start-end >= max(16, .035*(height if axis else width)):
                    gaps.append((start-end, index, (start+end)//2))
                end = max(end, ordered[index][axis+2])
            if gaps:
                _, split, cut = max(gaps)
                first, second = bounds.copy(), bounds.copy()
                first[axis+2] = second[axis] = cut
                return partition(ordered[:split], first) + partition(ordered[split:], second)
        return [bounds]

    boxes = partition(blocks, [0, 0, width, height])
    if len(boxes) == 1:
        return [None]
    # Rounding a resized preview can omit the last row/column on non-integer ratios.
    height_px, width_px = image.shape[:2]
    result = []
    for box in boxes:
        bounds = _raster_box(box, ratio, image)
        if box[2] == width:
            bounds[2] = width_px
        if box[3] == height:
            bounds[3] = height_px
        result.append(bounds)
    return result
