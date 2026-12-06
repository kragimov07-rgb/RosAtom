"""Locate outlined collar triangles at the intersection of ground and a bore."""

import cv2
import numpy as np


def _ground_at(ink, x, near_y, width):
    """Local ground on both sides, allowing a different slope on each side."""
    dx = np.arange(max(3, width//2+2), max(12, 2*width+5))
    rows = np.arange(near_y-2, near_y+5)
    if x < dx[-1] or x+dx[-1] >= ink.shape[1] or rows[0] < dx[-1]+1 or rows[-1]+dx[-1] >= len(ink):
        return None
    slope = np.arange(-.85,.86,.06)[:,None]
    shift = np.rint(slope*dx).astype(int)
    scores = []
    for sign in (-1, 1):
        xs = x+sign*dx
        ys = rows[:,None,None]+shift
        response = ink[ys, xs].astype(float)
        neighbors = np.maximum(ink[ys-1,xs],ink[ys+1,xs])
        supported = np.maximum(response, .6*neighbors)
        score = np.minimum(supported,125).mean(axis=2)
        score[(supported >= 17).mean(axis=2) < .78] = 0
        scores.append(score.max(axis=1))
    both = np.minimum(*scores)
    if both.max() < 25:
        return None
    candidates = rows[both >= .91*both.max()]
    # A truly horizontal stroke identifies its own row more precisely than
    # several nearly coincident inclined rays fitted to the same shoulders.
    direct = np.minimum.reduce([np.minimum(ink[candidates[:,None],x+sign*dx],125).mean(axis=1)
                                for sign in (-1,1)])
    if direct.max() >= .85*both.max():
        return int(candidates[np.argmax(direct)])
    # The hole inside a triangle can end above the actual ground. For
    # inclined shoulders use the center of the supported rows, weighted by
    # their measured contrast. A tied pair must not bias the result downward.
    return int(round(np.average(candidates, weights=both[both >= .91*both.max()])))


def collar_markers(image, *, with_height=False):
    """Return original crop coordinates at the ground, for either triangle orientation."""
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    shaft = cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((1,9),np.uint8))
    terrain = cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((9,1),np.uint8))
    contours, family = cv2.findContours(np.uint8(gray <= 160),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
    markers = []
    for contour, rel in zip(contours, () if family is None else family[0]):
        if rel[3] < 0:
            continue
        x,y,w,h = cv2.boundingRect(contour)
        if not (4 <= w <= 32 and 4 <= h <= 42 and .65*w <= h <= 2.3*w):
            continue
        points = contour[:,0]
        # A hole inside the triangular outline narrows steadily toward one end.
        upper = points[points[:,1] <= y+round(.23*(h-1)),0]
        lower = points[points[:,1] >= y+h-1-round(.23*(h-1)),0]
        wide, narrow = sorted((np.ptp(upper), np.ptp(lower)),reverse=True)
        apex = points[points[:,1] == (y+h-1 if np.ptp(lower)<np.ptp(upper) else y),0]
        if (wide-narrow < max(1,.19*w) or wide < .65*(w-1)
                or np.ptp(apex) > max(1,.28*w)):
            continue
        cx = round(x+(w-1)/2)
        end = y+h-1
        dy = np.arange(4,max(24,min(72,6*h)))
        if cx < 6 or cx+6 >= gray.shape[1] or end+dy[-1]>=len(gray):
            continue
        slopes = np.arange(-.15,.151,.025)
        xx = cx+np.rint(slopes[:,None]*dy).astype(int)
        if xx.min()<1 or xx.max()+1 >= gray.shape[1]:
            continue
        # Require a narrow, sustained axis immediately below the triangle.
        lines = np.maximum.reduce([shaft[end+dy,xx+d] for d in (-1,0,1)])
        if not np.any((lines>17).mean(axis=1)>=.83):
            continue
        ground = _ground_at(terrain,cx,end+1,w)
        if ground is not None:
            marker = (cx,ground,h+2) if with_height else (cx,ground)
            markers.append(marker)
    return sorted(set(markers))
