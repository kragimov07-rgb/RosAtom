"""Find the short terminal bar where a nearly straight borehole axis stops."""

import cv2
import numpy as np


def _stem_axis(gray, neutral, mouth_x, span):
    """Fit the sustained neutral stroke through the body, above the footer."""
    side_contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, 13), np.uint8))
    ink = np.uint8((side_contrast >= 12) & neutral)
    support = cv2.dilate(ink, np.ones((1, 3), np.uint8))
    rows = np.unique(np.linspace(max(4, round(.10*span)), round(.74*span),
                                 min(220, span//2)).astype(int))
    drift = np.arange(-round(.15*span), round(.15*span)+1)
    best = None
    for offset in range(-12, 13, 2):
        x = mouth_x + offset
        cols = np.rint(x + rows[:,None]*drift/span).astype(int)
        inside = ((cols >= 0) & (cols < gray.shape[1])).all(axis=0)
        cols = np.clip(cols, 0, gray.shape[1]-1)
        nearby = support[rows[:,None],cols]
        direct = ink[rows[:,None],cols].mean(axis=0)
        continuous = np.min([part.mean(axis=0) for part in np.array_split(nearby, 5)],axis=0)
        score = nearby.mean(axis=0) + .75 * direct + .50 * continuous - .008 * abs(offset)
        score[(continuous < .55) | (direct < .45) | ~inside] = -np.inf
        index = int(np.argmax(score))
        if np.isfinite(score[index]) and (best is None or score[index] > best[0]):
            best = (score[index], x, drift[index]/span)
    return (best[1],best[2],ink,support) if best is not None else None


def _runs_past_tick(ink, row, center, left_end, right_end):
    """A gently sloping contact continues on both sides of an apparent bar."""
    xs = np.r_[left_end-14:left_end-2, right_end+3:right_end+15]
    if xs[0] < 0 or xs[-1] >= ink.shape[1]:
        return False
    for slope in (-.20, -.14, -.08, -.04, 0, .04, .08, .14, .20):
        ys = row + np.rint((xs-center)*slope).astype(int)
        ys = np.clip(ys, 1, len(ink)-2)
        hits = ink[ys-1,xs] | ink[ys,xs] | ink[ys+1,xs]
        if hits[:12].mean() > .83 and hits[12:].mean() > .83:
            return True
    return False


def terminal_from_collar(image, mouth_px, approximate_bottom):
    """Search along rays from a visible collar when log lines have a different end."""
    mx, my = map(round, mouth_px)
    span = round(approximate_bottom[1]-my)
    h,w = image.shape[:2]
    if not (0 <= mx < w and 0 <= my < h and span >= 25):
        return None
    low = min(h, my+max(150,round(2.4*span)))
    limit = round((low-my)*.15)+35
    left = max(0,mx-limit)
    strip = image[my:low,left:min(w,mx+limit+1)]
    gray = cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY)
    neutral = np.ptp(strip,axis=2)<=48
    vertical = cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((1,9),np.uint8))
    vertical[~neutral] = 0
    ink = np.uint8((gray<=190)&neutral)
    # A geological contact can be much longer than the small end bar. Its
    # own ends must both be close to the axis visible above the candidate.
    caps = cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,7),np.uint8))
    _,_,stats,_ = cv2.connectedComponentsWithStats(caps)
    candidates = []
    for x, y, width, height, area in stats[1:]:
        if not (7<=width<=42 and height<=max(4,width/3) and y>=28 and y+16<len(gray)):
            continue
        x,y,width,height = map(int,(x,y,width,height))
        u = round(x+(width-1)/2)
        if abs(left+u-mx) > max(4,.15*y) or u-5<0 or u+5>=gray.shape[1]:
            continue
        # Use the darkest row of the mark; anti-aliased edges can add
        # a grey pixel above and below the actual center.
        bar = y+int(np.argmin(gray[y:y+height,x:x+width].mean(axis=1)))
        slope = (u+left-mx)/bar
        dy = np.arange(4,bar-2)
        path = np.rint(mx-left+slope*dy).astype(int).clip(2,gray.shape[1]-3)
        response = np.maximum.reduce([vertical[dy,path+d] for d in (-1,0,1)])
        support = response>=17
        # A long run through the header, text below the cap or a parallel
        # curve cannot supply the shaft of an extended interval.
        if min(part.mean() for part in np.array_split(support,6)) < .61 or support.mean() < .83:
            continue
        if min(support[-15:].mean(), np.mean(response[-15:])/65) < .68:
            continue
        if np.any(~support[-11:-1] & ~support[-10:]):
            continue
        if _runs_past_tick(ink,bar,u,x,x+width-1):
            continue
        # A fault or the printed depth can touch one side of the cap. Test
        # for paper beneath the actual shaft, up to the start of the digits.
        under = gray[y+height:y+height+6,u-1:u+2]
        clear = (under>202).sum(axis=1)>=2
        if not (clear[:-1]&clear[1:]).any():
            continue
        after = np.arange(y+height+2,min(len(gray),y+height+45))
        xs = np.rint(mx-left+slope*after).astype(int).clip(1,gray.shape[1]-2)
        follows = np.maximum.reduce([vertical[after,xs+d] for d in (-1,0,1)]) >= 17
        if len(follows)>18 and min(part.mean() for part in np.array_split(follows,3)) > .72:
            continue
        # A short hatch crossing an off-centre ray can imitate a cap. Look
        # for the shaft continuing beside that ray past any printed depth.
        beyond = np.arange(bar+13, min(len(gray),bar+90))
        if len(beyond) < 10:
            continue
        projected = np.rint(u+slope*(beyond-bar)).astype(int).clip(5,gray.shape[1]-6)
        continuation_mask = vertical[beyond[:,None],projected[:,None]+np.arange(-4,5)] > 25
        continuation = continuation_mask.mean(axis=0).max()
        if continuation >= .80 or continuation_mask[:30].mean(axis=0).max() >= .87:
            continue
        score = (support.mean()+.35*np.minimum(response,90).mean()/90
                 +.30*clear.mean()-.12*follows.mean()-.65*continuation)
        candidates.append((score,u+left,bar+my))
    if not candidates:
        return None
    score,x,y = max(candidates)
    if any(abs(oy-y)>5 and score-other<.055 for other,_,oy in candidates):
        return None
    return x,y


def terminal_tick(image, mouth_px, bottom_px):
    """Return the axis/tick intersection in BGR image coordinates, when visible."""
    mx, my = map(round, mouth_px)
    bx, by = map(round, bottom_px)
    height, width = image.shape[:2]
    span = by - my
    if span < 25 or not (0 <= mx < width and 0 <= bx < width and 0 <= my < by < height):
        return None

    # Search on either side of the preliminary end. A line segment can finish
    # early at an intersection, or run into the decimal digits below the bar.
    first = max(my + 24, by - min(85, max(32, round(.15 * span))))
    last = min(height - 8, by + min(160, max(45, round(.30 * span))))
    if last < first:
        return None
    drift = round((last - my) * .16) + 32
    left = max(0, min(bx - 36, mx - drift))
    right = min(width, max(bx + 37, mx + drift + 1))
    strip = image[my:min(height, last + 65), left:right]
    if right <= left:
        return None
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    neutral = np.ptp(strip, axis=2) <= 48
    # Measure each stroke against the paper immediately on its sides. This
    # keeps faint scanned axes while suppressing solid backgrounds and colours.
    fitted = _stem_axis(gray, neutral, mx-left, span)
    if fitted is None:
        return None
    start, slope, axis, support = fitted
    row_contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 1), np.uint8))
    bars = np.uint8(((row_contrast >= 14) | (gray <= 165)) & neutral)
    bars = cv2.morphologyEx(bars, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    dark_lines = np.uint8((gray < 180) & neutral)
    # Some scanned sections print a coloured dot at a measurement station.
    # Where it covers the intersection, both neutral arms must extend out of
    # the dot and the shaft must end below the dot's lower edge.
    dots = {}
    offset = max(0, first-my-12)
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(~neutral[offset:]))
    for x, y, w, h, area in stats[1:]:
        if not (4 <= w <= 17 and 4 <= h <= 17 and .6 <= w/h <= 1.65 and area >= .48*w*h):
            continue
        top, bottom = int(y+offset), int(y+h+offset)
        if abs(x+(w-1)/2 - (start + slope*(top+h/2))) > 3:
            continue
        for r in range(top+h//3,top+(2*h+2)//3):
            if x < 3 or x+w+3 > bars.shape[1]:
                continue
            if bars[r,x-3:x].all() and bars[r,x+w:x+w+3].all():
                bars[r,x:x+w] = 1
                dots[r] = (top, bottom)
    candidates = []
    for row in range(first-my, last-my+1):
        predicted = round(start + row*slope)
        if not (5 <= predicted < gray.shape[1]-5):
            continue
        # A break at the centre is common where a vertical stroke joins the bar.
        bar = bars[row]
        for u in range(predicted-2,predicted+3):
            lo,hi = u-1,u+1
            while lo >= 0 and bar[lo]:
                lo -= 1
            while hi < len(bar) and bar[hi]:
                hi += 1
            arm = min(u-lo-1,hi-u-1)
            longest = max(u-lo-1,hi-u-1)
            if arm < 3 or longest > 27 or longest > arm*2.7:
                continue
            high, low = dots.get(row, (row,row))
            before = np.arange(max(0,high-22),high-2)
            cols = np.rint(u + (before-row)*slope).astype(int).clip(0, support.shape[1]-1)
            above = support[before,cols].mean()
            narrow = axis[before,cols].mean()
            below = axis[low:low+4] if row in dots else axis[row+3:row+10]
            under = below[:,u-2:u+3].any(axis=1).mean()
            if above < .83 or narrow < .52:
                continue
            # A diagonal geological hatch may cross a bold cap and run through
            # the immediate area below it. A clear strip of paper on the
            # measured axis still separates the cap from its printed depth.
            bold = arm >= 7 and np.max(gray[row,u-arm+1:u+arm]) < 162
            if under > (.50 if row in dots else .32):
                paper = (gray[row+3:row+12,u-1:u+2] > 207).all(axis=1)
                if not bold or len(paper) < 3 or not (paper[:-2] & paper[1:-1] & paper[2:]).any():
                    continue
            # Pale anti-aliased edges of coloured log annotations can abut
            # the bar. Compare extensions in ink of comparable darkness.
            extension = dark_lines if gray[row,u-arm+1:u+arm].mean() < 150 else bars
            if _runs_past_tick(extension,row,u,lo+1,hi-1):
                continue
            # A vertical digit in the footer can resemble a second miniature
            # T below the real termination. Follow the axis across the space
            # that would separate that digit from the borehole.
            approach = np.arange(max(3,high-60),high-2)
            path = np.rint(u + (approach-row)*slope).astype(int).clip(0, support.shape[1]-1)
            samples = support[approach,path]
            if bold:
                # The shaft can also pass behind an opaque measurement symbol
                # just above this thick bar. Tolerate ink covering that gap.
                samples = samples | (gray[approach,path] < 195)
            breaks = np.diff(np.flatnonzero(np.r_[True, samples, True]))
            if samples.mean() < .75 or breaks.max() > 9:
                continue
            # A small break in a continuing shaft is common on damaged scans.
            # A genuine termination does not resume as a long straight stroke.
            tail = np.arange(row+14, min(len(axis), row+65))
            if len(tail) >= 40:
                path = np.rint(u + (tail-row)*slope).astype(int).clip(0,axis.shape[1]-1)
                after = support[tail,path]
                if min(part.mean() for part in np.array_split(after,3)) > .80:
                    continue
            score = (above + narrow + .45 * arm/longest - .8 * under
                     - .003 * abs(row+my-by) - .09 * abs(predicted-u))
            candidates.append((score, u + left, row + my))
    if not candidates:
        return None
    best, x, y = max(candidates)
    if any(abs(other_y-y) > 6 and best-score < .12 for score, _, other_y in candidates):
        return None
    return int(x), int(y)
