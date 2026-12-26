"""
label_videos.py  -  final annotation code (deterministic gauge labeller)

Turns videos of the gauge into training labels, without reading the printed
numbers. For every frame it writes the reading (0-100 scale) or rejects it.

HOW IT WORKS
  per frame   1. find the dial (bright round hole inside the dark bezel)
              2. warp it to a circle and colour-balance it on its own white face
              3. find the needle (thin red line through the centre)
              4. find the yellow (60-70) and orange (80-95) markers
  per video   5. reference angle from the markers, smoothed over time
              6. register each 2 s window to a straight-on reference dial
                 (reference_dial.png) to undo the stretch of oblique views
              7. needle angle -> value with the fixed gauge constant
              8. reject readings that jump, interpolate gaps <= 0.6 s,
                 drop short or inconsistent pieces

USAGE
  Edit VIDEOS below, then:   python label_videos.py
  or:                        python label_videos.py video1.mp4 video2.mp4
  Needs: opencv-python, numpy, pandas. reference_dial.png must sit next to
  this script.

OUTPUT (folder data/labels)
  labels_<video>.csv, labels_all.csv :
      video, frame, time_s, label, source (measured / interpolated / rejected),
      raw_reading, m00..m12 (matrix that crops the dial: use with
      cv2.warpAffine(frame, M, (360, 360)) to get the processed input)
  samples_<video>.jpg : annotated start / middle / end frames to check by eye
"""
import os
import sys
import warnings
import cv2
import numpy as np
import pandas as pd
from multiprocessing import Pool

warnings.filterwarnings("ignore", message="All-NaN slice")

# ================================================================ SETTINGS
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "videos") + os.sep
VIDEOS = [  # (path, seconds to drop at start, seconds to drop at end)
    (D + "WhatsApp Video 2026-11-22 at 06.06.15.mp4", 5, 10),
    (D + "WhatsApp Video 2026-11-22 at 06.07.08.mp4", 0, 10),
    (D + "WhatsApp Video 2026-11-22 at 06.45.13.mp4", 0, 0),
    (D + "WhatsApp Video 2026-11-22 at 06.45.38.mp4", 0, 0),
    (D + "WhatsApp Video 2026-11-22 at 06.46.08.mp4", 0, 0),
]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "labels")
REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_dial.png")
WORKERS = max(1, (os.cpu_count() or 2) - 1)
WIN = 50                  # frames per registration window (~2 s)

# ---------------------------------------------------------------- constants
RN = 160                 # dial radius after rectification (pixels)
STEP = 0.5               # polar resolution (deg)
ORANGE_MID_VALUE = 87.5  # centre of the orange band (80..95)
DEG_PER_UNIT = 2.92      # gauge constant: degrees of needle travel per unit
ORANGE_WIDTH = (30, 52)  # accepted width of the orange band (deg)
YELLOW_WIDTH = (18, 38)  # accepted width of the yellow marker (deg)
YELLOW_MID_VALUE = 65.0  # centre of the yellow marker (60..70)
GAP_SPLIT = 70           # deg clockwise of band centre where the blank gap is


# ---------------------------------------------------------------- 1. dial
def find_dial(img):
    """Dial face = bright, round hole inside the dark bezel. Tries several
    darkness levels so it works in dim and bright light."""
    h, w = img.shape[:2]
    V = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    V = cv2.GaussianBlur(V, (5, 5), 0)
    best, best_score = None, 0
    for thr in (40, 55, 70, 90, 110, 130):
        dark = ((V < thr).astype(np.uint8)) * 255
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            continue
        for i, c in enumerate(cnts):
            if hier[0][i][3] < 0 or len(c) < 60:      # holes only
                continue
            area = cv2.contourArea(c)
            if not (0.004 * h * w < area < 0.45 * h * w):
                continue
            e = cv2.fitEllipse(cv2.convexHull(c))
            a1, a2 = e[1]
            if min(a1, a2) < 1:
                continue
            fill = area / (np.pi * a1 * a2 / 4)
            rnd = min(a1, a2) / max(a1, a2)
            if fill < 0.88 or rnd < 0.65:
                continue
            # the hole must be clearly brighter than the ring around it
            m_in = np.zeros((h, w), np.uint8)
            cv2.ellipse(m_in, e, 255, -1)
            e_out = (e[0], (a1 * 1.22, a2 * 1.22), e[2])
            m_out = np.zeros((h, w), np.uint8)
            cv2.ellipse(m_out, e_out, 255, -1)
            m_out[m_in > 0] = 0
            if m_out.sum() == 0:
                continue
            contrast = float(V[m_in > 0].mean()) - float(V[m_out > 0].mean())
            if contrast < 25:
                continue
            score = area * fill * rnd * min(contrast, 80)
            if score > best_score:
                best, best_score = e, score
    return best


# ------------------------------------------------------------- 2. rectify
def rectify(img, ellipse):
    """Warp the elliptical dial to a circle of radius RN, centred."""
    (cx, cy), (a1, a2), ang = ellipse
    t = np.deg2rad(ang)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = rot @ np.diag([RN / (a1 / 2), RN / (a2 / 2)]) @ rot.T
    size = 2 * RN + 40
    c = np.array([size / 2, size / 2])
    M = np.hstack([A, (c - A @ np.array([cx, cy]))[:, None]])
    return M


def warp(img, M):
    size = 2 * RN + 40
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def white_balance(rect):
    """Make the dial face neutral and equally bright in every frame, so the
    colour thresholds do not depend on the lighting."""
    size = rect.shape[0]
    yy, xx = np.mgrid[:size, :size]
    face = np.hypot(xx - size / 2, yy - size / 2) < 0.9 * RN
    med = np.median(rect[face].reshape(-1, 3), axis=0).astype(float)
    gain = 200.0 / np.maximum(med, 8)
    return np.clip(rect.astype(float) * gain, 0, 255).astype(np.uint8)


# ----------------------------------------------------------- 3. colours
def color_masks(wb):
    hsv = cv2.cvtColor(wb, cv2.COLOR_BGR2HSV).astype(int)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((H <= 17) | (H >= 160)) & (S > 90) & (V > 40)
    yellow = (H >= 18) & (H <= 38) & (S > 60) & (V > 60)
    return red, yellow


def unwrap(img, hub):
    th = np.deg2rad(np.arange(0, 360, STEP))
    r = np.arange(RN)
    T, Rr = np.meshgrid(th, r, indexing="ij")
    mx = (hub[0] + Rr * np.sin(T)).astype(np.float32)
    my = (hub[1] - Rr * np.cos(T)).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR)


def runs(flag):
    n = len(flag)
    if flag.all() or not flag.any():
        return []
    shift = int(np.argmin(flag))
    f = np.roll(flag, -shift)
    out, i = [], 0
    while i < n:
        if f[i]:
            j = i
            while j + 1 < n and f[j + 1]:
                j += 1
            out.append(((i + shift) % n, (j + shift) % n, j - i + 1))
            i = j + 1
        else:
            i += 1
    return out


def smooth_circ(x, k):
    return np.convolve(np.r_[x[-k:], x, x[:k]], np.ones(2 * k + 1) / (2 * k + 1), "valid")


# ------------------------------------------------------------- 4. needle
def find_needle(wb, c):
    """Needle = thin red line through the hub. Returns pointer angle (deg
    clockwise from 12 o'clock), the hub, and a strength score."""
    red = color_masks(wb)[0]
    pol = unwrap(red.astype(np.uint8) * 255, c) > 127
    r0, r1 = int(0.10 * RN), int(0.50 * RN)
    inner = smooth_circ(pol[:, r0:r1].sum(1).astype(float), 2)
    n = len(inner)
    p1 = int(np.argmax(inner))
    if inner[p1] < 0.25 * (r1 - r0):
        return None
    k = int(60 / STEP)
    idx = (np.arange(n) - p1) % n
    opp = (idx > k) & (idx < n - k)
    p2 = int(np.argmax(np.where(opp, inner, -1)))

    def reach(p):
        kk = int(3 / STEP)
        rows = [(p + d) % n for d in range(-kk, kk + 1)]
        col = pol[rows, :].any(0)
        hits = np.nonzero(col[r0:])[0]
        if len(hits) == 0:
            return r0
        start = r0 + int(hits[0])
        last, gap = start, 0
        for r in range(start, pol.shape[1]):
            if col[r]:
                last, gap = r, 0
            else:
                gap += 1
                if gap > 0.06 * RN:
                    break
        return last

    ra, rb = reach(p1), reach(p2)
    pointer, plen, tlen = (p1, ra, rb) if ra >= rb else (p2, rb, ra)
    if plen < 0.45 * RN:                      # a real pointer is long
        return None
    coarse = pointer * STEP

    yy, xx = np.nonzero(red)
    dx, dy = xx - c[0], yy - c[1]
    rr = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dx, -dy)) % 360
    near = lambda a, b, tol: np.abs((a - b + 180) % 360 - 180) < tol
    sel = (rr > 0.10 * RN) & (
        (near(ang, coarse, 8) & (rr < min(plen + 2, 0.5 * RN + 0.3 * RN))) |
        (near(ang, coarse + 180, 8) & (rr < 0.35 * RN)))
    if sel.sum() < 25:
        return None
    pts = np.stack([xx[sel], yy[sel]], 1).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    v = np.array([vx, vy])
    if v @ np.array([np.sin(np.radians(coarse)), -np.cos(np.radians(coarse))]) < 0:
        v = -v
    # hub = dial centre projected onto the needle line
    d = np.array([c[0] - x0, c[1] - y0])
    off = d - (d @ v) * v
    if np.linalg.norm(off) > 0.12 * RN:       # line misses the centre: not a needle
        return None
    hub = np.array([x0, y0]) + (d @ v) * v
    angle = float(np.degrees(np.arctan2(v[0], -v[1])) % 360)
    return angle, hub, float(inner[p1] / (r1 - r0)), plen / RN, tlen / RN


# --------------------------------------------------------------- 5. band
def find_blobs(wb, hub):
    """Coloured blocks in the marker ring. Hue alone cannot separate the
    yellow and orange markers under warm light, so return every block with
    its width, saturation and brightness; they are told apart later."""
    hsv = cv2.cvtColor(wb, cv2.COLOR_BGR2HSV)
    pol = unwrap(hsv, hub).astype(int)
    r0, r1 = int(0.56 * RN), int(0.72 * RN)
    H, S, V = pol[:, r0:r1, 0], pol[:, r0:r1, 1], pol[:, r0:r1, 2]
    col = ((H <= 38) | (H >= 160)) & (S > 80) & (V > 40)
    frac = smooth_circ(col.mean(1), 3)
    blobs = []
    for s, e, ln in runs(frac > 0.5):
        width = ln * STEP
        if width < 12 or width > 70:
            continue
        rows = [(s + j) % len(frac) for j in range(ln)]
        sel = col[rows]
        blobs.append({"mid": (s * STEP + width / 2) % 360, "width": width,
                      "S": float(S[rows][sel].mean()), "V": float(V[rows][sel].mean()),
                      "H": float(np.median(H[rows][sel]))})
    return blobs


# ------------------------------------------------------------ per frame
def measure(img):
    """All per-frame measurements. Never raises."""
    m = {"dial": False, "needle": np.nan, "phi": np.nan, "phi_w": np.nan,
         "yel": np.nan, "yel_w": np.nan, "cx": np.nan, "cy": np.nan, "r": np.nan,
         "sharp": np.nan, "stage": "dial", "M": None, "hub": None}
    try:
        e = find_dial(img)
        if e is None:
            return m
        m.update(dial=True, cx=e[0][0], cy=e[0][1], r=max(e[1]) / 2, stage="needle")
        M = rectify(img, e)
        rect = warp(img, M)
        m["M"] = M
        g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        m["sharp"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
        wb = white_balance(rect)
        c = np.array([rect.shape[1] / 2, rect.shape[0] / 2])
        nd = find_needle(wb, c)
        if nd is None:
            return m
        angle, hub, strength, plen, tlen = nd
        m.update(needle=angle, hub=hub, stage="band", n_strength=strength,
                 n_len=plen, n_tail=tlen)
        m["blobs"] = find_blobs(wb, hub)
        m["stage"] = "ok"
    except Exception as ex:                    # keep going on any odd frame
        m["stage"] = m["stage"] + f"!{type(ex).__name__}"
    return m


def angle_to_value(needle, phi, k=DEG_PER_UNIT):
    d = (needle - phi) % 360
    d = np.where(d < GAP_SPLIT, d, d - 360)
    return ORANGE_MID_VALUE + d / k


# ------------------------------------------------------------- temporal
def circ_median(a, ref):
    """Median of angles (deg) near `ref`."""
    d = (a - ref + 180) % 360 - 180
    return (ref + np.median(d)) % 360


def _adiff(a, b):
    return (a - b + 180) % 360 - 180


def frame_reference(blobs):
    """Marker blocks of ONE frame -> ('both', yellow_mid, orange_mid) when the
    yellow/orange pair is recognised, ('single', mid, saturation) for a lone
    block, else ('none',)."""
    SEP = (ORANGE_MID_VALUE - YELLOW_MID_VALUE) * DEG_PER_UNIT
    best = None
    for a in blobs:
        for b in blobs:
            if a is b:
                continue
            d = (b["mid"] - a["mid"]) % 360          # a = yellow, b = orange (clockwise)
            if abs(d - SEP) > 14:
                continue
            if best is None or abs(d - SEP) < best[0]:
                best = (abs(d - SEP), a["mid"], b["mid"])
    if best is not None:
        return ("both", best[1], best[2])
    if len(blobs) == 1:
        return ("single", blobs[0]["mid"], blobs[0]["S"])
    return ("none",)


def rolling_ref(vals, w, g, minn=3):
    """Rolling circular median of the valid angles in `vals`; returns
    (reference, spread). Falls back to a wider window g when few are near."""
    n = len(vals)
    idx = np.nonzero(~np.isnan(vals))[0]
    ref, spread = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        for win in (w, g):
            lo, hi = np.searchsorted(idx, [i - win, i + win + 1])
            sel = idx[lo:hi]
            if len(sel) >= minn:
                break
        if len(sel) < minn:
            continue
        a = vals[sel]
        r = circ_median(a, a[len(a) // 2])
        ref[i] = r
        spread[i] = np.median(np.abs(_adiff(a, r)))
    return ref, spread


def temporal(df, fps, phi_win_s=1.5, max_phi_gap_s=4.0, med_win_s=0.5,
             jump_units=2.5, max_fill_s=0.6):
    """df: one row per frame (sorted) with needle / blobs.
    Adds: phi (per frame), phi_ref (smoothed), value_raw, label, source."""
    n = len(df)
    needle = df["needle"].to_numpy(float)
    w, g = max(1, int(phi_win_s * fps)), max(1, int(max_phi_gap_s * fps))

    # 1a. frames where both markers are seen: reference = average of what the
    #     two markers say. The apparent spacing between the markers changes a
    #     little with the viewing angle, so it is measured per video.
    SEP = (ORANGE_MID_VALUE - YELLOW_MID_VALUE) * DEG_PER_UNIT
    refs = [frame_reference(b if isinstance(b, list) else []) for b in df["blobs"]]
    seps = [(r[2] - r[1]) % 360 for r in refs if r[0] == "both"]
    sep_v = float(np.median(seps)) if len(seps) >= 5 else SEP
    shift = (SEP - sep_v) / 2                  # keeps 1- and 2-marker frames consistent
    phi = np.full(n, np.nan)
    for i, r in enumerate(refs):
        if r[0] == "both":
            phi[i] = (r[2] + _adiff(r[1] + SEP, r[2]) / 2) % 360
    ref2, _ = rolling_ref(phi, w, g)
    # 1b. frames with one marker: pick the interpretation (yellow or orange)
    #     that agrees with the neighbours (fallback: orange is the stronger colour)
    for i, r in enumerate(refs):
        if r[0] != "single":
            continue
        as_orange = (r[1] + shift) % 360
        as_yellow = (r[1] + sep_v + shift) % 360
        if not np.isnan(ref2[i]):
            d = [abs(_adiff(as_orange, ref2[i])), abs(_adiff(as_yellow, ref2[i]))]
            if min(d) < 15:
                phi[i] = as_orange if d[0] < d[1] else as_yellow
        else:
            phi[i] = as_orange if r[2] > 168 else as_yellow
    # 1c. smooth the reference over time
    phi_ref, phi_spread = rolling_ref(phi, w, g)
    fast = phi_spread > 2.5                 # gauge turning quickly: use own angle
    phi_use = np.where(fast, phi, phi_ref)
    df = df.copy()
    df["phi"] = phi

    df["phi_ref"], df["phi_spread"], df["marker_sep"] = phi_use, phi_spread, sep_v
    value_raw = angle_to_value(needle, phi_use)
    return filter_labels(df, value_raw, fps, med_win_s, jump_units, max_fill_s)


def filter_labels(df, value_raw, fps, med_win_s=0.5, jump_units=2.5, max_fill_s=0.6):
    """Turn per-frame readings into labels: reject outliers, smooth lightly,
    fill short gaps, drop untrustworthy pieces."""
    df = df.copy()
    n = len(df)
    value_raw = np.asarray(value_raw, float)
    value_raw = np.where((value_raw < -3) | (value_raw > 103), np.nan, value_raw)

    # 2. reject readings that disagree with their neighbours
    mw = max(2, int(med_win_s * fps))
    med = np.full(n, np.nan)
    for i in range(n):
        seg = value_raw[max(0, i - mw):i + mw + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= max(3, mw // 2):
            med[i] = np.median(seg)
    good = ~np.isnan(value_raw) & ~np.isnan(med) & (np.abs(value_raw - med) <= jump_units)

    # 3. label = light smoothing of good readings; short gaps interpolated
    label = np.full(n, np.nan)
    source = np.array(["rejected"] * n, dtype=object)
    gi = np.nonzero(good)[0]
    sw = max(1, int(0.12 * fps))
    for i in gi:
        seg = value_raw[max(0, i - sw):i + sw + 1]
        gseg = good[max(0, i - sw):i + sw + 1]
        label[i] = seg[gseg].mean()
        source[i] = "measured"
    maxgap = int(max_fill_s * fps)
    for a, b in zip(gi[:-1], gi[1:]):
        if 1 < b - a <= maxgap + 1 and abs(label[b] - label[a]) <= jump_units:
            for j in range(a + 1, b):
                t = (j - a) / (b - a)
                label[j] = (1 - t) * label[a] + t * label[b]
                source[j] = "interpolated"
    # 4. drop short isolated islands of labels (not trustworthy on their own)
    min_run = max(3, int(0.4 * fps))
    has = ~np.isnan(label)
    i = 0
    while i < n:
        if has[i]:
            j = i
            while j + 1 < n and has[j + 1]:
                j += 1
            if j - i + 1 < min_run:
                label[i:j + 1] = np.nan
                source[i:j + 1] = "rejected"
            i = j + 1
        else:
            i += 1
    # 5. a sudden level change is not physical (the needle moves slowly):
    #    split there and drop the pieces that are too short to trust
    li = np.nonzero(~np.isnan(label))[0]
    if len(li) > 1:
        cuts = [0] + [q + 1 for q in range(len(li) - 1)
                      if abs(label[li[q + 1]] - label[li[q]]) > 4] + [len(li)]
        if len(cuts) > 2:
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a < 2.0 * fps:
                    label[li[a:b]] = np.nan
                    source[li[a:b]] = "rejected"
    df["value_raw"], df["label"], df["source"] = value_raw, label, source
    return df



# ================================================================ STAGE 2
# Registration to a straight-on reference dial (undoes oblique-view stretch)
SIZE = 2 * RN + 40
CEN = np.array([SIZE / 2, SIZE / 2])
_yy, _xx = np.mgrid[:SIZE, :SIZE]
_RR = np.hypot(_xx - CEN[0], _yy - CEN[1])
_ANG = np.degrees(np.arctan2(_xx - CEN[0], -(_yy - CEN[1]))) % 360


def needle_mask(a):
    """Pixels covered by the needle, tail and hub (a = needle - reference)."""
    d = np.abs((_ANG - a + 180) % 360 - 180)
    d2 = np.abs((_ANG - a) % 360 - 180)
    return (d < 8) | (d2 < 10) | (_RR < 0.12 * RN)


def window_templates(path, df):
    """Needle-free median dial image (canonical pose: hub centred, orange band
    at 12 o'clock) for each window of measured frames."""
    d = df[(df.source == "measured") & df.M.notna() & df.hub.notna()]
    need = dict(zip(d.i, zip(d.M, d.hub, d.phi_ref, d.needle)))
    cap = cv2.VideoCapture(path)
    out, cur, acc, fi = {}, None, [], -1
    last = max(need) if need else -1
    while fi < last:
        ok, fr = cap.read()
        fi += 1
        if not ok:
            break
        if fi not in need:
            continue
        w = fi // WIN
        if w != cur and acc:
            with np.errstate(all="ignore"):
                out[cur] = np.nanmedian(np.stack(acc), 0)
            acc = []
        cur = w
        if len(acc) >= 25:
            continue
        M, hub, phi, nd = need[fi]
        img = white_balance(warp(fr, M))
        t = np.radians(-phi)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        A = np.hstack([R, (CEN - R @ hub)[:, None]])
        c = cv2.warpAffine(img, A, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        c[needle_mask((nd - phi) % 360)] = np.nan
        acc.append(c)
    if acc:
        with np.errstate(all="ignore"):
            out[cur] = np.nanmedian(np.stack(acc), 0)
    cap.release()
    return out


def feat(img):
    """Lighting-tolerant feature image: colourfulness + dark print."""
    im = np.nan_to_num(img, nan=200).clip(0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = np.clip(cv2.GaussianBlur(gray, (0, 0), 12) - gray, 0, 80)
    return cv2.GaussianBlur(hsv[..., 1] * 0.6 + dark * 2.0, (0, 0), 1.5)


def register(tpl, ref_f):
    """Affine W (reference coords -> window coords) and its correlation."""
    f = feat(tpl)
    mask = ((~np.isnan(tpl).any(2)) & (_RR < 0.95 * RN) & (_RR > 0.15 * RN)).astype(np.uint8) * 255
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(
            ref_f, f, W, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), mask, 5)
    except cv2.error:
        return None, 0.0
    return W, cc


def corrected_values(df, tpls, ref_f):
    """Needle value read against the reference scale, per frame."""
    reg = {w: register(t, ref_f) for w, t in tpls.items()}
    good = {w: W for w, (W, cc) in reg.items() if W is not None and cc > 0.3}
    n = len(df)
    val, Wrow = np.full(n, np.nan), [None] * n
    if not good:
        return val, Wrow
    ws = np.array(sorted(good))
    Wa = np.array([good[w] for w in ws], float)
    Wm = np.array([np.median(Wa[max(0, k - 4):k + 5], 0) for k in range(len(ws))])
    centres = (ws + 0.5) * WIN
    for r, (i, nd, phi) in enumerate(zip(df.i, df.needle, df.phi_ref)):
        if np.isnan(nd) or np.isnan(phi):
            continue
        if i < centres[0] - 1.5 * WIN or i > centres[-1] + 1.5 * WIN:
            continue
        k = int(np.searchsorted(centres, i))
        if k == 0:
            W = Wm[0]
        elif k >= len(ws):
            W = Wm[-1]
        else:
            if centres[k] - centres[k - 1] > 16 * WIN:
                continue
            t = (i - centres[k - 1]) / (centres[k] - centres[k - 1])
            W = (1 - t) * Wm[k - 1] + t * Wm[k]
        a = np.radians(nd - phi)
        tip = CEN + 0.8 * RN * np.array([np.sin(a), -np.cos(a)])
        p = np.linalg.solve(W[:, :2], tip - W[:, 2]) - CEN
        val[r] = float(angle_to_value(np.degrees(np.arctan2(p[0], -p[1])) % 360, 0.0))
        Wrow[r] = W
    return val, Wrow


# ================================================================ DRAWING
def annotate(fr, r, M, hub, W, S=2):
    """Annotated dial: pink = predicted scale, green = marker edges
    (60, 70, 80, 95), cyan = labelled needle direction, red = label."""
    d = cv2.resize(warp(fr, M), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    t = np.radians(r["phi_ref"])
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    def pt(val, rad):
        a = np.radians((val - ORANGE_MID_VALUE) * DEG_PER_UNIT)
        p = CEN + rad * RN * np.array([np.sin(a), -np.cos(a)])
        q = R @ (W[:, :2] @ p + W[:, 2] - CEN) + hub
        return (int(S * q[0]), int(S * q[1]))

    for v in range(0, 101, 10):
        cv2.line(d, pt(v, 0.86), pt(v, 0.97), (255, 0, 255), 2)
        cv2.putText(d, str(v), pt(v, 1.05), 0, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
    for v in (60, 70, 80, 95):
        cv2.line(d, pt(v, 0.55), pt(v, 0.74), (0, 255, 0), 2)
    if not np.isnan(r["label"]):
        cv2.line(d, pt(r["label"], 0.0), pt(r["label"], 0.9), (255, 255, 0), 1)
        txt = f"{r['label']:.1f}" + ("" if r["source"] == "measured" else " (interp)")
    else:
        txt = "rejected"
    cv2.putText(d, txt, (10, 34), 0, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
    return d


def sample_sheet(path, df, out_path, tile=400):
    """Two start, two middle and two end labelled frames, annotated."""
    lab = df[df.label.notna()]
    n = len(lab)
    if n < 30:
        return
    pick = [0, 12, n // 2 - 6, n // 2 + 6, n - 13, n - 1]
    names = ["start", "start", "middle", "middle", "end", "end"]
    want = dict(zip(lab.i.iloc[pick].tolist(), names))
    dfi = df.set_index("i")
    near = dfi[dfi.M.notna() & dfi.hub.notna() & dfi.W.notna()]
    if len(near) == 0:
        return
    cap = cv2.VideoCapture(path)
    tiles, fi = [], -1
    while fi < max(want):
        ok, fr = cap.read()
        fi += 1
        if not ok:
            break
        if fi not in want:
            continue
        r = dfi.loc[fi]
        M, hub, W = r["M"], r["hub"], r["W"]
        if M is None or not isinstance(hub, np.ndarray) or W is None:
            j = near.index[np.argmin(np.abs(near.index - fi))]
            M, hub, W = near.loc[j, "M"], near.loc[j, "hub"], near.loc[j, "W"]
        a = cv2.resize(annotate(fr, r, M, hub, W), (tile, tile))
        cv2.putText(a, f"frame {fi}", (8, tile - 10), 0, 0.55, (255, 255, 255), 2)
        cv2.putText(a, want[fi], (tile - 100, 30), 0, 0.7, (255, 255, 255), 2)
        tiles.append(a)
    cap.release()
    if tiles:
        cv2.imwrite(out_path, np.hstack(tiles))


# ================================================================ PIPELINE
def _measure_chunk(args):
    path, lo, hi = args
    cap = cv2.VideoCapture(path)
    for _ in range(lo):                       # exact positioning (no seeking)
        cap.grab()
    rows = []
    for i in range(lo, hi):
        ok, fr = cap.read()
        if not ok:
            break
        m = measure(fr)
        m["i"] = i
        rows.append(m)
    cap.release()
    return rows


def label_video(path, trim_start=0, trim_end=0, ref_f=None, pool=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    lo, hi = int(trim_start * fps), n - int(trim_end * fps)
    jobs = [(path, a, min(a + 100, hi)) for a in range(lo, hi, 100)]
    res = pool.map(_measure_chunk, jobs) if pool else map(_measure_chunk, jobs)
    df = pd.DataFrame([r for rs in res for r in rs]).sort_values("i").reset_index(drop=True)
    if "blobs" not in df:
        df["blobs"] = None
    for c in ("M", "hub"):
        df[c] = df[c].where(df[c].notna(), None)

    df = temporal(df, fps)                                   # first-pass labels
    tpls = window_templates(path, df)
    val, Wrow = corrected_values(df, tpls, ref_f)            # perspective-corrected
    df = filter_labels(df.drop(columns=["value_raw", "label", "source"]), val, fps)
    df["W"] = Wrow

    Mc = np.full((len(df), 6), np.nan)
    for r, M in enumerate(df.M):
        if M is not None:
            Mc[r] = np.asarray(M).ravel()
    Mc = pd.DataFrame(Mc).interpolate(limit=15, limit_direction="both").to_numpy()
    out = pd.DataFrame({
        "video": os.path.basename(path), "frame": df.i.values,
        "time_s": np.round(df.i.values / fps, 3),
        "label": np.round(df.label.values, 2), "source": df.source.values,
        "raw_reading": np.round(df.value_raw.values, 2)})
    for k, nm in enumerate(["m00", "m01", "m02", "m10", "m11", "m12"]):
        out[nm] = np.round(Mc[:, k], 5)
    return df, out


def main():
    vids = [(p, 0, 0) for p in sys.argv[1:]] or VIDEOS
    ref = cv2.imread(REFERENCE)
    if ref is None:
        sys.exit(f"reference_dial.png not found next to the script ({REFERENCE})")
    ref_f = feat(ref.astype(np.float32))
    out_dir = OUT_DIR or os.path.join(os.path.dirname(os.path.abspath(vids[0][0])), "labels")
    os.makedirs(out_dir, exist_ok=True)
    allrows = []
    with Pool(WORKERS) as pool:
        for path, t0, t1 in vids:
            name = os.path.splitext(os.path.basename(path))[0]
            df, out = label_video(path, t0, t1, ref_f, pool)
            out.to_csv(os.path.join(out_dir, f"labels_{name}.csv"), index=False)
            sample_sheet(path, df, os.path.join(out_dir, f"samples_{name}.jpg"))
            allrows.append(out)
            c = out.source.value_counts()
            lab = out.label.dropna()
            rng = f"{lab.min():.1f}..{lab.max():.1f}" if len(lab) else "-"
            print(f"{name}: frames {len(out)}  measured {c.get('measured', 0)}  "
                  f"interpolated {c.get('interpolated', 0)}  rejected {c.get('rejected', 0)}  "
                  f"label range {rng}", flush=True)
    pd.concat(allrows).to_csv(os.path.join(out_dir, "labels_all.csv"), index=False)
    print("Saved to", out_dir)


if __name__ == "__main__":
    main()
