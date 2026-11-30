"""Візуалізація результатів: анатомічна карта, теплова карта, ранжовані ROI."""
import numpy as np
import cv2

from .anatomy import skeleton_segments, _pose_valid

PALETTE = np.array([
    [230, 25, 75], [245, 130, 48], [255, 225, 25], [210, 245, 60], [60, 180, 75],
    [70, 240, 240], [0, 130, 200], [145, 30, 180], [240, 50, 230], [128, 128, 0],
    [170, 110, 40], [0, 0, 128]], np.uint8)


def region_overlay(work, regions, kps=None, alpha=0.55):
    out = work.copy()
    m = regions >= 0
    out[m] = (alpha * PALETTE[regions[m]] + (1 - alpha) * work[m]).astype(np.uint8)
    if kps is not None and _pose_valid(kps):
        for a, b, _ in skeleton_segments(kps):
            cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 255, 255), 2)
            cv2.circle(out, tuple(int(v) for v in a), 3, (0, 0, 0), -1)
    return out


def heat_overlay(work, cf, prob, person):
    s = cf["s"]
    heat = np.zeros(work.shape[:2], np.float32)
    for (x0, y0, x1, y1), v in zip(cf["boxes"], prob):
        heat[y0:y1, x0:x1] = v
    heat = cv2.GaussianBlur(heat, (0, 0), s / 3)
    cm = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    out = work.copy()
    m = person
    out[m] = (0.55 * cm[m] + 0.45 * work[m]).astype(np.uint8)
    return out


def draw_rois(img, rois, color=(255, 255, 0), top=None):
    out = img.copy()
    th = max(2, img.shape[0] // 400)
    for r in rois[:top] if top else rois:
        cv2.rectangle(out, (r.x0, r.y0), (r.x1, r.y1), color, th)
        label = str(r.rank)
        fs = img.shape[0] / 900
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(out, (r.x0, max(0, r.y0 - tht - 8)), (r.x0 + tw + 8, r.y0), color, -1)
        cv2.putText(out, label, (r.x0 + 4, r.y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th)
    return out


def draw_mask(img, mask, color=(0, 255, 0), th=2):
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, th)
    return out


def report_panel(img, d, pred, path):
    """Зберігає звітну панель із чотирьох зображень (вихід інтерфейсу прототипу)."""
    H = 600
    work = d["work"]
    a = cv2.resize(img, (work.shape[1], H))
    b = region_overlay(work, d["regions"], d["kps"])
    c = heat_overlay(work, d["cf"], d["prob"], d["person"])
    e = draw_mask(draw_rois(img, d["rois"]), pred, (0, 255, 0), max(2, img.shape[0] // 400))
    e = cv2.resize(e, (work.shape[1], H))
    panel = np.hstack([np.pad(x, ((6, 6), (6, 6), (0, 0)), constant_values=255) for x in (a, b, c, e)])
    cv2.imwrite(str(path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    return panel
