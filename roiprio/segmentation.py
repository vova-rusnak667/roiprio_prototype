"""Локалізація та сегментація постаті людини (MediaPipe Tasks)."""
import os
import numpy as np
import cv2

os.environ.setdefault("GLOG_minloglevel", "2")
import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mpt  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

from . import config as C  # noqa: E402


class BodyPerception:
    """Об'єднує багатокласову сегментацію постаті та оцінювання пози."""

    def __init__(self, seg_model=C.SEGMENTER_MODEL, pose_model=C.POSE_MODEL):
        self.segmenter = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(seg_model)),
                output_category_mask=True, output_confidence_masks=False))
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(pose_model)),
                num_poses=1, min_pose_detection_confidence=0.3,
                min_pose_presence_confidence=0.3))

    def __call__(self, rgb):
        """Повертає карту класів (H, W) і масив ключових точок (33, 3) або None."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        cat = self.segmenter.segment(image).category_mask.numpy_view()
        cat = np.asarray(cat).reshape(rgb.shape[:2]).astype(np.uint8)
        res = self.pose.detect(image)
        kps = None
        if res.pose_landmarks:
            h, w = rgb.shape[:2]
            kps = np.array([[p.x * w, p.y * h, p.visibility] for p in res.pose_landmarks[0]],
                           dtype=np.float32)
        return cat, kps


def person_and_skin(cat):
    """Маска постаті та маска відкритої шкіри із заповненими «дірками».

    Ураження часто класифікується сегментатором як одяг або аксесуар,
    тому порожнини всередині шкірної маски заповнюються морфологічно.
    """
    person = cat != C.SEG_BACKGROUND
    skin = (cat == C.SEG_BODY_SKIN) | (cat == C.SEG_FACE_SKIN)
    person = keep_largest(person)
    k = max(3, int(round(person.shape[0] / 60)) | 1)
    closed = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    filled = fill_holes(closed.astype(bool)) & person
    return person, filled


def keep_largest(mask, min_rel=0.15):
    """Залишає найбільшу зв'язну компоненту та сумірні з нею компоненти."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= areas.max() * min_rel)[0] + 1
    return np.isin(lab, keep)


def fill_holes(mask):
    """Заповнення внутрішніх порожнин бінарної маски."""
    m = mask.astype(np.uint8)
    h, w = m.shape
    flood = np.pad(m, 1).copy()
    ff = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 1)
    holes = flood[1:-1, 1:-1] == 0
    return mask | holes
