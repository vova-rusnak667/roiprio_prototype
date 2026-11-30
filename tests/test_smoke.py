"""Димові тести прототипу roiprio на прикладі examples/victim_05077.jpg.

Запуск з кореня проєкту:
    python -m unittest discover -s tests -v
"""
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from roiprio import config as C  # noqa: E402
from roiprio.analyzer import InjuryAnalyzer  # noqa: E402
from roiprio.features import FEATURE_NAMES  # noqa: E402
from roiprio.pipeline import Prioritizer  # noqa: E402
from roiprio.ranking import priority  # noqa: E402

IMAGE = ROOT / "examples" / "victim_05077.jpg"


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = cv2.imread(str(IMAGE))[:, :, ::-1].copy()
        cls.pr = Prioritizer(C.ART_DIR / "informativeness.json")
        cls.d = cls.pr.run(cls.img)

    def test_models_present(self):
        for f in ("selfie_multiclass.tflite", "pose_landmarker_full.task", "dinov2_small_int8.onnx"):
            self.assertTrue((C.MODELS_DIR / f).is_file(), f)

    def test_partition_and_features(self):
        d = self.d
        self.assertIsNotNone(d["kps"], "скелет не знайдено")
        self.assertEqual(d["cf"]["X"].shape[1], len(FEATURE_NAMES))
        self.assertGreater(len(d["cf"]["X"]), 50)
        regs = set(np.unique(d["regions"][d["person"]]).tolist())
        self.assertTrue(regs <= set(range(len(C.REGIONS))))

    def test_rois_ranked_and_inside_frame(self):
        H, W = self.img.shape[:2]
        rois = self.d["rois"]
        self.assertGreater(len(rois), 0)
        self.assertEqual([r.rank for r in rois], list(range(1, len(rois) + 1)))
        pr = [r.priority for r in rois]
        self.assertEqual(pr, sorted(pr, reverse=True))
        for r in rois:
            self.assertTrue(0 <= r.x0 < r.x1 <= W and 0 <= r.y0 < r.y1 <= H)
            self.assertIn(r.region, C.REGIONS)

    def test_priority_formula(self):
        p = np.array([0.8, 0.8], np.float32)
        reg = np.array([0, 11])
        out = priority(p, reg, 0.75)
        w = np.asarray(C.ANATOMICAL_WEIGHT)[reg]
        np.testing.assert_allclose(out, p * (0.75 + 0.25 * w), rtol=1e-6)

    def test_budget_limits_area(self):
        d = self.pr.run(self.img, budget=0.10)
        self.assertGreater(len(d["rois"]), 0)
        self.assertLessEqual(len(d["sel"]), len(self.d["cf"]["X"]))

    def test_analyzer_roi_subset_of_full(self):
        an = InjuryAnalyzer.load(C.ART_DIR / "analyzer.pkl")
        prob_roi, frac = an.probability(self.img, self.d["rois"])
        self.assertTrue(0.0 < frac < 1.0)
        self.assertEqual(prob_roi.shape, self.img.shape[:2])
        outside = np.ones(self.img.shape[:2], bool)
        for r in self.d["rois"]:
            outside[r.y0:r.y1, r.x0:r.x1] = False
        self.assertEqual(float(prob_roi[outside].max(initial=0.0)), 0.0)


class TestCLI(unittest.TestCase):
    def test_cli_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, db = Path(tmp) / "report", Path(tmp) / "roiprio.db"
            r = subprocess.run([sys.executable, "-m", "roiprio", "analyze", str(IMAGE),
                                "--out", str(out), "--db", str(db)],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((out / "report.png").is_file())
            res = json.load(open(out / "result.json", encoding="utf8"))
            self.assertEqual(res["mode"], "roi")
            self.assertGreater(len(res["rois"]), 0)
            con = sqlite3.connect(db)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM cases").fetchone()[0], 1)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM rois").fetchone()[0], len(res["rois"]))
            con.close()


if __name__ == "__main__":
    unittest.main()
