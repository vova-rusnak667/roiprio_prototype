"""Інтерфейс командного рядка прототипу.

Приклад:
    python -m roiprio analyze victim.jpg --out report --db roiprio.db
    python -m roiprio analyze victim.jpg --out report --full
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import cv2

from . import config as C
from .analyzer import InjuryAnalyzer
from .pipeline import Prioritizer
from .storage import Storage
from .visualize import report_panel

ART = C.ART_DIR


def analyze(args):
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Не вдалося прочитати зображення: {args.image}")
    img = img[:, :, ::-1].copy()
    params = C.MethodParams(tau=args.tau)
    pr = Prioritizer(ART / "informativeness.json", params)
    an = InjuryAnalyzer.load(ART / "analyzer.pkl")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # прогрів моделей, щоб час першого запуску не спотворював вимірювання
    pr.perception(np.zeros((256, 256, 3), np.uint8))
    an.probability(np.zeros((112, 112, 3), np.uint8))
    t0 = time.perf_counter()
    d = pr.run(img, budget=args.budget)
    t_sel = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob, frac = an.probability(img, None if args.full else d["rois"])
    pred = an.segment(prob)
    t_an = time.perf_counter() - t0
    n, lab, st, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), 8)
    findings = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        cy, cx = y + h // 2, x + w // 2
        rank = next((r.rank for r in d["rois"] if r.x0 <= cx < r.x1 and r.y0 <= cy < r.y1), None)
        findings.append((int(x), int(y), int(x + w), int(y + h), int(area),
                         float(prob[lab == i].mean()), rank))
    report_panel(img, d, pred, out / "report.png")
    result = {"image": args.image, "mode": "full" if args.full else "roi",
              "t_selection_ms": round(t_sel * 1e3, 1), "t_analysis_ms": round(t_an * 1e3, 1),
              "processed_frac": round(frac, 3), "pose_found": d["kps"] is not None,
              "rois": [r.to_dict() for r in d["rois"]],
              "findings": [dict(zip(("x0", "y0", "x1", "y1", "area_px", "mean_prob", "roi_rank"), f))
                           for f in findings]}
    with open(out / "result.json", "w", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    if args.db:
        db = Storage(args.db)
        cid = db.add_case(args.image, img.shape, result["mode"], t_sel, t_an, frac,
                          d["kps"] is not None)
        reg_rows = []
        for ri in np.unique(d["cf"]["region"]):
            m = d["cf"]["region"] == ri
            reg_rows.append((int(ri), C.REGIONS[ri], int(m.sum()), float(d["prob"][m].max())))
        db.add_regions(cid, reg_rows)
        db.add_rois(cid, d["rois"])
        db.add_findings(cid, findings)
        db.commit()
    print(f"ROI: {len(d['rois'])}, оброблено {frac:.1%} кадру, "
          f"селекція {t_sel*1e3:.0f} мс, аналіз {t_an*1e3:.0f} мс, знахідок: {len(findings)}")
    for r in d["rois"][:5]:
        print(f"  {r.rank}. {r.region:28s} пріоритет {r.priority:.2f}  [{r.x0},{r.y0},{r.x1},{r.y1}]")


def main():
    ap = argparse.ArgumentParser(prog="roiprio", description="Пріоритизація ділянок зображення")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="аналіз одного зображення")
    a.add_argument("image")
    a.add_argument("--out", default="report")
    a.add_argument("--db", default=None)
    a.add_argument("--budget", type=float, default=None, help="фіксована частка площі постаті")
    a.add_argument("--tau", type=float, default=C.MethodParams.tau)
    a.add_argument("--full", action="store_true", help="аналіз усього кадру без селекції")
    args = ap.parse_args()
    if args.cmd == "analyze":
        analyze(args)


if __name__ == "__main__":
    main()
