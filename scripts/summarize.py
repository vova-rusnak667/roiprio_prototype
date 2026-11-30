"""Зведення результатів експериментів у показники таблиць і рисунків розділу 3.

Запуск з кореня проєкту:
    python scripts/summarize.py            # тестова вибірка
    python scripts/summarize.py val        # валідаційна вибірка
Результат друкується в консоль і зберігається в results/summary_<split>.txt.
"""
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES, ART = ROOT / "results", ROOT / "artifacts"
SCORERS = {"proposed": "Запропонований метод", "saliency": "Лише виразність",
           "color": "Лише хроматична аномалія", "random": "Випадковий порядок"}


def report(split):
    im = pd.read_csv(RES / f"{split}_images.csv")
    cov = pd.read_csv(RES / f"{split}_coverage.csv")
    part = pd.read_csv(RES / f"{split}_partition.csv")
    pos, neg = im[im.n_wounds > 0], im[im.n_wounds == 0]
    print(f"Вибірка {split}: {len(im)} кадрів, з ураженнями {len(pos)}, без уражень {len(neg)}, "
          f"уражень {int(im.n_wounds.sum())}, скелет знайдено {im.pose.mean():.1%}")

    print("\nТабл. 3.2 – узгодженість анатомічного поділу з розміткою ATR (IoU)")
    allg = part.groupby("group").iou.mean()
    poseg = part[part.pose].groupby("group").iou.mean()
    for g in ("голова", "тулуб", "руки", "ноги"):
        print(f"  {g:8s} усі кадри {allg[g]:.3f}   кадри зі скелетом {poseg[g]:.3f}")
    print(f"  середнє   {allg.mean():.3f}   {poseg.mean():.3f}")

    print("\nТабл. 3.3 – коефіцієнти моделі інформативності")
    m = json.load(open(ART / "informativeness.json", encoding="utf8"))
    for f, c in sorted(zip(m["features"], m["coef"]), key=lambda t: -t[1]):
        print(f"  {f:10s} {c:+.3f}")

    tau = RES / "val_tau.csv"
    if tau.exists():
        print("\nТабл. 3.4 – калібрування порогу tau (валідаційна вибірка)")
        print(pd.read_csv(tau).to_string(index=False))

    cp = cov[cov.n_wounds > 0]
    print("\nРис. 3.4 – покриття уражень залежно від бюджету площі")
    curves = {sc: cp[cp.scorer == sc].groupby("budget")["cov"].mean() for sc in SCORERS}
    print(pd.DataFrame(curves).round(3).rename(columns=SCORERS).to_string())

    print("\nТабл. 3.5 – якість ранжування за бюджету 20 % площі постаті")
    order = list(SCORERS) + [k for k in cov.scorer.unique() if k.startswith("без")]
    for sc in order:
        sub = cp[(cp.scorer == sc) & (cp.budget == 0.2)]
        h = sub.hit
        print(f"  {SCORERS.get(sc, 'Метод ' + sc):34s} покриття {sub['cov'].mean():.3f}  "
              f"Hit@1 {(h == 1).mean():.3f}  Hit@3 {(h <= 3).mean():.3f}  "
              f"MRR {(1.0 / h).fillna(0).mean():.3f}")
    print(f"  клінічна вага: nDCG@5 {pos.ndcg_prior.mean():.3f} (з вагою) / "
          f"{pos.ndcg_noprior.mean():.3f} (без ваги); Hit@1 {(pos.hit_prior == 1).mean():.3f} / "
          f"{(pos.hit_noprior == 1).mean():.3f}")

    print("\nТабл. 3.6 – точність аналізу в двох режимах")
    dice_img = {}
    for t, name in (("full", "Повний аналіз кадру"), ("roi", "Аналіз відібраних ROI")):
        tp, fp, fn = im[f"{t}_tp"].sum(), im[f"{t}_fp"].sum(), im[f"{t}_fn"].sum()
        d = 2 * pos[f"{t}_tp"] / (2 * pos[f"{t}_tp"] + pos[f"{t}_fp"] + pos[f"{t}_fn"]).clip(lower=1)
        dice_img[t] = d.values
        fa = ((neg[f"{t}_fp_person"] + neg[f"{t}_fp_bg"]) > 0).mean()
        print(f"  {name:22s} P {tp / (tp + fp):.3f}  R {tp / (tp + fn):.3f}  "
              f"Dice {2 * tp / (2 * tp + fp + fn):.3f}  Dice(кадри) {d.mean():.3f}  "
              f"виявлено {int(im[f'{t}_det'].sum())}/{int(im.n_wounds.sum())} "
              f"({im[f'{t}_det'].sum() / im.n_wounds.sum():.1%})  хибні тривоги {fa:.1%}")
    print(f"  Вілкоксон (Dice по кадрах): p = {stats.wilcoxon(dice_img['roi'], dice_img['full']).pvalue:.3f}")
    print(f"  покриття уражень адаптивним відбором {pos.cov_adaptive.mean():.3f}, "
          f"ROI на кадр {im.n_rois.mean():.1f}, оброблено {im.processed_frac.mean():.1%} кадру")

    print("\nТабл. 3.7 і рис. 3.5 – середній час обробки кадру, мс")
    for k in ("t_perception", "t_partition", "t_features", "t_ranking", "t_select", "t_roi_an", "t_full"):
        print(f"  {k:13s} {1e3 * im[k].mean():8.1f}")
    roi_total = im.t_select + im.t_roi_an
    print(f"  разом ROI     {1e3 * roi_total.mean():8.1f}")
    print(f"  прискорення   {im.t_full.mean() / roi_total.mean():.2f} (медіана по кадрах "
          f"{np.median(im.t_full / roi_total):.2f}), Вілкоксон p = "
          f"{stats.wilcoxon(im.t_full, roi_total).pvalue:.1e}")

    rs = RES / "resolution.csv"
    if rs.exists():
        print("\nРис. 3.6 – залежність часу від роздільної здатності, с")
        r = pd.read_csv(rs).groupby("factor")[["mpix", "t_sel", "t_roi", "t_full"]].mean()
        print(r.round(3).to_string())


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(split)
    text = buf.getvalue()
    print(text, end="")
    (RES / f"summary_{split}.txt").write_text(text, encoding="utf8")
