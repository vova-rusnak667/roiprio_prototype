"""Формування напівсинтетичного набору зображень постраждалих.

Фрагменти реальних ран (набір FUSeg) переносяться на ділянки відкритої шкіри
постатей людей (набір ATR) методом пуассонівського змішування. Еталонні маски
уражень і анатомічна розмітка ATR зберігаються разом із зображенням.
"""
import io
import json
from pathlib import Path
import numpy as np
import cv2

from . import config as C

ATR_FACE, ATR_LLEG, ATR_RLEG, ATR_LARM, ATR_RARM = 11, 12, 13, 14, 15
LIMBS = (ATR_LLEG, ATR_RLEG, ATR_LARM, ATR_RARM)
UPSCALE = 2


def load_wound_patches(root, split, min_area=250):
    """Вирізає з кадрів FUSeg фрагменти з окремими ранами та їхні маски."""
    patches = []
    for f in sorted((Path(root) / split / "images").glob("*.png")):
        img = cv2.imread(str(f))[:, :, ::-1]
        m = cv2.imread(str(f).replace("images", "labels"), 0) > 127
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        for c in range(1, n):
            if st[c, cv2.CC_STAT_AREA] < min_area:
                continue
            x, y, w, h = st[c, :4]
            mg = int(0.2 * max(w, h)) + 4
            x0, y0 = max(0, x - mg), max(0, y - mg)
            x1, y1 = min(512, x + w + mg), min(512, y + h + mg)
            patches.append((img[y0:y1, x0:x1].copy(), (lab[y0:y1, x0:x1] == c), f.stem))
    return patches


def iter_atr(parquet_path, start, count, min_skin=0.035):
    """Перебирає зображення ATR з достатньою площею відкритих кінцівок."""
    import pyarrow.parquet as pq
    from PIL import Image
    pf = pq.ParquetFile(parquet_path)
    seen = got = 0
    for g in range(pf.num_row_groups):
        for row in pf.read_row_group(g).to_pylist():
            seen += 1
            if seen <= start:
                continue
            img = np.array(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
            msk = np.array(Image.open(io.BytesIO(row["mask"]["bytes"])))
            if np.isin(msk, LIMBS).mean() < min_skin:
                continue
            yield seen, img, msk
            got += 1
            if got >= count:
                return


def _place(patch, pmask, target_d, rng):
    """Масштабування, поворот і віддзеркалення фрагмента рани."""
    h, w = pmask.shape
    eq = 2 * np.sqrt(pmask.sum() / np.pi)
    k = target_d / max(eq, 1)
    nw, nh = max(8, int(w * k)), max(8, int(h * k))
    patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    pmask = cv2.resize(pmask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    ang = rng.uniform(0, 360)
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), ang, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    bw, bh = int(nh * s + nw * c) + 2, int(nh * c + nw * s) + 2
    M[0, 2] += bw / 2 - nw / 2
    M[1, 2] += bh / 2 - nh / 2
    patch = cv2.warpAffine(patch, M, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    pmask = cv2.warpAffine(pmask, M, (bw, bh), flags=cv2.INTER_NEAREST)
    if rng.random() < 0.5:
        patch, pmask = patch[:, ::-1].copy(), pmask[:, ::-1].copy()
    return patch, pmask.astype(bool)


def composite(img, parse, patches, rng, n_wounds):
    """Створює кадр із n_wounds ураженнями; повертає зображення, маску, опис уражень."""
    big = cv2.resize(img, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    par = cv2.resize(parse, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_NEAREST)
    H, W = par.shape
    gt = np.zeros((H, W), bool)
    wounds = []
    skin_all = np.isin(par, LIMBS + (ATR_FACE,))
    for _ in range(n_wounds):
        cls_pool = [c for c in LIMBS if (par == c).sum() > 2500]
        if (par == ATR_FACE).sum() > 4000 and rng.random() < 0.12:
            cls_pool = [ATR_FACE]
        if not cls_pool:
            break
        cls = int(rng.choice(cls_pool))
        region = (par == cls).astype(np.uint8)
        dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
        cand = np.argwhere(dist >= max(6, 0.35 * dist.max()))
        if len(cand) == 0:
            continue
        cy, cx = cand[rng.integers(len(cand))]
        width = 2 * dist[cy, cx]
        target = float(np.clip(rng.uniform(0.55, 1.25) * width, 22, 150))
        patch, pmask = _place(*patches[rng.integers(len(patches))][:2], target, rng)
        ph, pw = pmask.shape
        y0, x0 = int(cy - ph // 2), int(cx - pw // 2)
        if y0 < 2 or x0 < 2 or y0 + ph > H - 2 or x0 + pw > W - 2:
            continue
        local_skin = cv2.dilate(skin_all[y0:y0 + ph, x0:x0 + pw].astype(np.uint8), np.ones((5, 5)))
        wmask = pmask & (local_skin > 0)
        if wmask.sum() < 120:
            continue
        blend = cv2.dilate(wmask.astype(np.uint8), np.ones((7, 7), np.uint8)) * 255
        blend[[0, -1], :] = 0
        blend[:, [0, -1]] = 0
        src = np.zeros((ph, pw, 3), np.uint8)
        src[:] = patch
        dst = cv2.cvtColor(big, cv2.COLOR_RGB2BGR)
        center = (x0 + pw // 2, y0 + ph // 2)
        try:
            out = cv2.seamlessClone(cv2.cvtColor(src, cv2.COLOR_RGB2BGR), dst, blend, center,
                                    cv2.NORMAL_CLONE)
        except cv2.error:
            continue
        big = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        gt[y0:y0 + ph, x0:x0 + pw] |= wmask
        wounds.append({"atr_class": cls, "bbox": [x0, y0, x0 + pw, y0 + ph],
                       "area": int(wmask.sum())})
    return big, gt, par, wounds


def degrade(img, rng):
    """Імітація умов зйомки: гамма, розмиття, шум, JPEG-стиснення."""
    f = img.astype(np.float32) / 255.0
    f = np.power(f, rng.uniform(0.8, 1.25))
    if rng.random() < 0.5:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.2))
    f = f + rng.normal(0, rng.uniform(0, 0.012), f.shape)
    out = np.clip(f * 255, 0, 255).astype(np.uint8)
    q = int(rng.integers(70, 96))
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)


def build_split(out_dir, parquet, fuseg_root, fuseg_split, start, count, seed):
    rng = np.random.default_rng(seed)
    patches = load_wound_patches(fuseg_root, fuseg_split)
    out = Path(out_dir)
    for sub in ("images", "gt", "parse"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    meta = []
    for idx, img, msk in iter_atr(parquet, start, count):
        n = int(rng.choice([0, 1, 2, 3], p=[0.2, 0.45, 0.25, 0.10]))
        big, gt, par, wounds = composite(img, msk, patches, rng, n)
        big = degrade(big, rng)
        name = f"{idx:05d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), cv2.cvtColor(big, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / "gt" / f"{name}.png"), gt.astype(np.uint8) * 255)
        cv2.imwrite(str(out / "parse" / f"{name}.png"), par)
        meta.append({"name": name, "atr_index": idx, "wounds": wounds})
    with open(out / "meta.json", "w", encoding="utf8") as f:
        json.dump({"patches": len(patches), "items": meta}, f, indent=1)
    return len(patches), len(meta)


if __name__ == "__main__":
    import sys
    root = C.DATA_DIR
    pq_path = root / "atr" / "atr0.parquet"
    split = sys.argv[1]
    cfg = {"train": (0, 400, "train", 11), "val": (3000, 100, "train", 22),
           "test": (5000, 300, "validation", 33)}[split]
    print(split, build_split(root / "synth" / split, pq_path, root / "fuseg", cfg[2],
                             cfg[0], cfg[1], cfg[3]))
