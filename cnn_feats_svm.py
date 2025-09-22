# src/iris/cnn_feats_svm.py
"""
Iris CNN-features baseline:
 - Detect (pupil/iris) -> Rubber-sheet normalize (same as before)
 - ResNet18 pretrained features (512-D) + LinearSVC classifier
 - Train: angular roll augmentation; Test: roll-averaged embeddings
 - Closed-set identification with image-disjoint split per identity
"""

import os, glob, json, cv2, math, numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =======================
# Config (tweak here)
# =======================
K_PERSONS       = 300     # 0 = all persons
MAX_PER_PERSON  = 0       # 0 = all images/person
EYE_FILTER      = "L"     # "L", "R", or None

# Rubber-sheet size
RAD_RES, ANG_RES = 64, 360

# Hough (CASIA)
DP, MINDIST = 1.2, 30
PUPIL_P2, IRIS_P2 = 18, 26

# Angular roll (columns)
TRAIN_SHIFTS = [-6, 0, 6]
TEST_SHIFTS  = [-4, 0, 4]

# CNN input
IMG_SIZE      = 224
BATCH_SIZE    = 32
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

# Cache normalized strips (speeds up repeated runs)
CACHE_DIR = Path("cache/normalized")
OUT_DIR   = Path("results/iris"); OUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_JSON = OUT_DIR / "metrics_cnn.json"
REPORT_TXT   = OUT_DIR / "classification_report_cnn.txt"

# =======================
# Detection & normalize
# =======================
def clahe_gray(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(2.0,(8,8)).apply(g)

def hough(gray, minR, maxR, p1=120, p2=20):
    edges = cv2.Canny(cv2.medianBlur(gray,5), 50, 150)
    cs = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=DP, minDist=MINDIST,
                          param1=p1, param2=p2, minRadius=minR, maxRadius=maxR)
    if cs is None: return None
    return np.array(np.around(cs[0]), dtype=np.int32)

def find_pupil_iris(img_bgr):
    g = clahe_gray(img_bgr); H, W = g.shape
    pupils = hough(g, int(0.03*min(H,W)), int(0.15*min(H,W)), p1=120, p2=PUPIL_P2)
    if pupils is None: return None, None
    best_p, best_mean = None, 255.0
    for (x,y,r) in pupils:
        x,y,r = int(x),int(y),int(r)
        y1,y2 = max(0,y-r), min(H,y+r); x1,x2 = max(0,x-r), min(W,x+r)
        patch = g[y1:y2, x1:x2]
        yy,xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
        mask = (yy - r)**2 + (xx - r)**2 <= r*r
        if mask.any():
            m = float(patch[mask].mean())
            if m < best_mean: best_mean, best_p = m, (x,y,r)
    if best_p is None: return None, None

    x0,y0,rp = best_p
    irises = hough(g, int(rp*2), int(0.55*min(H,W)), p1=180, p2=IRIS_P2)
    if irises is None: return best_p, None

    best_i, best_d = None, 1e18
    for (x,y,r) in irises:
        x,y,r = int(x),int(y),int(r)
        if r <= int(1.5*rp): continue
        dx, dy = x - x0, y - y0
        d = dx*dx + dy*dy
        if d < best_d: best_d, best_i = d, (x,y,r)
    return best_p, best_i

def rubber_sheet(gray, pupil, iris, rad_res=RAD_RES, ang_res=ANG_RES):
    if pupil is None or iris is None: return None, None
    xp, yp, rp = pupil; xi, yi, ri = iris
    theta = np.linspace(0, 2*np.pi, ang_res, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    px, py = xp + rp*ct, yp + rp*st
    ix, iy = xi + ri*ct, yi + ri*st
    r = np.linspace(0, 1, rad_res)[:, None]
    xmap = (r*(ix - px) + px).astype(np.float32)
    ymap = (r*(iy - py) + py).astype(np.float32)
    norm = cv2.remap(gray, xmap, ymap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mask = np.ones_like(norm, np.uint8)
    cut = int(0.12 * rad_res)
    if cut > 0:
        mask[:cut,:] = 0; mask[-cut:,:] = 0
    mask[norm > np.percentile(norm, 99.5)] = 0
    return norm, mask

def ensure_cached_norm(fp):
    """Return path to cached normalized PNG (grayscale 0..255, masked zeros)."""
    person = Path(fp).parent.name
    out_dir = CACHE_DIR / person
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fp = out_dir / (Path(fp).stem + ".png")
    if out_fp.exists():
        return str(out_fp)

    img = cv2.imread(fp)
    if img is None:
        return None
    pupil, iris = find_pupil_iris(img)
    if pupil is None or iris is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    norm, mask = rubber_sheet(gray, pupil, iris)
    if norm is None:
        return None
    # zero out masked areas
    norm8 = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    norm8[mask == 0] = 0
    cv2.imwrite(str(out_fp), norm8)
    return str(out_fp)

# =======================
# CNN feature extractor
# =======================
def get_resnet18_embedder(device=DEVICE):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    body = nn.Sequential(*(list(m.children())[:-1]))  # drop FC -> (B,512,1,1)
    body.eval().to(device)
    return body

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def prep_tensor_from_gray(gray8):
    """gray8: (H,W) uint8 -> 3x224x224 float tensor normalized to ImageNet."""
    img = cv2.resize(gray8, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img3 = np.stack([img, img, img], axis=-1)  # HWC
    img3 = (img3 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(img3, (0,1,2))  # HWC -> HWC (noop) just clarity
    chw = np.transpose(chw, (2,0,1))   # HWC -> CHW
    return torch.from_numpy(chw)

def embed_batch(embedder, imgs_u8):
    """imgs_u8: list of gray uint8 images -> (N,512) float numpy"""
    xs = torch.stack([prep_tensor_from_gray(im) for im in imgs_u8], dim=0).to(DEVICE)
    with torch.inference_mode():
        feats = embedder(xs).squeeze(-1).squeeze(-1)  # (N,512,1,1) -> (N,512)
    # L2 normalize embeddings
    feats = torch.nn.functional.normalize(feats, p=2, dim=1)
    return feats.cpu().numpy().astype(np.float32)

def roll_cols(a, k):
    return np.roll(a, shift=int(k), axis=1)

# =======================
# Main
# =======================
def main():
    # File list
    paths = sorted(glob.glob("data/iris/*/*.jpg"))
    if EYE_FILTER:
        paths = [p for p in paths if EYE_FILTER.upper() in Path(p).name.upper()]
    persons = sorted({Path(p).parent.name for p in paths})
    print(f"[CNN] Found {len(paths)} images across {len(persons)} persons (eye={EYE_FILTER})")
    if len(persons) < 2:
        print("Need at least 2 persons."); return

    # Optional subsetting
    if K_PERSONS and K_PERSONS > 0:
        keep = set(persons[:K_PERSONS])
        paths = [p for p in paths if Path(p).parent.name in keep]
        persons = sorted(list(keep))
        print(f"Subsetting to {len(persons)} persons. New image count: {len(paths)}")
    if MAX_PER_PERSON and MAX_PER_PERSON > 0:
        grouped = {}
        for p in paths: grouped.setdefault(Path(p).parent.name, []).append(p)
        paths = []
        for pid, lst in grouped.items():
            paths.extend(sorted(lst)[:MAX_PER_PERSON])
        print(f"Limiting to {MAX_PER_PERSON} images/person. New image count: {len(paths)}")

    # Cache normalized images
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached, labels, skipped = [], [], 0
    for fp in paths:
        cp = ensure_cached_norm(fp)
        if cp is None:
            skipped += 1
            continue
        cached.append(cp)
        labels.append(Path(fp).parent.name)
    labels = np.array(labels)
    print(f"Cached normalized: {len(cached)} | Skipped: {skipped}")
    if len(cached) < 4:
        print("Not enough cached images to proceed."); return

    # Image-disjoint split within each identity (75/25)
    rng = np.random.RandomState(42)
    train_idx, test_idx = [], []
    for person in np.unique(labels):
        idxs = np.where(labels == person)[0]
        if len(idxs) < 2: continue
        n = len(idxs); n_test = max(1, int(round(0.25 * n)))
        idxs_sh = idxs.copy(); rng.shuffle(idxs_sh)
        test_idx.extend(idxs_sh[:n_test])
        train_idx.extend(idxs_sh[n_test:])
    train_idx = np.asarray(train_idx); test_idx = np.asarray(test_idx)
    ytr, yte = labels[train_idx], labels[test_idx]

    # Load embedder
    embedder = get_resnet18_embedder()

    # ---- Build TRAIN embeddings with roll augmentation ----
    Xtr_list, ytr_list = [], []
    # Mini-batching for speed
    for k in TRAIN_SHIFTS:
        # gather a batch of rolled images
        batch_imgs = []
        batch_lbls = []
        for i in train_idx:
            im = cv2.imread(cached[i], cv2.IMREAD_GRAYSCALE)
            im = roll_cols(im, k)
            batch_imgs.append(im)
            batch_lbls.append(ytr[np.where(train_idx==i)[0][0]])
            # process in mini-batches
            if len(batch_imgs) == BATCH_SIZE:
                Xtr_list.append(embed_batch(embedder, batch_imgs))
                ytr_list.extend(batch_lbls)
                batch_imgs, batch_lbls = [], []
        if batch_imgs:
            Xtr_list.append(embed_batch(embedder, batch_imgs))
            ytr_list.extend(batch_lbls)
    Xtr = np.vstack(Xtr_list).astype(np.float32)
    ytr = np.array(ytr_list)
    print(f"Train embeddings: {Xtr.shape}")

    # ---- Build TEST embeddings with roll averaging ----
    # For each test image, embed multiple rolls then average
    Xte_list = []
    for i in test_idx:
        ims = [roll_cols(cv2.imread(cached[i], cv2.IMREAD_GRAYSCALE), k) for k in TEST_SHIFTS]
        # do in sub-batches
        feats = []
        for s in range(0, len(ims), BATCH_SIZE):
            feats.append(embed_batch(embedder, ims[s:s+BATCH_SIZE]))
        feats = np.vstack(feats)    # (S,512)
        Xte_list.append(feats.mean(axis=0))  # average over shifts
    Xte = np.vstack(Xte_list).astype(np.float32)
    print(f"Test embeddings: {Xte.shape}")

    # ---- Train classifier ----
    clf = LinearSVC(C=2.0, max_iter=20000)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    # ---- Metrics ----
    acc = float(accuracy_score(yte, pred))
    print(f"\n=== CNN FEATURES RESULTS (closed-set) ===\nAccuracy: {acc:.4f}\n")
    rep = classification_report(yte, pred, zero_division=0, output_dict=True)
    print("Macro avg:", {k: round(rep['macro avg'][k], 4) for k in ('precision','recall','f1-score')})
    print("Weighted avg:", {k: round(rep['weighted avg'][k], 4) for k in ('precision','recall','f1-score')})

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(classification_report(yte, pred, zero_division=0))
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": acc,
            "macro_avg": rep["macro avg"],
            "weighted_avg": rep["weighted avg"],
            "classes": int(len(np.unique(np.concatenate([ytr, yte])))),
            "images_train": int(len(train_idx)),
            "images_test": int(len(test_idx)),
            "config": {
                "K_PERSONS": K_PERSONS,
                "MAX_PER_PERSON": MAX_PER_PERSON,
                "EYE_FILTER": EYE_FILTER,
                "RAD_RES": RAD_RES,
                "ANG_RES": ANG_RES,
                "TRAIN_SHIFTS": TRAIN_SHIFTS,
                "TEST_SHIFTS": TEST_SHIFTS,
                "IMG_SIZE": IMG_SIZE,
                "BATCH_SIZE": BATCH_SIZE
            }
        }, f, indent=2)
    print(f"Saved report to {REPORT_TXT.resolve()}")
    print(f"Saved metrics to {METRICS_JSON.resolve()}")

if __name__ == "__main__":
    main()
