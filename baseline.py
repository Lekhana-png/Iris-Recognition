# src/iris/baseline.py
"""
Iris baseline v2:
 - Detect (pupil/iris) -> Rubber-sheet normalize -> LBP histograms
 - χ²-kernel approximation + Linear SVM
 - One-eye filter (L/R) to reduce intra-class variation
 - Angular roll augmentation (train) + test-time voting (robust to rotation)
 - Headless plotting (Agg) so no Tcl/Tk GUI needed
"""

import os, glob, cv2, numpy as np, json
from pathlib import Path

# --- headless plotting ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from skimage.feature import local_binary_pattern

# =======================
# Config
# =======================
K_PERSONS       = 300     # 0 = all
MAX_PER_PERSON  = 0       # 0 = all
EYE_FILTER      = "L"     # "L", "R", or None

# LBP + normalization
RAD_RES, ANG_RES = 64, 360           # ↑ angular resolution
GRID             = (8, 6)            # ↑ angular blocks (8x6 -> 48 cells)
LBP_P, LBP_R     = 8, 1.0
LBP_BINS         = 59

# Hough (CASIA)
DP, MINDIST = 1.2, 30
PUPIL_P2, IRIS_P2 = 18, 26

# Angular roll (columns) for rotation robustness
TRAIN_SHIFTS = [-6, 0, 6]           # augment training
TEST_SHIFTS  = [-4, 0, 4]           # vote at test

# Output
OUT_DIR = Path("results/iris"); OUT_DIR.mkdir(parents=True, exist_ok=True)
CONF_PNG = OUT_DIR / "confusion_matrix.png"
REPORT_TXT = OUT_DIR / "classification_report.txt"
METRICS_JSON = OUT_DIR / "metrics.json"

# =======================
# Detection
# =======================
def clahe_gray(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(2.0, (8,8)).apply(g)

def hough(gray, minR, maxR, p1=120, p2=20):
    edges = cv2.Canny(cv2.medianBlur(gray,5), 50, 150)
    cs = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=DP, minDist=MINDIST,
                          param1=p1, param2=p2, minRadius=minR, maxRadius=maxR)
    if cs is None: return None
    return np.array(np.around(cs[0]), dtype=np.int32)  # avoid uint16 overflow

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
            if m < best_mean:
                best_mean, best_p = m, (x,y,r)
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

# =======================
# Rubber-sheet + LBP
# =======================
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

def lbp_features(norm, mask, P=LBP_P, R=LBP_R, grid=GRID, hist_bins=LBP_BINS):
    img8 = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    lbp = local_binary_pattern(img8, P, R, method="uniform")
    H,W = img8.shape; gh,gw = grid; bh,bw = H//gh, W//gw
    feats=[]
    for i in range(gh):
        for j in range(gw):
            ys,ye = i*bh,(i+1)*bh; xs,xe = j*bw,(j+1)*bw
            blk = lbp[ys:ye, xs:xe]; m = (mask[ys:ye, xs:xe] > 0)
            vals = blk[m]
            if vals.size==0: hist = np.zeros(hist_bins, np.float32)
            else: hist,_ = np.histogram(vals, bins=hist_bins, range=(0,hist_bins), density=True)
            feats.append(hist.astype(np.float32))
    return np.concatenate(feats)

def roll_cols(a, k):
    # roll angularly (columns) by k
    return np.roll(a, shift=int(k), axis=1)

def feats_for_shifts(norm, mask, shifts):
    feats = []
    for k in shifts:
        n2 = roll_cols(norm, k)
        m2 = roll_cols(mask, k)
        feats.append(lbp_features(n2, m2))
    return feats  # list of 1D arrays

# =======================
# Viz
# =======================
def save_confmat(cm, labels, path_png):
    n = len(labels)
    plt.figure(figsize=(7,6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("True")
    if n <= 50:
        plt.xticks(range(n), labels, rotation=45, ha="right", fontsize=6)
        plt.yticks(range(n), labels, fontsize=6)
        for i in range(n):
            for j in range(n):
                v = cm[i, j]
                if v: plt.text(j, i, str(v), ha="center", va="center", fontsize=5)
    else:
        plt.xticks([]); plt.yticks([])
    plt.tight_layout(); plt.savefig(path_png, dpi=150); plt.close()

# =======================
# Main
# =======================
def main():
    # Collect file list
    paths = sorted(glob.glob("data/iris/*/*.jpg"))
    if EYE_FILTER:
        paths = [p for p in paths if EYE_FILTER.upper() in Path(p).name.upper()]
    persons = sorted({Path(p).parent.name for p in paths})
    print(f"[Iris] Found {len(paths)} images across {len(persons)} persons (eye={EYE_FILTER})")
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

    # --------- PRECOMPUTE norms/masks for all images ----------
    norms, masks, labels = [], [], []
    skipped = 0
    for fp in paths:
        person = Path(fp).parent.name
        img = cv2.imread(fp)
        if img is None: skipped += 1; continue
        pupil, iris = find_pupil_iris(img)
        if pupil is None or iris is None: skipped += 1; continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        norm, mask = rubber_sheet(gray, pupil, iris)
        if norm is None: skipped += 1; continue
        norms.append(norm); masks.append(mask); labels.append(person)
    print(f"Samples OK: {len(norms)} | Skipped: {skipped}")
    if len(norms) < 4 or len(set(labels)) < 2:
        print("Not enough usable samples."); return

    labels = np.array(labels)

    # --------- IMAGE-DISJOINT SPLIT within each identity ----------
    rng = np.random.RandomState(42)
    train_idx, test_idx = [], []
    for person in np.unique(labels):
        idxs = np.where(labels == person)[0]
        if len(idxs) < 2: continue
        n = len(idxs); n_test = max(1, int(round(0.25 * n)))
        idxs_shuf = idxs.copy(); rng.shuffle(idxs_shuf)
        test_idx.extend(idxs_shuf[:n_test])
        train_idx.extend(idxs_shuf[n_test:])
    train_idx = np.asarray(train_idx); test_idx = np.asarray(test_idx)

    # --------- BUILD TRAIN FEATURES with roll augmentation ----------
    Xtr_list, ytr_list = [], []
    for i in train_idx:
        feats = feats_for_shifts(norms[i], masks[i], TRAIN_SHIFTS)
        Xtr_list.extend(feats)
        ytr_list.extend([labels[i]] * len(feats))
    Xtr = np.asarray(Xtr_list, np.float32)
    ytr = np.asarray(ytr_list)

    # --------- BUILD TEST FEATURES (per shift), we’ll vote later ----------
    # keep each sample's shifted features grouped
    Xte_grouped = [np.asarray(feats_for_shifts(norms[i], masks[i], TEST_SHIFTS), np.float32) for i in test_idx]
    yte = labels[test_idx]

    # --------- χ² + Linear SVM ----------
    pipe = make_pipeline(
        Normalizer(norm="l1"),
        AdditiveChi2Sampler(sample_steps=2, sample_interval=0.3),
        LinearSVC(C=2.0, max_iter=20000)
    )
    pipe.fit(Xtr, ytr)

    # --------- TEST-TIME VOTING over shifts ----------
    preds = []
    classes_ = None
    for F in Xte_grouped:  # shape (S, D) for S shifts
        # decision_function returns (S, C); sum scores across shifts and argmax
        scores = pipe.decision_function(F)
        if classes_ is None:
            # LinearSVC has .classes_ on the last step
            classes_ = pipe[-1].classes_
        if scores.ndim == 1:   # binary case shape (S,)
            # Convert to 2-class by stacking (+score, -score)
            scores = np.vstack([scores, -scores]).T
            # Guess class order is classes_ (2 entries)
        sum_scores = scores.sum(axis=0)
        pred_label = classes_[int(np.argmax(sum_scores))]
        preds.append(pred_label)
    preds = np.array(preds)

    # --------- Metrics ----------
    acc = float(accuracy_score(yte, preds))
    print(f"\n=== RESULTS (closed-set, roll-voted) ===\nAccuracy: {acc:.4f}\n")

    rep = classification_report(yte, preds, zero_division=0, output_dict=True)
    print("Macro avg:", {k: round(rep['macro avg'][k], 4) for k in ('precision','recall','f1-score')})
    print("Weighted avg:", {k: round(rep['weighted avg'][k], 4) for k in ('precision','recall','f1-score')})
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(classification_report(yte, preds, zero_division=0))
    print(f"Saved full classification report to: {REPORT_TXT.resolve()}")

    uniq = sorted(np.unique(np.concatenate([ytr, yte])))
    lbl2i = {lbl:i for i,lbl in enumerate(uniq)}
    cm = confusion_matrix([lbl2i[v] for v in yte], [lbl2i[v] for v in preds], labels=range(len(uniq)))
    # Don’t render tick labels for many classes
    save_confmat(cm, uniq if len(uniq) <= 50 else ["" for _ in uniq], CONF_PNG)
    print(f"Saved confusion_matrix.png to: {CONF_PNG.resolve()}")

    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": acc,
            "macro_avg": rep["macro avg"],
            "weighted_avg": rep["weighted avg"],
            "classes": len(uniq),
            "images_train_after_aug": int(Xtr.shape[0]),
            "images_test_groups": int(len(Xte_grouped)),
            "config": {
                "K_PERSONS": K_PERSONS,
                "MAX_PER_PERSON": MAX_PER_PERSON,
                "EYE_FILTER": EYE_FILTER,
                "RAD_RES": RAD_RES,
                "ANG_RES": ANG_RES,
                "GRID": GRID,
                "TRAIN_SHIFTS": TRAIN_SHIFTS,
                "TEST_SHIFTS": TEST_SHIFTS
            }
        }, f, indent=2)
    print(f"Saved metrics to: {METRICS_JSON.resolve()}")

if __name__ == "__main__":
    main()
