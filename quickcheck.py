# src/iris/quickcheck.py
import os, glob, cv2, numpy as np
from pathlib import Path

# ---- CASIA-friendly Hough params ----
DP       = 1.2     # accumulator resolution
MINDIST  = 30      # min distance between circle centers
PUPIL_P2 = 18      # lower -> more candidates
IRIS_P2  = 26

OUT_DIR = Path("results/iris/quickcheck")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def clahe_gray(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(g)

def hough(gray, minR, maxR, p1=120, p2=20):
    # Hough prefers edge images
    edges = cv2.Canny(cv2.medianBlur(gray,5), 50, 150)
    cs = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=DP, minDist=MINDIST,
                          param1=p1, param2=p2, minRadius=minR, maxRadius=maxR)
    if cs is None:
        return None
    # IMPORTANT: int32 so subtractions don't overflow like uint16 would
    return np.array(np.around(cs[0]), dtype=np.int32)

def find_pupil_iris(img_bgr):
    g = clahe_gray(img_bgr)
    H, W = g.shape

    # --- pupil (smaller + darker) ---
    pupils = hough(g, int(0.03*min(H,W)), int(0.15*min(H,W)), p1=120, p2=PUPIL_P2)
    if pupils is None: return None, None

    best_p, best_mean = None, 255.0
    for (x,y,r) in pupils:
        x, y, r = int(x), int(y), int(r)
        y1,y2 = max(0, y-r), min(H, y+r)
        x1,x2 = max(0, x-r), min(W, x+r)
        patch = g[y1:y2, x1:x2]
        yy,xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
        mask = (yy - (r))**2 + (xx - (r))**2 <= r*r
        if mask.any():
            m = float(patch[mask].mean())
            if m < best_mean:
                best_mean, best_p = m, (x,y,r)

    if best_p is None: return None, None

    # --- iris (bigger ring; near-concentric) ---
    x0,y0,rp = best_p
    irises = hough(g, int(rp*2), int(0.55*min(H,W)), p1=180, p2=IRIS_P2)
    if irises is None: return best_p, None

    best_i, best_d = None, 1e18
    for (x,y,r) in irises:
        x, y, r = int(x), int(y), int(r)
        if r <= int(1.5*rp): 
            continue
        dx, dy = x - x0, y - y0
        d = dx*dx + dy*dy
        if d < best_d:
            best_d, best_i = d, (x,y,r)

    return best_p, best_i

def overlay(img, circle, color):
    if circle is None: return img
    x,y,r = circle
    out = img.copy()
    cv2.circle(out, (x,y), r, color, 2)
    cv2.circle(out, (x,y), 2, (0,0,255), 2)
    return out

def main():
    paths = sorted(glob.glob("data/iris/*/*.jpg"))
    persons = {Path(p).parent.name for p in paths}
    print(f"[QuickCheck] Found {len(paths)} images across {len(persons)} persons.")
    if not paths:
        print("Put images under data/iris/<person_id>/*.jpg and re-run.")
        return

    for i, p in enumerate(paths[:60]):  # save first 60 overlays
        img = cv2.imread(p)
        if img is None:
            print("Could not read:", p); 
            continue
        pupil, iris = find_pupil_iris(img)
        vis = overlay(overlay(img, iris, (0,255,0)), pupil, (255,0,0))
        out = OUT_DIR / f"overlay_{i:03d}.jpg"
        cv2.imwrite(str(out), vis)
        print("Saved:", out.name, " Pupil:", pupil, " Iris:", iris)

if __name__ == "__main__":
    main()
