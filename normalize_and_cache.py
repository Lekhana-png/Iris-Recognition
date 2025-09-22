# src/iris/normalize_and_cache.py
import argparse, math, glob
from pathlib import Path
import numpy as np, cv2

def parse_args():
    ap = argparse.ArgumentParser("Build high-res iris strips with stricter masking")
    ap.add_argument("--in", dest="in_dir", required=True, help="Input root (data/iris)")
    ap.add_argument("--out", dest="out_dir", default="cache/normalized_80x512", help="Output cache dir")
    ap.add_argument("--rad", type=int, default=80, help="Radial samples (default 80)")
    ap.add_argument("--ang", type=int, default=512, help="Angular samples (default 512)")
    ap.add_argument("--min-coverage", type=float, default=0.65, help="Min valid coverage to save (0..1)")
    ap.add_argument("--eye", choices=["L","R","both"], default="L", help="Filter by eye from filename")
    return ap.parse_args()

def eye_from_name(stem: str):
    s = stem.lower()
    if "left" in s or "l" in s: return "L"
    if "right" in s or "r" in s: return "R"
    return None

def enh_gray(g):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g = clahe.apply(g)
    return g

def detect_circles(g):
    """Return (x_p,y_p,r_p), (x_i,y_i,r_i). Simple, robust defaults."""
    H, W = g.shape
    g_blur = cv2.GaussianBlur(g, (7,7), 1.5)

    # Pupil candidates (smaller, darker)
    pup = cv2.HoughCircles(
        g_blur, cv2.HOUGH_GRADIENT, dp=1.5, minDist=30,
        param1=120, param2=15, minRadius=12, maxRadius=max(20, min(H,W)//6)
    )
    if pup is None:
        return None, None
    pup = np.uint16(np.around(pup[0]))
    # choose darkest mean-intensity circle
    best_p = None; best_mean = 255.0
    for x,y,r in pup:
        mask = np.zeros_like(g, np.uint8)
        cv2.circle(mask, (x,y), r, 255, -1)
        mean_val = cv2.mean(g, mask=mask)[0]
        if mean_val < best_mean:
            best_mean, best_p = mean_val, (int(x), int(y), int(r))

    x0,y0,rp = best_p

    # Iris candidates (bigger, near-concentric)
    minR = int(rp + 25)
    maxR = int(min(min(H,W)//2 - 2, rp + 140))
    iri = cv2.HoughCircles(
        g_blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
        param1=120, param2=20, minRadius=max(minR, rp+20), maxRadius=maxR
    )
    if iri is None:
        ri = min(maxR, rp + 60)
        return (x0,y0,rp), (x0,y0,int(ri))

    iri = np.uint16(np.around(iri[0]))
    # choose center closest to pupil center
    best_i = None; best_d = 1e9
    for x,y,r in iri:
        d = (x-x0)**2 + (y-y0)**2
        if d < best_d and r > rp+20:
            best_d, best_i = d, (int(x), int(y), int(r))
    if best_i is None:
        ri = min(maxR, rp + 60)
        best_i = (x0,y0,int(ri))

    return (x0,y0,rp), best_i

def build_maps(xc,yc,rp,ri, RAD, ANG, H, W):
    thetas = np.linspace(0, 2*np.pi, ANG, endpoint=False, dtype=np.float32)
    rs = np.linspace(rp, ri, RAD, dtype=np.float32)
    cos = np.cos(thetas); sin = np.sin(thetas)
    map_x = np.zeros((RAD, ANG), np.float32)
    map_y = np.zeros((RAD, ANG), np.float32)
    for j in range(ANG):
        map_x[:, j] = xc + rs * cos[j]
        map_y[:, j] = yc + rs * sin[j]
    # clamp to image bounds
    map_x = np.clip(map_x, 0, W-1)
    map_y = np.clip(map_y, 0, H-1)
    return map_x, map_y

def unwrap_strip(g, xc,yc,rp,ri, RAD, ANG):
    H, W = g.shape
    mx,my = build_maps(xc,yc,rp,ri,RAD,ANG,H,W)
    strip = cv2.remap(g, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return strip

def make_mask(strip, eyelid_frac=0.10, glare_thr=230):
    RAD, ANG = strip.shape
    mask = np.ones_like(strip, np.uint8)
    # eyelid bands
    top = int(RAD * eyelid_frac); bot = int(RAD * eyelid_frac)
    if top > 0: mask[:top,:] = 0
    if bot > 0: mask[-bot:,:] = 0
    # specular highlight masking (very bright)
    glare = (strip >= glare_thr).astype(np.uint8)
    mask = (mask & (1 - glare)).astype(np.uint8)
    return mask

def nonzero_ratio(mask_u8):
    return float(np.count_nonzero(mask_u8)) / (mask_u8.size + 1e-9)

def main():
    args = parse_args()
    in_root = Path(args.in_dir)
    out_root = Path(args.out_dir); out_root.mkdir(parents=True, exist_ok=True)
    RAD, ANG = args.rad, args.ang
    want_eye = args.eye

    persons = sorted([p for p in in_root.glob("*") if p.is_dir()])
    total, saved, skipped_det, skipped_cov, filtered_eye = 0,0,0,0,0

    for pdir in persons:
        out_p = out_root / pdir.name
        out_p.mkdir(parents=True, exist_ok=True)
        files = []
        for ext in ("*.jpg","*.png","*.jpeg","*.bmp","*.tif","*.tiff"):
            files.extend(pdir.glob(ext))
        files = sorted(files)
        kept = 0
        for fp in files:
            total += 1
            eye = eye_from_name(fp.stem) or "UNK"
            if want_eye in ("L","R") and eye != want_eye:
                filtered_eye += 1
                continue

            g0 = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            if g0 is None: 
                skipped_det += 1
                continue

            g = enh_gray(g0)
            pup, iri = detect_circles(g)
            if pup is None or iri is None:
                skipped_det += 1
                continue
            (x0,y0,rp), (xi,yi,ri) = pup, iri
            # force concentricity (robustness)
            xc, yc = x0, y0

            strip = unwrap_strip(g, xc,yc,rp,ri, RAD, ANG)
            mask = make_mask(strip, eyelid_frac=0.10, glare_thr=230)
            cov = nonzero_ratio(mask)
            if cov < args.min_coverage:
                skipped_cov += 1
                continue

            # apply mask (zero occluded)
            strip = cv2.bitwise_and(strip, strip, mask=mask)
            # save PNG (keep eye tag)
            out_name = f"{fp.stem}_{eye}.png"
            cv2.imwrite(str(out_p / out_name), strip)
            kept += 1
            saved += 1

        print(f"[{pdir.name}] kept={kept} (saved so far: {saved})")

    print("\n=== SUMMARY ===")
    print(f"Input persons: {len(persons)}")
    print(f"Processed files: {total}")
    print(f"Saved strips:   {saved}")
    print(f"Skipped (eye filter): {filtered_eye}")
    print(f"Skipped (detect fail): {skipped_det}")
    print(f"Skipped (coverage<{args.min_coverage:.2f}): {skipped_cov}")
    print(f"Output cache: {out_root.resolve()}")

if __name__ == "__main__":
    main()
