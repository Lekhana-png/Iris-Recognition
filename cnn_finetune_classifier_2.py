# src/iris/cnn_finetune_classifier.py
"""
Iris ID — Full Finetune ResNet18 on normalized iris strips (closed-set):
- Data: cached normalized strips at cache/normalized/<person>/*.png
  (Generate via your previous scripts; uses one-eye filtering by filename.)
- Split: image-disjoint per identity (75/25).
- Augment: small angular rolls (circular col shift), tiny vertical jitter,
  mild brightness/contrast jitter, occasional blur.
- Training:
    * Linear probe (FC only) for warm-up
    * FULL finetune: unfreeze layer2 + layer3 + layer4 + FC
      (lower LR for stability)
    * Cosine LR schedule
- Eval: test-time roll voting (Top-1 / Top-5), saves metrics + confusion matrix.

Outputs:
- results/iris/finetune_resnet18_full.pt
- results/iris/finetune_metrics.json
- results/iris/finetune_report.txt
- results/iris/finetune_confusion.npz  (numpy save of CM)
"""

import os, glob, json, math, random
from pathlib import Path
import numpy as np
import cv2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------- Config ----------------
CACHE_DIR       = Path("cache/normalized")
OUT_DIR         = Path("results/iris"); OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH      = OUT_DIR / "finetune_resnet18_full.pt"
METRICS_JSON    = OUT_DIR / "finetune_metrics.json"
REPORT_TXT      = OUT_DIR / "finetune_report.txt"
CONF_NPZ        = OUT_DIR / "finetune_confusion.npz"

# Use one eye to reduce intra-class variation ("L", "R", or None)
EYE_FILTER      = "L"

# Person/image limits (0 = no limit)
K_PERSONS       = 300
MAX_PER_PERSON  = 0

# Image & training
IMG_SIZE        = 256
BATCH_SIZE      = 32
NUM_WORKERS     = 0          # Windows-safe
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
SEED            = 42

# Warmup (linear probe) then full finetune
EPOCHS_LINPROBE = 5
EPOCHS_FINETUNE = 20
LR_LINPROBE     = 1e-3
LR_FINETUNE     = 3e-4       # slightly lower than before for full unfreeze
WEIGHT_DECAY    = 1e-4

# Angular rolls (columns)
TRAIN_ROLLS     = (-8, 8)    # random int in [-8, +8]
TEST_SHIFTS     = [-4, 0, 4] # vote over these shifts

# ------------- Repro -------------
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True  # speedup

set_seed()

# ----------- helpers ------------
def list_cached(EYE_FILTER):
    persons = sorted([d.name for d in (CACHE_DIR).glob("*") if d.is_dir()])
    files = []
    for pid in persons:
        ims = sorted(glob.glob(str(CACHE_DIR / pid / "*.png")))
        if EYE_FILTER:
            ims = [p for p in ims if EYE_FILTER.upper() in Path(p).stem.upper()]
        if MAX_PER_PERSON and MAX_PER_PERSON > 0:
            ims = ims[:MAX_PER_PERSON]
        if ims:
            files.extend([(pid, p) for p in ims])
    if K_PERSONS and K_PERSONS > 0:
        keep = set(persons[:K_PERSONS])
        files = [x for x in files if x[0] in keep]
        persons = sorted(list(keep))
    return persons, files

def split_by_identity(persons, files, seed=SEED):
    rng = np.random.RandomState(seed)
    train, test = [], []
    by_person = {}
    for pid, fp in files:
        by_person.setdefault(pid, []).append(fp)
    for pid in persons:
        lst = by_person.get(pid, [])
        if len(lst) < 2:
            continue
        idxs = np.arange(len(lst))
        rng.shuffle(idxs)
        n_test = max(1, int(round(0.25 * len(lst))))
        test.extend([(pid, lst[i]) for i in idxs[:n_test]])
        train.extend([(pid, lst[i]) for i in idxs[n_test:]])
    return train, test

def roll_cols(gray_u8, k):
    return np.roll(gray_u8, shift=int(k), axis=1)

# ------------ Dataset ------------
class IrisCacheDS(Dataset):
    def __init__(self, pairs, persons, train=True):
        self.pairs = pairs
        self.person_to_idx = {p:i for i,p in enumerate(persons)}
        self.train = train
        self.to_tensor = T.Compose([
            T.ToTensor(),                                  # (H,W) u8 -> [0,1] 1xHxW
            T.Lambda(lambda x: x.repeat(3,1,1)),           # 3xHxW
            T.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
            T.Normalize(mean=[0.485,0.456,0.406],
                        std=[0.229,0.224,0.225]),
        ])
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        pid, fp = self.pairs[i]
        img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Failed to read {fp}")
        if self.train:
            # random angular roll
            k = random.randint(TRAIN_ROLLS[0], TRAIN_ROLLS[1])
            img = roll_cols(img, k)
            # tiny vertical jitter (±2 rows)
            vshift = random.randint(-2, 2)
            if vshift != 0:
                img = np.roll(img, vshift, axis=0)
            # mild brightness/contrast jitter
            alpha = 1.0 + 0.15*(random.random()*2-1)  # 0.85..1.15
            beta  = 10*(random.random()*2-1)          # -10..10
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
            # occasional blur
            if random.random() < 0.3:
                img = cv2.GaussianBlur(img, (3,3), 0.6)
        x = self.to_tensor(img)  # 3x224/256x224/256
        y = self.person_to_idx[pid]
        return x, y

# ------------ Model ------------
def make_model(n_classes):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m

# ------------ Eval (with roll voting & top-5) ------------
def evaluate_roll_vote(model, pairs, persons, img_size=IMG_SIZE, topk=(1,5)):
    model.eval()
    idx = {p:i for i,p in enumerate(persons)}
    kmax = min(max(topk), len(persons))
    corr = {k:0 for k in topk if k <= len(persons)}
    y_true, y_pred = [], []
    to_tensor = T.Compose([
        T.ToTensor(),
        T.Lambda(lambda x: x.repeat(3,1,1)),
        T.Resize((img_size, img_size), antialias=True),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    with torch.inference_mode():
        for pid, fp in pairs:
            base = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
            logits_sum = None
            for k in TEST_SHIFTS:
                img = roll_cols(base, k)
                x = to_tensor(img).unsqueeze(0).to(DEVICE)
                out = model(x)  # 1xC
                logits_sum = out if logits_sum is None else logits_sum + out
            y = idx[pid]
            # top-k on accumulated logits
            topv, topi = torch.topk(logits_sum, k=kmax, dim=1)
            pred1 = int(topi[0,0].item())
            y_true.append(y); y_pred.append(pred1)
            top_list = topi[0].tolist()
            for K in corr.keys():
                if y in top_list[:K]:
                    corr[K] += 1
    acc1 = corr.get(1, None)
    acc5 = corr.get(5, None)
    if acc1 is not None: acc1 = acc1 / len(pairs)
    if acc5 is not None: acc5 = acc5 / len(pairs)
    rep = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    return acc1, acc5, rep, y_true, y_pred

# ------------- Main -------------
def main():
    persons, files = list_cached(EYE_FILTER)
    print(f"[FT-FULL] Found {len(files)} cached images across {len(persons)} persons (eye={EYE_FILTER})")
    if len(persons) < 2 or len(files) < 4:
        print("Not enough data in cache/normalized. Run your CNN feature script once to populate.")
        return

    train_pairs, test_pairs = split_by_identity(persons, files)
    print(f"Train pairs: {len(train_pairs)} | Test pairs: {len(test_pairs)}")
    if len(test_pairs) == 0 or len(train_pairs) == 0:
        print("Split produced empty sets. Add more images/person."); return

    # Datasets & loaders
    ds_tr = IrisCacheDS(train_pairs, persons, train=True)
    ds_te = IrisCacheDS(test_pairs, persons, train=False)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=NUM_WORKERS, pin_memory=(DEVICE=='cuda'))

    # Model
    model = make_model(n_classes=len(persons)).to(DEVICE)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ---- Linear probe: train FC only ----
    for p in model.parameters(): p.requires_grad = False
    for p in model.fc.parameters(): p.requires_grad = True
    opt = optim.AdamW(model.fc.parameters(), lr=LR_LINPROBE, weight_decay=WEIGHT_DECAY)

    for epoch in range(1, EPOCHS_LINPROBE+1):
        model.train()
        for x,y in dl_tr:
            x,y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
        print(f"[LinProbe] Epoch {epoch}/{EPOCHS_LINPROBE} done.")

    # ---- FULL Finetune: unfreeze layer2 + layer3 + layer4 + FC ----
    for p in model.parameters(): p.requires_grad = False
    for p in model.layer2.parameters(): p.requires_grad = True
    for p in model.layer3.parameters(): p.requires_grad = True
    for p in model.layer4.parameters(): p.requires_grad = True
    for p in model.fc.parameters():     p.requires_grad = True

    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=LR_FINETUNE, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FINETUNE)

    for epoch in range(1, EPOCHS_FINETUNE+1):
        model.train()
        for x,y in dl_tr:
            x,y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
        sched.step()
        print(f"[Finetune-FULL] Epoch {epoch}/{EPOCHS_FINETUNE} done.")

    # Save model + label list
    torch.save({"state_dict": model.state_dict(), "persons": persons}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH.resolve()}")

    # Evaluate with roll voting (Top-1 / Top-5)
    acc1, acc5, rep, y_true, y_pred = evaluate_roll_vote(model, test_pairs, persons, img_size=IMG_SIZE, topk=(1,5))
    print("\n=== FINETUNE-FULL RESULTS (closed-set, roll-voted) ===")
    if acc1 is not None: print(f"Top-1: {acc1:.4f}")
    if acc5 is not None: print(f"Top-5: {acc5:.4f}")
    print("Macro avg:", {k: round(rep['macro avg'][k], 4) for k in ('precision','recall','f1-score')})
    print("Weighted avg:", {k: round(rep['weighted avg'][k], 4) for k in ('precision','recall','f1-score')})

    # Save report (text)
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, zero_division=0))
    print(f"Saved report to {REPORT_TXT.resolve()}")

    # Save confusion matrix (npz)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(persons))))
    np.savez(CONF_NPZ, cm=cm, class_count=len(persons))
    print(f"Saved confusion matrix to {CONF_NPZ.resolve()}")

    # Save metrics JSON
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "top1": float(acc1) if acc1 is not None else None,
            "top5": float(acc5) if acc5 is not None else None,
            "macro_avg": rep["macro avg"],
            "weighted_avg": rep["weighted avg"],
            "classes": len(persons),
            "images_train": len(train_pairs),
            "images_test": len(test_pairs),
            "config": {
                "EYE_FILTER": EYE_FILTER,
                "K_PERSONS": K_PERSONS,
                "MAX_PER_PERSON": MAX_PER_PERSON,
                "IMG_SIZE": IMG_SIZE,
                "BATCH_SIZE": BATCH_SIZE,
                "epochs_linprobe": EPOCHS_LINPROBE,
                "epochs_finetune": EPOCHS_FINETUNE,
                "lr_linprobe": LR_LINPROBE,
                "lr_finetune": LR_FINETUNE,
                "weight_decay": WEIGHT_DECAY,
                "train_rolls": TRAIN_ROLLS,
                "test_shifts": TEST_SHIFTS
            }
        }, f, indent=2)
    print(f"Saved metrics to {METRICS_JSON.resolve()}")

if __name__ == "__main__":
    main()
