# src/iris/cnn_finetune_arcface.py
import json, random, glob
from pathlib import Path
import numpy as np, cv2, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import classification_report, confusion_matrix

# === Config (updated for high-res cache + stricter masking) ===
CACHE_DIR       = Path("cache/normalized_80x512")   # << use new cache
OUT_DIR         = Path("results/iris"); OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH      = OUT_DIR / "arcface_resnet18.pt"
METRICS_JSON    = OUT_DIR / "arcface_metrics.json"
REPORT_TXT      = OUT_DIR / "arcface_report.txt"
CONF_NPZ        = OUT_DIR / "arcface_confusion.npz"

EYE_FILTER      = "L"       # L | R | None
K_PERSONS       = 300       # keep as before (you can raise later)
MAX_PER_PERSON  = 0         # all images
MIN_COVERAGE    = 0.65      # stricter (matches new cache policy)

IMG_SIZE        = 256
BATCH_SIZE      = 32
NUM_WORKERS     = 0         # Windows-safe
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
SEED            = 42

# Training schedule (unchanged for this step)
EPOCHS_WARMUP   = 3
EPOCHS_FINETUNE = 30
LR_HEAD         = 1e-3
LR_BACKBONE     = 3e-4
WEIGHT_DECAY    = 2e-4

# ArcFace
ARC_M, ARC_S    = 0.30, 30.0

# Augment & TTA (same as your working setup)
TRAIN_ROLLS     = (-12, 12)
VERT_JITTER     = 3
CUTOUT_P        = 0.2
TEST_SHIFTS     = [-6, -3, 0, 3, 6]

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
set_seed()

def nonzero_ratio(img_u8): return float(np.count_nonzero(img_u8)) / (img_u8.size + 1e-9)

def list_cached(EYE_FILTER):
    persons = sorted([d.name for d in (CACHE_DIR).glob("*") if d.is_dir()])
    files = []
    for pid in persons:
        ims = sorted(glob.glob(str(CACHE_DIR / pid / "*.png")))
        kept = []
        for p in ims:
            # keep eye
            if EYE_FILTER and (EYE_FILTER.upper() not in Path(p).stem.upper()):
                continue
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None: continue
            if nonzero_ratio(g) < MIN_COVERAGE:  # extra guard
                continue
            kept.append(p)
        if MAX_PER_PERSON and MAX_PER_PERSON > 0:
            kept = kept[:MAX_PER_PERSON]
        if kept:
            files.extend([(pid, q) for q in kept])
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
        if len(lst) < 2: continue
        idxs = np.arange(len(lst)); rng.shuffle(idxs)
        n_test = max(1, int(round(0.25 * len(lst))))
        test.extend([(pid, lst[i]) for i in idxs[:n_test]])
        train.extend([(pid, lst[i]) for i in idxs[n_test:]])
    return train, test

def roll_cols(gray_u8, k): return np.roll(gray_u8, shift=int(k), axis=1)

def random_cutout(img, max_h=(6,10), max_w=(10,20)):
    H, W = img.shape
    h = np.random.randint(max_h[0], max_h[1]+1)
    w = np.random.randint(max_w[0], max_w[1]+1)
    y = np.random.randint(0, max(1, H - h))
    x = np.random.randint(0, max(1, W - w))
    img[y:y+h, x:x+w] = 0
    return img

class IrisCacheDS(Dataset):
    def __init__(self, pairs, persons, train=True):
        self.pairs = pairs
        self.person_to_idx = {p:i for i,p in enumerate(persons)}
        self.train = train
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Lambda(lambda x: x.repeat(3,1,1)),
            T.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
            T.Normalize(mean=[0.485,0.456,0.406],
                        std=[0.229,0.224,0.225]),
        ])
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        pid, fp = self.pairs[i]
        img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        if self.train:
            k = random.randint(TRAIN_ROLLS[0], TRAIN_ROLLS[1])
            img = roll_cols(img, k)
            v = random.randint(-VERT_JITTER, VERT_JITTER)
            if v != 0: img = np.roll(img, v, axis=0)
            alpha = 1.0 + 0.15*(random.random()*2-1)  # 0.85..1.15
            beta  = 10*(random.random()*2-1)          # -10..10
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
            if random.random() < 0.3: img = cv2.GaussianBlur(img, (3,3), 0.6)
            if random.random() < CUTOUT_P: img = random_cutout(img)
        x = self.to_tensor(img)
        y = self.person_to_idx[pid]
        return x, y

class BackboneFromResNet(nn.Module):
    def __init__(self, resnet):
        super().__init__()
        self.conv1 = resnet.conv1; self.bn1 = resnet.bn1; self.relu = resnet.relu; self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1; self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3; self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x).squeeze(-1).squeeze(-1)
        x = nn.functional.normalize(x, p=2, dim=1)
        return x

class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.30, easy_margin=False):
        super().__init__()
        self.s, self.m, self.easy_margin = s, m, easy_margin
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = float(np.cos(m)); self.sin_m = float(np.sin(m))
        self.th = float(np.cos(np.pi - m)); self.mm = float(np.sin(np.pi - m) * m)
    def forward_train(self, input, label):
        W = nn.functional.normalize(self.weight, p=2, dim=1)
        cosine = torch.matmul(input, W.t())
        sine = torch.sqrt(torch.clamp(1.0 - cosine**2, min=1e-9))
        phi = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin: phi = torch.where(cosine > 0, phi, cosine)
        else:                phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine); one_hot.scatter_(1, label.view(-1,1), 1.0)
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.s
        return logits
    def forward_eval(self, input):
        W = nn.functional.normalize(self.weight, p=2, dim=1)
        return torch.matmul(input, W.t()) * self.s

def evaluate_roll_vote(backbone, head, pairs, persons, img_size=IMG_SIZE, topk=(1,5)):
    backbone.eval(); head.eval()
    idx = {p:i for i,p in enumerate(persons)}
    kmax = min(max(topk), len(persons))
    corr = {k:0 for k in topk if k <= len(persons)}
    y_true, y_pred = [], []
    to_tensor = T.Compose([
        T.ToTensor(), T.Lambda(lambda x: x.repeat(3,1,1)),
        T.Resize((img_size, img_size), antialias=True),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    with torch.inference_mode():
        for pid, fp in pairs:
            base = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
            logits_sum = None
            for k in TEST_SHIFTS:
                img = np.roll(base, shift=int(k), axis=1)
                x = to_tensor(img).unsqueeze(0).to(DEVICE)
                f = backbone(x); out = head.forward_eval(f)
                logits_sum = out if logits_sum is None else logits_sum + out
            y = idx[pid]
            topv, topi = torch.topk(logits_sum, k=kmax, dim=1)
            pred1 = int(topi[0,0].item())
            y_true.append(y); y_pred.append(pred1)
            top_list = topi[0].tolist()
            for K in corr.keys():
                if y in top_list[:K]: corr[K] += 1
    acc1 = corr.get(1, None); acc5 = corr.get(5, None)
    if acc1 is not None: acc1 = acc1 / len(pairs)
    if acc5 is not None: acc5 = acc5 / len(pairs)
    rep = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    return acc1, acc5, rep, y_true, y_pred

def main():
    persons, files = list_cached(EYE_FILTER)
    print(f"[ArcFace] Found {len(files)} cached images across {len(persons)} persons (eye={EYE_FILTER})")
    if len(persons) < 2 or len(files) < 4:
        print("Not enough data in cache. Rebuild with normalize_and_cache.py"); return

    train_pairs, test_pairs = split_by_identity(persons, files)
    print(f"Train pairs: {len(train_pairs)} | Test pairs: {len(test_pairs)}")
    if len(test_pairs) == 0 or len(train_pairs) == 0:
        print("Empty split. Add more images/person."); return

    ds_tr = IrisCacheDS(train_pairs, persons, train=True)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=NUM_WORKERS, pin_memory=(DEVICE=='cuda'))

    base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(DEVICE)
    backbone = BackboneFromResNet(base).to(DEVICE)
    head = ArcMarginProduct(512, len(persons), s=ARC_S, m=ARC_M).to(DEVICE)
    ce_loss = nn.CrossEntropyLoss()

    # Warm-up: head only
    for p in base.parameters(): p.requires_grad = False
    for p in head.parameters(): p.requires_grad = True
    opt = optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    for epoch in range(1, EPOCHS_WARMUP+1):
        backbone.eval(); head.train()
        for x, y in dl_tr:
            x,y = x.to(DEVICE), y.to(DEVICE)
            f = backbone(x).detach()
            logits = head.forward_train(f, y)
            loss = ce_loss(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"[Warmup] {epoch}/{EPOCHS_WARMUP}")

    # Finetune: unfreeze layer2..4 + head
    for p in base.parameters(): p.requires_grad = False
    for p in base.layer2.parameters(): p.requires_grad = True
    for p in base.layer3.parameters(): p.requires_grad = True
    for p in base.layer4.parameters(): p.requires_grad = True
    for p in head.parameters(): p.requires_grad = True

    params = [
        {"params": [p for p in base.layer2.parameters() if p.requires_grad], "lr": LR_BACKBONE},
        {"params": [p for p in base.layer3.parameters() if p.requires_grad], "lr": LR_BACKBONE},
        {"params": [p for p in base.layer4.parameters() if p.requires_grad], "lr": LR_BACKBONE},
        {"params": head.parameters(), "lr": LR_HEAD},
    ]
    opt = optim.AdamW(params, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FINETUNE)

    for epoch in range(1, EPOCHS_FINETUNE+1):
        backbone.train(); head.train()
        for x, y in dl_tr:
            x,y = x.to(DEVICE), y.to(DEVICE)
            f = backbone(x)
            logits = head.forward_train(f, y)
            loss = ce_loss(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        print(f"[Finetune-ArcFace] {epoch}/{EPOCHS_FINETUNE}")

    # Save & final eval (roll voting)
    torch.save({"resnet_state": base.state_dict(), "head_state": head.state_dict(),
                "persons": persons}, MODEL_PATH)

    acc1, acc5, rep, y_true, y_pred = evaluate_roll_vote(backbone, head, test_pairs, persons, img_size=IMG_SIZE, topk=(1,5))
    print("\n=== ARCFACE RESULTS (closed-set, roll-voted) ===")
    if acc1 is not None: print(f"Top-1: {acc1:.4f}")
    if acc5 is not None: print(f"Top-5: {acc5:.4f}")
    print("Macro avg:", {k: round(rep['macro avg'][k], 4) for k in ('precision','recall','f1-score')})
    print("Weighted avg:", {k: round(rep['weighted avg'][k], 4) for k in ('precision','recall','f1-score')})

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(persons))))
    np.savez(CONF_NPZ, cm=cm, class_count=len(persons))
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
                "CACHE_DIR": str(CACHE_DIR),
                "EYE_FILTER": EYE_FILTER,
                "K_PERSONS": K_PERSONS,
                "MIN_COVERAGE": MIN_COVERAGE,
                "IMG_SIZE": IMG_SIZE,
                "BATCH_SIZE": BATCH_SIZE,
                "epochs_warmup": EPOCHS_WARMUP,
                "epochs_finetune": EPOCHS_FINETUNE,
                "lr_head": LR_HEAD,
                "lr_backbone": LR_BACKBONE,
                "weight_decay": WEIGHT_DECAY,
                "arc_m": ARC_M, "arc_s": ARC_S,
                "train_rolls": TRAIN_ROLLS,
                "vert_jitter": VERT_JITTER,
                "cutout_p": CUTOUT_P,
                "test_shifts": TEST_SHIFTS
            }
        }, f, indent=2)
    print(f"Saved metrics to {METRICS_JSON.resolve()}")

if __name__ == "__main__":
    main()
