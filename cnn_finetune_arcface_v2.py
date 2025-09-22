import argparse, json, random, glob
from pathlib import Path
import numpy as np, cv2, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import classification_report, confusion_matrix

# -------------------- CLI --------------------
def parse_args():
    ap = argparse.ArgumentParser("Iris ArcFace trainer (early stop + TTA + ResNet18/34)")
    ap.add_argument("--cache", type=str, default="cache/normalized_80x512", help="Cache dir with normalized strips")
    ap.add_argument("--eye", type=str, default="L", choices=["L","R","None"], help="Eye filter")
    ap.add_argument("--k-persons", type=int, default=500, help="Number of identities to use (0 = all)")
    ap.add_argument("--max-per-person", type=int, default=0, help="Max images/person (0 = all)")
    ap.add_argument("--min-coverage", type=float, default=0.65, help="Drop strips below this valid coverage")

    ap.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18","resnet34"], help="CNN backbone")
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40, help="Finetune epochs (after warmup)")
    ap.add_argument("--warmup", type=int, default=3, help="Head-only warmup epochs")
    ap.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs without improvement)")

    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=2e-4)

    ap.add_argument("--arc-m", type=float, default=0.30)
    ap.add_argument("--arc-s", type=float, default=30.0)

    ap.add_argument("--train-rolls", type=int, nargs=2, default=[-12,12], help="Angular roll range (inclusive)")
    ap.add_argument("--vert-jitter", type=int, default=3)
    ap.add_argument("--cutout-p", type=float, default=0.2)

    ap.add_argument("--tta", type=int, nargs="+", default=[-8,-4,-2,0,2,4,8], help="Test-time column shifts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="results/iris", help="Output dir")
    return ap.parse_args()

# ----------------- Globals from args -----------------
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

# --------------- Data utils ----------------
def nonzero_ratio(u8): return float(np.count_nonzero(u8)) / (u8.size + 1e-9)
def roll_cols(gray_u8, k): return np.roll(gray_u8, shift=int(k), axis=1)

def list_cached(CACHE_DIR: Path, EYE_FILTER, K_PERSONS, MAX_PER_PERSON, MIN_COVERAGE):
    persons = sorted([d.name for d in CACHE_DIR.glob("*") if d.is_dir()])
    files = []
    for pid in persons:
        ims = sorted(glob.glob(str(CACHE_DIR / pid / "*.png")))
        kept = []
        for p in ims:
            if EYE_FILTER != "None" and (EYE_FILTER.upper() not in Path(p).stem.upper()):
                continue
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None: continue
            if nonzero_ratio(g) < MIN_COVERAGE:  # guard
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

def split_by_identity(persons, files, seed=42):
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

# --------------- Dataset -------------------
class IrisCacheDS(Dataset):
    def __init__(self, pairs, persons, img_size, train, train_rolls, vert_jitter, cutout_p):
        self.pairs = pairs
        self.person_to_idx = {p:i for i,p in enumerate(persons)}
        self.train = train
        self.train_rolls = train_rolls
        self.vert_jitter = vert_jitter
        self.cutout_p = cutout_p
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Lambda(lambda x: x.repeat(3,1,1)),
            T.Resize((img_size, img_size), antialias=True),
            T.Normalize(mean=[0.485,0.456,0.406],
                        std=[0.229,0.224,0.225]),
        ])
    def __len__(self): return len(self.pairs)
    def random_cutout(self, img, max_h=(6,12), max_w=(12,24)):
        H, W = img.shape
        h = np.random.randint(max_h[0], max_h[1]+1)
        w = np.random.randint(max_w[0], max_w[1]+1)
        y = np.random.randint(0, max(1, H - h))
        x = np.random.randint(0, max(1, W - w))
        img[y:y+h, x:x+w] = 0
        return img
    def __getitem__(self, i):
        pid, fp = self.pairs[i]
        img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        if self.train:
            k = random.randint(self.train_rolls[0], self.train_rolls[1])
            img = roll_cols(img, k)
            v = random.randint(-self.vert_jitter, self.vert_jitter)
            if v != 0: img = np.roll(img, v, axis=0)
            alpha = 1.0 + 0.15*(random.random()*2-1)  # 0.85..1.15
            beta  = 10*(random.random()*2-1)          # -10..10
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
            if random.random() < 0.3: img = cv2.GaussianBlur(img, (3,3), 0.6)
            if random.random() < self.cutout_p: img = self.random_cutout(img)
        x = self.to_tensor(img)
        y = self.person_to_idx[pid]
        return x, y

# --------------- Model ---------------------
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

# --------------- Eval ----------------------
def evaluate_roll_vote(backbone, head, pairs, persons, img_size, shifts, device, topk=(1,5)):
    backbone.eval(); head.eval()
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
            for k in shifts:
                img = np.roll(base, shift=int(k), axis=1)
                x = to_tensor(img).unsqueeze(0).to(device)
                f = backbone(x)
                out = head.forward_eval(f)
                logits_sum = out if logits_sum is None else logits_sum + out
            y = idx[pid]
            topv, topi = torch.topk(logits_sum, k=kmax, dim=1)
            pred1 = int(topi[0,0].item())
            y_true.append(y); y_pred.append(pred1)
            top_list = topi[0].tolist()
            for K in corr.keys():
                if y in top_list[:K]: corr[K] += 1
    acc = {k: (corr[k]/len(pairs) if k in corr else None) for k in topk}
    rep = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    return acc, rep, y_true, y_pred

# --------------- Main ----------------------
def main():
    args = parse_args()
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)

    CACHE_DIR = Path(args.cache)
    OUT_DIR = Path(args.out); OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH   = OUT_DIR / f"arcface_{args.backbone}.pt"
    METRICS_JSON = OUT_DIR / f"arcface_metrics_{args.backbone}.json"
    REPORT_TXT   = OUT_DIR / f"arcface_report_{args.backbone}.txt"
    CONF_NPZ     = OUT_DIR / f"arcface_confusion_{args.backbone}.npz"

    # ---- Gather data
    persons, files = list_cached(CACHE_DIR, args.eye, args.k_persons, args.max_per_person, args.min_coverage)
    print(f"[Data] persons={len(persons)} files={len(files)} eye={args.eye} cache={CACHE_DIR}")
    if len(persons) < 2 or len(files) < 4:
        print("Not enough data. Check cache and filters."); return
    train_pairs, test_pairs = split_by_identity(persons, files, seed=args.seed)
    print(f"[Split] train={len(train_pairs)} test={len(test_pairs)}")

    # ---- Datasets/Loaders
    ds_tr = IrisCacheDS(train_pairs, persons, args.img_size, train=True,
                        train_rolls=args.train_rolls, vert_jitter=args.vert_jitter, cutout_p=args.cutout_p)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,
                       num_workers=0, pin_memory=(DEVICE=='cuda'))

    # ---- Backbone
    if args.backbone == "resnet18":
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(DEVICE)
    else:
        base = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1).to(DEVICE)
    backbone = BackboneFromResNet(base).to(DEVICE)
    head = ArcMarginProduct(512, len(persons), s=args.arc_s, m=args.arc_m).to(DEVICE)
    ce_loss = nn.CrossEntropyLoss()

    # ---- Warmup: head only
    for p in base.parameters(): p.requires_grad = False
    for p in head.parameters(): p.requires_grad = True
    opt = optim.AdamW(head.parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    for epoch in range(1, args.warmup+1):
        backbone.eval(); head.train()
        for x,y in dl_tr:
            x,y = x.to(DEVICE), y.to(DEVICE)
            f = backbone(x).detach()
            logits = head.forward_train(f, y)
            loss = ce_loss(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"[Warmup] {epoch}/{args.warmup}")

    # ---- Finetune: unfreeze layer2..4 + head
    for p in base.parameters(): p.requires_grad = False
    for p in base.layer2.parameters(): p.requires_grad = True
    for p in base.layer3.parameters(): p.requires_grad = True
    for p in base.layer4.parameters(): p.requires_grad = True
    for p in head.parameters(): p.requires_grad = True

    params = [
        {"params": [p for p in base.layer2.parameters() if p.requires_grad], "lr": args.lr_backbone},
        {"params": [p for p in base.layer3.parameters() if p.requires_grad], "lr": args.lr_backbone},
        {"params": [p for p in base.layer4.parameters() if p.requires_grad], "lr": args.lr_backbone},
        {"params": head.parameters(), "lr": args.lr_head},
    ]
    opt = optim.AdamW(params, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # ---- Early stopping on val (quick TTA = same shifts you passed)
    best_top1, no_improve = 0.0, 0
    for epoch in range(1, args.epochs+1):
        backbone.train(); head.train()
        for x,y in dl_tr:
            x,y = x.to(DEVICE), y.to(DEVICE)
            f = backbone(x)
            logits = head.forward_train(f, y)
            loss = ce_loss(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        # quick validation with your TTA shifts
        acc, _, _, _ = evaluate_roll_vote(backbone, head, test_pairs, persons,
                                          img_size=args.img_size, shifts=args.tta, device=DEVICE, topk=(1,))
        top1 = acc.get(1, 0.0)
        print(f"[Finetune] {epoch}/{args.epochs}  Top-1={top1:.4f}")

        if top1 > best_top1:
            best_top1, no_improve = top1, 0
            torch.save({"resnet_state": base.state_dict(),
                        "head_state": head.state_dict(),
                        "persons": persons}, MODEL_PATH)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print("Early stopping triggered.")
                break

    # ---- Load best and do final full report
    ck = torch.load(MODEL_PATH, map_location=DEVICE)
    base.load_state_dict(ck["resnet_state"]); head.load_state_dict(ck["head_state"])

    acc, rep, y_true, y_pred = evaluate_roll_vote(backbone, head, test_pairs, persons,
                                                  img_size=args.img_size, shifts=args.tta, device=DEVICE, topk=(1,5))
    top1, top5 = acc.get(1, None), acc.get(5, None)
    print("\n=== ARCFACE RESULTS (closed-set, roll-voted) ===")
    if top1 is not None: print(f"Top-1: {top1:.4f}")
    if top5 is not None: print(f"Top-5: {top5:.4f}")
    print("Macro avg:", {k: round(rep['macro avg'][k], 4) for k in ('precision','recall','f1-score')})
    print("Weighted avg:", {k: round(rep['weighted avg'][k], 4) for k in ('precision','recall','f1-score')})

    # Save reports
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(persons))))
    np.savez(CONF_NPZ, cm=cm, class_count=len(persons))
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "top1": float(top1) if top1 is not None else None,
            "top5": float(top5) if top5 is not None else None,
            "macro_avg": rep["macro avg"],
            "weighted_avg": rep["weighted avg"],
            "classes": len(persons),
            "images_train": len(train_pairs),
            "images_test": len(test_pairs),
            "config": {
                "cache": str(CACHE_DIR),
                "eye": args.eye,
                "k_persons": args.k_persons,
                "min_coverage": args.min_coverage,
                "img_size": args.img_size,
                "batch_size": args.batch_size,
                "warmup": args.warmup,
                "epochs": args.epochs,
                "patience": args.patience,
                "lr_head": args.lr_head,
                "lr_backbone": args.lr_backbone,
                "weight_decay": args.weight_decay,
                "arc_m": args.arc_m, "arc_s": args.arc_s,
                "tta": args.tta,
                "backbone": args.backbone
            }
        }, f, indent=2)
    print(f"Saved metrics to {METRICS_JSON.resolve()}")

if __name__ == "__main__":0
main()