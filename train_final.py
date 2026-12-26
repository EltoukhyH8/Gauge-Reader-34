"""
train_final.py - train the final gauge reader and write its results.

The final model is a ResNet-18 trained from scratch on the processed dial crop
(128x128), with augmentation. One frame in, one number out (0-100 scale).

  python train_final.py                 # everything: 3 seeds on the fixed split,
                                        # then each video held out in turn, then the summary
  python train_final.py --only fixed    # just the 3 seeds (these weights are used by live_inference.py)
  python train_final.py --only holdout  # just the 5 held-out-video runs
  python train_final.py --only summary  # rebuild results/summary.txt from the saved runs

Fixed split : train = videos 2, 4, 5 (first 90% of each)
              val   = video 1 + the last 10% of videos 2, 4, 5 (picks the best epoch)
              test  = video 3 (the hard video)
Held out k  : test = video k; the last 10% of every other video validates.

Finished runs are skipped, so the script can be restarted. Needs a GPU for a
sensible run time (about 1 minute per run on an RTX 5000; much slower on a CPU).

Input  : data/videos/*.mp4, data/labels/labels_all.csv
         (the image array data/arrays/X_proc.npy is built on the first run)
Output : results/weights_seed<k>.pt        the three final models
         results/pred_*.csv                 the reading for every test frame
         results/curve_*.json               training and validation error per epoch
         results/results.csv                one row per run
         results/summary.txt                the final numbers
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse, json, math, time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from label_videos import warp, white_balance

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
VIDEOS = os.path.join(DATA, "videos")
LABELS = os.path.join(DATA, "labels", "labels_all.csv")
ARRAYS = os.path.join(DATA, "arrays")
RESULTS = os.path.join(HERE, "results")

SIZE = 128                                   # input image size
EPOCHS, BATCH, LR, WEIGHT_DECAY = 60, 64, 1e-3, 1e-4
SEEDS = (0, 1, 2)
TRAIN_VIDEOS, VAL_VIDEO, TEST_VIDEO = (2, 4, 5), 1, 3      # fixed split (video numbers 1-5)


# ===================================================================== data
def crop_dial(frame, M, size=SIZE):
    """Video frame + crop matrix -> the image the network sees (RGB uint8)."""
    crop = white_balance(warp(frame, M))
    return cv2.cvtColor(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def prepare_data():
    """Build data/arrays/X_proc.npy (N,128,128,3) and meta.csv from the videos
    and labels. Row i of meta.csv describes image i. Runs once."""
    xf, mf = os.path.join(ARRAYS, "X_proc.npy"), os.path.join(ARRAYS, "meta.csv")
    if os.path.exists(xf) and os.path.exists(mf):
        return np.load(xf, mmap_mode="r"), pd.read_csv(mf)
    os.makedirs(ARRAYS, exist_ok=True)
    df = pd.read_csv(LABELS)
    df = df[(df.source != "rejected") & df.label.notna() & df.m00.notna()].reset_index(drop=True)
    names = sorted(df.video.unique())
    df["video_no"] = df.video.map({v: i + 1 for i, v in enumerate(names)})
    X = np.lib.format.open_memmap(xf + ".tmp", "w+", np.uint8, (len(df), SIZE, SIZE, 3))
    for v in names:
        d = df[df.video == v]
        rows = dict(zip(d.frame, d.index))
        cap = cv2.VideoCapture(os.path.join(VIDEOS, v))
        assert cap.isOpened(), f"cannot open {v}"
        fi, done = -1, 0
        while fi < d.frame.max():
            ok, fr = cap.read(); fi += 1
            if not ok:
                break
            if fi in rows:
                r = df.loc[rows[fi]]
                X[rows[fi]] = crop_dial(fr, np.array([[r.m00, r.m01, r.m02], [r.m10, r.m11, r.m12]]))
                done += 1
        cap.release()
        assert done == len(d), f"{v}: some labelled frames could not be read"
        print(f"prepared video {df.video_no[d.index[0]]}: {done} frames", flush=True)
    X.flush(); del X
    os.replace(xf + ".tmp", xf)
    df[["video", "video_no", "frame", "label", "source"]].to_csv(mf, index=False)
    return np.load(xf, mmap_mode="r"), pd.read_csv(mf)


def make_split(meta, holdout=None):
    """Row indices for train / val / test. Frames are in time order within a video."""
    tr, va = [], []
    if holdout is None:
        train_v, test_v = TRAIN_VIDEOS, TEST_VIDEO
        va.append(meta.index[meta.video_no == VAL_VIDEO].to_numpy())
    else:
        train_v, test_v = [v for v in sorted(meta.video_no.unique()) if v != holdout], holdout
    for v in train_v:
        idx = meta.index[meta.video_no == v].to_numpy()
        cut = int(len(idx) * 0.9)
        tr.append(idx[:cut]); va.append(idx[cut:])
    return {"train": np.sort(np.concatenate(tr)), "val": np.sort(np.concatenate(va)),
            "test": meta.index[meta.video_no == test_v].to_numpy()}


# ==================================================================== model
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))


class ResNet18(nn.Module):
    """Standard ResNet-18 with one output instead of 1000 classes (11.2 M
    parameters). Input: float NCHW in 0..1. Output: the reading divided by 100."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        w = [64, 64, 128, 256, 512]
        for i in range(1, 5):
            setattr(self, f"layer{i}", nn.Sequential(BasicBlock(w[i - 1], w[i], 1 if i == 1 else 2), BasicBlock(w[i], w[i], 1)))
        self.fc = nn.Linear(512, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(x.mean((2, 3))).squeeze(1)


def to_float(xb):
    """uint8 NHWC -> float NCHW in 0..1"""
    return xb.permute(0, 3, 1, 2).float().div_(255)


def augment(x, max_deg=25):
    """Random changes that do not alter the reading. x: float NCHW in 0..1."""
    n, dev = len(x), x.device
    u = lambda lo, hi, *s: torch.empty(n, *s, device=dev).uniform_(lo, hi)
    ang, sc = torch.deg2rad(u(-max_deg, max_deg)), u(0.9, 1.1)            # rotation, zoom
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, u(-0.12, 0.12)], 1),     # shift +-6% of the width
                         torch.stack([sin, cos, u(-0.12, 0.12)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    if dev.type == "mps":                      # Apple GPUs lack this padding mode: do this one step on the CPU
        x = F.grid_sample(x.cpu(), grid.cpu(), mode="bilinear", padding_mode="border", align_corners=False).to(dev)
    else:
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    blur = torch.rand(n, device=dev) < 0.3
    if blur.any():
        x[blur] = F.avg_pool2d(F.pad(x[blur], (1, 1, 1, 1), mode="replicate"), 3, 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.75, 1.25, 1, 1, 1) + m * u(0.75, 1.25, 1, 1, 1)      # contrast, brightness
    x = x * u(0.92, 1.08, 3, 1, 1)                                         # colour cast
    x = x + torch.randn_like(x) * u(0, 0.03, 1, 1, 1)                      # sensor noise
    return x.clamp_(0, 1)


@torch.no_grad()
def predict(net, X, bs=256):
    """uint8 NHWC images on the device -> readings divided by 100."""
    net.eval()
    # .clone(): on Apple GPUs (MPS) a slice that does not start at 0 is read wrongly without it
    return torch.cat([net(to_float(X[i:i + bs].clone())) for i in range(0, len(X), bs)])


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ================================================================= progress
class Progress:
    """Optional progress bar for the Claude Code status line (does nothing
    unless ~/.claude exists or PROGRESS_PATH is set)."""
    def __init__(self, label, total):
        p = os.environ.get("PROGRESS_PATH") or os.path.join(os.path.expanduser("~"), ".claude", "train-progress.json")
        self.path = p if os.path.isdir(os.path.dirname(p)) else None
        self.label, self.total, self.done, self.t0 = label, float(total), 0.0, time.time()
        self.write("running")

    def write(self, status, note=""):
        if not self.path:
            return
        try:
            with open(self.path + ".tmp", "w") as f:
                json.dump({"label": self.label, "note": note, "done": self.done, "total": self.total,
                           "started": self.t0, "updated": time.time(), "pid": os.getpid(), "status": status}, f)
            os.replace(self.path + ".tmp", self.path)
        except OSError:
            pass

    def tick(self, amount, note):
        self.done = min(self.done + amount, self.total); self.write("running", note)


# ================================================================= training
def train_one(Xall, meta, name, seed, holdout, out, epochs, limit, dev, prog=None):
    torch.manual_seed(seed); np.random.seed(seed)
    sp = make_split(meta, holdout)
    if limit:                                                      # quick test on a few frames
        sp = {k: v[np.linspace(0, len(v) - 1, min(limit, len(v))).astype(int)] for k, v in sp.items()}
    X = {k: torch.from_numpy(np.ascontiguousarray(Xall[v])).to(dev) for k, v in sp.items()}
    y = {k: torch.tensor(meta.label.to_numpy()[v] / 100, dtype=torch.float32, device=dev) for k, v in sp.items()}
    val_vid = torch.tensor(meta.video_no.to_numpy()[sp["val"]], device=dev)

    def val_mae(pred):                                             # mean of the per-video errors
        err = (pred - y["val"]).abs() * 100
        return torch.stack([err[val_vid == g].mean() for g in val_vid.unique()]).mean().item()

    net = ResNet18().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n_tr = len(X["train"]); per_ep = math.ceil(n_tr / BATCH)
    steps, warm = epochs * per_ep, max(1, min(5 * per_ep, epochs * per_ep // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(                     # warm-up, then cosine decay
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    test_v = int(meta.video_no.to_numpy()[sp["test"][0]])
    print(f"{name}: train {n_tr}, val {len(X['val'])}, test {len(X['test'])} (video {test_v}), {dev}", flush=True)

    best, best_state, curve, t0 = (1e9, -1), None, [], time.time()
    for ep in range(epochs):
        net.train()
        perm, tot = torch.randperm(n_tr, device=dev), 0.0
        for i in range(0, n_tr, BATCH):
            idx = perm[i:i + BATCH]
            loss = F.l1_loss(net(augment(to_float(X["train"][idx]))), y["train"][idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(idx)
        v = val_mae(predict(net, X["val"]))
        curve.append({"epoch": ep + 1, "train_mae": tot / n_tr * 100, "val_mae": v})
        if v < best[0]:
            best = (v, ep + 1)
            best_state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        if (ep + 1) % 10 == 0 or ep == 0 or ep + 1 == epochs:
            print(f"  epoch {ep+1:3d}  train {tot/n_tr*100:6.2f}  val {v:6.2f}  (best {best[0]:.2f} @ {best[1]})", flush=True)
        if prog:
            prog.tick(1, f"{name} epoch {ep+1}/{epochs}")
    minutes = (time.time() - t0) / 60

    last = ((predict(net, X["test"]) - y["test"]).abs() * 100).mean().item()   # last epoch: no choosing
    net.load_state_dict(best_state)
    pred = predict(net, X["test"])
    err = (pred - y["test"]) * 100
    row = {"run": name, "seed": seed, "test_video": test_v, "epochs": epochs, "best_epoch": best[1],
           "val_mae": round(best[0], 3), "test_mae": round(err.abs().mean().item(), 3),
           "test_mae_last_epoch": round(last, 3), "test_bias": round(err.mean().item(), 2),
           "train_minutes": round(minutes, 2), "n_train": n_tr, "n_val": len(X["val"]), "n_test": len(X["test"]),
           "device": dev}
    print(json.dumps(row), flush=True)
    if limit:
        return                                                     # quick test: nothing is saved
    pd.DataFrame({"video": meta.video.to_numpy()[sp["test"]], "frame": meta.frame.to_numpy()[sp["test"]],
                  "label": meta.label.to_numpy()[sp["test"]], "prediction": (pred.cpu().numpy() * 100).round(2)}
                 ).to_csv(os.path.join(out, f"pred_{name}.csv"), index=False)
    with open(os.path.join(out, f"curve_{name}.json"), "w") as f:
        json.dump(curve, f)
    if holdout is None:
        torch.save(best_state, os.path.join(out, f"weights_{name}.pt"))
    res = os.path.join(out, "results.csv")
    old = pd.read_csv(res) if os.path.exists(res) else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])]).to_csv(res, index=False)


# ================================================================== summary
def summarize(out):
    """Final numbers from the saved predictions -> results/summary.txt"""
    mae = lambda d, col="prediction": (d[col] - d.label).abs().mean()
    L = ["FINAL MODEL: ResNet-18 from scratch + augmentation, processed 128x128 input",
         "All errors are mean absolute errors (MAE) in gauge units (0-100 scale).", ""]
    seeds = [pd.read_csv(p) for p in (os.path.join(out, f"pred_seed{s}.csv") for s in SEEDS) if os.path.exists(p)]
    if seeds:
        each = [mae(d) for d in seeds]
        ens = seeds[0].copy(); ens["prediction"] = np.mean([d.prediction.to_numpy() for d in seeds], axis=0)
        L += [f"FIXED SPLIT, test = video {TEST_VIDEO} (the hard video), {len(ens)} frames",
              "  each seed            : " + ", ".join(f"{e:.2f}" for e in each),
              f"  mean of the seeds    : {np.mean(each):.2f} +- {np.std(each, ddof=1) if len(each) > 1 else 0:.2f}",
              f"  seeds averaged       : {mae(ens):.2f}   (one reading per frame = mean of the {len(seeds)} models; "
              f"this is what live_inference.py does)",
              f"  bias of the average  : {(ens.prediction - ens.label).mean():+.2f}", ""]
        ens.to_csv(os.path.join(out, "pred_seeds_averaged.csv"), index=False)
    rows = []
    for k in range(1, 6):
        p = os.path.join(out, f"pred_holdout_video{k}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p); b = (d.prediction - d.label).mean()
            rows.append((k, len(d), d.label.min(), d.label.max(), mae(d), b, (d.prediction - d.label - b).abs().mean()))
    if rows:
        L += ["EACH VIDEO HELD OUT IN TURN (one seed)",
              "  video  frames  readings   MAE    bias   MAE with the constant offset removed"]
        L += [f"  {k:>5}  {n:>6}  {lo:4.0f}-{hi:<4.0f}  {m:5.2f}  {b:+6.2f}  {r:5.2f}" for k, n, lo, hi, m, b, r in rows]
        L += [f"  mean over the videos: {np.mean([r[4] for r in rows]):.2f}", ""]
    if os.path.exists(os.path.join(ARRAYS, "meta.csv")) or os.path.exists(LABELS):
        lab = pd.read_csv(LABELS); lab = lab[(lab.source != "rejected") & lab.label.notna() & lab.m00.notna()]
        no = lab.video.map({v: i + 1 for i, v in enumerate(sorted(lab.video.unique()))})
        const = lab.label[no.isin(TRAIN_VIDEOS)].mean()
        L += [f"CONSTANT BASELINE (always answer {const:.1f}, the mean training label): "
              f"{(lab.label[no == TEST_VIDEO] - const).abs().mean():.2f} on video {TEST_VIDEO}"]
    txt = "\n".join(L)
    print("\n" + txt)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["fixed", "holdout", "summary"], default=None)
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--limit", type=int, default=None, help="use only N frames per split (quick test, nothing saved)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.only != "summary":
        Xall, meta = prepare_data()
        dev = pick_device()
        runs = []
        if a.only in (None, "fixed"):
            runs += [(f"seed{s}", s, None) for s in SEEDS]
        if a.only in (None, "holdout"):
            runs += [(f"holdout_video{k}", 0, k) for k in range(1, 6)]
        res = os.path.join(a.out, "results.csv")
        done = set(pd.read_csv(res).run) if os.path.exists(res) else set()
        todo = [r for r in runs if r[0] not in done or a.limit]
        for r in runs:
            if r not in todo:
                print("already done:", r[0])
        prog = Progress("gauge final training", len(todo) * a.epochs) if todo else None
        for name, seed, holdout in todo:
            train_one(Xall, meta, name, seed, holdout, a.out, a.epochs, a.limit, dev, prog)
        if prog:
            prog.done = prog.total; prog.write("done")
    if not a.limit:
        summarize(a.out)


if __name__ == "__main__":
    main()
