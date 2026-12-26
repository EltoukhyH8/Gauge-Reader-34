"""
live_inference.py - read the gauge from a live stream and output annotated images.

  python live_inference.py --source 0                         # webcam number 0
  python live_inference.py --source rtsp://192.168.1.20/live  # network camera / stream URL
  python live_inference.py --source data/videos/<file>.mp4 --save results/demo.mp4 --no-show

For every frame:
  1. find the dial and crop it      (classical image processing from label_videos.py)
  2. read the crop with the final model: the three trained ResNet-18 networks
     (results/weights_seed0..2.pt), averaged into one reading
  3. draw the reading on the frame

Output
  - a window with the annotated stream (press q to stop), unless --no-show
  - the latest annotated frame as an image, rewritten every frame (--image,
    default results/live_annotated.jpg)
  - optionally the whole annotated stream as a video (--save) and the readings as a table (--csv)

From Python:
    from live_inference import GaugeReader
    reader = GaugeReader()
    annotated, value = reader.read(frame)        # frame: BGR image; value: 0-100, or None if no dial was found
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse, glob, time
from collections import deque
import cv2
import numpy as np
import torch
from label_videos import find_dial, rectify
from train_final import ResNet18, crop_dial, pick_device, RESULTS

FONT, AA = cv2.FONT_HERSHEY_SIMPLEX, cv2.LINE_AA


class GaugeReader:
    def __init__(self, weights=None, device=None, smooth=1):
        """weights: list of .pt files (default: results/weights_seed*.pt).
        smooth: report the median of the last `smooth` readings (1 = no smoothing)."""
        weights = weights or sorted(glob.glob(os.path.join(RESULTS, "weights_seed*.pt")))
        if not weights:
            raise FileNotFoundError("no weights found: run train_final.py first, or pass --weights")
        self.dev = device or pick_device()
        self.nets = []
        for w in weights:
            net = ResNet18()
            net.load_state_dict(torch.load(w, map_location="cpu"))
            self.nets.append(net.to(self.dev).eval())
        self.recent = deque(maxlen=max(1, smooth))

    @torch.no_grad()
    def read(self, frame):
        """BGR frame -> (annotated frame, reading or None)."""
        out = frame.copy()
        ellipse = find_dial(frame)
        if ellipse is None:
            self.recent.clear()
            _panel(out, "no dial found", None)
            return out, None
        crop = crop_dial(frame, rectify(frame, ellipse))                 # RGB 128x128, as in training
        x = torch.from_numpy(crop).to(self.dev).permute(2, 0, 1).float().div(255).unsqueeze(0)
        each = [float(net(x).item()) * 100 for net in self.nets]
        self.recent.append(float(np.mean(each)))
        value = float(np.median(self.recent))
        cv2.ellipse(out, ellipse, (80, 220, 80), 2, AA)
        _panel(out, f"{value:5.1f}", each)
        _inset(out, crop)
        return out, value


def _text(im, s, xy, scale, col, th):
    cv2.putText(im, s, xy, FONT, scale, (0, 0, 0), th + 3, AA)
    cv2.putText(im, s, xy, FONT, scale, col, th, AA)


def _panel(im, main, each):
    """Dark band at the top with the reading."""
    k = max(0.5, min(im.shape[1], im.shape[0] * 2) / 1000)                # scale with the frame size
    h = int(110 * k)
    im[:h] = (im[:h] * 0.35).astype(np.uint8)
    if each is None:
        _text(im, main, (int(14 * k), int(66 * k)), 1.1 * k, (200, 200, 200), max(1, int(2 * k)))
        return
    _text(im, "Gauge reading", (int(14 * k), int(34 * k)), 0.75 * k, (255, 255, 255), max(1, int(2 * k)))
    _text(im, main, (int(225 * k), int(58 * k)), 1.9 * k, (80, 220, 80), max(2, int(3 * k)))
    _text(im, "models: " + "  ".join(f"{e:.1f}" for e in each), (int(14 * k), int(92 * k)),
          0.55 * k, (220, 220, 220), 1)


def _inset(im, crop_rgb):
    """The image the network was given, bottom right."""
    s = int(min(im.shape[:2]) * 0.3)
    H, W = im.shape[:2]
    im[H - s - 8:H - 8, W - s - 8:W - 8] = cv2.resize(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), (s, s))
    cv2.rectangle(im, (W - s - 8, H - s - 8), (W - 8, H - 8), (255, 255, 255), 1)


def _write_image(path, im):
    tmp = path + ".tmp.jpg"                                               # never leave a half-written image
    cv2.imwrite(tmp, im)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera number, stream URL or video file")
    ap.add_argument("--weights", nargs="*", default=None)
    ap.add_argument("--image", default=os.path.join(RESULTS, "live_annotated.jpg"), help="latest annotated frame")
    ap.add_argument("--save", default=None, help="also write the annotated stream to this .mp4")
    ap.add_argument("--csv", default=None, help="also write frame number, time and reading to this file")
    ap.add_argument("--smooth", type=int, default=1, help="median over the last N readings (default 1 = off)")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()

    live = a.source.isdigit() or "://" in a.source
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    if live:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                               # always work on the newest frame
    reader = GaugeReader(a.weights, smooth=a.smooth)
    print(f"{len(reader.nets)} model(s) on {reader.dev}; source {a.source}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.image)), exist_ok=True)
    writer, rows, n, t0 = None, [], 0, time.time()
    while a.max_frames is None or n < a.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, value = reader.read(frame)
        _write_image(a.image, annotated)
        if a.save:
            if writer is None:
                fps = cap.get(cv2.CAP_PROP_FPS)
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"avc1"), fps if 1 < fps < 121 else 25,
                                         (frame.shape[1], frame.shape[0]))
                if not writer.isOpened():
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps if 1 < fps < 121 else 25,
                                             (frame.shape[1], frame.shape[0]))
            writer.write(annotated)
        rows.append((n, round(time.time() - t0, 3), "" if value is None else round(value, 2)))
        n += 1
        if not a.no_show:
            cv2.imshow("gauge", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if n % 100 == 0:
            print(f"{n} frames, {n / (time.time() - t0):.1f} per second, last reading {rows[-1][2]}", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    if not a.no_show:
        cv2.destroyAllWindows()
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("frame,seconds,reading\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    found = sum(r[2] != "" for r in rows)
    print(f"done: {n} frames, a reading on {found}, {n / max(1e-9, time.time() - t0):.1f} frames per second", flush=True)


if __name__ == "__main__":
    main()
