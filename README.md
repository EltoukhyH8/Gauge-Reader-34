# Reading an analogue gauge from video

One video frame in, one number out: the reading of a dial gauge on its 0-100 scale.

```
gauge_project.ipynb    the whole project in one notebook: data, deterministic method, every experiment, analysis
label_videos.py        the deterministic method (classical image processing); it produced the labels
reference_dial.png     straight-on picture of the dial, used by label_videos.py
train_final.py         trains the final deep learning model and writes results/
live_inference.py      reads the gauge from a camera, stream or video and outputs annotated images
results/               the final model: weights, readings, training curves, summary.txt, a demo video
data/
  videos/              the five videos
  labels/              labels for every frame (labels_all.csv) and the dial orientation (orientation.csv)
  experiments/         saved results of every experiment (round1, round2, round3), loaded by the notebook
  arrays/              image arrays, built automatically on first use (not kept in git)
```

## The final model

ResNet-18 trained from scratch on the cropped dial (128x128) with augmentation. Three seeds are trained and averaged.
All numbers are mean absolute errors in gauge units, measured on a video the model never trained on.

| Test | Error |
| --- | --- |
| Hard video (video 3), three seeds averaged | 2.1 |
| Hard video, mean of the single seeds | 3.6 ± 1.2 |
| Each video held out in turn, average | 5.5 |
| Constant baseline on the hard video | 22.8 |

The full table is in `results/summary.txt`, and how the model was arrived at is in the notebook.

## How to run

```
pip install -r requirements.txt

python train_final.py                    # train the final model (skips runs that are already in results/)
python train_final.py --only summary     # rebuild results/summary.txt from the saved runs

python live_inference.py --source 0                          # webcam
python live_inference.py --source rtsp://<address>           # network stream
python live_inference.py --source data/videos/<file>.mp4 --save results/demo.mp4 --no-show

python label_videos.py                   # rerun the deterministic method on data/videos (rewrites data/labels)
jupyter notebook gauge_project.ipynb
```

`live_inference.py` shows the annotated stream in a window and rewrites `results/live_annotated.jpg` with the latest
annotated frame. From Python:

```python
from live_inference import GaugeReader
reader = GaugeReader()
annotated, value = reader.read(frame)    # frame: BGR image; value: 0-100, or None if no dial is found
```

## Notes

- Training was done on an NVIDIA GPU (about one minute per run). It also runs on an Apple GPU or a CPU, more slowly.
- Live inference finds and crops the dial with the first two steps of the deterministic method; the reading itself
  comes from the network.
- `results/demo_video3.mp4` is `live_inference.py` run on the hard video.
- The notebook loads saved results. Set `RUN = "smoke"` in its first code cell to check that every experiment's code
  runs, or `RUN = "full"` to retrain everything (hours on a GPU).
