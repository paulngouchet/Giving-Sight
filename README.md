# Giving-Sight

The computer vision part of my final project for METCS767. It finds 20 kinds of objects in a video (person, car, chair, dog, bus...) with YOLO version 1, small model, in TensorFlow.

## What is in the folder
| Path | What |
|---|---|
| `METCS767_final_project/Computer_Vision/VideoDetection.py` | the detection |
| `METCS767_final_project/Computer_Vision/YOLO_weight_extractor/` | sources of the tool that converts the weights of darknet for TensorFlow |
| `tests/` | tests with a fake network |

## Install
Python 3.12:
```
pip install -r requirements.txt
```
The trained weights are not in the repository. Put `YOLO_small.ckpt` in `METCS767_final_project/Computer_Vision/weights/`.

## Run
```
cd METCS767_final_project/Computer_Vision
python VideoDetection.py -fromfile video.mp4 -imshow 1
```
It was tried with random weights and a small video, not with the real weights.

| Option | Effect |
|---|---|
| `-fromfile path` | the video |
| `-imshow 0` or `1` | shows the frames, 1 when not given |
| `-disp_console 0` or `1` | messages, 1 when not given |
| `-tofile_txt path` | saves the detections: class, x, y, half of the width, half of the height, score, number of the frame |
| `-tofile_img path` | saves the pictures with the boxes, `out.jpg` gives `out_000009.jpg`, `out_000019.jpg`... |

One frame out of 10 is analysed. Press q in the window to stop.

## Tests
```
pip install pytest
python -m pytest tests
```

## How it works
The picture is cut in 7 x 7 cells. For each cell the network gives 2 boxes and the probability of the 20 classes. The scores above 0.2 are kept, and when two boxes cover the same place only the best one stays.

## Known limits
- When a person is on a bicycle, one of the two can be lost because the boxes cover the same place.
- x and y are the center of the box.
- The training is not written.

## State
Class project of 2018, not in use.

## Credits
- YOLO and darknet are by Joseph Redmon. The licence of darknet is in the archive of the weight extractor.
