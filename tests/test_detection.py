# python -m pytest tests. The network is a fake, the weights are not in the repository
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'METCS767_final_project', 'Computer_Vision'))
import VideoDetection as video


def network(cells):
    # cells: (row, column, box, {class: probability}, confidence, side of the box between 0 and 1)
    probs, scales, boxes = np.zeros((7, 7, 20)), np.zeros((7, 7, 2)), np.zeros((7, 7, 2, 4))
    for row, column, box, classes, confidence, side in cells:
        for name, p in classes.items(): probs[row, column, video.YOLO_TF.classes.index(name)] = p
        scales[row, column, box] = confidence
        boxes[row, column, box] = [0.5, 0.5, side ** 0.5, side ** 0.5]
    return np.concatenate([probs.ravel(), scales.ravel(), boxes.ravel()]).astype('float32')


@pytest.fixture
def yolo(monkeypatch):
    monkeypatch.setattr(video.YOLO_TF, 'build_networks', lambda self: None)
    y = video.YOLO_TF(['', '-imshow', '0', '-disp_console', '0'])
    y.w_img, y.h_img = 700, 700
    return y


def test_boxes_and_classes(yolo):
    result = yolo.interpret_output(network([(3, 2, 0, {'car': 0.90, 'person': 0.95}, 1, 0.2), (0, 6, 1, {'dog': 0.5}, 0.8, 0.1), (6, 0, 0, {'cat': 0.3}, 0.5, 0.1)]))
    # The best class of the first cell, the dog, and nothing under the threshold
    assert [r[0] for r in result] == ['person', 'dog']
    assert np.allclose(result[0][1:], [250, 350, 140, 140, 0.95], atol=1e-3)
    assert np.allclose(result[1][1:], [650, 50, 70, 70, 0.4], atol=1e-3)


def test_iou(yolo):
    assert yolo.iou([0, 0, 2, 2], [0, 0, 2, 2]) == 1
    assert yolo.iou([0, 0, 2, 2], [5, 5, 2, 2]) == 0
    assert np.isclose(yolo.iou([0, 0, 2, 2], [1, 0, 2, 2]), 1 / 3)


def test_video(yolo, monkeypatch, tmp_path):
    out = cv2.VideoWriter(str(tmp_path / 'v.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for i in range(25): out.write(np.full((48, 64, 3), i * 9, np.uint8))
    out.release()
    monkeypatch.setattr(cv2, 'waitKey', lambda n: -1)
    yolo.x, yolo.fc_32 = 'x', 'out'
    yolo.sess = type('Session', (), {'run': lambda self, op, feed_dict: [network([(3, 3, 0, {'person': 0.9}, 1, 0.5)])]})()
    yolo.filewrite_txt = yolo.filewrite_img = True
    yolo.tofile_txt, yolo.tofile_img = str(tmp_path / 'out.txt'), str(tmp_path / 'out.jpg')
    for turn in range(2): # the second run starts a new file
        yolo.detect_from_file(str(tmp_path / 'v.avi'))
        lines = (tmp_path / 'out.txt').read_text().split()
        assert [l.split(',')[0] for l in lines] == ['person', 'person'] and [l.split(',')[-1] for l in lines] == ['9', '19']
    assert sorted(p.name for p in tmp_path.glob('*.jpg')) == ['out_000009.jpg', 'out_000019.jpg']
    yolo.tofile_img = str(tmp_path / 'missing' / 'out.jpg')
    with pytest.raises(IOError): yolo.detect_from_file(str(tmp_path / 'v.avi'))
    with pytest.raises(IOError): yolo.detect_from_file(str(tmp_path / 'none.avi'))


def test_missing_value():
    with pytest.raises(SystemExit): video.YOLO_TF(['', '-imshow'])
