import numpy as np
import pandas as pd

from oralcls.data import add_demo_labels, letterbox
from oralcls.metrics import route


def test_letterbox_keeps_whole_image():
    img = np.full((100, 300, 3), 255, np.uint8)          # wide white image
    out = letterbox(img, 224)
    assert out.shape == (224, 224, 3)
    assert out[112, 0].tolist() == [255, 255, 255]       # full width kept (no crop)
    assert out[0, 112].tolist() == [0, 0, 0]             # padding top


def test_labels():
    df = add_demo_labels(pd.DataFrame({"source_category": ["Healthy", "Benign", "OPMD", "OCA"]}))
    assert df.l1.tolist() == ["healthy", "benign", "suspicious", "suspicious"]
    assert df.l2.tolist() == ["NA", "NA", "opmd", "oca"]


def test_routing():
    l1 = np.array(["healthy", "suspicious", "benign", "suspicious"])
    l2 = np.array(["oca", "opmd", "oca", "oca"])
    assert route(l1, l2).tolist() == ["healthy", "opmd", "benign", "oca"]
