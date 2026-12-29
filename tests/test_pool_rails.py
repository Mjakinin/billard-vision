from types import SimpleNamespace

import numpy as np

from app.calibration import TableCalibrator


def test_pool_rail_filter_keeps_separate_and_connected_hands():
    table = SimpleNamespace(config=SimpleNamespace(pockets=[
        SimpleNamespace(x=x) for x in (94, 515, 980) for _ in range(2)
    ]))
    mask = np.zeros((520, 1000), np.uint8)
    mask[69:457, 63:99] = 255
    assert not TableCalibrator.filter_pool_rails(table, mask).any()
    assert mask.any()
    mask[230:290, 800:930] = 255
    result = TableCalibrator.filter_pool_rails(table, mask)
    assert not result[:, :100].any()
    assert result[250, 830]
    mask[240:300, 90:220] = 255
    assert np.array_equal(TableCalibrator.filter_pool_rails(table, mask), mask)


def test_pool_rail_filter_ignores_uncalibrated_tables():
    table = SimpleNamespace(config=SimpleNamespace(pockets=[]))
    mask = np.ones((520, 1000), np.uint8)
    assert TableCalibrator.filter_pool_rails(table, mask) is mask
