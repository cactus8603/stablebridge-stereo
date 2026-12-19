import numpy as np
import torch

import prepare_stereo


def test_measurement_uses_native_crop_and_same_labeled_pixels_for_every_action(monkeypatch):
    crop = (4, 6)
    monkeypatch.setattr(prepare_stereo, "CROP", crop)
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    target = np.full((8, 10), 80, dtype=np.float32)
    valid = np.ones(target.shape, dtype=bool)
    target[2:6, 2:8] = 3
    target[3, 3] = 100
    valid[3, 3] = False

    def fake_features(model, evidence, candidates, locations, shape, device):
        assert len(candidates) == 3 and locations == ((2, 2),) and shape == crop
        return torch.zeros(1, 3, 227), torch.ones(1, 3, 227)

    def matcher(left, right):
        assert left.shape == right.shape == (1, 3, *crop)
        return torch.ones(1, 1, *crop)

    monkeypatch.setattr(prepare_stereo, "tile_features", fake_features)
    row = prepare_stereo.score_crop(matcher, None, rgb, rgb, target, valid, torch.device("cpu"))
    assert row["valid_pixels"] == 23
    np.testing.assert_array_equal(row["action_abs_px"], [2., 2., 2.])
    np.testing.assert_array_equal(row["action_over_1px_percent"], [100.] * 3)
    np.testing.assert_array_equal(row["action_d1_percent"], [0.] * 3)
    assert row["features1"].shape == row["features8"].shape == (3, 227)
