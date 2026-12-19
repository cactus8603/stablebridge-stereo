import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
import torch

import predict_stereo
from stablebridge.backbone import DEFAULT_CROCO_ROOT, EXPECTED_CHECKPOINT_SHA256
from stablebridge.treatments import normalize_uint8_rgb


@pytest.mark.parametrize("mode", ["center", "full"])
def test_pair_cli_native_geometry(tmp_path, monkeypatch, mode):
    image = np.arange(9 * 13 * 3, dtype=np.uint8).reshape(9, 13, 3)
    for view in ("left", "right"):
        Image.fromarray(image).save(tmp_path / f"{view}.png")
    manifest = {"dataset": "sintel", "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256}
    bundle = tmp_path / "model.json"
    bundle.write_text(json.dumps(manifest))

    class FakeCroCo(torch.nn.Module):
        head = SimpleNamespace(num_channels=2)

        def forward(self, left, right):
            return torch.cat((left[:, :1], torch.zeros_like(left[:, :1])), dim=1)

    class FakeRouter:
        def __init__(self, *args, **kwargs):
            pass

        def route_locations(self, left, right, locations):
            # A nonidentity transform must be visible in the resulting disparity.
            return SimpleNamespace(selected_pair=(255 - left, 255 - right),
                                   diagnostics={"action_name": "synthetic", "tile_locations_yx": list(locations),
                                                "tile_action_ids": ["P1"] * len(locations)})

        def route(self, left, right):
            return self.route_locations(left, right, [(0, 0), (4, 6)])

    monkeypatch.setattr(predict_stereo, "CroCoStereoAdapter", lambda **kwargs: SimpleNamespace(
        model=FakeCroCo(), device="cpu", crop=(4, 6), tile_overlap=0.5,
        tile_conf_mode="conf_expsigmoid_10_5", with_confidence=True))
    monkeypatch.setattr(predict_stereo, "StableBridgeRouter", FakeRouter)
    monkeypatch.syspath_prepend(str(DEFAULT_CROCO_ROOT))
    output = tmp_path / "result"
    args = ["--left", str(tmp_path / "left.png"), "--right", str(tmp_path / "right.png"),
            "--bundle", str(bundle), "--output", str(output)]
    if mode == "full":
        args += ["--mode", "full"]
    predict_stereo.main(args)
    expected = normalize_uint8_rgb(255 - image)[0, 0].numpy()
    meta = json.loads((output / "metadata.json").read_text())
    assert meta["bounds_xyxy_half_open"] == ([3, 2, 9, 6] if mode == "center" else [0, 0, 13, 9])
    if mode == "center":
        expected = expected[2:6, 3:9]
        assert meta["route_crop_origins_yx"] == [[2, 3]]
    disparity = np.load(output / "disparity.npy", allow_pickle=False)
    assert disparity.dtype == np.float32
    np.testing.assert_allclose(disparity, expected, atol=1e-6)
    with pytest.raises(FileExistsError):
        predict_stereo.main(args)
