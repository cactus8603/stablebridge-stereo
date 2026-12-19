import json
from pathlib import Path

import numpy as np
import pytest
import torch

from stablebridge.backbone import sha256_file
from stablebridge.model import StereoEvidence
from stablebridge.stereo_experiment import calibrate, run_experiment, split_groups


def fixture_archive(path: Path, dataset, evidence):
    rng = np.random.default_rng(6)
    records = []
    for group_id in range(5):
        scene = f"drive:fake_{group_id}" if dataset == "kitti2015" else f"sequence_{group_id}"
        passes = ("",) if dataset == "kitti2015" else ("clean/", "final/")
        for prefix in passes:
            for condition in ("clean", "gaussian_noise"):
                records.append((scene, f"{prefix}{scene}/frame_0001", condition))
    scene, sample, condition = np.asarray(records).T
    n = len(records)
    values = np.column_stack([np.ones(n), np.where(condition == "clean", 1.1, 0.8), np.full(n, 1.2)])
    np.savez(path, dataset=dataset, scene=scene, sample_id=sample, condition=condition,
             family=np.where(condition == "clean", "clean", "noise"),
             evidence_sha256=sha256_file(evidence), checkpoint_sha256="1" * 64,
             features1=rng.normal(size=(n, 3, 227)), features8=rng.normal(size=(n, 3, 227)),
             action_abs_px=values, action_over_1px_percent=10 * values,
             action_d1_percent=3 * values, valid_pixels=rng.integers(5, 100, size=n))


def test_split_never_separates_group_and_ignores_row_order():
    scene = np.repeat(["a", "b", "c", "d", "e"], 3)
    split = split_groups(scene, 17)
    reversed_split = split_groups(scene[::-1], 17)
    for name, rows in split.items():
        assert set(scene[rows]) == set(scene[::-1][reversed_split[name]])
        assert not np.isin(scene[rows], np.delete(scene, rows)).any()
    assert sorted(np.concatenate(list(split.values()))) == list(range(len(scene)))


def test_calibration_cannot_split_tied_scores_and_gates_to_identity():
    teacher = {"condition": np.array(["clean", "corrupted", "corrupted"]),
               "scene": np.array(["s", "s", "s"]), "family": np.array(["clean", "noise", "noise"]),
               "action_abs_px": np.ones((3, 3)),
               "gain_abs_px": np.array([[0, -1., 0], [0, .3, 0], [0, .4, 0]])}
    scores = np.zeros((3, 2, 6))
    assert calibrate(teacher, np.arange(3), scores) > 1


@pytest.mark.parametrize("dataset", ["kitti2015", "sintel"])
def test_training_pipeline_cpu(dataset, tmp_path):
    torch.set_num_threads(1)
    evidence = tmp_path / "fixed-evidence.pt"
    module = StereoEvidence(projection_dim=96)
    torch.save({"projection_dim": 96, "model": module.state_dict()}, evidence)
    archive = tmp_path / "data.npz"
    fixture_archive(archive, dataset, evidence)
    result = tmp_path / "target"
    run_experiment(dataset, archive, evidence, result, device="cpu", epochs=1)
    manifest = json.loads((result / "model.json").read_text())
    report = json.loads((result / "evaluation.json").read_text())
    assert len(manifest["heads"]) == 6
    assert all((result / head["path"]).exists() for head in manifest["heads"])
    assert set(report["groups"]["test"]).isdisjoint(report["groups"]["train"] + report["groups"]["calibration"])
    assert report["test"]["clean"]["metrics"]["abs_px"]["unchanged"]["valid_pixel_mean"] == 1
    if dataset == "sintel":
        assert report["test_by_render_pass"].keys() == {"clean", "final"}
    # Exercise the cached zero-shot inference path with a synthetic Spring-format manifest.
    spring = result / "synthetic-spring.json"
    spring.write_text(json.dumps({**manifest, "method_id": "croco-stablebridge-final"}))
    from stablebridge.stereo_experiment import load_archive, score_spring
    data, features = load_archive(archive, dataset, sha256_file(evidence))
    rows = split_groups(data["scene"], 17)["test"]
    prediction = score_spring(spring, sha256_file(evidence), "1" * 64, features, rows, "cpu")
    with np.load(result / "heldout_predictions.npz") as held:
        np.testing.assert_array_equal(prediction, held["action"][held["split"] == "test"])


def test_spring_initialization_preserves_matching_head_and_rejects_wrong_seed(tmp_path):
    from types import SimpleNamespace
    from stablebridge.model import EvidenceProbe
    from stablebridge.optimization import train_fold_seed, target_arrays

    torch.set_num_threads(1)
    model = EvidenceProbe(227, 128)
    initial = {"feature_dim": 227, "width": 128, "seed": 100020,
               "model": model.state_dict()}
    feature = np.random.default_rng(9).normal(size=(3, 3, 227)).astype(np.float32)
    arrays = target_arrays({"gain_abs_px": np.zeros((3, 3), dtype=np.float32),
                            "action_abs_px": np.ones((3, 3), dtype=np.float32)})
    args = SimpleNamespace(device="cpu", width=128, learning_rate=0., weight_decay=0.,
                           epochs=1, train_batch_size=2)
    actual, _ = train_fold_seed(feature=feature, arrays=arrays, train=np.array([0, 1]),
                                test=np.array([2]), seed=100020, args=args,
                                initialization=initial)
    model.eval()
    with torch.inference_mode():
        expected = model(torch.from_numpy(feature[[2]])).numpy()
    np.testing.assert_allclose(actual, expected)
    with pytest.raises(ValueError, match="seed mismatch"):
        train_fold_seed(feature=feature, arrays=arrays, train=np.array([0, 1]),
                        test=np.array([2]), seed=43, args=args, initialization=initial)
