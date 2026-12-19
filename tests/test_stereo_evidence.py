import numpy as np

from analyze_stereo_evidence import at_threshold, calibrate_threshold, rank_curve


def test_d1_calibration_changes_only_the_threshold_objective():
    data = {
        "scene": np.array(["a", "b", "b"]),
        "condition": np.array(["clean", "noise", "noise"]),
        "family": np.array(["clean", "noise", "noise"]),
        "valid_pixels": np.array([5, 10, 15]),
        "action_abs_px": np.array([[1, 2, 1], [3, 2, 3], [3, 2, 3]]),
        "action_d1_percent": np.array([[10, 20, 10], [30, 20, 30], [30, 50, 30]]),
    }
    rows = np.arange(3)
    proposal = np.ones(3, dtype=int)
    scores = np.array([0.1, 0.9, 0.6])
    abs_threshold = calibrate_threshold(data, rows, proposal, scores, "abs_px")
    d1_threshold = calibrate_threshold(data, rows, proposal, scores, "d1_percent")
    np.testing.assert_array_equal(at_threshold(proposal, scores, abs_threshold), [0, 1, 1])
    np.testing.assert_array_equal(at_threshold(proposal, scores, d1_threshold), [0, 1, 0])


def test_rank_curve_holds_pixel_denominator_fixed_at_all_coverages():
    data = {"valid_pixels": np.array([1, 3]), "action_abs_px": np.array([[2, 4, 2], [2, 1, 2]])}
    curve = rank_curve(data, np.arange(2), np.ones(2, dtype=int), np.array([0.2, 0.8]), "abs_px")
    np.testing.assert_allclose(curve["test_error"], [2., 1.25, 1.75])
    assert curve["harmed_count"] == [0, 0, 1]
    assert curve["harm_pct_among_changed"] == [None, 0., 50.]
