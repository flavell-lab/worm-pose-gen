"""The landmark network's checkpoint and predictions, and what the pose stages make of its points."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from worm_pose_gen import pipeline
from worm_pose_gen.body_net import FINAL_CHANNELS
from worm_pose_gen.landmark_net import LandmarkNet, halved, landmark_arrays, load_landmark_net, save_landmark_net
from worm_pose_gen.propagation import landmark_miss, landmark_seeds, tightest_turn
from worm_pose_gen.segmenter import make_unet


class _Spots(torch.nn.Module):
    """Peaks at half-size pixel (x, y) = (10, 6) for the pharynx and (20, 12) for the nose, the nose too weak to report."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full((len(x), 2, *x.shape[2:]), -20.0)
        logits[:, 0, 6, 10], logits[:, 1, 12, 20] = 4.0, -1.0
        return logits


class LandmarkNetTests(unittest.TestCase):
    def test_points_are_in_full_frame_pixels_and_the_recording_ends_are_skipped(self) -> None:
        read: list[int] = []

        def frames(indices: list[int]) -> np.ndarray:
            read.extend(indices)
            return np.zeros((len(indices), 32, 64), np.uint8)

        net = LandmarkNet(_Spots(), (1, 4), np.array([[1.0, 2.0], [0.0, 0.0]]), torch.device("cpu"))
        points = net.predict(frames, range(50), total=50)
        np.testing.assert_allclose(points[4:46, 0, :2], [[21.5, 14.5]] * 42)
        self.assertTrue(np.isnan(points[[0, 3, 46, 49], :, 0]).all())
        self.assertEqual(sorted(read), list(range(50)), "every frame is read once")
        found = landmark_arrays(points)
        self.assertEqual(int(np.isfinite(found["pharynx_xy"][:, 0]).sum()), 42)
        self.assertFalse(np.isfinite(found["nose_xy"]).any())

    def test_a_checkpoint_loads_as_it_was_saved(self) -> None:
        network = make_unet("resnet18", pretrained=False, in_channels=2, out_channels=2, final_channels=FINAL_CHANNELS).eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "net.pt"
            save_landmark_net(path, network, encoder="resnet18", lags=[1], shift=np.ones((2, 2)))
            loaded = load_landmark_net(path, "cpu")
            torch.save({"state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "not a landmark network"):
                load_landmark_net(path, "cpu")
        x = torch.rand(1, 2, 64, 64)
        torch.testing.assert_close(loaded.network(x), network(x))
        self.assertEqual(loaded.lags, (1,))

    def test_halving_averages_four_pixels(self) -> None:
        frame = np.array([[[0, 2, 10, 10], [4, 6, 10, 14]]], np.uint8)
        np.testing.assert_array_equal(halved(frame), [[[3, 11]]])
        with self.assertRaises(ValueError):
            halved(np.zeros((1, 3, 4), np.uint8))


class LandmarkUseTests(unittest.TestCase):
    def setUp(self) -> None:
        line = np.stack([np.linspace(0.0, 990.0, 100), np.zeros(100)], 1)
        self.arrays = {
            "fitted": np.array([True, True, True, True, False]), "centerline_xy": np.stack([line] * 5),
            "pharynx_xy": np.array([[150.0, 5.0], [800.0, 5.0], [np.nan, np.nan], [150.0, 5.0], [800.0, 5.0]]),
            "nose_xy": np.array([[3.0, 0.0], [np.nan, np.nan], [np.nan, np.nan], [990.0, 0.0], [990.0, 0.0]]),
        }

    def test_only_the_front_of_the_body_can_pass_the_pharynx(self) -> None:
        line = self.arrays["centerline_xy"][0]
        self.assertAlmostEqual(float(landmark_miss(line, np.array([150.0, 5.0]))), 5.0)
        self.assertGreater(float(landmark_miss(line[::-1], np.array([150.0, 5.0]))), 500.0)

    def test_fitted_frames_that_miss_a_landmark_are_seeds(self) -> None:
        self.assertEqual(landmark_seeds(self.arrays).tolist(), [False, True, False, True, False])
        self.assertFalse(landmark_seeds({k: self.arrays[k] for k in ("fitted", "centerline_xy")}).any())

    def test_a_knotted_pose_is_a_seed_and_a_coil_is_not(self) -> None:
        def body(turns: float) -> np.ndarray:
            # Straight, except for a circle of this many turns over the middle fifth.
            heading = np.interp(np.arange(99), [40, 59], [0.0, 2.0 * np.pi * turns])
            return np.concatenate([np.zeros((1, 2)), np.cumsum(np.stack([np.cos(heading), np.sin(heading)], axis=-1), axis=0)]) * 4.0

        curves = np.stack([body(0.0), body(0.5), body(1.0), body(-1.0), np.full((100, 2), np.nan)])
        np.testing.assert_allclose(tightest_turn(curves), [0.0, 180.0, 360.0, 360.0, 0.0], atol=1e-6)
        arrays = {"fitted": np.ones(5, dtype=bool), "centerline_xy": curves}
        self.assertFalse(landmark_seeds(arrays).any())
        arrays["pharynx_xy"] = np.full((5, 2), np.nan)
        self.assertEqual(landmark_seeds(arrays).tolist(), [False, False, True, True, False])

    def test_a_confident_nose_replaces_the_tracked_head_of_the_given_rows(self) -> None:
        self.arrays["head_xy"] = np.full((5, 2), 7.0)
        self.assertEqual(pipeline.heads_from_landmarks(self.arrays, [0, 1, 2]), 1)
        self.assertEqual(self.arrays["head_xy"][:, 0].tolist(), [3.0, 7.0, 7.0, 7.0, 7.0])

    def test_the_landmark_network_needs_the_body_network(self) -> None:
        with self.assertRaisesRegex(ValueError, "body_net"):
            pipeline.build_fit_config(pipeline.FitParams(landmark_net="net.pt"))


if __name__ == "__main__":
    unittest.main()
