"""The body size a recording gets when it cannot be measured, or was cached wrong."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from worm_pose_gen import pipeline
from worm_pose_gen.batch_fit import BatchFitConfig
from worm_pose_gen.recording_prior import typical_prior


class PriorFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.params = pipeline.PriorParams(prior_cache=tmp.name)
        self.frames = SimpleNamespace(total=500, path=Path("/data/worm.h5"))
        self.config = BatchFitConfig()
        self.device = torch.device("cpu")

    def test_too_few_usable_fits_give_a_typical_worm(self) -> None:
        with (
            mock.patch.object(pipeline, "segment_frames", return_value=([], [], None)),
            mock.patch.object(pipeline, "bootstrap_prior_from_masks", side_effect=ValueError("only 1 usable")) as fit,
        ):
            prior, _, info = pipeline.resolve_prior(self.frames, self.params, self.config, self.device, model=object())
        self.assertEqual(fit.call_count, 3)  # the sample is enlarged first
        self.assertEqual(prior.frames_used, 0)
        self.assertIn("only 1 usable", prior.source)
        self.assertEqual(info["fallback"], "only 1 usable")

    def test_a_cached_size_no_worm_has_is_measured_again(self) -> None:
        good = typical_prior(self.config.width_coefficients)
        path = pipeline.prior_cache_path(self.params, self.frames.path, self.config.width_coefficients)
        info = {"frames_fit": 1, "seconds": 0.0}
        with mock.patch.object(pipeline, "bootstrap_prior", return_value=(good, info)) as bootstrap:
            replace(good, width_px=0.15 * good.length_px).save(path)
            prior, _, _ = pipeline.resolve_prior(self.frames, self.params, self.config, self.device, model=object())
            self.assertEqual((prior, bootstrap.call_count), (good, 1))
            pipeline.resolve_prior(self.frames, self.params, self.config, self.device, model=object())
            self.assertEqual(bootstrap.call_count, 1)  # the repaired cache is used


if __name__ == "__main__":
    unittest.main()
