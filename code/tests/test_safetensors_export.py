# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Round-trip tests for SafeTensors export/load utilities."""

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

_repo_code = Path(__file__).resolve().parent.parent
if str(_repo_code) not in sys.path:
    sys.path.insert(0, str(_repo_code))

from export.safetensors_utils import save_safetensors, load_safetensors, _build_minimal_cfg
from model.factory import ModelFactory


class TestSafeTensorsRoundTrip(unittest.TestCase):
    """Test save_safetensors / load_safetensors round-trip for fp32 and fp16."""

    # model_id=1 is the smallest public model — fast to instantiate on CPU.
    MODEL_ID = 1

    def _make_model(self, dtype: str) -> torch.nn.Module:
        cfg = _build_minimal_cfg(self.MODEL_ID)
        model = ModelFactory.create_model(cfg)
        if dtype == "fp16":
            model = model.half()
        return model

    def _assert_state_dicts_close(self, a: dict, b: dict, atol: float):
        self.assertEqual(set(a.keys()), set(b.keys()))
        for key in a:
            torch.testing.assert_close(a[key].float(), b[key].float(), atol=atol, rtol=0)

    def test_round_trip_fp32(self):
        model = self._make_model("fp32")
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        save_safetensors(model, path, model_id=self.MODEL_ID, dtype="fp32")
        loaded, metadata = load_safetensors(path, device="cpu")

        self.assertEqual(metadata["quant_format"], "fp32")
        self.assertEqual(int(metadata["model_id"]), self.MODEL_ID)
        self.assertEqual(next(iter(loaded.parameters())).dtype, torch.float32)
        self._assert_state_dicts_close(model.state_dict(), loaded.state_dict(), atol=0.0)

    def test_round_trip_fp16(self):
        model = self._make_model("fp16")
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        save_safetensors(model, path, model_id=self.MODEL_ID, dtype="fp16")
        loaded, metadata = load_safetensors(path, device="cpu")

        self.assertEqual(metadata["quant_format"], "fp16")
        self.assertEqual(int(metadata["model_id"]), self.MODEL_ID)
        self.assertEqual(next(iter(loaded.parameters())).dtype, torch.float16)
        # fp16 round-trip: weights should be bit-exact (no lossy conversion)
        self._assert_state_dicts_close(model.state_dict(), loaded.state_dict(), atol=0.0)

    def test_metadata_model_id_auto_detect(self):
        """load_safetensors with model_id=None should resolve from file metadata."""
        model = self._make_model("fp32")
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        save_safetensors(model, path, model_id=self.MODEL_ID, dtype="fp32")
        loaded, metadata = load_safetensors(path, model_id=None, device="cpu")
        self.assertEqual(int(metadata["model_id"]), self.MODEL_ID)
        self.assertIsNotNone(loaded)

    def test_missing_model_id_raises(self):
        """load_safetensors should raise if metadata has no model_id and none provided."""
        from safetensors.torch import save_file
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        dummy = {"weight": torch.zeros(4)}
        save_file(dummy, path, metadata={"quant_format": "fp32"})  # no model_id key

        with self.assertRaises(ValueError):
            load_safetensors(path, model_id=None, device="cpu")

    def test_invalid_dtype_raises(self):
        model = self._make_model("fp32")
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        with self.assertRaises(ValueError):
            save_safetensors(model, path, model_id=self.MODEL_ID, dtype="int8")

    def test_round_trip_model_b(self):
        """String model ids (color-code cascade model "B") round-trip end to end."""
        cfg = _build_minimal_cfg("B")
        self.assertEqual(cfg.code, "color")
        model = ModelFactory.create_model(cfg)
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        save_safetensors(model, path, model_id="B", dtype="fp32")
        loaded, metadata = load_safetensors(path, model_id=None, device="cpu")

        self.assertEqual(metadata["model_id"], "B")
        self.assertEqual(metadata["model_version"], "predecoder_memory_cascade")
        self._assert_state_dicts_close(model.state_dict(), loaded.state_dict(), atol=0.0)

        # Lower-case alias normalizes through the registry
        loaded_alias, _ = load_safetensors(path, model_id="b", device="cpu")
        self.assertIsNotNone(loaded_alias)

    def test_round_trip_model_b_ultra(self):
        """The larger cascade model "B-ULTRA" builds from file metadata and round-trips."""
        model = ModelFactory.create_model(_build_minimal_cfg("B-ULTRA"))
        # Plain Conv3d stem + 11 bottleneck blocks, as in the Experimental-Ultra checkpoints.
        self.assertIsInstance(model.input_block, torch.nn.Conv3d)
        self.assertEqual(len(model.blocks), 11)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 25_397_764)
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        save_safetensors(
            model, path, model_id="B-ULTRA", dtype="fp32", extra_metadata={"code": "surface"}
        )
        loaded, metadata = load_safetensors(path, model_id=None, device="cpu")

        self.assertEqual(metadata["model_id"], "B-ULTRA")
        self.assertEqual(metadata["model_version"], "predecoder_memory_cascade")
        self.assertEqual(metadata["receptive_field"], "25")
        self.assertEqual(metadata["code"], "surface")
        self.assertEqual(sum(p.numel() for p in loaded.parameters()), 25_397_764)
        self._assert_state_dicts_close(model.state_dict(), loaded.state_dict(), atol=0.0)

        # The loaded module is fully convolutional: any (T, D, D) window keeps its shape.
        loaded.eval()
        with torch.no_grad():
            out = loaded(torch.rand(1, 4, 3, 3, 3))
        self.assertEqual(tuple(out.shape), (1, 4, 3, 3, 3))
        self.assertTrue(torch.isfinite(out).all())

        # Lower-case alias normalizes through the registry
        loaded_alias, _ = load_safetensors(path, model_id="b-ultra", device="cpu")
        self.assertIsNotNone(loaded_alias)


class TestSafeTensorsRunPyIntegration(unittest.TestCase):
    """Test PREDECODER_SAFETENSORS_CHECKPOINT code path in workflows/run.py."""

    MODEL_ID = 1

    def _make_dist(self):
        dist = types.SimpleNamespace(rank=0, device=torch.device("cpu"))
        return dist

    def _make_cfg(self, code=None):
        from omegaconf import OmegaConf
        cfg = _build_minimal_cfg(self.MODEL_ID)
        cfg = OmegaConf.merge(
            cfg,
            OmegaConf.create({
                "workflow": {
                    "task": "inference"
                },
                "enable_fp16": False,
            }),
        )
        if code is not None:
            cfg.code = code
        return cfg

    def _save_cascade_file(self, model_id, code=None):
        """Save a randomly initialized cascade model; `code` goes into the file metadata."""
        model = ModelFactory.create_model(_build_minimal_cfg(model_id))
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)
        extra_metadata = {"code": code} if code is not None else None
        save_safetensors(
            model, path, model_id=model_id, dtype="fp32", extra_metadata=extra_metadata
        )
        return model, path

    def _run_load_model(self, safetensors_path, cfg=None, dist=None):
        from workflows.run import _load_model
        if cfg is None:
            cfg = self._make_cfg()
        if dist is None:
            dist = self._make_dist()
        # _ensure_inference_io_channels requires a full data pipeline; patch it out
        # since we are only testing the SafeTensors loading code path.
        with patch("workflows.run._ensure_inference_io_channels"), \
             patch.dict(os.environ, {"PREDECODER_SAFETENSORS_CHECKPOINT": safetensors_path}):
            return _load_model(cfg, dist), cfg

    def test_env_var_loads_fp32_model(self):
        """PREDECODER_SAFETENSORS_CHECKPOINT causes _load_model to load from .safetensors."""
        model = ModelFactory.create_model(_build_minimal_cfg(self.MODEL_ID))
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        save_safetensors(model, path, model_id=self.MODEL_ID, dtype="fp32")
        loaded, cfg = self._run_load_model(path)

        self.assertEqual(next(iter(loaded.parameters())).dtype, torch.float32)
        self.assertFalse(cfg.enable_fp16)
        # Weights must match the original model
        for key in model.state_dict():
            torch.testing.assert_close(
                model.state_dict()[key].float(),
                loaded.state_dict()[key].float(),
                atol=0.0,
                rtol=0,
            )

    def test_env_var_loads_fp16_model_and_sets_flag(self):
        """fp16 .safetensors sets cfg.enable_fp16 and returns a half-precision model."""
        model = ModelFactory.create_model(_build_minimal_cfg(self.MODEL_ID)).half()
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = f.name
        self.addCleanup(os.unlink, path)

        save_safetensors(model, path, model_id=self.MODEL_ID, dtype="fp16")
        loaded, cfg = self._run_load_model(path)

        self.assertEqual(next(iter(loaded.parameters())).dtype, torch.float16)
        self.assertTrue(cfg.enable_fp16)

    def test_surface_cascade_file_loads_with_surface_config(self):
        """A cascade file with code=surface in its metadata runs under a surface config."""
        model, path = self._save_cascade_file("B-ULTRA", code="surface")
        loaded, _ = self._run_load_model(path, cfg=self._make_cfg(code="surface"))

        self.assertEqual(sum(p.numel() for p in loaded.parameters()), 25_397_764)
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(loaded.state_dict()[key], tensor), msg=key)

    def test_color_cascade_file_loads_with_color_config(self):
        """A cascade file with code=color in its metadata runs under a color config."""
        _, path = self._save_cascade_file("B-ULTRA", code="color")
        loaded, _ = self._run_load_model(path, cfg=self._make_cfg(code="color"))
        self.assertEqual(sum(p.numel() for p in loaded.parameters()), 25_397_764)

    def test_file_code_mismatch_raises(self):
        """The `code` in the file metadata must match the code family of the runtime config."""
        _, surface_path = self._save_cascade_file("B", code="surface")
        with self.assertRaisesRegex(ValueError, "code='surface' in its metadata"):
            self._run_load_model(surface_path, cfg=self._make_cfg(code="color"))

        _, color_path = self._save_cascade_file("B", code="color")
        with self.assertRaisesRegex(ValueError, "code='color' in its metadata"):
            self._run_load_model(color_path, cfg=self._make_cfg(code="surface"))

    def test_model_b_file_without_code_is_color_only(self):
        """A model "B" file without `code` metadata keeps the color-only rule."""
        _, path = self._save_cascade_file("B")
        with self.assertRaisesRegex(ValueError, "color-code cascade model"):
            self._run_load_model(path, cfg=self._make_cfg(code="surface"))

        loaded, _ = self._run_load_model(path, cfg=self._make_cfg(code="color"))
        self.assertEqual(sum(p.numel() for p in loaded.parameters()), 2_936_580)

    def test_empty_env_var_skips_safetensors_path(self):
        """When env var is unset, _load_model falls through to the normal .pt path."""
        from workflows.run import _load_model
        cfg = self._make_cfg()
        dist = self._make_dist()

        with patch("workflows.run._ensure_inference_io_channels"), \
             patch("workflows.run.ModelFactory") as mock_factory, \
             patch.dict(os.environ, {"PREDECODER_SAFETENSORS_CHECKPOINT": ""}):
            mock_model = unittest.mock.MagicMock()
            mock_factory.create_model.return_value = mock_model
            mock_model.to.return_value = mock_model
            # The normal path raises because no checkpoint dir exists; that is expected.
            try:
                _load_model(cfg, dist)
            except Exception:
                pass
            # Key assertion: ModelFactory.create_model was called (not the safetensors path)
            mock_factory.create_model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
