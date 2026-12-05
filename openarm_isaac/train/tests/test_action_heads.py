"""CPU checks for the relational head comparison; synthetic inputs only."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from icl.action_heads import action_targets
from icl.camera import CAM, CYL_HEIGHT, TABLE_Z
from icl.model import build_model, decode, loss_fn


torch.set_num_threads(1)
CFG = {"d": 16, "n_cross": 1, "n_spatial": 1, "demo_pointer": True,
       "cams": "overhead", "tokens_dir": "tokens_pool2", "flow_noise": "zero"}
GRIDS = {"overhead": 2}


def make_dataset(root):
    root.mkdir()
    cache = root / "tokens_pool2"
    cache.mkdir()
    count = 4
    meta = {"dim": 8, "cams": {"overhead": {"grid": 2}},
            "frames": [["demo", "start"], ["demo", "end"], ["execution", "start"]]}
    (cache / "meta.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(0)
    np.save(cache / "overhead_patch.npy", rng.normal(size=(count, 3, 4, 8)).astype("float16"))
    np.save(cache / "overhead_cls.npy", rng.normal(size=(count, 3, 8)).astype("float16"))
    record = {"objects": {"cyl0": {"colour": "red", "xy": [0.25, 0.12]},
                          "cup": {"xy": [0.25, 0.20]}},
              "target": "cyl0", "ref": "cup", "relation": "left",
              "goal_xy": [0.25, 0.33], "frames": {"start": {}}}
    pairs = [{"demo": record, "execution": record} for _ in range(count)]
    (root / "index.jsonl").write_text("\n".join(json.dumps(p) for p in pairs))
    pixels = np.tile(CAM.project([0.25, 0.12, TABLE_Z + CYL_HEIGHT / 2]), (count, 1))
    goals = np.tile(CAM.project([0.25, 0.33, TABLE_Z + CYL_HEIGHT / 2]), (count, 1))
    objects = np.full((count, 2, 5, 2), np.nan)
    objects[:, :, 0] = pixels[:, None]
    np.savez(root / "labels_objects.npz", obj_px=objects)
    np.savez(root / "labels2.npz", pick_demo=pixels, pick_execution=pixels,
             goal_demo=goals, goal_execution=goals)


class ActionHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.tokens = {"overhead": torch.randn(2, 3, 4, 8)}
        self.batch = {
            "pick_idx": torch.tensor([0, 3]), "goal_idx": torch.tensor([1, 2]),
            "pick_off": torch.tensor([[0.1, 0.3], [0.4, 0.6]]),
            "goal_off": torch.tensor([[0.2, 0.7], [0.5, 0.8]]),
            "demo_start_idx": torch.tensor([0, 1]), "demo_end_idx": torch.tensor([2, 3]),
        }

    def test_coordinate_roundtrip(self):
        action = action_targets(self.batch, 2)
        pixels = decode({"action": action}, 2, 224)
        torch.testing.assert_close(pixels["pick"], torch.tensor([[22.4, 67.2], [313.6, 358.4]]))
        torch.testing.assert_close(pixels["goal"], torch.tensor([[268.8, 156.8], [112.0, 403.2]]))

    def test_training_gradients_and_checkpoint_reload(self):
        for head in ("pointer", "regression", "flow"):
            with self.subTest(head=head):
                cfg = {**CFG, "action_head": head, "flow_steps": 2}
                model = build_model(cfg, GRIDS, in_dim=8)
                if head == "pointer":
                    output = model(self.tokens)
                else:
                    output = model(self.tokens, action_target=action_targets(self.batch, 2))
                loss, _ = loss_fn(output, self.batch)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertGreater(float(model.proj.weight.grad.abs().sum()), 0)
                self.assertGreater(float(model.dptr_start.weight.grad.abs().sum()), 0)
                model.eval()
                clone = build_model(cfg, GRIDS, in_dim=8).eval()
                clone.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad():
                    first = decode(model(self.tokens), 2, 224)
                    second = decode(clone(self.tokens), 2, 224)
                for name in ("pick", "goal"):
                    torch.testing.assert_close(first[name], second[name])
                    self.assertEqual(first[name].shape, (2, 2))

    def test_legacy_config_and_sorting_decode(self):
        model = build_model(CFG, GRIDS, in_dim=8).eval()
        self.assertNotIn("action_token", model.state_dict())
        with torch.no_grad():
            out = model(self.tokens)
        self.assertEqual(set(out), {"dptr_start_logits", "dptr_end_logits",
                                   "pick_logits", "goal_logits", "pick_off", "goal_off"})
        from icl.sort_model import SortICLModel, decode as sort_decode
        sorting = SortICLModel(in_dim=8, d=16, heads=8, n_spatial=1, n_cross=1,
                               grids=GRIDS, demo_pointer=True, goal_given_pick=True,
                               dest_pointer=True, joint_stop=True, app_context=True).eval()
        with torch.no_grad():
            sort_output = sorting(self.tokens, torch.tensor([[0, 1, 5], [0, 1, 5]]),
                                  torch.ones(2, 3, dtype=torch.bool))
        self.assertEqual(sort_decode(sort_output, 2, 224)["pick"].shape, (2, 2))

    def test_flow_integrates_velocity_and_reuses_context(self):
        model = build_model({**CFG, "action_head": "flow", "flow_steps": 5}, GRIDS, 8).eval()
        context = torch.zeros(2, 4, 16)
        with patch.object(model, "velocity", return_value=torch.ones(2, 4)) as velocity:
            action = model.sample(context)
        torch.testing.assert_close(action, torch.ones(2, 4))
        self.assertEqual(velocity.call_count, 5)

    def test_random_flow_start_is_reproducible(self):
        model = build_model({**CFG, "action_head": "flow", "flow_noise": "random",
                             "flow_steps": 2}, GRIDS, 8).eval()
        with torch.no_grad():
            torch.manual_seed(11)
            first = model(self.tokens)["action"]
            torch.manual_seed(11)
            second = model(self.tokens)["action"]
            torch.manual_seed(12)
            third = model(self.tokens)["action"]
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertFalse(torch.equal(first, third))

    def test_validation_is_repeatable_and_preserves_training_rng(self):
        from icl.data import PairDataset
        from icl.train import evaluate

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "validation"
            make_dataset(root)
            dataset = PairDataset(root, cams=["overhead"], tokens_dir="tokens_pool2")
            try:
                model = build_model({**CFG, "action_head": "flow", "flow_noise": "random",
                                     "flow_steps": 2}, GRIDS, 8).train()
                before = torch.get_rng_state().clone()
                first, first_rows = evaluate(model, dataset, "cpu", eval_seed=23)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertTrue(model.training)
                torch.randn(19)
                before_second = torch.get_rng_state().clone()
                second, second_rows = evaluate(model, dataset, "cpu", eval_seed=23)
                self.assertTrue(torch.equal(before_second, torch.get_rng_state()))
                self.assertEqual(first, second)
                self.assertEqual(first_rows, second_rows)
                self.assertTrue(model.training)
                with patch.object(model, "forward", side_effect=RuntimeError("test failure")):
                    with self.assertRaisesRegex(RuntimeError, "test failure"):
                        evaluate(model, dataset, "cpu", eval_seed=23)
                self.assertTrue(model.training)
                self.assertTrue(torch.equal(before_second, torch.get_rng_state()))
            finally:
                for arrays in (dataset.patch, dataset.cls):
                    for values in arrays.values():
                        values._mmap.close()

    def test_invalid_sampling_settings(self):
        for options in ({"flow_steps": 0}, {"flow_noise": "invalid"}):
            with self.assertRaises(ValueError):
                build_model({**CFG, "action_head": "flow", **options}, GRIDS, 8)

    def test_normal_cli_entry_points(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_data, val_data = root / "train", root / "val"
            make_dataset(train_data)
            make_dataset(val_data)
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

            def run(*arguments):
                result = subprocess.run([sys.executable, *arguments], env=env,
                                        text=True, capture_output=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            for head in ("pointer", "regression", "flow"):
                output = root / head
                run("-m", "icl.train", str(train_data), str(val_data), "--out", str(output),
                    "--device", "cpu", "--workers", "0", "--batch", "2", "--steps", "4",
                    "--eval-every", "4", "--d", "16", "--n-cross", "1", "--n-spatial", "1",
                    "--cams", "overhead", "--tokens-dir", "tokens_pool2", "--fixed-pairs",
                    "--demo-pointer", "--action-head", head, "--flow-steps", "2")
                run("-m", "icl.eval_ckpt", str(output / "best.pt"), str(val_data),
                    "--device", "cpu", "--name", "smoke")
                result = json.loads((output / "eval_smoke.json").read_text())
                self.assertEqual(result["all"]["n"], 4)
                self.assertEqual(len(json.loads((output / "eval_smoke_rows.json").read_text())), 4)
                run("-m", "icl.benchmark_heads", str(output / "best.pt"), str(val_data),
                    "--device", "cpu", "--warmup", "1", "--iterations", "3", "--samples", "2")
                timing = json.loads((output / "latency.json").read_text())
                self.assertGreater(timing["cached_token_policy_ms"]["median"], 0)


if __name__ == "__main__":
    unittest.main()
