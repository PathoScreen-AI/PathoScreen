import json
import os
from pathlib import Path

import torch
import yaml

from src.config import get_config
from src.data.dataset import PathoScreenDataset
from src.models import PathoScreen
from src.paths import PathoScreenPaths
from src.utils import InferenceEngine, ModelCalibrator


def run_calibration(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_pretrained = getattr(args, "use_pretrained", False)

    if use_pretrained:
        output_root = "checkpoints"
        summary_path = os.path.join(output_root, "brier_scores.json")
        print("[Calibrate] --use_pretrained: loading from checkpoints/ and saving back there.")
    else:
        output_root = getattr(args, "output_root", "output")
        summary_path = os.path.join(output_root, "brier_scores.json")

    os.makedirs(output_root, exist_ok=True)

    brier_scores = {}
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r") as f:
                brier_scores = json.load(f)
        except json.JSONDecodeError:
            brier_scores = {}

    model_cfg = {}
    if not use_pretrained and hasattr(args, "config") and args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            full_cfg = yaml.safe_load(f)
        model_cfg = full_cfg.get("model", {})

    smiles_cache = getattr(args, "smiles_cache", None)

    for pid in args.pathway_ids:
        print(f"\n[Calibrate] Processing Pathway P{pid}...")

        # Resolve checkpoint path
        if use_pretrained:
            ckpt_path = f"checkpoints/P{pid}.pt"
        else:
            paths = PathoScreenPaths(Path(output_root), pid)
            ckpt_path = str(paths.checkpoint_best())

        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}. Skipping.")
            continue

        # Construct test path
        csv_path = os.path.join(args.test_data_root, f"P{pid}", "test.csv")
        if not os.path.exists(csv_path):
            print(f"Test data not found: {csv_path}. Skipping.")
            continue

        dataset = PathoScreenDataset(
            csv_path,
            mode="train",
            emb_path=args.emb_path,
            smiles_cache_path=smiles_cache,
        )

        # Load Model
        config = get_config(pid, model_cfg)
        model = PathoScreen(config, device).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        # Predict Raw (uncalibrated) probabilities
        engine = InferenceEngine(model, device)
        raw_probs = engine.predict(dataset)
        labels = dataset.get_labels()

        # Fit Calibrator — Brier score is computed on raw probs before calibration
        calibrator = ModelCalibrator(pid)
        bs = calibrator.fit(raw_probs, labels)

        # Resolve save directory
        if use_pretrained:
            save_dir = output_root  # checkpoints/
            # Override save path to match expected filename in checkpoints/
            os.makedirs(save_dir, exist_ok=True)
            import pickle
            calib_path = os.path.join(save_dir, f"P{pid}_isotonic.pkl")
            with open(calib_path, "wb") as f:
                pickle.dump(calibrator, f)
            save_path = calib_path
        else:
            paths = PathoScreenPaths(Path(output_root), pid)
            save_path = calibrator.save(paths.calibration_dir)

        brier_scores[str(pid)] = float(bs)
        print(f"Saved calibrator to {save_path} (Brier={bs:.4f})")

    # Save summary
    with open(summary_path, "w") as f:
        json.dump(brier_scores, f, indent=4)
    print(f"\nAll calibration finished. Summary saved to {summary_path}")
