import json
import os
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.config import get_config
from src.data.dataset import PathoScreenDataset
from src.models import PathoScreen
from src.paths import PathoScreenPaths
from src.utils import InferenceEngine, ModelCalibrator


def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PathoScreen] Inference P{args.pathway_id} on {device}")

    # Safely get CLI arguments with fallbacks
    output_root = getattr(args, "output_root", "output")
    batch_size = getattr(args, "batch_size", 32)
    allow_missing_cell = getattr(args, "allow_missing_cell", False)

    # 1. Setup paths
    paths = PathoScreenPaths(Path(output_root), args.pathway_id)
    paths.ensure()

    # Determine checkpoint (support Path B: Pretrained)
    if getattr(args, "use_pretrained", False):
        ckpt_path = f"checkpoints/P{args.pathway_id}.pt"
        print(f"Using official pretrained model: {ckpt_path}")
    elif getattr(args, "checkpoint", None):
        ckpt_path = args.checkpoint
    else:
        # Default to trained best
        ckpt_path = str(paths.checkpoint_best())

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # 2. Parse custom architectural config if provided
    model_cfg = {}
    if getattr(args, "use_pretrained", False):
        print(f"Bypassing YAML config override because --use_pretrained is activated.")
    else:
        if hasattr(args, "config") and args.config and os.path.exists(args.config):
            with open(args.config, "r", encoding="utf-8") as f:
                full_cfg = yaml.safe_load(f)
            model_cfg = full_cfg.get("model", {})

    # 3. Load model
    config = get_config(args.pathway_id, model_cfg)
    model = PathoScreen(config, device).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"Loaded weights: {ckpt_path}")

    # 4. Load data
    strict_cell = not allow_missing_cell

    dataset = PathoScreenDataset(
        csv_path=args.input_csv,
        mode="inference",
        emb_path=args.emb_path,
        emb_dir=getattr(args, "emb_dir", None),
        strict_cell=strict_cell,
        smiles_cache_path=getattr(args, "smiles_cache", None),
    )

    # 5. Run inference
    engine = InferenceEngine(model, device)
    raw_probs = engine.predict(dataset, batch_size=batch_size)

    optimal_threshold = getattr(args, "threshold", 0.5)
    OFFICIAL_THRESHOLDS = {
        0: 0.751,
        1: 0.770,
        2: 0.652,
        3: 0.925,
        4: 0.705,
        5: 0.832,
        6: 0.696,
    }

    if getattr(args, "use_pretrained", False):
        optimal_threshold = OFFICIAL_THRESHOLDS.get(args.pathway_id, optimal_threshold)
        print(
            f"Using OFFICIAL pre-trained F1-maximizing threshold: {optimal_threshold}"
        )
    elif getattr(args, "thresholds_json", None) and os.path.exists(
        args.thresholds_json
    ):
        with open(args.thresholds_json, "r") as f:
            th_dict = json.load(f)
        optimal_threshold = float(th_dict.get(str(args.pathway_id), optimal_threshold))
        print(
            f"Loaded CUSTOM F1-maximizing threshold: {optimal_threshold} from {args.thresholds_json}"
        )
    else:
        custom_summary_path = paths.metrics_dir / "train_summary.json"
        if custom_summary_path.exists():
            try:
                with open(custom_summary_path, "r") as f:
                    summary_data = json.load(f)
                if "threshold" in summary_data:
                    optimal_threshold = float(summary_data["threshold"])
                    print(
                        f"Auto-loaded CUSTOM F1-maximizing threshold: {optimal_threshold:.4f} from {custom_summary_path}"
                    )
            except Exception as e:
                print(
                    f"Failed to parse threshold from {custom_summary_path}: {e}. Falling back to {optimal_threshold}."
                )
        else:
            print(
                f"Warning: No train_summary.json found at {custom_summary_path}. Using default fallback threshold: {optimal_threshold}"
            )

    predicted_labels = (raw_probs >= optimal_threshold).astype(int)

    # 6. Calibration
    final_probs = raw_probs
    calib_path = getattr(args, "calibrator_path", None)

    if not calib_path:
        # Try to use the pre-trained isotonic calibrator if use_pretrained is flagged
        if getattr(args, "use_pretrained", False):
            default_calib = f"checkpoints/P{args.pathway_id}_isotonic.pkl"
        else:
            default_calib = paths.calibrator_path()

        if os.path.exists(default_calib):
            calib_path = str(default_calib)

    if calib_path and os.path.exists(calib_path):
        calibrator = ModelCalibrator.load(calib_path)
        if calibrator:
            print(f"Applying calibration: {calib_path}")
            final_probs = calibrator.predict(raw_probs)
        else:
            print("Failed to load calibrator. Using raw probabilities.")
    else:
        print("No calibrator found/provided. Using raw probabilities.")

    # 7. Save results
    df = pd.read_csv(args.input_csv)
    if len(df) != len(final_probs):
        print(f"Warning: Input rows ({len(df)}) != Output scores ({len(final_probs)}).")

    score_col = f"P{args.pathway_id}_score"
    label_col = f"P{args.pathway_id}_label"

    df[score_col] = final_probs
    df[label_col] = predicted_labels

    out_path = getattr(args, "output_csv", None) or str(
        paths.predictions_dir / f"P{args.pathway_id}_candidates_pred.csv"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved predictions: {out_path}")
