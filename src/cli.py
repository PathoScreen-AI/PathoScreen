import argparse
import sys

from src.config import PATHWAY_NAMES


def main():
    parser = argparse.ArgumentParser(
        prog="pathoscreen", description="PathoScreen: MASLD Perturbation Prediction"
    )
    subparsers = parser.add_subparsers(
        dest="command", help="Available commands", required=True
    )

    # ==========================================
    # --- 1. Train Command (Phase 1) ---
    # ==========================================
    train_parser = subparsers.add_parser(
        "train", help="[Phase 1] Train a model for a specific pathway"
    )
    train_parser.add_argument(
        "--pathway_id",
        type=int,
        required=True,
        help="Pathway ID (0-6 for default MASLD pathways, or a custom integer for new pathways)",
    )
    train_parser.add_argument(
        "--config", type=str, default="configs/default_train.yaml"
    )
    train_parser.add_argument("--output_root", type=str, default="output")
    train_parser.add_argument("--gpu", type=int, default=0)
    train_parser.add_argument(
        "--smiles_cache",
        type=str,
        default=None,
        help="Path to pre-computed SMILES graph cache",
    )

    # ==========================================
    # --- 2. Predict Command (Phase 2) ---
    # ==========================================
    pred_parser = subparsers.add_parser(
        "predict",
        help="[Phase 2] Run inference on candidate compounds using custom or pre-trained models",
    )
    pred_parser.add_argument("--pathway_id", type=int, required=True)
    pred_parser.add_argument(
        "--config",
        type=str,
        default="configs/default_train.yaml",
        help="Path to config file matching the trained model architecture",
    )
    pred_parser.add_argument("--input_csv", type=str, required=True)
    pred_parser.add_argument(
        "--emb_path",
        type=str,
        required=True,
        help="Path to cell embeddings. Supports multiple cells (.pkl) or a single cell (.npy)",
    )
    pred_parser.add_argument("--emb_dir", type=str, default=None)
    pred_parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Specific model checkpoint path (if not using default output path)",
    )
    pred_parser.add_argument("--output_csv", type=str, default=None)
    pred_parser.add_argument("--output_root", type=str, default="output")
    pred_parser.add_argument(
        "--smiles_cache",
        type=str,
        required=True,
        help="Path to SMILES cache (.pkl). MUST be pre-built for the specific compounds in your --input_csv using the 'build-cache' command.",
    )
    pred_parser.add_argument(
        "--use_pretrained",
        action="store_true",
        help="Flag to use the provided pre-trained models. If omitted, uses your custom trained models from Phase 1.",
    )
    pred_parser.add_argument("--batch_size", type=int, default=32)
    pred_parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fallback threshold if no json is provided",
    )
    pred_parser.add_argument(
        "--thresholds_json",
        type=str,
        default=None,
        help="Path to custom thresholds.json from Phase 1",
    )
    pred_parser.add_argument(
        "--calibrator_path",
        type=str,
        default=None,
        help="Path to custom isotonic calibrator. Extracted automatically if omitted.",
    )
    pred_parser.add_argument("--allow_missing_cell", action="store_true")

    # ==========================================
    # --- 3. Calibrate Command (Phase 1) ---
    # ==========================================
    calib_parser = subparsers.add_parser(
        "calibrate",
        help="[Phase 1] Train isotonic calibrators for newly trained models",
    )
    calib_parser.add_argument(
        "--pathway_ids",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4, 5, 6],
        help="List of pathway IDs to calibrate",
    )
    calib_parser.add_argument(
        "--config",
        type=str,
        default="configs/default_train.yaml",
        help="Path to config file for custom architectures",
    )
    calib_parser.add_argument("--test_data_root", type=str, required=True)
    calib_parser.add_argument("--emb_path", type=str, required=True)
    calib_parser.add_argument("--output_root", type=str, default="output")
    calib_parser.add_argument(
        "--use_pretrained",
        action="store_true",
        help="Load official pretrained checkpoints from checkpoints/P{id}.pt and save "
             "calibrators back to checkpoints/ alongside brier_scores.json",
    )
    calib_parser.add_argument(
        "--smiles_cache",
        type=str,
        default=None,
        help="Path to pre-computed SMILES graph cache (used when --use_pretrained is set)",
    )

    # ==========================================
    # --- 4. Build Cache Command (Data Prep) ---
    # ==========================================
    cache_parser = subparsers.add_parser(
        "build-cache", help="[Data Prep] Pre-compute SMILES graph cache"
    )
    cache_parser.add_argument(
        "--input_csv", type=str, default=None, help="Candidates CSV file"
    )
    cache_parser.add_argument(
        "--pathways_root",
        type=str,
        default=None,
        help="Root directory containing pathway datasets",
    )
    cache_parser.add_argument(
        "--output_path", type=str, required=True, help="Output path for the .pkl cache"
    )

    # ==========================================
    # --- 5. Rank Command (Phase 3) ---
    # ==========================================
    rank_parser = subparsers.add_parser(
        "rank",
        help="[Phase 3] Rank screened candidates across all pathways using Vote Count and PCS",
    )
    rank_parser.add_argument(
        "--pred_dir",
        type=str,
        required=True,
        help="Directory containing prediction CSVs (from Phase 2)",
    )
    rank_parser.add_argument(
        "--output_file", type=str, required=True, help="Output ranked CSV"
    )
    rank_parser.add_argument(
        "--brier_json",
        type=str,
        default=None,
        help="Optional: Path to custom brier_scores.json from Phase 1 calibration",
    )
    rank_parser.add_argument(
        "--calibrator_dir",
        type=str,
        default="checkpoints",
        help="Directory containing isotonic calibrators",
    )

    args = parser.parse_args()

    # Route commands to their respective core logic in src/
    if args.command == "train":
        from src.engine.train_pipeline import run_training

        run_training(args)
    elif args.command == "predict":
        from src.engine.inference_pipeline import run_inference

        run_inference(args)
    elif args.command == "calibrate":
        from src.engine.calibration_pipeline import run_calibration

        run_calibration(args)
    elif args.command == "build-cache":
        from src.data.cache import build_smiles_cache

        build_smiles_cache(args)
    elif args.command == "rank":
        from src.utils import generate_final_ranking

        generate_final_ranking(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
