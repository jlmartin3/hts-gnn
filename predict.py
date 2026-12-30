#!/usr/bin/env python3
"""
Run GNN inference on a CSV of molecules.

The run_inference(args) function can also be imported and called from Python.

This mirrors the architecture/preprocessing used by
gnn.train.train_fine_tune_high_fidelity, but does NOT train.

Input CSV:
    /home/james/projects/apobec3a-gnn/split_data/AID504724-493011/SD/validate.csv

Expected column:
    neut-smiles

The input may also contain:
    CID, SD, Z-score, DR, XC50, Activity, etc.

Output:
    A copy of the input CSV with a new column:
        SD_pred (configurable with --prediction-column)

The scaler is fit from DR/train.csv, matching the fine-tuning script.
"""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

from gnn.src.graph_models import Estimator
from gnn.src.data_loading import GeometricDataModule

 
DEFAULT_INPUT = (
    "split_data/AID504724-493011/SD/validate.csv"
)

DEFAULT_OUTPUT = (
    "predictions/AID504724-493011/SD.csv"
)

### needed for scaling the output back what the input looks like
DEFAULT_TRAIN = (
    "split_data/AID504724-493011/SD/train.csv"
)

 
def run_inference(args):

    torch.set_num_threads(1)
    pl.seed_everything(0)

    if args.use_cuda and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        args.use_cuda = False

    if not os.path.isfile(args.input_csv):
        raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")

    if not os.path.isfile(args.ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt_path}")

    train_csv = args.train_csv
    if not os.path.isfile(train_csv):
        raise FileNotFoundError(
            f"Training CSV not found: {train_csv}\n"
            "The scaler used during fine-tuning is constructed from this file."
        )

    df = pd.read_csv(args.input_csv, sep="\t" if args.input_csv.endswith(".tsv") else ",")

    if args.smiles_column not in df.columns:
        raise ValueError(
            f"Missing required column '{args.smiles_column}'. "
            f"Columns found: {list(df.columns)}"
        )

    # SMILES are required. Labels are not required for inference.

    if df[args.smiles_column].isna().any():
        raise ValueError("Input contains missing SMILES values.")

    # The existing data loader also expects an ID column.
    # Generate temporary IDs if the input has none.
    df_for_inference = df.copy()

    if args.id_column not in df_for_inference.columns:
        df_for_inference[args.id_column] = np.arange(len(df_for_inference))

    # ------------------------------------------------------------------
    # Build the DataModule exactly like the fine-tuning script:
    #   train_path = DR/train.csv
    #   scaler = data_module.get_scaler()
    #   separate_test_path = inference CSV
    #
    # We use a temporary directory so the user's original validate.csv
    # is never modified.
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="mf_gnn_inference_") as tmpdir:
        test_csv = os.path.join(tmpdir, "test.csv")

        # The existing test loader requires DR, even for prediction.
        # Use a temporary placeholder only when labels are absent.
        if args.label_column not in df_for_inference.columns:
            train_df = pd.read_csv(train_csv)

            if args.label_column not in train_df.columns:
                raise ValueError(
                    f"Training CSV lacks label column '{args.label_column}'."
                )

            placeholder = train_df[args.label_column].dropna().mean()

            if not np.isfinite(placeholder):
                raise ValueError("Could not obtain a valid training-label mean.")

            df_for_inference[args.label_column] = placeholder

        df_for_inference.to_csv(test_csv, index=False)

        data_module = GeometricDataModule(
            seed=0,
            batch_size=args.batch_size,
            max_atom_num=args.max_atomic_number,
            train_path=train_csv,
            num_cores=(
                args.dataloader_num_workers,
                args.dataloader_num_workers,
                args.dataloader_num_workers,
            ),
            smiles_column_name=args.smiles_column,
            use_standard_scaler=True,
            id_column=args.id_column,
            label_column_name=args.label_column,
            separate_valid_path=None,
            separate_test_path=test_csv,
        )

        data_module.prepare_data()
        data_module.setup()

        scaler = data_module.get_scaler()

        num_atom_features = args.max_atomic_number + 27

        gnn_args = dict(
            task_type="regression",
            conv_type=args.conv,
            readout=args.readout,
            num_features=num_atom_features,
            node_latent_dim=args.node_latent_dim,
            batch_size=args.batch_size,
            lr=0.00005,
            linear_output_size=1,
            max_num_atoms_in_mol=args.max_num_atoms_in_mol,
            scaler=scaler,
            graph_latent_dim=args.graph_latent_dim,
            monitor_loss="val_total_loss",
            gnn_intermediate_dim=args.gnn_intermediate_dim,
            num_layers=args.num_layers,
            use_batch_norm=True,
            use_vgae=True,
            name="inference",
            linear_interim_dim=None,
            linear_dropout_p=None,
            set_transformer_hidden_dim=args.set_transformer_hidden_dim,
            set_transformer_num_heads=args.set_transformer_num_heads,
            set_transformer_num_sabs=args.set_transformer_num_sabs,
            set_transformer_dropout=args.set_transformer_dropout,
            only_train=True,
        )

        print(f"Loading checkpoint: {args.ckpt_path}")
        model = Estimator.load_from_checkpoint(
            args.ckpt_path,
            **gnn_args,
        )

        model.eval()

        accelerator = "gpu" if args.use_cuda else "cpu"

        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=1,
            logger=False,
            enable_checkpointing=False,
        )

        print(f"Running inference on {len(df):,} molecules...")
        trainer.test(model=model, datamodule=data_module, verbose=False)

        
            # on_test_epoch_end() converts predictions back to original
        # label units and stores them in test_output.
        test_run_id = model.num_called_test - 1
        prediction_output = model.test_output[test_run_id]

        if isinstance(prediction_output, torch.Tensor):
            predictions = (
                prediction_output.detach().cpu().numpy().reshape(-1)
            )
        else:
            predictions = np.asarray(prediction_output).reshape(-1)

        # Retrieve the corresponding inverse-transformed labels
        # for a consistency check.
        true_output = model.test_true[test_run_id]

        if isinstance(true_output, torch.Tensor):
            true_values = true_output.detach().cpu().numpy().reshape(-1)
        else:
            true_values = np.asarray(true_output).reshape(-1)

        print(f"Prediction mean: {predictions.mean():.4f}")
        print(f"Prediction std:  {predictions.std():.4f}")
        print(f"Model label mean: {true_values.mean():.4f}")
        print(f"Model label std:  {true_values.std():.4f}")



    if len(predictions) != len(df):
        raise RuntimeError(
            f"Prediction count ({len(predictions)}) does not match "
            f"input row count ({len(df)})."
        )

    output_df = df.copy()
    output_df[args.prediction_column] = predictions

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    pred_npy = output_path.with_name(output_path.stem + "_preds.npy")
    np.save(pred_npy, predictions)

    print("Inference complete.")
    print(f"CSV: {args.output_csv}")
    print(f"NPY: {pred_npy}")

    preview_cols = [
        col for col in [args.id_column, args.smiles_column, args.prediction_column]
        if col in output_df.columns
    ]
    print(output_df[preview_cols].head(10).to_string(index=False))

def main():
    parser = argparse.ArgumentParser(
        description="Inference with the fine-tuned high-fidelity multi-fidelity GNN."
    )

    parser.add_argument("--input-csv", default=DEFAULT_INPUT)
    parser.add_argument("--output-csv", default=DEFAULT_OUTPUT)
    parser.add_argument("--train-csv", default=DEFAULT_TRAIN)

    # IMPORTANT: this must be the fine-tuned DR checkpoint, not the
    # low-fidelity SD checkpoint.
    parser.add_argument(
        "--ckpt-path",
        required=True,
        help="Path to the fine-tuned DR .ckpt file."
    )

    parser.add_argument("--smiles-column", default="neut-smiles")
    parser.add_argument("--id-column", default="CID")
    parser.add_argument("--label-column", default="SD")
    parser.add_argument("--prediction-column", default="SD_pred",
                        help="Name of the prediction column in the output CSV.")

    # These exactly match the training command supplied by the user.
    parser.add_argument("--node-latent-dim", type=int, default=50)
    parser.add_argument("--graph-latent-dim", type=int, default=256)
    parser.add_argument("--max-atomic-number", type=int, default=53)
    parser.add_argument("--max-num-atoms-in-mol", type=int, default=124)
    parser.add_argument("--readout", default="set_transformer")
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--conv", default="GCN")
    parser.add_argument("--gnn-intermediate-dim", type=int, default=256)

    parser.add_argument("--set-transformer-hidden-dim", type=int, default=1024)
    parser.add_argument("--set-transformer-num-heads", type=int, default=16)
    parser.add_argument("--set-transformer-num-sabs", type=int, default=2)
    parser.add_argument("--set-transformer-dropout", type=float, default=0.0)

    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dataloader-num-workers", type=int, default=12)

    parser.add_argument(
        "--use-cuda",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    args = parser.parse_args()
    run_inference(args)


if __name__ == "__main__":
    main()
