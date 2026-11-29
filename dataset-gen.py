#!/usr/bin/env python3
"""
dataset-gen.py

Generates a synthetic CSV dataset with 28 input features and a 29th field
computed using a boolean expression evaluated over the input features.

Usage examples:
    # Generate default dataset (10,000 rows, output to dataset.csv)
    python3 dataset-gen.py

    # Fix the amount of rows to generate (e.g., 50,000 rows)
    python3 dataset-gen.py --rows 50000

    # Specify custom output file and number of rows
    python3 dataset-gen.py -n 100000 -o synthetic_dataset.csv

    # Use a custom boolean expression (supports x0..x27 or f0..f27)
    python3 dataset-gen.py --expr "(x0 and x1) or (x2 and not x3) or (x4 and x5)"

    # Use built-in presets: 'balanced', 'majority', 'parity', 'dnf', 'cnf'
    python3 dataset-gen.py --preset majority --rows 20000

    # Include header in CSV (f0, f1, ..., f27, label)
    python3 dataset-gen.py --header
"""

import argparse
import os
import re
import sys
import time
import numpy as np

# ==============================================================================
# CONFIGURATION CONSTANTS
# You can directly edit these values to fix the script defaults.
# ==============================================================================
NUM_ROWS = 1_000_000            # Default number of rows to generate
NUM_FEATURES = 28           # 28 input features (fields 1 to 28)
OUTPUT_FILE = "dataset.csv" # Output CSV filename
FEATURE_TYPE = "binary"     # 'binary' (0/1), 'float_binary' (0.0/1.0), 'continuous' (0.0 to 1.0)
LABEL_FORMAT = "int"        # 'int' (0/1) or 'float' (0.0/1.0)
DEFAULT_PRESET = "balanced" # 'balanced', 'majority', 'parity', 'dnf', 'cnf'
INCLUDE_HEADER = False      # Set True to add CSV header "f0,f1,...,f27,label"
LABEL_ON_29TH_FIELD = False  # True puts label on 29th field; False puts label on 1st field
RANDOM_SEED = 42            # Seed for reproducible data generation (or None)
CHUNK_SIZE = 100000         # Process rows in chunks for memory-efficient generation
# ==============================================================================


def evaluate_preset(preset_name: str, x: list, X_mat: np.ndarray) -> np.ndarray:
    """
    Evaluates a predefined boolean expression over 28 features.
    
    Args:
        preset_name: One of 'balanced', 'majority', 'parity', 'dnf', 'cnf'
        x: List of 28 1D numpy arrays [x0, x1, ..., x27]
        X_mat: 2D numpy array of shape (N, 28)
        
    Returns:
        1D boolean numpy array of shape (N,)
    """
    n_feats = len(x)
    preset = preset_name.lower()

    if preset == "balanced":
        # Balanced boolean expression covering all 28 features (ratio ~50% positives)
        b1 = (x[0] & x[1]) | (x[2] & x[3]) | (x[4] & ~x[5] & x[6])
        b2 = (x[7] & ~x[8]) | (x[9] & x[10]) | (x[11] & x[12] & ~x[13])
        b3 = (x[14] ^ x[15]) & (x[16] | x[17]) & (x[18] | ~x[19]) & (x[20] ^ x[21])
        b4 = (x[22] & x[23]) | (~x[24] & x[25]) | (x[26] & ~x[27])
        return ((b1 ^ b2 ^ b3 ^ b4) & 1).astype(bool)

    elif preset == "majority":
        # Majority voting: True if at least half of the 28 features are 1
        threshold = n_feats // 2
        sum_feats = np.sum(X_mat >= 0.5, axis=1)
        return sum_feats >= threshold

    elif preset == "parity":
        # Parity (XOR) over all 28 features
        res = (X_mat[:, 0] >= 0.5).astype(int)
        for i in range(1, n_feats):
            res = res ^ (X_mat[:, i] >= 0.5).astype(int)
        return res.astype(bool)

    elif preset == "dnf":
        # Disjunctive Normal Form (OR of AND clauses)
        clauses = []
        for i in range(0, n_feats - 2, 3):
            clauses.append((x[i] >= 0.5) & (x[i + 1] >= 0.5) & (x[i + 2] < 0.5))
        combined = clauses[0]
        for c in clauses[1:]:
            combined = combined | c
        return combined.astype(bool)

    elif preset == "cnf":
        # Conjunctive Normal Form (AND of OR clauses)
        clauses = []
        for i in range(0, n_feats - 2, 3):
            clauses.append((x[i] >= 0.5) | (x[i + 1] >= 0.5) | (x[i + 2] >= 0.5))
        combined = clauses[0]
        for c in clauses[1:]:
            combined = combined & c
        return combined.astype(bool)

    else:
        raise ValueError(f"Unknown preset '{preset_name}'. Choose from: balanced, majority, parity, dnf, cnf")


def evaluate_custom_expression(expr_str: str, x: list, X_mat: np.ndarray) -> np.ndarray:
    """
    Evaluates a user-supplied boolean expression string.
    Supports variables like x0..x27, f0..f27, and boolean keywords (and, or, not).
    """
    clean_expr = expr_str.strip()

    # Convert python boolean keywords to bitwise operators if necessary
    # 'not ' -> '~', ' and ' -> ' & ', ' or ' -> ' | '
    clean_expr = re.sub(r'\bnot\s+', '~', clean_expr)
    clean_expr = re.sub(r'\band\b', '&', clean_expr)
    clean_expr = re.sub(r'\bor\b', '|', clean_expr)
    clean_expr = re.sub(r'\bxor\b', '^', clean_expr)

    # Prepare variable evaluation dictionary
    eval_env = {
        "np": np,
        "X": X_mat,
    }
    for i in range(len(x)):
        eval_env[f"x{i}"] = (x[i] >= 0.5).astype(int)
        eval_env[f"f{i}"] = (x[i] >= 0.5).astype(int)

    try:
        result = eval(clean_expr, {"__builtins__": {}}, eval_env)
        return (result > 0).astype(bool)
    except Exception as e:
        raise ValueError(f"Failed to evaluate boolean expression '{expr_str}': {e}")


def generate_dataset(
    num_rows: int = NUM_ROWS,
    num_features: int = NUM_FEATURES,
    output_file: str = OUTPUT_FILE,
    preset: str = DEFAULT_PRESET,
    custom_expr: str = None,
    feature_type: str = FEATURE_TYPE,
    label_format: str = LABEL_FORMAT,
    header: bool = INCLUDE_HEADER,
    label_on_29th: bool = LABEL_ON_29TH_FIELD,
    seed: int = RANDOM_SEED,
    chunk_size: int = CHUNK_SIZE,
):
    """
    Generates the synthetic CSV dataset with 28 input features and the boolean
    expression output placed on the 29th field (or 1st field if label_on_29th=False).
    """
    rng = np.random.default_rng(seed)

    print("=" * 65)
    print("           SYNTHETIC DATASET GENERATOR (BOOLEAN EXPRESSION)")
    print("=" * 65)
    print(f"Total Rows to Generate : {num_rows:,}")
    print(f"Input Features         : {num_features} (fields 1 to {num_features})")
    print(f"Output Target Position : {'29th field (last column)' if label_on_29th else '1st field (first column)'}")
    print(f"Feature Type           : {feature_type}")
    print(f"Label Format           : {label_format}")
    print(f"Expression             : {custom_expr if custom_expr else f'Preset ({preset})'}")
    print(f"Include Header         : {header}")
    print(f"Random Seed            : {seed}")
    print(f"Output File            : {output_file}")
    print("=" * 65)

    start_time = time.time()
    total_positives = 0
    total_negatives = 0

    with open(output_file, "w", encoding="utf-8") as f_out:
        # Write CSV header if requested
        if header:
            col_names = [f"f{i}" for i in range(num_features)]
            if label_on_29th:
                header_line = ",".join(col_names) + ",label\n"
            else:
                header_line = "label," + ",".join(col_names) + "\n"
            f_out.write(header_line)

        rows_written = 0
        while rows_written < num_rows:
            batch_size = min(chunk_size, num_rows - rows_written)

            # Generate input features
            if feature_type == "binary":
                # Discrete 0 or 1 integers
                X_batch = rng.integers(0, 2, size=(batch_size, num_features), dtype=np.int32)
            elif feature_type == "float_binary":
                # Discrete 0.0 or 1.0 floats
                X_batch = rng.integers(0, 2, size=(batch_size, num_features)).astype(np.float64)
            elif feature_type == "continuous":
                # Uniform continuous floats in [0, 1)
                X_batch = rng.random(size=(batch_size, num_features), dtype=np.float64)
            else:
                raise ValueError(f"Unknown feature_type '{feature_type}'. Choose 'binary', 'float_binary', or 'continuous'.")

            # Slice features for expression evaluation
            x_cols = [X_batch[:, i] for i in range(num_features)]

            # Compute boolean expression output
            if custom_expr:
                y_batch = evaluate_custom_expression(custom_expr, x_cols, X_batch)
            else:
                y_batch = evaluate_preset(preset, x_cols, X_batch)

            # Count class distributions
            positives_in_batch = int(np.sum(y_batch))
            total_positives += positives_in_batch
            total_negatives += (batch_size - positives_in_batch)

            # Format label column
            if label_format == "float":
                y_col = y_batch.astype(np.float64).reshape(-1, 1)
            else:
                y_col = y_batch.astype(np.int32).reshape(-1, 1)

            # Arrange columns: 28 features + 29th field label (or label first)
            if label_on_29th:
                data_matrix = np.hstack([X_batch, y_col])
            else:
                data_matrix = np.hstack([y_col, X_batch])

            # Choose fast formatting string based on types
            if feature_type == "binary" and label_format == "int":
                fmt = "%d"
            else:
                fmt = "%.6g"

            # Save batch to CSV
            np.savetxt(f_out, data_matrix, fmt=fmt, delimiter=",")

            rows_written += batch_size
            percent = (rows_written / num_rows) * 100
            print(f"\rGenerating: {rows_written:,}/{num_rows:,} rows ({percent:5.1f}%)", end="", flush=True)

    elapsed = time.time() - start_time
    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)

    print()
    print("-" * 65)
    print("Generation Completed Successfully!")
    print(f"Total Rows Written     : {rows_written:,}")
    print(f"Total Features per Row : {num_features} + 1 label = {num_features + 1} columns")
    print(f"Class 1 (True) Count   : {total_positives:,} ({(total_positives / num_rows) * 100:.2f}%)")
    print(f"Class 0 (False) Count  : {total_negatives:,} ({(total_negatives / num_rows) * 100:.2f}%)")
    print(f"File Size              : {file_size_mb:.2f} MB")
    print(f"Elapsed Time           : {elapsed:.2f}s ({num_rows / max(elapsed, 0.001):,.0f} rows/s)")
    print(f"Saved To               : {os.path.abspath(output_file)}")
    print("-" * 65)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate a synthetic CSV dataset with 28 input features and a 29th field computed from a boolean expression.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-n", "--rows",
        type=int,
        default=NUM_ROWS,
        help="Number of rows to generate in the CSV dataset.",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=OUTPUT_FILE,
        help="Path to the output CSV file.",
    )
    parser.add_argument(
        "--features",
        type=int,
        default=NUM_FEATURES,
        help="Number of input features.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=DEFAULT_PRESET,
        choices=["balanced", "majority", "parity", "dnf", "cnf"],
        help="Built-in boolean expression preset.",
    )
    parser.add_argument(
        "--expr",
        type=str,
        default=None,
        help="Custom boolean expression string using x0..x27 or f0..f27 (e.g. '(x0 and x1) or (x2 and not x3)').",
    )
    parser.add_argument(
        "--feature-type",
        type=str,
        default=FEATURE_TYPE,
        choices=["binary", "float_binary", "continuous"],
        help="Data type of input features: 'binary' (0/1), 'float_binary' (0.0/1.0), or 'continuous' (floats in [0, 1]).",
    )
    parser.add_argument(
        "--label-format",
        type=str,
        default=LABEL_FORMAT,
        choices=["int", "float"],
        help="Format of the output 29th field label: 'int' (0 or 1) or 'float' (0.0 or 1.0).",
    )
    parser.add_argument(
        "--header",
        action="store_true",
        default=INCLUDE_HEADER,
        help="Include header row in the CSV file.",
    )
    parser.add_argument(
        "--label-first",
        action="store_true",
        default=not LABEL_ON_29TH_FIELD,
        help="Place the label as the 1st field (HIGGS format) instead of the 29th field.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducible dataset generation.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help="Number of rows per processing chunk (controls memory usage).",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    generate_dataset(
        num_rows=args.rows,
        num_features=args.features,
        output_file=args.output,
        preset=args.preset,
        custom_expr=args.expr,
        feature_type=args.feature_type,
        label_format=args.label_format,
        header=args.header,
        label_on_29th=not args.label_first,
        seed=args.seed,
        chunk_size=args.chunk_size,
    )
