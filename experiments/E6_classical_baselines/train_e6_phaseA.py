from pathlib import Path
import argparse
import hashlib
import json
import pickle
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support
import sklearn
import xgboost as xgb


ROOT = Path.home() / "FLCODES" / "anchor-1"
E6 = ROOT / "E6_classical_baselines"

WIDTH = 161

EXPECTED = {
    100: (16268203, 3481455, 6258, 1392),
    101: (16281025, 3472392, 6267, 1403),
    102: (16306076, 3460230, 6309, 1346),
    103: (16280930, 3497760, 6272, 1385),
    104: (16290931, 3473341, 6239, 1395),
    105: (16257560, 3492611, 6346, 1402),
    106: (16281527, 3490162, 6310, 1383),
    107: (16271460, 3495230, 6309, 1356),
    108: (16272638, 3498115, 6322, 1322),
    109: (16281519, 3499047, 6307, 1383),
}


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def choose_threshold(y, p):
    thresholds = np.linspace(
        0.05,
        0.95,
        181,
        dtype=np.float64
    )

    best_t = None
    best_f1 = -1.0
    best_precision = None
    best_recall = None

    for t in thresholds:
        pred = p >= t

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y,
                pred,
                average="binary",
                zero_division=0
            )
        )

        # Strict > means first/smallest threshold survives ties.
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
            best_precision = float(precision)
            best_recall = float(recall)

    return {
        "threshold": best_t,
        "validation_f1_at_selected_threshold": best_f1,
        "validation_precision_at_selected_threshold": best_precision,
        "validation_recall_at_selected_threshold": best_recall,
    }


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--seed",
        type=int,
        required=True
    )

    ap.add_argument(
        "--model",
        choices=["rf", "xgb"],
        required=True
    )

    args = ap.parse_args()

    seed = args.seed
    method = args.model

    require(
        seed in EXPECTED,
        "Seed must be 100-109."
    )

    train_n, val_n, train_pos, val_pos = EXPECTED[seed]

    D = (
        E6
        / "materialized"
        / f"split_{seed}"
    )

    OUT = (
        E6
        / "phaseA"
        / f"split_{seed}"
        / method
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    Xtr_path = D / "train_X.f32"
    ytr_path = D / "train_y.npy"
    Xv_path = D / "val_X.f32"
    yv_path = D / "val_y.npy"

    for p in [
        Xtr_path,
        ytr_path,
        Xv_path,
        yv_path
    ]:
        require(
            p.exists(),
            f"Missing input: {p}"
        )

    model_path = OUT / "model.pkl"
    prob_path = OUT / "validation_probabilities.npy"
    threshold_path = OUT / "validation_threshold.json"
    run_path = OUT / "phaseA_run.json"

    for p in [
        model_path,
        prob_path,
        threshold_path,
        run_path
    ]:
        require(
            not p.exists(),
            f"Refusing overwrite: {p}"
        )

    Xtr = np.memmap(
        Xtr_path,
        dtype=np.float32,
        mode="r",
        shape=(train_n, WIDTH)
    )

    Xv = np.memmap(
        Xv_path,
        dtype=np.float32,
        mode="r",
        shape=(val_n, WIDTH)
    )

    ytr = np.load(
        ytr_path,
        mmap_mode="r"
    )

    yv = np.load(
        yv_path,
        mmap_mode="r"
    )

    require(
        len(ytr) == train_n,
        "Training label length mismatch."
    )

    require(
        len(yv) == val_n,
        "Validation label length mismatch."
    )

    require(
        int(np.asarray(ytr).sum()) == train_pos,
        "Training positive-count mismatch."
    )

    require(
        int(np.asarray(yv).sum()) == val_pos,
        "Validation positive-count mismatch."
    )

    if method == "rf":

        model = RandomForestClassifier(
            n_estimators=500,
            criterion="gini",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            bootstrap=True,
            max_samples=None,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )

        config = {
            "implementation":
                "sklearn.ensemble.RandomForestClassifier",
            "n_estimators": 500,
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "bootstrap": True,
            "max_samples": None,
            "class_weight": "balanced_subsample",
            "random_state": 42,
            "n_jobs": -1
        }

    else:

        n_pos = int(
            np.asarray(ytr).sum()
        )

        n_neg = train_n - n_pos

        scale_pos_weight = (
            n_neg / n_pos
        )

        model = xgb.XGBClassifier(
            objective="binary:logistic",
            n_estimators=500,
            learning_rate=0.3,
            max_depth=6,
            min_child_weight=1.0,
            gamma=0.0,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            device="cuda",
            eval_metric="aucpr",
            random_state=42
        )

        config = {
            "implementation":
                "xgboost.XGBClassifier",
            "objective": "binary:logistic",
            "n_estimators": 500,
            "learning_rate": 0.3,
            "max_depth": 6,
            "min_child_weight": 1.0,
            "gamma": 0.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "scale_pos_weight":
                scale_pos_weight,
            "tree_method": "hist",
            "device": "cuda",
            "eval_metric": "aucpr",
            "random_state": 42
        }

    print("=" * 78)
    print(
        f"E6 PHASE A | SPLIT {seed} | "
        f"{method.upper()}"
    )
    print("=" * 78)

    print(
        "Train:",
        f"{train_n:,}",
        "positive:",
        f"{train_pos:,}"
    )

    print(
        "Validation:",
        f"{val_n:,}",
        "positive:",
        f"{val_pos:,}"
    )

    print("\nFitting frozen model...")

    t0 = time.perf_counter()

    model.fit(
        Xtr,
        ytr
    )

    train_seconds = (
        time.perf_counter()
        - t0
    )

    print(
        f"Training completed in "
        f"{train_seconds/60:.2f} min"
    )

    print(
        "Generating validation probabilities..."
    )

    t1 = time.perf_counter()

    pval = model.predict_proba(
        Xv
    )[:, 1].astype(np.float32)

    validation_prediction_seconds = (
        time.perf_counter()
        - t1
    )

    require(
        len(pval) == val_n,
        "Validation probability length mismatch."
    )

    require(
        np.isfinite(pval).all(),
        "Non-finite validation probability."
    )

    require(
        np.all(
            (pval >= 0.0)
            & (pval <= 1.0)
        ),
        "Probability outside [0,1]."
    )

    threshold = choose_threshold(
        np.asarray(yv),
        pval
    )

    np.save(
        prob_path,
        pval,
        allow_pickle=False
    )

    with open(
        model_path,
        "wb"
    ) as f:
        pickle.dump(
            model,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    threshold_payload = {
        "split_seed": seed,
        "method": method,
        "selection_partition":
            "validation only",
        "selection_metric": "F1",
        "grid_start": 0.05,
        "grid_end": 0.95,
        "grid_points": 181,
        "grid_step": 0.005,
        "tie_rule":
            "smallest threshold among equal maxima",
        **threshold,
        "test_used": False
    }

    threshold_path.write_text(
        json.dumps(
            threshold_payload,
            indent=2
        ),
        encoding="utf-8"
    )

    run = {
        "phase": "E6_Phase_A",
        "split_seed": seed,
        "method": method,
        "status":
            "TRAINED_VALIDATION_THRESHOLD_FROZEN",
        "train_sequences": train_n,
        "train_positive": train_pos,
        "validation_sequences": val_n,
        "validation_positive": val_pos,
        "config": config,
        "train_seconds": train_seconds,
        "validation_prediction_seconds":
            validation_prediction_seconds,
        "model_file": str(model_path),
        "model_sha256": sha(model_path),
        "validation_probability_file":
            str(prob_path),
        "validation_probability_sha256":
            sha(prob_path),
        "validation_threshold_file":
            str(threshold_path),
        "validation_threshold_sha256":
            sha(threshold_path),
        "sklearn_version":
            sklearn.__version__,
        "xgboost_version":
            xgb.__version__,
        "hyperparameter_tuning":
            False,
        "test_features_accessed":
            False,
        "test_predictions_generated":
            False,
        "test_metrics_computed":
            False
    }

    run_path.write_text(
        json.dumps(
            run,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nValidation threshold frozen:")
    print(
        "threshold:",
        threshold["threshold"]
    )
    print(
        "validation F1:",
        threshold[
            "validation_f1_at_selected_threshold"
        ]
    )
    print(
        "validation precision:",
        threshold[
            "validation_precision_at_selected_threshold"
        ]
    )
    print(
        "validation recall:",
        threshold[
            "validation_recall_at_selected_threshold"
        ]
    )

    print("\nArtifacts")
    print(
        "model SHA256:",
        sha(model_path)
    )
    print(
        "validation probabilities SHA256:",
        sha(prob_path)
    )
    print(
        "threshold SHA256:",
        sha(threshold_path)
    )
    print(
        "run record SHA256:",
        sha(run_path)
    )

    print("\nHyperparameter tuning: NO")
    print("Test features accessed: NO")
    print("Test predictions generated: NO")
    print("Test metrics computed: NO")

    print(
        "\nPHASE A SPLIT/METHOD STATUS: PASS / FROZEN"
    )


if __name__ == "__main__":
    main()
