from pathlib import Path
import hashlib
import json
import subprocess
import sys

E6 = Path.home() / "FLCODES" / "anchor-1" / "E6_classical_baselines"

MATERIALIZER = E6 / "materialize_e6_phaseC_test.py"
EVALUATOR = E6 / "evaluate_e6_phaseC_test.py"
PHASEB = E6 / "E6_phaseB_global_test_unlock_freeze.json"

EXPECTED_MATERIALIZER_SHA = (
    "e4fdba98cef0e12055a345adeb70df03"
    "db4a972d6a1b775bbae86842ac62143b"
)

EXPECTED_EVALUATOR_SHA = (
    "ca7966731959631f00e246ca6b8bb723"
    "8ced88a4332542b5a4356c9600844165"
)

EXPECTED_PHASEB_SHA = (
    "e68139d21bd7cbc4e84883491165c1bcc"
    "305e82c4a78be8078ac7b3cf1d9c494"
)

SEEDS = list(range(101, 110))
METHODS = ["rf", "xgb"]


def sha256(path, block=16 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_file(path, expected_sha, label):
    require(path.exists(), f"{label} missing: {path}")
    actual = sha256(path)
    require(
        actual == expected_sha,
        f"{label} SHA mismatch:\n"
        f"expected={expected_sha}\nactual={actual}"
    )
    print(f"{label:<32}: PASS")


print("=" * 78)
print("E6 GATE 5B — PHASE-C SCALE-OUT DRY-RUN")
print("=" * 78)

# ------------------------------------------------------------------
# Frozen implementations / authorization
# ------------------------------------------------------------------

check_file(
    MATERIALIZER,
    EXPECTED_MATERIALIZER_SHA,
    "Frozen Phase-C materializer"
)

check_file(
    EVALUATOR,
    EXPECTED_EVALUATOR_SHA,
    "Frozen Phase-C evaluator"
)

check_file(
    PHASEB,
    EXPECTED_PHASEB_SHA,
    "Immutable Phase-B freeze"
)

freeze = json.loads(PHASEB.read_text(encoding="utf-8"))

require(
    freeze.get("status") == "FROZEN_TEST_UNLOCK_AUTHORIZED",
    "Phase-B does not authorize Phase-C evaluation."
)

require(
    freeze.get("scientific_protocol_changed") is False,
    "Phase-B reports scientific protocol change."
)

require(
    freeze.get("scope", {}).get("split_seeds")
    == list(range(100, 110)),
    "Phase-B split-seed scope mismatch."
)

require(
    freeze.get("scope", {}).get("total_models") == 20,
    "Phase-B model count mismatch."
)

require(
    freeze.get("scope", {}).get("validation_thresholds") == 20,
    "Phase-B threshold count mismatch."
)

manifest = freeze.get("manifest")

require(
    isinstance(manifest, list) and len(manifest) == 20,
    "Phase-B manifest must contain exactly 20 entries."
)

print("Phase-B scope                  : PASS")

# ------------------------------------------------------------------
# Verify every future model/threshold is already frozen
# ------------------------------------------------------------------

for seed in SEEDS:
    for method in METHODS:

        matches = [
            x for x in manifest
            if (
                x.get("split_seed") == seed
                and x.get("model") == method
            )
        ]

        require(
            len(matches) == 1,
            f"Expected one manifest entry: seed={seed}, model={method}"
        )

        entry = matches[0]

        require(
            entry.get("status")
            == "TRAINED_VALIDATION_THRESHOLD_FROZEN",
            f"Model not frozen: seed={seed}, model={method}"
        )

        for flag in [
            "test_features_accessed",
            "test_predictions_generated",
            "test_metrics_computed",
        ]:
            require(
                entry.get(flag) is False,
                f"Unsafe pre-unlock flag: seed={seed}, "
                f"model={method}, flag={flag}"
            )

        model = Path(entry["artifacts"]["model"]["file"])
        threshold = Path(
            entry["artifacts"]["validation_threshold"]["file"]
        )

        require(model.exists(), f"Missing model: {model}")
        require(threshold.exists(), f"Missing threshold: {threshold}")

        require(
            sha256(model)
            == entry["artifacts"]["model"]["sha256"],
            f"Model SHA mismatch: seed={seed}, model={method}"
        )

        require(
            model.stat().st_size
            == int(entry["artifacts"]["model"]["bytes"]),
            f"Model byte mismatch: seed={seed}, model={method}"
        )

        require(
            sha256(threshold)
            == entry["artifacts"]["validation_threshold"]["sha256"],
            f"Threshold SHA mismatch: seed={seed}, model={method}"
        )

        require(
            threshold.stat().st_size
            == int(
                entry["artifacts"]["validation_threshold"]["bytes"]
            ),
            f"Threshold byte mismatch: seed={seed}, model={method}"
        )

print("Seeds 101-109 frozen models   : PASS")
print("Seeds 101-109 thresholds      : PASS")

# ------------------------------------------------------------------
# Check that future held-out outputs do not already exist
# ------------------------------------------------------------------

print()
print("===== FUTURE PHASE-C STATE =====")

for seed in SEEDS:

    mat_dir = (
        E6
        / "phaseC_materialized"
        / f"split_{seed}"
    )

    require(
        not mat_dir.exists(),
        f"STOP: Phase-C materialization already exists for split {seed}"
    )

    for method in METHODS:

        result_dir = (
            E6
            / "phaseC_results"
            / f"split_{seed}"
            / method
        )

        prob = result_dir / "test_probabilities.npy"
        result = result_dir / "test_result.json"

        require(
            not prob.exists(),
            f"STOP: test probabilities already exist: "
            f"seed={seed}, model={method}"
        )

        require(
            not result.exists(),
            f"STOP: test result already exists: "
            f"seed={seed}, model={method}"
        )

    print(
        f"split {seed}: "
        "materialization=NONE | RF=NONE | XGB=NONE"
    )

# ------------------------------------------------------------------
# Frozen deterministic execution plan
# ------------------------------------------------------------------

plan = []

for seed in SEEDS:
    plan.extend([
        {
            "step": "materialize_test",
            "seed": seed,
            "command": [
                sys.executable,
                str(MATERIALIZER),
                "--seed",
                str(seed),
            ],
        },
        {
            "step": "evaluate",
            "seed": seed,
            "model": "rf",
            "command": [
                sys.executable,
                str(EVALUATOR),
                "--seed",
                str(seed),
                "--model",
                "rf",
            ],
        },
        {
            "step": "evaluate",
            "seed": seed,
            "model": "xgb",
            "command": [
                sys.executable,
                str(EVALUATOR),
                "--seed",
                str(seed),
                "--model",
                "xgb",
            ],
        },
    ])

plan_record = {
    "gate": "E6_GATE_5B_PHASEC_SCALEOUT_PLAN",
    "status": "DRY_RUN_ONLY_NO_EXECUTION",
    "split_seeds": SEEDS,
    "model_order_per_split": METHODS,
    "materializer_file": str(MATERIALIZER),
    "materializer_sha256": EXPECTED_MATERIALIZER_SHA,
    "evaluator_file": str(EVALUATOR),
    "evaluator_sha256": EXPECTED_EVALUATOR_SHA,
    "phaseB_freeze_file": str(PHASEB),
    "phaseB_freeze_sha256": EXPECTED_PHASEB_SHA,
    "execution_order": (
        "ascending_seed_then_rf_then_xgb"
    ),
    "failure_policy": (
        "stop_immediately_on_any_nonzero_exit;"
        "never_delete_or_overwrite_existing_outputs;"
        "never_metric_driven_rerun"
    ),
    "large_test_features_retained": True,
    "scientific_protocol_changed": False,
    "commands": plan,
}

PLAN = E6 / "E6_phaseC_scaleout_plan.json"

require(
    not PLAN.exists(),
    f"Refusing to overwrite existing plan: {PLAN}"
)

PLAN.write_text(
    json.dumps(plan_record, indent=2) + "\n",
    encoding="utf-8"
)

print()
print("===== FROZEN EXECUTION ORDER =====")

for item in plan:
    if item["step"] == "materialize_test":
        print(
            f"split {item['seed']}: MATERIALIZE TEST"
        )
    else:
        print(
            f"split {item['seed']}: "
            f"EVALUATE {item['model'].upper()}"
        )

print()
print("Plan file                     :", PLAN)
print("Plan SHA256                   :", sha256(PLAN))

print()
print("=" * 78)
print("GATE 5B RESULT: PASS")
print("DRY RUN ONLY — NOTHING EXECUTED")
print("TEST MATERIALIZATION          : NOT PERFORMED")
print("MODEL LOADING                 : NOT PERFORMED")
print("TEST PREDICTION               : NOT PERFORMED")
print("TEST METRIC COMPUTATION       : NOT PERFORMED")
print("=" * 78)
