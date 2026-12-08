from pathlib import Path
import hashlib
import json
import subprocess
import sys

E6 = Path.home() / "FLCODES" / "anchor-1" / "E6_classical_baselines"

PLAN = E6 / "E6_phaseC_scaleout_plan.json"
MATERIALIZER = E6 / "materialize_e6_phaseC_test.py"
EVALUATOR = E6 / "evaluate_e6_phaseC_test.py"
PHASEB = E6 / "E6_phaseB_global_test_unlock_freeze.json"

EXPECTED_PLAN_SHA = (
    "b3e95a09f7b5eb70e104795f53b729fa"
    "26b0d5a90fb68f144af8bf71871bddb0"
)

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

EXPECTED_SEEDS = list(range(101, 110))
EXPECTED_METHODS = ["rf", "xgb"]


def sha256(path, block=16 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(path, expected, label):
    require(path.exists(), f"{label} missing: {path}")
    actual = sha256(path)
    require(
        actual == expected,
        f"{label} SHA mismatch:\n"
        f"expected={expected}\nactual={actual}"
    )
    print(f"{label:<34}: PASS")


print("=" * 78)
print("E6 PHASE-C — FROZEN SCALE-OUT EXECUTOR")
print("=" * 78)

# ------------------------------------------------------------------
# 1. Verify immutable control artifacts
# ------------------------------------------------------------------

verify(
    PLAN,
    EXPECTED_PLAN_SHA,
    "Frozen execution plan"
)

verify(
    MATERIALIZER,
    EXPECTED_MATERIALIZER_SHA,
    "Frozen Phase-C materializer"
)

verify(
    EVALUATOR,
    EXPECTED_EVALUATOR_SHA,
    "Frozen Phase-C evaluator"
)

verify(
    PHASEB,
    EXPECTED_PHASEB_SHA,
    "Immutable Phase-B freeze"
)

plan = json.loads(PLAN.read_text(encoding="utf-8"))

require(
    plan["status"] == "DRY_RUN_ONLY_NO_EXECUTION",
    "Unexpected frozen-plan status."
)

require(
    plan["split_seeds"] == EXPECTED_SEEDS,
    "Frozen-plan seed scope mismatch."
)

require(
    plan["model_order_per_split"] == EXPECTED_METHODS,
    "Frozen-plan model order mismatch."
)

require(
    plan["execution_order"]
    == "ascending_seed_then_rf_then_xgb",
    "Frozen-plan execution order mismatch."
)

require(
    plan["scientific_protocol_changed"] is False,
    "Frozen plan reports scientific protocol change."
)

require(
    plan["materializer_sha256"]
    == EXPECTED_MATERIALIZER_SHA,
    "Plan materializer SHA mismatch."
)

require(
    plan["evaluator_sha256"]
    == EXPECTED_EVALUATOR_SHA,
    "Plan evaluator SHA mismatch."
)

require(
    plan["phaseB_freeze_sha256"]
    == EXPECTED_PHASEB_SHA,
    "Plan Phase-B SHA mismatch."
)

commands = plan["commands"]

require(
    isinstance(commands, list)
    and len(commands) == 27,
    "Expected exactly 27 frozen commands."
)

# ------------------------------------------------------------------
# 2. Reconstruct expected command semantics
#    We execute only the frozen program paths/arguments.
# ------------------------------------------------------------------

expected_structure = []

for seed in EXPECTED_SEEDS:
    expected_structure.extend([
        ("materialize_test", seed, None),
        ("evaluate", seed, "rf"),
        ("evaluate", seed, "xgb"),
    ])

for i, (item, expected) in enumerate(
    zip(commands, expected_structure),
    start=1
):
    expected_step, expected_seed, expected_model = expected

    require(
        item["step"] == expected_step,
        f"Command {i}: step mismatch."
    )

    require(
        item["seed"] == expected_seed,
        f"Command {i}: seed mismatch."
    )

    if expected_model is None:
        require(
            "model" not in item,
            f"Command {i}: unexpected model."
        )
    else:
        require(
            item["model"] == expected_model,
            f"Command {i}: model mismatch."
        )

    cmd = item["command"]

    require(
        isinstance(cmd, list),
        f"Command {i}: command is not argv list."
    )

    if expected_step == "materialize_test":
        require(
            Path(cmd[1]) == MATERIALIZER,
            f"Command {i}: wrong materializer."
        )

        require(
            cmd[2:] == ["--seed", str(expected_seed)],
            f"Command {i}: materializer arguments changed."
        )

    else:
        require(
            Path(cmd[1]) == EVALUATOR,
            f"Command {i}: wrong evaluator."
        )

        require(
            cmd[2:] == [
                "--seed",
                str(expected_seed),
                "--model",
                expected_model,
            ],
            f"Command {i}: evaluator arguments changed."
        )

print("Frozen command semantics          : PASS")

# ------------------------------------------------------------------
# 3. PRE-EXECUTION GLOBAL PRISTINE-STATE CHECK
#
# No seed is touched unless ALL seeds 101-109 remain untouched.
# ------------------------------------------------------------------

for seed in EXPECTED_SEEDS:

    mat_dir = (
        E6
        / "phaseC_materialized"
        / f"split_{seed}"
    )

    require(
        not mat_dir.exists(),
        f"STOP: split {seed} materialization already exists."
    )

    for method in EXPECTED_METHODS:

        result_dir = (
            E6
            / "phaseC_results"
            / f"split_{seed}"
            / method
        )

        require(
            not (
                result_dir / "test_probabilities.npy"
            ).exists(),
            f"STOP: split {seed} {method} probabilities exist."
        )

        require(
            not (
                result_dir / "test_result.json"
            ).exists(),
            f"STOP: split {seed} {method} result exists."
        )

print("Global future-output state        : PRISTINE — PASS")

# ------------------------------------------------------------------
# 4. EXECUTE THE FROZEN PLAN
#
# No metric is parsed or inspected here.
# subprocess.run(check=True) stops immediately on any failure.
# ------------------------------------------------------------------

print()
print("=" * 78)
print("BEGINNING PRECOMMITTED PHASE-C EXECUTION")
print("Seeds: 101-109")
print("Order per seed: MATERIALIZE -> RF -> XGB")
print("NO METRIC-BASED BRANCHING")
print("=" * 78)

for i, item in enumerate(commands, start=1):

    # Reverify immutable implementations immediately before each step.
    require(
        sha256(MATERIALIZER)
        == EXPECTED_MATERIALIZER_SHA,
        "Materializer changed during execution."
    )

    require(
        sha256(EVALUATOR)
        == EXPECTED_EVALUATOR_SHA,
        "Evaluator changed during execution."
    )

    require(
        sha256(PHASEB)
        == EXPECTED_PHASEB_SHA,
        "Phase-B freeze changed during execution."
    )

    cmd = item["command"]

    print()
    print("-" * 78)
    print(
        f"FROZEN STEP {i:02d}/27 | "
        f"seed={item['seed']} | "
        f"{item['step']}"
        + (
            f" | model={item['model']}"
            if "model" in item
            else ""
        )
    )
    print("-" * 78)

    subprocess.run(
        cmd,
        cwd=E6,
        check=True,
    )

print()
print("=" * 78)
print("FROZEN PHASE-C SCALE-OUT EXECUTION COMPLETED")
print("ALL 27 PRECOMMITTED COMMANDS RETURNED SUCCESS")
print("NO METRIC VALUES WERE READ BY THE EXECUTOR")
print("NO METRIC-BASED BRANCHING WAS PERFORMED")
print("=" * 78)
