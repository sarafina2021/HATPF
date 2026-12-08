#!/usr/bin/env python3
"""
HATPF: Statistical Reproduction of Chapter 5

Publication-specific analysis of frozen experimental records.

No model training, checkpoint loading, prediction generation,
dataset reconstruction or threshold selection is performed.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"

SPLITS = list(range(100, 110))
SEEDS = list(range(42, 47))

ATOL = 1e-9
RTOL = 1e-7

CHECKS = []


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(label, actual, expected):
    passed = bool(
        np.allclose(
            actual,
            expected,
            atol=ATOL,
            rtol=RTOL
        )
    )

    CHECKS.append({
        "check": label,
        "passed": passed,
        "calculated": np.asarray(actual).tolist(),
        "reference": np.asarray(expected).tolist()
    })

    print(f"[{'PASS' if passed else 'FAIL'}] {label}")

    if not passed:
        print(f"       Calculated: {actual}")
        print(f"       Reference:  {expected}")


def metric(value):
    value = float(value)

    require(
        np.isfinite(value) and 0 <= value <= 1,
        f"Invalid metric value: {value}"
    )

    return value


def describe(values):
    values = np.asarray(values, dtype=float)

    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "max": float(np.max(values))
    }


def paired_t_interval(differences, confidence=0.95):
    d = np.asarray(differences, dtype=float)

    mean = np.mean(d)
    se = stats.sem(d)

    critical = stats.t.ppf(
        (1 + confidence) / 2,
        df=len(d) - 1
    )

    return [
        float(mean - critical * se),
        float(mean + critical * se)
    ]


def exact_wilcoxon(differences):
    d = np.asarray(differences, dtype=float)

    require(
        np.all(d != 0),
        "Unexpected zero difference in frozen comparison"
    )

    require(
        len(np.unique(np.abs(d))) == len(d),
        "Unexpected tied absolute ranks"
    )

    result = stats.wilcoxon(
        d,
        alternative="two-sided",
        zero_method="wilcox",
        method="exact"
    )

    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue)
    }


def paired_summary(a, b):
    d = np.asarray(a) - np.asarray(b)

    return {
        "mean_difference": float(np.mean(d)),
        "median_difference": float(np.median(d)),
        "sd_difference": float(np.std(d, ddof=1)),
        "a_higher": int(np.sum(d > 0)),
        "b_higher": int(np.sum(d < 0)),
        "ties": int(np.sum(d == 0)),
        "wilcoxon": exact_wilcoxon(d)
    }


def bootstrap_ci(differences, seed, n=100000):
    d = np.asarray(differences, dtype=float)

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        len(d),
        size=(n, len(d))
    )

    means = d[indices].mean(axis=1)

    return np.percentile(
        means, [2.5, 97.5]
    ).tolist()


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)

    adjusted = np.empty_like(p)
    running_max = 0.0
    m = len(p)

    for rank, index in enumerate(order):
        candidate = (m - rank) * p[index]
        running_max = max(running_max, candidate)
        adjusted[index] = min(1.0, running_max)

    return adjusted.tolist()


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ==========================================================
# E5: BACKBLAZE NEURAL MODELS
# ==========================================================

def reproduce_e5():

    section("E5: Backblaze neural model comparison")

    base = EVIDENCE / "E5" / "e5_test_evaluation"
    runs = base / "runs"

    configurations = {
        "LSTM": ("LSTM_03", "lstm"),
        "Transformer": ("TR_12", "transformer")
    }

    series = {}
    all_metrics = {}

    require(
        len(list(runs.rglob("test_result.json"))) == 100,
        "Expected exactly 100 E5 test records"
    )

    for name, (config, architecture) in configurations.items():

        split_means = []
        split_metrics = {}

        for split in SPLITS:

            records = []

            for seed in SEEDS:

                run_id = f"E5_S{split}_T{seed}_{config}"

                record = read_json(
                    runs / run_id / "test_result.json"
                )

                require(record["run_id"] == run_id, run_id)
                require(record["split_seed"] == split, run_id)
                require(record["model_seed"] == seed, run_id)
                require(record["config_id"] == config, run_id)

                require(
                    record["architecture"].lower()
                    == architecture,
                    run_id
                )

                for flag in [
                    "test_used_for_training",
                    "test_used_for_checkpoint_selection",
                    "test_used_for_threshold_selection",
                    "test_used_for_preprocessing_fit",
                    "test_used_for_rerun_selection"
                ]:
                    require(
                        record[flag] is False,
                        f"{run_id}: {flag}"
                    )

                records.append(record)

            split_means.append(
                np.mean([
                    metric(r["pr_auc"])
                    for r in records
                ])
            )

            for key in [
                "pr_auc", "roc_auc", "precision",
                "recall", "f1", "accuracy", "brier"
            ]:
                split_metrics.setdefault(key, []).append(
                    np.mean([
                        metric(r[key])
                        for r in records
                    ])
                )

        series[name] = np.asarray(split_means)

        all_metrics[name] = {
            key: describe(values)
            for key, values in split_metrics.items()
        }

    a = series["LSTM"]
    b = series["Transformer"]
    d = a - b

    result = paired_summary(a, b)

    result["descriptive"] = {
        name: describe(values)
        for name, values in series.items()
    }

    result["all_metrics"] = all_metrics

    result["paired_t_95ci"] = paired_t_interval(d)

    t_result = stats.ttest_rel(a, b)

    result["paired_t_statistic"] = float(t_result.statistic)
    result["paired_t_p_value"] = float(t_result.pvalue)

    result["cohen_dz"] = float(
        np.mean(d) / np.std(d, ddof=1)
    )

    result["split_seeds"] = SPLITS

    result["series"] = {
        name: values.tolist()
        for name, values in series.items()
    }

    reference = read_json(
        base / "aggregation" /
        "E5_primary_prauc_inference.json"
    )

    verify(
        "E5 LSTM mean",
        np.mean(a),
        reference["lstm_mean_split_prauc"]
    )

    verify(
        "E5 Transformer mean",
        np.mean(b),
        reference["transformer_mean_split_prauc"]
    )

    mapping = {
        "mean_difference":
            "mean_paired_difference_lstm_minus_transformer",
        "median_difference":
            "median_paired_difference",
        "sd_difference":
            "sd_paired_difference",
        "cohen_dz":
            "cohen_dz",
        "paired_t_statistic":
            "paired_t_statistic_sensitivity",
        "paired_t_p_value":
            "paired_t_p_two_sided_sensitivity",
        "a_higher":
            "lstm_higher_splits",
        "b_higher":
            "transformer_higher_splits",
        "ties":
            "exact_ties"
    }

    for calculated, frozen in mapping.items():
        verify(
            f"E5 {calculated}",
            result[calculated],
            reference[frozen]
        )

    verify(
        "E5 Wilcoxon statistic",
        result["wilcoxon"]["statistic"],
        reference["wilcoxon_statistic"]
    )

    verify(
        "E5 Wilcoxon p-value",
        result["wilcoxon"]["p_value"],
        reference["wilcoxon_p_two_sided"]
    )

    verify(
        "E5 paired t confidence interval",
        result["paired_t_95ci"],
        [
            reference["mean_difference_95ci_low"],
            reference["mean_difference_95ci_high"]
        ]
    )

    return result, series


# ==========================================================
# E5: STORED DRIVE BOOTSTRAP REPLICATES
# ==========================================================

def reproduce_e5_bootstrap(series):

    section("E5: Supplementary bootstrap analysis")

    base = EVIDENCE / "E5" / "e5_bootstrap_repair"

    rows = read_csv(
        base / "E5_bootstrap_2000_replicates.csv"
    )

    reference = read_json(
        base / "E5_bootstrap_summary.json"
    )

    require(len(rows) == 2000, "Expected 2000 replicates")

    require(
        sorted(int(r["bootstrap_replicate"]) for r in rows)
        == list(range(1, 2001)),
        "Invalid bootstrap replicate identifiers"
    )

    a = np.asarray([
        metric(r["lstm_mean_pr_auc"])
        for r in rows
    ])

    b = np.asarray([
        metric(r["transformer_mean_pr_auc"])
        for r in rows
    ])

    d = a - b

    stored_d = np.asarray([
        float(r["lstm_minus_transformer"])
        for r in rows
    ])

    verify(
        "E5 bootstrap replicate differences",
        d, stored_d
    )

    for name, values in [
        ("lstm", a),
        ("transformer", b)
    ]:

        seed_means = np.asarray([
            np.mean([
                metric(r[f"{name}_seed_{s}_pr_auc"])
                for s in SEEDS
            ])
            for r in rows
        ])

        verify(
            f"E5 bootstrap {name} seed aggregation",
            values, seed_means
        )

    selected_index = int(np.argmax(
        (
            series["LSTM"]
            + series["Transformer"]
        ) / 2
    ))

    selected_split = SPLITS[selected_index]

    result = {
        "selected_split": selected_split,
        "replicates": len(rows),
        "lstm_observed":
            float(series["LSTM"][selected_index]),
        "transformer_observed":
            float(series["Transformer"][selected_index]),
        "observed_difference":
            float(
                series["LSTM"][selected_index]
                - series["Transformer"][selected_index]
            ),
        "lstm_95ci":
            np.percentile(a, [2.5, 97.5]).tolist(),
        "transformer_95ci":
            np.percentile(b, [2.5, 97.5]).tolist(),
        "difference_95ci":
            np.percentile(d, [2.5, 97.5]).tolist()
    }

    mapping = {
        "selected_split":
            "selected_split_seed",
        "replicates":
            "bootstrap_resamples",
        "lstm_observed":
            "lstm_observed_split_mean_pr_auc",
        "transformer_observed":
            "transformer_observed_split_mean_pr_auc",
        "observed_difference":
            "paired_difference_observed",
        "lstm_95ci":
            "lstm_bootstrap_ci_95_percentile",
        "transformer_95ci":
            "transformer_bootstrap_ci_95_percentile",
        "difference_95ci":
            "paired_difference_bootstrap_ci_95_percentile"
    }

    for calculated, frozen in mapping.items():
        verify(
            f"E5 bootstrap {calculated}",
            result[calculated],
            reference[frozen]
        )

    result["scope"] = (
        "Percentile intervals recomputed from stored "
        "replicates; original drive resampling and "
        "prediction-level AP are not regenerated."
    )

    return result


# ==========================================================
# E6: FOUR-MODEL COMPARISON
# ==========================================================

def reproduce_e6(deep_series):

    section("E6: Four-model paired comparison")

    base = EVIDENCE / "E6" / "results"

    require(
        len(list(
            (base / "phaseC").rglob("test_result.json")
        )) == 20,
        "Expected exactly 20 E6 test records"
    )

    series = dict(deep_series)

    for name, method in [
        ("RF", "rf"),
        ("XGBoost", "xgb")
    ]:

        values = []

        for split in SPLITS:

            record = read_json(
                base / "phaseC" /
                f"split_{split}" / method /
                "test_result.json"
            )

            require(
                record["split_seed"] == split,
                f"E6 split mismatch: {split}"
            )

            require(
                record["method"] == method,
                f"E6 method mismatch: {method}"
            )

            require(
                record["threshold_reselected_on_test"]
                is False,
                "Unexpected test threshold selection"
            )

            values.append(
                metric(record["metrics"]["pr_auc"])
            )

        series[name] = np.asarray(values)

    reference = read_json(
        base / "E6_gate6C4_four_model_paired_pr_auc.json"
    )

    result = {
        "descriptive": {},
        "series": {},
        "pairwise": []
    }

    for name, values in series.items():

        summary = describe(values)

        result["descriptive"][name] = summary
        result["series"][name] = values.tolist()

        verify(
            f"E6 {name} split-level series",
            values,
            reference["series"][name]
        )

        for key, frozen in [
            ("mean", "mean"),
            ("sd", "sd_ddof1"),
            ("min", "min"),
            ("max", "max")
        ]:
            verify(
                f"E6 {name} {key}",
                summary[key],
                reference["descriptive_summary"][name][frozen]
            )

    contrasts = [
        ("LSTM", "Transformer"),
        ("LSTM", "RF"),
        ("LSTM", "XGBoost"),
        ("Transformer", "RF"),
        ("Transformer", "XGBoost"),
        ("RF", "XGBoost")
    ]

    frozen_pairs = {
        (r["model_a"], r["model_b"]): r
        for r in reference["pairwise_results"]
    }

    for index, (a, b) in enumerate(contrasts):

        frozen = frozen_pairs[(a, b)]

        comparison = paired_summary(
            series[a], series[b]
        )

        comparison["model_a"] = a
        comparison["model_b"] = b

        comparison["bootstrap_95ci"] = bootstrap_ci(
            series[a] - series[b],
            seed=20260918 + index,
            n=100000
        )

        result["pairwise"].append(comparison)

        label = f"E6 {a} minus {b}"

        for key, frozen_key in [
            ("mean_difference", "mean_difference"),
            ("median_difference", "median_difference"),
            ("sd_difference", "sd_difference_ddof1"),
            ("a_higher", "a_higher"),
            ("b_higher", "b_higher"),
            ("ties", "ties")
        ]:
            verify(
                f"{label} {key}",
                comparison[key],
                frozen[frozen_key]
            )

        verify(
            f"{label} Wilcoxon statistic",
            comparison["wilcoxon"]["statistic"],
            frozen["wilcoxon_statistic"]
        )

        verify(
            f"{label} raw p-value",
            comparison["wilcoxon"]["p_value"],
            frozen["wilcoxon_exact_p_raw"]
        )

        verify(
            f"{label} bootstrap interval",
            comparison["bootstrap_95ci"],
            frozen["bootstrap_95_ci"]
        )

    adjusted = holm_adjust([
        r["wilcoxon"]["p_value"]
        for r in result["pairwise"]
    ])

    for comparison, p_adjusted in zip(
        result["pairwise"], adjusted
    ):

        a = comparison["model_a"]
        b = comparison["model_b"]

        comparison["holm_p_value"] = p_adjusted

        verify(
            f"E6 {a} minus {b} Holm p-value",
            p_adjusted,
            frozen_pairs[(a, b)]["wilcoxon_p_holm"]
        )

    return result


# ==========================================================
# E7: BGL SOFTWARE LOG ANOMALY DETECTION
# ==========================================================

def reproduce_bgl():

    section("E7: BGL paired seed-level analysis")

    base = EVIDENCE / "E7" / "BGL"

    require(
        len(list(
            (base / "results_test").glob("*.json")
        )) == 10,
        "Expected exactly 10 BGL test records"
    )

    records = {}

    for model in ["lstm", "transformer"]:

        records[model] = []

        for seed in SEEDS:

            record = read_json(
                base / "results_test" /
                f"{model}_seed{seed}_test.json"
            )

            require(record["seed"] == seed, "BGL seed")
            require(record["model"] == model, "BGL model")

            require(
                record["test_driven_tuning"] is False,
                "Unexpected BGL test-driven tuning"
            )

            require(
                record["threshold_reselected_on_test"]
                is False,
                "Unexpected BGL threshold reselection"
            )

            records[model].append(record)

    a = np.asarray([
        metric(r["metrics"]["PR-AUC"])
        for r in records["transformer"]
    ])

    b = np.asarray([
        metric(r["metrics"]["PR-AUC"])
        for r in records["lstm"]
    ])

    result = paired_summary(a, b)

    result["difference_definition"] = (
        "Transformer minus LSTM"
    )

    result["transformer"] = describe(a)
    result["lstm"] = describe(b)

    result["bootstrap_95ci"] = bootstrap_ci(
        a - b,
        seed=20260918,
        n=100000
    )

    frozen = read_json(
        base / "evidence" /
        "E7_BGL_PAIRED_STATISTICAL_ANALYSIS.json"
    )

    reference = frozen["primary_results"]

    for model in ["transformer", "lstm"]:

        verify(
            f"BGL {model} mean",
            result[model]["mean"],
            reference[f"{model}_mean"]
        )

        verify(
            f"BGL {model} SD",
            result[model]["sd"],
            reference[f"{model}_sample_sd"]
        )

    for key, frozen_key in [
        ("mean_difference", "mean_paired_difference"),
        ("sd_difference", "paired_difference_sample_sd"),
        ("a_higher", "transformer_higher_count"),
        ("b_higher", "lstm_higher_count"),
        ("ties", "ties")
    ]:
        verify(
            f"BGL {key}",
            result[key],
            reference[frozen_key]
        )

    verify(
        "BGL Wilcoxon statistic",
        result["wilcoxon"]["statistic"],
        reference["exact_two_sided_wilcoxon"]["statistic"]
    )

    verify(
        "BGL Wilcoxon p-value",
        result["wilcoxon"]["p_value"],
        reference["exact_two_sided_wilcoxon"]["p_value"]
    )

    boot = reference["paired_bootstrap_sensitivity"]

    verify(
        "BGL paired bootstrap interval",
        result["bootstrap_95ci"],
        [boot["lower"], boot["upper"]]
    )

    result["secondary_metrics"] = {}

    for key, expected in (
        frozen["secondary_descriptive_results"].items()
    ):

        t = np.asarray([
            metric(r["metrics"][key])
            for r in records["transformer"]
        ])

        l = np.asarray([
            metric(r["metrics"][key])
            for r in records["lstm"]
        ])

        secondary = {
            "transformer_mean": float(np.mean(t)),
            "transformer_sample_sd":
                float(np.std(t, ddof=1)),
            "lstm_mean": float(np.mean(l)),
            "lstm_sample_sd":
                float(np.std(l, ddof=1)),
            "transformer_minus_lstm_mean":
                float(np.mean(t - l)),
            "transformer_minus_lstm_sample_sd":
                float(np.std(t - l, ddof=1)),
            "transformer_higher_count":
                int(np.sum(t > l)),
            "lstm_higher_count":
                int(np.sum(t < l)),
            "ties": int(np.sum(t == l))
        }

        result["secondary_metrics"][key] = secondary

        for field, value in secondary.items():
            verify(
                f"BGL {key} {field}",
                value,
                expected[field]
            )

    result["scope"] = (
        "Sensitivity across five initialization seeds "
        "on the same held-out test partition."
    )

    return result


# ==========================================================
# E7: HDFS POST HOC PAIRED TOST
# ==========================================================

def reproduce_hdfs():

    section("E7: HDFS post hoc equivalence analysis")

    base = EVIDENCE / "E7" / "HDFS"

    paths = {
        "transformer":
            base / "historical_transformer" /
            "homogeneous_transformer_hdfs_runs.csv",
        "logbert_lstm":
            base / "historical_logbert_lstm" /
            "specialized_logbert_lstm_hdfs_runs.csv"
    }

    series = {}
    all_metrics = {}

    for name, path in paths.items():

        rows = read_csv(path)

        require(
            len(rows) == 5,
            f"Expected five HDFS records: {name}"
        )

        by_seed = {
            int(r["seed"]): r
            for r in rows
        }

        require(
            sorted(by_seed) == SEEDS,
            f"HDFS seed mismatch: {name}"
        )

        series[name] = np.asarray([
            metric(by_seed[s]["pr_auc"])
            for s in SEEDS
        ])

        all_metrics[name] = {
            key: describe([
                metric(by_seed[s][key])
                for s in SEEDS
            ])
            for key in [
                "pr_auc", "roc_auc", "accuracy",
                "precision", "recall", "f1", "brier"
            ]
        }

    a = series["logbert_lstm"]
    b = series["transformer"]

    d = a - b

    delta = 0.01
    alpha = 0.05

    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = float(stats.sem(d))

    require(se > 0, "HDFS zero standard error")

    df = len(d) - 1

    t_lower = (mean + delta) / se
    t_upper = (mean - delta) / se

    p_lower = float(stats.t.sf(t_lower, df))
    p_upper = float(stats.t.cdf(t_upper, df))

    ci = paired_t_interval(d, confidence=0.90)

    result = {
        "logbert_lstm_mean": float(np.mean(a)),
        "logbert_lstm_sample_sd":
            float(np.std(a, ddof=1)),
        "transformer_mean": float(np.mean(b)),
        "transformer_sample_sd":
            float(np.std(b, ddof=1)),
        "mean_paired_difference": mean,
        "paired_difference_sample_sd": sd,
        "standard_error": se,
        "max_absolute_observed_paired_difference":
            float(np.max(np.abs(d))),
        "lstm_higher_count": int(np.sum(d > 0)),
        "transformer_higher_count": int(np.sum(d < 0)),
        "ties": int(np.sum(d == 0)),
        "confidence_interval_90": ci,
        "equivalence_margin": delta,
        "alpha": alpha,
        "lower_t": float(t_lower),
        "upper_t": float(t_upper),
        "lower_p": p_lower,
        "upper_p": p_upper,
        "equivalence_decision":
            bool(p_lower < alpha and p_upper < alpha),
        "all_metrics": all_metrics
    }

    reference = read_json(
        base / "equivalence_evidence" /
        "E7_HDFS_EQUIVALENCE_RESULT.json"
    )

    for key, expected in (
        reference["descriptive_results"].items()
    ):
        verify(f"HDFS {key}", result[key], expected)

    verify(
        "HDFS 90% confidence interval",
        ci,
        [
            reference["confidence_interval"]["lower"],
            reference["confidence_interval"]["upper"]
        ]
    )

    verify(
        "HDFS lower TOST statistic",
        t_lower,
        reference["tost"]["lower_test"]["t_statistic"]
    )

    verify(
        "HDFS upper TOST statistic",
        t_upper,
        reference["tost"]["upper_test"]["t_statistic"]
    )

    verify(
        "HDFS lower TOST p-value",
        p_lower,
        reference["tost"]["lower_test"]["p_value"]
    )

    verify(
        "HDFS upper TOST p-value",
        p_upper,
        reference["tost"]["upper_test"]["p_value"]
    )

    verify(
        "HDFS equivalence decision",
        result["equivalence_decision"],
        reference["equivalence_decision"]
    )

    result["scope"] = (
        "Exploratory post hoc equivalence of the two "
        "evaluated HDFS pipelines, using five paired "
        "initialization seeds and a +/-0.01 PR-AUC margin."
    )

    return result


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Reproduce HATPF Chapter 5 statistics"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output file"
    )

    args = parser.parse_args()

    e5, deep_series = reproduce_e5()

    results = {
        "E5": e5,
        "E5_bootstrap": reproduce_e5_bootstrap(deep_series),
        "E6": reproduce_e6(deep_series),
        "E7_BGL": reproduce_bgl(),
        "E7_HDFS": reproduce_hdfs()
    }

    passed = sum(c["passed"] for c in CHECKS)
    failed = len(CHECKS) - passed

    results["verification"] = {
        "total": len(CHECKS),
        "passed": passed,
        "failed": failed,
        "checks": CHECKS
    }

    section("FINAL VERIFICATION SUMMARY")

    print(f"Total numerical checks: {len(CHECKS)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print(
        "Overall status:",
        "PASS" if failed == 0 else "FAIL"
    )

    if args.output is not None:

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        args.output.write_text(
            json.dumps(results, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8"
        )

        print(f"Results written to: {args.output}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
