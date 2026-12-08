from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter


# ============================================================
# PATHS
# ============================================================

ROOT = Path.home() / "hatpf_rebuild_2016"
OUTPUT_DIR = ROOT / "rebuild_outputs"

AUDIT_CSV = OUTPUT_DIR / "audit_official_2016.csv"

FEATURE_AUDIT_CSV = (
    OUTPUT_DIR / "feature_availability_official_2016.csv"
)

SEQUENCES_NPZ = (
    OUTPUT_DIR / "sequences_official_2016.npz"
)

HASH_FILE = (
    ROOT / "backblaze_2016_sha256.txt"
)

LSTM_JSON = Path(
    "/home/ndennis/FLCODES/anchor-1/"
    "10runs_backblaze_specialized_lstm/"
    "rq3_backblaze_lstm_results_10seeds/"
    "specialized_lstm_backblaze.json"
)

TRANSFORMER_JSON = Path(
    "/home/ndennis/FLCODES/anchor-1/"
    "10runs_homogeneous_backblaze/"
    "rq3_results_10seeds/"
    "homogeneous_transformer_backblaze.json"
)

PROVENANCE_XLSX = (
    OUTPUT_DIR / "provenance_comparison.xlsx"
)

REBUILD_REPORT = (
    OUTPUT_DIR / "rebuild_report.md"
)


# ============================================================
# VERIFIED MIRROR PROVENANCE FROM D3
# ============================================================

MIRROR_PROVENANCE = {
    "period": "2016-01-01 to 2016-04-29",
    "calendar_days_expected": 120,
    "calendar_days_present": 50,
    "missing_days": 70,
    "rows_raw": 3_179_295,
    "rows_after_dedup": 3_058_798,
    "duplicate_rows": 120_497,
    "unique_drives": 65_993,
    "failed_drives": 205,
}

MIRROR_PROVENANCE[
    "drive_level_failure_rate"
] = (
    MIRROR_PROVENANCE["failed_drives"]
    / MIRROR_PROVENANCE["unique_drives"]
    * 100
)

MIRROR_PROVENANCE[
    "negative_to_positive_drive_ratio"
] = (
    (
        MIRROR_PROVENANCE["unique_drives"]
        - MIRROR_PROVENANCE["failed_drives"]
    )
    / MIRROR_PROVENANCE["failed_drives"]
)


# ============================================================
# EXPECTED OFFICIAL D3 VALUES
# ============================================================

JAN_APR_ACCEPTANCE = {
    "calendar_days_present": 120,
    "rows_raw": 7_318_605,
    "unique_drives": 66_073,
    "failed_drives": 463,
    "drive_level_failure_rate": 0.7007,
}


# ============================================================
# UTILITY
# ============================================================

def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def load_json(path):
    require_file(path)

    with open(path, "r") as f:
        return json.load(f)


def pct(x):
    return f"{x:.4f}%"


def fmt_int(x):
    return f"{int(x):,}"


# ============================================================
# LOAD EXISTING E1 OUTPUTS
# ============================================================

def load_inputs():

    print("\n===== LOADING E1 INPUTS =====")

    for path in [
        AUDIT_CSV,
        FEATURE_AUDIT_CSV,
        SEQUENCES_NPZ,
        LSTM_JSON,
        TRANSFORMER_JSON,
    ]:
        require_file(path)
        print(f"FOUND: {path}")

    audit = pd.read_csv(
        AUDIT_CSV
    )

    feature_audit = pd.read_csv(
        FEATURE_AUDIT_CSV
    )

    lstm = load_json(
        LSTM_JSON
    )

    transformer = load_json(
        TRANSFORMER_JSON
    )

    return (
        audit,
        feature_audit,
        lstm,
        transformer,
    )


# ============================================================
# VALIDATE OFFICIAL AUDIT
# ============================================================

def validate_audit(audit):

    print(
        "\n===== VALIDATING OFFICIAL AUDIT ====="
    )

    if len(audit) != 2:
        raise RuntimeError(
            "Expected exactly two "
            "official audit rows."
        )

    jan = audit.iloc[0]
    full = audit.iloc[1]

    checks = {
        "Jan-Apr calendar days":
            int(
                jan[
                    "calendar_days_present"
                ]
            ) == 120,

        "Jan-Apr raw rows":
            int(
                jan["rows_raw"]
            ) == 7_318_605,

        "Jan-Apr unique drives":
            int(
                jan[
                    "unique_drives"
                ]
            ) == 66_073,

        "Jan-Apr failed drives":
            int(
                jan[
                    "failed_drives"
                ]
            ) == 463,

        "Jan-Apr duplicates":
            int(
                jan[
                    "duplicate_rows"
                ]
            ) == 0,

        "Full-year days":
            int(
                full[
                    "calendar_days_present"
                ]
            ) == 366,

        "Full-year rows":
            int(
                full["rows_raw"]
            ) == 24_471_617,

        "Full-year drives":
            int(
                full[
                    "unique_drives"
                ]
            ) == 81_173,

        "Full-year failed drives":
            int(
                full[
                    "failed_drives"
                ]
            ) == 1_428,

        "Full-year duplicates":
            int(
                full[
                    "duplicate_rows"
                ]
            ) == 0,
    }

    for name, passed in checks.items():
        print(
            f"{name:<30}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if not all(
        checks.values()
    ):
        raise RuntimeError(
            "Official audit validation failed."
        )

    return jan, full


# ============================================================
# VALIDATE OLD MIRROR SEQUENCE METADATA
# ============================================================

def extract_old_sequence_metadata(
    lstm,
    transformer,
):

    print(
        "\n===== VALIDATING HISTORICAL "
        "SEQUENCE METADATA ====="
    )

    lm = lstm[
        "data_metadata"
    ]

    tm = transformer[
        "data_metadata"
    ]

    lstm_values = {
        "generated_samples":
            int(
                lm[
                    "generated_samples"
                ]
            ),

        "generated_positive_samples":
            int(
                lm[
                    "generated_positive_samples"
                ]
            ),

        "generated_positive_rate":
            float(
                lm[
                    "generated_positive_rate"
                ]
            ),

        "eligible_drives":
            int(
                lm[
                    "eligible_drives"
                ]
            ),

        "eligible_failed_drives":
            int(
                lm[
                    "eligible_failed_drives"
                ]
            ),

        "train_samples":
            int(
                lm[
                    "train_samples"
                ]
            ),

        "val_samples":
            int(
                lm[
                    "val_samples"
                ]
            ),

        "test_samples":
            int(
                lm[
                    "test_samples"
                ]
            ),

        "train_positive":
            int(
                lm[
                    "train_positive"
                ]
            ),

        "val_positive":
            int(
                lm[
                    "val_positive"
                ]
            ),

        "test_positive":
            int(
                lm[
                    "test_positive"
                ]
            ),
    }

    transformer_values = {
        "generated_samples":
            int(
                tm[
                    "generated_samples"
                ]
            ),

        "generated_positive_samples":
            int(
                tm[
                    "generated_positive_samples"
                ]
            ),

        "generated_positive_rate":
            float(
                tm[
                    "generated_positive_rate"
                ]
            ),

        "train_samples":
            int(
                tm[
                    "train_samples"
                ]
            ),

        "val_samples":
            int(
                tm[
                    "val_samples"
                ]
            ),

        "test_samples":
            int(
                tm[
                    "test_samples"
                ]
            ),

        "train_positive":
            int(
                tm[
                    "train_positive"
                ]
            ),

        "val_positive":
            int(
                tm[
                    "val_positive"
                ]
            ),

        "test_positive":
            int(
                tm[
                    "test_positive"
                ]
            ),
    }

    shared_keys = [
        "generated_samples",
        "generated_positive_samples",
        "generated_positive_rate",
        "train_samples",
        "val_samples",
        "test_samples",
        "train_positive",
        "val_positive",
        "test_positive",
    ]

    for key in shared_keys:

        a = lstm_values[key]
        b = transformer_values[key]

        if isinstance(
            a,
            float,
        ):
            same = np.isclose(
                a,
                b,
            )
        else:
            same = (
                a == b
            )

        print(
            f"{key:<32}: "
            f"{'PASS' if same else 'FAIL'}"
        )

        if not same:
            raise RuntimeError(
                f"Old LSTM and "
                f"Transformer disagree "
                f"on {key}: {a} vs {b}"
            )

    if (
        lstm_values[
            "generated_positive_samples"
        ]
        != 511
    ):
        raise RuntimeError(
            "Historical positive "
            "sequence count is not 511."
        )

    print(
        "\nHistorical sequence metadata "
        "confirmed independently in both "
        "model result files."
    )

    return lstm_values


# ============================================================
# VALIDATE OFFICIAL SEQUENCE ARTIFACT
# ============================================================

def extract_official_sequence_metadata():

    print(
        "\n===== VALIDATING OFFICIAL "
        "SEQUENCE ARTIFACT ====="
    )

    with np.load(
        SEQUENCES_NPZ,
        allow_pickle=False,
    ) as z:

        X = z["X"]
        y = z["y"]
        drive_id = z["drive_id"]
        serials = z[
            "unique_serials"
        ]

        total_sequences = int(
            X.shape[0]
        )

        positives = int(
            y.sum()
        )

        positive_rate = (
            positives
            / total_sequences
        )

        unique_drives = int(
            len(serials)
        )

        positive_drive_ids = (
            np.unique(
                drive_id[
                    y == 1
                ]
            )
        )

        positive_failed_drives = int(
            len(
                positive_drive_ids
            )
        )

        spans = (
            z[
                "window_end_day"
            ]
            - z[
                "window_start_day"
            ]
            + 1
        )

        contiguity_ok = bool(
            np.all(
                spans == 14
            )
        )

        feature_names = (
            z[
                "feature_names"
            ].tolist()
        )

    print(
        f"Total sequences       : "
        f"{total_sequences:,}"
    )

    print(
        f"Positive sequences    : "
        f"{positives:,}"
    )

    print(
        f"Positive rate         : "
        f"{positive_rate * 100:.6f}%"
    )

    print(
        "Failed drives with "
        f"positive windows: "
        f"{positive_failed_drives:,}"
    )

    print(
        f"Unique drives mapped  : "
        f"{unique_drives:,}"
    )

    print(
        "Contiguity assertion  : "
        f"{'PASS' if contiguity_ok else 'FAIL'}"
    )

    if (
        total_sequences
        != 23_249_497
    ):
        raise RuntimeError(
            "Unexpected official "
            "sequence count."
        )

    if positives != 9_032:
        raise RuntimeError(
            "Unexpected official "
            "positive count."
        )

    if (
        positive_failed_drives
        != 1_307
    ):
        raise RuntimeError(
            "Unexpected positive-drive "
            "count."
        )

    if not contiguity_ok:
        raise RuntimeError(
            "Official sequence artifact "
            "contains non-14-day spans."
        )

    return {
        "generated_samples":
            total_sequences,

        "generated_positive_samples":
            positives,

        "generated_positive_rate":
            positive_rate,

        "positive_failed_drives":
            positive_failed_drives,

        "unique_drives":
            unique_drives,

        "feature_count":
            len(
                feature_names
            ),
    }


# ============================================================
# READ HASHES
# ============================================================

def read_hash_file():

    if not HASH_FILE.exists():
        return (
            "Hash file not found at "
            f"{HASH_FILE}"
        )

    return (
        HASH_FILE
        .read_text()
        .strip()
    )


# ============================================================
# BUILD COMPARISON TABLE
# ============================================================

def build_comparison_dataframe(
    jan,
    full,
    old_seq,
    official_seq,
):

    rows = [
        {
            "Metric":
                "Dataset scope",
            "Kaggle mirror":
                "Jan 1-Apr 29 calendar "
                "range; only 50 days present",
            "Official Jan-Apr":
                "2016-01-01 to 2016-04-29",
            "Official full-2016":
                "2016-01-01 to 2016-12-31",
        },

        {
            "Metric":
                "Calendar days expected",
            "Kaggle mirror":
                120,
            "Official Jan-Apr":
                120,
            "Official full-2016":
                366,
        },

        {
            "Metric":
                "Calendar days present",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "calendar_days_present"
                ],
            "Official Jan-Apr":
                int(
                    jan[
                        "calendar_days_present"
                    ]
                ),
            "Official full-2016":
                int(
                    full[
                        "calendar_days_present"
                    ]
                ),
        },

        {
            "Metric":
                "Missing calendar days",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "missing_days"
                ],
            "Official Jan-Apr":
                int(
                    jan[
                        "missing_days"
                    ]
                ),
            "Official full-2016":
                int(
                    full[
                        "missing_days"
                    ]
                ),
        },

        {
            "Metric":
                "Raw drive-day rows",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "rows_raw"
                ],
            "Official Jan-Apr":
                int(
                    jan[
                        "rows_raw"
                    ]
                ),
            "Official full-2016":
                int(
                    full[
                        "rows_raw"
                    ]
                ),
        },

        {
            "Metric":
                "Rows after deduplication",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "rows_after_dedup"
                ],
            "Official Jan-Apr":
                int(
                    jan[
                        "rows_after_dedup"
                    ]
                ),
            "Official full-2016":
                int(
                    full[
                        "rows_after_dedup"
                    ]
                ),
        },

        {
            "Metric":
                "Duplicate drive-day rows",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "duplicate_rows"
                ],
            "Official Jan-Apr":
                int(
                    jan[
                        "duplicate_rows"
                    ]
                ),
            "Official full-2016":
                int(
                    full[
                        "duplicate_rows"
                    ]
                ),
        },

        {
            "Metric":
                "Unique drives",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "unique_drives"
                ],
            "Official Jan-Apr":
                int(
                    jan[
                        "unique_drives"
                    ]
                ),
            "Official full-2016":
                int(
                    full[
                        "unique_drives"
                    ]
                ),
        },

        {
            "Metric":
                "Failed drives",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "failed_drives"
                ],
            "Official Jan-Apr":
                int(
                    jan[
                        "failed_drives"
                    ]
                ),
            "Official full-2016":
                int(
                    full[
                        "failed_drives"
                    ]
                ),
        },

        {
            "Metric":
                "Drive-level failure rate (%)",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "drive_level_failure_rate"
                ],
            "Official Jan-Apr":
                float(
                    jan[
                        "drive_level_failure_rate"
                    ]
                ),
            "Official full-2016":
                float(
                    full[
                        "drive_level_failure_rate"
                    ]
                ),
        },

        {
            "Metric":
                "Negative:positive drive ratio",
            "Kaggle mirror":
                MIRROR_PROVENANCE[
                    "negative_to_positive_drive_ratio"
                ],
            "Official Jan-Apr":
                float(
                    jan[
                        "positive_negative_ratio"
                    ]
                ),
            "Official full-2016":
                float(
                    full[
                        "positive_negative_ratio"
                    ]
                ),
        },

        {
            "Metric":
                "Generated 14-day sequences",
            "Kaggle mirror":
                old_seq[
                    "generated_samples"
                ],
            "Official Jan-Apr":
                "Not generated separately",
            "Official full-2016":
                official_seq[
                    "generated_samples"
                ],
        },

        {
            "Metric":
                "Positive sequences",
            "Kaggle mirror":
                old_seq[
                    "generated_positive_samples"
                ],
            "Official Jan-Apr":
                "Not generated separately",
            "Official full-2016":
                official_seq[
                    "generated_positive_samples"
                ],
        },

        {
            "Metric":
                "Positive sequence rate (%)",
            "Kaggle mirror":
                old_seq[
                    "generated_positive_rate"
                ]
                * 100,
            "Official Jan-Apr":
                "Not generated separately",
            "Official full-2016":
                official_seq[
                    "generated_positive_rate"
                ]
                * 100,
        },

        {
            "Metric":
                "Failed drives contributing "
                "positive sequences",
            "Kaggle mirror":
                old_seq[
                    "eligible_failed_drives"
                ],
            "Official Jan-Apr":
                "Not generated separately",
            "Official full-2016":
                official_seq[
                    "positive_failed_drives"
                ],
        },
    ]

    return pd.DataFrame(
        rows
    )


# ============================================================
# WRITE EXCEL
# ============================================================

def write_excel(
    comparison_df,
    feature_audit,
    old_seq,
    official_seq,
):

    print(
        "\n===== WRITING provenance_comparison.xlsx ====="
    )

    wb = Workbook()

    ws = wb.active
    ws.title = (
        "Provenance Comparison"
    )

    header_fill = PatternFill(
        "solid",
        fgColor="D9EAF7",
    )

    sub_fill = PatternFill(
        "solid",
        fgColor="E2F0D9",
    )

    thin = Side(
        style="thin",
        color="BFBFBF",
    )

    border = Border(
        left=thin,
        right=thin,
        top=thin,
        bottom=thin,
    )

    # --------------------------------------------------------
    # Main comparison sheet
    # --------------------------------------------------------

    headers = list(
        comparison_df.columns
    )

    for c, value in enumerate(
        headers,
        start=1,
    ):
        cell = ws.cell(
            row=1,
            column=c,
            value=value,
        )

        cell.font = Font(
            bold=True
        )

        cell.fill = (
            header_fill
        )

        cell.alignment = (
            Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )
        )

        cell.border = border

    for r_idx, row in enumerate(
        comparison_df.itertuples(
            index=False
        ),
        start=2,
    ):
        for c_idx, value in enumerate(
            row,
            start=1,
        ):

            cell = ws.cell(
                row=r_idx,
                column=c_idx,
                value=value,
            )

            cell.border = (
                border
            )

            cell.alignment = (
                Alignment(
                    vertical="top",
                    wrap_text=True,
                )
            )

    ws.freeze_panes = "B2"

    ws.column_dimensions[
        "A"
    ].width = 39

    for col in [
        "B",
        "C",
        "D",
    ]:
        ws.column_dimensions[
            col
        ].width = 27

    # --------------------------------------------------------
    # SMART availability sheet
    # --------------------------------------------------------

    fa = wb.create_sheet(
        "SMART Availability"
    )

    smart_columns = [
        "feature",
        "null_rows",
        "null_row_pct",
        "total_drive_models",
        "models_entirely_null",
        "models_entirely_null_pct",
    ]

    smart_headers = [
        "SMART feature",
        "Null rows",
        "Null rows (%)",
        "Drive models",
        "Entirely-null models",
        "Entirely-null models (%)",
    ]

    for c, value in enumerate(
        smart_headers,
        start=1,
    ):
        cell = fa.cell(
            row=1,
            column=c,
            value=value,
        )

        cell.font = Font(
            bold=True
        )

        cell.fill = (
            header_fill
        )

        cell.border = border

        cell.alignment = (
            Alignment(
                horizontal="center",
                wrap_text=True,
            )
        )

    for r_idx, (_, row) in enumerate(
        feature_audit.iterrows(),
        start=2,
    ):

        for c_idx, key in enumerate(
            smart_columns,
            start=1,
        ):
            cell = fa.cell(
                row=r_idx,
                column=c_idx,
                value=row[key],
            )

            cell.border = border

            cell.alignment = (
                Alignment(
                    vertical="top"
                )
            )

    fa.freeze_panes = "A2"

    widths = [
        22,
        18,
        16,
        18,
        22,
        24,
    ]

    for i, width in enumerate(
        widths,
        start=1,
    ):
        fa.column_dimensions[
            get_column_letter(i)
        ].width = width

    # --------------------------------------------------------
    # Sequence summary sheet
    # --------------------------------------------------------

    ss = wb.create_sheet(
        "Sequence Summary"
    )

    sequence_rows = [
        (
            "Metric",
            "Historical Kaggle mirror",
            "Official full-2016 rebuild",
        ),
        (
            "Window length (days)",
            14,
            14,
        ),
        (
            "Prediction horizon (days)",
            7,
            7,
        ),
        (
            "Total sequences",
            old_seq[
                "generated_samples"
            ],
            official_seq[
                "generated_samples"
            ],
        ),
        (
            "Positive sequences",
            old_seq[
                "generated_positive_samples"
            ],
            official_seq[
                "generated_positive_samples"
            ],
        ),
        (
            "Positive rate (%)",
            old_seq[
                "generated_positive_rate"
            ] * 100,
            official_seq[
                "generated_positive_rate"
            ] * 100,
        ),
        (
            "Failed drives contributing "
            "positive sequences",
            old_seq[
                "eligible_failed_drives"
            ],
            official_seq[
                "positive_failed_drives"
            ],
        ),
        (
            "Positive-sequence multiplier",
            1.0,
            (
                official_seq[
                    "generated_positive_samples"
                ]
                / old_seq[
                    "generated_positive_samples"
                ]
            ),
        ),
    ]

    for r, values in enumerate(
        sequence_rows,
        start=1,
    ):
        for c, value in enumerate(
            values,
            start=1,
        ):
            cell = ss.cell(
                row=r,
                column=c,
                value=value,
            )

            cell.border = border

            cell.alignment = (
                Alignment(
                    wrap_text=True,
                    vertical="top",
                )
            )

            if r == 1:
                cell.font = Font(
                    bold=True
                )

                cell.fill = (
                    sub_fill
                )

    ss.column_dimensions[
        "A"
    ].width = 44

    ss.column_dimensions[
        "B"
    ].width = 28

    ss.column_dimensions[
        "C"
    ].width = 28

    wb.save(
        PROVENANCE_XLSX
    )

    print(
        f"Written:\n  "
        f"{PROVENANCE_XLSX}"
    )


# ============================================================
# BUILD MARKDOWN SMART TABLE
# ============================================================

def build_smart_table(
    feature_audit,
):

    lines = [
        "| SMART feature | Null rows (%) | "
        "Models entirely null (%) |",
        "|---|---:|---:|",
    ]

    # Preserve original feature order rather
    # than sorted missingness order.
    feature_order = [
        "smart_1_raw",
        "smart_9_raw",
        "smart_10_raw",
        "smart_199_raw",
        "smart_3_raw",
        "smart_4_raw",
        "smart_5_raw",
        "smart_12_raw",
        "smart_197_raw",
        "smart_198_raw",
        "smart_7_raw",
        "smart_242_raw",
        "smart_241_raw",
        "smart_240_raw",
        "smart_188_raw",
        "smart_194_raw",
        "smart_192_raw",
        "smart_193_raw",
        "smart_191_raw",
        "smart_190_raw",
        "smart_187_raw",
        "smart_184_raw",
        "smart_189_raw",
    ]

    indexed = (
        feature_audit
        .set_index(
            "feature"
        )
    )

    for feature in (
        feature_order
    ):

        row = indexed.loc[
            feature
        ]

        lines.append(
            f"| `{feature}` | "
            f"{row['null_row_pct']:.4f}% | "
            f"{row['models_entirely_null_pct']:.2f}% |"
        )

    return "\n".join(
        lines
    )


# ============================================================
# WRITE REBUILD REPORT
# ============================================================

def write_report(
    jan,
    full,
    feature_audit,
    old_seq,
    official_seq,
):

    print(
        "\n===== WRITING rebuild_report.md ====="
    )

    positive_multiplier = (
        official_seq[
            "generated_positive_samples"
        ]
        / old_seq[
            "generated_positive_samples"
        ]
    )

    sequence_multiplier = (
        official_seq[
            "generated_samples"
        ]
        / old_seq[
            "generated_samples"
        ]
    )

    old_positive_pct = (
        old_seq[
            "generated_positive_rate"
        ]
        * 100
    )

    official_positive_pct = (
        official_seq[
            "generated_positive_rate"
        ]
        * 100
    )

    positive_rate_multiplier = (
        official_seq[
            "generated_positive_rate"
        ]
        / old_seq[
            "generated_positive_rate"
        ]
    )

    full_failed = int(
        full[
            "failed_drives"
        ]
    )

    contributing = (
        official_seq[
            "positive_failed_drives"
        ]
    )

    noncontributing = (
        full_failed
        - contributing
    )

    contributor_pct = (
        contributing
        / full_failed
        * 100
    )

    smart_table = (
        build_smart_table(
            feature_audit
        )
    )

    hashes = (
        read_hash_file()
    )


    text = f"""# Backblaze 2016 Official-Source Rebuild Report

## Purpose and correction scope

The hardware branch was rebuilt from the official Backblaze 2016 quarterly archives because the previously used Kaggle mirror was temporally incomplete. The correction addresses data provenance, calendar coverage, sequence eligibility, and preprocessing boundaries while retaining the original 23 SMART variables, 14-day observation window, and seven-day prediction horizon.

The historical Kaggle mirror contained {MIRROR_PROVENANCE['rows_raw']:,} raw rows but only {MIRROR_PROVENANCE['calendar_days_present']} of the {MIRROR_PROVENANCE['calendar_days_expected']} calendar days from 1 January through 29 April 2016. It omitted {MIRROR_PROVENANCE['missing_days']} days. After deduplication it contained {MIRROR_PROVENANCE['rows_after_dedup']:,} drive-day rows, {MIRROR_PROVENANCE['unique_drives']:,} unique drives, and {MIRROR_PROVENANCE['failed_drives']:,} failed drives.

## Official archive and calendar audit

The four official 2016 quarterly archives produced 91 legitimate daily files in Q1, 91 in Q2, 92 in Q3, and 92 in Q4: exactly 366 distinct 2016 dates. Apple `__MACOSX` and `._*` entries were excluded as archive artefacts.

The official 1 January-29 April subset reproduced the D3 acceptance values: {int(jan['calendar_days_present'])} calendar days, {int(jan['rows_raw']):,} records, {int(jan['unique_drives']):,} unique drives, {int(jan['failed_drives']):,} failed drives, and a {float(jan['drive_level_failure_rate']):.4f}% drive-level failure rate. No duplicate `(date, serial_number)` rows were found.

The full official 2016 dataset contains {int(full['rows_raw']):,} drive-day records, {int(full['unique_drives']):,} unique drives, and {int(full['failed_drives']):,} failed drives across all 366 dates, with zero duplicate drive-day rows.

## SHA256 archive record

    {hashes.replace(chr(10), chr(10) + '    ')}

## SMART feature availability

All 23 SMART variables used in the historical specialized LSTM and homogeneous Transformer pipelines were retained. Several SMART attributes are vendor/model-specific, so their availability is reported explicitly rather than treating missingness as random.

{smart_table}

The E1 sequence artifact preserves missing SMART values as `NaN`. No full-dataset imputation or scaling is embedded in the artifact.

The historical scripts performed global median imputation before sequence construction and training-only standardisation afterward. The corrected experimental pipeline will instead fit preprocessing statistics only after drive-level partitioning using the training partition. This methodological change must be reported explicitly in later experiments rather than attributing any performance difference solely to the data-source correction.

## Sequence reconstruction

Sequences were constructed independently for each drive after sorting observations by calendar date. A sample is emitted only when its 14 observations form 14 consecutive calendar dates.

For a window ending on date `t`, the label is positive when the known failure date occurs between one and seven calendar days after `t`. Windows ending on or after the failure date are excluded.

A hard assertion verifies that every emitted observation window has an inclusive calendar span of exactly 14 days.

The official full-year rebuild generated {official_seq['generated_samples']:,} valid sequences, including {official_seq['generated_positive_samples']:,} positive sequences. The positive sequence rate is {official_positive_pct:.6f}%.

Positive sequences were contributed by {contributing:,} unique failed drives, representing {contributor_pct:.2f}% of the {full_failed:,} failed drives observed during full-year 2016.

The remaining {noncontributing:,} failed drives did not contribute an eligible positive sequence. E1 does not assign a single explanation to those exclusions because their exact causes have not yet been decomposed.

## Historical mirror versus official rebuild

| Metric | Historical Kaggle mirror | Official full-2016 rebuild |
|---|---:|---:|
| Generated sequences | {old_seq['generated_samples']:,} | {official_seq['generated_samples']:,} |
| Positive sequences | {old_seq['generated_positive_samples']:,} | {official_seq['generated_positive_samples']:,} |
| Positive sequence rate | {old_positive_pct:.6f}% | {official_positive_pct:.6f}% |
| Failed drives contributing positive sequences | {old_seq['eligible_failed_drives']:,} | {contributing:,} |

The official full-year rebuild contains {sequence_multiplier:.2f} times as many valid sequences and {positive_multiplier:.2f} times as many positive sequences as the historical mirror.

Positive-sequence prevalence changes from {old_positive_pct:.6f}% to {official_positive_pct:.6f}%, a ratio of {positive_rate_multiplier:.3f}. Thus, the dominant change is recovery of temporal and failure-event coverage rather than a similarly large increase in positive-class prevalence.

These absolute count ratios are descriptive coverage comparisons, not controlled same-period effect sizes, because the historical mirror contains only 50 calendar days whereas the corrected artifact covers the complete 366-day official year.

## E1 conclusion and claim boundary

E1 establishes that the historical Backblaze mirror was inadequate for the hardware experiments. Within the January-April audit interval, it contained only 50 of 120 calendar days and 205 failed drives, whereas the official source contains all 120 days and 463 failed drives.

The official-source rebuild resolves the provenance and time-axis defect and produces a calendar-validated sequence artifact.

The previous hardware-model performance results are therefore not carried forward as validated comparative evidence. They must be rerun using the corrected official data together with later controls for tuning parity, checkpoint stability, drive-level resampling, and training-only preprocessing.

E1 establishes dataset provenance and sequence integrity. It does not establish predictive superiority of either architecture.

## E1 deliverables

- `audit_official_2016.csv`
- `provenance_comparison.xlsx`
- `rebuild_official_2016.py`
- `sequences_official_2016.npz`
- `rebuild_report.md`

**E1 computational status: PASS.**

Final methodological closure remains subject to explicit documentation of the preprocessing change described above.
"""

    REBUILD_REPORT.write_text(
        text,
        encoding="utf-8",
    )

    print(
        f"Written:\n  {REBUILD_REPORT}"
    )


# ============================================================
# FINAL VERIFICATION
# ============================================================

def verify_outputs():

    print(
        "\n===== STEP 8 OUTPUT VERIFICATION ====="
    )

    for path in [
        PROVENANCE_XLSX,
        REBUILD_REPORT,
    ]:

        if not path.exists():
            raise RuntimeError(
                f"Missing Step 8 output: {path}"
            )

        size = path.stat().st_size

        if size == 0:
            raise RuntimeError(
                f"{path.name} is empty."
            )

        print(
            f"PASS: {path.name:<28} "
            f"{size:,} bytes"
        )

    print(
        "\nSTEP 8 COMPUTATIONAL STATUS: PASS"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    (
        audit,
        feature_audit,
        lstm,
        transformer,
    ) = load_inputs()

    jan, full = validate_audit(
        audit
    )

    old_seq = extract_old_sequence_metadata(
        lstm,
        transformer,
    )

    official_seq = extract_official_sequence_metadata()

    comparison_df = build_comparison_dataframe(
        jan,
        full,
        old_seq,
        official_seq,
    )

    print(
        "\n===== PROVENANCE COMPARISON ====="
    )

    print(
        comparison_df.to_string(
            index=False
        )
    )

    write_excel(
        comparison_df,
        feature_audit,
        old_seq,
        official_seq,
    )

    write_report(
        jan,
        full,
        feature_audit,
        old_seq,
        official_seq,
    )

    verify_outputs()

    print(
        "\n===== E1 STEP 8 COMPLETE ====="
    )

    print(
        "E1 Steps 1-8 computational checks: PASS"
    )

    print(
        "\nPrimary five-file deliverable set:"
    )

    print(
        f"1. {AUDIT_CSV}"
    )

    print(
        f"2. {PROVENANCE_XLSX}"
    )

    print(
        f"3. {ROOT / 'rebuild_official_2016.py'}"
    )

    print(
        f"4. {SEQUENCES_NPZ}"
    )

    print(
        f"5. {REBUILD_REPORT}"
    )

    print(
        "\nAdditional supporting audit:"
    )

    print(
        f"   {FEATURE_AUDIT_CSV}"
    )

    print(
        "\nNEXT QUALITY GATE: inspect the generated "
        "workbook and report before formally closing E1."
    )


if __name__ == "__main__":
    main()
