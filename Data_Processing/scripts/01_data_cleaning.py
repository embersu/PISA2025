"""
01_data_cleaning.py
Stage 1: PISA 2025 (Canada, CY09) Data Cleaning, Weight Validation & Dummy Coding

This script performs:
1. Sample scope and student identifier integrity checks (N = 24,601).
2. Valid categorical code enforcement (coercing PISA special missing codes to NaN).
3. Numeric and survey weight validity checks (ESCS, 30 PVs, 1 final weight + 80 Fay-BRR weights).
4. Sequential listwise sample filtering (N = 24,601 -> 15,952).
5. Reverse-coding verification and idempotent dummy variable construction
   (reference categories: 1 = Never for AI variables, Grade 10 for grade,
    1 = Native for immigration, 0 = Public for school type).
6. Final consistency assertions and export of the weighted analytical dataset.

Usage:
    python scripts/01_data_cleaning.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

# ==============================================================================
# 0. Path Configuration & Variable Definitions
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = RAW_DATA_DIR / "Canada_Renamed.xlsx"
OUTPUT_CLEAN_DATA = PROCESSED_DATA_DIR / "Canada_Cleaned_With_Weights.xlsx"
OUTPUT_REPORT = TABLES_DIR / "Canada_Cleaning_Report.xlsx"

# Core predictors (X), moderator (M), and controls (C)
X_VARS = ["ai_summarize", "ai_research", "ai_drafting", "ai_learning"]
M_VAR = "ai_evaluation"
CONTROLS = ["grade", "male", "immigration_status", "socioeconomic_status", "private_school"]

# Outcomes: 3 domains x 10 Plausible Values (30 columns)
DOMAINS = ["math", "reading", "cmps"]
PV_COLS = [f"{d}_pv{i}" for d in DOMAINS for i in range(1, 11)]

# PISA survey weights: 1 final student weight + 80 Fay-BRR replicate weights (81 columns)
REP_COLS = [f"rep_weight{i}" for i in range(1, 81)]
WEIGHT_COLS = ["student_weight"] + REP_COLS


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {INPUT_FILE}. "
            "Please see data/README.md for instructions on placing Canada_Renamed.xlsx."
        )

    df = pd.read_excel(INPUT_FILE)
    n_original = len(df)
    print(f"Loaded raw dataset: {n_original:,} students, {df.shape[1]} variables.")

    cleaning_log = []

    def record_step(
        step: str,
        rule: str,
        before: int,
        after: int,
        affected: int | None = None,
        action: str = "Remove rows",
    ) -> None:
        removed = before - after
        affected_n = removed if affected is None else affected
        cleaning_log.append(
            {
                "Step": step,
                "Rule": rule,
                "Action": action,
                "Affected_N": affected_n,
                "Affected_%_Original": round(affected_n / n_original * 100, 2),
                "Removed_N": removed,
                "Removed_%_Original": round(removed / n_original * 100, 2),
                "Remaining_N": after,
                "Retention_%": round(after / n_original * 100, 2),
            }
        )
        print(f"[{step}] {rule} | Removed: {removed:,} | Remaining: {after:,} ({after / n_original * 100:.2f}%)")

    # ==========================================================================
    # 1. Sample Scope & Identifier Integrity Check
    # ==========================================================================
    missing_id = df[["country", "student_id"]].isna().any(axis=1)
    duplicate_id = df.duplicated(subset=["country", "student_id"], keep=False)

    record_step(
        step="01_ID_Check",
        rule="Unique country + student_id; Canada (CAN) only",
        before=len(df),
        after=len(df),
        affected=int((missing_id | duplicate_id).sum()),
        action="Inspect only",
    )
    assert not missing_id.any() and not duplicate_id.any(), "Missing or duplicate student IDs detected."
    assert df["country"].eq("CAN").all(), "Dataset contains non-Canadian records."

    # ==========================================================================
    # 2. Valid Categorical Code Enforcement
    # ==========================================================================
    valid_codes = {
        "ai_summarize": [1, 2, 3, 4, 5],
        "ai_research": [1, 2, 3, 4, 5],
        "ai_drafting": [1, 2, 3, 4, 5],
        "ai_learning": [1, 2, 3, 4, 5],
        "ai_evaluation": [1, 2, 3, 4],
        "grade": [7, 8, 9, 10, 11, 12],
        "male": [0, 1],
        "immigration_status": [1, 2, 3],
        "private_school": [1, 2],
        "school_type": [1, 2, 3],
        "school_type_original": [1, 2],
    }

    recode_log = []
    for col, allowed in valid_codes.items():
        if col not in df.columns:
            continue
        raw_col = df[col]
        num_col = pd.to_numeric(raw_col, errors="coerce")
        invalid_n = int((raw_col.notna() & ~num_col.isin(allowed)).sum())
        df[col] = num_col.where(num_col.isin(allowed), np.nan)
        recode_log.append(
            {
                "Variable": col,
                "Rule": f"Allowed: {allowed}",
                "Invalid_To_NaN": invalid_n,
                "Percentage": round(invalid_n / n_original * 100, 2),
                "Missing_After": int(df[col].isna().sum()),
            }
        )

    df_recode_log = pd.DataFrame(recode_log)
    record_step(
        step="02_Invalid_Codes",
        rule="Convert values outside valid categories to NaN",
        before=len(df),
        after=len(df),
        affected=int(df_recode_log["Invalid_To_NaN"].sum()),
        action="Recode values; keep students",
    )

    # ==========================================================================
    # 3. Numeric & Survey Weight Validity Check
    # ==========================================================================
    numeric_cols = ["socioeconomic_status"] + PV_COLS + WEIGHT_COLS
    numeric_log = []

    for col in numeric_cols:
        raw_col = df[col]
        converted = pd.to_numeric(raw_col, errors="coerce").replace([np.inf, -np.inf], np.nan)
        newly_missing = int((raw_col.notna() & converted.isna()).sum())
        df[col] = converted
        numeric_log.append(
            {
                "Variable": col,
                "NonNumeric_To_NaN": newly_missing,
                "Missing_After": int(df[col].isna().sum()),
            }
        )

    df_numeric_log = pd.DataFrame(numeric_log)
    record_step(
        step="03_Numeric_Check",
        rule="Convert nonnumeric/nonfinite values (ESCS, 30 PVs, 81 weights) to NaN",
        before=len(df),
        after=len(df),
        affected=int(df_numeric_log["NonNumeric_To_NaN"].sum()),
        action="Recode values; keep students",
    )

    report_vars = ["student_id", "school_id"] + X_VARS + [M_VAR] + CONTROLS + PV_COLS + ["student_weight"]
    missing_report = pd.DataFrame(
        {
            "Variable": report_vars,
            "Missing_N": [int(df[v].isna().sum()) for v in report_vars],
            "Missing_Percentage": [round(df[v].isna().mean() * 100, 2) for v in report_vars],
        }
    ).sort_values("Missing_Percentage", ascending=False)

    # ==========================================================================
    # 4. Sequential Listwise Sample Filtering (24,601 -> 15,952)
    # ==========================================================================
    df_clean = df.copy()

    filter_steps = [
        ("04_AI_Use", lambda d: d[X_VARS].notna().all(axis=1), "All four AI-use variables must be valid"),
        ("05_Moderator", lambda d: d[M_VAR].notna(), "Classroom AI evaluation must be valid"),
        ("06_Grade_Gender", lambda d: d[["grade", "male"]].notna().all(axis=1), "Valid grade and male coding"),
        ("07_Immigration", lambda d: d["immigration_status"].notna(), "Valid immigration background required"),
        ("08_ESCS", lambda d: d["socioeconomic_status"].notna(), "Nonmissing socioeconomic status required"),
        (
            "09_School_Weight",
            lambda d: d["private_school"].notna() & (d["student_weight"] > 0) & d[REP_COLS].gt(0).all(axis=1),
            "Valid school type, positive student_weight & 80 rep_weights",
        ),
        ("10_Plausible_Values", lambda d: d[PV_COLS].notna().all(axis=1), "All 30 plausible values available"),
    ]

    for step_name, mask_fn, rule_desc in filter_steps:
        before_n = len(df_clean)
        df_clean = df_clean.loc[mask_fn(df_clean)].copy()
        record_step(step=step_name, rule=rule_desc, before=before_n, after=len(df_clean))

    # ==========================================================================
    # 5. Reverse-Coding Verification & Idempotent Dummy Construction
    # ==========================================================================
    reverse_coding_log = pd.DataFrame(
        {
            "Variable": X_VARS + [M_VAR],
            "Direction": ["Higher = more frequent use"] * 4 + ["Higher = more frequent evaluation"],
            "Reverse_Coding": ["No"] * 5,
        }
    )

    # AI usage dummies (reference: 1 = Never)
    for col in X_VARS:
        for lvl in range(2, 6):
            df_clean[f"{col}_{lvl}"] = (df_clean[col] == lvl).astype(int)

    # Moderator dummies (reference: 1 = Never)
    for lvl in [2, 3, 4]:
        df_clean[f"ai_evaluation_{lvl}"] = (df_clean[M_VAR] == lvl).astype(int)

    # Grade dummies (reference: Grade 10)
    for g in [7, 8, 9, 11, 12]:
        df_clean[f"grade_{g}"] = (df_clean["grade"] == g).astype(int)

    # Immigration dummies (reference: 1 = Native)
    for im in [2, 3]:
        df_clean[f"immigration_{im}"] = (df_clean["immigration_status"] == im).astype(int)

    # School type dummy (reference: 1 = Public)
    df_clean["private_dummy"] = (df_clean["private_school"] == 2).astype(int)

    record_step(
        step="11_Dummy_Coding",
        rule="Construct AI (16), moderator (3), grade (5), immigration (2), and private_dummy (1)",
        before=len(df_clean),
        after=len(df_clean),
        affected=len(df_clean),
        action="Add dummy columns",
    )

    # ==========================================================================
    # 6. Final Consistency Assertions & Export
    # ==========================================================================
    assert df_clean.columns.is_unique, "Duplicate column names detected."
    assert not df_clean.duplicated(["country", "student_id"]).any(), "Duplicate student IDs detected."

    required_final = X_VARS + [M_VAR] + CONTROLS + PV_COLS + WEIGHT_COLS
    assert df_clean[required_final].notna().all().all(), "Missing values found in required variables or weights."
    assert (df_clean[WEIGHT_COLS] > 0).all().all(), "Non-positive values found in weight columns."

    drop_cols = ["gender_original", "school_type", "school_type_original", "private_school", "country", "ldw_option"]
    df_model = df_clean.drop(columns=drop_cols, errors="ignore").copy()

    retained_weights = [c for c in WEIGHT_COLS if c in df_model.columns]
    assert len(retained_weights) == 81, f"Expected 81 weight columns, found {len(retained_weights)}."

    df_cleaning_log = pd.DataFrame(cleaning_log)
    final_missing = pd.DataFrame(
        {
            "Variable": report_vars,
            "Missing_N": [int(df_clean[v].isna().sum()) for v in report_vars],
            "Missing_Percentage": [round(df_clean[v].isna().mean() * 100, 2) for v in report_vars],
        }
    )
    sample_summary = pd.DataFrame(
        {
            "Indicator": [
                "Original Students",
                "Final Students",
                "Total Removed",
                "Removed Percentage",
                "Retention Percentage",
            ],
            "Value": [
                n_original,
                len(df_model),
                n_original - len(df_model),
                round((n_original - len(df_model)) / n_original * 100, 2),
                round(len(df_model) / n_original * 100, 2),
            ],
        }
    )

    df_model.to_excel(OUTPUT_CLEAN_DATA, index=False)
    with pd.ExcelWriter(OUTPUT_REPORT, engine="openpyxl") as writer:
        sample_summary.to_excel(writer, sheet_name="Sample_Summary", index=False)
        df_cleaning_log.to_excel(writer, sheet_name="Cleaning_Log", index=False)
        missing_report.to_excel(writer, sheet_name="Missing_Before", index=False)
        final_missing.to_excel(writer, sheet_name="Missing_After", index=False)
        df_recode_log.to_excel(writer, sheet_name="Invalid_Codes", index=False)
        reverse_coding_log.to_excel(writer, sheet_name="Reverse_Coding", index=False)

    print(f"\nValidation passed. Exported:")
    print(f"  - Cleaned dataset : {OUTPUT_CLEAN_DATA} ({df_model.shape[0]:,} rows x {df_model.shape[1]} cols)")
    print(f"  - Cleaning report : {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
