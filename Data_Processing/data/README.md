# Data Directory

Raw and processed PISA 2025 Excel files exceed GitHub's 25 MB file size limit and are excluded via `.gitignore`.

## 1. Raw Data Source
- **Dataset**: OECD PISA 2025 Database (`CY09_MS_STU_PUF`, Canada subset, `N = 24,601`)
- **Official Portal**: https://www.oecd.org/en/data/datasets/pisa-2025-database.html
- **Expected Raw File**: Place the renamed Canadian student file as `data/raw/Canada_Renamed.xlsx` before running `scripts/01_data_cleaning.py`.

## 2. Cleaned Analytical Dataset Interface (`01_data_cleaning.py` Output)
Running `python scripts/01_data_cleaning.py` outputs `data/processed/Canada_Cleaned_With_Weights.xlsx` (`N = 15,952`, 149 columns) for `02_eda_diagnostics.py`, `03_main_regression.py`, and `04_moderation_analysis.py`:
- **Predictors (X, reference = `1 = Never`)**: `ai_summarize`, `ai_research`, `ai_drafting`, `ai_learning` + 16 dummies (`*_2` to `*_5`).
- **Moderator (M, reference = `1 = Never`)**: `ai_evaluation` + 3 dummies (`ai_evaluation_2` to `ai_evaluation_4`).
- **Outcomes (Y)**: `math_pv1`–`math_pv10`, `reading_pv1`–`reading_pv10`, `cmps_pv1`–`cmps_pv10`.
- **Controls (C)**: `male` (0/1), `socioeconomic_status` (ESCS, continuous), `grade_7/8/9/11/12` (ref = Grade 10), `immigration_2/3` (ref = Native), `private_dummy` (ref = Public).
- **Survey Weights (81 columns)**: `student_weight` (`W_FSTUWT`) + `rep_weight1`–`rep_weight80` (Fay-BRR replicate weights).
