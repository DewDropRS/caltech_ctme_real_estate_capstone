# main.py
# Caltech Center for Technology & Management Education
# Data Science Program - Real estate capstone
# Entry point for the real estate capstone pipeline.
# Run this file to execute the full analysis from data loading to model evaluation.

import pandas as pd

from config import *
from src.data_loader import load_data, load_raw
from src.eda_raw import run_raw_eda
from src.eda_clean import run_clean_eda
from src.features import engineer_features
from src.factor_analysis import run_factor_analysis
from src.model import train_and_evaluate, run_state_models


def main():
    """
    Executes the capstone pipeline from data loading to model evaluation
    """
    # initialize findings output data
    findings = []

    # Step 1: Load raw data
    raw_df = load_raw(TRAIN_DATA_PATH)

    # Step 2: EDA on raw data to justify cleaning decisions
    run_raw_eda(raw_df, findings)

    # Step 3: Clean data based on findings
    train_df, test_df = load_data()
    print(f"Training data shape: {train_df.shape} | Test data shape: {test_df.shape}")

    # Step 4: Feature engineering
    train_df = engineer_features(train_df)
    test_df = engineer_features(test_df)

    # Step 5: Export visualization ready data for Tableau/Sigma
    train_df.to_csv(VIZ_EXPORT_PATH)
    print(f"Visualization ready data exported to {VIZ_EXPORT_PATH}")

    # Step 6: EDA on cleaned and derived data
    run_clean_eda(train_df, findings)

    # Step 7: Factor Analysis
    train_factors_df, test_factors_df = run_factor_analysis(train_df, test_df, findings)

    # Step 8: Linear Regression Model
    train_and_evaluate(train_factors_df, test_factors_df, train_df, test_df, findings)
    state_model_stats_df = run_state_models(train_factors_df, test_factors_df, train_df, test_df, findings) # noqa

    # Final step: Save all findings to single CSV
    findings_df = pd.DataFrame(findings)
    findings_df.to_csv(FINDINGS_PATH, index=False)
    print(f"All findings saved to {FINDINGS_PATH}")
    print("\n--- Pipeline complete ---")
# Only runs main() when this file is executed directly.
# Prevents main() from running if this file is imported by another file.
if __name__ == "__main__":
    main()