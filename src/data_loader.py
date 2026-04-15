# src/data_loader.py
# Loading and cleaning the raw data into an analysis-ready dataframe

import pandas as pd
from config import *


def load_raw(filepath):
    """
    Loads raw CSV file without any cleaning for use in raw data exploration.
    Results are used to justify cleaning decisions made in load_and_clean().

    :param filepath: path to the CSV file to load
    :return: raw uncleaned dataframe (pd.DataFrame)
    """

    # Load raw data as-is
    df = pd.read_csv(filepath)
    print(f"Raw data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def load_and_clean(filepath):
    """
    Loads and cleans a CSV file — removes duplicates, drops unusable columns,
    excludes rows missing the target variable, and sets UID as the index.

    :param filepath: path to the CSV file to load
    :return: cleaned dataframe (pd.DataFrame)
    """

    # LOAD
    df = pd.read_csv(filepath)

    # REMOVE DUPLICATES
    # Remove duplicate rows — keep first occurrence, drop all subsequent copies.
    # inplace=True modifies the dataframe directly without needing reassignment.
    df.drop_duplicates(inplace=True)

    # SET INDEX
    # Set UID as index — confirmed unique after deduplication, serves as primary key.
    df.set_index('UID', inplace=True)

    # DROP UNUSABLE COLUMNS
    # BLOCKID: null across all rows — see outputs/reports/project_findings.csv for justification
    # SUMLEVEL: constant value of 140 across all rows — see outputs/reports/project_findings.csv
    df.drop(columns = ['BLOCKID', 'SUMLEVEL'], inplace=True)

    # Drop rows that are missing our target variable: hc_mortgage_mean
    # The model will not be able to train on those rows.
    # 573 rows are missing hc_mortgage_mean and related fields — dropping these rows.
    df.dropna(subset=['hc_mortgage_mean'], inplace=True)

    print(f"Clean dataframe shape: {df.shape}")
    return df


def load_data():
    """
    Loads and cleans train and test datasets.
    :returns:
        train_df (pd.DataFrame): cleaned training data
        test_df (pd.DataFrame): cleaned test data
    """
    print("\n--- Loading Training Data ---")
    train_df = load_and_clean(TRAIN_DATA_PATH)

    print("\n--- Loading Test Data ---")
    test_df = load_and_clean(TEST_DATA_PATH)

    return train_df, test_df