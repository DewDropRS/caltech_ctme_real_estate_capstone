# config.py
# Central configuration file for real estate capstone project
# Contains file paths, model parameters, and global settings

import os
import numpy as np
import random

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# File Paths
BASE_DIR =os.path.dirname(os.path.abspath(__file__))

# Input data
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
TRAIN_DATA_PATH = os.path.join(RAW_DATA_DIR, "train.csv")
TEST_DATA_PATH = os.path.join(RAW_DATA_DIR, "test.csv")

# Processed/intermediate data
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

# Export path for visualization data
VIZ_EXPORT_PATH = os.path.join(PROCESSED_DATA_DIR, 'viz_ready_train.csv')

# Outputs
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")

# Reports
REPORTS_DIR = os.path.join(OUTPUTS_DIR, 'reports')
FINDINGS_PATH = os.path.join(REPORTS_DIR, "project_findings.csv")
MODEL_STATE_STATS = os.path.join(REPORTS_DIR, "model_stats_by_state.csv")

# Create Output Directories
# Ensure all output directories exist before the pipeline runs.
# exist_ok=True prevents errors if the directory already exists.
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Factor analysis
FEATURES = ['family_mean', 'married', 'hs_degree', 'median_age',
            'pct_own', 'rent_pct_income', 'bad_debt', 'remaining_income']

# Model Parameters
# LinearRegression has no hyperparameters to tune
# Target variable and factor analysis settings are centralized here
TARGET_COLUMN = 'hc_mortgage_mean'
N_FACTORS = 4