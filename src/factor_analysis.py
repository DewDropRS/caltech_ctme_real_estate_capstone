# src/factor_analysis.py
# Performs factor analysis on cleaned and engineered training data.
# Reduces correlated features into a smaller set of uncorrelated latent factors.
# Factor loadings are saved to data/processed/ for interpretation and reference.
# A scree plot is saved to outputs/figures/ to justify the number of factors chosen.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis
from config import *
from src.utils import add_finding

# Features selected based on correlation heatmap analysis in eda_clean.py
# Dropped: divorced, home_equity, second_mortgage, population_density
# Reason: multicollinearity or weak predictive power — see correlation_matrix.csv


def run_factor_analysis(train_df, test_df, findings):
    """
    Runs factor analysis on training data and applies the same transformation
    to test data. Saves factor loadings and scree plot for reference.

    :param train_df: cleaned and engineered training dataframe
    :param test_df: cleaned and engineered test dataframe
    :param findings: project findings
    :return : tuple of (train_factors_df, test_factors_df)
    """

    # Feature Selection

    train_df_fa = train_df[FEATURES]
    test_df_fa = test_df[FEATURES]

    # Drop rows with nulls in selected features (~40 out of 26K rows)
    # dropna() drops any row with at least one null across the 8 selected features
    train_df_fa = train_df_fa.dropna()
    # Drop rows with null in test data too
    test_df_fa = test_df_fa.dropna()

    # Standardization
    # Standardize the features- mean 0, std 1
    scaler = StandardScaler()
    train_fitted = scaler.fit_transform(train_df_fa)
    test_transformed = scaler.transform(test_df_fa)

    # Note
    # fit_transform on train: learns mean and std from training data and scales it
    # transform only on test: applies the same mean and std learned from training data
    # Never fit on test data — this would cause data leakage

    # Scree Plot
    # The scree plot shows the variance explained by each potential factor.
    # Factor analysis for each possible number of factors.
    # How much variance does each explain?

    variance_explained = []
    for n in range(1, len(FEATURES)+1):
        fa = FactorAnalysis(n_components=n, random_state=RANDOM_SEED)
        fa.fit(train_fitted)
        # variance explained = total variance - noise variance
        variance_explained.append(np.sum(1 - fa.noise_variance_))
    fig, ax=plt.subplots(ncols=1,nrows=1,figsize=(10,10))
    ax.plot(range(1, len(FEATURES) + 1), variance_explained, marker = 'o' )
    ax.set_title("Potential Factors Variance Explained - Scree Plot")
    ax.set_xlabel("Number of Factors")
    ax.set_ylabel("Variance Explained")
    ax.axvline(x=4, color='red', linestyle='--', label='Chosen factors (4)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fa_variance_explained_scree_plot.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()
    add_finding(findings, 'Factor Analysis',
                'Scree Plot - Number of Factors Selected',
                'The scree plot shows that variance explained increases dramatically from 1 to 4 factors '
                'then starts to level off. Adding more than 4 factors gives diminishing returns and would '
                'overcomplicate the model. The elbow at 4 latent (unobserved) factors captures most of the variance across '
                'the 8 input features without unnecessary complexity.')
    # Factor Analysis
    # https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.FactorAnalysis.html    # max_iter=1000 sets the maximum number of iterations for the EM algorithm.
    # The algorithm stops when the solution converges or hits this limit.
    # 500 iterations caused a ConvergenceWarning — increased to 1000 to ensure convergence.
    # A ConvergenceWarning means the solution may not be optimal — increase max_iter if seen.
    fa = FactorAnalysis(n_components=N_FACTORS, random_state = RANDOM_SEED,  rotation='varimax', max_iter=1000)
    x_transformed= fa.fit_transform(train_fitted)
    # convert to dataframe
    # train_factors_df is a dataframe where:
    # - Each row represents a census tract location
    # - Each column represents one of the 4 latent factors (Factor1-Factor4)
    # - Each value is the factor score for that location on that factor
    # - Factor scores are standardized (roughly -2 to +2) — higher scores indicate
    #   stronger presence of that factor's underlying concept in that location
    # - These 4 factor scores replace the original 8 features as model inputs,
    #   eliminating multicollinearity while preserving the key patterns in the data
    train_factors_df = pd.DataFrame(x_transformed
                                    , columns = ['Factor1', 'Factor2', 'Factor3', 'Factor4'] # latent factors
                                    , index=train_df_fa.index  # preserve original UID index
                                    )
    # Factor Loadings
    # Factor loadings show how much each original feature contributes to each factor.
    # Variables with the highest absolute values are the primary drivers of that factor.
    # Used to interpret and name each latent factor.
    # Factor loadings are calculated first, then used to determine meaningful factor names
    loadings = pd.DataFrame(fa.components_
                            , index=["Factor1", "Factor2", "Factor3", "Factor4"]
                            , columns=train_df_fa.columns).T
    # Factor names determined by analyzing the primary drivers in each factor's loadings
    # See data/processed/factor_loadings.csv for full reference
    factor_names = ['Age Profile', 'Affluent but Indebted',
                    'Financial Cushion', 'Ownership vs Renting']
    train_factors_df.columns = factor_names
    loadings_path = os.path.join(PROCESSED_DATA_DIR, 'factor_loadings.csv')
    loadings.to_csv(loadings_path)

    # Loadings plot
    factor_labels = ['F1 - Age Profile',
                     'F2 - Affluent but Indebted',
                     'F3 - Financial Cushion',
                     'F4 - Ownership vs Renting']
    fig, ax=plt.subplots(ncols=1,nrows=1,figsize=(15,5))
    ax.set_title("Factor Loadings")
    ax.set_ylabel("loading")
    ax.set_xlabel("Factor")
    ax.plot(loadings)
    ax.legend(factor_labels)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fa_factor_loadings_line.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()

    # Apply to test data using the same fitted factor analysis (fa) that was used for train
    test_transformed_fa = fa.transform(test_transformed)
    test_factors_df = pd.DataFrame(test_transformed_fa
                                   , columns=factor_names
                                   , index = test_df_fa.index # preserve original UID index
                                   )

    add_finding(findings, 'Factor Analysis',
                'Factor Interpretation',
                'Analyzing the loadings and identifying the primary drivers for each factor: '
                'Factor 1 - Age Profile (median_age dominant at 0.91), '
                'Factor 2 - Affluent but Indebted (family_mean 0.89, hs_degree 0.57, bad_debt 0.54), '
                'Factor 3 - Financial Cushion (remaining_income 0.81, rent_pct_income 0.58), '
                'Factor 4 - Ownership vs Renting (pct_own 0.73, married 0.63, rent_pct_income 0.61).')

    print(f"Factor analysis complete.\nLoadings saved to {loadings_path}")

    return train_factors_df, test_factors_df