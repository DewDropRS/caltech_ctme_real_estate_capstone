# src/features.py
# Feature engineering for the real estate capstone project.
# Adds derived columns to the cleaned dataframe that are used in EDA and modeling.
# Input: cleaned dataframe from data_loader.py
# Output: enriched dataframe with additional derived columns

import pandas as pd


def engineer_features(df):
    """
    Adds derived columns.
    :param df: cleaned dataframe from load_and_clean() (pd.DataFrame)
    :return: enriched dataframe with derived columns (pd.DataFrame)
    """

    # Debt features
    # home_equity_second_mortgage-percent of houses with a second mortgage and home equity loan
    # P(A ∪ B) = P(A) + P(B) - P(A ∩ B)
    # to avoid inflating, the intersection needs to be subtracted from (second_mortgage + home_equity)
    df['bad_debt'] = df['second_mortgage'] + df['home_equity'] - df['home_equity_second_mortgage']
    df['second_mortgage_only'] = df['second_mortgage'] * (df['home_equity']==0)
    df['home_equity_only'] = df['home_equity'] * (df['second_mortgage']==0)
    df['both_mortgages'] = df['home_equity_second_mortgage'] * (df['second_mortgage'] > 0) * (df['home_equity'] > 0)

    # good_debt = total debt minus bad_debt (calculated above)
    df['good_debt'] = df['debt'] - df['bad_debt']

    # Income features
    # family_mean: income of related individuals living together (more stable, predictable)
    # hi_mean: income of ALL individuals under one roof, including non-family members
    # like roommates or boarders (less stable for long term mortgage obligations)
    # remaining_income = family_mean - hi_mean
    #   Positive: family income exceeds household income — more traditional family household,
    #           stable income, better mortgage candidate.
    #   Negative: household income exceeds family income — significant non-family income
    #           present, less reliable for long term mortgage obligations.
    df['remaining_income'] = df['family_mean'] - df['hi_mean']

    # Population features
    # population_density = people per square mile
    # ALand is measured in square meters by the U.S. Census Bureau.
    #
    # High density locations (e.g. New York, San Francisco):
    #   - Higher mortgage costs due to competition for limited housing
    #   - More potential customers but more competitive market
    #   - Higher price volatility and risk
    #
    # Low density locations:
    #   - Lower mortgage costs, more affordable housing
    #   - Less competition from other banks — potential white space opportunity
    #   - More stable, predictable prices
    #  Converting to square miles makes the density metric comparable to U.S. Census Bureau benchmarks:
    # < 500: rural, 500-1,000: suburban fringe, 1,000-2,553: suburban/urban, 2,553+: dense urban

    df['population_density'] = df['pop'] / (df['ALand'] / 2589988)

    # density_category (low/medium/high) will be added here after distribution analysis to configure cutoffs

    # Age features
    # derived median_age needs to be a weighted calculation since male and female populations vary across location.
    # Formula: ((male_pop * male_age_median) + (female_pop * female_age_median))
    #          / (male_pop + female_pop)
    df['median_age'] = ((df['male_pop'] * df['male_age_median']) + (df['female_pop'] * df['female_age_median'])) / \
                        (df['male_pop'] + df['female_pop'])

    # Population bins based on U.S. Census Bureau urban-rural classification.
    # Source: https://www.census.gov/programs-surveys/geography/guidance/geo-areas/urban-rural.html
    # Rural: 0-2,500 | Small Town: 2,500-5,000 | Suburban: 5,000-10,000 | Urban: 10,000+
    df['pop_bins'] = pd.cut(df['pop'],
        bins = [0, 2500, 5000, 10000, float('inf')],
        labels=['Rural', 'Small Town', 'Suburban', 'Urban'])

    # Rent as a percentage of income
    # rent as percentage of income = (annual rent / family income) * 100
    # rent_mean is monthly so multiply by 12 to annualize before dividing by family_mean
    df['rent_pct_income'] = (df['rent_mean'] * 12) / df['family_mean'] * 100

    print(f"Feature engineering complete. New shape: {df.shape}")

    return df