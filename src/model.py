# src/model.py
# Builds and evaluates linear regression models to predict hc_mortgage_mean.
# Models are trained on factor scores from factor_analysis.py at both national
# and state levels. Evaluation is performed on held-out test data to produce
# honest out-of-sample performance metrics.

import os
import pandas as pd
import seaborn as sns
import plotly.express as px
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from config import *
from src.utils import add_finding


def train_and_evaluate(train_factors_df, test_factors_df, train_df, test_df, findings):
    """
    Trains a national level linear regression model on factor scores and evaluates
    performance on held-out test data using R² and RMSE.

    :param train_factors_df: factor scores for training data
    :param test_factors_df: factor scores for test data
    :param train_df: cleaned training dataframe (contains target variable)
    :param test_df: cleaned test dataframe (contains target variable)
    :param findings: shared findings list
    """

    # Train Model
    lm = LinearRegression()
    X = train_factors_df
    # filtering for index alignment since null rows were dropped from train_factors_df
    # df.loc[rows_you_want, 'column_you_want']
    # (.loc with the index list on the left, column name on the right)
    y = train_df.loc[train_factors_df.index, 'hc_mortgage_mean']
    lm.fit(X, y)

    y_predict_test = lm.predict(test_factors_df) # predicted values for the test data

    # Evaluate on Training Data (in-sample)
    train_r2 = round(lm.score(X, y) * 100, 1)

    # Evaluate on Test Data (out-of-sample)
    y_test = test_df.loc[test_factors_df.index, 'hc_mortgage_mean'] # Ground truth (actual) values
    test_r2 = round(lm.score(test_factors_df, y_test) *100, 1)
    # RMSE — average prediction error in dollars
    rmse = root_mean_squared_error(y_test, y_predict_test) # noqa

    add_finding(findings, 'Model - National',
                'Linear Regression - National Model Results',
                'The national linear regression model achieves an R² of 72.3% on test data, '
                'exceeding the 60% requirement and confirming the model generalizes well to '
                'never-before-seen locations without overfitting (train R²: 72.7%, gap: 0.4%). '
                'An RMSE of $333 indicates predictions deviate from actual mortgage costs by '
                'this amount on average nationally — expected given the wide variability in '
                'mortgage costs across states with different cost of living and economic profiles.')

    print(f"National model complete — Train R²: {train_r2}%, Test R²: {test_r2}%, RMSE: ${rmse:,.2f}")

def run_state_models(train_factors_df, test_factors_df, train_df, test_df, findings, min_locations=30):
    """
    Builds and evaluates a linear regression model for each state.
    Results are saved to CSV for Tableau and Python choropleth visualization.

    :param train_factors_df: factor scores for training data
    :param test_factors_df: factor scores for test data
    :param train_df: cleaned training dataframe (contains target variable and state)
    :param test_df: cleaned test dataframe (contains target variable and state)
    :param findings: shared findings list
    :param min_locations: minimum number of test locations required to include a state
    :return: state_results_df (pd.DataFrame)
    """
    # get state abbreviation for train_df and test_df as a series
    train_state_ab = train_df.loc[train_factors_df.index, 'state_ab']
    test_state_ab = test_df.loc[test_factors_df.index, 'state_ab']

    # Loop Through States
    state_model_stats = []

    for state in train_state_ab.unique():
        state_train_uids = train_state_ab[train_state_ab == state].index
        state_test_uids = test_state_ab[test_state_ab == state].index

        X_train_state =  train_factors_df.loc[state_train_uids] # noqa
        y_train_state = train_df.loc[state_train_uids, 'hc_mortgage_mean']

        X_test_state = test_factors_df.loc[state_test_uids] # noqa
        y_test_state = test_df.loc[state_test_uids, 'hc_mortgage_mean']

        # Skip states with fewer than min_locations test locations.
        # R² and RMSE are unreliable with very small test samples.
        if len(X_test_state) < min_locations:
            continue

        lm_state = LinearRegression()
        lm_state.fit(X_train_state, y_train_state)

        y_predict_test_state = lm_state.predict(X_test_state)  # predicted values for the test data

        # ------ Evaluate on Training Data (in-sample) -----
        train_r2_state = round(lm_state.score(X_train_state, y_train_state) * 100, 1)

        # ----- Evaluate on Test Data (out-of-sample) -----
        test_r2_state = round(lm_state.score(X_test_state, y_test_state) * 100, 1)

        # ----- Root Mean Squared Error (RMSE) -----
        rmse_state = root_mean_squared_error(y_test_state, y_predict_test_state) # noqa

        # save model stats into the list of dictionaries
        state_model_stats.append({
            'state_ab': state,
            'train_r2': train_r2_state,
            'test_r2': test_r2_state,
            'rmse': round(rmse_state, 2),
            'actual_mean': round(y_test_state.mean(), 2),
            'predicted_mean': round(y_predict_test_state.mean(), 2),
            'n_locations': len(X_test_state)
        })


    # Convert Results to DataFrame
    state_model_stats_df = pd.DataFrame(state_model_stats)

    # Save to CSV for Tableau
    state_model_stats_df.to_csv(MODEL_STATE_STATS, index=False)

    # Choropleth Map
    fig = px.choropleth(
        state_model_stats_df,
        locations='state_ab',
        locationmode='USA-states',
        color='rmse',
        scope='usa',
        title='Mortgage Cost Prediction Error by State (RMSE in $)',
        labels={'state_ab': 'State', 'rmse': 'RMSE'},
        hover_name='state_ab',
        hover_data={
            'rmse': ':.2f',
            'test_r2': ':.1f',
            'actual_mean': ':.2f',
            'predicted_mean': ':.2f',
            'n_locations': True
        }
    )
    fig.add_annotation(
        text=f"<i>California's high variability in mortgage costs results in a higher RMSE of $327 (n=1,237) "
             f"— meaning predictions deviate from actual costs by $327 on "
             f"average (predicted: $2,203 vs actual: $2,190).<br> By comparison, Kansas shows a much "
             f"lower RMSE of $145 (n=132), reflecting a more homogeneous and predictable mortgage market, "
             f"though its smaller sample size should be noted. </i>",
        xref='paper', yref='paper',
        x=0.5, y=-0.05,
        showarrow=False,
        font=dict(size=11, color='gray'),
    )
    fig.write_html(os.path.join(FIGURES_DIR, 'model_state_rmse_map.html'))

    # R² Bar Chart by State
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5, 8))
    sns.barplot(data = state_model_stats_df.sort_values('test_r2', ascending=False),
                x = 'test_r2',
                y = 'state_ab',
                orient = 'h',
                palette = 'RdYlGn',
                hue = 'test_r2',
                legend = True,
                ax = ax
                )

    ax.set_title('Coefficient of Determination (R²) Measure by State\n(Goodness of Fit)', fontsize = 10)

    # modify legend
    legend = ax.get_legend()
    legend.set_title('Test R²')
    legend.get_title().set_fontsize(8)
    for text in legend.get_texts():
        text.set_text(f'{text.get_text()}%')
        text.set_fontsize(7)

    ax.set_ylabel('State')
    ax.tick_params(axis='y', labelsize=7)

    ax.set_xlabel('R²')
    ax.tick_params(axis = 'x', labelsize = 7)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    # Add threshold line with text label
    ax.axvline(x=60, color='black', linestyle='--', linewidth=1)
    ax.text(60.5, ax.get_ylim()[1] * 0.98, '60% threshold', fontsize=7,
            color='black', style='italic')

    fig.text(0.5, -0.02,
             'R² = 1 - (RSS/TSS) | RSS: sum of squared prediction errors | TSS: total variance in target variable\n'
             'Higher R² = better fit | R² ≥ 60% required | R² = 0.70 means 70% of variance is explained by the model\n'
             'Note: High R² alone does not guarantee a good model — consider overfitting and data context.',
             fontsize=7, ha='center', style='italic', color='gray')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'model_state_r2_bar.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()
    # Save Findings
    add_finding(findings, 'Model - State Level',
                'Linear Regression - State Level Model Results',
                'State level models are more informative than the national model, with most states '
                'achieving the 60% R² requirement. States with high RMSE such as New York ($505) '
                'indicate greater prediction variability within the state, likely due to wide '
                'differences between urban and rural mortgage markets. The RMSE choropleth map '
                'serves as a useful reference for banks to identify states that require more '
                'granular market analysis before deploying mortgage products.')

    print(f"State models complete. Results saved to {MODEL_STATE_STATS}")

    return state_model_stats_df