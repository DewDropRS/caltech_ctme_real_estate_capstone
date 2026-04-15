# src/eda_clean.py
# Exploratory data analysis on cleaned and feature-engineered data.
# Findings are appended to the shared findings list for export in main.py.
# Charts are saved to outputs/figures/

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from config import *
from src.utils import add_finding


def thousands_formatter(x, pos, prefix='$'):
    """
    Formats large numbers as abbreviated values for chart axis labels.
    Used with matplotlib FuncFormatter to display values like 50000 as $50K.

    :param x: the numeric value to format
    :param pos: tick position (required by FuncFormatter, not used directly)
    :param prefix: prefix to prepend to the formatted value (default: '$')
    :return: formatted string (e.g. '$50K', '2K', '$500')
    """

    if x >= 1000:
        return f'{prefix}{x/1000:.0f}K'
    return f'{prefix}{x:.0f}'


def run_clean_eda(df, findings):
    """
    Performs exploratory data analysis on the cleaned and enriched dataframe.
    Saves findings to CSV and charts to outputs/figures/.

    :param df: cleaned and feature-engineered training dataframe (pd.DataFrame)
    :param findings: shared findings list

    """

    # Debt Analysis
    # The bank wants locations where homeownership is established(pct_own > 10 %)
    # but households still have financial capacity and equity available
    # (second_mortgage < 50 %), meaning there's a real market opportunity without
    # excessive risk

    # Filter for locations where:
    # pct_own > 10%: meaningful homeownership exists — viable mortgage market
    # second_mortgage < 50%: households are not overly-leveraged

    top_2500 = (df[['place', 'pct_own', 'second_mortgage', 'lat', 'lng']]
                [(df['pct_own'] > 0.1) & (df['second_mortgage'] < 0.5)]
                .sort_values(by='second_mortgage', ascending=False)
                .head(2500))

    fig, axs=plt.subplots(ncols=1,nrows=1,figsize=(10,10))
    sns.histplot(data=top_2500, x='pct_own', ax=axs)
    axs.set_title("Percent Ownership Distribution")
    axs.set_xlabel("Percent Ownership")
    axs.set_ylabel("Count")

    plt.savefig(os.path.join(FIGURES_DIR, 'eda_percent_ownership_distribution.png')
                , dpi=150
                , bbox_inches='tight'  # prevents labels from getting cut off
                )
    plt.close()

    add_finding(findings,
                'EDA - Clean',
                'Ownership concentration in top 2500 locations',
                'Of the top 2,500 locations, 50.1% have ownership rates >= 60%,'
                                'suggesting that many markets are already mature.'
                                'These rates can aid in prioritizing the markets where'
                                'white space opportunity is higher.'
                )

    # top_2500 geo map
    fig = go.Figure(data=go.Scattergeo(
        lat = top_2500['lat'],
        lon = top_2500['lng'],
        text = top_2500['place'] + ' (SM:' + (top_2500['second_mortgage']*100).round(1).astype(str) + '%)',
        mode = 'markers',
        marker = dict(
            size = 10,
            color = 'blue'
        )
    ))
    fig.update_layout(
        title = 'Top 2500 locations where Percent Ownership > 10% & Second Mortgage (SM) < 50%',
        geo_scope = 'usa'
    )
    fig.write_html(os.path.join(FIGURES_DIR, 'eda_top_2500_locations_map.html'))

    # Good debt vs bad debt
    # good debt means: more disposable income, more capacity to take on a mortgage,
    # and lower default risk
    plt.pie([df['good_debt'].sum(),df['bad_debt'].sum()]
            , labels=['Good Debt', 'Bad Debt']
            , autopct='%0.1f%%'
            , colors=sns.color_palette('husl', n_colors=3))
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_good_bad_debt_pie.png')
                , dpi=150
                , bbox_inches='tight'  # prevents labels from getting cut off
                )
    plt.close()
    add_finding(findings,
                'EDA - Clean',
                'Overall good debt proportion',
                '83% of locations in the training data carry good debt, '
              'indicating most households have manageable debt obligations, '
              'more disposable income, and lower default risk, '
              'making them potentially viable mortgage markets for the bank.'
                )

    plt.pie([df['second_mortgage_only'].sum(), df['home_equity_only'].sum(), df['both_mortgages'].sum()]
            , labels = ['Second Mortgage Only', 'Home Equity Only', 'Both']
            , autopct='%0.1f%%'
            , colors=sns.color_palette('husl', n_colors=3))
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_bad_debt_composition_pie.png')
                , dpi=150
                , bbox_inches='tight' # prevents labels from getting cut off
                )
    plt.close()

    add_finding(findings,
                'EDA - Clean',
                'Bad Debt Composition',
                'The majority of bad debt (71%) is attributed to locations where households '
                'carry both a second mortgage and a home equity loan. '
                'These households are already highly leveraged with limited disposable income '
                'and represent a higher default risk for the bank.')

    # Comparison of cities
    # Dynamically select top 5 cities by frequency — no hardcoding needed
    top_5_cities = df['city'].value_counts().head(5).index.tolist()
    df_cities = df[df['city'].isin(top_5_cities)]
    fig, axes = plt.subplots(ncols=2, nrows=2, figsize=(14, 10))

    sns.boxplot(y='second_mortgage', x='city', data=df_cities, ax=axes[0, 0], palette='muted', hue = 'city', legend = False)
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].set_title('Second Mortgage Distribution by City')

    sns.boxplot(y='home_equity', x='city', data=df_cities, ax=axes[0, 1], palette='muted', hue = 'city', legend = False)
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].set_title('Home Equity Distribution by City')

    sns.boxplot(y='good_debt', x='city', data=df_cities, ax=axes[1, 0], palette='muted', hue = 'city', legend = False)
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].set_title('Good Debt Distribution by City')

    sns.boxplot(y='bad_debt', x='city', data=df_cities, ax=axes[1, 1], palette='muted', hue = 'city', legend = False)
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].set_title('Bad Debt Distribution by City')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_debt_distribution_by_city.png')
                , dpi=150
                , bbox_inches='tight'  # prevents labels from getting cut off
                )
    plt.close()
    add_finding(findings,
                'EDA - Clean',
                'Los Angeles debt variability',
                'Los Angeles shows the largest IQR across all debt metrics, '
                'indicating greater variability in debt patterns compared to other top cities. '
                'Its neighborhoods differ significantly in economic profile suggesting the '
                'bank should apply neighborhood-level strategies rather than treating LA as '
                'a single market.'
              )

    # Income Distribution
    # Side-by-side income distribution charts for comparison of family income,
    # household income, and remaining income
    fig, axes = plt.subplots(ncols=2, nrows=1, figsize=(15, 5), sharey = True)

    # family income - Multiple incomes under one family.
    sns.histplot(x=df['family_mean'], ax=axes[0], stat = 'density')
    axes[0].xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: thousands_formatter(x, pos, prefix='$')))
    axes[0].set_title('Family Income Mean')
    axes[0].axvline(x=df['family_mean'].mean(), color='red', linestyle='--',
                    label=f'Mean: ${df["family_mean"].mean() / 1000:.0f}K')
    axes[0].axvline(x=df['family_mean'].median(), color='green', linestyle='--',
                    label=f'Median: ${df["family_mean"].median() / 1000:.0f}K')
    axes[0].legend()

    # household income - all income under one address
    sns.histplot(x=df['hi_mean'], ax=axes[1], stat = 'density')
    axes[1].xaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    axes[1].set_title('Household Income Mean')
    axes[1].axvline(x=df['family_mean'].mean(), color='red', linestyle='--',
                    label=f'Mean: ${df["family_mean"].mean() / 1000:.0f}K')
    axes[1].axvline(x=df['family_mean'].median(), color='green', linestyle='--',
                    label=f'Median: ${df["family_mean"].median() / 1000:.0f}K')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_family_household_income_distribution.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()

    add_finding(findings,
                'EDA - Clean',
                'Family and Household Income Distribution',
                'Family and household income means share similar right-skewed distributions, '
                'with the bulk of locations concentrated below $73K. Locations above the mean '
                'of ~$73K represent moderate to high income markets and are the most attractive '
                'mortgage targets for the bank. However, these locations represent a smaller pool, '
                'meaning increased competition from other banks vying for the same markets.')

    # remaining_income = family_mean - hi_mean
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5, 5))
    sns.histplot(x=df['remaining_income'], ax=ax, stat = 'percent')
    ax.xaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    ax.set_xlim(-60000, 60000)
    ax.yaxis.set_major_formatter(plt.ScalarFormatter())
    ax.ticklabel_format(style='plain', axis='y')
    ax.set_title('Remaining Income Mean')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_remaining_income_distribution.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()

    add_finding(findings,
                'EDA - Clean',
                'Remaining Income Distribution',
                'The majority of regions have very limited disposable income between $0K-$15K, '
                'meaning most households have limited capacity to take on a new mortgage. '
                'Some regions show negative remaining income where household income exceeds '
                'family income, suggesting non-family members are contributing to household income. '
                'Banks want to avoid these regions as they are not always stable and could be '
                'riskier to take on as mortgage customers.')

    # Population density
    fig, axes = plt.subplots(ncols = 2, nrows = 1, figsize = (14,6))
    density_90th = df['population_density'].quantile(0.90)
    # Left - histogram of population_density
    sns.histplot(x=df['population_density'], ax=axes[0], stat = 'percent')
    # Automatically generate n tick marks
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=12))
    axes[0].set_xlim(0, density_90th)
    axes[0].set_title('Population Density Distribution')
    axes[0].xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: thousands_formatter(x, pos, prefix='')))
    axes[0].axvline(x=500, color='red', linestyle='--', label='Suburban fringe (500)')
    axes[0].axvline(x=1000, color='orange', linestyle='--', label='Urban core (1,000)')
    axes[0].axvline(x=2553, color='green', linestyle='--', label='Avg urban density (2,553)')
    axes[0].legend()
    # Note about extreme values beyond the x-axis limit
    axes[0].annotate(f'Showing 90% of data (up to {density_90th:,.0f} people/sq mi)\n'
                     f'Extreme values up to 187K exist (NYC neighborhoods)',
                     xy=(0.98, 0.95), xycoords='axes fraction',
                     fontsize=8, ha='right', style='italic')

    # Right - scatter plot population_density vs hc_mortgage_mean by type
    # hc_mortgage_mean-The mean monthly mortgage and owner costs of specified geographic location
    # trend line - z is a numpy array with slope and intercept
    # polyfit returns a numpy array with slope and intercept and is passed the number of degrees (1)
    # poly1d() - converts it to a callable function for plotting
    z = np.polyfit(df['population_density'], df['hc_mortgage_mean'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, df['population_density'].max(), 100)

    sns.scatterplot(x = df['population_density'], y = df['hc_mortgage_mean'] , hue = df['type'],
                alpha = 0.3, ax=axes[1])
    axes[1].xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: thousands_formatter(x, pos, prefix='')))
    axes[1].set_title('Population Density vs Mean Monthly Mortgage Cost')
    axes[1].set_xlabel('Population Density (people/sq mi)')
    axes[1].set_ylabel('Mean Monthly Mortgage Cost ($)')
    axes[1].plot(x_line, p(x_line), color='red', linewidth=2, label='Trend')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_population_density_distribution.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()
    add_finding(findings,
                'EDA - Clean',
                'Population Density vs Mortgage Cost',
                'Higher population density is positively associated with higher mean monthly mortgage costs. '
                'But the relationship is heavily influenced by extreme density outliers like the neighborhoods in NYC, '
                'ranging from 150K-175K people/sq mi. '
                'For the majority of locations below 25K people/sq mi, mortgage means show wide variability '
                'suggesting density alone is not a reliable predictor')

    # Age
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5, 5))
    sns.kdeplot(x='median_age', data=df, ax=ax, fill=True, hue = df['type'])
    ax.set_title('Median Age Distribution across Region Types')
    ax.set_xlabel('Median Age')
    ax.set_ylabel('Density')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_median_age_distribution.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()

    add_finding(findings,
                'EDA - Clean',
                'Median Age Distribution by Place Type',
                'Cities have a slightly higher median age around 40, suggesting more established '
                'careers, greater credit stability, and more disposable income, making them '
                'strong mortgage candidates. Towns skew slightly younger, indicating earlier '
                'career stages with potentially less disposable income and less established '
                'credit history. However, younger town households may represent a first time home buyer market, '
                'a growth opportunity the bank should not overlook')

    # Marital Status by Population Bins
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(8, 5))

    # melt() converts the dataframe from wide to long format — equivalent to UNPIVOT in SQL.
    # id_vars='pop_bins' — the column to keep as the identifier (not unpivoted)
    # var_name='status' — new column name that holds the old column names (married/separated/divorced)
    # value_name='proportion' — new column name that holds the corresponding values
    marital_status_df = df.groupby(by='pop_bins')[['married', 'separated', 'divorced']].mean().reset_index()
    marital_status_df = marital_status_df.melt(id_vars='pop_bins', var_name='status', value_name='proportion')
    sns.barplot(data = marital_status_df, x = 'pop_bins', y = 'proportion', hue = 'status')
    ax.set_title('Marital Status by Population Bins')
    ax.set_xlabel('Population Bins')
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylabel('Proportion')

    # Add sample size at the top in each population bin category
    for i, pop_bin in enumerate(['Rural', 'Small Town', 'Suburban', 'Urban']):
        count = len(df[df['pop_bins'] == pop_bin])
        ax.text(i, ax.get_ylim()[1] * 0.95, f'n={count:,}',
                ha='center', fontsize=8, style='italic')
    # Add population bin definitions to appear below the bar plot
    fig.text(0.5, -0.02,
             'Rural: <2,500 | Small Town: 2,500-5,000 | Suburban: 5,000-10,000 | Urban: 10,000+  |  Source: U.S. Census Bureau',
             ha='center', fontsize=7, style='italic')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_marital_status_by_population.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()

    add_finding(findings,
                'EDA - Clean',
                'Marital Status by Population Category',
                'Although sample sizes vary across population categories, the data suggests that married '
                'proportions increase with population size, with urban regions showing the highest proportion '
                'of married couples. All categories maintain a healthy married proportion above 45%, making '
                'them potentially strong mortgage candidates with combined household income. Single individuals, '
                'while not captured in this dataset, represent a growing segment in urban areas worth exploring '
                '— they may have fewer family-related expenses and strong individual incomes that could support '
                'mortgage obligations.')


    # Rent as Percentage of Income by State

    # Rent as a percentage of income by state
    rent_percentage_by_state  = round(df.groupby(by = 'state_ab')['rent_pct_income'].mean(),1).reset_index()
    overall_rent_percent_mean = df['rent_pct_income'].mean().round(1)
    rent_percentage_by_state_top5 = rent_percentage_by_state.sort_values(by= 'rent_pct_income', ascending = False).head(5)
    rent_percentage_by_state_bottom5 = rent_percentage_by_state.sort_values(by= 'rent_pct_income', ascending=True).head(5)
    rent_top_bottom = pd.concat([rent_percentage_by_state_top5, rent_percentage_by_state_bottom5]).sort_values('rent_pct_income', ascending=True)
    fig = px.choropleth(
        rent_percentage_by_state,
        locations='state_ab',
        locationmode='USA-states',
        color='rent_pct_income',
        scope='usa',
        title='Rent as a Percentage of Income',
        labels={'state_ab': 'State', 'rent_pct_income': 'Rent % of Income'},
        hover_name='state_ab',
    )
    fig.add_annotation(
        text=f'<i>National Average: {overall_rent_percent_mean}%</i>',
        xref='paper', yref='paper',
        x=0.5, y=-0.05,
        showarrow=False,
        font=dict(size=11, color='gray'),
    )
    fig.update_traces(hovertemplate='<b>State: %{hovertext}</b><br>Rent % of Income: %{z:.1f}%<extra></extra>')
    fig.update_coloraxes(colorbar_ticksuffix='%')
    fig.write_html(os.path.join(FIGURES_DIR, 'eda_rent_burden_by_state_map.html'))

    # horizontal bar chart
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5, 5))
    sns.barplot(data = rent_top_bottom,
                x = 'rent_pct_income',
                y = 'state_ab',
                orient = 'h',
                palette = 'RdYlGn_r',
                hue = 'state_ab',
                legend = False,
                ax = ax
                )
    ax.set_title('Rent as Percentage of Income\nBottom/Top 5', fontsize = 14)
    ax.set_ylabel('State')
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_xlabel('Rent Percent of Income')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_rent_burden_top_bottom_states.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()
    add_finding(findings,
                'EDA - Clean',
                'Rent as Percentage of Family Income by State',
                'Hawaii and California lead the nation in rent as a percentage of family income, '
                'reflecting a higher cost of living that limits disposable income available for new '
                'mortgage obligations. States on the lower end represent more affordable markets but '
                'may also have lower average salaries. The national average is 16%. '
                'Banks should be aware of these regional differences when determining which '
                'mortgage products and price points to offer in each market.')
    # Correlation Analysis
    correlation_df = df[['family_mean', 'married', 'divorced', 'home_equity',
                         'hs_degree', 'median_age', 'second_mortgage', 'pct_own',
                         'bad_debt', 'population_density', 'remaining_income',
                         'rent_pct_income']].corr()
    # Save correlation matrix to CSV for future reference
    correlation_df.to_csv(os.path.join(PROCESSED_DATA_DIR, 'correlation_matrix.csv'))
    print(f"Correlation matrix saved to {os.path.join(PROCESSED_DATA_DIR, 'correlation_matrix.csv')}")

    # plot heatmap
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(8, 8))
    sns.heatmap(data = correlation_df,
                ax = ax,
                annot= True,
                cmap ='coolwarm',
                fmt='.2f',
                annot_kws={'size': 7})
    ax.set_title('Correlation Heatmap of Key Features', fontsize = 14)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize = 10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize = 10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'eda_correlation_heatmap.png')
                , dpi=150
                , bbox_inches='tight'
                )
    plt.close()
    add_finding(findings,
                'EDA - Clean',
                'Correlation Heatmap - Multicollinearity',
                'bad_debt is derived from both second_mortgage and home_equity resulting in a near '
                'perfect correlation of 0.99. second_mortgage and home_equity will be dropped as '
                'model features to avoid multicollinearity, with bad_debt retained as the '
                'consolidated measure.')

    add_finding(findings,
                'EDA - Clean',
                'Correlation Heatmap - Family Mean',
                'family_mean has moderate to strong positive correlations with married (0.49), '
                'hs_degree (0.65), pct_own (0.45), and bad_debt (0.46). This suggests that married, '
                'high school educated households tend to have higher family incomes and are more '
                'likely to own homes and carry debt obligations.')

    add_finding(findings,
                'EDA - Clean',
                'Correlation Heatmap - Divorce and Income',
                'family_mean is negatively correlated with divorced (-0.38), confirming that '
                'divorce is associated with lower family income. This is consistent with the '
                'economic instability that often follows divorce through asset division '
                'and loss of combined household income.')

    add_finding(findings,
                'EDA - Clean',
                'Correlation Heatmap - Population Density',
                'population_density shows near zero correlation with family_mean and most other '
                'variables. Its strongest relationship is a negative correlation with pct_own '
                '(-0.43), confirming that densely populated urban areas have lower homeownership '
                'rates due to limited inventory and highly competitive markets.')

    add_finding(findings,
                'EDA - Clean',
                'Correlation Heatmap - Remaining Income',
                'remaining_income is negatively correlated with rent_pct_income (-0.44), suggesting '
                'that households with higher remaining income have more purchasing power and are '
                'more likely to own rather than rent.')
