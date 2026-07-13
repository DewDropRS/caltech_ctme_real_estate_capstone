# Real Estate Capstone — Mortgage Cost Prediction
## U.S. Mortgage Market Opportunity Analysis
*Caltech Center for Technology & Management Education (CTME) — Data Science Bootcamp*

## Project Overview

This capstone project analyzes U.S. census tract level data to predict mean monthly 
mortgage costs and identify viable mortgage markets across the United States. Using 
demographic, income, debt, and homeownership characteristics, the analysis provides 
data-driven insights to support mortgage market targeting. Key deliverables include 
exploratory data analysis, a linear regression model, and interactive visualizations 
for business decision making.

## Business Problem

Mortgage banks face increasing competition from lenders offering subprime loans at 
lower interest rates, making strategic market targeting critical. The bank needs to 
identify which regions represent genuine growth opportunities — where households have 
sufficient income and manageable debt — and which to avoid due to market saturation 
or financial risk.

This project addresses that need by building a predictive model for mean monthly 
mortgage costs and identifying the demographic and financial factors that drive 
mortgage demand across U.S. regions.

## Methodology

1. **Raw Data Exploration** — explored raw data to justify cleaning decisions, findings saved to `outputs/reports/project_findings.csv`
2. **Data Cleaning** — removed duplicates, dropped unusable columns, and excluded rows missing the target variable
3. **Feature Engineering** — derived new variables including bad debt, population density, weighted median age, remaining income, and rent as a percentage of income
4. **Exploratory Data Analysis** — analyzed debt patterns, income distributions, population demographics, rent burden, and correlations across U.S. census locations
5. **Factor Analysis** — reduced 8 correlated features to 4 uncorrelated latent factors using factor analysis with varimax rotation
6. **Modeling** — trained a linear regression model at both national and state levels to predict mean monthly mortgage costs
7. **Evaluation** — evaluated on held-out test data using R² and RMSE to produce honest out-of-sample performance metrics

## Dataset

The dataset is sourced from Golden Oak Research Group, a data provider that 
aggregates U.S. Census Bureau American Community Survey data at the census 
tract level. Data reflects 2017-2018 survey periods.

- **Source:** Golden Oak Research Group (goldenoakresearch.com)
- **Underlying data:** U.S. Census Bureau American Community Survey
- **Observations:** 27,321 rows (pre-cleaning)
- **Features:** 80 columns
- **Unit of analysis:** Each row represents a U.S. geographic location — either 
  a census block or census tract
- **Primary key:** UID — unique location identifier compatible across all 
  Golden Oak Research datasets
- **Train/test split:** Data is pre-split into training and test sets to ensure 
  consistent evaluation across analyses

A data dictionary is provided in `docs/data_dictionary_Real_estate.xlsx` for 
variable definitions. 

## Project Structure

```
caltech_ctme_real_estate_capstone/
│
├── data/
│   ├── raw/                # Pre-split train.csv and test.csv
│   └── processed/          # Intermediate cleaned data and reference files
│
├── docs/                   # Data dictionary and project reference documents
│
├── outputs/
│   ├── figures/            # All charts and visualizations (.png and .html)
│   └── reports/            # Findings and model results (.csv)
│
├── src/                    # All source code modules
│   ├── __init__.py
│   ├── data_loader.py      # Data loading and cleaning
│   ├── eda_raw.py          # EDA on raw data to justify cleaning decisions
│   ├── eda_clean.py        # EDA on cleaned and engineered data
│   ├── features.py         # Feature engineering
│   ├── factor_analysis.py  # Dimensionality reduction using factor analysis
│   ├── model.py            # Linear regression model and evaluation
│   └── utils.py            # Shared utility functions
│
├── config.py               # Centralized settings, file paths, and constants
├── main.py                 # Pipeline entry point — run this to execute full analysis
├── requirements.txt        # Package dependencies
└── README.md
```

## How to Run

1. Clone the repository:
```
git clone https://github.com/yourusername/caltech_ctme_real_estate_capstone.git
```

2. Create a virtual environment and install dependencies:
```
pip install -r requirements.txt
```

3. Data files are provided — ensure `train.csv` and `test.csv` are in `data/raw/`

4. Run the full pipeline:
```
python main.py
```

All outputs will be generated automatically in `outputs/figures/` and `outputs/reports/`.

## Reproducibility

- **Random seed:** Set to 42 in `config.py` and applied consistently across all modules
- **Pre-split data:** Train/test split provided by the course — no randomness in data splitting
- **No data leakage:** StandardScaler and FactorAnalysis are fit on training data only and applied to test data
- **Pinned dependencies:** `requirements.txt` captures exact package versions
- **Raw data preserved:** All cleaning and transformation performed in code — raw files never modified
- **Findings documented:** All analytical findings saved to `outputs/reports/project_findings.csv`
- **Pipeline entry point:** Running `main.py` reproduces the entire analysis end to end

## Factor Analysis

### What is Factor Analysis?
Factor analysis is a dimensionality reduction technique that takes a set of 
correlated variables and reduces them to a smaller set of uncorrelated latent 
factors. Each factor is a weighted combination of all original variables, where 
the weights are called **loadings** — essentially coefficients in a linear 
combination, similar to coefficients in a regression model:
`variable = loading1(Factor1) + loading2(Factor2) + loading3(Factor3) + loading4(Factor4) + error`

### Why Use Factor Analysis?
With 8 correlated input variables, feeding them directly into a linear regression 
model risks multicollinearity — where correlated predictors confuse the model. 
Factor analysis resolves this by creating a smaller set of uncorrelated factors 
that capture the most meaningful patterns in the data.

### Varimax Rotation
Varimax is an **orthogonal rotation** method applied after factor extraction. 
Orthogonal means the rotated factor axes remain perpendicular to each other, 
preserving uncorrelated factors. Varimax maximizes the variance of squared 
loadings within each factor, pushing loadings toward either high or low values 
so each variable loads strongly on one factor and weakly on the others. The 
result is cleaner, more interpretable factors without changing the underlying 
data or the total variance explained.

### How Many Factors?
The number of factors was determined using a **scree plot**, which plots the 
variance explained by each potential number of factors. The elbow of the curve — 
where gains in variance explained start to level off — indicates the optimal 
number. In this project, **4 factors** were selected based on the elbow at 4. 
Adding more than 4 factors gives diminishing returns and would overcomplicate 
the model.

### What Do the Factors Mean?
Each factor is interpreted by examining its loadings — the higher the absolute 
loading value, the more that variable drives the factor. Varimax rotation ensures 
each variable loads clearly onto one primary factor, making interpretation 
straightforward.

| Factor | Name | Primary Drivers |
|---|---|---|
| Factor 1 | Age Profile | median_age (0.91) |
| Factor 2 | Affluent but Indebted | family_mean (0.89), hs_degree (0.57), bad_debt (0.54) |
| Factor 3 | Financial Cushion | remaining_income (0.81), rent_pct_income (0.58) |
| Factor 4 | Ownership vs Renting | pct_own (0.73), married (0.63), rent_pct_income (0.61) |

Factor loadings are saved to `data/processed/factor_loadings.csv` for reference.

### Input Features
The following 8 features were selected for factor analysis based on correlation 
heatmap analysis. See `data/processed/correlation_matrix.csv` for full details.

| Feature | Reason for Inclusion |
|---|---|
| family_mean | Primary income measure |
| married | Family stability indicator |
| hs_degree | Education level proxy |
| median_age | Demographic indicator |
| pct_own | Homeownership rate |
| rent_pct_income | Affordability measure |
| bad_debt | Debt burden indicator |
| remaining_income | Disposable income indicator |

The following variables were excluded:

| Feature | Reason for Exclusion |
|---|---|
| home_equity | 0.99 correlation with bad_debt — multicollinearity |
| second_mortgage | Already captured in bad_debt |
| divorced | Weak correlations, partially captured by married |
| population_density | Near zero correlations — weak predictor |

## Model — Linear Regression

### Regression Equation
Linear regression models the relationship between a dependent variable (y) 
and one or more independent variables (x):

    y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ + ε

Where:
- β₀ = intercept (baseline value when all predictors are zero)
- β₁...βₙ = coefficients (effect of each predictor on y)
- ε = error term (unexplained variance)

In this project y = hc_mortgage_mean and x₁...x₄ are the four latent factors 
from factor analysis.

### R² Score
R² measures the proportion of variance in the target variable explained by the model:

    R² = 1 - (SS_residual / SS_total)

Where SS_residual is the sum of squared prediction errors and SS_total is the 
total variance in y.

- R² = 0 → model explains none of the variance
- R² = 1 → model explains all of the variance
- R² ≥ 0.60 → minimum threshold required by this project

Note: High R² alone does not guarantee a good model — consider overfitting and data 
context. Test R² is the honest metric since the model never saw test data during 
training. Factor analysis inputs eliminate multicollinearity, improving the 
reliability of model coefficients.

### National Model Results
| Metric | Value |
|---|---|
| Train R² | 72.7% |
| Test R² | 72.3% |
| Test RMSE | $333 |
| Avg Monthly Mortgage (actual) | $1,629 |

The near identical train and test R² (0.4% gap) confirms the model generalizes 
well to new locations without overfitting.

### State Level Model Results
State level models were built for each state with sufficient test data (minimum 
30 locations). Most states achieve the 60% R² requirement, with top performers 
exceeding 80%. States with high variability in mortgage costs — such as New York 
and Hawaii — show higher RMSE, indicating the model is less precise in these markets.

Full state level results including R², RMSE, actual and predicted mortgage means, 
and location counts are available in `outputs/reports/model_stats_by_state.csv`. 
The RMSE choropleth map in `outputs/figures/` provides a geographic overview of 
model accuracy by state.

## Visualizations

All charts are saved to `outputs/figures/`. Interactive maps are saved as `.html` 
files and can be opened in any web browser. Static charts are saved as `.png` files.

### Exploratory Data Analysis
| File | Description |
|---|---|
| `eda_top_2500_locations_map.html` | Top 2,500 locations by second mortgage rate — geographic overview |
| `eda_good_bad_debt_pie.png` | Overall good vs bad debt distribution |
| `eda_bad_debt_composition_pie.png` | Bad debt breakdown — second mortgage vs home equity vs both |
| `eda_debt_distribution_by_city.png` | Debt distribution box plots for top 5 cities |
| `eda_family_household_income_distribution.png` | Family and household income distributions |
| `eda_remaining_income_distribution.png` | Remaining income distribution with positive/negative split |
| `eda_population_density_distribution.png` | Population density histogram and scatter plot vs mortgage costs |
| `eda_median_age_distribution.png` | Median age KDE distribution by place type |
| `eda_marital_status_by_population.png` | Marital status proportions by population category |
| `eda_percent_ownership_distribution.png` | Percent ownership distribution across top 2,500 locations |
| `eda_rent_burden_by_state_map.html` | Rent burden choropleth map by state |
| `eda_rent_burden_top_bottom_states.png` | Top and bottom 5 states by rent as percentage of income |
| `eda_correlation_heatmap.png` | Correlation matrix of key features |

### Factor Analysis
| File | Description |
|---|---|
| `fa_variance_explained_scree_plot.png` | Scree plot justifying selection of 4 factors |
| `fa_factor_loadings_line.png` | Factor loadings visualization across all input features |

### Model
| File | Description |
|---|---|
| `model_state_rmse_map.html` | State level RMSE choropleth map — prediction accuracy by state |
| `model_state_r2_bar.png` | R² goodness of fit bar chart by state |

A Tableau dashboard is also recommended for interactive business-facing visualizations 
using `data/processed/viz_ready_train.csv`.

## Dependencies

See `requirements.txt` for a full list of dependencies and exact package versions.
Key packages include pandas, scikit-learn, seaborn, matplotlib, plotly, and reportlab.

## Future Work
While linear regression provides a solid baseline, future iterations could explore 
Ridge/Lasso regression for regularization, or tree-based models such as Random Forest 
and XGBoost which may better capture nonlinear relationships in the data.

## Acknowledgments
Caltech Center for Technology & Management Education — Data Science Bootcamp

Dataset provided by Golden Oak Research Group (goldenoakresearch.com), 
aggregated from U.S. Census Bureau American Community Survey data.

