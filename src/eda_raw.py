# src/eda_raw.py
# Exploration of raw/uncleaned data
# Findings are appended to the shared findings list for export in main.py.

from src.utils import add_finding

def run_raw_eda(df, findings):
    """
    Pre-cleaning data exploration of the raw data.
    Findings are appended to the shared findings list for export in main.py.

    :param df: raw uncleaned dataframe (pd.DataFrame)
    :param findings: shared findings list
    """
    # What is the shape of the raw data?
    add_finding(findings, 'EDA - Raw', 'Total rows (raw)', df.shape[0])
    add_finding(findings, 'EDA - Raw', 'Total columns (raw)', df.shape[1])

    # What is the max population? Used to determine appropriate population bin cutoffs in features.py
    add_finding(findings, 'EDA - Raw', 'Max population', df['pop'].max())

    # How many rows are missing the target variable?
    add_finding(findings, 'EDA - Raw', 'Rows missing hc_mortgage_mean', df['hc_mortgage_mean'].isnull().sum())

    # Is UID unique? Required to use as a primary key/index.
    # nunique() counts the number of distinct values
    add_finding(findings, 'EDA - Raw', 'UID unique values (raw)', df['UID'].nunique())
    # compare the number of distinct values to the row length of the dataframe
    # True if they match, False otherwise. Known duplicates may cause a False result
    add_finding(findings, 'EDA - Raw', 'UID is unique (raw)', df['UID'].nunique() == len(df))

    # Are there duplicate rows in the raw data?
    # df.duplicated(keep='first') returns a True/False Series.
    # True = duplicate row that will be removed (every occurrence after the first).
    # False = first occurrence, which is kept.
    # .sum() counts all True values = total rows that will be dropped by drop_duplicates
    add_finding(findings, 'EDA - Raw', 'Duplicate rows', df.duplicated(keep='first').sum())

    # What is BLOCKID and should I keep it?
    # BLOCKID is entirely null and not useful
    add_finding(findings, 'EDA - Raw', 'BLOCKID null count', df['BLOCKID'].isnull().sum())

    # What is SUMLEVEL and should I keep it?
    # SUMLEVEL appears to be a constant value, no analytical use in this case
    add_finding(findings, 'EDA - Raw', 'SUMLEVEL unique values', df['SUMLEVEL'].nunique())
    add_finding(findings, 'EDA - Raw', 'SUMLEVEL constant value', df['SUMLEVEL'].unique()[0])

    # Explore missing values
    # Get count of nulls at the column level
    # Returns a Series with each column name and its total null count across all rows.
    null_counts = df.isnull().sum()
    for col, count in null_counts.items():
        add_finding(findings, 'EDA - Raw', f'Null count: {col}', count)