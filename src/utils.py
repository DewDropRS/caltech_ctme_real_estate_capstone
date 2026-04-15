# src/utils.py
# Shared utility functions used across multiple modules.

def add_finding(findings, category, finding, value):
    """
    Appends a finding to the findings list.
    :param findings: list of findings dictionaries
    :param category: category of the finding e.g. 'EDA', 'Factor Analysis', 'Model'
    :param finding: short label describing the finding
    :param value: full insight or value
    """
    findings.append({'category': category, 'finding': finding, 'value': value})