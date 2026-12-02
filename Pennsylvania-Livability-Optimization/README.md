# Pennsylvania Livability Optimization

MATH 225 | Penn State Abington | Fall 2026  
Sanat Juneja and Istibshar Billah | Professor Janghoon Yang | December 6, 2026

## Contents
- `Report.pdf` and `Report.docx`: report with derivations, results and figures.
- `source_cities.csv`: unmodified USA State Stats download, sourced from ACS 2020–2024.
- `analysis.py`: data cleaning, index construction, OLS, GD, Newton, momentum and Adam, toy example, figures and report generation.
- `results/`: cleaned data, summary statistics, correlations, coefficients, ranking, numerical histories, plots and generated Markdown report.

## Reproduce
Python 3.10+; no network or API key required. From this folder:

```sh
python3 -m pip install -r requirements.txt
python3 analysis.py
```

Source: https://usastatestats.com/states/pennsylvania/#downloads

The input is a genuine public-data download, but livability is a constructed preference index, not independently observed satisfaction. The ranking covers eligible complete cases with populations of at least 1,000. Review the AI declaration and actual group contributions before submission.
