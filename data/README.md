# Data

`raw/ai4i2020.csv` is the AI4I 2020 Predictive Maintenance Dataset, unmodified.

- Citation: AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- SHA-256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`

The data is synthetic: 10,000 rows, no missing values, 339 failures (3.39%).

## Known label problems

- 9 rows are labelled as failures with no failure type recorded.
- 18 rows have a failure type recorded but are not labelled as failures.

The labels are used as published. The model never sees the failure-type columns.

## Synthetic requests

`synthetic/` holds sample readings, and `synthetic/requests/` holds full requests with a technician's note. Every name, ID number, phone number and email address in them is fabricated.
