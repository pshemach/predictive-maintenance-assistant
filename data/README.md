# Data

`raw/ai4i2020.csv` is the AI4I 2020 Predictive Maintenance Dataset. I did not change this file.

- Citation: AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- SHA-256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`

This is not real factory data. It is a synthetic dataset. It has 10,000 rows and no missing values. 339 rows (3.39%) are failures.

## Known label problems

- 9 rows are marked as failures, but they do not have a failure type.
- 18 rows have a failure type, but they are not marked as failures.

I used the labels as they are. I did not give the failure type columns to the model.

## Synthetic requests

`synthetic/` has sample readings, and `synthetic/requests/` has full requests with a technician's note. All names, ID numbers, phone numbers and email addresses in them are made up.
