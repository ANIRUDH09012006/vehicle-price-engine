# Validation report

The public raw archive was acquired locally from [Mohammadshadab1/car-sales-data-cleaning-550k](https://github.com/Mohammadshadab1/car-sales-data-cleaning-550k). The file contains 558,837 rows and 16 input columns. The existing cleaning pipeline executed on all rows: 558,799 records were retained and 38 were excluded for invalid date or non-positive price. The optimized historical activity implementation passed the existing tests; the full suite is 2/2.

The four-model public benchmark is BLOCKED: full-data model fitting exited before producing an artifact on this ordinary laptop, so no R², MAE, RMSE, baseline-reduction, or activity-ablation values are reported. The exact resolution is to run the same command on a machine with more memory or further reduce model cardinality/complexity while preserving the chronological split. The 60-row fixture metrics remain separate and are not used as public-data evidence.
