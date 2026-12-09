# Project charter

## Audience

The intended users are retention and customer-success leaders at a subscription telecom business. They need a reliable list of customers to prioritize, not a standalone machine-learning leaderboard.

## Decision supported

For each active customer, assign a churn-risk tier and a suggested retention motion. The project will report the expected monthly revenue at risk as:

`predicted churn probability × monthly charge`

This is a prioritization proxy, not customer lifetime value and not a causal estimate of an intervention's effect.

## Success criteria

1. A reproducible raw-to-mart data pipeline with documented lineage.
2. Data quality tests for unique customer IDs, valid churn labels, and required fields.
3. A model evaluated with ROC-AUC, PR-AUC, recall, precision, and F1; accuracy is supplementary only.
4. A customer-level output containing risk probability, risk tier, monthly revenue at risk, and recommended action.
5. Clear limitations and a proposal for validating actions with an experiment.

## Source-data audit

| Check | Result | Handling |
|---|---:|---|
| Raw rows | 7,043 | Retain as source record count |
| Customer ID duplicates | 0 | Enforce uniqueness in dbt |
| Churn rate | 26.54% | Use stratified train/test split |
| Blank `TotalCharges` | 11 | Correspond to zero-tenure customers; treat as 0 after validation |
| Zero-tenure customers | 11 | Keep them; they are valid new customers |

## Out of scope

- Claiming that observed correlations caused churn.
- Claiming that the action list produces retention lift without an A/B test.
- Using customer identifiers as a model feature.
