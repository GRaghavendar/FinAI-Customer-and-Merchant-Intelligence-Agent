# Campaign Growth Loop

## Trigger

A marketing stakeholder asks which synthetic customer segment, channel, or offer type has the best conversion opportunity.

## Inputs

- `data/gold/campaign_performance_features`
- `data/gold/campaign_propensity_scores`
- `data/gold/customer_segment_summary`
- `knowledge_base/policies/customer_marketing_policy.md`

## Agent Steps

1. Classify the request as `kpi_data`.
2. Retrieve customer segment and campaign performance summaries.
3. Compare conversion, open, and click rates.
4. Retrieve responsible marketing policy if targeting recommendations are requested.
5. Return an action memo with segment, channel, offer, caveat, and measurement plan.

## Output Template

- Best segment-channel-offer pattern
- Conversion evidence
- Responsible engagement caveat
- Recommended experiment
- Measurement metric
