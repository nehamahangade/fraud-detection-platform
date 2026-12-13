# Responsible use & limitations

## What FraudLens is

A portfolio demonstration of fraud-risk modelling and investigation tooling on one public,
anonymised dataset. It is not a production fraud system and has not been validated for any
real merchant or issuer.

## Human in the loop

Scores are meant to **prioritise review**, not to decide outcomes. A false positive here means a
legitimate customer's purchase gets blocked or delayed. Any real use would need human review
before adverse action, an appeal route, and monitoring of how often legitimate customers are
affected.

## Known limitations

- **Labels are proxies.** `isFraud` comes from reported chargebacks propagated to linked
  transactions. Unreported fraud is labelled legitimate, and labels arrive months late.
- **Masked features.** Most C, D, V and identity fields have undisclosed meaning. SHAP can say
  *that* `V258` mattered, not *what* it measures. Reason codes are reported at the family level
  where semantics are unknown.
- **One time period, one data provider.** Fraud patterns shift as fraudsters adapt.
  Performance on the temporal holdout is the best available estimate of near-future behaviour,
  not a guarantee.
- **Undisclosed time origin.** Calendar features use an assumed reference date and are labelled so.
- **Cost figures are assumptions.** Cost-sensitive thresholds use stated placeholder costs,
  not measured business costs.

## Fairness considerations

The dataset contains no explicit protected attributes, so group fairness can't be measured
directly. Several features can still act as proxies for protected characteristics or
socio-economic status: billing region and country (`addr1/addr2`), email domain, device and
browser attributes. FraudLens will:

- report error rates by available segments (`ProductCD`, `DeviceType`, card type, email-domain
  provider class) so disparities are visible;
- not use features whose only plausible signal is a demographic proxy without documenting why;
- state plainly that the absence of protected attributes is **not** evidence of fairness.

## Privacy

The data is anonymised by the provider. FraudLens does not try to re-identify cardholders or
devices, does not join external data, and does not redistribute the raw files.

## Misuse to avoid

- Presenting holdout metrics as production performance.
- Presenting simulated streaming replays as live traffic.
- Reusing the model on other data without retraining and revalidating.
