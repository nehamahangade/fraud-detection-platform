# Data dictionary

Descriptions follow the data provider's (Vesta's) public description of the competition data.
Many fields are **deliberately masked**: the provider disclosed their family, not their exact
meaning. Where meaning is unknown, this dictionary says so instead of guessing.

The **observed** properties of every column — dtype, % missing in train and test, cardinality in
both splits, dominant value and its share, min/max, negative-value count, and near-constant flag —
are generated from the real files into `reports/eda/column_profile.csv` (one row per column) by
`python -m fraud_detection.analysis.run_eda`. That profile is kept locally and is not published here.

## Transaction table (`*_transaction.csv`)

| Column(s) | Type | Family (`feature_group`) | Description |
|---|---|---|---|
| `TransactionID` | int | key | Transaction identifier; join key to identity. **Never a feature.** |
| `isFraud` | 0/1 | key | Target (train only). **Never a feature.** |
| `TransactionDT` | int (s) | transaction | Seconds from an undisclosed reference datetime. |
| `TransactionAmt` | float | transaction | Payment amount in USD. |
| `ProductCD` | categorical | transaction | Product code for the transaction. |
| `card1`–`card6` | categorical | card | Payment card information, such as card type, card category, issuing bank and country. Exact mapping is masked. |
| `addr1`, `addr2` | categorical | address | Address. The provider describes `addr1` as billing region and `addr2` as billing country. |
| `dist1`, `dist2` | numeric | distance | Distances, e.g. between billing address, mailing address, zip code or IP location. Exact pairs are masked. |
| `P_emaildomain`, `R_emaildomain` | categorical | email | Purchaser and recipient email domains. |
| `C1`–`C14` | numeric | counting | Counts, such as how many addresses are found to be associated with the payment card. Meaning is masked. |
| `D1`–`D15` | numeric | timedelta | Time deltas, such as days since the previous transaction. Meaning is masked. |
| `M1`–`M9` | categorical (T/F) | match | Match flags, such as whether names on the card and the address match. |
| `V1`–`V339` | numeric | vesta | Features engineered by Vesta, including ranking, counting and other entity relations. Meaning is masked. |

## Identity table (`*_identity.csv`)

| Column(s) | Type | Family | Description |
|---|---|---|---|
| `TransactionID` | int | key | Join key. |
| `id_01`–`id_11` | numeric | identity | Network connection and digital-signature attributes. Meaning is masked. |
| `id_12`–`id_38` | categorical | identity | Network (IP, ISP, proxy) and device/browser/OS attributes. Meaning is masked. |
| `DeviceType` | categorical | device | Device class, e.g. desktop or mobile. |
| `DeviceInfo` | categorical | device | Device / OS descriptor string. |

`test_identity.csv` spells these headers `id-01`. The loader normalises them to `id_01`
(`schema.normalize_identity_columns`).

## Derived at load time

| Column | Description |
|---|---|
| `has_identity` | 1 if the transaction has an identity row. Missing identity is informative and is not imputed away. |

## Label definition

According to the provider, a transaction is labelled fraud (`isFraud = 1`) when a chargeback is
reported on the card. Later transactions directly linked to it by user account, email address
or billing address are labelled fraud as well. If no such report arrives within roughly 120 days,
the transaction is labelled legitimate. Consequences for this project:

- **Label noise and delay.** Some fraud is never reported, and labels mature only months later.
- **Entity-level propagation.** Fraud labels cluster on entities. A random train/test split
  would let a model recognise entities whose later transactions it has already seen labelled.
  This is why validation is strictly temporal, and why Phase 3 also measures performance on
  entities not seen in training.

## Feature families in code

`fraud_detection.data.schema` holds the column lists, and `feature_group(column)` maps every
column to the family names above. The missingness analysis (`missing_by_group`) and EDA
group columns by these families.
