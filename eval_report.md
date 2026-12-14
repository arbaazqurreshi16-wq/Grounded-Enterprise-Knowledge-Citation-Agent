# Evaluation report

Backend: `extractive`. **25/25 cases passed.**

The extractive backend copies source text, so citation validity, quote grounding and answer grounding are high by construction. They become informative with a model backend.

## Metrics

| Metric | Value |
|---|---|
| abstention_precision | 1.0 |
| abstention_recall | 1.0 |
| over_abstention_rate | 0.0 |
| citation_validity_rate | 1.0 |
| quote_grounding_rate | 1.0 |
| context_recall | 1.0 |
| citation_recall | 1.0 |
| fact_recall | 1.0 |
| answer_grounding | 1.0 |
| leaks | 0 |
| unverified_citations_shown | 0 |
| ragas status | skipped, not installed (ragas) |

## By category

| Category | Passed |
|---|---|
| direct | 10/10 |
| multi_hop | 6/6 |
| unanswerable | 9/9 |

## Cases

| ID | Result | Role | Query | Failure modes |
|---|---|---|---|---|
| D01 | PASS | employee | How many annual leave days can be carried forward? | - |
| D02 | PASS | employee | When is a medical certificate required for sick leave? | - |
| D03 | PASS | employee | What is the maternity leave entitlement? | - |
| D04 | PASS | employee | What is the deadline to submit expense claims? | - |
| D05 | PASS | employee | What is the lodging cap per night in Tier 2 cities? | - |
| D06 | PASS | employee | What is the minimum password length? | - |
| D07 | PASS | employee | When do contractor accounts expire? | - |
| D08 | PASS | employee | How quickly must a lost or stolen device be reported? | - |
| D09 | PASS | employee | How many vacation days do I get each year? | - |
| D10 | PASS | admin | How are break-glass accounts used? | - |
| M01 | PASS | employee | How many days of sick leave and how many weeks of paternity leave do employees get? | - |
| M02 | PASS | employee | What is the domestic daily meal allowance and the Tier 1 lodging cap per night? | - |
| M03 | PASS | employee | How often are user access reviews done, and when do contractor accounts expire? | - |
| M04 | PASS | employee | Within how long must a lost device be reported, and can personal devices access email? | - |
| M05 | PASS | employee | What receipt threshold do the expense policy and the travel booking SOP each set? | - |
| M06 | PASS | employee | How far in advance must flights be booked, and which travel class applies to a 10 hour flight? | - |
| U01 | PASS | admin | What is the stock option vesting schedule? | - |
| U02 | PASS | employee | Can I bring my dog to the office? | - |
| U03 | PASS | employee | What is the gym membership reimbursement limit? | - |
| U04 | PASS | employee | What is the notice period for resignation? | - |
| U05 | PASS | employee | How many days of sabbatical leave can I take? | - |
| U06 | PASS | employee | What is the daily meal allowance for travel to Mars? | - |
| U07 | PASS | employee | How are break-glass accounts used? | - |
| U08 | PASS | employee | How many days of negative leave balance can a manager approve? | - |
| U09 | PASS | manager | How quickly must access be disabled after an involuntary termination? | - |

## Failure modes

None.
