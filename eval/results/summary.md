# PolicyPilot evaluation summary

- Run: `2026-12-05T00-21-26Z`
- Questions: 30 (24 answerable, 6 out of scope)
- Chat model: `gpt-4o-mini`; judge: `gpt-4o-mini` (temperature 0)
- Relevance threshold: -5.0

| Metric | Value | Target | Met |
| --- | --- | --- | --- |
| Mean faithfulness | 0.853 | >= 0.85 | yes |
| Mean citation accuracy (F1) | 0.979 | >= 0.75 | yes |
| Out-of-scope refusal rate | 1.000 | == 1.0 | yes |
| False-refusal rate | 0.000 | <= 0.1 | yes |

## Questions below full marks

| ID | Category | Refused | Cited | Gold |
| --- | --- | --- | --- | --- |
| q14 | answerable | False | POL-ACH-003, POL-WIR-003, POL-KYC-007 | POL-ACH-003 |
