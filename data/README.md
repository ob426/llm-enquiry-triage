# Synthetic enquiry dataset

`enquiries.jsonl` contains 50 **synthetic** client enquiries that I wrote for evaluation. No real people, companies or messages are included: names and companies are deliberately fictional (e.g. "Kate Testcase", "Fictional Florists Ltd"), phone numbers use the Ofcom drama range (07700 900xxx) and email addresses use the reserved `.example` domain.

Each line is a JSON object:

| Field | Meaning |
|---|---|
| `id` | Stable identifier, `enq-001` to `enq-050` |
| `subject`, `body` | The enquiry text |
| `category` | Gold label: `new_project`, `support`, `billing`, `partnership`, `spam` or `other` |
| `urgency` | Gold label: `low`, `medium` or `high` |
| `is_complaint` | Gold label: whether the sender is unhappy with the service |
| `synthetic` | Always `true` |

Some items are deliberately ambiguous (a request to automate invoicing is a new project, not billing; a scam email titled "Business partnership proposal" is spam) so that the baseline is tested on more than keyword matches.
