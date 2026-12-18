# llm-enquiry-triage

An LLM-assisted workflow that triages incoming client enquiries for a small services business, with a person approving every reply.

It reads an enquiry (subject and body) and returns a validated, structured result: category, urgency, whether it is a complaint, a one-line summary, the sender's name, company and any deadline, a suggested next action, a draft reply and a confidence score. It then routes the enquiry to a queue. Nothing is ever sent automatically.

## The problem

Small consultancies and agencies usually share a single inbox. New-business leads, support requests, invoice queries, partnership pitches and spam all arrive together, and someone has to read each one, decide who owns it and how quickly it matters, and write a first reply. That work is repetitive, but mistakes are costly: a missed outage or an unanswered complaint does more damage than a slow reply to a routine question.

I wanted to see how far an LLM can take on the repetitive part while keeping a person in charge of anything risky, and how to measure that honestly instead of trusting a demo.

## Workflow

```mermaid
flowchart TD
    A[Incoming enquiry<br/>subject + body] --> B{Claude backend available?}
    B -- yes --> C[ClaudeBackend<br/>Messages API + JSON schema]
    B -- no API key --> D[RuleBasedBackend<br/>keywords + regex]
    C -- API error, refusal<br/>or invalid output --> D
    C --> E[Schema validation]
    D --> E
    E --> F{Routing rules}
    F -- low confidence, high urgency,<br/>complaint or LLM failure --> G[Human review queue<br/>a person writes the reply]
    F -- confident spam --> H[Spam quarantine<br/>no reply, still visible]
    F -- routine --> I[Draft approval queue<br/>a person edits and sends]
    G & H & I --> J[(Redacted logs:<br/>no emails or phone numbers)]
```

## Design decisions

**Why a human in the loop.** The draft reply is the riskiest output: it speaks for the business. So there is no send function at all. Every draft carries a `[DRAFT - requires human approval before sending]` banner, and the router only decides *how much* human attention an enquiry gets. Low-confidence, high-urgency and complaint items go to a review queue where a person reads the original and writes the reply themselves, because those are the cases where a plausible but wrong draft does the most harm. Routine items get a draft that a person checks and sends.

**Why a fallback.** An API key can be missing, the API can be overloaded, and a model can refuse or return something that fails validation. In each case the pipeline falls back to a transparent rule-based backend instead of dropping the enquiry. If the LLM was expected but failed, the item is also forced into human review (`llm_failed`), so a degraded result is never treated as routine. The same rule-based backend doubles as the baseline in the evaluation, which gives the LLM something concrete to beat.

**Why structured output.** Free-text answers are hard to route and impossible to evaluate at scale. The Claude backend asks the Messages API for JSON that matches a schema (`output_config` with a `json_schema` format), and the pipeline then re-validates every result in `triage/schema.py`, whichever backend produced it. Validation collects every problem rather than stopping at the first, so a bad response can be logged with a useful explanation. The enquiry is passed inside `<enquiry>` tags and the system prompt tells the model to treat it as data, as a first defence against instructions hidden in an email.

**Why PII-aware logging.** Operational logs tend to live longer and travel further than the inbox. A logging filter redacts email addresses and phone numbers from every log record, including formatted arguments, before any handler sees it.

## Results

All numbers below come from running `python -m triage.evaluate --backend rules` on the synthetic dataset in `data/enquiries.jsonl` (50 enquiries, 6 categories). I wrote the dataset and the keyword lists myself, so this baseline is probably optimistic: a set written by someone else, or real inbox traffic, would be harder.

**Category classification (rule-based baseline):** accuracy 0.720, macro F1 0.738.

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| new_project | 0.545 | 0.600 | 0.571 | 10 |
| support | 0.833 | 0.500 | 0.625 | 10 |
| billing | 0.875 | 0.875 | 0.875 | 8 |
| partnership | 1.000 | 0.714 | 0.833 | 7 |
| spam | 1.000 | 0.750 | 0.857 | 8 |
| other | 0.500 | 1.000 | 0.667 | 7 |
| macro avg | 0.792 | 0.740 | 0.738 | 50 |
| weighted avg | 0.786 | 0.720 | 0.726 | 50 |

![Confusion matrix for the rule-based backend](figures/confusion_matrix_rules.png)

`other` acts as a catch-all: when no keyword matches, the rules default to it, which is why its recall is perfect and its precision is 0.50. Support requests written in plain language ("the site feels slow", "how do I change the banner?") contain no trigger words and are the most common miss.

**Urgency and complaints:** urgency accuracy 0.840; complaint precision 1.000 and recall 1.000 (3 complaints in the set, so this says little).

**Routing:**

| | Count |
|---|---|
| Draft approval queue | 28 |
| Human review queue | 16 (12 low confidence, 3 high urgency, 3 complaints; an item can have several reasons) |
| Spam quarantine | 6 |
| High-urgency or complaint items that reached a person | 6 / 6 |
| Routine items escalated anyway | 10 / 44 |
| Genuine enquiries quarantined as spam | 0 |
| Items in the draft approval queue with the wrong category | 4 / 28 |

![Routing breakdown for the rule-based backend](figures/routing_rules.png)

The routing caught every high-risk item, at the cost of sending about a quarter of routine items to review. The last row is the one I would watch: four enquiries reached the approval queue with the wrong label, one of them a confidently mislabelled support request (confidence 0.95) and one an SEO spam email labelled as support. A person still checks those drafts before anything is sent, which is exactly why that step exists, but it shows that a keyword confidence score is not a calibrated probability.

**Claude backend:** I have not included LLM numbers here because I haven't produced them in this repository. Run with your API key to compare:

```bash
export ANTHROPIC_API_KEY=...            # or copy .env.example to .env and load it
python -m triage.evaluate --backend claude
```

This writes `results/metrics_claude.json`, `results/predictions_claude.csv` and matching figures alongside the rule-based ones. The evaluation refuses to run if no key is available, and it reports how many items (if any) fell back to the rules, so the baseline can't be mistaken for LLM results.

## How to run

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
```

**Without an API key** (rule-based backend, fully offline):

```bash
python -m triage "Website down" "Our shop has been down since 9am and we're losing sales." --backend rules
python -m triage.evaluate --backend rules
pytest
```

**With an API key** (Claude backend):

```bash
export ANTHROPIC_API_KEY=your-key-here
python -m triage "Quote for a new website" "We'd like a quote for an online shop by 1st March." --backend claude
python -m triage.evaluate --backend claude
```

The model defaults to `claude-sonnet-5-5`. Change it with `--model` or the `TRIAGE_MODEL` environment variable. If the key is missing or the API call fails, `python -m triage` falls back to the rules and says so in its output (`"fell_back": true`). Other useful flags: `--threshold` sets the confidence below which items go to human review (default 0.6), and `--verbose` prints the redacted log lines. The test suite mocks the Anthropic client, so `pytest` needs neither a key nor a network connection.

## Limitations and responsible use

- **Synthetic data, small sample.** The 50 enquiries are synthetic, written by me, with obviously fictional names and companies; phone numbers use the Ofcom drama range and emails use `.example` domains. With 7 to 10 examples per class, a single error moves a per-class score by 10 to 14 percentage points. These results show that the harness works; they are not evidence of real-world accuracy.
- **Confidence is not calibrated.** The rule-based score is a heuristic, and an LLM's self-reported confidence is not a reliable probability either. Before trusting the routing threshold on live traffic I would calibrate it against labelled examples.
- **Redaction is pattern-based.** It removes email addresses and phone numbers from logs. It does not remove names, postal addresses or account numbers, and it does not touch the data sent to the API. Anyone deploying this should check their data-processing agreement and retention settings with the model provider and tell clients how their messages are processed.
- **Prompt injection.** Wrapping the enquiry in tags and validating the output limits the damage a malicious email can do, but it does not prevent it. The human approval step is the real safeguard.
- **English only, one business type.** The categories, keywords and prompt assume an English-speaking digital services business.
- **No send path by design.** This is a triage and drafting aid. Connecting it to a mailbox that sends automatically would remove the main safety property.

## Next steps

- Produce the Claude results and compare them with the baseline per class, including cost and latency per enquiry.
- Calibrate the routing threshold on a held-out set, and plot how much review work each threshold saves against how many errors reach the approval queue.
- Add a second labeller to measure agreement on urgency, which is the most subjective label.
- Log reviewer edits to drafts so the gap between draft and sent reply can be measured over time.
- Extend redaction to names and postcodes, possibly with a named-entity model.

## Structure

```
llm-enquiry-triage/
├── triage/
│   ├── __main__.py        # CLI: python -m triage "subject" "body"
│   ├── pipeline.py        # classify -> validate -> fall back -> route -> mark draft
│   ├── schema.py          # output schema and validator
│   ├── routing.py         # confidence-based routing rules
│   ├── redact.py          # PII-redacting log filter
│   ├── metrics.py         # precision, recall, F1, confusion matrix
│   ├── evaluate.py        # evaluation harness and figures
│   └── backends/
│       ├── base.py        # shared interface and errors
│       ├── claude.py      # Anthropic Messages API backend
│       └── rules.py       # keyword and regex baseline
├── data/enquiries.jsonl   # 50 synthetic, labelled enquiries
├── results/               # metrics and per-item predictions
├── figures/               # confusion matrix and routing charts
└── tests/                 # pytest suite (Claude client mocked)
```

## Licence

MIT. See [LICENSE](LICENSE).
