"""Command line: python -m triage "subject" "body" --backend rules|claude"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .backends import BACKENDS, get_backend
from .pipeline import Triager
from .routing import DEFAULT_CONFIDENCE_THRESHOLD


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m triage", description="Triage one client enquiry.")
    parser.add_argument("subject", help="enquiry subject line")
    parser.add_argument("body", help="enquiry body text (use '-' to read from stdin)")
    parser.add_argument("--backend", choices=BACKENDS, default="rules")
    parser.add_argument("--model", default=None, help="Claude model name (default: claude-sonnet-5-5 or $TRIAGE_MODEL)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD,
                        help="confidence below which an enquiry goes to human review")
    parser.add_argument("--verbose", action="store_true", help="show (redacted) log lines on stderr")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    body = sys.stdin.read() if args.body == "-" else args.body
    kwargs = {"model": args.model} if args.backend == "claude" and args.model else {}
    triager = Triager(get_backend(args.backend, **kwargs), threshold=args.threshold)
    outcome = triager.triage(args.subject, body)
    print(json.dumps(outcome.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
