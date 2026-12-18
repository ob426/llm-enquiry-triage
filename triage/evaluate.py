"""Evaluation harness: python -m triage.evaluate --backend rules|claude

Runs every enquiry in the labelled synthetic dataset through the full pipeline and
reports category metrics, urgency and complaint detection, and routing statistics.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .backends import BACKENDS, BackendUnavailable, get_backend
from .metrics import accuracy, confusion_matrix, per_class_report
from .pipeline import Triager
from .routing import APPROVE_DRAFT, DEFAULT_CONFIDENCE_THRESHOLD, HUMAN_REVIEW, ROUTES, SPAM_QUARANTINE
from .schema import CATEGORIES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "data" / "enquiries.jsonl"


def load_dataset(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    required = {"id", "subject", "body", "category", "urgency", "is_complaint"}
    if missing := required - set(df.columns):
        raise ValueError(f"dataset is missing columns: {sorted(missing)}")
    return df


def run_predictions(df: pd.DataFrame, triager: Triager) -> pd.DataFrame:
    records = []
    for row in df.itertuples(index=False):
        outcome = triager.triage(row.subject, row.body)
        r = outcome.result
        records.append({
            "id": row.id,
            "true_category": row.category,
            "pred_category": r.category,
            "true_urgency": row.urgency,
            "pred_urgency": r.urgency,
            "true_complaint": bool(row.is_complaint),
            "pred_complaint": r.is_complaint,
            "confidence": r.confidence,
            "route": outcome.decision.route,
            "route_reasons": ",".join(outcome.decision.reasons),
            "backend_used": outcome.backend_used,
            "fell_back": outcome.fell_back,
            "latency_ms": round(outcome.latency_ms, 1),
        })
    return pd.DataFrame(records)


def routing_stats(preds: pd.DataFrame) -> dict:
    """How well routing protects the cases a person must see."""
    should_reach_human = (preds["true_urgency"] == "high") | preds["true_complaint"]
    sent_to_human = preds["route"] == HUMAN_REVIEW
    to_approval = preds["route"] == APPROVE_DRAFT
    quarantined = preds["route"] == SPAM_QUARANTINE

    reason_counts: dict[str, int] = {}
    for reasons in preds["route_reasons"]:
        for reason in filter(None, reasons.split(",")):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    n_must = int(should_reach_human.sum())
    n_routine = int((~should_reach_human).sum())
    return {
        "route_counts": {route: int((preds["route"] == route).sum()) for route in ROUTES},
        "route_reason_counts": dict(sorted(reason_counts.items())),
        "must_reach_human": n_must,
        "must_reach_human_caught": int((should_reach_human & sent_to_human).sum()),
        "safety_recall": float((should_reach_human & sent_to_human).sum() / n_must) if n_must else None,
        "routine_items": n_routine,
        "routine_escalated": int((~should_reach_human & sent_to_human).sum()),
        "approve_draft_wrong_category": int((to_approval & (preds["true_category"] != preds["pred_category"])).sum()),
        "non_spam_quarantined": int((quarantined & (preds["true_category"] != "spam")).sum()),
        "share_needing_human_review": float(sent_to_human.mean()),
    }


def compute_metrics(preds: pd.DataFrame) -> dict:
    labels = list(CATEGORIES)
    report = per_class_report(preds["true_category"], preds["pred_category"], labels)
    cm = confusion_matrix(preds["true_category"], preds["pred_category"], labels)

    tc, pc = preds["true_complaint"], preds["pred_complaint"]
    complaint_tp = int((tc & pc).sum())
    return {
        "n": len(preds),
        "category_accuracy": accuracy(preds["true_category"], preds["pred_category"]),
        "per_class": report.round(3).to_dict(orient="index"),
        "confusion_matrix": {"labels": labels, "matrix": cm.to_numpy().tolist()},
        "urgency_accuracy": accuracy(preds["true_urgency"], preds["pred_urgency"]),
        "complaint_precision": complaint_tp / int(pc.sum()) if pc.sum() else 0.0,
        "complaint_recall": complaint_tp / int(tc.sum()) if tc.sum() else 0.0,
        "routing": routing_stats(preds),
        "fallbacks": int(preds["fell_back"].sum()),
        "mean_latency_ms": float(preds["latency_ms"].mean()),
    }


def save_figures(preds: pd.DataFrame, metrics: dict, backend: str, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    labels = metrics["confusion_matrix"]["labels"]
    matrix = metrics["confusion_matrix"]["matrix"]
    paths = []

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    vmax = max(max(r) for r in matrix) or 1
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > vmax / 2 else "#222222", fontsize=10)
    ax.set_title(f"Category confusion matrix ({backend} backend, n={metrics['n']})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = out_dir / f"confusion_matrix_{backend}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    counts = metrics["routing"]["route_counts"]
    reasons = metrics["routing"]["route_reason_counts"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    colours = {"approve_draft": "#4C78A8", "human_review": "#E45756", "spam_quarantine": "#9D9D9D"}
    ax1.bar(list(counts), list(counts.values()), color=[colours[r] for r in counts])
    ax1.set_title("Where enquiries were routed")
    ax1.set_ylim(0, max(counts.values()) * 1.15 + 1)
    ax1.set_ylabel("Enquiries")
    for i, v in enumerate(counts.values()):
        ax1.text(i, v + 0.3, str(v), ha="center")
    review_reasons = {k: v for k, v in reasons.items() if k not in ("routine", "spam")}
    ax2.barh(list(review_reasons), list(review_reasons.values()), color="#E45756")
    ax2.set_title("Why items went to human review\n(an item can have several reasons)")
    ax2.set_xlabel("Enquiries")
    fig.suptitle(f"Routing breakdown ({backend} backend)")
    fig.tight_layout()
    path = out_dir / f"routing_{backend}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths


def print_summary(metrics: dict, backend: str) -> None:
    per_class = pd.DataFrame(metrics["per_class"]).T
    r = metrics["routing"]
    print(f"\nBackend: {backend}   enquiries: {metrics['n']}   fallbacks: {metrics['fallbacks']}")
    print(f"Category accuracy: {metrics['category_accuracy']:.3f}")
    print(per_class.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nConfusion matrix (rows = true, columns = predicted):")
    cm = pd.DataFrame(metrics["confusion_matrix"]["matrix"],
                      index=metrics["confusion_matrix"]["labels"],
                      columns=metrics["confusion_matrix"]["labels"])
    print(cm.to_string())
    print(f"\nUrgency accuracy: {metrics['urgency_accuracy']:.3f}")
    print(f"Complaint precision / recall: {metrics['complaint_precision']:.3f} / {metrics['complaint_recall']:.3f}")
    print("\nRouting:")
    for route, count in r["route_counts"].items():
        print(f"  {route:<16}{count}")
    print(f"  reasons: {r['route_reason_counts']}")
    print(f"  high-urgency or complaint items reaching a human: "
          f"{r['must_reach_human_caught']}/{r['must_reach_human']}")
    print(f"  routine items escalated anyway: {r['routine_escalated']}/{r['routine_items']}")
    print(f"  non-spam items quarantined as spam: {r['non_spam_quarantined']}")
    print(f"  items sent for draft approval with the wrong category: "
          f"{r['approve_draft_wrong_category']}/{r['route_counts'][APPROVE_DRAFT]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m triage.evaluate")
    parser.add_argument("--backend", choices=BACKENDS, default="rules")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT, help="folder for results/ and figures/")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    kwargs = {"model": args.model} if args.backend == "claude" and args.model else {}
    backend = get_backend(args.backend, **kwargs)
    if args.backend == "claude":
        # Fail fast rather than silently scoring the rule-based fallback as if it were Claude.
        try:
            backend.client
        except BackendUnavailable as exc:
            print(f"Cannot evaluate the Claude backend: {exc}", file=sys.stderr)
            return 2

    df = load_dataset(args.data)
    preds = run_predictions(df, Triager(backend, threshold=args.threshold))
    metrics = compute_metrics(preds)
    metrics["backend"] = args.backend
    if args.backend == "claude":
        metrics["model"] = backend.model
    metrics["threshold"] = args.threshold

    results_dir = args.out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"metrics_{args.backend}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    preds.to_csv(results_dir / f"predictions_{args.backend}.csv", index=False)

    print_summary(metrics, args.backend)
    if metrics["fallbacks"]:
        print(f"\nWARNING: {metrics['fallbacks']} enquiries fell back to the rules backend; "
              "those rows are not Claude predictions.")
    if not args.no_figures:
        for path in save_figures(preds, metrics, args.backend, args.out / "figures"):
            print(f"Saved {path.relative_to(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
