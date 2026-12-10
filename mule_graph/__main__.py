"""Command line interface.

Author: Ara Avetisyan

    python -m mule_graph demo --accounts 5000 --rings 15 --out reports
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import generate_network
from .features import compute_features
from .model import build_cases, draw_case, evaluate


def cmd_demo(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    accounts, transfers = generate_network(args.accounts, args.rings, seed=args.seed)
    transfers.to_csv(out / "transfers.csv", index=False)
    feats = compute_features(accounts, transfers)
    labels = feats[["account_id"]].merge(accounts, on="account_id")["is_mule"]
    res = evaluate(feats, labels, recall=args.recall)

    ring = accounts.set_index("account_id")["ring_id"]
    res.scored["true_ring"] = res.scored.account_id.map(ring)
    top = res.scored.head(args.top)
    rings_hit = top.loc[top.true_ring >= 0, "true_ring"].nunique()
    res.metrics["rings_with_member_in_top"] = f"{rings_hit}/{args.rings}"
    res.metrics["top_n"] = args.top

    cases = build_cases(res.scored, transfers, threshold=args.threshold)
    if len(cases):
        mules = set(accounts.loc[accounts.is_mule == 1, "account_id"])
        cases["true_mule_share"] = [
            round(sum(a in mules for a in c.split(", ")) / n, 2)
            for c, n in zip(cases.accounts, cases.n_accounts)
        ]
        draw_case(cases.accounts.iloc[0].split(", "), transfers, res.scored, out / "case_graph.png")
    cases.to_csv(out / "cases.csv", index=False)
    res.scored.head(500).to_csv(out / "top_accounts.csv", index=False)
    res.importance.to_csv(out / "feature_importance.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(res.metrics, indent=2))

    m = res.metrics
    report = f"""# Money-mule network detection — report

Author: Ara Avetisyan

Accounts: {m['n_accounts']:,} · transfers: {len(transfers):,} · planted mules: {m['n_mules']} in {args.rings} rings

## Does the network help? (5-fold out-of-fold scores)

| Features | PR-AUC | ROC-AUC | False positives at {m['recall_target']:.0%} recall |
|---|---|---|---|
| Account only (local) | {m['local_pr_auc']:.3f} | {m['local_roc_auc']:.3f} | {m['local_false_positives_at_recall']} |
| Account + network (graph) | **{m['graph_pr_auc']:.3f}** | **{m['graph_roc_auc']:.3f}** | **{m['graph_false_positives_at_recall']}** |

Rings with at least one member in the top {args.top}: **{m['rings_with_member_in_top']}**

## Most useful features (permutation importance)

{res.importance.head(10).to_markdown(index=False, floatfmt='.4f')}

## Investigation cases (Louvain communities of linked accounts with score ≥ {args.threshold})

Cases found: {len(cases)}

{cases.drop(columns='accounts').head(10).to_markdown(index=False) if len(cases) else 'No cases.'}

![case graph](case_graph.png)
"""
    (out / "report.md").write_text(report)
    print(report)


def main() -> None:
    p = argparse.ArgumentParser(prog="mule_graph", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="generate a network, train, build cases")
    d.add_argument("--accounts", type=int, default=5000)
    d.add_argument("--rings", type=int, default=15)
    d.add_argument("--seed", type=int, default=11)
    d.add_argument("--recall", type=float, default=0.9)
    d.add_argument("--threshold", type=float, default=0.5)
    d.add_argument("--top", type=int, default=150)
    d.add_argument("--out", default="reports")
    d.set_defaults(func=cmd_demo)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
