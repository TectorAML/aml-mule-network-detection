"""Mule classifier, local-vs-graph comparison and case building.

Author: Ara Avetisyan
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .features import GRAPH, LOCAL, build_graph


def _clf() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          l2_regularization=1.0, random_state=0)


def false_positives_at_recall(y, s, recall: float) -> int:
    p, r, _ = precision_recall_curve(y, s)
    ok = np.where(r[:-1] >= recall)[0]
    i = ok[-1]
    tp = recall * y.sum()
    return int(round(tp / p[i] - tp)) if p[i] > 0 else int(len(y))


@dataclass
class MuleResult:
    scored: pd.DataFrame
    metrics: dict
    importance: pd.DataFrame
    model: HistGradientBoostingClassifier


def evaluate(feats: pd.DataFrame, labels: pd.Series, recall: float = 0.9, seed: int = 0) -> MuleResult:
    """Out-of-fold scores for every account (5-fold), local vs local+graph."""
    y = labels.to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    metrics = {"n_accounts": int(len(y)), "n_mules": int(y.sum()), "recall_target": recall}
    scores = {}
    for name, cols in [("local", LOCAL), ("graph", LOCAL + GRAPH)]:
        s = cross_val_predict(_clf(), feats[cols], y, cv=cv, method="predict_proba")[:, 1]
        scores[name] = s
        metrics[f"{name}_pr_auc"] = round(average_precision_score(y, s), 4)
        metrics[f"{name}_roc_auc"] = round(roc_auc_score(y, s), 4)
        metrics[f"{name}_false_positives_at_recall"] = false_positives_at_recall(y, s, recall)

    # importance is measured on held-out accounts, not on the data the model was fitted to
    X = feats[LOCAL + GRAPH]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    pi = permutation_importance(_clf().fit(X_tr, y_tr), X_te, y_te, scoring="average_precision",
                                n_repeats=10, random_state=seed)
    model = _clf().fit(X, y)
    importance = (pd.DataFrame({"feature": LOCAL + GRAPH, "importance": pi.importances_mean,
                                "type": ["local"] * len(LOCAL) + ["graph"] * len(GRAPH)})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    scored = feats.copy()
    scored["score_local"] = scores["local"].round(4)
    scored["score"] = scores["graph"].round(4)
    scored["is_mule"] = y
    scored = scored.sort_values("score", ascending=False).reset_index(drop=True)
    return MuleResult(scored, metrics, importance, model)


def build_cases(scored: pd.DataFrame, transfers: pd.DataFrame, threshold: float = 0.5,
                min_size: int = 3) -> pd.DataFrame:
    """Group suspicious accounts into investigation cases.

    Suspicious accounts that transact with each other are linked; Louvain
    community detection (money-weighted) then splits big clusters where
    separate rings touch through a few small, ordinary payments.
    """
    sus = set(scored.loc[scored.score >= threshold, "account_id"])
    G = build_graph(transfers).to_undirected()
    H = G.subgraph(sus)
    score = scored.set_index("account_id")["score"]
    groups = nx.community.louvain_communities(H, weight="weight", resolution=1.0, seed=0)
    rows = []
    for k, comp in enumerate(sorted(groups, key=len, reverse=True)):
        if len(comp) < min_size:
            continue
        inner = transfers[transfers.sender.isin(comp) & transfers.receiver.isin(comp)]
        inflow = transfers[~transfers.sender.isin(comp) & transfers.receiver.isin(comp)]
        rows.append({
            "case_id": f"CASE{k + 1:03d}",
            "n_accounts": len(comp),
            "mean_score": round(float(score.loc[list(comp)].mean()), 3),
            "external_senders": inflow.sender.nunique(),
            "inflow_amd": int(inflow.amount.sum()),
            "internal_flow_amd": int(inner.amount.sum()),
            "accounts": ", ".join(sorted(comp)),
        })
    return pd.DataFrame(rows)


def draw_case(case_accounts: list[str], transfers: pd.DataFrame, scored: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    case = set(case_accounts)
    t = transfers[transfers.receiver.isin(case) | transfers.sender.isin(case)]
    G = build_graph(t)
    score = scored.set_index("account_id")["score"]
    colors = ["#d62728" if n in case else "#9e9e9e" for n in G.nodes]
    sizes = [60 + 340 * score.get(n, 0) if n in case else 25 for n in G.nodes]
    pos = nx.spring_layout(G, seed=3, k=0.6)
    fig, ax = plt.subplots(figsize=(9, 7), dpi=120)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35, arrowsize=8, width=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=sizes)
    nx.draw_networkx_labels(G, pos, labels={n: n[-4:] for n in case if n in G}, font_size=7, ax=ax)
    ax.set_title("Investigation case: suspected mules (red) and their counterparties (grey)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
