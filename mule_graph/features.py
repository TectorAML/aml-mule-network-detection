"""Account-level and graph features.

Author: Ara Avetisyan

LOCAL features use only the account's own transactions (what a classic
per-customer monitoring rule sees). GRAPH features use the network around
the account. Neither uses labels, so computing them on the full graph is safe.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

LOCAL = ["account_age_days", "n_in", "n_out", "log_sum_in", "log_sum_out",
         "pass_through", "median_dwell_h"]
GRAPH = ["uniq_senders", "uniq_receivers", "pagerank", "reciprocity", "clustering",
         "senders_connectedness", "nbr_pass_through", "nbr_young_share", "nbr_dwell_h",
         "two_hop_out"]


def build_graph(transfers: pd.DataFrame) -> nx.DiGraph:
    agg = transfers.groupby(["sender", "receiver"]).agg(amount=("amount", "sum"),
                                                        n=("amount", "size")).reset_index()
    G = nx.DiGraph()
    G.add_weighted_edges_from(agg[["sender", "receiver", "amount"]].itertuples(index=False))
    return G


def _dwell(transfers: pd.DataFrame) -> pd.Series:
    """Median hours between money arriving and the next outgoing payment."""
    inc = transfers[["receiver", "t_hours"]].rename(columns={"receiver": "acc", "t_hours": "t_in"})
    out = transfers[["sender", "t_hours"]].rename(columns={"sender": "acc", "t_hours": "t_out"})
    inc, out = inc.sort_values("t_in"), out.sort_values("t_out")
    m = pd.merge_asof(out, inc, left_on="t_out", right_on="t_in", by="acc", direction="backward")
    m["dwell"] = m.t_out - m.t_in
    return m.dropna().groupby("acc")["dwell"].median()


def compute_features(accounts: pd.DataFrame, transfers: pd.DataFrame) -> pd.DataFrame:
    f = accounts.set_index("account_id")[["account_age_days"]].copy()
    g_in = transfers.groupby("receiver")["amount"]
    g_out = transfers.groupby("sender")["amount"]
    f["n_in"] = g_in.size()
    f["n_out"] = g_out.size()
    f["log_sum_in"] = np.log1p(g_in.sum())
    f["log_sum_out"] = np.log1p(g_out.sum())
    f = f.fillna({"n_in": 0, "n_out": 0, "log_sum_in": 0, "log_sum_out": 0})
    f["pass_through"] = (np.expm1(f.log_sum_out) / np.expm1(f.log_sum_in).replace(0, np.nan)).clip(0, 5)
    f["median_dwell_h"] = _dwell(transfers)
    f = f.fillna({"pass_through": 0, "median_dwell_h": 24 * 90})

    G = build_graph(transfers)
    G.add_nodes_from(f.index)
    U = G.to_undirected()
    pr = nx.pagerank(G, weight="weight")
    clus = nx.clustering(U)
    f["uniq_senders"] = [G.in_degree(a) for a in f.index]
    f["uniq_receivers"] = [G.out_degree(a) for a in f.index]
    f["pagerank"] = [pr.get(a, 0) * len(f) for a in f.index]
    f["clustering"] = [clus.get(a, 0) for a in f.index]
    f["reciprocity"] = [
        (sum(G.has_edge(v, a) for v in G.successors(a)) / G.out_degree(a)) if G.out_degree(a) else 0
        for a in f.index
    ]

    young = (f.account_age_days < 120).astype(float)
    pt, dw = f.pass_through.to_dict(), f.median_dwell_h.to_dict()
    sc, nps, nys, nds, two = [], [], [], [], []
    for a in f.index:
        senders = list(G.predecessors(a))
        # do the people paying me know each other? Victims of a mule usually don't.
        if len(senders) > 1:
            sub = U.subgraph(senders)
            sc.append(sub.number_of_edges() / (len(senders) * (len(senders) - 1) / 2))
        else:
            sc.append(1.0)
        nbrs = set(G.successors(a)) | set(senders)
        if nbrs:
            nps.append(np.mean([pt[n] for n in nbrs]))
            nys.append(young.loc[list(nbrs)].mean())
            nds.append(np.median([dw[n] for n in nbrs]))
        else:
            nps.append(0); nys.append(0); nds.append(24 * 90)
        two.append(len({w for v in G.successors(a) for w in G.successors(v)} - {a}))
    f["senders_connectedness"] = sc
    f["nbr_pass_through"] = nps
    f["nbr_young_share"] = nys
    f["nbr_dwell_h"] = nds
    f["two_hop_out"] = two
    return f.reset_index().rename(columns={"index": "account_id"})
