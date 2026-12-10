"""Synthetic money-transfer network with planted money-mule rings.

Author: Ara Avetisyan

Normal life: people send money mostly inside a small circle of contacts;
merchants/utilities receive from many people (legitimate hubs); payroll
accounts send to many; some legitimate "relay" accounts receive and pay out
quickly (salary in, rent out) so that pass-through alone is not a giveaway.

Mule rings: fraud victims (ordinary accounts) send to a first layer of mules,
each mule forwards most of the money within hours to a second layer, which
pays out to cash-out accounts. Some mules are new accounts, some are recruited
existing customers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_H = 90 * 24  # 90 days of activity


def generate_network(n_accounts: int = 5000, n_rings: int = 15, seed: int = 11):
    """Return ``(accounts, transfers)`` DataFrames."""
    rng = np.random.default_rng(seed)
    ids = np.array([f"ACC{i:05d}" for i in range(n_accounts)])
    role = np.array(["person"] * n_accounts, dtype=object)
    age = rng.integers(30, 4000, n_accounts)

    n_merch, n_pay = int(n_accounts * 0.01), int(n_accounts * 0.004)
    perm = rng.permutation(n_accounts)
    merch, pay = perm[:n_merch], perm[n_merch:n_merch + n_pay]
    relay = perm[n_merch + n_pay:n_merch + n_pay + int(n_accounts * 0.03)]
    role[merch], role[pay], role[relay] = "merchant", "payroll", "relay"
    people = np.where(role == "person")[0]

    rows = []  # (sender, receiver, amount, t)

    # ~12% of ordinary customers are new, so "young account" alone is weak evidence
    newcomers = rng.choice(people, int(len(people) * 0.12), replace=False)
    age[newcomers] = rng.integers(5, 120, len(newcomers))

    # social circles live inside communities of ~30 people (family, village, workplace),
    # so the people who pay you usually know each other
    community = rng.integers(0, max(1, n_accounts // 30), n_accounts)
    members_of = pd.Series(np.arange(n_accounts)).groupby(community).apply(np.array).to_dict()
    circles = {i: rng.choice(members_of[community[i]], min(len(members_of[community[i]]), rng.integers(3, 9)),
                             replace=False) for i in range(n_accounts)}
    for i in people:
        for _ in range(rng.poisson(6)):
            j = rng.choice(circles[i]) if rng.random() < 0.85 else rng.integers(n_accounts)
            if j != i:
                rows.append((i, j, rng.lognormal(11, 0.9), rng.uniform(0, HORIZON_H)))
        for _ in range(rng.poisson(3)):  # pay merchants / utilities
            rows.append((i, rng.choice(merch), rng.lognormal(10.5, 0.7), rng.uniform(0, HORIZON_H)))
    for p in pay:  # monthly payroll
        staff = rng.choice(n_accounts, rng.integers(20, 60), replace=False)
        for month in range(3):
            for s in staff:
                rows.append((p, s, rng.lognormal(12.5, 0.3), month * 720 + rng.uniform(0, 24)))
    for r in relay:  # salary in, quickly paid out to 1-2 fixed payees
        payees = rng.choice(n_accounts, 2, replace=False)
        for month in range(3):
            t, amt = month * 720 + rng.uniform(0, 48), rng.lognormal(12.3, 0.3)
            rows.append((rng.choice(pay), r, amt, t))
            rows.append((r, payees[0], amt * rng.uniform(0.6, 0.95), t + rng.uniform(1, 30)))

    # mule rings
    is_mule = np.zeros(n_accounts, dtype=int)
    ring_id = np.full(n_accounts, -1)
    candidates = rng.permutation(people)
    sizes = [(rng.integers(4, 9), rng.integers(2, 4), rng.integers(1, 3)) for _ in range(n_rings)]
    n_mules = int(sum(sum(x) for x in sizes))
    victim_pool = candidates[n_mules:]  # victims are never mules of another ring
    pos = 0
    for ring, (l1n, l2n, con) in enumerate(sizes):
        members = candidates[pos:pos + l1n + l2n + con]
        pos += len(members)
        l1, l2, cash = members[:l1n], members[l1n:l1n + l2n], members[l1n + l2n:]
        is_mule[members], ring_id[members] = 1, ring
        role[members] = "mule"
        new = rng.random(len(members)) < 0.35
        age[members[new]] = rng.integers(5, 90, new.sum())
        start = rng.uniform(0, HORIZON_H - 400)
        for m in l1:
            victims = rng.choice(victim_pool, rng.integers(3, 12), replace=False)
            for v in victims:
                t, amt = start + rng.uniform(0, 300), rng.lognormal(12.0, 0.6)
                rows.append((v, m, amt, t))
                tgt = rng.choice(l2)
                t2 = t + rng.uniform(1, 72)
                rows.append((m, tgt, amt * rng.uniform(0.9, 0.98), t2))
                rows.append((tgt, rng.choice(cash), amt * rng.uniform(0.85, 0.95), t2 + rng.uniform(1, 48)))

    tr = pd.DataFrame(rows, columns=["s", "r", "amount", "t_hours"])
    tr = tr[tr.s != tr.r].sort_values("t_hours").reset_index(drop=True)
    transfers = pd.DataFrame({
        "tx_id": [f"TX{i:07d}" for i in range(len(tr))],
        "sender": ids[tr.s.to_numpy()],
        "receiver": ids[tr.r.to_numpy()],
        "amount": tr.amount.round(-2),
        "t_hours": tr.t_hours.round(2),
    })
    accounts = pd.DataFrame({"account_id": ids, "account_age_days": age, "role": role,
                             "ring_id": ring_id, "is_mule": is_mule})
    return accounts, transfers
