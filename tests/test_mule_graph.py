"""Tests for mule_graph. Author: Ara Avetisyan"""
import pytest

from mule_graph.data import generate_network
from mule_graph.features import GRAPH, LOCAL, compute_features
from mule_graph.model import build_cases, evaluate


@pytest.fixture(scope="module")
def network():
    accounts, transfers = generate_network(1500, n_rings=6, seed=5)
    feats = compute_features(accounts, transfers)
    labels = feats[["account_id"]].merge(accounts, on="account_id")["is_mule"]
    return accounts, transfers, feats, labels


def test_generator(network):
    accounts, transfers, _, _ = network
    assert accounts.is_mule.sum() > 30
    assert (transfers.sender != transfers.receiver).all()
    assert set(transfers.sender).issubset(set(accounts.account_id))


def test_features_complete(network):
    _, _, feats, _ = network
    assert feats[LOCAL + GRAPH].notna().all().all()
    assert feats["senders_connectedness"].between(0, 1).all()


def test_model_and_cases(network):
    accounts, transfers, feats, labels = network
    res = evaluate(feats, labels)
    assert res.metrics["graph_pr_auc"] > 0.7
    cases = build_cases(res.scored, transfers, threshold=0.5)
    assert len(cases) >= 3
    mules = set(accounts.loc[accounts.is_mule == 1, "account_id"])
    first = cases.accounts.iloc[0].split(", ")
    assert sum(a in mules for a in first) / len(first) > 0.7
