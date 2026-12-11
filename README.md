# Money-Mule Network Detection with Graph Machine Learning

[![CI](https://github.com/TectorAML/aml-mule-network-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/TectorAML/aml-mule-network-detection/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Author:** Ara Avetisyan — AML/CFT Compliance Officer

A money mule seldom looks suspicious on its own. The pattern only becomes clear once you look at who sends it money and where the money goes next. This project builds a **transfer network**, computes **graph features** for every account, trains a classifier, and groups suspicious accounts into **investigation cases** with Louvain community detection.

The key question it answers is **how much the network adds compared with looking at each account alone.**

## Results (5,000 accounts, ~47,600 transfers, 143 mules in 15 rings)

Out-of-fold scores from 5-fold cross-validation:

| Features | PR-AUC | ROC-AUC | False positives at 90% recall |
|---|---|---|---|
| Account only (classic monitoring view) | 0.923 | 0.987 | 26 |
| **Account + network** | **0.951** | **0.993** | **8** |

At the same detection rate, adding network features cut false positives by **about 3×**. All 15 rings have at least one member among the top 150 accounts, and Louvain turns the flagged accounts into separate cases, one per ring:

| Case | Accounts | External senders (victims) | Inflow, AMD | Share that are real mules |
|---|---|---|---|---|
| CASE001 | 12 | 94 | 17.4M | 100% |
| CASE002 | 12 | 117 | 22.8M | 92% |
| CASE003 | 11 | 92 | 16.8M | 91% |

![case graph](reports/case_graph.png)

Full output: [`reports/report.md`](reports/report.md) · cases: [`reports/cases.csv`](reports/cases.csv)

## The synthetic network

The network is built so that simple rules do **not** work:

- **Legitimate hubs:** merchants and utilities receive from hundreds of people, and payroll accounts pay out to many.
- **Legitimate relays:** salary comes in and rent goes out within hours, so a high pass-through rate alone is not enough.
- **New customers:** 12% of ordinary customers have young accounts, and 65% of mules are recruited *existing* customers.
- **Communities:** ordinary customers transact inside social circles of about 30 people, so the people paying them usually know each other.
- **Mule rings:** victims pay first-layer mules, which forward 90–98% within 1–72 hours to a second layer, which pays out to cash-out accounts.

## Features

| Local (one account) | Graph (network around it) |
|---|---|
| account age | unique senders / receivers |
| number and sum of incoming/outgoing transfers | PageRank (money-weighted) |
| pass-through ratio (out / in) | clustering coefficient, reciprocity |
| median dwell time (hours from money in to money out) | **senders' connectedness**: do the people paying this account know each other? |
| | neighbours' pass-through, dwell time and share of young accounts |
| | two-hop reach |

*Senders' connectedness* is the feature most specific to mules. A family's payments come from people who know each other, while a mule is paid by unrelated victims.

## Quick start

```bash
git clone https://github.com/TectorAML/aml-mule-network-detection.git
cd aml-mule-network-detection
pip install -r requirements.txt
python -m mule_graph demo --accounts 5000 --rings 15 --out reports
python -m pytest -q
```

## Project structure

```
mule_graph/
  data.py        synthetic transfer network with mule rings
  features.py    local and graph features (networkx)
  model.py       classifier, local-vs-graph comparison, Louvain cases, case drawing
  __main__.py    CLI
tests/           pytest suite
reports/         generated report, cases, top accounts, case graph
```

## Taking it further

- Replace the hand-built neighbour features with a graph neural network (GraphSAGE / GAT in PyTorch Geometric).
- Use time-windowed graphs, so that a ring appearing within one week is caught that week.
- Feed confirmed cases back in as labels and retrain. Track rings, not just accounts.

## Disclaimer

All data is synthetic, and no real customer or transaction data is used. The figures demonstrate the method and are not a performance claim.

## License

MIT © 2026 Ara Avetisyan
