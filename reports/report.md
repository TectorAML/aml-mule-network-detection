# Money-mule network detection — report

Author: Ara Avetisyan

Accounts: 5,000 · transfers: 47,601 · planted mules: 156 in 15 rings

## Does the network help? (5-fold out-of-fold scores)

| Features | PR-AUC | ROC-AUC | False positives at 90% recall |
|---|---|---|---|
| Account only (local) | 0.923 | 0.987 | 26 |
| Account + network (graph) | **0.951** | **0.993** | **8** |

Rings with at least one member in the top 150: **15/15**

## Most useful features (permutation importance)

| feature               |   importance | type   |
|:----------------------|-------------:|:-------|
| log_sum_out           |       0.0819 | local  |
| pagerank              |       0.0803 | graph  |
| median_dwell_h        |       0.0680 | local  |
| senders_connectedness |       0.0451 | graph  |
| n_in                  |       0.0291 | local  |
| clustering            |       0.0149 | graph  |
| uniq_senders          |       0.0115 | graph  |
| account_age_days      |       0.0110 | local  |
| nbr_young_share       |       0.0101 | graph  |
| nbr_pass_through      |       0.0073 | graph  |

## Investigation cases (Louvain communities of linked accounts with score ≥ 0.5)

Cases found: 15

| case_id   |   n_accounts |   mean_score |   external_senders |   inflow_amd |   internal_flow_amd |   true_mule_share |
|:----------|-------------:|-------------:|-------------------:|-------------:|--------------------:|------------------:|
| CASE001   |           12 |        0.969 |                 94 |     17432900 |            16628300 |              1    |
| CASE002   |           12 |        0.934 |                117 |     22761400 |            24288300 |              0.92 |
| CASE003   |           11 |        0.94  |                 92 |     16844300 |            15537200 |              0.91 |
| CASE004   |           10 |        0.984 |                 88 |     14821900 |            15882700 |              1    |
| CASE005   |           10 |        0.906 |                 89 |     17433600 |            18316800 |              0.9  |
| CASE006   |           10 |        0.965 |                 89 |     14171400 |            19071700 |              1    |
| CASE007   |           10 |        0.951 |                 90 |     18792000 |            14200100 |              0.9  |
| CASE008   |           10 |        0.959 |                 73 |     14999600 |            13788400 |              1    |
| CASE009   |            9 |        0.898 |                 78 |     13043500 |            18072500 |              1    |
| CASE010   |            9 |        0.92  |                 66 |     12576000 |            10149100 |              1    |

![case graph](case_graph.png)
