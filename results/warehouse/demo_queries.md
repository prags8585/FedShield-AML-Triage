# Warehouse demo queries
Database: fedshield.duckdb

## Q1 Load audit: every table, checksum and row count

`SELECT table_name, rows_expected, rows_loaded, sha256_ok, rows_match FROM etl_audit ORDER BY rows_loaded DESC`

| table_name | rows_expected | rows_loaded | sha256_ok | rows_match |
|---|---|---|---|---|
| fact_transaction | 31898238 | 31898238 | True | True |
| dim_account | 2087786 | 2087786 | True | True |
| bridge_case_transaction | 1876432 | 1876432 | True | True |
| fact_case | 274821 | 274821 | True | True |
| dim_bank_client | 122333 | 122333 | True | True |
| dim_scheme | 2756 | 2756 | True | True |

(6 rows, 219 ms)

## Q2 Laundering by split (view v_split_summary)

`SELECT * FROM v_split_summary`

| split | transactions | laundering | laundering_pct |
|---|---|---|---|
| test | 6827332 | 7334.0 | 0.1074 |
| train | 18123266 | 19858.0 | 0.1096 |
| val | 6947640 | 8038.0 | 0.1157 |

(3 rows, 45 ms)

## Q3 Pseudo-branch clients (view v_client_summary)

`SELECT * FROM v_client_summary`

| client | transactions | laundering | laundering_pct | cross_client_pct |
|---|---|---|---|---|
| Europe | 8865300 | 11306.0 | 0.1275 | 9.3 |
| RestOfWorld | 9166867 | 6720.0 | 0.0733 | 8.0 |
| US-domestic | 13866071 | 17204.0 | 0.1241 | 16.5 |

(3 rows, 45 ms)

## Q4 Cases per split and label

`SELECT split, sum(label) AS positive_cases, sum(1 - label) AS negative_cases FROM fact_case GROUP BY 1 ORDER BY 1`

| split | positive_cases | negative_cases |
|---|---|---|
| test | 539.0 | 53900.0 |
| train | 1636.0 | 163600.0 |
| val | 546.0 | 54600.0 |

(3 rows, 1 ms)

## Q5 Positive test cases by scheme type (fact_case)

`SELECT scenario_type, count(*) AS cases FROM fact_case WHERE label = 1 AND split = 'test' GROUP BY 1 ORDER BY 2 DESC, 1`

| scenario_type | cases |
|---|---|
| FAN-IN | 78 |
| FAN-OUT | 78 |
| RANDOM | 73 |
| SCATTER-GATHER | 73 |
| GATHER-SCATTER | 63 |
| BIPARTITE | 62 |
| CYCLE | 59 |
| STACK | 53 |

(8 rows, 1 ms)

## Q6 Join across three tables: the transfers of one case

`SELECT c.case_id, t.txn_id, t.timestamp, t.payment_format, round(t.amount_paid, 2) AS amount_paid, t.is_laundering FROM fact_case c JOIN bridge_case_transaction b USING (case_id) JOIN fact_transaction t USING (txn_id) WHERE c.case_id = 'P00006' ORDER BY t.timestamp LIMIT 4`

| case_id | txn_id | timestamp | payment_format | amount_paid | is_laundering |
|---|---|---|---|---|---|
| P00006 | 1313233 | 2022-09-01 12:47:00 | ACH | 5117406.94 | 1 |
| P00006 | 1313224 | 2022-09-01 18:16:00 | ACH | 2266.59 | 1 |
| P00006 | 1313223 | 2022-09-01 19:51:00 | ACH | 15206.94 | 1 |
| P00006 | 1313226 | 2022-09-02 00:08:00 | ACH | 13065.12 | 1 |

(4 rows, 4 ms)

## Q7 Integrity check: transfers that belong to cases of two splits (must be 0)

`SELECT count(*) AS offending_transfers FROM (SELECT b.txn_id FROM bridge_case_transaction b JOIN fact_case c USING (case_id) GROUP BY b.txn_id HAVING count(DISTINCT c.split) > 1)`

| offending_transfers |
|---|
| 0 |

(1 rows, 47 ms)
