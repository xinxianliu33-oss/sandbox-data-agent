# RAG 业务口径补丁对照评测报告 (RAG Off vs RAG On)

## 1. 端到端量化对比总表 (12 道口径敏感题)

| 配置 | 正确题数 | 准确率 (%) | Top-3 召回率 (Recall@3) | 平均单题 Token | 平均单题 Token 增量 | 平均耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RAG Off (use_rag=False)` | 3/12 | 25.0% | N/A | 2843.8 | 0.0 (基线) | 5.83 |
| `RAG On (use_rag=True)` | 12/12 | **100.0%** (+75.0 pp) | **100.0%** (12/12) | 2975.4 | **+131.6** (+4.6%) | 5.54 |

## 2. 检索层消融对比 (Recall@1 & Recall@3: BM25 vs Vector vs Hybrid RRF)

| 检索策略 | 总体 Recall@1 | 总体 Recall@3 | 显式术语题 (Explicit) | 口语/同义词题 (Colloquial) |
| :--- | :---: | :---: | :---: | :---: |
| `BM25-only` | 75.0% (9/12) | 91.7% (11/12) | 100.0% (5/5) | 85.7% (6/7) |
| `Vector-only` | 91.7% (11/12) | 100.0% (12/12) | 100.0% (5/5) | 100.0% (7/7) |
| `Hybrid (RRF)` | 91.7% (11/12) | 100.0% (12/12) | 100.0% (5/5) | 100.0% (7/7) |

## 3. 逐题明细与检索命中情况

| Task ID | Style | Expected Doc | RAG Off | RAG On | RRF Top-3 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `rag_001` | explicit | `metric_sales_valid_net_rev` | FAIL | PASS | `metric_sales_valid_net_rev, metric_cn_approved_sales, metric_sales_gmv_gross` |
| `rag_002` | colloquial | `metric_sales_contribution_profit` | FAIL | PASS | `metric_sales_contribution_profit, metric_fin_net_settled_cost, metric_store_visitor_net_value` |
| `rag_003` | explicit | `metric_sales_b2b_valid_aov` | FAIL | PASS | `metric_sales_b2b_valid_aov, metric_ecom_weighted_aov, metric_ecom_qualified_cvr` |
| `rag_004` | explicit | `metric_ecom_net_roas` | FAIL | PASS | `metric_ecom_net_roas, metric_store_visitor_net_value, metric_sales_valid_net_rev` |
| `rag_005` | colloquial | `metric_ecom_effective_cac` | FAIL | PASS | `metric_ecom_effective_cac, metric_ecom_weighted_aov, metric_store_avg_ticket_per_visitor` |
| `rag_006` | colloquial | `metric_ecom_qualified_cvr` | PASS | PASS | `metric_ecom_qualified_cvr, metric_hr_core_attrition, metric_store_avg_ticket_per_visitor` |
| `rag_007` | colloquial | `metric_hr_core_attrition` | PASS | PASS | `metric_hr_core_attrition, metric_hr_fully_loaded_cost, metric_store_qualified_op_margin` |
| `rag_008` | colloquial | `metric_hr_fully_loaded_cost` | PASS | PASS | `metric_hr_fully_loaded_cost, metric_store_visitor_net_value, metric_store_qualified_op_margin` |
| `rag_009` | explicit | `metric_store_qualified_op_margin` | FAIL | PASS | `metric_store_qualified_op_margin, metric_store_visitor_net_value, metric_store_avg_ticket_per_visitor` |
| `rag_010` | colloquial | `metric_store_visitor_net_value` | FAIL | PASS | `metric_store_avg_ticket_per_visitor, metric_store_qualified_op_margin, metric_store_visitor_net_value` |
| `rag_011` | explicit | `metric_fin_net_settled_cost` | FAIL | PASS | `metric_fin_net_settled_cost, metric_sales_valid_net_rev, metric_cn_approved_sales` |
| `rag_012` | colloquial | `metric_cn_approved_sales` | FAIL | PASS | `metric_cn_approved_sales, metric_sales_valid_net_rev, metric_fin_net_settled_cost` |

## 4. 典型修复案例（错 → 对，共 9 例，展示前 4 例）

### 案例 `rag_001` (explicit)
- **问题**：请按公司业务口径计算该销售表的核定净营收（Validated Net Revenue）。
- **标准真值**：`1400367.571`（目标口径：`metric_sales_valid_net_rev`）
- **RAG Off（失败）**：No extracted number matched expected 1400367.571 (rel_tol=0.01, abs_tol=0.01; extracted=[360.0, 10.0, 64.0, 64.0, 64.0, 64.0, 64.0, 0.0, 0.0, 0.0])；输出片段：`Raw shape: (360, 10)`
- **RAG On（修复）**：召回 `['metric_sales_valid_net_rev', 'metric_cn_approved_sales', 'metric_sales_gmv_gross']`；校验：Matched numeric value 1400367.57 (expected 1400367.571)；输出片段：`=== DATA QUALITY CHECK ===`

### 案例 `rag_002` (colloquial)
- **问题**：把物流履约开支和电商平台抽佣都扣掉之后，所有订单实际留存的贡献盈利总额是多少？
- **标准真值**：`505957.6123`（目标口径：`metric_sales_contribution_profit`）
- **RAG Off（失败）**：No extracted number matched expected 505957.6123 (rel_tol=0.01, abs_tol=0.01; extracted=[360.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])；输出片段：`清洗后数据形状: (360, 10)`
- **RAG On（修复）**：召回 `['metric_sales_contribution_profit', 'metric_fin_net_settled_cost', 'metric_store_visitor_net_value']`；校验：Matched numeric value 505957.61 (expected 505957.6123)；输出片段：`清洗前 360 行，清洗后 360 行`

### 案例 `rag_003` (explicit)
- **问题**：Compute the Qualified B2B AOV (商单有效客单价) according to company metric definitions.
- **标准真值**：`6113.9782`（目标口径：`metric_sales_b2b_valid_aov`）
- **RAG Off（失败）**：No extracted number matched expected 6113.9782 (rel_tol=0.01, abs_tol=0.01; extracted=[2.0, 360.0, 2.0, 277.0, 2.0, 277.0, 76.9, 83.0, 2.0, 4831.87])；输出片段：`======================================================================`
- **RAG On（修复）**：召回 `['metric_sales_b2b_valid_aov', 'metric_ecom_weighted_aov', 'metric_ecom_qualified_cvr']`；校验：Matched numeric value 6113.98 (expected 6113.9782)；输出片段：`======================================================================`

### 案例 `rag_004` (explicit)
- **问题**：Calculate the overall Net Attributed ROAS (归因净 ROAS) across the dataset.
- **标准真值**：`3.290535`（目标口径：`metric_ecom_net_roas`）
- **RAG Off（失败）**：No extracted number matched expected 3.290535 (rel_tol=0.01, abs_tol=0.01; extracted=[240.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])；输出片段：`Rows: 240 | Missing after cleaning:`
- **RAG On（修复）**：召回 `['metric_ecom_net_roas', 'metric_store_visitor_net_value', 'metric_sales_valid_net_rev']`；校验：Matched numeric value 3.2905 (expected 3.290535)；输出片段：`Rows loaded: 240`
