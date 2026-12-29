# Fixed-window syntactic genomes separate editorial punctuation and oral dictation from cross-carrier conservation across two millennia

**Chenchen Wang** · University of Chinese Academy of Sciences, Beijing 100049, China  
[ORCID](https://orcid.org/0009-0005-4884-3861) · wangchengzhi22@mails.ucas.ac.cn · [Replication v1.1.0](https://github.com/chengqing198-lang/carrier-syntactic-genomes-replication)

![Graphical Abstract — Carriers, Editorial Stops, and Oral Dictation](assets/graphical_abstract.jpg)

| Two-Millennia Series Overview | 中文科普一图读懂 |
| :---: | :---: |
| [![Syntactic Genomes Across Two Millennia](assets/two_millennia_overview.jpg)](assets/two_millennia_overview.jpg) | [![给两千年文本测序：句法基因组揭示了什么？](assets/chinese_summary_card.jpg)](assets/chinese_summary_card.jpg) |

How much can the same book change when an editor moves the stops? Across 21 English edition pairs, fixed windows and spelling normalization reduced mean Jensen–Shannon divergence by **0.00526 nats**. In 22 Chinese comparisons the reduction was **65.84%**. Fifteen involved the *Laozi*. Giving each of seven families equal weight reduced the estimate to **0.02190 nats** (p = 0.15625).

同一部书换了标点，句长和语法分布会改变多少？本研究把英文每 64 个词、中文每 96 个汉字划为一个窗口，比较相邻语法类别的分布。中文的 22 组比较中有 15 组涉及《老子》。按文本家族等权计算后，差异缩小，证据也随之减弱。亨利·詹姆斯开始口述后，考虑作者各自趋势的模型估计其句长相对十位同行增加了 11.21 词。单一个案无法确定口述的普遍因果效应。

Companion Paper 1 · 姊妹论文一 [Literary syntactic genomes](https://doi.org/10.5281/zenodo.25738554)

## Quantitative linguistics · v1.1.0

[Preprint](https://doi.org/10.5281/zenodo.25751816) · [Software](https://doi.org/10.5281/zenodo.25752072) · [Companion paper](https://doi.org/10.5281/zenodo.25738554)

At K = 39, masked pan-chronic states show 34.65% lower divergence in English pairs after fixed windows and spelling normalization. Fixed windows reduce divergence by 64.93% in Chinese pairs and by 39.58% with equal family weights (p = 0.391). Seven of seven representatives retrieve their counterpart at K = 39 (assignment p = 1/5,040). The fixed-window counts at K = 24 and 48 are six of seven.

Fixed windows keep Köhler motifs invariant to inserted stops across 26,360,539 units. Chinese LS-motif divergence falls by 44.14%. Across 671 clusters, masked states and motifs reduce mean negative log loss relative to the scalar model by 1.209 [1.114, 1.305] and 0.254 [0.165, 0.345] nats. The genome improves on motifs by 1.011 [0.936, 1.086] nats.

The paired CSV identifies English books (P1A) and Chinese passages (P2A). Compare marks with ortho for English and fixed for Chinese. LS averages L and S divergences. The verifier recomputes reductions, enumerates assignments and checks every insertion measurement. In the Laozi contrasts B denotes Guodian bamboo, S Mawangdui silk and R the Wang Bi received text.

Run `python -B scripts/verify_ql_v1_1.py` for these checks alone. Each row of the held-out table gives cluster mean losses for scalar, motifs, genome, fused and unsup. Positive gains equal baseline loss minus candidate loss. The verifier resamples the five columns together 10,000 times (seed 20261229) and reports percentile 95% intervals. It checks recorded fold drift and distinct training-set counts. It does not retrain the masked codebooks. The full verification command runs these checks alongside the original analyses.

## Offline reproduction / 离线复现

Use Python 3.11 with the versions in [requirements.txt](requirements.txt) and Times New Roman regular and bold installed. The reference run used Windows, five CPU workers and one BLAS thread per worker. No GPU, network access or original texts are required. To install from local wheels, run `python -m pip install --no-index --find-links WHEELS -r requirements.txt` with your wheel directory in place of `WHEELS`.

在解压后的仓库根目录运行下列命令。依赖和字体需事先安装。第一条命令在临时目录中重算并核对结果，第二条保留输出，第三条包含一次完整复现。

| CPU command | Work | Output |
| --- | --- | --- |
| `python -B scripts/verify_replication.py` | Hashes, refits, numerical and artwork checks | One `REPLICATION_PASS` line |
| `python -B scripts/reproduce_analyses_and_figures.py` | 14 tables, 671 outer folds under both label settings, 4 inner folds, 10,000 cluster bootstraps | `reproduced/` and `reproduced/figures/` |
| `python -B -m unittest discover -s tests` | Full verification plus bilingual tokenizer and stop-insertion tests | Three tests |

The refit took about three minutes on the build machine. The verifier compares all regenerated CSV cells with absolute tolerance 10⁻¹³ and no relative tolerance. It compares fold settings, probabilities and decisions exactly across label conditions. Changes in numerical libraries, font files or rasterizers may affect these strict comparisons. Supply `--output DIRECTORY` to save a separate run.

## Table 1 / 主要估计

| Contrast | Estimate | 95% CI | p |
| --- | --- | --- | --- |
| Early minus later | +5.63 | [2.23, 9.79] | 0.00179 |
| Promoted minus later | −9.77 | [−14.29, −6.11] | 0.00001144 |
| Books, fixed divisions only¹ | +0.00250 | [0.00100, 0.00392] | 0.0049 |
| Books, spelling step | +0.00066 | [0.00003, 0.00141] | 0.0799 |
| Books, all steps | +0.00526 | [0.00329, 0.00761] | 0.00001431 |
| Books, equal authors | +0.00573 | [0.00359, 0.00849] | 0.00006104 |
| Chinese, marks removed | +0.06925 | [0.04100, 0.09848] | 0.00000095 |
| Chinese, fixed divisions¹ | +0.01794 | [0.00782, 0.02849] | 0.00313 |
| Chinese, both steps | +0.08719 | [0.04922, 0.12841] | 0.00017166 |
| Chinese, equal families | +0.02190 | [0.000002, 0.057897] | 0.15625 |
| James, fixed effects | +9.92 | [5.04, 14.79] | — |
| James, with trends | +11.21 | [5.91, 16.50] | — |
| Twain, fixed effects | −4.93 | [−8.94, −0.93] | — |
| Twain, with trends | −2.83 | [−17.38, 11.73] | — |
| Same paper, both steps | +0.00511 | [0.00377, 0.00662] | 0.00001 |
| Different papers, both steps | +0.01703 | [0.01540, 0.01859] | 0.00001 |
| Loss vs. scalar | +1.357 | [1.268, 1.442] | — |
| Accuracy vs. scalar | +29.02 | [24.59, 33.33] | — |
| Loss vs. centroids | +0.0804 | [0.0230, 0.1350] | — |
| Accuracy vs. centroids | −4.99 | [−8.28, −1.77] | — |

The first two contrasts and the four career rows use words per sentence. Edition and article reductions use nats. ¹Fixed divisions start from sentences with punctuation symbols removed. English all-steps estimates include spelling normalization. Positive gains favor ridge. Accuracy changes are percentage points.

相近版本之间的分歧用自然对数单位表示，正值表示分歧减小。预测准确率差值用百分点表示。与等权质心比较，岭回归降低了对数损失，但平衡准确率下降了 4.99 个百分点。

## Figures / 图表

**Fig. 1 · English editions, careers and article formats / 英文版本、作家生涯与论文版式**

[![Print history and edition contrasts](figures/Fig1_Print_Typesetting_and_CrossCarrier_Pairs.png)](figures/Fig1_Print_Typesetting_and_CrossCarrier_Pairs.pdf)

**Fig. 2 · Chinese transmission, variance and prediction / 中文传播、方差分解与预测**

[![Chinese passage comparisons and held-out prediction](figures/Fig2_Chinese_Carriers_and_Global_Decoupling.png)](figures/Fig2_Chinese_Carriers_and_Global_Decoupling.pdf)

Click either figure for the vector PDF. The [figures](figures/) directory includes editable slides.

## Data dictionary / 数据字典

All paths below are relative to [data](data/). Join realizations by `key`. A cluster stays together throughout cross-validation. A cohort describes a collection or transmission period and does not independently establish physical layout.

| Files | Unit and meaning |
| --- | --- |
| `Witness_inventory.csv`, `carrier_corpus_manifest.json`, `Source_rights_screened_subset.csv` | 940 realizations, provenance, identifiers and 741 screened records. Table S1 uses Han units where recorded and witness tokens elsewhere. Journal and Long medians are 4,227.5 and 5,142.5. |
| `genomes.npz`, `witness_metrics.csv`, `tcp_telemetry.csv`, `macro.csv` | Arrays named by key and method, witness scalars, line-end hyphens and cohort estimates. II retains marks, I drops marks within sentences, F uses fixed windows, O also normalizes English spelling. R and All promote selected or all clause stops. |
| `pair_registry.csv`, `pair_divergences.csv`, `paired_inference.csv` | Pair alignment metadata, distances and paired intervals. P1A covers books, P2A Chinese passages, P4A article versions, P4B contrasting article lengths. |
| `family_matrix_*.csv`, `family_retrieval.csv`, `family_sensitivity.csv` | Seven-by-seven comparison matrices, all 5,040 assignments and equal-weight estimates. Each matrix retrieves 7 of 7 families (p = 1/5,040). |
| `slip_particle_counts.csv`, `slip_test.csv` | Bundle IDs 1, 2, 3 correspond to 甲, 乙, 丙. Each slip gives its index, length, particle count and binary end indicator. Independent rotations yield 4 observed ends versus 3.007 expected (two-sided p = 0.7604). |
| `career_panel.csv`, `career_changes.csv`, `career_did.csv` | Work-level measures, within-author changes and difference-in-differences fits with author-clustered intervals. |
| `digital_deltas.npz`, `digital_permutation.csv`, `europe_pmc_summary.csv` | Pair differences, 100,000 sign swaps per comparison and supplied mirror summaries. D512 uses the first 512 words. |
| `variance.csv`, `perturbations.csv` | Nested shares of square-root profile variance and supplied distances after inserting stops every 13 units. |
| `outer_predictions.csv`, `cluster_class_scores.csv`, `model_scores.csv`, `prediction_gains.csv` | Held-out losses and hits, cluster-by-cohort means, model performance and bootstrap gains. Loss averages over clusters. Balanced accuracy averages over cohorts. |
| `leakage_summary.json`, `sibling_disjointness_summary.json`, `empirical_master_public.json` | Original scramble checks, recorded overlap checks and public estimates with file hashes. |

## Rights and provenance / 权利与来源

The inventory credits EEBO-TCP, Project Gutenberg, the Wikimedia Chinese digital library, arXiv and journal repositories. Source URLs, relative Chinese library paths, revision IDs and hashes identify the records. The MIT license covers the software. The separate preprint carries CC BY 4.0. Third-party material retains its own terms.

Replication starts from derived profiles, aligned-pair distances, family matrices and digital differences. Mirror summaries and per-witness perturbations are supplied measurements. The tests use synthetic examples for the tokenizer. The certified screen records zero intersections with 354 literary and 102,245 scientific records on the listed keys. It cannot exclude unrecorded aliases or shared excerpts.

本仓库只提供目录信息和派生数据，不收录原文、简文转写或逐字序列。199 条中文见证的现代编辑层未获独立再分发确认。原始材料的使用须遵守各来源的许可条件。复现从已发布的测量值开始，不重新下载或对齐文本。重叠检查限于证书所列标识、标题和哈希，无法排除未登记的别名或共同片段。
