# Report guide

Paths in the evidence column are relative to `results/`. The CSV files in `report_tables/` transcribe the report. Archived experiment CSVs may use fractions where the paper uses percentages.

|Report item|Evidence|Coverage|
|---|---|---|
|Tables 1–2|See `data/main/` at the package root|The fixed selection in `face_detection/tasks.py` draws 1,500 real training faces per direction.|
|Table 3 and A3|01_main/fusion_metrics.csv, 01_main/peer/peer_metrics.csv|The verifier averages seeds within a source and then averages the four sources. External rows use fusion, main_real and original for Palette, StyleGAN3 and SD1.5. Official baseline comparisons are reported separately from local retraining.|
|Table 4 and A2|03_layers/, 01_main/external/, 01_main/fusion_metrics.csv|Table 4 uses internal transfer and Palette. The verifier checks the final, block 19 and fused scores.|
|Table 5 and Figure 2|02_scores/, calibration.json|RINE diagnostics and validation thresholds. The verifier covers the DiFuse 1% rule. Other DiFuse rules are reported in Table_5.csv.|
|Table 6 and A1|01_main/external/, 01_main/peer/|SD1.5 and retraining comparisons. These include locally trained RINE.|
|Figure 3, Figure A1 and Table A4|03_layers/, 04_training/|Layer, scaling, epoch and loss comparisons. An internal test subset informed exploratory layer selection. The pilot_excluded folder records a sensitivity check. Extra resize views are archived only.|
|Table A5|05_augmentation/|Known-generator tests, four training inputs and three seeds. The report explains the two historical mixed-view accuracy records.|
|Tables A6–A7|01_main/fusion_metrics.csv, report_tables/|The verifier checks the mixed-view model. Other training inputs and published RINE compression results are available at report level.|
|Table B1 and section B.2|report_tables/Table_B_models.csv and Table_B1.csv|The M0–M4 comparison is available as tables only. B.2 describes a separate block 19 study.|

## Differences between runs

The local and peer files come from separate runs. We preserve them separately. For example, StarGAN seed 0 uses a local threshold of 1.984692 and a peer threshold of 1.985497 (results/01_main/peer/peer.csv). The cause of the differences has not been isolated. The local DiFuse values below use saved scores and the local calibration. Small differences also occur for source-level AUC, R1 and processed images. They should not be treated as exact reproductions of every paper value.

|Metric (%)|Report|Local replay|
|---|---:|---:|
|Table 4 DiFuse TPR|81.16|81.167|
|Table 5, 1% rule, TPR|78.82|78.915|
|Table 5, 1% rule, FPR|2.47|2.488|
|Table A7, B, JPEG60 FPR|17.52|17.80|
