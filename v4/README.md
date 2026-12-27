# Canopy Whorl v4

Use the official FOR-wood v2 ZIP (Zenodo record 24083541, Lundberg et al., CC BY-SA 4.0) and the Linux x86-64 Python 3.12.3 CPU environment specified by v3/base/README.md and v3/base/joint/requirements.txt. No weights or point clouds are distributed. The v3 folder preserves the original Canopy Whorl Night source. The top-level run.sh produces v4. Run with assertions enabled, two idle cores and at least 86 GB free for a full rebuild. Replace 18,23 with your allocated cores.

    taskset -c 18,23 bash run.sh /path/to/ST_WhorlDetection_StemEstimation_v2.zip ../result

This builds the v3 control in ../result-v3 and the submission in ../result/canopy_whorl_v4.zip. Use new directories. To reproduce just the Norway update from the verified v3 ZIP, supply it as a third argument.

    bash run.sh /path/to/ST_WhorlDetection_StemEstimation_v2.zip ../result /path/to/canopy_whorl_night.zip

The input SHA-256 is checked in both modes. The v3 ZIP must have SHA-256 9073725377e9d65ee8ddab9f8a1a371a7cecde1d05d87462a8d8e922b0b15e77. The release check ran the second path twice. fit.json records the training-only grid search. receipt.json records the output hash, stem fingerprint and height cutoffs.

We promoted a previously evaluated comparison method after inspecting training validation results. This choice is exploratory. gate.json contains the development checks with leave-one-plot-out and grouped five-fold predictions. The method equals its own local equal-spacing reference by construction. The host's reference parameters are unknown. Its hidden score may differ.

For Norway the search evaluates 12 starts, 13 spacings and four phase offsets in the original order. The highest mean tree F1 wins and the first combination breaks ties. Training predictions span up to 50 m and the scoring rule ignores heights above the highest reference plus 5 cm. Export retains only positions strictly below the point-cloud maximum height plus 5 cm. Both forms gave identical scores on all 33 training trees under both validation splits. See Method.txt for the full approach and disclosures.
