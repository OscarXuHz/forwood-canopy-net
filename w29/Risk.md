# Interpreting Canopy Fusion W29

The separate five-block stem evaluation on 189 training trees gave a pooled root mean square error of 8.827325 mm for W29, 9.361537 mm for the four-profile mean and 9.343010 mm for Cv2. W29 had lower error in all five blocks against both controls. Overlapping comparisons on the same training groups informed the choice of stem rule. The grouped evaluation used the original sites. It provides no direct comparison with the complete M29 mixture. Repeating a build checks computational reproducibility. It provides no error estimate.

## What the inner numbers cover

The same scored tree appears in four ordered block pairs. The 14,552 scored records represent 3,638 distinct tree heights. Equal weighting of the 20 block RMSEs gives a different statistic from pooling all squared errors before taking the square root. Subtracting W29's inner result from M29's earlier pooled result would confound the split, the estimator and the weighting.

- **Support and missing heights.** We preserve the full output grid. Reference coverage ends before parts of the predicted tail. In the Finnish inner analysis, tapering the S2 weight changed 3,668 repeated records. Only 684 of them, corresponding to 171 distinct tree heights, could be scored. There is no measured improvement for the other 2,984 records.
- **Angular measurements.** With the angular term present, tapering reduced the 20-pair mean RMSE by 0.004951 mm, with a loss in one of the five scored blocks. Adding the angular term after tapering reduced that mean by 0.038071 mm. Removing the largest contributing Finnish group left 0.013247 mm of that angular gain. The geometric fits depend on visible arcs, the estimated axis and scan density. An occluded or asymmetric stem can give a misleading correction.
- **Shared errors.** Several profiles inherit C3. Outside Finland the X2 column is exactly C3. Equal weights therefore give correlated estimates substantial influence. The cap on a correction limits its size and does not bound the remaining error.
- **Norway.** Thirty-three trees support five overlapping calibrations. The middle segment was chosen after exploratory comparisons. Return counts can change with acquisition density. Deployment averages five separately bounded changes. A held-out comparison uses the matching single fit.
- **Numerical precision.** The registered Finnish kernel and the kernel regenerated during the parent run have distinct roles. The workflow keeps both calculations visible. A difference between file digests alone says nothing about its effect on estimated diameters. Point order, interpolation, seven-place metre boundaries, compiler and numerical libraries can all affect reproducibility.

## Earlier M29 comparison

Both primary paired intervals include zero. Finland accounts for the reduction in pooled stem error. Norwegian and Swedish stem error increased. The same development sites informed several earlier choices. These results concern M29 relative to corrected C8. The group bootstrap holds the chosen methods and predictions fixed.

## Earlier C8 input sensitivity

The following sensitivity analysis concerns the Swedish X input before its V2 correction. It cannot establish the stability of the W29 stem rules or the final whorl decisions.

We repeated the Swedish transfer experiment once, replacing the three training seeds (122824–122826) together with 122827–122829. We kept the same five held-out plots, excluded the corresponding blocks across countries, and refitted calibration on four inner folds. In each run, the mean of the three final fine-tuned probability vectors received one third of the ensemble weight. Relative to the same baseline, mean Swedish tree F1 increased by 0.004672 on the repeat and by 0.005978 originally. The repeat yielded six more matches, 16 fewer false positives and a 0.004157 increase in mean recall across 25 trees. The gain was positive on four of five plots and remained positive after removing any one plot. The three-country mean skill gain was 0.003362 (originally 0.004302). Its 95% paired plot-bootstrap interval was [−0.000070, 0.006592] over 20,000 draws. This interval describes plot composition conditional on fixed predictions. The same development plots informed earlier choices, and one repeat cannot estimate variation across seed sets. The original ensemble was retained without selecting individual seeds or revising weights.
