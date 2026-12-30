# Canopy Fusion W29 decision history and fitting counts

## How W29 was chosen

W29 keeps the M29 whorl estimators and changes only the final diameter calculation. The separate five-block stem evaluation on 189 training trees gave a pooled root mean square error of 8.827325 mm for W29, 9.361537 mm for the four-profile mean and 9.343010 mm for Cv2. W29 had lower error in all five blocks against both controls. The choice to prepare W29 followed repeated inner comparisons. Completion of the outer check was not a condition for preparing this version. The comparison of M29 with corrected C8 described below was a separate earlier decision.

### Exploratory stem work

We used the original five grouped training blocks. We examined equal weighting, alternative combinations of profile differences, local interpolation and smoothing, robust regression, different amounts of S2 influence, adjustments near the top, angular information and alternative height bands for measuring Norwegian point density. The same trees, groups and fitted components occur in several comparisons. The choices evolved after seeing earlier results. The number of combinations or repeated observations does not provide a count of independent experiments.

- In Finland and Sweden, we retained a correction using local support, neighbouring heights and deviations of Cv2 and X2 from C3. Norway starts with the four-profile average.
- In Finland, we kept a maximum S2 weight of 0.15. The apparent additional benefit of 0.30 reversed under a two-group deletion. The final rule reduces the 0.15 weight linearly over seven metres and adds the angular term separately. Changing the support window or the scan geometry can alter these gains.
- In Norway, we kept the middle segment for the point-count predictor and the lower segment for the diameter scale. The contrast between using lower and middle counts was unstable in development. Inner calibration excluded both comparison blocks and additionally excluded the calibration tree's own block when generating its parent inputs. The five fits supplied for deployment each exclude one block, and their calibration inputs also exclude the respective calibration tree's block.
- A later attempt to move toward the interpolated diameter two metres either side reduced the inner mean RMSE from 9.103379 to 9.082963 mm. It helped in three of the five scored blocks. When FI-2 was removed, it increased RMSE by 0.002858 mm. We retained the previous rule.

### Separate grouped evaluation

The comparison assigned each of the 189 training trees to its own held-out block once, keeping each group together. Each fit excludes the scored block. Only its corresponding Norwegian calibration is eligible. The two controls are the equally weighted average of the four matched profiles, rounded to seven decimal places in metres, and the matching Cv2 estimate. Fold-specific fits and the precision of the Cv2 control belong to that comparison. Deployment takes Cv2 at seven decimal places in metres, with a fixed training kernel for Finland, and uses all five NO5 fits for Norway.

The rule compares the original, unrounded gains from the scorer against each control. It requires a strictly lower pooled RMSE, a strictly lower RMSE in at least four of the five blocks and a strictly lower pooled RMSE after each of the 27 possible single-group deletions. A tie fails that comparison. A synthetic example showed that reconstructing the gains from rounded or rescaled group sums could change a tie. The check therefore uses the scorer's own gains. The evaluation used 3,638 scored heights across 27 groups. Each of the two independent runs fitted 15 combinations of block and country. Both produced the same estimates on 5,334 grid rows per method. We checked all 122 evaluation files before scoring once. Removing any one group left an improvement of at least 0.487780 mm over the four-profile mean and 0.416835 mm over Cv2. The check passed the prespecified rule. It did not compare W29 directly with the complete M29 stem mixture. The original groups had already informed development, so performance on new sites remains uncertain.

## Lineage of the M29 parent

Canopy Fusion M29 starts from the corrected C8 implementation. W2 replaces the Finnish whorl estimator. V2 adjusts the Swedish X signal. BD stays fixed in Norway. The C3 stem profile inherited through C7 and C8, denoted D, receives one half of the weight in a fixed six-member mixture.

The parent is rebuilt from its implementation and supplied training parameters. Earlier prediction archives are unnecessary as inputs. The historical SHA-256 identifiers below allow the reconstructed intermediate products to be distinguished from W29 outputs.

| Artifact | SHA-256 |
| --- | --- |
| C7 prediction ZIP | `a70b1bee47ab035d83b159b93be0251071c3d1ff4809ff8fb7cbed650fea31ff` |
| C7 source ZIP | `ec51ea19dc4b9978de85a3119dc1424e5700037917fcc6ed9ff26fd69de736c0` |
| C7 whorl CSV | `f64a94e6868081718e1ea0f6c4e926a2a6ff41c27808dee8ad0a94dc3572e95a` |
| Shared stem CSV | `4f03b57ca17128b36877bd0a25b452ce7de786a1256a0411df60b8cb435bcff8` |
| Corrected C8 prediction ZIP | `249dd095476d7ff2af66923249005e6136eeedc5e56119c839d65a48075ceb54` |
| Corrected C8 source ZIP | `352e2c852d5722a3d32a714a9c3523ab9f987dffd62d5014c537089967df923b` |
| Core implementation manifest | `7ec1d4d2e90979e5e4ec2610aa56f532d238f2806eccef2f4aa2c2e6f7aaf589` |
| M29 implementation manifest | `8777d8a1ef63cd2f1e66a5d98515dcd89ca0df4be94e6104e6da4dd81e6ad8ef` |
| M29 prediction ZIP | `eab825486157bf20b60f6bf870c1ae8f328994b7b7f8aee3b925935f630540a8` |
| M29 whorl CSV retained by W29 | `5484e1b9a3b9da3a577f5426468e0cdf6d5c842d8521d791db0fb5a9c4bf6f2a` |

## Historical selection

We first saw the platform's summary plots after our first submission. The plots show reference values for some test trees. Reviewing the first submission prompted a general safeguard against unreliable lower-stem tracking. We fitted the safeguard's thresholds and fallback priors on training trees alone and applied the rule uniformly to Finnish and Swedish scans. It changed the diameters of two scans when introduced. Later summary plots influenced which stem problems we examined first, including a scan with competing trunks and errors in the upper stem. Leaderboard positions influenced how we allocated research time. We used no platform score, reference value shown in a plot or test label to fit models, tune parameters, select models, set ensemble weights or make tree-specific changes.

Development reused the same set of training plots. Earlier comparisons included a reference comb selected from 624 settings, 40 peak suppression settings and one expected-F1 decoder. Earlier work on Norway compared B with two decisions, BD and M. BD was chosen in four of five historical inner comparisons. C7 used BD for every Norwegian scan. C8 keeps that policy. The historical estimate for an inner selection between BD and M measures a selection procedure. It cannot establish the standalone gain of deploying BD everywhere. The retained stem mixture and Finnish model also reflect prior development.

The earlier C8 study of Swedish transfer compared one candidate with five controls on the five outer blocks. Each training membership excluded at least one block in all countries. There were 10 three-block memberships and 5 four-block memberships, with 3 initializations for each. Each of the 45 paired experiments produced a transfer model and a matched Swedish-only control. The Swedish training experiment used 5 outer panels and 20 inner panels. Each Swedish tree appeared once in the outer evaluation. A separate sensitivity experiment replaced the entire set of three seeds once. The original choice of seeds and weights was retained. A separate Swedish height-correction candidate also passed its own criterion. A rule fixed before either result was opened gave priority to the transfer model, so the two were neither compared for selection nor combined. See Risk.md for the paired interval from that repeat.

These are scoped counts of the Swedish comparison and the documented historical choices. They cannot be added to obtain a count of independent experiments. Previous plots and architectures influenced later proposals. The local estimates in Method.txt describe this development history. There is no fresh estimate on previously unseen sites in this build.

## Decisions leading to M29

### Whorl comparisons on 28 December 2026

We reused the training plots for several comparisons. The decision rule gave each country the first eligible method in a specified order. Each replacement had to improve mean tree F1 both overall and after omitting the group with the largest sum of paired gains. We also required fold separation, coverage and reproducibility. All times below are Hong Kong time.

- At 11:21 we placed W2 ahead of W3 and X1 in Finland, before any of their results were opened. The original X1 covered Finland only. Separate exploratory work on Finnish and Swedish whorls stopped at the inner checks and supplied no outer candidate.
- At 12:03:26 we added V1, V2 and V3 after several results, including X1, were known. The V2 team had also seen a diagnostic of false positives from X on the Swedish training plots. At 12:09:12 we added X3, X4 and X5 before opening their results. Among applicable candidates, Finland gave priority to W2, W3, X1, X5 and V1 in that order. Norway used W1, V1, X4 and V3 in order. Sweden used V1, X3 and V2 in order.
- At 12:34:21, after seeing the W2 and X1 results, we placed one additional Finnish blend ahead of W2. We called it F1. It averaged the W2 and X1 probabilities equally and refitted the decoder calibration within the training folds. It had to pass both checks against each of C4 and W2.

The table follows the recorded opening times for the outer comparisons. C4, BD and X had mean tree F1 of 0.831377, 0.455383 and 0.825438 in their respective countries. Gains use unrounded means. The two rows for the F1 blend refer to the same predictions.

| Opened | Country | Candidate | Control | Mean F1 | Gain | Group omitted | Gain after omission | Check |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | --- |
| 11:58:14 | Finland | X1 | C4 | 0.838638 | +0.007262 | FI-7 | +0.006453 | Pass |
| 12:02:32 | Finland | W3 | C4 | 0.831129 | −0.000248 | FI-7 | −0.001990 | Fail |
| 12:04:55 | Finland | W2 | C4 | 0.836013 | +0.004637 | FI-7 | +0.002632 | Pass |
| 12:07:29 | Norway | W1 | BD | 0.449532 | −0.005852 | NO-plot17 | −0.009255 | Fail |
| 12:23:31 | Norway | V3 | BD | 0.451738 | −0.003645 | NO-plot18 | −0.004831 | Fail |
| 12:29:46 | Sweden | V2 | X | 0.830170 | +0.004732 | SE-center | +0.001513 | Pass |
| 12:49:04 | Norway | X4 | BD | 0.443050 | −0.012333 | NO-plot19 | −0.013916 | Fail |
| 12:56:24 | Sweden | X3 | X | 0.826242 | +0.000805 | SE-west | −0.001068 | Fail |
| 12:56:31 | Finland | V1 | C4 | 0.829821 | −0.001556 | FI-3 | −0.003056 | Fail |
| 12:57:15 | Finland | X5 | C4 | 0.840486 | +0.009110 | FI-6 | +0.008398 | Pass |
| 12:57:51 | Norway | V1 | BD | 0.455061 | −0.000322 | NO-plot7 | −0.001480 | Fail |
| 13:02:23 | Finland | F1 blend | C4 | 0.837023 | +0.005647 | FI-1 | +0.004382 | Pass |
| 13:02:23 | Finland | F1 blend | W2 | 0.837023 | +0.001010 | FI-2 | −0.000303 | Fail |
| 13:20:17 | Sweden | V1 | X | 0.827133 | +0.001696 | SE-edge | −0.000529 | Fail |

**Finland.** The F1 blend passed three of its four checks. It lost its advantage over W2 after removing FI-2. W2 was therefore the first eligible candidate. X1 and X5 both passed against C4 and had higher local F1 than W2. Their scores did not change the priority order. X5 averaged the per-centimetre probabilities from the two original X1 seeds and three additional seeds before mixing with C4 and recalibrating. Its gain over X1 was +0.001848, with a paired 95% group interval of [−0.000617, +0.004351]. The corresponding interval for W2 relative to C4 was [−0.003060, +0.010496].

A post hoc diagnostic recalibrated each Finnish variant on the training side. Changing the weights of L, P and Whorl1 from 0.375, 0.375 and 0.25 to equal thirds raised mean F1 to 0.832577 (+0.001200). Adding the transfer model and giving all four members equal weight brought F1 to 0.836013 (a further +0.003437). The reported group-resampling interval for this second step was approximately [−0.0016, +0.0085]. This comparison also changes the original members' weights and the calibration, so it cannot isolate the effect of pretraining. We did not use the diagnostic to select weights.

**Norway.** W1, V3, X4 and V1 all failed their individual checks. We retained BD.

**Sweden.** V2 was the first result opened and the last candidate in the applicable priority order. X3 and V1 each lost their gain after one group was removed. V2 passed both checks against X. Its paired 95% interval for the full gain was [−0.004205, +0.014415] across five plots.

The intervals describe variation across groups for fixed predictions. None is adjusted for the multiple comparisons or for proposals informed by earlier results.

### Stem comparisons on 28 December 2026

We opened the first stem correction for Finland and Sweden at 11:35:21 and the version with the Norwegian adjustment at 11:47:45 on the same development trees. Pooled RMSE fell from 9.452737 to 9.372524 mm and then to 9.343010 mm. We treated both changes as a single estimator, C v2. The Norwegian increment was uncertain. Its group-resampling interval was −0.014 to +0.074 mm and inner performance declined slightly in four of five outer blocks. An early diagnostic relied on reference-derived centres. We discarded that diagnostic. The evaluated method estimates its own axes. Selection of regularization and the Finnish offset kernel reused information across inner folds, so C inner predictions were diagnostic only.

S1 (11:37:35) and S2 (11:49:23) failed their individual checks. They raised pooled RMSE to 10.078394 and 13.986220 mm respectively. S3 (11:57:00) passed, reducing RMSE to 9.412704 mm and retaining a 0.015235 mm reduction without FI-2. X2 (12:05:32) reduced pooled RMSE to 9.377439 mm but failed its individual check. After removing FI-2, its largest contributing group, RMSE was 9.133386 mm for X2 and 9.133206 mm for D, a deterioration of 0.000180 mm.

The original mixing rule retained all five members with complete, reproducible held-out coverage, irrespective of their individual results. D received half the weight. S1, S2, S3, X2 and C v2 each received 0.1. S1 used its inner blocks to estimate its own blend, leaving no additional independent inner layer for a second blend. We fixed the S2 five-fold deployment average after seeing the individual result. We did not compare deployment averages. The grouped estimate for each member uses held-out predictions, while deployment can average several fitted versions. C v2 alone had a lower local RMSE than the mixture. The mixture passed the fixed rule and remained unchanged.

At 12:03:26, after some individual results were known, we added a fallback order for stems in case the mixture failed. The original fallback was D. The amendment would have tried C v2, S3 and X2 in that order before returning to D. Neither fallback was triggered.

### Combined M29 comparison on 29 December 2026

The original T2 comparison was never opened. The M29 decision excluded later research rounds. The team created no separate 07:45 Hong Kong time aggregate snapshot on 29 December. It accepted only the prior locked handoffs of 28 December. An input check corrected handling of empty diameter fields and the Swedish X field before predictions were sealed. The primary M29 comparison was opened once at 08:13:17 Hong Kong time on 29 December. Reproduction reads neither its validation labels nor its predictions to choose a method or set weights.

The primary checks required improvement over corrected C8 on the full development comparison and after omitting the largest contributing group for each outcome, with tolerance 1e-12. Both checks passed. The repeated use of these groups, the small number of sites and several decisions informed by earlier results limit the interpretation. Method.txt reports the uncertainty and country-level tradeoffs.

## What each W29 reproduction runs

The parent performs the following operations before W29 computes the new stem table. The reconstruction performs no candidate search or outer scoring.

| Step | Work per run |
| --- | --- |
| Swedish transfer T | Six memberships with three seeds each. There are 18 pretraining fits of 900 steps and 18 fine-tuning fits of 320 steps, for 21,960 updates. |
| Directional model P | Six fits of 1,600 steps each, for 9,600 updates. |
| Sequence models L | Load 30 training-only parameter sets. A held block uses one per family and deployment uses all five per family. |
| Swedish calibration | Fit one logistic correction to 25 grouped out-of-fold curves. |
| Other whorl decisions | Reuse the team's fitted Finnish renewal model and the nine Norwegian predictors. |
| Geometric stems | Refit the geometric corrections and the Norwegian mixture using its historical four-way training partition. |
| Stacked stems | Refit seven ridge predictors and three neural architectures with four seeds each, retaining three fixed snapshots. Reuse the source-specific mixing weights. |
| C v2 | Derive one offset kernel from Finnish training heights. Load the two regional coefficient vectors and the Norwegian fit. |
| W2 | Use the three stored Finnish transfer networks, each originally trained for 900 plus 640 updates, and the mean of five calibration records. Rebuild the shared X1 components. |
| V2 | Use the original 25-tree training-side calibration and its 43-feature correction, once per Swedish scan. |
| S1 and S2 | Use five restored S1 suites and five three-seed S2 suites. No member refitting or checkpoint selection. |
| S3 and X2 | Use the prespecified mean coefficients for S3 and the all-training Finnish correction for X2. |
| W29 diameters | Recover the original track and full grid. Recompute Finnish Cv2 using its fixed training kernel. Form the four-column mean, apply the source-specific steps and use the five stored NO5 calibrations for Norway. No additional fitting. |
| W29 whorls | Verify the newly reconstructed M29 table against its registered digest and reuse its bytes unchanged. |

For the two-run check, start each run from the same source and supplied fitted parameters in a fresh directory. Share no cache, newly fitted state, compiled library, probability curve or output between runs. This reproduces the fixed deployment. It omits the historical architecture searches and the fitting of parameters supplied with the implementation.

The parent section of Training.json records training counts and SHA-256 fingerprints of sorted identifiers encoded as a compact ASCII JSON array. Numbered entries identify the omitted block. The full entry uses all available training blocks in the specified countries. The group mapping is in parent/core/plots.json. Fit identifiers in the supplied parameters and historical relative file names in the S1 plan document provenance. The loader resolves its weights within this package. The NO5 section records the training counts and the fingerprint of the five calibration records used together by W29.

During the earlier C8 build, a preliminary attempt stopped because of a Python argument-name collision before completing inference. The argument was made positional-only and the partial output was excluded. M29 uses the corrected and previously verified core.
