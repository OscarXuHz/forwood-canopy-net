# How W30 was selected

All comparisons for this change used only official v2 training plots. We retained the five original plot partitions. We excluded the first partition from these development and confirmation comparisons. For each of three development partitions, every method trained on the other three eligible partitions, including the fourth. We pooled squared diameter errors across valid reference heights, took the square root and converted metres to millimetres. A tree with more measured heights contributes more terms.

## Development

The comparison used 1,979 valid heights on 100 trees in 16 plots. We kept W29 as the baseline and evaluated three fixed mixtures. Each used 90% W29 plus 10% of a different stem estimator. The table reports root mean square error in millimetres. Smaller values are better.

| Method | Fold 1 | Fold 2 | Fold 3 | Pooled |
|---|---:|---:|---:|---:|
| W29 | 9.330011 | 9.453594 | 8.199185 | 9.023698 |
| W29 with the earlier growth estimator | 9.186419 | 9.418090 | 8.043007 | 8.912436 |
| W29 with the combined 19 and 6 estimator | 9.119786 | 9.429293 | 8.050645 | 8.893306 |
| W29 with S | 9.112661 | 9.385820 | 8.084492 | 8.886037 |

The S mixture reduced pooled error relative to W29 on each development fold. Omitting one plot at a time left a minimum pooled improvement of 0.114627 mm. These omissions use the same fitted predictions. They do not repeat the fit. The difference from the next mixture was only 0.007269 mm overall and reversed for some plot omissions. The earlier growth mixture performed better on fold 3. The S mixture reduced squared error on 60 of the 100 trees and 10 of the 16 plots. All 120 ways of omitting two plots left an improvement over W29 in pooled root mean square error. The smallest improvement was 0.085884 mm. Mean absolute error in Sweden increased by 0.006115 mm. The Norwegian stem can show a local increase near a join. It can also respond to rotation of the input coordinates.

We tried alternative whorl evidence in each country. Our development checks required a gain in at least two folds, a positive average change and a positive change after removing any one plot. One Finnish and one Swedish candidate met these three checks but were withdrawn after failing additional input-perturbation tests. We kept the original W29 whorl table throughout. The internal search included repeated comparisons, ablations, seed changes and stress tests. We make no claim that the final comparison accounts for all selection uncertainty.

## Single confirmation

We fixed the S mixture, its weight, the W29 comparator and the decision rule before producing confirmation predictions. Only the three development partitions contributed fitting examples. Two independent reconstructions on the same CPU host had to agree before the single comparison. The rule required strictly lower pooled stem error with identical whorl files. We made no post-confirmation adjustment.

On 48 trees from six plots and 912 valid heights, W29 achieved 8.662712 mm and the S mixture achieved 8.405553 mm. The reduction was 0.257159 mm. The original plot partitions had been used in earlier research and the confirmation plots had contributed training observations to the development comparisons. Treat this as a check on an existing split with limited independence.

## Deployment

Following confirmation, both production runs used the full official training set of 189 trees in 27 plots. The estimator S was refitted independently in each run. The parent workflow rebuilt its outputs using its documented training-derived assets. The two runs agreed on the archive bytes and the full verification inventory. [Verification.json](Verification.json) records the comparison. These are reproduction checks. Accuracy on the unlabelled scans remains unknown.
