import sys
import nbformat as nbf

TEXT = r"""
## Decision (D11): diurnal-adjusted forward fill for gaps of 6 h or less

| Gap | Forward fill | Diurnal-adjusted ffill | Linear interpolation | Seasonal profile |
|---|---|---|---|---|
| 1 h | 100 | 97 | 66 | 235 |
| 3 h | 100 | 92 | 66 | 160 |
| 6 h | 100 | 88 | 70 | 124 |

*Mean MAE as % of forward fill, averaged over 7 pollutants (40,000 hidden blocks per pollutant and gap length).*

- **Linear interpolation is the most accurate, but it is not causal.** For a gap still open at forecast time *t*, it would need values observed after *t*, which leaks the future into the lag features.
- **Diurnal-adjusted forward fill** is fully causal and beats plain forward fill by 3–12%, with the advantage growing for longer gaps because it follows the daily cycle. The station × month × hour profile it uses is **computed from training years only** in the pipeline.
- The **seasonal profile alone is the worst**: it ignores the current pollution level, which persistence shows to be the strongest signal.
- Gaps longer than 6 h (94% of missing hours) stay missing and get indicator features. XGBoost handles missing values natively. For AdaBoost and sklearn GradientBoosting, the remaining values are median-filled (training medians), with the indicators kept.
- The cost is small. Short gaps cover only about 6% of missing hours, so choosing the causal method over linear interpolation affects very few feature values.
"""

nb = nbf.read(sys.argv[1], as_version=4)
nb.cells = [c for c in nb.cells if not (c.cell_type == "markdown" and c.source.startswith("## Decision (D11)"))]
nb.cells.append(nbf.v4.new_markdown_cell(TEXT.strip()))
nbf.write(nb, sys.argv[1])
print("conclusion appended")
