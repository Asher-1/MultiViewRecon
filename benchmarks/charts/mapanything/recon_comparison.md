# mapanything reconstruction comparison — scene `courtyard`, window [5, np.int64(0)], 518x336

depth = local_points[..., 2] (camera z, metric), scale-aligned
to the GT avg_dis factor (repo protocol); pose diff = cpp vs
torch (mean over views, metric frames).

| metric | torch | f16 | q8_0 | q5_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.018576 | 0.018448 | 0.018591 | 0.020185 |
| SqRel | 0.000592 | 0.000588 | 0.000595 | 0.000664 |
| RMSE | 0.020621 | 0.020570 | 0.020661 | 0.021689 |
| RMSE-log | 0.028353 | 0.028218 | 0.028447 | 0.030576 |
| d1 | 0.999136 | 0.999136 | 0.999114 | 0.998994 |
| accuracy | 0.008615 | 0.008562 | 0.008571 | 0.008953 |
| completeness | 0.014638 | 0.014616 | 0.014637 | 0.014908 |
| chamfer | 0.011626 | 0.011589 | 0.011604 | 0.011931 |
| fscore | 0.984303 | 0.984333 | 0.984295 | 0.984306 |
| rot_deg | nan | 0.009014 | 0.023317 | 0.095328 |
| trans_m | nan | 0.001425 | 0.005293 | 0.031908 |
