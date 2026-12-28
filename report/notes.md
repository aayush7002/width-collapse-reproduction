# Reproduction notes

## Figure 1 (3x3 grid, 9 points)
- 6 spokes (ceiling 2P - 1 = 57); same for init 1e-4 and 1e-3
- Largest angle within a spoke: 7.2e-4 (init 1e-4), 8.3e-4 (init 1e-3); paper: 7.9e-4
- Final loss about 0.0989
- 344 of 1000 neurons shrank to about 0 (off for every training point)
- 6 spokes but only 5 lines: two spokes point in exactly opposite directions
- Paper says init 1e-3, notebook uses 1e-4; both give the same 6 spokes

## Figure 3 (two-point data, Proposition 7)
| Case | Bends found | Predicted |
|---|---|---|
| odd_big | -0.5, 0.5 | ±0.5 |
| odd_small | -0.333, 0.334 | ±1/3 (on the data) |
| even_big | -0.5, 0.5 | ±0.5 |
| even_small | none | none |

## Figure 5 (weight decay)
| λ | Spokes | Steepest slope | Paper's limit |
|---|---|---|---|
| 0.5 | 1 | 0.20 | ≈ 11 |
| 0.1 | 2 | 0.80 | 24 |
| 0.05 | 3 | 1.11 | 40 |
| 0.01 | 3 | 1.47 | 168 |
- Bigger λ gives a flatter landscape (matches the paper)
- Measured slopes are far below the paper's limit (limit is loose)
- Bigger λ also gives fewer spokes and a worse fit at λ = 0.5 (my observation)