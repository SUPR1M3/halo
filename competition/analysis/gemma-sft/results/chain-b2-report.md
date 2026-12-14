step commits: s0=adc4c56d, s1=90ccff48
| point | step | median tok/s/GPU | vs previous | noise | verdict | peak alloc GiB | peak reserved GiB | step-1 loss | same batches as s0 |
|---|---|---|---|---|---|---|---|---|---|
| 1024x8 | s0 | 13546.3 (3) |  |  | base | 154.26 | 167.45 | 7.065040 | True |
| 1024x8 | s1 | 14200.0 (3) | 1.0483 | 10.3% | within noise | 154.27 | 167.50 | 7.077140 | True |
| 2048x1 | s0 | 6407.9 (3) |  |  | base | 101.86 | 113.21 | 7.431567 | True |
| 2048x1 | s1 | 6344.4 (3) | 0.9901 | 1.2% | within noise | 101.88 | 111.02 | 7.456129 | True |
| 4096x1 | s0 | 10723.9 (3) |  |  | base | 121.90 | 129.36 | 6.787716 | True |
| 4096x1 | s1 | 11286.1 (3) | 1.0524 | 6.2% | within noise | 121.83 | 131.66 | 6.797557 | True |
| 8192x1 | s0 | 13858.2 (3) |  |  | base | 151.17 | 166.30 | 6.709801 | True |
| 8192x1 | s1 | 13741.7 (3) | 0.9916 | 3.1% | within noise | 151.22 | 166.27 | 6.709801 | True |
