| Configuration | Tokens/s | Speedup, total time | Speedup, median problem | Tokens per forward pass | Draft acceptance | Token-identical to `plain` | Hidden tests passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hf_greedy` | 33.4 | 0.98x | 0.99x | n/a | n/a | 105/105 | 31/105 |
| `plain` | 33.9 | 1.00x | 1.00x | 1.00 | n/a | 105/105 | 31/105 |
| `hf_pld_k16` | 65.0 | 1.92x | 2.05x | n/a | n/a | 101/105 | 31/105 |
| `hybrid_k4` | 75.2 | 2.22x | 2.26x | 3.50 | 86% | 104/105 | 31/105 |
| `hybrid_k8` | 75.7 | 2.24x | 2.30x | 4.82 | 76% | 103/105 | 31/105 |
| `ngram_k16` | 93.2 | 2.76x | 2.77x | 5.79 | 57% | 102/105 | 31/105 |
| `hybrid_k16` | 98.6 | 2.91x | 2.99x | 6.12 | 62% | 103/105 | 31/105 |
| `pointer_k16` | 101.8 | 3.01x | 3.09x | 5.16 | 80% | 103/105 | 31/105 |
| `hybrid_k32` | 112.0 | 3.31x | 3.34x | 7.18 | 45% | 104/105 | 31/105 |
