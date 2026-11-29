| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |           pp512 |        120.04 ± 0.29 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   pp512 @ d1536 |        101.08 ± 1.03 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   pp512 @ d3584 |         83.22 ± 2.08 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   pp512 @ d7680 |         58.52 ± 0.95 |

build: 26f5048d5 (12698)
