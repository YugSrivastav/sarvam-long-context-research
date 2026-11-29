| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |           pp512 |        122.60 ± 1.42 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |           tg128 |         27.66 ± 1.88 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   pp512 @ d1536 |        100.86 ± 8.06 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   tg128 @ d1536 |         22.02 ± 0.02 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   pp512 @ d3584 |         83.08 ± 2.04 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   tg128 @ d3584 |         15.23 ± 0.36 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   pp512 @ d7552 |         60.97 ± 0.19 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   tg128 @ d7552 |          7.33 ± 0.11 |

build: 26f5048d5 (12698)
