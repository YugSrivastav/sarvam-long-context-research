| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |           tg128 |         27.60 ± 0.59 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   tg128 @ d1536 |         21.42 ± 0.24 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   tg128 @ d3584 |         17.18 ± 0.64 |
| llama 3B Q4_K - Medium         |   1.44 GiB |     2.53 B | CPU        |       8 |   tg128 @ d8064 |          6.83 ± 0.10 |

build: 26f5048d5 (12698)
