# GTSDB: street scenes and their signs

Official cut: photos 00000-00599 train, the rest test. Validation: 20% of the training photos, in whole blocks of 20 consecutive numbers, drawn within strata of blocks with as many photos without signs (seed 42).

| | train | val | test |
|---|---|---|---|
| photos | 480 | 120 | 300 |
| photos without signs | 76 | 18 | 65 |
| signs | 680 | 172 | 361 |
|   prohibitory | 313 | 83 | 161 |
|   danger | 123 | 33 | 63 |
|   mandatory | 94 | 20 | 49 |
|   other | 150 | 36 | 88 |
| classes present (of 43) | 42 | 34 | 38 |
| sign size, median px | 39.0 | 40.5 | 39.0 |
| sign size, 10th-90th pct px | 23-73 | 24-80 | 25-73 |
| sign size, min-max px | 17-129 | 18-125 | 19-126 |

## Do neighbouring photos show the same place?

Correlation of 34 x 20 grey thumbnails, photo i against photo i+1, and random pairs more than 50 numbers apart:

- neighbours, median: 0.609
- random pairs, median: 0.505, 99th percentile: 0.867
- neighbours above that 99th percentile: 7.3%
