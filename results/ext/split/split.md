# Split hand-off (D): an estimate from measured parts, not built

Written by `python -m kvnet.simgrid --split` (kvnet.simgrid.split_estimate: assumptions there). Mean seconds per held-out document: re-reading it, sending its cache, the better of the two per document, and a split hand-off at its best split point (the receiver re-prefills the first k positions while the cache of the rest arrives); 'gain' = split over the better of the two - 1; k/n = the median share re-prefilled. Perfect overlap and a free join: an upper bound.


## T4 1.7B MultiFieldQA

| receiver | link | re-read | cache | better of the two | split | gain | k/n |
|---|---|---|---|---|---|---|---|
| idle | 1 Gbps | 4.52 | 9.47 | 4.52 | 4.11 | -9.0% | 0.83 |
| idle | 2 Gbps | 4.52 | 6.18 | 4.52 | 3.88 | -14.1% | 0.71 |
| idle | 3 Gbps | 4.52 | 5.09 | 4.52 | 3.73 | -17.5% | 0.62 |
| idle | 5 Gbps | 4.52 | 4.21 | 4.19 | 3.54 | -15.6% | 0.50 |
| idle | 10 Gbps | 4.52 | 3.55 | 3.55 | 3.31 | -6.7% | 0.34 |
| idle | 20 Gbps | 4.52 | 3.22 | 3.22 | 3.14 | -2.4% | 0.20 |
| busy | 1 Gbps | 7.16 | 10.73 | 7.16 | 6.04 | -15.6% | 0.73 |
| busy | 2 Gbps | 7.16 | 7.44 | 7.06 | 5.56 | -21.2% | 0.58 |
| busy | 3 Gbps | 7.16 | 6.34 | 6.34 | 5.29 | -16.5% | 0.48 |
| busy | 5 Gbps | 7.16 | 5.46 | 5.46 | 4.98 | -8.8% | 0.36 |
| busy | 10 Gbps | 7.16 | 4.81 | 4.81 | 4.66 | -3.1% | 0.22 |
| busy | 20 Gbps | 7.16 | 4.48 | 4.48 | 4.43 | -0.9% | 0.11 |

## T4 0.6B MultiFieldQA

| receiver | link | re-read | cache | better of the two | split | gain | k/n |
|---|---|---|---|---|---|---|---|
| idle | 1 Gbps | 3.06 | 8.64 | 3.06 | 2.86 | -6.3% | 0.89 |
| idle | 2 Gbps | 3.06 | 5.35 | 3.06 | 2.74 | -10.4% | 0.81 |
| idle | 3 Gbps | 3.06 | 4.25 | 3.06 | 2.65 | -13.3% | 0.73 |
| idle | 5 Gbps | 3.06 | 3.37 | 3.05 | 2.53 | -16.8% | 0.64 |
| idle | 10 Gbps | 3.06 | 2.71 | 2.70 | 2.38 | -11.8% | 0.48 |
| idle | 20 Gbps | 3.06 | 2.38 | 2.38 | 2.26 | -5.0% | 0.33 |
| busy | 1 Gbps | 4.93 | 9.64 | 4.93 | 4.37 | -11.3% | 0.81 |
| busy | 2 Gbps | 4.93 | 6.35 | 4.93 | 4.09 | -16.9% | 0.70 |
| busy | 3 Gbps | 4.93 | 5.25 | 4.87 | 3.92 | -19.4% | 0.62 |
| busy | 5 Gbps | 4.93 | 4.37 | 4.36 | 3.72 | -14.8% | 0.50 |
| busy | 10 Gbps | 4.93 | 3.72 | 3.72 | 3.48 | -6.3% | 0.34 |
| busy | 20 Gbps | 4.93 | 3.39 | 3.39 | 3.31 | -2.2% | 0.20 |

## T4 4B MultiFieldQA

| receiver | link | re-read | cache | better of the two | split | gain | k/n |
|---|---|---|---|---|---|---|---|
| idle | 1 Gbps | 10.13 | 14.56 | 10.13 | 8.60 | -15.1% | 0.72 |
| idle | 2 Gbps | 10.13 | 10.33 | 9.98 | 7.96 | -20.2% | 0.56 |
| idle | 3 Gbps | 10.13 | 8.92 | 8.92 | 7.59 | -14.9% | 0.47 |
| idle | 5 Gbps | 10.13 | 7.79 | 7.79 | 7.18 | -7.8% | 0.36 |
| idle | 10 Gbps | 10.13 | 6.95 | 6.95 | 6.75 | -2.9% | 0.22 |
| idle | 20 Gbps | 10.13 | 6.52 | 6.52 | 6.46 | -0.9% | 0.11 |
| busy | 1 Gbps | 15.64 | 16.65 | 15.53 | 11.78 | -24.2% | 0.58 |
| busy | 2 Gbps | 15.64 | 12.42 | 12.42 | 10.64 | -14.3% | 0.42 |
| busy | 3 Gbps | 15.64 | 11.01 | 11.01 | 10.07 | -8.5% | 0.33 |
| busy | 5 Gbps | 15.64 | 9.88 | 9.88 | 9.48 | -4.1% | 0.23 |
| busy | 10 Gbps | 15.64 | 9.03 | 9.03 | 8.92 | -1.2% | 0.12 |
| busy | 20 Gbps | 15.64 | 8.61 | 8.61 | 8.58 | -0.4% | 0.05 |

## T4 1.7B HotpotQA

| receiver | link | re-read | cache | better of the two | split | gain | k/n |
|---|---|---|---|---|---|---|---|
| idle | 1 Gbps | 4.82 | 10.76 | 4.82 | 4.24 | -12.1% | 0.81 |
| idle | 2 Gbps | 4.82 | 6.71 | 4.82 | 3.92 | -18.7% | 0.70 |
| idle | 3 Gbps | 4.82 | 5.35 | 4.82 | 3.72 | -22.9% | 0.62 |
| idle | 5 Gbps | 4.82 | 4.27 | 4.27 | 3.47 | -18.7% | 0.50 |
| idle | 10 Gbps | 4.82 | 3.46 | 3.46 | 3.18 | -8.2% | 0.35 |
| idle | 20 Gbps | 4.82 | 3.05 | 3.05 | 2.96 | -3.0% | 0.22 |
| busy | 1 Gbps | 7.11 | 11.21 | 7.11 | 5.53 | -22.3% | 0.72 |
| busy | 2 Gbps | 7.11 | 7.16 | 6.86 | 4.89 | -28.7% | 0.58 |
| busy | 3 Gbps | 7.11 | 5.80 | 5.80 | 4.54 | -21.8% | 0.48 |
| busy | 5 Gbps | 7.11 | 4.72 | 4.72 | 4.14 | -12.4% | 0.37 |
| busy | 10 Gbps | 7.11 | 3.91 | 3.91 | 3.72 | -4.8% | 0.23 |
| busy | 20 Gbps | 7.11 | 3.51 | 3.51 | 3.45 | -1.5% | 0.12 |

## L4 1.7B MultiFieldQA

| receiver | link | re-read | cache | better of the two | split | gain | k/n |
|---|---|---|---|---|---|---|---|
| idle | 1 Gbps | 2.43 | 8.28 | 2.43 | 2.34 | -3.7% | 0.91 |
| idle | 2 Gbps | 2.43 | 4.99 | 2.43 | 2.27 | -6.6% | 0.83 |
| idle | 3 Gbps | 2.43 | 3.89 | 2.43 | 2.22 | -8.9% | 0.77 |
| idle | 5 Gbps | 2.43 | 3.01 | 2.43 | 2.13 | -12.4% | 0.66 |
| idle | 10 Gbps | 2.43 | 2.36 | 2.33 | 2.01 | -13.8% | 0.50 |
| idle | 20 Gbps | 2.43 | 2.03 | 2.02 | 1.90 | -6.0% | 0.34 |
| busy | 1 Gbps | 3.85 | 9.02 | 3.85 | 3.56 | -7.5% | 0.83 |
| busy | 2 Gbps | 3.85 | 5.73 | 3.85 | 3.37 | -12.4% | 0.72 |
| busy | 3 Gbps | 3.85 | 4.64 | 3.85 | 3.24 | -15.8% | 0.62 |
| busy | 5 Gbps | 3.85 | 3.76 | 3.72 | 3.07 | -17.4% | 0.52 |
| busy | 10 Gbps | 3.85 | 3.10 | 3.10 | 2.85 | -7.9% | 0.36 |
| busy | 20 Gbps | 3.85 | 2.77 | 2.77 | 2.68 | -3.1% | 0.22 |

## L40S 1.7B MultiFieldQA

| receiver | link | re-read | cache | better of the two | split | gain | k/n |
|---|---|---|---|---|---|---|---|
| idle | 1 Gbps | 1.23 | 7.63 | 1.23 | 1.23 | -0.6% | 0.98 |
| idle | 2 Gbps | 1.23 | 4.34 | 1.23 | 1.22 | -1.2% | 0.95 |
| idle | 3 Gbps | 1.23 | 3.24 | 1.23 | 1.21 | -1.8% | 0.92 |
| idle | 5 Gbps | 1.23 | 2.36 | 1.23 | 1.20 | -2.8% | 0.88 |
| idle | 10 Gbps | 1.23 | 1.71 | 1.23 | 1.17 | -4.8% | 0.79 |
| idle | 20 Gbps | 1.23 | 1.38 | 1.23 | 1.14 | -7.3% | 0.66 |
| busy | 1 Gbps | 1.41 | 7.68 | 1.41 | 1.39 | -1.3% | 0.97 |
| busy | 2 Gbps | 1.41 | 4.39 | 1.41 | 1.37 | -2.6% | 0.92 |
| busy | 3 Gbps | 1.41 | 3.29 | 1.41 | 1.35 | -3.8% | 0.89 |
| busy | 5 Gbps | 1.41 | 2.41 | 1.41 | 1.33 | -5.7% | 0.83 |
| busy | 10 Gbps | 1.41 | 1.75 | 1.41 | 1.28 | -9.1% | 0.70 |
| busy | 20 Gbps | 1.41 | 1.43 | 1.39 | 1.23 | -11.5% | 0.56 |

## L40S 8B MultiFieldQA

| receiver | link | re-read | cache | better of the two | split | gain | k/n |
|---|---|---|---|---|---|---|---|
| idle | 1 Gbps | 2.59 | 10.33 | 2.59 | 2.52 | -2.6% | 0.92 |
| idle | 2 Gbps | 2.59 | 6.10 | 2.59 | 2.46 | -4.8% | 0.86 |
| idle | 3 Gbps | 2.59 | 4.69 | 2.59 | 2.41 | -6.7% | 0.80 |
| idle | 5 Gbps | 2.59 | 3.56 | 2.59 | 2.34 | -9.6% | 0.70 |
| idle | 10 Gbps | 2.59 | 2.71 | 2.59 | 2.22 | -14.3% | 0.55 |
| idle | 20 Gbps | 2.59 | 2.29 | 2.27 | 2.10 | -7.5% | 0.39 |
| busy | 1 Gbps | 3.10 | 10.39 | 3.10 | 2.94 | -5.3% | 0.89 |
| busy | 2 Gbps | 3.10 | 6.16 | 3.10 | 2.81 | -9.3% | 0.80 |
| busy | 3 Gbps | 3.10 | 4.75 | 3.10 | 2.71 | -12.5% | 0.72 |
| busy | 5 Gbps | 3.10 | 3.62 | 3.10 | 2.57 | -17.0% | 0.61 |
| busy | 10 Gbps | 3.10 | 2.77 | 2.75 | 2.38 | -13.7% | 0.44 |
| busy | 20 Gbps | 3.10 | 2.35 | 2.34 | 2.21 | -5.9% | 0.28 |
