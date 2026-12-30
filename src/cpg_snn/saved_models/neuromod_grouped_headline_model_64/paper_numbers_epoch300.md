# Paper numbers: /cerna/home/connor.marsh/rospider_enigma/src/cpg_snn/leg_grouped_timing/outputs/6_neuromod_grouped/neuromod_grouped_headline_model_64 (epoch300.pt)

arch neuromod_grouped, period 154.0 steps, 8 gaits, G=6 N=6 H=64 Ho=32

## Size and training

- neurons 996; parameters used 49,458 (7,968 gait-dependent), allocated 56,562
- epochs 300, best val MSE 0.0004419637150191714, GPU Tesla T4, wall-clock 0.8671617068736109 h

## Steady state (free-running)

- RMSE 0.824 deg, MAE 0.634 deg, 2.02% of each joint's range
- ranges of motion 30.0-60.2 deg
- RMSE by joint type: coxa 0.807, femur 0.836, tibia 0.829
- spread across gaits 0.079 deg; least accurate Ripple right

## Switching

- post-switch RMSE (100 steps, 12 phases): 3.407 deg
- settling below 5.0 deg, error = max over joints: median 74.0 steps (0.481 cycles), IQR 46.0-126.0, range 13-307; unsettled 0 of 672
- settling below 5.0 deg, error = mean over joints: median 8.0 steps (0.052 cycles), IQR 3.0-13.0, range 0-21; unsettled 0 of 672
- peak deviation: median 21.93 deg, max 49.98 deg
- fixed-phase controller wait: mean 0.498 cycles

## Mixing (network vs table blend)

- within footfall order: RMSE 3.83 +/- 0.32 deg (n=12); coxa 4.36, femur 2.99, tibia 4.13
- cross footfall order: RMSE 4.63 +/- 0.50 deg (n=12); coxa 5.18, femur 3.82, tibia 4.90

## Timing layer

- rate alignment: mean 0.316, range 0.167-0.667 over sub-networks x gaits
- pass-fraction distance: within footfall order 0.283, between 0.452

| Gait | Coxa | Femur | Tibia | All | Post-switch | Align |
|---|---|---|---|---|---|---|
| Tripod forward | 0.89 | 0.89 | 0.77 | 0.85 | 3.37 | 0.33 |
| Tripod backward | 0.86 | 0.84 | 0.87 | 0.86 | 3.38 | 0.28 |
| Tripod left | 0.78 | 0.80 | 0.84 | 0.81 | 3.36 | 0.28 |
| Tripod right | 0.76 | 0.79 | 0.85 | 0.80 | 3.35 | 0.33 |
| Ripple forward | 0.85 | 0.81 | 0.67 | 0.78 | 3.51 | 0.31 |
| Ripple backward | 0.88 | 0.84 | 0.85 | 0.86 | 3.46 | 0.25 |
| Ripple left | 0.69 | 0.85 | 0.83 | 0.79 | 3.44 | 0.39 |
| Ripple right | 0.74 | 0.88 | 0.96 | 0.86 | 3.39 | 0.36 |

## LaTeX (Table tab:accuracy)

```latex
\begin{table}[h]
\caption{Free-running joint-angle RMSE per gait}\label{tab:accuracy}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccc}
\toprule%
Gait & Coxa ($^\circ$) & Femur ($^\circ$) & Tibia ($^\circ$) & All joints ($^\circ$) & Post-switch\footnotemark[1] ($^\circ$) \\
\midrule
Tripod forward & 0.89 & 0.89 & 0.77 & 0.85 & 3.37 \\
Tripod backward & 0.86 & 0.84 & 0.87 & 0.86 & 3.38 \\
Tripod left & 0.78 & 0.80 & 0.84 & 0.81 & 3.36 \\
Tripod right & 0.76 & 0.79 & 0.85 & 0.80 & 3.35 \\
Ripple forward & 0.85 & 0.81 & 0.67 & 0.78 & 3.51 \\
Ripple backward & 0.88 & 0.84 & 0.85 & 0.86 & 3.46 \\
Ripple left & 0.69 & 0.85 & 0.83 & 0.79 & 3.44 \\
Ripple right & 0.74 & 0.88 & 0.96 & 0.86 & 3.39 \\
\midrule
All gaits & 0.81 & 0.84 & 0.83 & 0.82 & 3.41 \\
\botrule
\end{tabular*}
\footnotetext[1]{Over the 100 timesteps after a switch into the gait, averaged over all source gaits and 12 switch phases (Methods).}
\end{table}
```
