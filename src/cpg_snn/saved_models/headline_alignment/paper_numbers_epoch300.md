# Paper numbers: /cerna/home/connor.marsh/rospider_enigma/src/cpg_snn/leg_grouped_timing/outputs/6_neuromod_grouped/headline_model_64_seed2 (epoch300.pt)

arch neuromod_grouped, period 154.0 steps, 8 gaits, G=6 N=6 H=64 Ho=32

## Size and training

- neurons 996; parameters used 49,458 (7,968 gait-dependent), allocated 56,562
- epochs 300, best val MSE 0.0002834756522828926, GPU Tesla T4, wall-clock 0.852267778490269 h

## Steady state (free-running)

- RMSE 0.791 deg, MAE 0.608 deg, 1.95% of each joint's range
- ranges of motion 30.0-60.2 deg
- RMSE by joint type: coxa 0.708, femur 0.837, tibia 0.828
- spread across gaits 0.207 deg; least accurate Tripod left

## Switching

- post-switch RMSE (100 steps, 12 phases): 3.967 deg
- settling below 5.0 deg, error = max over joints: median 147.0 steps (0.955 cycles), IQR 61.8-236.0, range 14-307; unsettled 0 of 672
- settling below 5.0 deg, error = mean over joints: median 12.0 steps (0.078 cycles), IQR 5.0-18.0, range 0-30; unsettled 0 of 672
- peak deviation: median 22.71 deg, max 50.38 deg
- fixed-phase controller wait: mean 0.498 cycles

## Mixing (network vs table blend)

- within footfall order: RMSE 4.57 +/- 0.48 deg (n=12); coxa 4.50, femur 3.78, tibia 5.42
- cross footfall order: RMSE 5.55 +/- 0.84 deg (n=12); coxa 5.07, femur 4.23, tibia 7.34

## Timing layer

- rate alignment: mean 0.306, range 0.000-0.667 over sub-networks x gaits
- pass-fraction distance: within footfall order 0.308, between 0.446

| Gait | Coxa | Femur | Tibia | All | Post-switch | Align |
|---|---|---|---|---|---|---|
| Tripod forward | 0.85 | 0.98 | 0.83 | 0.89 | 3.88 | 0.25 |
| Tripod backward | 0.76 | 0.79 | 0.74 | 0.77 | 3.91 | 0.25 |
| Tripod left | 0.74 | 0.96 | 1.06 | 0.92 | 3.87 | 0.33 |
| Tripod right | 0.59 | 0.76 | 0.79 | 0.71 | 3.88 | 0.25 |
| Ripple forward | 0.67 | 0.77 | 0.69 | 0.71 | 4.02 | 0.28 |
| Ripple backward | 0.81 | 0.78 | 0.73 | 0.77 | 3.97 | 0.42 |
| Ripple left | 0.59 | 0.75 | 0.92 | 0.75 | 4.01 | 0.39 |
| Ripple right | 0.65 | 0.91 | 0.86 | 0.81 | 4.19 | 0.28 |

## LaTeX (Table tab:accuracy)

```latex
\begin{table}[h]
\caption{Free-running joint-angle RMSE per gait}\label{tab:accuracy}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccc}
\toprule%
Gait & Coxa ($^\circ$) & Femur ($^\circ$) & Tibia ($^\circ$) & All joints ($^\circ$) & Post-switch\footnotemark[1] ($^\circ$) \\
\midrule
Tripod forward & 0.85 & 0.98 & 0.83 & 0.89 & 3.88 \\
Tripod backward & 0.76 & 0.79 & 0.74 & 0.77 & 3.91 \\
Tripod left & 0.74 & 0.96 & 1.06 & 0.92 & 3.87 \\
Tripod right & 0.59 & 0.76 & 0.79 & 0.71 & 3.88 \\
Ripple forward & 0.67 & 0.77 & 0.69 & 0.71 & 4.02 \\
Ripple backward & 0.81 & 0.78 & 0.73 & 0.77 & 3.97 \\
Ripple left & 0.59 & 0.75 & 0.92 & 0.75 & 4.01 \\
Ripple right & 0.65 & 0.91 & 0.86 & 0.81 & 4.19 \\
\midrule
All gaits & 0.71 & 0.84 & 0.83 & 0.79 & 3.97 \\
\botrule
\end{tabular*}
\footnotetext[1]{Over the 100 timesteps after a switch into the gait, averaged over all source gaits and 12 switch phases (Methods).}
\end{table}
```
