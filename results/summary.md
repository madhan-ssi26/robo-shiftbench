# Results

Tasks: pick_place, two_bin. Training seeds per cell: 3, 3. 50 evaluation episodes per policy and condition. Values are success rates in percent with 95% bootstrap intervals over training seeds and evaluation episodes.

## Nominal and shifted success

| Task | Objective | Nominal | Mean over 16 shifts | Retained |
|---|---|---|---|---|
| pick_place | ACT (L1 + CVAE) | 96 [89, 100] | 68 [63, 73] | 71 [66, 75] |
| pick_place | Diffusion (DDIM) | 78 [63, 90] | 51 [43, 59] | 66 [61, 71] |
| pick_place | Flow matching | 87 [78, 95] | 56 [50, 62] | 65 [61, 70] |
| two_bin | ACT (L1 + CVAE) | 99 [95, 100] | 65 [61, 69] | 66 [63, 69] |
| two_bin | Diffusion (DDIM) | 97 [90, 100] | 63 [58, 66] | 65 [61, 69] |
| two_bin | Flow matching | 88 [80, 95] | 55 [50, 61] | 63 [59, 67] |

## Paired differences (percentage points, pooled over tasks)

Policies are compared on identical scenes, so the interval is on the paired difference.

| Comparison | Nominal | Mean over shifts |
|---|---|---|
| Flow matching minus Diffusion (DDIM) | +0.0 [-8.7, +8.0] | -1.1 [-6.6, +4.7] |
| Flow matching minus ACT (L1 + CVAE) | -10.0 [-17.0, -4.0] | -10.6 [-15.3, -6.6] |
| Diffusion (DDIM) minus ACT (L1 + CVAE) | -10.0 [-17.0, -4.0] | -9.5 [-14.0, -5.2] |

## Success by condition (pooled over tasks)

| Family | Condition | ACT (L1 + CVAE) | Diffusion (DDIM) | Flow matching |
|---|---|---|---|---|
| nominal | nominal | 97 | 87 | 87 |
| visual | light_dim | 70 | 77 | 69 |
| visual | light_bright | 20 | 18 | 19 |
| visual | light_direction | 89 | 84 | 83 |
| visual | camera_3cm | 97 | 84 | 87 |
| visual | camera_8cm | 89 | 75 | 81 |
| visual | table_dark | 24 | 39 | 29 |
| visual | cube_orange | 51 | 44 | 29 |
| visual | distractors | 18 | 11 | 14 |
| visual | image_noise | 63 | 60 | 45 |
| physical | cube_small | 97 | 66 | 72 |
| physical | cube_large | 87 | 79 | 80 |
| physical | cube_heavy | 77 | 50 | 51 |
| physical | slippery | 97 | 87 | 87 |
| spatial | position_ood | 27 | 4 | 4 |
| control | action_delay_2 | 98 | 83 | 91 |
| control | state_noise | 59 | 51 | 53 |
