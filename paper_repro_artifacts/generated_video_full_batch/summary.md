# full_batch_252_remote_20260422_r16b 汇总

- `batch_root`: `runs/generated_video_batch/full_batch_252_remote_20260422_r16b`
- `dataset_root`: `./gen_dataset/gen_datas`
- 请求样本数: `252`
- 最终 PIOM 成功数: `245` / `252`
- 总 wall time: `11821.0s` (`197.02 min`)

## Stage Summary

| stage | pass | fail |
| --- | ---: | ---: |
| prepare_hand_scene | 250 | 2 |
| prepare_fp_scene | 252 | 0 |
| hamer_infer | 250 | 2 |
| export_hand_sequence | 245 | 7 |
| foundationpose_infer | 247 | 5 |
| export_object_sequence | 252 | 0 |
| build_piom_package | 245 | 7 |
| build_parsed_sequence | 245 | 7 |
| piom_infer | 245 | 7 |

## Proxy Summary

- `valid_frame_ratio` mean/median: `0.8963` / `1.0`
- `valid_frame_ratio == 1.0`: `179`
- `valid_frame_ratio >= 0.9`: `179`
- `hand_object_min_distance_mm` reduction mean/median: `8.2509` / `7.7052`, improved `207`
- `jk_hand_mm` reduction mean/median: `-2.7627` / `-1.1813`, improved `105`
- `jk_object_mm` reduction mean/median: `-0.1002` / `-0.0901`, improved `6`
- `pose_jump_ratio` reduction mean/median: `-0.0001` / `0.0`, improved `8`

## Per Object

| object | requested | success | min_distance_reduction_mean_mm | jk_hand_reduction_mean_mm | valid_frame_ratio_mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 003_cracker_box | 51 | 51 | 7.5478 | -3.956 | 0.9652 |
| 005_tomato_soup_can | 49 | 49 | 12.9488 | 0.2193 | 0.9228 |
| 008_pudding_box | 47 | 47 | 6.3818 | -0.1526 | 0.9897 |
| 009_gelatin_box | 21 | 21 | 10.4526 | -5.6763 | 0.9615 |
| 011_banana | 64 | 62 | 5.7799 | -2.1449 | 0.7351 |
| 035_power_drill | 20 | 15 | 8.2818 | -15.0994 | 0.8572 |

## Failed Clips

| sequence_id | first_failure_stage |
| --- | --- |
| 011_banana_above_040 | prepare_hand_scene |
| 011_banana_above_054 | prepare_hand_scene |
| 035_power_drill_above_016 | export_hand_sequence |
| 035_power_drill_above_017 | export_hand_sequence |
| 035_power_drill_above_018 | export_hand_sequence |
| 035_power_drill_above_019 | export_hand_sequence |
| 035_power_drill_above_020 | export_hand_sequence |

## Top Stable Cases By Min-Distance Reduction

| sequence_id | valid_frame_ratio | min_distance_reduction_mm | jk_hand_reduction_mm |
| --- | ---: | ---: | ---: |
| 003_cracker_box_above_011 | 1.0 | 37.4917 | 0.761 |
| 005_tomato_soup_can_above_024 | 1.0 | 33.4337 | -13.2376 |
| 003_cracker_box_above_010 | 1.0 | 30.4415 | -15.2625 |
| 003_cracker_box_above_008 | 1.0 | 27.0529 | 3.4571 |
| 005_tomato_soup_can_above_026 | 1.0 | 26.7878 | -5.6272 |
| 005_tomato_soup_can_above_043 | 1.0 | 24.6554 | 5.8694 |
| 005_tomato_soup_can_above_039 | 1.0 | 23.988 | -13.7305 |
| 003_cracker_box_above_023 | 1.0 | 22.1143 | -11.4278 |
| 009_gelatin_box_above_001 | 1.0 | 20.8322 | -9.7423 |
| 008_pudding_box_above_015 | 1.0 | 20.5682 | 4.0758 |

## Top Stable Cases By Hand-Jerk Reduction

| sequence_id | valid_frame_ratio | jk_hand_reduction_mm | min_distance_reduction_mm |
| --- | ---: | ---: | ---: |
| 005_tomato_soup_can_above_035 | 1.0 | 30.4995 | 3.19 |
| 008_pudding_box_above_001 | 1.0 | 22.9732 | 8.0003 |
| 008_pudding_box_above_003 | 1.0 | 22.9732 | 8.0003 |
| 008_pudding_box_above_032 | 1.0 | 21.9378 | -0.1145 |
| 005_tomato_soup_can_above_028 | 1.0 | 19.3746 | 5.1959 |
| 005_tomato_soup_can_above_045 | 1.0 | 19.2928 | 18.8978 |
| 005_tomato_soup_can_above_010 | 1.0 | 18.6095 | 17.0692 |
| 003_cracker_box_above_032 | 1.0 | 18.239 | -5.7202 |
| 005_tomato_soup_can_above_042 | 1.0 | 17.7051 | 14.6577 |
| 003_cracker_box_above_037 | 1.0 | 15.2718 | 1.5942 |
