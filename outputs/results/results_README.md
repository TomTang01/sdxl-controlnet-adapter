**Structure**:

```text
results/
├── results_README.md            this file
├── 3.2_detector_ceiling.md      results for how well the detector reads the 32 original COCO photos
├── 3.2_metrics.md               (Sec. 3.2) measurement results for the evaluation of SD1.5 and SDXL Controlnets
├── 3.2_metrics/                 Sec. 3.2 report's supporting files
├── 3.4_latent_map.md            (Sec. 3.4) latent map L fit, held-out R² (made by fit_latent_map_3.4.py)
├── 3.4_strength_calibration.md  adapter strength choice (made by evaluation/calibrate_strength_3.4.py)
├── 3.4_strength_calibration/    adapter strength choice contact sheet
├── 3.4_eval.md                  Sec. 3.4 results: base + 5 SDXL fine-tunes (made by run_eval_3.4.py)
└── 3.4_eval/                    Sec. 3.4 results' CSVs and example sheets
```


**Detail Descriptions**:

`3.2_detector_ceiling.md`

 - What this measures: how accurately the evaluation pose detector finds the keypoints on the original COCO photos of the 32 evaluation poses, compared with COCO's human-annotated ground truth. Generated images cannot be scored better than the detector can read a real photo, so this is the realistic upper bound for the Sec. 3.2 pose metrics. It also confirms the detector works end to end.

 - Setup:
    - Detector: RT-DETR (`PekingU/rtdetr_r50vd_coco_o365`) finds people (score ≥ 0.3), then ViTPose++-H (`usyd-community/vitpose-plus-huge`, COCO expert head, fp16 on the GPU) puts 17 COCO keypoints on each.
    - Score: OKS (object keypoint similarity, the measure behind COCO keypoint AP; 1 = perfect) between the ground truth and the best-matching detected person, using COCO's keypoint sigmas and the annotation's area.
    - Command: `.venv\Scripts\python evaluation\detect_poses.py --ceiling` (from `sd-txt2img/`).
    - Raw detections: `sd-txt2img/poses/eval_3.2/ceiling_detections.json`.

 - Takeaways:
    - The detector is very accurate on these poses. mean OKS 0.969, every pose above 0.9. Any pose error measured on generated images is therefore almost entirely the image's (i.e. the ControlNet's), not the detector's.
    - Category difficulty for the detector itself: side view (0.956) and sitting (0.963) are a little harder than standing (0.984), as expected from self-occlusion. Small compared with what generated images will show.
    - train2017 photos are not easier. 0.965 vs 0.971 for val2017, so the detector having been trained on train2017 does not visibly inflate the ceiling.

`3.2_metrics.md`
 - comes from evaluation/metrics.py.
 - DO NOT MODIFY. Rerun metrics.py instead.

`3.4_latent_map.md`
 - comes from train_map/fit_latent_map_3.4.py.
 - DO NOT MODIFY. Rerun fit_latent_map_3.4.py instead.

`3.4_strength_calibration.md`
 - comes from evaluation/calibrate_strength_3.4.py
 - DO NOT MODIFY. Rerun calibrate_strength_3.4.py instead.

`3.4_eval.md`
 - comes from evaluation/run_eval_3.4.py.
 - DO NOT MODIFY. Rerun run_eval_3.4.py.