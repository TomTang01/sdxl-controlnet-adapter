# Cheap Adapter for SD1.5 Pose Controlnet to SDXL Image Generation

## What this project does:
This project trains an adapter for the official SD1.5 Pose Controlnet to SDXL. The idea is inspired by Ctrl-Adapter (ICLR 2025, arXiv 2404.09967). The main motivation is that recently there are a lot of great open source image generation models that came out. But it is hard for the open source community to keep up with all the changes. Extensions such as Controlnets cannot be inherited from one generation of model to the next. So I wanted to see if there is a way to reuse old Pose Controlnets on newer models. This will also benefit from not needing to train new controlnets for newer larger models. Larger models tend to mean larger Controlnets and more expensive to train.
| Model                                  | Parameters       | File Size |
| -------------------------------------- | ---------------- | --------- |
| SDXL OpenPose ControlNet (xinsir)      | 1,251 M (1.25 B) | 2.50 GB   |
| SD1.5 OpenPose ControlNet (lllyasviel) | 361 M            | 0.72 GB   |
| **My adapter**           | **7.0 M**            | **28 MB**     |
| Ctrl Adapter         | ≈ 184 M          | ≈ 0.74 GB |


## Structure

```text
sd-txt2img/
    ├── README.md                    this file
    ├── .venv/
    ├── models/                      diffusion models, ControlNets, VAEs
    │   ├── sd1.5/                   SD1.5 base + fine-tunes
    │   ├── sdxl/                    SDXL base + fine-tunes
    │   ├── vae/                     standalone VAEs
    │   ├── openpose/                OpenPose ControlNets
    │   ├── pose_detector/           ViTPose++-H + RT-DETR
    │   ├── clip/                    CLIP ViT-B/16 for CLIPSIM
    │   └── adapter_3.4/             latent map L + trained adapters, one folder per run
    ├── outputs/                     generated images and results
    │   ├── adapter_3.4_samples/     sample sheets saved during training, each showing skeleton | adapter off | adapter on.
    │   ├── sd1.5/                   holds the evalutation images for SD1.5 base and its 5 fine-tunes using and not using the official SD1.5 Controlnet
    │   │   └── detections.json      the pose detector's output for every image
    │   ├── sdxl/                    holds the evalutation images for SDXL base and its 5 fine-tunes using and not using the xinsir Controlnet
    │   │   └── detections.json      the pose detector's output for every image
    │   ├── sdxl_3.4/                Sec. 3.4 evaluation images
    │   │   └── adapter_s1/          SD1.5 ControlNet + adapter at strength 1, for SDXL base and the 5 fine-tunes.
    │   │       └── detections.json  the pose detector's output for every image
    │   ├── sdxl_3.4_calib/          strength-calibration images. At strengths 0.5, 1, 1.5 and 2, plus one off image.
    │   │   └── detections.json      the pose detector's output for every image
    │   └── results/                 result and output images and grids for Sec 3.2 and Sec 3.4
    │       ├── results_README.md    detailed info of the sub files/folders in results/
    │       └── ...
    ├── images/                      Images used for explanation of latent mapping and adapter. Not outputs of this project.
    ├── poses/                       OpenPose skeleton images
    │   ├── sd15_512x768/            the 32 evaluation skeletons, SD1.5 size
    │   ├── sdxl_832x1216/           the same 32, SDXL size
    │   └── eval_3.2/                candidates, selection, poses.json (made by pose_set_step1.py and pose_set_step2.py)
    ├── data/
    │   ├── coco/                    COCO annotations + photos used
    │   ├── latent_map_3.4/          Sec. 3.4 photo list for the latent map L (samples.json)
    │   └── adapter_3.4/             Sec. 3.4 adapter training data (made by preparation/prepare_adapter_data_3.4.py)
    ├── preparation/                 setup: downloads and the adapter's training data
    │   ├── download_models.py       SD1.5 base parts + VAEs. Inherited from my previous projects.
    │   ├── download_controlnets.py  the SD1.5 and SDXL OpenPose ControlNets. Inherited from my previous projects.
    │   ├── download_pose_detector.py  ViTPose++-H + RT-DETR.
    │   └── prepare_adapter_data_3.4.py  Sec. 3.4: training data for the adapter
    ├── evaluation/                  all evaluation code (Sec. 3.2 and the Sec. 3.4 adapter)
    │   ├── pose_set_step1.py        the 32 evaluation poses, step 1: candidates. Inherited from previous project.
    │   ├── pose_set_step2.py        step 2: the final 32 from selection.txt. Inherited from previous project.
    │   ├── detect_poses.py          Sec 3.2 and Sec 3.4 detect poses
    │   ├── metrics_3.2.py           Sec. 3.2 apply metrics + report
    │   ├── metrics_3.4.py           Sec. 3.4 apply metrics + report
    │   ├── run_eval_3.2.py          Sec. 3.2 generate evaluation images
    │   ├── calibrate_strength_3.4.py  Sec. 3.4: compare strength for the adapter on SDXL
    │   └── run_eval_3.4.py          Sec. 3.4: generate evaluation images
    ├── train_map/                   Sec. 3.4: fitting L and training the adapter
    │   ├── make_latent_map_samples.py  make the photo and sample list for latent map L
    │   ├── download_images_for_latent_map.py   download images for fitting the latent map.
    │   ├── fit_latent_map.py        fits the latent map L (SDXL -> SD1.5 latent)
    │   ├── train_adapter_3.4.py     adapter training (pilot / main / resume)
    │   ├── load_models.py           helpers: load SD1.5 / SDXL parts
    │   ├── encode.py                helpers: photo -> latent, caption -> text inputs
    │   └── noise.py                 helpers: shared noise, x_t
    ├── apply_adapter.py             Sec. 3.4: running the adapter + the latent map L (generation and training)
    ├── logs/                        adapter training logs
    ├── setup.bat                    setup environment
    ├── requirements.txt
    ├── SD1.5.ipynb                  notebook playground for generating sd1.5 images one at a time. Stripped from previous project.
    ├── SDXL.ipynb                   notebook playground for generating sdxl images one at a time. Stripped from previous project.
    ├── SD1.5_ControlNet.ipynb       notebook playground for generating sd1.5 images using a controlnet one at a time. Modified from SD1.5.ipynb.
    ├── SDXL_ControlNet.ipynb        notebook playground for generating sdxl images using a controlnet one at a time. Modified from SDXL.ipynb.
    └── SDXL_SD15ControlNet_adapter.ipynb  notebook playground for generating sdxl images using the SD1.5 OpenPose ControlNet + adapter, one at a time.
```


## Code
This section is a more detailed explanation of all the code for this project.

### preparation/

`download_controlnets.py`: the SD1.5 and SDXL OpenPose ControlNets. Inherited from my previous projects.

`download_models.py`: SD1.5 base parts + VAEs. Inherited from my previous projects.

`download_pose_detector.py`: downloads ViTPose++-H and RT-DETR

`prepare_adapter_data_3.4.py`:
 - The photos for 3.4 are from COCO train2017 (4,000 train + 200 val). The Sec. 3.2 evaluation photos and all Sec. 3.2 candidates are excluded, so the adapter is never trained on a pose it is tested on.
 - For the photos that qualify, shuffle the whole list in a fixed order, by --seed 0. Then take the first 200 photos in that order as validation. Take the next 4,000 as training. Can change the numbers but the order is preserved.
 - Per photo, extract or generate the following 5 data to one file data/adapter_3.4/samples/<photo id>.safetensors. The format of the encoded latent or residual can befound in `encode.py` below.
 - data/adapter_3.4/common.safetensors: SD1.5's empty-prompt embedding (SDXL's empty prompt is all zeros) and the prompt used for the sample images during training.
 - photos are listed in data/adapter_3.4/manifest.json.
 - Photos already prepared are skipped, so the script can be stopped and restarted.

Results are in the form (for each `data/adapter_3.4/samples/<id>.safetensors`):
| Field         | Shape         | Data Type | Description                                                                                                            |
| ------------- | ------------- | --------- | ---------------------------------------------------------------------------------------------------------------------- |
| `latent`      | (4, H/8, W/8) | fp16      | SDXL VAE latent of the crop at the specified size (768 × 1152).                                                        |
| `skeleton`    | (3, H/2, W/2) | uint8     | Half-resolution OpenPose skeleton of every annotated person in the crop, generated from COCO's ground-truth keypoints. |
| `sdxl_tokens` | (K, 77, 2048) | fp16      | SDXL text embeddings of the photo's K ≤ 5 COCO captions (CLIP-L + CLIP-G).                                             |
| `sdxl_pooled` | (K, 1280)     | fp16      | Pooled text embeddings requirfit_latent_map_3.4.pyed by SDXL alongside the per-token embeddings.                                            |
| `sd15_tokens` | (K, 77, 768)  | fp16      | Embeddings of the same captions through SD1.5's CLIP-L, used for the SD1.5 ControlNet.                                 |

The usage of the extracted/generated features/residuals are explained in the **Method** section.

### evaluation/

`run_eval_3.2.py`: Runs the cells of SD1.5_ControlNet.ipynb / SDXL_ControlNet.ipynb multiple times. The prompts, VAE and every other setting are the ones from the notebook. Only MODEL_NAME, CFG_SCALE, STEPS, SCHEDULER, SEED, POSE_NAME/POSE_IMAGE, CONTROLNET_SCALE and OUT_DIR are set by this script.

Outputs to outputs/sd1.5/ and outputs/sdxl/ as: {MODEL_NAME}_{STEPS}steps_cfg{CFG_SCALE}_{SCHEDULER}_{POSE_NAME}_seed{seed}.png   (+ the _pose.png)
ControlNet-off baseline images use "nocontrol" in place of the pose name. Images that already exist are skipped, so an interrupted run can simply be started again.

`run_eval_3.4.py`: Copy of `run_eval_3.2.py`. With the tags --strength and --adapter and removed --off-seeds.

`detect_poses.py` has 2 modes:

`.venv\Scripts\python evaluation\detect_poses.py --ceiling`
 - Runs on the original COCO photos of the 32 evaluation poses and compares with COCO's ground truth. Shows the best AP-style score the detector can reach on real photos, and confirms the install works. Outputs to poses/eval_3.2/ceiling_detections.json.

`.venv\Scripts\python evaluation\detect_poses.py <folder>`
 - Runs on every .png/.jpg under <folder> and writes to <folder>/detections.json: in COCO-17 keypoint order with per-keypoint confidence.

`pose_set_step1.py` and `pose_set_step2.py`:
These 2 files are from previous projects. These 2 files are respondible for the preperation of the evaluation data set for the actual evaluation process. In short:
    1. It downloads COCO's 2017 annotations
    2. Bunch of cool rules to make sure that the selected images contain just one person, full body, at least 15 labeled keypoints, and that the person takes up most of the image.
    3. It sorts the images into sitting, side view, bend over, and standing. The category here is not important, its just to make sure there are a variaty of good quality images suitable for this project.
    4. Picks 15 images from each catagory.
    5. Draws out the pose skeletons using the keypoints from COCO.
    6. List all 4 x 15 images to `poses/eval_3.2/selection.txt` for manual selection.
    7. Manual select 8 images for each pose category.
    8. Writes images to `poses/eval_3.2/poses.json` to be ready to evaluate. The information for each image is the ground-truth keypoints, OKS area, category, and COCO ids.

`metrics_3.2.py`:
 - Reads: `poses/eval_3.2/poses.json`, `outputs/{sd1.5,sdxl}/detections.json`, and the images.
 - Writes to:
     - outputs/results/3.2_metrics.md - report with all tables
     - outputs/results/3.2_metrics/*.csv - per_image, summary, per_category, transfer
     - outputs/results/3.2_metrics/*.png - plots
     - outputs/results/3.2_metrics/clipsim_cache.json   CLIP scores
 - Images are matched to poses by file name: {MODEL_NAME}_{STEPS}steps_cfg{CFG}_{SCHEDULER}_{POSE_NAME}_seed{SEED}.png
 What it does:
    1. Matches each image to its pose and model
    2. Scores every image against its skeleton. (AP, AP50, AP75, CAP, CAP50, OKS, PCK@0.2, PCE, CLIPSIM)
    3. Computes the transfer ratio of each fine-tune against its base model for AP, AP50 and OKS. Its 95% confidence intervals come from 2,000 bootstrap resamples of whole poses. Each family's base model is set in FAMILIES at the top of the file.

`metrics_3.4.py`: cCopy of metrics_3.2.py that writes to `outputs/results/3.4_eval.md` and `3.4_eval/`. Its families are xinsir and the adapter. Everything added is marked # new (3.4) in the code:
 - Recovery, written to recovery.csv and a new section in the report.
 - The example sheets.
 - Reuses the 3.2 Controlnet Off images for the evaluation.

`calibrate_strength_3.4.py`:
 - Use 4 poses from the Sec. 3.2 candidates that were NOT selected for the 32 evaluation poses (one per category: the first unselected one in `poses/eval_3.2/selection.txt`). Their SDXL-size skeletons are in `poses/eval_3.2/candidates/sdxl_832x1216/`; `poses/eval_3.2/candidates/candidates.json` has their ground-truth keypoints. Originally thought may be a problem becasue they were not selected for Sec 3.2 due to their complexity, but the results were good.
 - Settings: SDXL base (sdXL_v10VAEFix), seed 0, with the defualt SDXL settings (30 steps, CFG 5, DPM++ 2M SDE, 832x1216; prompt and everything else from SDXL_SD15ControlNet_adapter.ipynb): strength 0.5, 1, 1.5, 2 x 4 poses = 16 images, + 1 ControlNet-off image, shown in every column. It runs the notebook's cells.
 - Writes to 
     - outputs/sdxl_3.4_calib/: the images, named {MODEL}_30steps_cfg5.0_{SCHEDULER}_{pose}-s{strength}_seed0.png
     - outputs/results/3.4_strength_calibration/contact_sheet.png: grid. rows = strengths, columns = poses
     - outputs/results/3.4_strength_calibration.md: OKS per pose and strength
 - ground-truth keypoints are from `poses/eval_3.2/candidates/candidates.json`.

### train_map/

`encode.py`: All helper functions for `prepare_adapter_data_3.4.py` and `fit_latent_map.py`. It turn photos and captions into the inputs the models need, for both SD1.5 and SDXL. Read the comments on top of the functions for more details (I explained what each function does for this script). In short, it transforms:
 - Photo -> latent
 - Caption(Prompt) -> UNet text inputs

`make_latent_map_samples.py`: make the photo and sample list the latent map L is fitted on. Writes to `data/latent_map_3.4/samples.json`. Photos satisfy:
 - a non-crowd person at least MIN_PERSON_FRAC of the photo's height, and a 2:3 crop at least MIN_CROP_W px wide.
 - not one of the photos of the 32 Sec. 3.2 evaluation poses (poses/eval_3.2/poses.json)
 - The qualifying photos are sorted by id, then shuffled and the first 200 kept, and then every 10th of those is held out.
 - assign noise t and noise seed: Samples: T_PER_PHOTO = 4 per photo, sample k with one timestep t drawn uniformly from the k-th quarter of [0, 1000), one of the photo's COCO captions or the empty prompt, and its own noise seed.

`download_images_for_latent_map.py`: download images for `fit_latent_map.py`.

`fit_latent_map.py`: Fit the latent map L (SDXL latent -> SD1.5 latent).
 - Photos listed in data/latent_map_3.4/samples.json: 180 train, 20 held out, x 4 noise levels t. So 800 samples in total, with a noise seed per sample. 
 - For every sample:
    1. the photo latent mean, in `encode.py` format. SD1.5 (4, 96, 64), SDXL (4, 192, 128).
    2. both noised to the same level t with the same noise. The SDXL latent is twice the width and height of the SD1.5, so sd1.5 noise gets the 2x2 average pooled by `noise.py` (See below), then rounded to fp16.
    3. Then SDXL latent + noise gets the 2x2 average pooled to match the SD1.5 + noise size.
    4. Fit: L(x) = W x + b per pixel, one (W, b) per t-range (5 ranges: 0-199, 200-399, 400-599, 600-799, 800-999). Ridge with lambda chosen on the "val"
photos and R^2 reported on the "test" photos. For detail, see script.
 - Writes to:
     - models/adapter_3.4/latent_map.safetensors: in the format: t<k>/W (4 x 4), t<k>/b (4), where k = t-range 0..4
     - models/adapter_3.4/latent_map.json: t-ranges, lambdas, R^2, data
     - outputs/results/3.4_latent_map.md: held-out R^2 overall and per t-range
- Application formula: latent_sd15 = W @ avgpool2x2(latent_sdxl) + b per pixel, with the (W, b) of the range containing t.

`load_model`: loads the models' components for `prepare_adapter_data_3.4.py`, `fit_latent_map.py`, and `train_adapter_3.4.py`. Helper functions. Same loading code as cell 2 of SD1.5.ipynb and SDXL.ipynb, without schedulers, freeingmodels between re-runs.

`noise`: 
 - Both models use the same training schedule (scaled_linear, beta 0.00085 -> 0.012, 1000 steps), so t means the same noise level in both.
 - x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * eps (More in the **Method** section).
 - The noise is drawn once, at SDXL's latent size, from the sample's seed. SD1.5's noise is built from it: 2 x (2x2 average pool), which has unit variance again and sits on SD1.5's latent grid.

`train_adapter_3.4.py`: Trains the sd1.5 controlnet residual to sdxl residual adapter mapping. Details are given in the **Method** Section.
 - A step is one training photo (forward + backward)
 - The weights are updated every 4 steps.
 - Per step:
    1. SDXL latent x0 of a training photo + random t and noise -> x_t
    2. apply SD1.5 OpenPose ControlNet on L(x_t) (the latent map of fit_latent_map.py), using the photo's skeleton and caption (SD1.5 CLIP-L) -> residuals idx00-08 + mid
    3. adapter -> SDXL residuals
    4. frozen SDXL UNet with them -> predicted noise
    5. loss = MSE to the true noise
 - Every 500 steps: checkpoint + sample images of 2 calibration poses (20 steps, CFG 5, seed 0; the "off" images are made once at the start for comparison).
 - Writes to:
     - models/adapter_3.4/main/adapter_last.safetensors, adapter_step<N>.safetensors
     - logs/train_adapter_3.4_main.log, ..._loss.csv, ..._val.csv
     - outputs/adapter_3.4_samples/main/step<N>.png (skeleton | off | adapter, per pose)


### `apply_adapter.py`
 - Apply the adapter to SD1.5 Controlnet results and back to SDXL residuals.
 - Map to all SDXL down and mid block: idx00 --- idx08, and mid.
 - Input: the SD1.5 residual of the same index
 - resized to the SDXL blocks.
 - The last conv zero-initialized, so a new adapter adds nothing.
 - Also applys the latent map L




## Method
This section discuss the detailed workflow and methods used for the whole project.


### 0. Preparation (Sec 3.1 in the proposal):

1. Set up environment.
    - `setup.bat`, `requirements.txt`

2. Download models. The official sdxl and sd1.5 models are from the official site, and the finetune models are from [civitai](https://civitai.com/) (Reference for each model is in the **Reference** Section).
    - `preparation/download_models.py` (SD1.5 parts and VAEs), taken from previous projects,
    - `preparation/download_controlnets.py`,  taken from previous projects

3. Download the pose detector
    - `preparation/download_pose_detector.py`, ViTPose++-H + RT-DETR


### 1. Evaluations on the Pose Controlnets (Sec 3.2 in the proposal)

1. Build the 32 evaluation poses that will be used for evaluation_3.2
    - `evaluation/pose_set_step1.py`, downloads the COCO annotations and the candidate photos into `data/coco/`. Picks 15 candidates per category and draws their skeletons into `poses/eval_3.2/candidates/`, along with contact sheets and selection.txt.
    - Manually select 8 photos out of the 15 for each category and record them in `selection.txt`
    - `evaluation/pose_set_step2.py`, writes the final 32 to `poses/sd15_512x768/` and `poses/sdxl_832x1216/`, plus `poses/eval_3.2/poses.json`.

2. Check the detector's ceiling first, how well the detector works on the COCO photos
    - `evaluation/detect_poses.py --ceiling` runs the detector on the 32 original COCO photos and writes `poses/eval_3.2/ceiling_detections.json`.
    - Result listed in `outputs/results/3.2_detector_ceiling.md`

3. Generate the images, 12 runs, one per model, with each model's own settings
    - `evaluation/run_eval_3.2.py` runs the cells of `SD1.5_ControlNet.ipynb` or `SDXL_ControlNet.ipynb`.
    - Each run makes 32 poses × seeds 0 and 1 with the ControlNet on, plus 1 ControlNet-off image. The prompts, seeds, and all settings are controled and recorded. Each model is generated using its optimal settings, see code block below.
    - Images are stored in `outputs/sd1.5/` and `outputs/sdxl/`, each image with its _pose.png.

```bat
python evaluation\run_eval_3.2.py
python evaluation\run_eval_3.2.py --family sd1.5 --model DreamShaper8_pruned --cfg 9 --steps 30 --scheduler "DPM++ SDE Karras"
python evaluation\run_eval_3.2.py --family sd1.5 --model GhostMix-V2.0-fp16-BakedVAE --cfg 6 --steps 30 --scheduler "DPM++ 2M Karras"
python evaluation\run_eval_3.2.py --family sd1.5 --model JuggernautReborn --cfg 7 --steps 35 --scheduler "DPM++ 2M Karras"
python evaluation\run_eval_3.2.py --family sd1.5 --model Realistic_Vision_V5.1_fp16-no-ema --cfg 7 --steps 25 --scheduler "DPM++ SDE Karras"
python evaluation\run_eval_3.2.py --family sd1.5 --model majicmixRealistic_v7 --cfg 5 --steps 30 --scheduler "Euler a"

python evaluation\run_eval_3.2.py --family sdxl
python evaluation\run_eval_3.2.py --family sdxl --model "(civitai)t3xl ver1" --cfg 16 --steps 30 --scheduler "DPM++ SDE"
python evaluation\run_eval_3.2.py --family sdxl --model CyberRealisticXLPlay_V10.0_FP16 --cfg 5 --steps 30 --scheduler "DPM++ 2M SDE"
python evaluation\run_eval_3.2.py --family sdxl --model DreamShaperXL1.0Alpha2_fixedVae_half_00001_ --cfg 8 --steps 40 --scheduler "DPM++ 2S"
python evaluation\run_eval_3.2.py --family sdxl --model epiCRealismXL-Pure_fix --cfg 3 --steps 30 --scheduler "DPM++ 2M SDE"
python evaluation\run_eval_3.2.py --family sdxl --model juggernautXL_ragnarok --cfg 3 --steps 30 --scheduler "DPM++ 2M SDE"
```

4. Detect poses in the generated images. Just detect, no evaluate yet.
    - call `evaluation/detect_poses.py outputs\sd1.5` and `evaluation/detect_poses.py outputs\sdxl`. 
    - dectections are outputed in `detections.json` in each folder (outputs\sd1.5 and outputs\sdxl).

5. Compute the metrics by calling `evaluation/metrics_3.2.py`.
    - Reads `poses/eval_3.2/poses.json` (written by the Build the 32 evaluation poses step above), the two `detections.json` (written by the Detect poses step above) and the images. Compares and computes AP, AP50, AP75, CAP, OKS, PCK@0.2, PCE, detection rate and CLIPSIM per model, on and off, plus the transfer ratio with bootstrap CIs.
    - The results are stored in `outputs/results/3.2_metrics.md` and `outputs/results/3.2_metrics/` (CSVs, plots, CLIP cache).

The metrics used for evaluation comes from HumanSD (Ju et al., ICCV 2023):
 - OKS: Object Keypoint Similarity. Mesaures how closely the predicted keypoints match the ground-truth keypoints.
    - **`exp(−d^2 / (2 * s^2 * k^2))`**, where s^2 is the person's area and k the per-keypoint constant.
 - AP: Average Precision. In pose estimation, it measures how accurately a model detects human poses, taking into account both precision and recall.
 - CAP: Cosine Average Precision. It is a variation of AP, introduced in HumanSD to evaluate how accurately a generated human pose matches a reference pose.
 - PCE: Person Count Error. Measures whether the model generates the correct number of people.
    - |1 − number of clearly visible people|
 - CLIPSIM: how well the image matches the prompt. Use CLIP ViT-B/16. Checks that adding the ControlNet doesn't hurt prompt-following.
    - 100 × cos(image, prompt), floored at 0.

In addition to the metrics above, mostly to check if the images are correctly generated and its quality for Sec 3.4:
 - PCK (by body part and detection rate): Percentage of Correct Keypoints. Measures the percentage of predicted keypoints that are sufficiently close to their corresponding target keypoints.
    - PCK@0.2 = a keypoint counts as correct if within 0.2 × torso length.
 - Detection Rate: Detection rate measures the percentage of generated images in which at least one person is successfully detected.
 - Transfer ratio: How well a ControlNet still works on a fine-tune compared with on its base model.
    - **`transfer = (M_ft,on − M_ft,off) / (M_base,on − M_base,off)`**, for M(Metric, ft=finetune, on/off is the controlnet) = AP, AP50 and OKS, with 2,000 bootstrap resamples of whole poses.


### 2. Fit Latent map L (Sec. 3.4 in the proposal) (Sec 3.3 was skipped)

The idea is to turn SDXL latent images into SD1.5 latent images and then apply the SD1.5 controlnet, then trasform the new result back to SDXL. This is the step for the first half: turn SDXL latent images into SD1.5 latent images.

**`L(x) = W · avgpool{2x2}(x_sdxl) + b`**. 

1. Choose the photos and samples. 200 COCO train2017 photos (180 train, 10 held out for validation on λ, 10 held out for testing), each with 4 samples (one timestep t per quarter of 0–999, a caption, a noise seed): 800 samples in total. Uses only the COCO annotations, no photos. Stored in `data/latent_map_3.4/samples.json`. Why noise is added to the samples are explained below (step 3 fit latent map L).
    - `train_map/make_latent_map_samples.py`

2. Download the photos. 200 photos from COCO train2017. stored in `data/coco/train2017/`.
    - `train_map/download_images_for_latent_map.py`

3. Fit latent map L, that maps the SDXL's noisy latent to an SD1.5 latent. L is a ridge regression (a closed-form fit, no gradient training), **one per noise range**. This means one W and one b for each range. There are 5 noise range: [0-200), [200-400), [400-600), [600-800), [800-1000). Each photo is cropped to 2:3 and encoded by both VAEs, using the latent mean. SD1.5 at 512×768 gives (4, 96, 64). SDXL at 1024×1536 gives (4, 192, 128).

Train to minimize **`Σ|| y − (W x + b) ||^2 + λ · ||W||^2`** (The actual code does equivalent, but efficient, see `train_map/fit_latent_map.py`). Validated for λ, the ridge regularisation strength. Tested for R2: **`R2 = 1 − sum of squared errors / total sum of squares`**
    - `train_map/fit_latent_map.py`
    - helpers in `train_map/load_models.py` (load_vae) and `train_map/encode.py` (load_photo, encode_image)
    - Helpers in `train_map/noise.py` (add_noise, make_noise).
    - The latent map is stored in `models/adapter_3.4/latent_map.safetensors`. 5 Ws and bs, one for each t-range.
    - The fit details are stored in `models/adapter_3.4/latent_map.json`
    - A summary report in `outputs/results/3.4_latent_map.md`: just the json file but more readable. The most important data is the R^2 results.
Noise is added in the latent-map fitting. This is because L is used at every denoising step during generation and training, so this is to simulate noisy latent at different steps of a generation. Each sample in `data\latent_map_3.4\samples.json` has a t and noise seed. `train_map/noise.py` turns them into a noisy latent in two steps. The 5 ranges come in only afterwards, at the fitting stage. For how the noise is added, go see the big block of comment in `noise.py` or the paper.


### 3. Train the Adapter (Sec. 3.4 in the proposal)
1. Prepare the training data. COCO train2017 photos with a non-crowd person who has at least 8 keypoints and is at least 40% of the photo's height, with a 2:3 crop at least 360 px wide. The Sec. 3.2 photos and candidates are left out. Of about 9,400 that qualify, a fixed shuffle gives 200 validation and 4,000 training photos.
    - First half of `preparation/prepare_adapter_data_3.4.py`

2. For each image, compute the latent, skeleton, sdxl_tokens, sdxl_pooled, and sd15_tokens.
    - Second half of `preparation/prepare_adapter_data_3.4.py`
    - Calls helper functions from `train_map/encode.py` and `train_map/load_models.py`
    - Usage of each feature is explained below.
    - Samples stored in `data/adapter_3.4/samples/`, settings recorded in `data\adapter_3.4\manifest.json`.

3. Train an adapter from the residual of the sd1.5 controlnet to sdxl residual. Trained only on SDXL base, with SDXL's own denoising loss, while the SD1.5 ControlNet, the SDXL UNet and L stayed frozen.
    - `train_map/train_adapter_3.4.py --steps 20000`
The idea for the adapter is:
    **1**. Transform the SDXL **latent** into SD1.5 latent, using the latent map L. As if this was just another regular UNet loop for SD1.5.
    **2**. Run the transformed latent plus the **sd15_tokens** plus the **skeleton** down the SD1.5 Controlnet and get the output residuals for all the 4 down blocks and 1 mid block. Drop the output for the last down block since SDXL only has 3 down blocks. (So only outputs of 3 down blocks plus the mid block). The actual residuals are labeled idx00 to idx08, as you might have seen in the paper and code, but there is no diagram here so look back at the paper to see which idx is which.
    **3**. Run the SDXL UNet down to the mid block with the original SDXL latent and the **sdxl_tokens** + **sdxl_pooled**. Apply the adapter to the SD1.5 residuals to transform them to SDXL residuals and add them to the SDXL down blocks and mid block, correspondingly.

For training: Each step uses one training photo, in shuffled order:
    **3a**. Loads its stored latent, skeleton and text.
    **3b**. Add noise to the latent x_t (`noise.py`'s add_noise). Each step uses a random t from 0–999, and the empty caption 15% of the time.
    **3c**. L turns x_t into an SD1.5 latent. The SD1.5 ControlNet reads it with the skeleton and the SD1.5 text, giving residuals idx00–08 + mid.
    **3d**. The adapter turns those into SDXL residuals, which are added into the frozen SDXL UNet. SDXL predicts the noise.
    **3e**. The loss is the MSE between the predicted and the real noise, and it is backpropagated to the adapter only.
    **3f**. Every 4 steps the weights are updated: AdamW at a learning rate of 1e-4, with 200 warm-up steps and gradients clipped at 1.0.

Outputs:
 - `models/adapter_3.4/main/`: `adapter_step00500…20000.safetensors`, `adapter_last.safetensors`. These are the actual adapter models.
 - `logs\train_adapter_3.4_main_loss.csv`. These are training loss, learning rate, and s/step
 - `logs\train_adapter_3.4_main_val.csv`. Thes are the validation loss every 500 steps
 - `outputs/adapter_3.4_samples/main/step*.png`. 40 sample sheets (skeleton | adapter off | adapter, for standing_08 and sitting_01). THe actuall images are not stored for the step generations.
 - `off_standing_08.png` and `off_sitting_01.png`: the ControlNet-off images

#### Note:
The adapter idea comes from Ctrl-Adapter (ICLR 2025, arXiv 2404.09967). The paper used a very complicated adapter, with ResNet blocks and Attention layers, and around 184 M parameters. Mine use a 3x3 conv layer sandwiched between 2 1x1 conv layers, and only 7 M parameters. The paper does not have a latent mapping. Their code feeds SDXL's own noisy latent straight into the SD1.5 ControlNet after a 2×2 average pool. There's no learned map and nothing that corrects for the two VAEs being different.
 - The main difference is L mapping and the complexity of the adapter (they used attention and dropped layers).
 - Don't understand why they made it work, but maybe the image quality went down as an exchange for the more matching pose? We don't have the same metrics so hard to compare.


### 4. Evaluate the Adapter
Evaluate the sd1.5+adapter on sdxl image generation at different strength. This step is actually two parts:

**4a**. Strength calibration: Chooses the adapter strength (`CONTROLNET_SCALE`) before the evaluation, on 4 poses that are not among the 32 evaluation poses: (standing_08, bend_over_02, sitting_01, side_view_02).
 - Setup: SDXL base with the default settings (30 steps, CFG 5, DPM++ 2M SDE, 832x1216, seed 0), adapter `models/adapter_3.4/main/adapter_last.safetensors`, strengths 0.5, 1, 1.5 and 2, plus one ControlNet-off image. So 17 images in total.
 - Call `python evaluation\calibrate_strength_3.4.py`.
 - Score: Only the OKS between the best detected person and the pose's ground-truth keypoints.
 - Code: `evaluation/calibrate_strength_3.4.py`, which runs `SDXL_SD15ControlNet_adapter.ipynb`'s cells. The notebook uses `apply_adapter.py` for L and the adapter. Uses helpers from `evaluation/run_eval_3.2.py`, `evaluation/detect_poses.py` and `evaluation/metrics_3.2.py`.
 - Outputs: images and `detections.json` in `outputs/sdxl_3.4_calib/`; `outputs/results/3.4_strength_calibration.md` (OKS table) and `outputs/results/3.4_strength_calibration/contact_sheet.png` (rows = strengths, columns = poses).

**4b**. Full evaluation at strength 1 on SDXL base and the 5 SDXL fine-tunes. Strength 1 comes from the results from 4a. Run the same 32 evaluation poses × seeds 0 and 1 (64 images per model) as evaluation_3.2, scored with the same metrics + one additional, next to SDXL's own OpenPose ControlNet (xinsir) and ControlNet off. Both of those reuse images in `outputs/sdxl/`. The adapter is trained on SDXL base only, so the fine-tunes test whether it transfers.
 - Generate images, 6 runs, one per model with optimal settings: `evaluation/run_eval_3.4.py` runs `SDXL_SD15ControlNet_adapter.ipynb`'s cells. The notebook uses `apply_adapter.py` for L and the adapter (`adapter_last.safetensors`). Images go to `outputs/sdxl_3.4/adapter_s1/`.
 - Detect poses using `evaluation/detect_poses.py outputs\sdxl_3.4\adapter_s1`, writes to `detections.json` files there.
 - Score: `evaluation/metrics_3.4.py`, a copy of `metrics_3.2.py` with the new parts marked.
     - On every model: **`recovery = (adapter − off) / (xinsir − off)`** for AP, AP50 and OKS, with 95% bootstrap CIs (new metric). 0 = no better than off, 1 = as good as xinsir.
     - On the fine-tunes: the transfer ratio, as in Sec. 1, for the adapter next to xinsir's.
     - Output results at `outputs/results/3.4_eval.md` and `outputs/results/3.4_eval/` (CSVs, plots, example sheets).

Run in the sd-txt2img/ folder for the evaluation_3.4:
```bat
python evaluation\run_eval_3.4.py
python evaluation\run_eval_3.4.py --model "(civitai)t3xl ver1" --cfg 16 --steps 30 --scheduler "DPM++ SDE"
python evaluation\run_eval_3.4.py --model CyberRealisticXLPlay_V10.0_FP16 --cfg 5 --steps 30 --scheduler "DPM++ 2M SDE"
python evaluation\run_eval_3.4.py --model DreamShaperXL1.0Alpha2_fixedVae_half_00001_ --cfg 8 --steps 40 --scheduler "DPM++ 2S"
python evaluation\run_eval_3.4.py --model epiCRealismXL-Pure_fix --cfg 3 --steps 30 --scheduler "DPM++ 2M SDE"
python evaluation\run_eval_3.4.py --model juggernautXL_ragnarok --cfg 3 --steps 30 --scheduler "DPM++ 2M SDE"


python evaluation\detect_poses.py outputs\sdxl_3.4\adapter_s1
python evaluation\metrics_3.4.py
```


## Results
Go see the `outputs/` folder yourself or check back at the paper.


## References

### Methods and papers
- **HumanSD** (evaluation protocol and metrics: AP, CAP, PCE, CLIPSIM): X. Ju, A. Zeng, C. Zhao, J. Wang, L. Zhang, Q. Xu. *HumanSD: A Native Skeleton-Guided Diffusion Model for Human Image Generation.* ICCV 2023. [arXiv:2304.04269](https://arxiv.org/abs/2304.04269), code: [IDEA-Research/HumanSD](https://github.com/IDEA-Research/HumanSD)
- **Ctrl-Adapter** (the adapter idea): H. Lin, J. Cho, A. Zala, M. Bansal. *Ctrl-Adapter: An Efficient and Versatile Framework for Adapting Diverse Controls to Any Diffusion Model.* ICLR 2025. [arXiv:2404.09967](https://arxiv.org/abs/2404.09967), code: [HL-hanlin/Ctrl-Adapter](https://github.com/HL-hanlin/Ctrl-Adapter)
- **ControlNet**: L. Zhang, A. Rao, M. Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models.* ICCV 2023. [arXiv:2302.05543](https://arxiv.org/abs/2302.05543), code: [lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet). Training cost (canny: 3M images, ~600 A100 GPU-hours): [supplementary material](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Zhang_Adding_Conditional_Control_ICCV_2023_supplemental.pdf)
- **Stable Diffusion (latent diffusion)**: R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)
- **SDXL**: D. Podell et al. *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis.* [arXiv:2307.01952](https://arxiv.org/abs/2307.01952)
- **OpenPose** (skeleton format): Z. Cao, G. Hidalgo, T. Simon, S.-E. Wei, Y. Sheikh. *OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields.* TPAMI 2019. [arXiv:1812.08008](https://arxiv.org/abs/1812.08008)
- **ViTPose / ViTPose++** (pose detector): Y. Xu, J. Zhang, Q. Zhang, D. Tao. *ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation.* NeurIPS 2022. [arXiv:2204.12484](https://arxiv.org/abs/2204.12484); *ViTPose++: Vision Transformer for Generic Body Pose Estimation.* TPAMI 2023. [arXiv:2212.04246](https://arxiv.org/abs/2212.04246)
- **RT-DETR** (person detector): Y. Zhao et al. *DETRs Beat YOLOs on Real-time Object Detection.* CVPR 2024. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069)
- **CLIP** (CLIPSIM): A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- **COCO** (photos, keypoints, captions): T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312), [cocodataset.org](https://cocodataset.org)

### Models: ControlNets, detectors, CLIP
| Local folder (`models/`) | Source |
|---|---|
| `openpose/control_v11p_sd15_openpose/` | [lllyasviel/control_v11p_sd15_openpose](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose) |
| `openpose/controlnet-openpose-sdxl-1.0-xinsir/` | [xinsir/controlnet-openpose-sdxl-1.0](https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0) |
| `pose_detector/vitpose-plus-huge/` | [usyd-community/vitpose-plus-huge](https://huggingface.co/usyd-community/vitpose-plus-huge) |
| `pose_detector/rtdetr_r50vd_coco_o365/` | [PekingU/rtdetr_r50vd_coco_o365](https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365) |
| `clip/clip-vit-base-patch16/` | [openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16) |
| `vae/sd-vae-ft-mse/` | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) |

### Models: base models
| Local folder (`models/`) | Source |
|---|---|
| `sd1.5/stable-diffusion-v1-5/` | [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| `sdxl/sdXL_v10VAEFix/` | SDXL base 1.0 with the fixed VAE; official model: [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). Exact download: [SD XL](https://civitai.com/models/101055/sd-xl) |

### Models: fine-tunes (Civitai)
| Local folder (`models/`) | Family | Source |
|---|---|---|
| `sd1.5/DreamShaper8_pruned/` | SD1.5 | [DreamShaper8_pruned](https://civitai.com/models/4384/dreamshaper) |
| `sd1.5/GhostMix-V2.0-fp16-BakedVAE/` | SD1.5 | [GhostMix-V2.0-fp16-BakedVAE](https://civitai.com/models/36520/ghostmix) |
| `sd1.5/JuggernautReborn/` | SD1.5 | [JuggernautReborn](https://civitai.com/models/46422/juggernaut) |
| `sd1.5/Realistic_Vision_V5.1_fp16-no-ema/` | SD1.5 | [Realistic_Vision_V5.1_fp16-no-ema](https://civitai.com/models/4201/realistic-vision-v60-b1?modelVersionId=130090) |
| `sd1.5/majicmixRealistic_v7/` | SD1.5 | [majicmixRealistic_v7](https://civitai.com/models/43331/majicmix-realistic?modelVersionId=176425) |
| `sdxl/(civitai)t3xl ver1/` | SDXL | [(civitai)t3xl ver1](https://civitai.com/models/110053/t3?modelVersionId=1132509) |
| `sdxl/CyberRealisticXLPlay_V10.0_FP16/` | SDXL | [CyberRealisticXLPlay_V10.0_FP16](https://civitai.com/models/312530/cyberrealistic-xl?modelVersionId=2840768) |
| `sdxl/DreamShaperXL1.0Alpha2_fixedVae_half_00001_/` | SDXL | [DreamShaperXL1.0Alpha2_fixedVae](https://civitai.com/models/112902/dreamshaper-xl?modelVersionId=126688) |
| `sdxl/epiCRealismXL-Pure_fix/` | SDXL | [epiCRealismXL-Pure_fix](https://civitai.com/models/277058/epicrealism-xl?modelVersionId=2514955) |
| `sdxl/juggernautXL_ragnarok/` | SDXL | [juggernautXL_ragnarok](https://civitai.red/models/133005/juggernaut-xl) |
