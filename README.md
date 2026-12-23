# uav-edge-bottleneck

Person detection for drone search and rescue, from the drone to the edge (Jetson Orin Nano Super): which detector finds small people, where the bottleneck sits on the board, and when the link becomes the limit. A measurement study for SBRC 2027.

This README is the study protocol. Every change made after the configurations are frozen goes to the [Decision log](#13-decision-log), with date and reason.

**Contents**
1. [Questions](#1-questions)
2. [Reference scenario](#2-reference-scenario)
3. [Where each part runs](#3-where-each-part-runs)
4. [Data](#4-data)
5. [Models](#5-models)
6. [Training](#6-training)
7. [Accuracy evaluation](#7-accuracy-evaluation)
8. [E1-J: bottleneck on the Jetson](#8-e1-j-bottleneck-on-the-jetson)
9. [E2-J: drone → edge link](#9-e2-j-drone--edge-link)
10. [Threats to validity](#10-threats-to-validity)
11. [Schedule](#11-schedule)
12. [Repository layout and tests](#12-repository-layout-and-tests)
13. [Decision log](#13-decision-log)

## 1. Questions

In drone search and rescue, missing a person costs far more than a false alarm, and time matters: the chance of a good outcome drops as the search drags on.

- **Q1. Who finds small people?** Across detector families (one-stage YOLO/CNN, DETR-line transformers and two-stage CNNs), which one finds the most people at an acceptable false-alarm rate, on the data it was trained on and on data it has never seen (cross-dataset evaluation)?
- **Q2. Where is the bottleneck at the edge?** On the Jetson Orin Nano Super, in which stage do the time and energy of one search frame (4000×3000 split into tiles) concentrate: decoding, tiling, copying, the neural network or post-processing? Does that change with the model family, the precision (FP16/INT8), the tile batch and the power mode? Inside the network, is the time in the backbone, in the neck/encoder or in the head/decoder, and does that differ between CNNs and transformers of the same size?
- **Q3. Link or compute?** With the laptop acting as the drone and the Jetson as the edge, below what throughput does the system stop keeping pace with the capture rate set by the flight geometry? How much is gained by sending fewer bytes in exchange for accuracy?

## 2. Reference scenario

The scenario follows the 2026 literature: area search with a downward-facing camera, as in HERIDAL and SARD (Venkat & Anjali, *Aerial Person Detection under Edge Constraints*, arXiv 2611.20127; Vinaykumar & Kamasani, *AegisBench*, arXiv 2611.00077).

- **Camera**: 12 MP (4000×3000), 4:3, 84° diagonal FOV (24 mm-equivalent lens, the one on small drones used by search teams).
- **Altitudes**: 30 to 120 m (the ceiling of small-drone rules: ANAC/DECEA, FAA Part 107). Venkat & Anjali flew from 9 to 117 m.
- **Speeds**: 5 and 10 m/s, with 20% overlap between frames, enough for a person cut at the edge to appear whole in the next frame.
- **Per-frame deadline**: `D = (1 − overlap) × ground footprint along the track ÷ speed`. If the system takes longer than D per frame, the queue grows and the search falls behind the drone. From this follow the required throughput `B = 8P / D` for a frame of P bytes and the size of a person in pixels.

| Altitude | Speed | GSD | Person (0.5 m) | D | Throughput for 4.5 MB | Throughput for 1.2 MB |
|---|---|---|---|---|---|---|
| 30 m | 10 m/s | 1.08 cm/px | 46 px | 2.6 s | 13.9 Mbit/s | 3.7 Mbit/s |
| 50 m | 10 m/s | 1.80 cm/px | 28 px | 4.3 s | 8.3 Mbit/s | 2.2 Mbit/s |
| 80 m | 10 m/s | 2.88 cm/px | 17 px | 6.9 s | 5.2 Mbit/s | 1.4 Mbit/s |
| 120 m | 10 m/s | 4.32 cm/px | 12 px | 10.4 s | 3.5 Mbit/s | 0.9 Mbit/s |

The required throughput falls within the range of real drone wireless links (a few to tens of Mbit/s). That is why Q3 is a networking question and not a detail.

```bash
PYTHONPATH=src python3 -m sarbench.scenario --config configs/scenario.yaml   # table of all cases
```

## 3. Where each part runs

| Machine | Role | Setup |
|---|---|---|
| Server with a dedicated GPU (RTX 5070) | prepare data, train, export ONNX/INT8, evaluate accuracy | `requirements/train.txt` |
| Jetson Orin Nano Super (8 GB, NVMe, fan) | TensorRT engines, E1-J (latency, energy), E2-J receiver | `scripts/jetson_setup.sh` |
| Laptop | the "drone" of E2-J: sender and orchestration over SSH | `scripts/laptop_setup.sh` |

Environment variables used by the configs:

| Variable | Meaning | Machines |
|---|---|---|
| `SAR_DATA` | data folder: `raw/<dataset>`, `derived/`, `tiles/`, `sets/` | all |
| `SAR_RUNS` | training runs (checkpoints, ONNX, `DONE` files) | training server |
| `SAR_CODE` | third-party checkouts (`D-FINE`) and their weights (`weights/`) | training server |

## 4. Data

### 4.1 Datasets

| Dataset | Why it is included | Resolution | Split used |
|---|---|---|---|
| **HERIDAL** | Mountain search; the reference SAR dataset | 4000×3000 | By **location**, after removing duplicates. In the Zenodo release, 66 of the 103 test images are identical to training images (Venkat & Anjali 2026) |
| **SARD** | People acting as victims (lying, sitting) | 1920×1080 | By **video sequence** (chains of near-identical frames) |
| **TinyPerson** | Extremely small people (beach and sea), with "ignore" regions | 1280×720 to 3840×2160 | Official train and test; validation carved out of train by video |
| **VisDrone2019-DET** | The most cited drone dataset; continuity with the previous study | ~1360×765 to 2000×1500 | Official (train / val / test-dev) |

SeaDronesSee (sea rescue) is an optional fifth dataset, switched off; the official test labels are not public, so the official val would become the test.

### 4.2 Files obtained

Working copy on the Jetson in `~/sar_data/raw/` (NVMe), downloaded on 2026-12-21. The raw data is not redistributed; the hashes let anyone check that the same files were used.

| Dataset | File | Source | Size | SHA-256 |
|---|---|---|---|---|
| HERIDAL | `heridal_keras_retinanet_voc.zip` | Zenodo 5662351 (CC BY 3.0); published MD5 `c2b625ae986898a870b9d8a907aefe45` checked | 8,311,735,812 B | `63ea51b29d67f9b95cc600674c6ccfa719688594404b5311a9164fb41a0448a3` |
| SARD | `SARD-fixed.zip` | Zenodo 24034563, the authors' deposit (CC BY 4.0), the same file as on IEEE DataPort (DOI 10.21227/ahxm-k331); published MD5 `e616c023adaa5551153b1a8463a585ac` checked | 4,757,853,954 B | `1952648fd40ffd3fd1ada455526250fba89ec9c38914f61b7a918d33d46a8bf6` |
| TinyPerson | `tiny_set/train.tar.gz` | TinyBenchmark Google Drive (folder `1KrH9uEC9q4RdKJz-k34Q6v5hRewU5HOw`) | 369,521,204 B | `8ae1ba954aeaabb8fac6bde88c9de21bcd8874a8a1e3f239259707b61a9c3ced` |
| TinyPerson | `tiny_set/test.tar.gz` | same | 573,919,805 B | `73af8f535146f3b4d20ab34a98c4b69c00cbc6df6bed64f5cb2bc652a6272712` |
| TinyPerson | `tiny_set/annotations/tiny_set_train.json` | same | 10,838,570 B | `4c2683bf695d6be08667c52e262ec4f1790ebeeba04cb5200424a05464a5eeea` |
| TinyPerson | `tiny_set/annotations/tiny_set_test.json` | same | 7,995,907 B | `0cfcbbcc7433ad5bdc6b856df1d109188cda48035506bda1f16b7e2261c63d57` |
| VisDrone | `VisDrone2019-DET-train.zip` | Ultralytics GitHub mirror (`ultralytics/assets`, release v0.0.0) of the official zips; no published checksum | 1,549,875,511 B | `86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84` |
| VisDrone | `VisDrone2019-DET-val.zip` | same | 81,638,851 B | `abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9` |
| VisDrone | `VisDrone2019-DET-test-dev.zip` | same | 311,251,787 B | `b28a94b06dfd9e36ce77ff8155fb82b9d2c030f198a76105933bd56c6ea6a68d` |

The same sizes and hashes are in `configs/datasets.yaml` (`archives`). `python -m sarbench.data.verify` checks them and every image listed in each `manifest.csv` (whose sha256 per image was written by `prepare`); on the Jetson, on 2026-12-21, the 9 source files and the 13,721 manifest images all matched (1.5 min).

Expected layout under `$SAR_DATA/raw/` (what `configs/datasets.yaml` declares):

```
heridal/extracted/heridal_keras_retinanet_voc/{JPEGImages,Annotations,ImageSets}
sard/extracted/SARD/*.jpg + *.xml
tinyperson/tiny_set/{train,test,annotations}
visdrone/VisDrone2019-DET-{train,val,test-dev}/{images,annotations}
```

### 4.3 What the inspection found

- **HERIDAL**:
  - 1,684 images of 4000×3000, 1,650 XML files and 3,235 boxes, all `person`;
  - 37 images (36 from MED, 1 from BRK) have no XML and are not listed in `ImageSets/Main`; they are dropped (`skip_unlabeled`);
  - 562 XML files have neither boxes nor a size: they are negative images, with the size read from the JPEG;
  - names follow `<train|test>_<LOCATION>_<n>.jpg`; the group is the location code, and the prefix (the published split) is not used;
  - CAB, BLI, GRO and MOB appear only in the published test; GOR, BLA, JAS, RAK and VRD only in train. Deduplication alone has to show whether GRO = GOR and MOB = BLA, as Venkat & Anjali report;
  - the zip's `__MACOSX/` folder is macOS debris and is left out.
- **SARD**:
  - 1,983 JPG and 1,981 XML files; `gss806.jpg` and `gss1128.jpg` have no XML and are dropped instead of counting as images without people;
  - the classes in the XML files are `stands` (1,896), `laying_down` (1,591), `Walking` (1,303), `not_defined` (1,039), `seated` (624) and `Running` (79), 6,532 boxes in total; all become `person`. The names differ from those in the paper, and the configuration uses the real ones;
  - the `Corr/` folder (synthetic fog, snow, frost and blur, no XML) is left out of training and of the main evaluation.
- **TinyPerson**:
  - train with 746 annotated images and 25,288 boxes; test with 786 images and 18,508 boxes; categories `sea_person` and `earth_person`;
  - of the 43,796 boxes, 32,120 are people and 11,676 become ignore regions (`ignore`, `uncertain`, `logo`);
  - the `no_label_images` and `pure_bg_images` folders are not in the JSON files and are left out;
  - **the official splits share videos**: deduplication found 6 groups with near duplicates in both train and test, 875 images in total. The leakage is reported, not fixed, to keep the comparison with the literature;
  - resulting split: train 624 images / 15,669 people; val 122 / 2,764; test 786 / 13,687.
- **VisDrone**: 6,471 train images, 548 val and 1,610 test-dev, each with its annotation file (the official counts).

`prepare` result (2026-12-21, seed 0):

| Dataset | Exact duplicates removed | Groups | Train (images / people) | Val | Test | Leakage |
|---|---|---|---|---|---|---|
| HERIDAL | 65 | 15 | 716 / 2,165 | 341 / 314 | 525 / 612 | none |
| SARD | 0 | 655 | 1,340 / 4,572 | 201 / 654 | 440 / 1,305 | none |
| TinyPerson | 0 | 191 | 624 / 15,669 | 122 / 2,764 | 786 / 13,687 | 6 groups, 875 images (official, reported) |
| VisDrone | 3 | 317 | 6,469 / 106,387 | 547 / 13,940 | 1,610 / 27,382 | 24 groups between train and val, 325 images (official, reported) |

- **HERIDAL: deduplication confirmed the literature without being given the list**: 65 images of the published test are exact copies of training images (Venkat & Anjali count 66), and the copies on their own merged GRO with GOR and MOB with BLA. 15 locations and 3,091 people remain, the same total they report.
  - split by location: train BRS, CAB, CAP, GOR+GRO, MED, RAK, ZRI; val BRK, JAS; test BLA+MOB, BLI, BRA, SB, TRS, VRD;
  - ZRI alone has about 1,300 people and landed in train; that is why the test has 612 people in 525 images, 201 of them without people. The HERIDAL confidence interval will be wide, and the per-location bootstrap will show it;
  - 4 images are 4000×2250, and the XML size differs from the JPEG; the JPEG size is used.
- **SARD**: the near-duplicate chains form 655 groups; no chain crosses splits.
- **VisDrone**: 3 pairs of exact copies removed; 3 pairs of clips merged through near duplicates.

### 4.4 Harmonization

`python -m sarbench.data.prepare --dataset <dataset>` produces, for each dataset, `$SAR_DATA/derived/<dataset>/{train,val,test}.json` (COCO), `manifest.csv` (sha256 of each image, split, group) and `report.json` (counts, duplicates, near-identical pairs, merged groups, leakage).

- One class: `person` (id 1). Ignore regions and uncertain boxes get `iscrowd 1` and are never scored: neither a hit nor a false alarm.
- **VisDrone**: it has no `person` class; its two human classes, pedestrian (1, standing or walking) and people (2, other poses), both become `person` (109,187 + 38,560 = 147,747 boxes). A pedestrian or people box with score 0 would become an ignore region, but the data has none. The ignored regions (0) become ignore regions; the other classes (3–11) are dropped. The official VisDrone benchmark scores pedestrian and people as separate classes, so our VisDrone numbers are not directly comparable with its tables.
- **TinyPerson**: `sea_person` and `earth_person` become `person`; `ignore`, `uncertain`, `logo` and `iscrowd` become ignore regions.
- **HERIDAL / SARD**: every class listed in `person_names` becomes `person`. Unknown names are counted in the report, never silently dropped.
- Images with a rotated EXIF orientation stop the script: the boxes refer to the stored pixel grid.
- Degenerate boxes (side < 1 px) are removed and counted.

### 4.5 Duplicates and splits

- **Exact duplicates** (sha256) are removed; the first copy is kept.
- **Near duplicates** (64-bit dHash) are put in the same group. This joins frames of the same flight or video and uncovers location codes that are aliases of each other, without copying another paper's list.
- No group appears in two splits. The fractions are of **people**, not images, because one location can hold a large share of them (in Venkat & Anjali's deduplicated HERIDAL, one location has 1,312 of the 3,091 test people). The split draws 4,000 permutations from seed 0 and keeps the one closest to the target.

| Dataset | Policy | Group |
|---|---|---|
| VisDrone | official; leakage between splits is reported, not fixed | clip (first part of the name) |
| TinyPerson | official; val = 15% of the training people, by group | video (`V0005`) + near-duplicate chains |
| HERIDAL | 70/10/20 of people by group; published split discarded | location + near-duplicate chains |
| SARD | 70/10/20 of people by group | near-duplicate chains (dHash ≤ 10, window 50) |

### 4.6 Training tiles and formats

- 640 px tiles with 128 px overlap, at **native resolution**, on the same grid as inference. A 4000×3000 frame gives 48 tiles.
- A person with ≥ 50% of the box inside the tile becomes a label. A person cut below that, or an ignore region, is painted grey (114), so it is neither a positive nor a hard negative.
- Background tiles are added at 0.5 per positive tile (seed 0): empty terrain dominates a search.
- VisDrone positive tiles are capped at 6,000, so that it does not dominate the union.
- Per-framework views, with symbolic links and no pixel copies: YOLO, COCO (torchvision), the RF-DETR layout and the D-FINE/DEIM JSON with class 0.

```bash
export SAR_DATA=/data/sar PYTHONPATH=src
python -m sarbench.data.prepare --dataset visdrone tinyperson heridal sard
# read each report.json: duplicates, merged groups, unknown names, leakage
for dataset in visdrone tinyperson heridal sard; do python -m sarbench.data.tiles --dataset $dataset --split train val; done
python -m sarbench.data.formats --set union visdrone tinyperson heridal sard
```

## 5. Models

All start from weights pre-trained on COCO only and are fine-tuned for `person` with 640 px tiles at native resolution. All are exported to ONNX, compiled by TensorRT on the Jetson and scored by the **same** evaluator. Configuration in `configs/models.yaml`.

| Tier | Model | Family | Framework | Backbone pre-training | Weights | License | ONNX output (`layout`) |
|---|---|---|---|---|---|---|---|
| A | YOLO11s | one-stage CNN | Ultralytics | none beyond COCO | yolo11s.pt | AGPL-3.0 | `yolo_raw` + NMS |
| A | YOLO26s | NMS-free one-stage CNN | Ultralytics | none beyond COCO | yolo26s.pt | AGPL-3.0 | `yolo_auto` (one-to-one head with `nms=False`) |
| A | YOLO11l | one-stage CNN | Ultralytics | none beyond COCO | yolo11l.pt | AGPL-3.0 | `yolo_raw` + NMS |
| A | RT-DETR-L | transformer | Ultralytics | ImageNet (HGNetv2) | rtdetr-l.pt | AGPL-3.0 | `detr_norm` |
| A | D-FINE-S | transformer | D-FINE repository | ImageNet (HGNetv2) | dfine_s_coco.pth (no Objects365) | Apache-2.0 | `detr_post` |
| A | RF-DETR-S | transformer + DINOv2 | pip `rfdetr` | DINOv2 (self-supervised, web scale) | RFDETRSmall (COCO) | Apache-2.0 | `detr_norm` |
| A | Faster R-CNN R50-FPN v2 | two-stage CNN (reference) | torchvision | ImageNet (ResNet-50) | COCO (DEFAULT) | BSD-3 | `tv_post` (NMS in the graph) |
| B | YOLOv8s | one-stage CNN | Ultralytics | none beyond COCO | yolov8s.pt | AGPL-3.0 | `yolo_raw` + NMS |
| B | YOLO12s | CNN with attention | Ultralytics | none beyond COCO | yolo12s.pt | AGPL-3.0 | `yolo_raw` + NMS |

- **Open-source licenses only (OSI-approved)**: the study is about deploying a detector on a search-and-rescue drone's edge computer, which civil-defence agencies, fire brigades or drone integrators would run in operation. A model enters only if its code and its COCO weights are under a license approved by the Open Source Initiative, which allows that use: AGPL-3.0 (Ultralytics), Apache-2.0 (D-FINE, RF-DETR-S) and BSD-3 (torchvision). DEIMv2-S was left out by this rule: the DEIMv2 License allows research but not commercial use. The rule was fixed before any training result (decision log, 2026-12-23).
- **No Objects365**: weights trained on it follow that dataset's terms, and different pre-training would confound the comparison between families.
- **Detector pre-training is COCO for every model.** Backbone pre-training is not the same, and it cannot be made the same without retraining backbones; it is therefore a declared factor, listed per model, not a hidden one. The foundation-model backbone (DINOv2) is represented by RF-DETR-S in comparison C6.
- **Sizes are measured, not quoted**: the export counts the ONNX parameters of every model with the same code (`model.size.json`), and the size classes of section 5.1 come from those counts.
- **Recipes**: each architecture uses its own framework's recipe, because a recipe tuned for one is not fair to another (AegisBench). What is the same for all: data, tiles, input size, seeds and evaluation. Comparison C2 removes the recipe question for one pair (section 5.1).
  - Ultralytics YOLO: 80 epochs, batch 16, mosaic off for the last 10, no early stopping.
  - RT-DETR-L: AdamW, lr 1e-4, batch 8, 72 epochs.
  - D-FINE-S: 72 epochs, batch 8; the generated configuration includes the repository's and only changes data, classes (1, id 0) and epochs, with every epoch milestone of the COCO recipe scaled to the new length; fine-tuning uses `-t`.
  - RF-DETR-S: 50 epochs, batch 8 with accumulation 2, lr 1e-4.
  - Faster R-CNN: SGD, lr 0.02 × batch/16, 24 epochs, decay at 2/3 and 8/9, `min_size = max_size = 640` (the torchvision default would upscale the tiles to 800).

### 5.1 Fair comparison design

The study compares CNNs and transformers on where their time goes at the edge and on how many people they find. A reviewer can attack such a comparison on six fronts: size, recipe, training length, post-processing, backbone pre-training and measurement noise. Each one is closed by a rule fixed before any result exists (`configs/comparisons.yaml`).

**Size classes from measured parameters.** A class is the parameter count of its reference CNN ± 30%: class S around YOLO11s, class L around YOLO11l. A model belongs to the class it falls in after export; a model in no class (or in another class than its declared partner) gets no matched claim and appears only on the latency × recall Pareto plot. Published parameter counts are never used.

**Declared comparisons.** Each comparison changes one factor; everything else is held equal.

| Id | A | B | Factor isolated | Size match required |
|---|---|---|---|---|
| C1 | YOLO11s | D-FINE-S | CNN vs DETR, both with ImageNet-scale or no extra backbone pre-training | yes |
| C2 | YOLO11l | RT-DETR-L | CNN vs DETR **inside one framework**: same trainer, augmentation pipeline and export path | yes |
| C3 | YOLO11s | YOLO26s | NMS vs NMS-free head in the same family (isolates the post-processing stage) | yes |
| C5 | YOLO11s | YOLO11l | scale: how the bottleneck moves as compute grows | no |
| C6 | matched CNN of its class | RF-DETR-S | DINOv2 real-time DETR against the CNN of the class it falls in | yes |

YOLO11l is in the study for C2: Ultralytics trains both YOLO11l and RT-DETR-L, so that pair has no framework or augmentation difference, and the two are the closest pair in size that has public COCO weights in one framework. The backbone pre-training still differs inside C2 (none vs ImageNet); C1 and C4 bound that effect from both sides.

**What is identical for every model**

| Element | Rule |
|---|---|
| Data | same union set, same 640/128 tiles, same splits, same background ratio |
| Detector pre-training | COCO only; no Objects365 |
| Input | 640 × 640 (RF-DETR: 672 only if 640 is rejected; the padding is counted as cost) |
| Hyperparameters | no search for any model; each framework's published recipe; when memory forces a smaller batch, the learning rate is scaled linearly |
| Training length | the recipe's epochs, then the convergence rule below |
| Seeds | 0, 1, 2 for every tier-A model |
| Evaluation | the same evaluator, the same matching rules, thresholds frozen on the training set's validation |
| Engine | the same TensorRT 11.4, `trtexec` flags, optimization level 3, optimization profile (batch 1–8), FP16 or explicit INT8 with the same 512 calibration tiles |
| Pipeline | the same decode, tiling, preprocessing, copy and cross-tile merge code; only the per-tile decoding of the network output differs by `layout` |
| Latency threshold | each model is timed at its own operating threshold (max-F1 on validation), not at 0.001 (see section 8.3) |
| Board state | locked clocks, the same start temperature, randomized order, 3 repeats |

**Convergence rule (the "undertrained transformer" objection).** DETR-type detectors are known to converge slowly, so a short schedule could favor CNNs. After every run, `python -m sarbench.train.convergence --tier A` reads the framework's own validation curve (Ultralytics `results.csv`, the DETR `log.txt`, torchvision `log.json`). If the best validation AP50 of the last 10% of epochs beats the best before it by more than 0.5 point, the model has not converged: its schedule is extended by 25% for all seeds, once, and the extension goes to the decision log. The curves of every run are published.

**Post-processing is reported, never hidden.** YOLO needs NMS per tile; DETRs do not. The per-tile NMS is timed as its own stage, every model goes through the same cross-tile merge, and the network-only latency (`trtexec`) is reported next to the end-to-end latency. C3 shows the cost of NMS inside one family.

**Claims need agreement across seeds and repeats.**
- Accuracy: `python -m sarbench.eval.compare` gives, for each operating point, the paired per-group bootstrap of the recall difference and of the false-alarm difference. "B finds more people" is claimed only if the recall CI excludes zero on seed 0 while B does not raise false alarms significantly, **and** the order holds on all three seeds.
- Latency: `python -m sarbench.edge.claims` claims "A is faster" only if every repeat median of A is below every repeat median of B and the gap is at least 5%. Everything else is reported as "no claim".

### 5.2 Smoke phase (before tier A)

Each model goes through 1 epoch → ONNX → FP16 engine on the Jetson → parity. A model that does not pass by 2026-12-24 leaves the study, with a log entry.

1. **YOLO26s** with `export_nms: false`: is the output (1, K, 6)? The paper must state which head was used.
2. **Does RF-DETR-S accept `resolution=640`?** The default is 512; if 640 is rejected, 672 is used (640 tiles are padded to 672, not resized). Check the person index in the exported logits.
3. **D-FINE**: pin the repository commit; check the `images`/`orig_target_sizes` inputs and the `labels`/`boxes`/`scores` outputs. The repository's `tools/deployment/export_onnx.py` traces with batch 32 and calls `torch.onnx.export` without `dynamo=False`; with recent torch (the default exporter is now dynamo) it needs `dynamo=False`. The local patches are in `patches/` (`dynamo=False`, and a batch-2 trace input to save memory; the batch axis stays dynamic), and the preflight checks that they are applied.
4. **Parity**: the ONNX AP50 in our pipeline is within 1 point of the framework's validation AP50, and the FP16 engine within 1 point of the ONNX. The RF-DETR paper reports naive FP16 of D-FINE dropping AP to 0.5 until the export was fixed.
5. **Faster R-CNN**: data-dependent output shapes do not run in our TensorRT runner. On the Jetson it runs with ONNX Runtime CUDA if a wheel exists for this JetPack; otherwise it stays as an accuracy reference only.
6. **Size classes**: the parameter counts of the smoke exports (`model.size.json`) are checked against the declared pairs of section 5.1. A pair that falls apart is recorded in the decision log before tier A, never after the results.
7. **Layer groups**: one layer profile per engine (section 8.3) must leave less than 5% of GPU time "unassigned"; otherwise the patterns in `models.yaml` (`layer_groups`) are fixed, before tier A.

### 5.3 Export and INT8

- ONNX opset 17, dynamic batch from 1 to 8 where the framework allows it.
- **TensorRT 11 is strongly typed**: `trtexec` no longer has `--fp16` or `--int8`; every layer runs in the precision written in the ONNX. Precision is therefore set at export, the same way for every model:
  - **FP16**: NVIDIA ModelOpt AutoCast converts the FP32 ONNX to FP16 with FP32 inputs and outputs (`export/to_fp16.py`). Layers AutoCast keeps in FP32 for range reasons stay in FP32, and their share of GPU time is reported (section 8.3).
  - **Explicit INT8** (Q/DQ nodes via ModelOpt): calibration with 512 **training** tiles of the same set (seed 0), preprocessed as in the pipeline; non-quantized layers in FP16 (`--high-precision fp16`). The INT8 accuracy loss is measured on the Jetson itself (expected to be larger for DETRs than for CNNs).
  - `trt_build` reads the precision back from the ONNX (initializer types, Q/DQ count) and refuses to build an engine whose label does not match it.
- **Preprocessing folded into the engine** (`export/fold_preprocess.py`): the engine takes the uint8 tiles as they come out of the decoder (`[batch, 640, 640, 3]`), and the conversion to float, HWC→CHW and normalization (`/255`, or ImageNet mean/std for D-FINE, DEIMv2 and RF-DETR) run on the GPU as the first layers of the network, under `/sar_preprocess/`. Same model, same numbers: on the smoke engine the folded and unfolded outputs are bit-identical for both normalizations. This is the deployed configuration; the CPU-preprocessing engines stay as an ablation (section 8.3).
- Order: FP32 export → FP16 (AutoCast) or INT8 (ModelOpt, calibrated on the unfolded graph) → fold → engine.

```bash
R=runs/union/yolo11s/s0
python -m sarbench.export.export_onnx --model yolo11s --ckpt $R/train/weights/best.pt --out $R/model.onnx
python -m sarbench.export.to_fp16 --onnx $R/model.onnx --out $R/model_fp16.onnx          # done by train.run too
python -m sarbench.export.quantize --model yolo11s --onnx $R/model.onnx \
    --tiles $SAR_DATA/sets/t640/union/coco/train.json --n 512 --out $R/model_int8_qdq.onnx
python -m sarbench.export.fold_preprocess --model yolo11s --onnx $R/model_fp16.onnx --out $R/model_fp16_u8.onnx   # done by train.run too
python -m sarbench.export.fold_preprocess --model yolo11s --onnx $R/model_int8_qdq.onnx --out $R/model_int8_u8.onnx
```

## 6. Training

### 6.1 What training needs

The Jetson is not suited to training (tens of times slower than a desktop GPU, 8 GB shared with the CPU). Training runs on the **lab's dedicated GPU (RTX 5070)**, unattended: the queue resumes where it stopped and marks each finished run with a `DONE` file.

| Item | Required |
|---|---|
| GPU | 12 GB (RTX 5070; smaller batches for the DETRs) |
| Time | ~250 GPU-h (tiers A, X, B and X2) |
| Disk | ~80 GB: raw datasets 30 GB, tiles and views 6 GB, environment 10 GB, runs ~25 GB (only the best checkpoint of each run is kept); the preflight asks for 120 GB free, and under WSL it also checks the Windows drive that holds the WSL disk |
| Software | NVIDIA driver for Blackwell; PyTorch ≥ 2.7 built for CUDA ≥ 12.8 (the RTX 5070 is `sm_120`, which older builds do not include); venv with `requirements/train.txt`; versions frozen in `requirements/train.lock` before tier A |

Setup of the training server, in order (nothing is trained until the preflight says OK):

```bash
git clone git@github.com:marcioantfilho/uav-edge-bottleneck.git && cd uav-edge-bottleneck
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/train.txt
export SAR_DATA=/data/sar SAR_RUNS=/data/sar_runs SAR_CODE=/data/sar_code PYTHONPATH=src
git clone https://github.com/Peterande/D-FINE $SAR_CODE/D-FINE          # pin the commit in the decision log
git -C $SAR_CODE/D-FINE apply $PWD/patches/dfine_export_onnx.patch     # ONNX export: dynamo=False, trace with batch 2
pip install -r $SAR_CODE/D-FINE/requirements.txt -c <(pip freeze | grep -E '^torch(vision)?==')   # keep the cu128 torch
# COCO weights: $SAR_CODE/weights/dfine_s_coco.pth (link in the D-FINE README)
rsync -a --info=progress2 pedal@<jetson>:sar_data/raw pedal@<jetson>:sar_data/derived $SAR_DATA/   # ~30 GB, same files and splits
python -m sarbench.data.verify                    # 9 source files + 13,721 images, by sha256
python -m sarbench.train.preflight                # git, variables, disk, packages, GPU arch + 60 s fp16 burn-in, repos, weights, data
pip freeze > requirements/train.lock              # then commit it
```

Copying `derived/` from the Jetson keeps the splits byte-identical to the ones reported in section 4.3, instead of re-running `prepare`. The preflight writes `results/env/train_preflight.json`.

Under WSL2, `%USERPROFILE%\.wslconfig` must hold `[general] instanceIdleTimeout=-1` and `[wsl2] vmIdleTimeout=-1`: otherwise WSL shuts the distribution down when the last `wsl.exe` exits (for example when an SSH session closes) and the queue dies with it. The queue then runs inside tmux:

```bash
tmux new -d -s sar 'python -m sarbench.train.run --tier A X B X2 2>&1 | tee -a $SAR_RUNS/logs/queue.log'
tmux attach -t sar     # watch; detach with Ctrl-b d
```

### 6.2 Budget (measured on the RTX 5070)

Hours per run on the union set (23,379 training tiles of 640 px, 5,540 validation tiles), measured on 2026-12-23 with each framework's own trainer: steady-state seconds per iteration (median after the first 30) × iterations per epoch, plus the validation pass, × epochs, plus ~5 min of start-up and export.

| Model | s/iteration (batch) | min/epoch | Epochs | h/run |
|---|---|---|---|---|
| YOLOv8s | 0.063 (16) | 1.8 | 80 | 2.5 |
| YOLO11s | 0.065 (16) | 1.9 | 80 | 2.6 |
| YOLO26s | 0.079 (16) | 2.3 | 80 | 3.1 |
| YOLO12s | 0.098 (16) | 2.8 | 80 | 3.8 |
| YOLO11l | 0.162 (16) | 4.5 | 80 | 6.1 |
| Faster R-CNN | 0.273 (8) | 15.9 | 24 | 6.5 |
| RF-DETR-S | (one-epoch smoke) | 10.5 | 50 | 9 |
| RT-DETR-L | 0.170 (8) | 8.9 | 72 | 10.8 |
| D-FINE-S | 0.23 (8) | 12 | 72 | 14.5 |

D-FINE-S waits 0.012 s per iteration for data (5%), so it is GPU-bound; more data workers would not shorten it. Single datasets cost their share of the union's training tiles (VisDrone 0.39; TinyPerson 0.17; HERIDAL 0.15; SARD 0.30), so one "cross-dataset row" costs ≈ 1 union run.

| Order | Tier | Content | Runs | GPU-h |
|---|---|---|---|---|
| 1 | A, seed 0 | 7 models × union × seed 0: everything the Jetson needs (engines, E1-J, E2-J) | 7 | ~53 |
| 2 | A, seeds 1–2 | the same 7 models × seeds 1, 2 | 14 | ~105 |
| 3 | X | YOLO11s, D-FINE-S, RF-DETR-S, Faster R-CNN × each dataset alone × seed 0 | 16 | ~33 |
| 4 | B | YOLOv8s, YOLO12s × union × seed 0 (legacy and attention-CNN references) | 2 | ~6 |
| 5 | X2 | YOLO11s, D-FINE-S, RF-DETR-S × each dataset × seeds 1, 2 | 24 | ~53 |
| — | S | YOLO11s, D-FINE-S, RF-DETR-S × union × seeds 3, 4 (only under the seed rule) | 6 | ~52 |
| | **Total without S** | | **63** | **~250 (10.4 days)** |

Convergence extensions (section 5.1) are not in this budget; each one costs 25% of the model's tier-A time (3.6 h per D-FINE-S run, for example).

The queue runs in the order of the table; a tier starts only when the previous one finishes or is skipped. Seed 0 of every tier-A model comes first so that the Jetson work (engines, accuracy on the board, E1-J, E2-J) starts after ~53 h instead of waiting for all seeds.

```bash
python -m sarbench.train.run --config configs/train.yaml --list                           # queue and pending hours
python -m sarbench.train.run --config configs/train.yaml --only union/yolo11s/s0 --smoke  # smoke run
python -m sarbench.train.run --config configs/train.yaml --tier A                         # everything left in tier A
```

### 6.3 Cross-dataset evaluation: feasibility

The full version (each of the 8 tier-A models trained on each dataset alone, with 3 seeds) adds up to 96 runs, ~150 GPU-h beyond tier A, and does not fit on a single GPU before January. The adopted design keeps its most informative parts:

1. **The full matrix (train on A, test on B) for one model per family**, with 16 runs (~23 GPU-h): YOLO11s (CNN), D-FINE-S (its size-matched DETR, C1), RF-DETR-S (foundation backbone) and Faster R-CNN (two-stage). It answers whether the family matters for generalization.
2. **The union row for every model**, already in tier A. Comparing "trained on everything" with "trained only on dataset X" shows how much data diversity helps.
3. **The operating point always comes from the validation set of the training dataset.** On a new dataset, the threshold chosen at home misses the false-alarm rate (Venkat & Anjali measured 1.7 to 3.4 times the target). This is measured, because it is what happens in a real rescue.

"Leave one dataset out" (train on 3, test on the 4th) costs the same as tier X and remains an extension.

### 6.4 Seeds

The seed only changes accuracy; latency depends on the graph, not on the weights. Ten seeds for everything would cost more than 400 GPU-h. The rule, declared before training:

1. **3 seeds for every model on the union set.** Report mean ± standard deviation across seeds and the per-group bootstrap CI of each seed.
2. **A comparison between two models is claimed only if the order holds across the 3 seeds** and the paired bootstrap CI of the difference excludes zero on seed 0.
3. **If, among YOLO11s, D-FINE-S and RF-DETR-S, the recall difference at the max-F1 point is below 2 seed standard deviations**, seeds 3 and 4 are run (tier S), time permitting. After that, no seeds are added to "reach" a result.

### 6.5 Cuts, if time runs short (in this order)

1. Tier S.
2. Tier X2 (the cross-dataset evaluation keeps one seed, and the paper says so).
3. Tier B.
4. Faster R-CNN leaves E1-J (it stays as an accuracy reference only).
5. Comparison C6 (RF-DETR-S keeps its tier-A runs but leaves E1-J).

Never cut: tier A with 3 seeds for the models of C1–C3 and C5, tier X, E1-J and E2-J.

## 7. Accuracy evaluation

- **One evaluator for all** (`src/sarbench/eval/`), class-agnostic, with greedy matching by score. No framework is scored by its own metric.
- **Matching rules**:
  - IoU ≥ 0.5 (main);
  - IoU ≥ 0.25 (TinyPerson: finding matters more than localizing);
  - **point in box**: the detection center falls inside the person box enlarged by 1.5 px; duplicates do not count as false alarms (Venkat & Anjali).
- **Operating points frozen on the validation set of the training dataset**, applied to the test without adjustment: the max-F1 threshold, and thresholds for 0.5 and 1.0 false alarms per frame (reporting the rate actually reached on the test). A system in the field picks its threshold before the mission. Validation predictions come from the same full-frame pipeline as the test (`derived/<dataset>/val.json`), not from the tile validation used during training.
  - **A model trained on the union gets one threshold from the four validation sets, each weighing the same** (macro rule): max-F1 is the threshold that maximises the mean of the four per-dataset F1 scores, and the false-alarm points take the lowest threshold whose mean false alarms per frame over the four sets stays within the target. Pooling the four sets instead would hand the choice to VisDrone, which has 79% of the validation people (HERIDAL has 1.8%), and would average false alarms over frames of 2 to 12 MP. With one validation set (tier X) the rule is the plain one.
  - **Sensitivity**: the union models are also scored with a threshold from each test dataset's own validation set, which is what a team that knew the scene in advance could do. It is reported as a secondary result.
- **Every test dataset is scored on its own**; there is no pooled test set. A pooled recall would be VisDrone's (63% of the test people) and would hide HERIDAL (1.4%). The summary across datasets is the plain mean of the four per-dataset values, always next to the per-dataset table.
- **Readouts**: AP (101 points); recall, precision and false alarms per frame at each operating point; recall by size (√area): tiny1 2–8 px, tiny2 8–12, tiny3 12–20, small 20–32, medium 32–96, large > 96.
- **Uncertainty**: bootstrap by group (location or video, not frame), 2,000 resamples, 95% CI; model comparisons with a paired bootstrap on the same images; seed variation reported separately.
- **Input strategies** evaluated offline: 640/128 tiles (main), 640/64 tiles and the whole frame resized to 640 (the "resize and hope" baseline).

```bash
python -m sarbench.infer.predict --models configs/models.yaml --model yolo11s --onnx runs/union/yolo11s/s0/model.onnx \
    --gt $SAR_DATA/derived/heridal/test.json --images-root $SAR_DATA/raw/heridal/extracted/heridal_keras_retinanet_voc \
    --strategy tile:640:128 --out preds/yolo11s_s0_heridal_test.json
python -m sarbench.eval.evaluate --gt $SAR_DATA/derived/heridal/test.json --pred preds/yolo11s_s0_heridal_test.json \
    --val-gt $SAR_DATA/derived/{visdrone,tinyperson,heridal,sard}/val.json \
    --val-pred preds/yolo11s_s0_{visdrone,tinyperson,heridal,sard}_val.json --out metrics.json   # union model: the four val sets
# paired comparison of a declared pair (section 5.1): one test file per seed (seed 0 first); per seed, one val file per --val-gt
python -m sarbench.eval.compare --gt $SAR_DATA/derived/heridal/test.json --val-gt $SAR_DATA/derived/{visdrone,tinyperson,heridal,sard}/val.json \
    --name-a yolo11s --pred-a preds/yolo11s_s{0,1,2}_heridal_test.json --val-pred-a preds/yolo11s_s{0,1,2}_{visdrone,tinyperson,heridal,sard}_val.json \
    --name-b dfine_s --pred-b preds/dfine_s_s{0,1,2}_heridal_test.json --val-pred-b preds/dfine_s_s{0,1,2}_{visdrone,tinyperson,heridal,sard}_val.json \
    --out comparisons/C1_heridal.json
```

## 8. E1-J: bottleneck on the Jetson

### 8.1 The board

Jetson Orin Nano Super Developer Kit, 8 GB, NVMe, fan. State checked on 2026-12-21:

| Item | Value |
|---|---|
| L4T / JetPack | R39.2.2 / 7.2.x, kernel 6.8.12-tegra |
| CUDA / TensorRT | 13.2 / **11.4.1** |
| Python | 3.12.3, OpenCV 4.8.0, numpy 1.26.4 |
| Power modes | 0 = 15W, 1 = 25W, 2 = MAXN_SUPER (the board was in 25W on 2026-12-21; `jetson_setup.sh` sets MAXN_SUPER) |
| Fan | default `nvfancontrol` profile "quiet" (PWM 80/255): the idle board stayed at 51–52 °C, above the 50 °C start rule. With `jetson_clocks --fan` (PWM 255) it reaches 43 °C in under 2 min; every measurement runs with the fan at full speed |
| Network | Wi-Fi `wlP1p1s0`; wired `enP8p1s0` |
| Tools | trtexec, tegrastats, iperf3, tc, ethtool present; user `pedal` with passwordless sudo |
| Kernel traffic control | **no `sch_netem`, no `cls_matchall`** (not built in L4T 6.8.12-tegra); HTB, TBF, u32 and ingress built in; `ifb` and `act_mirred` as modules |
| Network | Wi-Fi to the lab router (DHCP); the Ethernet port had no cable; root had no authorized key; `arp_ignore = 0`; IPv6 has no route, so `/etc/gai.conf` prefers IPv4 (otherwise pip and git hang) |
| TensorRT 11 `trtexec` | strongly typed: `--fp16`, `--int8` removed; `--useSpinWait`, `--noDataTransfers`, `--useCudaGraph`, `--separateProfileRun` are ignored no-ops, so they are not passed |
| Python packages | `pip` would pull numpy 2, which breaks the JetPack OpenCV build: `requirements/jetson.txt` pins `numpy<2` |

- **No DLA** on the Orin Nano: all inference runs on the Ampere GPU (1024 CUDA cores, 32 tensor cores), in FP16 or INT8.
- **8 GB shared** between CPU and GPU: with transformers and 4000×3000 frames, memory may become the limit before compute. Peak RAM is recorded.
- **Energy** via `tegrastats` (VDD_IN, VDD_CPU_GPU_CV, VDD_SOC). Energy per frame uses VDD_IN, what the drone battery would pay.
- **Do not upgrade JetPack mid-study**: engines built with one TensorRT version do not load in another.
- **TensorRT 11 checked on 2026-12-21** with a synthetic FP16 network: build, `trtexec` profile, layer profile, runner (`edge/trt_runner.py`) and a dry `bench` run on real HERIDAL frames all work. Engines from each family's COCO weights are still built in the smoke phase.

### 8.2 Setup

```bash
sudo git clone https://github.com/marcioantfilho/uav-edge-bottleneck.git /opt/sar-edge-jetson   # or rsync it with its .git
sudo chown -R pedal: /opt/sar-edge-jetson && cd /opt/sar-edge-jetson
sudo bash scripts/jetson_setup.sh                       # environment record, venv with system packages, cuda-python, MAXN_SUPER + jetson_clocks
sudo bash scripts/jetson_link_setup.sh /tmp/laptop.pub  # E2-J: static 192.168.250.2 on the cable, ARP fix, laptop key for root
sudo bash scripts/link_shaper.sh check                  # ifb / act_mirred / ingress / u32 / htb for E2-J
```

The link campaign expects the repository at `/opt/sar-edge-jetson` (`configs/link.yaml`) and checks that both sides are on the same commit. The `venv` uses `--system-site-packages` (TensorRT, OpenCV and numpy come from JetPack). torch/torchvision (GPU decoding ablation) and onnxruntime-gpu (Faster R-CNN) are optional, because their wheels depend on the exact JetPack version.

### 8.3 Measurement

The bottleneck is located at two levels, with the same engines:

1. **Pipeline stage** (`sarbench.edge.bench`): decoding, preprocessing, H2D copy, network, D2H copy and post-processing of a whole 4000×3000 frame.
2. **Inside the network** (`sarbench.edge.layer_profile`): the TensorRT per-layer profile, grouped into backbone, neck/encoder, head/decoder, format conversions (`reformat`) and, in INT8 engines, the quantization of the input image (`input_quantize`), plus the share of GPU time spent in layers left in FP32. For Ultralytics models the groups come from the model's own YAML at export (`model.groups.json`); for the others from the patterns in `models.yaml`. This is where CNNs and transformers are expected to differ most: attention and deformable-attention layers, FP32 fallbacks in FP16/INT8 engines, and conversions between them.

**Campaigns** (`configs/edge.yaml`, 270 runs):

| Campaign | Engines | Varies | Repeats |
|---|---|---|---|
| main | the 6 TensorRT models of tier A (Faster R-CNN is an accuracy reference) × FP16/INT8, preprocessing folded | frame set (HERIDAL 4000×3000, VisDrone), batch 1 and 8, power mode (MAXN_SUPER, 15W) | 3 in MAXN_SUPER, 1 in 15W |
| batch_scaling | FP16 | batch 1, 2, 4, 8 (HERIDAL, MAXN_SUPER) | 1 |
| score_floor | FP16 | score threshold 0.001 instead of the operating threshold | 1 |
| ablation | FP16 | 640/64 tiles, whole frame resized to 640, GPU JPEG decoding | 1 |
| cpu_preprocess | FP16, preprocessing on the CPU | the same network fed with float tiles normalized by numpy (HERIDAL, batch 1 and 8) | 1 |

**What the smoke run already shows** (synthetic 3-layer FP16 network, so the network itself is almost free; one 4000×3000 HERIDAL frame = 48 tiles of 640 with 128 overlap, batch 8, MAXN_SUPER, medians in ms):

| Stage | CPU preprocessing | Folded preprocessing |
|---|---|---|
| JPEG decode (CPU) | 159 | 158 |
| Preprocess (crop, and for the CPU variant float conversion and normalization) | 196 | 21 |
| H2D copy | 31 | 9 |
| Network | 14 | 16 |
| Post-processing | 43 | 43 |
| **Total** | **446** | **249** |

Without folding, the frame is CPU-bound before the network does anything: the float conversion costs 14× the network, and float32 tiles quadruple the H2D bytes. Folding moves that work to the GPU for about 2 ms, and JPEG decoding becomes the largest stage. This is why folded engines are the main configuration (comparing networks behind a CPU bottleneck would hide their differences), and why `cpu_preprocess` and GPU decoding are reported as ablations. Inside the folded engine, the `preprocess` group is reported like any other layer group.

- **Per frame**, with the bytes in memory and one frame at a time (20 warm-up, 100 measured): the six stages, separated by CUDA stream synchronization.
- **Per run**: energy (VDD_IN at 10 Hz), idle power separately, peak RAM, temperatures, GPU clock.
- **Score threshold**: latency is measured at each model's own operating threshold (max-F1 on the training set's validation, by the macro rule of section 7 for the union models, written as `operating_min_score` in `edge.yaml` before the final E1-J). At 0.001, thousands of candidates per tile reach YOLO's NMS and would inflate a stage that a deployed system never pays; `score_floor` shows that effect separately instead of letting it decide the comparison.
- **Repeats**: each repeat is its own randomized block, so thermal or clock drift shows up as a difference between repeats instead of a bias against whichever model ran later. Latency claims follow section 5.1 (every repeat median separated, gap ≥ 5%).
- **Engine build variance**: TensorRT picks kernels by timing, so two builds of the same ONNX can differ. Every FP16 engine is built a second time into `engines_rebuild/` (its own timing cache) and both are profiled with `trtexec`; a gap above 3% is reported with both numbers.
- **Validity**: the board starts at ≤ 50 °C with clocks locked. If the GPU clock drops below 97% of the locked value, the run is invalid; invalid runs are kept and flagged, never discarded.
- **Order**: power modes are blocks (switching modes needs time to settle); within each mode and repeat, the order is randomized (seed 0).
- **Reading the bottleneck**: the stage with the largest median; the sequential rate (1/sum of stages) and the pipeline bound (1/largest stage); inside the network, the largest layer group and the FP32 share; J per frame and J per person found; peak RAM against the 8 GB shared memory.
- Latency uses the seed-0 engines. FP16 and INT8 accuracy is measured on the Jetson itself, with the same engines.
- **Size**: 270 runs of 1–3 min plus cooling, ≈ 9–10 h, one night; layer profiles and `trtexec` rebuild checks ≈ 1 h.

```bash
.venv/bin/python -m sarbench.edge.trt_build --model yolo11s --tag yolo11s_s0_u8 \
    --onnx models/yolo11s_s0_fp16_u8.onnx --precision fp16 --max-batch 8 --out engines/      # main
.venv/bin/python -m sarbench.edge.trt_build --model yolo11s --tag yolo11s_s0_u8 \
    --onnx models/yolo11s_s0_int8_u8.onnx --precision int8 --max-batch 8 --out engines/
.venv/bin/python -m sarbench.edge.trt_build --model yolo11s --tag yolo11s_s0 \
    --onnx models/yolo11s_s0_fp16.onnx --precision fp16 --max-batch 8 --out engines/         # cpu_preprocess ablation
.venv/bin/python -m sarbench.edge.trt_build --profile engines/yolo11s_s0_u8_fp16_b8.engine --batch 1   # network-only latency
.venv/bin/python -m sarbench.edge.layer_profile --engine engines/*_b8.engine --batch 1 8            # time per layer group
sudo .venv/bin/python -m sarbench.edge.bench --plan configs/edge.yaml --run-all
python -m sarbench.edge.claims --sizes runs/union/*/s0/model.size.json                               # size classes + latency claims
```

Outputs: `results/edge/<run_id>.csv` (one frame per row), `<run_id>.json` (summary, environment, validity, energy, bottleneck), `<run_id>_tegrastats.log`, `engines/<engine>_layers_b<batch>.json` (layer groups) and `results/edge/claims.json` (size classes and the verdict of every declared pair in every cell).

## 9. E2-J: drone → edge link

The design comes from E2 of the previous study (RK3588): the same frame protocol, iperf3 as the measure of throughput B, and discarding a block when B changes by more than 20%. What changed: the edge runs the full search pipeline (640 tiles over the 4000×3000 frame); the open-loop rate comes from the flight geometry (1/D); and the real conditions are the cable (control) and the lab Wi-Fi, with all throughput variation done by emulation, which is reproducible.

### 9.1 Testbed

```
laptop ("drone") ──cable (sar-wired)──┐
         └──────Wi-Fi (sar-wifi)── lab router/AP ──cable── Jetson (enP8p1s0, 192.168.250.2/24)
```

- The Orin Nano has one Ethernet port, so everything goes through the lab router. The Wi-Fi network used by the laptop must be served by **the same router** whose LAN port holds the Jetson cable (the lab has several similar routers; check that the laptop's DHCP address on the cable and on the Wi-Fi share a subnet). The study uses the `S8_5Ghz` network (5 GHz, channel 36, 80 MHz).
- Laptop: profiles `sar-wired` (192.168.250.10/24) and `sar-wifi` (192.168.250.11/24), with no gateway and no IPv6, never active at the same time (`sudo bash scripts/laptop_setup.sh <SSID>`).
- Jetson: profile `sar-edge` (192.168.250.2/24 on `enP8p1s0`, no gateway, no IPv6); its DHCP wired profile is turned off so the cable does not get a second 10.0.0.x address. Its Wi-Fi stays on the lab network for management only.
- The campaign reaches the board over SSH as `root` (it runs the shaper and the receiver); `jetson_link_setup.sh` installs the laptop key.
- **Link speed**: every path check also requires both cable links at ≥ 1000 Mbit/s (`min_link_mbit`). In the first pilot a loose connector made the laptop cable renegotiate at 10 Mbit/s ("downshifted" in the kernel log), which silently capped the unshaped cable condition at 9.4 Mbit/s.
- **ARP flux**: both machines are on the same router twice (cable and Wi-Fi). With Linux defaults any interface answers ARP for any local address, so frames for 192.168.250.2 could enter the Jetson through its Wi-Fi and skip the shaped interface without any error. Both setup scripts set `arp_ignore = 1` and `arp_announce = 2`, and the campaign checks, after every path switch, that the laptop reaches the MAC of `enP8p1s0` and that the board answers to the MAC of the laptop interface in use; a mismatch stops the campaign.
- **Emulation**: the L4T kernel has no netem, so `link_shaper.sh apply <Mbit/s>` shapes the Jetson **ingress** with HTB (ingress → u32 match-all → ifb0 → HTB class at the rate, 1,000-packet FIFO), with GRO off on `enP8p1s0` while shaping so that packets reach HTB at wire size. Rates 2, 5, 10, 20, 50 and 100 Mbit/s; only the drone → edge direction is shaped. Shaping stays at the edge rather than on the laptop's own egress, so the sender's TCP sees the bottleneck in the network and not in its local queue. The rate reached is measured by iperf3 in every condition (B), so the analysis uses the measured B, not the nominal rate. Tested on the board on 2026-12-21 (apply at 2 and 50 Mbit/s, clear) and on 2026-12-23 (apply at 100 Mbit/s, clear) on the idle cable interface; traffic tests need the cable.

### 9.2 Execution

- **Payloads** (real frames from the HERIDAL test): the original 4000×3000 JPEG and half resolution at quality 85. The accuracy cost of each payload is measured offline with the same evaluator.
- **Receivers**: the C1 pair, YOLO11s and D-FINE-S (size-matched CNN and transformer). If section 5.1's size check breaks that pair, the replacement is recorded in the decision log before E2-J.
- **Closed loop** (one frame in flight): response = network + queue + processing.
- **Open loop** at the capture rate 1/D (50 m and 30 m at 10 m/s) and at 1.5/D: does the system keep up with the drone?
- **Control**: at the start and end of each condition, iperf3 TCP 5×30 s (throughput B), UDP, ping and radio state. If B varies by more than 20%, the runs are discarded and the condition is repeated once.
- 3 blocks, with conditions in random order (seed 0). About 12.5–13.5 h unattended: closed loop ≈ 9.5 h (the 2 Mbit/s condition with the original JPEG, ≈ 18 s per frame, weighs the most; 100 Mbit/s adds ≈ 0.5 h, mostly its iperf3 controls) and open loop ≈ 3 h (32 runs of 5 min).

```bash
python -m sarbench.link.payloads --gt $SAR_DATA/derived/heridal/test.json --images-root <HERIDAL root> \
    --dataset heridal --n 60 --variants native_orig s50_q85 --out payloads/
PYTHONPATH=src python3 -m sarbench.link.campaign --config configs/link.yaml --check   # tools, SSH, same commit, shaper, profiles, ARP settings, MAC path
PYTHONPATH=src python3 -m sarbench.link.campaign --config configs/link.yaml --plan    # 128 runs
systemd-inhibit env PYTHONPATH=src python3 -m sarbench.link.campaign --config configs/link.yaml --run
```

### 9.3 Analysis

- **Regime per condition**: link-bound if the median network time is larger than the median processing time; compute-bound otherwise.
- **Keeping up with the drone**: in open loop at 1/D, is the queue stable? At 1.5/D it grows, and that is where the system stops keeping up.
- **Bytes × accuracy**: the accuracy of each payload comes from the evaluator; the time saved by the smaller payload comes from the link.

## 10. Threats to validity

- **Train/test leakage**: group-based splits, duplicates removed, and an audit of leakage in the official splits (reported, not "fixed", to keep the comparison with the literature).
- **Threshold chosen on the test**: forbidden; every threshold comes from validation.
- **Dataset ≠ field**: the cross-dataset evaluation measures the out-of-distribution loss. We do not claim field performance; a still person in earth tones and low light drags recall down (AegisBench).
- **Unfair CNN vs transformer comparison**: size classes from measured parameters, one-factor pairs declared in advance, one pair inside a single framework (C2), no hyperparameter search for anyone, a convergence rule, per-tile NMS timed as its own stage, latency at each model's operating threshold, repeats in separate randomized blocks (section 5.1).
- **Backbone pre-training**: not equal across families and not equalizable; listed per model. The study has no pair that changes only the backbone pre-training (the planned D-FINE-S vs DEIMv2-S pair left with DEIMv2, see the license rule in section 5), so differences between RF-DETR-S and its CNN (C6) are reported for the model as a whole.
- **DEIMv2 left out**: the strongest recent real-time DETR is not in the study, by the license rule of section 5; it is named as future work.
- **Export bugs**: ONNX and FP16 parity check (section 5.2).
- **Laptop ≠ drone**: the laptop reproduces only what matters to the link (bytes and pace). Real camera, radio and mobility are out of scope; the lab Wi-Fi is real but static.
- **A single board**: unit-to-unit variation is not measured.
- **Provenance**: every run records the commit, the repository state, the versions, the sha256 of the data and of the model, and the seed. Nothing is overwritten: the scripts stop or append the `_dupN` suffix.

## 11. Schedule

The SBRC 2027 deadline has not been published yet. In 2026, registration was on 01/12 and submission on 01/19; the plan assumes registration around 2027-01-11 and submission around 2027-01-18.

| Dates | Training server (RTX 5070) | Jetson | Laptop / lab |
|---|---|---|---|
| Dec 21 | | Datasets downloaded and checked; `prepare` of the 4 datasets done | |
| Dec 22–23 | Environment; prepare the 4 datasets; tiles; smoke run of each framework (1 epoch + ONNX + parity) | Setup; engines from each family's COCO weights (TensorRT 11.4 risk); E1-J pilot and layer profiles with the COCO engines | |
| Dec 23 | **Freeze**: the configurations are those of commit `ca3a0e5`; the training queue started at 14:24, one day early | Idle; fan back to the default quiet profile (the bench sets full speed before every run) | |
| Dec 23–26 | Tier A, seed 0 (~53 GPU-h; the first run, yolo11s, came within ~2% of its estimate: see the decision log) | Idle | |
| Dec 26–30 | Tier A, seeds 1–2 (~105 h); convergence check after each run | Seed-0 engines (FP16 + INT8, ~5 h); engine accuracy; operating thresholds; **final E1-J** (270 runs, ~9–10 h, one night) | ~Dec 27: **remote rehearsal** of E2-J over Tailscale, to check software, configuration and logs; its data are not used |
| Dec 30–Jan 1 | Tiers X (~33 h) and B (~6 h) | Repeat invalid E1-J runs | |
| Jan 1–3 | Tier X2 (~53 h); evaluation of all predictions | | |
| Jan 3 | | E2-J receiver | In the lab: rerun of the E2-J pilot (gigabit cable, open loop; ~1 h, with an iperf3 check that HTB at 100 Mbit/s reaches about its nominal rate), then **E2-J** overnight (~13.5 h) |
| Jan 4–5 | | E2-J receiver | Short lab visits to repeat discarded conditions |
| Jan 4–10 | Analyses, figures, tables | | |
| Jan 11–18 | Writing, review, submission | | |

Critical dependencies: the training GPU from Dec 22 (without it tier A does not finish before January); the TensorRT path of each family on the Jetson (that is why the COCO engines come first); lab access on Jan 3 (E2-J) and Jan 4–5 (repeats).

## 12. Repository layout and tests

```
configs/      scenario, datasets, models, train, edge, link, comparisons (everything that is declared)
src/sarbench/
  boxes.py tiling.py scenario.py   geometry in pure Python
  data/       converters, duplicates, group splits, training tiles, per-framework formats
  eval/       single evaluator (AP, frozen operating points, per-group bootstrap) and paired model comparison
  infer/      whole-frame pipeline (the same for accuracy, latency and link)
  train/      training queue (Ultralytics, RF-DETR, D-FINE/DEIM, torchvision) and convergence check
  export/     ONNX, explicit INT8 (ModelOpt) and parameter count
  edge/       TensorRT engines, per-stage benchmark, per-layer-group profile, latency claims, telemetry, board state
  link/       sender (laptop), receiver (Jetson), payloads, campaign
scripts/      Jetson and laptop setup, Jetson link setup, ingress rate shaper, link probe
tests/        tests using only the standard library
```

```bash
cd tests && python3 -m unittest -v
```

The tests cover geometry, tiling, the flight scenario, matching and metrics (AP computed by hand, checked against pycocotools when installed), the converters, group splits, training tiles, formats, telemetry, the E1-J plan, and the fairness machinery (paired comparison, size classes, latency claims, layer grouping, convergence rule, parameter count). Whatever depends on the GPU, TensorRT or the frameworks is checked in the smoke phase.

## 13. Decision log

Each entry has a date, a decision and a reason. Changes after the freeze (2026-12-23) are **deviations** and must state what changed in the results.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-21 | New study on the Jetson Orin Nano Super (8 GB, NVMe, fan), instead of the RK3588 | The RK3588 was handed over to another student |
| 2026-12-21 | Focus on search and rescue; HERIDAL, SARD, TinyPerson and VisDrone datasets | Center the paper on the problem of finding people |
| 2026-12-21 | Model zoo with CNNs (YOLO), transformers (DETR) and two-stage CNNs | Do not restrict the comparison to the YOLO family |
| 2026-12-21 | No formal pre-registration; the protocol lives in this README | Author's decision |
| 2026-12-21 | 2026 literature scenario: tiles at native resolution, thresholds frozen on validation, point-in-box rule, per-group bootstrap | Follow what the literature does today |
| 2026-12-21 | Full cross-dataset evaluation for one model per family; union row for all | 7 × 4 × 3 runs do not fit before January (section 6.3) |
| 2026-12-21 | 3 seeds, with a sequential rule up to 5 | 10 seeds would cost more than 400 GPU-h; latency does not depend on the seed |
| 2026-12-21 | E2-J without radio-simulated distance: cable and lab Wi-Fi as real conditions, throughput varied by emulation | Reproducible and independent of the laptop's Wi-Fi driver |
| 2026-12-21 | SARD obtained from Zenodo 24034563 (the authors' deposit) instead of IEEE DataPort | Same file; DataPort requires an account |
| 2026-12-21 | VisDrone obtained from the Ultralytics GitHub mirror | Direct download of the official zips; no published checksum, so the sha256 is recorded |
| 2026-12-21 | SARD: real class names (`stands`, `seated`, `laying_down`, `not_defined`, `Walking`, `Running`); images without XML dropped; `Corr/` left out | The paper's names do not match the XML files; a missing label is not a verified empty image |
| 2026-12-21 | HERIDAL: group = location code in the second part of the name; 37 images without XML dropped; 562 negatives kept | Actual layout of the Zenodo zip |
| 2026-12-21 | TinyPerson: official splits kept even though 6 near-duplicate groups cross train and test (875 images) | Comparability with the literature; the leakage is reported |
| 2026-12-21 | HERIDAL split by location after deduplication (65 exact copies removed; GRO=GOR and MOB=BLA found by the duplicates themselves) | The published test is contaminated; splitting by whole location avoids leakage |
| 2026-12-21 | Jetson wired interface = `enP8p1s0`; JetPack 7.2 / TensorRT 11.4 kept without upgrading | Actual board state; engines depend on the TensorRT version |
| 2026-12-21 | Comparison design: size classes from measured ONNX parameters (± 30% of YOLO11s / YOLO11l); one-factor pairs C1–C6 declared in `configs/comparisons.yaml` | A reviewer must not be able to say the CNN and the transformer differ in size, recipe or framework without it being measured |
| 2026-12-21 | YOLO11l added; DEIMv2-S moved from tier B to tier A; YOLOv8s moved from tier A to tier B | YOLO11l pairs with RT-DETR-L inside Ultralytics (C2); DEIMv2-S is the matched foundation-backbone transformer (C4); YOLOv8s is superseded by YOLO11s |
| 2026-12-21 | Convergence rule: > 0.5 AP50 gain in the last 10% of epochs extends the schedule by 25% for all seeds, once | Answers the "undertrained transformer" objection with each framework's own validation curve |
| 2026-12-21 | E1-J latency at each model's operating threshold; 0.001 kept as a separate campaign | At 0.001, NMS cost reflects candidates a deployed system never keeps |
| 2026-12-21 | E1-J: 3 repeats in MAXN_SUPER as separate randomized blocks; per-layer-group profile; second engine build per FP16 model | Latency claims need run-to-run evidence, the bottleneck inside the network, and evidence that kernel selection does not decide the result |
| 2026-12-21 | `edge.yaml`: HERIDAL frame root fixed to the extracted dataset root | COCO file names are relative to the dataset root; the old path would not find the images |
| 2026-12-21 | E2-J shaping with HTB on the Jetson ingress (`link_shaper.sh`) instead of netem; rate-only conditions | The L4T kernel has no `sch_netem` or `cls_matchall`; HTB, u32 and ingress are built in; the bottleneck stays at the edge, and B is measured per condition |
| 2026-12-21 | ARP settings (`arp_ignore 1`, `arp_announce 2`) on both machines and a MAC path check at every path switch | Both machines are on the router by cable and Wi-Fi; without this, test traffic can silently bypass the shaped interface |
| 2026-12-21 | E2-J receivers: YOLO11s and D-FINE-S (comparison C1) | Size-matched CNN and transformer, instead of the RF-DETR-S placeholder |
| 2026-12-21 | Training server: PyTorch ≥ 2.7 for CUDA ≥ 12.8, data copied from the Jetson and verified by sha256, preflight before the queue | The RTX 5070 needs `sm_120` kernels; copying `derived/` keeps the reported splits identical |
| 2026-12-21 | Precision written into the ONNX (AutoCast FP16, ModelOpt INT8 with FP16 for non-quantized layers); `trt_build` checks it | TensorRT 11.4 on JetPack 7.2 is strongly typed and has no `--fp16`/`--int8` flags; one conversion path for every model keeps the precision comparison fair |
| 2026-12-21 | Preprocessing folded into the engine (uint8 NHWC input) for all models; CPU preprocessing kept as the `cpu_preprocess` ablation | The smoke run showed CPU float conversion and normalization at ~196 ms per frame against ~14 ms of network; outputs are bit-identical |
| 2026-12-21 | `numpy<2` on the Jetson; IPv4 preferred in `/etc/gai.conf` | numpy 2 breaks the JetPack OpenCV; the board has no IPv6 route |
| 2026-12-22 | Ultralytics ONNX: only the batch axis stays dynamic; height and width are pinned to 640 after export | `dynamic=True` also frees height and width, and AutoCast's reference run then breaks the graph (found by the COCO-weight pilot on the Jetson) |
| 2026-12-22 | Pilot with COCO weights (YOLO11s, D-FINE-S) kept outside the repository and the results | Validates export → FP16 → fold → engine → bench with real networks before training; not used in the paper |
| 2026-12-22 | E2-J Wi-Fi network: `S8_5Ghz`, served by the router that holds the Jetson cable | The first network tried came from another router on a separate subnet, so the Wi-Fi path could not reach the board; checked by gateway MAC and BSSID |
| 2026-12-22 | Link checks with real traffic: cable 941 Mbit/s, Wi-Fi 395 Mbit/s unshaped; HTB at 2/5/10/20/50 Mbit/s gives about 95% of the nominal rate on both paths | TCP/IP header overhead; the analysis uses the iperf3-measured B of each condition |
| 2026-12-22 | Fan at full speed (`jetson_clocks --fan`) for every E1-J and E2-J measurement; the 50 °C start rule is kept | With the default quiet fan profile the idle board never went below 51 °C, so every run would have waited 20 min and been flagged invalid |
| 2026-12-22 | Link campaign: resumed runs take the next free probe label; stale receivers are stopped before a new one starts | Found by the first end-to-end E2-J pilot: a restart after a crash stopped on an existing probe file, and an orphan receiver kept the port busy |
| 2026-12-22 | Path check requires ≥ 1000 Mbit/s on both cable links; the unshaped-cable results of the first pilot are discarded | The laptop cable renegotiated at 10 Mbit/s after being re-plugged, so "C0" measured 9.4 Mbit/s |
| 2026-12-22 | Training server pins: D-FINE `c09540b2475cc6eff45b1e1322bbb28eea19bb26`, DEIMv2 `50b1f3e0db2a748d9bf3bd7a75a471abbbac9083`; both run on torch 2.11.0+cu128 | DEIMv2's requirements pin torch 2.5.1, which has no `sm_120` build for the RTX 5070; its other requirements are the same as D-FINE's |
| 2026-12-22 | DEIMv2 license corrected to the non-commercial DEIMv2 License | The repository's LICENSE.md is not Apache-2.0; academic research and benchmarking are allowed, commercial use is not |
| 2026-12-22 | Training server ready (RTX 5070, WSL2 Ubuntu 24.04, torch 2.11.0+cu128); `requirements/train.lock` frozen; data copied from the Jetson and verified by sha256 (13,721 images); tile counts identical to the Jetson's | Preflight OK except the DEIMv2-S COCO weights, which are not downloaded yet |
| 2026-12-22 | Ultralytics `cache: disk` turned off; after each run only the best checkpoint is kept (logs, curves and ONNX stay); interrupted runs keep no checkpoint | The disk cache (~71 GB of decoded tiles) and the periodic DETR checkpoints (~75 GB) left about 45 GB of margin on the training server; neither changes pixels, recipe or results |
| 2026-12-23 | D-FINE/DEIM schedules: every epoch milestone of the repository's COCO recipe is scaled by new/COCO epochs (D-FINE-S 72/132: augmentation stops at epoch 65; DEIMv2-S 60/132: policy [2, 29, 55], flat 29, no-aug 5, matcher change 45); `find_unused_parameters: true` for both | The training smoke showed that the epochs override was silently ignored (D-FINE names the key `epochs`, DEIM `epoches`), so D-FINE would have trained 132 epochs with milestones meant for 132; and DDP stopped on batches without people, where the denoising branch gets no gradient (DEIMv2 already sets this flag by default) |
| 2026-12-23 | Training budget from measured speeds (all frameworks): ~250 GPU-h for tiers A, X, B and X2; seed 0 of tier A runs first | Ultralytics steady-state timing and a Faster R-CNN timing on the RTX 5070; the YOLO models are faster than estimated and RT-DETR-L slower (10.8 h). Running seed 0 first lets the Jetson experiments start after ~53 h |
| 2026-12-23 | Model rule: only models whose code and COCO weights are under OSI-approved licenses; DEIMv2-S leaves the study (tier A, E1-J engines) and comparison C4 is dropped | The study targets operational deployment on SAR drones; the DEIMv2 License allows research but not commercial use. The rule also saves ~51 GPU-h. The foundation-backbone factor stays represented by RF-DETR-S (DINOv2, Apache-2.0) in C6, without a same-lineage control |
| 2026-12-23 | Budget recalibrated from the training smoke: D-FINE-S 14.5 h, RF-DETR-S 9 h, DEIMv2-S 17 h per union run; dataset shares from the real tile counts (SARD 0.30, not 0.15); total ~311 GPU-h instead of ~218 | Measured on the RTX 5070: D-FINE-S 0.23 s/iteration at batch 8 (2,922 iterations per epoch), RF-DETR-S ~10.5 min per epoch |
| 2026-12-23 | Faster R-CNN: after the ONNX export, the two `If` nodes of torchvision's RPN are replaced by the branch they always take for the fixed 1×640×640 input (`export_onnx.inline_static_ifs`, record in `model.inlined_ifs.json`) | ModelOpt AutoCast 0.49 cannot convert graphs with `If` subgraphs (a `KeyError` from protobuf object ids, then a broken topological order). The export stops unless each condition is the same for three different inputs and the outputs stay bit-identical; on the smoke checkpoint both took the `else` branch and FP16 conversion then succeeded |
| 2026-12-23 | `faster-coco-eval` pinned to >=1.7.2,<1.8 | D-FINE builds its validation set through torchvision, which loads the real pycocotools `COCO` (installed for our evaluator); faster-coco-eval 1.8 calls `getAnns`, which that object lacks, so D-FINE stopped at the first validation. 1.7.2 is the newest release with the old call and the minimum RF-DETR accepts |
| 2026-12-23 | RF-DETR installed with its `train` extra; Faster R-CNN exported with `dynamo=False` | Found by the same smoke: torch 2.11 exports with dynamo by default and fails on the torchvision detector |
| 2026-12-23 | INT8 engines: the quantization of the input image gets its own layer group (`input_quantize`) | In the D-FINE-S INT8 smoke this single layer took 9.1% of GPU time and was left unassigned (limit 5%); it is neither preprocessing nor backbone, so it is reported on its own |
| 2026-12-22 | RF-DETR is exported with a dynamic batch axis; the exporter and the engine builder stop when a model configured for batch > 1 has a fixed batch | The COCO smoke found the RF-DETR ONNX fixed at batch 1, and the builder silently made a "b8" engine that only accepted batch 1 |
| 2026-12-23 | Configurations frozen at commit `ca3a0e5`, the commit the training queue runs (started 2026-12-23 14:24, one day early); the idle Jetson goes back to the default quiet fan profile between campaigns | Freeze point. The fan change does not affect results: `bench` sets the fan to full speed before every campaign and the cool-down sets it again if it finds it lower |
| 2026-12-23 | Training time: the first yolo11s epochs take ~137 s (train + validation) instead of the ~117 s implied by the budget; the total is expected around 265–275 GPU-h instead of ~250. Nothing in training is changed | The timing script used the median time per batch on 10% of the data, which leaves out the slow batches. Small models are bound by the single Python main thread (GPU at 50–80%, data workers at 15–25%, no disk wait); larger models should stay closer to the estimate. Raising the batch, the workers or turning off determinism would change the results or the comparability between runs. Revised by the training-time entry at the end of this log: the ~137 s were measured while another workload shared the server |
| 2026-12-23 | E2-J moves to 2027-01-03 in the lab (pilot rerun, then the full campaign overnight), with 2027-01-04/05 for repeats; a remote rehearsal over Tailscale (~Dec 27) comes first, and its data are not used | Lab access over the holiday break. The rehearsal catches software, configuration and logging problems before the single lab night; the Tailscale path is not the study network, so its numbers are not results. No effect on results: same board, commit, temperature rule and fan setting |
| 2026-12-23 | Threshold selection for models trained on the union: one threshold from the four validation sets, each weighing the same (max of the mean per-dataset F1; mean false alarms per frame for the 0.5 and 1.0 points). `evaluate` and `compare` take several `--val-gt`/`--val-pred` files. Every test dataset is scored on its own; the summary across datasets is the plain mean. Sensitivity: a threshold from each test dataset's own validation set | The protocol said "the validation set of the training dataset", which is undefined for the union: there is no union validation set of full frames, and the evaluator took one file. Pooling would let VisDrone (79% of the validation people) choose the threshold. Decided before any trained model was evaluated; with one validation set the rule and the results are unchanged |
| 2026-12-23 | Training time revised after the first complete run, `union/yolo11s/s0`: 3.14 h wall clock (export included) against 2.6 h estimated, of which ~0.46 h came from one disturbance (epochs 13–18, 16:12–16:52, 2,384 s instead of ~715 s). Epochs 19–80 took 118.9 s on average, against the 117 s the estimate implies (+1.6%); epochs 2–12 took 122.3 s. The total stays near ~250 GPU-h, a few percent above at most; the 265–275 GPU-h expected earlier is withdrawn. The run that counts started at 15:47 from zero; the queue now retries a failed job up to 3 times, 10 minutes apart, and restarts after a reboot. Nothing in training is changed | The first attempt (from 14:24) ran alongside a heavy build job of another user on the shared server: 167 s per epoch over 26 epochs, then a CUDA error (`unknown error`; WSL reported an out-of-memory error making GPU memory resident) at 15:39 ended the queue. The ~137 s of the earlier entry came from that attempt, so the median-timing explanation was at most a small part. The cause of the epoch 13–18 slowdown is not in the Windows or WSL logs; the slow epochs only cost time, since the training data and recipe are the same |
| 2026-12-23 | E2-J gets a sixth emulated rate, 100 Mbit/s (condition N100, closed loop only): 128 runs instead of 116, ≈ 0.5 h more. The random order of the conditions (seed 0) changes with it; no campaign run had been made with the old plan | The preliminary FP16 YOLO11s (seed 0) and the COCO-engine preview put full-frame processing at ≈ 0.46 s for the original 4.5 MB JPEG and ≈ 0.11 s for the 1.2 MB half-resolution one, so the change from link-bound to compute-bound is expected near 78–86 Mbit/s. Between 50 Mbit/s and the unshaped paths (cable 941, Wi-Fi 395 Mbit/s) there was no emulated rate, so the crossover could only be inferred; with 100 Mbit/s both regimes are measured on either side of it. Decided before E2-J; the analysis uses the measured B as before |
