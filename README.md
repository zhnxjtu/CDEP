<div align="center">

# CDEP: Cross Mechanism Distillation and Efficient Pruning Framework for Lightweight 3D Object Detection (Under Review)


![Task](https://img.shields.io/badge/Task-3D%20Object%20Detection-2563EB?style=flat-square)
![Research Area](https://img.shields.io/badge/Research%20Area-Network%20Pruning-159D83?style=flat-square)
![Research Area](https://img.shields.io/badge/Research%20Area-Knowledge%20Distillation-8155B8?style=flat-square)
![Research Area](https://img.shields.io/badge/Research%20Area-Model%20Compression-6B7280?style=flat-square)

</div>

---

## Overview

This guide uses experiments on **WOD-mini** to demonstrate the complete compression pipeline of CDEP, from environment setup and raw detector training to filter-importance evaluation and CDEP-based compression.

### Pipeline at a glance

<p align="center">
  <img src="assets/cdep.jpg"
       alt="CDEP Framework for lightweight LiDAR-based 3D object detection."
       width="90%">
</p>

## Contents

- [1. Environment Setup and Data Preparation](#1-environment-setup-and-data-preparation)
- [2. Train Raw Detectors](#2-train-raw-detectors)
- [3. Generate Filter-Importance Metrics](#3-generate-filter-importance-metrics-for-pruning)
- [4. Compress Detectors Using CDEP](#4-compress-detectors-using-cdep)
- [5. Run the Pipeline Script](#5-run-the-pipeline-script)
- [6. Calculate Parameters and FLOPs](#6-calculate-parameters-and-flops-if-needed)
- [Train BEVFusion](#train-bevfusion-if-needed)

---

## 1. Environment Setup and Data Preparation

Set up the environment and prepare the datasets by following the instructions provided by [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).

## 2. Train Raw Detectors

<sup>**No knowledge distillation (KD) or pruning is applied at this stage.**</sup>

Train the teacher (**TransFusion-LiDAR**) and student (**CenterPoint** and **SECOND**) detectors independently.

<details open>
<summary><strong>Teacher: TransFusion-LiDAR</strong></summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 train.py --launcher pytorch \
                  --cfg_file cfgs/waymo_models/wod_mini/transfusion_lidar.yaml \
                  --extra_tag v1
```

</details>

<details>
<summary><strong>Student: CenterPoint</strong></summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 train.py --launcher pytorch \
                  --cfg_file cfgs/waymo_models/wod_mini/centerpoint.yaml \
                  --extra_tag v1
```

</details>

<details>
<summary><strong>Student: SECOND</strong></summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 train.py --launcher pytorch \
                  --cfg_file cfgs/waymo_models/wod_mini/second.yaml \
                  --extra_tag v1
```

</details>

The trained checkpoints are saved in the following directories:

| Role | Detector | Checkpoint directory |
|:---|:---|:---|
| Teacher | TransFusion-LiDAR | `/cdep/output/waymo_models/wod_mini/transfusion_lidar/v1/ckpt/` |
| Student | CenterPoint | `/cdep/output/waymo_models/wod_mini/centerpoint/v1/ckpt/` |
| Student | SECOND | `/cdep/output/waymo_models/wod_mini/second/v1/ckpt/` |

## 3. Generate Filter-Importance Metrics for Pruning

Evaluate filter importance using the proposed **masked feature-density-driven pruning (MFPr)** method.

> **Note:** The commands below use the pretrained checkpoints from the previous stage.

<details>
<summary><strong>CenterPoint on WOD-mini</strong></summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 gap_cal_resnet.py --launcher pytorch \
                  --batch_size 32 --cfg_file cfgs/waymo_get_pruning_idx/cp_all.yaml \
                  --ckpt ../output/waymo_models/wod_mini/centerpoint/v1/ckpt/checkpoint_epoch_30.pth
```

</details>

<details>
<summary><strong>SECOND on WOD-mini</strong></summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 gap_cal_resnet.py --launcher pytorch \
                  --batch_size 32 --cfg_file cfgs/waymo_get_pruning_idx/second_mini.yaml \
                  --ckpt ../output/waymo_models/wod_mini/second/v1/ckpt/checkpoint_epoch_30.pth
```

</details>

<details>
<summary><strong>CenterPoint on WOD</strong></summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 gap_cal_resnet.py --launcher pytorch \
                  --batch_size 32 --cfg_file cfgs/waymo_get_pruning_idx/cp_all.yaml \
                  --ckpt ../output/waymo_models/wod_all/centerpoint/v1/ckpt/checkpoint_epoch_30.pth
```

</details>

### Output

The generated pruning metric files are saved in:

```text
/cdep/tools/measure_doc/
```

We have already provided metric files in:

```text
/cdep/tools/measure_doc_released/
```

Metric files generated for new pretrained models are saved in `tools/measure_doc/`.

## 4. Compress Detectors Using CDEP

CDEP constructs lightweight 3D detectors with different **retention ratios**. The following configurations illustrate three training settings.

### Setting A — Knowledge Distillation Only

<sup>**Retention ratio: 1.0 · No pruning**</sup>

Train CenterPoint with KD but without pruning:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 train.py --launcher pytorch \
                  --cfg_file cfgs/waymo_cdep/wod_mini/tf-cp-x1.0.yaml \
                  --extra_tag v1
```

### Setting B — Knowledge Distillation + Pruning

<sup>**Retention ratio: 0.75 · KD and pruning**</sup>

Train CenterPoint with both KD and pruning:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 train_with_pruning_res.py \
                  --launcher pytorch \
                  --cfg_file cfgs/waymo_cdep/wod_mini/tf-cp-x0.75.yaml \
                  --extra_tag v1
```

### Setting C — Pruning + Fine-tuning (Optional)

<sup>**Retention ratio: 0.75 · Without KD**</sup>

If only pruning and subsequent fine-tuning are required, without KD, run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
                  --nproc_per_node 4 --master_port 18881 train_with_pruning_res.py \
                  --launcher pytorch \
                  --cfg_file cfgs/waymo_pruning/cp-mfpr-x0.75.yaml \
                  --extra_tag v1
```

## 5. Run the Pipeline Script

The complete compression pipeline is summarized in:

```text
./script/cdep_pipeline.sh
```

Run the script with:

```bash
sh script/cdep_pipeline.sh
```


## 6. Calculate Parameters and FLOPs (if needed)

Please refer to [SparseKD](https://github.com/CVMI-Lab/SparseKD/blob/master/docs/INSTALL.md) for instructions on installing Thop, and run:

<details>
<summary><strong>CenterPoint-X1.0 on WOD-mini</strong></summary>

```bash
python test.py \
       --cfg_file ../output/waymo_cdep/wod_mini/tf-cp-x1.0/v1/tf-cp-x1.0.yaml --batch_size 1 \
       --ckpt ../output/waymo_cdep/wod_mini/tf-cp-x1.0/v1/ckpt/checkpoint_epoch_30.pth \
       --infer_time --cal_params --set DATA_CONFIG.DATA_SPLIT.test infer_time DATA_CONFIG.SAMPLED_INTERVAL.test 2
```

</details>

<details>
<summary><strong>CenterPoint-X0.75 on WOD-mini</strong></summary>

```bash
python test_with_pruning_res.py \
        --cfg_file ../output/waymo_cdep/wod_mini/tf-cp-x0.75/v1/tf-cp-x0.75.yaml --batch_size 1 \
        --ckpt ../output/waymo_cdep/wod_mini/tf-cp-x0.75/v1/ckpt/checkpoint_epoch_30.pth \
        --infer_time --cal_params --set DATA_CONFIG.DATA_SPLIT.test infer_time DATA_CONFIG.SAMPLED_INTERVAL.test 2
```

</details>


## Train BEVFusion (if needed)

Following the [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) instructions, please download pretrained parameters for image backbone [here](https://drive.google.com/file/d/1v74WCt4_5ubjO7PciA5T0xhQc9bz_jZu/view?usp=share_link), and specify the [path](https://github.com/zhnxjtu/CDEP/blob/52760672a20270c119985800e4f9b3ffd5f92aec/tools/cfgs/nuscenes_models/bevfusion.yaml#L88) in config. 


## Acknowledgement

Our code is heavily based on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) and [SparseKD](https://github.com/CVMI-Lab/SparseKD). Thanks for their awesome codebase.

---

<div align="center">

**CDEP · LiDAR 3D Detector Compression**

</div>
