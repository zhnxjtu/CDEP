# Train teacher
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node 4 --master_port 18881 train.py --launcher pytorch --cfg_file cfgs/waymo_models/wod_mini/transfusion_lidar.yaml --extra_tag v1

# Train student
# CenterPoint
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node 4 --master_port 18881 train.py --launcher pytorch --cfg_file cfgs/waymo_models/wod_mini/centerpoint.yaml --extra_tag v1

# Get pruning measurement metric
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node 4 --master_port 18881 gap_cal_resnet.py --launcher pytorch --batch_size 32 --cfg_file cfgs/waymo_get_pruning_idx/cp_all.yaml --ckpt ../output/waymo_models/wod_mini/centerpoint/v1/ckpt/checkpoint_epoch_30.pth

# Distillation and pruning
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node 4 --master_port 18881 train.py --launcher pytorch --cfg_file cfgs/waymo_cdep/wod_mini/tf-cp-x1.0.yaml --extra_tag v1

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node 4 --master_port 18881 train_with_pruning_res.py --launcher pytorch --cfg_file cfgs/waymo_cdep/wod_mini/tf-cp-x0.75.yaml --extra_tag v1

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node 4 --master_port 18881 train_with_pruning_res.py --launcher pytorch --cfg_file cfgs/waymo_cdep/wod_mini/tf-cp-x0.50.yaml --extra_tag v1

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node 4 --master_port 18881 train_with_pruning_res.py --launcher pytorch --cfg_file cfgs/waymo_cdep/wod_mini/tf-cp-x0.25.yaml --extra_tag v1