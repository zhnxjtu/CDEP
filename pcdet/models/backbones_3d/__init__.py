from .spconv_backbone import VoxelBackBone8x, VoxelResBackBone8x, VoxelBackBone8x_flexible, VoxelResBackBone8x_flexible
from .spconv_backbone_pruning import VoxelBackBone8x_pruning, VoxelResBackBone8x_pruning

__all__ = {
    'VoxelBackBone8x': VoxelBackBone8x,
    'VoxelResBackBone8x': VoxelResBackBone8x,
    'VoxelBackBone8x_flexible': VoxelBackBone8x_flexible,
    'VoxelResBackBone8x_flexible': VoxelResBackBone8x_flexible,
    'VoxelBackBone8x_pruning': VoxelBackBone8x_pruning,
    'VoxelResBackBone8x_pruning': VoxelResBackBone8x_pruning,
}
