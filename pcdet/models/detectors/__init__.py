from .detector3d_template import Detector3DTemplate
from .second_net import SECONDNet
from .centerpoint import CenterPoint
from .transfusion import TransFusion
from .bevfusion import BevFusion
from .centerpoint_pruning import CenterPoint_pruning
from .second_net_pruning import SECONDNet_pruning

__all__ = {
    'Detector3DTemplate': Detector3DTemplate,
    'SECONDNet': SECONDNet,
    'CenterPoint': CenterPoint,
    'TransFusion': TransFusion,
    'BevFusion': BevFusion,
    'CenterPoint_pruning': CenterPoint_pruning,
    'SECONDNet_pruning': SECONDNet_pruning,
}


def build_detector(model_cfg, num_class, dataset):
    model = __all__[model_cfg.NAME](
        model_cfg=model_cfg, num_class=num_class, dataset=dataset
    )

    return model
