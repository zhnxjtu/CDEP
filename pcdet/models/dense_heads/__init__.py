from .anchor_head_multi import AnchorHeadMulti
from .anchor_head_single import AnchorHeadSingle
from .anchor_head_template import AnchorHeadTemplate
from .center_head import CenterHead
from .anchor_head_separate import AnchorHeadSeparate
from .transfusion_head import TransFusionHead

__all__ = {
    'AnchorHeadTemplate': AnchorHeadTemplate,
    'AnchorHeadSingle': AnchorHeadSingle,
    'AnchorHeadMulti': AnchorHeadMulti,
    'CenterHead': CenterHead,
    'AnchorHeadSeparate': AnchorHeadSeparate,
    'TransFusionHead': TransFusionHead,
}
