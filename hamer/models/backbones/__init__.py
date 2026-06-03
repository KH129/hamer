from .vit import vit
from .vit_causal import vit_causal

def create_backbone(cfg):
    if cfg.MODEL.BACKBONE.TYPE == 'vit':
        # CAUSAL_ENCODER lookup: accept top-level MODEL.CAUSAL_ENCODER (preferred)
        # or MANO_HEAD.CAUSAL_ENCODER. Fall back to MANO_HEAD.CAUSAL_ATTENTION for
        # backward compatibility (older configs).
        use_causal_encoder = cfg.MODEL.get('CAUSAL_ENCODER',
                                cfg.MODEL.MANO_HEAD.get('CAUSAL_ENCODER',
                                    cfg.MODEL.MANO_HEAD.get('CAUSAL_ATTENTION', False)))
        if use_causal_encoder:
            return vit_causal(cfg)
        return vit(cfg)
    else:
        raise NotImplementedError('Backbone type is not implemented')
