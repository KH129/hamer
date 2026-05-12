from .vit import vit
from .vit_causal import vit_causal

def create_backbone(cfg):
    if cfg.MODEL.BACKBONE.TYPE == 'vit':
        # CAUSAL_ENCODER defaults to CAUSAL_ATTENTION for backward compat
        use_causal_encoder = cfg.MODEL.MANO_HEAD.get('CAUSAL_ENCODER',
                                cfg.MODEL.MANO_HEAD.get('CAUSAL_ATTENTION', False))
        if use_causal_encoder:
            return vit_causal(cfg)
        return vit(cfg)
    else:
        raise NotImplementedError('Backbone type is not implemented')
