import os

import torch
import torch.nn as nn

# Absolute path to the vendored local DINOv2 hub repo (loop_utils/salad/dinov2).
# Using an absolute path (vs. the upstream relative './LoopModels/dinov2') makes
# the offline `torch.hub.load(..., source='local')` build cwd-independent.
_SALAD_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DINOV2_REPO = os.path.join(_SALAD_ROOT, "dinov2")

DINOV2_ARCHS = {
    'dinov2_vits14': 384,
    'dinov2_vitb14': 768,
    'dinov2_vitl14': 1024,
    'dinov2_vitg14': 1536,
}

class DINOv2(nn.Module):
    """
    DINOv2 model

    Args:
        model_name (str): The name of the model architecture 
            should be one of ('dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14')
        num_trainable_blocks (int): The number of last blocks in the model that are trainable.
        norm_layer (bool): If True, a normalization layer is applied in the forward pass.
        return_token (bool): If True, the forward pass returns both the feature map and the token.
    """
    def __init__(
            self,
            model_name='dinov2_vitb14',
            num_trainable_blocks=2,
            norm_layer=False,
            return_token=False,
            vggt_long_config=None
        ):
        super().__init__()

        assert model_name in DINOV2_ARCHS.keys(), f'Unknown model name {model_name}'
        # Build the ViT architecture offline from the vendored local hub repo.
        # `pretrained=False` -> no download; block_chunks defaults to 0 so the
        # `blocks` ModuleList is flat, matching the SALAD checkpoint's key names.
        self.model = torch.hub.load(_DINOV2_REPO, model_name, source='local', pretrained=False)
        # The DINOv2 backbone weights are bundled inside the SALAD checkpoint
        # (`backbone.model.*`, loaded later by VPRModel.load_state_dict), so we
        # only pre-load standalone DINOv2 weights if a path is explicitly given.
        dnio_path = None
        if vggt_long_config is not None:
            dnio_path = vggt_long_config.get('Weights', {}).get('DNIO')
        if dnio_path:
            self.model.load_state_dict(torch.load(dnio_path))
        self.num_channels = DINOV2_ARCHS[model_name]
        self.num_trainable_blocks = num_trainable_blocks
        self.norm_layer = norm_layer
        self.return_token = return_token

        print('DINOv2 model loaded.')

    def forward(self, x):
        """
        The forward method for the DINOv2 class

        Parameters:
            x (torch.Tensor): The input tensor [B, 3, H, W]. H and W should be divisible by 14.

        Returns:
            f (torch.Tensor): The feature map [B, C, H // 14, W // 14].
            t (torch.Tensor): The token [B, C]. This is only returned if return_token is True.
        """

        B, C, H, W = x.shape

        x = self.model.prepare_tokens_with_masks(x)
        
        # First blocks are frozen
        with torch.no_grad():
            for blk in self.model.blocks[:-self.num_trainable_blocks]:
                x = blk(x)
        x = x.detach()

        # Last blocks are trained
        for blk in self.model.blocks[-self.num_trainable_blocks:]:
            x = blk(x)

        if self.norm_layer:
            x = self.model.norm(x)
        
        t = x[:, 0]
        f = x[:, 1:]

        # Reshape to (B, C, H, W)
        f = f.reshape((B, H // 14, W // 14, self.num_channels)).permute(0, 3, 1, 2)

        if self.return_token:
            return f, t
        return f
