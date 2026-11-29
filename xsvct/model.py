import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DConditionModel
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import AttnProcessor2_0


class SinusoidalPoseEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        k = torch.arange(dim, dtype=torch.float32)
        self.register_buffer('freq', torch.div(k, 2, rounding_mode='floor') + 1, persistent=False)
        self.register_buffer('phase', k * math.pi / 2, persistent=False)

    def forward(self, angles_deg):
        theta = torch.deg2rad(angles_deg.float()).reshape(-1, 1)
        return torch.sin(theta * self.freq + self.phase)


class PoseAttention(nn.Module):
    def __init__(self, pose_dim, dim, num_queries=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(num_queries, dim) * dim ** -0.5)
        self.weight = nn.Parameter(torch.randn(pose_dim, dim) * dim ** -0.5)
        self.bias = nn.Parameter(torch.zeros(pose_dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, dim_out=dim, activation_fn='gelu')

    def forward(self, z):
        kv = z.unsqueeze(-1) * self.weight + self.bias
        q = self.query.to(kv.dtype).expand(z.shape[0], -1, -1)
        return self.mlp(self.norm(F.scaled_dot_product_attention(q, kv, kv)))


class PoseInjectionProcessor(nn.Module):
    def __init__(self, pose_dim, dim, num_queries=4):
        super().__init__()
        self.pose_attn = PoseAttention(pose_dim, dim, num_queries)
        self.attn = AttnProcessor2_0()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **_):
        z_l = self.pose_attn(encoder_hidden_states.flatten(1))
        return self.attn(attn, hidden_states, z_l, attention_mask, temb)


class PoseAwareUNet(nn.Module):
    def __init__(self, sample_size=(256, 256), in_channels=1, out_channels=1,
                 block_out_channels=(64, 128, 256, 512, 1024),
                 cross_attention=(False, False, True, True, True),
                 layers_per_block=2, head_channels=64, pose_dim=32, context_dim=64,
                 num_queries=4, gradient_checkpointing=True, pose_time_embedding=False):
        super().__init__()
        attn = list(cross_attention)
        assert len(attn) == len(block_out_channels)
        self.unet = UNet2DConditionModel(
            sample_size=tuple(sample_size), in_channels=in_channels, out_channels=out_channels,
            down_block_types=tuple('CrossAttnDownBlock2D' if a else 'DownBlock2D' for a in attn),
            up_block_types=tuple('CrossAttnUpBlock2D' if a else 'UpBlock2D' for a in attn[::-1]),
            block_out_channels=tuple(block_out_channels), layers_per_block=layers_per_block,
            cross_attention_dim=context_dim,
            # diffusers reads attention_head_dim as the number of heads
            attention_head_dim=tuple(max(1, c // head_channels) for c in block_out_channels),
            class_embed_type='projection' if pose_time_embedding else None,
            projection_class_embeddings_input_dim=pose_dim if pose_time_embedding else None,
        )
        self.pose_time_embedding = pose_time_embedding
        self.pose_encoding = SinusoidalPoseEncoding(pose_dim)
        self.unet.set_attn_processor({
            name: PoseInjectionProcessor(pose_dim, context_dim, num_queries)
            if name.endswith('attn2.processor') else AttnProcessor2_0()
            for name in self.unet.attn_processors
        })
        if gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()

    def forward(self, x, t, angles_deg):
        z = self.pose_encoding(angles_deg).to(x.dtype)
        return self.unet(x, t, encoder_hidden_states=z.unsqueeze(1),
                         class_labels=z if self.pose_time_embedding else None).sample
