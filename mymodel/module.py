import collections.abc
from itertools import repeat
import torch
import torch.nn as nn
from torch.distributions.normal import Normal
import numpy as np


def generate_cross_modal_mask(ehr_cls_index, note_cls_index, total_lens):
    mask = torch.ones(total_lens, total_lens)
    # ========== 1. 跨模态组合 token（M1+M2） ==========
    # 假设第0行是 EHR+Note 组合 token
    # 不关注自己
    mask[0, 0] = 0
    # 不关注 EHR 内部普通 token（但保留 EHR CLS）
    mask[0, ehr_cls_index + 1: note_cls_index] = 0
    # 不关注 Note 内部普通 token（但保留 Note CLS）
    mask[0, note_cls_index + 1: total_lens] = 0
    # ========== 2. EHR 内部屏蔽 ==========
    # EHR CLS 不关注 EHR 内部其他 token
    # m1
    mask[ehr_cls_index, ehr_cls_index: note_cls_index] = 0
    mask[ehr_cls_index+1: note_cls_index, ehr_cls_index+1: note_cls_index] = 0
    # ========== 3. Note 内部屏蔽 ==========
    # Note CLS 不关注 Note 内部其他 token
    # m2
    mask[note_cls_index, note_cls_index: total_lens] = 0

    mask[note_cls_index+1: total_lens, note_cls_index+1: total_lens] = 0

    return mask



class D_S_M(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, static_dim=140,num_layers=1, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 2),  # 输出2个权重（alpha和beta）
            nn.Softmax(dim=1)  # 归一化确保alpha + beta = 1
        )
        self.MLP = MLP(input_dim, output_dim, hidden_dim)

    def forward(self, x, demo):
        # 主GRU处理完整序列
        gru_out, _ = self.gru(x)
        gru_out = gru_out[:, -1, :]  # (batch, hidden_dim)
        #gru_acute_out = gru_acute_out[:, -1, :]  # (batch, hidden_dim)

        # 拼接两者特征作为注意力输入
        #attn_input = torch.cat([gru_chronic_out, gru_acute_out], dim=1)
        #weights = self.attention(attn_input)  # (batch, 2) → [alpha, beta]
        #alpha, beta = weights[:, 0], weights[:, 1]  # 分离权重 (batch,)

        # d. 注意力加权融合特征
        # 扩展权重维度以便广播（(batch,) → (batch, 1)）
        #h_fused = (alpha.unsqueeze(1) * gru_chronic_out) + (beta.unsqueeze(1) * gru_acute_out)

        demo_f = self.MLP(demo)

        attn_input = torch.cat([gru_out, demo_f], dim=1)
        weights = self.attention(attn_input)  # (batch, 2) → [alpha, beta]
        alpha, beta = weights[:, 0], weights[:, 1]  # 分离权重 (batch,)
        #alpha, beta =0.5,0.5  # 分离权重 (batch,)
        # h_fused = (alpha * gru_out) + (beta * demo_f)
        h_fused = (alpha.unsqueeze(1) * gru_out) + (beta.unsqueeze(1) * demo_f)
        #x_f = h_fused.unsqueeze(1)
        x_f = torch.cat([demo_f.unsqueeze(1), h_fused.unsqueeze(1)], dim=1)

        return x_f

