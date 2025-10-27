import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from utils import length_to_mask
from transformers import AutoModel, AutoTokenizer
import os
import random
import numpy as np
import copy
from mymodel.module import D_S_M,generate_cross_modal_mask


seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


os.environ["TOKENIZERS_PARALLELISM"] = "false"
cache_dir = "mymodel/pretrained/Clinical-Longformer"

# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# cache_dir = "mymodel/pretrained/biobert-base-cased-v1.2"


# Tokens decorrelation loss
def calculate_ortho_loss(input_vec):
    x = input_vec - torch.mean(input_vec, axis=2).unsqueeze(2).repeat(1, 1, input_vec.shape[2])
    cov_matrix = torch.matmul(x, x.transpose(1, 2)) / (x.shape[2] - 1)
    loss = (torch.sum(cov_matrix ** 2) - torch.sum(torch.diagonal(cov_matrix, dim1=1, dim2=2) ** 2))/(cov_matrix.shape[0]*(cov_matrix.shape[1]-1)*(cov_matrix.shape[2]-1))
    return loss


def temperature_scaled_softmax(logits, temperature=1.0, dim=0):
    logits = logits / temperature
    return torch.softmax(logits, dim=dim)

def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.attn_project = nn.Linear(hidden_dim, num_heads)

    def forward(self, x):
        # x: (batch_size, seq_len, hidden_dim)
        attn_weights = self.attn_project(x)  # (batch_size, seq_len, num_heads)
        attn_weights = F.softmax(attn_weights, dim=1)  # 在seq_len维度做softmax，得到每个头的权重
        # 将attn_weights的维度变为 (batch_size, num_heads, seq_len)
        attn_weights = attn_weights.transpose(1, 2)
        # 计算加权和: (batch_size, num_heads, seq_len) * (batch_size, seq_len, hidden_dim) -> (batch_size, num_heads, hidden_dim)
        output = torch.bmm(attn_weights, x)  # 得到池化后的序列，长度为num_heads
        return output
class SummFlexCare(nn.Module):
    def __init__(self, ehr_dim=76,demo_dim=140, num_classes=1, hidden_dim=128, d_model=128, batch_first=True, dropout=0.3, layers=4, expert_k=2, expert_total=5,pool_dim=200, token_num=512,device=torch.device('cpu')):
        super(SummFlexCare, self).__init__()

        self.device = device
        self.hidden_dim = hidden_dim
        self.d_model = hidden_dim
        self.pool_dim=pool_dim
        self.dropout_rate=dropout
        self.token_num=token_num

        # Process time series data
        self.ehr_projection = nn.Linear(ehr_dim, hidden_dim)
        self.demo_projection = nn.Linear(demo_dim, hidden_dim)

        self.ehr_cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.ehr_pos_embed = nn.Parameter(torch.zeros(1, 600, hidden_dim))


        # Process text data
        self.note_projection = AutoModel.from_pretrained(cache_dir).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(cache_dir)
        self.note_fc = nn.Linear(768,hidden_dim)
        self.note_cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.note_pos_embed = nn.Parameter(torch.zeros(1, 1200, hidden_dim))


        # Modality fusion tokens
        self.cross_cls_tokens = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        # Multimodal Transformer
        self.encoder_layer_fusion = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=2,
                                                               dim_feedforward=hidden_dim * 4)
        self.transformer_fusion = nn.TransformerEncoder(self.encoder_layer_fusion, num_layers=layers)

        self.encoder_layer_fusion_ts = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=2,
                                                               dim_feedforward=hidden_dim)

        self.mm_cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        self.d_s_m = D_S_M(hidden_dim, hidden_dim, hidden_dim)

        self.mm_choose = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mm_choose1 = nn.Linear(hidden_dim, 1, bias=False)
        self.mm_layernorm = nn.LayerNorm(hidden_dim)

        self.dense_layer = nn.Linear(hidden_dim, num_classes)
        self.sigmoid = nn.Sigmoid()

        self.note_pooler = MultiHeadAttentionPooling(hidden_dim=128, num_heads=pool_dim)
        self.dropout= nn.Dropout(self.dropout_rate)


    def forward(self, ehr, demo,note):

        demo_embed = self.demo_projection(demo)
        ehr_embed = self.ehr_projection(ehr)
        ehr_cls_tokens = self.ehr_cls_token.repeat(ehr_embed.shape[0], 1, 1)

        ehr_h = self.d_s_m(ehr_embed, demo_embed)
        ehr_embed = torch.cat((ehr_h,ehr_embed), dim=1)
        ehr_embed = ehr_embed + self.ehr_pos_embed[:, :ehr_embed.shape[1], :]
        ehr_embed = torch.cat((ehr_cls_tokens, ehr_embed), dim=1)

        second_dim_length = ehr.shape[1]+2
        batch_size = ehr.shape[0]
        ehr_lengths = torch.full((batch_size,), second_dim_length).to(self.device)

        use_ehr = torch.ones(ehr.shape[0]).to(self.device)
        use_note = torch.ones(ehr.shape[0]).to(self.device)
        ehr_pad_mask = length_to_mask(ehr_lengths + use_ehr)


        # Text
        with torch.no_grad():
            merged_note = [' '.join(sub_note) for sub_note in note]
            encoding = self.tokenizer(merged_note, padding=True, truncation=True, max_length=self.token_num, return_tensors='pt')
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            outputs = self.note_projection(input_ids, attention_mask=attention_mask)
            n_embed = outputs.last_hidden_state

            note_embed = n_embed


        note_embed = self.note_fc(note_embed)
        note_embed = self.note_pooler(note_embed)

        note_cls_tokens = self.note_cls_token.repeat(note_embed.shape[0], 1, 1)
        note_embed = note_embed + self.note_pos_embed[:, :note_embed.shape[1], :]
        note_embed = torch.cat((note_cls_tokens, note_embed), dim=1)
        note_pad_mask = length_to_mask(self.pool_dim + use_note)


        # Multimodal fusion
        multimodal_cls_tokens = self.mm_cls_token#(1,1,128)
        multimodal_cls_tokens = torch.cat((multimodal_cls_tokens, self.cross_cls_tokens), dim=1)#(1,2,128)
        multimodal_cls_tokens = multimodal_cls_tokens.repeat(ehr_embed.shape[0], 1, 1)#(32,2,128)
        # 拼接多个模态的嵌入和 cls 令牌
        multimodal_embed = torch.cat((multimodal_cls_tokens, ehr_embed, note_embed), dim=1)#(32,2+51+201,128)
        # 生成 cls 填充掩码
        cls_pad_mask = length_to_mask(2 * torch.ones(use_note.shape).to(self.device), max_len=2)#(32,2)
        # 拼接多个填充掩码
        multimodal_pad_mask = torch.cat((cls_pad_mask, ehr_pad_mask, note_pad_mask), dim=1)#(32,2)#(32,51)#(32,201)

        # 计算不同模态的 cls 索引
        ehr_cls_index = 2
        note_cls_index = 2+ehr_cls_index + ehr_embed.shape[1]
        # Mask that enables modality combination tokens to precisely target information relevant to diverse modality combination patterns
        # 生成跨模态掩码
        cross_cls_mask = generate_cross_modal_mask(ehr_cls_index, note_cls_index, multimodal_embed.shape[1]).to(self.device)

        # 转置 multimodal_embed 并通过 transformer 进行融合
        multimodal_embed = torch.transpose(multimodal_embed, 0, 1)
        #将转置后的多模态嵌入输入到 self.transformer_fusion 中进行融合，同时传入跨模态掩码 cross_cls_mask 和多模态填充掩码 multimodal_pad_mask。
        fusion_embed = self.transformer_fusion(multimodal_embed, mask=cross_cls_mask, src_key_padding_mask=multimodal_pad_mask)  #
        fusion_embed = torch.transpose(fusion_embed, 0, 1)#（32,254,128）

        # 提取融合的嵌入
        # 拼接部分融合嵌入得到多模态嵌入mm_embed。
        mm_embed = torch.cat((fusion_embed[:, 0:ehr_cls_index],
                              fusion_embed[:, ehr_cls_index].unsqueeze(1),
                              fusion_embed[:, note_cls_index].unsqueeze(1)), dim=1)  # （32,4,128）
        # 计算正交损失
        ortho_loss = calculate_ortho_loss(mm_embed)

        # 计算权重
        weight = temperature_scaled_softmax(
            self.mm_choose1(torch.tanh(self.mm_choose(mm_embed))), temperature=0.2,
            dim=1)

        # 计算加权的 mm 嵌入
        weighted_mm = (mm_embed * weight).sum(dim=1)
        weighted_mm = self.dropout(weighted_mm)
        final_mm_embed = self.mm_layernorm(weighted_mm)
        final_mm_embed = self.dropout(final_mm_embed)

        output = self.dense_layer(final_mm_embed)
        scores = torch.sigmoid(output)


        if self.training is True:
            return scores, ortho_loss, 0
        else:
            return scores, 0
