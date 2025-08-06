# activation_transformer_fixed.py
"""
修复版的Transformer检测器
确保与离线训练器兼容
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, dropout=0.1, max_len=10):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)


class ActivationTransformerFixed(nn.Module):
    """修复版的基于Transformer的异常检测器"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_layers = len(config.selected_layers)
        self.feature_dim = config.transformer_dim

        # 特征投影
        self.feature_projection = nn.Linear(
            config.raw_feature_dim,
            self.feature_dim
        )

        # 位置编码
        self.pos_encoder = PositionalEncoding(
            self.feature_dim,
            config.transformer_dropout,
            max_len=self.num_layers
        )

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.feature_dim,
            nhead=config.transformer_heads,
            dim_feedforward=config.transformer_ff_dim,
            dropout=config.transformer_dropout,
            activation='gelu',
            batch_first=True  # 重要：使用batch_first
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.transformer_layers
        )

        # 重构头 - 用于自监督学习
        self.reconstruction_head = nn.Sequential(
            nn.Linear(self.feature_dim, config.transformer_ff_dim),
            nn.GELU(),
            nn.Dropout(config.transformer_dropout),
            nn.Linear(config.transformer_ff_dim, config.raw_feature_dim)
        )

        # 异常检测头 - 用于计算异常分数
        self.anomaly_head = nn.Sequential(
            nn.Linear(self.feature_dim, config.transformer_ff_dim),
            nn.GELU(),
            nn.Dropout(config.transformer_dropout),
            nn.Linear(config.transformer_ff_dim, 1),
            nn.Sigmoid()
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(self.feature_dim)

    def forward(self, x):
        """
        前向传播
        Args:
            x: [batch_size, num_layers, raw_feature_dim]
        Returns:
            encoded: [batch_size, num_layers, feature_dim]
        """
        batch_size, seq_len, _ = x.shape

        # 特征投影
        x = self.feature_projection(x)  # [batch, seq_len, feature_dim]
        x = self.layer_norm(x)

        # 添加位置编码
        x = self.pos_encoder(x)

        # Transformer编码
        encoded = self.transformer(x)  # [batch, seq_len, feature_dim]

        return encoded

    def reconstruct(self, x):
        """
        重构输入序列（用于自监督学习）
        Args:
            x: [batch_size, num_layers, raw_feature_dim]
        Returns:
            reconstructed: [batch_size, num_layers, raw_feature_dim]
        """
        # 编码
        encoded = self.forward(x)  # [batch, seq_len, feature_dim]

        # 重构
        reconstructed = self.reconstruction_head(encoded)  # [batch, seq_len, raw_feature_dim]

        return reconstructed

    def compute_anomaly_score(self, x):
        """
        计算异常分数
        Args:
            x: [batch_size, num_layers, raw_feature_dim]
        Returns:
            anomaly_scores: [batch_size]
        """
        with torch.no_grad():
            # 方法1：基于重构误差
            reconstructed = self.reconstruct(x)

            # 计算每个样本的MSE
            mse = torch.mean((x - reconstructed) ** 2, dim=(1, 2))  # [batch]

            # 方法2：使用异常检测头（可选）
            # encoded = self.forward(x)
            # # 使用平均池化获取序列表示
            # pooled = torch.mean(encoded, dim=1)  # [batch, feature_dim]
            # anomaly_scores = self.anomaly_head(pooled).squeeze(-1)  # [batch]

            return mse

    def get_attention_weights(self, x):
        """
        获取注意力权重（用于可视化）
        """
        # 这需要修改Transformer层以返回注意力权重
        # 暂时返回None
        return None


# 为了兼容性，创建别名
ActivationTransformer = ActivationTransformerFixed