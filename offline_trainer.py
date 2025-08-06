# offline_trainer.py
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from datetime import datetime
import json
from sklearn.model_selection import train_test_split


from config import Config
from detection.transformer_detector import ActivationTransformerFixed as ActivationTransformer


class OfflineTrainer:
    """离线训练Transformer检测器"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)

        # 模型保存路径（支持版本管理）
        self.model_dir = Path(config.results_dir) / "detector_models"
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def train_detector(self, data_path, version=None):
        """训练检测器"""
        print("🚀 开始离线训练Transformer检测器...")

        # 加载数据
        train_data, val_data = self._load_and_split_data(data_path)
        print(f"   训练集大小: {len(train_data)}")
        print(f"   验证集大小: {len(val_data)}")

        # 创建模型
        model = ActivationTransformer(self.config).to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.transformer_lr,
            weight_decay=self.config.transformer_weight_decay
        )

        # 训练
        best_loss = float('inf')
        version = version or datetime.now().strftime("%Y%m%d_%H%M%S")

        for epoch in range(self.config.transformer_epochs):
            # 训练阶段
            model.train()
            train_losses = []

            for batch in self._get_batches(train_data, self.config.transformer_batch_size):
                batch = torch.FloatTensor(batch).to(self.device)

                # 自监督学习：掩码重构
                masked_batch, mask = self._create_mask(batch)

                # 前向传播
                # 检查模型是否有reconstruct方法
                if hasattr(model, 'reconstruct'):
                    reconstructed = model.reconstruct(masked_batch)
                else:
                    # 如果没有reconstruct方法，使用forward + reconstruction_head
                    encoded = model(masked_batch)
                    if hasattr(model, 'reconstruction_head'):
                        reconstructed = model.reconstruction_head(encoded)
                    else:
                        raise AttributeError("Model must have either 'reconstruct' method or 'reconstruction_head'")

                loss = self._reconstruction_loss(reconstructed, batch, mask)

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())

            # 验证阶段
            model.eval()
            val_losses = []

            with torch.no_grad():
                for batch in self._get_batches(val_data, self.config.transformer_batch_size):
                    batch = torch.FloatTensor(batch).to(self.device)
                    masked_batch, mask = self._create_mask(batch)
                    reconstructed = model.reconstruct(masked_batch)
                    loss = self._reconstruction_loss(reconstructed, batch, mask)
                    val_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)
            avg_val_loss = np.mean(val_losses)

            # 保存最佳模型
            if avg_val_loss < best_loss:
                best_loss = avg_val_loss
                self._save_model(model, version, epoch, avg_val_loss)

            if epoch % 10 == 0:
                print(f"   Epoch {epoch}: 训练损失={avg_train_loss:.4f}, 验证损失={avg_val_loss:.4f}")

        print(f"✅ 训练完成！最佳验证损失: {best_loss:.4f}")
        print(f"   模型版本: {version}")

        return version

    def _load_and_split_data(self, data_path):
        """加载并划分数据"""
        import h5py

        with h5py.File(data_path, 'r') as f:
            activations = f['activations'][:]

        # 80/20 划分
        train_data, val_data = train_test_split(
            activations, test_size=0.2, random_state=self.config.seed
        )

        return train_data, val_data

    def _get_batches(self, data, batch_size):
        """生成批次数据"""
        n_samples = len(data)
        indices = np.random.permutation(n_samples)

        for i in range(0, n_samples, batch_size):
            batch_indices = indices[i:i + batch_size]
            yield data[batch_indices]

    def _create_mask(self, batch):
        """创建掩码用于自监督学习"""
        batch_size, seq_len, feature_dim = batch.shape

        # 随机掩码15%的位置
        mask = torch.rand(batch_size, seq_len) < self.config.mask_ratio
        mask = mask.to(self.device)

        # 应用掩码
        masked_batch = batch.clone()
        masked_batch[mask] = 0  # 简单置零

        return masked_batch, mask

    def _reconstruction_loss(self, reconstructed, original, mask):
        """计算重构损失"""
        # 只计算被掩码位置的损失
        # mask shape: [batch_size, seq_len]
        # original/reconstructed shape: [batch_size, seq_len, feature_dim]

        # 扩展mask到与原始数据相同的维度
        mask_expanded = mask.unsqueeze(-1).expand_as(original)

        # 使用掩码选择需要计算损失的位置
        # 注意：不能直接用布尔索引，需要使用乘法
        masked_reconstructed = reconstructed * mask_expanded
        masked_original = original * mask_expanded

        # 计算MSE损失
        loss = nn.MSELoss()(masked_reconstructed, masked_original)

        # 由于我们乘以了mask，需要调整损失的scale
        # 只计算被mask的部分的平均损失
        num_masked = mask.sum()
        if num_masked > 0:
            loss = loss * original.numel() / (num_masked * original.size(-1))

        return loss

    def _save_model(self, model, version, epoch, val_loss):
        """保存模型和元数据"""
        save_path = self.model_dir / f"detector_v{version}.pth"

        # 保存模型状态
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': self.config.__dict__,
            'epoch': epoch,
            'val_loss': val_loss,
            'version': version,
            'timestamp': datetime.now().isoformat()
        }, save_path)

        # 保存元数据
        metadata_path = self.model_dir / f"detector_v{version}_metadata.json"
        metadata = {
            'version': version,
            'epoch': epoch,
            'val_loss': float(val_loss),
            'timestamp': datetime.now().isoformat(),
            'config': {
                'transformer_dim': self.config.transformer_dim,
                'transformer_heads': self.config.transformer_heads,
                'transformer_layers': self.config.transformer_layers,
                'selected_layers': self.config.selected_layers
            }
        }

        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

    def load_detector(self, version):
        """加载指定版本的检测器"""
        model_path = self.model_dir / f"detector_v{version}.pth"

        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device)
        model = TransformerDetector(self.config).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        return model, checkpoint


if __name__ == "__main__":
    config = Config()
    trainer = OfflineTrainer(config)

    print("\n" + "="*80)
    print("🚀 阶段2：离线训练Transformer检测器")
    print("="*80)
    data_path = './results/benign_data/benign_activations1.h5'
    if not Path(data_path).exists():
        print(f"✗ 数据文件不存在: {data_path}")
    version = trainer.train_detector(data_path)

