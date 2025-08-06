# data_collector_v2.py
"""
基于真实联邦学习训练的良性数据收集器
通过运行纯良性的联邦学习来获得真实的良性客户端模型
"""

import os
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import h5py
import time
import copy

from feature.feature_extractor import TransformerFeatureExtractor
from models.resnet import ResNet20
from data.loader import get_cifar10_loaders
from data.federated import FederatedDataset
from federated.server import FederatedServer
from config import Config


class BenignDataCollector:
    """基于真实联邦学习的良性数据收集器"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)
        self.extractor = TransformerFeatureExtractor(config)

        # 数据保存路径
        self.save_dir = Path(config.results_dir) / "benign_data"
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def collect_benign_data(self, num_benign_clients=25, collection_rounds=50,
                            samples_per_client=150):
        """
        通过联邦学习训练收集良性客户端数据

        Args:
            num_benign_clients: 用于收集的良性客户端数量
            collection_rounds: 联邦学习训练轮数
            samples_per_client: 每个客户端的样本数（用于多样性）
        """
        print(f"📊 开始收集良性客户端数据...")
        print(f"   良性客户端数量: {num_benign_clients}")
        print(f"   联邦学习轮数: {collection_rounds}")
        print(f"   每客户端样本数: {samples_per_client}")

        # 1. 保存原始配置
        original_num_clients = self.config.num_clients
        original_num_malicious = self.config.num_malicious
        original_num_rounds = self.config.num_rounds

        # 2. 临时修改配置为纯良性环境
        self.config.num_clients = num_benign_clients
        self.config.num_malicious = 0  # 确保没有恶意客户端
        self.config.num_rounds = collection_rounds

        try:
            # 3. 准备数据
            print("\n🔄 初始化联邦学习环境...")
            train_loader, test_loader, trainset = get_cifar10_loaders(self.config)
            fed_dataset = FederatedDataset(trainset, self.config)

            # 4. 创建一个虚拟的攻击类（实际不会被使用）
            class DummyAttack:
                def __init__(self, config):
                    self.config = config

            # 5. 运行联邦学习
            print("\n🚀 开始联邦学习训练（纯良性）...")
            server = FederatedServer(fed_dataset, self.config, DummyAttack)

            # 记录训练开始时间
            start_time = time.time()

            # 执行联邦学习训练
            server.train()

            end_time = time.time()
            print(f"\n✅ 联邦学习完成，耗时: {(end_time - start_time) / 60:.1f}分钟")

            # 6. 评估全局模型性能（确保训练有效）
            from utils.metrics import evaluate_model
            global_model = ResNet20(self.config.num_classes)
            global_model.load_state_dict(server.global_model)
            global_model.to(self.config.device)

            accuracy = evaluate_model(global_model, test_loader, self.config.device)
            print(f"   全局模型准确率: {accuracy:.4f}")

            if accuracy < 0.5:
                print("⚠️ 警告：模型准确率较低，可能需要增加训练轮数")

            # 7. 收集所有客户端的最终模型
            print("\n📦 收集客户端模型...")
            client_models = []

            for client_id in range(num_benign_clients):
                # 获取客户端的最终模型
                client_model = ResNet20(self.config.num_classes)

                # 从全局模型开始，执行最后一轮本地训练以产生差异
                client_model.load_state_dict(server.global_model)
                client_model.to(self.device)

                # 对每个客户端进行额外的本地训练以增加多样性
                client = server.clients[client_id]
                optimizer = torch.optim.SGD(
                    client_model.parameters(),
                    lr=self.config.lr,
                    momentum=self.config.momentum,
                    weight_decay=self.config.weight_decay
                )

                client_model.train()
                for epoch in range(2):  # 额外训练2个epoch产生差异
                    for batch_idx, (data, target) in enumerate(client.dataloader):
                        if batch_idx >= 10:  # 限制批次数
                            break
                        data, target = data.to(self.device), target.to(self.device)
                        optimizer.zero_grad()
                        output = client_model(data)
                        loss = torch.nn.CrossEntropyLoss()(output, target)
                        loss.backward()
                        optimizer.step()

                client_models.append(client_model)

                if (client_id + 1) % 5 == 0:
                    print(f"   已收集 {client_id + 1}/{num_benign_clients} 个客户端模型")

            # 8. 提取激活序列
            print("\n🔍 提取激活序列特征...")
            all_sequences = []

            # 为每个客户端模型提取激活序列
            for i, model in enumerate(tqdm(client_models, desc="处理客户端模型")):
                model.eval()

                # 使用特征提取器提取序列
                sequences = self.extractor.extract_activation_sequences([model], test_loader)

                # sequences shape: [1, num_layers, feature_dim]
                # 我们需要为每个客户端生成多个样本
                client_sequence = sequences[0]  # 取出该模型的序列

                # 通过添加小的扰动生成多个样本
                for j in range(samples_per_client):
                    # 添加少量高斯噪声以增加样本多样性
                    noise_level = 0.01 * (j / samples_per_client)  # 递增的噪声水平
                    noisy_sequence = client_sequence + np.random.randn(*client_sequence.shape) * noise_level
                    all_sequences.append(noisy_sequence)

            # 9. 保存到HDF5文件
            print("\n💾 保存数据...")
            all_sequences = np.array(all_sequences)
            self._save_to_hdf5(all_sequences, num_benign_clients, samples_per_client)

            print(f"\n✅ 数据收集完成！")
            print(f"   总样本数: {len(all_sequences)}")
            print(f"   数据形状: {all_sequences.shape}")

            return self.save_dir / "benign_activations.h5"

        finally:
            # 10. 恢复原始配置
            self.config.num_clients = original_num_clients
            self.config.num_malicious = original_num_malicious
            self.config.num_rounds = original_num_rounds
            print("\n配置已恢复到原始值")

    def _save_to_hdf5(self, sequences, num_clients, samples_per_client):
        """保存激活序列到HDF5文件"""
        save_path = self.save_dir / "benign_activations1.h5"

        with h5py.File(save_path, 'w') as f:
            # 保存激活序列
            f.create_dataset('activations', data=sequences, dtype='float32')

            # 保存元数据
            f.attrs['num_clients'] = num_clients
            f.attrs['samples_per_client'] = samples_per_client
            f.attrs['total_samples'] = len(sequences)
            f.attrs['sequence_shape'] = sequences.shape[1:]  # [num_layers, feature_dim]
            f.attrs['selected_layers'] = self.config.selected_layers
            f.attrs['feature_dim'] = self.config.raw_feature_dim

            # 保存收集时间
            import datetime
            f.attrs['collection_time'] = datetime.datetime.now().isoformat()

        print(f"   数据已保存至: {save_path}")
        print(f"   文件大小: {save_path.stat().st_size / 1024 / 1024:.2f} MB")

    def load_collected_data(self):
        """加载收集的数据"""
        save_path = self.save_dir / "benign_activations.h5"

        if not save_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {save_path}")

        with h5py.File(save_path, 'r') as f:
            activations = f['activations'][:]
            metadata = dict(f.attrs)

        print(f"✅ 加载数据成功")
        print(f"   样本数: {metadata['total_samples']}")
        print(f"   数据形状: {activations.shape}")

        return activations, metadata


# 便捷函数
def collect_benign_data_simple(config=None):
    """简化的数据收集函数"""
    if config is None:
        config = Config()

    collector = BenignDataCollector(config)
    return collector.collect_benign_data()


if __name__ == "__main__":
    # 测试数据收集
    print("🧪 测试良性数据收集器...")

    config = Config()
    collector = BenignDataCollector(config)

    # 使用较小的参数进行测试
    data_path = collector.collect_benign_data(
        num_benign_clients=100,    # 减少客户端数量
        collection_rounds=50,      # 减少训练轮数
        samples_per_client=500      # 减少每客户端样本数
    )

    # 测试加载
    activations, metadata = collector.load_collected_data()
    print(f"\n测试完成！收集了 {len(activations)} 个样本")