# detection_service.py
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import json

from detection.transformer_detector import ActivationTransformer
from feature.feature_extractor import TransformerFeatureExtractor
from config import Config


class DetectionService:
    """在线检测服务"""

    def __init__(self, config, model_version=None):
        self.config = config
        self.device = torch.device(config.device)
        self.extractor = TransformerFeatureExtractor(config)

        # 加载检测器
        self.model_version = model_version
        self.detector = None
        self.threshold = None

        if model_version:
            self.load_detector(model_version)

    def load_detector(self, version):
        """加载指定版本的检测器"""
        model_dir = Path(self.config.results_dir) / "detector_models"
        model_path = model_dir / f"detector_v{version}.pth"

        checkpoint = torch.load(model_path, map_location=self.device)

        self.detector = ActivationTransformer(self.config).to(self.device)
        self.detector.load_state_dict(checkpoint['model_state_dict'])
        self.detector.eval()

        # 加载阈值（如果有）
        threshold_path = model_dir / f"detector_v{version}_threshold.json"
        if threshold_path.exists():
            with open(threshold_path, 'r') as f:
                self.threshold = json.load(f)['threshold']
        else:
            self.threshold = 0.178  # 默认阈值

        self.model_version = version
        print(f"✅ 加载检测器版本: {version}, 阈值: {self.threshold:.4f}")

    def detect_clients(self, client_models: Dict[int, torch.nn.Module]) -> Dict:
        """检测客户端是否为恶意

        Args:
            client_models: {client_id: model} 字典

        Returns:
            检测结果字典
        """
        if self.detector is None:
            raise RuntimeError("检测器未加载！")

        results = {
            'predictions': {},
            'anomaly_scores': {},
            'threshold': self.threshold
        }

        # 对每个客户端进行检测
        for client_id, model in client_models.items():
            # 提取激活序列
            activations = self._extract_client_activations(model)

            # 计算异常分数
            anomaly_score = self._compute_anomaly_score(activations)

            # 判断是否恶意
            is_malicious = anomaly_score > self.threshold

            results['predictions'][client_id] = is_malicious
            results['anomaly_scores'][client_id] = float(anomaly_score)

        return results

    def evaluate_detection(self, predictions: Dict[int, bool],
                           ground_truth: Dict[int, bool]) -> Dict[str, float]:
        """评估检测性能

        Args:
            predictions: 预测结果 {client_id: is_malicious}
            ground_truth: 真实标签 {client_id: is_malicious}

        Returns:
            性能指标
        """
        # 转换为数组
        y_true = []
        y_pred = []

        for client_id in predictions:
            y_true.append(ground_truth.get(client_id, False))
            y_pred.append(predictions[client_id])

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # 计算指标
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        # 基础指标
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        # FPR和FNR
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'fpr': fpr,
            'fnr': fnr,
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn)
        }

    def set_threshold(self, threshold: float):
        """设置检测阈值"""
        self.threshold = threshold

        # 保存阈值
        if self.model_version:
            model_dir = Path(self.config.results_dir) / "detector_models"
            threshold_path = model_dir / f"detector_v{self.model_version}_threshold.json"

            with open(threshold_path, 'w') as f:
                json.dump({'threshold': threshold}, f)

    def _extract_client_activations(self, model):
        """提取客户端模型的激活序列"""
        # 获取测试数据
        from data.loader import get_cifar10_loaders
        _, test_loader, _ = get_cifar10_loaders(self.config)

        # 使用特征提取器
        activations = self.extractor.extract_activation_sequences([model], test_loader)

        return activations

    def _compute_anomaly_score(self, activations):
        """计算异常分数"""
        # 转换为张量
        activations = torch.FloatTensor(activations).to(self.device)

        # 使用检测器计算异常分数
        with torch.no_grad():
            # 获取重构误差作为异常分数
            reconstructed = self.detector.reconstruct(activations)

            # 计算MSE作为异常分数
            anomaly_scores = torch.mean((activations - reconstructed) ** 2, dim=(1, 2))

            # 返回平均异常分数
            return torch.mean(anomaly_scores).item()
