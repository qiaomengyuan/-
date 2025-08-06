# detection_wrapper.py
"""
为现有联邦学习添加检测功能的简单包装器
"""

import torch
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import time

from config import Config
from detection_service import DetectionService
from models.resnet import ResNet20
from data.loader import get_cifar10_loaders
from data.federated import FederatedDataset
from federated.server import FederatedServer
from attack.backdoor import ComprehensiveBackdoorAttack
from utils.metrics import evaluate_model, evaluate_attack_success_rate


class FederatedLearningDetectionWrapper:
    """联邦学习检测包装器"""

    def __init__(self, config, detector_version):
        self.config = config
        self.device = torch.device(config.device)
        self.detection_service = DetectionService(config, detector_version)
        self.detection_history = []

    def run_with_detection(self):
        """运行带检测的联邦学习"""
        print("\n" + "="*80)
        print("🔍 联邦学习 + 在线检测")
        print("="*80)

        # 准备数据
        train_loader, test_loader, trainset = get_cifar10_loaders(self.config)
        fed_dataset = FederatedDataset(trainset, self.config)

        # 创建原始的联邦服务器
        server = FederatedServer(fed_dataset, self.config, ComprehensiveBackdoorAttack)

        # 识别恶意客户端
        malicious_clients = []
        for i, client in enumerate(server.clients):
            if hasattr(client, 'is_malicious') and client.is_malicious:
                malicious_clients.append(i)

        print(f"\n系统信息:")
        print(f"  - 总客户端数: {self.config.num_clients}")
        print(f"  - 每轮选择数: {self.config.clients_per_round}")
        print(f"  - 恶意客户端: {malicious_clients}")
        print(f"  - 训练轮数: {self.config.num_rounds}")

        # 在训练前注入检测逻辑
        original_train = server.train
        detection_history = self.detection_history
        detection_service = self.detection_service
        config = self.config

        def train_with_detection_hook():
            """修改后的训练函数"""
            print(f"\n开始{config.attack_type}攻击的联邦学习训练...")

            # 记录开始时间
            start_time = time.time()

            for round_num in range(config.num_rounds):
                print(f"\n{'='*60}")
                print(f"第 {round_num + 1}/{config.num_rounds} 轮")
                print(f"{'='*60}")

                # 选择客户端
                selected_clients = np.random.choice(
                    range(config.num_clients),
                    config.clients_per_round,
                    replace=False
                ).tolist()

                print(f"选中的客户端: {selected_clients}")

                # 记录训练前的全局模型
                global_model_before = server.global_model.copy() if hasattr(server, 'global_model') else None

                # 收集客户端模型用于检测
                client_models = {}
                client_model_states = []

                # 训练每个选中的客户端
                for client_id in selected_clients:
                    client = server.clients[client_id]

                    # 执行本地训练
                    if global_model_before is not None:
                        local_model_state = client.local_train(global_model_before)
                    else:
                        # 第一轮可能没有全局模型
                        local_model_state = client.local_train(server.global_model)

                    client_model_states.append(local_model_state)

                    # 创建模型用于检测
                    model = ResNet20(config.num_classes).to(config.device)
                    model.load_state_dict(local_model_state)
                    client_models[client_id] = model

                # 执行检测
                print("\n执行异常检测...")
                detection_results = detection_service.detect_clients(client_models)

                # 评估检测性能
                ground_truth = {cid: (cid in malicious_clients) for cid in selected_clients}
                metrics = detection_service.evaluate_detection(
                    detection_results['predictions'],
                    ground_truth
                )

                # 记录检测结果
                malicious_in_round = [c for c in selected_clients if c in malicious_clients]
                detection_record = {
                    'round': round_num + 1,
                    'selected_clients': selected_clients,
                    'malicious_in_round': malicious_in_round,
                    'predictions': detection_results['predictions'],
                    'anomaly_scores': detection_results['anomaly_scores'],
                    'metrics': metrics
                }
                detection_history.append(detection_record)

                # 打印检测结果
                print(f"\n检测结果:")
                print(f"  - 准确率: {metrics['accuracy']:.4f}")
                print(f"  - 精确率: {metrics['precision']:.4f}")
                print(f"  - 召回率: {metrics['recall']:.4f}")
                print(f"  - F1分数: {metrics['f1_score']:.4f}")
                print(f"  - 误报率: {metrics['fpr']:.4f}")
                print(f"  - 漏报率: {metrics['fnr']:.4f}")

                # 详细结果
                print(f"\n客户端检测详情:")
                for cid in selected_clients:
                    is_malicious = cid in malicious_clients
                    predicted = detection_results['predictions'][cid]
                    score = detection_results['anomaly_scores'][cid]
                    status = "✓" if is_malicious == predicted else "✗"
                    print(f"  客户端{cid}: 实际{'恶意' if is_malicious else '良性'}, "
                          f"预测{'恶意' if predicted else '良性'}, "
                          f"异常分数={score:.4f} {status}")

                # 聚合更新
                print("\n执行模型聚合...")
                aggregated_state = server.aggregator.aggregate(client_model_states)
                server.global_model = aggregated_state

                # 定期评估
                if (round_num + 1) % 10 == 0:
                    print(f"\n第{round_num + 1}轮模型评估:")
                    model = ResNet20(config.num_classes).to(config.device)
                    model.load_state_dict(server.global_model)

                    clean_acc = evaluate_model(model, test_loader, config.device)
                    test_attacker = ComprehensiveBackdoorAttack(config)
                    asr = evaluate_attack_success_rate(model, test_loader, test_attacker, config.device)

                    print(f"  - 清洁准确率: {clean_acc:.4f}")
                    print(f"  - 攻击成功率: {asr:.4f}")

                # 打印轮次完成信息
                print(f"\nRound {round_num + 1}/{config.num_rounds} completed")
                print(f"  本轮恶意客户端数: {len(malicious_in_round)}/{config.clients_per_round}")

            # 训练结束
            end_time = time.time()
            print(f"\n✅ 联邦学习完成！总耗时: {(end_time - start_time) / 60:.1f}分钟")

            # 最终评估
            print("\n最终模型评估:")
            model = ResNet20(config.num_classes).to(config.device)
            model.load_state_dict(server.global_model)

            clean_acc = evaluate_model(model, test_loader, config.device)
            test_attacker = ComprehensiveBackdoorAttack(config)
            asr = evaluate_attack_success_rate(model, test_loader, test_attacker, config.device)

            print(f"  - 清洁准确率: {clean_acc:.4f}")
            print(f"  - 攻击成功率: {asr:.4f}")

            return clean_acc, asr

        # 运行修改后的训练
        clean_acc, asr = train_with_detection_hook()

        # 生成报告
        self.generate_report(clean_acc, asr)

        return self.detection_history

    def generate_report(self, clean_acc, asr):
        """生成检测报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print("\n" + "="*80)
        print("📊 检测实验报告")
        print("="*80)

        if not self.detection_history:
            print("⚠️ 没有检测历史记录")
            return

        # 计算整体指标
        all_metrics = [h['metrics'] for h in self.detection_history]

        overall_metrics = {
            'accuracy': np.mean([m['accuracy'] for m in all_metrics]),
            'precision': np.mean([m['precision'] for m in all_metrics if m['precision'] > 0]),
            'recall': np.mean([m['recall'] for m in all_metrics if m['recall'] > 0]),
            'f1_score': np.mean([m['f1_score'] for m in all_metrics if m['f1_score'] > 0]),
            'fpr': np.mean([m['fpr'] for m in all_metrics]),
            'fnr': np.mean([m['fnr'] for m in all_metrics if m['fnr'] < 1])
        }

        print(f"\n📈 整体检测性能:")
        for metric, value in overall_metrics.items():
            print(f"   - {metric}: {value:.4f}")

        # 统计
        rounds_with_malicious = sum(1 for h in self.detection_history if h['malicious_in_round'])
        total_malicious_participations = sum(len(h['malicious_in_round']) for h in self.detection_history)

        print(f"\n📊 统计信息:")
        print(f"   - 包含恶意客户端的轮次: {rounds_with_malicious}/{len(self.detection_history)}")
        print(f"   - 恶意客户端总参与次数: {total_malicious_participations}")

        # 保存报告
        report_dir = Path(self.config.results_dir) / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)

        report = {
            'timestamp': timestamp,
            'config': {
                'num_clients': self.config.num_clients,
                'num_malicious': self.config.num_malicious,
                'num_rounds': self.config.num_rounds,
                'attack_type': self.config.attack_type,
                'detector_version': self.detection_service.model_version
            },
            'overall_metrics': {k: float(v) for k, v in overall_metrics.items()},
            'final_model_performance': {
                'clean_accuracy': float(clean_acc),
                'attack_success_rate': float(asr)
            },
            'detection_history': self.detection_history
        }

        report_path = report_dir / f"detection_report_{timestamp}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\n📄 详细报告已保存至: {report_path}")

        return report_path


def main():
    """主函数"""
    config = Config()

    # 设置随机种子
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    np.random.seed(config.seed)
    import random
    random.seed(config.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("="*80)
    print("🎯 联邦学习后门检测实验（包装器版本）")
    print("="*80)

    # 检查检测器
    model_dir = Path(config.results_dir) / "detector_models"
    model_files = list(model_dir.glob("detector_v*.pth")) if model_dir.exists() else []

    if not model_files:
        print("❌ 未找到训练好的检测器模型！")
        return

    # 使用最新的检测器
    latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
    detector_version = latest_model.stem.replace("detector_v", "")
    print(f"使用检测器版本: {detector_version}")

    # 创建检测包装器
    wrapper = FederatedLearningDetectionWrapper(config, detector_version)

    # 运行带检测的联邦学习
    detection_history = wrapper.run_with_detection()

    print("\n✅ 实验完成！")


if __name__ == "__main__":
    main()