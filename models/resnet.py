# =============================================================================
# models/resnet.py   resnet20模型  激活值捕获
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet20(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 16
        self.activations = {}

        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(BasicBlock, 16, 3, 1)
        self.layer2 = self._make_layer(BasicBlock, 32, 3, 2)
        self.layer3 = self._make_layer(BasicBlock, 64, 3, 2)
        self.linear = nn.Linear(64, num_classes)

        self._register_hooks()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _register_hooks(self):
        def get_activation(name):
            def hook(model, input, output):
                self.activations[name] = output.detach()

            return hook

        # 注册增强版本的6层后端语义特征
        self.layer2[1].register_forward_hook(get_activation('layer2_1'))  # layer2中间block
        self.layer2[2].register_forward_hook(get_activation('layer2_2'))  # layer2最后block
        self.layer3[0].register_forward_hook(get_activation('layer3_0'))  # layer3第一block
        self.layer3[1].register_forward_hook(get_activation('layer3_1'))  # layer3中间block
        self.layer3[2].register_forward_hook(get_activation('layer3_2'))  # layer3最后block

        # 为pre_linear添加特殊hook
        def pre_linear_hook(model, input, output):
            # 捕获linear层的输入，这是全局平均池化后的64维特征
            self.activations['pre_linear'] = input[0].detach()

        self.linear.register_forward_hook(pre_linear_hook)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)  # 这里的out就是pre_linear特征
        return self.linear(out)

    def get_activations(self):
        return self.activations
