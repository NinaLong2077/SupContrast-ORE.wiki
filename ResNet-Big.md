# ResNet Big

## Introduction
This Python script implements a variant of ResNet, a deep neural network architecture originally introduced in the paper:

**Title:** Deep Residual Learning for Image Recognition  
**Authors:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun  
**Link:** [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)

This script provides an implementation of a ResNet with adaptations from the original codebase available [here](https://github.com/bearpaw/pytorch-classification).

## Structure

### BasicBlock
- `BasicBlock` is a building block for the ResNet architecture.
- It consists of two 3x3 convolutional layers followed by batch normalization.
- The block also includes a shortcut connection for identity mapping.
- This block is used in smaller ResNet architectures.

### Bottleneck
- `Bottleneck` is another building block for ResNet, primarily used in deeper architectures.
- It comprises three convolutional layers: 1x1, 3x3, and 1x1, followed by batch normalization.
- Similar to `BasicBlock`, it includes a shortcut connection.

### ResNet
- `ResNet` is the main architecture class, which assembles the blocks and forms the entire network.
- It consists of multiple layers of BasicBlocks or Bottlenecks depending on the architecture type.

### ResNet Architectures
- The script provides several predefined ResNet architectures such as `resnet18`, `resnet34`, `resnet50`, and `resnet101`, each with different layer configurations.

### LinearBatchNorm
- `LinearBatchNorm` is a module for implementing Batch Normalization along one dimension, used for synchronization purposes.

### SupConResNet
- `SupConResNet` is a class combining the backbone (ResNet) with a projection head for contrastive learning.

### SupCEResNet
- `SupCEResNet` is a class combining the encoder (ResNet) with a classifier for supervised learning.

### LinearClassifier
- `LinearClassifier` is a standalone linear classifier.

## Usage
You can use this script to create and train various ResNet architectures for tasks such as image classification and feature extraction.

```python
# Import the script
from resnet_big import resnet50, SupConResNet, SupCEResNet, LinearClassifier

# Example usage of resnet50
model = resnet50()

# Example usage of SupConResNet
sup_con_model = SupConResNet(name='resnet50', head='mlp', feat_dim=128)

# Example usage of SupCEResNet
sup_ce_model = SupCEResNet(name='resnet50', num_classes=10)

# Example usage of LinearClassifier
linear_classifier = LinearClassifier(name='resnet50', num_classes=10)
```

## Dependencies
- Python
- PyTorch
