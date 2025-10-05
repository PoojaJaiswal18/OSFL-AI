"""
ResNet18 Model with Transfer Learning for CIFAR-10
Pretrained on ImageNet, adapted for 10-class classification
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class ResNet18CIFAR10(nn.Module):
    """
    ResNet18 adapted for CIFAR-10 classification with transfer learning
    """

    def __init__(self, pretrained: bool = True, num_classes: int = 10,
                 freeze_backbone: bool = False):
        """
        Initialize ResNet18 model

        Args:
            pretrained: Load ImageNet pretrained weights
            num_classes: Number of output classes (10 for CIFAR-10)
            freeze_backbone: Freeze backbone layers for feature extraction
        """
        super(ResNet18CIFAR10, self).__init__()

        # Load pretrained ResNet18
        self.model = models.resnet18(pretrained=pretrained)

        # Modify first conv layer for CIFAR-10 (32x32) instead of ImageNet (224x224)
        self.model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.model.maxpool = nn.Identity()  # Remove maxpool for small images

        # Replace final fully connected layer
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)

        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()

        logger.info(f"Initialized ResNet18 (pretrained={pretrained}, "
                    f"freeze_backbone={freeze_backbone})")

    def _freeze_backbone(self):
        """Freeze all layers except the final FC layer"""
        for name, param in self.model.named_parameters():
            if 'fc' not in name:
                param.requires_grad = False
        logger.info("Froze backbone layers (only FC trainable)")

    def unfreeze_all(self):
        """Unfreeze all layers for fine-tuning"""
        for param in self.model.parameters():
            param.requires_grad = True
        logger.info("Unfroze all layers")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.model(x)

    def get_parameters(self) -> List[torch.Tensor]:
        """Get model parameters as list of tensors"""
        return [val.cpu().numpy() for _, val in self.state_dict().items()]

    def set_parameters(self, parameters: List[torch.Tensor]):
        """Set model parameters from list of tensors"""
        params_dict = zip(self.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.load_state_dict(state_dict, strict=True)

    def get_trainable_params_count(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params_count(self) -> int:
        """Count total parameters"""
        return sum(p.numel() for p in self.parameters())


def create_model(config: Dict) -> ResNet18CIFAR10:
    """
    Factory function to create model from config

    Args:
        config: Configuration dictionary

    Returns:
        ResNet18CIFAR10 model instance
    """
    model_config = config.get('model', {})

    model = ResNet18CIFAR10(
        pretrained=model_config.get('pretrained', True),
        num_classes=model_config.get('num_classes', 10),
        freeze_backbone=model_config.get('freeze_backbone', False)
    )

    trainable_params = model.get_trainable_params_count()
    total_params = model.get_total_params_count()

    logger.info(f"Model created: {trainable_params:,} trainable / "
                f"{total_params:,} total parameters")

    return model


def get_model_size_mb(model: nn.Module) -> float:
    """
    Calculate model size in MB

    Args:
        model: PyTorch model

    Returns:
        Model size in megabytes
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_mb = (param_size + buffer_size) / 1024 ** 2
    return size_mb


if __name__ == "__main__":
    # Test model creation
    logging.basicConfig(level=logging.INFO)

    model = ResNet18CIFAR10(pretrained=True)
    print(f"Model size: {get_model_size_mb(model):.2f} MB")

    # Test forward pass
    dummy_input = torch.randn(1, 3, 32, 32)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")

    # Test parameter extraction
    params = model.get_parameters()
    print(f"Number of parameter arrays: {len(params)}")