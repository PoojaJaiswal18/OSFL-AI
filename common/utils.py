"""
Utility functions for One-Shot Federated Learning
"""

import torch
import torch.nn as nn
import numpy as np
import yaml
import logging
import os
import random
from typing import Dict, List, Tuple, Any
from pathlib import Path
import json
from datetime import datetime

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML file

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded configuration from {config_path}")
    return config


def set_seed(seed: int):
    """
    Set random seed for reproducibility

    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    logger.info(f"Set random seed to {seed}")


def get_device(config: Dict) -> torch.device:
    """
    Get compute device based on configuration

    Args:
        config: Configuration dictionary

    Returns:
        torch.device
    """
    device_config = config.get('device', 'auto')

    if device_config == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_config)

    logger.info(f"Using device: {device}")
    return device


def setup_logging(config: Dict) -> Tuple[str, str]:
    """
    Setup logging directories and configuration

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (log_dir, checkpoint_dir)
    """
    log_config = config.get('logging', {})

    # Create directories
    log_dir = log_config.get('log_dir', './logs')
    checkpoint_dir = log_config.get('checkpoint_dir', './checkpoints')

    Path(log_dir).mkdir(parents=True, exist_ok=True)
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Setup file logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'training_{timestamp}.log')

    logging.basicConfig(
        level=logging.INFO if log_config.get('verbose', True) else logging.WARNING,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    logger.info(f"Logging to {log_file}")
    logger.info(f"Checkpoints will be saved to {checkpoint_dir}")

    return log_dir, checkpoint_dir


def save_checkpoint(model: nn.Module, path: str, metadata: Dict = None):
    """
    Save model checkpoint

    Args:
        model: PyTorch model
        path: Save path
        metadata: Additional metadata to save
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'metadata': metadata or {}
    }
    torch.save(checkpoint, path)
    logger.info(f"Saved checkpoint to {path}")


def load_checkpoint(model: nn.Module, path: str) -> Dict:
    """
    Load model checkpoint

    Args:
        model: PyTorch model
        path: Checkpoint path

    Returns:
        Metadata dictionary
    """
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"Loaded checkpoint from {path}")
    return checkpoint.get('metadata', {})


def compute_accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute classification accuracy

    Args:
        outputs: Model outputs (logits)
        targets: Ground truth labels

    Returns:
        Accuracy as percentage
    """
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == targets).sum().item()
    total = targets.size(0)
    return 100.0 * correct / total


def compute_per_class_accuracy(outputs: torch.Tensor, targets: torch.Tensor,
                               num_classes: int = 10) -> Dict[int, float]:
    """
    Compute per-class accuracy

    Args:
        outputs: Model outputs (logits)
        targets: Ground truth labels
        num_classes: Number of classes

    Returns:
        Dictionary mapping class_id to accuracy
    """
    _, predicted = torch.max(outputs, 1)

    per_class_acc = {}
    for c in range(num_classes):
        mask = targets == c
        if mask.sum() > 0:
            correct = (predicted[mask] == targets[mask]).sum().item()
            per_class_acc[c] = 100.0 * correct / mask.sum().item()
        else:
            per_class_acc[c] = 0.0

    return per_class_acc


def compute_fairness_metrics(client_accuracies: List[float]) -> Dict[str, float]:
    """
    Compute fairness metrics across clients

    Args:
        client_accuracies: List of accuracy values for each client

    Returns:
        Dictionary of fairness metrics
    """
    accuracies = np.array(client_accuracies)

    metrics = {
        'mean_accuracy': float(np.mean(accuracies)),
        'std_accuracy': float(np.std(accuracies)),
        'min_accuracy': float(np.min(accuracies)),
        'max_accuracy': float(np.max(accuracies)),
        'accuracy_range': float(np.max(accuracies) - np.min(accuracies))
    }

    return metrics


def save_metrics(metrics: Dict, path: str):
    """
    Save metrics to JSON file

    Args:
        metrics: Metrics dictionary
        path: Save path
    """
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to {path}")


def load_metrics(path: str) -> Dict:
    """
    Load metrics from JSON file

    Args:
        path: Path to metrics file

    Returns:
        Metrics dictionary
    """
    with open(path, 'r') as f:
        metrics = json.load(f)
    logger.info(f"Loaded metrics from {path}")
    return metrics


def print_training_summary(metrics: Dict):
    """
    Print training summary in a formatted way

    Args:
        metrics: Dictionary containing training metrics
    """
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:30s}: {value:.4f}")
        elif isinstance(value, dict):
            print(f"\n{key}:")
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, float):
                    print(f"  {sub_key:28s}: {sub_value:.4f}")
                else:
                    print(f"  {sub_key:28s}: {sub_value}")
        else:
            print(f"{key:30s}: {value}")

    print("=" * 60 + "\n")


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MetricsTracker:
    """Track and store metrics over training"""

    def __init__(self):
        self.metrics = {}

    def update(self, key: str, value: float, step: int = None):
        """Update a metric"""
        if key not in self.metrics:
            self.metrics[key] = {'values': [], 'steps': []}

        self.metrics[key]['values'].append(value)
        if step is not None:
            self.metrics[key]['steps'].append(step)

    def get_latest(self, key: str) -> float:
        """Get latest value for a metric"""
        if key in self.metrics and len(self.metrics[key]['values']) > 0:
            return self.metrics[key]['values'][-1]
        return None

    def get_all(self, key: str) -> List[float]:
        """Get all values for a metric"""
        if key in self.metrics:
            return self.metrics[key]['values']
        return []

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return self.metrics

    def save(self, path: str):
        """Save metrics to file"""
        save_metrics(self.metrics, path)


if __name__ == "__main__":
    # Test utilities
    logging.basicConfig(level=logging.INFO)

    # Test config loading
    config = {
        'device': 'auto',
        'seed': 42,
        'logging': {
            'log_dir': './logs',
            'checkpoint_dir': './checkpoints',
            'verbose': True
        }
    }

    set_seed(config['seed'])
    device = get_device(config)

    # Test metrics tracker
    tracker = MetricsTracker()
    tracker.update('loss', 0.5, step=1)
    tracker.update('accuracy', 85.3, step=1)
    print(f"Latest accuracy: {tracker.get_latest('accuracy')}")

    # Test fairness metrics
    client_accs = [85.2, 87.1, 83.4, 86.0]
    fairness = compute_fairness_metrics(client_accs)
    print(f"Fairness metrics: {fairness}")