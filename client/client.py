"""
Flower Client Implementation for One-Shot Federated Learning
"""

import flwr as fl
import torch
import numpy as np
from typing import Dict, List, Tuple
import logging
from collections import OrderedDict

from common.model import ResNet18CIFAR10
# Change this import to use relative path
from trainer import ClientTrainer

logger = logging.getLogger(__name__)


class CIFARClient(fl.client.NumPyClient):
    """
    Flower client for CIFAR-10 federated learning
    """

    def __init__(
            self,
            client_id: int,
            model: ResNet18CIFAR10,
            train_loader,
            val_loader,
            test_loader,
            device: torch.device,
            config: Dict
    ):
        """
        Initialize CIFAR client

        Args:
            client_id: Unique client identifier
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            device: Compute device
            config: Configuration dictionary
        """
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config

        # Create trainer
        self.trainer = ClientTrainer(model, device, config)

        # Training configuration
        training_config = config.get('training', {})
        self.local_epochs = training_config.get('local_epochs', 5)

        # Personalization configuration
        self.personalization_config = config.get('personalization', {})

        logger.info(f"Initialized Client {client_id}")
        logger.info(f"  Train samples: {len(train_loader.dataset)}")
        logger.info(f"  Val samples: {len(val_loader.dataset)}")
        logger.info(f"  Local epochs: {self.local_epochs}")

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """
        Get model parameters as NumPy arrays

        Args:
            config: Configuration from server

        Returns:
            List of model parameters as numpy arrays
        """
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: List[np.ndarray]):
        """
        Set model parameters from NumPy arrays

        Args:
            parameters: List of model parameters as numpy arrays
        """
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(
            self,
            parameters: List[np.ndarray],
            config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Train model on local data

        Args:
            parameters: Model parameters from server
            config: Configuration from server

        Returns:
            Tuple of (updated_parameters, num_examples, metrics)
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Client {self.client_id}: Starting local training")
        logger.info(f"{'=' * 60}")

        # Set model parameters
        self.set_parameters(parameters)

        # Train model
        train_metrics = self.trainer.train(
            self.train_loader,
            epochs=self.local_epochs,
            verbose=True
        )

        logger.info(f"Client {self.client_id} training completed:")
        logger.info(f"  Loss: {train_metrics['train_loss']:.4f}")
        logger.info(f"  Accuracy: {train_metrics['train_accuracy']:.2f}%")
        logger.info(f"  Samples: {train_metrics['num_examples']}")

        # Get updated parameters
        updated_parameters = self.get_parameters(config={})

        return updated_parameters, train_metrics['num_examples'], train_metrics

    def evaluate(
            self,
            parameters: List[np.ndarray],
            config: Dict
    ) -> Tuple[float, int, Dict]:
        """
        Evaluate model on local test data

        Args:
            parameters: Model parameters from server
            config: Configuration from server

        Returns:
            Tuple of (loss, num_examples, metrics)
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Client {self.client_id}: Starting evaluation")
        logger.info(f"{'=' * 60}")

        # Set model parameters
        self.set_parameters(parameters)

        # Check if personalization is enabled and should be performed
        if self.personalization_config.get('enabled', False):
            logger.info(f"Client {self.client_id}: Performing personalized fine-tuning...")
            self.trainer.personalized_fine_tune(
                self.train_loader,
                self.personalization_config,
                verbose=True
            )

        # Evaluate on test data
        loss, eval_metrics = self.trainer.evaluate(
            self.test_loader,
            verbose=True
        )

        logger.info(f"Client {self.client_id} evaluation completed:")
        logger.info(f"  Loss: {loss:.4f}")
        logger.info(f"  Accuracy: {eval_metrics['accuracy']:.2f}%")
        logger.info(f"  Samples: {eval_metrics['num_examples']}")

        # Log per-class accuracy
        if 'per_class_accuracy' in eval_metrics:
            logger.info("  Per-class accuracy:")
            for class_id, acc in eval_metrics['per_class_accuracy'].items():
                logger.info(f"    Class {class_id}: {acc:.2f}%")

            # Remove per_class_accuracy from metrics (not JSON serializable)
            per_class_acc = eval_metrics.pop('per_class_accuracy')
            eval_metrics['avg_per_class_accuracy'] = np.mean(list(per_class_acc.values()))

        return loss, eval_metrics['num_examples'], eval_metrics


def create_client(
        client_id: int,
        train_loader,
        val_loader,
        test_loader,
        config: Dict
) -> CIFARClient:
    """
    Factory function to create a Flower client

    Args:
        client_id: Client identifier
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        config: Configuration dictionary

    Returns:
        CIFARClient instance
    """
    # Create model
    model = ResNet18CIFAR10(
        pretrained=config.get('model', {}).get('pretrained', True),
        num_classes=config.get('model', {}).get('num_classes', 10),
        freeze_backbone=config.get('model', {}).get('freeze_backbone', False)
    )

    # Get device
    device_config = config.get('device', 'auto')
    if device_config == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_config)

    model = model.to(device)

    # Create client
    client = CIFARClient(
        client_id=client_id,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        config=config
    )

    return client


if __name__ == "__main__":
    # Test client creation
    import sys
    import os

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from common.data_loader import CIFAR10DataLoader
    from common.utils import load_config

    logging.basicConfig(level=logging.INFO)

    # Load config
    config = {
        'model': {'pretrained': True, 'num_classes': 10},
        'training': {'local_epochs': 1, 'batch_size': 64},
        'dataset': {'data_dir': './data', 'num_clients': 2},
        'device': 'auto',
        'seed': 42
    }

    # Create data
    data_loader = CIFAR10DataLoader(data_dir='./data')
    client_data = data_loader.partition_iid(num_clients=2)
    train_loader, val_loader = data_loader.get_dataloader(0, client_data)
    test_loader = data_loader.get_test_loader()

    # Create client
    client = create_client(0, train_loader, val_loader, test_loader, config)
    print(f"Client created successfully with {len(train_loader.dataset)} training samples")