"""
Training logic for federated learning clients
Handles local training, evaluation, and personalization
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Optional
import logging
from tqdm import tqdm

from common.utils import AverageMeter, compute_accuracy, compute_per_class_accuracy

logger = logging.getLogger(__name__)


class ClientTrainer:
    """
    Handles training and evaluation for a federated learning client
    """

    def __init__(
            self,
            model: nn.Module,
            device: torch.device,
            config: Dict
    ):
        """
        Initialize client trainer

        Args:
            model: PyTorch model
            device: Compute device
            config: Configuration dictionary
        """
        self.model = model
        self.device = device
        self.config = config

        training_config = config.get('training', {})
        self.learning_rate = training_config.get('learning_rate', 0.001)
        self.momentum = training_config.get('momentum', 0.9)
        self.weight_decay = training_config.get('weight_decay', 0.0005)

        # Setup optimizer
        self.optimizer = self._create_optimizer(training_config)

        # Setup loss function
        self.criterion = nn.CrossEntropyLoss()

        logger.info("Initialized ClientTrainer")

    def _create_optimizer(self, training_config: Dict) -> optim.Optimizer:
        """Create optimizer based on configuration"""
        optimizer_type = training_config.get('optimizer', 'sgd').lower()

        if optimizer_type == 'sgd':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=self.momentum,
                weight_decay=self.weight_decay
            )
        elif optimizer_type == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

        return optimizer

    def _create_scheduler(self, training_config: Dict, optimizer: optim.Optimizer):
        """Create learning rate scheduler"""
        scheduler_config = training_config.get('scheduler', {})
        scheduler_type = scheduler_config.get('type', 'none').lower()

        if scheduler_type == 'step':
            step_size = scheduler_config.get('step_size', 10)
            gamma = scheduler_config.get('gamma', 0.1)
            return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type == 'cosine':
            epochs = training_config.get('local_epochs', 5)
            return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        else:
            return None

    def train(
            self,
            train_loader: DataLoader,
            epochs: int,
            verbose: bool = True
    ) -> Dict[str, float]:
        """
        Train model on client data

        Args:
            train_loader: Training data loader
            epochs: Number of training epochs
            verbose: Whether to show progress bar

        Returns:
            Dictionary containing training metrics
        """
        self.model.train()
        self.model.to(self.device)

        # Create scheduler
        scheduler = self._create_scheduler(
            self.config.get('training', {}),
            self.optimizer
        )

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(epochs):
            epoch_loss = AverageMeter()
            epoch_acc = AverageMeter()

            # Progress bar
            pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs}',
                        disable=not verbose, leave=False)

            for batch_idx, (data, target) in enumerate(pbar):
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)

                # Backward pass
                loss.backward()
                self.optimizer.step()

                # Compute accuracy
                acc = compute_accuracy(output, target)

                # Update meters
                batch_size = data.size(0)
                epoch_loss.update(loss.item(), batch_size)
                epoch_acc.update(acc, batch_size)

                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{epoch_loss.avg:.4f}',
                    'acc': f'{epoch_acc.avg:.2f}%'
                })

                total_loss += loss.item() * batch_size
                total_correct += (output.argmax(1) == target).sum().item()
                total_samples += batch_size

            # Step scheduler
            if scheduler is not None:
                scheduler.step()

            if verbose:
                logger.info(f"Epoch {epoch + 1}/{epochs} - "
                            f"Loss: {epoch_loss.avg:.4f}, "
                            f"Acc: {epoch_acc.avg:.2f}%")

        # Compute final metrics
        avg_loss = total_loss / total_samples
        avg_acc = 100.0 * total_correct / total_samples

        metrics = {
            'train_loss': avg_loss,
            'train_accuracy': avg_acc,
            'num_examples': total_samples
        }

        return metrics

    def evaluate(
            self,
            test_loader: DataLoader,
            verbose: bool = True
    ) -> Tuple[float, Dict[str, float]]:
        """
        Evaluate model on test data

        Args:
            test_loader: Test data loader
            verbose: Whether to show progress

        Returns:
            Tuple of (loss, metrics_dict)
        """
        self.model.eval()
        self.model.to(self.device)

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        all_outputs = []
        all_targets = []

        with torch.no_grad():
            pbar = tqdm(test_loader, desc='Evaluating',
                        disable=not verbose, leave=False)

            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                output = self.model(data)
                loss = self.criterion(output, target)

                # Accumulate metrics
                batch_size = data.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (output.argmax(1) == target).sum().item()
                total_samples += batch_size

                # Store for per-class accuracy
                all_outputs.append(output.cpu())
                all_targets.append(target.cpu())

        # Compute metrics
        avg_loss = total_loss / total_samples
        avg_acc = 100.0 * total_correct / total_samples

        # Compute per-class accuracy
        all_outputs = torch.cat(all_outputs, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        per_class_acc = compute_per_class_accuracy(all_outputs, all_targets)

        metrics = {
            'loss': avg_loss,
            'accuracy': avg_acc,
            'num_examples': total_samples,
            'per_class_accuracy': per_class_acc
        }

        if verbose:
            logger.info(f"Evaluation - Loss: {avg_loss:.4f}, Acc: {avg_acc:.2f}%")

        return avg_loss, metrics

    def personalized_fine_tune(
            self,
            train_loader: DataLoader,
            personalization_config: Dict,
            verbose: bool = True
    ) -> Dict[str, float]:
        """
        Perform personalized fine-tuning after global aggregation

        Args:
            train_loader: Training data loader
            personalization_config: Personalization configuration
            verbose: Whether to show progress

        Returns:
            Dictionary containing fine-tuning metrics
        """
        if not personalization_config.get('enabled', False):
            logger.info("Personalization is disabled")
            return {}

        logger.info("Starting personalized fine-tuning...")

        # Get personalization parameters
        fine_tune_epochs = personalization_config.get('fine_tune_epochs', 3)
        fine_tune_lr = personalization_config.get('fine_tune_lr', 0.0001)
        layers_to_tune = personalization_config.get('layers_to_fine_tune', ['fc'])

        # Freeze/unfreeze layers
        if 'all' not in layers_to_tune:
            # Freeze all layers first
            for param in self.model.parameters():
                param.requires_grad = False

            # Unfreeze specified layers
            for name, param in self.model.named_parameters():
                for layer_name in layers_to_tune:
                    if layer_name in name:
                        param.requires_grad = True
                        break

            trainable_params = sum(p.numel() for p in self.model.parameters()
                                   if p.requires_grad)
            logger.info(f"Fine-tuning {trainable_params:,} parameters in {layers_to_tune}")
        else:
            # Unfreeze all layers
            for param in self.model.parameters():
                param.requires_grad = True
            logger.info("Fine-tuning all parameters")

        # Create optimizer for fine-tuning
        fine_tune_optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=fine_tune_lr
        )

        # Store original optimizer
        original_optimizer = self.optimizer
        self.optimizer = fine_tune_optimizer

        # Fine-tune
        metrics = self.train(train_loader, fine_tune_epochs, verbose=verbose)

        # Restore original optimizer
        self.optimizer = original_optimizer

        # Unfreeze all parameters for future federated rounds
        for param in self.model.parameters():
            param.requires_grad = True

        logger.info("Personalized fine-tuning completed")
        return metrics


class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        """
        Initialize early stopping

        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop

        Args:
            val_loss: Current validation loss

        Returns:
            True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

        return self.early_stop


if __name__ == "__main__":
    # Test trainer
    import sys
    import os

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from common.model import ResNet18CIFAR10
    from common.data_loader import CIFAR10DataLoader

    logging.basicConfig(level=logging.INFO)

    # Create model
    model = ResNet18CIFAR10(pretrained=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create data
    data_loader = CIFAR10DataLoader(data_dir='./data')
    client_data = data_loader.partition_iid(num_clients=2)
    train_loader, val_loader = data_loader.get_dataloader(
        0, client_data, batch_size=64
    )

    # Create trainer
    config = {
        'training': {
            'local_epochs': 1,
            'learning_rate': 0.001,
            'optimizer': 'sgd'
        }
    }

    trainer = ClientTrainer(model, device, config)

    # Test training
    metrics = trainer.train(train_loader, epochs=1)
    print(f"Training metrics: {metrics}")

    # Test evaluation
    loss, eval_metrics = trainer.evaluate(val_loader)
    print(f"Evaluation metrics: {eval_metrics}")