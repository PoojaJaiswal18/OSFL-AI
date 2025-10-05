"""
CIFAR-10 Data Loading and Partitioning for Federated Learning
Supports IID and various Non-IID distributions
"""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class CIFAR10DataLoader:
    """
    CIFAR-10 data loader with support for federated partitioning
    """

    def __init__(self, data_dir: str = "./data", seed: int = 42):
        """
        Initialize CIFAR-10 data loader

        Args:
            data_dir: Directory to store/load CIFAR-10 data
            seed: Random seed for reproducibility
        """
        self.data_dir = data_dir
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)

        # CIFAR-10 normalization values
        self.mean = [0.4914, 0.4822, 0.4465]
        self.std = [0.2470, 0.2435, 0.2616]

        self._load_datasets()

    def _load_datasets(self):
        """Load CIFAR-10 train and test datasets"""

        # Training transforms with augmentation
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
        ])

        # Test transforms without augmentation
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
        ])

        # Download and load datasets
        self.train_dataset = datasets.CIFAR10(
            root=self.data_dir,
            train=True,
            download=True,
            transform=train_transform
        )

        self.test_dataset = datasets.CIFAR10(
            root=self.data_dir,
            train=False,
            download=True,
            transform=test_transform
        )

        logger.info(f"Loaded CIFAR-10: {len(self.train_dataset)} train, "
                    f"{len(self.test_dataset)} test samples")

    def partition_iid(self, num_clients: int) -> Dict[int, List[int]]:
        """
        Partition data in IID manner

        Args:
            num_clients: Number of clients

        Returns:
            Dictionary mapping client_id to list of sample indices
        """
        num_samples = len(self.train_dataset)
        indices = np.random.permutation(num_samples)

        client_data = {}
        samples_per_client = num_samples // num_clients

        for i in range(num_clients):
            start = i * samples_per_client
            end = start + samples_per_client if i < num_clients - 1 else num_samples
            client_data[i] = indices[start:end].tolist()

        logger.info(f"IID partition: {num_clients} clients, "
                    f"~{samples_per_client} samples each")
        return client_data

    def partition_non_iid_dirichlet(self, num_clients: int,
                                    alpha: float = 0.5) -> Dict[int, List[int]]:
        """
        Partition data using Dirichlet distribution for Non-IID
        Lower alpha = more non-IID

        Args:
            num_clients: Number of clients
            alpha: Dirichlet concentration parameter

        Returns:
            Dictionary mapping client_id to list of sample indices
        """
        num_classes = 10
        targets = np.array(self.train_dataset.targets)

        # Group indices by class
        class_indices = [np.where(targets == i)[0] for i in range(num_classes)]

        client_data = {i: [] for i in range(num_clients)}

        # For each class, distribute samples across clients using Dirichlet
        for c_idx in class_indices:
            np.random.shuffle(c_idx)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = (np.cumsum(proportions) * len(c_idx)).astype(int)[:-1]

            client_splits = np.split(c_idx, proportions)
            for client_id, split in enumerate(client_splits):
                client_data[client_id].extend(split.tolist())

        # Shuffle each client's data
        for client_id in client_data:
            np.random.shuffle(client_data[client_id])

        logger.info(f"Non-IID Dirichlet partition (alpha={alpha}): "
                    f"{num_clients} clients")
        self._log_partition_stats(client_data, targets)
        return client_data

    def partition_non_iid_class_based(self, num_clients: int,
                                      classes_per_client: int = 2) -> Dict[int, List[int]]:
        """
        Partition data by assigning specific classes to each client

        Args:
            num_clients: Number of clients
            classes_per_client: Number of classes per client (1 or 2)

        Returns:
            Dictionary mapping client_id to list of sample indices
        """
        num_classes = 10
        targets = np.array(self.train_dataset.targets)

        # Group indices by class
        class_indices = [np.where(targets == i)[0] for i in range(num_classes)]

        client_data = {i: [] for i in range(num_clients)}

        # Assign classes to clients
        class_assignments = []
        for i in range(num_clients):
            # Select classes for this client
            start_class = (i * classes_per_client) % num_classes
            assigned_classes = [(start_class + j) % num_classes
                                for j in range(classes_per_client)]
            class_assignments.append(assigned_classes)

            # Add samples from assigned classes
            for cls in assigned_classes:
                samples_per_class = len(class_indices[cls]) // \
                                    (num_clients // (num_classes // classes_per_client))
                client_data[i].extend(
                    class_indices[cls][:samples_per_class].tolist()
                )

        # Shuffle each client's data
        for client_id in client_data:
            np.random.shuffle(client_data[client_id])

        logger.info(f"Non-IID Class-based partition: {classes_per_client} "
                    f"classes per client")
        for i, classes in enumerate(class_assignments):
            logger.info(f"  Client {i}: classes {classes}")

        self._log_partition_stats(client_data, targets)
        return client_data

    def _log_partition_stats(self, client_data: Dict[int, List[int]],
                             targets: np.ndarray):
        """Log statistics about data partition"""
        for client_id, indices in client_data.items():
            client_targets = targets[indices]
            unique, counts = np.unique(client_targets, return_counts=True)
            class_dist = dict(zip(unique, counts))
            logger.info(f"  Client {client_id}: {len(indices)} samples, "
                        f"classes {dict(sorted(class_dist.items()))}")

    def get_dataloader(self, client_id: int, client_data: Dict[int, List[int]],
                       batch_size: int = 64, shuffle: bool = True,
                       val_split: float = 0.1) -> Tuple[DataLoader, DataLoader]:
        """
        Get train and validation dataloaders for a specific client

        Args:
            client_id: Client identifier
            client_data: Dictionary mapping client_id to indices
            batch_size: Batch size
            shuffle: Whether to shuffle training data
            val_split: Fraction of data to use for validation

        Returns:
            Tuple of (train_loader, val_loader)
        """
        indices = client_data[client_id]

        # Split into train and validation
        val_size = int(len(indices) * val_split)
        train_indices = indices[val_size:]
        val_indices = indices[:val_size]

        # Create subsets
        train_subset = Subset(self.train_dataset, train_indices)
        val_subset = Subset(self.train_dataset, val_indices)

        # Create dataloaders
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=2,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        return train_loader, val_loader

    def get_test_loader(self, batch_size: int = 64) -> DataLoader:
        """Get test dataloader"""
        return DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )


def create_data_partitions(config: Dict) -> Tuple[CIFAR10DataLoader, Dict[int, List[int]]]:
    """
    Create data partitions based on configuration

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (data_loader, client_data_dict)
    """
    dataset_config = config.get('dataset', {})

    data_loader = CIFAR10DataLoader(
        data_dir=dataset_config.get('data_dir', './data'),
        seed=config.get('seed', 42)
    )

    num_clients = dataset_config.get('num_clients', 2)
    dist_config = dataset_config.get('distribution', {})
    dist_type = dist_config.get('type', 'iid')

    if dist_type == 'iid':
        client_data = data_loader.partition_iid(num_clients)
    elif dist_type == 'non_iid':
        alpha = dist_config.get('alpha', 0.5)
        client_data = data_loader.partition_non_iid_dirichlet(num_clients, alpha)
    elif dist_type == 'non_iid_2class':
        client_data = data_loader.partition_non_iid_class_based(num_clients, 2)
    elif dist_type == 'non_iid_1class':
        client_data = data_loader.partition_non_iid_class_based(num_clients, 1)
    else:
        raise ValueError(f"Unknown distribution type: {dist_type}")

    return data_loader, client_data


if __name__ == "__main__":
    # Test data loading and partitioning
    logging.basicConfig(level=logging.INFO)

    config = {
        'dataset': {
            'data_dir': './data',
            'num_clients': 2,
            'distribution': {'type': 'non_iid', 'alpha': 0.5}
        },
        'seed': 42
    }

    data_loader, client_data = create_data_partitions(config)

    # Test dataloader for client 0
    train_loader, val_loader = data_loader.get_dataloader(0, client_data, batch_size=64)
    print(f"Client 0: {len(train_loader.dataset)} train, {len(val_loader.dataset)} val")

    # Test batch
    batch = next(iter(train_loader))
    print(f"Batch shape: {batch[0].shape}, {batch[1].shape}")