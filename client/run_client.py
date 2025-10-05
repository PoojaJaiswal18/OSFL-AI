"""
Flower Client Runner for One-Shot Federated Learning
Run this on CLIENT devices
"""

import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flwr as fl
import logging
import argparse

from common.utils import load_config, set_seed
from common.data_loader import create_data_partitions
# Change these imports to use relative paths
from client import create_client

logger = logging.getLogger(__name__)


def run_client(
        client_id: int,
        config_path: str = "configs/config.yaml",
        server_address: str = None
):
    """
    Run Flower federated learning client

    Args:
        client_id: Unique identifier for this client
        config_path: Path to configuration file
        server_address: Server address (overrides config)
    """
    # Load configuration
    config = load_config(config_path)

    # Setup
    set_seed(config.get('seed', 42))

    logger.info("\n" + "=" * 60)
    logger.info(f"ONE-SHOT FEDERATED LEARNING CLIENT {client_id}")
    logger.info("=" * 60 + "\n")

    # Get server address
    if server_address is None:
        fed_config = config.get('federated', {})
        server_config = fed_config.get('server', {})
        server_address = server_config.get('address', 'localhost:8080')

    logger.info(f"Client {client_id} configuration:")
    logger.info(f"  Server address: {server_address}")
    logger.info(f"  Local epochs: {config.get('training', {}).get('local_epochs', 5)}")
    logger.info(f"  Batch size: {config.get('training', {}).get('batch_size', 64)}")

    # Load and partition data
    logger.info(f"\nLoading and partitioning CIFAR-10 data...")
    data_loader, client_data = create_data_partitions(config)

    # Verify client ID
    num_clients = config.get('dataset', {}).get('num_clients', 2)
    if client_id >= num_clients:
        raise ValueError(f"Client ID {client_id} is invalid. "
                         f"Valid range: 0 to {num_clients - 1}")

    # Get data loaders for this client
    training_config = config.get('training', {})
    dataset_config = config.get('dataset', {})

    train_loader, val_loader = data_loader.get_dataloader(
        client_id=client_id,
        client_data=client_data,
        batch_size=training_config.get('batch_size', 64),
        shuffle=True,
        val_split=dataset_config.get('val_split', 0.1)
    )

    test_loader = data_loader.get_test_loader(
        batch_size=training_config.get('batch_size', 64)
    )

    logger.info(f"Data loaded for Client {client_id}:")
    logger.info(f"  Training samples: {len(train_loader.dataset)}")
    logger.info(f"  Validation samples: {len(val_loader.dataset)}")
    logger.info(f"  Test samples: {len(test_loader.dataset)}")

    # Create Flower client
    logger.info(f"\nInitializing Flower client...")
    flower_client = create_client(
        client_id=client_id,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config
    )

    logger.info(f"\n" + "=" * 60)
    logger.info(f"Connecting to server at {server_address}...")
    logger.info("=" * 60 + "\n")

    try:
        # Start Flower client
        fl.client.start_numpy_client(
            server_address=server_address,
            client=flower_client
        )

        logger.info("\n" + "=" * 60)
        logger.info(f"Client {client_id} completed successfully!")
        logger.info("=" * 60 + "\n")

    except KeyboardInterrupt:
        logger.info(f"\nClient {client_id} interrupted by user")
    except Exception as e:
        logger.error(f"Client {client_id} error: {e}", exc_info=True)
        raise


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='One-Shot FL Client',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run client 0 (first client)
  python client/run_client.py --client-id 0

  # Run client 1 (second client)
  python client/run_client.py --client-id 1

  # Run with custom server address
  python client/run_client.py --client-id 0 --server localhost:8080
        """
    )

    parser.add_argument(
        '--client-id',
        type=int,
        required=True,
        help='Client ID (0, 1, 2, ...)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--server',
        type=str,
        default=None,
        help='Server address (e.g., localhost:8080)'
    )

    args = parser.parse_args()

    # Setup basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    run_client(
        client_id=args.client_id,
        config_path=args.config,
        server_address=args.server
    )


if __name__ == "__main__":
    main()