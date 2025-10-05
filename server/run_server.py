"""
Flower Server for One-Shot Federated Learning
Run this on the SERVER device
"""

import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flwr as fl
import torch
import logging
from pathlib import Path
from typing import Dict
import argparse
import time

from common.model import create_model, get_model_size_mb
from common.utils import (
    load_config, set_seed, get_device,
    setup_logging, save_metrics, print_training_summary
)
from strategy import create_strategy
from flwr.common import ndarrays_to_parameters

logger = logging.getLogger(__name__)


def initialize_global_model(config: Dict) -> torch.nn.Module:
    """
    Initialize global model with pretrained weights

    Args:
        config: Configuration dictionary

    Returns:
        Initialized PyTorch model
    """
    logger.info("Initializing global model...")

    model = create_model(config)
    device = get_device(config)
    model = model.to(device)

    model_size = get_model_size_mb(model)
    logger.info(f"Global model size: {model_size:.2f} MB")
    logger.info(f"Model parameters: {model.get_total_params_count():,}")
    logger.info(f"Trainable parameters: {model.get_trainable_params_count():,}")

    return model


def run_server(config_path: str = "configs/config.yaml"):
    """
    Run Flower federated learning server

    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)

    # Setup
    set_seed(config.get('seed', 42))
    log_dir, checkpoint_dir = setup_logging(config)

    logger.info("\n" + "=" * 60)
    logger.info("ONE-SHOT FEDERATED LEARNING SERVER")
    logger.info("=" * 60 + "\n")

    # Initialize global model
    model = initialize_global_model(config)

    # Get initial parameters
    initial_parameters = ndarrays_to_parameters(
        [val.cpu().numpy() for val in model.state_dict().values()]
    )

    logger.info("Converted model to Flower parameters")

    # Create strategy
    strategy = create_strategy(config, initial_parameters)

    # Get server configuration
    fed_config = config.get('federated', {})
    server_config = fed_config.get('server', {})
    address = server_config.get('address', 'localhost:8080')
    num_rounds = fed_config.get('num_rounds', 1)

    logger.info(f"\nServer configuration:")
    logger.info(f"  Address: {address}")
    logger.info(f"  Number of rounds: {num_rounds}")
    logger.info(f"  Strategy: OneShotFedAvg")

    # Configure server
    server_config_fl = fl.server.ServerConfig(num_rounds=num_rounds)

    logger.info("\n" + "=" * 60)
    logger.info("Starting Flower server...")
    logger.info(f"Waiting for {fed_config.get('min_available_clients', 2)} clients to connect...")
    logger.info("=" * 60 + "\n")

    history = None
    try:
        # Start Flower server
        history = fl.server.start_server(
            server_address=address,
            config=server_config_fl,
            strategy=strategy,
        )

        # CRITICAL: Give server time to process evaluation results
        logger.info("Waiting for final evaluation results...")
        time.sleep(3)

        # Save results
        logger.info("\n" + "=" * 60)
        logger.info("Training completed successfully!")
        logger.info("=" * 60 + "\n")

    except KeyboardInterrupt:
        logger.info("\nServer interrupted by user")
        return
    except Exception as e:
        logger.error(f"Server error during execution: {e}", exc_info=True)
    finally:
        # ALWAYS try to save whatever we have
        if history is not None:
            try:
                # Extract and save metrics
                metrics = {
                    'losses_distributed': getattr(history, 'losses_distributed', []),
                    'losses_centralized': getattr(history, 'losses_centralized', []),
                    'metrics_distributed': getattr(history, 'metrics_distributed', []),
                    'metrics_centralized': getattr(history, 'metrics_centralized', []),
                }

                metrics_path = os.path.join(log_dir, 'server_metrics.json')
                save_metrics(metrics, metrics_path)
                logger.info(f"Metrics saved to: {metrics_path}")

                # Print summary
                if history.metrics_distributed:
                    latest_metrics = history.metrics_distributed[-1][1]

                    summary = {
                        'Final Round': num_rounds,
                        'Total Clients': fed_config.get('min_available_clients', 2),
                        'Model Size (MB)': get_model_size_mb(model),
                        'Communication Volume (MB)': get_model_size_mb(model) * num_rounds * 2,
                    }

                    if 'accuracy' in latest_metrics:
                        summary['Final Accuracy (%)'] = latest_metrics['accuracy']
                        summary['Accuracy Std Dev'] = latest_metrics.get('accuracy_std', 0)
                        summary['Accuracy Range'] = f"[{latest_metrics.get('accuracy_min', 0):.2f}, {latest_metrics.get('accuracy_max', 0):.2f}]"

                    print_training_summary(summary)

                    # Compare with baseline
                    logger.info("\n" + "=" * 60)
                    logger.info("COMPARISON WITH BASELINE (Traditional FedAvg)")
                    logger.info("=" * 60)
                    logger.info(f"{'Metric':<30} {'Your Result':<15} {'Baseline':<15} {'Improvement'}")
                    logger.info("-" * 75)

                    if 'accuracy' in latest_metrics:
                        your_acc = latest_metrics['accuracy']
                        baseline_acc = 8.083
                        improvement = your_acc - baseline_acc
                        logger.info(f"{'Test Accuracy (%)' :<30} {your_acc:<15.2f} {baseline_acc:<15.2f} {improvement:+.2f}%")

                    your_rounds = num_rounds
                    baseline_rounds = 50
                    logger.info(f"{'Communication Rounds':<30} {your_rounds:<15} {baseline_rounds:<15} {baseline_rounds - your_rounds:+d}")

                    your_comm = get_model_size_mb(model) * num_rounds * 2
                    baseline_comm = 2200
                    reduction = ((baseline_comm - your_comm) / baseline_comm) * 100
                    logger.info(f"{'Comm Volume (MB)':<30} {your_comm:<15.1f} {baseline_comm:<15.1f} {reduction:.1f}% reduction")

                    logger.info("=" * 75 + "\n")
                else:
                    logger.warning("No evaluation metrics available in history")

                logger.info("All metrics saved to: " + log_dir)

            except Exception as save_error:
                logger.error(f"Error saving metrics: {save_error}", exc_info=True)
        else:
            logger.error("Server history is None - training may not have completed")

        logger.info("\nServer shutdown complete.")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='One-Shot FL Server')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to configuration file'
    )

    args = parser.parse_args()

    # Setup basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    run_server(args.config)


if __name__ == "__main__":
    main()