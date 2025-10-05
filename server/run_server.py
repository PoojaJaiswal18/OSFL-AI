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
    save_metrics, print_training_summary
)
from strategy import create_strategy
from flwr.common import ndarrays_to_parameters

# Create logger BEFORE any logging setup
logger = logging.getLogger(__name__)


def setup_detailed_logging(config: Dict) -> tuple:
    """
    Setup detailed logging with file and console handlers

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (log_dir, checkpoint_dir, log_file_path)
    """
    from datetime import datetime

    log_config = config.get('logging', {})

    # Create directories
    log_dir = log_config.get('log_dir', './logs')
    checkpoint_dir = log_config.get('checkpoint_dir', './checkpoints')

    Path(log_dir).mkdir(parents=True, exist_ok=True)
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Create timestamped log file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'server_training_{timestamp}.log')

    # Clear any existing handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Setup logging with both file and console handlers
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='w'),
            logging.StreamHandler()
        ],
        force=True  # Override any existing config
    )

    logger.info("=" * 80)
    logger.info(f"Logging initialized - Log file: {log_file}")
    logger.info(f"Checkpoint directory: {checkpoint_dir}")
    logger.info("=" * 80)

    return log_dir, checkpoint_dir, log_file


def save_model_checkpoint(model, checkpoint_dir: str, round_num: int, metrics: Dict):
    """
    Save model checkpoint with metadata

    Args:
        model: PyTorch model
        checkpoint_dir: Directory to save checkpoint
        round_num: Current round number
        metrics: Training metrics
    """
    checkpoint_path = os.path.join(checkpoint_dir, f'model_round_{round_num}.pt')

    checkpoint = {
        'round': round_num,
        'model_state_dict': model.state_dict(),
        'metrics': metrics,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }

    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Checkpoint saved: {checkpoint_path}")

    # Also save as latest
    latest_path = os.path.join(checkpoint_dir, 'latest_model.pt')
    torch.save(checkpoint, latest_path)
    logger.info(f"Latest checkpoint updated: {latest_path}")


def initialize_global_model(config: Dict) -> torch.nn.Module:
    """
    Initialize global model with pretrained weights

    Args:
        config: Configuration dictionary

    Returns:
        Initialized PyTorch model
    """
    logger.info("Initializing global model...")
    logger.info("-" * 60)

    model = create_model(config)
    device = get_device(config)
    model = model.to(device)

    model_size = get_model_size_mb(model)
    logger.info(f"Model: ResNet18 for CIFAR-10")
    logger.info(f"Model size: {model_size:.2f} MB")
    logger.info(f"Total parameters: {model.get_total_params_count():,}")
    logger.info(f"Trainable parameters: {model.get_trainable_params_count():,}")
    logger.info(f"Device: {device}")
    logger.info("-" * 60)

    return model


def run_server(config_path: str = "configs/config.yaml"):
    """
    Run Flower federated learning server

    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)

    # Setup logging FIRST (before any other logging calls)
    log_dir, checkpoint_dir, log_file = setup_detailed_logging(config)

    # Now log everything
    logger.info("\n" + "=" * 80)
    logger.info("ONE-SHOT FEDERATED LEARNING SERVER")
    logger.info("=" * 80)
    logger.info(f"Configuration file: {config_path}")
    logger.info(f"Random seed: {config.get('seed', 42)}")

    # Setup
    set_seed(config.get('seed', 42))

    # Log full configuration
    logger.info("\nFull Configuration:")
    logger.info("-" * 60)
    import yaml
    logger.info(yaml.dump(config, default_flow_style=False))
    logger.info("-" * 60)

    # Initialize global model
    model = initialize_global_model(config)

    # Get initial parameters
    initial_parameters = ndarrays_to_parameters(
        [val.cpu().numpy() for val in model.state_dict().values()]
    )

    logger.info("Converted model to Flower parameters")
    logger.info(f"Number of parameter arrays: {len(model.state_dict())}")

    # Create strategy
    strategy = create_strategy(config, initial_parameters)

    # Get server configuration
    fed_config = config.get('federated', {})
    server_config = fed_config.get('server', {})
    address = server_config.get('address', 'localhost:8080')
    num_rounds = fed_config.get('num_rounds', 1)

    logger.info("\n" + "=" * 80)
    logger.info("Server Configuration:")
    logger.info("-" * 60)
    logger.info(f"Server address: {address}")
    logger.info(f"Number of rounds: {num_rounds}")
    logger.info(f"Strategy: OneShotFedAvg")
    logger.info(f"Min available clients: {fed_config.get('min_available_clients', 2)}")
    logger.info(f"Min fit clients: {fed_config.get('min_fit_clients', 2)}")
    logger.info(f"Min evaluate clients: {fed_config.get('min_evaluate_clients', 2)}")
    logger.info("-" * 60)

    # Configure server
    server_config_fl = fl.server.ServerConfig(num_rounds=num_rounds)

    logger.info("\n" + "=" * 80)
    logger.info("Starting Flower server...")
    logger.info(f"Waiting for {fed_config.get('min_available_clients', 2)} clients to connect...")
    logger.info("=" * 80 + "\n")

    history = None
    try:
        # Start Flower server
        history = fl.server.start_server(
            server_address=address,
            config=server_config_fl,
            strategy=strategy,
        )

        logger.info("\n" + "=" * 80)
        logger.info("Federated training completed!")
        logger.info("=" * 80)

        # Wait for final evaluation
        logger.info("Waiting for final evaluation results...")
        time.sleep(3)

        # Save final model checkpoint
        if hasattr(history, 'metrics_distributed') and history.metrics_distributed:
            latest_metrics = history.metrics_distributed[-1][1]
            save_model_checkpoint(model, checkpoint_dir, num_rounds, latest_metrics)
            logger.info("Final model checkpoint saved")

    except KeyboardInterrupt:
        logger.warning("\nServer interrupted by user")
        return
    except Exception as e:
        logger.error(f"Server error during execution: {e}", exc_info=True)
        raise
    finally:
        # Save results
        if history is not None:
            try:
                logger.info("\n" + "=" * 80)
                logger.info("Saving Training Results")
                logger.info("=" * 80)

                # Extract metrics
                metrics = {
                    'losses_distributed': getattr(history, 'losses_distributed', []),
                    'losses_centralized': getattr(history, 'losses_centralized', []),
                    'metrics_distributed': getattr(history, 'metrics_distributed', []),
                    'metrics_centralized': getattr(history, 'metrics_centralized', []),
                }

                metrics_path = os.path.join(log_dir, 'server_metrics.json')
                save_metrics(metrics, metrics_path)
                logger.info(f"Metrics saved: {metrics_path}")

                # Print summary
                if history.metrics_distributed:
                    latest_metrics = history.metrics_distributed[-1][1]

                    logger.info("\n" + "=" * 80)
                    logger.info("TRAINING SUMMARY")
                    logger.info("=" * 80)

                    summary = {
                        'Final Round': num_rounds,
                        'Total Clients': fed_config.get('min_available_clients', 2),
                        'Model Size (MB)': get_model_size_mb(model),
                        'Communication Volume (MB)': get_model_size_mb(model) * num_rounds * 2,
                    }

                    if 'accuracy' in latest_metrics:
                        summary['Final Accuracy (%)'] = latest_metrics['accuracy']
                        summary['Accuracy Std Dev'] = latest_metrics.get('accuracy_std', 0)
                        summary[
                            'Accuracy Range'] = f"[{latest_metrics.get('accuracy_min', 0):.2f}, {latest_metrics.get('accuracy_max', 0):.2f}]"

                    print_training_summary(summary)

                    # Log to file as well
                    for key, value in summary.items():
                        logger.info(f"{key}: {value}")

                    # Comparison with baseline
                    logger.info("\n" + "=" * 80)
                    logger.info("COMPARISON WITH BASELINE")
                    logger.info("=" * 80)

                    if 'accuracy' in latest_metrics:
                        your_acc = latest_metrics['accuracy']
                        baseline_acc = 8.083
                        improvement = your_acc - baseline_acc
                        logger.info(
                            f"Test Accuracy: {your_acc:.2f}% (Baseline: {baseline_acc:.2f}%, Improvement: {improvement:+.2f}%)")

                    your_rounds = num_rounds
                    baseline_rounds = 50
                    logger.info(
                        f"Communication Rounds: {your_rounds} (Baseline: {baseline_rounds}, Reduction: {baseline_rounds - your_rounds})")

                    your_comm = get_model_size_mb(model) * num_rounds * 2
                    baseline_comm = 2200
                    reduction = ((baseline_comm - your_comm) / baseline_comm) * 100
                    logger.info(
                        f"Communication Volume: {your_comm:.1f} MB (Baseline: {baseline_comm} MB, Reduction: {reduction:.1f}%)")
                    logger.info("=" * 80)

                logger.info(f"\nAll results saved to: {log_dir}")
                logger.info(f"Checkpoints saved to: {checkpoint_dir}")
                logger.info(f"Detailed log file: {log_file}")

            except Exception as save_error:
                logger.error(f"Error saving metrics: {save_error}", exc_info=True)
        else:
            logger.error("Server history is None - training may not have completed")

        logger.info("\n" + "=" * 80)
        logger.info("Server shutdown complete")
        logger.info("=" * 80)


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

    run_server(args.config)


if __name__ == "__main__":
    main()