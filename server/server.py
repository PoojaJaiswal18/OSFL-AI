"""
Server utilities and helper functions for One-Shot Federated Learning
"""

import torch
import logging
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class ServerMetricsTracker:
    """
    Track and manage server-side metrics throughout training
    """

    def __init__(self, save_dir: str):
        """
        Initialize metrics tracker

        Args:
            save_dir: Directory to save metrics
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.round_history = []
        self.best_accuracy = 0.0
        self.best_round = 0

    def add_round_metrics(self, round_num: int, metrics: Dict):
        """
        Add metrics for a completed round

        Args:
            round_num: Round number
            metrics: Dictionary of metrics
        """
        metrics['round'] = round_num
        metrics['timestamp'] = datetime.now().isoformat()
        self.round_history.append(metrics)

        # Track best performance
        if 'accuracy' in metrics and metrics['accuracy'] > self.best_accuracy:
            self.best_accuracy = metrics['accuracy']
            self.best_round = round_num

        logger.info(f"Round {round_num} metrics recorded")

    def save_metrics(self, filename: str = "server_metrics.json"):
        """
        Save all metrics to JSON file

        Args:
            filename: Output filename
        """
        output_path = self.save_dir / filename

        summary = {
            'round_history': self.round_history,
            'best_accuracy': self.best_accuracy,
            'best_round': self.best_round,
            'total_rounds': len(self.round_history)
        }

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Metrics saved to {output_path}")

    def get_summary(self) -> Dict:
        """
        Get summary of training

        Returns:
            Dictionary with training summary
        """
        if not self.round_history:
            return {}

        return {
            'total_rounds': len(self.round_history),
            'best_accuracy': self.best_accuracy,
            'best_round': self.best_round,
            'final_accuracy': self.round_history[-1].get('accuracy', 0),
            'avg_clients_per_round': sum(
                r.get('num_clients', 0) for r in self.round_history
            ) / len(self.round_history)
        }


class ModelCheckpointManager:
    """
    Manage model checkpoints during federated training
    """

    def __init__(self, checkpoint_dir: str, keep_last_n: int = 3):
        """
        Initialize checkpoint manager

        Args:
            checkpoint_dir: Directory to save checkpoints
            keep_last_n: Number of recent checkpoints to keep
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n
        self.checkpoints = []

    def save_checkpoint(
            self,
            round_num: int,
            parameters: List[torch.Tensor],
            metrics: Dict,
            is_best: bool = False
    ):
        """
        Save model checkpoint

        Args:
            round_num: Current round number
            parameters: Model parameters
            metrics: Training metrics
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'round': round_num,
            'parameters': [p.cpu().numpy() for p in parameters],
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }

        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_round_{round_num}.pt"
        torch.save(checkpoint, checkpoint_path)
        self.checkpoints.append(checkpoint_path)

        logger.info(f"Checkpoint saved: {checkpoint_path}")

        # Save best model separately
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved: {best_path}")

        # Clean up old checkpoints
        self._cleanup_old_checkpoints()

    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints, keeping only the last N"""
        if len(self.checkpoints) > self.keep_last_n:
            old_checkpoints = self.checkpoints[:-self.keep_last_n]
            for ckpt_path in old_checkpoints:
                if ckpt_path.exists() and ckpt_path.name != "best_model.pt":
                    ckpt_path.unlink()
                    logger.debug(f"Removed old checkpoint: {ckpt_path}")
            self.checkpoints = self.checkpoints[-self.keep_last_n:]

    def load_checkpoint(self, checkpoint_path: str) -> Dict:
        """
        Load checkpoint from disk

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            Checkpoint dictionary
        """
        checkpoint = torch.load(checkpoint_path)
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        return checkpoint

    def get_best_checkpoint_path(self) -> Optional[Path]:
        """
        Get path to best model checkpoint

        Returns:
            Path to best checkpoint if it exists
        """
        best_path = self.checkpoint_dir / "best_model.pt"
        return best_path if best_path.exists() else None


def validate_server_config(config: Dict) -> bool:
    """
    Validate server configuration

    Args:
        config: Configuration dictionary

    Returns:
        True if valid, False otherwise
    """
    required_fields = ['federated']

    for field in required_fields:
        if field not in config:
            logger.error(f"Missing required config field: {field}")
            return False

    fed_config = config['federated']
    fed_required = ['num_rounds', 'min_available_clients']

    for field in fed_required:
        if field not in fed_config:
            logger.error(f"Missing required federated config field: {field}")
            return False

    # Validate values
    if fed_config['num_rounds'] < 1:
        logger.error("num_rounds must be at least 1")
        return False

    if fed_config['min_available_clients'] < 1:
        logger.error("min_available_clients must be at least 1")
        return False

    logger.info("Server configuration validated successfully")
    return True


def format_training_summary(
        final_metrics: Dict,
        model_size_mb: float,
        num_rounds: int,
        num_clients: int
) -> str:
    """
    Format training summary for display

    Args:
        final_metrics: Final round metrics
        model_size_mb: Model size in MB
        num_rounds: Total number of rounds
        num_clients: Number of clients

    Returns:
        Formatted summary string
    """
    summary = []
    summary.append("\n" + "=" * 70)
    summary.append("TRAINING SUMMARY")
    summary.append("=" * 70)
    summary.append(f"{'Configuration:':<30}")
    summary.append(f"  {'Total Rounds':<28}: {num_rounds}")
    summary.append(f"  {'Total Clients':<28}: {num_clients}")
    summary.append(f"  {'Model Size (MB)':<28}: {model_size_mb:.2f}")
    summary.append(f"  {'Communication Volume (MB)':<28}: {model_size_mb * num_rounds * 2:.2f}")
    summary.append("")

    if 'accuracy' in final_metrics:
        summary.append(f"{'Final Performance:':<30}")
        summary.append(f"  {'Test Accuracy (%)':<28}: {final_metrics['accuracy']:.2f}")
        summary.append(f"  {'Accuracy Std Dev':<28}: {final_metrics.get('accuracy_std', 0):.2f}")
        summary.append(f"  {'Accuracy Range':<28}: [{final_metrics.get('accuracy_min', 0):.2f}, "
                       f"{final_metrics.get('accuracy_max', 0):.2f}]")

    if 'train_loss' in final_metrics:
        summary.append(f"  {'Final Train Loss':<28}: {final_metrics['train_loss']:.4f}")

    summary.append("=" * 70)

    return "\n".join(summary)


def log_communication_costs(
        model_size_mb: float,
        num_rounds: int,
        num_clients: int
):
    """
    Log communication costs and efficiency metrics

    Args:
        model_size_mb: Model size in MB
        num_rounds: Number of rounds
        num_clients: Number of clients
    """
    logger.info("\n" + "=" * 60)
    logger.info("COMMUNICATION COSTS")
    logger.info("=" * 60)

    # Per-client costs
    upload_per_client = model_size_mb * num_rounds
    download_per_client = model_size_mb * num_rounds
    total_per_client = upload_per_client + download_per_client

    logger.info(f"Per-Client Communication:")
    logger.info(f"  Upload: {upload_per_client:.2f} MB")
    logger.info(f"  Download: {download_per_client:.2f} MB")
    logger.info(f"  Total: {total_per_client:.2f} MB")

    # Total network costs
    total_upload = upload_per_client * num_clients
    total_download = download_per_client * num_clients
    total_network = total_upload + total_download

    logger.info(f"\nTotal Network Communication:")
    logger.info(f"  Total Upload: {total_upload:.2f} MB")
    logger.info(f"  Total Download: {total_download:.2f} MB")
    logger.info(f"  Total Network: {total_network:.2f} MB")
    logger.info("=" * 60 + "\n")