"""
Custom Federated Averaging Strategy for One-Shot FL
Implements weighted aggregation and evaluation metrics
"""

import flwr as fl
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
)
from flwr.server.client_proxy import ClientProxy
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import logging

logger = logging.getLogger(__name__)


class OneShotFedAvg(fl.server.strategy.FedAvg):
    """
    Custom FedAvg strategy for One-Shot Federated Learning
    with enhanced metrics tracking and weighted aggregation
    """

    def __init__(
            self,
            *args,
            initial_parameters: Optional[Parameters] = None,
            **kwargs
    ):
        """
        Initialize OneShotFedAvg strategy

        Args:
            initial_parameters: Initial model parameters (pretrained)
            *args, **kwargs: Additional arguments for FedAvg
        """
        super().__init__(*args, **kwargs)
        self.initial_parameters = initial_parameters
        self.round_metrics = []

        logger.info("Initialized OneShotFedAvg strategy")

    def initialize_parameters(
            self, client_manager: fl.server.ClientManager
    ) -> Optional[Parameters]:
        """
        Initialize global model parameters (pretrained ResNet18)

        Args:
            client_manager: Flower client manager

        Returns:
            Initial model parameters
        """
        if self.initial_parameters is not None:
            logger.info("Using provided initial parameters (pretrained model)")
            return self.initial_parameters

        return super().initialize_parameters(client_manager)

    def aggregate_fit(
            self,
            server_round: int,
            results: List[Tuple[ClientProxy, FitRes]],
            failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Aggregate model updates from clients using weighted averaging

        Args:
            server_round: Current round number
            results: List of (client, fit_result) tuples
            failures: List of failed clients

        Returns:
            Tuple of (aggregated_parameters, metrics_dict)
        """
        if not results:
            return None, {}

        if failures:
            logger.warning(f"Round {server_round}: {len(failures)} client(s) failed")

        # Perform weighted aggregation
        aggregated_params, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        # Collect and aggregate client metrics
        client_metrics = self._collect_client_metrics(results)
        aggregated_metrics = self._aggregate_metrics(client_metrics)

        # Add round information
        aggregated_metrics['round'] = server_round
        aggregated_metrics['num_clients'] = len(results)

        # Store metrics
        self.round_metrics.append(aggregated_metrics)

        # Log summary
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Round {server_round} Aggregation Summary")
        logger.info(f"{'=' * 60}")
        logger.info(f"Clients participated: {len(results)}")
        logger.info(f"Total samples: {aggregated_metrics.get('total_samples', 0)}")
        logger.info(f"Avg train loss: {aggregated_metrics.get('train_loss', 0):.4f}")
        logger.info(f"Avg train accuracy: {aggregated_metrics.get('train_accuracy', 0):.2f}%")
        logger.info(f"{'=' * 60}\n")

        return aggregated_params, aggregated_metrics

    def _collect_client_metrics(
            self, results: List[Tuple[ClientProxy, FitRes]]
    ) -> List[Dict[str, Scalar]]:
        """
        Collect metrics from all clients

        Args:
            results: List of (client, fit_result) tuples

        Returns:
            List of metric dictionaries
        """
        client_metrics = []

        for client_proxy, fit_res in results:
            metrics = {
                'num_examples': fit_res.num_examples,
                **fit_res.metrics
            }
            client_metrics.append(metrics)

        return client_metrics

    def _aggregate_metrics(
            self, client_metrics: List[Dict[str, Scalar]]
    ) -> Dict[str, Scalar]:
        """
        Aggregate metrics from multiple clients

        Args:
            client_metrics: List of metric dictionaries from clients

        Returns:
            Aggregated metrics dictionary
        """
        if not client_metrics:
            return {}

        # Calculate total samples
        total_samples = sum(m['num_examples'] for m in client_metrics)

        # Weighted average for each metric
        aggregated = {'total_samples': total_samples}

        # Get all metric keys (excluding num_examples)
        metric_keys = set()
        for metrics in client_metrics:
            metric_keys.update(metrics.keys())
        metric_keys.discard('num_examples')

        # Compute weighted average for each metric
        for key in metric_keys:
            weighted_sum = sum(
                m.get(key, 0) * m['num_examples']
                for m in client_metrics
            )
            aggregated[key] = weighted_sum / total_samples

        # Compute fairness metrics (std dev across clients)
        if 'train_accuracy' in metric_keys:
            accuracies = [m.get('train_accuracy', 0) for m in client_metrics]
            aggregated['accuracy_std'] = float(np.std(accuracies))
            aggregated['accuracy_min'] = float(np.min(accuracies))
            aggregated['accuracy_max'] = float(np.max(accuracies))

        return aggregated

    def aggregate_evaluate(
            self,
            server_round: int,
            results: List[Tuple[ClientProxy, fl.common.EvaluateRes]],
            failures: List[Union[Tuple[ClientProxy, fl.common.EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """
        Aggregate evaluation results from clients

        Args:
            server_round: Current round number
            results: List of (client, evaluate_result) tuples
            failures: List of failed evaluations

        Returns:
            Tuple of (aggregated_loss, metrics_dict)
        """
        if not results:
            return None, {}

        # Perform standard aggregation
        aggregated_loss, metrics = super().aggregate_evaluate(
            server_round, results, failures
        )

        # Collect evaluation metrics
        eval_metrics = []
        for _, evaluate_res in results:
            eval_metrics.append({
                'num_examples': evaluate_res.num_examples,
                'loss': evaluate_res.loss,
                **evaluate_res.metrics
            })

        # Aggregate evaluation metrics
        total_samples = sum(m['num_examples'] for m in eval_metrics)

        aggregated_eval = {'total_samples': total_samples}

        # Weighted average for accuracy
        if 'accuracy' in eval_metrics[0]:
            weighted_acc = sum(
                m['accuracy'] * m['num_examples']
                for m in eval_metrics
            )
            aggregated_eval['accuracy'] = weighted_acc / total_samples

            # Fairness metrics
            accuracies = [m['accuracy'] for m in eval_metrics]
            aggregated_eval['accuracy_std'] = float(np.std(accuracies))
            aggregated_eval['accuracy_min'] = float(np.min(accuracies))
            aggregated_eval['accuracy_max'] = float(np.max(accuracies))

        # Log evaluation summary
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Round {server_round} Evaluation Summary")
        logger.info(f"{'=' * 60}")
        logger.info(f"Aggregated loss: {aggregated_loss:.4f}")
        if 'accuracy' in aggregated_eval:
            logger.info(f"Aggregated accuracy: {aggregated_eval['accuracy']:.2f}%")
            logger.info(f"Accuracy std dev: {aggregated_eval['accuracy_std']:.2f}")
            logger.info(f"Accuracy range: [{aggregated_eval['accuracy_min']:.2f}, "
                        f"{aggregated_eval['accuracy_max']:.2f}]")
        logger.info(f"{'=' * 60}\n")

        return aggregated_loss, {**metrics, **aggregated_eval}

    def get_all_metrics(self) -> List[Dict[str, Scalar]]:
        """
        Get all round metrics

        Returns:
            List of metric dictionaries for each round
        """
        return self.round_metrics


def create_strategy(config: Dict, initial_parameters: Parameters) -> OneShotFedAvg:
    """
    Create federated learning strategy from configuration

    Args:
        config: Configuration dictionary
        initial_parameters: Initial model parameters

    Returns:
        OneShotFedAvg strategy instance
    """
    fed_config = config.get('federated', {})

    strategy = OneShotFedAvg(
        initial_parameters=initial_parameters,
        fraction_fit=fed_config.get('fraction_fit', 1.0),
        fraction_evaluate=fed_config.get('fraction_evaluate', 1.0),
        min_fit_clients=fed_config.get('min_fit_clients', 2),
        min_evaluate_clients=fed_config.get('min_evaluate_clients', 2),
        min_available_clients=fed_config.get('min_available_clients', 2),
    )

    logger.info("Created OneShotFedAvg strategy with config:")
    logger.info(f"  Fraction fit: {fed_config.get('fraction_fit', 1.0)}")
    logger.info(f"  Min fit clients: {fed_config.get('min_fit_clients', 2)}")
    logger.info(f"  Min evaluate clients: {fed_config.get('min_evaluate_clients', 2)}")

    return strategy