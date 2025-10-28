"""Performance monitoring and tracking module."""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional
import logging
from pathlib import Path
from datetime import datetime
import json


class PerformanceMonitor:
    """Monitors model performance over time."""

    def __init__(self, product_name: str, config: Dict[str, Any]):
        """
        Initialize performance monitor.

        Args:
            product_name: Name of the banking product
            config: Monitoring configuration
        """
        self.product_name = product_name
        self.config = config
        self.logger = logging.getLogger(__name__)

        self.performance_history = []

    def evaluate_predictions(
        self,
        y_true: pd.Series,
        y_pred_proba: pd.Series,
        evaluation_date: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate model predictions and track performance.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            evaluation_date: Date of evaluation (defaults to today)

        Returns:
            Dictionary with performance metrics
        """
        if evaluation_date is None:
            evaluation_date = datetime.now().strftime('%Y-%m-%d')

        self.logger.info(f"Evaluating predictions for {self.product_name} on {evaluation_date}")

        # Calculate metrics
        y_pred = (y_pred_proba >= 0.5).astype(int)

        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix
        )

        metrics = {
            'date': evaluation_date,
            'product': self.product_name,
            'auc': float(roc_auc_score(y_true, y_pred_proba)),
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0)),
            'num_samples': len(y_true),
            'positive_rate': float(y_true.mean()),
        }

        # Add to history
        self.performance_history.append(metrics)

        # Check for performance degradation
        self._check_performance_alerts(metrics)

        self.logger.info(f"Performance metrics: AUC={metrics['auc']:.4f}, "
                        f"Precision={metrics['precision']:.4f}, "
                        f"Recall={metrics['recall']:.4f}")

        return metrics

    def _check_performance_alerts(self, current_metrics: Dict[str, Any]):
        """Check if performance has degraded beyond threshold."""
        if len(self.performance_history) < 2:
            return

        # Get previous metrics
        previous_metrics = self.performance_history[-2]

        alert_threshold = self.config['monitoring'].get('alert_auc_drop_threshold', 0.05)
        auc_drop = previous_metrics['auc'] - current_metrics['auc']

        if auc_drop > alert_threshold:
            self.logger.warning(
                f"ALERT: AUC has dropped by {auc_drop:.4f} "
                f"(from {previous_metrics['auc']:.4f} to {current_metrics['auc']:.4f})"
            )

    def plot_roc_curve(
        self,
        y_true: pd.Series,
        y_pred_proba: pd.Series,
        save_path: Optional[str] = None
    ):
        """
        Plot ROC curve.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save the plot
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        auc = roc_auc_score(y_true, y_pred_proba)

        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {self.product_name}', fontsize=14)
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"ROC curve saved to {save_path}")

        plt.close()

    def plot_precision_recall_curve(
        self,
        y_true: pd.Series,
        y_pred_proba: pd.Series,
        save_path: Optional[str] = None
    ):
        """
        Plot Precision-Recall curve.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save the plot
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)

        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, linewidth=2)

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'Precision-Recall Curve - {self.product_name}', fontsize=14)
        plt.grid(True, alpha=0.3)

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Precision-Recall curve saved to {save_path}")

        plt.close()

    def plot_score_distribution(
        self,
        y_pred_proba: pd.Series,
        y_true: Optional[pd.Series] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot distribution of predicted scores.

        Args:
            y_pred_proba: Predicted probabilities
            y_true: Optional true labels for stratified distribution
            save_path: Path to save the plot
        """
        plt.figure(figsize=(12, 6))

        if y_true is not None:
            # Stratified by actual outcome
            df = pd.DataFrame({'score': y_pred_proba, 'actual': y_true})
            plt.hist([df[df['actual'] == 0]['score'],
                     df[df['actual'] == 1]['score']],
                    bins=50, label=['Negative', 'Positive'],
                    alpha=0.7, edgecolor='black')
            plt.legend()
        else:
            plt.hist(y_pred_proba, bins=50, alpha=0.7, edgecolor='black')

        plt.xlabel('Predicted Probability', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title(f'Score Distribution - {self.product_name}', fontsize=14)
        plt.grid(True, alpha=0.3)

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Score distribution saved to {save_path}")

        plt.close()

    def plot_performance_over_time(self, save_path: Optional[str] = None):
        """
        Plot performance metrics over time.

        Args:
            save_path: Path to save the plot
        """
        if len(self.performance_history) < 2:
            self.logger.warning("Not enough data points to plot performance over time")
            return

        df = pd.DataFrame(self.performance_history)
        df['date'] = pd.to_datetime(df['date'])

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # AUC over time
        axes[0, 0].plot(df['date'], df['auc'], marker='o', linewidth=2)
        axes[0, 0].set_title('AUC Over Time')
        axes[0, 0].set_ylabel('AUC')
        axes[0, 0].grid(True, alpha=0.3)

        # Precision and Recall over time
        axes[0, 1].plot(df['date'], df['precision'], marker='o', label='Precision', linewidth=2)
        axes[0, 1].plot(df['date'], df['recall'], marker='s', label='Recall', linewidth=2)
        axes[0, 1].set_title('Precision & Recall Over Time')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # F1 Score over time
        axes[1, 0].plot(df['date'], df['f1'], marker='o', linewidth=2, color='green')
        axes[1, 0].set_title('F1 Score Over Time')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].grid(True, alpha=0.3)

        # Positive rate over time
        axes[1, 1].plot(df['date'], df['positive_rate'], marker='o', linewidth=2, color='orange')
        axes[1, 1].set_title('Positive Rate Over Time')
        axes[1, 1].set_ylabel('Positive Rate')
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle(f'Model Performance Over Time - {self.product_name}', fontsize=16)
        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Performance over time plot saved to {save_path}")

        plt.close()

    def generate_performance_report(
        self,
        y_true: pd.Series,
        y_pred_proba: pd.Series,
        output_dir: str
    ):
        """
        Generate comprehensive performance report with plots.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            output_dir: Directory to save report and plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Generating performance report in {output_dir}")

        # Evaluate metrics
        metrics = self.evaluate_predictions(y_true, y_pred_proba)

        # Generate plots
        self.plot_roc_curve(y_true, y_pred_proba, output_path / 'roc_curve.png')
        self.plot_precision_recall_curve(y_true, y_pred_proba, output_path / 'precision_recall_curve.png')
        self.plot_score_distribution(y_pred_proba, y_true, output_path / 'score_distribution.png')

        if len(self.performance_history) >= 2:
            self.plot_performance_over_time(output_path / 'performance_over_time.png')

        # Save metrics
        with open(output_path / 'performance_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        self.logger.info("Performance report generated successfully")

    def save_history(self, save_path: str):
        """Save performance history to file."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(self.performance_history)
        df.to_csv(save_path, index=False)
        self.logger.info(f"Performance history saved to {save_path}")

    def load_history(self, load_path: str):
        """Load performance history from file."""
        load_path = Path(load_path)
        if load_path.exists():
            df = pd.read_csv(load_path)
            self.performance_history = df.to_dict('records')
            self.logger.info(f"Performance history loaded from {load_path}")
        else:
            self.logger.warning(f"History file not found: {load_path}")
