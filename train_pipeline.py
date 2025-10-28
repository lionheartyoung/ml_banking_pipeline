"""Main training pipeline for banking product models."""

import argparse
import logging
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from utils import ConfigLoader, setup_logger, DatabaseConnector
from data import DataCollector
from features import FeatureEngineer
from models import ModelTrainer
from monitoring import PerformanceMonitor
from documentation import DocumentationGenerator


def train_model(
    product_name: str,
    model_type: str = None,
    use_sample_data: bool = False,
    output_dir: str = None
):
    """
    Train a model for a specific banking product.

    Args:
        product_name: Name of the banking product
        model_type: Type of model to train (lightgbm, xgboost, random_forest)
        use_sample_data: Whether to use sample data instead of database
        output_dir: Directory to save the trained model
    """
    # Setup logging
    log_dir = Path(__file__).parent / 'outputs' / 'logs'
    logger = setup_logger('train_pipeline', str(log_dir))

    logger.info("=" * 80)
    logger.info(f"Starting training pipeline for {product_name}")
    logger.info("=" * 80)

    try:
        # Load configurations
        config_loader = ConfigLoader()
        product_config = config_loader.get_product(product_name)
        model_config = config_loader.get_model_config()
        db_config = config_loader.get_database_config()

        logger.info(f"Product: {product_config['description']}")
        logger.info(f"Target Variable: {product_config['target_variable']}")

        # Setup output directory
        if output_dir is None:
            output_dir = Path(__file__).parent / 'saved_models' / product_name
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: Collect Data
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: Data Collection")
        logger.info("=" * 80)

        if use_sample_data:
            logger.info("Using sample data (database not connected)")
            db_connector = None
        else:
            logger.info("Connecting to database...")
            db_connector = DatabaseConnector(db_config)
            db_connector.connect()

        collector = DataCollector(db_connector, config_loader, product_name)
        df_train = collector.collect_training_data()

        # Get data summary
        data_summary = collector.get_data_summary(df_train)
        logger.info(f"Collected {data_summary['num_rows']} rows with {data_summary['num_columns']} columns")
        logger.info(f"Target distribution: {data_summary.get('target_distribution', {})}")

        # Step 2: Feature Engineering
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: Feature Engineering")
        logger.info("=" * 80)

        feature_config = model_config['feature_engineering']
        engineer = FeatureEngineer(feature_config, product_config['target_variable'])
        df_transformed = engineer.fit_transform(df_train)

        logger.info(f"Transformed data shape: {df_transformed.shape}")

        # Save feature engineer
        engineer.save(str(output_dir))

        # Step 3: Model Training
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: Model Training")
        logger.info("=" * 80)

        trainer = ModelTrainer(model_config, product_name, product_config['target_variable'])
        model, metrics = trainer.train(df_transformed, model_type)

        logger.info(f"Model trained successfully!")
        logger.info(f"Performance Metrics: {metrics}")

        # Step 4: Model Validation
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: Model Validation")
        logger.info("=" * 80)

        validation_passed = trainer.validate_model()

        if validation_passed:
            logger.info("✓ Model passed validation!")
        else:
            logger.warning("✗ Model failed validation. Consider retraining with different parameters.")

        # Save model
        trainer.save(str(output_dir))
        logger.info(f"Model saved to {output_dir}")

        # Step 5: Performance Monitoring Setup
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: Performance Monitoring")
        logger.info("=" * 80)

        monitor = PerformanceMonitor(product_name, model_config)

        # Generate performance report
        report_dir = output_dir / 'performance_reports'
        report_dir.mkdir(exist_ok=True)

        # Get predictions for monitoring
        X = df_transformed.drop(columns=[product_config['target_variable'], 'customer_id'], errors='ignore')
        y = df_transformed[product_config['target_variable']]
        y_pred_proba = model.predict_proba(X)[:, 1]

        monitor.generate_performance_report(y, y_pred_proba, str(report_dir))
        logger.info(f"Performance report generated in {report_dir}")

        # Step 6: Generate Documentation
        logger.info("\n" + "=" * 80)
        logger.info("STEP 6: Automatic Documentation")
        logger.info("=" * 80)

        doc_generator = DocumentationGenerator(product_name)

        # Generate model documentation
        model_doc = doc_generator.generate_model_documentation(
            str(output_dir),
            str(output_dir / 'MODEL_DOCUMENTATION.md')
        )
        logger.info(f"Model documentation saved to {output_dir / 'MODEL_DOCUMENTATION.md'}")

        # Generate training report
        training_report = doc_generator.generate_training_report(
            data_summary,
            metrics,
            trainer.feature_importance,
            str(output_dir / 'TRAINING_REPORT.md')
        )
        logger.info(f"Training report saved to {output_dir / 'TRAINING_REPORT.md'}")

        # Final Summary
        logger.info("\n" + "=" * 80)
        logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"Product: {product_name}")
        logger.info(f"Model Type: {trainer.model_type}")
        logger.info(f"AUC Score: {metrics['auc']:.4f}")
        logger.info(f"Validation: {'PASSED' if validation_passed else 'FAILED'}")
        logger.info(f"Output Directory: {output_dir}")
        logger.info("=" * 80)

        return output_dir

    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}", exc_info=True)
        raise

    finally:
        # Clean up database connection
        if db_connector and not use_sample_data:
            db_connector.close()


def main():
    """Main entry point for training pipeline."""
    parser = argparse.ArgumentParser(description='Train ML models for banking products')

    parser.add_argument(
        'product',
        type=str,
        help='Product name (e.g., business_checking, credit_card, commercial_loan)'
    )

    parser.add_argument(
        '--model-type',
        type=str,
        choices=['lightgbm', 'xgboost', 'random_forest'],
        default=None,
        help='Model type to train (default: from config)'
    )

    parser.add_argument(
        '--sample-data',
        action='store_true',
        help='Use sample data instead of database'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for trained model'
    )

    args = parser.parse_args()

    # Train model
    train_model(
        product_name=args.product,
        model_type=args.model_type,
        use_sample_data=args.sample_data,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
