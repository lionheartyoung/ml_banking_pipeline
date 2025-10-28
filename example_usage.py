"""
Example usage of the ML Banking Pipeline.

This script demonstrates how to use the pipeline for training and scoring.
"""

from pathlib import Path

# Import pipeline functions
from train_pipeline import train_model
from score_pipeline import score_customers

# Import individual components
from utils import ConfigLoader, setup_logger
from data import DataCollector
from features import FeatureEngineer
from models import ModelTrainer
from scoring import CustomerScorer
from monitoring import PerformanceMonitor
from documentation import DocumentationGenerator


def example_1_simple_training():
    """Example 1: Simple model training with sample data."""
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Simple Model Training")
    print("=" * 80)

    # Train a model using sample data
    output_dir = train_model(
        product_name='business_checking',
        model_type='lightgbm',
        use_sample_data=True  # Use sample data (no database required)
    )

    print(f"\nModel saved to: {output_dir}")


def example_2_simple_scoring():
    """Example 2: Simple customer scoring."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Simple Customer Scoring")
    print("=" * 80)

    # Make sure model exists from example 1
    model_dir = 'saved_models/business_checking'

    if not Path(model_dir).exists():
        print("Please run example_1_simple_training() first to create a model")
        return

    # Score customers
    output_file = score_customers(
        product_name='business_checking',
        model_dir=model_dir,
        use_sample_data=True,
        top_deciles=[9, 10]  # Get top 20% of customers
    )

    print(f"\nScores saved to: {output_file}")


def example_3_custom_workflow():
    """Example 3: Custom workflow with individual components."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Custom Workflow")
    print("=" * 80)

    # Setup
    logger = setup_logger('example_pipeline')
    config_loader = ConfigLoader()

    # Load configurations
    product_name = 'credit_card'
    product_config = config_loader.get_product(product_name)
    model_config = config_loader.get_model_config()

    logger.info(f"Working with product: {product_config['description']}")

    # Collect data (using sample data)
    collector = DataCollector(None, config_loader, product_name)
    df_train = collector.collect_training_data()

    logger.info(f"Collected {len(df_train)} training samples")

    # Feature engineering
    engineer = FeatureEngineer(
        model_config['feature_engineering'],
        product_config['target_variable']
    )
    df_transformed = engineer.fit_transform(df_train)

    logger.info(f"Transformed data shape: {df_transformed.shape}")

    # Train model with custom settings
    trainer = ModelTrainer(model_config, product_name, product_config['target_variable'])
    model, metrics = trainer.train(df_transformed, model_type='xgboost')

    logger.info(f"Model AUC: {metrics['auc']:.4f}")

    # Validate
    if trainer.validate_model():
        logger.info("✓ Model passed validation")

        # Save model
        output_dir = Path('saved_models') / product_name
        trainer.save(str(output_dir))
        engineer.save(str(output_dir))

        logger.info(f"Model saved to {output_dir}")

        # Generate documentation
        doc_gen = DocumentationGenerator(product_name)
        doc_gen.generate_model_documentation(
            str(output_dir),
            str(output_dir / 'MODEL_DOCUMENTATION.md')
        )

        logger.info("Documentation generated")

    else:
        logger.warning("✗ Model failed validation")


def example_4_scoring_with_filters():
    """Example 4: Score customers with various filters."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Scoring with Filters")
    print("=" * 80)

    from utils import ConfigLoader
    from data import DataCollector
    from scoring import CustomerScorer
    import pandas as pd

    # Setup
    config_loader = ConfigLoader()
    product_name = 'business_checking'

    # Check model exists
    model_dir = Path('saved_models') / product_name
    if not model_dir.exists():
        print("Please run example_1_simple_training() first")
        return

    # Collect scoring data
    collector = DataCollector(None, config_loader, product_name)
    df_score = collector.collect_scoring_data()

    print(f"Total customers to score: {len(df_score)}")

    # Load model and score
    scorer = CustomerScorer(product_name)
    scorer.load_model(str(model_dir))

    scores_df = scorer.score_customers(df_score)

    # Get score distribution
    distribution = scorer.get_score_distribution(scores_df)
    print(f"\nScore Distribution:")
    print(f"  Mean: {distribution['mean']:.4f}")
    print(f"  Median: {distribution['median']:.4f}")
    print(f"  Range: [{distribution['min']:.4f}, {distribution['max']:.4f}]")

    # Filter 1: Top 100 customers
    top_100 = scorer.get_top_customers(scores_df, top_n=100)
    print(f"\nTop 100 customers score range: [{top_100['propensity_score'].min():.4f}, "
          f"{top_100['propensity_score'].max():.4f}]")

    # Filter 2: Customers with score > 0.7
    high_score = scorer.get_top_customers(scores_df, min_score=0.7)
    print(f"Customers with score > 0.7: {len(high_score)}")

    # Filter 3: Top 2 deciles
    top_deciles = scorer.get_top_customers(scores_df, top_deciles=[9, 10])
    print(f"Top 2 deciles: {len(top_deciles)} customers")

    # Save results
    output_dir = Path('outputs/scores')
    output_dir.mkdir(parents=True, exist_ok=True)

    scorer.save_scores(top_100, str(output_dir / 'top_100.csv'))
    scorer.save_scores(high_score, str(output_dir / 'high_score.csv'))
    scorer.save_scores(top_deciles, str(output_dir / 'top_deciles.csv'))

    print(f"\nResults saved to {output_dir}")


def example_5_performance_monitoring():
    """Example 5: Monitor model performance."""
    print("\n" + "=" * 80)
    print("EXAMPLE 5: Performance Monitoring")
    print("=" * 80)

    from utils import ConfigLoader
    from data import DataCollector
    from features import FeatureEngineer
    from models import ModelTrainer
    from monitoring import PerformanceMonitor

    # Setup
    config_loader = ConfigLoader()
    product_name = 'business_checking'
    product_config = config_loader.get_product(product_name)
    model_config = config_loader.get_model_config()

    # Get test data
    collector = DataCollector(None, config_loader, product_name)
    df_test = collector.collect_training_data()

    # Check model exists
    model_dir = Path('saved_models') / product_name
    if not model_dir.exists():
        print("Please run example_1_simple_training() first")
        return

    # Load model
    import joblib
    model = joblib.load(model_dir / 'model.pkl')
    engineer = FeatureEngineer.load(str(model_dir))

    # Transform data
    df_transformed = engineer.transform(df_test)

    # Get predictions
    X = df_transformed.drop(columns=[product_config['target_variable'], 'customer_id'], errors='ignore')
    y = df_transformed[product_config['target_variable']]
    y_pred_proba = model.predict_proba(X)[:, 1]

    # Create monitor
    monitor = PerformanceMonitor(product_name, model_config)

    # Evaluate
    metrics = monitor.evaluate_predictions(y, y_pred_proba)
    print(f"\nPerformance Metrics:")
    print(f"  AUC: {metrics['auc']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1: {metrics['f1']:.4f}")

    # Generate visualizations
    report_dir = Path('outputs/performance_reports')
    report_dir.mkdir(parents=True, exist_ok=True)

    monitor.generate_performance_report(y, y_pred_proba, str(report_dir))

    print(f"\nPerformance reports saved to {report_dir}")
    print("Generated files:")
    print("  - roc_curve.png")
    print("  - precision_recall_curve.png")
    print("  - score_distribution.png")
    print("  - performance_metrics.json")


def example_6_train_multiple_products():
    """Example 6: Train models for multiple products."""
    print("\n" + "=" * 80)
    print("EXAMPLE 6: Train Multiple Products")
    print("=" * 80)

    products = ['business_checking', 'credit_card', 'commercial_loan']

    for product in products:
        print(f"\nTraining model for {product}...")

        try:
            output_dir = train_model(
                product_name=product,
                model_type='lightgbm',
                use_sample_data=True
            )

            print(f"✓ {product} model saved to {output_dir}")

        except Exception as e:
            print(f"✗ Failed to train {product}: {str(e)}")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("ML BANKING PIPELINE - USAGE EXAMPLES")
    print("=" * 80)

    # Run examples
    example_1_simple_training()
    example_2_simple_scoring()
    example_3_custom_workflow()
    example_4_scoring_with_filters()
    example_5_performance_monitoring()
    # example_6_train_multiple_products()  # Uncomment to train all products

    print("\n" + "=" * 80)
    print("ALL EXAMPLES COMPLETED!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Check saved_models/ for trained models")
    print("2. Check outputs/scores/ for customer scores")
    print("3. Check outputs/performance_reports/ for visualizations")
    print("4. Review MODEL_DOCUMENTATION.md files in model directories")


if __name__ == '__main__':
    # Run individual examples
    # example_1_simple_training()
    # example_2_simple_scoring()
    # example_3_custom_workflow()
    # example_4_scoring_with_filters()
    # example_5_performance_monitoring()

    # Or run all examples
    main()
