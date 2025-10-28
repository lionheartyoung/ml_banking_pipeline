"""Main scoring pipeline for banking product models."""

import argparse
import logging
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from utils import ConfigLoader, setup_logger, DatabaseConnector
from data import DataCollector
from scoring import CustomerScorer


def score_customers(
    product_name: str,
    model_dir: str,
    use_sample_data: bool = False,
    output_file: str = None,
    top_n: int = None,
    min_score: float = None,
    top_deciles: list = None
):
    """
    Score customers for a specific banking product.

    Args:
        product_name: Name of the banking product
        model_dir: Directory containing the trained model
        use_sample_data: Whether to use sample data instead of database
        output_file: Path to save scores
        top_n: Number of top customers to return
        min_score: Minimum score threshold
        top_deciles: List of deciles to include
    """
    # Setup logging
    log_dir = Path(__file__).parent / 'outputs' / 'logs'
    logger = setup_logger('score_pipeline', str(log_dir))

    logger.info("=" * 80)
    logger.info(f"Starting scoring pipeline for {product_name}")
    logger.info("=" * 80)

    try:
        # Load configurations
        config_loader = ConfigLoader()
        product_config = config_loader.get_product(product_name)
        db_config = config_loader.get_database_config()

        logger.info(f"Product: {product_config['description']}")

        # Setup output file
        if output_file is None:
            output_dir = Path(__file__).parent / 'outputs' / 'scores'
            output_dir.mkdir(parents=True, exist_ok=True)
            from datetime import datetime
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = output_dir / f"{product_name}_scores_{timestamp}.csv"
        else:
            output_file = Path(output_file)

        # Step 1: Collect Scoring Data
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
        df_score = collector.collect_scoring_data()

        logger.info(f"Collected {len(df_score)} customers for scoring")

        # Step 2: Load Model and Score
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: Model Loading and Scoring")
        logger.info("=" * 80)

        scorer = CustomerScorer(product_name)
        scorer.load_model(model_dir)

        scores_df = scorer.score_customers(df_score)

        logger.info(f"Scored {len(scores_df)} customers successfully")

        # Get score distribution
        distribution = scorer.get_score_distribution(scores_df)
        logger.info(f"Score Distribution:")
        logger.info(f"  Mean: {distribution['mean']:.4f}")
        logger.info(f"  Median: {distribution['median']:.4f}")
        logger.info(f"  Range: [{distribution['min']:.4f}, {distribution['max']:.4f}]")

        # Step 3: Filter Top Customers (if requested)
        if top_n or min_score or top_deciles:
            logger.info("\n" + "=" * 80)
            logger.info("STEP 3: Filtering Top Customers")
            logger.info("=" * 80)

            filtered_scores = scorer.get_top_customers(
                scores_df,
                top_n=top_n,
                min_score=min_score,
                top_deciles=top_deciles
            )

            logger.info(f"Selected {len(filtered_scores)} top customers")

            # Save filtered scores
            scorer.save_scores(filtered_scores, str(output_file))

        else:
            # Save all scores
            scorer.save_scores(scores_df, str(output_file))

        # Final Summary
        logger.info("\n" + "=" * 80)
        logger.info("SCORING PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"Product: {product_name}")
        logger.info(f"Customers Scored: {len(scores_df)}")
        logger.info(f"Output File: {output_file}")
        logger.info(f"Score Statistics:")
        logger.info(f"  Mean Score: {distribution['mean']:.4f}")
        logger.info(f"  Median Score: {distribution['median']:.4f}")
        logger.info("=" * 80)

        return output_file

    except Exception as e:
        logger.error(f"Scoring pipeline failed: {str(e)}", exc_info=True)
        raise

    finally:
        # Clean up database connection
        if db_connector and not use_sample_data:
            db_connector.close()


def main():
    """Main entry point for scoring pipeline."""
    parser = argparse.ArgumentParser(description='Score customers for banking products')

    parser.add_argument(
        'product',
        type=str,
        help='Product name (e.g., business_checking, credit_card, commercial_loan)'
    )

    parser.add_argument(
        '--model-dir',
        type=str,
        required=True,
        help='Directory containing the trained model'
    )

    parser.add_argument(
        '--sample-data',
        action='store_true',
        help='Use sample data instead of database'
    )

    parser.add_argument(
        '--output-file',
        type=str,
        default=None,
        help='Output file path for scores'
    )

    parser.add_argument(
        '--top-n',
        type=int,
        default=None,
        help='Return only top N customers'
    )

    parser.add_argument(
        '--min-score',
        type=float,
        default=None,
        help='Minimum score threshold'
    )

    parser.add_argument(
        '--top-deciles',
        type=int,
        nargs='+',
        default=None,
        help='Deciles to include (e.g., --top-deciles 9 10)'
    )

    args = parser.parse_args()

    # Score customers
    score_customers(
        product_name=args.product,
        model_dir=args.model_dir,
        use_sample_data=args.sample_data,
        output_file=args.output_file,
        top_n=args.top_n,
        min_score=args.min_score,
        top_deciles=args.top_deciles
    )


if __name__ == '__main__':
    main()
