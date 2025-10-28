"""Batch scoring pipeline for multiple products with PostgreSQL loading."""

import argparse
import logging
from pathlib import Path
import sys
from typing import List, Dict, Optional
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from utils import ConfigLoader, setup_logger, DatabaseConnector
from data import DataCollector
from scoring import CustomerScorer, ScoreLoader


def batch_score_and_load(
    products: List[str],
    model_dirs: Dict[str, str],
    use_sample_data: bool = False,
    output_csv: Optional[str] = None,
    load_to_db: bool = True,
    score_date: Optional[str] = None
):
    """
    Score customers for multiple products and load into PostgreSQL.

    Args:
        products: List of product names to score
        model_dirs: Dictionary mapping product names to model directories
        use_sample_data: Whether to use sample data instead of database
        output_csv: Path to save combined scores CSV
        load_to_db: Whether to load scores into PostgreSQL
        score_date: Date of scoring (YYYY-MM-DD), defaults to today
    """
    # Setup logging
    log_dir = Path(__file__).parent / 'outputs' / 'logs'
    logger = setup_logger('batch_score_and_load', str(log_dir))

    logger.info("=" * 80)
    logger.info("BATCH SCORING AND LOADING PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Products to score: {', '.join(products)}")
    logger.info(f"Score date: {score_date or 'today'}")
    logger.info(f"Load to database: {load_to_db}")
    logger.info("=" * 80)

    try:
        # Load configurations
        config_loader = ConfigLoader()
        db_config = config_loader.get_database_config()

        # Connect to database
        if use_sample_data:
            logger.info("Using sample data (database not connected for scoring)")
            db_connector = None
        else:
            logger.info("Connecting to database...")
            db_connector = DatabaseConnector(db_config)
            db_connector.connect()

        # Dictionary to store all scores
        all_scores = {}

        # Step 1: Score each product
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: SCORING CUSTOMERS FOR EACH PRODUCT")
        logger.info("=" * 80)

        for product_name in products:
            logger.info(f"\n--- Scoring {product_name} ---")

            try:
                # Get model directory
                if product_name not in model_dirs:
                    logger.warning(f"No model directory specified for {product_name}, skipping")
                    continue

                model_dir = model_dirs[product_name]

                # Collect scoring data
                collector = DataCollector(db_connector, config_loader, product_name)
                df_score = collector.collect_scoring_data()
                logger.info(f"Collected {len(df_score)} customers for {product_name}")

                # Load model and score
                scorer = CustomerScorer(product_name)
                scorer.load_model(model_dir)
                scores_df = scorer.score_customers(df_score)

                logger.info(f"Scored {len(scores_df)} customers for {product_name}")

                # Store scores
                all_scores[product_name] = scores_df

                # Log distribution
                distribution = scorer.get_score_distribution(scores_df)
                logger.info(f"Score Distribution for {product_name}:")
                logger.info(f"  Mean: {distribution['mean']:.4f}")
                logger.info(f"  Range: [{distribution['min']:.4f}, {distribution['max']:.4f}]")

            except Exception as e:
                logger.error(f"Failed to score {product_name}: {str(e)}")
                # Continue with other products

        if not all_scores:
            logger.error("No products were successfully scored")
            return

        # Step 2: Combine scores
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: COMBINING SCORES FROM ALL PRODUCTS")
        logger.info("=" * 80)

        # Need database connection for loading
        if load_to_db and db_connector is None:
            logger.info("Connecting to database for loading...")
            db_connector = DatabaseConnector(db_config)
            db_connector.connect()

        score_loader = ScoreLoader(db_connector) if db_connector else None

        # Prepare combined scores
        if score_loader:
            combined_df = score_loader.prepare_scores_for_loading(
                all_scores,
                score_date=score_date
            )
        else:
            # Fallback: simple merge
            combined_df = None
            for product_name, scores_df in all_scores.items():
                product_col = product_name.lower().replace(' ', '_').replace('-', '_')
                temp_df = scores_df[['customer_id', 'propensity_score', 'score_decile']].copy()
                temp_df.columns = ['customer_id', f'{product_col}_score', f'{product_col}_decile']

                if combined_df is None:
                    combined_df = temp_df
                else:
                    combined_df = combined_df.merge(temp_df, on='customer_id', how='outer')

            combined_df['score_date'] = score_date or datetime.now().strftime('%Y-%m-%d')

        logger.info(f"Combined scores for {len(combined_df)} unique customers")
        logger.info(f"Columns: {', '.join(combined_df.columns)}")

        # Step 3: Save to CSV
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: SAVING COMBINED SCORES TO CSV")
        logger.info("=" * 80)

        if output_csv is None:
            output_dir = Path(__file__).parent / 'outputs' / 'scores'
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_csv = output_dir / f"combined_scores_{timestamp}.csv"
        else:
            output_csv = Path(output_csv)

        combined_df.to_csv(output_csv, index=False)
        logger.info(f"Saved combined scores to: {output_csv}")

        # Step 4: Load to PostgreSQL
        if load_to_db:
            logger.info("\n" + "=" * 80)
            logger.info("STEP 4: LOADING SCORES TO POSTGRESQL")
            logger.info("=" * 80)

            try:
                rows_loaded = score_loader.load_from_dataframe(
                    combined_df,
                    create_partition=True
                )

                logger.info(f"Successfully loaded {rows_loaded} rows to PostgreSQL")

            except Exception as e:
                logger.error(f"Failed to load to PostgreSQL: {str(e)}", exc_info=True)
                logger.info("Scores are still available in CSV file")

        # Final Summary
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"Products scored: {len(all_scores)}")
        logger.info(f"Total unique customers: {len(combined_df)}")
        logger.info(f"CSV output: {output_csv}")
        if load_to_db:
            logger.info(f"Database: Loaded to customer_model_scores table")
        logger.info("=" * 80)

        return output_csv

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        raise

    finally:
        # Clean up database connection
        if db_connector:
            db_connector.close()


def main():
    """Main entry point for batch scoring pipeline."""
    parser = argparse.ArgumentParser(
        description='Batch score customers for multiple products and load to PostgreSQL'
    )

    parser.add_argument(
        '--products',
        type=str,
        nargs='+',
        required=True,
        help='Product names to score (e.g., business_checking credit_card)'
    )

    parser.add_argument(
        '--model-dirs',
        type=str,
        nargs='+',
        required=True,
        help='Model directories in same order as products'
    )

    parser.add_argument(
        '--sample-data',
        action='store_true',
        help='Use sample data instead of database for scoring'
    )

    parser.add_argument(
        '--output-csv',
        type=str,
        default=None,
        help='Output CSV file path for combined scores'
    )

    parser.add_argument(
        '--no-load-db',
        action='store_true',
        help='Skip loading to PostgreSQL (only save CSV)'
    )

    parser.add_argument(
        '--score-date',
        type=str,
        default=None,
        help='Score date in YYYY-MM-DD format (defaults to today)'
    )

    args = parser.parse_args()

    # Validate inputs
    if len(args.products) != len(args.model_dirs):
        parser.error("Number of products must match number of model directories")

    # Create product -> model_dir mapping
    model_dirs = dict(zip(args.products, args.model_dirs))

    # Run pipeline
    batch_score_and_load(
        products=args.products,
        model_dirs=model_dirs,
        use_sample_data=args.sample_data,
        output_csv=args.output_csv,
        load_to_db=not args.no_load_db,
        score_date=args.score_date
    )


if __name__ == '__main__':
    main()
