"""Configuration loader for the ML pipeline."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any
import re


class ConfigLoader:
    """Loads and manages configuration files."""

    def __init__(self, config_dir: str = None):
        """
        Initialize the configuration loader.

        Args:
            config_dir: Directory containing configuration files
        """
        if config_dir is None:
            self.config_dir = Path(__file__).parent.parent / "config"
        else:
            self.config_dir = Path(config_dir)

        self._configs = {}

    def load(self, config_name: str) -> Dict[str, Any]:
        """
        Load a configuration file.

        Args:
            config_name: Name of the config file (without .yaml extension)

        Returns:
            Dictionary containing configuration
        """
        if config_name in self._configs:
            return self._configs[config_name]

        config_path = self.config_dir / f"{config_name}.yaml"

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Resolve environment variables
        config = self._resolve_env_vars(config)

        self._configs[config_name] = config
        return config

    def _resolve_env_vars(self, config: Any) -> Any:
        """
        Recursively resolve environment variables in configuration.

        Args:
            config: Configuration value (dict, list, or str)

        Returns:
            Configuration with resolved environment variables
        """
        if isinstance(config, dict):
            return {k: self._resolve_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._resolve_env_vars(item) for item in config]
        elif isinstance(config, str):
            # Replace ${VAR_NAME} with environment variable value
            pattern = r'\$\{([^}]+)\}'
            matches = re.findall(pattern, config)
            for match in matches:
                env_value = os.environ.get(match, '')
                config = config.replace(f'${{{match}}}', env_value)
            return config
        else:
            return config

    def get_products(self) -> Dict[str, Any]:
        """Get product configurations."""
        return self.load('products')

    def get_model_config(self) -> Dict[str, Any]:
        """Get model configurations."""
        return self.load('model_config')

    def get_database_config(self) -> Dict[str, Any]:
        """Get database configurations."""
        return self.load('database')

    def get_product(self, product_name: str) -> Dict[str, Any]:
        """
        Get configuration for a specific product.

        Args:
            product_name: Name of the product

        Returns:
            Product configuration dictionary
        """
        products = self.get_products()
        if product_name not in products['products']:
            raise ValueError(f"Product '{product_name}' not found in configuration")
        return products['products'][product_name]

    def get_all_product_names(self) -> list:
        """Get list of all configured product names."""
        products = self.get_products()
        return list(products['products'].keys())
