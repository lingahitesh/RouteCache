"""
Path utilities to ensure all file operations use consistent project-root-relative paths.

This prevents the "multiple data directories" problem that occurs when scripts
are run from different working directories.

Usage:
    from app.utils.paths import get_project_root, get_data_dir
    
    # Always get absolute paths relative to project root
    db_path = get_data_dir() / "routecache.db"
    output_file = get_data_dir() / "results.json"
"""

from pathlib import Path


def get_project_root() -> Path:
    """
    Get the absolute path to the project root directory.
    
    Returns the parent of the parent of this file's directory:
        /project/app/utils/paths.py -> /project/
    
    This works regardless of the current working directory.
    """
    return Path(__file__).parent.parent.parent


def get_data_dir() -> Path:
    """
    Get the absolute path to the data/ directory.
    Creates it if it doesn't exist.
    
    Returns:
        Absolute path to /project/data/
    """
    data_dir = get_project_root() / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir


def get_logs_dir() -> Path:
    """
    Get the absolute path to the logs/ directory.
    Creates it if it doesn't exist.
    
    Returns:
        Absolute path to /project/logs/
    """
    logs_dir = get_project_root() / "logs"
    logs_dir.mkdir(exist_ok=True)
    return logs_dir


def get_scripts_dir() -> Path:
    """
    Get the absolute path to the scripts/ directory.
    
    Returns:
        Absolute path to /project/scripts/
    """
    script_dir = get_project_root() / "scripts"
    script_dir.mkdir(exist_ok=True)
    return script_dir


def get_config_dir() -> Path:
    """
    Get the absolute path to the config/ directory.
    
    Returns:
        Absolute path to /project/config/
    """
    config_dir = get_project_root() / "config"
    config_dir.mkdir(exist_ok=True)
    return config_dir