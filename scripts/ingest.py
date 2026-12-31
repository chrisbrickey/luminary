"""CLI script for combined document ingestion (scrape + embed).

This script combines scraping from Wikisource and embedding into ChromaDB into a
single command by calling the existing scripts. Individual steps can be skipped
with --skip-scrape or --skip-embed.
"""

import argparse
import logging
import subprocess
import sys

from dotenv import load_dotenv

# Load .env before src imports: VECTOR_DB_PATH reads CHROMA_DB_PATH at import time.
load_dotenv()

from src.configs.common import RAW_DATA_PATH
from src.configs.loader_configs import INGEST_CONFIGS
from src.utils.cli_helpers import check_providers_or_exit, exit_on_error, validate_author
from src.utils.logging import setup_cli_logging

# Constants
_SECTION_WIDTH = 70
_SECTION_CHAR = '='
_PHASE_CHAR = '─'


def _log_section_header(logger: logging.Logger, title: str, subtitle: str = "") -> None:
    """Log a section header with equal signs separator.

    Args:
        logger: Logger instance for output
        title: Main title to display
        subtitle: Optional subtitle to display below title
    """
    logger.info(f"\n{_SECTION_CHAR * _SECTION_WIDTH}")
    logger.info(title)
    if subtitle:
        logger.info(subtitle)
    logger.info(_SECTION_CHAR * _SECTION_WIDTH)


def _log_phase_header(logger: logging.Logger, phase_name: str) -> None:
    """Log a phase header with dash separator.

    Args:
        logger: Logger instance for output
        phase_name: Name of the phase to display
    """
    logger.info(f"\n{_PHASE_CHAR * _SECTION_WIDTH}")
    logger.info(phase_name)
    logger.info(_PHASE_CHAR * _SECTION_WIDTH)


def _run_scrape_phase(logger: logging.Logger, author: str, raw_data_path: str) -> None:
    """Run the scraping phase for a single author.

    Args:
        logger: Logger instance for output
        author: Author key to process
        raw_data_path: Base directory for saving scraped documents

    Raises:
        subprocess.CalledProcessError: If scraping script fails
    """
    _log_phase_header(logger, "PHASE 1: SCRAPING")

    scrape_cmd = [
        "uv", "run", "python", "scripts/scrape_wikisource.py",
        "--author", author,
        "--output-path", raw_data_path
    ]
    subprocess.run(scrape_cmd, check=True)


def _run_embed_phase(logger: logging.Logger, author: str, raw_data_path: str) -> None:
    """Run the embedding phase for a single author.

    Args:
        logger: Logger instance for output
        author: Author key to process
        raw_data_path: Base directory containing scraped documents

    Raises:
        subprocess.CalledProcessError: If embedding script fails
    """
    _log_phase_header(logger, "PHASE 2: EMBEDDING")

    embed_cmd = [
        "uv", "run", "python", "scripts/embed_and_store.py",
        "--author", author,
        "--input-path", raw_data_path
    ]
    subprocess.run(embed_cmd, check=True)


def ingest_author(
    logger: logging.Logger,
    author: str,
    raw_data_path: str,
    skip_scrape: bool,
    skip_embed: bool
) -> None:
    """Ingest documents for a single author (scrape + embed).

    Args:
        logger: Logger instance for output
        author: Author key to process
        raw_data_path: Base directory for saving scraped documents
        skip_scrape: If True, skip scraping step
        skip_embed: If True, skip embedding step

    Raises:
        ValueError: If author is not found in INGEST_CONFIGS
        subprocess.CalledProcessError: If either script fails
    """
    validate_author(author)

    # Scraping phase
    if not skip_scrape:
        _run_scrape_phase(logger, author, raw_data_path)
    else:
        logger.info(f"\n⏭  Skipping scrape phase for {author}")

    # Embedding phase
    if not skip_embed:
        _run_embed_phase(logger, author, raw_data_path)
    else:
        logger.info(f"\n⏭  Skipping embed phase for {author}")


def _build_argument_parser() -> argparse.ArgumentParser:
    """Build and configure the argument parser.

    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        description="Combined ingestion: scrape from Wikisource and embed into ChromaDB"
    )
    parser.add_argument(
        "--author",
        type=str,
        default=None,
        help=f"Author key to process (optional, defaults to all). Available: {', '.join(INGEST_CONFIGS.keys())}"
    )
    parser.add_argument(
        "--raw-data-path",
        type=str,
        default=None,
        help=f"Base directory for scraped documents (default: {RAW_DATA_PATH})"
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip scraping phase (use existing scraped documents)"
    )
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="Skip embedding phase (only scrape documents)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging"
    )
    return parser


def main() -> None:
    """Main entry point for combined ingestion script."""
    parser = _build_argument_parser()
    args = parser.parse_args()

    # Evaluate default arguments at runtime, avoiding variable setting at import time
    if args.raw_data_path is None:
        args.raw_data_path = str(RAW_DATA_PATH)

    # Setup logging
    logger = setup_cli_logging(verbose=args.verbose)
    if args.verbose:
        logger.debug("Verbose logging enabled")

    # Validate flags
    if args.skip_scrape and args.skip_embed:
        exit_on_error(logger, ValueError("Cannot skip both scrape and embed phases"))

    # Determine which authors to process
    if args.author is None:
        authors_to_process = list(INGEST_CONFIGS.keys())
        _log_section_header(
            logger,
            "COMBINED INGESTION - All Authors",
            f"Authors: {', '.join(authors_to_process)}"
        )
    else:
        authors_to_process = [args.author]
        _log_section_header(logger, "COMBINED INGESTION", f"Author: {args.author}")

    # Check provider availability (only needed for embedding)
    if not args.skip_embed:
        check_providers_or_exit(logger)

    try:
        for author in authors_to_process:
            ingest_author(
                logger=logger,
                author=author,
                raw_data_path=args.raw_data_path,
                skip_scrape=args.skip_scrape,
                skip_embed=args.skip_embed
            )

        # Final summary
        _log_section_header(logger, "✓ INGESTION COMPLETE")
        logger.info("")  # Add trailing newline

    except ValueError as e:
        # Invalid author name
        exit_on_error(logger, e)
    except subprocess.CalledProcessError as e:
        # Script execution failed
        logger.error(f"Error: Script execution failed with exit code {e.returncode}")
        sys.exit(1)
        return  # For testing when sys.exit is mocked
    except Exception as e:
        exit_on_error(logger, e, context="during ingestion")


if __name__ == "__main__":
    main()
