"""Shared protocol selection for checkpoint diagnostics."""
from pathlib import Path

from dcr.cnn_history_data import CACHE_DIR
from dcr.cnn_history_eval import add_run_arguments, result_directory, development_rows, validation_set


def add_paths(parser):
    add_run_arguments(parser)
    parser.add_argument("--cache-dir", type=Path)


def parse_paths(parser):
    args = parser.parse_args()
    args.run_dir = result_directory(args)
    args.cache_dir = args.cache_dir or (Path("cache") if args.legacy else CACHE_DIR)
    return args


def validation(legacy=False):
    return validation_set(development_rows(legacy), legacy)
