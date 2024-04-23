#!/usr/bin/env  python3

import os
import argparse
from src.genomatch.classes.batch import Batch


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run a batch of jobs.')
    parser.add_argument('--config', type=str, default='./batches/CAN1.yaml', help='Path to the json file.')
    parser.add_argument('--clean', action='store_true', default=False, help='Clean the cache.')
    args = parser.parse_args()
    cwd = os.getcwd()
    batch = Batch(cwd=cwd, config_path=args.config, clean_cache=args.clean)
    batch.run()
