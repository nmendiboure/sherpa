#!/usr/bin/env  python3

import os
import argparse
from system.batch import Batch


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run a batch of jobs.')
    parser.add_argument('--name', type=str, default='mybatch', help='Name of the batch.')
    parser.add_argument('--json', type=str, default='./batches/LY.json', help='Path to the json file.')
    parser.add_argument('--clean', action='store_true', default=False, help='Clean the cache.')
    args = parser.parse_args()
    cwd = os.getcwd()
    batch = Batch(name=args.name, cwd=cwd, json_path=args.json, clean_cache=args.clean)
    batch.run()
