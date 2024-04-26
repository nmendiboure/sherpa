#!/usr/bin/env  python3

import os
import argparse
import genomatch.classes.batch as ba


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run a batch of jobs.')
    parser.add_argument('--config', type=str, default='../../scripts/CAN1.yaml', help='Path to the json file.')
    parser.add_argument('--clean', action='store_true', default=False, help='Clean the cache.')
    args = parser.parse_args()
    batch = ba.Batch(config_path=args.config, clean_cache=args.clean)
    batch.run()
