#!/usr/bin/env  python3

import os
from system.batch import Batch


if __name__ == '__main__':
    cwd = os.getcwd()

    batch = Batch(name='batch-test', cwd=cwd, json_path='./batches/LY.json', clean_cache=False)
    batch.run()
