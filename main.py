#!/usr/bin/env  python3

import os
from system.batch import Batch


if __name__ == '__main__':
    cwd = os.getcwd()

    batch = Batch(cwd=cwd, json_path='./batches/LY-L-L500.json')
    batch.run()
