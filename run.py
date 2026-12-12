import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
WORK = ROOT / '.work'
SPLITS = ['train7', 'train3', 'tune2', 'valid1', 'test']


def run(*command):
    print('>', ' '.join(map(str, command)), flush=True)
    subprocess.run([str(value) for value in command], cwd=ROOT, check=True)


def promote(staging, output, has_extra):
    output.mkdir(parents=True, exist_ok=True)
    files = ['metrics.json', 'verification.json', 'answer.csv']
    if (staging / 'ranker.txt').exists():
        files.append('ranker.txt')
    if has_extra:
        files.append('answer_extra.csv')
    for name in files:
        pending = output / (name + '.partial')
        shutil.copyfile(staging / name, pending)
        pending.replace(output / name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    staging = WORK / 'staging' / str(time.time_ns())
    staging.mkdir(parents=True)
    run(sys.executable, 'prepare.py', '--data', data, '--work', WORK)
    run(sys.executable, 'candidates.py', *SPLITS, '--work', WORK)
    run(sys.executable, 'rank.py', 'fit', '--work', WORK, '--output', staging)
    run(sys.executable, 'rank.py', 'infer', '--data', data, '--work', WORK, '--output', staging)
    run(sys.executable, 'verify.py', '--data', data, '--output', staging)
    promote(staging, output, (data / 'requests_extra.parquet').exists())


if __name__ == '__main__':
    main()
