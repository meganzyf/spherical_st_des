#!/usr/bin/env python3
"""Run an NG compression/SBI stage; heavy stages require a Slurm allocation."""
import argparse
import os
from inference.workflow import (load_config, create_catalog, fit_compression,
                                prepare, train, diagnose, sample, report, resolve_positions)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['catalog', 'fit-compression', 'prepare-sbi',
                                          'train-nle', 'diagnose', 'sample', 'report'])
    parser.add_argument('--config', default='config/inference_ng_j7_12.yml')
    parser.add_argument('--check-only', action='store_true',
                        help='Inspect the live inventory without writing a catalog')
    parser.add_argument('--method', choices=['graph', 'sph', 'flat'])
    parser.add_argument('--positions', default='0',
                        help='Comma-separated held-out row positions in prepared data')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage not in ('catalog', 'report') and not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run this stage in a Slurm compute-node allocation')
    if args.stage in ('fit-compression', 'prepare-sbi', 'train-nle', 'diagnose') and not args.method:
        parser.error('--method is required for this stage')
    positions = (resolve_positions(config, args.positions)
                 if args.stage in ('diagnose', 'sample') else ())
    if args.check_only and args.stage != 'catalog':
        parser.error('--check-only applies only to catalog')
    if args.stage == 'catalog': create_catalog(config, check_only=args.check_only)
    elif args.stage == 'fit-compression': fit_compression(config, args.method)
    elif args.stage == 'prepare-sbi': prepare(config, args.method)
    elif args.stage == 'train-nle': train(config, args.method)
    elif args.stage == 'diagnose': diagnose(config, args.method, positions)
    elif args.stage == 'sample': sample(config, positions)
    else: report(config)

if __name__ == '__main__':
    main()
