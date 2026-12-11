"""Create a fresh report-schema database and extract/import the current gallery.

Run from the repository root. Existing databases are never overwritten.
Connection credentials are read by connect_database from .env / PG*.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from psycopg import sql

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.search.config import DEFAULT_CONFIG
from app.search.postgres import connect_database
from tools.import_animal_db import extract_dataset, load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', default='animal_group20_db')
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT / 'public')
    args = parser.parse_args()
    destination = PROJECT_ROOT / 'output' / args.database / 'gabor_response_map_v1'
    destination.resolve().relative_to(PROJECT_ROOT / 'output')
    with connect_database(dbname='postgres') as admin:
        admin.autocommit = True
        if admin.execute('SELECT 1 FROM pg_database WHERE datname=%s', (args.database,)).fetchone():
            raise ValueError(f'Database {args.database!r} already exists; refusing to overwrite it.')
        report = extract_dataset(args.root, destination)
        if report['failures'] or report['valid'] != report['discovered']:
            raise ValueError('Some images failed extraction; database has not been created.')
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(args.database)))
    with connect_database(dbname=args.database) as connection:
        connection.execute((PROJECT_ROOT / 'database/create_report_animal.sql').read_text(encoding='utf-8'))
        imported = load_dataset(connection, destination)
        counts = connection.execute('SELECT count(*),count(DISTINCT class_name) FROM public.animal').fetchone()
        if counts[0] != report['valid']:
            raise ValueError('Imported count does not match extracted gallery.')
    result = dict(imported, database=args.database, classes=counts[1],
                  config_fingerprint=DEFAULT_CONFIG.fingerprint,
                  weights=dict(DEFAULT_CONFIG.weights), status='committed')
    (destination / 'import_report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
