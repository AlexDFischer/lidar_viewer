"""Index local LAS/LAZ bounds without decoding their point records."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from terrain.las_header import header


def crs_signature(srs):
    return srs.get('horizontal'), srs.get('vertical')


def local_index(cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(cache_dir / 'local-tiles.sqlite3', timeout=5)
    with db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS directories (path TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS tiles (
                path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, crs TEXT,
                xmin REAL, ymin REAL, xmax REAL, ymax REAL, entry TEXT
            );
            CREATE INDEX IF NOT EXISTS tiles_by_crs ON tiles(crs);
        """)
    return db


def remember_directories(cache_dir, directories):
    with closing(local_index(cache_dir)) as db, db:
        db.executemany('INSERT OR IGNORE INTO directories VALUES (?)',
                       ((str(Path(path).resolve()),) for path in directories))


def catalog_local_tiles(cache_dir, directories, read_srs, *, xy=None, signature=None,
                        include_remembered=True):
    """Catalog source folders, optionally filtering by projected coordinates and CRS."""
    with closing(local_index(cache_dir)) as db:
        directories = {Path(path).resolve() for path in directories}
        if include_remembered:
            directories.update(Path(path) for (path,) in db.execute('SELECT path FROM directories'))
        known = {path: (size, mtime) for path, size, mtime in db.execute('SELECT path, size, mtime FROM tiles')}
        present, updates, invalid = set(), [], []
        for directory in sorted(directories):
            try:
                candidates = list(directory.iterdir())
            except OSError:
                continue
            for candidate in candidates:
                if candidate.suffix.lower() not in {'.las', '.laz'}:
                    continue
                name = None
                try:
                    path = candidate.resolve(strict=True)
                    if not path.is_file() or str(path) in present:
                        continue
                    name = str(path)
                    stat = path.stat()
                    present.add(name)
                    version = stat.st_size, stat.st_mtime_ns
                    if known.get(name) == version:
                        continue
                    info = header(path)
                    srs = read_srs(path)
                    signature_key = json.dumps(crs_signature(srs))
                    xmin, ymin, _, xmax, ymax, _ = info['bounds']
                    entry = json.dumps(dict(path=name, info=info, srs=srs))
                    updates.append((name, *version, signature_key, xmin, ymin, xmax, ymax, entry))
                except (OSError, ValueError, RuntimeError):
                    if name in present:
                        invalid.append((name,))
        with db:
            db.executemany('INSERT OR REPLACE INTO tiles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', updates)
            db.executemany('DELETE FROM tiles WHERE path = ?', invalid)
        if xy is None:
            rows = db.execute('SELECT path, entry FROM tiles ORDER BY path')
        else:
            x, y = xy
            rows = db.execute("""
                SELECT path, entry FROM tiles WHERE crs = ?
                AND xmin <= ? AND xmax >= ? AND ymin <= ? AND ymax >= ?
                ORDER BY path
            """, (json.dumps(signature), x, x, y, y))
        return [json.loads(entry) for path, entry in rows if path in present]


def startup_scene(entries):
    """Select the largest group that can share Terrain's projected scene."""
    groups = {}
    for entry in entries:
        signature = crs_signature(entry['srs'])
        key = signature if signature[0] else entry['path']
        groups.setdefault(key, []).append(entry)
    if not groups:
        return []
    return max(groups.values(), key=len)
