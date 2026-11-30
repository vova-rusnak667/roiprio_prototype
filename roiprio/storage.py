"""Зберігання результатів аналізу в базі даних SQLite."""
import sqlite3
import datetime as dt

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path      TEXT NOT NULL,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    mode            TEXT NOT NULL CHECK (mode IN ('full', 'roi')),
    created_at      TEXT NOT NULL,
    t_selection_ms  REAL,
    t_analysis_ms   REAL,
    processed_frac  REAL,
    pose_found      INTEGER
);
CREATE TABLE IF NOT EXISTS regions (
    case_id     INTEGER REFERENCES cases(id) ON DELETE CASCADE,
    region_idx  INTEGER,
    region_name TEXT,
    cells       INTEGER,
    max_score   REAL,
    PRIMARY KEY (case_id, region_idx)
);
CREATE TABLE IF NOT EXISTS rois (
    case_id  INTEGER REFERENCES cases(id) ON DELETE CASCADE,
    rank     INTEGER,
    x0 INTEGER, y0 INTEGER, x1 INTEGER, y1 INTEGER,
    score    REAL,
    priority REAL,
    region   TEXT,
    cells    INTEGER,
    PRIMARY KEY (case_id, rank)
);
CREATE TABLE IF NOT EXISTS findings (
    case_id   INTEGER REFERENCES cases(id) ON DELETE CASCADE,
    idx       INTEGER,
    x0 INTEGER, y0 INTEGER, x1 INTEGER, y1 INTEGER,
    area_px   INTEGER,
    mean_prob REAL,
    roi_rank  INTEGER,
    PRIMARY KEY (case_id, idx)
);
CREATE INDEX IF NOT EXISTS ix_rois_priority ON rois(priority DESC);
"""


class Storage:
    def __init__(self, path):
        self.con = sqlite3.connect(path)
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)

    def add_case(self, image_path, shape, mode, t_sel, t_an, frac, pose_found):
        cur = self.con.execute(
            "INSERT INTO cases(image_path, width, height, mode, created_at, t_selection_ms,"
            " t_analysis_ms, processed_frac, pose_found) VALUES (?,?,?,?,?,?,?,?,?)",
            (str(image_path), shape[1], shape[0], mode,
             dt.datetime.now().isoformat(timespec="seconds"),
             t_sel * 1e3, t_an * 1e3, frac, int(pose_found)))
        return cur.lastrowid

    def add_regions(self, case_id, rows):
        self.con.executemany("INSERT INTO regions VALUES (?,?,?,?,?)",
                             [(case_id, *r) for r in rows])

    def add_rois(self, case_id, rois):
        self.con.executemany(
            "INSERT INTO rois VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(case_id, r.rank, r.x0, r.y0, r.x1, r.y1, r.score, r.priority, r.region, r.cells)
             for r in rois])

    def add_findings(self, case_id, rows):
        self.con.executemany("INSERT INTO findings VALUES (?,?,?,?,?,?,?,?,?)",
                             [(case_id, i + 1, *r) for i, r in enumerate(rows)])

    def commit(self):
        self.con.commit()
