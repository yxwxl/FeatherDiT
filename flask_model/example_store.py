"""本地示例存储。示例信息、参考图及封面在同一事务中写入。"""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


def _insert(db, item, refs):
    db.execute("INSERT INTO examples VALUES(?,?,?)",
               (item["id"], json.dumps(item, ensure_ascii=False), json.dumps(refs, ensure_ascii=False)))


class ExampleStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connect(self):
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                self._initialize(db)
            yield db

    @staticmethod
    def _initialize(db):
        """只在首次建库时导入，用户移除的默认示例不会随重启恢复。"""
        db.execute("BEGIN")
        db.execute("CREATE TABLE examples(id TEXT PRIMARY KEY, info TEXT, refs TEXT)")
        db.execute("""CREATE TABLE assets(
            example TEXT REFERENCES examples(id) ON DELETE CASCADE,
            slot INTEGER, mime TEXT, content BLOB, PRIMARY KEY(example, slot))""")
        defaults = Path(__file__).with_name("examples.json").read_text(encoding="utf-8")
        for item in json.loads(defaults):
            refs = item.pop("refs")
            _insert(db, item, refs)
        db.execute("PRAGMA user_version = 1")

    def list_items(self):
        """列表只读取概要，打开示例时再取笔迹与图片。"""
        with self._connect() as db:
            items = db.execute("SELECT info FROM examples ORDER BY rowid")
            return [json.loads(row[0]) for row in items]

    def get(self, key):
        with self._connect() as db:
            row = db.execute("SELECT info, refs FROM examples WHERE id=?", (key,)).fetchone()
        if row:
            return {**json.loads(row[0]), "refs": json.loads(row[1])}

    def asset(self, key, slot):
        with self._connect() as db:
            return db.execute("SELECT mime, content FROM assets WHERE example=? AND slot=?",
                              (key, slot)).fetchone()

    def add(self, item, refs, assets):
        with self._connect() as db:
            _insert(db, item, refs)
            db.executemany("INSERT INTO assets VALUES(?,?,?,?)", assets)

    def remove(self, key):
        # 图片通过外键级联删除。
        with self._connect() as db:
            return db.execute("DELETE FROM examples WHERE id=?", (key,)).rowcount > 0
