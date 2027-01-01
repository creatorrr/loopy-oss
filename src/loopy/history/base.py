"""The database: one DuckDB file, and the small pictures beside it.

Only one process may write in a DuckDB file, and while it does nobody else can even read. So nobody ever writes in the one that is read: a new one is made beside it and takes
its place in one step, and whoever reads opens the file for each question. That is also what makes forgetting true, because a row that is deleted stays in the file
until something is written over it.

Nothing here needs an index. For some thousand lines a plain look at every vector takes a few milliseconds, while the one that DuckDB has for vectors is still experimental in a file, and
the one for words has to be made anew by hand after each change. Both would also have to be fetched from the net, which is turned off here.
"""

from __future__ import annotations

import os
from pathlib import Path

WORDS, PICTURES = 384, 768  # numbers in a vector
VERSION = 5  # of what is made from a recording. With another one everything is taken in anew
CALM = {"autoinstall_known_extensions": "false", "autoload_known_extensions": "false", "threads": "4"}
TABLES = dict(
    talks="visit VARCHAR PRIMARY KEY, began DOUBLE, ended DOUBLE, zero DOUBLE, folder VARCHAR, made VARCHAR, lines INTEGER, stills INTEGER, left_out INTEGER, there VARCHAR",
    lines=f"id VARCHAR PRIMARY KEY, visit VARCHAR, \"at\" DOUBLE, s DOUBLE, ended DOUBLE, who VARCHAR, text VARCHAR, cut BOOLEAN, here VARCHAR[], strangers BOOLEAN, secret BOOLEAN, "
          f"sound VARCHAR, sound_s DOUBLE, frame INTEGER, film VARCHAR, film_s DOUBLE, vector FLOAT[{WORDS}]",
    stills=f"id VARCHAR PRIMARY KEY, visit VARCHAR, \"at\" DOUBLE, s DOUBLE, file VARCHAR, frame INTEGER, here VARCHAR[], strangers BOOLEAN, secret BOOLEAN, film VARCHAR, film_s DOUBLE, vector FLOAT[{PICTURES}]")


class Base:
    def __init__(self, folder):
        self.folder, self.file = Path(folder), Path(folder) / "history.duckdb"

    def read(self, query, *values):
        """[{column: value}]. The file is open only for so long."""
        if not self.file.exists():
            return []
        import duckdb  # only now, so that something can be closed before the setup
        with duckdb.connect(str(self.file), read_only=True, config=CALM) as con:
            found = con.execute(query, values)
            names = [column[0] for column in found.description]
            return [dict(zip(names, row, strict=True)) for row in found.fetchall()]

    def renew(self, fresh, closed):
        """A new file with the visits that are there already and the ``fresh`` ones, {visit: dict(talk, lines, stills)}, without anything that is closed. Returns how much of
        what was there has gone."""
        import duckdb
        new, gone = self.file.with_suffix(".new"), {}
        for old in (new, Path(f"{new}.wal")):
            old.unlink(missing_ok=True)
        before = os.umask(0o077)
        try:
            with duckdb.connect(str(new), config=CALM) as con:
                for table, columns in TABLES.items():
                    con.execute(f"CREATE TABLE {table} ({columns})")
                if self.file.exists():
                    con.execute(f"ATTACH '{str(self.file).replace(chr(39), chr(39) * 2)}' AS old (READ_ONLY)")
                    keep = [v for v, in con.execute("SELECT visit FROM old.talks").fetchall() if v not in fresh and not closed.whole(v)]
                    con.execute("INSERT INTO talks SELECT * FROM old.talks WHERE list_contains(?, visit)", [keep])
                    for table, ends in (("lines", "ended"), ("stills", "s")):  # what is closed never gets into the new file, so nothing has to be deleted from it
                        rows = con.execute(f"SELECT id, visit, s, {ends} FROM old.{table} WHERE NOT list_contains(?, visit)", [[*fresh]]).fetchall()
                        stay = [i for i, visit, s, end in rows if visit in keep and not closed.shuts(visit, s, end, picture=table == "stills")]
                        gone[table] = len(rows) - len(stay)
                        con.execute(f"INSERT INTO {table} SELECT * FROM old.{table} WHERE list_contains(?, id)", [stay])
                        beside = [i for i, visit, s, end in rows if closed.beside(visit, s, end)]  # of what has been closed since
                        con.execute(f"UPDATE {table} SET secret = true WHERE list_contains(?, id)", [beside])
                    con.execute("DETACH old")
                for name, visit in fresh.items():
                    lines = [row for row in visit["lines"] if not closed.shuts(name, row["s"], row["ended"])]
                    stills = [row for row in visit["stills"] if not closed.shuts(name, row["s"], picture=True)]
                    for table, rows in (("talks", [visit["talk"]]), ("lines", lines), ("stills", stills)):
                        if rows:
                            names = [column.split()[0].strip('"') for column in TABLES[table].split(", ")]
                            con.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(names))})", [[row[column] for column in names] for row in rows])
                con.execute("UPDATE talks SET lines = (SELECT count(*) FROM lines l WHERE l.visit = talks.visit), stills = (SELECT count(*) FROM stills s WHERE s.visit = talks.visit)")
                wanted = {file for file, in con.execute("SELECT file FROM stills").fetchall()}
        finally:
            os.umask(before)
        os.chmod(new, 0o600)
        os.replace(new, self.file)
        for file in (self.folder / "stills").glob("*/*.jpg"):
            if f"{file.parent.name}/{file.name}" not in wanted:
                file.unlink()
        return gone

    def status(self):
        rows = self.read("SELECT count(*) AS talks, coalesce(sum(lines), 0)::INTEGER AS lines, coalesce(sum(stills), 0)::INTEGER AS stills, coalesce(sum(ended - began), 0) / 3600 AS hours, "
                         "coalesce(sum(left_out), 0)::INTEGER AS left_out FROM talks")
        size = lambda files: sum(f.stat().st_size for f in files) / 1e6  # noqa: E731
        return (rows[0] if rows else {}) | dict(database_mb=round(size([self.file]) if self.file.exists() else 0, 1), pictures_mb=round(size((self.folder / "stills").glob("*/*.jpg")), 1))
