"""Persistenza SQLite delle recensioni classificate."""

import sqlite3
from pathlib import Path


class RecensioniDB:
    def __init__(self, percorso: str | Path = "feedback.db") -> None:
        self.percorso = Path(percorso)
        self.conn = sqlite3.connect(self.percorso)
        self.conn.row_factory = sqlite3.Row

    def crea_tabella(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recensioni (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    sentiment TEXT    NOT NULL,
                    critica   INTEGER NOT NULL CHECK (critica IN (0, 1)),
                    sintesi   TEXT    NOT NULL
                )
                """
            )

    def svuota(self) -> None:
        """Rimuove i record precedenti, per esecuzioni ripetibili."""
        with self.conn:
            self.conn.execute("DELETE FROM recensioni")

    def salva_recensione(self, sentiment: str, critica: bool, sintesi: str) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO recensioni (sentiment, critica, sintesi) VALUES (?, ?, ?)",
                (sentiment, 1 if critica else 0, sintesi),
            )
        return cur.lastrowid

    def estrai_statistiche(self) -> list[dict]:
        cur = self.conn.execute(
            "SELECT sentiment, COUNT(*) AS totale, SUM(critica) AS critiche "
            "FROM recensioni GROUP BY sentiment ORDER BY totale DESC"
        )
        return [dict(r) for r in cur.fetchall()]

    def chiudi(self) -> None:
        self.conn.close()


if __name__ == "__main__":
    db = RecensioniDB(":memory:")
    db.crea_tabella()
    db.salva_recensione("POSITIVO", False, "Spedizione veloce, prodotto eccellente")
    db.salva_recensione("NEGATIVO", True, "Pacco danneggiato, assistenza assente")
    print(db.estrai_statistiche())
    db.chiudi()
