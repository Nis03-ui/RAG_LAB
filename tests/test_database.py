from pathlib import Path

from rag_lab.database import Database


def test_users_and_documents_are_isolated(tmp_path: Path):
    database = Database(tmp_path / "test.sqlite3")
    database.create_user("user-a", "alice", "hash-a")
    database.create_user("user-b", "bob", "hash-b")
    database.create_document("doc-a", "user-a", "a.txt", "/tmp/a.txt", "hash-a")

    assert len(database.list_documents("user-a")) == 1
    assert len(database.list_documents("user-b")) == 0
    assert database.delete_document("user-b", "doc-a") is None
    assert database.delete_document("user-a", "doc-a") == "/tmp/a.txt"
