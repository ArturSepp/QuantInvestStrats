"""SQL engine contracts using only an in-memory database and temporary settings."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
import yaml


@pytest.fixture
def sql():
    """Keep SQLAlchemy optional for core installations."""
    pytest.importorskip("sqlalchemy")
    from qis import sql_engine

    return sql_engine


def test_settings_reject_python_tags(sql, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Safe loading rejects a Python-specific tag even in an unused setting."""
    monkeypatch.setattr(sql, "__file__", str(tmp_path / "sql_engine.py"))
    settings = tmp_path / "settings.yaml"
    settings.write_text("test: 'sqlite://'\n", encoding="utf-8")
    engine = sql.get_engine("test")
    try:
        assert engine.dialect.name == "sqlite"
    finally:
        engine.dispose()

    settings.write_text("test: 'sqlite://'\nother: !!python/tuple [1, 2]\n", encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        sql.get_engine("test")


@pytest.fixture
def engine(sql) -> Iterator:
    """Create an independent SQLAlchemy database for each round trip."""
    db = sql.create_engine("sqlite://")
    try:
        yield db
    finally:
        db.dispose()


@pytest.mark.parametrize("stored_index, drop", [(False, True), (True, True), (True, False)])
def test_load_optional_sql_index(sql, engine, stored_index: bool, drop: bool) -> None:
    """Respect the requested index and remove only a present SQL index on request."""
    data = pd.DataFrame({"timestamp": [10, 20], "value": [3, 5]})
    data.to_sql("series_x", engine, index=stored_index)
    actual = sql.load_df_dict_from_sql(engine, "series", ["x"], drop_sql_index=drop)["x"]
    expected = data.set_index("timestamp")
    if stored_index and not drop:
        expected.insert(0, "index", [0, 1])
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("fail_append", [False, True])
def test_truncate_append_transaction(sql, engine, fail_append: bool) -> None:
    """Exercise SQLAlchemy execution, identifier quoting and rollback on a failed append."""
    from sqlalchemy import event

    old = pd.DataFrame({"value": [1]}, index=pd.Index([10], name="timestamp"))
    new = pd.DataFrame({"value": [2]}, index=pd.Index([20], name="timestamp"))
    sql.save_df_dict_to_sql(engine, "Market Data", {"x": old}, schema="main")
    seen = []

    @event.listens_for(engine, "before_cursor_execute", retval=True)
    def emulate_truncate(conn, cursor, statement, parameters, context, executemany):
        # SQLite lacks TRUNCATE. Substitute DELETE only at the driver boundary, after
        # SQLAlchemy has accepted and compiled the executable statement.
        if statement.startswith("TRUNCATE TABLE "):
            seen.append(statement)
            return 'DELETE FROM main."Market Data_x"', parameters
        if fail_append and statement.startswith("INSERT INTO "):
            raise RuntimeError("append failed")
        return statement, parameters

    def replace() -> None:
        sql.save_df_dict_to_sql(
            engine, "Market Data", {"x": new}, schema="main", if_exists="truncate-append"
        )

    if fail_append:
        with pytest.raises(RuntimeError, match="append failed"):
            replace()
    else:
        replace()
    actual = sql.load_df_dict_from_sql(engine, "Market Data", ["x"], schema="main")["x"]
    pd.testing.assert_frame_equal(actual, old if fail_append else new)
    assert seen == ['TRUNCATE TABLE main."Market Data_x"']
