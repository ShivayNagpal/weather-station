import importlib


def test_entry_scripts_import():
    # The tests otherwise only cover sw/, so a syntax error in a script the
    # cron runs would ship unnoticed.
    for name in ("sync", "backfill", "load"):
        importlib.import_module(name)
