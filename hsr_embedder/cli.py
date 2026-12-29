"""One foreground command per notebook run. All outputs are safe summaries."""

from __future__ import annotations

import argparse
import json
import logging
from contextlib import closing
from pathlib import Path

import psycopg

from .config import Config, Failure, Paused, database_url, environment
from .corpus import Corpus
from .database import VERSION, Database, migrate
from .encoder import runtime_info
from .gateway import Gateway
from .parallel import EncoderPool
from .pipeline import Pipeline


def execute(args) -> dict:
    env = environment(args.source_env)
    if args.command == "db":
        migrate(database_url(env))
        return {"outcome": "schema_ready", "version": VERSION}
    cfg = Config.load(env)
    with (
        closing(Database(cfg.db_url, cfg.alias, cfg.attempts)) as db,
        closing(Gateway(cfg)) as api,
        closing(Corpus(cfg)) as source,
        closing(EncoderPool(cfg)) as encoder,
    ):
        pipeline = Pipeline(cfg, db, api, source, encoder)
        if args.command == "check":
            runtime = runtime_info(cfg.device, cfg.gpu_count)
            return {**pipeline.check(), "runtime": runtime}
        if args.command == "status":
            return pipeline.status()
        if args.command == "plan":
            api.check(write=False)
            return pipeline.preview()
        if args.command == "verify":
            return pipeline.verify()
        if args.command == "rollback":
            return pipeline.sync(rollback_to=args.collection)
        return pipeline.sync(allow_large_drop=args.allow_large_drop)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="hsr-embedder")
    parser.add_argument(
        "--source-env", type=Path, help="Local scraper .env with DB_URL and bucket access"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "status", "plan", "verify"):
        commands.add_parser(name)
    commands.add_parser("db").add_argument("operation", choices=["upgrade"])
    commands.add_parser("rollback").add_argument("collection")
    commands.add_parser("sync").add_argument("--allow-large-drop", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("hsr").setLevel(logging.INFO)
    try:
        result = execute(args)
    except Paused as exc:
        result = {"outcome": "paused", "reason": str(exc)}
    except Failure as exc:
        print(json.dumps({"outcome": "failed", "reason": str(exc)}))
        return 1
    except psycopg.Error as exc:
        print(json.dumps({"outcome": "failed", "reason": "PostgreSQL error", "sqlstate": exc.sqlstate}))
        return 1
    except KeyboardInterrupt:
        print('{"outcome":"interrupted"}')
        return 130
    except Exception as exc:
        # External libraries can include full connection details in exceptions.
        print(json.dumps({"outcome": "failed", "reason": type(exc).__name__}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0
