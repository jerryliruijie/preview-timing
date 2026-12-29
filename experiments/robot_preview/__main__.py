"""Offline entry points. Never load model weights from the CLI."""
import argparse
from dataclasses import replace
from pathlib import Path

from .config import load_config
from .runner import analyze_run, run_offline, run_synthetic


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("synthetic", "offline"):
        parser = commands.add_parser(name)
        parser.add_argument("--config", default="pilot",
                            help="baseline, diagnostic, pilot, full, or a JSON file")
        parser.add_argument("--method", choices=("visibility", "difference"))
        parser.add_argument("--episodes", type=int, default=12 if name == "synthetic" else None)
        parser.add_argument("--out", type=Path, required=True, help="New output directory")
        if name == "offline":
            parser.add_argument("--input", type=Path, required=True, help="Directory of NPZ prefixes")
    commands.add_parser("analyze").add_argument("out", type=Path, help="Existing completed run")
    args = cli.parse_args()
    try:
        if args.command == "analyze":
            summary = analyze_run(args.out)
        else:
            config = load_config(args.config)
            if args.method:
                config = replace(config, preview_method=args.method)
            if args.command == "synthetic":
                summary = run_synthetic(config, args.episodes, args.out)
            else:
                summary = run_offline(config, args.input, args.out, args.episodes)
    except FileExistsError as err:
        cli.error(f"Output exists. Use a fresh directory: {err.filename}")
    except (ValueError, OSError, TypeError) as err:
        cli.error(str(err))
    print(summary["config"]["source"], summary["n_episodes"], "episodes,",
          summary["n_records"], "conditions logged. See", args.out / "report.html")
    failed = sum(r["execution_status"][s] for r in summary["conditions"].values()
                 for s in ("error", "timeout"))
    if failed:
        print(f"{failed} execution errors/timeouts. Inspect episodes.jsonl.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
