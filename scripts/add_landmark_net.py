"""Add a landmark network checkpoint (nose and pharynx) to your model library, so that Analyse offers it.

    uv run python scripts/add_landmark_net.py landmark_net.pt --id nose-pharynx --setup lab:nir-flv [--default --reason "..."]

``--default`` makes it the setup's default landmark model for you; the lab's
defaults change with ``scripts/publish.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from worm_pose_gen import library
from worm_pose_gen.landmark_net import load_landmark_net
from worm_pose_gen.library.models import LANDMARK_OUTPUTS
from worm_pose_gen.model_eval import add_library_arguments, libraries_from


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--id", required=True, help="its id in your library")
    parser.add_argument("--name", default=None, help="its name in the app (default: the id)")
    parser.add_argument("--setup", required=True, help="the setup it is for, e.g. lab:nir-flv")
    parser.add_argument("--notes", default="", help="what it was trained on")
    parser.add_argument("--default", action="store_true", help="make it your default landmark model for the setup")
    parser.add_argument("--reason", default="", help="why the default changes (required with --default)")
    add_library_arguments(parser)
    args = parser.parse_args(argv)
    if args.default and not args.reason.strip():
        parser.error("--default needs a --reason")
    libraries = libraries_from(args)
    setup = library.get_setup(libraries, args.setup)
    network = load_landmark_net(args.checkpoint, "cpu")  # refuses any other kind of checkpoint
    card = library.create_model(libraries, args.id, {
        "name": args.name or args.id, "kind": "landmark_net", "setup": setup.ref, "outputs": list(LANDMARK_OUTPUTS),
        "inputs": library.make_inputs(network.lags, fps=setup.fps, pixel_size_um=setup.pixel_size_um, preprocessing="raw"), "notes": args.notes,
    }, args.checkpoint)
    if args.default:
        library.set_default(libraries, setup.ref, "landmarks", card.ref, reason=args.reason)
    print(f"added {card.ref} for {setup.ref}" + (" (your default)" if args.default else ""))


if __name__ == "__main__":
    main()
