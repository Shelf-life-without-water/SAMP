import argparse
from pathlib import Path

from .checkpoints import atomic_save, encoder_from_file
from .runtime import read_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--architecture", default="configs/model.json")
    p.add_argument(
        "--trusted-legacy",
        action="store_true",
        help="Allow Python pickle objects in a checkpoint you created locally.",
    )
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    net, arch = encoder_from_file(
        a.checkpoint, read_config(a.architecture), trusted_legacy=a.trusted_legacy
    )
    atomic_save(
        dict(kind="encoder", architecture=arch, encoder=net.cpu().state_dict()),
        a.output,
    )


if __name__ == "__main__":
    main()
