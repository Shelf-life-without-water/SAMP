import importlib
import sys

COMMANDS = {
    "assets": "assets",
    "prepare": "prepare",
    "pretrain": "pretrain",
    "finetune": "finetune",
    "evaluate": "evaluate",
    "features": "features",
    "probe": "probe",
    "events": "analysis.events",
    "representations": "analysis.representations",
    "prototypes": "analysis.prototypes",
    "forced-choice": "analysis.forced_choice",
    "layer-probes": "layer_probes",
    "convert": "convert",
    "aggregate": "report",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("python -m maple COMMAND --help\n\n" + "\n".join(COMMANDS))
        return
    key = sys.argv.pop(1)
    if key not in COMMANDS:
        raise SystemExit(f"Unknown command {key}. Run python -m maple --help.")
    sys.argv[0] = "python -m maple " + key
    importlib.import_module("." + COMMANDS[key], __package__).main()


if __name__ == "__main__":
    main()
