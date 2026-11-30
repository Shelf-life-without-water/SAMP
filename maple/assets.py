import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path


@dataclass(frozen=True)
class Release:
    repo: str
    revision: str
    weight: str
    sha256: str
    companions: tuple = ()


EAT_CODE = ("config.json", "model_core.py", "eat_model.py")
RELEASES = {
    "audiomosaic": Release(
        "hanxunh/AudioMosaic-vit-b16-pretrained",
        "2a093905c11778084e544d5a9e175c11fbcc77dc",
        "model.safetensors",
        "289d7a9f8204de9919669b9037a339a0f82834f002e30ac6c0ff240d00f0b505",
    ),
    "audiomae": Release(
        "DennisHung/Pre-trained_AudioMAE_weights",
        "a0bc29c1ce47cee137bd2f722232be00f7aa3381",
        "pretrained.pth",
        "5a71507cf57513fd513c76c72c74b6396787c1e345bd93936ac154185a75dc29",
    ),
    "beats": Release(
        "lpepino/beats_ckpts",
        "a2ddb6b0411c39942ae144a6414872e14e5a4329",
        "BEATs_iter3.pt",
        "8d1b234032a9ccff353612dc6c20982346dc2968b205b79d97303eb5e77bfb34",
    ),
    "eat": Release(
        "worstchan/EAT-base_epoch30_pretrain",
        "6eb95936bf1061cacee1c0b89404a1aca9a3c62a",
        "model.safetensors",
        "8623072d09aac4f3ad1168b4fed3a24e4f68fe1da25b9fe733375efb237e5f48",
        EAT_CODE,
    ),
    "sslam": Release(
        "ta012/SSLAM_pretrain",
        "af71a4b50473c14efdfaeeffc8636e37692576f7",
        "model.safetensors",
        "8ec670adb241c710422ddd894ff1bade142ef0b25cf1ee68577aa45f89432298",
        EAT_CODE,
    ),
}


def model_id(name):
    key = "".join(c for c in name.lower() if c.isalnum())
    if key == "beatsiter3":
        key = "beats"
    if key not in RELEASES:
        raise KeyError(f"Unknown baseline {name!r}. Choose from {', '.join(RELEASES)}")
    return key


def default_root():
    return Path("assets")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_weight(path, release):
    actual = digest(path)
    if actual != release.sha256:
        raise ValueError(
            f"Wrong checkpoint at {path}. Expected SHA-256 {release.sha256}, got {actual}."
        )


def paths(name, cfg):

    name = model_id(name)
    release = RELEASES[name]
    root = Path(cfg.get("assets_root") or default_root()).expanduser()
    model_dir = Path(cfg.get("model_dir") or root / name).expanduser()
    weight = Path(cfg.get("checkpoint") or model_dir / release.weight).expanduser()
    if not cfg.get("model_dir") and cfg.get("checkpoint"):
        model_dir = weight.parent
    return [weight, *(model_dir / file for file in release.companions)]


def check_assets(name, cfg):

    key = model_id(name)
    files = paths(key, cfg)
    missing = [str(f) for f in files if not f.is_file()]
    return {
        "model": key,
        "checkpoint": str(files[0]),
        "files": list(map(str, files)),
        "ready": not missing,
        "missing": missing,
        "expected_weight_sha256": RELEASES[key].sha256,
    }


def prepare(name, root=None, *, model_dir=None):

    name = model_id(name)
    rel = RELEASES[name]
    dest = (
        Path(model_dir).expanduser()
        if model_dir
        else Path(root or default_root()).expanduser() / name
    )
    dest.mkdir(parents=True, exist_ok=True)
    targets = [dest / filename for filename in (*rel.companions, rel.weight)]
    if all(path.is_file() for path in targets):
        verify_weight(targets[-1], rel)
        return dest
    from huggingface_hub import hf_hub_download

    for filename in (*rel.companions, rel.weight):
        hf_hub_download(
            repo_id=rel.repo,
            revision=rel.revision,
            filename=filename,
            local_dir=str(dest),
        )
    verify_weight(dest / rel.weight, rel)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root(),
        help="parent containing audiomae/, beats/, eat/ and sslam/",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(RELEASES),
        type=model_id,
        help="one or more public baselines",
    )
    args = parser.parse_args()
    for name in args.models:
        dest = prepare(name, args.root)
        rel = RELEASES[name]
        print(f"{name}: {dest.resolve()}  {rel.repo}@{rel.revision}", flush=True)


if __name__ == "__main__":
    main()
