"""Build the SIF of the preprocessing pipeline (HD-BET, ECLARE, HACA3+, artifact_scoring).

Run on a node with internet access where `singularity build --fakeroot` is allowed (or build
elsewhere and pass the result with PREPROC_SIF). Writes a JSON record (definition hash, build
arguments, installed versions and commits, SHA-256) beside the SIF and refuses to overwrite an
existing image.

  pixi run --locked prepare-preproc-image
  pixi run --locked prepare-preproc-image --build-arg HACA3_PLUS_REF=<commit>
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.container_runtime import BUILT_IMAGES, ROOT, image_path, runtime


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-arg", action="append", default=[], metavar="KEY=VALUE",
                        help="Override an %%arguments value of the definition, e.g. HACA3_PLUS_REF=<commit>.")
    parser.add_argument("--no-fakeroot", action="store_true", help="Build without --fakeroot (e.g. as root).")
    args = parser.parse_args(argv)
    name = runtime()
    if name == "docker":
        raise SystemExit("Set CONTAINER_RUNTIME=singularity (or apptainer) to build the SIF.")
    for item in args.build_arg:
        if "=" not in item:
            parser.error(f"--build-arg {item}: expected KEY=VALUE")
    definition = ROOT / BUILT_IMAGES["preproc"][1]
    target = image_path("preproc")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            print(f"Keeping {target}; remove it or set PREPROC_SIF to build a new image.", flush=True)
            return
        cmd = [name, "build"] + ([] if args.no_fakeroot else ["--fakeroot"])
        for item in args.build_arg:
            cmd += ["--build-arg", item]
        partial = target.with_name(target.name + ".partial")
        subprocess.run(cmd + ["--force", str(partial), str(definition)], check=True)
        versions = subprocess.run([name, "exec", str(partial), "cat", "/opt/inim-preproc/versions.json"],
                                  check=True, capture_output=True, text=True).stdout
        partial.replace(target)
        record = {"definition": str(definition.relative_to(ROOT)), "definition_sha256": sha256(definition),
                  "build_args": args.build_arg, "versions": json.loads(versions), "sha256": sha256(target)}
        target.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"Prepared {target}", flush=True)


if __name__ == "__main__":
    main()
