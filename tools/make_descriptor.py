"""Write a sealed submission.json for Agenthon 2026 Track 2.

Usage (run from this folder, ideally inside your own image -- see HOW-TO-SUBMIT.md):

    python3 make_descriptor.py --phase dev   --image docker.io/<user>/agenthon-t2@sha256:<64 hex>
    python3 make_descriptor.py --phase final --image docker.io/<user>/agenthon-t2@sha256:<64 hex> --uses-house-model

Then pack it (asks for the Team Key on a hidden prompt):

    qfbench2 submission pack --descriptor submission.json --team-number <N> --out submission.zip
"""

import argparse
import json
import pathlib
import re
import sys

import qfbench2_common
from qfbench2_common.contracts.descriptor import SubmissionDescriptor, seal_descriptor_digest

HOUSE_MODEL_ROW = {
    "name": "nvidia/nemotron-3-super-120b-a12b",
    "version": "rl-030326-fp8",
    "revision": "rl-030326-fp8",
    "training_cutoff": "unpublished",
    "access": "api",
}


def parse_image(ref: str) -> dict:
    m = re.fullmatch(r"(?:(?P<reg>[^/]+\.[^/]+|localhost(?::\d+)?)/)?(?P<repo>[a-z0-9._/-]+)@(?P<dig>sha256:[0-9a-f]{64})", ref.strip())
    if not m:
        sys.exit(
            "--image must look like docker.io/<user>/<repo>@sha256:<64 hex>  (pin by DIGEST, not a tag).\n"
            f"got: {ref!r}"
        )
    registry = m.group("reg") or "docker.io"
    repo = m.group("repo")
    if registry == "docker.io" and "/" not in repo:
        repo = "library/" + repo
    return {"registry": registry, "repository": repo, "digest": m.group("dig")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dev", "final"], required=True)
    ap.add_argument("--image", required=True, help="registry/repo@sha256:<digest>")
    ap.add_argument("--uses-house-model", action="store_true",
                    help="declare the House model (only if the image actually calls it)")
    ap.add_argument("--license", default="MIT")
    ap.add_argument("--out", default="submission.json")
    a = ap.parse_args()

    fixtures = pathlib.Path(qfbench2_common.__file__).parent / "contracts/fixtures/c5"
    d = json.loads((fixtures / f"forecasting_{a.phase}.json").read_text())
    d.pop("descriptor_digest", None)
    d["image"] = parse_image(a.image)
    d["image_access"] = "public"
    d["category"] = "api"
    d["models"] = [HOUSE_MODEL_ROW] if a.uses_house_model else []
    d["license"] = a.license
    d["team_id"] = "team-placeholder"  # `qfbench2 submission pack` replaces this with your derived id

    sealed = seal_descriptor_digest(d)
    SubmissionDescriptor.from_mapping(sealed)  # full parser check, not just JSON Schema
    # `pack` derives team_id from your team number + Team Key and reseals, so leave both out here.
    out = {k: v for k, v in sealed.items() if k not in ("team_id", "descriptor_digest")}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {a.out}: competition_id={sealed['competition_id']} phase={sealed['phase']} "
          f"image={sealed['image']['repository']}@{sealed['image']['digest'][:19]}... "
          f"models={len(sealed['models'])}")


if __name__ == "__main__":
    main()
