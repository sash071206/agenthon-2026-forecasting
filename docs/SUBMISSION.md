# How an entry is submitted

An Agenthon upload is not code: it is a small zip that **points to** a public Docker image by
its digest and **proves which team** is submitting. The organisers pull the image and run it on
their own machines, offline, on cards built after uploads close.

## 1. Build and test the image

```bash
docker build --platform linux/amd64 -t <user>/agenthon-t2:final .
docker run --rm --network=none \
  -v "$PWD/<unit-dir>:/input:ro" -v "$PWD/output:/output" \
  <user>/agenthon-t2:final \
  forecast --panels /input/panels --text /input/text --asof 2024-06-28 --out /output/forecast.parquet
```

`--network=none` proves the forecaster does not depend on the internet. (The text layer simply
reports "no House model endpoint in this run" and leaves the width unchanged.)

## 2. Push and pin by digest

```bash
docker push <user>/agenthon-t2:final
# -> final: digest: sha256:62bb7ca4...   (the image's content hash)
```

The organisers pull `docker.io/<user>/agenthon-t2@sha256:...`, never the tag, so the image
that ran is exactly the image that was submitted. The repository must allow anonymous pulls.

## 3. Write `submission.json`

```bash
python3 tools/make_descriptor.py --phase final --uses-house-model \
  --image docker.io/<user>/agenthon-t2@sha256:<64 hex>
```

It starts from the toolkit's published fixture for Track 2's Final, sets the image, category
`api` and the House model disclosure (`nvidia/nemotron-3-super-120b-a12b`, snapshot
`rl-030326-fp8`), and validates it with the toolkit's own parser.

## 4. Pack with a team proof

```bash
qfbench2 submission pack --descriptor submission.json --team-number <N> --out submission.zip
```

`pack` asks for the Team Key on a hidden prompt and:

- derives `team_id = "team-" + sha256("agenthon2026-team-alias:<N>:<key>")[:32]`;
- seals the descriptor (`descriptor_digest`, an RFC 8785 canonical-JSON SHA-256);
- writes `team-claim.json` with an HMAC proof bound to the exact `submission.json` bytes.

The key itself never enters the zip. A mistyped key produces a different `team_id`, which is
the check that caught a paste error before the real upload.

On Windows the hidden prompt sometimes receives nothing from a paste; running `pack` inside the
image with the key passed as an environment variable and written to a 0600 file avoids it:

```powershell
docker run --rm -v "${PWD}:/work" -w /work -e TK=<key> <user>/agenthon-t2:final sh -c `
  'umask 077; printf %s $TK > /tmp/k; qfbench2 submission pack --descriptor submission.json --team-number <N> --team-key-file /tmp/k --out submission.zip --force'
```

## 5. Upload

CodaBench, Track 2, *My Submissions* -> *Final & Verification*, the zip exactly as packed. The
first upload from an account links it to the team. Track 2 allowed one Final upload (later two;
the later one counts). Keep the image public until results are published.

**Never commit or publish** the Team Key, `submission.zip`, `submission.json` or
`team-claim.json` (all git-ignored here).
