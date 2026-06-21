"""
Agentmark pipeline for carnatic_raga code provenance.

Use this script when generating code with an LLM for this project.
Each run produces a signed manifest that proves the code was AI-generated.

Setup (one-time):
    1. Generate a key pair:
           python agentmark/pipeline.py keygen
    2. Register the pipeline ID + public key at https://agentmark.dev
    3. Add to .env:
           AGENTMARK_PIPELINE_ID=carnatic-raga-v1
           AGENTMARK_PRIVATE_KEY_PATH=agentmark/pipeline_key.der
           ANTHROPIC_API_KEY=...

Usage:
    python agentmark/pipeline.py generate \\
        --task "Add FTANetCarnatic pitch extractor" \\
        --challenge <token-from-github-app>
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path


def keygen():
    """Generate an Ed25519 key pair for pipeline signing."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import (
        Encoding, PrivateFormat, PublicFormat, NoEncryption,
    )

    private_key = Ed25519PrivateKey.generate()
    priv_bytes = private_key.private_bytes(Encoding.DER, PrivateFormat.PKCS8, NoEncryption())
    pub_bytes = private_key.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)

    key_dir = Path(__file__).parent
    (key_dir / "pipeline_key.der").write_bytes(priv_bytes)
    (key_dir / "pipeline_key.pub.der").write_bytes(pub_bytes)

    print("Keys written to agentmark/pipeline_key.der (private) and .pub.der (public)")
    print("Register the PUBLIC key at https://agentmark.dev — never share the private key.")
    print(f"\nPublic key (hex): {pub_bytes.hex()}")


def generate(task: str, challenge: str, prompt: str | None = None):
    """Call Claude with agentmark provenance and write the manifest."""
    import agentmark

    pipeline_id = os.environ.get("AGENTMARK_PIPELINE_ID", "carnatic-raga-v1")
    key_path = Path(os.environ.get("AGENTMARK_PRIVATE_KEY_PATH", "agentmark/pipeline_key.der"))

    if not key_path.exists():
        sys.exit(f"Private key not found at {key_path}. Run: python agentmark/pipeline.py keygen")

    private_key_bytes = key_path.read_bytes()

    if prompt is None:
        prompt = (
            f"You are helping develop the carnatic_raga Python project "
            f"(BiLSTM+attention Carnatic raga classifier). Task: {task}"
        )

    print(f"Calling Claude for task: {task}")
    result = agentmark.call(
        provider="anthropic",
        model="claude-sonnet-4-6",
        prompt=prompt,
        challenge_token=challenge,
    )

    manifest = agentmark.sign(
        result=result,
        pipeline_key=pipeline_id,
        private_key_bytes=private_key_bytes,
    )

    # Save manifest alongside generated code
    out_dir = Path("agentmark/manifests")
    out_dir.mkdir(exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    manifest_path = out_dir / f"{ts}_{pipeline_id}.json"
    manifest_path.write_text(json.dumps(manifest.__dict__, indent=2))

    print(f"\nManifest written to: {manifest_path}")
    print(f"Generated code:\n{'─' * 60}\n{result.code}\n{'─' * 60}")
    print(
        "\nTo include provenance in your commit message, add:\n"
        f"  agentmark: {manifest_path}"
    )
    return result, manifest


def verify_manifest(manifest_path: str):
    """Verify a previously generated manifest."""
    import agentmark

    data = json.loads(Path(manifest_path).read_text())
    manifest = agentmark.Manifest(**data)

    # Re-fetch raw bytes would normally come from the stored log;
    # here we do a structural verification (no provider re-call needed).
    print(f"Manifest version:  {manifest.version}")
    print(f"Pipeline:          {manifest.pipeline_key}")
    print(f"Provider/model:    {manifest.provider} / {manifest.model}")
    print(f"Timestamp:         {manifest.timestamp}")
    print(f"Challenge echoed:  {manifest.challenge_echo_verified}")
    print(f"Signature present: {manifest.signature is not None}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agentmark pipeline for carnatic_raga")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("keygen", help="Generate Ed25519 key pair")

    gen = sub.add_parser("generate", help="Generate code with provenance")
    gen.add_argument("--task", required=True, help="Task description")
    gen.add_argument("--challenge", required=True, help="Challenge token from GitHub App")
    gen.add_argument("--prompt", help="Override default prompt")

    ver = sub.add_parser("verify", help="Verify a manifest file")
    ver.add_argument("manifest", help="Path to manifest JSON")

    args = parser.parse_args()

    if args.cmd == "keygen":
        keygen()
    elif args.cmd == "generate":
        generate(args.task, args.challenge, args.prompt)
    elif args.cmd == "verify":
        verify_manifest(args.manifest)
