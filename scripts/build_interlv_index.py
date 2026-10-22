#!/usr/bin/env python3
"""Build a new complete local index; never reads question/scoring inputs.

Run with the isolated retriever interpreter inside the project's offline launcher.
The launcher owns run.json, logs, status and physical CUDA_VISIBLE_DEVICES.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdbench.interlv_retrieval import QwenEmbedder, build_index, validate_official_kb_file
from sdbench.interlv_data import validate_image_exclusion_policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-file", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("cuda:0", "cpu"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-batch-size", type=int,
                        help="Independent image batch, 1..2048; defaults to --batch-size")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--asset-manifest", type=Path,
                        help="Explicit provenance manifest for the authorized one-image exclusion")
    args = parser.parse_args(argv)
    try:
        validate_official_kb_file(args.kb_file)
        policy = None
        excluded = []
        if args.asset_manifest is not None:
            provenance = json.loads(args.asset_manifest.read_text())
            policy = provenance.get('image_exclusion_policy')
            excluded = validate_image_exclusion_policy(policy)
        manifest = build_index(
            args.kb_file, args.image_root, args.output_dir, batch_size=args.batch_size,
            image_batch_size=args.image_batch_size,
            excluded_missing_qids=excluded, exclusion_policy=policy, asset_manifest=args.asset_manifest,
            embedder_factory=lambda: QwenEmbedder(
                args.model_path, device=args.device, attention=args.attention))
    except Exception as error:
        # No KB records, task fields or source image references are printed.
        print(f"index build failed ({type(error).__name__}): {error}", file=sys.stderr)
        return 1
    print(json.dumps({"ready": manifest["ready"], "row_count": manifest["row_count"],
                      "declared_images": manifest["assets"]["declared_images"],
                      "original_blank": manifest["assets"]["original_blank"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
