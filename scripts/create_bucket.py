"""Create the optional MinIO artifact bucket using boto3 (train/etl extra)."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://localhost:9000")
    parser.add_argument("--bucket", default="mlflow-artifacts")
    parser.add_argument("--access-key", default="mastery")
    parser.add_argument("--secret-key", default="mastery_dev_2026")
    args = parser.parse_args()
    try:
        import boto3
        from botocore.exceptions import ClientError
    except ImportError as exc:
        raise SystemExit("bucket creation requires boto3; install the train extra") from exc
    client = boto3.client(
        "s3",
        endpoint_url=args.endpoint,
        aws_access_key_id=args.access_key,
        aws_secret_access_key=args.secret_key,
    )
    try:
        client.create_bucket(Bucket=args.bucket)
        print(f"created bucket {args.bucket}")
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {
            "BucketAlreadyOwnedByYou",
            "BucketAlreadyExists",
        }:
            print(f"bucket {args.bucket} already exists")
        else:
            raise


if __name__ == "__main__":
    main()
