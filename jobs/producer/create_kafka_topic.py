#!/usr/bin/env python3
"""Create the raw Bilibili Kafka topic if it does not already exist."""

from __future__ import annotations

import argparse

from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", default="localhost:29092")
    parser.add_argument("--topic", default="bili_video_raw")
    parser.add_argument("--partitions", type=int, default=3)
    parser.add_argument("--replication-factor", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    admin = AdminClient({"bootstrap.servers": args.bootstrap})
    topic = NewTopic(
        args.topic,
        num_partitions=args.partitions,
        replication_factor=args.replication_factor,
    )
    future = admin.create_topics([topic])[args.topic]

    try:
        future.result()
        print(f"created_topic={args.topic}")
    except KafkaException as exc:
        error = exc.args[0]
        if error.code() != KafkaError.TOPIC_ALREADY_EXISTS:
            raise
        print(f"existing_topic={args.topic}")

    metadata = admin.list_topics(topic=args.topic, timeout=10)
    partition_count = len(metadata.topics[args.topic].partitions)
    print(f"partitions={partition_count}")
    print(f"replication_factor={args.replication_factor}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
