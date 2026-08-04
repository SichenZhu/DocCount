# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

from doccount_eval.dataset import selected_indices


def test_shards_are_disjoint_and_complete():
    shards = [selected_indices(17, shard_id=i, num_shards=4) for i in range(4)]
    flattened = [index for shard in shards for index in shard]
    assert len(flattened) == len(set(flattened))
    assert sorted(flattened) == list(range(17))


def test_limit_is_applied_after_sharding():
    assert selected_indices(20, shard_id=1, num_shards=3, limit=2) == [1, 4]
