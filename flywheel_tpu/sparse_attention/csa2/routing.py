# Copyright 2026 heavyball-research
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-request routing of a selection call between its modes.

A request attends sparse (each token its own gathered records) or
masked-dense (its first RECORD_SLOTS records read from its pages as tiles a
step's tokens share, each token masked to its selection). The rule takes
the call's shapes, the request's tokens and the most records a token of it
sees. Either mode writes each token's gathered rows, so a call on gathered
records attends every token sparse.
"""

import jax
import jax.numpy as jnp

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.sparse_attention.csa2.gather import request_records
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import (
    ONE_RUN,
    RECORD_SLOTS,
)

# Note (david): a masked-dense step reads RECORD_SLOTS records a tile, so a
# request of tokens that see at most that many records may take it. It pays
# only in a call of one run a step and at least MIN_MASKED_DENSE_CALL_TOKENS
# tokens a request (prefill and mixed); any other call routes no request.
MAX_MASKED_DENSE_RECORDS = RECORD_SLOTS
MIN_MASKED_DENSE_CALL_TOKENS = 8
# Note (david): the TensorCore copies a one-dimensional array in whole tiles
# of NUM_LANES entries, so it reads a page's scales only from pages of at
# least that many records.
MIN_MASKED_DENSE_PAGE_RECORDS = NUM_LANES
# The route of a sparse request.
SPARSE_ROUTE = -1


def has_masked_dense(
    page_records: int, layout: str, num_tokens: int, num_requests: int
) -> bool:
    """Whether a call of the layout, of num_tokens tokens of num_requests
    requests on record pages of page_records, may route a request
    masked-dense."""
    return (
        page_records >= MIN_MASKED_DENSE_PAGE_RECORDS
        and layout == ONE_RUN
        and num_tokens >= MIN_MASKED_DENSE_CALL_TOKENS * num_requests
    )


def request_routes(cu_q_lens: jax.Array, record_lens: jax.Array) -> jax.Array:
    """(B,) int32 routes of a call's requests (cu_q_lens (B + 1,),
    record_lens (T,) int32): a masked-dense request's visible records (the
    most a token of it sees), SPARSE_ROUTE for a sparse one."""
    records = request_records(cu_q_lens, record_lens)
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    is_masked = (q_lens > 0) & (records <= MAX_MASKED_DENSE_RECORDS)
    return jnp.where(is_masked, records, SPARSE_ROUTE).astype(jnp.int32)
