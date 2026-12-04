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

"""Config of the MLA cache write kernel and the heuristics that choose it."""

# Dimensions.
#   group_tokens  cache positions of a group, whole cache tiles

import pydantic

# Note (david): a group's copies overlap the group before; a short group hides
# little and a long one lengthens the unhidden first reads and last writes.
GROUP_TOKENS = 1024


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class MlaCacheWriteConfig:
    """Cache positions of a group."""

    group_tokens: pydantic.PositiveInt


def default_mla_cache_write_config() -> MlaCacheWriteConfig:
    return MlaCacheWriteConfig(group_tokens=GROUP_TOKENS)
