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

"""Fitted TPU cost parameters by operator, device, and dtype."""

# Paged attention cost coefficients for TPU v6 bfloat16.
PAGED_TPU_V6_BF16 = dict(
    device="TPU v6",
    dtype="bfloat16",
    const=1.5539045700381503e-21,
    program=0.0005217969083099761,
    kv_stage=1.2795220344691001e-24,
    qtiles=0.0005882329775843738,
    pad=1.6294155345365984e-06,
    fragments=0.00012198975497521119,
    work=8.99406308777745e-09,
)

# BWD cost coefficients for TPU v6 bfloat16.
BWD_TPU_V6_BF16 = dict(
    device="TPU v6",
    dtype="bfloat16",
    compute=0.0,
    underfill=0.0,
    overflow=8.20098e-05,
    fold_underfill=0.1400,
    fold_overflow=0.0001,
    d64_overflow=0.0,
    d64_threshold=2.0,
    vector=3.2063894,
    mask=0.32083615,
    dma=0.037903559,
    step=0.00041590239,
    tile=0.0,
)

# MLA prefill cost constants and efficiency tables.
MLA_PREFILL_CALIBRATION = {
    "TPU v6e": {
        "bfloat16": dict(
            c_blocks=0.000427566299,
            c_rows=0,
            c_qcopy=6.49528882e-07,
            c_item_rows=7.84661985e-07,
            block_efficiency=(
                (128, 0),
                (256, 1.82354526e-10),
                (384, 1.66833546e-09),
                (512, 1.42998973e-09),
                (640, 2.20455601e-09),
                (768, 1.77823624e-09),
                (896, 2.35554019e-09),
                (1024, 2.07543154e-09),
                (1152, 2.45145984e-09),
                (1280, 2.85572942e-09),
                (1408, 2.54394027e-09),
                (1536, 6.73091273e-09),
                (1664, 5.91868625e-09),
                (1792, 6.52013609e-09),
                (1920, 5.93003549e-09),
                (2048, 5.94766305e-09),
            ),
            group_efficiency=(
                (64, 5.85656332),
                (128, 1.31),
                (256, 1),
                (512, 1.04906293),
                (1024, 1.06337766),
            ),
            block_q_efficiency=(
                (32, 1.45449619),
                (64, 1.19949166),
                (96, 1.01134463),
                (128, 1),
                (192, 1.01181693),
                (256, 1.02307855),
            ),
            calibrated_on="TPU v6e bfloat16 prefill, pages 128/256/512/1024",
        ),
    },
}

# KDA prefill cost weights (eight terms, including padding).
KDA_TPU_V6_BF16 = dict(
    device="TPU v6",
    dtype="bfloat16",
    const=0.08049131811715315,
    program=6.443745397667113,
    tiles=1.5297503371774142,
    dma=0.5655031674281756,
    state=199.29326234969514,
    conv=0.33659729764881946,
    math=65.29130638687904,
    pad=1.0738466008184924,
)

# GDN prefill cost weights (ten terms).
GDN_TPU_V6_BF16 = dict(
    device="TPU v6",
    dtype="bfloat16",
    const=0.04395755946175585,
    program=0.0014398765098844934,
    step=0.0,
    tile=0.0014528942309953565,
    dma=0.19589781060804334,
    halo=0.9591496646051126,
    chunk_math=0.06276958748175385,
    state_math=0.04976304205169004,
    conv_math=0.23714612980919747,
    pad=0.3838682712033576,
)

# Packed KV-cache decode cost constants.
KVCACHE_CALIBRATION = {
    "TPU v6": {
        "bfloat16": dict(
            a=3.6091210250889426e-09,
            c_step=8.302076198851156e-05,
            c_call=5.135447654843104e-03,
            calibrated_on="TPU v6e bfloat16, packed paged merged-cache decode",
        ),
    },
}

# Contiguous KV-cache decode occupancy constants.
CONTIGUOUS_KVCACHE_CALIBRATION = {
    "TPU v6": {
        "bfloat16": dict(
            c_item=7.937985788952792e-04,
            c_full_fragment=1.915372286275315e-04,
            c_partial_fragment=0.0,
            c_key=0.0,
            c_occ_item=8.608532935481383e-02,
            c_occ_stage=2.752490284025427e-07,
            calibrated_on="TPU v6e bfloat16, contiguous occupancy decode",
        ),
    },
}

# MLA decode cost constants and per-page override tables.
MLA_DECODE_CALIBRATION = {
    "TPU v6e": {
        "bfloat16": dict(
            r_item=0.0,
            r_step=153.612,
            block_efficiency=(
                (128, 1.0),
                (256, 0.758717),
                (384, 0.702154),
                (512, 0.713909),
                (640, 0.700717),
                (768, 0.696399),
                (896, 0.695250),
                (1024, 0.704597),
                (1152, 0.706842),
                (1280, 0.705663),
                (1408, 0.708697),
                (1536, 0.709315),
                (1664, 0.710506),
                (1792, 0.711738),
                (1920, 0.714266),
                (2048, 0.717755),
            ),
            calibrated_on="TPU v6e, pages 128/512/1024",
            block_floor=(
                (128, 0.922527),
                (256, 0.882401),
                (384, 0.877304),
                (512, 0.808566),
                (640, 0.780306),
                (768, 0.730870),
                (896, 0.733756),
                (1024, 0.704379),
                (1152, 0.693010),
                (1280, 0.665367),
                (1408, 0.670443),
                (1536, 0.645958),
                (1664, 0.647168),
                (1792, 0.628514),
                (1920, 0.635040),
                (2048, 0.626190),
            ),
            page_efficiency=(
                (512, 128, 1.0),
                (512, 256, 0.798126),
                (512, 512, 0.783634),
                (512, 1024, 0.792800),
                (512, 1536, 0.809561),
                (512, 2048, 0.821386),
                (1024, 128, 1.0),
                (1024, 256, 0.757785),
                (1024, 512, 0.768669),
                (1024, 1024, 0.781746),
                (1024, 2048, 0.810513),
            ),
            page_r_step=(
                (512, 249.633),
                (1024, 257.371),
            ),
            page_floor=(
                (512, 128, 0.974757),
                (512, 256, 0.869107),
                (512, 512, 0.766427),
                (512, 1024, 0.655521),
                (512, 1536, 0.596259),
                (512, 2048, 0.572177),
                (1024, 128, 0.931845),
                (1024, 256, 0.951983),
                (1024, 512, 0.782012),
                (1024, 1024, 0.644400),
                (1024, 2048, 0.564255),
            ),
            base_page=128,
        ),
    },
}

# Dense forward per-family efficiency factors.
FWD_CALIBRATION = {
    "TPU v6e": {
        "bfloat16": dict(
            qc_log_efficiency=(
                ("hm_c0_d64", -0.055163),
                ("hm_c1_d64", -0.090619),
                ("hm_d128", 0.024860),
                ("hm_d256", 0.035403),
                ("tm_c0_d64", 0.016510),
                ("tm_c1_d64", -0.322153),
                ("tm_d128", -0.001033),
                ("tm_d256", 0.017224),
            ),
            kvc_log_efficiency=(
                ("hm_d128", -0.006390),
                ("hm_d256", -0.016501),
                ("tm_d128", -0.039844),
                ("tm_d256", -0.012316),
            ),
            calibrated_on="TPU v6e bfloat16 dense forward",
        ),
    },
}

# Ragged dense forward cost weights.
FWD_VARLEN_CALIBRATION = {
    "TPU v6e": {
        "bfloat16": dict(
            device="TPU v6e",
            dtype="bfloat16",
            const=0.0,
            program=0.5337237731002588,
            tiles=0.1899931165054744,
            q_dma=0.0,
            kv_dma=0.0,
            mma=0.35289798493169877,
            pad=0.0,
            processed=942.1730435890811,
        ),
    },
}

# Separate tile-area and span exponents by head dimension.
VARLEN_WIDTH_BETA = {64: 0.0, 128: 0.1, 256: 0.0}
VARLEN_SPAN_BETA = {64: 0.0, 128: -0.2, 256: -0.6}

# Footprint threshold (21.5 MiB) where DMA stops overlapping with chunk math.
KDA_TILE_STREAM_LIMIT = 22544384

# Slowdown factor applied above KDA_TILE_STREAM_LIMIT.
KDA_SERIALIZED_FACTOR = 1.2063
