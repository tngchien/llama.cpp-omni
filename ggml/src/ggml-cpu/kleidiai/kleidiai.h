// SPDX-FileCopyrightText: Copyright 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-License-Identifier: MIT
//

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ggml-alloc.h"

#ifdef  __cplusplus
extern "C" {
#endif

ggml_backend_buffer_type_t ggml_backend_cpu_kleidiai_buffer_type(void);

size_t ggml_backend_cpu_kleidiai_expert_stride(enum ggml_type type, int64_t k, int64_t n);

int ggml_backend_cpu_kleidiai_repack_expert(
        struct ggml_tensor * tensor, int64_t expert_idx, const void * raw_data, size_t raw_size);

bool ggml_backend_cpu_kleidiai_has_sme_kernel(enum ggml_type type);

struct ggml_kleidiai_diag_stats {
    uint64_t mul_mat_sme_calls;
    uint64_t mul_mat_non_sme_calls;
    uint64_t mul_mat_id_sme_calls;
    uint64_t mul_mat_id_non_sme_calls;
    uint64_t mul_mat_id_q4k_sme_calls;
    uint64_t mul_mat_id_q6k_sme_calls;
    uint64_t mul_mat_q4k_sme_calls;
    uint64_t mul_mat_q6k_sme_calls;
};

void ggml_backend_cpu_kleidiai_diag_snapshot(struct ggml_kleidiai_diag_stats * out, bool reset);

#ifdef  __cplusplus
}
#endif
