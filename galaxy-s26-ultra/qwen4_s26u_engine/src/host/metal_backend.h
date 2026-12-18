#ifndef QWEN4_METAL_BACKEND_H
#define QWEN4_METAL_BACKEND_H

#include "qwen4_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

int  qw4_metal_init(Qw4Engine *e);
void qw4_metal_free(Qw4Engine *e);
int  qw4_metal_step_ex(Qw4Engine *e, int32_t token_id, int compute_logits);
int  qw4_metal_step_batch(Qw4Engine *e, const int32_t *tokens, int M, float *logits_out);
int32_t qw4_metal_mtp_draft(Qw4Engine *e, int32_t next_tok, const float *trunk_hidden,
                            const float *trunk_hyper, uint32_t mtp_pos,
                            int compute_logits, float *out_m_hyper);
void qw4_metal_restore_dn_snap(Qw4Engine *e);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_METAL_BACKEND_H */
