#include "models.h"

#include "llama-graph.h"
#include "llama-kv-cache-dsa.h"

void llama_model_keye_vl2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    hparams.f_norm_eps = 1e-6;
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_EXPERT_COUNT,       hparams.n_expert);
    ml.get_key(LLM_KV_EXPERT_USED_COUNT,  hparams.n_expert_used);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM, hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hparams.expert_gating_func);

    hparams.n_expert_shared    = 0;
    hparams.n_layer_dense_lead = 0;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_Q_DIM,      hparams.indexer_q_dim);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_keye_vl2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {hparams.indexer_head_size}, 0);
        layer.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {hparams.indexer_head_size}, 0);
        layer.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {hparams.indexer_head_size}, 0);
        layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, hparams.indexer_n_head}, 0);
        layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, hparams.indexer_head_size}, 0);
        layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, hparams.indexer_q_dim}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);

        const int64_t n_ff_exp = hparams.n_ff_exp;

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
    }
}

llama_model_keye_vl2::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const int64_t n_indexer_head        = hparams.indexer_n_head;
    const int64_t n_embd_indexer_head   = hparams.indexer_head_size;
    const float indexer_rope_scale = (float)hparams.indexer_head_size / (float)hparams.n_embd_head_k();

    const uint32_t n_indexer_top_k        = hparams.indexer_top_k;

    // mRoPE sections for main Q/K attention
    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // mRoPE sections for indexer (scaled by indexer_rope_scale)
    int indexer_sections[4];
    for (int i = 0; i < 4; ++i) {
        indexer_sections[i] = (int)(hparams.rope_sections[i] * indexer_rope_scale);
    }

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_dsa * inp_attn_dsa = build_attn_inp_k_dsa();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * top_k = nullptr;

        // DSA indexer
        {
            // Keye: indexer Q is projected directly from hidden_states (not from MLA qr)
            ggml_tensor * indexer_q = ggml_mul_mat(ctx0, model.layers[il].indexer_attn_q_b, cur);
            cb(indexer_q, "indexer_q", il);

            // reshape to 3D: [n_embd_indexer_head, n_indexer_head, n_tokens]
            indexer_q = ggml_reshape_3d(ctx0, indexer_q, n_embd_indexer_head, n_indexer_head, n_tokens);
            cb(indexer_q, "indexer_q_3d", il);

            // Apply RMSNorm to indexer Q (per-head norm)
            indexer_q = build_norm(indexer_q, model.layers[il].indexer_q_norm, NULL, LLM_NORM_RMS, il);
            cb(indexer_q, "indexer_q_normed", il);

            indexer_q = ggml_view_3d(ctx0, indexer_q, n_embd_indexer_head, n_indexer_head, n_tokens,
                             ggml_row_size(indexer_q->type, n_embd_indexer_head),
                             ggml_row_size(indexer_q->type, n_embd_indexer_head) * n_indexer_head, 0);
            cb(indexer_q, "indexer_q_pe", il);

            indexer_q = ggml_rope_multi(ctx0, indexer_q, inp_pos, nullptr,
                                 n_embd_indexer_head, indexer_sections,
                                 rope_type, n_ctx_orig, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast, beta_slow);
            cb(indexer_q, "indexer_q_pe_rope", il);

            // indexer K: from hidden_states
            ggml_tensor * indexer_k = ggml_mul_mat(ctx0, model.layers[il].indexer_attn_k, cur);
            cb(indexer_k, "indexer_k", il);

            // LayerNorm with bias for indexer K
            indexer_k = build_norm(indexer_k, model.layers[il].indexer_k_norm, model.layers[il].indexer_k_norm_b, LLM_NORM, il);
            cb(indexer_k, "indexer_k_normed", il);

            // indexer K is MQA (1 KV head), reshape to 3D
            indexer_k = ggml_reshape_3d(ctx0, indexer_k, n_embd_indexer_head, 1, n_tokens);
            cb(indexer_k, "indexer_k_3d", il);

            indexer_k = ggml_view_3d(ctx0, indexer_k, n_embd_indexer_head, 1, n_tokens,
                             ggml_row_size(indexer_k->type, n_embd_indexer_head),
                             ggml_row_size(indexer_k->type, n_embd_indexer_head), 0);
            cb(indexer_k, "indexer_k_pe", il);

            indexer_k = ggml_rope_multi(ctx0, indexer_k, inp_pos, nullptr,
                                 n_embd_indexer_head, indexer_sections,
                                 rope_type, n_ctx_orig, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast, beta_slow);
            cb(indexer_k, "indexer_k_pe_rope", il);

            // Hadamard transform on indexer q and k
            indexer_q = ggml_mul_mat(ctx0, inp_attn_dsa->self_k_rot_lid, indexer_q);
            cb(indexer_q, "indexer_q_hadamard", il);
            indexer_k = ggml_mul_mat(ctx0, inp_attn_dsa->self_k_rot_lid, indexer_k);
            cb(indexer_k, "indexer_k_hadamard", il);

            // store indexer keys to lid KV cache
            const auto * mctx_lid = inp_attn_dsa->mctx->get_lid();
            const auto & k_idxs_lid = inp_attn_dsa->get_k_idxs_lid();
            ggml_build_forward_expand(gf, mctx_lid->cpy_k(ctx0, indexer_k, k_idxs_lid, il));

            // indexer weights (W): from hidden_states
            ggml_tensor * indexer_weights = ggml_mul_mat(ctx0, model.layers[il].indexer_proj, cur);
            cb(indexer_weights, "indexer_weights", il);

            // get cached indexer keys
            indexer_k = mctx_lid->get_k(ctx0, il);

            const auto n_stream = indexer_k->ne[3];
            indexer_q = ggml_view_4d(ctx0, indexer_q,
                    indexer_q->ne[0], indexer_q->ne[1], indexer_q->ne[2]/n_stream, n_stream,
                    indexer_q->nb[1], indexer_q->nb[2], indexer_q->nb[3]/n_stream, 0);
            indexer_weights = ggml_view_4d(ctx0, indexer_weights,
                    indexer_weights->ne[0], indexer_weights->ne[1]/n_stream, indexer_weights->ne[2], n_stream,
                    indexer_weights->nb[1], indexer_weights->nb[2]/n_stream, indexer_weights->nb[3]/n_stream, 0);

            // compute indexer kq scores
            indexer_q = ggml_permute(ctx0, indexer_q, 0, 2, 1, 3);
            cb(indexer_q, "indexer_q_perm", il);
            indexer_k = ggml_permute(ctx0, indexer_k, 0, 2, 1, 3);
            cb(indexer_k, "indexer_k_perm", il);

            ggml_tensor * indexer_kq = ggml_mul_mat(ctx0, indexer_k, indexer_q);
            cb(indexer_kq, "indexer_kq", il);

            indexer_kq = ggml_cont(ctx0, ggml_permute(ctx0, indexer_kq, 2, 1, 0, 3));
            cb(indexer_kq, "indexer_kq_cont", il);

            // ReLU activation
            ggml_tensor * indexer_score = ggml_relu(ctx0, indexer_kq);
            cb(indexer_score, "indexer_score_relu", il);

            // pre-scale weights
            indexer_weights = ggml_scale(ctx0, indexer_weights, 1.0f / sqrtf(float(n_embd_indexer_head)));
            cb(indexer_weights, "indexer_weights_scaled", il);

            // multiply scores by weights
            indexer_score = ggml_mul(ctx0, indexer_score, indexer_weights);
            cb(indexer_score, "indexer_score_weighted", il);

            // sum by indexer head dimension
            indexer_score = ggml_sum_rows(ctx0, indexer_score);
            cb(indexer_score, "indexer_score_summed", il);

            // permute to match KQ mask
            indexer_score = ggml_cont(ctx0, ggml_permute(ctx0, indexer_score, 2, 1, 0, 3));
            cb(indexer_score, "indexer_score_final", il);

            // mask indexer scores
            ggml_tensor * indexer_kqmask = inp_attn_dsa->get_kq_mask_lid();
            indexer_score = ggml_add(ctx0, indexer_score, indexer_kqmask);
            cb(indexer_score, "indexer_score_masked", il);

            // top_k selection
            uint32_t n_top_k = indexer_score->ne[0] < n_indexer_top_k ? indexer_score->ne[0] : n_indexer_top_k;
            top_k = ggml_cont(ctx0, ggml_top_k(ctx0, indexer_score, n_top_k));
            cb(top_k, "top_k", il);
        }

        // GQA attention with Q/K RMSNorm + mRoPE
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = ggml_rope_multi(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Kcur = ggml_rope_multi(
                    ctx0, Kcur, inp_pos, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            // DSA build_attn: v_mla = nullptr (GQA, no MLA decompression)
            cur = build_attn(inp_attn_dsa,
                    model.layers[il].wo, NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    top_k, 1.0f/sqrtf(float(n_embd_head)), il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // MoE FFN (no shared experts)
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out =
            build_moe_ffn(cur,
                    model.layers[il].ffn_gate_inp,
                    model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps,
                    nullptr,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    0.0f,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    nullptr, nullptr,
                    model.layers[il].ffn_up_exps_s,
                    model.layers[il].ffn_gate_exps_s,
                    model.layers[il].ffn_down_exps_s);
        cb(moe_out, "ffn_moe_out", il);
        cur = moe_out;

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::unique_ptr<llm_graph_context> llama_model_keye_vl2::build_arch_graph(const llm_graph_params & params) const {
    return std::unique_ptr<llm_graph_context>(new graph(*this, params));
}
