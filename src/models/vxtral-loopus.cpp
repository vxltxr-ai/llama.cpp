#include "models.h"

void llama_model_vxtral_loopus::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ENCODER_LAYER_COUNT,   hparams.n_enc_layers);
    ml.get_key(LLM_KV_REASONING_LAYER_COUNT, hparams.n_reas_layers);
    ml.get_key(LLM_KV_DECODER_LAYER_COUNT,   hparams.n_dec_layers);
    ml.get_key(LLM_KV_REASONING_STEPS,       hparams.n_reas_steps);

    const bool has_dt_rank = ml.get_key(LLM_KV_REASONING_GATE_DT_RANK, hparams.n_reas_gate_dt_rank, false);
    if (!has_dt_rank && hparams.n_reas_layers > 0 && hparams.n_reas_steps > 0) {
        hparams.n_reas_gate_dt_rank = 192;
    }

    const uint32_t n_phys = hparams.n_enc_layers + hparams.n_reas_layers + hparams.n_dec_layers;
    if (n_phys != hparams.n_layer_all) {
        throw std::runtime_error(
            "vxtral_loopus: physical layer count (" + std::to_string(n_phys) +
            ") != n_layer_all (" + std::to_string(hparams.n_layer_all) + ")"
        );
    }

    const uint32_t n_kv_slots = hparams.n_enc_layers + hparams.n_reas_steps * hparams.n_reas_layers + hparams.n_dec_layers;
    if (n_kv_slots > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(
            "vxtral_loopus: KV slot count (" + std::to_string(n_kv_slots) +
            ") exceeds LLAMA_MAX_LAYERS (" + std::to_string(LLAMA_MAX_LAYERS) + ")"
        );
    }

    if (hparams.n_reas_layers > 0 && hparams.n_reas_steps > 0 && hparams.n_reas_gate_dt_rank == 0) {
        throw std::runtime_error("vxtral_loopus: reasoning gate dt_rank must be > 0");
    }

    for (uint32_t kv_il = n_phys; kv_il < n_kv_slots; ++kv_il) {
        hparams.n_head_arr[kv_il]    = hparams.n_head_arr[0];
        hparams.n_head_kv_arr[kv_il] = hparams.n_head_kv_arr[0];
        hparams.n_ff_arr[kv_il]      = hparams.n_ff_arr[0];
    }

    hparams.n_layer_all   = n_kv_slots;
    hparams.n_layer_nextn = 0;
    type = LLM_TYPE_3B;
}

void llama_model_vxtral_loopus::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);

    const int n_phys = hparams.n_enc_layers + hparams.n_reas_layers + hparams.n_dec_layers;
    for (int i = 0; i < n_phys; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }

    const int64_t n_dt_rank = static_cast<int64_t>(hparams.n_reas_gate_dt_rank);
    reas_gate_neg_a   = create_tensor(tn(LLM_TENSOR_REAS_GATE_NEG_A),            {n_embd}, 0);
    reas_gate_dt_in   = create_tensor(tn(LLM_TENSOR_REAS_GATE_DT_IN,   "weight"), {n_embd, n_dt_rank}, 0);
    reas_gate_delta_w = create_tensor(tn(LLM_TENSOR_REAS_GATE_DELTA_W, "weight"), {n_dt_rank, n_embd}, 0);
    reas_gate_delta_b = create_tensor(tn(LLM_TENSOR_REAS_GATE_DELTA_B, "bias"),   {n_embd}, 0);
}

std::unique_ptr<llm_graph_context> llama_model_vxtral_loopus::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_vxtral_loopus::graph::graph(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    const auto & vx_model = static_cast<const llama_model_vxtral_loopus &>(model);
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    const uint32_t n_enc   = hparams.n_enc_layers;
    const uint32_t n_reas  = hparams.n_reas_layers;
    const uint32_t n_dec   = hparams.n_dec_layers;
    const uint32_t n_loops = hparams.n_reas_steps;

    ggml_tensor * inpL        = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = hparams.f_attention_scale == 0.0f
        ? 1.0f / sqrtf(float(n_embd_head))
        : hparams.f_attention_scale;

    auto run_block = [&](ggml_tensor * h_in, uint32_t phys_il, uint32_t kv_il, bool slice_last) -> ggml_tensor * {
        const auto & layer = model.layers[phys_il];
        ggml_tensor * inpSA = h_in;

        ggml_tensor * norm = build_norm(h_in, layer.attn_norm, NULL, LLM_NORM_RMS, phys_il);

        auto [Qcur, Kcur, Vcur] = build_qkv(layer, norm, n_embd_head, n_head, n_head_kv, phys_il);

        Qcur = ggml_rope_ext(
            ctx0, Qcur, inp_pos, NULL,
            n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
        );
        Kcur = ggml_rope_ext(
            ctx0, Kcur, inp_pos, NULL,
            n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
        );

        ggml_tensor * attn_out = build_attn(
            inp_attn, layer.wo, NULL,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, kv_il
        );

        if (slice_last && inp_out_ids) {
            attn_out = ggml_get_rows(ctx0, attn_out, inp_out_ids);
            inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
        }

        ggml_tensor * ffn_inp  = ggml_add(ctx0, attn_out, inpSA);
        ggml_tensor * ffn_norm = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, phys_il);
        ggml_tensor * ffn_out  = build_ffn(
            ffn_norm,
            layer.ffn_up,   NULL,
            layer.ffn_gate, NULL,
            layer.ffn_down, NULL,
            NULL, LLM_FFN_SILU, LLM_FFN_PAR, phys_il
        );

        return ggml_add(ctx0, ffn_out, ffn_inp);
    };

    ggml_tensor * cur = inpL;

    // 1. Encoder layers (0..21 -> KV slots 0..21)
    for (uint32_t il = 0; il < n_enc; ++il) {
        cur = run_block(cur, il, il, false);
    }

    // 2. Recurrent Reasoning loop (22..28 -> KV slots 22..22 + n_loops*7 - 1)
    for (uint32_t step = 0; step < n_loops; ++step) {
        ggml_tensor * h_old = cur;

        for (uint32_t j = 0; j < n_reas; ++j) {
            const uint32_t phys_il = n_enc + j;
            const uint32_t kv_il   = n_enc + step * n_reas + j;
            cur = run_block(cur, phys_il, kv_il, false);
        }

        // SelectiveGate: h_out = h_old + exp(softplus(delta_proj(dt_in(h_new - h_old))) * (-exp(A_log))) * (h_new - h_old)
        ggml_tensor * diff      = ggml_sub(ctx0, cur, h_old);
        ggml_tensor * dt_low    = ggml_mul_mat(ctx0, vx_model.reas_gate_dt_in, diff);
        ggml_tensor * delta_pre = ggml_add(ctx0, ggml_mul_mat(ctx0, vx_model.reas_gate_delta_w, dt_low), vx_model.reas_gate_delta_b);
        ggml_tensor * delta     = ggml_softplus(ctx0, delta_pre);
        ggml_tensor * a_bar     = ggml_exp(ctx0, ggml_mul(ctx0, delta, vx_model.reas_gate_neg_a));

        cur = ggml_add(ctx0, h_old, ggml_mul(ctx0, a_bar, diff));
    }

    // 3. Decoder layer (29 -> KV slot n_enc + n_loops*n_reas)
    const uint32_t kv_dec_base = n_enc + n_loops * n_reas;
    for (uint32_t j = 0; j < n_dec; ++j) {
        const bool is_last = (j + 1 == n_dec);
        cur = run_block(cur, n_enc + n_reas + j, kv_dec_base + j, is_last);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}