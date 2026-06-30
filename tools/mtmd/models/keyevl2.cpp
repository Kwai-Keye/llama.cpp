#include "models.h"

ggml_cgraph * clip_graph_keyevl2::build() {
    GGML_ASSERT(model.class_embedding == nullptr);

    const int batch_size = 1;
    const int n_merge    = hparams.n_merge; // spatial_merge_size, typically 2

    // ViT processes the full patch grid (no spatial merge before ViT)
    // n_patches_x = nx / patch_size, n_patches_y = ny / patch_size (from base class)
    const int vit_n_patches_x = n_patches_x;
    const int vit_n_patches_y = n_patches_y;
    const int vit_n_patches   = vit_n_patches_x * vit_n_patches_y;

    GGML_ASSERT(img.nx() % (patch_size * n_merge) == 0);
    GGML_ASSERT(img.ny() % (patch_size * n_merge) == 0);

    int mrope_sections[4] = {d_head/4, d_head/4, d_head/4, d_head/4};

    // 1. patch embedding (conv2d) - no spatial merge before ViT
    // ggml_conv_2d output is [OW, OH, OC, N]. Must permute to [OC, OW, OH, N]
    // before reshaping so that embedding dim (OC) becomes ne[0] (fastest varying).
    ggml_tensor * inp_raw = build_inp_raw();
    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_permute(ctx0, inp, 1, 2, 0, 3);
    inp = ggml_cont_4d(ctx0, inp, n_embd, vit_n_patches_x, vit_n_patches_y, batch_size);
    inp = ggml_reshape_3d(ctx0, inp, n_embd, vit_n_patches, batch_size);

    // add patch bias
    if (model.patch_bias) {
        inp = ggml_add(ctx0, inp, model.patch_bias);
        cb(inp, "patch_bias", -1);
    }

    // 2. position embedding - interpolated to full patch grid, no spatial merge
    ggml_tensor * learned_pos_embd = nullptr;
    if (model.position_embeddings != nullptr) {
        learned_pos_embd = resize_position_embeddings();
        learned_pos_embd = ggml_cont_3d(ctx0, learned_pos_embd,
            n_embd, vit_n_patches, batch_size);
        cb(learned_pos_embd, "learned_pos_embd", -1);
    }

    // 3. M-RoPE positions input for full patch grid
    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, vit_n_patches * 4);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // add_pos callback: 2D spatial RoPE
    auto add_pos = [&](ggml_tensor * cur, const clip_layer &) {
        return ggml_rope_multi(
            ctx0, cur, positions, nullptr,
            d_head/2, mrope_sections, GGML_ROPE_TYPE_VISION,
            32768, hparams.rope_theta, 1, 0, 1, 32, 1);
    };

    // 4. ViT encoder processes full patch grid
    ggml_tensor * cur = build_vit(
        inp, vit_n_patches,
        NORM_TYPE_NORMAL,
        hparams.ffn_op,
        learned_pos_embd,
        add_pos);

    cb(cur, "vit_out", -1);
    ggml_set_output(cur); // prevent ggml-alloc from reusing vit_out buffer

    // 5. Projector: spatial merge (2x2) then MLP
    // Matches sglang's Projector.forward():
    //   rearrange("(t h p1 w p2) d -> (t h w) (p1 p2 d)", p1=2, p2=2)
    //   pre_norm -> linear_1 -> GELU -> linear_2

    // After ViT: cur = [n_embd, vit_n_patches, batch_size]
    // Reshape to 4D [n_embd, vit_n_patches_x, vit_n_patches_y, batch_size]
    cur = ggml_reshape_4d(ctx0, cur,
        n_embd, vit_n_patches_x, vit_n_patches_y, batch_size);

    // Spatial merge (2x2): matches sglang rearrange("(t h p1 w p2) d -> (t h w) (p1 p2 d)")
    // Must permute before cont_4d to trigger actual data rearrangement.
    // On contiguous tensors, cont_4d only does memcpy (= reshape, no rearrangement).
    // On permuted (non-contiguous) tensors, cont_4d rearranges data.
    // We merge y (p1) first, then x (p2) to match sglang's (p1 p2 d) ordering.

    // Step 1: Transpose x↔y so y-adjacent patches become memory-contiguous
    cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
    // logical ne: [n_embd, ny, nx, batch], non-contiguous

    // Step 2: Merge along y (p1 direction) - cont_4d rearranges data
    cur = ggml_cont_4d(ctx0, cur,
        n_embd * n_merge, vit_n_patches_y / n_merge, vit_n_patches_x, batch_size);
    // result: [n_embd*2, ny/2, nx, batch], contiguous

    // Step 3: Transpose back x↔y
    cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
    // logical ne: [n_embd*2, nx, ny/2, batch], non-contiguous

    // Step 4: Merge along x (p2 direction) - cont_4d rearranges data
    cur = ggml_cont_4d(ctx0, cur,
        n_embd * n_merge * n_merge, vit_n_patches_x / n_merge, vit_n_patches_y / n_merge, batch_size);
    // result: [n_embd*4, nx/2, ny/2, batch], contiguous

    // Flatten to 3D for MLP: [n_embd*4, (nx/2)*(ny/2), batch_size]
    cur = ggml_reshape_3d(ctx0, cur,
        n_embd * n_merge * n_merge,
        (vit_n_patches_x / n_merge) * (vit_n_patches_y / n_merge),
        batch_size);

    cb(cur, "spatial_merge_out", -1);
    ggml_set_output(cur); // prevent ggml-alloc from reusing buffer

    // pre_norm (LayerNorm)
    if (model.mm_input_norm_w) {
        cur = build_norm(cur, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, 1e-5, -1);
        cb(cur, "mm_input_norm", -1);
    }

    // 2-layer MLP: linear_1 -> GELU -> linear_2
    cur = build_ffn(cur,
        model.mm_0_w, model.mm_0_b,
        nullptr, nullptr,
        model.mm_2_w, model.mm_2_b,
        FFN_GELU,
        -1);
    cb(cur, "projector_out", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
