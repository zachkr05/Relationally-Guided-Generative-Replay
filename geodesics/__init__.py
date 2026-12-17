"""Point-to-manifold geodesics in the hidden space of the frozen MemoryTokenizer (see NORMAL_GEODESICS_README.md).

Two Jacobians appear everywhere in this package and must not be confused:

    J_D   Jacobian of the decoder D of the reference manifold. Its columns span the tangent space of M = image(D).
    J_F   Jacobian of the rest of the transformer, F_c. It only defines the metric G_c = I + lam^2 J_F^T J_F.
"""
