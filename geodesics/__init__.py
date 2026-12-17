"""Distance from a hidden state of the frozen MemoryTokenizer to the surface of familiar states.

lbfgs       many small problems minimized side by side (from the normal-geodesics experiment on master)
downstream  F_c: the rest of the frozen transformer as a function of one candidate state
metric      the metrics: transformer pullback, its frozen version, local inverse covariance
solver      projections onto the surface and the free-endpoint geodesic
surface     the familiar surface: a small autoencoder fitted to familiar hidden states
reference   slow single-query solver with dense Jacobians, only to check the others
"""
