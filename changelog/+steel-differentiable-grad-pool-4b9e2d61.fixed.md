Fix `SolverSteel(differentiable=True)` backward writing gradients into freed memory when a `wp.Tape` outlived the states of its rollout, which could crash later on CPU.
