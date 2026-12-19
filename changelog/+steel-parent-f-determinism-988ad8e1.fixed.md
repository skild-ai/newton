Make `SolverSteel`'s `BODY_PARENT_F` observable bitwise reproducible with `deterministic=RUN_TO_RUN` by summing each body's contact and loop-closure wrenches in a fixed order instead of with atomics.
