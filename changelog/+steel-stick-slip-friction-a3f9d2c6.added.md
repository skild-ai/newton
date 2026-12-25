Add experimental opt-in stick-slip friction to `SolverSteel` friction patches (`stick_slip_friction=True`): an anchor that sticks is bounded by the pair's static coefficient (`ShapeConfig.mu_static`, `Model.shape_material_mu_static`) and one that slides by the kinetic coefficient `mu`.
Without the option `SolverSteel` ignores the static coefficient as before.
