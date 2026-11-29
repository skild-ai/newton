Add native cables to `SolverSteel`, which solves rod articulations together with arms and rigid bodies in one solve:

  - Rod material on CUDA: stretch, shear, bend, twist, intrinsic curvature, damping and Dahl hysteresis, folded into the articulated factorization; rings close through a rod joint.
  - `inextensible` on `ModelBuilder.add_joint_rod` and `ModelBuilder.add_rod`, for rod joints with bend and twist only.
  - Rods under both contact responses: dense generalized rows (`"immediate"`), or rows on the touched link propagated through the rod tree (`"propagation"`), with `propagation_interval`. Under propagation, a rod model's propagation rows take their own momentum step and share each joint's mobility by the load they carry; `nesterov_momentum` turns that momentum off with `False` and adds Nesterov on the generalized rows with `True`.
  - Contact warm starting for rods and grasps, matched in the bodies' frames by the collision pipeline.
  - Contact units, one record per contact in the colored propagation sweep, on by default from 256 worlds without loop closures, sized by `propagation_contact_max` and `propagation_same_articulation_contact_max`.
