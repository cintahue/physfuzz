"""MCASS - Manifold-Constrained Adversarial State Search."""

from .types import (
    DecompositionMethod,
    RobotConfig,
    HAS_TORCH,
    ArrayType,
    split_state,
    merge_state,
    clip_state,
)

from .adapter import (
    DifferentiableObservationAdapter,
)

from .manifold import (
    ManifoldOperator,
    compute_null_space,
    project_gradient,
    project_to_manifold,
)

from .constraint import (
    ConstraintInterface,
    ConstraintConfig,
    JointLimitConstraint,
    BodyCollisionConstraint,
    CompositeConstraint,
    create_joint_constraint,
    get_active_constraint_jacobian,
)

from .task_constraint import (
    TaskConstraint,
    NoPenetrationConstraint,
    WalkingPhase,
    WalkingConstraint,
    create_walking_constraint,
    FKFunction,
    FKJacobianFunction,
)

from .objective import (
    ObjectiveInterface,
    ObjectiveConfig,
    GeometricDangerObjective,
    AdaptiveDangerObjective,
    create_danger_objective,
    compute_danger_score,
    compute_danger_gradient,
)

from .mutator import (
    MutatorConfig,
    TaskConstraintMode,
    Mutator,
    mutate,
    mutate_random,
    mutate_gradient,
    mutate_mcass,
    mutate_hybrid,
)

__all__ = [
    'DecompositionMethod', 'RobotConfig', 'HAS_TORCH', 'ArrayType',
    'split_state', 'merge_state', 'clip_state',
    'DifferentiableObservationAdapter',
    'ManifoldOperator', 'compute_null_space', 'project_gradient', 'project_to_manifold',
    'ConstraintInterface', 'ConstraintConfig', 'JointLimitConstraint',
    'BodyCollisionConstraint', 'CompositeConstraint',
    'create_joint_constraint', 'get_active_constraint_jacobian',
    'TaskConstraint', 'NoPenetrationConstraint', 'WalkingPhase', 'WalkingConstraint',
    'create_walking_constraint', 'FKFunction', 'FKJacobianFunction',
    'ObjectiveInterface', 'ObjectiveConfig', 'GeometricDangerObjective',
    'AdaptiveDangerObjective', 'create_danger_objective',
    'compute_danger_score', 'compute_danger_gradient',
    'MutatorConfig', 'TaskConstraintMode', 'Mutator', 'mutate',
    'mutate_random', 'mutate_gradient', 'mutate_mcass', 'mutate_hybrid',
]
