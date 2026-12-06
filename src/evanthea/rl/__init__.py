"""Reinforcement Learning module for EVANTHEA protein variant design."""

from evanthea.rl.schema import (
    ActionDefinition,
    PolicyEvaluationSummary,
    RLStepResult,
    Trajectory,
    TrajectoryStep,
)
from evanthea.rl.rewards import (
    CompositeRewardFunction,
    RewardWeights,
)
from evanthea.rl.environment import (
    BoxSpace,
    DiscreteSpace,
    ProteinDesignEnv,
)
from evanthea.rl.models import (
    ActorCriticNetwork,
)
from evanthea.rl.ppo import (
    PPOOptimizer,
    PPORolloutBuffer,
)
from evanthea.rl.agent import (
    RLAgent,
)
from evanthea.rl.evaluation import (
    evaluate_policy,
)
from evanthea.rl.actions import (
    CANONICAL_STRATEGY_ACTIONS,
    ConstraintSafeActionExecutor,
    EvolutionaryAction,
)
from evanthea.rl.reward_engine import (
    EvolutionaryRewardEngine,
    RLAERewardConfig,
)
from evanthea.rl.memory_rl import MemoryRLBridge

__all__ = [
    "ActionDefinition",
    "RLStepResult",
    "TrajectoryStep",
    "Trajectory",
    "PolicyEvaluationSummary",
    "RewardWeights",
    "CompositeRewardFunction",
    "DiscreteSpace",
    "BoxSpace",
    "ProteinDesignEnv",
    "ActorCriticNetwork",
    "PPOOptimizer",
    "PPORolloutBuffer",
    "RLAgent",
    "evaluate_policy",
    "CANONICAL_STRATEGY_ACTIONS",
    "ConstraintSafeActionExecutor",
    "EvolutionaryAction",
    "EvolutionaryRewardEngine",
    "RLAERewardConfig",
    "MemoryRLBridge",
]
