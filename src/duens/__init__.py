"""duens: dual ensembles (generators x ontologies) with correlation-aware
aggregation, minority-hypothesis preservation and role separation.

Contributors
------------
이채문 (Chaemun Lee)  https://github.com/CHML-real   author
Claude (Anthropic)                                  co-author
"""

from .aggregate import (
    AggregationResult,
    Aggregator,
    MinorityHypothesis,
    MinorityRegistry,
    correlation_weights,
)
from .matrix import CorrelationEstimate, EnsembleMatrix, effective_n, estimate_correlation
from .roles import Critic, Evaluator, Generator, RoleConflict, check_separation

__version__ = "0.1.1"
__author__ = "Chaemun Lee"

__all__ = [
    "AggregationResult",
    "Aggregator",
    "CorrelationEstimate",
    "Critic",
    "EnsembleMatrix",
    "Evaluator",
    "Generator",
    "MinorityHypothesis",
    "MinorityRegistry",
    "RoleConflict",
    "check_separation",
    "correlation_weights",
    "effective_n",
    "estimate_correlation",
]
