"""Federated learning client, server, aggregation rules, and simulation loop.

Public API::

    from fl_aircraft.fl import (
        FedAvgServer, ClientUpdate, fedavg_aggregate,
        FederatedClient,
        run_fedavg, run_fedavg_from_bundle,
        RoundRecord, FederatedHistory,
        build_federated_clients, build_federated_clients_from_bundle,
        # RQ2 imbalance-aware aggregation
        make_fault_count_aggregator,
        make_validation_signal_aggregator,
        make_inverse_loss_aggregator,
        run_fedavg_imbalance_aware,
        ImbalanceAwareHistory,
        build_imbalance_aware_clients,
    )
"""
from __future__ import annotations

from .aggregators import (
    make_fault_count_aggregator,
    make_inverse_loss_aggregator,
    make_validation_signal_aggregator,
)
from .client import FederatedClient
from .clustered import (
    FedCCFAHistory,
    FedCCFARoundRecord,
    run_fedccfa_from_bundle,
)
from .imbalance_aware import (
    ImbalanceAwareHistory,
    build_imbalance_aware_clients,
    run_fedavg_imbalance_aware,
)
from .personalised import (
    FedRepClientMetrics,
    FedRepHistory,
    FedRepRoundRecord,
    PersonalisedClient,
    build_personalised_clients_from_bundle,
    run_fedrep_from_bundle,
)
from .poisoned_simulation import (
    PoisonedHistory,
    PoisonedRoundRecord,
    run_fedavg_with_attackers,
)
from .poisoning import (
    BackdoorAttacker,
    GradientScaleAttacker,
    LabelFlipAttacker,
    MaliciousClient,
    make_backdoor_poisoned_loader,
    stamp_trigger_on_windows,
)
from .robust_aggregators import (
    make_krum_aggregator,
    make_median_aggregator,
    make_norm_clipping_aggregator,
    make_trimmed_mean_aggregator,
)
from .server import ClientUpdate, FedAvgServer, fedavg_aggregate
from .simulation import (
    FederatedHistory,
    RoundRecord,
    build_federated_clients,
    build_federated_clients_from_bundle,
    run_fedavg,
    run_fedavg_from_bundle,
)

__all__ = [
    "BackdoorAttacker",
    "ClientUpdate",
    "FedAvgServer",
    "FedCCFAHistory",
    "FedCCFARoundRecord",
    "FedRepClientMetrics",
    "FedRepHistory",
    "FedRepRoundRecord",
    "FederatedClient",
    "FederatedHistory",
    "GradientScaleAttacker",
    "ImbalanceAwareHistory",
    "LabelFlipAttacker",
    "MaliciousClient",
    "PersonalisedClient",
    "PoisonedHistory",
    "PoisonedRoundRecord",
    "RoundRecord",
    "build_federated_clients",
    "build_federated_clients_from_bundle",
    "build_imbalance_aware_clients",
    "build_personalised_clients_from_bundle",
    "fedavg_aggregate",
    "make_backdoor_poisoned_loader",
    "make_fault_count_aggregator",
    "make_inverse_loss_aggregator",
    "make_krum_aggregator",
    "make_median_aggregator",
    "make_norm_clipping_aggregator",
    "make_trimmed_mean_aggregator",
    "make_validation_signal_aggregator",
    "run_fedavg",
    "stamp_trigger_on_windows",
    "run_fedavg_from_bundle",
    "run_fedavg_imbalance_aware",
    "run_fedavg_with_attackers",
    "run_fedccfa_from_bundle",
    "run_fedrep_from_bundle",
]
