from pysetup.constants import IZAR

from .base import BaseSpecBuilder


class IzarSpecBuilder(BaseSpecBuilder):
    fork: str = IZAR

    @classmethod
    def imports(cls, preset_name: str):
        return f"""
from hashlib import shake_256 as shake256_hash

from eth_consensus_specs.heze import {preset_name} as heze
"""

    @classmethod
    def deprecate_constants(cls) -> set[str]:
        return {
            "CURRENT_SYNC_COMMITTEE_GINDEX_GLOAS",
            "NEXT_SYNC_COMMITTEE_GINDEX_GLOAS",
        }

    @classmethod
    def deprecate_containers(cls) -> set[str]:
        return {
            "BuilderPQRegistration",
            "BuilderPQRegistrations",
            "ContributionAndProof",
            "CurrentSyncCommitteeBranch",
            "ExecutionBranch",
            "FinalityBranch",
            "LightClientBootstrap",
            "LightClientFinalityUpdate",
            "LightClientHeader",
            "LightClientOptimisticUpdate",
            "LightClientStore",
            "LightClientUpdate",
            "LightClientUpdates",
            "NextSyncCommitteeBranch",
            "SignedContributionAndProof",
            "SyncAggregate",
            "SyncAggregatorSelectionData",
            "SyncCommittee",
            "SyncCommitteeBits",
            "SyncCommitteeContribution",
            "SyncCommitteeMessage",
            "SyncCommitteePubkeys",
            "SyncSubcommitteeBits",
            "Syncnets",
            "ValidatorPQRegistration",
            "ValidatorPQRegistrations",
        }

    @classmethod
    def deprecate_functions(cls) -> set[str]:
        return {
            "apply_light_client_update",
            "block_to_light_client_header",
            "compute_subnets_for_sync_committee",
            "compute_sync_committee_period",
            "compute_sync_committee_period_at_slot",
            "create_light_client_bootstrap",
            "create_light_client_finality_update",
            "create_light_client_optimistic_update",
            "create_light_client_update",
            "current_sync_committee_gindex_at_slot",
            "finalized_root_gindex_at_slot",
            "get_contribution_and_proof",
            "get_contribution_and_proof_signature",
            "get_contribution_due_ms",
            "get_lc_execution_root",
            "get_next_sync_committee",
            "get_next_sync_committee_indices",
            "get_safety_threshold",
            "get_sync_committee_message",
            "get_sync_committee_selection_proof",
            "get_sync_message_due_ms",
            "get_sync_subcommittee_pubkeys",
            "initialize_light_client_store",
            "is_assigned_to_sync_committee",
            "is_better_update",
            "is_finality_update",
            "is_next_sync_committee_known",
            "is_sync_committee_aggregator",
            "is_sync_committee_update",
            "is_valid_builder_deposit_signature",
            "is_valid_deposit_signature",
            "is_valid_light_client_header",
            "next_sync_committee_gindex_at_slot",
            "process_builder_pq_registration_request",
            "process_light_client_finality_update",
            "process_light_client_optimistic_update",
            "process_light_client_store_force_update",
            "process_light_client_update",
            "process_sync_aggregate",
            "process_sync_committee_contributions",
            "process_sync_committee_updates",
            "process_validator_pq_registration_request",
            "remove_builder_pq_registration",
            "remove_validator_pq_registration",
            "upgrade_lc_bootstrap_to_gloas",
            "upgrade_lc_finality_update_to_gloas",
            "upgrade_lc_header_to_gloas",
            "upgrade_lc_optimistic_update_to_gloas",
            "upgrade_lc_store_to_gloas",
            "upgrade_lc_update_to_gloas",
            "upgrade_to_heze",
            "validate_light_client_update",
            "validate_sync_committee_contribution_and_proof_gossip",
            "validate_sync_committee_message_gossip",
        }
