from eth_consensus_specs.test.context import (
    default_activation_threshold,
    expect_assertion_error,
    scaled_churn_balances_exceed_activation_exit_churn_limit,
    spec_test,
    with_custom_state,
    with_phases,
    with_presets,
    with_state,
)
from eth_consensus_specs.test.helpers.constants import HEZE, IZAR, MINIMAL
from eth_consensus_specs.test.helpers.izar.fork import (
    finalize_at,
    get_builder_pq_data,
    get_deposit_pubkey,
    get_validator_pq_data,
    upgrade_registered_state,
)
from eth_consensus_specs.test.helpers.keys import pubkeys

ADDRESS = b"\x42" * 20


def set_credentials(spec, state, index, prefix):
    state.validators[index].withdrawal_credentials = prefix + b"\x00" * 11 + ADDRESS


def get_misprefixed_pubkey(xmss_pubkey):
    """
    The XMSS public key ``xmss_pubkey`` after eight bytes that are not the
    prefix, which reads as a BLS public key.
    """
    return b"\x80" + b"\x00" * 7 + bytes(xmss_pubkey)


def skip_shard_committee_period(spec, state):
    state.slot += spec.Uint64(spec.config.SHARD_COMMITTEE_PERIOD) * spec.SLOTS_PER_EPOCH


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_withdrawal_request_names_xmss_key(spec, phases, state):
    post_spec = phases[IZAR]
    skip_shard_committee_period(spec, state)
    set_credentials(spec, state, 5, spec.COMPOUNDING_WITHDRAWAL_PREFIX)
    set_credentials(spec, state, 6, spec.COMPOUNDING_WITHDRAWAL_PREFIX)
    bls_pubkey = state.validators[6].pubkey
    state = upgrade_registered_state(spec, post_spec, state)

    # By the BLS public key the validator had before the upgrade: ignored
    post_spec.process_withdrawal_request(
        state,
        post_spec.WithdrawalRequest(
            source_address=ADDRESS,
            validator_pubkey=bls_pubkey,
            amount=post_spec.FULL_EXIT_REQUEST_AMOUNT,
        ),
    )
    assert state.validators[6].exit_epoch == post_spec.FAR_FUTURE_EPOCH

    # By the XMSS public key without its prefix: ignored
    post_spec.process_withdrawal_request(
        state,
        post_spec.WithdrawalRequest(
            source_address=ADDRESS,
            validator_pubkey=get_misprefixed_pubkey(state.validators[5].pubkey),
            amount=post_spec.FULL_EXIT_REQUEST_AMOUNT,
        ),
    )
    assert state.validators[5].exit_epoch == post_spec.FAR_FUTURE_EPOCH

    post_spec.process_withdrawal_request(
        state,
        post_spec.WithdrawalRequest(
            source_address=ADDRESS,
            validator_pubkey=get_deposit_pubkey(state.validators[5].pubkey),
            amount=post_spec.FULL_EXIT_REQUEST_AMOUNT,
        ),
    )
    assert state.validators[5].exit_epoch != post_spec.FAR_FUTURE_EPOCH


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_switch_to_compounding_request_names_xmss_key(spec, phases, state):
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    # The upgrade gives every registered validator compounding credentials,
    # so only a validator deposited after it can have others
    set_credentials(post_spec, state, 5, post_spec.ETH1_ADDRESS_WITHDRAWAL_PREFIX)
    pubkey = get_deposit_pubkey(state.validators[5].pubkey)

    # By the XMSS public key without its prefix: ignored
    misprefixed_pubkey = get_misprefixed_pubkey(state.validators[5].pubkey)
    post_spec.process_consolidation_request(
        state,
        post_spec.ConsolidationRequest(
            source_address=ADDRESS,
            source_pubkey=misprefixed_pubkey,
            target_pubkey=misprefixed_pubkey,
        ),
    )
    assert not post_spec.has_compounding_withdrawal_credential(state.validators[5])

    post_spec.process_consolidation_request(
        state,
        post_spec.ConsolidationRequest(
            source_address=ADDRESS, source_pubkey=pubkey, target_pubkey=pubkey
        ),
    )

    assert post_spec.has_compounding_withdrawal_credential(state.validators[5])


@with_phases(phases=[HEZE], other_phases=[IZAR])
@with_presets([MINIMAL], "need sufficient consolidation churn limit")
@with_custom_state(
    balances_fn=scaled_churn_balances_exceed_activation_exit_churn_limit,
    threshold_fn=default_activation_threshold,
)
@spec_test
def test_consolidation_request_names_xmss_keys(spec, phases, state):
    post_spec = phases[IZAR]
    skip_shard_committee_period(spec, state)
    set_credentials(spec, state, 5, spec.ETH1_ADDRESS_WITHDRAWAL_PREFIX)
    set_credentials(spec, state, 6, spec.COMPOUNDING_WITHDRAWAL_PREFIX)
    source_bls_pubkey = state.validators[5].pubkey
    target_bls_pubkey = state.validators[6].pubkey
    state = upgrade_registered_state(spec, post_spec, state)

    # By the BLS public keys the validators had before the upgrade: ignored
    post_spec.process_consolidation_request(
        state,
        post_spec.ConsolidationRequest(
            source_address=ADDRESS,
            source_pubkey=source_bls_pubkey,
            target_pubkey=target_bls_pubkey,
        ),
    )
    assert len(state.pending_consolidations) == 0

    # With either XMSS public key without its prefix: ignored
    for source_pubkey, target_pubkey in (
        (
            get_misprefixed_pubkey(state.validators[5].pubkey),
            get_deposit_pubkey(state.validators[6].pubkey),
        ),
        (
            get_deposit_pubkey(state.validators[5].pubkey),
            get_misprefixed_pubkey(state.validators[6].pubkey),
        ),
    ):
        post_spec.process_consolidation_request(
            state,
            post_spec.ConsolidationRequest(
                source_address=ADDRESS,
                source_pubkey=source_pubkey,
                target_pubkey=target_pubkey,
            ),
        )
        assert len(state.pending_consolidations) == 0

    post_spec.process_consolidation_request(
        state,
        post_spec.ConsolidationRequest(
            source_address=ADDRESS,
            source_pubkey=get_deposit_pubkey(state.validators[5].pubkey),
            target_pubkey=get_deposit_pubkey(state.validators[6].pubkey),
        ),
    )

    assert list(state.pending_consolidations) == [
        post_spec.PendingConsolidation(source_index=5, target_index=6)
    ]
    assert state.validators[5].exit_epoch != post_spec.FAR_FUTURE_EPOCH


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_builder_exit_request_names_xmss_key(spec, phases, state):
    post_spec = phases[IZAR]
    # A builder is active once its deposit is finalized
    finalize_at(spec, state, 2)
    bls_pubkey = state.builders[1].pubkey
    state = upgrade_registered_state(spec, post_spec, state)
    assert post_spec.is_active_builder(state, 0)
    assert state.builders[0].pubkey == get_builder_pq_data(0)

    # By the BLS public key the builder had before the upgrade: ignored
    post_spec.process_builder_exit_request(
        state,
        post_spec.BuilderExitRequest(
            source_address=state.builders[1].execution_address, pubkey=bls_pubkey
        ),
    )
    assert state.builders[1].withdrawable_epoch == post_spec.FAR_FUTURE_EPOCH

    # By the XMSS public key without its prefix: ignored
    post_spec.process_builder_exit_request(
        state,
        post_spec.BuilderExitRequest(
            source_address=state.builders[0].execution_address,
            pubkey=get_misprefixed_pubkey(state.builders[0].pubkey),
        ),
    )
    assert state.builders[0].withdrawable_epoch == post_spec.FAR_FUTURE_EPOCH

    post_spec.process_builder_exit_request(
        state,
        post_spec.BuilderExitRequest(
            source_address=state.builders[0].execution_address,
            pubkey=get_deposit_pubkey(state.builders[0].pubkey),
        ),
    )
    assert state.builders[0].withdrawable_epoch != post_spec.FAR_FUTURE_EPOCH


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_requests_of_last_payload_before_upgrade(spec, phases, state):
    """
    The first block after the upgrade applies the execution requests of the
    last payload before it. Their root is the one that payload's bid committed
    to, but the PQ registrations and the deposits that name a BLS public key
    among them are ignored.
    """
    post_spec = phases[IZAR]
    set_credentials(spec, state, 5, spec.COMPOUNDING_WITHDRAWAL_PREFIX)
    deposit = {
        "pubkey": pubkeys[len(state.validators)],
        "withdrawal_credentials": spec.COMPOUNDING_WITHDRAWAL_PREFIX + b"\x00" * 11 + ADDRESS,
        "amount": spec.MIN_ACTIVATION_BALANCE,
        "signature": b"\x00" * 96,
        "index": 0,
    }
    validator_registration = {
        "source_address": ADDRESS,
        "validator_pubkey": state.validators[5].pubkey,
        "pq_data": get_validator_pq_data(len(state.validators)),
        "target_pubkey": state.validators[5].pubkey,
    }
    builder_registration = {
        "source_address": state.builders[0].execution_address,
        "builder_pubkey": state.builders[0].pubkey,
        "pq_data": get_builder_pq_data(len(state.builders)),
    }
    pre_requests = spec.ExecutionRequests(
        deposits=[spec.DepositRequest(**deposit)],
        validator_pq_registrations=[spec.ValidatorPQRegistrationRequest(**validator_registration)],
        builder_pq_registrations=[spec.BuilderPQRegistrationRequest(**builder_registration)],
    )
    requests = post_spec.ExecutionRequests(
        deposits=[post_spec.DepositRequest(**deposit)],
        validator_pq_registrations=[
            post_spec.ValidatorPQRegistrationRequest(**validator_registration)
        ],
        builder_pq_registrations=[post_spec.BuilderPQRegistrationRequest(**builder_registration)],
    )
    assert post_spec.hash_tree_root(requests) == spec.hash_tree_root(pre_requests)

    # The last payload before the upgrade was full and its bid committed to the requests
    state.latest_execution_payload_bid.block_hash = b"\x77" * 32
    state.latest_execution_payload_bid.execution_requests_root = spec.hash_tree_root(pre_requests)
    state = upgrade_registered_state(spec, post_spec, state)
    validators = state.validators.copy()
    builders = state.builders.copy()
    pending_deposits = state.pending_deposits.copy()
    assert state.latest_block_hash != state.latest_execution_payload_bid.block_hash

    block = post_spec.BeaconBlock()
    block.body.signed_execution_payload_bid.message.parent_block_hash = (
        state.latest_execution_payload_bid.block_hash
    )
    expect_assertion_error(lambda: post_spec.process_parent_execution_payload(state.copy(), block))

    block.body.parent_execution_requests = requests
    post_spec.process_parent_execution_payload(state, block)

    assert state.validators == validators
    assert state.builders == builders
    assert state.pending_deposits == pending_deposits
    assert state.latest_block_hash == state.latest_execution_payload_bid.block_hash
