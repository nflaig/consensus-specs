from eth_consensus_specs.test.context import (
    spec_test,
    with_phases,
    with_state,
)
from eth_consensus_specs.test.helpers.constants import HEZE, IZAR
from eth_consensus_specs.test.helpers.izar.fork import (
    finalize_at,
    get_builder_payment_quorum,
    get_builder_pq_data,
    get_legacy_keys,
    get_validator_pq_data,
    IZAR_FORK_TEST_META_TAGS,
    register_builders,
    register_consolidation,
    register_validators,
    run_fork_test,
)
from eth_consensus_specs.test.helpers.keys import pubkeys
from eth_consensus_specs.test.utils import with_meta_tags

FINALIZED_EPOCH = 2


def register(spec, state, index, slot, pq_data=None):
    if pq_data is None:
        pq_data = get_validator_pq_data(index)
    state.validator_pq_registrations.append(
        spec.ValidatorPQRegistration(
            validator_index=index, pq_data=pq_data, target_index=index, slot=slot
        )
    )


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_exits_unregistered_validators(spec, phases, state):
    """
    A validator without a registration is exited at the upgrade epoch and
    leaves the proposer lookahead and the PTC it was drawn into before.
    """
    registered = range(0, len(state.validators), 2)
    register_validators(spec, state, registered)
    register_builders(spec, state)
    assert any(int(index) % 2 == 1 for index in state.proposer_lookahead)
    assert any(int(index) % 2 == 1 for ptc in state.ptc_window for index in ptc)

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    epoch = post_state.fork.epoch
    for index, validator in enumerate(post_state.validators):
        if index % 2 == 0:
            assert validator.pubkey == get_validator_pq_data(index)[:40]
            assert validator.exit_epoch == spec.FAR_FUTURE_EPOCH
        else:
            assert validator.exit_epoch == epoch
            assert validator.withdrawable_epoch == (
                epoch + post_spec.config.UNREGISTERED_VALIDATOR_WITHDRAWABILITY_DELAY
            )
    assert all(int(index) % 2 == 0 for index in post_state.proposer_lookahead)


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_exits_validators_registered_for_consolidation(spec, phases, state):
    """
    A registration of a consolidation carries no keys. Its validator is exited
    as unregistered and keeps its balance.
    """
    register_validators(spec, state)
    register_builders(spec, state)
    register_consolidation(spec, state, 1, 0)
    pre_balances = list(state.balances)

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    epoch = post_state.fork.epoch
    source = post_state.validators[1]
    assert source.pubkey == get_legacy_keys(state.validators[1].pubkey)[0]
    assert source.exit_epoch == epoch
    assert source.withdrawable_epoch == (
        epoch + post_spec.config.UNREGISTERED_VALIDATOR_WITHDRAWABILITY_DELAY
    )
    assert post_state.validators[0].exit_epoch == spec.FAR_FUTURE_EPOCH
    assert list(post_state.balances) == pre_balances


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_drops_unfinalized_registrations(spec, phases, state):
    finalized_slot = finalize_at(spec, state, FINALIZED_EPOCH)
    for index in range(len(state.validators)):
        if index == 1:
            # At the finalized slot itself: finalized
            register(spec, state, index, finalized_slot)
        elif index == 2:
            # One slot later: not finalized
            register(spec, state, index, finalized_slot + 1)
        else:
            register(spec, state, index, finalized_slot - 1)

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    epoch = post_state.fork.epoch
    assert post_state.validators[1].pubkey == get_validator_pq_data(1)[:40]
    assert post_state.validators[1].exit_epoch == spec.FAR_FUTURE_EPOCH
    validator = post_state.validators[2]
    assert validator.pubkey == post_spec.compute_legacy_xmss_pubkey(state.validators[2].pubkey)
    assert validator.exit_epoch == epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_drops_registration_updated_after_finality(spec, phases, state):
    """
    A validator that updates its finalized registration after the finalized
    slot counts as unregistered: the state only holds the latest write.
    """
    finalized_slot = finalize_at(spec, state, FINALIZED_EPOCH)
    address = b"\x11" * 20
    state.validators[3].withdrawal_credentials = (
        spec.COMPOUNDING_WITHDRAWAL_PREFIX + b"\x00" * 11 + address
    )
    register_validators(spec, state, slot=finalized_slot)
    assert state.slot > finalized_slot
    spec.process_validator_pq_registration_request(
        state,
        spec.ValidatorPQRegistrationRequest(
            source_address=address,
            validator_pubkey=state.validators[3].pubkey,
            pq_data=get_validator_pq_data(len(state.validators)),
        ),
    )
    assert state.validator_pq_registrations[3].slot == state.slot

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    validator = post_state.validators[3]
    assert validator.pubkey == post_spec.compute_legacy_xmss_pubkey(state.validators[3].pubkey)
    assert validator.exit_epoch == post_state.fork.epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_branches_agreeing_on_finality_share_keys(spec, phases, state):
    """
    Two branches that split after the finalized checkpoint and register
    different keys, or change a key, before the upgrade never give a validator
    two keys it can sign with.
    """
    finalized_slot = finalize_at(spec, state, FINALIZED_EPOCH)
    count = len(state.validators)
    for index in range(count):
        if index != 4:
            register(spec, state, index, finalized_slot)

    branch_a = state.copy()
    branch_b = state.copy()
    # 4 registers a different key on each branch
    register(spec, branch_a, 4, finalized_slot + 1, get_validator_pq_data(count))
    register(spec, branch_b, 4, finalized_slot + 1, get_validator_pq_data(count + 1))
    # 8 changes its key on one branch only
    for registration in branch_a.validator_pq_registrations:
        if registration.validator_index == 8:
            registration.pq_data = get_validator_pq_data(count + 2)
            registration.slot = finalized_slot + 2

    post_spec = phases[IZAR]
    post_a = post_spec.upgrade_to_izar(branch_a.copy())
    post_b = yield from run_fork_test(post_spec, branch_b)

    keys_a = [validator.pubkey for validator in post_a.validators]
    keys_b = [validator.pubkey for validator in post_b.validators]
    for index in range(count):
        if index != 8:
            assert keys_a[index] == keys_b[index]
    # 4 is unregistered on both branches
    assert keys_a[4] == post_spec.compute_legacy_xmss_pubkey(state.validators[4].pubkey)
    # 8 keeps its finalized key on the branch that did not change it and is
    # unregistered on the branch that did
    assert keys_b[8] == get_validator_pq_data(8)[:40]
    assert keys_a[8] == post_spec.compute_legacy_xmss_pubkey(state.validators[8].pubkey)


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_ignores_registration_of_derived_key(spec, phases, state):
    """
    A registration of the key derived from the BLS public key of a validator is
    ignored, or that validator, if unregistered, would share its key.
    """
    post_spec = phases[IZAR]
    register_validators(spec, state, range(8, len(state.validators)))
    derived_key = post_spec.compute_legacy_xmss_pubkey(state.validators[1].pubkey)
    register(spec, state, 0, 0, derived_key + get_validator_pq_data(0)[40:])

    post_state = yield from run_fork_test(post_spec, state)

    assert post_state.validators[1].pubkey == derived_key
    assert post_state.validators[0].pubkey != derived_key
    assert post_state.validators[0].exit_epoch == post_state.fork.epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_keeps_earlier_exits_of_unregistered_validators(spec, phases, state):
    """
    An unregistered validator that exited or was slashed before the upgrade
    keeps its exit epoch, and its withdrawable epoch if it is earlier or the
    validator is slashed.
    """
    post_spec = phases[IZAR]
    delay = post_spec.config.UNREGISTERED_VALIDATOR_WITHDRAWABILITY_DELAY
    finalize_at(spec, state, FINALIZED_EPOCH)
    epoch = spec.get_current_epoch(state)
    register_validators(spec, state, range(8, len(state.validators)))
    # Exited and withdrawable before the upgrade
    state.validators[0].exit_epoch = epoch - 2
    state.validators[0].withdrawable_epoch = epoch - 1
    # Exited before the upgrade, withdrawable long after
    state.validators[1].exit_epoch = epoch - 1
    state.validators[1].withdrawable_epoch = spec.FAR_FUTURE_EPOCH
    # Slashed, withdrawable later than an unregistered validator otherwise is
    state.validators[2].slashed = True
    state.validators[2].exit_epoch = epoch - 1
    state.validators[2].withdrawable_epoch = epoch + delay + 1
    # Exit queued for after the upgrade
    state.validators[3].exit_epoch = epoch + 4
    state.validators[3].withdrawable_epoch = (
        epoch + 4 + spec.config.MIN_VALIDATOR_WITHDRAWABILITY_DELAY
    )

    post_state = yield from run_fork_test(post_spec, state)

    assert post_state.validators[0].exit_epoch == epoch - 2
    assert post_state.validators[0].withdrawable_epoch == epoch - 1
    assert post_state.validators[1].exit_epoch == epoch - 1
    assert post_state.validators[1].withdrawable_epoch == epoch + delay
    assert post_state.validators[2].exit_epoch == epoch - 1
    assert post_state.validators[2].withdrawable_epoch == epoch + delay + 1
    assert post_state.validators[3].exit_epoch == epoch
    assert post_state.validators[3].withdrawable_epoch == (
        epoch + 4 + spec.config.MIN_VALIDATOR_WITHDRAWABILITY_DELAY
    )


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_exits_unregistered_builders(spec, phases, state):
    """
    A builder without a finalized registration can withdraw at once. Its
    pending payments that reached the quorum are paid and the others dropped.
    """
    assert len(state.builders) >= 3
    finalized_slot = finalize_at(spec, state, FINALIZED_EPOCH)
    register_validators(spec, state)
    # 0 is registered, the registration of 1 is not finalized, 2 has none
    register_builders(spec, state, [0], slot=finalized_slot)
    register_builders(spec, state, [1], slot=finalized_slot + 1)
    quorum = get_builder_payment_quorum(spec, state)

    def payment(builder_index, weight):
        return spec.BuilderPendingPayment(
            weight=weight,
            withdrawal=spec.BuilderPendingWithdrawal(
                fee_recipient=spec.ExecutionAddress(b"\x42" * 20),
                amount=spec.Gwei(10**9 + builder_index),
                builder_index=builder_index,
            ),
        )

    state.builder_pending_payments[0] = payment(0, quorum)
    state.builder_pending_payments[1] = payment(1, quorum)
    state.builder_pending_payments[2] = payment(2, quorum - 1)
    state.builder_pending_payments[3] = payment(2, quorum)

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    epoch = post_state.fork.epoch
    assert post_state.builders[0].pubkey == get_builder_pq_data(0)
    assert post_state.builders[0].withdrawable_epoch == spec.FAR_FUTURE_EPOCH
    for index in (1, 2):
        assert post_state.builders[index].pubkey == post_spec.compute_legacy_xmss_pubkey(
            state.builders[index].pubkey
        )
        assert post_state.builders[index].withdrawable_epoch == epoch
    assert post_state.builder_pending_payments[0].withdrawal.builder_index == 0
    assert [int(w.builder_index) for w in post_state.builder_pending_withdrawals] == [1, 2]


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_ignores_builder_registration_of_derived_key(spec, phases, state):
    """
    A builder registration of the key derived from the BLS public key of a
    builder is ignored, as for validators.
    """
    assert len(state.builders) >= 2
    post_spec = phases[IZAR]
    register_validators(spec, state)
    derived_key = get_legacy_keys(state.builders[1].pubkey)[0]
    state.builder_pq_registrations.append(
        spec.BuilderPQRegistration(
            builder_pubkey=state.builders[0].pubkey, pq_data=derived_key, slot=0
        )
    )

    post_state = yield from run_fork_test(post_spec, state)

    assert post_state.builders[1].pubkey == derived_key
    assert post_state.builders[0].pubkey == get_legacy_keys(state.builders[0].pubkey)[0]
    assert post_state.builders[0].withdrawable_epoch == post_state.fork.epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_pending_deposits(spec, phases, state):
    """
    A pending deposit follows its validator to the new key, one for a new
    validator keeps its BLS public key, and one that already names an XMSS
    public key is dropped.
    """
    post_spec = phases[IZAR]
    register_validators(spec, state, range(8, len(state.validators)))
    credentials = spec.COMPOUNDING_WITHDRAWAL_PREFIX + b"\x00" * 11 + b"\x33" * 20

    def pending_deposit(pubkey):
        return spec.PendingDeposit(
            pubkey=pubkey,
            withdrawal_credentials=credentials,
            amount=spec.MIN_ACTIVATION_BALANCE,
            signature=spec.BLSSignature(),
            slot=state.slot,
        )

    new_pubkey = pubkeys[len(state.validators)]
    state.pending_deposits.append(pending_deposit(state.validators[9].pubkey))
    state.pending_deposits.append(pending_deposit(state.validators[1].pubkey))
    state.pending_deposits.append(
        pending_deposit(post_spec.XMSS_DEPOSIT_PREFIX + get_validator_pq_data(9)[:40])
    )
    state.pending_deposits.append(pending_deposit(new_pubkey))

    post_state = yield from run_fork_test(post_spec, state)

    assert [bytes(deposit.pubkey) for deposit in post_state.pending_deposits] == [
        post_spec.XMSS_DEPOSIT_PREFIX + get_validator_pq_data(9)[:40],
        post_spec.XMSS_DEPOSIT_PREFIX
        + post_spec.compute_legacy_xmss_pubkey(state.validators[1].pubkey),
        bytes(new_pubkey),
    ]
