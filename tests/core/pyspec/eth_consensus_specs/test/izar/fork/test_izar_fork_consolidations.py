from eth_consensus_specs.test.context import (
    spec_test,
    with_phases,
    with_state,
)
from eth_consensus_specs.test.helpers.constants import HEZE, IZAR
from eth_consensus_specs.test.helpers.izar.fork import (
    finalize_at,
    get_validator_pq_data,
    IZAR_FORK_TEST_META_TAGS,
    register_builders,
    register_consolidation,
    register_validators,
    run_fork_test,
)
from eth_consensus_specs.test.utils import with_meta_tags

ETH = 10**9
FINALIZED_EPOCH = 2
SOURCE = 3
TARGET = 4


def set_credentials(spec, state, index, prefix):
    state.validators[index].withdrawal_credentials = prefix + b"\x00" * 11 + b"\x42" * 20


def expect_unregistered(post_spec, pre_state, post_state, index):
    """
    Expect ``index`` to be exited as a validator without a registration is,
    with its balance left to be withdrawn after the delay.
    """
    epoch = post_state.fork.epoch
    validator = post_state.validators[index]
    assert validator.pubkey == post_spec.compute_legacy_xmss_pubkey(
        pre_state.validators[index].pubkey
    )
    assert validator.exit_epoch == epoch
    assert validator.withdrawable_epoch == (
        epoch + post_spec.config.UNREGISTERED_VALIDATOR_WITHDRAWABILITY_DELAY
    )
    assert post_state.balances[index] == pre_state.balances[index]


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_applies_consolidation(spec, phases, state):
    """
    The balance of a validator that registered a consolidation moves to its
    target, which counts it at once, and the validator is exited with nothing
    left to withdraw.
    """
    set_credentials(spec, state, TARGET, spec.COMPOUNDING_WITHDRAWAL_PREFIX)
    register_validators(spec, state)
    register_builders(spec, state)
    register_consolidation(spec, state, SOURCE, TARGET)
    balance = state.balances[SOURCE] + state.balances[TARGET]

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    epoch = post_state.fork.epoch
    assert post_state.balances[SOURCE] == 0
    assert post_state.balances[TARGET] == balance
    assert post_state.validators[TARGET].effective_balance == balance
    assert post_state.validators[TARGET].pubkey == get_validator_pq_data(TARGET)[:40]
    assert post_state.validators[TARGET].exit_epoch == spec.FAR_FUTURE_EPOCH
    assert post_state.validators[SOURCE].effective_balance == 0
    assert post_state.validators[SOURCE].exit_epoch == epoch
    assert post_state.validators[SOURCE].withdrawable_epoch == epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_applies_consolidation_of_pending_consolidation_target(spec, phases, state):
    """
    A validator that registered a consolidation is consolidated even if it is
    the target of a pending consolidation, which is kept and reaches it after
    it has exited.
    """
    set_credentials(spec, state, TARGET, spec.COMPOUNDING_WITHDRAWAL_PREFIX)
    register_validators(spec, state)
    register_builders(spec, state)
    register_consolidation(spec, state, SOURCE, TARGET)
    pending_consolidation = spec.PendingConsolidation(source_index=5, target_index=SOURCE)
    state.pending_consolidations.append(pending_consolidation)
    balance = state.balances[SOURCE] + state.balances[TARGET]

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    epoch = post_state.fork.epoch
    assert post_state.balances[SOURCE] == 0
    assert post_state.balances[TARGET] == balance
    assert post_state.validators[SOURCE].exit_epoch == epoch
    assert post_state.validators[SOURCE].withdrawable_epoch == epoch
    assert list(post_state.pending_consolidations) == [pending_consolidation]


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_applies_consolidations_into_one_target_up_to_maximum(spec, phases, state):
    """
    Consolidations into one target are applied in the order of their
    registrations until one would take the target past the maximum effective
    balance. That one is skipped, and a smaller one after it still applied.
    """
    post_spec = phases[IZAR]
    set_credentials(spec, state, TARGET, spec.COMPOUNDING_WITHDRAWAL_PREFIX)
    register_validators(spec, state)
    register_builders(spec, state)
    maximum = post_spec.MAX_EFFECTIVE_BALANCE_IZAR
    state.balances[TARGET] = maximum - 64 * ETH
    state.balances[5] = 32 * ETH
    state.balances[6] = 34 * ETH
    state.balances[7] = 33 * ETH
    for source in (5, 6, 7):
        register_consolidation(spec, state, source, TARGET)

    post_state = yield from run_fork_test(post_spec, state)

    # 5 fits, 6 would exceed the maximum by more than an increment, 7 by exactly one
    assert post_state.balances[TARGET] == maximum + ETH
    assert post_state.validators[TARGET].effective_balance == maximum
    assert post_state.balances[5] == 0
    assert post_state.balances[7] == 0
    expect_unregistered(post_spec, state, post_state, 6)


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_skips_consolidation_into_unregistered_target(spec, phases, state):
    post_spec = phases[IZAR]
    register_validators(spec, state, [i for i in range(len(state.validators)) if i != TARGET])
    register_consolidation(spec, state, SOURCE, TARGET)

    post_state = yield from run_fork_test(post_spec, state)

    expect_unregistered(post_spec, state, post_state, SOURCE)
    expect_unregistered(post_spec, state, post_state, TARGET)


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_skips_consolidation_into_target_updated_after_finality(spec, phases, state):
    """
    A target that updates its finalized registration after the finalized slot
    counts as unregistered, and so does every validator that registered a
    consolidation into it.
    """
    post_spec = phases[IZAR]
    finalized_slot = finalize_at(spec, state, FINALIZED_EPOCH)
    register_validators(spec, state, slot=finalized_slot)
    register_consolidation(spec, state, SOURCE, TARGET, slot=finalized_slot)
    registration = state.validator_pq_registrations[TARGET]
    assert registration.validator_index == TARGET
    registration.pq_data = get_validator_pq_data(len(state.validators))
    registration.slot = state.slot - 1
    assert registration.slot > finalized_slot

    post_state = yield from run_fork_test(post_spec, state)

    expect_unregistered(post_spec, state, post_state, SOURCE)
    expect_unregistered(post_spec, state, post_state, TARGET)


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_skips_unfinalized_consolidation(spec, phases, state):
    """
    A consolidation registered after the finalized slot is dropped, and with
    it the registration that its validator held before.
    """
    post_spec = phases[IZAR]
    finalized_slot = finalize_at(spec, state, FINALIZED_EPOCH)
    register_validators(spec, state, slot=finalized_slot)
    register_consolidation(spec, state, SOURCE, TARGET, slot=finalized_slot + 1)

    post_state = yield from run_fork_test(post_spec, state)

    expect_unregistered(post_spec, state, post_state, SOURCE)
    assert post_state.balances[TARGET] == state.balances[TARGET]
    assert post_state.validators[TARGET].exit_epoch == spec.FAR_FUTURE_EPOCH


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_skips_consolidation_into_consolidating_target(spec, phases, state):
    """
    A target that registered a consolidation itself holds no registration of
    keys, so the consolidation into it is skipped while its own is applied.
    """
    post_spec = phases[IZAR]
    register_validators(spec, state)
    register_consolidation(spec, state, SOURCE, TARGET)
    register_consolidation(spec, state, TARGET, 5)
    balance = state.balances[TARGET] + state.balances[5]

    post_state = yield from run_fork_test(post_spec, state)

    expect_unregistered(post_spec, state, post_state, SOURCE)
    assert post_state.balances[TARGET] == 0
    assert post_state.balances[5] == balance
    assert post_state.validators[TARGET].withdrawable_epoch == post_state.fork.epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_sets_maximum_effective_balance_from_sweep_threshold(spec, phases, state):
    """
    A registered validator gets compounding credentials that hold its sweep
    threshold as its maximum effective balance. A threshold out of range
    leaves the maximum the validator had, and one below its balance is raised
    to the balance.
    """
    post_spec = phases[IZAR]
    count = len(state.validators)
    for index in range(10):
        prefix = (
            spec.ETH1_ADDRESS_WITHDRAWAL_PREFIX if index % 2 else spec.COMPOUNDING_WITHDRAWAL_PREFIX
        )
        set_credentials(spec, state, index, prefix)
    register_validators(spec, state, range(10, count))
    # In range
    register_validators(spec, state, [0, 1], sweep_threshold=100)
    # Below the minimum and above the maximum
    register_validators(spec, state, [2, 3], sweep_threshold=31)
    register_validators(spec, state, [4, 5], sweep_threshold=8193)
    # Below the balance
    register_validators(spec, state, [6, 7], sweep_threshold=40)
    state.balances[6] = 50 * ETH + 1
    state.balances[7] = 41 * ETH
    # Below the effective balance, which the balance has dropped under
    register_validators(spec, state, [8], sweep_threshold=40)
    state.balances[8] = 41 * ETH - 1
    state.validators[8].effective_balance = 41 * ETH
    # Above the maximum that compounding credentials had so far
    register_validators(spec, state, [9], sweep_threshold=4096)

    post_state = yield from run_fork_test(post_spec, state)

    maximums = [
        post_spec.get_max_effective_balance(validator) // ETH
        for validator in post_state.validators[:10]
    ]
    assert maximums == [100, 100, 2048, 32, 2048, 32, 50, 40, 40, 4096]
    assert post_state.validators[8].effective_balance == 40 * ETH
    for validator in post_state.validators[:10]:
        assert post_spec.has_compounding_withdrawal_credential(validator)
