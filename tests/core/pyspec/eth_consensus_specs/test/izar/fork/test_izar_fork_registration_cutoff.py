from eth_consensus_specs.test.context import (
    default_activation_threshold,
    default_balances_electra,
    spec_test,
    with_custom_state,
    with_phases,
)
from eth_consensus_specs.test.helpers.constants import HEZE, IZAR
from eth_consensus_specs.test.helpers.izar.fork import (
    IZAR_FORK_TEST_META_TAGS,
    run_fork_test,
)
from eth_consensus_specs.test.helpers.izar.registrations import (
    advance_to_next_registration_period,
    get_registration_pq_data,
    register_xmss_pubkeys,
    set_finalized_epoch,
)
from eth_consensus_specs.test.helpers.keys import get_vrf_root, xmss_pubkeys
from eth_consensus_specs.test.heze.block_processing.test_process_validator_pq_registration_request import (
    prepare_validator_pq_registration_request,
)
from eth_consensus_specs.test.utils import with_meta_tags


def process_registration(spec, state, index, key_index):
    """
    Process a request that registers for ``index`` the XMSS key of ``key_index``.
    """
    pq_data = get_registration_pq_data(xmss_pubkeys[key_index], get_vrf_root(key_index))
    request = prepare_validator_pq_registration_request(spec, state, index, pq_data)
    spec.process_validator_pq_registration_request(state, request)
    assert any(
        registration.validator_index == index and registration.pq_data == pq_data
        for registration in state.validator_pq_registrations
    )


def advance_to_upgrade(spec, state):
    """
    Move ``state`` from the period after the cutoff slot to the upgrade, with
    the cutoff slot finalized.
    """
    advance_to_next_registration_period(spec, state)
    set_finalized_epoch(spec, state, spec.get_current_epoch(state) - 2)


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_custom_state(default_balances_electra, default_activation_threshold)
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_uses_registration_written_at_cutoff_slot(spec, phases, state):
    count = len(state.validators)
    register_xmss_pubkeys(spec, state)
    advance_to_next_registration_period(spec, state)
    process_registration(spec, state, 1, count)
    assert len(state.previous_validator_pq_registrations.registrations) == 0
    advance_to_upgrade(spec, state)

    post_state = yield from run_fork_test(phases[IZAR], state)

    assert post_state.validators[1].pubkey == xmss_pubkeys[count]


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_custom_state(default_balances_electra, default_activation_threshold)
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_uses_previous_registration_after_overwrite(spec, phases, state):
    count = len(state.validators)
    register_xmss_pubkeys(spec, state)
    advance_to_next_registration_period(spec, state)
    state.slot += 1
    process_registration(spec, state, 1, count)
    advance_to_upgrade(spec, state)

    post_state = yield from run_fork_test(phases[IZAR], state)

    assert post_state.validators[1].pubkey == xmss_pubkeys[1]
    assert post_state.validators[1].exit_epoch == spec.FAR_FUTURE_EPOCH


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_custom_state(default_balances_electra, default_activation_threshold)
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_uses_previous_registration_after_two_overwrites(spec, phases, state):
    count = len(state.validators)
    register_xmss_pubkeys(spec, state)
    advance_to_next_registration_period(spec, state)
    state.slot += 1
    process_registration(spec, state, 1, count)
    state.slot += 1
    process_registration(spec, state, 1, count + 1)
    advance_to_upgrade(spec, state)

    post_state = yield from run_fork_test(phases[IZAR], state)

    assert post_state.validators[1].pubkey == xmss_pubkeys[1]


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_custom_state(default_balances_electra, default_activation_threshold)
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_ignores_registration_first_written_after_cutoff_slot(spec, phases, state):
    count = len(state.validators)
    register_xmss_pubkeys(spec, state, [index for index in range(count) if index != 1])
    advance_to_next_registration_period(spec, state)
    state.slot += 1
    process_registration(spec, state, 1, 1)
    advance_to_upgrade(spec, state)

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    validator = post_state.validators[1]
    assert validator.pubkey == post_spec.compute_legacy_xmss_pubkey(state.validators[1].pubkey)
    assert validator.exit_epoch == post_state.fork.epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_custom_state(default_balances_electra, default_activation_threshold)
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_ignores_previous_registrations_of_earlier_period(spec, phases, state):
    """
    A registration overwritten one period before the cutoff slot is a previous
    registration of that earlier period only, so the upgrade uses the
    registration that overwrote it.
    """
    count = len(state.validators)
    register_xmss_pubkeys(spec, state)
    advance_to_next_registration_period(spec, state)
    state.slot += 1
    process_registration(spec, state, 1, count)
    assert len(state.previous_validator_pq_registrations.registrations) == 1
    advance_to_next_registration_period(spec, state)
    advance_to_upgrade(spec, state)

    post_state = yield from run_fork_test(phases[IZAR], state)

    assert post_state.validators[1].pubkey == xmss_pubkeys[count]


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_custom_state(default_balances_electra, default_activation_threshold)
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_ignores_previous_registrations_with_other_period_start(spec, phases, state):
    """
    The upgrade uses previous registrations only if they are those of the
    period of the cutoff slot. It does not rely on Heze having dropped the
    others.
    """
    count = len(state.validators)
    register_xmss_pubkeys(spec, state)
    advance_to_next_registration_period(spec, state)
    state.slot += 1
    process_registration(spec, state, 1, count)
    assert len(state.previous_validator_pq_registrations.registrations) == 1
    state.previous_validator_pq_registrations.period_start_slot = 0
    advance_to_upgrade(spec, state)

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    validator = post_state.validators[1]
    assert validator.pubkey == post_spec.compute_legacy_xmss_pubkey(state.validators[1].pubkey)
    assert validator.exit_epoch == post_state.fork.epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_custom_state(default_balances_electra, default_activation_threshold)
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_drops_unfinalized_previous_registration(spec, phases, state):
    """
    The registration that a validator had at the cutoff slot does not count if
    it was written after the finalized slot, even if an earlier one was
    finalized.
    """
    count = len(state.validators)
    register_xmss_pubkeys(spec, state)
    state.slot += 1
    process_registration(spec, state, 1, count)
    advance_to_next_registration_period(spec, state)
    state.slot += 1
    process_registration(spec, state, 1, count + 1)
    advance_to_next_registration_period(spec, state)
    assert state.finalized_checkpoint.epoch == 0

    post_spec = phases[IZAR]
    post_state = yield from run_fork_test(post_spec, state)

    validator = post_state.validators[1]
    assert validator.pubkey == post_spec.compute_legacy_xmss_pubkey(state.validators[1].pubkey)
    assert validator.exit_epoch == post_state.fork.epoch


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_custom_state(default_balances_electra, default_activation_threshold)
@with_meta_tags(IZAR_FORK_TEST_META_TAGS)
def test_fork_branches_sharing_cutoff_slot_share_keys(spec, phases, state):
    """
    Two branches that split after the finalized cutoff slot and register
    different keys, or change a key, before the upgrade give every index the
    same key after it.
    """
    count = len(state.validators)
    register_xmss_pubkeys(spec, state, [index for index in range(count) if index != 4])
    advance_to_next_registration_period(spec, state)
    state.slot += 1

    branch_a = state.copy()
    branch_b = state.copy()
    # 4 registers a different key on each branch
    process_registration(spec, branch_a, 4, count)
    process_registration(spec, branch_b, 4, count + 1)
    # 8 changes its key on one branch only
    process_registration(spec, branch_a, 8, count + 2)
    for branch in (branch_a, branch_b):
        advance_to_upgrade(spec, branch)

    post_spec = phases[IZAR]
    post_a = post_spec.upgrade_to_izar(branch_a.copy())
    post_b = yield from run_fork_test(post_spec, branch_b)

    keys_a = [validator.pubkey for validator in post_a.validators]
    keys_b = [validator.pubkey for validator in post_b.validators]
    assert keys_a == keys_b
    # 4 is unregistered on both branches
    assert keys_a[4] == post_spec.compute_legacy_xmss_pubkey(state.validators[4].pubkey)
    # 8 keeps the key it had at the cutoff slot on both branches
    assert keys_a[8] == xmss_pubkeys[8]
