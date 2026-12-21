from eth_consensus_specs.test.context import (
    spec_test,
    with_fork_config_emit,
    with_phases,
    with_state,
)
from eth_consensus_specs.test.helpers.constants import HEZE, PQ
from eth_consensus_specs.test.helpers.pq.fork import PQ_FORK_TEST_META_TAGS, run_fork_test
from eth_consensus_specs.test.helpers.pq.registrations import register_xmss_pubkeys
from eth_consensus_specs.test.utils import with_meta_tags


def check_upgrade_committees(post_spec, post_state):
    """
    The committees of the upgrade epoch and the next partition their
    attesting sets, whose sizes are not multiples of ``SLOTS_PER_EPOCH``, and
    the upgrade's PTC window is drawn from them.
    """
    epoch = post_spec.get_current_epoch(post_state)
    for target in (epoch, epoch + 1):
        attesting_set = post_spec.get_attesting_set(post_state, target)
        members = list(attesting_set.core) + list(attesting_set.orbit)
        assert len(members) % post_spec.SLOTS_PER_EPOCH != 0
        start = post_spec.compute_start_slot_at_epoch(target)
        seen = []
        for offset in range(post_spec.SLOTS_PER_EPOCH):
            slot = post_spec.Slot(start + offset)
            slot_members = []
            for index in range(post_spec.get_committee_count_per_slot(post_state, target)):
                slot_members.extend(
                    post_spec.get_beacon_committee(
                        post_state, slot, post_spec.CommitteeIndex(index)
                    )
                )
            assert len(slot_members) in (
                len(members) // post_spec.SLOTS_PER_EPOCH,
                len(members) // post_spec.SLOTS_PER_EPOCH + 1,
            )
            seed = post_spec.sha256(
                post_spec.get_seed(post_state, target, post_spec.DOMAIN_PTC_ATTESTER)
                + post_spec.uint_to_bytes(slot)
            )
            expected = post_spec.compute_balance_weighted_selection(
                post_state, slot_members, seed, size=post_spec.PTC_SIZE_IZAR, shuffle_indices=False
            )
            window_offset = (int(target) - int(epoch) + 1) * int(post_spec.SLOTS_PER_EPOCH) + offset
            assert list(post_state.ptc_window[window_offset]) == list(expected)
            seen.extend(slot_members)
        assert sorted(seen) == sorted(members)


@with_phases(phases=[HEZE], other_phases=[PQ])
@spec_test
@with_fork_config_emit({"CORE_SIZE": 29, "ORBIT_SIZE": 6}, PQ)
@with_state
@with_meta_tags(PQ_FORK_TEST_META_TAGS)
def test_fork_stratified_committees_uneven_sizes(spec, phases, state):
    """
    A core and an orbit whose sizes, and their sum, are not multiples of
    ``SLOTS_PER_EPOCH``: slots differ in size, so the committees cannot be cut
    from one list of the epoch by uniform offsets.
    """
    for index in range(len(state.validators)):
        validator = state.validators[index]
        validator.withdrawal_credentials = (
            spec.COMPOUNDING_WITHDRAWAL_PREFIX + b"\x00" * 11 + b"\x22" * 20
        )
        validator.effective_balance = spec.Gwei((32 + (index * 37) % 300) * 10**9)
        state.balances[index] = validator.effective_balance
    register_xmss_pubkeys(spec, state)
    post_spec = phases[PQ]
    post_state = yield from run_fork_test(post_spec, state)
    check_upgrade_committees(post_spec, post_state)


@with_phases(phases=[HEZE], other_phases=[PQ])
@spec_test
@with_fork_config_emit({"CORE_SIZE": 5, "ORBIT_SIZE": 30}, PQ)
@with_state
@with_meta_tags(PQ_FORK_TEST_META_TAGS)
def test_fork_stratified_committees_core_smaller_than_band(spec, phases, state):
    """
    A core smaller than one band: the orbit completes the first band, so no
    slot is empty and every slot draws a PTC.
    """
    register_xmss_pubkeys(spec, state)
    post_spec = phases[PQ]
    post_state = yield from run_fork_test(post_spec, state)
    check_upgrade_committees(post_spec, post_state)
