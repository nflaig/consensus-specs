from eth_consensus_specs.test.context import spec_state_test, with_phases
from eth_consensus_specs.test.helpers.constants import PQ

ETH = 10**9


def set_attesting_set(spec, state, core, orbit):
    """
    Replace the attesting set of the current epoch, keeping ``core`` in the
    given (rank) order.
    """
    epoch = spec.get_current_epoch(state)
    state.attesting_sets[epoch % spec.ATTESTING_SET_EPOCHS] = spec.AttestingSet(
        epoch=epoch, core=core, orbit=orbit, orbit_candidate_count=len(orbit)
    )
    return epoch


def get_slot_attesters(spec, state, epoch):
    """
    Return the members of every slot of ``epoch``, committee by committee.
    """
    committees_per_slot = spec.get_committee_count_per_slot(state, epoch)
    start_slot = spec.compute_start_slot_at_epoch(epoch)
    slots = []
    for offset in range(spec.SLOTS_PER_EPOCH):
        slot = spec.Slot(start_slot + offset)
        members = []
        for index in range(committees_per_slot):
            members.extend(spec.get_beacon_committee(state, slot, spec.CommitteeIndex(index)))
        slots.append(members)
    return slots


def check_stratified(spec, state, core, orbit):
    epoch = set_attesting_set(spec, state, core, orbit)
    slots = get_slot_attesters(spec, state, epoch)
    members = list(core) + list(orbit)

    # Every attester sits in exactly one committee of the epoch
    seen = [index for slot in slots for index in slot]
    assert sorted(seen) == sorted(members)

    # Slot sizes differ by at most one, and no slot is empty
    sizes = [len(slot) for slot in slots]
    assert max(sizes) - min(sizes) <= 1
    assert min(sizes) > 0

    # Each slot takes at most one member of every band, and exactly one of a full band
    for start in range(0, len(members), spec.SLOTS_PER_EPOCH):
        band = set(members[start : start + spec.SLOTS_PER_EPOCH])
        counts = [len(band.intersection(slot)) for slot in slots]
        assert max(counts) <= 1
        if len(band) == spec.SLOTS_PER_EPOCH:
            assert min(counts) == 1
    return slots


def descending_balances(spec, state, core):
    """
    Give the core distinct effective balances in rank order, best first.
    """
    for rank, index in enumerate(core):
        state.validators[index].effective_balance = spec.Gwei((2048 - 8 * rank) * ETH)


@with_phases([PQ])
@spec_state_test
def test_stratified_committees_full_bands(spec, state):
    """
    Core and orbit sizes that are multiples of ``SLOTS_PER_EPOCH``.
    """
    size = 4 * spec.SLOTS_PER_EPOCH
    core = list(range(size))
    orbit = list(range(size, size + spec.SLOTS_PER_EPOCH))
    check_stratified(spec, state, core, orbit)


@with_phases([PQ])
@spec_state_test
def test_stratified_committees_uneven_sizes(spec, state):
    """
    Core and orbit sizes that are not multiples of ``SLOTS_PER_EPOCH``, as
    after a core exit.
    """
    core = list(range(3 * spec.SLOTS_PER_EPOCH + 5))
    orbit = list(range(len(core), len(core) + spec.SLOTS_PER_EPOCH - 3))
    check_stratified(spec, state, core, orbit)


@with_phases([PQ])
@spec_state_test
def test_stratified_committees_small_core(spec, state):
    """
    A core smaller than one band still leaves no slot empty when the orbit
    fills the band.
    """
    core = list(range(spec.SLOTS_PER_EPOCH - 3))
    orbit = list(range(len(core), len(core) + spec.SLOTS_PER_EPOCH + 1))
    check_stratified(spec, state, core, orbit)


@with_phases([PQ])
@spec_state_test
def test_stratified_committees_core_order(spec, state):
    """
    Bands follow the stored core order, not validator indices.
    """
    core = list(reversed(range(3 * spec.SLOTS_PER_EPOCH)))
    orbit = list(range(len(core), len(core) + spec.SLOTS_PER_EPOCH))
    check_stratified(spec, state, core, orbit)


@with_phases([PQ])
@spec_state_test
def test_stratified_committees_balanced_slot_weight(spec, state):
    """
    With distinct core balances, slot core weights differ by at most the
    spread of core balances.
    """
    core = list(range(4 * spec.SLOTS_PER_EPOCH))
    orbit = list(range(len(core), len(core) + spec.SLOTS_PER_EPOCH))
    descending_balances(spec, state, core)
    slots = check_stratified(spec, state, core, orbit)

    core_set = set(core)
    weights = [
        sum(state.validators[index].effective_balance for index in slot if index in core_set)
        for slot in slots
    ]
    balances = [state.validators[index].effective_balance for index in core]
    assert max(weights) - min(weights) <= max(balances) - min(balances)
