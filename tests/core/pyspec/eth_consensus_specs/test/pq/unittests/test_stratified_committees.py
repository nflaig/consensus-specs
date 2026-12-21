import hashlib
import random

from eth_consensus_specs.test.context import spec_state_test, with_phases
from eth_consensus_specs.test.helpers.constants import PQ
from eth_consensus_specs.test.helpers.state import next_epoch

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


def get_committees(spec, state, epoch):
    """
    Return the committees of every slot of ``epoch``.
    """
    committees_per_slot = spec.get_committee_count_per_slot(state, epoch)
    start_slot = spec.compute_start_slot_at_epoch(epoch)
    return [
        [
            list(
                spec.get_beacon_committee(
                    state, spec.Slot(start_slot + offset), spec.CommitteeIndex(index)
                )
            )
            for index in range(committees_per_slot)
        ]
        for offset in range(spec.SLOTS_PER_EPOCH)
    ]


def get_slot_attesters(spec, state, epoch):
    """
    Return the members of every slot of ``epoch``, committee by committee.
    """
    return [
        [index for committee in committees for index in committee]
        for committees in get_committees(spec, state, epoch)
    ]


def sha256(data):
    return hashlib.sha256(data).digest()


def compute_reference_committees(spec, state, epoch):
    """
    Return the committees of every slot of ``epoch`` as a client would build
    them for the whole epoch at once, without ``compute_slot_attesters`` or
    ``get_beacon_committee``: each band's members go to their slots through
    the inverse of the band's permutation, then each slot's members are
    shuffled and split.
    """
    attesting_set = spec.get_attesting_set(state, epoch)
    members = list(attesting_set.core) + list(attesting_set.orbit)
    slots_per_epoch = int(spec.SLOTS_PER_EPOCH)
    band_seed = bytes(spec.get_seed(state, epoch, spec.DOMAIN_ATTESTER_BAND))
    slots = [[] for _ in range(slots_per_epoch)]
    for band, start in enumerate(range(0, len(members), slots_per_epoch)):
        permutation = spec.compute_shuffled_permutation(
            spec.Uint64(slots_per_epoch), sha256(band_seed + band.to_bytes(8, "little"))
        )
        slot_of_offset = {int(offset): slot for slot, offset in enumerate(permutation)}
        for offset in range(min(slots_per_epoch, len(members) - start)):
            slots[slot_of_offset[offset]].append(members[start + offset])
    count = int(spec.get_committee_count_per_slot(state, epoch))
    attester_seed = bytes(spec.get_seed(state, epoch, spec.DOMAIN_BEACON_ATTESTER))
    start_slot = int(spec.compute_start_slot_at_epoch(epoch))
    committees = []
    for offset, slot_members in enumerate(slots):
        size = len(slot_members)
        seed = sha256(attester_seed + (start_slot + offset).to_bytes(8, "little"))
        shuffled = (
            [slot_members[i] for i in spec.compute_shuffled_permutation(spec.Uint64(size), seed)]
            if size > 0
            else []
        )
        committees.append(
            [
                shuffled[size * index // count : size * (index + 1) // count]
                for index in range(count)
            ]
        )
    return committees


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

    # The committees are exactly the ones an independent implementation gives
    assert get_committees(spec, state, epoch) == compute_reference_committees(spec, state, epoch)

    # Each slot's members are shuffled: some slot is not in band order
    position = {index: i for i, index in enumerate(members)}
    if max(len(slot) for slot in slots) > 2:
        assert any(slot != sorted(slot, key=position.get) for slot in slots)

    # Each full band has its own permutation
    full_bands = len(members) // spec.SLOTS_PER_EPOCH
    if full_bands >= 2:
        slot_of = {index: i for i, slot in enumerate(slots) for index in slot}
        assignments = {
            tuple(slot_of[members[start + offset]] for offset in range(spec.SLOTS_PER_EPOCH))
            for start in range(0, full_bands * spec.SLOTS_PER_EPOCH, spec.SLOTS_PER_EPOCH)
        }
        assert len(assignments) > 1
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
    Bands follow the stored core order, not validator indices: with a core
    order that moves validators across bands, and orbit indices among the
    core's, a slot holds one member of each stored band but two of some band
    of validator indices.
    """
    indices = list(range(4 * spec.SLOTS_PER_EPOCH))
    random.Random(54).shuffle(indices)
    core = indices[: 3 * spec.SLOTS_PER_EPOCH]
    orbit = sorted(indices[3 * spec.SLOTS_PER_EPOCH :])
    slots = check_stratified(spec, state, core, orbit)

    by_index = sorted(core) + orbit
    assert any(
        len(set(by_index[start : start + spec.SLOTS_PER_EPOCH]).intersection(slot)) > 1
        for start in range(0, len(by_index), spec.SLOTS_PER_EPOCH)
        for slot in slots
    )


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


def set_balances(spec, state, eths):
    """
    Give each validator of ``eths`` that effective balance, allowed by its
    maximum effective balance.
    """
    for index, eth in eths.items():
        state.validators[index].max_effective_balance = spec.MAX_EFFECTIVE_BALANCE_IZAR
        state.validators[index].effective_balance = spec.Gwei(eth * ETH)
        state.balances[index] = spec.Gwei(eth * ETH)


def is_rank_order(spec, state, epoch, core):
    return core == sorted(core, key=lambda index: spec.get_core_rank(state, epoch, index))


@with_phases([PQ])
@spec_state_test
def test_stratified_committees_agree_across_epochs(spec, state):
    """
    The committees of an epoch are the same from the states of the epoch
    before, the epoch and the epoch after, though effective balances, and so
    the order a lookup would rank the core in, change in between. Ranking the
    stored core again gives other committees.
    """
    count = len(state.validators)
    step = max(1, 1024 // count)
    set_balances(spec, state, {index: 2048 - step * index for index in range(count)})
    next_epoch(spec, state)
    next_epoch(spec, state)
    epoch = spec.get_current_epoch(state) + 1
    core = list(spec.get_attesting_set(state, epoch).core)
    assert is_rank_order(spec, state, epoch, core)
    committees = get_committees(spec, state, epoch)
    assert committees == compute_reference_committees(spec, state, epoch)

    # Reverse the balances, which would reverse the bands of a ranking at lookup
    set_balances(spec, state, {index: 32 + step * index for index in range(count)})
    next_epoch(spec, state)
    assert get_committees(spec, state, epoch) == committees
    next_epoch(spec, state)
    assert get_committees(spec, state, epoch) == committees
    assert not is_rank_order(spec, state, epoch, core)

    attesting_set = spec.get_attesting_set(state, epoch)
    state.attesting_sets[epoch % spec.ATTESTING_SET_EPOCHS] = spec.AttestingSet(
        epoch=epoch,
        core=sorted(core, key=lambda index: spec.get_core_rank(state, epoch, index)),
        orbit=attesting_set.orbit,
        orbit_candidate_count=attesting_set.orbit_candidate_count,
    )
    assert get_committees(spec, state, epoch) != committees


@with_phases([PQ])
@spec_state_test
def test_stratified_committees_leak_keeps_core_order(spec, state):
    """
    During an inactivity leak the core keeps its order, without a validator
    that exited, though balances change: the core is no longer a multiple of
    ``SLOTS_PER_EPOCH``, and its committees are the same from the states of
    the epoch before, the epoch and the epoch after.
    """
    count = len(state.validators)
    step = max(1, 1024 // count)
    set_balances(spec, state, {index: 2048 - step * index for index in range(count)})
    # No attestations: finality stalls and the leak starts
    while not spec.is_in_inactivity_leak(state):
        next_epoch(spec, state)
    exited = spec.ValidatorIndex(count // 2)
    spec.initiate_validator_exit(state, exited)
    exit_epoch = state.validators[exited].exit_epoch
    while spec.get_current_epoch(state) + spec.MIN_SEED_LOOKAHEAD + 1 < exit_epoch:
        next_epoch(spec, state)
    assert spec.is_in_inactivity_leak(state)
    set_balances(spec, state, {index: 32 + step * index for index in range(count)})
    previous_core = list(spec.get_attesting_set(state, exit_epoch - 1).core)
    assert exited in previous_core

    next_epoch(spec, state)
    epoch = spec.get_current_epoch(state) + 1
    assert epoch == exit_epoch
    core = list(spec.get_attesting_set(state, epoch).core)
    assert core == [index for index in previous_core if index != exited]
    assert not is_rank_order(spec, state, epoch, core)
    attesting_set = spec.get_attesting_set(state, epoch)
    assert (len(attesting_set.core) + len(attesting_set.orbit)) % spec.SLOTS_PER_EPOCH != 0
    committees = get_committees(spec, state, epoch)
    assert committees == compute_reference_committees(spec, state, epoch)
    next_epoch(spec, state)
    assert get_committees(spec, state, epoch) == committees
    next_epoch(spec, state)
    assert get_committees(spec, state, epoch) == committees
