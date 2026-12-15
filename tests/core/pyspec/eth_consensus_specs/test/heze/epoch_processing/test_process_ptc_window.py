from eth_consensus_specs.test.context import (
    single_phase,
    spec_state_test_with_matching_config,
    with_heze_and_later,
)
from eth_consensus_specs.test.helpers.epoch_processing import run_epoch_processing_with
from eth_consensus_specs.test.heze.epoch_processing.test_process_proposer_lookahead import (
    prepare_effective_balances_above_default_sweep_threshold,
)


@with_heze_and_later
@spec_state_test_with_matching_config
@single_phase
def test_process_ptc_window__effective_balances_above_default_sweep_threshold(spec, state):
    """
    Test that the payload timeliness committees are computed from effective
    balances up to ``MAX_EFFECTIVE_BALANCE_HEZE``.
    """
    spec.process_slots(state, state.slot + 2 * spec.SLOTS_PER_EPOCH - 1)
    effective_balances = prepare_effective_balances_above_default_sweep_threshold(spec, state)

    yield from run_epoch_processing_with(spec, state, "process_ptc_window")

    for index, effective_balance in effective_balances.items():
        assert state.validators[index].effective_balance == effective_balance

    # run_epoch_processing_with does not increment the slot
    state.slot += 1

    start_slot = spec.compute_start_slot_at_epoch(
        spec.get_current_epoch(state) + spec.MIN_SEED_LOOKAHEAD
    )
    assert list(state.ptc_window[-spec.SLOTS_PER_EPOCH :]) == [
        spec.compute_ptc(state, spec.Slot(slot))
        for slot in range(start_slot, start_slot + spec.SLOTS_PER_EPOCH)
    ]
