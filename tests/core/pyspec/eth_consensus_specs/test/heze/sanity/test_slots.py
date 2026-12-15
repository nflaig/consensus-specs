from eth_consensus_specs.test.context import spec_state_test, with_heze_and_later
from eth_consensus_specs.test.helpers.state import next_epoch
from eth_consensus_specs.test.heze.epoch_processing.test_process_proposer_lookahead import (
    prepare_effective_balances_above_default_sweep_threshold,
)


@with_heze_and_later
@spec_state_test
def test_epoch_transition_effective_balances_above_default_sweep_threshold(spec, state):
    """
    Test an epoch transition with effective balances up to ``MAX_EFFECTIVE_BALANCE_HEZE``.
    """
    next_epoch(spec, state)
    effective_balances = prepare_effective_balances_above_default_sweep_threshold(spec, state)

    yield "pre", state
    slots = spec.SLOTS_PER_EPOCH
    yield "slots", int(slots)
    spec.process_slots(state, state.slot + slots)
    yield "post", state

    # Nobody attested, each validator is penalized in proportion to its effective balance
    penalties = {
        index: effective_balance - state.balances[index]
        for index, effective_balance in effective_balances.items()
    }
    for index, effective_balance in effective_balances.items():
        assert penalties[index] > 0
        assert state.validators[index].effective_balance == effective_balance
    lowest = min(effective_balances, key=effective_balances.get)
    highest = max(effective_balances, key=effective_balances.get)
    assert penalties[highest] > penalties[lowest]
