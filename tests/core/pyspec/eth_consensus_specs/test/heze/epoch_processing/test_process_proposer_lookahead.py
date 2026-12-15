from eth_consensus_specs.test.context import spec_state_test, with_heze_and_later
from eth_consensus_specs.test.helpers.epoch_processing import run_epoch_processing_with
from eth_consensus_specs.test.helpers.state import next_epoch
from eth_consensus_specs.test.helpers.withdrawals import (
    set_compounding_withdrawal_credential_with_balance,
)


def prepare_effective_balances_above_default_sweep_threshold(spec, state):
    """
    Give every second validator an effective balance above
    ``MAX_EFFECTIVE_BALANCE_ELECTRA`` and return the balances by index.
    """
    increment = spec.EFFECTIVE_BALANCE_INCREMENT
    choices = [
        spec.MAX_EFFECTIVE_BALANCE_HEZE,
        spec.MAX_EFFECTIVE_BALANCE_HEZE - increment,
        2 * spec.MAX_EFFECTIVE_BALANCE_ELECTRA,
        spec.MAX_EFFECTIVE_BALANCE_ELECTRA + increment,
    ]
    effective_balances = {}
    for index in range(0, len(state.validators), 2):
        effective_balance = choices[index // 2 % len(choices)]
        set_compounding_withdrawal_credential_with_balance(
            spec, state, index, effective_balance=effective_balance
        )
        spec.set_sweep_threshold(state.validators[index], spec.MAX_EFFECTIVE_BALANCE_HEZE)
        effective_balances[index] = effective_balance
    return effective_balances


@with_heze_and_later
@spec_state_test
def test_proposer_lookahead_effective_balances_above_default_sweep_threshold(spec, state):
    """
    Test that the proposer lookahead is computed from effective balances up to
    ``MAX_EFFECTIVE_BALANCE_HEZE``.
    """
    for _ in range(spec.MIN_SEED_LOOKAHEAD + 1):
        next_epoch(spec, state)
    effective_balances = prepare_effective_balances_above_default_sweep_threshold(spec, state)

    yield from run_epoch_processing_with(spec, state, "process_proposer_lookahead")

    for index, effective_balance in effective_balances.items():
        assert state.validators[index].effective_balance == effective_balance

    # run_epoch_processing_with does not increment the slot
    state.slot += 1

    epoch = spec.get_current_epoch(state) + spec.MIN_SEED_LOOKAHEAD
    assert list(state.proposer_lookahead[-spec.SLOTS_PER_EPOCH :]) == list(
        spec.get_beacon_proposer_indices(state, epoch)
    )
