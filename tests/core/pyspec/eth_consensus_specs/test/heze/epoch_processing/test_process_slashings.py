from eth_consensus_specs.test.context import spec_state_test, with_heze_and_later
from eth_consensus_specs.test.heze.epoch_processing.test_process_proposer_lookahead import (
    prepare_effective_balances_above_default_sweep_threshold,
)
from eth_consensus_specs.test.phase0.epoch_processing.test_process_slashings import (
    run_process_slashings,
    slash_validators,
)


@with_heze_and_later
@spec_state_test
def test_slashings_effective_balances_above_default_sweep_threshold(spec, state):
    """
    Test that the correlation penalty scales with effective balances up to
    ``MAX_EFFECTIVE_BALANCE_HEZE``.
    """
    effective_balances = prepare_effective_balances_above_default_sweep_threshold(spec, state)
    slashed_indices = sorted(effective_balances)[:4]
    out_epoch = spec.get_current_epoch(state) + (spec.EPOCHS_PER_SLASHINGS_VECTOR // 2)
    slash_validators(spec, state, slashed_indices, [out_epoch] * len(slashed_indices))

    pre_state = state.copy()
    total_balance = spec.get_total_active_balance(state)
    adjusted_total_slashing_balance = min(
        sum(state.slashings) * spec.PROPORTIONAL_SLASHING_MULTIPLIER_BELLATRIX, total_balance
    )
    penalty_per_increment = adjusted_total_slashing_balance // (
        total_balance // spec.EFFECTIVE_BALANCE_INCREMENT
    )

    yield from run_process_slashings(spec, state)

    for index in slashed_indices:
        increments = effective_balances[index] // spec.EFFECTIVE_BALANCE_INCREMENT
        penalty = penalty_per_increment * increments
        assert 0 < penalty < pre_state.balances[index]
        assert state.balances[index] == pre_state.balances[index] - penalty
