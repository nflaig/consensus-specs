from eth_consensus_specs.test.context import (
    spec_test,
    with_phases,
    with_state,
)
from eth_consensus_specs.test.helpers.constants import HEZE, IZAR
from eth_consensus_specs.test.helpers.izar.fork import upgrade_registered_state


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_selection_weighs_balances_up_to_the_new_maximum(spec, phases, state):
    """
    A validator at the new maximum effective balance is selected four times as
    often as one at the maximum that compounding credentials had so far.
    """
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    state.validators[0].effective_balance = post_spec.MAX_EFFECTIVE_BALANCE_IZAR
    state.validators[1].effective_balance = post_spec.MAX_EFFECTIVE_BALANCE_ELECTRA

    selected = post_spec.compute_balance_weighted_selection(
        state,
        [post_spec.ValidatorIndex(0), post_spec.ValidatorIndex(1)],
        seed=post_spec.Bytes32(b"\x01" * 32),
        size=post_spec.Uint64(400),
        shuffle_indices=False,
    )

    counts = [[int(index) for index in selected].count(index) for index in (0, 1)]
    assert sum(counts) == 400
    assert 3 * counts[1] < counts[0] < 5 * counts[1]
