from eth_consensus_specs.test.context import spec_state_test, with_heze_and_later

SEED = b"\x42" * 32


def _run_selection(spec, state, effective_balance):
    indices = spec.get_active_validator_indices(state, spec.get_current_epoch(state))
    for index in indices:
        state.validators[index].effective_balance = effective_balance
    selected = spec.compute_balance_weighted_selection(
        state, indices, spec.Bytes32(SEED), size=len(indices), shuffle_indices=False
    )
    return list(indices), list(selected)


@with_heze_and_later
@spec_state_test
def test_compute_balance_weighted_selection__max_effective_balance_always_selected(spec, state):
    indices, selected = _run_selection(spec, state, spec.MAX_EFFECTIVE_BALANCE_HEZE)

    assert selected == indices


@with_heze_and_later
@spec_state_test
def test_compute_balance_weighted_selection__default_sweep_threshold_not_always_selected(
    spec, state
):
    indices, selected = _run_selection(spec, state, spec.MAX_EFFECTIVE_BALANCE_ELECTRA)

    assert selected != indices
