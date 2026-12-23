from eth_consensus_specs.test.context import spec_state_test, with_izar_and_later


@with_izar_and_later
@spec_state_test
def test_pq_registration_period(spec, state):
    period = spec.config.EPOCHS_PER_PQ_REGISTRATION_PERIOD
    assert period > 0

    # The cutoff slot is one registration period before the upgrade
    if spec.config.IZAR_FORK_EPOCH != spec.FAR_FUTURE_EPOCH:
        assert spec.config.IZAR_FORK_EPOCH % period == 0
