from eth_consensus_specs.test.context import (
    single_phase,
    spec_test,
    with_izar_and_later,
)


@with_izar_and_later
@spec_test
@single_phase
def test_izar_fork_epoch(spec):
    if spec.config.IZAR_FORK_EPOCH != spec.FAR_FUTURE_EPOCH:
        assert spec.config.IZAR_FORK_EPOCH % spec.config.EPOCHS_PER_PQ_REGISTRATION_PERIOD == 0
