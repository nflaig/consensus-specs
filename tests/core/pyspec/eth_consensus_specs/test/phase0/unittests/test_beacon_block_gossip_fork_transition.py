from eth_consensus_specs.test.context import (
    always_bls,
    spec_test,
    with_phases,
    with_presets,
    with_state,
)
from eth_consensus_specs.test.helpers.constants import FULU, HEZE, MINIMAL, POST_FORK_OF
from eth_consensus_specs.test.helpers.fork_choice import get_genesis_forkchoice_store_and_block
from eth_consensus_specs.test.helpers.fork_transition import (
    do_fork,
    enable_upgrade_in_process_slots,
    transition_until_fork,
)
from eth_consensus_specs.test.helpers.forks import is_post_bellatrix, is_post_gloas
from eth_consensus_specs.test.helpers.gossip import (
    get_fork_boundary_specs,
    get_seen,
    run_validate_gossip,
)

FORK_EPOCH = 2
# Gloas reads the bid of the parent, which a Fulu block does not have, and Izar
# has its own tests
PRE_FORKS = [fork for fork in POST_FORK_OF if fork not in (FULU, HEZE)]


@with_phases(phases=PRE_FORKS, other_phases=[POST_FORK_OF[fork] for fork in PRE_FORKS])
@with_presets([MINIMAL], reason="too slow")
@spec_test
@with_state
@always_bls
def test_first_block_of_fork_with_head_from_before_it(spec, phases, state):
    """
    The first block of a fork is signed with the new fork version, and is valid
    while the head, here its parent, is from before the fork.
    """
    post_spec = phases[POST_FORK_OF[spec.fork]]
    spec, post_spec, _ = get_fork_boundary_specs(spec, post_spec, FORK_EPOCH)
    enable_upgrade_in_process_slots(spec, post_spec, FORK_EPOCH)
    _, anchor_block = get_genesis_forkchoice_store_and_block(spec, state)
    store = post_spec.get_forkchoice_store(state, anchor_block)

    transition_until_fork(spec, state, FORK_EPOCH)
    _, signed_block = do_fork(state, spec, post_spec, FORK_EPOCH)
    time_ms = post_spec.compute_time_at_slot_ms(store.genesis_time_ms, signed_block.message.slot)
    kwargs = (
        {"block_payload_statuses": {}}
        if is_post_bellatrix(post_spec) and not is_post_gloas(post_spec)
        else {}
    )
    result, reason = run_validate_gossip(
        post_spec,
        seen=get_seen(post_spec),
        store=store,
        signed_beacon_block=signed_block,
        current_time_ms=time_ms,
        **kwargs,
    )
    assert result == "valid", reason
