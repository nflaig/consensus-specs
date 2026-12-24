from eth_consensus_specs.test.context import (
    spec_state_test,
    with_izar_and_later,
)
from eth_consensus_specs.test.helpers.gossip import (
    get_filename,
    get_seen,
    get_store_from_state,
    import_diverged_branches,
    run_validate_gossip,
)
from eth_consensus_specs.test.helpers.keys import privkeys
from eth_consensus_specs.test.helpers.signatures import get_payload_attestation_message_signature


@with_izar_and_later
@spec_state_test
def test_gossip_payload_attestation_message__ptc_from_voted_block_branch(spec, state):
    """
    Two branches that split two epochs ago have different PTCs. A payload
    attestation is checked with the PTC of the block it votes for: a vote for
    either branch is valid, although only one of them is the head, and a vote
    from a member of only the other branch's PTC is rejected.
    """
    yield "topic", "meta", "payload_attestation_message"
    yield "state", state
    store, signed_anchor = get_store_from_state(spec, state)
    signed_blocks, branches = import_diverged_branches(spec, state, store)
    signed_blocks = [signed_anchor, *signed_blocks]
    for signed_block in signed_blocks:
        yield get_filename(signed_block), signed_block
    yield "blocks", "meta", [{"block": get_filename(b)} for b in signed_blocks]

    slot = branches[0][1].slot
    ptcs = [spec.get_ptc(branch_state, slot) for _, branch_state in branches]
    # For each branch, a validator that is only in its PTC
    members = [
        next(index for index in own if index not in other) for own, other in [ptcs, ptcs[::-1]]
    ]
    current_time_ms = spec.compute_time_at_slot_ms(store.genesis_time_ms, slot) + 500

    seen = get_seen(spec)
    messages = []
    for voters, expected in [(members[::-1], "reject"), (members, "valid")]:
        for (block_root, branch_state), validator_index in zip(branches, voters, strict=True):
            payload_attestation_message = spec.PayloadAttestationMessage(
                validator_index=validator_index,
                data=spec.PayloadAttestationData(beacon_block_root=block_root, slot=slot),
            )
            payload_attestation_message.signature = get_payload_attestation_message_signature(
                spec, branch_state, payload_attestation_message, privkeys[validator_index]
            )
            yield get_filename(payload_attestation_message), payload_attestation_message
            result, reason = run_validate_gossip(
                spec,
                seen=seen,
                store=store,
                payload_attestation_message=payload_attestation_message,
                current_time_ms=current_time_ms,
            )
            assert result == expected, reason
            message = {
                "current_time_ms": int(current_time_ms),
                "message": get_filename(payload_attestation_message),
                "expected": result,
            }
            if expected == "reject":
                assert reason == "validator is not in the payload timeliness committee"
                message["reason"] = reason
            messages.append(message)
    yield "messages", "meta", messages
