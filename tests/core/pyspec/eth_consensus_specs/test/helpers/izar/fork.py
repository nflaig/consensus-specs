from hashlib import shake_256

from eth_consensus_specs.test.helpers.constants import (
    IZAR,
)
from eth_consensus_specs.test.helpers.state import next_epoch

IZAR_FORK_TEST_META_TAGS = {
    "fork": IZAR,
}


def get_validator_pq_data(index):
    """
    The PQ material that validator ``index`` registers, an XMSS public key
    followed by a VRF root.
    """
    seed = int(index).to_bytes(8, "little")
    return shake_256(b"validator pubkey" + seed).digest(40) + shake_256(b"vrf root" + seed).digest(
        40
    )


def get_legacy_keys(pubkey):
    """
    The XMSS public key and the VRF root derived from the BLS public key
    ``pubkey``, which a validator or builder without a registration gets.
    """
    return (
        shake_256(bytes(pubkey) + b"\x00").digest(40),
        shake_256(bytes(pubkey) + b"\x01").digest(40),
    )


def get_builder_pq_data(index):
    """
    The XMSS public key that builder ``index`` registers.
    """
    return shake_256(b"builder pubkey" + int(index).to_bytes(8, "little")).digest(40)


def finalize_at(spec, state, epoch):
    """
    Advance ``state`` two epochs past ``epoch``, mark ``epoch`` finalized and
    return its start slot.
    """
    for _ in range(epoch + 2):
        next_epoch(spec, state)
    state.finalized_checkpoint = spec.Checkpoint(
        epoch=epoch, root=spec.get_block_root(state, epoch)
    )
    return spec.compute_start_slot_at_epoch(epoch)


def register_validators(spec, state, indices=None, slot=0, sweep_threshold=0):
    """
    Add a PQ registration last written at ``slot`` for each of ``indices``,
    every validator by default.
    """
    if indices is None:
        indices = range(len(state.validators))
    for index in indices:
        state.validator_pq_registrations.append(
            spec.ValidatorPQRegistration(
                validator_index=index,
                pq_data=get_validator_pq_data(index),
                target_index=index,
                sweep_threshold=sweep_threshold,
                slot=slot,
            )
        )


def register_consolidation(spec, state, source_index, target_index, slot=0):
    """
    Add a registration last written at ``slot`` of the consolidation of
    ``source_index`` into ``target_index``, replacing the registration of
    ``source_index`` if it has one.
    """
    registration = spec.ValidatorPQRegistration(
        validator_index=source_index,
        target_index=target_index,
        slot=slot,
    )
    for position, existing in enumerate(state.validator_pq_registrations):
        if existing.validator_index == source_index:
            state.validator_pq_registrations[position] = registration
            return
    state.validator_pq_registrations.append(registration)


def register_builders(spec, state, indices=None, slot=0):
    """
    Add a PQ registration last written at ``slot`` for each of the builders
    ``indices``, every builder by default.
    """
    if indices is None:
        indices = range(len(state.builders))
    for index in indices:
        state.builder_pq_registrations.append(
            spec.BuilderPQRegistration(
                builder_pubkey=state.builders[index].pubkey,
                pq_data=get_builder_pq_data(index),
                slot=slot,
            )
        )


def upgrade_registered_state(spec, post_spec, state):
    """
    Register every validator and builder and return the upgraded state.
    """
    register_validators(spec, state)
    register_builders(spec, state)
    return post_spec.upgrade_to_izar(state)


def get_deposit_pubkey(xmss_pubkey):
    """
    The 48 bytes by which a deposit or an execution-layer request names the
    XMSS public key ``xmss_pubkey``.
    """
    return b"\x00" * 8 + bytes(xmss_pubkey)


def get_builder_payment_quorum(pre_spec, pre_state):
    # A slot's share of the active stake, as Heze counts it
    epoch = pre_spec.get_current_epoch(pre_state)
    total = sum(
        int(validator.effective_balance)
        for validator in pre_state.validators
        if validator.activation_epoch <= epoch < validator.exit_epoch
    )
    total = max(int(pre_spec.EFFECTIVE_BALANCE_INCREMENT), total)
    per_slot = total // int(pre_spec.SLOTS_PER_EPOCH)
    return (
        per_slot
        * int(pre_spec.BUILDER_PAYMENT_THRESHOLD_NUMERATOR)
        // int(pre_spec.BUILDER_PAYMENT_THRESHOLD_DENOMINATOR)
    )


def run_fork_test(post_spec, pre_state):
    yield "pre", pre_state

    # The upgrade removes the unfinalized registrations from the state it is
    # handed, so it is given a copy
    post_state = post_spec.upgrade_to_izar(pre_state.copy())

    stable_fields = [
        "genesis_time",
        "genesis_validators_root",
        "slot",
        "latest_block_header",
        "block_roots",
        "state_roots",
        "historical_roots",
        "randao_mixes",
        "slashings",
        "previous_epoch_participation",
        "current_epoch_participation",
        "justification_bits",
        "previous_justified_checkpoint",
        "current_justified_checkpoint",
        "finalized_checkpoint",
        "inactivity_scores",
        "latest_block_hash",
        "next_withdrawal_index",
        "next_withdrawal_validator_index",
        "historical_summaries",
        "deposit_balance_to_consume",
        "exit_balance_to_consume",
        "earliest_exit_epoch",
        "consolidation_balance_to_consume",
        "earliest_consolidation_epoch",
        "pending_partial_withdrawals",
        "pending_consolidations",
        "next_withdrawal_builder_index",
        "execution_payload_availability",
        "latest_execution_payload_bid",
        "payload_expected_withdrawals",
    ]
    for field in stable_fields:
        assert getattr(pre_state, field) == getattr(post_state, field), field

    removed_fields = [
        "current_sync_committee",
        "next_sync_committee",
        "validator_pq_registrations",
        "builder_pq_registrations",
    ]
    for field in removed_fields:
        assert not hasattr(post_state, field), field

    epoch = post_spec.get_current_epoch(post_state)
    finalized_slot = post_spec.compute_start_slot_at_epoch(pre_state.finalized_checkpoint.epoch)

    # A validator takes the keys it registered for itself, if the registration
    # is finalized and does not name a key derived from a BLS public key. Any
    # other validator gets the keys derived from its BLS public key and is
    # exited.
    legacy_pubkeys = {get_legacy_keys(validator.pubkey)[0] for validator in pre_state.validators}
    finalized_registrations = [
        registration
        for registration in pre_state.validator_pq_registrations
        if registration.slot <= finalized_slot
    ]
    registered = {
        int(registration.validator_index): registration
        for registration in finalized_registrations
        if registration.target_index == registration.validator_index
        and bytes(registration.pq_data[:40]) not in legacy_pubkeys
    }

    # A validator that registered a consolidation is consolidated into its
    # target, in the order of the registrations, if the target is registered
    # and stays within the maximum effective balance
    increment = int(post_spec.EFFECTIVE_BALANCE_INCREMENT)
    max_balance = int(post_spec.MAX_EFFECTIVE_BALANCE_IZAR)
    balances = [int(balance) for balance in pre_state.balances]
    consolidated = {}
    for registration in finalized_registrations:
        source = int(registration.validator_index)
        target = int(registration.target_index)
        if source == target or target not in registered:
            continue
        if balances[source] + balances[target] > max_balance + increment:
            continue
        balances[target] += balances[source]
        balances[source] = 0
        consolidated[source] = target
    assert [int(balance) for balance in post_state.balances] == balances

    assert len(post_state.validators) == len(pre_state.validators)
    for index, (pre_validator, post_validator) in enumerate(
        zip(pre_state.validators, post_state.validators, strict=True)
    ):
        stable_validator_fields = [
            "slashed",
            "activation_eligibility_epoch",
            "activation_epoch",
        ]
        for field in stable_validator_fields:
            assert getattr(pre_validator, field) == getattr(post_validator, field), field
        pre_credentials = bytes(pre_validator.withdrawal_credentials)
        if index in registered:
            registration = registered[index]
            assert bytes(post_validator.pubkey) == bytes(registration.pq_data[:40])
            assert bytes(post_validator.vrf_root) == bytes(registration.pq_data[40:])
            assert post_validator.exit_epoch == pre_validator.exit_epoch
            assert post_validator.withdrawable_epoch == pre_validator.withdrawable_epoch
            # Its maximum effective balance is its sweep threshold, or the one
            # it had if that is out of range, raised to its balance
            is_compounding = pre_credentials[:1] == bytes(post_spec.COMPOUNDING_WITHDRAWAL_PREFIX)
            is_eth1 = pre_credentials[:1] == bytes(post_spec.ETH1_ADDRESS_WITHDRAWAL_PREFIX)
            max_effective_balance = int(registration.sweep_threshold) * increment
            if not int(post_spec.MIN_ACTIVATION_BALANCE) <= max_effective_balance <= max_balance:
                max_effective_balance = int(
                    post_spec.MAX_EFFECTIVE_BALANCE_ELECTRA
                    if is_compounding
                    else post_spec.MIN_ACTIVATION_BALANCE
                )
            if max_effective_balance + increment < balances[index]:
                max_effective_balance = min(balances[index] // increment * increment, max_balance)
            # It is kept in its credentials, which are compounding from now on
            if is_compounding or is_eth1:
                assert bytes(post_validator.withdrawal_credentials) == (
                    bytes(post_spec.COMPOUNDING_WITHDRAWAL_PREFIX)
                    + (max_effective_balance // increment).to_bytes(2, "little")
                    + pre_credentials[3:]
                )
                assert post_spec.get_max_effective_balance(post_validator) == max_effective_balance
            else:
                assert bytes(post_validator.withdrawal_credentials) == pre_credentials
            if index in consolidated.values():
                effective_balance = balances[index] // increment * increment
            else:
                effective_balance = int(pre_validator.effective_balance)
            assert post_validator.effective_balance == min(effective_balance, max_effective_balance)
            continue
        assert bytes(post_validator.withdrawal_credentials) == pre_credentials
        legacy_pubkey, legacy_vrf_root = get_legacy_keys(pre_validator.pubkey)
        assert bytes(post_validator.pubkey) == legacy_pubkey
        assert bytes(post_validator.vrf_root) == legacy_vrf_root
        if index in consolidated:
            # A consolidated validator has nothing left to withdraw
            assert post_validator.effective_balance == 0
            assert post_validator.exit_epoch == epoch
            assert post_validator.withdrawable_epoch == epoch
            continue
        assert post_validator.effective_balance == pre_validator.effective_balance
        assert post_validator.exit_epoch == min(pre_validator.exit_epoch, epoch)
        if pre_validator.slashed:
            assert post_validator.withdrawable_epoch == pre_validator.withdrawable_epoch
        else:
            assert post_validator.withdrawable_epoch == min(
                pre_validator.withdrawable_epoch,
                epoch + post_spec.config.UNREGISTERED_VALIDATOR_WITHDRAWABILITY_DELAY,
            )

    # A builder takes the key it registered, or the key derived from its BLS
    # public key and can withdraw at once
    legacy_builder_pubkeys = {get_legacy_keys(builder.pubkey)[0] for builder in pre_state.builders}
    registered_builders = {
        bytes(registration.builder_pubkey): bytes(registration.pq_data)
        for registration in pre_state.builder_pq_registrations
        if registration.slot <= finalized_slot
        and bytes(registration.pq_data) not in legacy_builder_pubkeys
    }
    assert len(post_state.builders) == len(pre_state.builders)
    for pre_builder, post_builder in zip(pre_state.builders, post_state.builders, strict=True):
        for field in ["version", "execution_address", "balance", "deposit_epoch"]:
            assert getattr(pre_builder, field) == getattr(post_builder, field), field
        if bytes(pre_builder.pubkey) in registered_builders:
            assert bytes(post_builder.pubkey) == registered_builders[bytes(pre_builder.pubkey)]
            assert post_builder.withdrawable_epoch == pre_builder.withdrawable_epoch
        else:
            assert bytes(post_builder.pubkey) == get_legacy_keys(pre_builder.pubkey)[0]
            assert post_builder.withdrawable_epoch == min(pre_builder.withdrawable_epoch, epoch)

    # The pending payments of an unregistered builder are paid if they reached
    # the quorum and cleared either way
    quorum = get_builder_payment_quorum(post_spec, pre_state)
    paid = []
    for pre_payment, post_payment in zip(
        pre_state.builder_pending_payments, post_state.builder_pending_payments, strict=True
    ):
        if pre_payment.withdrawal.amount == 0:
            assert post_payment == pre_payment
            continue
        builder = pre_state.builders[pre_payment.withdrawal.builder_index]
        if bytes(builder.pubkey) in registered_builders:
            assert post_payment == pre_payment
            continue
        assert post_payment == post_spec.BuilderPendingPayment()
        if pre_payment.weight >= quorum:
            paid.append(pre_payment.withdrawal)
    assert list(post_state.builder_pending_withdrawals) == (
        list(pre_state.builder_pending_withdrawals) + paid
    )

    # A pending deposit for an existing validator names its new key, one for a
    # new validator keeps its BLS public key, and any other is removed
    pre_pubkeys = [validator.pubkey for validator in pre_state.validators]
    kept_deposits = [
        deposit
        for deposit in pre_state.pending_deposits
        if deposit.pubkey in pre_pubkeys or post_spec.is_legacy_pubkey(deposit.pubkey)
    ]
    for pre_deposit, post_deposit in zip(kept_deposits, post_state.pending_deposits, strict=True):
        if pre_deposit.pubkey in pre_pubkeys:
            validator = post_state.validators[pre_pubkeys.index(pre_deposit.pubkey)]
            assert post_deposit.pubkey == post_spec.XMSS_DEPOSIT_PREFIX + validator.pubkey
        else:
            assert post_deposit.pubkey == pre_deposit.pubkey
        for field in ["withdrawal_credentials", "amount", "signature", "slot"]:
            assert getattr(pre_deposit, field) == getattr(post_deposit, field), field

    # The proposers of the upgrade epoch and the next are drawn from the
    # validators that are left
    slots_per_epoch = int(post_spec.SLOTS_PER_EPOCH)
    lookahead = []
    for i in range(int(post_spec.MIN_SEED_LOOKAHEAD) + 1):
        lookahead.extend(
            post_spec.get_beacon_proposer_indices(post_state, post_spec.Epoch(int(epoch) + i))
        )
    assert list(post_state.proposer_lookahead) == lookahead
    for i, proposer_index in enumerate(post_state.proposer_lookahead):
        assert int(proposer_index) in registered
        proposer_epoch = post_spec.Epoch(int(epoch) + i // slots_per_epoch)
        assert post_spec.is_active_validator(post_state.validators[proposer_index], proposer_epoch)

    # So are the PTC of both epochs, while those of the epoch before are kept
    assert len(post_state.ptc_window) == len(pre_state.ptc_window)
    start_slot = int(post_spec.compute_start_slot_at_epoch(epoch))
    for offset, ptc in enumerate(post_state.ptc_window):
        if offset < slots_per_epoch:
            assert ptc == pre_state.ptc_window[offset]
            continue
        slot = post_spec.Slot(start_slot + offset - slots_per_epoch)
        assert ptc == post_spec.compute_ptc(post_state, slot)
        for member_index in ptc:
            assert int(member_index) in registered
            assert post_spec.is_active_validator(
                post_state.validators[member_index], post_spec.compute_epoch_at_slot(slot)
            )

    assert pre_state.fork.current_version == post_state.fork.previous_version
    assert post_state.fork.current_version == post_spec.config.IZAR_FORK_VERSION
    assert post_state.fork.epoch == epoch

    yield "post", post_state

    return post_state
