from hashlib import shake_256

from eth_consensus_specs.test.context import (
    spec_test,
    with_phases,
    with_state,
)
from eth_consensus_specs.test.helpers.constants import HEZE, IZAR
from eth_consensus_specs.test.helpers.izar.fork import (
    get_builder_pq_data,
    get_deposit_pubkey,
    get_validator_pq_data,
    upgrade_registered_state,
)
from eth_consensus_specs.test.helpers.keys import builder_pubkeys, pubkeys


def get_credentials(spec, address=b"\x42" * 20):
    return spec.COMPOUNDING_WITHDRAWAL_PREFIX + b"\x00" * 11 + address


def get_xmss_deposit_request(spec, index, amount, credentials=None):
    """
    A deposit request for the keys of ``get_validator_pq_data(index)``: the
    XMSS public key after the prefix, and the VRF root at the start of the
    signature field.
    """
    pq_data = get_validator_pq_data(index)
    return spec.DepositRequest(
        pubkey=get_deposit_pubkey(pq_data[:40]),
        withdrawal_credentials=get_credentials(spec) if credentials is None else credentials,
        amount=amount,
        signature=pq_data[40:] + b"\x00" * 56,
        index=0,
    )


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_deposit_request_with_xmss_key_creates_validator(spec, phases, state):
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    new_index = len(state.validators)
    request = get_xmss_deposit_request(post_spec, new_index, post_spec.MIN_ACTIVATION_BALANCE)

    post_spec.process_deposit_request(state, request)

    assert len(state.validators) == new_index
    deposit = state.pending_deposits[len(state.pending_deposits) - 1]
    assert deposit.pubkey == request.pubkey
    assert deposit.slot == state.slot
    assert post_spec.is_pending_validator(
        state.pending_deposits, get_validator_pq_data(new_index)[:40]
    )

    post_spec.apply_pending_deposit(state, deposit)

    validator = state.validators[new_index]
    assert validator.pubkey == get_validator_pq_data(new_index)[:40]
    assert validator.vrf_root == get_validator_pq_data(new_index)[40:]
    assert validator.withdrawal_credentials == request.withdrawal_credentials
    assert validator.effective_balance == post_spec.MIN_ACTIVATION_BALANCE
    assert validator.exit_epoch == post_spec.FAR_FUTURE_EPOCH
    assert state.balances[new_index] == post_spec.MIN_ACTIVATION_BALANCE


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_deposit_request_with_bls_key_is_ignored(spec, phases, state):
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    pre_state = state.copy()
    request = post_spec.DepositRequest(
        pubkey=pubkeys[len(state.validators)],
        withdrawal_credentials=get_credentials(post_spec),
        amount=post_spec.MIN_ACTIVATION_BALANCE,
        signature=b"\x00" * 96,
        index=0,
    )

    post_spec.process_deposit_request(state, request)

    assert state == pre_state


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_deposit_with_xmss_key_tops_up_validator(spec, phases, state):
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    count = len(state.validators)
    pre_balance = state.balances[5]
    amount = post_spec.Gwei(10**9)
    request = get_xmss_deposit_request(post_spec, 5, amount)

    post_spec.process_deposit_request(state, request)
    post_spec.apply_pending_deposit(state, state.pending_deposits[len(state.pending_deposits) - 1])

    assert len(state.validators) == count
    assert state.balances[5] == pre_balance + amount


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_pending_deposits_with_xmss_key_are_processed(spec, phases, state):
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    new_index = len(state.validators)
    request = get_xmss_deposit_request(post_spec, new_index, post_spec.MIN_ACTIVATION_BALANCE)
    state.pending_deposits.append(
        post_spec.PendingDeposit(
            pubkey=request.pubkey,
            withdrawal_credentials=request.withdrawal_credentials,
            amount=request.amount,
            signature=request.signature,
            slot=post_spec.GENESIS_SLOT,
        )
    )

    post_spec.process_pending_deposits(state)

    assert len(state.pending_deposits) == 0
    assert len(state.validators) == new_index + 1
    assert state.validators[new_index].pubkey == get_validator_pq_data(new_index)[:40]


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_pending_deposit_with_bls_key_creates_exited_validator(spec, phases, state):
    """
    A deposit for a new validator that was pending at the upgrade creates a
    validator that is exited at once, so that the sweep refunds it.
    """
    post_spec = phases[IZAR]
    new_pubkey = pubkeys[len(state.validators)]
    credentials = get_credentials(spec)
    state.pending_deposits.append(
        spec.PendingDeposit(
            pubkey=new_pubkey,
            withdrawal_credentials=credentials,
            amount=spec.MIN_ACTIVATION_BALANCE,
            signature=spec.BLSSignature(),
            slot=state.slot,
        )
    )
    state = upgrade_registered_state(spec, post_spec, state)
    new_index = len(state.validators)
    assert [deposit.pubkey for deposit in state.pending_deposits] == [new_pubkey]

    post_spec.apply_pending_deposit(state, state.pending_deposits[0])

    epoch = post_spec.get_current_epoch(state)
    validator = state.validators[new_index]
    assert validator.pubkey == shake_256(new_pubkey + credentials + b"\x02").digest(40)
    assert validator.vrf_root == shake_256(new_pubkey + b"\x01").digest(40)
    assert validator.exit_epoch == epoch
    assert validator.withdrawable_epoch == (
        epoch + post_spec.config.MIN_VALIDATOR_WITHDRAWABILITY_DELAY
    )
    assert state.balances[new_index] == post_spec.MIN_ACTIVATION_BALANCE


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_pending_deposits_with_bls_key_are_bound_to_credentials(spec, phases, state):
    """
    Two pending deposits that name the same BLS public key with different
    withdrawal credentials create two validators, so the first cannot take
    what the second deposits.
    """
    post_spec = phases[IZAR]
    new_pubkey = pubkeys[len(state.validators)]
    first_credentials = get_credentials(spec, b"\x11" * 20)
    second_credentials = get_credentials(spec, b"\x22" * 20)
    for credentials in (first_credentials, second_credentials):
        state.pending_deposits.append(
            spec.PendingDeposit(
                pubkey=new_pubkey,
                withdrawal_credentials=credentials,
                amount=spec.MIN_ACTIVATION_BALANCE,
                signature=spec.BLSSignature(),
                slot=state.slot,
            )
        )
    state = upgrade_registered_state(spec, post_spec, state)
    new_index = len(state.validators)

    for deposit in list(state.pending_deposits):
        post_spec.apply_pending_deposit(state, deposit)

    assert len(state.validators) == new_index + 2
    assert state.validators[new_index].withdrawal_credentials == first_credentials
    assert state.validators[new_index + 1].withdrawal_credentials == second_credentials
    assert state.balances[new_index] == post_spec.MIN_ACTIVATION_BALANCE
    assert state.balances[new_index + 1] == post_spec.MIN_ACTIVATION_BALANCE


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_pending_deposit_for_validator_follows_its_new_key(spec, phases, state):
    """
    A top-up that was pending at the upgrade reaches its validator, which is
    now known by its XMSS public key.
    """
    post_spec = phases[IZAR]
    amount = spec.Gwei(10**9)
    state.pending_deposits.append(
        spec.PendingDeposit(
            pubkey=state.validators[5].pubkey,
            withdrawal_credentials=state.validators[5].withdrawal_credentials,
            amount=amount,
            signature=spec.BLSSignature(),
            slot=state.slot,
        )
    )
    state = upgrade_registered_state(spec, post_spec, state)
    count = len(state.validators)
    pre_balance = state.balances[5]

    post_spec.apply_pending_deposit(state, state.pending_deposits[0])

    assert len(state.validators) == count
    assert state.balances[5] == pre_balance + amount


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_excess_balance_is_queued_under_the_xmss_key(spec, phases, state):
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    excess = post_spec.Gwei(10**9)
    state.balances[5] = post_spec.MIN_ACTIVATION_BALANCE + excess

    post_spec.queue_excess_active_balance(state, 5)

    deposit = state.pending_deposits[len(state.pending_deposits) - 1]
    assert deposit.pubkey == get_deposit_pubkey(state.validators[5].pubkey)
    assert deposit.amount == excess
    assert state.balances[5] == post_spec.MIN_ACTIVATION_BALANCE

    post_spec.apply_pending_deposit(state, deposit)

    assert state.balances[5] == post_spec.MIN_ACTIVATION_BALANCE + excess


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_builder_deposit_request_with_xmss_key_creates_builder(spec, phases, state):
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    new_index = len(state.builders)
    address = b"\x24" * 20
    request = post_spec.BuilderDepositRequest(
        pubkey=get_deposit_pubkey(get_builder_pq_data(new_index)),
        withdrawal_credentials=post_spec.BUILDER_WITHDRAWAL_PREFIX + b"\x00" * 11 + address,
        amount=post_spec.MIN_DEPOSIT_AMOUNT,
        signature=b"\x00" * 96,
    )

    post_spec.process_builder_deposit_request(state, request)

    builder = state.builders[new_index]
    assert builder.pubkey == get_builder_pq_data(new_index)
    assert builder.execution_address == address
    assert builder.balance == post_spec.MIN_DEPOSIT_AMOUNT
    assert builder.withdrawable_epoch == post_spec.FAR_FUTURE_EPOCH

    post_spec.process_builder_deposit_request(state, request)

    assert len(state.builders) == new_index + 1
    assert state.builders[new_index].balance == 2 * post_spec.MIN_DEPOSIT_AMOUNT


@with_phases(phases=[HEZE], other_phases=[IZAR])
@spec_test
@with_state
def test_builder_deposit_request_with_bls_key_creates_exited_builder(spec, phases, state):
    post_spec = phases[IZAR]
    state = upgrade_registered_state(spec, post_spec, state)
    new_index = len(state.builders)
    new_pubkey = builder_pubkeys[new_index]
    request = post_spec.BuilderDepositRequest(
        pubkey=new_pubkey,
        withdrawal_credentials=post_spec.BUILDER_WITHDRAWAL_PREFIX + b"\x00" * 11 + b"\x24" * 20,
        amount=post_spec.MIN_DEPOSIT_AMOUNT,
        signature=b"\x00" * 96,
    )

    post_spec.process_builder_deposit_request(state, request)

    builder = state.builders[new_index]
    assert builder.pubkey == post_spec.compute_legacy_xmss_pubkey(new_pubkey)
    assert builder.balance == post_spec.MIN_DEPOSIT_AMOUNT
    assert builder.withdrawable_epoch == (
        post_spec.get_current_epoch(state) + post_spec.config.MIN_BUILDER_WITHDRAWABILITY_DELAY
    )
