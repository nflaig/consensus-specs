from eth_consensus_specs.test.helpers.keys import get_vrf_root, xmss_builder_pubkeys, xmss_pubkeys


def get_registration_pq_data(xmss_pubkey, vrf_root):
    """
    The PQ material of a validator registration, the XMSS public key followed
    by the VRF root.
    """
    return xmss_pubkey + vrf_root


def register_xmss_pubkeys(spec, state, indices=None):
    """
    Add a PQ registration of each validator's XMSS public key and VRF root.
    """
    if indices is None:
        indices = range(len(state.validators))
    for index in indices:
        state.validator_pq_registrations.append(
            spec.ValidatorPQRegistration(
                validator_index=index,
                pq_data=get_registration_pq_data(xmss_pubkeys[index], get_vrf_root(index)),
                target_index=index,
            )
        )


def register_builder_xmss_pubkeys(spec, state, indices=None):
    """
    Add a PQ registration of each builder's XMSS public key.
    """
    if indices is None:
        indices = range(len(state.builders))
    for index in indices:
        state.builder_pq_registrations.append(
            spec.BuilderPQRegistration(
                builder_pubkey=state.builders[index].pubkey, pq_data=xmss_builder_pubkeys[index]
            )
        )


def advance_to_next_registration_period(spec, state):
    """
    Move ``state`` to the first slot of the next registration period. That slot
    is the cutoff slot of an upgrade one period later.
    """
    slots_per_period = spec.SLOTS_PER_EPOCH * spec.Uint64(
        spec.config.EPOCHS_PER_PQ_REGISTRATION_PERIOD
    )
    state.slot = state.slot - state.slot % slots_per_period + slots_per_period


def set_finalized_epoch(spec, state, epoch):
    """
    Mark ``epoch`` finalized.
    """
    state.finalized_checkpoint = spec.Checkpoint(
        epoch=epoch, root=spec.get_block_root(state, epoch)
    )
