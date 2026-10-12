import torch
import torch.distributed as dist


def _send_recv(send, recv, rank, world_size):
    """One ring hop: rank sends to rank+1 and receives from rank-1.

    isend and irecv are posted together. Posting only one of them deadlocks,
    because the peer is waiting for the matching op.
    """
    ops = [
        dist.P2POp(dist.isend, send.contiguous(), (rank + 1) % world_size),
        dist.P2POp(dist.irecv, recv, (rank - 1) % world_size),
    ]
    for request in dist.batch_isend_irecv(ops):
        request.wait()


def ring_reduce_scatter(tensor):
    """Ring reduce-scatter, SUM. Returns this rank's reduced chunk.

    The input is split into ``world_size`` equal chunks. For ``world_size - 1``
    steps each rank forwards the chunk that should accumulate one hop further
    and adds the chunk that arrives into the slot it belongs to. After the
    last step ``chunks[rank]`` holds the sum of that chunk across all ranks.
    The input tensor is not modified.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    chunks = [chunk.clone() for chunk in tensor.chunk(world_size)]

    recv = torch.empty_like(chunks[0])
    for step in range(world_size - 1):
        send_index = (rank - step - 1) % world_size
        recv_index = (rank - step - 2) % world_size
        _send_recv(chunks[send_index], recv, rank, world_size)
        chunks[recv_index] += recv
    return chunks[rank]


def ring_all_gather(shard):
    """Ring all-gather. Returns the concatenation of every rank's shard.

    Rank ``r`` starts holding its own shard in slot ``r`` and then forwards
    the shard it currently owns one hop clockwise. After ``world_size - 1``
    steps every rank has every shard, in rank order. The input is not modified.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    chunks = [torch.empty_like(shard) for _ in range(world_size)]
    chunks[rank].copy_(shard)

    for step in range(world_size - 1):
        send_index = (rank - step) % world_size
        recv_index = (rank - step - 1) % world_size
        _send_recv(chunks[send_index], chunks[recv_index], rank, world_size)
    return torch.cat(chunks)


def ring_all_reduce(tensor):
    """Ring all-reduce, SUM, as reduce-scatter followed by all-gather.

    Each rank ends up with the full reduced tensor. The input is not modified.
    """
    return ring_all_gather(ring_reduce_scatter(tensor))
