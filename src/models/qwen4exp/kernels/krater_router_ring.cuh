// Krater with experts out of VRAM: the fused router's last block, after the picks.  dm_group's plan of the entries on the
// card, the ring for the host's entries and its doorbell (dec_moe_kernels.cuh, dm_route_kernel, mode 0, one card).
// Included by native_router.cu, inside its namespace.
template <int NT, int KT>
__device__ __forceinline__ void kr_ring_plan(const ResidentPlanArgs& p, const RouterRing& q, const float* x, const int32_t* s_ids,
                                             int t) {
    constexpr int n = NT * KT, N = 2048;   // n <= 64 of the block's 256 threads; thread n sums the totals
    __shared__ int32_t s_kind[64], s_first[64], s_cnt[64], s_at[64];
    int32_t e = -1, slot = -1;
    if (t < n) {
        e = s_ids[t];
        slot = e >= 0 && e < p.n_expert ? p.res[e] : -1;
        s_kind[t] = slot >= 0 ? 0 : -1;
    }
    __syncthreads();
    int first = t, rank = 0, cnt = 0, ncpu = 0;
    const bool mine = t < n && slot >= 0;
    for (int j = 0; j < n; ++j) {
        ncpu += s_kind[j] < 0;
        if (mine && s_ids[j] == e) {
            first = min(first, j);
            rank += j < t;
            ++cnt;
        }
    }
    const bool head = mine && first == t;
    if (t < n) {
        s_first[t] = head;
        s_cnt[t] = head ? cnt : 0;
    }
    __syncthreads();
    int gi = 0, at = 0;
    for (int j = 0; j < n; ++j)
        if (j < t) gi += s_first[j], at += s_cnt[j];
    DmPlan* const d = q.plan;
    if (head) {
        s_at[t] = at;
        d->start[gi] = at;
        d->ptr[gi] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
    }
    __syncthreads();
    if (mine) {
        const int to = s_at[first] + rank;
        d->dst[to] = t;
        d->tok[to] = t / KT;
    }
    if (t < n) {
        d->kind[t] = s_kind[t];
        q.ring_m->ids[t] = e;
        q.ring_m->kind[t] = s_kind[t];
    }
    if (t == n) {
        d->start[gi] = at;
        d->counts[0] = gi; d->counts[1] = at; d->counts[2] = 0; d->counts[3] = ncpu;
        DmRing* const r = q.ring_m;
        r->n_tok = NT; r->layer = q.layer; r->n_vram = at; r->n_peer = 0; r->n_cpu = ncpu;
    }
    if (ncpu > 0)
        for (int i = t; i < NT * N / 4; i += 256) reinterpret_cast<float4*>(q.x_m)[i] = reinterpret_cast<const float4*>(x)[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        *(volatile uint32_t*) q.peer_seq_m = q.ring | (uint32_t) NT << 16;
        *(volatile uint32_t*) q.host_seq_m = q.ring;
        __threadfence_system();
    }
}
