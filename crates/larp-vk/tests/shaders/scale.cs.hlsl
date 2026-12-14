// dst[i] = src[i] * 2 + k, and table[i] = i + k: a root constant (the user data), a root SRV,
// a root UAV and a UAV in a descriptor table, bound as the larp-vk contract places them.
[[vk::binding(0, 0)]] cbuffer User : register(b0) {
    uint k;
};
[[vk::binding(256, 1)]] ByteAddressBuffer src : register(t0);
[[vk::binding(512, 1)]] RWByteAddressBuffer dst : register(u0);
[[vk::binding(513, 1)]] RWByteAddressBuffer table : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst.Store(id.x * 4, src.Load(id.x * 4) * 2 + k);
    table.Store(id.x * 4, id.x + k);
}
