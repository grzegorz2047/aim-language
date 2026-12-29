// Standalone SmolLM2 layer 0. Serialize calls on each D3D11 immediate context.
// g++ -O3 -shared -static -static-libgcc -static-libstdc++ smol_layer_d3d11.cpp -o layer.dll
//     -ld3d11 -ld3dcompiler -ldxgi -ldxguid
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstring>
#include <new>

namespace {
using Microsoft::WRL::ComPtr;
constexpr UINT width = 576, stages = 14016, max_positions = 8192;
constexpr UINT sizes[] = {2*576*576, 2*576*192, 2*576*192, 2*576*576,
                          2*576*1536, 2*576*1536, 2*1536*576,
                          4*576, 4*576, 4*576, 4*8192*32, 4*8192*32};
struct Modes { UINT first, post, next, rope, gqa; };
struct Input { float x[width]; UINT position, capacity; Modes modes; };
static_assert(sizeof(Input) == (width + 7) * 4);
thread_local char error[1024];

const char shader[] = R"HLSL(
ByteAddressBuffer wq : register(t0);
ByteAddressBuffer wk : register(t1);
ByteAddressBuffer wv : register(t2);
ByteAddressBuffer wo : register(t3);
ByteAddressBuffer gate_w : register(t4);
ByteAddressBuffer up_w : register(t5);
ByteAddressBuffer down_w : register(t6);
ByteAddressBuffer first_scale : register(t7);
ByteAddressBuffer post_scale : register(t8);
ByteAddressBuffer next_scale : register(t9);
ByteAddressBuffer cos_cache : register(t10);
ByteAddressBuffer sin_cache : register(t11);
ByteAddressBuffer src : register(t12);
RWByteAddressBuffer dst : register(u0);

// Offsets count FP32 words. Two [3, capacity, 64] KV tensors follow the stages.
// Nine rows of attention scratch follow KV and are never copied to the host.
static const uint NORM=0, Q=576, K=1152, V=1344, QR=1536, KR=2112, ATT=2304;
static const uint O=2880, RES=3456, POST=4032, GATE=4608, UP=6144;
static const uint SIG=7680, SILU=9216, PROD=10752, DOWN=12288, NEXT=12864;
static const uint HIDDEN=13440, CACHE=14016;
float read_f(uint p) { return asfloat(dst.Load(p * 4)); }
void put_f(uint p, float x) { dst.Store(p * 4, asuint(x)); }
uint position() { return src.Load(4 * 576); }
uint capacity() { return src.Load(4 * 577); }

float norm_input(uint stage, uint i) {
    precise float x = asfloat(src.Load(4 * i));
    if (stage == 1) x = x + read_f(O + i);
    if (stage == 2) x = read_f(RES + i) + read_f(DOWN + i);
    return x;
}

// Controls for comparing reduction trees and rounding in the reference runtime.
// Low 3 bits select 256..4 or 1 lanes. 8 separate products, 16 contiguous
// chunks, 32 adjacent pairs, 64 division, 128 fused epsilon, 256 reciprocal
// of sqrt, 512 multiply scale by the inverse first. Default is zero.
groupshared float partial[256];
void normalize_row(uint stage, uint lane) {
    uint mode = src.Load(4 * (578 + stage));
    uint lanes = ((mode & 7) == 7) ? 1 : (256 >> (mode & 7));
    uint block_size = (576 + lanes - 1) / lanes;
    uint begin = (mode & 16) ? lane * block_size : lane;
    uint end = (mode & 16) ? min(576u, begin + block_size) : 576;
    uint stride = (mode & 16) ? 1 : lanes;
    precise float acc = 0.0f;
    if (lane < lanes) {
        [loop] for (uint j = begin; j < end; j += stride) {
            precise float x = norm_input(stage, j);
            if (mode & 8) acc = acc + x * x;
            else acc = mad(x, x, acc);
        }
    }
    partial[lane] = acc;
    [unroll] for (uint shift = 0; shift < 8; ++shift) {
        GroupMemoryBarrierWithGroupSync();
        uint count = lanes >> (shift + 1);
        if (lane < count) {
            uint step_size = (mode & 32) ? (1u << shift) : count;
            uint index = (mode & 32) ? lane * step_size * 2 : lane;
            precise float tmp = partial[index] + partial[index + step_size];
            partial[index] = tmp;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    precise float sum = partial[0];
    precise float eps = 1.0e-5f;
    precise float ms = sum * (1.0f / 576.0f) + eps;
    if (mode & 64) ms = sum / 576.0f + eps;
    if (mode & 128) ms = mad(sum, 1.0f / 576.0f, eps);
    precise float inv = (mode & 256) ? 1.0f / sqrt(ms) : rsqrt(ms);
    [loop] for (uint i = lane; i < 576; i += 256) {
        precise float v = norm_input(stage, i);
        float scale = asfloat(first_scale.Load(4 * i));
        if (stage == 1) {
            scale = asfloat(post_scale.Load(4 * i));
            put_f(RES + i, v);
        }
        if (stage == 2) {
            scale = asfloat(next_scale.Load(4 * i));
            put_f(HIDDEN + i, v);
        }
        precise float y = (mode & 512) ? v * (inv * scale) : (v * inv) * scale;
        put_f((stage == 0 ? NORM : stage == 1 ? POST : NEXT) + i, y);
    }
}
[numthreads(256,1,1)] void first_norm(uint lane : SV_GroupIndex) { normalize_row(0, lane); }
[numthreads(256,1,1)] void post_norm(uint lane : SV_GroupIndex) { normalize_row(1, lane); }
[numthreads(256,1,1)] void next_norm(uint lane : SV_GroupIndex) { normalize_row(2, lane); }

float2 unpack_bf16(uint bits) {
    return asfloat(uint2(bits << 16, bits & 0xffff0000u));
}

// One thread handles two adjacent outputs. Never change K traversal order.
float2 project(ByteAddressBuffer weights, uint start, uint rows, uint pairs, uint col) {
    precise float2 acc = 0.0f;
    [loop] for (uint base = 0; base < rows; base += 8) {
        [unroll] for (uint i = 0; i < 8; ++i) {
            uint k = base + i;
            float x = read_f(start + k);
            uint bits = weights.Load(4 * (k * pairs + col));
            acc = mad(x.xx, unpack_bf16(bits), acc);
        }
    }
    return acc;
}
[numthreads(32,1,1)]
void qkv(uint3 id : SV_DispatchThreadID) {
    uint col = id.x;
    float2 y;
    if (col < 288) y = project(wq, NORM, 576, 288, col);
    else if (col < 384) y = project(wk, NORM, 576, 96, col - 288);
    else y = project(wv, NORM, 576, 96, col - 384);
    dst.Store2(4 * (Q + 2 * col), asuint(y));
}

[numthreads(32,1,1)]
void rotate_kv(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    bool is_key = group.x >= 9;
    uint head = is_key ? group.x - 9 : group.x;
    uint i = head * 64 + lane;
    uint t = position();
    uint off = 4 * (32 * t + lane);
    float c = asfloat(cos_cache.Load(off)), s = asfloat(sin_cache.Load(off));
    uint p = (is_key ? K : Q) + i;
    float2 x = float2(read_f(p), read_f(p + 32));
    float2 z = float2(-x.y, x.x);
    uint mode = src.Load(4 * 581);
    precise float2 r = x * c + z * s;
    if (mode == 1) r = mad(x, c.xx, z * s);
    if (mode == 2) r = mad(z, s.xx, x * c);
    uint result = (is_key ? KR : QR) + i;
    put_f(result, r.x);
    put_f(result + 32, r.y);
    if (is_key) {
        uint key_index = CACHE + 64 * (head * capacity() + t) + lane;
        uint value_index = key_index + capacity() * 192;
        put_f(key_index, r.x);
        put_f(key_index + 32, r.y);
        put_f(value_index, read_f(V + i));
        put_f(value_index + 32, read_f(V + i + 32));
    }
}

// Optional Q.K reductions. One group owns a single (head, position) score.
// 1 separate products in order. 2..7 strided FMA with 2..64 lanes then
// halve the active range. 8..13 contiguous FMA with 2..64 lanes then add
// adjacent pairs. 14..15 dot4 with a serial sum or adjacent-pair tree.
// Mode 0 stays inside attend, avoiding this dispatch for the original path.
[numthreads(64,1,1)]
void split_scores(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint head = group.x, t = group.y;
    uint cap = capacity();
    uint q = QR + 64 * head;
    uint key = CACHE + 64 * (cap * (head / 3) + t);
    uint which = (src.Load(4 * 582) >> 2) & 15;
    bool adjacent = which >= 8;
    uint lanes = 1;
    if (which >= 2 && which <= 13)
        lanes = 1u << (which - (adjacent ? 7u : 1u));
    if (which == 15) lanes = 16;
    precise float acc = 0.0f;
    if (lane < lanes) {
        if (which >= 14) {
            [loop] for (uint j = lane; j < 16; j += lanes) {
                float4 a = asfloat(dst.Load4(4 * q + 16 * j));
                float4 b = asfloat(dst.Load4(4 * key + 16 * j));
                acc = acc + dot(a, b);
            }
        } else {
            uint n = 64 / lanes;
            [loop] for (uint i = 0; i < n; ++i) {
                uint k = adjacent ? lane * n + i : lane + i * lanes;
                float a = read_f(q + k), b = read_f(key + k);
                if (which == 1) acc = acc + a * b;
                else acc = mad(a, b, acc);
            }
        }
    }
    partial[lane] = acc;
    // Every thread reaches every barrier. Distinct pairs never share a lane
    // within a round, even when reducing a single scalar or 16 dot products.
    [unroll] for (uint r = 0; r < 6; ++r) {
        GroupMemoryBarrierWithGroupSync();
        uint pairs = lanes >> (r + 1);
        if (lane < pairs) {
            uint jump = adjacent ? (1u << r) : pairs;
            uint index = adjacent ? lane * 2 * jump : lane;
            precise float combined = partial[index] + partial[index + jump];
            partial[index] = combined;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) put_f(CACHE + (384 + head) * cap + t, partial[0] * 0.125f);
}

// One group per query head, sharing three KV heads. Only [0, position] is live.
// Flags: 1 serial denominator, 2 direct division, 4..32 Q.K method (above),
// 64 normalize after accumulating weighted V, 128 move exp2 scaling before
// the max subtraction. Keep the two scaled arguments independently rounded.
[numthreads(64,1,1)]
void attend(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint head = group.x;
    uint cap = capacity(), count = position() + 1;
    uint key = CACHE + 64 * cap * (head / 3);
    uint value = key + 192 * cap;
    uint score = CACHE + (384 + head) * cap;
    uint mode = src.Load(4 * 582);
    float highest = asfloat(0xff7fffffu);
    [loop] for (uint t = lane; t < count; t += 64) {
        precise float scaled;
        if (mode & 60) {
            scaled = read_f(score + t);
        } else {
            precise float dot_sum = 0.0f;
            [unroll] for (uint k = 0; k < 64; ++k)
                dot_sum = mad(read_f(QR + 64 * head + k), read_f(key + 64 * t + k), dot_sum);
            scaled = dot_sum * 0.125f;
            put_f(score + t, scaled);
        }
        highest = max(highest, scaled);
    }
    partial[lane] = highest;
    [unroll] for (uint jump = 32; jump; jump >>= 1) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < jump) partial[lane] = max(partial[lane], partial[lane + jump]);
    }
    AllMemoryBarrierWithGroupSync();
    float maximum = partial[0];
    precise float denominator = 0.0f;
    [loop] for (uint j = lane; j < count; j += 64) {
        float s = read_f(score + j);
        precise float w = exp(s - maximum);
        if (mode & 128) {
            precise float scaled_s = s * 1.4426950408889634f;
            precise float scaled_max = maximum * 1.4426950408889634f;
            w = exp2(scaled_s - scaled_max);
        }
        denominator = denominator + w;
        put_f(score + j, w);
    }
    AllMemoryBarrierWithGroupSync();
    partial[lane] = denominator;
    [unroll] for (uint stride = 32; stride; stride >>= 1) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride) {
            precise float pair = partial[lane] + partial[lane + stride];
            partial[lane] = pair;
        }
    }
    if ((mode & 1) && lane == 0) {
        precise float total = 0.0f;
        [loop] for (uint p = 0; p < count; ++p) total = total + read_f(score + p);
        partial[0] = total;
    }
    GroupMemoryBarrierWithGroupSync();
    precise float sum = partial[0];
    precise float inverse = 1.0f / sum;
    precise float out_value = 0.0f;
    [loop] for (uint pos = 0; pos < count; ++pos) {
        float e = read_f(score + pos);
        precise float prob = (mode & 64) ? e : ((mode & 2) ? e / sum : e * inverse);
        out_value = mad(prob, read_f(value + 64 * pos + lane), out_value);
    }
    if (mode & 64) out_value = (mode & 2) ? out_value / sum : out_value * inverse;
    put_f(ATT + 64 * head + lane, out_value);
}

[numthreads(32,1,1)]
void attention_output(uint3 id : SV_DispatchThreadID) {
    dst.Store2(4 * O + 8 * id.x, asuint(project(wo, ATT, 576, 288, id.x)));
}
[numthreads(64,1,1)]
void expand_mlp(uint3 id : SV_DispatchThreadID) {
    precise float2 g = 0.0f, u = 0.0f;
    [loop] for (uint base = 0; base < 576; base += 8) {
        [unroll] for (uint i = 0; i < 8; ++i) {
            uint k = base + i;
            float x = read_f(POST + k);
            uint p = 4 * (k * 768 + id.x);
            g = mad(x.xx, unpack_bf16(gate_w.Load(p)), g);
            u = mad(x.xx, unpack_bf16(up_w.Load(p)), u);
        }
    }
    precise float2 s = 1.0f / (1.0f + exp(-g));
    precise float2 silu = g * s;
    precise float2 product = silu * u;
    uint pos = 8 * id.x;
    dst.Store2(4 * GATE + pos, asuint(g));
    dst.Store2(4 * UP + pos, asuint(u));
    dst.Store2(4 * SIG + pos, asuint(s));
    dst.Store2(4 * SILU + pos, asuint(silu));
    dst.Store2(4 * PROD + pos, asuint(product));
}
[numthreads(32,1,1)]
void down_mlp(uint3 id : SV_DispatchThreadID) {
    dst.Store2(4 * DOWN + 8 * id.x, asuint(project(down_w, PROD, 1536, 288, id.x)));
}
)HLSL";

bool fail(const char* where, HRESULT hr = E_INVALIDARG) {
    std::snprintf(error, sizeof(error), "%s (0x%08lx)", where, static_cast<unsigned long>(hr));
    return false;
}
#define CHECK(expr) do { HRESULT hr_ = (expr); if (FAILED(hr_)) return fail(#expr, hr_); } while (0)

struct Layer {
    char adapter[512]{};
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11ComputeShader> steps[10];
    ComPtr<ID3D11Buffer> input, state, staging;
    ComPtr<ID3D11UnorderedAccessView> view;
    UINT capacity = 0, length = 0;
    Modes modes{};
    HRESULT failure = S_OK;
    bool initialized = false;

    bool compile() {
        const char* names[] = {"first_norm", "qkv", "rotate_kv", "attend", "attention_output",
                               "post_norm", "expand_mlp", "down_mlp", "next_norm", "split_scores"};
        for (UINT i = 0; i < 10; ++i) {
            ComPtr<ID3DBlob> code, log;
            HRESULT hr = D3DCompile(shader, sizeof(shader)-1, nullptr, nullptr, nullptr,
                                    names[i], "cs_5_0", D3DCOMPILE_ENABLE_STRICTNESS |
                                    D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &log);
            if (FAILED(hr)) return fail(log ? static_cast<const char*>(log->GetBufferPointer()) : names[i], hr);
            CHECK(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr,
                                               steps[i].GetAddressOf()));
        }
        return true;
    }

    bool source(UINT slot, const void* weights, UINT bytes) {
        D3D11_BUFFER_DESC b{};
        b.ByteWidth = bytes;
        b.Usage = weights ? D3D11_USAGE_IMMUTABLE : D3D11_USAGE_DEFAULT;
        b.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        D3D11_SUBRESOURCE_DATA init{weights, 0, 0};
        ComPtr<ID3D11Buffer> buffer;
        CHECK(device->CreateBuffer(&b, weights ? &init : nullptr, &buffer));
        D3D11_SHADER_RESOURCE_VIEW_DESC v{};
        v.Format = DXGI_FORMAT_R32_TYPELESS;
        v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
        v.BufferEx.NumElements = bytes / 4;
        v.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
        ComPtr<ID3D11ShaderResourceView> resource;
        CHECK(device->CreateShaderResourceView(buffer.Get(), &v, &resource));
        ctx->CSSetShaderResources(slot, 1, resource.GetAddressOf());
        if (!weights) input = buffer;
        return true;
    }

    bool init(const void* const* weights, UINT cap) {
        capacity = cap;
        ComPtr<IDXGIFactory1> factory;
        ComPtr<IDXGIAdapter1> gpu;
        CHECK(CreateDXGIFactory1(IID_IDXGIFactory1, reinterpret_cast<void**>(factory.GetAddressOf())));
        CHECK(factory->EnumAdapters1(0, &gpu));
        DXGI_ADAPTER_DESC1 desc{};
        CHECK(gpu->GetDesc1(&desc));
        if (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE | DXGI_ADAPTER_FLAG_REMOTE))
            return fail("DXGI adapter 0 is not local hardware");
        if (!WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, adapter, sizeof(adapter), nullptr, nullptr))
            return fail("Adapter description", HRESULT_FROM_WIN32(GetLastError()));
        const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
        CHECK(D3D11CreateDevice(gpu.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &level, 1,
                                D3D11_SDK_VERSION, &device, nullptr, &ctx));
        if (!compile()) return false;
        for (UINT i = 0; i < 12; ++i)
            if (!source(i, weights[i], sizes[i])) return false;
        if (!source(12, nullptr, sizeof(Input))) return false;
        D3D11_BUFFER_DESC b{};
        b.ByteWidth = 4 * (stages + (384 + 9) * cap);
        b.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        CHECK(device->CreateBuffer(&b, nullptr, &state));
        D3D11_UNORDERED_ACCESS_VIEW_DESC v{};
        v.Format = DXGI_FORMAT_R32_TYPELESS;
        v.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        v.Buffer.NumElements = b.ByteWidth / 4;
        v.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
        CHECK(device->CreateUnorderedAccessView(state.Get(), &v, &view));
        ctx->CSSetUnorderedAccessViews(0, 1, view.GetAddressOf(), nullptr);
        b.ByteWidth = 4 * (stages + 384 * cap);
        b.Usage = D3D11_USAGE_STAGING;
        b.BindFlags = b.MiscFlags = 0;
        b.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        CHECK(device->CreateBuffer(&b, nullptr, &staging));
        return true;
    }

    bool reset(const float* key, const float* value, UINT past) {
        if (FAILED(failure)) return fail("Layer disabled, recreate handle", failure);
        if (key) {
            const UINT bytes = 4 * 192 * capacity;
            D3D11_BOX box{4 * stages, 0, 0, 4 * stages + bytes, 1, 1};
            ctx->UpdateSubresource(state.Get(), 0, &box, key, 0, 0);
            box.left += bytes;
            box.right += bytes;
            ctx->UpdateSubresource(state.Get(), 0, &box, value, 0, 0);
        } else {
            const UINT zero[4]{};
            ctx->ClearUnorderedAccessViewUint(view.Get(), zero);
        }
        length = past;
        initialized = true;
        return true;
    }

    bool run(const float* x, UINT pos, float* result, bool diagnostic) {
        if (FAILED(failure)) return fail("Layer disabled, recreate handle", failure);
        if (!initialized || pos >= capacity || (pos != length && pos + 1 != length))
            return fail("Reset KV, then append or replace only the last position");
        Input data;
        std::memcpy(data.x, x, sizeof(data.x));
        data.position = pos;
        data.capacity = capacity;
        data.modes = modes;
        ctx->UpdateSubresource(input.Get(), 0, nullptr, &data, 0, 0);
        constexpr UINT groups[] = {1, 15, 12, 9, 9, 1, 12, 9, 1};
        for (UINT i = 0; i < 9; ++i) {
            if (i == 3 && (modes.gqa & 60)) {
                // The command order makes current K,V available to all groups.
                // Run the reduction before attend reads the completed scores.
                ctx->CSSetShader(steps[9].Get(), nullptr, 0);
                ctx->Dispatch(9, pos + 1, 1);
            }
            ctx->CSSetShader(steps[i].Get(), nullptr, 0);
            ctx->Dispatch(groups[i], 1, 1);
        }
        // Never synchronize between operators. Read the residual, or full diagnostics, once.
        D3D11_BOX box{diagnostic ? 0u : 4 * (stages - width), 0, 0,
                      4 * (diagnostic ? stages + 384 * capacity : stages), 1, 1};
        ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, state.Get(), 0, &box);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        HRESULT hr = ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
        HRESULT reason = device->GetDeviceRemovedReason();
        if (FAILED(reason) || FAILED(hr) || !mapped.pData) {
            if (SUCCEEDED(hr)) ctx->Unmap(staging.Get(), 0);
            failure = FAILED(reason) ? reason : FAILED(hr) ? hr : E_POINTER;
            return fail(FAILED(reason) ? "D3D11 device removed" : "D3D11 Map failed", failure);
        }
        std::memcpy(result, mapped.pData, box.right - box.left);
        ctx->Unmap(staging.Get(), 0);
        length = pos + 1;
        return true;
    }
};
} // namespace

#define API extern "C" __declspec(dllexport)
API const char* aim_error() { return error; }
API const char* aim_adapter(void* h) { return h ? static_cast<Layer*>(h)->adapter : ""; }
API void aim_destroy(void* h) { delete static_cast<Layer*>(h); }

// Twelve contiguous arrays in graph order, see sizes[] and t0..t11 above.
API void* aim_create(const void* const* weights, int capacity) {
    error[0] = 0;
    if (!weights || capacity < 1 || static_cast<UINT>(capacity) > max_positions) {
        fail("Missing layer data or unsupported KV capacity");
        return nullptr;
    }
    for (UINT i = 0; i < 12; ++i)
        if (!weights[i]) { fail("Missing layer weight"); return nullptr; }
    auto* p = new (std::nothrow) Layer;
    if (!p) { fail("Layer allocation", E_OUTOFMEMORY); return nullptr; }
    if (!p->init(weights, capacity)) { delete p; return nullptr; }
    return p;
}

API int aim_modes(void* h, int first, int post, int next, int rope, int gqa) {
    error[0] = 0;
    if (!h || first < 0 || first > 1023 || post < 0 || post > 1023 || next < 0 || next > 1023 ||
        rope < 0 || rope > 2 || gqa < 0 || gqa > 255) {
        fail("Invalid layer mode");
        return 1;
    }
    static_cast<Layer*>(h)->modes = {static_cast<UINT>(first), static_cast<UINT>(post),
                                     static_cast<UINT>(next), static_cast<UINT>(rope),
                                     static_cast<UINT>(gqa)};
    return 0;
}

// K and V are host FP32 [3,capacity,64]. Both may be null for an empty prefix.
API int aim_reset(void* h, const float* key, const float* value, int length) {
    error[0] = 0;
    if (!h || length < 0 || static_cast<UINT>(length) > static_cast<Layer*>(h)->capacity ||
        (!key != !value) || (length && !key)) {
        fail("Invalid layer KV state");
        return 1;
    }
    return static_cast<Layer*>(h)->reset(key, value, length) ? 0 : 1;
}

// Input FP32 [576]. Output FP32 [576] or [14016 + 384 * capacity] with K,V last.
API int aim_run(void* h, const float* x, int pos, float* result, int diagnostic) {
    error[0] = 0;
    if (!h || !x || !result || pos < 0 || (diagnostic != 0 && diagnostic != 1)) {
        fail("Invalid layer arguments");
        return 1;
    }
    return static_cast<Layer*>(h)->run(x, pos, result, diagnostic != 0) ? 0 : 1;
}
