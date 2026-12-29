// One private immediate context per handle. Calls on the same handle must be serialized.
// g++ -O3 -shared -static -static-libgcc -static-libstdc++ smol_head_d3d11.cpp -o head.dll
//     -ld3d11 -ld3dcompiler -ldxgi -ldxguid
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

namespace {
using Microsoft::WRL::ComPtr;
constexpr UINT width = 576, vocab = 49152, chunk = 4;
constexpr int max_rows = 256;
static_assert(max_rows * width <= chunk * vocab && max_rows <= chunk * width);
static_assert(vocab + width + 1 <= chunk * vocab);
thread_local char error[1024];

const char shader[] = R"HLSL(
ByteAddressBuffer table : register(t0);
ByteAddressBuffer src : register(t1);
RWByteAddressBuffer dst : register(u0);

uint embedding_bits(uint token, uint k) {
    uint bits = table.Load(4 * (k * 24576 + (token >> 1)));
    return (token & 1) ? (bits & 0xffff0000u) : (bits << 16);
}

[numthreads(64, 1, 1)]
void lookup(uint3 id : SV_DispatchThreadID) {
    uint token = src.Load(4 * id.y);
    dst.Store(4 * (id.y * 576 + id.x), embedding_bits(token, id.x));
}

[numthreads(64, 1, 1)]
void project(uint3 id : SV_DispatchThreadID) {
    // Two adjacent vocabulary columns per thread. Never split the reduction over K.
    precise float2 acc = 0.0f;
    [loop] for (uint base = 0; base < 576; base += 8) {
        [unroll] for (uint i = 0; i < 8; ++i) {
            uint k = base + i;
            uint bits = table.Load(4 * (k * 24576 + id.x));
            float2 w = asfloat(uint2(bits << 16, bits & 0xffff0000u));
            float x = asfloat(src.Load(4 * (id.y * 576 + k)));
            acc = mad(x.xx, w, acc);
        }
    }
    dst.Store2(8 * (id.y * 24576 + id.x), asuint(acc));
}

// Monotonic FP32 key, preserving subnormal order and tying -0 with +0.
// Nonfinite scores remain in the output for independent CPU validation.
uint score_key(uint col) {
    uint bits = dst.Load(4 * col);
    uint mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0xffffffffu;
    return (bits >> 31) ? 0x80000000u - mag : 0x80000000u + mag;
}

groupshared uint2 winners[256];

[numthreads(256, 1, 1)]
void next_token(uint lane : SV_GroupIndex) {
    // Columns per lane are visited in increasing order, retaining the first tie.
    uint2 best = uint2(score_key(lane), lane);
    [loop] for (uint col = lane + 256; col < 49152; col += 256) {
        uint key = score_key(col);
        if (key > best.x) best = uint2(key, col);
    }
    winners[lane] = best;
    [unroll] for (uint stride = 128; stride; stride >>= 1) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride) {
            uint2 other = winners[lane + stride];
            if (other.x > best.x || (other.x == best.x && other.y < best.y)) best = other;
            winners[lane] = best;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint token = winners[0].y;
    // Append 576 FP32 values and the chosen id to the untouched 49152 scores.
    for (uint k = lane; k < 576; k += 256)
        dst.Store(4 * (49152 + k), embedding_bits(token, k));
    if (lane == 0) dst.Store(4 * (49152 + 576), token);
}
)HLSL";

bool fail(const char* where, HRESULT hr = E_INVALIDARG) {
    std::snprintf(error, sizeof(error), "%s (0x%08lx)", where, static_cast<unsigned long>(hr));
    return false;
}

#define CHECK(expr) do { HRESULT hr_ = (expr); if (FAILED(hr_)) return fail(#expr, hr_); } while (0)

struct Head {
    char adapter[512]{};
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11ComputeShader> lookup, project, next;
    ComPtr<ID3D11Buffer> input, output, staging;
    HRESULT failure = S_OK;

    bool ready() const {
        if (FAILED(failure)) return fail("D3D11 head disabled, recreate handle", failure);
        return input || fail("Device-only handle");
    }

    // Never return stale staging contents or retry a handle after a map failure.
    bool map(ID3D11Buffer* buffer, D3D11_MAP mode, D3D11_MAPPED_SUBRESOURCE& mapped) {
        HRESULT hr = ctx->Map(buffer, 0, mode, 0, &mapped);
        HRESULT reason = device->GetDeviceRemovedReason();
        if (SUCCEEDED(hr) && SUCCEEDED(reason) && mapped.pData) return true;
        if (SUCCEEDED(hr)) ctx->Unmap(buffer, 0);
        failure = FAILED(reason) ? reason : FAILED(hr) ? hr : E_POINTER;
        return fail(FAILED(reason) ? "D3D11 device removed" : "D3D11 Map failed", failure);
    }

    bool compile(const char* entry, ID3D11ComputeShader** out) {
        ComPtr<ID3DBlob> code, log;
        HRESULT hr = D3DCompile(shader, sizeof(shader) - 1, nullptr, nullptr, nullptr, entry, "cs_5_0",
                                D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                                &code, &log);
        if (FAILED(hr)) return fail(log ? static_cast<const char*>(log->GetBufferPointer()) : entry, hr);
        CHECK(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, out));
        return true;
    }

    bool source(UINT bytes, const void* data, ID3D11Buffer** out, ID3D11ShaderResourceView** srv) {
        D3D11_BUFFER_DESC b{};
        b.ByteWidth = bytes;
        b.Usage = D3D11_USAGE_DEFAULT;
        b.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        CHECK(device->CreateBuffer(&b, nullptr, out));
        if (data) {
            // Reuse a small upload buffer. Mapping it for each new chunk
            // waits for the preceding device copy during setup only.
            constexpr UINT tile = 1u << 20;
            D3D11_BUFFER_DESC staging_desc{};
            staging_desc.ByteWidth = tile;
            staging_desc.Usage = D3D11_USAGE_STAGING;
            staging_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            ComPtr<ID3D11Buffer> upload;
            CHECK(device->CreateBuffer(&staging_desc, nullptr, &upload));
            for (UINT pos = 0; pos < bytes; pos += tile) {
                UINT n = bytes - pos < tile ? bytes - pos : tile;
                D3D11_MAPPED_SUBRESOURCE mapped{};
                if (!map(upload.Get(), D3D11_MAP_WRITE, mapped)) return false;
                std::memcpy(mapped.pData, static_cast<const uint8_t*>(data) + pos, n);
                ctx->Unmap(upload.Get(), 0);
                D3D11_BOX box{0, 0, 0, n, 1, 1};
                ctx->CopySubresourceRegion(*out, 0, pos, 0, 0, upload.Get(), 0, &box);
            }
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC v{};
        v.Format = DXGI_FORMAT_R32_TYPELESS;
        v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
        v.BufferEx.NumElements = bytes / 4;
        v.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
        CHECK(device->CreateShaderResourceView(*out, &v, srv));
        return true;
    }

    bool init(const uint16_t* table) {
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
        if (!compile("lookup", &lookup) || !compile("project", &project) ||
            !compile("next_token", &next)) return false;
        if (!table) return true; // Device-only diagnostic, no data buffers.

        ComPtr<ID3D11Buffer> weights;
        ComPtr<ID3D11ShaderResourceView> w, x;
        if (!source(width * vocab * 2, table, &weights, &w) ||
            !source(chunk * width * 4, nullptr, &input, &x)) return false;
        D3D11_BUFFER_DESC b{};
        b.ByteWidth = chunk * vocab * 4;
        b.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        CHECK(device->CreateBuffer(&b, nullptr, &output));
        D3D11_UNORDERED_ACCESS_VIEW_DESC view{};
        view.Format = DXGI_FORMAT_R32_TYPELESS;
        view.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        view.Buffer.NumElements = b.ByteWidth / 4;
        view.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
        ComPtr<ID3D11UnorderedAccessView> y;
        CHECK(device->CreateUnorderedAccessView(output.Get(), &view, &y));
        b.Usage = D3D11_USAGE_STAGING;
        b.BindFlags = b.MiscFlags = 0;
        b.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        CHECK(device->CreateBuffer(&b, nullptr, &staging));
        // The D3D11 context retains all three views and their underlying buffers.
        ID3D11ShaderResourceView* sources[] = {w.Get(), x.Get()};
        ctx->CSSetShaderResources(0, 2, sources);
        ctx->CSSetUnorderedAccessViews(0, 1, y.GetAddressOf(), nullptr);
        return true;
    }

    bool run(bool linear, const void* src, UINT rows, float* dst,
             int32_t* token = nullptr, float* embedding = nullptr) {
        D3D11_BOX box{0, 0, 0, 4 * rows * (linear ? width : 1), 1, 1};
        ctx->UpdateSubresource(input.Get(), 0, &box, src, 0, 0);
        ctx->CSSetShader(linear ? project.Get() : lookup.Get(), nullptr, 0);
        ctx->Dispatch((linear ? vocab / 2 : width) / 64, rows, 1);
        const UINT bytes = 4 * rows * (linear ? vocab : width);
        box.right = bytes;
        if (token) {
            ctx->CSSetShader(next.Get(), nullptr, 0);
            ctx->Dispatch(1, 1, 1);
            box.right += 4 * (width + 1);
        }
        ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, output.Get(), 0, &box);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (!map(staging.Get(), D3D11_MAP_READ, mapped)) return false;
        std::memcpy(dst, mapped.pData, bytes);
        if (token) {
            const auto* extra = static_cast<const uint8_t*>(mapped.pData) + bytes;
            std::memcpy(embedding, extra, 4 * width);
            std::memcpy(token, extra + 4 * width, sizeof(*token));
        }
        ctx->Unmap(staging.Get(), 0);
        return true;
    }
};
} // namespace

#define API extern "C" __declspec(dllexport)
API const char* aim_error() { return error; }
API const char* aim_adapter(void* h) { return h ? static_cast<Head*>(h)->adapter : ""; }
API void aim_destroy(void* h) { delete static_cast<Head*>(h); }

static Head* create_head(const uint16_t* table) {
    error[0] = 0;
    auto* head = new (std::nothrow) Head;
    if (!head) { fail("Head allocation", E_OUTOFMEMORY); return nullptr; }
    if (!head->init(table)) { delete head; return nullptr; }
    return head;
}

API void* aim_device_only() { return create_head(nullptr); }

API void* aim_create(const uint16_t* table) {
    if (!table) { fail("Missing high16 table"); return nullptr; }
    return create_head(table);
}

API int aim_lookup(void* h, const int32_t* ids, int rows, float* out) {
    error[0] = 0;
    if (!h || !ids || !out || rows < 1 || rows > max_rows) { fail("Invalid lookup arguments"); return 1; }
    if (!static_cast<Head*>(h)->ready()) return 1;
    for (int i = 0; i < rows; ++i)
        if (static_cast<UINT>(ids[i]) >= vocab) { fail("Invalid token ID"); return 1; }
    return static_cast<Head*>(h)->run(false, ids, rows, out) ? 0 : 1;
}

API int aim_project(void* h, const float* x, int rows, float* out) {
    error[0] = 0;
    if (!h || !x || !out || rows < 1 || rows > max_rows) { fail("Invalid project arguments"); return 1; }
    if (!static_cast<Head*>(h)->ready()) return 1;
    for (UINT i = 0; i < static_cast<UINT>(rows); i += chunk) {
        UINT n = static_cast<UINT>(rows) - i;
        if (!static_cast<Head*>(h)->run(true, x + width * i, n < chunk ? n : chunk, out + vocab * i))
            return 1;
    }
    return 0;
}

API int aim_project_next(void* h, const float* x, float* scores, int32_t* token, float* embedding) {
    error[0] = 0;
    if (!h || !x || !scores || !token || !embedding) { fail("Invalid project_next arguments"); return 1; }
    auto* head = static_cast<Head*>(h);
    return head->ready() && head->run(true, x, 1, scores, token, embedding) ? 0 : 1;
}
