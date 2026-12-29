// Standalone SmolLM2 MLP probe. Serialize calls on each handle.
// g++ -O3 -shared -static -static-libgcc -static-libstdc++ smol_mlp_d3d11.cpp -o mlp.dll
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
constexpr UINT width = 576, hidden = 1536, result_bytes = 4 * (5 * hidden + width);
struct Input { float x[width]; UINT mode; };
static_assert(sizeof(Input) == 4 * (width + 1));
thread_local char error[1024];

const char shader[] = R"HLSL(
ByteAddressBuffer gate_w : register(t0);
ByteAddressBuffer up_w : register(t1);
ByteAddressBuffer down_w : register(t2);
ByteAddressBuffer src : register(t3);
RWByteAddressBuffer dst : register(u0);

float2 unpack_bf16(uint bits) {
    return asfloat(uint2(bits << 16, bits & 0xffff0000u));
}

float2 sigmoid(float2 g, uint mode) {
    if (mode == 0) return 1.0f / (1.0f + exp(-g));
    if (mode == 1) {
        precise float2 z = exp(-abs(g));
        precise float2 numerator = (g < 0.0f) ? z : float2(1.0f, 1.0f);
        return numerator / (1.0f + z);
    }
    return 0.5f + 0.5f * tanh(0.5f * g);
}

// Two adjacent output columns per thread. Keep each dot product in K order.
[numthreads(64, 1, 1)]
void expand_mlp(uint3 id : SV_DispatchThreadID) {
    precise float2 g = 0.0f, u = 0.0f;
    [loop] for (uint base = 0; base < 576; base += 8) {
        [unroll] for (uint i = 0; i < 8; ++i) {
            uint k = base + i;
            uint p = 4 * (k * 768 + id.x);
            float x = asfloat(src.Load(4 * k));
            g = mad(x.xx, unpack_bf16(gate_w.Load(p)), g);
            u = mad(x.xx, unpack_bf16(up_w.Load(p)), u);
        }
    }
    precise float2 s = sigmoid(g, src.Load(4 * 576));
    precise float2 silu = g * s;
    precise float2 product = silu * u;
    uint pos = 8 * id.x;
    dst.Store2(pos, asuint(g));
    dst.Store2(pos + 4 * 1536, asuint(u));
    dst.Store2(pos + 4 * 1536 * 2, asuint(s));
    dst.Store2(pos + 4 * 1536 * 3, asuint(silu));
    dst.Store2(pos + 4 * 1536 * 4, asuint(product));
}

[numthreads(32, 1, 1)]
void down_mlp(uint3 id : SV_DispatchThreadID) {
    precise float2 acc = 0.0f;
    [loop] for (uint base = 0; base < 1536; base += 8) {
        [unroll] for (uint i = 0; i < 8; ++i) {
            uint k = base + i;
            float x = asfloat(dst.Load(4 * (4 * 1536 + k)));
            uint bits = down_w.Load(4 * (k * 288 + id.x));
            acc = mad(x.xx, unpack_bf16(bits), acc);
        }
    }
    dst.Store2(4 * 1536 * 5 + 8 * id.x, asuint(acc));
}
)HLSL";

bool fail(const char* where, HRESULT hr = E_INVALIDARG) {
    std::snprintf(error, sizeof(error), "%s (0x%08lx)", where, static_cast<unsigned long>(hr));
    return false;
}

#define CHECK(expr) do { HRESULT hr_ = (expr); if (FAILED(hr_)) return fail(#expr, hr_); } while (0)

struct Mlp {
    char adapter[512]{};
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11ComputeShader> expand, down;
    ComPtr<ID3D11Buffer> input, output, staging;
    HRESULT failure = S_OK;

    bool compile(const char* entry, ID3D11ComputeShader** out) {
        ComPtr<ID3DBlob> code, log;
        HRESULT hr = D3DCompile(shader, sizeof(shader)-1, nullptr, nullptr, nullptr, entry, "cs_5_0",
                                D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                                &code, &log);
        if (FAILED(hr)) return fail(log ? static_cast<const char*>(log->GetBufferPointer()) : entry, hr);
        CHECK(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, out));
        return true;
    }

    bool source(UINT slot, const void* weights) {
        D3D11_BUFFER_DESC b{};
        b.ByteWidth = weights ? 2 * width * hidden : sizeof(Input);
        b.Usage = weights ? D3D11_USAGE_IMMUTABLE : D3D11_USAGE_DEFAULT;
        b.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        D3D11_SUBRESOURCE_DATA init{weights, 0, 0};
        ComPtr<ID3D11Buffer> buffer;
        CHECK(device->CreateBuffer(&b, weights ? &init : nullptr, &buffer));
        D3D11_SHADER_RESOURCE_VIEW_DESC v{};
        v.Format = DXGI_FORMAT_R32_TYPELESS;
        v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
        v.BufferEx.NumElements = b.ByteWidth / 4;
        v.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
        ComPtr<ID3D11ShaderResourceView> view;
        CHECK(device->CreateShaderResourceView(buffer.Get(), &v, &view));
        ctx->CSSetShaderResources(slot, 1, view.GetAddressOf());
        if (!weights) input = buffer;
        return true;
    }

    bool init(const void* gate, const void* up, const void* down_weights) {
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
        if (!compile("expand_mlp", &expand) || !compile("down_mlp", &down) ||
            !source(0, gate) || !source(1, up) || !source(2, down_weights) || !source(3, nullptr))
            return false;
        D3D11_BUFFER_DESC b{};
        b.ByteWidth = result_bytes;
        b.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        b.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        CHECK(device->CreateBuffer(&b, nullptr, &output));
        D3D11_UNORDERED_ACCESS_VIEW_DESC view{};
        view.Format = DXGI_FORMAT_R32_TYPELESS;
        view.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        view.Buffer.NumElements = result_bytes / 4;
        view.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
        ComPtr<ID3D11UnorderedAccessView> y;
        CHECK(device->CreateUnorderedAccessView(output.Get(), &view, &y));
        ctx->CSSetUnorderedAccessViews(0, 1, y.GetAddressOf(), nullptr);
        b.Usage = D3D11_USAGE_STAGING;
        b.BindFlags = b.MiscFlags = 0;
        b.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        CHECK(device->CreateBuffer(&b, nullptr, &staging));
        return true;
    }

    bool run(const float* x, float* result, UINT mode, bool down_only = false) {
        if (FAILED(failure)) return fail("D3D11 MLP disabled, recreate handle", failure);
        constexpr UINT down_offset = 4 * 5 * hidden;
        if (down_only) {
            // Replace exactly the preceding shader's product in the same UAV.
            D3D11_BOX product{4 * 4 * hidden, 0, 0, down_offset, 1, 1};
            ctx->UpdateSubresource(output.Get(), 0, &product, x, 0, 0);
        } else {
            Input data;
            std::memcpy(data.x, x, sizeof(data.x));
            data.mode = mode;
            ctx->UpdateSubresource(input.Get(), 0, nullptr, &data, 0, 0);
            ctx->CSSetShader(expand.Get(), nullptr, 0);
            ctx->Dispatch(hidden / 2 / 64, 1, 1);
        }
        ctx->CSSetShader(down.Get(), nullptr, 0);
        ctx->Dispatch(width / 2 / 32, 1, 1);
        D3D11_BOX box{down_only ? down_offset : 0u, 0, 0, result_bytes, 1, 1};
        ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, output.Get(), 0, &box);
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
        return true;
    }
};
} // namespace

#define API extern "C" __declspec(dllexport)
API const char* aim_error() { return error; }
API const char* aim_adapter(void* h) { return h ? static_cast<Mlp*>(h)->adapter : ""; }
API void aim_destroy(void* h) { delete static_cast<Mlp*>(h); }

// Row-major BF16 gate/up [576,1536], down [1536,576].
API void* aim_create(const void* gate, const void* up, const void* down) {
    error[0] = 0;
    if (!gate || !up || !down) { fail("Missing MLP matrix"); return nullptr; }
    auto* mlp = new (std::nothrow) Mlp;
    if (!mlp) { fail("MLP allocation", E_OUTOFMEMORY); return nullptr; }
    if (!mlp->init(gate, up, down)) { delete mlp; return nullptr; }
    return mlp;
}

// Output: gate, up, sigmoid, SiLU, product (1536 each), then down (576).
API int aim_run_mode(void* h, const float* x, float* result, int mode) {
    error[0] = 0;
    if (!h || !x || !result || mode < 0 || mode > 2) { fail("Invalid MLP arguments"); return 1; }
    return static_cast<Mlp*>(h)->run(x, result, static_cast<UINT>(mode)) ? 0 : 1;
}

API int aim_run(void* h, const float* x, float* result) {
    return aim_run_mode(h, x, result, 0);
}

API int aim_down(void* h, const float* product, float* down) {
    error[0] = 0;
    if (!h || !product || !down) { fail("Invalid down arguments"); return 1; }
    return static_cast<Mlp*>(h)->run(product, down, 0, true) ? 0 : 1;
}
