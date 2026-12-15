#pragma once
#include <cstdio>
// Minimal ONNX Runtime C-API wrapper: load a session, feed named tensors,
// read named outputs.  Only float32 / int64 tensors are needed here.
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

namespace paradee {

struct OrtInput {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> f;
    std::vector<int64_t> i;
};

struct OrtOutput {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> f;
    std::vector<int64_t> i;
    int type = 0;
    size_t size() const { return f.size() ? f.size() : i.size(); }
};

class OrtEngine {
public:
    OrtEngine() = default;
    ~OrtEngine() { unload(); }
    OrtEngine(const OrtEngine&) = delete;
    OrtEngine& operator=(const OrtEngine&) = delete;

    static const OrtApi* api() {
        static const OrtApi* a = OrtGetApiBase()->GetApi(ORT_API_VERSION);
        return a;
    }

    bool load(const std::string& path, int threads = 4) {
        const OrtApi* a = api();
        if (!a) return false;
        if (!env_ && a->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "paradee", &env_) != nullptr) return false;
        OrtSessionOptions* so = nullptr;
        if (a->CreateSessionOptions(&so) != nullptr) return false;
        a->SetIntraOpNumThreads(so, threads);
        a->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL);
        OrtStatus* st = a->CreateSession(env_, path.c_str(), so, &sess_);
        a->ReleaseSessionOptions(so);
        if (st != nullptr) {
            std::fprintf(stderr, "ORT CreateSession failed: %s\n", a->GetErrorMessage(st));
            a->ReleaseStatus(st);
            sess_ = nullptr;
            return false;
        }
        a->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_);
        size_t n = 0;
        a->SessionGetInputCount(sess_, &n);
        OrtAllocator* alloc = nullptr;
        a->GetAllocatorWithDefaultOptions(&alloc);
        for (size_t k = 0; k < n; ++k) {
            char* s = nullptr;
            a->SessionGetInputName(sess_, k, alloc, &s);
            in_names_.push_back(s ? s : "");
            if (s) a->AllocatorFree(alloc, s);
        }
        n = 0;
        a->SessionGetOutputCount(sess_, &n);
        for (size_t k = 0; k < n; ++k) {
            char* s = nullptr;
            a->SessionGetOutputName(sess_, k, alloc, &s);
            out_names_.push_back(s ? s : "");
            if (s) a->AllocatorFree(alloc, s);
        }
        return true;
    }

    bool loaded() const { return sess_ != nullptr; }
    const std::vector<std::string>& inputs() const { return in_names_; }
    const std::vector<std::string>& outputs() const { return out_names_; }

    bool run(const std::vector<OrtInput>& inputs, std::vector<OrtOutput>& outputs) {
        const OrtApi* a = api();
        std::vector<const char*> names;
        std::vector<OrtValue*> vals;
        for (const auto& in : inputs) {
            OrtValue* v = nullptr;
            const void* data = in.i.empty() ? static_cast<const void*>(in.f.data())
                                            : static_cast<const void*>(in.i.data());
            size_t bytes = in.i.empty() ? in.f.size() * sizeof(float)
                                        : in.i.size() * sizeof(int64_t);
            auto type = in.i.empty() ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                                     : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
            OrtStatus* st = a->CreateTensorWithDataAsOrtValue(
                mem_, const_cast<void*>(data), bytes, in.shape.data(),
                in.shape.size(), type, &v);
            if (st != nullptr) {
                std::fprintf(stderr, "ORT input %s: %s\n", in.name.c_str(), a->GetErrorMessage(st));
                a->ReleaseStatus(st);
                for (auto* p : vals) a->ReleaseValue(p);
                return false;
            }
            names.push_back(in.name.c_str());
            vals.push_back(v);
        }
        size_t nout = out_names_.size();
        std::vector<OrtValue*> ov(nout, nullptr);
        std::vector<const char*> onames;
        for (auto& s : out_names_) onames.push_back(s.c_str());
        OrtStatus* st = a->Run(sess_, nullptr, names.data(), vals.data(), vals.size(),
                               onames.data(), nout, ov.data());
        for (auto* p : vals) a->ReleaseValue(p);
        if (st != nullptr) {
            std::fprintf(stderr, "ORT Run: %s\n", a->GetErrorMessage(st));
            a->ReleaseStatus(st);
            return false;
        }
        outputs.clear();
        for (size_t k = 0; k < nout; ++k) {
            OrtOutput o;
            o.name = out_names_[k];
            OrtTensorTypeAndShapeInfo* info = nullptr;
            a->GetTensorTypeAndShape(ov[k], &info);
            size_t cnt = 0;
            a->GetTensorShapeElementCount(info, &cnt);
            size_t rank = 0;
            a->GetDimensionsCount(info, &rank);
            o.shape.resize(rank);
            a->GetDimensions(info, o.shape.data(), rank);
            ONNXTensorElementDataType t;
            a->GetTensorElementType(info, &t);
            o.type = static_cast<int>(t);
            void* p = nullptr;
            a->GetTensorMutableData(ov[k], &p);
            if (t == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
                o.i.assign(static_cast<int64_t*>(p), static_cast<int64_t*>(p) + cnt);
            } else {
                o.f.assign(static_cast<float*>(p), static_cast<float*>(p) + cnt);
            }
            a->ReleaseTensorTypeAndShapeInfo(info);
            a->ReleaseValue(ov[k]);
            outputs.push_back(std::move(o));
        }
        return true;
    }

    void unload() {
        const OrtApi* a = api();
        if (!a) return;
        if (mem_) { a->ReleaseMemoryInfo(mem_); mem_ = nullptr; }
        if (sess_) { a->ReleaseSession(sess_); sess_ = nullptr; }
        if (env_) { a->ReleaseEnv(env_); env_ = nullptr; }
    }

    static const OrtOutput* find(const std::vector<OrtOutput>& v, const std::string& name) {
        for (auto& o : v) if (o.name == name) return &o;
        return nullptr;
    }

private:
    OrtEnv* env_ = nullptr;
    OrtSession* sess_ = nullptr;
    OrtMemoryInfo* mem_ = nullptr;
    std::vector<std::string> in_names_, out_names_;
};

}  // namespace paradee
