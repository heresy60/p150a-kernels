#pragma once
#include <dlfcn.h>

#include <ATen/ATen.h>

namespace p150a {
    bool block_float(const at::Tensor& t);
    // While this object is alive, extension::run on this thread does not unpack block float inputs.
    struct KeepStored {
        explicit KeepStored(at::TensorList inputs);
        ~KeepStored();
    };
}  // namespace p150a
