#pragma once
#include <dlfcn.h>

#include <ATen/ATen.h>

namespace p150a {
    std::string block_format(const at::Tensor& t);  // of a tensor on the card: "bfp8", "bfp4" or nothing
    bool lendable(const at::Tensor& t);             // of a tensor in block floats: all of what is stored, in the shape in which it is stored
    // While this object is alive, extension::run on this thread passes on bfp8 inputs as they are stored, if they are `wanted`.
    struct KeepStored {
        explicit KeepStored(bool wanted);
        ~KeepStored();
        KeepStored(const KeepStored&) = delete;

    private:
        bool before;
    };
}  // namespace p150a
