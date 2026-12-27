// include/basalt/core/output_edit_file.hpp - the file of an output edit (basalt/kernels/output_edit.hpp), written by
// tools/convert/output_edit.py: a safetensors file with, per site, `<site>.b` F32 [rank][n_embd] and `<site>.s` F32 [rank].
// Sites are named as the pack names its blocks: `blk.<n>.attn` (what the block's mixer writes), `blk.<n>.ffn` (what its MLP
// and its experts write) and `embd` (the token embedding).
//
// Or a tensor swap: whole tensors to load in place of the pack's own, for a model whose changed tensors are few and whole on
// the card (DeepSeek-V4.1). Also a safetensors file, format "basalt tensor swap v1", each entry named as the pack names the
// tensor: dtype U8, the blocks as a GGUF holds them, with `type` (ggml type id) and `dims` (GGUF order) beside the usual keys.
//
// BASALT_KRATER_EDIT=FILE applies one to the model being loaded. A model that knows no edits does not start with it set.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::core {

struct OutputEditFile {
    struct Site {
        int rank = 0;
        std::vector<float> v;   ///< b [rank][width], then s [rank]
    };
    std::string arch;
    std::map<std::string, Site> sites;
};

/// BASALT_KRATER_EDIT, or empty.
std::string output_edit_path();
/// Reads `path` for a model `arch` of `width`. False with `err` when it is not such a file or belongs to another model.
bool read_output_edit(const std::string& path, const std::string& arch, int width, OutputEditFile& out, std::string& err);

struct TensorSwapFile {
    struct Entry {
        int type = 0;
        std::vector<uint64_t> shape;
        uint64_t offset = 0, bytes = 0;   ///< in the file
    };
    std::map<std::string, Entry> tensors;
};

/// Reads the table of the tensor swap `path` for a model `arch`. False with `err` as read_output_edit.
bool read_tensor_swap(const std::string& path, const std::string& arch, TensorSwapFile& out, std::string& err);

}  // namespace basalt::core
