// src/core/output_edit_file.cpp - reads an output edit's file (output_edit_file.hpp).
#include "basalt/core/output_edit_file.hpp"

#include "basalt/core/model_file.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

namespace basalt::core {

std::string output_edit_path() {
    const char* p = std::getenv("BASALT_KRATER_EDIT");
    return p ? p : "";
}

bool read_output_edit(const std::string& path, const std::string& arch, int width, OutputEditFile& out, std::string& err) {
    out = {};
    const auto bad = [&](const std::string& why) { return err = "output edit " + path + ": " + why, false; };
    std::ifstream in(path, std::ios::binary);
    if (!in) return bad("cannot be opened");
    const std::vector<char> f((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    uint64_t n = 0;
    if (f.size() < 8) return bad("too short");
    std::memcpy(&n, f.data(), 8);
    if (n > f.size() - 8) return bad("no safetensors header");
    Json j;
    std::string why;
    if (!parse_json(f.data() + 8, (size_t) n, j, why) || !j.is_object()) return bad("a header that does not parse: " + why);
    const Json* meta = j.get("__metadata__");
    const Json* a = meta ? meta->get("arch") : nullptr;
    const Json* form = meta ? meta->get("format") : nullptr;
    if (!form || form->s != "basalt output edit v1" || !a) return bad("not an output edit (tools/convert/output_edit.py writes them)");
    out.arch = a->s;
    if (out.arch != arch) return bad("made for " + out.arch + ", this model is " + arch);
    const char* data = f.data() + 8 + n;
    const uint64_t have = f.size() - 8 - n;
    const auto tensor = [&](const std::string& name, uint64_t floats, std::vector<float>& to) {
        const Json* t = j.get(name);
        const Json* d = t ? t->get("dtype") : nullptr;
        const Json* o = t ? t->get("data_offsets") : nullptr;
        if (!d || d->s != "F32" || !o || o->items.size() != 2) return false;
        const uint64_t b = o->items[0].u64(), e = o->items[1].u64();
        if (b > e || e > have || e - b != floats * 4) return false;
        const size_t at = to.size();
        to.resize(at + (size_t) floats);
        std::memcpy(to.data() + at, data + b, (size_t) floats * 4);
        return true;
    };
    for (const auto& [name, t] : j.members) {
        if (name == "__metadata__" || name.size() < 3 || name.compare(name.size() - 2, 2, ".b") != 0) continue;
        const Json* sh = t.get("shape");
        if (!sh || sh->items.size() != 2 || (int64_t) sh->items[1].u64() != width) return bad(name + " is not [rank][" + std::to_string(width) + "]");
        const uint64_t rank = sh->items[0].u64();
        if (rank < 1 || rank > 8) return bad(name + ": 1 to 8 directions a site");
        OutputEditFile::Site s;
        s.rank = (int) rank;
        const std::string site = name.substr(0, name.size() - 2);
        if (!tensor(name, rank * (uint64_t) width, s.v) || !tensor(site + ".s", rank, s.v)) return bad(site + " is malformed");
        for (const float x : s.v)
            if (!std::isfinite(x)) return bad(site + " holds a number that is not finite");
        out.sites.emplace(site, std::move(s));
    }
    if (out.sites.empty()) return bad("no sites");
    return true;
}

}  // namespace basalt::core
