#pragma once
// Minimal recursive-descent JSON reader, enough for tokenizer.json (~20 MB)
// and config dumps. Objects are keyed maps; numbers keep int64 when integral.

#include "core/common.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace f8::json {

struct Value;
using Object = std::map<std::string, Value>;
using Array = std::vector<Value>;

struct Value {
    enum class Kind : uint8_t { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    Array arr;
    Object obj;

    bool is_null() const { return kind == Kind::Null; }
    const Value* find(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    const Value& at(const std::string& key) const {
        const Value* v = find(key);
        if (!v) throw Error("json: missing key '" + key + "'");
        return *v;
    }
    int64_t as_int(int64_t def = 0) const {
        if (kind == Kind::Int) return i;
        if (kind == Kind::Double) return int64_t(d);
        return def;
    }
    double as_double(double def = 0) const {
        if (kind == Kind::Double) return d;
        if (kind == Kind::Int) return double(i);
        return def;
    }
};

Value parse(const std::string& text);

}  // namespace f8::json
