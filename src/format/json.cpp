#include "format/json.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace f8::json {

namespace {

struct Parser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    }
    char peek() {
        skip_ws();
        if (p >= end) throw Error("json: unexpected end");
        return *p;
    }
    void expect(char c) {
        if (peek() != c) throw Error(std::string("json: expected '") + c + "'");
        p++;
    }
    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) { p++; return true; }
        return false;
    }

    void utf8_append(std::string& out, uint32_t cp) {
        if (cp < 0x80) out.push_back(char(cp));
        else if (cp < 0x800) {
            out.push_back(char(0xC0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(char(0xE0 | (cp >> 12)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(char(0xF0 | (cp >> 18)));
            out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        F8_CHECK(p + 4 <= end, "json: truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else throw Error("json: bad hex in \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            F8_CHECK(p < end, "json: unterminated string");
            char c = *p++;
            if (c == '"') break;
            if (c != '\\') { out.push_back(c); continue; }
            F8_CHECK(p < end, "json: truncated escape");
            char e = *p++;
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else {
                                utf8_append(out, 0xFFFDu);
                                cp = (lo >= 0xD800 && lo <= 0xDFFF) ? 0xFFFDu : lo;
                            }
                        } else {
                            cp = 0xFFFDu;  // unpaired high surrogate -> U+FFFD
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFDu;      // unpaired low surrogate -> U+FFFD
                    }
                    utf8_append(out, cp);
                    break;
                }
                default: throw Error("json: bad escape");
            }
        }
        return out;
    }

    static constexpr int kMaxDepth = 128;

    Value parse_value(int depth = 0) {
        F8_CHECK(depth < kMaxDepth, "json: nesting depth limit exceeded");
        Value v;
        switch (peek()) {
            case 'n':
                F8_CHECK(p + 4 <= end && std::memcmp(p, "null", 4) == 0, "json: bad literal");
                p += 4;
                v.kind = Value::Kind::Null;
                return v;
            case 't':
                F8_CHECK(p + 4 <= end && std::memcmp(p, "true", 4) == 0, "json: bad literal");
                p += 4;
                v.kind = Value::Kind::Bool;
                v.b = true;
                return v;
            case 'f':
                F8_CHECK(p + 5 <= end && std::memcmp(p, "false", 5) == 0, "json: bad literal");
                p += 5;
                v.kind = Value::Kind::Bool;
                v.b = false;
                return v;
            case '"': v.kind = Value::Kind::String; v.s = parse_string(); return v;
            case '[': {
                p++;
                v.kind = Value::Kind::Array;
                if (consume(']')) return v;
                while (true) {
                    v.arr.push_back(parse_value(depth + 1));
                    if (consume(',')) continue;
                    expect(']');
                    break;
                }
                return v;
            }
            case '{': {
                p++;
                v.kind = Value::Kind::Object;
                if (consume('}')) return v;
                while (true) {
                    skip_ws();
                    std::string key = parse_string();
                    expect(':');
                    v.obj[std::move(key)] = parse_value(depth + 1);
                    if (consume(',')) continue;
                    expect('}');
                    break;
                }
                return v;
            }
            default: {  // RFC 8259 number
                const char* start = p;
                if (p < end && *p == '-') p++;
                F8_CHECK(p < end && *p >= '0' && *p <= '9', "json: bad number");
                if (*p == '0') {
                    p++;
                    F8_CHECK(p >= end || !(*p >= '0' && *p <= '9'), "json: leading zero in number");
                } else {
                    while (p < end && *p >= '0' && *p <= '9') p++;
                }
                bool is_double = false;
                if (p < end && *p == '.') {
                    is_double = true;
                    p++;
                    F8_CHECK(p < end && *p >= '0' && *p <= '9', "json: bad fraction");
                    while (p < end && *p >= '0' && *p <= '9') p++;
                }
                if (p < end && (*p == 'e' || *p == 'E')) {
                    is_double = true;
                    p++;
                    if (p < end && (*p == '+' || *p == '-')) p++;
                    F8_CHECK(p < end && *p >= '0' && *p <= '9', "json: bad exponent");
                    while (p < end && *p >= '0' && *p <= '9') p++;
                }
                std::string num(start, size_t(p - start));
                char* endp = nullptr;
                errno = 0;
                if (is_double) {
                    v.kind = Value::Kind::Double;
                    v.d = std::strtod(num.c_str(), &endp);
                    F8_CHECK(endp == num.c_str() + num.size() && std::isfinite(v.d),
                             "json: bad or out-of-range float");
                } else {
                    v.kind = Value::Kind::Int;
                    v.i = std::strtoll(num.c_str(), &endp, 10);
                    if (errno == ERANGE) {
                        errno = 0;
                        v.kind = Value::Kind::Double;
                        v.d = std::strtod(num.c_str(), &endp);
                        F8_CHECK(endp == num.c_str() + num.size() && std::isfinite(v.d),
                                 "json: integer out of range");
                    } else {
                        F8_CHECK(endp == num.c_str() + num.size(), "json: bad number");
                    }
                }
                return v;
            }
        }
    }
};

}  // namespace

Value parse(const std::string& text) {
    Parser pr{text.data(), text.data() + text.size()};
    Value v = pr.parse_value();
    pr.skip_ws();
    F8_CHECK(pr.p == pr.end, "json: trailing characters");
    return v;
}

}  // namespace f8::json
