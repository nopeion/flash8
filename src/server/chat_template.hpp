#pragma once
// Built-in Qwen4 chat template renderer + <think> / <tool_call> parser
// compatible with OpenAI-compatible coding agents and harnesses.

#include "format/json.hpp"
#include "format/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace f8 {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ParsedReply {
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

struct EncodedChatPrompt {
    std::vector<int32_t> base_ids;            // up to & incl. final generation <|im_start|>
    std::vector<int32_t> tail_ids;            // assistant\n<think> or assistant\n<think></think>
    std::vector<int32_t> sys_ids;             // Block 0 (effort + tools) + all leading system/developer msgs
    std::vector<int32_t> learned_target_ids;  // static prefix before volatile time marker in first non-sys msg
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

inline std::string json_stringify(const json::Value& v) {
    switch (v.kind) {
        case json::Value::Kind::Null: return "null";
        case json::Value::Kind::Bool: return v.b ? "true" : "false";
        case json::Value::Kind::Int: {
            char buf[64];
            snprintf(buf, sizeof(buf), "%lld", (long long)v.i);
            return buf;
        }
        case json::Value::Kind::Double: {
            if (!std::isfinite(v.d)) return "null";
            char buf[64];
            snprintf(buf, sizeof(buf), "%.15g", v.d);
            return buf;
        }
        case json::Value::Kind::String: return "\"" + json_escape(v.s) + "\"";
        case json::Value::Kind::Array: {
            std::string r = "[";
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) r += ",";
                r += json_stringify(v.arr[i]);
            }
            return r + "]";
        }
        case json::Value::Kind::Object: {
            std::string r = "{";
            bool first = true;
            for (const auto& [k, val] : v.obj) {
                if (!first) r += ",";
                first = false;
                r += "\"" + json_escape(k) + "\":" + json_stringify(val);
            }
            return r + "}";
        }
    }
    return "null";
}

inline std::string trim_ascii_ws(std::string s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) b++;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) e--;
    if (b == 0 && e == s.size()) return s;
    return s.substr(b, e - b);
}

inline std::string extract_msg_text(const json::Value* v) {
    if (!v || v->kind == json::Value::Kind::Null) return {};
    if (v->kind == json::Value::Kind::String) return v->s;
    if (v->kind == json::Value::Kind::Array) {
        std::string out;
        for (const auto& part : v->arr) {
            if (part.kind == json::Value::Kind::String) {
                out += part.s;
            } else if (const auto* txt = part.find("text"); txt && txt->kind == json::Value::Kind::String) {
                out += txt->s;
            } else if (part.kind != json::Value::Kind::Null) {
                out += json_stringify(part);
            }
        }
        return out;
    }
    return json_stringify(*v);
}

struct ParamSchemaTypes {
    bool known = false;
    bool allow_string = false;
    bool allow_integer = false;
    bool allow_number = false;
    bool allow_boolean = false;
    bool allow_array = false;
    bool allow_object = false;
    bool allow_null = false;
    bool allow_non_string() const {
        return allow_integer || allow_number || allow_boolean || allow_array || allow_object;
    }
};

inline ParamSchemaTypes lookup_param_schema_types(const json::Value* tools,
                                                  const std::string& fn_name,
                                                  const std::string& param_name) {
    ParamSchemaTypes res;
    if (!tools || tools->kind != json::Value::Kind::Array) return res;
    auto apply_type = [&](const std::string& ts) {
        res.known = true;
        if (ts == "string") res.allow_string = true;
        else if (ts == "integer") res.allow_integer = true;
        else if (ts == "number") res.allow_number = true;
        else if (ts == "boolean") res.allow_boolean = true;
        else if (ts == "array") res.allow_array = true;
        else if (ts == "object") res.allow_object = true;
        else if (ts == "null") res.allow_null = true;
    };
    for (const auto& t : tools->arr) {
        if (t.kind != json::Value::Kind::Object) continue;
        const json::Value* fn = t.find("function");
        if (!fn || fn->kind != json::Value::Kind::Object) fn = &t;
        const auto* nm = fn->find("name");
        if (!nm || nm->kind != json::Value::Kind::String || nm->s != fn_name) continue;
        const auto* params = fn->find("parameters");
        if (!params || params->kind != json::Value::Kind::Object) return res;
        const auto* props = params->find("properties");
        if (!props || props->kind != json::Value::Kind::Object) return res;
        const auto* pschema = props->find(param_name);
        if (!pschema || pschema->kind != json::Value::Kind::Object) return res;
        const auto* tv = pschema->find("type");
        if (!tv) return res;
        if (tv->kind == json::Value::Kind::String) {
            apply_type(tv->s);
        } else if (tv->kind == json::Value::Kind::Array) {
            for (const auto& elem : tv->arr) {
                if (elem.kind == json::Value::Kind::String) apply_type(elem.s);
            }
        }
        return res;
    }
    return res;
}

inline size_t find_ascii_ci(const std::string& hay, const char* needle, size_t start_pos) {
    const size_t nlen = std::strlen(needle);
    if (nlen == 0 || start_pos + nlen > hay.size()) return std::string::npos;
    for (size_t i = start_pos; i + nlen <= hay.size(); i++) {
        size_t j = 0;
        for (; j < nlen; j++) {
            unsigned char ca = static_cast<unsigned char>(hay[i + j]);
            unsigned char cb = static_cast<unsigned char>(needle[j]);
            if (ca >= 'A' && ca <= 'Z') ca = char(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = char(cb - 'A' + 'a');
            if (ca != cb) break;
        }
        if (j == nlen) return i;
    }
    return std::string::npos;
}

inline std::string normalize_tool_json(const json::Value& t) {
    if (t.kind == json::Value::Kind::Object) {
        const auto* ty = t.find("type");
        const auto* fn = t.find("function");
        if (ty && ty->kind == json::Value::Kind::String && fn) {
            return json_stringify(t);
        }
        if (fn) {
            return "{\"type\":\"function\",\"function\":" + json_stringify(*fn) + "}";
        }
        return "{\"type\":\"function\",\"function\":" + json_stringify(t) + "}";
    }
    return json_stringify(t);
}

inline std::string format_tool_call_body(const json::Value& tc) {
    const auto* fn = tc.find("function");
    if (!fn) return {};
    const auto* nm = fn->find("name");
    const std::string fname = (nm && nm->kind == json::Value::Kind::String) ? nm->s : "";
    std::string out;
    out += "\n<function=";
    out += fname;
    out += ">\n";
    auto append_params = [&](const json::Value& obj) {
        for (const auto& [pk, pv] : obj.obj) {
            out += "<parameter=";
            out += pk;
            out += ">\n";
            out += (pv.kind == json::Value::Kind::String ? pv.s : json_stringify(pv));
            out += "\n</parameter>\n";
        }
    };
    if (const auto* av = fn->find("arguments")) {
        if (av->kind == json::Value::Kind::Object) {
            append_params(*av);
        } else if (av->kind == json::Value::Kind::String) {
            const std::string& fargs = av->s;
            if (!fargs.empty()) {
                try {
                    auto parsed = json::parse(fargs);
                    if (parsed.kind == json::Value::Kind::Object) {
                        append_params(parsed);
                    } else {
                        out += "<parameter=input>\n";
                        out += fargs;
                        out += "\n</parameter>\n";
                    }
                } catch (...) {
                    out += "<parameter=input>\n";
                    out += fargs;
                    out += "\n</parameter>\n";
                }
            }
        }
    }
    out += "</function>\n";
    return out;
}

inline std::string resolve_qwen4_effort(const json::Value& body, bool default_thinking) {
    std::string effort = default_thinking ? "high" : "off";
    if (const auto* re = body.find("reasoning_effort"); re && re->kind == json::Value::Kind::String) {
        if (re->s == "xhigh" || re->s == "high" || re->s == "low" || re->s == "off") {
            effort = re->s;
        } else if (re->s == "none" || re->s == "minimal") {
            effort = "off";
        } else if (re->s == "medium") {
            effort = "high";
        }
    }
    if (const auto* et = body.find("enable_thinking"); et && et->kind == json::Value::Kind::Bool) {
        if (!et->b) effort = "off";
        else if (effort == "off") effort = "high";
    }
    return effort;
}

// Reorder contiguous `tool` message runs immediately following an `assistant`
// turn with multiple `tool_calls` to match the assistant's `tool_calls` order
// when all tool messages carry matching `tool_call_id`s.
inline std::vector<size_t> build_qwen4_msg_order(const json::Array& arr) {
    std::vector<size_t> order;
    order.reserve(arr.size());
    size_t i = 0;
    while (i < arr.size()) {
        order.push_back(i);
        const auto& m = arr[i];
        const auto* r = m.find("role");
        const auto* tcs = m.find("tool_calls");
        if (r && r->s == "assistant" && tcs && tcs->kind == json::Value::Kind::Array && tcs->arr.size() > 1) {
            std::vector<std::string> expected_ids;
            expected_ids.reserve(tcs->arr.size());
            bool all_tc_have_id = true;
            for (const auto& tc : tcs->arr) {
                const auto* tid = tc.find("id");
                if (!tid || tid->kind != json::Value::Kind::String || tid->s.empty()) {
                    all_tc_have_id = false;
                    break;
                }
                expected_ids.push_back(tid->s);
            }
            size_t j = i + 1;
            while (j < arr.size()) {
                const auto* jr = arr[j].find("role");
                if (!jr || jr->s != "tool") break;
                j++;
            }
            const size_t run_len = j - (i + 1);
            if (all_tc_have_id && run_len > 1) {
                std::vector<size_t> matched_idx;
                matched_idx.reserve(run_len);
                std::vector<uint8_t> used(run_len, 0);
                bool all_match = true;
                for (size_t k = i + 1; k < j; k++) {
                    const auto* cid = arr[k].find("tool_call_id");
                    if (!cid || cid->kind != json::Value::Kind::String || cid->s.empty()) {
                        all_match = false;
                        break;
                    }
                    bool found = false;
                    for (const auto& eid : expected_ids) {
                        if (cid->s == eid) { found = true; break; }
                    }
                    if (!found) { all_match = false; break; }
                }
                if (all_match) {
                    for (const auto& eid : expected_ids) {
                        for (size_t k = i + 1; k < j; k++) {
                            if (used[k - (i + 1)]) continue;
                            const auto* cid = arr[k].find("tool_call_id");
                            if (cid && cid->s == eid) {
                                used[k - (i + 1)] = 1;
                                matched_idx.push_back(k);
                            }
                        }
                    }
                    for (size_t idx : matched_idx) order.push_back(idx);
                    i = j;
                    continue;
                }
            }
        }
        i++;
    }
    return order;
}

inline bool is_id_prefix(const std::vector<int32_t>& prefix, const std::vector<int32_t>& full) {
    return !prefix.empty() && full.size() >= prefix.size() &&
           std::equal(prefix.begin(), prefix.end(), full.begin());
}

inline std::string sanitize_chat_role(const std::string& role) {
    std::string safe;
    safe.reserve(role.size());
    for (char c : role) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            safe.push_back(c);
        }
    }
    return safe.empty() ? std::string("user") : safe;
}

// Render OpenAI chat `messages` + optional `tools` into Qwen4's exact native format.
inline std::string render_qwen4_chat(const json::Value& body, const std::string& effort,
                                     bool preserve_thinking = true) {
    std::string out;
    out.reserve(1024);
    const json::Value* msgs = body.find("messages");
    const json::Value* tools = body.find("tools");

    // Block 0 (always emitted first)
    out += "<|im_start|>system\nReasoning effort is set to ";
    out += effort;
    out += ".";
    if (tools && tools->kind == json::Value::Kind::Array && !tools->arr.empty()) {
        out += "\n\n# Tools\n\n"
               "You may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n"
               "<tools>\n";
        for (const auto& t : tools->arr) {
            out += normalize_tool_json(t);
            out += "\n";
        }
        out += "</tools>\n\n"
               "If you choose to call a function, use exactly this format:\n"
               "<tool_call>\n"
               "<function={function-name}>\n"
               "<parameter={parameter-name}>\n"
               "{parameter-value}\n"
               "</parameter>\n"
               "</function>\n"
               "</tool_call>";
    }
    out += "<|im_end|>\n";

    if (msgs && msgs->kind == json::Value::Kind::Array) {
        const auto order = build_qwen4_msg_order(msgs->arr);
        size_t last_user_pos = size_t(-1);
        for (size_t pos = 0; pos < order.size(); pos++) {
            const auto* r = msgs->arr[order[pos]].find("role");
            if (r && r->s == "user") last_user_pos = pos;
        }
        for (size_t pos = 0; pos < order.size(); pos++) {
            const auto& m = msgs->arr[order[pos]];
            std::string role = m.find("role") ? m.find("role")->s : "user";
            std::string content = extract_msg_text(m.find("content"));
            if (role == "developer") role = "system";

            if (role == "tool") {
                out += "<|im_start|>tool\n";
                out += content;
                out += "\n<|im_end|>\n";
            } else if (role == "assistant") {
                std::string reasoning = extract_msg_text(m.find("reasoning_content"));
                if (reasoning.empty()) reasoning = extract_msg_text(m.find("reasoning"));
                reasoning = trim_ascii_ws(std::move(reasoning));
                if (!preserve_thinking && last_user_pos != size_t(-1) && pos < last_user_pos) {
                    reasoning.clear();
                }
                content = trim_ascii_ws(std::move(content));
                out += "<|im_start|>assistant\n<think>";
                if (effort == "off" && reasoning.empty()) {
                    out += "</think>";
                } else {
                    out += reasoning;
                    out += "</think>";
                }
                out += content;
                if (const auto* tcs = m.find("tool_calls"); tcs && tcs->kind == json::Value::Kind::Array) {
                    for (const auto& tc : tcs->arr) {
                        std::string tc_body = format_tool_call_body(tc);
                        if (tc_body.empty()) continue;
                        out += "<tool_call>";
                        out += tc_body;
                        out += "</tool_call>";
                    }
                }
                out += "<|im_end|>\n";
            } else {
                out += "<|im_start|>";
                out += sanitize_chat_role(role);
                out += "\n";
                out += content;
                out += "<|im_end|>\n";
            }
        }
    }

    out += "<|im_start|>assistant\n<think>";
    if (effort == "off") out += "</think>";
    return out;
}

inline std::string render_qwen4_chat(const json::Value& body, bool enable_thinking) {
    return render_qwen4_chat(body, enable_thinking ? "high" : "off", true);
}

// Segmented anti-injection encoder:
//   - All template control delimiters (<|im_start|>, <|im_end|>, <think>, </think>,
//     <tool_call>, </tool_call>) are tokenized with allow_special=true.
//   - All message/system/tool/reasoning/schema payloads are tokenized strictly with
//     allow_special=false so literal control strings inside user/code/tool data
//     can never inject control tokens.
inline EncodedChatPrompt encode_qwen4_chat(const Tokenizer& tok, const json::Value& body,
                                           const std::string& effort,
                                           bool preserve_thinking = true) {
    EncodedChatPrompt res;
    const json::Value* msgs = body.find("messages");
    const json::Value* tools = body.find("tools");

    std::string plain;
    plain.reserve(1024);
    auto flush_plain = [&](std::vector<int32_t>& dst) {
        if (!plain.empty()) {
            tok.encode_append(plain, false, dst);
            plain.clear();
        }
    };
    auto emit_ctrl = [&](std::vector<int32_t>& dst, const std::string& s) {
        flush_plain(dst);
        tok.encode_append(s, true, dst);
    };

    // Block 0: reasoning effort + optional native tools block
    emit_ctrl(res.base_ids, "<|im_start|>");
    plain += "system\nReasoning effort is set to ";
    plain += effort;
    plain += ".";
    if (tools && tools->kind == json::Value::Kind::Array && !tools->arr.empty()) {
        plain += "\n\n# Tools\n\n"
                 "You may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n"
                 "<tools>\n";
        for (const auto& t : tools->arr) {
            plain += normalize_tool_json(t);
            plain += "\n";
        }
        plain += "</tools>\n\n"
                 "If you choose to call a function, use exactly this format:\n";
        emit_ctrl(res.base_ids, "<tool_call>");
        plain += "\n<function={function-name}>\n"
                 "<parameter={parameter-name}>\n"
                 "{parameter-value}\n"
                 "</parameter>\n"
                 "</function>\n";
        emit_ctrl(res.base_ids, "</tool_call>");
    }
    emit_ctrl(res.base_ids, "<|im_end|>");
    plain += "\n";
    flush_plain(res.base_ids);

    if (msgs && msgs->kind == json::Value::Kind::Array) {
        const auto order = build_qwen4_msg_order(msgs->arr);
        size_t last_user_pos = size_t(-1);
        for (size_t pos = 0; pos < order.size(); pos++) {
            const auto* r = msgs->arr[order[pos]].find("role");
            if (r && r->s == "user") last_user_pos = pos;
        }

        // Leading system / developer messages are cached together with Block 0 in sys_ids.
        size_t pos = 0;
        while (pos < order.size()) {
            const auto& m = msgs->arr[order[pos]];
            const std::string role = m.find("role") ? m.find("role")->s : "user";
            if (role != "system" && role != "developer") break;
            const std::string content = extract_msg_text(m.find("content"));
            emit_ctrl(res.base_ids, "<|im_start|>");
            plain += "system\n";
            plain += content;
            emit_ctrl(res.base_ids, "<|im_end|>");
            plain += "\n";
            flush_plain(res.base_ids);
            pos++;
        }
        res.sys_ids = res.base_ids;

        bool checked_learned = false;
        for (; pos < order.size(); pos++) {
            const auto& m = msgs->arr[order[pos]];
            std::string role = m.find("role") ? m.find("role")->s : "user";
            std::string content = extract_msg_text(m.find("content"));
            if (role == "developer") role = "system";

            // Proactive static prefix detection in the first non-system message before
            // volatile timestamps (verified to be an exact token prefix of base_ids).
            std::vector<int32_t> cand_learned;
            if (!checked_learned) {
                checked_learned = true;
                if (role != "assistant" && content.size() > 512) {
                    size_t tpos = std::string::npos;
                    for (const char* pat : {"time-context", "time_context", "current local time", "current time:", "current date:"}) {
                        size_t p = find_ascii_ci(content, pat, 0);
                        if (p != std::string::npos && (tpos == std::string::npos || p < tpos)) tpos = p;
                    }
                    if (tpos != std::string::npos && tpos > 256) {
                        size_t nl = content.rfind('\n', tpos);
                        size_t cut = (nl != std::string::npos && nl > 0) ? nl + 1 : tpos;
                        if (cut > 256) {
                            cand_learned = res.base_ids;
                            tok.encode_append("<|im_start|>", true, cand_learned);
                            std::string prefix_payload;
                            prefix_payload.reserve(role.size() + 1 + cut);
                            prefix_payload += role;
                            prefix_payload += "\n";
                            prefix_payload.append(content, 0, cut);
                            tok.encode_append(prefix_payload, false, cand_learned);
                        }
                    }
                }
            }

            if (role == "tool") {
                emit_ctrl(res.base_ids, "<|im_start|>");
                plain += "tool\n";
                plain += content;
                plain += "\n";
                emit_ctrl(res.base_ids, "<|im_end|>");
                plain += "\n";
                flush_plain(res.base_ids);
            } else if (role == "assistant") {
                std::string reasoning = extract_msg_text(m.find("reasoning_content"));
                if (reasoning.empty()) reasoning = extract_msg_text(m.find("reasoning"));
                reasoning = trim_ascii_ws(std::move(reasoning));
                if (!preserve_thinking && last_user_pos != size_t(-1) && pos < last_user_pos) {
                    reasoning.clear();
                }
                content = trim_ascii_ws(std::move(content));
                emit_ctrl(res.base_ids, "<|im_start|>");
                plain += "assistant\n";
                emit_ctrl(res.base_ids, "<think>");
                if (!(effort == "off" && reasoning.empty())) {
                    plain += reasoning;
                }
                emit_ctrl(res.base_ids, "</think>");
                plain += content;
                if (const auto* tcs = m.find("tool_calls"); tcs && tcs->kind == json::Value::Kind::Array) {
                    for (const auto& tc : tcs->arr) {
                        std::string tc_body = format_tool_call_body(tc);
                        if (tc_body.empty()) continue;
                        emit_ctrl(res.base_ids, "<tool_call>");
                        plain += tc_body;
                        emit_ctrl(res.base_ids, "</tool_call>");
                    }
                }
                emit_ctrl(res.base_ids, "<|im_end|>");
                plain += "\n";
                flush_plain(res.base_ids);
            } else {
                const std::string safe_role = sanitize_chat_role(role);
                emit_ctrl(res.base_ids, "<|im_start|>");
                plain += safe_role;
                plain += "\n";
                plain += content;
                emit_ctrl(res.base_ids, "<|im_end|>");
                plain += "\n";
                flush_plain(res.base_ids);
            }

            if (cand_learned.size() >= res.sys_ids.size() + 256 &&
                is_id_prefix(cand_learned, res.base_ids)) {
                res.learned_target_ids = std::move(cand_learned);
            }
        }
    } else {
        res.sys_ids = res.base_ids;
    }

    // Atomic split right after the final generation `<|im_start|>` token.
    emit_ctrl(res.base_ids, "<|im_start|>");
    flush_plain(res.base_ids);
    tok.encode_append("assistant\n", false, res.tail_ids);
    tok.encode_append(effort == "off" ? "<think></think>" : "<think>", true, res.tail_ids);
    return res;
}

// Parse generated text for </think> and <tool_call> blocks (XML or fallback JSON).
// Optional `tools` enables schema-aware parameter type coercion.
inline ParsedReply parse_qwen4_reply(const std::string& raw, bool started_in_think,
                                     const json::Value* tools = nullptr) {
    ParsedReply r;
    std::string body = raw;
    if (started_in_think) {
        const size_t end_th = body.find("</think>");
        if (end_th != std::string::npos) {
            r.reasoning = body.substr(0, end_th);
            body = body.substr(end_th + 8);
            while (!body.empty() && (body[0] == '\n' || body[0] == '\r')) body.erase(body.begin());
        } else {
            const size_t tc_pos = body.find("<tool_call>");
            if (tc_pos != std::string::npos) {
                r.reasoning = body.substr(0, tc_pos);
                body = body.substr(tc_pos);
            } else {
                // Truncated inside <think>: keep internal thoughts out of `content`.
                r.reasoning = body;
                return r;
            }
        }
    }

    size_t pos = 0;
    int call_num = 0;
    while (true) {
        const size_t tc_start = body.find("<tool_call>", pos);
        if (tc_start == std::string::npos) {
            r.content += body.substr(pos);
            break;
        }
        r.content += body.substr(pos, tc_start - pos);
        const size_t tc_end = body.find("</tool_call>", tc_start + 11);
        std::string block;
        size_t next_pos = body.size();
        if (tc_end != std::string::npos) {
            block = body.substr(tc_start + 11, tc_end - (tc_start + 11));
            next_pos = tc_end + 12;
        } else {
            block = body.substr(tc_start + 11);
            if (block.find("</function>") == std::string::npos) break;
        }

        ToolCall tc;
        tc.id = "call_" + std::to_string(++call_num);

        const size_t fn_pos = block.find("<function=");
        if (fn_pos != std::string::npos) {
            const size_t fn_gt = block.find('>', fn_pos + 10);
            if (fn_gt != std::string::npos) {
                tc.name = trim_ascii_ws(block.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
            }
            std::ostringstream args;
            args << "{";
            bool first = true;
            size_t pcur = fn_gt != std::string::npos ? fn_gt + 1 : 0;
            while (true) {
                const size_t ps = block.find("<parameter=", pcur);
                if (ps == std::string::npos) break;
                const size_t pgt = block.find('>', ps + 11);
                if (pgt == std::string::npos) break;
                const size_t pe = block.find("</parameter>", pgt + 1);
                if (pe == std::string::npos) break;
                std::string pname = trim_ascii_ws(block.substr(ps + 11, pgt - (ps + 11)));
                std::string pval = block.substr(pgt + 1, pe - (pgt + 1));
                // Strip at most ONE leading newline and ONE trailing newline so intentional
                // blank lines inside edit_file/write_file payloads are preserved intact.
                if (pval.size() >= 2 && pval[0] == '\r' && pval[1] == '\n') pval.erase(0, 2);
                else if (!pval.empty() && pval[0] == '\n') pval.erase(0, 1);
                if (pval.size() >= 2 && pval[pval.size() - 2] == '\r' && pval.back() == '\n') {
                    pval.erase(pval.size() - 2, 2);
                } else if (!pval.empty() && pval.back() == '\n') {
                    pval.pop_back();
                }
                if (!first) args << ",";
                first = false;
                args << "\"" << json_escape(pname) << "\":";

                const ParamSchemaTypes st = lookup_param_schema_types(tools, tc.name, pname);
                const std::string ptrim = trim_ascii_ws(pval);
                bool emitted = false;
                if (st.known) {
                    if (st.allow_null && ptrim == "null") {
                        args << "null";
                        emitted = true;
                    } else if (st.allow_string && !st.allow_non_string()) {
                        args << "\"" << json_escape(pval) << "\"";
                        emitted = true;
                    }
                    if (!emitted && st.allow_boolean && (ptrim == "true" || ptrim == "false")) {
                        args << ptrim;
                        emitted = true;
                    }
                    if (!emitted && (st.allow_integer || st.allow_number) && !ptrim.empty()) {
                        try {
                            const auto jv = json::parse(ptrim);
                            if (jv.kind == json::Value::Kind::Int ||
                                (st.allow_number && jv.kind == json::Value::Kind::Double)) {
                                args << ptrim;
                                emitted = true;
                            }
                        } catch (...) {}
                    }
                    if (!emitted && (st.allow_array || st.allow_object) && !ptrim.empty()) {
                        try {
                            const auto jv = json::parse(ptrim);
                            if ((st.allow_array && jv.kind == json::Value::Kind::Array) ||
                                (st.allow_object && jv.kind == json::Value::Kind::Object)) {
                                args << ptrim;
                                emitted = true;
                            }
                        } catch (...) {}
                    }
                    if (!emitted) {
                        args << "\"" << json_escape(pval) << "\"";
                    }
                } else {
                    // Fallback when schema has no type info: accept strict JSON objects/arrays/bools/null.
                    if (!ptrim.empty() && (ptrim[0] == '{' || ptrim[0] == '[' ||
                                           ptrim == "true" || ptrim == "false" || ptrim == "null")) {
                        try {
                            (void)json::parse(ptrim);
                            args << ptrim;
                            emitted = true;
                        } catch (...) {}
                    }
                    if (!emitted) {
                        args << "\"" << json_escape(pval) << "\"";
                    }
                }
                pcur = pe + 12;
            }
            args << "}";
            tc.arguments_json = args.str();
            if (!tc.name.empty()) r.tool_calls.push_back(std::move(tc));
        } else {
            const std::string trimmed = trim_ascii_ws(std::move(block));
            if (!trimmed.empty() && trimmed.front() == '{') {
                try {
                    auto j = json::parse(trimmed);
                    const auto* nm = j.find("name");
                    if (j.kind == json::Value::Kind::Object && nm &&
                        nm->kind == json::Value::Kind::String && !nm->s.empty()) {
                        tc.name = nm->s;
                        const auto* av = j.find("arguments");
                        if (!av || av->is_null()) {
                            tc.arguments_json = "{}";
                        } else if (av->kind == json::Value::Kind::String) {
                            tc.arguments_json = av->s.empty() ? "{}" : av->s;
                        } else {
                            tc.arguments_json = json_stringify(*av);
                        }
                        r.tool_calls.push_back(std::move(tc));
                    }
                } catch (...) {}
            }
        }
        pos = next_pos;
    }

    while (!r.content.empty() && (r.content.back() == '\n' || r.content.back() == ' ')) {
        if (!r.tool_calls.empty()) r.content.pop_back();
        else break;
    }
    return r;
}

}  // namespace f8
