#pragma once
// Built-in Qwen4 chat template renderer + <think> / <tool_call> parser
// compatible with OpenAI-compatible coding agents and harnesses.

#include "format/json.hpp"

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

// Render OpenAI chat `messages` + optional `tools` into Qwen4's native prompt format.
inline std::string render_qwen4_chat(const json::Value& body, bool enable_thinking) {
    std::ostringstream out;
    const json::Value* msgs = body.find("messages");
    const json::Value* tools = body.find("tools");

    std::string sys_text;
    size_t start_idx = 0;
    if (msgs && msgs->kind == json::Value::Kind::Array) {
        while (start_idx < msgs->arr.size()) {
            const auto& m0 = msgs->arr[start_idx];
            const auto* r = m0.find("role");
            if (!r || (r->s != "system" && r->s != "developer")) break;
            std::string part;
            if (const auto* c = m0.find("content")) {
                if (c->kind == json::Value::Kind::String) {
                    part = c->s;
                } else if (c->kind == json::Value::Kind::Array) {
                    for (const auto& p : c->arr) {
                        if (const auto* txt = p.find("text"); txt && txt->kind == json::Value::Kind::String) {
                            part += txt->s;
                        }
                    }
                }
            }
            if (!part.empty()) {
                if (!sys_text.empty()) sys_text += "\n\n";
                sys_text += part;
            }
            start_idx++;
        }
    }

    if (!sys_text.empty() || (tools && tools->kind == json::Value::Kind::Array && !tools->arr.empty())) {
        out << "<|im_start|>system\n";
        if (!sys_text.empty()) out << sys_text;
        if (tools && tools->kind == json::Value::Kind::Array && !tools->arr.empty()) {
            if (!sys_text.empty()) out << "\n\n";
            out << "# Tools\n\nYou have access to the following functions:\n\n<tools>\n";
            for (const auto& t : tools->arr) {
                out << json_stringify(t) << "\n";
            }
            out << "</tools>\n\nIf you choose to call a function ONLY reply in the following format:\n"
                   "<tool_call>\n<function=example_function_name>\n"
                   "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                   "</function>\n</tool_call>";
        }
        out << "<|im_end|>\n";
    }

    if (msgs && msgs->kind == json::Value::Kind::Array) {
        for (size_t i = start_idx; i < msgs->arr.size(); i++) {
            const auto& m = msgs->arr[i];
            std::string role = m.find("role") ? m.find("role")->s : "user";
            std::string content;
            if (const auto* c = m.find("content")) {
                if (c->kind == json::Value::Kind::String) {
                    content = c->s;
                } else if (c->kind == json::Value::Kind::Array) {
                    for (const auto& part : c->arr) {
                        if (const auto* txt = part.find("text"); txt && txt->kind == json::Value::Kind::String) {
                            content += txt->s;
                        }
                    }
                }
            }
            if (role == "developer") role = "system";
            if (role == "tool") {
                out << "<|im_start|>user\n<tool_response>\n" << content << "\n</tool_response><|im_end|>\n";
            } else if (role == "assistant") {
                out << "<|im_start|>assistant\n";
                bool has_text = !content.empty();
                if (has_text) out << content;
                if (const auto* tcs = m.find("tool_calls"); tcs && tcs->kind == json::Value::Kind::Array) {
                    for (const auto& tc : tcs->arr) {
                        const auto* fn = tc.find("function");
                        if (!fn) continue;
                        std::string fname = fn->find("name") ? fn->find("name")->s : "";
                        std::string fargs = fn->find("arguments") ? fn->find("arguments")->s : "{}";
                        if (has_text) out << "\n";
                        has_text = true;
                        out << "<tool_call>\n<function=" << fname << ">\n";
                        try {
                            auto parsed = json::parse(fargs);
                            if (parsed.kind == json::Value::Kind::Object) {
                                for (const auto& [pk, pv] : parsed.obj) {
                                    out << "<parameter=" << pk << ">\n";
                                    out << (pv.kind == json::Value::Kind::String ? pv.s : json_stringify(pv));
                                    out << "\n</parameter>\n";
                                }
                            }
                        } catch (...) {
                            out << "<parameter=input>\n" << fargs << "\n</parameter>\n";
                        }
                        out << "</function>\n</tool_call>";
                    }
                }
                out << "<|im_end|>\n";
            } else {
                out << "<|im_start|>" << role << "\n" << content << "<|im_end|>\n";
            }
        }
    }

    out << "<|im_start|>assistant\n";
    if (enable_thinking) {
        out << "<think>\n";
    } else {
        out << "<think>\n\n</think>\n\n";
    }
    return out.str();
}

// Parse generated text for </think> and <tool_call> blocks.
inline ParsedReply parse_qwen4_reply(const std::string& raw, bool started_in_think) {
    ParsedReply r;
    std::string body = raw;
    if (started_in_think) {
        size_t end_th = body.find("</think>");
        if (end_th != std::string::npos) {
            r.reasoning = body.substr(0, end_th);
            body = body.substr(end_th + 8);
            while (!body.empty() && (body[0] == '\n' || body[0] == '\r')) body.erase(body.begin());
        }
    }

    size_t pos = 0;
    int call_num = 0;
    while (true) {
        size_t tc_start = body.find("<tool_call>", pos);
        if (tc_start == std::string::npos) {
            r.content += body.substr(pos);
            break;
        }
        r.content += body.substr(pos, tc_start - pos);
        size_t tc_end = body.find("</tool_call>", tc_start);
        if (tc_end == std::string::npos) break;

        std::string block = body.substr(tc_start + 11, tc_end - (tc_start + 11));
        ToolCall tc;
        tc.id = "call_" + std::to_string(++call_num);

        size_t fn_pos = block.find("<function=");
        if (fn_pos != std::string::npos) {
            size_t fn_gt = block.find('>', fn_pos + 10);
            if (fn_gt != std::string::npos) {
                tc.name = block.substr(fn_pos + 10, fn_gt - (fn_pos + 10));
            }
            std::ostringstream args;
            args << "{";
            bool first = true;
            size_t pcur = fn_gt != std::string::npos ? fn_gt + 1 : 0;
            while (true) {
                size_t ps = block.find("<parameter=", pcur);
                if (ps == std::string::npos) break;
                size_t pgt = block.find('>', ps + 11);
                if (pgt == std::string::npos) break;
                size_t pe = block.find("</parameter>", pgt + 1);
                if (pe == std::string::npos) break;
                std::string pname = block.substr(ps + 11, pgt - (ps + 11));
                std::string pval = block.substr(pgt + 1, pe - (pgt + 1));
                while (!pval.empty() && (pval.front() == '\n' || pval.front() == '\r')) pval.erase(pval.begin());
                while (!pval.empty() && (pval.back() == '\n' || pval.back() == '\r')) pval.pop_back();
                if (!first) args << ",";
                first = false;
                args << "\"" << json_escape(pname) << "\":";
                // Keep valid JSON numbers/booleans/objects/arrays raw, else quote string.
                bool raw_json = false;
                if (!pval.empty() && (pval[0] == '{' || pval[0] == '[' || pval == "true" || pval == "false" || pval == "null")) {
                    try { (void)json::parse(pval); raw_json = true; } catch (...) {}
                }
                if (raw_json) args << pval;
                else args << "\"" << json_escape(pval) << "\"";
                pcur = pe + 12;
            }
            args << "}";
            tc.arguments_json = args.str();
            if (!tc.name.empty()) r.tool_calls.push_back(std::move(tc));
        }
        pos = tc_end + 12;
    }

    while (!r.content.empty() && (r.content.back() == '\n' || r.content.back() == ' ')) {
        if (!r.tool_calls.empty()) r.content.pop_back();
        else break;
    }
    return r;
}

}  // namespace f8
