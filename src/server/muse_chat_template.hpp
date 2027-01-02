#pragma once
// Built-in Meta Muse-Glimmer-1.5-30B native chat template renderer,
// segmented anti-injection encoder, ATEM XML tool call parser, and
// token-by-token streaming SSE state machine.

#include "server/chat_template.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace f8 {

// ---------------------------------------------------------------------------
// Low-level string, escaping, and JSON helpers matching the Jinja template
// ---------------------------------------------------------------------------

inline std::string muse_replace_all(std::string s, const char* from, const char* to) {
    const size_t flen = std::strlen(from);
    if (flen == 0 || s.empty()) return s;
    const size_t tlen = std::strlen(to);
    size_t pos = s.find(from, 0);
    if (pos == std::string::npos) return s;
    std::string out;
    out.reserve(s.size() + 16);
    size_t cur = 0;
    while (pos != std::string::npos) {
        out.append(s, cur, pos - cur);
        out.append(to, tlen);
        cur = pos + flen;
        pos = s.find(from, cur);
    }
    out.append(s, cur, s.size() - cur);
    return out;
}

inline std::string muse_esc(const std::string& s) {
    std::string out = muse_replace_all(s, "<|", "< |");
    out = muse_replace_all(std::move(out), "<image>", "< image>");
    out = muse_replace_all(std::move(out), "<video>", "< video>");
    return out;
}

inline std::string muse_esc_header(const std::string& s) {
    std::string out = muse_esc(s);
    for (char& c : out) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return out;
}

inline std::string muse_esc_attr(const std::string& s) {
    const std::string h = muse_esc_header(s);
    std::string out;
    out.reserve(h.size() + 16);
    for (char c : h) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

inline std::string muse_unescape_attr(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '&') {
            if (s.compare(i, 5, "&amp;") == 0) {
                out.push_back('&');
                i += 5;
                continue;
            }
            if (s.compare(i, 6, "&quot;") == 0) {
                out.push_back('"');
                i += 6;
                continue;
            }
            if (s.compare(i, 5, "&#39;") == 0) {
                out.push_back('\'');
                i += 5;
                continue;
            }
            if (s.compare(i, 6, "&apos;") == 0) {
                out.push_back('\'');
                i += 6;
                continue;
            }
            if (s.compare(i, 4, "&lt;") == 0) {
                out.push_back('<');
                i += 4;
                continue;
            }
            if (s.compare(i, 4, "&gt;") == 0) {
                out.push_back('>');
                i += 4;
                continue;
            }
        }
        out.push_back(s[i]);
        i++;
    }
    return out;
}

inline std::string muse_json_str(const std::string& s) {
    return "\"" + json_escape(s) + "\"";
}

// Python/Jinja tojson-compatible serializer using ": " and ", " spacing.
inline std::string muse_json_stringify(const json::Value& v) {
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
        case json::Value::Kind::String: return muse_json_str(v.s);
        case json::Value::Kind::Array: {
            std::string r = "[";
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) r += ", ";
                r += muse_json_stringify(v.arr[i]);
            }
            return r + "]";
        }
        case json::Value::Kind::Object: {
            std::string r = "{";
            bool first = true;
            for (const auto& [k, val] : v.obj) {
                if (!first) r += ", ";
                first = false;
                r += muse_json_str(k);
                r += ": ";
                r += muse_json_stringify(val);
            }
            return r + "}";
        }
    }
    return "null";
}

inline bool muse_is_truthy(const json::Value* v) {
    if (!v) return false;
    switch (v->kind) {
        case json::Value::Kind::Null:   return false;
        case json::Value::Kind::Bool:   return v->b;
        case json::Value::Kind::Int:    return v->i != 0;
        case json::Value::Kind::Double: return v->d != 0.0;
        case json::Value::Kind::String: return !v->s.empty();
        case json::Value::Kind::Array:  return !v->arr.empty();
        case json::Value::Kind::Object: return !v->obj.empty();
    }
    return false;
}

inline std::string muse_scalar_to_string(const json::Value& v) {
    switch (v.kind) {
        case json::Value::Kind::Null:   return "null";
        case json::Value::Kind::Bool:   return v.b ? "true" : "false";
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
        case json::Value::Kind::String: return v.s;
        case json::Value::Kind::Array:
        case json::Value::Kind::Object: return muse_json_stringify(v);
    }
    return {};
}

inline std::string muse_str_field(const json::Value& obj, const char* key) {
    const auto* v = obj.find(key);
    if (!v || v->is_null()) return {};
    if (v->kind == json::Value::Kind::String) return v->s;
    return muse_scalar_to_string(*v);
}

inline std::string muse_ascii_lower(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return out;
}

inline bool muse_is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline std::string muse_replace_reasoning_effort(std::string s) {
    s = muse_replace_all(std::move(s), "Reasoning effort", "Reasoning strength");
    s = muse_replace_all(std::move(s), "Reasoning Effort", "Reasoning Strength");
    s = muse_replace_all(std::move(s), "reasoning effort", "reasoning strength");
    s = muse_replace_all(std::move(s), "REASONING EFFORT", "REASONING STRENGTH");
    return s;
}

// ---------------------------------------------------------------------------
// Reasoning effort resolution
// ---------------------------------------------------------------------------

inline int muse_effort_strength(const std::string& effort) {
    if (effort == "low") return 8;
    if (effort == "medium") return 32;
    if (effort == "high") return 256;
    if (effort == "xhigh") return 512;
    return 512;
}

inline std::string resolve_muse_effort(const json::Value& body, bool default_thinking) {
    std::string effort = default_thinking ? "xhigh" : "low";
    if (const auto* re = body.find("reasoning_effort"); re && re->kind == json::Value::Kind::String) {
        if (re->s == "low" || re->s == "medium" || re->s == "high" || re->s == "xhigh") {
            effort = re->s;
        } else if (re->s == "none" || re->s == "minimal" || re->s == "off") {
            effort = "low";
        }
    }
    if (const auto* et = body.find("enable_thinking"); et && et->kind == json::Value::Kind::Bool) {
        if (!et->b) {
            effort = "low";
        }
    }
    return effort;
}

// ---------------------------------------------------------------------------
// Content, tool definition, recipient, and ATEM call renderers
// ---------------------------------------------------------------------------

inline bool muse_is_image_part(const std::string& t) {
    return t == "image" || t == "input_image" || t == "image_url";
}

inline bool muse_is_video_part(const std::string& t) {
    return t == "video" || t == "input_video" || t == "video_url";
}

inline bool muse_is_text_part(const std::string& t) {
    return t == "text" || t == "input_text" || t == "output_text";
}

inline std::string render_muse_content(const json::Value* content) {
    if (!content || content->is_null()) return {};
    if (content->kind == json::Value::Kind::String) {
        return muse_esc(content->s);
    }
    if (content->kind == json::Value::Kind::Array) {
        std::string out;
        for (const auto& part : content->arr) {
            if (part.kind == json::Value::Kind::String) {
                out += muse_esc(part.s);
                continue;
            }
            if (part.kind != json::Value::Kind::Object) continue;
            const auto* tv = part.find("type");
            const std::string pt = (tv && tv->kind == json::Value::Kind::String) ? tv->s : "";
            if (muse_is_image_part(pt)) {
                out += "<|patch|>";
            } else if (muse_is_video_part(pt)) {
                out += "<|video|>";
            } else if (muse_is_text_part(pt)) {
                const auto* txt = part.find("text");
                if (txt && txt->kind == json::Value::Kind::String) {
                    out += muse_esc(txt->s);
                } else if (txt && !txt->is_null()) {
                    out += muse_esc(muse_scalar_to_string(*txt));
                }
            }
        }
        return out;
    }
    return {};
}

inline bool muse_content_nonempty(const json::Value* content) {
    if (!content || content->is_null()) return false;
    if (content->kind == json::Value::Kind::String) return !content->s.empty();
    if (content->kind == json::Value::Kind::Array) {
        for (const auto& part : content->arr) {
            if (part.kind == json::Value::Kind::String && !part.s.empty()) return true;
            if (part.kind != json::Value::Kind::Object) continue;
            const auto* tv = part.find("type");
            const std::string pt = (tv && tv->kind == json::Value::Kind::String) ? tv->s : "";
            if (muse_is_image_part(pt) || muse_is_video_part(pt)) return true;
            if (muse_is_text_part(pt)) {
                const auto* txt = part.find("text");
                if (txt && !txt->is_null()) {
                    if (txt->kind == json::Value::Kind::String) {
                        if (!txt->s.empty()) return true;
                    } else if (!muse_scalar_to_string(*txt).empty()) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline std::string muse_fn_line(const std::string& name,
                                const json::Value& fn_obj,
                                bool deferred,
                                const std::string& deferred_render_mode = "tool_name_and_description") {
    const auto* dv = fn_obj.find("description");
    const std::string raw_desc = muse_is_truthy(dv) ? muse_scalar_to_string(*dv) : "";
    if (deferred) {
        const std::string ann = (deferred_render_mode == "tool_name_only" ? "" : raw_desc + " ") +
                                "[deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + muse_esc(muse_json_str(name)) +
               ", \"description\": " + muse_esc(muse_json_str(ann)) +
               ", \"defer_loading\": true}";
    }

    const auto* pv = fn_obj.find("parameters");
    std::string p_str;
    if (!muse_is_truthy(pv)) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (pv->kind == json::Value::Kind::Object &&
               pv->obj.find("additionalProperties") == pv->obj.end()) {
        p_str = muse_json_stringify(*pv);
        if (!p_str.empty() && p_str.back() == '}') {
            p_str.pop_back();
            p_str += ", \"additionalProperties\": false}";
        }
    } else {
        p_str = muse_json_stringify(*pv);
    }
    return "\n{\"name\": " + muse_esc(muse_json_str(name)) +
           ", \"description\": " + muse_esc(muse_json_str(raw_desc)) +
           ", \"parameters\": " + muse_esc(p_str) + "}";
}

inline std::string render_muse_tool_defs(const json::Value& tools,
                                         const std::string& deferred_render_mode = "tool_name_and_description") {
    std::string out;
    out.reserve(1024);
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
           "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
           "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
           "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
           "...\n</atem:invoke>\n</atem:function_calls>\n\n"
           "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           "Note that spaces for string values are not stripped. "
           "The output is not expected to be valid XML and is parsed with regular expressions.\n"
           "Here are the functions available in JSONSchema format:\n";

    std::string td_meta;
    std::string td_fns;
    bool td_loose = false;

    if (tools.kind == json::Value::Kind::Array) {
        for (const auto& tool : tools.arr) {
            if (tool.kind != json::Value::Kind::Object) continue;
            const auto* ty = tool.find("type");
            if (ty && ty->kind == json::Value::Kind::String && ty->s == "namespace") {
                const bool ns_deferred = muse_is_truthy(tool.find("defer_loading"));
                const std::string ns_name = muse_str_field(tool, "name");
                const auto* ndv = tool.find("description");
                std::string ns_desc = muse_is_truthy(ndv) ? muse_scalar_to_string(*ndv) : "";
                const auto* mv = tool.find("tools");
                const bool has_members = (mv && mv->kind == json::Value::Kind::Array);

                bool flags_t = false;
                bool flags_f = false;
                if (has_members) {
                    for (const auto& m : mv->arr) {
                        const json::Value* mfn = m.find("function");
                        if (!mfn || mfn->kind != json::Value::Kind::Object) mfn = &m;
                        const auto* d = mfn->find("defer_loading");
                        const bool d_is_false = (d && d->kind == json::Value::Kind::Bool && !d->b);
                        flags_t = flags_t || !d_is_false;
                        flags_f = flags_f || d_is_false;
                    }
                }

                if (ns_deferred) {
                    if (deferred_render_mode == "tool_name_only") {
                        ns_desc = "[deferred: use tool_search to load descriptions and schemas]";
                    } else {
                        ns_desc = (ns_desc.empty() ? "" : ns_desc + " ") +
                                  "[deferred: use tool_search to discover functions]";
                    }
                }

                td_meta += "\n{\"name\": " + muse_esc(muse_json_str(ns_name)) +
                           ", \"description\": " + muse_esc(muse_json_str(ns_desc)) +
                           (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");

                if (has_members) {
                    for (const auto& m : mv->arr) {
                        const json::Value* mfn = m.find("function");
                        if (!mfn || mfn->kind != json::Value::Kind::Object) mfn = &m;
                        const auto* d = mfn->find("defer_loading");
                        const bool d_is_false = (d && d->kind == json::Value::Kind::Bool && !d->b);
                        const bool eager = flags_t && flags_f && d_is_false;
                        if (!ns_deferred || eager || deferred_render_mode == "tool_name_only") {
                            const bool fn_deferred = ns_deferred ? (!eager) : muse_is_truthy(d);
                            const std::string full_name = ns_name + "." + muse_str_field(*mfn, "name");
                            td_fns += muse_fn_line(full_name, *mfn, fn_deferred, deferred_render_mode);
                        }
                    }
                }
            } else {
                const json::Value* fn = tool.find("function");
                if (!fn || fn->kind != json::Value::Kind::Object) fn = &tool;
                if (!td_loose) {
                    td_meta += "\n{\"name\": \"\", \"description\": \"\"}";
                    td_loose = true;
                }
                const bool fn_deferred = muse_is_truthy(fn->find("defer_loading"));
                td_fns += muse_fn_line(muse_str_field(*fn, "name"), *fn, fn_deferred, deferred_render_mode);
            }
        }
    }

    out += "// Tool metadata";
    out += td_meta;
    out += "\n// Function schemas";
    out += td_fns;
    out += "\n\n"
           "Here are examples of how to call functions in the tool set. To make parallel tool calls, "
           "emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
           "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
           "rather than `example_tool_name_1.example_function_name_1`)\n\n"
           "to=example_tool_name_1.example_function_name_1\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
           "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "to=example_tool_name_2.example_function_name_2\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
           "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
           "that can span\n\"multiple\" lines\n</atem:parameter>\n"
           "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "Tool Use Constraints:\n"
           "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, "
           "emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

inline std::string render_muse_valid_recipients(const json::Value* tools) {
    std::vector<std::string> recipients;
    std::string out = "Use the appropriate recipient for each message:\n\n";
    recipients.push_back("\"self\"");
    out += "- \"self\": private reasoning and tool planning.\n";
    recipients.push_back("\"commentary\"");
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
           "including messages sent to the user before or between tool calls.\n";
    if (tools && tools->kind == json::Value::Kind::Array && !tools->arr.empty()) {
        bool has_first = false;
        std::vector<std::string> names;
        for (const auto& tool : tools->arr) {
            if (tool.kind != json::Value::Kind::Object) continue;
            const auto* ty = tool.find("type");
            if (ty && ty->kind == json::Value::Kind::String && ty->s == "namespace") {
                names.push_back(muse_str_field(tool, "name") + ".*");
            } else if (!has_first) {
                has_first = true;
                const json::Value* fn = tool.find("function");
                if (!fn || fn->kind != json::Value::Kind::Object) fn = &tool;
                names.push_back("[func_name] (e.g., " + muse_str_field(*fn, "name") + ")");
            }
        }
        // std::string::operator< compares UTF-8 bytes as unsigned, matching code point order.
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (const auto& name : names) {
            recipients.push_back("\"" + muse_esc_header(name) + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
           "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); i++) {
        if (i > 0) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

inline std::string render_muse_atem(const json::Value& tc) {
    const json::Value* fn = tc.find("function");
    if (!fn || fn->kind != json::Value::Kind::Object) fn = &tc;
    const std::string fname = muse_str_field(*fn, "name");

    json::Value parsed_args;
    const json::Value* args_obj = nullptr;
    if (const auto* av = fn->find("arguments")) {
        if (av->kind == json::Value::Kind::Object) {
            args_obj = av;
        } else if (av->kind == json::Value::Kind::String && !av->s.empty()) {
            try {
                parsed_args = json::parse(av->s);
                if (parsed_args.kind == json::Value::Kind::Object) {
                    args_obj = &parsed_args;
                }
            } catch (...) {}
        }
    }

    std::string out;
    out += "<atem:function_calls>\n<atem:invoke name=\"";
    out += muse_esc_attr(fname);
    out += "\">\n";
    if (args_obj) {
        for (const auto& [k, v] : args_obj->obj) {
            out += "<atem:parameter name=\"";
            out += muse_esc_attr(k);
            out += "\">";
            if (v.kind == json::Value::Kind::Bool) {
                out += (v.b ? "true" : "false");
            } else if (v.kind == json::Value::Kind::Null) {
                out += "null";
            } else if (v.kind == json::Value::Kind::Object || v.kind == json::Value::Kind::Array) {
                out += muse_esc(muse_json_stringify(v));
            } else {
                out += muse_esc(muse_scalar_to_string(v));
            }
            out += "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

// ---------------------------------------------------------------------------
// Internal helpers shared by render_muse_chat and encode_muse_chat
// ---------------------------------------------------------------------------

inline std::string muse_resolve_tool_name(const json::Value& msg, const json::Array* all_msgs) {
    if (const auto* nm = msg.find("name"); nm && nm->kind == json::Value::Kind::String && !nm->s.empty()) {
        return nm->s;
    }
    const auto* tcid = msg.find("tool_call_id");
    std::string tname = (tcid && tcid->kind == json::Value::Kind::String) ? tcid->s : "";
    if (all_msgs && tcid && !tcid->is_null() && tcid->kind == json::Value::Kind::String) {
        for (const auto& m : *all_msgs) {
            const auto* tcs = m.find("tool_calls");
            if (!tcs || tcs->kind != json::Value::Kind::Array) continue;
            for (const auto& tc : tcs->arr) {
                const auto* idv = tc.find("id");
                if (idv && idv->kind == json::Value::Kind::String && idv->s == tcid->s) {
                    const json::Value* fn = tc.find("function");
                    if (!fn || fn->kind != json::Value::Kind::Object) fn = &tc;
                    const std::string resolved = muse_str_field(*fn, "name");
                    if (!resolved.empty()) tname = resolved;
                }
            }
        }
    }
    return tname.empty() ? "tool" : tname;
}

inline const json::Value* muse_response_format_schema(const json::Value& body) {
    const auto* rf = body.find("response_format");
    if (!rf || rf->kind != json::Value::Kind::Object) return nullptr;
    const auto* rft = rf->find("type");
    if (!rft || rft->kind != json::Value::Kind::String || rft->s != "json_schema") return nullptr;
    const auto* js = rf->find("json_schema");
    if (!js || js->kind != json::Value::Kind::Object) return nullptr;
    const auto* schema = js->find("schema");
    if (!schema || schema->kind != json::Value::Kind::Object) return nullptr;
    return schema;
}

inline std::string muse_extract_reasoning(const json::Value& msg) {
    const auto* rc = msg.find("reasoning_content");
    if (muse_is_truthy(rc)) return extract_msg_text(rc);
    const auto* r = msg.find("reasoning");
    if (muse_is_truthy(r)) return extract_msg_text(r);
    return {};
}

// ---------------------------------------------------------------------------
// Full string renderer
// ---------------------------------------------------------------------------

inline std::string render_muse_chat(const json::Value& body,
                                    const std::string& effort,
                                    bool preserve_thinking = true,
                                    const std::string& current_date = "") {
    static constexpr const char* kCutoffDate = "2026-02-28";

    const json::Value* msgs = body.find("messages");
    const json::Value* tools = body.find("tools");
    const bool has_tools = (tools && tools->kind == json::Value::Kind::Array && !tools->arr.empty());
    const bool has_msgs = (msgs && msgs->kind == json::Value::Kind::Array);

    std::vector<size_t> order;
    if (has_msgs) order = build_qwen4_msg_order(msgs->arr);

    size_t start_pos = 0;
    std::string instructions;
    if (!order.empty()) {
        const auto& m0 = msgs->arr[order[0]];
        const auto* r0 = m0.find("role");
        if (r0 && r0->kind == json::Value::Kind::String &&
            (r0->s == "system" || r0->s == "developer")) {
            instructions = muse_replace_reasoning_effort(render_muse_content(m0.find("content")));
            start_pos = 1;
        }
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back(std::string("Knowledge cutoff: ") + kCutoffDate + ".");
    if (!current_date.empty()) {
        sys_parts.push_back("Current date: " + muse_esc_header(current_date) + ".");
    }
    if (!instructions.empty()) {
        sys_parts.push_back(instructions);
    }
    if (has_tools) {
        sys_parts.push_back(render_muse_tool_defs(*tools));
    }
    if (const auto* schema = muse_response_format_schema(body)) {
        sys_parts.push_back("In your final response to the user's latest message the output must adhere to the following json schema: " +
                            muse_esc(muse_json_stringify(*schema)));
    }
    if (muse_ascii_lower(instructions).find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(muse_effort_strength(effort)) + ".");
    }
    sys_parts.push_back(render_muse_valid_recipients(has_tools ? tools : nullptr));

    std::string out;
    out.reserve(2048);
    out += "<|begin_of_text|><|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); i++) {
        if (i > 0) out += "\n\n";
        out += sys_parts[i];
    }
    out += "<|eot|>";

    if (has_msgs) {
        size_t last_user_pos = size_t(-1);
        for (size_t pos = start_pos; pos < order.size(); pos++) {
            const auto* r = msgs->arr[order[pos]].find("role");
            if (r && r->kind == json::Value::Kind::String && r->s == "user") {
                last_user_pos = pos;
            }
        }

        for (size_t pos = start_pos; pos < order.size(); pos++) {
            const auto& m = msgs->arr[order[pos]];
            const auto* rv = m.find("role");
            const std::string role = (rv && rv->kind == json::Value::Kind::String) ? rv->s : "user";
            const bool is_last = (pos + 1 == order.size());
            std::string next_role;
            if (!is_last) {
                const auto* nrv = msgs->arr[order[pos + 1]].find("role");
                next_role = (nrv && nrv->kind == json::Value::Kind::String) ? nrv->s : "user";
            }
            const char* end_token = (!is_last && next_role == role) ? "<|eom|>" : "<|eot|>";

            if (role == "system" || role == "developer") {
                out += "<|start|>";
                out += role;
                out += "<|message|>";
                out += render_muse_content(m.find("content"));
                out += "<|eot|>";
            } else if (role == "user") {
                out += "<|start|>user<|message|>";
                if (muse_is_truthy(m.find("render_timestamp"))) {
                    const auto* ts = m.find("timestamp");
                    if (ts && ts->kind == json::Value::Kind::String && !ts->s.empty()) {
                        out += "[";
                        out += muse_esc_header(ts->s);
                        out += "] ";
                    }
                }
                out += render_muse_content(m.find("content"));
                out += "<|eot|>";
            } else if (role == "tool") {
                const std::string tname = muse_resolve_tool_name(m, &msgs->arr);
                out += "<|start|>tool ";
                out += muse_esc_header(tname);
                out += "<|message|><tool_output name=\"";
                out += muse_esc_attr(tname);
                out += "\">\n";
                out += render_muse_content(m.find("content"));
                out += "\n</tool_output><|eot|>";
            } else if (role == "assistant") {
                std::string reasoning = muse_extract_reasoning(m);
                if (!preserve_thinking && last_user_pos != size_t(-1) && pos < last_user_pos) {
                    reasoning.clear();
                }
                if (!reasoning.empty()) {
                    out += "<|start|>assistant to=self<|message|>";
                    out += muse_esc(reasoning);
                    out += "<|eom|>";
                }
                const std::string body_str = render_muse_content(m.find("content"));
                const auto* tcs = m.find("tool_calls");
                if (tcs && tcs->kind == json::Value::Kind::Array && !tcs->arr.empty()) {
                    if (!body_str.empty()) {
                        out += "<|start|>assistant to=commentary<|message|>";
                        out += body_str;
                        out += "<|eom|>";
                    }
                    for (size_t ti = 0; ti < tcs->arr.size(); ti++) {
                        const auto& tc = tcs->arr[ti];
                        const json::Value* fn = tc.find("function");
                        if (!fn || fn->kind != json::Value::Kind::Object) fn = &tc;
                        const std::string tc_name = muse_str_field(*fn, "name");
                        out += "<|start|>assistant to=";
                        out += muse_esc_header(tc_name);
                        out += "<|message|>";
                        out += render_muse_atem(tc);
                        out += (ti + 1 == tcs->arr.size()) ? end_token : "<|eom|>";
                    }
                } else if (!body_str.empty() || reasoning.empty()) {
                    const auto* rec_v = m.find("recipient");
                    const std::string recipient =
                        (rec_v && rec_v->kind == json::Value::Kind::String && !rec_v->s.empty())
                            ? rec_v->s
                            : "user";
                    bool end_turn = false;
                    if (recipient == "user") {
                        end_turn = true;
                    } else if (recipient == "self" || recipient == "commentary") {
                        end_turn = false;
                    } else if (const auto* etv = m.find("end_turn"); etv && !etv->is_null()) {
                        end_turn = muse_is_truthy(etv);
                    }
                    out += "<|start|>assistant to=";
                    out += muse_esc_header(recipient);
                    out += "<|message|>";
                    out += body_str;
                    out += end_turn ? "<|eot|>" : "<|eom|>";
                }
            }
        }
    }

    out += "<|start|>assistant";
    return out;
}

// ---------------------------------------------------------------------------
// Segmented anti-injection encoder
// ---------------------------------------------------------------------------

inline EncodedChatPrompt encode_muse_chat(const Tokenizer& tok,
                                          const json::Value& body,
                                          const std::string& effort,
                                          bool preserve_thinking = true,
                                          const std::string& current_date = "") {
    static constexpr const char* kCutoffDate = "2026-02-28";

    EncodedChatPrompt res;
    const json::Value* msgs = body.find("messages");
    const json::Value* tools = body.find("tools");
    const bool has_tools = (tools && tools->kind == json::Value::Kind::Array && !tools->arr.empty());
    const bool has_msgs = (msgs && msgs->kind == json::Value::Kind::Array);

    std::string plain;
    plain.reserve(2048);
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
    auto emit_content = [&](const json::Value* content, std::vector<int32_t>& dst, bool replace_re) {
        if (!content || content->is_null()) return;
        if (content->kind == json::Value::Kind::String) {
            std::string s = muse_esc(content->s);
            if (replace_re) s = muse_replace_reasoning_effort(std::move(s));
            plain += s;
            return;
        }
        if (content->kind == json::Value::Kind::Array) {
            for (const auto& part : content->arr) {
                if (part.kind == json::Value::Kind::String) {
                    std::string s = muse_esc(part.s);
                    if (replace_re) s = muse_replace_reasoning_effort(std::move(s));
                    plain += s;
                    continue;
                }
                if (part.kind != json::Value::Kind::Object) continue;
                const auto* tv = part.find("type");
                const std::string pt = (tv && tv->kind == json::Value::Kind::String) ? tv->s : "";
                if (muse_is_image_part(pt)) {
                    emit_ctrl(dst, "<|patch|>");
                } else if (muse_is_video_part(pt)) {
                    emit_ctrl(dst, "<|video|>");
                } else if (muse_is_text_part(pt)) {
                    const auto* txt = part.find("text");
                    if (txt && !txt->is_null()) {
                        std::string raw = (txt->kind == json::Value::Kind::String)
                                              ? txt->s
                                              : muse_scalar_to_string(*txt);
                        std::string s = muse_esc(raw);
                        if (replace_re) s = muse_replace_reasoning_effort(std::move(s));
                        plain += s;
                    }
                }
            }
        }
    };

    std::vector<size_t> order;
    if (has_msgs) order = build_qwen4_msg_order(msgs->arr);

    size_t pos = 0;
    const json::Value* m0_content = nullptr;
    std::string m0_instructions_check;
    bool has_m0_instructions = false;
    if (!order.empty()) {
        const auto& m0 = msgs->arr[order[0]];
        const auto* r0 = m0.find("role");
        if (r0 && r0->kind == json::Value::Kind::String &&
            (r0->s == "system" || r0->s == "developer")) {
            m0_content = m0.find("content");
            has_m0_instructions = muse_content_nonempty(m0_content);
            if (has_m0_instructions) {
                m0_instructions_check = muse_replace_reasoning_effort(render_muse_content(m0_content));
            }
            pos = 1;
        }
    }

    // Initial system block
    emit_ctrl(res.base_ids, "<|begin_of_text|>");
    emit_ctrl(res.base_ids, "<|start|>");
    plain += "system";
    emit_ctrl(res.base_ids, "<|message|>");

    plain += "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: ";
    plain += kCutoffDate;
    plain += ".";
    if (!current_date.empty()) {
        plain += "\n\nCurrent date: ";
        plain += muse_esc_header(current_date);
        plain += ".";
    }
    if (has_m0_instructions) {
        plain += "\n\n";
        emit_content(m0_content, res.base_ids, true);
    }
    if (has_tools) {
        plain += "\n\n";
        plain += render_muse_tool_defs(*tools);
    }
    if (const auto* schema = muse_response_format_schema(body)) {
        plain += "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ";
        plain += muse_esc(muse_json_stringify(*schema));
    }
    if (muse_ascii_lower(m0_instructions_check).find("reasoning strength:") == std::string::npos) {
        plain += "\n\nReasoning strength: ";
        plain += std::to_string(muse_effort_strength(effort));
        plain += ".";
    }
    plain += "\n\n";
    plain += render_muse_valid_recipients(has_tools ? tools : nullptr);
    emit_ctrl(res.base_ids, "<|eot|>");
    flush_plain(res.base_ids);

    if (has_msgs) {
        size_t last_user_pos = size_t(-1);
        for (size_t i = pos; i < order.size(); i++) {
            const auto* r = msgs->arr[order[i]].find("role");
            if (r && r->kind == json::Value::Kind::String && r->s == "user") {
                last_user_pos = i;
            }
        }

        // Additional leading system/developer messages belong to sys_ids.
        while (pos < order.size()) {
            const auto& m = msgs->arr[order[pos]];
            const auto* rv = m.find("role");
            const std::string role = (rv && rv->kind == json::Value::Kind::String) ? rv->s : "user";
            if (role != "system" && role != "developer") break;
            emit_ctrl(res.base_ids, "<|start|>");
            plain += role;
            emit_ctrl(res.base_ids, "<|message|>");
            emit_content(m.find("content"), res.base_ids, false);
            emit_ctrl(res.base_ids, "<|eot|>");
            flush_plain(res.base_ids);
            pos++;
        }
        res.sys_ids = res.base_ids;

        bool checked_learned = false;
        for (; pos < order.size(); pos++) {
            const auto& m = msgs->arr[order[pos]];
            const auto* rv = m.find("role");
            const std::string role = (rv && rv->kind == json::Value::Kind::String) ? rv->s : "user";
            const bool is_last = (pos + 1 == order.size());
            std::string next_role;
            if (!is_last) {
                const auto* nrv = msgs->arr[order[pos + 1]].find("role");
                next_role = (nrv && nrv->kind == json::Value::Kind::String) ? nrv->s : "user";
            }
            const char* end_token = (!is_last && next_role == role) ? "<|eom|>" : "<|eot|>";

            // Proactive static prefix detection in the first non-system message
            // before volatile timestamp markers (verified via is_id_prefix).
            std::vector<int32_t> cand_learned;
            if (!checked_learned) {
                checked_learned = true;
                const auto* cv = m.find("content");
                bool has_ts_prefix = false;
                if (role == "user" && muse_is_truthy(m.find("render_timestamp"))) {
                    const auto* ts = m.find("timestamp");
                    if (ts && ts->kind == json::Value::Kind::String && !ts->s.empty()) {
                        has_ts_prefix = true;
                    }
                }
                if (role != "assistant" && !has_ts_prefix && cv &&
                    cv->kind == json::Value::Kind::String && cv->s.size() > 512) {
                    const std::string& content = cv->s;
                    size_t tpos = std::string::npos;
                    for (const char* pat : {"time-context", "time_context", "current local time", "current time:", "current date:"}) {
                        const size_t p = find_ascii_ci(content, pat, 0);
                        if (p != std::string::npos && (tpos == std::string::npos || p < tpos)) tpos = p;
                    }
                    if (tpos != std::string::npos && tpos > 256) {
                        const size_t nl = content.rfind('\n', tpos);
                        const size_t cut = (nl != std::string::npos && nl > 0) ? nl + 1 : tpos;
                        if (cut > 256) {
                            cand_learned = res.base_ids;
                            tok.encode_append("<|start|>", true, cand_learned);
                            if (role == "tool") {
                                const std::string tname = muse_resolve_tool_name(m, &msgs->arr);
                                tok.encode_append("tool " + muse_esc_header(tname), false, cand_learned);
                                tok.encode_append("<|message|>", true, cand_learned);
                                std::string prefix_payload = "<tool_output name=\"" + muse_esc_attr(tname) + "\">\n";
                                prefix_payload += muse_esc(content.substr(0, cut));
                                tok.encode_append(prefix_payload, false, cand_learned);
                            } else {
                                tok.encode_append(role, false, cand_learned);
                                tok.encode_append("<|message|>", true, cand_learned);
                                tok.encode_append(muse_esc(content.substr(0, cut)), false, cand_learned);
                            }
                        }
                    }
                }
            }

            if (role == "system" || role == "developer") {
                emit_ctrl(res.base_ids, "<|start|>");
                plain += role;
                emit_ctrl(res.base_ids, "<|message|>");
                emit_content(m.find("content"), res.base_ids, false);
                emit_ctrl(res.base_ids, "<|eot|>");
                flush_plain(res.base_ids);
            } else if (role == "user") {
                emit_ctrl(res.base_ids, "<|start|>");
                plain += "user";
                emit_ctrl(res.base_ids, "<|message|>");
                if (muse_is_truthy(m.find("render_timestamp"))) {
                    const auto* ts = m.find("timestamp");
                    if (ts && ts->kind == json::Value::Kind::String && !ts->s.empty()) {
                        plain += "[";
                        plain += muse_esc_header(ts->s);
                        plain += "] ";
                    }
                }
                emit_content(m.find("content"), res.base_ids, false);
                emit_ctrl(res.base_ids, "<|eot|>");
                flush_plain(res.base_ids);
            } else if (role == "tool") {
                const std::string tname = muse_resolve_tool_name(m, &msgs->arr);
                emit_ctrl(res.base_ids, "<|start|>");
                plain += "tool ";
                plain += muse_esc_header(tname);
                emit_ctrl(res.base_ids, "<|message|>");
                plain += "<tool_output name=\"";
                plain += muse_esc_attr(tname);
                plain += "\">\n";
                emit_content(m.find("content"), res.base_ids, false);
                plain += "\n</tool_output>";
                emit_ctrl(res.base_ids, "<|eot|>");
                flush_plain(res.base_ids);
            } else if (role == "assistant") {
                std::string reasoning = muse_extract_reasoning(m);
                if (!preserve_thinking && last_user_pos != size_t(-1) && pos < last_user_pos) {
                    reasoning.clear();
                }
                if (!reasoning.empty()) {
                    emit_ctrl(res.base_ids, "<|start|>");
                    plain += "assistant to=self";
                    emit_ctrl(res.base_ids, "<|message|>");
                    plain += muse_esc(reasoning);
                    emit_ctrl(res.base_ids, "<|eom|>");
                    flush_plain(res.base_ids);
                }
                const bool has_body = muse_content_nonempty(m.find("content"));
                const auto* tcs = m.find("tool_calls");
                if (tcs && tcs->kind == json::Value::Kind::Array && !tcs->arr.empty()) {
                    if (has_body) {
                        emit_ctrl(res.base_ids, "<|start|>");
                        plain += "assistant to=commentary";
                        emit_ctrl(res.base_ids, "<|message|>");
                        emit_content(m.find("content"), res.base_ids, false);
                        emit_ctrl(res.base_ids, "<|eom|>");
                        flush_plain(res.base_ids);
                    }
                    for (size_t ti = 0; ti < tcs->arr.size(); ti++) {
                        const auto& tc = tcs->arr[ti];
                        const json::Value* fn = tc.find("function");
                        if (!fn || fn->kind != json::Value::Kind::Object) fn = &tc;
                        const std::string tc_name = muse_str_field(*fn, "name");
                        emit_ctrl(res.base_ids, "<|start|>");
                        plain += "assistant to=";
                        plain += muse_esc_header(tc_name);
                        emit_ctrl(res.base_ids, "<|message|>");
                        plain += render_muse_atem(tc);
                        emit_ctrl(res.base_ids, (ti + 1 == tcs->arr.size()) ? end_token : "<|eom|>");
                        flush_plain(res.base_ids);
                    }
                } else if (has_body || reasoning.empty()) {
                    const auto* rec_v = m.find("recipient");
                    const std::string recipient =
                        (rec_v && rec_v->kind == json::Value::Kind::String && !rec_v->s.empty())
                            ? rec_v->s
                            : "user";
                    bool end_turn = false;
                    if (recipient == "user") {
                        end_turn = true;
                    } else if (recipient == "self" || recipient == "commentary") {
                        end_turn = false;
                    } else if (const auto* etv = m.find("end_turn"); etv && !etv->is_null()) {
                        end_turn = muse_is_truthy(etv);
                    }
                    emit_ctrl(res.base_ids, "<|start|>");
                    plain += "assistant to=";
                    plain += muse_esc_header(recipient);
                    emit_ctrl(res.base_ids, "<|message|>");
                    emit_content(m.find("content"), res.base_ids, false);
                    emit_ctrl(res.base_ids, end_turn ? "<|eot|>" : "<|eom|>");
                    flush_plain(res.base_ids);
                }
            }

            if (cand_learned.size() >= res.sys_ids.size() + 256 &&
                is_id_prefix(cand_learned, res.base_ids)) {
                res.learned_target_ids = std::move(cand_learned);
            }
        }
    } else {
        res.sys_ids = res.base_ids;
    }

    // base_ids ends strictly at the last historical <|eot|> or <|eom|>.
    // tail_ids holds the generation prompt <|start|>assistant.
    tok.encode_append("<|start|>", true, res.tail_ids);
    tok.encode_append("assistant", false, res.tail_ids);
    return res;
}

// ---------------------------------------------------------------------------
// Schema lookup (supporting both flat and namespace tools) and ATEM parser
// ---------------------------------------------------------------------------

inline ParamSchemaTypes lookup_muse_param_schema_types(const json::Value* tools,
                                                       const std::string& fn_name,
                                                       const std::string& param_name) {
    ParamSchemaTypes res = lookup_param_schema_types(tools, fn_name, param_name);
    if (res.known || !tools || tools->kind != json::Value::Kind::Array) return res;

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
        const auto* ty = t.find("type");
        if (!ty || ty->kind != json::Value::Kind::String || ty->s != "namespace") continue;
        const std::string ns_name = muse_str_field(t, "name");
        const auto* mv = t.find("tools");
        if (!mv || mv->kind != json::Value::Kind::Array) continue;
        for (const auto& m : mv->arr) {
            if (m.kind != json::Value::Kind::Object) continue;
            const json::Value* mfn = m.find("function");
            if (!mfn || mfn->kind != json::Value::Kind::Object) mfn = &m;
            if (ns_name + "." + muse_str_field(*mfn, "name") != fn_name) continue;
            const auto* params = mfn->find("parameters");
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
    }
    return res;
}

inline size_t muse_find_tag_end(const std::string& s, size_t start) {
    char quote = 0;
    for (size_t i = start; i < s.size(); i++) {
        const char c = s[i];
        if (quote != 0) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            return i;
        }
    }
    return std::string::npos;
}

inline std::string muse_find_attr(const std::string& open_tag, const char* attr_name) {
    const size_t alen = std::strlen(attr_name);
    const size_t n = open_tag.size();
    size_t i = 0;
    // Skip leading '<tagname'
    while (i < n && open_tag[i] != '<') i++;
    if (i < n && open_tag[i] == '<') i++;
    while (i < n && !muse_is_ascii_ws(open_tag[i]) && open_tag[i] != '>' && open_tag[i] != '/') i++;

    while (i < n) {
        while (i < n && muse_is_ascii_ws(open_tag[i])) i++;
        if (i >= n || open_tag[i] == '>' || open_tag[i] == '/') break;
        const size_t name_start = i;
        while (i < n && !muse_is_ascii_ws(open_tag[i]) && open_tag[i] != '=' &&
               open_tag[i] != '>' && open_tag[i] != '/') {
            i++;
        }
        const size_t name_len = i - name_start;
        while (i < n && muse_is_ascii_ws(open_tag[i])) i++;
        if (i < n && open_tag[i] == '=') {
            i++;
            while (i < n && muse_is_ascii_ws(open_tag[i])) i++;
            std::string val;
            if (i < n && (open_tag[i] == '"' || open_tag[i] == '\'')) {
                const char q = open_tag[i++];
                const size_t val_start = i;
                while (i < n && open_tag[i] != q) i++;
                if (i >= n) return {};
                val = open_tag.substr(val_start, i - val_start);
                i++;  // consume closing quote
            } else {
                const size_t val_start = i;
                while (i < n && !muse_is_ascii_ws(open_tag[i]) && open_tag[i] != '>' && open_tag[i] != '/') i++;
                val = open_tag.substr(val_start, i - val_start);
            }
            if (name_len == alen && std::memcmp(open_tag.data() + name_start, attr_name, alen) == 0) {
                return muse_unescape_attr(val);
            }
        }
    }
    return {};
}

inline std::string muse_coerce_param_json(const std::string& pval,
                                          const ParamSchemaTypes& st) {
    const std::string ptrim = trim_ascii_ws(pval);
    if (st.known) {
        if (st.allow_null && ptrim == "null") {
            return "null";
        }
        if (st.allow_string && !st.allow_non_string()) {
            return muse_json_str(pval);
        }
        if (st.allow_boolean && (ptrim == "true" || ptrim == "false")) {
            return ptrim;
        }
        if ((st.allow_integer || st.allow_number) && !ptrim.empty()) {
            try {
                const auto jv = json::parse(ptrim);
                if (jv.kind == json::Value::Kind::Int ||
                    (st.allow_number && jv.kind == json::Value::Kind::Double)) {
                    return ptrim;
                }
            } catch (...) {}
        }
        if ((st.allow_array || st.allow_object) && !ptrim.empty()) {
            try {
                const auto jv = json::parse(ptrim);
                if ((st.allow_array && jv.kind == json::Value::Kind::Array) ||
                    (st.allow_object && jv.kind == json::Value::Kind::Object)) {
                    return ptrim;
                }
            } catch (...) {}
        }
        return muse_json_str(pval);
    }

    if (!ptrim.empty() && (ptrim[0] == '{' || ptrim[0] == '[' ||
                           ptrim == "true" || ptrim == "false" || ptrim == "null")) {
        try {
            (void)json::parse(ptrim);
            return ptrim;
        } catch (...) {}
    }
    return muse_json_str(pval);
}

inline void muse_parse_atem_calls(const std::string& body,
                                  const std::string& fallback_name,
                                  const json::Value* tools,
                                  int& call_num,
                                  std::vector<ToolCall>& out_calls,
                                  std::string* residual_text = nullptr) {
    static constexpr const char* kFcOpen = "<atem:function_calls>";
    static constexpr const char* kFcClose = "</atem:function_calls>";
    static constexpr const char* kInvOpen = "<atem:invoke";
    static constexpr const char* kInvClose = "</atem:invoke>";
    static constexpr const char* kParamOpen = "<atem:parameter";
    static constexpr const char* kParamClose = "</atem:parameter>";
    static constexpr size_t kFcOpenLen = 21;
    static constexpr size_t kFcCloseLen = 22;
    static constexpr size_t kInvOpenLen = 12;
    static constexpr size_t kInvCloseLen = 14;
    static constexpr size_t kParamOpenLen = 15;
    static constexpr size_t kParamCloseLen = 17;

    size_t pos = 0;
    while (true) {
        const size_t fc_start = body.find(kFcOpen, pos);
        if (fc_start == std::string::npos) {
            if (residual_text) *residual_text += body.substr(pos);
            break;
        }
        if (residual_text) *residual_text += body.substr(pos, fc_start - pos);
        const size_t content_start = fc_start + kFcOpenLen;
        const size_t fc_end = body.find(kFcClose, content_start);
        std::string fc_block;
        size_t next_pos = body.size();
        if (fc_end != std::string::npos) {
            fc_block = body.substr(content_start, fc_end - content_start);
            next_pos = fc_end + kFcCloseLen;
        } else {
            fc_block = body.substr(content_start);
            if (fc_block.find(kInvClose) == std::string::npos) break;
        }

        size_t icur = 0;
        while (true) {
            const size_t inv_pos = fc_block.find(kInvOpen, icur);
            if (inv_pos == std::string::npos) break;
            const size_t after_tag = inv_pos + kInvOpenLen;
            if (after_tag < fc_block.size() &&
                !muse_is_ascii_ws(fc_block[after_tag]) && fc_block[after_tag] != '>') {
                icur = after_tag;
                continue;
            }
            const size_t inv_gt = muse_find_tag_end(fc_block, after_tag);
            if (inv_gt == std::string::npos) break;
            const size_t inv_close = fc_block.find(kInvClose, inv_gt + 1);
            if (inv_close == std::string::npos) break;

            const std::string open_tag = fc_block.substr(inv_pos, inv_gt - inv_pos + 1);
            std::string name = muse_find_attr(open_tag, "name");
            if (name.empty()) name = fallback_name;

            const std::string inv_body = fc_block.substr(inv_gt + 1, inv_close - (inv_gt + 1));
            std::string args = "{";
            bool first = true;
            size_t pcur = 0;
            while (true) {
                const size_t ps = inv_body.find(kParamOpen, pcur);
                if (ps == std::string::npos) break;
                const size_t p_after = ps + kParamOpenLen;
                if (p_after < inv_body.size() &&
                    !muse_is_ascii_ws(inv_body[p_after]) && inv_body[p_after] != '>') {
                    pcur = p_after;
                    continue;
                }
                const size_t pgt = muse_find_tag_end(inv_body, p_after);
                if (pgt == std::string::npos) break;
                const size_t pe = inv_body.find(kParamClose, pgt + 1);
                if (pe == std::string::npos) break;

                const std::string p_open_tag = inv_body.substr(ps, pgt - ps + 1);
                const std::string pname = muse_find_attr(p_open_tag, "name");
                // Preserve exact string spaces and newlines per template contract.
                const std::string pval = inv_body.substr(pgt + 1, pe - (pgt + 1));
                if (!pname.empty()) {
                    if (!first) args += ",";
                    first = false;
                    args += muse_json_str(pname);
                    args += ":";
                    const ParamSchemaTypes st = lookup_muse_param_schema_types(tools, name, pname);
                    args += muse_coerce_param_json(pval, st);
                }
                pcur = pe + kParamCloseLen;
            }
            args += "}";

            if (!name.empty()) {
                ToolCall tc;
                tc.id = "call_" + std::to_string(++call_num);
                tc.name = std::move(name);
                tc.arguments_json = std::move(args);
                out_calls.push_back(std::move(tc));
            }
            icur = inv_close + kInvCloseLen;
        }
        pos = next_pos;
    }
}

// ---------------------------------------------------------------------------
// Reply parser
// ---------------------------------------------------------------------------

inline std::string muse_parse_recipient_header(const std::string& raw_header) {
    std::string hdr = trim_ascii_ws(raw_header);
    if (hdr.size() >= 9 && hdr.compare(0, 9, "assistant") == 0 &&
        (hdr.size() == 9 || muse_is_ascii_ws(hdr[9]))) {
        hdr = trim_ascii_ws(hdr.substr(9));
    }
    if (hdr.size() >= 3 && hdr.compare(0, 3, "to=") == 0) {
        return trim_ascii_ws(hdr.substr(3));
    }
    return {};
}

inline ParsedReply parse_muse_reply(const std::string& raw, const json::Value* tools = nullptr) {
    static constexpr const char* kStartTok = "<|start|>";
    static constexpr const char* kMsgTok = "<|message|>";
    static constexpr const char* kEomTok = "<|eom|>";
    static constexpr const char* kEotTok = "<|eot|>";
    static constexpr const char* kEndTextTok = "<|end_of_text|>";
    static constexpr size_t kStartLen = 9;
    static constexpr size_t kMsgLen = 11;
    static constexpr size_t kEomLen = 7;
    static constexpr size_t kEotLen = 7;
    static constexpr size_t kEndTextLen = 15;

    ParsedReply r;
    if (raw.empty()) return r;

    auto skip_ws = [&](size_t& p) {
        while (p < raw.size() && muse_is_ascii_ws(raw[p])) p++;
    };
    auto append_reasoning = [&](const std::string& text) {
        if (text.empty()) return;
        if (!r.reasoning.empty()) r.reasoning += "\n\n";
        r.reasoning += text;
    };
    auto append_content = [&](const std::string& text) {
        if (text.empty()) return;
        if (!r.content.empty() && r.content.back() != '\n') r.content += '\n';
        r.content += text;
    };

    size_t pos = 0;
    bool parsed_any_header = false;
    int call_num = 0;

    while (pos < raw.size()) {
        skip_ws(pos);
        if (pos >= raw.size()) break;

        size_t hdr_start = pos;
        if (raw.compare(hdr_start, kStartLen, kStartTok) == 0) {
            hdr_start += kStartLen;
            skip_ws(hdr_start);
        } else if (parsed_any_header &&
                   raw.compare(hdr_start, 3, "to=") != 0 &&
                   !(raw.compare(hdr_start, 9, "assistant") == 0 &&
                     hdr_start + 9 < raw.size() && muse_is_ascii_ws(raw[hdr_start + 9]))) {
            const size_t next_start = raw.find(kStartTok, hdr_start);
            if (next_start == std::string::npos) break;
            hdr_start = next_start + kStartLen;
            skip_ws(hdr_start);
        }

        const size_t msg_pos = raw.find(kMsgTok, hdr_start);
        if (msg_pos == std::string::npos) break;
        const std::string raw_hdr = raw.substr(hdr_start, msg_pos - hdr_start);
        if (raw_hdr.size() > 128 || raw_hdr.find('\n') != std::string::npos ||
            raw_hdr.find('\r') != std::string::npos) {
            break;
        }
        const std::string recipient = muse_parse_recipient_header(raw_hdr);
        if (recipient.empty()) break;

        parsed_any_header = true;
        const size_t body_start = msg_pos + kMsgLen;

        // Find the earliest message boundary marker after <|message|>.
        size_t body_end = raw.size();
        int match_kind = 0;  // 0=eof, 1=eom, 2=eot, 3=end_of_text, 4=start
        auto consider = [&](const char* tok, int kind) {
            const size_t p = raw.find(tok, body_start);
            if (p != std::string::npos && p < body_end) {
                body_end = p;
                match_kind = kind;
            }
        };
        consider(kEomTok, 1);
        consider(kEotTok, 2);
        consider(kEndTextTok, 3);
        consider(kStartTok, 4);

        const std::string body = raw.substr(body_start, body_end - body_start);
        if (recipient == "self") {
            append_reasoning(body);
        } else if (recipient == "commentary" || recipient == "user") {
            if (body.find("<atem:function_calls>") != std::string::npos) {
                std::string residual;
                muse_parse_atem_calls(body, "", tools, call_num, r.tool_calls, &residual);
                append_content(residual);
            } else {
                append_content(body);
            }
        } else {
            if (body.find("<atem:function_calls>") != std::string::npos) {
                muse_parse_atem_calls(body, recipient, tools, call_num, r.tool_calls, nullptr);
            }
        }

        if (match_kind == 1) {
            pos = body_end + kEomLen;
        } else if (match_kind == 2) {
            pos = body_end + kEotLen;
            break;
        } else if (match_kind == 3) {
            pos = body_end + kEndTextLen;
            break;
        } else if (match_kind == 4) {
            pos = body_end;
        } else {
            break;
        }
    }

    if (!parsed_any_header) {
        r.content = raw;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Token-by-token streaming SSE state machine
// ---------------------------------------------------------------------------

struct MuseStreamDelta {
    std::string reasoning_delta;
    std::string content_delta;
    bool in_tool_call = false;
    bool stop_turn = false;
};

struct MuseStreamParser {
    enum class State {
        Header,
        Self,
        Commentary,
        User,
        ToolCall,
        AwaitNextStart,
        Stopped
    };

    // Configuration fields (aggregate-initializable).
    int32_t start_id = -1;
    int32_t message_id = -1;
    int32_t eom_id = -1;
    int32_t eot_id = -1;
    bool disable_tools = false;
    int32_t end_of_text_id = -1;

    // Runtime state.
    State state = State::Header;
    std::string header_buf;
    std::string current_recipient;
    std::string raw_output;
    bool wrote_self_block = false;
    bool current_block_wrote_self = false;
    bool wrote_content_block = false;
    bool current_block_wrote_content = false;
    bool prev_content_ended_nl = true;

    void reset() {
        state = State::Header;
        header_buf.clear();
        current_recipient.clear();
        raw_output.clear();
        wrote_self_block = false;
        current_block_wrote_self = false;
        wrote_content_block = false;
        current_block_wrote_content = false;
        prev_content_ended_nl = true;
    }

    MuseStreamDelta feed(int32_t token_id, const std::string& piece) {
        MuseStreamDelta delta;
        if (state == State::Stopped) {
            delta.stop_turn = true;
            return delta;
        }

        // Handle explicit special token IDs first.
        if (token_id >= 0 && token_id == eot_id) {
            raw_output += "<|eot|>";
            state = State::Stopped;
            delta.stop_turn = true;
            return delta;
        }
        if (token_id >= 0 && token_id == end_of_text_id) {
            raw_output += "<|end_of_text|>";
            state = State::Stopped;
            delta.stop_turn = true;
            return delta;
        }
        if (token_id >= 0 && token_id == eom_id) {
            raw_output += "<|eom|>";
            header_buf.clear();
            current_recipient.clear();
            state = State::AwaitNextStart;
            return delta;
        }
        if (token_id >= 0 && token_id == start_id) {
            raw_output += "<|start|>";
            header_buf.clear();
            current_recipient.clear();
            state = State::Header;
            return delta;
        }
        if (token_id >= 0 && token_id == message_id) {
            raw_output += "<|message|>";
            if (state == State::Header) {
                enter_body(header_buf);
                header_buf.clear();
            }
            delta.in_tool_call = (state == State::ToolCall);
            return delta;
        }

        raw_output += piece;
        feed_text(piece, delta);
        if (!delta.stop_turn && state == State::ToolCall) {
            delta.in_tool_call = true;
        }
        return delta;
    }

private:
    void enter_body(const std::string& raw_hdr) {
        current_recipient = muse_parse_recipient_header(raw_hdr);
        if (current_recipient == "self") {
            state = State::Self;
            current_block_wrote_self = false;
        } else if (current_recipient == "commentary") {
            state = State::Commentary;
            current_block_wrote_content = false;
        } else if (current_recipient == "user") {
            state = State::User;
            current_block_wrote_content = false;
        } else if (!disable_tools && !current_recipient.empty()) {
            state = State::ToolCall;
        } else {
            state = State::User;
            current_block_wrote_content = false;
        }
    }

    void emit_body_text(const std::string& text, MuseStreamDelta& delta) {
        if (text.empty()) return;
        if (state == State::Self) {
            if (!current_block_wrote_self && wrote_self_block) {
                delta.reasoning_delta += "\n\n";
            }
            delta.reasoning_delta += text;
            wrote_self_block = true;
            current_block_wrote_self = true;
        } else if (state == State::Commentary || state == State::User) {
            if (!current_block_wrote_content && wrote_content_block && !prev_content_ended_nl) {
                delta.content_delta += '\n';
            }
            delta.content_delta += text;
            wrote_content_block = true;
            current_block_wrote_content = true;
            prev_content_ended_nl = (text.back() == '\n');
        }
    }

    void feed_text(const std::string& text, MuseStreamDelta& delta) {
        static constexpr const char* kStartTok = "<|start|>";
        static constexpr const char* kMsgTok = "<|message|>";
        static constexpr const char* kEomTok = "<|eom|>";
        static constexpr const char* kEotTok = "<|eot|>";
        static constexpr const char* kEndTextTok = "<|end_of_text|>";
        static constexpr size_t kStartLen = 9;
        static constexpr size_t kMsgLen = 11;
        static constexpr size_t kEomLen = 7;
        static constexpr size_t kEotLen = 7;
        static constexpr size_t kEndTextLen = 15;
        static constexpr size_t kMaxHeaderBytes = 128;

        size_t pos = 0;
        while (pos < text.size() && state != State::Stopped) {
            // Find the earliest literal control marker in text[pos..].
            size_t hit = std::string::npos;
            int kind = 0;  // 1=start, 2=eom, 3=eot, 4=end_of_text, 5=message (Header only)
            auto consider = [&](const char* tok, int k) {
                const size_t p = text.find(tok, pos);
                if (p != std::string::npos && (hit == std::string::npos || p < hit)) {
                    hit = p;
                    kind = k;
                }
            };
            consider(kStartTok, 1);
            consider(kEomTok, 2);
            consider(kEotTok, 3);
            consider(kEndTextTok, 4);
            if (state == State::Header) consider(kMsgTok, 5);

            const std::string chunk = (hit == std::string::npos)
                                          ? text.substr(pos)
                                          : text.substr(pos, hit - pos);
            if (!chunk.empty()) {
                if (state == State::Header) {
                    header_buf += chunk;
                    const size_t hm = header_buf.find(kMsgTok);
                    if (hm != std::string::npos) {
                        const std::string hdr = header_buf.substr(0, hm);
                        const std::string rest = header_buf.substr(hm + kMsgLen);
                        header_buf.clear();
                        enter_body(hdr);
                        if (!rest.empty()) feed_text(rest, delta);
                    } else if (header_buf.size() > kMaxHeaderBytes) {
                        // Malformed output without <|message|>: flush and stream as user content.
                        delta.content_delta += header_buf;
                        wrote_content_block = true;
                        current_block_wrote_content = true;
                        prev_content_ended_nl = (header_buf.back() == '\n');
                        header_buf.clear();
                        state = State::User;
                    }
                } else if (state == State::Self || state == State::Commentary || state == State::User) {
                    emit_body_text(chunk, delta);
                }
            }

            if (hit == std::string::npos) break;

            if (kind == 1) {
                header_buf.clear();
                current_recipient.clear();
                state = State::Header;
                pos = hit + kStartLen;
            } else if (kind == 2) {
                header_buf.clear();
                current_recipient.clear();
                state = State::AwaitNextStart;
                pos = hit + kEomLen;
            } else if (kind == 3) {
                header_buf.clear();
                current_recipient.clear();
                state = State::Stopped;
                delta.stop_turn = true;
                pos = hit + kEotLen;
            } else if (kind == 4) {
                header_buf.clear();
                current_recipient.clear();
                state = State::Stopped;
                delta.stop_turn = true;
                pos = hit + kEndTextLen;
            } else if (kind == 5) {
                const std::string hdr = header_buf;
                header_buf.clear();
                enter_body(hdr);
                pos = hit + kMsgLen;
            }
        }
    }
};

}  // namespace f8
