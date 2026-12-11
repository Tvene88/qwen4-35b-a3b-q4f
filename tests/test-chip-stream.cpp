// chip sidecar: the Anthropic stream that llama-server builds around chip runs must be a valid event sequence
// (a strict client rejects the whole reply otherwise, e.g. "upstream stream did not complete a valid message").
//   test-chip-stream [template.jinja ...]   (default: models/templates/Qwen3.5-4B.jinja)
//
// Each case feeds a generated text in small chunks through task_result_state, the way server-context does
// (one partial result per token, then the final result), converts every result with the Anthropic converters and
// checks the events with a strict stream validator's rules: one message_start, a block is started once, deltas and stops go
// to open blocks, nothing is open at message_stop. It also checks the chip attestation field of the final result.

#include "chat.h"
#include "server-chip.h"
#include "server-chat.h"
#include "server-schema.h"
#include "server-task.h"

#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const std::string & what) {
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    n_fail += !ok;
}

static common_chat_tool tool(const std::string & name, const std::string & arg) {
    return { name, "test tool " + name,
        "{\"type\":\"object\",\"properties\":{\"" + arg + "\":{\"type\":\"string\"}},\"required\":[\"" + arg + "\"]}" };
}

// a strict Anthropic-stream validator's rules; empty = valid
static std::vector<std::string> check_events(const std::vector<json> & events) {
    std::vector<std::string> bad;
    bool started = false, stopped = false;
    std::set<int> open;
    for (size_t i = 0; i < events.size(); i++) {
        const json & d = events[i].at("data");
        const std::string t = d.value("type", "");
        const std::string at = std::to_string(i) + ": " + t;
        if (stopped) {
            bad.push_back(at + " after message_stop");
        }
        if (t == "message_start") {
            if (started) {
                bad.push_back(at + " twice");
            }
            started = true;
        } else if (t == "content_block_start") {
            const int idx = d.value("index", -1);
            if (!started || idx < 0 || open.count(idx)) {
                bad.push_back(at + " index " + std::to_string(idx) + " already open");
            }
            open.insert(idx);
        } else if (t == "content_block_delta") {
            const int idx = d.value("index", -1);
            if (!open.count(idx)) {
                bad.push_back(at + " to block " + std::to_string(idx) + " that is not open");
            }
        } else if (t == "content_block_stop") {
            const int idx = d.value("index", -1);
            if (!open.erase(idx)) {
                bad.push_back(at + " of block " + std::to_string(idx) + " that is not open");
            }
        } else if (t == "message_stop") {
            if (!started || !open.empty()) {
                bad.push_back(at + " with " + std::to_string(open.size()) + " block(s) open");
            }
            stopped = true;
        }
    }
    if (!stopped) {
        bad.push_back("no message_stop");
    }
    return bad;
}

struct run_out {
    std::vector<json> events;
    json              final_json;
    std::string       text;     // all text deltas
    std::string       thinking; // all thinking deltas
    std::string       final_delta; // text / thinking the final result carried
};

static run_out run(const common_chat_templates * tmpls, bool think, bool stream, const std::vector<std::string> & chunks,
                   const std::vector<server_chip_run> & runs = {}) {
    common_chat_templates_inputs in;
    common_chat_msg user;
    user.role    = "user";
    user.content = "compute";
    in.messages  = { user };
    in.tools     = { tool("calc", "expression"), tool("logic", "problem"), tool("Bash", "command") };
    in.enable_thinking  = think;
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    in.inline_tools     = { "calc", "logic", "recall", "hop", "get", "self", "remember", "forget" };

    task_result_state state(common_chat_session(tmpls, nullptr, in));
    run_out out;
    int n = 0;
    std::string all;
    for (const auto & c : chunks) {
        all += c;
        if (!stream) {
            continue;
        }
        server_task_result_cmpl_partial p;
        p.content               = common_chat_input(c);
        p.n_decoded             = ++n;
        p.n_prompt_tokens       = 10;
        p.n_prompt_tokens_cache = 0;
        p.post_sampling_probs   = false;
        p.res_type              = TASK_RESPONSE_TYPE_ANTHROPIC;
        p.update(state);
        json j = p.to_json();
        if (j.is_array()) {
            for (auto & e : j) {
                out.events.push_back(e);
            }
        }
    }
    server_task_result_cmpl_final f;
    f.content               = stream ? common_chat_input() : common_chat_input(all);
    f.stream                = stream;
    f.include_usage         = false;
    f.truncated             = false;
    f.n_decoded             = n;
    f.n_prompt_tokens       = 10;
    f.n_prompt_tokens_cache = 0;
    f.n_tokens_cached       = 0;
    f.has_new_line          = true;
    f.stop                  = STOP_TYPE_EOS;
    f.post_sampling_probs   = false;
    f.res_type              = TASK_RESPONSE_TYPE_ANTHROPIC;
    f.chip_runs             = runs;
    f.chip_attest           = true;
    f.update(state);
    json j = f.to_json();
    if (stream) {
        for (auto & e : j) {
            out.events.push_back(e);
            // what only the final parse released (held back by the partial parser)
            const json & d = e.at("data");
            if (d.value("type", "") == "content_block_delta" && (d.at("delta").contains("text") || d.at("delta").contains("thinking"))) {
                out.final_delta += d.at("delta").value("text", "") + d.at("delta").value("thinking", "");
            }
        }
    } else {
        out.final_json = j;
    }
    for (const auto & e : out.events) {
        const json & d = e.at("data");
        if (d.value("type", "") == "content_block_delta") {
            const json & dl = d.at("delta");
            out.text     += dl.value("text", "");
            out.thinking += dl.value("thinking", "");
        }
    }
    return out;
}

// split like a tokenizer would, roughly: every 3 bytes, and the special tags whole
static std::vector<std::string> chunks_of(const std::string & s) {
    static const std::vector<std::string> specials = { "<tool_call>", "</tool_call>", "<think>", "</think>" };
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        bool sp = false;
        for (const auto & t : specials) {
            if (s.compare(i, t.size(), t) == 0) {
                out.push_back(t);
                i += t.size();
                sp = true;
                break;
            }
        }
        if (sp) {
            continue;
        }
        size_t n = 1;
        while (n < 3 && i + n < s.size() && s[i + n] != '<') {
            n++;
        }
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

int main(int argc, char ** argv) {
    common_params config;
    config.chip_enabled = true;
    config.chip_tools = {"logic", "calc"};
    config.chip_max_calls = 40;
    config.chip_min_text = 16;
    const auto unscoped = server_chip_request_policy(json::object(), config);
    check(unscoped.allows("calc") && !unscoped.finalize(40) && unscoped.min_text == 16, "raw completion defaults retained");
    const auto scoped = server_chip_request_policy(json::parse(R"({"extra_params":{"chip_tools":["logic"],"chip_final_after_calls":2,"chip_min_text":0}})"), config);
    check(scoped.allows("logic") && !scoped.allows("calc") && !scoped.finalize(1) && scoped.finalize(2) && scoped.min_text == 0,
          "two attempted calls enable final text; repeated or erroneous calls consume the same budget");
    check(server_chip_request_policy(json::parse(R"({"chip_tools":[]})"),config).tools.empty(), "explicit empty scoped tools disable the native hook");
    check(!server_chip_request_policy(json::parse(R"({"chip_tools":["absent"]})"),config).allows("absent"), "request cannot expand process tools");
    {
        // Reproduce a two-call run where the model prefers EOG immediately after the second receipt.
        // If final-text admission re-enables EOG early, this returns an empty answer.
        const auto budget = server_chip_request_policy(json::parse(R"({"chip_final_after_calls":2})"), config);
        server_chip_continuation phase;
        const std::vector<llama_token> ends{0, 1};
        constexpr llama_token tool_start = 2, answer = 3;
        auto next_token = [&]() {
            std::vector<float> logits{10, 9, 8, 7};
            phase.mask_logits(logits.data(), ends, tool_start);
            return static_cast<llama_token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        };
        phase.after_echo(budget, 1);
        check(!phase.final_text && next_token() == tool_start, "intermediate receipt keeps tool calls available");
        for (int i = 0; i < budget.min_text; ++i) phase.sampled();
        phase.after_echo(budget, 2);
        int generated = 0;
        for (; generated <= budget.min_text && next_token() == answer; ++generated) phase.sampled();
        check(phase.final_text && generated == budget.min_text && next_token() == ends.front(),
              "second receipt keeps preferred EOG and tool opener masked for all 16 continuation tokens, then allows EOG");
        phase.after_echo(scoped, 2);
        check(phase.final_text && !phase.masks_eog() && next_token() == ends.front(),
              "explicit minimum zero lets a final reply end immediately");
    }
    auto rejects = [&](const json & bad) {
        try { (void) server_chip_request_policy(bad, config); }
        catch (const std::invalid_argument &) { return true; }
        return false;
    };
    for (const auto & bad : json::parse(R"([{"chip_tools":null},{"chip_tools":"calc"},{"chip_tools":[4]},{"chip_tools":[""]},{"chip_tools":[],"chip_final_after_calls":1},{"chip_final_after_calls":0},{"chip_final_after_calls":-1},{"chip_final_after_calls":41},{"chip_final_after_calls":1.5},{"chip_final_after_calls":18446744073709551615},{"chip_min_text":17},{"chip_min_text":-2},{"chip_min_text":true}])")) {
        check(rejects(bad), "malformed policy rejected: " + bad.dump());
    }
    for (const std::string tag : { "<tool_call>", "<function=" }) {
        for (size_t cut = 0; cut < tag.size(); ++cut) {
            check(server_chip_final_opener("result" + tag.substr(0,cut),6,tag.substr(cut)), "post-budget fragmented tag rejected: " + tag + " at " + std::to_string(cut));
        }
    }
    check(!server_chip_final_opener("= <tool_call>", 13, "The result is 4."), "forced echo bytes never trigger final-text guard");
    check(!server_chip_final_opener("42", 0, " < 43."), "ordinary text remains available after all calls");
    std::vector<std::string> paths;
    for (int i = 1; i < argc; i++) {
        paths.push_back(argv[i]);
    }
    if (paths.empty()) {
        paths.push_back("models/templates/Qwen3.5-4B.jinja");
    }

    const std::string calc  = "<tool_call>\n<function=calc>\n<parameter=expression>\n2^64 - 1\n</parameter>\n</function>\n</tool_call>";
    const std::string logic = "<tool_call>\n<function=logic>\n<parameter=problem>\nint x,y in 2..142; x*y==143; x<=y; check\n</parameter>\n</function>\n</tool_call>";
    const std::string e1    = "\n= 18446744073709551615\n";
    const std::string e2    = "\n= sat x=11 y=13\n";

    struct tcase {
        const char * name;
        bool         think;
        std::string  gen;
    };
    const std::vector<tcase> cases = {
        { "content, ends with a sentence",                false, calc + e1 + "So it is 18446744073709551615." },
        { "content, ends right after the echo",           false, calc + e1 + logic + e2 },
        { "thinking closed, content ends after the echo", true,  "Let me compute.\n</think>\n\n" + calc + e1 + logic + e2 },
        { "thinking never closed, calls inside it",       true,  "Let me compute. " + calc + e1 + "Now factor. " + logic + e2 },
        { "thinking closed after the calls",              true,  "Let me compute. " + calc + e1 + "ok\n</think>\n\nBoth done." },
        { "thinking, one call in it, one after",          true,  "Compute. " + calc + e1 + "</think>\n\n" + logic + e2 },
        { "content, model writes its own = line",         false, calc + e1 + "\n= 11 * 13\n" },
    };

    for (const auto & path : paths) {
        std::ifstream f(path);
        if (!f) {
            fprintf(stderr, "cannot read %s\n", path.c_str());
            return 2;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        auto tmpls = common_chat_templates_init(nullptr, ss.str(), "", "<|im_end|>");
        printf("template %s\n", path.c_str());

        server_chat_params options{};
        options.use_jinja = true;
        options.enable_thinking = false;
        options.tmpls = common_chat_templates_init(nullptr, ss.str(), "", "<|im_end|>");
        options.inline_tools = config.chip_tools;
        auto fixture_task = [&](json native) {
            // Building a reasoning sampler needs an actual model vocabulary. This test supplies only the template.
            for (const char * key : {"reasoning_budget_start_tag", "reasoning_budget_end_tags", "reasoning_budget_message"}) native.erase(key);
            return server_schema::eval_llama_cmpl_schema(nullptr, config, {}, native);
        };
        const json request = json::parse(R"({"messages":[{"role":"user","content":"test"}],"tools":[{"name":"calc","description":"calc","input_schema":{"type":"object","properties":{"expression":{"type":"string"}}}},{"name":"logic","description":"logic","input_schema":{"type":"object","properties":{"problem":{"type":"string"}}}}],"extra_params":{"chip_tools":["calc","unsupported"],"chip_final_after_calls":1,"chip_min_text":0}})");
        for (const bool ordinary : {false, true}) {
            auto body = server_chat_convert_anthropic_to_oai(request);
            std::vector<raw_buffer> files;
            common_chat_session session;
            const auto native = oaicompat_chat_params_parse(nullptr, body, options, files, session);
            const auto task = fixture_task(native);
            const auto & msg = session.finish(common_chat_input(ordinary ? logic : calc));
            check(task.chip_policy.tools == std::vector<std::string>{"calc"} && task.chip_policy.final_after_calls == 1 &&
                      task.chip_policy.min_text == 0 && (ordinary ? msg.tool_calls.size() == 1 : msg.tool_calls.empty()),
                  ordinary ? "declared ordinary tool stays a client call" : "Anthropic parser and native task admit the same inline tool");
        }
        {
            auto body = server_chat_convert_anthropic_to_oai(request);
            body.erase("tools"); body.erase("chip_final_after_calls");
            std::vector<raw_buffer> files;
            common_chat_session session;
            const auto native = oaicompat_chat_params_parse(nullptr, body, options, files, session);
            check(fixture_task(native).chip_policy.tools.empty(),
                  "chat with no declared tools does not open a native session");
        }

        for (const auto & c : cases) {
            auto r   = run(tmpls.get(), c.think, true, chunks_of(c.gen));
            auto bad = check_events(r.events);
            for (const auto & b : bad) {
                printf("      %s\n", b.c_str());
            }
            check(bad.empty(), std::string("stream valid: ") + c.name + (r.final_delta.empty() ? "" :
                  " (the final result released " + json(r.final_delta).dump() + ")"));
            // nothing lost or duplicated: what was streamed is the generated text (minus the think tags)
            std::string streamed = r.thinking + r.text;
            std::string want     = c.gen;
            for (const std::string tag : { std::string("\n</think>\n\n"), std::string("</think>\n\n") }) {
                const size_t p = want.find(tag);
                if (p != std::string::npos && c.think) {
                    want.erase(p, tag.size());
                    break;
                }
            }
            const bool same = streamed == want;
            if (!same) {
                printf("      streamed [%s]\n      wanted   [%s]\n", streamed.c_str(), want.c_str());
            }
            check(same, std::string("stream text complete: ") + c.name);
        }

        // a chip run, then an ordinary tool call: the tool_use block is started once, gets its input, is closed
        for (const bool think : { false, true }) {
            const std::string bash = "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
            const std::string gen  = std::string(think ? "Plan.\n</think>\n\n" : "") + calc + e1 + "Now list.\n" + bash;
            auto r   = run(tmpls.get(), think, true, chunks_of(gen));
            auto bad = check_events(r.events);
            int  n_tool = 0;
            std::string input;
            for (const auto & e : r.events) {
                const json & d = e.at("data");
                if (d.value("type", "") == "content_block_start" && d.at("content_block").value("type", "") == "tool_use") {
                    n_tool++;
                }
                if (d.value("type", "") == "content_block_delta" && d.at("delta").value("type", "") == "input_json_delta") {
                    input += d.at("delta").value("partial_json", "");
                }
            }
            for (const auto & b : bad) {
                printf("      %s\n", b.c_str());
            }
            check(bad.empty() && n_tool == 1 && input.find("\"ls\"") != std::string::npos,
                  std::string("chip run then Bash tool_use") + (think ? " (thinking)" : "") + ", input " + input);
        }

        // attestation: the final result carries the runs, in the stream (message_delta) and without stream
        {
            server_chip_run r1;
            r1.tool   = "calc";
            r1.call   = calc;
            r1.echo   = e1;
            auto r    = run(tmpls.get(), false, true, chunks_of(calc + e1 + "done"), { r1 });
            json att;
            for (const auto & e : r.events) {
                const json & d = e.at("data");
                if (d.value("type", "") == "message_delta" && d.contains("chip")) {
                    att = d.at("chip");
                }
            }
            check(att.is_object() && att.value("attest", false) && att.at("runs").size() == 1 &&
                  att.at("runs")[0].value("tool", "") == "calc" && att.at("runs")[0].value("echo", "") == e1 &&
                  att.at("runs")[0].value("call_sha256", "").size() == 64,
                  "attestation in the stream's message_delta: " + att.dump());
            auto n = run(tmpls.get(), false, false, chunks_of(calc + e1 + "done"), { r1 });
            check(n.final_json.contains("chip") && n.final_json.at("chip").at("runs").size() == 1,
                  "attestation in the non-streamed message");
            auto z = run(tmpls.get(), false, true, chunks_of("hello"), {});
            json att0;
            for (const auto & e : z.events) {
                const json & d = e.at("data");
                if (d.value("type", "") == "message_delta" && d.contains("chip")) {
                    att0 = d.at("chip");
                }
            }
            check(att0.is_object() && att0.value("attest", false) && att0.at("runs").empty(),
                  "no runs: attestation present and empty (a forged '= ' line is model text)");
        }

        // --chip-echo template: the frame is what the template renders between a call and the next assistant content
        {
            std::string pre, post, err;
            const bool ok = server_chip::render_frame(tmpls.get(), true, {}, "calc", pre, post, err);
            check(ok && pre == "<|im_end|>\n<|im_start|>user\n<tool_response>\n" &&
                  post == "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                  "tool-result frame: " + json(pre).dump() + " + value + " + json(post).dump() + (ok ? "" : " (" + err + ")"));

            // the same conversation rendered as a real tool loop (thinking on) has the call, then exactly the frame
            common_chat_templates_inputs in;
            in.tools = { tool("calc", "expression") };
            common_chat_msg user;
            user.role    = "user";
            user.content = "compute";
            common_chat_msg asst;
            asst.role = "assistant";
            asst.tool_calls.push_back({ "calc", R"({"expression":"2^64 - 1"})", "c1" });
            common_chat_msg res;
            res.role         = "tool";
            res.content      = "18446744073709551615";
            res.tool_call_id = "c1";
            in.messages        = { user, asst, res };
            in.enable_thinking = false;
            const std::string text = common_chat_templates_apply(tmpls.get(), in).prompt.str();
            const std::string tail = "</tool_call>" + pre + "18446744073709551615" + post;
            check(text.size() >= tail.size() && text.compare(text.size() - tail.size(), tail.size(), tail) == 0,
                  "a real tool loop ends with </tool_call> + frame");
        }
    }

    // value of an answer in the tool result
    check(server_chip::echo_value("\n= 18446744073709551615\n") == "18446744073709551615", "echo value: number");
    check(server_chip::echo_value("\n= sat x=11 y=13\n") == "sat x=11 y=13", "echo value: solver");
    check(server_chip::echo_value("\n= error: chip unavailable\n") == "error: chip unavailable", "echo value: error line");
    check(server_chip::echo_value("\n= A> card one\n= B> card two\n") == "A> card one\nB> card two", "echo value: two lines");
    check(server_chip::echo_value("\n= 5 (same result as before: give the answer now)\n") == "5 (same result as before: give the answer now)",
          "echo value: repeat note");

    // attestation: "form" only for a template echo, so plain runs are as before
    {
        server_chip_run p;
        p.tool = "calc";
        p.echo = "\n= 5\n";
        const json jp = p.to_json();
        server_chip_run t = p;
        t.form = "template";
        const json jt = t.to_json();
        check(!jp.contains("form") && jt.value("form", "") == "template" && jt.value("echo", "") == p.echo,
              "attestation: plain " + jp.dump() + ", template " + jt.dump());
    }
    printf("%d failed\n", n_fail);
    return n_fail ? 1 : 0;
}
