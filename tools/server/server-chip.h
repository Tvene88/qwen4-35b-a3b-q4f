#pragma once

// client of the optional chip sidecar service (not part of this repository; off by default, see README.md)

#include "chat.h"
#include "common.h"
#include "llama.h"

#include <map>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct server_chip_reply {
    bool ok          = false;
    bool pending_run = false;
    bool unreachable = false; // could not connect
    std::vector<llama_token> echo;
    std::string tool;
    std::string lock;  // "ok", "off", or the reference machine's disagreement
    std::string error;
    int64_t     ms   = 0;
};

// result of a call that runs on its own thread
struct server_chip_async {
    std::mutex              mtx;
    std::condition_variable cv;
    bool                    done = false;
    server_chip_reply       reply;

    // false when the call did not finish before the deadline
    bool wait_until(int64_t t_deadline_us);
};

struct server_chip {
    bool        enabled    = false;
    std::string url;
    std::string key;
    int32_t     timeout_ms = 10000;
    int32_t     min_text   = 0;            // --chip-min-text
    int32_t     max_calls  = 0;            // --chip-max-calls (0 = off)
    std::vector<llama_token> eog_tokens;   // masked while min_text applies
    std::vector<std::string> tools;

    llama_token tok_call_end   = LLAMA_TOKEN_NULL; // </tool_call>
    llama_token tok_call_start = LLAMA_TOKEN_NULL; // <tool_call>

    std::vector<llama_token> err_echo; // tokens of the fail-safe line
    std::vector<llama_token> limit_echo; // tokens of the call-limit line (--chip-max-calls)

    // --chip-echo template: the model reads "</tool_call>" + frame_pre + value + frame_post, as the chat template
    // renders a tool result and the next assistant turn (empty think block); set by the server from its template
    bool        echo_template = false;
    std::string frame_pre;
    std::string frame_post;
    llama_token tok_think_open  = LLAMA_TOKEN_NULL; // <think>
    llama_token tok_think_close = LLAMA_TOKEN_NULL; // </think>
    llama_token tok_turn_start  = LLAMA_TOKEN_NULL; // <|im_start|>

    // the value of an answer as it goes into the tool result: trimmed, "= " removed at line starts
    static std::string echo_value(const std::string & echo_text);

    // renders a call to `tool` and its result with the chat template; pre = text after the call's "</tool_call>" up to
    // the result, post = text after the result through the next assistant turn's empty think block
    static bool render_frame(const common_chat_templates * tmpls, bool use_jinja, const std::map<std::string, std::string> & kwargs,
                             const std::string & tool, std::string & pre, std::string & post, std::string & err);

    // reads the flags and looks up the trigger tokens; false when the chip can not work with this vocab
    bool init(const common_params & params, const llama_vocab * vocab);

    // session key: the request's chip_session, else "auto:" + SHA-256 of the first 512 prompt token ids
    static std::string session_key(const std::string & chip_session, const std::vector<llama_token> & prompt);

    bool is_chip_tool(const std::string & name) const;

    server_chip_reply sync(const std::string & session, const std::vector<llama_token> & tokens, int64_t t_deadline_us);
    server_chip_reply run (const std::string & session, int64_t t_deadline_us);

    // runs on a detached thread, the caller may drop the handle at any time
    std::shared_ptr<server_chip_async> sync_async(const std::string & session, std::vector<llama_token> tokens);
    void end_async(const std::string & session, std::vector<llama_token> tokens);

    // JSON text for GET /props: enabled, healthy, version, url, tools (health is asked at most every 5 s)
    std::string status();

private:
    std::mutex mtx_version;
    int        version_state = 0; // 0 = unknown, 1 = ok, -1 = wrong major version
    int64_t    t_version_us  = 0;

    std::mutex  mtx_status;
    std::string status_text;
    int64_t     t_status_us = 0;

    void forget_version();

    bool check_version(int64_t t_deadline_us, std::string & err, bool & unreachable);
    bool post(const std::string & path, const std::string & body, int64_t t_deadline_us, std::string & out, std::string & err, bool & unreachable);
};
